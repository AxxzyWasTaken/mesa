/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 *
 * Software lowering for VK_KHR_cooperative_matrix on AGX2. Used for shaders
 * that the hardware path (agx_nir_lower_cmat.c -> simd_matrix_fmadd16/32)
 * cannot serve: the AGX2 matrix unit requires all 32 lanes of a subgroup to
 * be active, so workgroups whose static size is not a multiple of 32 (or with
 * a runtime workgroup size) lower here using subgroup shuffles and scalar ALU.
 *
 * Model (distributed authority): each active invocation holds a private
 * array of rows*cols elements (spilled to scratch if register pressure
 * demands), while logical element e is authoritatively owned by invocation
 * e % A where A = min(32, W - 32*subgroup_id) and W is the workgroup thread
 * count. Tangled operations gather non-owned inputs from the owner lane via
 * nir_shuffle(); untangled operations (insert/extract/copy/bitcast/length) act
 * only on locally owned elements (lane + t*A).
 */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "util/hash_table.h"
#include "util/macros.h"

#define AGX_CMAT_MAX_SUBGROUP 32
#define AGX_CMAT_MAX_ELEMS    (16 * 16)

static struct glsl_cmat_description
src_desc(struct hash_table *orig, nir_src s)
{
   nir_deref_instr *deref = nir_src_as_deref(s);
   struct hash_entry *e = _mesa_hash_table_search(orig, deref);
   const struct glsl_type *type = e ? e->data : deref->type;
   assert(glsl_type_is_cmat(type));
   return *glsl_get_cmat_description(type);
}

static const struct glsl_type *
remap_type(struct hash_table *tm, const struct glsl_type *orig)
{
   struct hash_entry *e = _mesa_hash_table_search(tm, orig);
   if (e)
      return e->data;

   const struct glsl_type *nt = orig;
   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description d = *glsl_get_cmat_description(orig);
      nt = glsl_array_type(glsl_scalar_type(d.element_type), d.rows * d.cols, 0);
   } else if (glsl_type_is_array(orig)) {
      const struct glsl_type *el = glsl_get_array_element(orig);
      const struct glsl_type *ne = remap_type(tm, el);
      if (ne != el) {
         nt = glsl_array_type(ne, glsl_get_length(orig),
                              glsl_get_explicit_stride(orig));
      }
   } else if (glsl_type_is_struct(orig)) {
      unsigned i;
      for (i = 0; i < orig->length; i++) {
         const struct glsl_type *ft = glsl_get_struct_field(orig, i);
         if (remap_type(tm, ft) != ft)
            break;
      }

      if (i < orig->length) {
         struct glsl_struct_field *fields =
            malloc(sizeof(struct glsl_struct_field) * orig->length);
         memcpy(fields, orig->fields.structure,
                sizeof(struct glsl_struct_field) * i);
         for (; i < orig->length; i++) {
            fields[i] = *glsl_get_struct_field_data(orig, i);
            fields[i].type = remap_type(tm, fields[i].type);
         }
         nt = glsl_struct_type(fields, orig->length, glsl_get_type_name(orig),
                               glsl_struct_type_is_packed(orig));
         free(fields);
      }
   }

   _mesa_hash_table_insert(tm, orig, (void *)nt);
   return nt;
}

static nir_deref_instr *
elem_deref(nir_builder *b, nir_deref_instr *mat, nir_def *idx)
{
   return nir_build_deref_array(b, mat, idx);
}

static nir_def *
load_elem(nir_builder *b, nir_deref_instr *mat, unsigned e)
{
   return nir_load_deref(b, elem_deref(b, mat, nir_imm_int(b, e)));
}

static void
store_elem(nir_builder *b, nir_deref_instr *mat, unsigned e, nir_def *v)
{
   nir_store_deref(b, elem_deref(b, mat, nir_imm_int(b, e)), v, 0x1);
}

static nir_def *
cmat_convert_elem(nir_builder *b, nir_def *v,
                  enum glsl_base_type src_type, enum glsl_base_type dst_type,
                  bool sat)
{
   if (src_type == dst_type)
      return v;

   if (src_type == GLSL_TYPE_BFLOAT16) {
      v = nir_bf2f(b, v);
      if (dst_type == GLSL_TYPE_FLOAT)
         return v;
      src_type = GLSL_TYPE_FLOAT;
   } else if (src_type == GLSL_TYPE_FLOAT_E4M3FN) {
      v = nir_e4m3fn2f(b, v);
      if (dst_type == GLSL_TYPE_FLOAT)
         return v;
      src_type = GLSL_TYPE_FLOAT;
   } else if (src_type == GLSL_TYPE_FLOAT_E5M2) {
      v = nir_e5m22f(b, v);
      if (dst_type == GLSL_TYPE_FLOAT)
         return v;
      src_type = GLSL_TYPE_FLOAT;
   }

   if (dst_type == GLSL_TYPE_BFLOAT16) {
      if (src_type != GLSL_TYPE_FLOAT)
         v = cmat_convert_elem(b, v, src_type, GLSL_TYPE_FLOAT, false);
      return nir_f2bf(b, v);
   }

   if (dst_type == GLSL_TYPE_FLOAT_E4M3FN) {
      if (src_type != GLSL_TYPE_FLOAT)
         v = cmat_convert_elem(b, v, src_type, GLSL_TYPE_FLOAT, false);
      return sat ? nir_f2e4m3fn_sat(b, v) : nir_f2e4m3fn(b, v);
   }

   if (dst_type == GLSL_TYPE_FLOAT_E5M2) {
      if (src_type != GLSL_TYPE_FLOAT)
         v = cmat_convert_elem(b, v, src_type, GLSL_TYPE_FLOAT, false);
      return sat ? nir_f2e5m2_sat(b, v) : nir_f2e5m2(b, v);
   }

   nir_alu_type src_alu = nir_get_nir_type_for_glsl_base_type(src_type);
   nir_alu_type dst_alu = nir_get_nir_type_for_glsl_base_type(dst_type);
   bool is_float_src = nir_alu_type_get_base_type(src_alu) == nir_type_float;
   bool is_float_dst = nir_alu_type_get_base_type(dst_alu) == nir_type_float;
   unsigned src_bits = nir_alu_type_get_type_size(src_alu);
   unsigned dst_bits = nir_alu_type_get_type_size(dst_alu);
   nir_rounding_mode round =
      (is_float_src && is_float_dst && dst_bits < src_bits)
         ? nir_rounding_mode_rtne
         : nir_rounding_mode_undef;
   nir_op op = nir_type_conversion_op(src_alu, dst_alu, round);
   return nir_build_alu1(b, op, v);
}

static nir_def *
cmat_alu_elem(nir_builder *b, nir_op op, enum glsl_base_type type,
              nir_def *x, nir_def *y)
{
   const bool widen_f32 = type == GLSL_TYPE_BFLOAT16 ||
                          type == GLSL_TYPE_FLOAT_E4M3FN ||
                          type == GLSL_TYPE_FLOAT_E5M2;
   if (widen_f32) {
      x = cmat_convert_elem(b, x, type, GLSL_TYPE_FLOAT, false);
      if (y)
         y = cmat_convert_elem(b, y, type, GLSL_TYPE_FLOAT, false);
   }
   nir_def *res = y ? nir_build_alu2(b, op, x, y) : nir_build_alu1(b, op, x);
   if (widen_f32)
      res = cmat_convert_elem(b, res, GLSL_TYPE_FLOAT, type, false);
   return res;
}

static nir_def *
active_count(nir_builder *b)
{
   nir_def *sz = nir_load_workgroup_size(b);
   nir_def *w = nir_imul(
      b, nir_channel(b, sz, 0),
      nir_imul(b, nir_channel(b, sz, 1), nir_channel(b, sz, 2)));
   nir_def *before =
      nir_imul_imm(b, nir_load_subgroup_id(b), AGX_CMAT_MAX_SUBGROUP);
   return nir_imin(b, nir_imm_int(b, AGX_CMAT_MAX_SUBGROUP),
                   nir_isub(b, w, before));
}

static nir_def *
owner_next(nir_builder *b, nir_def *owner, nir_def *a)
{
   nir_def *next = nir_iadd_imm(b, owner, 1);
   return nir_bcsel(b, nir_ieq(b, next, a), nir_imm_int(b, 0), next);
}

static nir_def *
gather_elem(nir_builder *b, nir_deref_instr *mat, unsigned e, nir_def *owner)
{
   return nir_shuffle(b, load_elem(b, mat, e), owner);
}

static nir_deref_instr *
mem_deref(nir_builder *b, nir_deref_instr *ptr, nir_def *stride,
          nir_def *major, nir_def *minor, enum glsl_base_type elem,
          unsigned nvec, unsigned scalar_bytes, unsigned tsz,
          bool robust_ssbo)
{
   const unsigned bits = ptr->def.bit_size;
   if (robust_ssbo && bits == 32 && nir_deref_mode_is(ptr, nir_var_mem_ssbo)) {
      nir_def *base32 = nir_deref_buffer_offset(b, 32, &ptr->def);
      nir_def *base64 = nir_u2u64(b, base32);
      nir_def *stride64 = nir_u2u64(b, stride);
      nir_def *stride_ok =
         stride->bit_size > 32
            ? nir_ior(b, nir_ieq_imm(b, major, 0),
                      nir_ule_imm(b, stride64, UINT32_MAX))
            : nir_imm_true(b);
      nir_def *row_bytes =
         nir_imul_imm(b, nir_imul(b, nir_u2u64(b, major), stride64),
                      scalar_bytes * nvec);
      nir_def *col_bytes = nir_imul_imm(b, nir_u2u64(b, minor), tsz);
      nir_def *delta64 = nir_iadd(b, row_bytes, col_bytes);
      nir_def *total64 = nir_iadd(b, base64, delta64);
      const uint32_t oob_off = UINT32_MAX - (tsz - 1);
      nir_def *in_u32 =
         nir_iand(b, stride_ok, nir_ule_imm(b, total64, oob_off));
      /* base32 <= oob_off holds for any valid storage-buffer binding offset,
       * so oob_off - base32 does not underflow and lands at exactly oob_off
       * after nir_lower_explicit_io adds base32 back. */
      nir_def *delta32 =
         nir_bcsel(b, in_u32, nir_u2u32(b, delta64),
                   nir_isub(b, nir_imm_int(b, oob_off), base32));
      nir_deref_instr *bytes =
         nir_build_deref_cast(b, &ptr->def, ptr->modes, glsl_uint8_t_type(), 1);
      bytes = nir_build_deref_ptr_as_array(b, bytes, delta32);
      return nir_build_deref_cast_with_alignment(
         b, &bytes->def, ptr->modes, glsl_scalar_type(elem), 0, tsz, 0);
   }

   nir_def *row_comps = nir_udiv_imm(
      b,
      nir_imul_imm(b,
                   nir_imul(b, nir_u2uN(b, major, bits),
                            nir_u2uN(b, stride, bits)),
                   scalar_bytes * nvec),
      tsz);
   nir_deref_instr *c = nir_build_deref_cast(b, &ptr->def, ptr->modes,
                                             glsl_scalar_type(elem), tsz);
   return nir_build_deref_ptr_as_array(
      b, c, nir_iadd(b, row_comps, nir_u2uN(b, minor, bits)));
}

static bool
lower_load(nir_builder *b, struct hash_table *orig, nir_intrinsic_instr *intr,
           bool robust_ssbo)
{
   struct glsl_cmat_description desc = src_desc(orig, intr->src[0]);
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_deref_instr *mat = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[1]);
   nir_variable *mem_var = nir_deref_instr_get_variable(ptr);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) |
      (mem_var ? (enum gl_access_qualifier)mem_var->data.access : 0);
   nir_def *stride = intr->src[2].ssa;

   unsigned tsz = glsl_base_type_bit_size(desc.element_type) / 8;
   const unsigned nvec = glsl_get_vector_elements(ptr->type);
   const unsigned scalar_bytes = glsl_get_bit_size(ptr->type) / 8;
   bool colmaj = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);

   for (unsigned e = 0; e < desc.rows * desc.cols; e++) {
      unsigned r = e / desc.cols, c = e % desc.cols;
      nir_deref_instr *at = mem_deref(b, ptr, stride,
                                      nir_imm_int(b, colmaj ? c : r),
                                      nir_imm_int(b, colmaj ? r : c),
                                      desc.element_type, nvec,
                                      scalar_bytes, tsz, robust_ssbo);
      store_elem(b, mat, e, nir_load_deref_with_access(b, at, access));
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_store(nir_builder *b, struct hash_table *orig, nir_intrinsic_instr *intr,
            bool robust_ssbo)
{
   struct glsl_cmat_description desc = src_desc(orig, intr->src[1]);
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_deref_instr *mat = nir_src_as_deref(intr->src[1]);
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[0]);
   nir_variable *mem_var = nir_deref_instr_get_variable(ptr);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) |
      (mem_var ? (enum gl_access_qualifier)mem_var->data.access : 0);
   nir_def *stride = intr->src[2].ssa;

   unsigned tsz = glsl_base_type_bit_size(desc.element_type) / 8;
   const unsigned nvec = glsl_get_vector_elements(ptr->type);
   const unsigned scalar_bytes = glsl_get_bit_size(ptr->type) / 8;
   bool colmaj = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *a = active_count(b);
   for (unsigned t = 0; t < desc.rows * desc.cols; t++) {
      nir_def *e = nir_iadd(b, lane, nir_imul_imm(b, a, t));
      nir_if *nif =
         nir_push_if(b, nir_ult(b, e, nir_imm_int(b, desc.rows * desc.cols)));
      nir_def *r = nir_udiv_imm(b, e, desc.cols);
      nir_def *c = nir_umod_imm(b, e, desc.cols);
      nir_deref_instr *at = mem_deref(b, ptr, stride,
                                      colmaj ? c : r, colmaj ? r : c,
                                      desc.element_type, nvec,
                                      scalar_bytes, tsz, robust_ssbo);
      nir_store_deref_with_access(b, at,
                                  nir_load_deref(b, elem_deref(b, mat, e)),
                                  0x1, access);
      nir_pop_if(b, nif);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *
cmat_sat_convert_int(nir_builder *b, nir_def *v,
                     enum glsl_base_type src_type,
                     enum glsl_base_type dst_type)
{
   if (src_type == dst_type)
      return v;

   const bool s_signed =
      nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_base_type(src_type)) ==
      nir_type_int;
   const bool d_signed =
      nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_base_type(dst_type)) ==
      nir_type_int;
   const unsigned s_bits = glsl_base_type_bit_size(src_type);
   const unsigned d_bits = glsl_base_type_bit_size(dst_type);

   if (s_signed && d_signed) {
      if (s_bits > d_bits) {
         v = nir_imax(
            b,
            nir_imin(b, v,
                     nir_imm_intN_t(b, (uint64_t)u_intN_max(d_bits), s_bits)),
            nir_imm_intN_t(b, (uint64_t)u_intN_min(d_bits), s_bits));
      }
      return s_bits == d_bits ? v : nir_i2iN(b, v, d_bits);
   }

   if (!s_signed && !d_signed) {
      if (s_bits > d_bits)
         v = nir_umin(b, v, nir_imm_intN_t(b, u_uintN_max(d_bits), s_bits));
      return s_bits == d_bits ? v : nir_u2uN(b, v, d_bits);
   }

   if (s_signed && !d_signed) {
      v = nir_imax(b, v, nir_imm_intN_t(b, 0, s_bits));
      if (s_bits - 1 > d_bits)
         v = nir_umin(b, v, nir_imm_intN_t(b, u_uintN_max(d_bits), s_bits));
      return s_bits == d_bits ? v : nir_u2uN(b, v, d_bits);
   }

   /* !s_signed && d_signed */
   if (s_bits >= d_bits) {
      v = nir_umin(b, v,
                   nir_imm_intN_t(b, (uint64_t)u_intN_max(d_bits), s_bits));
   }
   return s_bits == d_bits ? v : nir_u2uN(b, v, d_bits);
}

static nir_def *
cmat_sat_muladd_wide128(nir_builder *b, nir_def *acc, nir_def *av, nir_def *bv,
                        bool a_signed, bool b_signed, bool d_signed,
                        unsigned d_bits)
{
   nir_def *a_neg = a_signed ? nir_ilt_imm(b, av, 0) : nir_imm_false(b);
   nir_def *b_neg = b_signed ? nir_ilt_imm(b, bv, 0) : nir_imm_false(b);
   nir_def *abs_a = a_signed ? nir_bcsel(b, a_neg, nir_ineg(b, av), av) : av;
   nir_def *abs_b = b_signed ? nir_bcsel(b, b_neg, nir_ineg(b, bv), bv) : bv;
   nir_def *lo = nir_imul(b, abs_a, abs_b);
   nir_def *hi = nir_umul_high(b, abs_a, abs_b);
   nir_def *prod_neg = nir_ixor(b, a_neg, b_neg);

   if (d_bits < 64) {
      nir_def *span = nir_imm_intN_t(b, u_uintN_max(d_bits), 64);
      nir_def *mag = nir_bcsel(b, nir_ine_imm(b, hi, 0), span,
                               nir_umin(b, lo, span));
      nir_def *delta = nir_bcsel(b, prod_neg, nir_ineg(b, mag), mag);
      acc = nir_iadd(b, acc, delta);
      if (d_signed) {
         return nir_imax(
            b, nir_imin(b, acc, nir_imm_int64(b, u_intN_max(d_bits))),
            nir_imm_int64(b, u_intN_min(d_bits)));
      }
      return nir_imax(
         b, nir_imin(b, acc, nir_imm_intN_t(b, u_uintN_max(d_bits), 64)),
         nir_imm_int64(b, 0));
   }

   nir_def *sign_bit = nir_imm_int64(b, INT64_MIN);
   nir_def *u_acc = d_signed ? nir_ixor(b, acc, sign_bit) : acc;
   nir_def *u_add = nir_uadd_sat(b, u_acc, lo);
   nir_def *u_sub =
      nir_bcsel(b, nir_ult(b, u_acc, lo), nir_imm_int64(b, 0),
                nir_isub(b, u_acc, lo));
   nir_def *u_res = nir_bcsel(b, prod_neg, u_sub, u_add);
   nir_def *u_ovf =
      nir_bcsel(b, prod_neg, nir_imm_int64(b, 0),
                nir_imm_intN_t(b, UINT64_MAX, 64));
   u_res = nir_bcsel(b, nir_ine_imm(b, hi, 0), u_ovf, u_res);
   return d_signed ? nir_ixor(b, u_res, sign_bit) : u_res;
}

static bool
lower_muladd(nir_builder *b, struct hash_table *orig, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description da = src_desc(orig, intr->src[1]);
   struct glsl_cmat_description db = src_desc(orig, intr->src[2]);
   struct glsl_cmat_description dc = src_desc(orig, intr->src[3]);
   struct glsl_cmat_description dd = src_desc(orig, intr->src[0]);
   nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *a = nir_src_as_deref(intr->src[1]);
   nir_deref_instr *mat_b = nir_src_as_deref(intr->src[2]);
   nir_deref_instr *c = nir_src_as_deref(intr->src[3]);

   unsigned m = da.rows, k = da.cols, n = db.cols;
   assert(da.cols == db.rows && da.rows == dc.rows && db.cols == dc.cols);

   if (m * k > AGX_CMAT_MAX_ELEMS || k * n > AGX_CMAT_MAX_ELEMS ||
       m * n > AGX_CMAT_MAX_ELEMS)
      return false;

   const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const bool sat = nir_intrinsic_saturate(intr);
   const enum glsl_base_type a_type = glsl_apply_signedness_to_base_type(
      da.element_type, (signed_mask & NIR_CMAT_A_SIGNED) != 0);
   const enum glsl_base_type b_type = glsl_apply_signedness_to_base_type(
      db.element_type, (signed_mask & NIR_CMAT_B_SIGNED) != 0);
   const enum glsl_base_type c_type = glsl_apply_signedness_to_base_type(
      dc.element_type, (signed_mask & NIR_CMAT_C_SIGNED) != 0);
   const enum glsl_base_type d_type = glsl_apply_signedness_to_base_type(
      dd.element_type, (signed_mask & NIR_CMAT_RESULT_SIGNED) != 0);

   const bool is_int = glsl_base_type_is_integer(d_type);
   const bool a_signed =
      nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_base_type(a_type)) ==
      nir_type_int;
   const bool b_signed =
      nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_base_type(b_type)) ==
      nir_type_int;
   const bool d_signed =
      nir_alu_type_get_base_type(nir_get_nir_type_for_glsl_base_type(d_type)) ==
      nir_type_int;
   const bool prod_signed = a_signed || b_signed;
   const unsigned a_bits = glsl_base_type_bit_size(a_type);
   const unsigned b_bits = glsl_base_type_bit_size(b_type);
   const unsigned d_bits = glsl_base_type_bit_size(d_type);

   /* Native d_bits saturating accumulation is exact only when the product fits
    * in d_type without overflowing or flipping sign. */
   const bool sat_native =
      is_int && sat &&
      (d_signed ? (prod_signed ? (a_bits + b_bits <= d_bits)
                               : (a_bits + b_bits < d_bits))
                : (!prod_signed && a_bits + b_bits <= d_bits));
   const bool sat_wide128 = is_int && sat && !sat_native && a_bits + b_bits > 64;
   const bool sat_wide64 =
      is_int && sat && !sat_native && !sat_wide128 && d_bits < 64;
   const bool sat_mixed64 =
      is_int && sat && !sat_native && !sat_wide128 && d_bits == 64;

   /* bf16 and fp8 inputs/accumulators compute in fp32 and round the result
    * back. Saturating integer muladds whose products can overflow or have
    * mixed signedness relative to d_type widen to 64-bit (or 128-bit product)
    * and clamp each accumulation step to the destination range. */
   enum glsl_base_type compute_type;
   if (c_type == GLSL_TYPE_BFLOAT16 ||
       c_type == GLSL_TYPE_FLOAT_E4M3FN ||
       c_type == GLSL_TYPE_FLOAT_E5M2) {
      compute_type = GLSL_TYPE_FLOAT;
   } else if (sat_wide128) {
      compute_type = d_bits < 64 ? GLSL_TYPE_INT64 : d_type;
   } else if (sat_wide64) {
      compute_type = (d_signed || prod_signed) ? GLSL_TYPE_INT64
                                               : GLSL_TYPE_UINT64;
   } else if (is_int) {
      compute_type = d_type;
   } else {
      compute_type = c_type;
   }

   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;

   nir_def *a_cnt = active_count(b);
   nir_def *av[AGX_CMAT_MAX_ELEMS], *bv[AGX_CMAT_MAX_ELEMS];
   nir_def *owner = nir_imm_int(b, 0);
   for (unsigned e = 0; e < m * k; e++) {
      av[e] = cmat_convert_elem(b, gather_elem(b, a, e, owner),
                                a_type, compute_type, false);
      owner = owner_next(b, owner, a_cnt);
   }
   owner = nir_imm_int(b, 0);
   for (unsigned e = 0; e < k * n; e++) {
      bv[e] = cmat_convert_elem(b, gather_elem(b, mat_b, e, owner),
                                b_type, compute_type, false);
      owner = owner_next(b, owner, a_cnt);
   }

   for (unsigned e = 0; e < m * n; e++) {
      unsigned i = e / n, j = e % n;
      nir_def *acc = load_elem(b, c, e);
      if (is_int && sat) {
         acc = cmat_sat_convert_int(b, acc, c_type, d_type);
         acc = cmat_convert_elem(b, acc, d_type, compute_type, false);
      } else {
         acc = cmat_convert_elem(b, acc, c_type, compute_type, false);
      }
      for (unsigned kk = 0; kk < k; kk++) {
         if (is_int) {
            if (sat_wide128) {
               acc = cmat_sat_muladd_wide128(b, acc, av[i * k + kk],
                                             bv[kk * n + j], a_signed, b_signed,
                                             d_signed, d_bits);
            } else if (sat_wide64) {
               nir_def *prod = nir_imul(b, av[i * k + kk], bv[kk * n + j]);
               if (d_signed && !prod_signed) {
                  /* Unsigned product up to (2^32 - 1)^2 can exceed INT64_MAX;
                   * clamp unsigned to d_type's full span before signed add so
                   * acc + prod never wraps negative in int64_t. */
                  prod = nir_umin(b, prod,
                                  nir_imm_intN_t(b, u_uintN_max(d_bits), 64));
               }
               acc = nir_iadd(b, acc, prod);
               if (d_signed) {
                  acc = nir_imax(
                     b, nir_imin(b, acc, nir_imm_int64(b, u_intN_max(d_bits))),
                     nir_imm_int64(b, u_intN_min(d_bits)));
               } else if (prod_signed) {
                  acc = nir_imax(
                     b,
                     nir_imin(b, acc,
                              nir_imm_intN_t(b, u_uintN_max(d_bits), 64)),
                     nir_imm_int64(b, 0));
               } else {
                  acc = nir_umin(b, acc,
                                 nir_imm_intN_t(b, u_uintN_max(d_bits), 64));
               }
            } else if (sat_mixed64) {
               nir_def *prod = nir_imul(b, av[i * k + kk], bv[kk * n + j]);
               nir_def *sign_bit = nir_imm_int64(b, INT64_MIN);
               if (d_signed) {
                  acc = nir_ixor(
                     b,
                     nir_uadd_sat(b, nir_ixor(b, acc, sign_bit), prod),
                     sign_bit);
               } else {
                  acc = nir_ixor(
                     b,
                     nir_iadd_sat(b, nir_ixor(b, acc, sign_bit), prod),
                     sign_bit);
               }
            } else if (sat) {
               nir_def *prod = nir_imul(b, av[i * k + kk], bv[kk * n + j]);
               acc = d_signed ? nir_iadd_sat(b, acc, prod)
                              : nir_uadd_sat(b, acc, prod);
            } else {
               nir_def *prod = nir_imul(b, av[i * k + kk], bv[kk * n + j]);
               acc = nir_iadd(b, acc, prod);
            }
         } else {
            acc = nir_ffma(b, av[i * k + kk], bv[kk * n + j], acc);
         }
      }
      store_elem(b, d, e,
                 cmat_convert_elem(b, acc, compute_type, d_type, false));
   }

   b->fp_math_ctrl = save;
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_construct(nir_builder *b, struct hash_table *orig,
                nir_intrinsic_instr *intr)
{
   nir_deref_instr *mat = nir_src_as_deref(intr->src[0]);
   unsigned elems = src_desc(orig, intr->src[0]).rows *
                    src_desc(orig, intr->src[0]).cols;

   for (unsigned e = 0; e < elems; e++)
      store_elem(b, mat, e, intr->src[1].ssa);

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_length(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *a = active_count(b);
   nir_def *len = nir_udiv(b,
      nir_iadd(b, nir_isub(b, nir_imm_int(b, desc.rows * desc.cols), lane),
                  nir_iadd_imm(b, a, -1)),
      a);
   nir_def_replace(&intr->def, len);
   return true;
}

static bool
lower_alu_op(nir_builder *b, struct hash_table *orig,
             nir_intrinsic_instr *intr, unsigned kind)
{
   nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *a = nir_src_as_deref(intr->src[1]);
   nir_op op = nir_intrinsic_alu_op(intr);
   struct glsl_cmat_description desc = src_desc(orig, intr->src[1]);
   unsigned elems = desc.rows * desc.cols;

   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_deref_instr *c = kind == 2 ? nir_src_as_deref(intr->src[2]) : NULL;
   for (unsigned e = 0; e < elems; e++) {
      nir_def *y = kind == 0 ? NULL
                   : kind == 1 ? intr->src[2].ssa
                               : load_elem(b, c, e);
      store_elem(b, dst, e,
                 cmat_alu_elem(b, op, desc.element_type, load_elem(b, a, e), y));
   }
   b->fp_math_ctrl = save;

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_extract(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_deref_instr *mat = nir_src_as_deref(intr->src[0]);
   nir_def *e = nir_iadd(b, nir_load_subgroup_invocation(b),
                         nir_imul(b, intr->src[1].ssa, active_count(b)));
   nir_def *v = nir_load_deref(b, elem_deref(b, mat, e));
   if (intr->def.bit_size != v->bit_size)
      v = nir_u2uN(b, v, intr->def.bit_size);
   nir_def_replace(&intr->def, v);
   return true;
}

static bool
lower_insert(nir_builder *b, struct hash_table *orig, nir_intrinsic_instr *intr)
{
   nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *src = nir_src_as_deref(intr->src[2]);
   nir_def *v = intr->src[1].ssa;
   nir_def *idx = intr->src[3].ssa;
   unsigned elems = src_desc(orig, intr->src[0]).rows *
                    src_desc(orig, intr->src[0]).cols;

   for (unsigned e = 0; e < elems; e++)
      store_elem(b, dst, e, load_elem(b, src, e));

   nir_def *e = nir_iadd(b, nir_load_subgroup_invocation(b),
                         nir_imul(b, idx, active_count(b)));
   nir_store_deref(b, elem_deref(b, dst, e), v, 0x1);

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_copy_bitcast(nir_builder *b, struct hash_table *orig,
                   nir_intrinsic_instr *intr)
{
   nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *src = nir_src_as_deref(intr->src[1]);
   unsigned elems = src_desc(orig, intr->src[0]).rows *
                    src_desc(orig, intr->src[0]).cols;

   for (unsigned e = 0; e < elems; e++)
      store_elem(b, dst, e, load_elem(b, src, e));

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_convert(nir_builder *b, struct hash_table *orig,
              nir_intrinsic_instr *intr)
{
   bool trans = intr->intrinsic == nir_intrinsic_cmat_transpose;
   struct glsl_cmat_description dd = src_desc(orig, intr->src[0]);
   struct glsl_cmat_description sd = src_desc(orig, intr->src[1]);
   nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
   nir_deref_instr *src = nir_src_as_deref(intr->src[1]);

   if (dd.rows * dd.cols > AGX_CMAT_MAX_ELEMS)
      return false;

   nir_def *a = active_count(b);
   nir_def *sv[AGX_CMAT_MAX_ELEMS];
   nir_def *owner = nir_imm_int(b, 0);
   for (unsigned e = 0; e < dd.rows * dd.cols; e++) {
      unsigned se = trans ? ((e % dd.cols) * sd.cols + e / dd.cols) : e;
      nir_def *own = trans ? nir_umod(b, nir_imm_int(b, se), a) : owner;
      sv[e] = gather_elem(b, src, se, own);
      if (!trans)
         owner = owner_next(b, owner, a);
   }

   const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const enum glsl_base_type src_type = glsl_apply_signedness_to_base_type(
      sd.element_type, (signed_mask & NIR_CMAT_A_SIGNED) != 0);
   const enum glsl_base_type dst_type = glsl_apply_signedness_to_base_type(
      dd.element_type, (signed_mask & NIR_CMAT_RESULT_SIGNED) != 0);
   const bool sat = nir_intrinsic_saturate(intr);
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   for (unsigned e = 0; e < dd.rows * dd.cols; e++)
      store_elem(b, dst, e,
                 cmat_convert_elem(b, sv[e], src_type, dst_type, sat));
   b->fp_math_ctrl = save;

   nir_instr_remove(&intr->instr);
   return true;
}

bool
agx_nir_lower_cmat_sw(nir_shader *shader, bool robust_ssbo)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       !shader->info.cs.has_cooperative_matrix)
      return false;

   bool progress = false;
   struct hash_table *tm = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *orig = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (glsl_type_is_cmat(deref->type))
               _mesa_hash_table_insert(orig, deref, (void *)deref->type);
         }
      }
   }

   nir_foreach_variable_with_modes(var, shader, nir_var_shader_temp)
      var->type = remap_type(tm, var->type);

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_function_temp_variable(var, impl)
         var->type = remap_type(tm, var->type);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               deref->type = remap_type(tm, deref->type);
            }
         }
      }

      nir_builder bld = nir_builder_create(impl);
      nir_foreach_block_reverse_safe(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_builder *b = &bld;
            bld.cursor = nir_before_instr(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_length:
               progress |= lower_length(b, intr);
               break;
            case nir_intrinsic_cmat_construct:
               progress |= lower_construct(b, orig, intr);
               break;
            case nir_intrinsic_cmat_load:
               progress |= lower_load(b, orig, intr, robust_ssbo);
               break;
            case nir_intrinsic_cmat_store:
               progress |= lower_store(b, orig, intr, robust_ssbo);
               break;
            case nir_intrinsic_cmat_muladd:
               progress |= lower_muladd(b, orig, intr);
               break;
            case nir_intrinsic_cmat_copy:
            case nir_intrinsic_cmat_bitcast:
               progress |= lower_copy_bitcast(b, orig, intr);
               break;
            case nir_intrinsic_cmat_binary_op:
               progress |= lower_alu_op(b, orig, intr, 2);
               break;
            case nir_intrinsic_cmat_scalar_op:
               progress |= lower_alu_op(b, orig, intr, 1);
               break;
            case nir_intrinsic_cmat_unary_op:
               progress |= lower_alu_op(b, orig, intr, 0);
               break;
            case nir_intrinsic_cmat_extract:
               progress |= lower_extract(b, intr);
               break;
            case nir_intrinsic_cmat_insert:
               progress |= lower_insert(b, orig, intr);
               break;
            case nir_intrinsic_cmat_convert:
            case nir_intrinsic_cmat_transpose:
               progress |= lower_convert(b, orig, intr);
               break;
            default:
               break;
            }
         }
      }
      nir_progress(progress, impl, nir_metadata_none);
   }

   _mesa_hash_table_destroy(tm, NULL);
   _mesa_hash_table_destroy(orig, NULL);
   return progress;
}
