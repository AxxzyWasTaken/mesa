/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Shared-memory reduction lowering and single-lane guarded select sinking.
 *
 * 1. agx_nir_opt_shared_tree_reduce():
 *    Recognizes provably intra-subgroup (stride S = 2^k <= 16, halving down to
 *    1) shared-memory tree reductions in convergent compute control flow where
 *    intermediate slots 1..2*S-1 are provably dead outside the reduction.
 *    Lowers associative-commutative 32-bit integer reductions to native
 *    nir_intrinsic_reduce (single sRed* instruction) when all 2*S lanes of the
 *    subgroup participate, and lowers floating-point (and partial-subgroup)
 *    reductions to an exact shuffle_xor butterfly (simdbfly with immediate
 *    masks S, S/2, ..., 1) preserving the exact pairwise evaluation order,
 *    operand order, and float-math controls of the original tree bit-for-bit.
 *
 * 2. agx_nir_opt_shared_flat_reduce():
 *    Recognizes a workgroup where every lane stores one 32-bit value to its own
 *    slot and a single lane then combines all the slots with an integer
 *    operation. Reduces within each subgroup first, so shared memory carries
 *    one value per subgroup, or nothing when one subgroup is the workgroup.
 *
 * 3. agx_nir_opt_sink_single_lane_select():
 *    In multi-subgroup compute shaders (workgroup invocations > 32), when a
 *    large pure ALU dependency cone feeds only bcsel(tid == c, val, fallback)
 *    instructions (typically produced by peephole-select flattening an
 *    if (tid == 0) prologue), sinks the private cone back into an if (tid == c)
 *    block so all other subgroups skip it via jmp_exec_none.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#define MAX_REDUCE_ARRAYS 8
#define MAX_REDUCE_STEPS  10 /* strides 512, 256, 128, 64, 32, 16, 8, 4, 2, 1 */
#define MAX_REDUCE_BOUND  1024
#define MAX_EXACT_TREE_LOADS 64
#define SINGLE_LANE_SINK_MIN_ALU 12

struct tid_info {
   bool one_d;
   uint8_t one_d_axis; /* 0 = X, 1 = Y, 2 = Z when one_d */
   /* Parse addresses in the subgroup ID instead of the local index. */
   bool subgroup_id;
   /* Match shared nir_variable derefs before nir_lower_explicit_io(). */
   bool deref_mode;
   /* Whether nir_shuffle_xor butterfly lowering is natively available (AGX3).
    * When false (AGX2), only full-subgroup associative integer reductions
    * that lower exclusively to nir_intrinsic_reduce are admitted. */
   bool allow_shuffle;
   uint16_t wg_size[3];
   unsigned invocations;
};

static struct tid_info
make_tid_info(const nir_shader *shader, bool deref_mode)
{
   const uint16_t wx = shader->info.workgroup_size[0];
   const uint16_t wy = shader->info.workgroup_size[1];
   const uint16_t wz = shader->info.workgroup_size[2];
   const unsigned active_axes = (wx > 1) + (wy > 1) + (wz > 1);
   uint8_t axis = 0;
   if (wy > 1 && wx == 1 && wz == 1)
      axis = 1;
   else if (wz > 1 && wx == 1 && wy == 1)
      axis = 2;

   return (struct tid_info){
      .one_d = active_axes <= 1,
      .one_d_axis = axis,
      .deref_mode = deref_mode,
      .allow_shuffle = true,
      .wg_size = {wx, wy, wz},
      .invocations = (unsigned)wx * wy * wz,
   };
}

static nir_def *
emit_tid(nir_builder *b, const struct tid_info *t)
{
   if (t->one_d)
      return nir_channel(b, nir_load_local_invocation_id(b), t->one_d_axis);
   return nir_load_local_invocation_index(b);
}

/* Parse an affine expression in local_invocation_id.{x,y,z}:
 * coeff[0]*lid.x + coeff[1]*lid.y + coeff[2]*lid.z + const_out. */
static bool
parse_lid_affine(const struct tid_info *t, nir_scalar s, unsigned depth,
                 uint64_t coeff[3], uint64_t *const_out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      coeff[0] = coeff[1] = coeff[2] = 0;
      *const_out = nir_scalar_as_uint(s);
      return true;
   }
   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_op op = nir_scalar_intrinsic_op(s);
      if (op == nir_intrinsic_load_local_invocation_id && s.comp < 3) {
         coeff[0] = coeff[1] = coeff[2] = 0;
         if (t->wg_size[s.comp] > 1)
            coeff[s.comp] = 1;
         *const_out = 0;
         return true;
      }
      if (op == nir_intrinsic_load_local_invocation_index) {
         coeff[0] = t->wg_size[0] > 1 ? 1u : 0u;
         coeff[1] = t->wg_size[1] > 1 ? (uint64_t)t->wg_size[0] : 0u;
         coeff[2] = t->wg_size[2] > 1
                       ? (uint64_t)t->wg_size[0] * t->wg_size[1]
                       : 0u;
         *const_out = 0;
         return true;
      }
      return false;
   }
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_i2i32: {
      uint64_t c[3], co;
      if (!parse_lid_affine(t, nir_scalar_chase_alu_src(s, 0), depth - 1, c, &co))
         return false;
      if (op == nir_op_u2u16) {
         uint64_t max_val = co;
         for (unsigned i = 0; i < 3; i++)
            max_val += c[i] * (t->wg_size[i] ? t->wg_size[i] - 1 : 0);
         if (max_val > UINT16_MAX)
            return false;
      }
      memcpy(coeff, c, sizeof(c));
      *const_out = co;
      return true;
   }
   case nir_op_iadd: {
      uint64_t c0[3], c1[3], k0, k1;
      if (!parse_lid_affine(t, nir_scalar_chase_alu_src(s, 0), depth - 1, c0, &k0) ||
          !parse_lid_affine(t, nir_scalar_chase_alu_src(s, 1), depth - 1, c1, &k1))
         return false;
      for (unsigned i = 0; i < 3; i++) {
         if (c0[i] + c1[i] > UINT32_MAX)
            return false;
         coeff[i] = c0[i] + c1[i];
      }
      if (k0 + k1 > UINT32_MAX)
         return false;
      *const_out = k0 + k1;
      return true;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      uint64_t k = nir_scalar_as_uint(sh);
      if (k >= 32)
         return false;
      uint64_t c[3], co;
      if (!parse_lid_affine(t, nir_scalar_chase_alu_src(s, 0), depth - 1, c, &co))
         return false;
      for (unsigned i = 0; i < 3; i++) {
         if ((c[i] << k) > UINT32_MAX)
            return false;
         coeff[i] = c[i] << k;
      }
      if ((co << k) > UINT32_MAX)
         return false;
      *const_out = co << k;
      return true;
   }
   case nir_op_imul:
   case nir_op_amul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
         nir_scalar tmp = a;
         a = b;
         b = tmp;
      }
      if (!nir_scalar_is_const(b))
         return false;
      uint64_t m = nir_scalar_as_uint(b);
      uint64_t c[3], co;
      if (!parse_lid_affine(t, a, depth - 1, c, &co))
         return false;
      for (unsigned i = 0; i < 3; i++) {
         if (c[i] * m > UINT32_MAX)
            return false;
         coeff[i] = c[i] * m;
      }
      if (co * m > UINT32_MAX)
         return false;
      *const_out = co * m;
      return true;
   }
   case nir_op_imadshl_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c_s = nir_scalar_chase_alu_src(s, 2);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(sh))
         return false;
      uint64_t k = nir_scalar_as_uint(sh);
      if (k >= 32)
         return false;
      uint64_t cm[3] = {0, 0, 0}, km = 0;
      if (!((nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
            (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0))) {
         if (nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
            nir_scalar tmp = a;
            a = b;
            b = tmp;
         }
         if (!nir_scalar_is_const(b))
            return false;
         uint64_t m = nir_scalar_as_uint(b);
         if (!parse_lid_affine(t, a, depth - 1, cm, &km))
            return false;
         for (unsigned i = 0; i < 3; i++) {
            if (cm[i] * m > UINT32_MAX)
               return false;
            cm[i] *= m;
         }
         if (km * m > UINT32_MAX)
            return false;
         km *= m;
      }
      uint64_t cs[3], ks;
      if (!parse_lid_affine(t, c_s, depth - 1, cs, &ks))
         return false;
      for (unsigned i = 0; i < 3; i++) {
         if ((cs[i] << k) > UINT32_MAX || cm[i] + (cs[i] << k) > UINT32_MAX)
            return false;
         coeff[i] = cm[i] + (cs[i] << k);
      }
      if ((ks << k) > UINT32_MAX || km + (ks << k) > UINT32_MAX)
         return false;
      *const_out = km + (ks << k);
      return true;
   }
   default:
      return false;
   }
}

static bool
is_tid_scalar(const struct tid_info *t, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && (nir_scalar_alu_op(s) == nir_op_u2u32 ||
                                   nir_scalar_alu_op(s) == nir_op_u2u16 ||
                                   nir_scalar_alu_op(s) == nir_op_i2i32))
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_op op = nir_scalar_intrinsic_op(s);
      if (t->subgroup_id)
         return op == nir_intrinsic_load_subgroup_id;
      if (op == nir_intrinsic_load_local_invocation_index)
         return true;
      return op == nir_intrinsic_load_local_invocation_id && t->one_d &&
             s.comp == t->one_d_axis;
   }

   if (t->subgroup_id || t->one_d || !nir_scalar_is_alu(s))
      return false;

   uint64_t coeff[3], co;
   if (!parse_lid_affine(t, s, 6, coeff, &co) || co != 0)
      return false;

   const uint64_t exp0 = t->wg_size[0] > 1 ? 1u : 0u;
   const uint64_t exp1 = t->wg_size[1] > 1 ? (uint64_t)t->wg_size[0] : 0u;
   const uint64_t exp2 = t->wg_size[2] > 1
                            ? (uint64_t)t->wg_size[0] * t->wg_size[1]
                            : 0u;
   return coeff[0] == exp0 && coeff[1] == exp1 && coeff[2] == exp2;
}

/* Parse a linear function of tid: (scale * tid + constant). */
static bool
parse_tid_linear(const struct tid_info *t, nir_scalar s, unsigned depth,
                 uint64_t *scale_out, uint64_t *const_out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *scale_out = 0;
      *const_out = nir_scalar_as_uint(s);
      return true;
   }
   if (is_tid_scalar(t, s)) {
      *scale_out = 1;
      *const_out = 0;
      return true;
   }
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_i2i32: {
      uint64_t sc, co;
      if (!parse_tid_linear(t, nir_scalar_chase_alu_src(s, 0), depth - 1, &sc, &co))
         return false;
      if (op == nir_op_u2u16) {
         uint64_t max_val = co + sc * (t->invocations ? t->invocations - 1 : 0);
         if (max_val > UINT16_MAX)
            return false;
      }
      *scale_out = sc;
      *const_out = co;
      return true;
   }
   case nir_op_iadd: {
      uint64_t s0, c0, s1, c1;
      if (!parse_tid_linear(t, nir_scalar_chase_alu_src(s, 0), depth - 1, &s0, &c0) ||
          !parse_tid_linear(t, nir_scalar_chase_alu_src(s, 1), depth - 1, &s1, &c1))
         return false;
      if (s0 + s1 > UINT32_MAX || c0 + c1 > UINT32_MAX)
         return false;
      *scale_out = s0 + s1;
      *const_out = c0 + c1;
      return true;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      uint64_t k = nir_scalar_as_uint(sh);
      if (k >= 32)
         return false;
      uint64_t sc, co;
      if (!parse_tid_linear(t, nir_scalar_chase_alu_src(s, 0), depth - 1, &sc, &co))
         return false;
      if ((sc << k) > UINT32_MAX || (co << k) > UINT32_MAX)
         return false;
      *scale_out = sc << k;
      *const_out = co << k;
      return true;
   }
   case nir_op_imul:
   case nir_op_amul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
         nir_scalar tmp = a;
         a = b;
         b = tmp;
      }
      if (!nir_scalar_is_const(b))
         return false;
      uint64_t m = nir_scalar_as_uint(b);
      uint64_t sc, co;
      if (!parse_tid_linear(t, a, depth - 1, &sc, &co))
         return false;
      if (sc * m > UINT32_MAX || co * m > UINT32_MAX)
         return false;
      *scale_out = sc * m;
      *const_out = co * m;
      return true;
   }
   case nir_op_imadshl_agx: {
      /* a * b + (c << sh) */
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(sh))
         return false;
      uint64_t k = nir_scalar_as_uint(sh);
      if (k >= 32)
         return false;
      uint64_t sm = 0, cm = 0;
      if ((nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
          (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)) {
         sm = 0;
         cm = 0;
      } else {
         if (nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
            nir_scalar tmp = a;
            a = b;
            b = tmp;
         }
         if (!nir_scalar_is_const(b))
            return false;
         uint64_t m = nir_scalar_as_uint(b);
         if (!parse_tid_linear(t, a, depth - 1, &sm, &cm))
            return false;
         if (sm * m > UINT32_MAX || cm * m > UINT32_MAX)
            return false;
         sm *= m;
         cm *= m;
      }
      uint64_t sc, cc;
      if (!parse_tid_linear(t, c, depth - 1, &sc, &cc))
         return false;
      if ((sc << k) > UINT32_MAX || (cc << k) > UINT32_MAX)
         return false;
      if (sm + (sc << k) > UINT32_MAX || cm + (cc << k) > UINT32_MAX)
         return false;
      *scale_out = sm + (sc << k);
      *const_out = cm + (cc << k);
      return true;
   }
   default:
      return false;
   }
}

/* Shared addresses are 16 bits wide, but parse_tid_linear() does not wrap: it
 * reads tid + 0xfff0, which addresses tid - 16, as a displacement far past the
 * allocation. Up to 64 KiB nothing can have wrapped. Past that, the range says
 * nothing about the bytes accessed. */
static bool
shared_range_is_exact(const struct tid_info *t, uint64_t base, uint64_t stride,
                      uint64_t access_bytes)
{
   return base <= UINT16_MAX && stride <= UINT16_MAX &&
          base + (uint64_t)(t->invocations - 1) * stride + access_bytes <=
             UINT16_MAX + 1;
}

struct shared_addr {
   nir_variable *var; /* non-NULL in deref_mode */
   uint32_t base_bytes;
   uint32_t tid_stride_bytes;
   uint32_t access_bytes;
   uint8_t num_components;
   uint8_t bit_size;
};

static bool
is_shared_deref_instr(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap: {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      return d && nir_deref_mode_may_be(d, nir_var_mem_shared);
   }
   case nir_intrinsic_copy_deref: {
      nir_deref_instr *d0 = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *d1 = nir_src_as_deref(intr->src[1]);
      return (d0 && nir_deref_mode_may_be(d0, nir_var_mem_shared)) ||
             (d1 && nir_deref_mode_may_be(d1, nir_var_mem_shared));
   }
   default:
      return false;
   }
}

static bool
is_shared_load_op(const struct tid_info *t, const nir_intrinsic_instr *intr)
{
   if (t->deref_mode)
      return intr->intrinsic == nir_intrinsic_load_deref &&
             is_shared_deref_instr(intr);
   return intr->intrinsic == nir_intrinsic_load_shared;
}

static bool
is_shared_store_op(const struct tid_info *t, const nir_intrinsic_instr *intr)
{
   if (t->deref_mode)
      return intr->intrinsic == nir_intrinsic_store_deref &&
             is_shared_deref_instr(intr);
   return intr->intrinsic == nir_intrinsic_store_shared;
}

static bool
is_shared_atomic_op(const struct tid_info *t, const nir_intrinsic_instr *intr)
{
   if (t->deref_mode)
      return (intr->intrinsic == nir_intrinsic_deref_atomic ||
              intr->intrinsic == nir_intrinsic_deref_atomic_swap) &&
             is_shared_deref_instr(intr);
   return intr->intrinsic == nir_intrinsic_shared_atomic ||
          intr->intrinsic == nir_intrinsic_shared_atomic_swap;
}

static bool
is_any_shared_op(const struct tid_info *t, const nir_intrinsic_instr *intr)
{
   if (t->deref_mode)
      return is_shared_deref_instr(intr) ||
             nir_is_shared_access((nir_intrinsic_instr *)intr);
   return nir_is_shared_access((nir_intrinsic_instr *)intr);
}

static bool
parse_shared_deref_access(const struct tid_info *t,
                          const nir_intrinsic_instr *intr,
                          struct shared_addr *out)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_load_deref;
   const bool is_store = intr->intrinsic == nir_intrinsic_store_deref;
   if (!is_load && !is_store)
      return false;

   const unsigned allowed_access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER;
   if ((nir_intrinsic_access(intr) & ~allowed_access) != 0)
      return false;

   nir_deref_instr *arr = nir_src_as_deref(intr->src[0]);
   if (!arr || arr->deref_type != nir_deref_type_array ||
       arr->modes != nir_var_mem_shared)
      return false;

   nir_deref_instr *parent = nir_deref_instr_parent(arr);
   if (!parent || parent->deref_type != nir_deref_type_var ||
       parent->modes != nir_var_mem_shared || !parent->var)
      return false;

   nir_variable *var = parent->var;
   if (var->data.mode != nir_var_mem_shared ||
       !glsl_type_is_array(var->type) || glsl_get_length(var->type) == 0)
      return false;

   const struct glsl_type *elem = glsl_get_array_element(var->type);
   if (!glsl_type_is_vector_or_scalar(elem) || !glsl_type_is_32bit(elem))
      return false;

   const unsigned comps = glsl_get_vector_elements(elem);
   if (comps < 1 || comps > 4)
      return false;

   const unsigned bit_size =
      is_load ? intr->def.bit_size : nir_src_bit_size(intr->src[1]);
   const unsigned val_comps =
      is_load ? intr->def.num_components : nir_src_num_components(intr->src[1]);
   if (bit_size != 32 || val_comps != comps)
      return false;
   if (is_store && nir_intrinsic_write_mask(intr) != BITFIELD_MASK(comps))
      return false;

   uint64_t scale = 0, c = 0;
   if (!parse_tid_linear(t, nir_get_scalar(arr->arr.index.ssa, 0), 8, &scale, &c))
      return false;

   const uint64_t elem_bytes = (uint64_t)comps * 4;
   const uint64_t byte_off = c * elem_bytes;
   const uint64_t stride_bytes = scale * elem_bytes;
   if (byte_off > UINT32_MAX || stride_bytes > UINT32_MAX ||
       byte_off + elem_bytes > UINT32_MAX)
      return false;

   *out = (struct shared_addr){
      .var = var,
      .base_bytes = (uint32_t)byte_off,
      .tid_stride_bytes = (uint32_t)stride_bytes,
      .access_bytes = (uint32_t)elem_bytes,
      .num_components = (uint8_t)comps,
      .bit_size = 32,
   };
   return true;
}

static bool
parse_shared_access(const nir_shader *shader, const struct tid_info *t,
                    const nir_intrinsic_instr *intr, struct shared_addr *out)
{
   if (t->deref_mode)
      return parse_shared_deref_access(t, intr, out);

   bool is_load = intr->intrinsic == nir_intrinsic_load_shared;
   bool is_store = intr->intrinsic == nir_intrinsic_store_shared;
   if (!is_load && !is_store)
      return false;
   const unsigned allowed_access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER;
   if ((nir_intrinsic_access(intr) & ~allowed_access) != 0)
      return false;

   unsigned bit_size = is_load ? intr->def.bit_size : nir_src_bit_size(intr->src[0]);
   unsigned comps = is_load ? intr->def.num_components : nir_src_num_components(intr->src[0]);
   if (bit_size != 32 || comps < 1 || comps > 4)
      return false;
   if (is_store && nir_intrinsic_write_mask(intr) != BITFIELD_MASK(comps))
      return false;

   int base = nir_intrinsic_base(intr);
   if (base < 0)
      return false;

   nir_def *idx_def = is_load ? intr->src[0].ssa : intr->src[1].ssa;
   uint64_t scale = 0, c = 0;
   if (!parse_tid_linear(t, nir_get_scalar(idx_def, 0), 8, &scale, &c))
      return false;

   uint64_t unit_bytes = shader->info.shared_element_index_agx ? (bit_size / 8) : 1;
   uint64_t byte_off = (uint64_t)base + c * unit_bytes;
   uint64_t stride_bytes = scale * unit_bytes;
   uint64_t access_bytes = (uint64_t)comps * (bit_size / 8);

   if (!shared_range_is_exact(t, byte_off, stride_bytes, access_bytes))
      return false;

   *out = (struct shared_addr){
      .var = NULL,
      .base_bytes = (uint32_t)byte_off,
      .tid_stride_bytes = (uint32_t)stride_bytes,
      .access_bytes = (uint32_t)access_bytes,
      .num_components = (uint8_t)comps,
      .bit_size = (uint8_t)bit_size,
   };
   return true;
}

static bool
is_int_cmp_op(nir_op op)
{
   switch (op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_ilt:
   case nir_op_uge:
   case nir_op_ige:
      return true;
   default:
      return false;
   }
}

/* Exact check: cond == value iff tid < bound (with 1 <= bound <= MAX_REDUCE_BOUND). */
static bool
cond_exact_tid_lt(const struct tid_info *t, nir_scalar cond, bool value,
                  unsigned depth, uint32_t *bound_out)
{
   cond = nir_scalar_chase_movs(cond);
   if (!depth || !nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot)
      return cond_exact_tid_lt(t, nir_scalar_chase_alu_src(cond, 0), !value,
                               depth - 1, bound_out);
   if (!is_int_cmp_op(op))
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar b = nir_scalar_chase_alu_src(cond, 1);
   bool tid_a = is_tid_scalar(t, a);
   bool tid_b = is_tid_scalar(t, b);
   if ((!tid_a || !nir_scalar_is_const(b)) &&
       (!tid_b || !nir_scalar_is_const(a)))
      return false;

   uint64_t c = nir_scalar_as_uint(tid_a ? b : a);
   if (c > MAX_REDUCE_BOUND)
      return false;

   switch (op) {
   case nir_op_ieq:
      if (value && c == 0) {
         *bound_out = 1;
         return true;
      }
      return false;
   case nir_op_ine:
      if (!value && c == 0) {
         *bound_out = 1;
         return true;
      }
      return false;
   case nir_op_ult:
   case nir_op_ilt:
      if (tid_a && value && c >= 1 && c <= MAX_REDUCE_BOUND) {
         *bound_out = (uint32_t)c;
         return true;
      }
      if (!tid_a && !value && c < MAX_REDUCE_BOUND) {
         *bound_out = (uint32_t)(c + 1);
         return true;
      }
      return false;
   case nir_op_uge:
   case nir_op_ige:
      if (tid_a && !value && c >= 1 && c <= MAX_REDUCE_BOUND) {
         *bound_out = (uint32_t)c;
         return true;
      }
      if (!tid_a && value && c < MAX_REDUCE_BOUND) {
         *bound_out = (uint32_t)(c + 1);
         return true;
      }
      return false;
   default:
      return false;
   }
}

/* Exact check: cond == value iff tid == lane (with lane < invocations). */
static bool
cond_exact_tid_eq(const struct tid_info *t, nir_scalar cond, bool value,
                  unsigned depth, uint32_t *lane_out)
{
   cond = nir_scalar_chase_movs(cond);
   if (!depth || !nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot)
      return cond_exact_tid_eq(t, nir_scalar_chase_alu_src(cond, 0), !value,
                               depth - 1, lane_out);
   if (!is_int_cmp_op(op))
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar b = nir_scalar_chase_alu_src(cond, 1);
   bool tid_a = is_tid_scalar(t, a);
   bool tid_b = is_tid_scalar(t, b);
   if ((!tid_a || !nir_scalar_is_const(b)) &&
       (!tid_b || !nir_scalar_is_const(a)))
      return false;

   uint64_t c = nir_scalar_as_uint(tid_a ? b : a);
   if (c >= t->invocations)
      return false;

   if ((op == nir_op_ieq && value) || (op == nir_op_ine && !value)) {
      *lane_out = (uint32_t)c;
      return true;
   }
   /* tid < 1 is also tid == 0. */
   if (c == 1 && tid_a &&
       ((value && (op == nir_op_ult || op == nir_op_ilt)) ||
        (!value && (op == nir_op_uge || op == nir_op_ige)))) {
      *lane_out = 0;
      return true;
   }
   if (c == 0 && !tid_a &&
       ((!value && (op == nir_op_ult || op == nir_op_ilt)) ||
        (value && (op == nir_op_uge || op == nir_op_ige)))) {
      *lane_out = 0;
      return true;
   }
   return false;
}

static bool
is_guarded_tid_eq0(const struct tid_info *t, const nir_instr *instr)
{
   const nir_cf_node *child = &instr->block->cf_node;
   for (const nir_cf_node *node = child->parent; node;
        child = node, node = node->parent) {
      if (node->type != nir_cf_node_if)
         continue;
      const nir_if *nif = nir_cf_node_as_if(node);
      bool in_then = false;
      foreach_list_typed(const nir_cf_node, n, node, &nif->then_list)
         in_then |= (n == child);
      uint32_t lane = 0;
      if (cond_exact_tid_eq(t, nir_get_scalar(nif->condition.ssa, 0), in_then,
                            6, &lane) &&
          lane == 0)
         return true;
   }
   return false;
}

static bool
is_plain_shared_barrier(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) >= SCOPE_SUBGROUP &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_SUBGROUP &&
          nir_intrinsic_memory_modes(intr) == nir_var_mem_shared &&
          nir_intrinsic_memory_semantics(intr) != 0;
}

/* Between intra-subgroup reduction steps (all active lanes in subgroup 0,
 * executing in lockstep), shaders may emit a memory-only shared barrier
 * (execution_scope == SCOPE_NONE, e.g. GroupMemoryBarrier()). */
static bool
is_step_shared_barrier(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_SUBGROUP &&
          nir_intrinsic_memory_modes(intr) == nir_var_mem_shared &&
          nir_intrinsic_memory_semantics(intr) != 0;
}

static bool
parse_shared_atomic_range(const struct tid_info *t,
                          const nir_intrinsic_instr *intr,
                          uint32_t *lo_out, uint32_t *hi_out)
{
   if (intr->intrinsic != nir_intrinsic_shared_atomic &&
       intr->intrinsic != nir_intrinsic_shared_atomic_swap)
      return false;

   unsigned bit_size = intr->def.bit_size;
   if (bit_size != 32 && bit_size != 64)
      return false;

   int base = nir_intrinsic_base(intr);
   if (base < 0)
      return false;

   uint64_t scale = 0, c = 0;
   if (!parse_tid_linear(t, nir_get_scalar(intr->src[0].ssa, 0), 8, &scale, &c))
      return false;

   /* agx_nir_lower_shared_element_index() only converts load_shared and
    * store_shared to element indices; shared_atomic and shared_atomic_swap
    * remain byte-addressed even when shared_element_index_agx is set. */
   const uint64_t unit_bytes = 1;
   uint64_t byte_off = (uint64_t)base + c * unit_bytes;
   uint64_t stride_bytes = scale * unit_bytes;
   uint64_t access_bytes = bit_size / 8;
   uint64_t span = (uint64_t)(t->invocations - 1) * stride_bytes + access_bytes;
   if (!shared_range_is_exact(t, byte_off, stride_bytes, access_bytes))
      return false;

   *lo_out = (uint32_t)byte_off;
   *hi_out = (uint32_t)(byte_off + span);
   return true;
}

static bool
is_tile_or_unknown_shared(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_image_store_block_agx:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_image_deref_store_block_agx:
      return true;
   default:
      return nir_is_shared_access(intr) &&
             intr->intrinsic != nir_intrinsic_load_shared &&
             intr->intrinsic != nir_intrinsic_store_shared &&
             intr->intrinsic != nir_intrinsic_shared_atomic &&
             intr->intrinsic != nir_intrinsic_shared_atomic_swap;
   }
}

static bool
is_supported_reduce_op(nir_op op, bool *is_int_assoc)
{
   switch (op) {
   case nir_op_iadd:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
      *is_int_assoc = true;
      return true;
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      *is_int_assoc = false;
      return true;
   default:
      return false;
   }
}

static bool
prod_then_cf_list_ok(const struct tid_info *t, struct exec_list *list,
                     nir_block *tail)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (nir_block_ends_in_jump(blk))
            return false;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_jump ||
                instr->type == nir_instr_type_call ||
                instr->type == nir_instr_type_cmat_call)
               return false;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_barrier:
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               return false;
            default:
               break;
            }
            if (blk != tail &&
                (is_any_shared_op(t, intr) || is_tile_or_unknown_shared(intr)))
               return false;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *sub = nir_cf_node_as_if(node);
         if (!prod_then_cf_list_ok(t, &sub->then_list, tail) ||
             !prod_then_cf_list_ok(t, &sub->else_list, tail))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

static bool
match_prod_if_empty_else(const struct tid_info *t, nir_if *nif,
                         nir_block **then_tail_out)
{
   if (!exec_list_is_singular(&nif->else_list))
      return false;
   nir_cf_node *en =
      exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
   if (en->type != nir_cf_node_block)
      return false;
   nir_block *eb = nir_cf_node_as_block(en);
   if (nir_block_ends_in_jump(eb) || !exec_list_is_empty(&eb->instr_list))
      return false;

   nir_block *tail = nir_if_last_then_block(nif);
   if (!prod_then_cf_list_ok(t, &nif->then_list, tail))
      return false;

   *then_tail_out = tail;
   return true;
}

static bool
is_single_block_empty_else(nir_if *nif, nir_block **then_out)
{
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   nir_cf_node *tn = exec_node_data(nir_cf_node, exec_list_get_head(&nif->then_list), node);
   nir_cf_node *en = exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
   if (tn->type != nir_cf_node_block || en->type != nir_cf_node_block)
      return false;

   nir_block *tb = nir_cf_node_as_block(tn);
   nir_block *eb = nir_cf_node_as_block(en);
   if (nir_block_ends_in_jump(tb) || !exec_list_is_empty(&eb->instr_list))
      return false;

   *then_out = tb;
   return true;
}

static bool
def_used_only_in_block(const nir_def *def, const nir_block *block)
{
   nir_foreach_use(src, def) {
      if (nir_src_use_instr(src)->block != block)
         return false;
   }
   nir_foreach_if_use(src, def) {
      return false;
   }
   return true;
}

static bool
ranges_overlap(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1)
{
   return a0 < b1 && b0 < a1;
}

struct folded_load {
   nir_intrinsic_instr *load;
   uint32_t base_bytes;
   int8_t slot0_comp; /* -1 if not covered */
   int8_t slot1_comp; /* -1 if not covered */
};

struct red_array {
   nir_variable *var; /* non-NULL in deref_mode */
   uint32_t base_bytes;
   uint32_t elem_bytes;
   uint8_t num_components;
   nir_intrinsic_instr *prod_store;
   nir_def *init_val;
   nir_op op[4];
   bool is_int_assoc[4];
   bool op_set;
   bool lhs_is_self[4];
   unsigned fp_math_ctrl[4];
   bool needs_slot0_store;
   struct util_dynarray slot0_readers;    /* nir_intrinsic_instr * */
   struct util_dynarray folded_loads;     /* struct folded_load */
   struct util_dynarray folded_consumers; /* nir_alu_instr * */
};

struct red_match {
   nir_block *prod_block;     /* block holding prod_stores */
   nir_if *prod_if;           /* NULL if unconditional (wg == 2*S), else if (tid < 2*S) */
   unsigned start_stride;     /* S: 1..16 (intra-subgroup), or 64..512 (multi-subgroup) */
   unsigned num_steps;        /* log2(S) + 1, or log2(S) if folded_final_step */
   bool folded_final_step;    /* stride == 1 folded into tid == 0 consumer */
   nir_intrinsic_instr *step_barriers[MAX_REDUCE_STEPS];
   nir_if *step_ifs[MAX_REDUCE_STEPS];
   nir_intrinsic_instr *trailing_barrier; /* optional barrier after last step */
   unsigned num_arrays;
   struct red_array arrays[MAX_REDUCE_ARRAYS];
};

static bool
addr_matches_slot(const struct shared_addr *ad, const struct red_array *a,
                  unsigned stride_off, unsigned step_stride)
{
   return ad->var == a->var &&
          ad->base_bytes == a->base_bytes + stride_off * a->elem_bytes &&
          ad->access_bytes == a->elem_bytes &&
          ad->num_components == a->num_components &&
          (ad->tid_stride_bytes == a->elem_bytes ||
           (step_stride == 1 && ad->tid_stride_bytes == 0));
}

/* On stride == 1 (tid == 0), nir_opt_load_store_vectorize can merge adjacent
 * constant-offset loads of slot 0 and slot 1 into one 2*N-component load at
 * slot 0 when 2*N <= 4 (channels 0..N-1 are slot 0, channels N..2*N-1 are
 * slot 1). */
static bool
addr_matches_stride1_pair(const struct shared_addr *ad,
                          const struct red_array *a, unsigned step_stride)
{
   return !a->var && !ad->var &&
          step_stride == 1 && ad->tid_stride_bytes == 0 &&
          ad->base_bytes == a->base_bytes &&
          ad->num_components == 2 * a->num_components &&
          ad->access_bytes == 2 * a->elem_bytes;
}

static bool
match_step_block(const nir_shader *shader, const struct tid_info *t,
                 nir_block *blk, unsigned stride, struct red_match *m)
{
   /* Track which arrays this step updates. */
   bool seen_array[MAX_REDUCE_ARRAYS] = {false};
   nir_intrinsic_instr *lo_loads[MAX_REDUCE_ARRAYS] = {NULL};
   nir_intrinsic_instr *hi_loads[MAX_REDUCE_ARRAYS] = {NULL};
   unsigned total_loads = 0;
   unsigned expected_loads = 0;

   nir_foreach_instr(instr, blk) {
      nir_def *def = nir_instr_def(instr);
      if (def && !def_used_only_in_block(def, blk))
         return false;

      if (instr->type == nir_instr_type_alu ||
          instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          (t->deref_mode && instr->type == nir_instr_type_deref))
         continue;
      if (instr->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_shared_load_op(t, intr)) {
         total_loads++;
         continue;
      }
      if (!is_shared_store_op(t, intr))
         return false;

      struct shared_addr saddr;
      if (!parse_shared_access(shader, t, intr, &saddr))
         return false;

      /* Match against one of the producer arrays. */
      int idx = -1;
      for (unsigned k = 0; k < m->num_arrays; k++) {
         const struct red_array *a = &m->arrays[k];
         if (saddr.var != a->var ||
             saddr.num_components != a->num_components ||
             saddr.access_bytes != a->elem_bytes ||
             saddr.base_bytes != a->base_bytes)
            continue;
         bool ok_stride = (saddr.tid_stride_bytes == a->elem_bytes) ||
                          (stride == 1 && saddr.tid_stride_bytes == 0);
         if (ok_stride) {
            idx = (int)k;
            break;
         }
      }
      if (idx < 0 || seen_array[idx])
         return false;

      struct red_array *a = &m->arrays[idx];
      nir_def *stored = t->deref_mode ? intr->src[1].ssa : intr->src[0].ssa;

      /* Check every component of the stored value is op(lo.c, hi.c). */
      nir_intrinsic_instr *step_lo = NULL;
      nir_intrinsic_instr *step_hi = NULL;
      bool used_pair_load = false;
      for (unsigned c = 0; c < a->num_components; c++) {
         nir_scalar sc = nir_scalar_resolved(stored, c);
         if (!nir_scalar_is_alu(sc) || nir_def_instr(sc.def)->block != blk)
            return false;
         nir_alu_instr *alu = nir_def_as_alu(sc.def);
         bool is_int_assoc = false;
         if (!is_supported_reduce_op(alu->op, &is_int_assoc))
            return false;
         if (!def_used_only_in_block(&alu->def, blk))
            return false;

         nir_scalar s0 = nir_scalar_chase_alu_src(sc, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(sc, 1);
         if (!nir_scalar_is_intrinsic(s0) || !nir_scalar_is_intrinsic(s1))
            return false;

         nir_intrinsic_instr *l0 = nir_def_as_intrinsic(s0.def);
         nir_intrinsic_instr *l1 = nir_def_as_intrinsic(s1.def);
         if (!is_shared_load_op(t, l0) || !is_shared_load_op(t, l1) ||
             l0->instr.block != blk || l1->instr.block != blk)
            return false;

         struct shared_addr a0, a1;
         if (!parse_shared_access(shader, t, l0, &a0) ||
             !parse_shared_access(shader, t, l1, &a1))
            return false;

         bool lhs_self;
         bool pair_c = false;
         nir_intrinsic_instr *lo_c, *hi_c;
         if (l0 == l1 && addr_matches_stride1_pair(&a0, a, stride)) {
            pair_c = true;
            if (s0.comp == c && s1.comp == c + a->num_components) {
               lhs_self = true;
            } else if (s1.comp == c && s0.comp == c + a->num_components) {
               lhs_self = false;
            } else {
               return false;
            }
            lo_c = l0;
            hi_c = l0;
         } else if (s0.comp == c && s1.comp == c &&
                    addr_matches_slot(&a0, a, 0, stride) &&
                    addr_matches_slot(&a1, a, stride, stride)) {
            lhs_self = true;
            lo_c = l0;
            hi_c = l1;
         } else if (s0.comp == c && s1.comp == c &&
                    addr_matches_slot(&a1, a, 0, stride) &&
                    addr_matches_slot(&a0, a, stride, stride)) {
            lhs_self = false;
            lo_c = l1;
            hi_c = l0;
         } else {
            return false;
         }

         if (c == 0) {
            step_lo = lo_c;
            step_hi = hi_c;
            used_pair_load = pair_c;
         } else if (lo_c != step_lo || hi_c != step_hi ||
                    pair_c != used_pair_load) {
            return false;
         }

         if (!a->op_set) {
            a->op[c] = alu->op;
            a->is_int_assoc[c] = is_int_assoc;
            a->lhs_is_self[c] = lhs_self;
            a->fp_math_ctrl[c] = alu->fp_math_ctrl;
         } else {
            if (alu->op != a->op[c] || a->lhs_is_self[c] != lhs_self ||
                a->fp_math_ctrl[c] != alu->fp_math_ctrl)
               return false;
         }
      }

      /* Loads must precede this store and not be reused by another store. */
      if (!step_lo || !step_hi || (!used_pair_load && step_lo == step_hi))
         return false;
      a->op_set = true;
      seen_array[idx] = true;
      lo_loads[idx] = step_lo;
      hi_loads[idx] = step_hi;
      expected_loads += used_pair_load ? 1 : 2;
   }

   unsigned matched_count = 0;
   for (unsigned k = 0; k < m->num_arrays; k++) {
      if (seen_array[k])
         matched_count++;
   }
   /* Every array must be updated, and every load in the block must be accounted for. */
   if (matched_count != m->num_arrays || total_loads != expected_loads)
      return false;

   /* Verify no two arrays share a load instruction. */
   for (unsigned i = 0; i < m->num_arrays; i++) {
      for (unsigned j = i + 1; j < m->num_arrays; j++) {
         if (lo_loads[i] == lo_loads[j] || lo_loads[i] == hi_loads[j] ||
             hi_loads[i] == lo_loads[j] || hi_loads[i] == hi_loads[j])
            return false;
      }
   }

   return true;
}

static bool
block_has_single_shared_barrier(const struct tid_info *t, nir_block *blk,
                                nir_intrinsic_instr **bar_out)
{
   nir_intrinsic_instr *bar = NULL;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_alu ||
          instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          (t->deref_mode && instr->type == nir_instr_type_deref))
         continue;
      if (instr->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_step_shared_barrier(intr)) {
         if (bar)
            return false;
         bar = intr;
         continue;
      }
      if (is_any_shared_op(t, intr) || is_tile_or_unknown_shared(intr))
         return false;
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      if (!(info->flags & NIR_INTRINSIC_CAN_ELIMINATE))
         return false;
   }
   if (!bar)
      return false;
   *bar_out = bar;
   return true;
}

static bool
block_in_loop(const nir_block *blk)
{
   for (const nir_cf_node *n = &blk->cf_node; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static bool
instr_in_cf_subtree(const nir_block *blk, const nir_cf_node *root)
{
   for (const nir_cf_node *n = &blk->cf_node; n; n = n->parent) {
      if (n == root)
         return true;
   }
   return false;
}

static bool
is_step_instr(const struct red_match *m, const nir_instr *instr)
{
   for (unsigned s = 0; s < m->num_steps; s++) {
      if (instr_in_cf_subtree(instr->block, &m->step_ifs[s]->cf_node))
         return true;
   }
   return false;
}

static bool
is_prod_store(const struct red_match *m, const nir_intrinsic_instr *intr)
{
   for (unsigned k = 0; k < m->num_arrays; k++) {
      if (m->arrays[k].prod_store == intr)
         return true;
   }
   return false;
}

static void
classify_non_shared(nir_intrinsic_instr *intr, bool *writes, bool *reads)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   if (!(info->flags & NIR_INTRINSIC_CAN_ELIMINATE))
      *writes = true;
   else if (info->has_dest && !nir_intrinsic_can_reorder(intr))
      *reads = true;
}

static bool
is_tex_memory_read(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_txs:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
      return false;
   default:
      return true;
   }
}

static const struct folded_load *
find_folded_load(const struct red_array *a, const nir_def *def)
{
   util_dynarray_foreach(&a->folded_loads, struct folded_load, fl) {
      if (&fl->load->def == def)
         return fl;
   }
   return NULL;
}

static bool
check_folded_consumer_alu(const struct tid_info *t, nir_block *export_block,
                          struct red_array *a, nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       alu->op != a->op[0] ||
       (!a->is_int_assoc[0] && alu->fp_math_ctrl != a->fp_math_ctrl[0]) ||
       !is_guarded_tid_eq0(t, &alu->instr) ||
       !nir_block_dominates(export_block, alu->instr.block))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));

   const struct folded_load *fl0 = find_folded_load(a, s0.def);
   const struct folded_load *fl1 = find_folded_load(a, s1.def);
   if (!fl0 || !fl1)
      return false;

   const bool s0_is_0 = fl0->slot0_comp >= 0 && (unsigned)fl0->slot0_comp == s0.comp;
   const bool s0_is_1 = fl0->slot1_comp >= 0 && (unsigned)fl0->slot1_comp == s0.comp;
   const bool s1_is_0 = fl1->slot0_comp >= 0 && (unsigned)fl1->slot0_comp == s1.comp;
   const bool s1_is_1 = fl1->slot1_comp >= 0 && (unsigned)fl1->slot1_comp == s1.comp;

   bool lhs_self;
   if (s0_is_0 && s1_is_1)
      lhs_self = true;
   else if (s0_is_1 && s1_is_0)
      lhs_self = false;
   else
      return false;

   if (!a->is_int_assoc[0] && lhs_self != a->lhs_is_self[0])
      return false;

   bool seen = false;
   util_dynarray_foreach(&a->folded_consumers, nir_alu_instr *, cptr) {
      if (*cptr == alu)
         seen = true;
   }
   if (!seen)
      util_dynarray_append(&a->folded_consumers, alu);
   return true;
}

static bool
validate_folded_array_consumers(const struct tid_info *t,
                                nir_block *export_block,
                                struct red_array *a)
{
   if (a->num_components != 1 || a->elem_bytes != 4)
      return false;

   util_dynarray_foreach(&a->folded_loads, struct folded_load, fl) {
      nir_intrinsic_instr *ld = fl->load;
      nir_component_mask_t arr_mask =
         (fl->slot0_comp >= 0 ? BITFIELD_BIT(fl->slot0_comp) : 0) |
         (fl->slot1_comp >= 0 ? BITFIELD_BIT(fl->slot1_comp) : 0);

      bool has_if_use = false;
      nir_foreach_if_use(use, &ld->def)
         has_if_use = true;
      if (has_if_use && (arr_mask & 1))
         return false;

      nir_foreach_use(use, &ld->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent->type != nir_instr_type_alu)
            return false;

         nir_alu_instr *alu = nir_instr_as_alu(parent);
         unsigned src_idx = container_of(use, nir_alu_src, src) - alu->src;
         nir_component_mask_t rmask = nir_alu_instr_src_read_mask(alu, src_idx);
         if ((rmask & arr_mask) == 0)
            continue;

         if (alu->op == nir_op_mov && alu->def.num_components == 1) {
            bool mov_if_use = false;
            nir_foreach_if_use(mu, &alu->def)
               mov_if_use = true;
            if (mov_if_use)
               return false;
            nir_foreach_use(mu, &alu->def) {
               nir_instr *mp = nir_src_use_instr(mu);
               if (mp->type != nir_instr_type_alu ||
                   !check_folded_consumer_alu(t, export_block, a,
                                              nir_instr_as_alu(mp)))
                  return false;
            }
            continue;
         }

         if (!check_folded_consumer_alu(t, export_block, a, alu))
            return false;
      }
   }

   return util_dynarray_num_elements(&a->folded_consumers, nir_alu_instr *) > 0;
}

static nir_component_mask_t
def_used_component_mask(const nir_def *def)
{
   nir_component_mask_t mask = 0;
   nir_foreach_use(src, def) {
      nir_instr *parent = nir_src_use_instr(src);
      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         unsigned src_idx = container_of(src, nir_alu_src, src) - alu->src;
         mask |= nir_alu_instr_src_read_mask(alu, src_idx);
      } else {
         mask |= nir_component_mask(def->num_components);
      }
   }
   nir_foreach_if_use(src, def)
      mask |= 1;
   return mask;
}

static void
shrink_or_remove_folded_load(nir_shader *shader, nir_intrinsic_instr *ld,
                             uint32_t base_bytes)
{
   /* Drop any dead scalar channel-extract moves (e.g. nir_channel) whose only
    * consumer was a rewritten reduction ALU. */
   nir_foreach_use_safe(src, &ld->def) {
      nir_instr *parent = nir_src_use_instr(src);
      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         if (alu->op == nir_op_mov && nir_def_is_unused(&alu->def))
            nir_instr_remove(&alu->instr);
      }
   }

   nir_component_mask_t used = def_used_component_mask(&ld->def);
   if (!used) {
      nir_instr_remove(&ld->instr);
      return;
   }

   nir_builder b = nir_builder_at(nir_before_instr(&ld->instr));
   nir_def *comps[4];
   const unsigned n = ld->def.num_components;
   for (unsigned c = 0; c < n; c++)
      comps[c] = nir_undef(&b, 1, 32);

   uint32_t amul = nir_intrinsic_align_mul(ld);
   if (!amul)
      amul = 1;
   const uint32_t aoff_base = nir_intrinsic_align_offset(ld);
   const enum gl_access_qualifier access = nir_intrinsic_access(ld);

   for (unsigned c = 0; c < n;) {
      if (!(used & BITFIELD_BIT(c))) {
         c++;
         continue;
      }
      unsigned end = c + 1;
      while (end < n && (used & BITFIELD_BIT(end)))
         end++;
      const unsigned run = end - c;
      const uint32_t byte_off = base_bytes + c * 4;
      nir_def *idx = shader->info.shared_element_index_agx
                        ? nir_imm_intN_t(&b, byte_off / 4, 16)
                        : nir_imm_int(&b, byte_off);
      const uint32_t aoff = (aoff_base + c * 4) % amul;
      nir_def *sub = nir_load_shared(&b, run, 32, idx, .base = 0,
                                     .align_mul = amul, .align_offset = aoff,
                                     .access = access);
      for (unsigned j = 0; j < run; j++)
         comps[c + j] = nir_channel(&b, sub, j);
      c = end;
   }

   nir_def *repl = (n == 1) ? comps[0] : nir_vec(&b, comps, n);
   nir_def_rewrite_uses(&ld->def, repl);
   nir_instr_remove(&ld->instr);
}

static nir_def *
emit_shared_slot_offset(nir_builder *b, const nir_shader *shader,
                        const struct red_array *a, nir_def *slot_idx,
                        unsigned addr_bits)
{
   const unsigned unit = shader->info.shared_element_index_agx ? 4 : 1;
   const unsigned step = a->elem_bytes / unit;
   const unsigned base_units = a->base_bytes / unit;
   nir_def *scaled = (step == 1) ? slot_idx
                     : util_is_power_of_two_nonzero(step)
                        ? nir_ishl_imm(b, slot_idx, util_logbase2(step))
                        : nir_imul_imm(b, slot_idx, step);
   nir_def *off =
      (base_units == 0) ? scaled : nir_iadd_imm(b, scaled, base_units);
   return addr_bits == 16 ? nir_u2u16(b, off) : off;
}

static void
emit_shared_store_slot(nir_builder *b, const nir_shader *shader,
                       const struct tid_info *t, const struct red_array *a,
                       nir_def *slot_idx, nir_def *val, unsigned addr_bits)
{
   if (t->deref_mode) {
      nir_deref_instr *var_d = nir_build_deref_var(b, a->var);
      const unsigned base_elems = a->base_bytes / a->elem_bytes;
      nir_def *elem_idx = (base_elems == 0)
                             ? slot_idx
                             : nir_iadd_imm(b, slot_idx, base_elems);
      elem_idx = nir_u2uN(b, elem_idx, var_d->def.bit_size);
      nir_deref_instr *elem_d = nir_build_deref_array(b, var_d, elem_idx);
      nir_store_deref(b, elem_d, val, BITFIELD_MASK(a->num_components));
   } else {
      nir_def *off = emit_shared_slot_offset(b, shader, a, slot_idx, addr_bits);
      nir_store_shared(b, val, off, .base = 0,
                       .write_mask = BITFIELD_MASK(a->num_components),
                       .align_mul = (a->base_bytes % 4 == 0) ? 4 : 1);
   }
}

static nir_def *
emit_shared_load_slot(nir_builder *b, const nir_shader *shader,
                      const struct tid_info *t, const struct red_array *a,
                      nir_def *slot_idx, unsigned addr_bits)
{
   if (t->deref_mode) {
      nir_deref_instr *var_d = nir_build_deref_var(b, a->var);
      const unsigned base_elems = a->base_bytes / a->elem_bytes;
      nir_def *elem_idx = (base_elems == 0)
                             ? slot_idx
                             : nir_iadd_imm(b, slot_idx, base_elems);
      elem_idx = nir_u2uN(b, elem_idx, var_d->def.bit_size);
      nir_deref_instr *elem_d = nir_build_deref_array(b, var_d, elem_idx);
      return nir_load_deref(b, elem_d);
   }

   nir_def *off = emit_shared_slot_offset(b, shader, a, slot_idx, addr_bits);
   return nir_load_shared(b, a->num_components, 32, off, .base = 0,
                          .align_mul = (a->base_bytes % 4 == 0) ? 4 : 1);
}

/* Emit the exact cross-subgroup binary reduction tree over
 * {slot(tid + 32*0), ..., slot(tid + 32*(K-1))} in DFS post-order so peak
 * live values stay O(log2 K) while preserving bit-for-bit evaluation order,
 * operand order (lhs_is_self), and float-math controls of the original
 * halving steps (stride = N/2, N/4, ..., 32). */
static nir_def *
emit_exact_tree_vec(nir_builder *b, const nir_shader *shader,
                    const struct tid_info *t, const struct red_array *a,
                    nir_def *tid, unsigned addr_bits, bool use_init_for_sg0,
                    unsigned sg_offset, unsigned step_sg,
                    unsigned num_subgroups)
{
   if (step_sg == num_subgroups) {
      if (sg_offset == 0 && use_init_for_sg0)
         return a->init_val;
      nir_def *slot = (sg_offset == 0) ? tid
                                       : nir_iadd_imm(b, tid, sg_offset * 32);
      return emit_shared_load_slot(b, shader, t, a, slot, addr_bits);
   }

   nir_def *lo = emit_exact_tree_vec(b, shader, t, a, tid, addr_bits,
                                     use_init_for_sg0, sg_offset, step_sg * 2,
                                     num_subgroups);
   nir_def *hi = emit_exact_tree_vec(b, shader, t, a, tid, addr_bits,
                                     use_init_for_sg0, sg_offset + step_sg,
                                     step_sg * 2, num_subgroups);

   nir_def *comps[4];
   for (unsigned c = 0; c < a->num_components; c++) {
      nir_def *lc = nir_channel(b, lo, c);
      nir_def *hc = nir_channel(b, hi, c);
      b->fp_math_ctrl = a->fp_math_ctrl[c];
      comps[c] = nir_build_alu2(b, a->op[c],
                                a->lhs_is_self[c] ? lc : hc,
                                a->lhs_is_self[c] ? hc : lc);
      b->fp_math_ctrl = 0;
   }
   return a->num_components == 1 ? comps[0] : nir_vec(b, comps, a->num_components);
}

static bool
audit_and_lower_reduction(nir_shader *shader, nir_function_impl *impl,
                          const struct tid_info *t, struct red_match *m)
{
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_index_blocks(impl);
   nir_index_instrs(impl);

   const unsigned prod_blk_idx = m->prod_block->index;
   unsigned min_prod_store_idx = UINT_MAX;
   unsigned max_prod_store_idx = 0;
   for (unsigned k = 0; k < m->num_arrays; k++) {
      min_prod_store_idx =
         MIN2(min_prod_store_idx, m->arrays[k].prod_store->instr.index);
      max_prod_store_idx =
         MAX2(max_prod_store_idx, m->arrays[k].prod_store->instr.index);
   }

   nir_block *export_block = m->prod_if
      ? nir_cf_node_as_block(nir_cf_node_next(&m->prod_if->cf_node))
      : m->prod_block;

   nir_block *last_step_then = NULL;
   is_single_block_empty_else(m->step_ifs[m->num_steps - 1], &last_step_then);
   const unsigned last_step_blk_idx = last_step_then->index;

   /* Find trailing barrier if present right after the last step if. */
   nir_cf_node *after_last = nir_cf_node_next(&m->step_ifs[m->num_steps - 1]->cf_node);
   nir_block *after_last_blk = (after_last && after_last->type == nir_cf_node_block)
                                  ? nir_cf_node_as_block(after_last)
                                  : NULL;
   m->trailing_barrier = NULL;
   if (after_last_blk) {
      nir_foreach_instr(instr, after_last_blk) {
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            break;
         if (instr->type == nir_instr_type_tex) {
            if (is_tex_memory_read(nir_instr_as_tex(instr)))
               break;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_step_shared_barrier(intr)) {
            m->trailing_barrier = intr;
            break;
         }
         if (is_any_shared_op(t, intr) || is_tile_or_unknown_shared(intr) ||
             intr->intrinsic == nir_intrinsic_barrier)
            break;
         bool w = false, r = false;
         classify_non_shared(intr, &w, &r);
         if (w || r)
            break;
      }
   }

   /* Track non-shared memory ordering between the last kept WG barrier before
    * the reduction and the region after the reduction (needed when wg > 32 and
    * we remove workgroup-scope barriers), as well as the strongest scope and
    * semantics among the step barriers so disjoint shared traffic stays ordered. */
   bool pre_writes = false, pre_reads = false;
   bool post_writes = false, post_reads = false;
   mesa_scope max_step_exec_scope = SCOPE_NONE;
   mesa_scope max_step_mem_scope = SCOPE_NONE;
   unsigned combined_step_semantics = 0;
   for (unsigned s = 0; s < m->num_steps; s++) {
      nir_intrinsic_instr *sb = m->step_barriers[s];
      mesa_scope es = nir_intrinsic_execution_scope(sb);
      mesa_scope ms = nir_intrinsic_memory_scope(sb);
      if (es > max_step_exec_scope)
         max_step_exec_scope = es;
      if (ms > max_step_mem_scope)
         max_step_mem_scope = ms;
      combined_step_semantics |= nir_intrinsic_memory_semantics(sb);
   }
   bool any_deleted_wg_barrier = (max_step_exec_scope == SCOPE_WORKGROUP);
   bool other_shared_before = false;
   bool other_shared_after = false;
   bool any_external_shared_access = false;
   bool written_after_red[MAX_REDUCE_ARRAYS] = {false};

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            return false;
         if (t->deref_mode && instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (nir_deref_mode_may_be(d, nir_var_mem_shared) &&
                d->deref_type == nir_deref_type_cast)
               return false;
            continue;
         }
         if (instr->type == nir_instr_type_tex) {
            if (!is_tex_memory_read(nir_instr_as_tex(instr)))
               continue;
            bool strictly_before_prod =
               (block->index < prod_blk_idx) ||
               (block == m->prod_block && instr->index < max_prod_store_idx);
            bool strictly_after_red = (block->index > last_step_blk_idx);
            if (strictly_before_prod)
               pre_reads = true;
            else if (strictly_after_red)
               post_reads = true;
            else
               return false;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_tile_or_unknown_shared(intr))
            return false;
         if (t->deref_mode &&
             (nir_is_shared_access(intr) ||
              (intr->intrinsic == nir_intrinsic_copy_deref &&
               is_shared_deref_instr(intr))))
            return false;

         if (is_step_instr(m, instr) || is_prod_store(m, intr))
            continue;

         bool is_deleted_bar = (intr == m->trailing_barrier);
         for (unsigned s = 0; s < m->num_steps; s++)
            is_deleted_bar |= (intr == m->step_barriers[s]);
         if (is_deleted_bar)
            continue;

         bool strictly_before_prod =
            (block->index < prod_blk_idx) ||
            (block == m->prod_block && instr->index < max_prod_store_idx);
         bool strictly_after_red = (block->index > last_step_blk_idx);

         if (intr->intrinsic == nir_intrinsic_barrier) {
            bool strictly_before_all_prods =
               (block->index < prod_blk_idx) ||
               (block == m->prod_block && instr->index < min_prod_store_idx);
            if (strictly_before_all_prods &&
                nir_block_dominates(block, m->prod_block) &&
                !block_in_loop(block) &&
                nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP) {
               /* A kept dominating workgroup barrier resets pre-reduction ordering. */
               pre_writes = false;
               pre_reads = false;
               if (nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
                   (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared) &&
                   nir_intrinsic_memory_semantics(intr) != 0)
                  other_shared_before = false;
            } else if ((nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared) &&
                       nir_intrinsic_memory_semantics(intr) != 0) {
               /* A non-shared memory fence (e.g. release/acquire around a
                * workgroup rendezvous) must not lose the rendezvous between
                * pre- and post-reduction non-shared ops or fences. */
               if (strictly_before_prod) {
                  pre_writes = true;
                  pre_reads = true;
               } else if (strictly_after_red) {
                  post_writes = true;
                  post_reads = true;
               } else {
                  return false;
               }
            }
            continue;
         }

         if (!is_any_shared_op(t, intr)) {
            if (strictly_before_prod)
               classify_non_shared(intr, &pre_writes, &pre_reads);
            else if (strictly_after_red)
               classify_non_shared(intr, &post_writes, &post_reads);
            else
               return false; /* unexpected side-effecting op inside reduction range */
            continue;
         }

         /* Shared load, store, or atomic outside the matched reduction. */
         struct shared_addr addr = {0};
         const bool is_atomic = is_shared_atomic_op(t, intr);
         nir_variable *other_var = NULL;
         bool parsed = false;
         uint32_t lo_b = 0, hi_b = UINT32_MAX;
         if (t->deref_mode) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            other_var = d ? nir_deref_instr_get_variable(d) : NULL;
            if (!is_atomic && parse_shared_deref_access(t, intr, &addr)) {
               parsed = true;
               lo_b = addr.base_bytes;
               uint64_t span = (uint64_t)(t->invocations - 1) * addr.tid_stride_bytes +
                               addr.access_bytes;
               hi_b = (lo_b + span > UINT32_MAX) ? UINT32_MAX : (uint32_t)(lo_b + span);
            }
         } else if (is_atomic) {
            parsed = parse_shared_atomic_range(t, intr, &lo_b, &hi_b);
         } else {
            parsed = parse_shared_access(shader, t, intr, &addr);
            if (parsed) {
               lo_b = addr.base_bytes;
               uint64_t span = (uint64_t)(t->invocations - 1) * addr.tid_stride_bytes +
                               addr.access_bytes;
               hi_b = (lo_b + span > UINT32_MAX) ? UINT32_MAX : (uint32_t)(lo_b + span);
            }
         }

         /* In prod_block, an access is before array k's producer store iff its
          * index is strictly less than that array's prod_store index. */
         if (block->index < prod_blk_idx || block == m->prod_block) {
            any_external_shared_access = true;
            bool contained_in_any = false;
            for (unsigned k = 0; k < m->num_arrays; k++) {
               if (t->deref_mode && other_var && other_var != m->arrays[k].var)
                  continue;
               uint32_t a0 = m->arrays[k].base_bytes;
               uint32_t a1 = a0 + 2 * m->start_stride * m->arrays[k].elem_bytes;
               if (!ranges_overlap(lo_b, hi_b, a0, a1))
                  continue;
               if (parsed && (!t->deref_mode || other_var == m->arrays[k].var) &&
                   lo_b >= a0 && hi_b <= a1)
                  contained_in_any = true;
               if (block == m->prod_block &&
                   instr->index > m->arrays[k].prod_store->instr.index)
                  return false;
            }
            if (!contained_in_any)
               other_shared_before = true;
            continue;
         }

         /* Not strictly before prod: must be strictly after reduction, OR
          * strictly disjoint from every reduced array! */
         for (unsigned k = 0; k < m->num_arrays; k++) {
            struct red_array *a = &m->arrays[k];
            if (t->deref_mode && other_var && other_var != a->var)
               continue;
            uint32_t a0 = a->base_bytes;
            uint32_t a1 = a0 + 2 * m->start_stride * a->elem_bytes;
            if (!ranges_overlap(lo_b, hi_b, a0, a1))
               continue;

            if (!strictly_after_red)
               return false;

            if (is_atomic)
               return false;

            if (is_shared_store_op(t, intr)) {
               /* A later write to A_k is only allowed if it doesn't precede a
                * reader we replace, and only after a barrier or overwrite. */
               written_after_red[k] = true;
               any_external_shared_access = true;
               continue;
            }

            if (m->folded_final_step) {
               if (!parsed || addr.tid_stride_bytes != 0 ||
                   addr.bit_size != 32 || written_after_red[k] ||
                   a->num_components != 1 || a->elem_bytes != 4 ||
                   !is_guarded_tid_eq0(t, instr) ||
                   !nir_block_dominates(export_block, block) ||
                   ranges_overlap(lo_b, hi_b, a0 + 8, a1))
                  return false;

               const uint32_t diff = a0 >= lo_b ? (a0 - lo_b) : (lo_b - a0);
               if (diff % 4 != 0)
                  return false;

               struct folded_load fl = {
                  .load = intr,
                  .base_bytes = addr.base_bytes,
                  .slot0_comp =
                     (lo_b <= a0 && hi_b >= a0 + 4) ? (int8_t)((a0 - lo_b) / 4) : -1,
                  .slot1_comp =
                     (lo_b <= a0 + 4 && hi_b >= a0 + 8) ? (int8_t)((a0 + 4 - lo_b) / 4) : -1,
               };
               if (fl.slot0_comp < 0 && fl.slot1_comp < 0)
                  return false;
               util_dynarray_append(&a->folded_loads, fl);
            } else {
               /* Shared load overlapping A_k after reduction: must be exact slot 0
                * (and not after any post-reduction write to A_k). */
               if (!parsed || addr.tid_stride_bytes != 0 ||
                   addr.var != a->var ||
                   addr.base_bytes != a->base_bytes ||
                   addr.access_bytes != a->elem_bytes ||
                   addr.num_components != a->num_components ||
                   written_after_red[k])
                  return false;

               /* Only rewrite a tid==0 reader to exported_vals[k] when the
                * reduction's export block dominates the reader (not e.g. in a
                * sibling else-branch or after an enclosing uniform-if merge). */
               if (is_guarded_tid_eq0(t, instr) &&
                   nir_block_dominates(export_block, block)) {
                  util_dynarray_append(&a->slot0_readers, intr);
               } else {
                  a->needs_slot0_store = true;
               }
            }
         }

         if (strictly_after_red) {
            bool contained_in_any = false;
            for (unsigned k = 0; k < m->num_arrays; k++) {
               if (t->deref_mode && other_var != m->arrays[k].var)
                  continue;
               uint32_t a0 = m->arrays[k].base_bytes;
               uint32_t a1 = a0 + 2 * m->start_stride * m->arrays[k].elem_bytes;
               if (parsed && lo_b >= a0 && hi_b <= a1)
                  contained_in_any = true;
            }
            if (!contained_in_any) {
               other_shared_after = true;
               any_external_shared_access = true;
            }
         }
      }
   }

   if (m->folded_final_step) {
      for (unsigned k = 0; k < m->num_arrays; k++) {
         if (!validate_folded_array_consumers(t, export_block, &m->arrays[k]))
            return false;
      }
   }

   for (unsigned k = 0; k < m->num_arrays; k++) {
      if (!written_after_red[k])
         continue;
      util_dynarray_foreach(&m->arrays[k].slot0_readers, nir_intrinsic_instr *, rptr) {
         if (block_in_loop((*rptr)->instr.block))
            return false;
      }
      util_dynarray_foreach(&m->arrays[k].folded_loads, struct folded_load, fl) {
         if (block_in_loop(fl->load->instr.block))
            return false;
      }
   }

   const bool multi_subgroup = m->start_stride >= 64;

   /* Multi-subgroup tree collapse (N = 128, 256, 512, 1024): collapse all
    * log2(N) halving steps to a single kept workgroup barrier (step_barriers[0]).
    * Associative-commutative integer arrays use a two-level subgroup-first
    * reduction (K = N/32 slots); strict floating-point arrays use an exact-tree
    * subgroup-0 collapse preserving IEEE evaluation order bit-for-bit. */
   if (multi_subgroup) {
      const unsigned num_subgroups = (2 * m->start_stride) / 32;
      for (unsigned s = 0; s < m->num_steps; s++) {
         const unsigned stride = m->start_stride >> s;
         if (stride >= 32 &&
             (nir_intrinsic_execution_scope(m->step_barriers[s]) < SCOPE_WORKGROUP ||
              nir_intrinsic_memory_scope(m->step_barriers[s]) < SCOPE_WORKGROUP))
            return false;
      }

      bool any_slot0_store = false;
      bool all_int_assoc[MAX_REDUCE_ARRAYS] = {false};
      unsigned addr_bits[MAX_REDUCE_ARRAYS] = {0};
      bool has_int_array = false;
      bool has_float_array = false;
      unsigned exact_tree_loads = 0;

      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         any_slot0_store |= a->needs_slot0_store;
         if (!t->deref_mode && shader->info.shared_element_index_agx &&
             (a->base_bytes % 4 != 0 || a->elem_bytes % 4 != 0))
            return false;
         addr_bits[k] = t->deref_mode
                           ? 32
                           : (shader->info.shared_element_index_agx
                                 ? 16
                                 : a->prod_store->src[1].ssa->bit_size);
         bool int_all = true;
         for (unsigned c = 0; c < a->num_components; c++)
            int_all &= a->is_int_assoc[c];
         all_int_assoc[k] = int_all;
         if (int_all) {
            has_int_array = true;
         } else {
            has_float_array = true;
            exact_tree_loads += m->prod_if ? num_subgroups : (num_subgroups - 1);
         }
      }

      if (!t->allow_shuffle && has_float_array)
         return false;

      if (exact_tree_loads > MAX_EXACT_TREE_LOADS)
         return false;

      if (any_slot0_store &&
          (!m->trailing_barrier ||
           nir_intrinsic_execution_scope(m->trailing_barrier) < SCOPE_WORKGROUP ||
           nir_intrinsic_memory_scope(m->trailing_barrier) < SCOPE_WORKGROUP))
         return false;

      /* Keep step_barriers[0] as the single cross-subgroup workgroup barrier
       * and strengthen it with the union of every deleted barrier's scope and
       * semantics. */
      nir_intrinsic_instr *kept_bar = m->step_barriers[0];
      mesa_scope kept_exec = max_step_exec_scope;
      mesa_scope kept_mem = max_step_mem_scope;
      unsigned kept_sem = combined_step_semantics;
      nir_variable_mode kept_modes = 0;
      for (unsigned s = 0; s < m->num_steps; s++)
         kept_modes |= nir_intrinsic_memory_modes(m->step_barriers[s]);
      if (m->trailing_barrier && !any_slot0_store) {
         kept_exec = MAX2(kept_exec, nir_intrinsic_execution_scope(m->trailing_barrier));
         kept_mem = MAX2(kept_mem, nir_intrinsic_memory_scope(m->trailing_barrier));
         kept_sem |= nir_intrinsic_memory_semantics(m->trailing_barrier);
         kept_modes |= nir_intrinsic_memory_modes(m->trailing_barrier);
      }
      nir_intrinsic_set_execution_scope(kept_bar, kept_exec);
      nir_intrinsic_set_memory_scope(kept_bar, kept_mem);
      nir_intrinsic_set_memory_semantics(kept_bar, kept_sem);
      nir_intrinsic_set_memory_modes(kept_bar, kept_modes);

      /* Producer side: reduce integer arrays per subgroup and store only
       * subgroup_id slots from lane 0 of each subgroup; keep float prod_stores
       * intact so subgroup 0 can form the exact cross-subgroup tree. */
      nir_builder b = nir_builder_at(nir_after_block(m->prod_block));
      nir_def *partial_vals[MAX_REDUCE_ARRAYS] = {NULL};
      for (unsigned k = 0; k < m->num_arrays; k++) {
         if (!all_int_assoc[k])
            continue;
         struct red_array *a = &m->arrays[k];
         b.cursor = nir_before_instr(&a->prod_store->instr);
         nir_def *pcomps[4] = {NULL};
         for (unsigned c = 0; c < a->num_components; c++) {
            pcomps[c] = nir_reduce(&b, nir_channel(&b, a->init_val, c),
                                   .reduction_op = a->op[c], .cluster_size = 0);
         }
         partial_vals[k] = a->num_components == 1
                              ? pcomps[0]
                              : nir_vec(&b, pcomps, a->num_components);
      }

      if (has_int_array) {
         b.cursor = m->prod_if ? nir_after_block(m->prod_block)
                               : nir_before_instr(&kept_bar->instr);
         nir_push_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
         nir_def *sg_id = nir_load_subgroup_id(&b);
         for (unsigned k = 0; k < m->num_arrays; k++) {
            if (!all_int_assoc[k])
               continue;
            emit_shared_store_slot(&b, shader, t, &m->arrays[k], sg_id,
                                   partial_vals[k], addr_bits[k]);
         }
         nir_pop_if(&b, NULL);
      }

      /* Post-barrier side: subgroup 0 reduces the K cross-subgroup slots and
       * completes the intra-subgroup tail in registers. */
      b.cursor = nir_after_instr(&kept_bar->instr);
      nir_def *tid = emit_tid(&b, t);
      nir_def *u32 = nir_undef(&b, 1, 32);
      const unsigned outer_bound = has_float_array ? 32 : num_subgroups;
      nir_if *sg0_if = nir_push_if(&b, nir_ult_imm(&b, tid, outer_bound));

      nir_def *reduced_comps[MAX_REDUCE_ARRAYS][4] = {{NULL}};
      for (unsigned k = 0; k < m->num_arrays; k++) {
         if (all_int_assoc[k])
            continue;
         struct red_array *a = &m->arrays[k];
         nir_def *tree = emit_exact_tree_vec(&b, shader, t, a, tid,
                                             addr_bits[k], m->prod_if == NULL,
                                             0, 1, num_subgroups);
         for (unsigned c = 0; c < a->num_components; c++) {
            nir_def *acc = nir_channel(&b, tree, c);
            for (unsigned stride = 16; stride >= 1; stride >>= 1) {
               nir_def *other = nir_shuffle_xor(&b, acc, nir_imm_int(&b, stride));
               b.fp_math_ctrl = a->fp_math_ctrl[c];
               acc = nir_build_alu2(&b, a->op[c],
                                    a->lhs_is_self[c] ? acc : other,
                                    a->lhs_is_self[c] ? other : acc);
               b.fp_math_ctrl = 0;
            }
            reduced_comps[k][c] = acc;
         }
      }

      if (has_int_array) {
         const bool nest_k = has_float_array && num_subgroups < 32;
         nir_if *k_if = nest_k ? nir_push_if(&b, nir_ult_imm(&b, tid, num_subgroups))
                               : NULL;
         nir_def *k_reduced[MAX_REDUCE_ARRAYS][4] = {{NULL}};
         for (unsigned k = 0; k < m->num_arrays; k++) {
            if (!all_int_assoc[k])
               continue;
            struct red_array *a = &m->arrays[k];
            nir_def *loaded =
               emit_shared_load_slot(&b, shader, t, a, tid, addr_bits[k]);
            for (unsigned c = 0; c < a->num_components; c++) {
               k_reduced[k][c] = nir_reduce(&b, nir_channel(&b, loaded, c),
                                            .reduction_op = a->op[c],
                                            .cluster_size = 0);
            }
         }
         if (nest_k) {
            nir_pop_if(&b, k_if);
            for (unsigned k = 0; k < m->num_arrays; k++) {
               if (!all_int_assoc[k])
                  continue;
               for (unsigned c = 0; c < m->arrays[k].num_components; c++)
                  reduced_comps[k][c] = nir_if_phi(&b, k_reduced[k][c], u32);
            }
         } else {
            for (unsigned k = 0; k < m->num_arrays; k++) {
               if (!all_int_assoc[k])
                  continue;
               for (unsigned c = 0; c < m->arrays[k].num_components; c++)
                  reduced_comps[k][c] = k_reduced[k][c];
            }
         }
      }

      nir_pop_if(&b, sg0_if);

      nir_def *phi_defs[MAX_REDUCE_ARRAYS][4] = {{NULL}};
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         for (unsigned c = 0; c < a->num_components; c++)
            phi_defs[k][c] = nir_if_phi(&b, reduced_comps[k][c], u32);
      }

      nir_def *exported_vals[MAX_REDUCE_ARRAYS] = {NULL};
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         exported_vals[k] = a->num_components == 1
                               ? phi_defs[k][0]
                               : nir_vec(&b, phi_defs[k], a->num_components);
      }

      if (any_slot0_store) {
         b.cursor = nir_before_instr(&m->trailing_barrier->instr);
         nir_def *tid_s0 = emit_tid(&b, t);
         nir_push_if(&b, nir_ieq_imm(&b, tid_s0, 0));
         for (unsigned k = 0; k < m->num_arrays; k++) {
            struct red_array *a = &m->arrays[k];
            if (!a->needs_slot0_store)
               continue;
            if (t->deref_mode) {
               nir_deref_instr *var_d = nir_build_deref_var(&b, a->var);
               nir_deref_instr *elem_d =
                  nir_build_deref_array_imm(&b, var_d,
                                            a->base_bytes / a->elem_bytes);
               nir_store_deref(&b, elem_d, exported_vals[k],
                               BITFIELD_MASK(a->num_components));
            } else {
               nir_def *idx = shader->info.shared_element_index_agx
                                 ? nir_imm_intN_t(&b, a->base_bytes / 4, 16)
                                 : (addr_bits[k] == 16
                                       ? nir_imm_intN_t(&b, a->base_bytes, 16)
                                       : nir_imm_int(&b, a->base_bytes));
               nir_store_shared(&b, exported_vals[k], idx,
                                .base = 0,
                                .write_mask = BITFIELD_MASK(a->num_components),
                                .align_mul = 1);
            }
         }
         nir_pop_if(&b, NULL);
      }

      if (m->folded_final_step) {
         struct util_dynarray touched_loads;
         util_dynarray_init(&touched_loads, NULL);
         for (unsigned k = 0; k < m->num_arrays; k++) {
            struct red_array *a = &m->arrays[k];
            util_dynarray_foreach(&a->folded_consumers, nir_alu_instr *, cptr) {
               nir_alu_instr *consumer = *cptr;
               nir_def_rewrite_uses(&consumer->def, exported_vals[k]);
               nir_instr_remove(&consumer->instr);
            }
            util_dynarray_foreach(&a->folded_loads, struct folded_load, fl) {
               bool dup = false;
               util_dynarray_foreach(&touched_loads, struct folded_load, existing) {
                  if (existing->load == fl->load)
                     dup = true;
               }
               if (!dup)
                  util_dynarray_append(&touched_loads, *fl);
            }
         }
         util_dynarray_foreach(&touched_loads, struct folded_load, fl)
            shrink_or_remove_folded_load(shader, fl->load, fl->base_bytes);
         util_dynarray_fini(&touched_loads);
      } else {
         for (unsigned k = 0; k < m->num_arrays; k++) {
            struct red_array *a = &m->arrays[k];
            util_dynarray_foreach(&a->slot0_readers, nir_intrinsic_instr *, rptr) {
               nir_intrinsic_instr *reader = *rptr;
               nir_def_rewrite_uses(&reader->def, exported_vals[k]);
               nir_instr_remove(&reader->instr);
            }
         }
      }

      for (unsigned k = 0; k < m->num_arrays; k++) {
         if (all_int_assoc[k])
            nir_instr_remove(&m->arrays[k].prod_store->instr);
      }
      for (unsigned s = 0; s < m->num_steps; s++) {
         if (m->step_barriers[s] != kept_bar)
            nir_instr_remove(&m->step_barriers[s]->instr);
         nir_cf_node_remove(&m->step_ifs[s]->cf_node);
      }
      if (m->trailing_barrier && !any_slot0_store)
         nir_instr_remove(&m->trailing_barrier->instr);

      /* When no other shared memory traffic exists in the shader, tighten
       * shared_size to the reduced footprint (e.g. K slots instead of N for
       * hierarchical integer reductions) to improve threadgroup occupancy. */
      if (!t->deref_mode && !any_external_shared_access) {
         uint32_t max_end = 0;
         for (unsigned k = 0; k < m->num_arrays; k++) {
            const struct red_array *a = &m->arrays[k];
            const unsigned slots = all_int_assoc[k] ? num_subgroups
                                                    : (2 * m->start_stride);
            const uint32_t end = a->base_bytes + slots * a->elem_bytes;
            if (end > max_end)
               max_end = end;
         }
         const uint32_t aligned = align(max_end, 16);
         if (aligned < shader->info.shared_size)
            shader->info.shared_size = aligned;
      }

      return true;
   }

   /* If disjoint shared accesses occur both before and after the reduction,
    * deleting all step barriers would drop the synchronization between them.
    * Keep either a strong-enough trailing barrier or one step barrier covering
    * the strongest scope/semantics among the deleted step barriers. */
   nir_intrinsic_instr *strongest_step_bar = NULL;
   for (unsigned s = 0; s < m->num_steps; s++) {
      nir_intrinsic_instr *sb = m->step_barriers[s];
      if (nir_intrinsic_execution_scope(sb) >= max_step_exec_scope &&
          nir_intrinsic_memory_scope(sb) >= max_step_mem_scope &&
          (nir_intrinsic_memory_semantics(sb) & combined_step_semantics) ==
             combined_step_semantics) {
         strongest_step_bar = sb;
         break;
      }
   }

   const bool trailing_covers_steps =
      m->trailing_barrier &&
      nir_intrinsic_execution_scope(m->trailing_barrier) >= max_step_exec_scope &&
      nir_intrinsic_memory_scope(m->trailing_barrier) >= max_step_mem_scope &&
      (nir_intrinsic_memory_semantics(m->trailing_barrier) &
       combined_step_semantics) == combined_step_semantics;

   const bool need_other_shared_barrier =
      other_shared_before && other_shared_after;
   nir_intrinsic_instr *kept_step_bar = NULL;
   if (need_other_shared_barrier && !trailing_covers_steps) {
      if (!strongest_step_bar)
         return false;
      kept_step_bar = strongest_step_bar;
   }

   bool any_slot0_store = false;
   for (unsigned k = 0; k < m->num_arrays; k++)
      any_slot0_store |= m->arrays[k].needs_slot0_store;

   /* If a non-tid==0 lane reads slot 0, we need a trailing barrier after
    * storing slot 0 (unless one already exists). */
   if (any_slot0_store && !m->trailing_barrier)
      return false;

   /* Non-shared ordering check for multi-subgroup workgroups when we would
    * remove a workgroup-scope barrier without another kept WG barrier between
    * pre and post non-shared memory accesses. When a trailing workgroup-scope
    * barrier is already being kept for slot-0 publication or disjoint shared
    * traffic, it preserves the workgroup rendezvous between all pre and post
    * non-shared ops. */
   const bool non_shared_ordered =
      (pre_writes && (post_writes || post_reads)) ||
      (post_writes && pre_reads);
   const bool trailing_is_wg =
      m->trailing_barrier &&
      nir_intrinsic_execution_scope(m->trailing_barrier) == SCOPE_WORKGROUP;
   if (t->invocations > 32 && any_deleted_wg_barrier && non_shared_ordered &&
       !(trailing_is_wg && (any_slot0_store || need_other_shared_barrier)))
      return false;

   /* Emit the subgroup reductions at the producer block (right before the first
    * producer store, or right after the last init_val). */
   nir_builder b = nir_builder_at(nir_after_block(m->prod_block));
   nir_def *reduced_vals[MAX_REDUCE_ARRAYS] = {NULL};
   nir_def *reduced_comps[MAX_REDUCE_ARRAYS][4] = {{NULL}};

   const bool full_subgroup_active =
      (m->start_stride == 16) || (t->invocations == 2 * m->start_stride);

   if (!t->allow_shuffle) {
      if (!full_subgroup_active)
         return false;
      for (unsigned k = 0; k < m->num_arrays; k++) {
         for (unsigned c = 0; c < m->arrays[k].num_components; c++) {
            if (!m->arrays[k].is_int_assoc[c])
               return false;
         }
      }
   }

   for (unsigned k = 0; k < m->num_arrays; k++) {
      struct red_array *a = &m->arrays[k];
      b.cursor = nir_before_instr(&a->prod_store->instr);
      for (unsigned c = 0; c < a->num_components; c++) {
         nir_def *val = nir_channel(&b, a->init_val, c);
         nir_def *acc = val;
         if (a->is_int_assoc[c] && full_subgroup_active) {
            acc = nir_reduce(&b, val, .reduction_op = a->op[c], .cluster_size = 0);
         } else {
            for (unsigned stride = m->start_stride; stride >= 1; stride >>= 1) {
               nir_def *other = nir_shuffle_xor(&b, acc, nir_imm_int(&b, stride));
               b.fp_math_ctrl = a->fp_math_ctrl[c];
               acc = nir_build_alu2(&b, a->op[c],
                                    a->lhs_is_self[c] ? acc : other,
                                    a->lhs_is_self[c] ? other : acc);
               b.fp_math_ctrl = 0;
            }
         }
         reduced_comps[k][c] = acc;
      }
      if (a->num_components == 1)
         reduced_vals[k] = reduced_comps[k][0];
      else
         reduced_vals[k] = nir_vec(&b, reduced_comps[k], a->num_components);
   }

   /* If producer was inside if (tid < 2*S), thread scalar phis to the merge block. */
   nir_def *exported_vals[MAX_REDUCE_ARRAYS] = {NULL};
   if (m->prod_if) {
      nir_block *then_blk = m->prod_block;
      nir_block *else_blk = nir_if_first_else_block(m->prod_if);
      nir_block *merge_blk = nir_cf_node_as_block(nir_cf_node_next(&m->prod_if->cf_node));

      nir_builder b_else = nir_builder_at(nir_after_block(else_blk));

      nir_def *phi_defs[MAX_REDUCE_ARRAYS][4] = {{NULL}};
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         for (unsigned c = 0; c < a->num_components; c++) {
            nir_phi_instr *phi = nir_phi_instr_create(shader);
            nir_def_init(&phi->instr, &phi->def, 1, 32);
            nir_phi_instr_add_src(phi, then_blk, reduced_comps[k][c]);
            nir_phi_instr_add_src(phi, else_blk, nir_undef(&b_else, 1, 32));
            nir_instr_insert(nir_before_block(merge_blk), &phi->instr);
            phi_defs[k][c] = &phi->def;
         }
      }

      nir_builder b_merge = nir_builder_at(nir_after_phis(merge_blk));
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         if (a->num_components == 1)
            exported_vals[k] = phi_defs[k][0];
         else
            exported_vals[k] = nir_vec(&b_merge, phi_defs[k], a->num_components);
      }
   } else {
      for (unsigned k = 0; k < m->num_arrays; k++)
         exported_vals[k] = reduced_vals[k];
   }

   /* If any array needs slot 0 stored for non-tid==0 readers, emit
    * if (tid == 0) { store_shared/store_deref(exported_vals[k], slot0); } right
    * before the trailing barrier. */
   if (any_slot0_store) {
      b.cursor = nir_before_instr(&m->trailing_barrier->instr);
      nir_def *tid = emit_tid(&b, t);
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         if (!a->needs_slot0_store)
            continue;
         if (t->deref_mode) {
            nir_deref_instr *var_d = nir_build_deref_var(&b, a->var);
            nir_deref_instr *elem_d =
               nir_build_deref_array_imm(&b, var_d,
                                         a->base_bytes / a->elem_bytes);
            nir_store_deref(&b, elem_d, exported_vals[k],
                            BITFIELD_MASK(a->num_components));
         } else {
            nir_def *idx = shader->info.shared_element_index_agx
                              ? nir_imm_intN_t(&b, a->base_bytes / 4, 16)
                              : nir_imm_int(&b, a->base_bytes);
            /* The vector width does not establish alignment of the offset. */
            nir_store_shared(&b, exported_vals[k], idx,
                             .base = 0,
                             .write_mask = BITFIELD_MASK(a->num_components),
                             .align_mul = 1);
         }
      }
      nir_pop_if(&b, NULL);
   }

   /* Rewrite tid==0 slot-0 readers (or folded stride-1 consumers) directly to
    * the SSA reduced values. */
   if (m->folded_final_step) {
      struct util_dynarray touched_loads;
      util_dynarray_init(&touched_loads, NULL);
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         util_dynarray_foreach(&a->folded_consumers, nir_alu_instr *, cptr) {
            nir_alu_instr *consumer = *cptr;
            nir_def_rewrite_uses(&consumer->def, exported_vals[k]);
            nir_instr_remove(&consumer->instr);
         }
         util_dynarray_foreach(&a->folded_loads, struct folded_load, fl) {
            bool dup = false;
            util_dynarray_foreach(&touched_loads, struct folded_load, existing) {
               if (existing->load == fl->load)
                  dup = true;
            }
            if (!dup)
               util_dynarray_append(&touched_loads, *fl);
         }
      }
      util_dynarray_foreach(&touched_loads, struct folded_load, fl)
         shrink_or_remove_folded_load(shader, fl->load, fl->base_bytes);
      util_dynarray_fini(&touched_loads);
   } else {
      for (unsigned k = 0; k < m->num_arrays; k++) {
         struct red_array *a = &m->arrays[k];
         util_dynarray_foreach(&a->slot0_readers, nir_intrinsic_instr *, rptr) {
            nir_intrinsic_instr *reader = *rptr;
            nir_def_rewrite_uses(&reader->def, exported_vals[k]);
            nir_instr_remove(&reader->instr);
         }
      }
   }

   /* Remove producer stores, step ifs, and intermediate barriers. */
   for (unsigned k = 0; k < m->num_arrays; k++)
      nir_instr_remove(&m->arrays[k].prod_store->instr);

   for (unsigned s = 0; s < m->num_steps; s++) {
      if (m->step_barriers[s] != kept_step_bar)
         nir_instr_remove(&m->step_barriers[s]->instr);
      nir_cf_node_remove(&m->step_ifs[s]->cf_node);
   }

   /* Remove trailing barrier if no slot-0 store was emitted and no other shared
    * or non-shared traffic needs it. */
   if (m->trailing_barrier && !any_slot0_store &&
       !(need_other_shared_barrier && !kept_step_bar) &&
       !(t->invocations > 32 &&
         nir_intrinsic_execution_scope(m->trailing_barrier) == SCOPE_WORKGROUP &&
         non_shared_ordered)) {
      nir_instr_remove(&m->trailing_barrier->instr);
   }

   return true;
}

static bool
try_match_in_cf_list(nir_shader *shader, nir_function_impl *impl,
                     const struct tid_info *t, struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Only recurse into convergent ifs so all lanes of subgroup 0 enter. */
         if (!nir_src_is_divergent(&nif->condition)) {
            if (try_match_in_cf_list(shader, impl, t, &nif->then_list) ||
                try_match_in_cf_list(shader, impl, t, &nif->else_list))
               return true;
         }
      }

      /* Candidate producer: either a block (unconditional, wg == 2*S) or
       * an if (tid < 2*S) with empty else. */
      nir_block *prod_block = NULL;
      nir_if *prod_if = NULL;
      uint32_t prod_bound = t->invocations;

      if (node->type == nir_cf_node_block) {
         prod_block = nir_cf_node_as_block(node);
         if (nir_block_ends_in_jump(prod_block))
            continue;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!match_prod_if_empty_else(t, nif, &prod_block))
            continue;
         if (!cond_exact_tid_lt(t, nir_get_scalar(nif->condition.ssa, 0), true,
                                6, &prod_bound))
            continue;
         if (prod_bound < 2 || prod_bound > MAX_REDUCE_BOUND ||
             prod_bound == 64 ||
             prod_bound > t->invocations ||
             !util_is_power_of_two_nonzero(prod_bound))
            continue;
         prod_if = nif;
      } else {
         continue;
      }

      /* Collect producer store candidates in prod_block. */
      struct red_match m = {
         .prod_block = prod_block,
         .prod_if = prod_if,
      };
      bool ok = true;
      nir_foreach_instr(instr, prod_block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_shared_store_op(t, intr))
            continue;
         struct shared_addr saddr;
         if (!parse_shared_access(shader, t, intr, &saddr))
            continue;
         if (saddr.tid_stride_bytes != saddr.access_bytes)
            continue;
         if (m.num_arrays == MAX_REDUCE_ARRAYS) {
            ok = false;
            break;
         }
         /* Reject duplicate base in producer block. */
         bool dup = false;
         for (unsigned k = 0; k < m.num_arrays; k++) {
            if (m.arrays[k].var == saddr.var &&
                m.arrays[k].base_bytes == saddr.base_bytes)
               dup = true;
         }
         if (dup)
            continue;

         struct red_array *a = &m.arrays[m.num_arrays++];
         *a = (struct red_array){
            .var = saddr.var,
            .base_bytes = saddr.base_bytes,
            .elem_bytes = saddr.access_bytes,
            .num_components = saddr.num_components,
            .prod_store = intr,
            .init_val = t->deref_mode ? intr->src[1].ssa : intr->src[0].ssa,
         };
         util_dynarray_init(&a->slot0_readers, NULL);
         util_dynarray_init(&a->folded_loads, NULL);
         util_dynarray_init(&a->folded_consumers, NULL);
      }

      if (!ok || m.num_arrays == 0) {
         for (unsigned k = 0; k < m.num_arrays; k++) {
            util_dynarray_fini(&m.arrays[k].slot0_readers);
            util_dynarray_fini(&m.arrays[k].folded_loads);
            util_dynarray_fini(&m.arrays[k].folded_consumers);
         }
         continue;
      }

      /* First step immediately follows producer: barrier block + if (tid < S). */
      nir_cf_node *cur = nir_cf_node_next(node);
      nir_intrinsic_instr *first_bar = NULL;
      if (prod_if) {
         if (!cur || cur->type != nir_cf_node_block ||
             !block_has_single_shared_barrier(t, nir_cf_node_as_block(cur),
                                              &first_bar))
            goto cleanup_fail;
         cur = nir_cf_node_next(cur);
      } else {
         /* Unconditional producer: barrier is in prod_block AFTER all prod_stores. */
         bool seen_all = false;
         unsigned seen_stores = 0;
         nir_foreach_instr(instr, prod_block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_prod_store(&m, intr)) {
               seen_stores++;
               if (seen_stores == m.num_arrays)
                  seen_all = true;
               continue;
            }
            if (seen_all) {
               if (is_step_shared_barrier(intr) && !first_bar) {
                  first_bar = intr;
               } else if (is_any_shared_op(t, intr) ||
                          is_tile_or_unknown_shared(intr) ||
                          is_step_shared_barrier(intr) ||
                          !(nir_intrinsic_infos[intr->intrinsic].flags &
                            NIR_INTRINSIC_CAN_ELIMINATE)) {
                  first_bar = NULL;
                  break;
               }
            }
         }
         if (!first_bar)
            goto cleanup_fail;
      }

      if (!cur || cur->type != nir_cf_node_if)
         goto cleanup_fail;
      nir_if *first_if = nir_cf_node_as_if(cur);
      nir_block *first_then = NULL;
      uint32_t start_stride = 0;
      if (!is_single_block_empty_else(first_if, &first_then) ||
          !cond_exact_tid_lt(t, nir_get_scalar(first_if->condition.ssa, 0), true,
                             6, &start_stride))
         goto cleanup_fail;

      if (start_stride < 1 || start_stride > MAX_REDUCE_BOUND / 2 ||
          start_stride == 32 ||
          !util_is_power_of_two_nonzero(start_stride) ||
          2 * start_stride != prod_bound)
         goto cleanup_fail;

      /* Verify pairwise disjointness of [base_k, base_k + 2*S*elem_bytes). */
      for (unsigned i = 0; i < m.num_arrays; i++) {
         uint64_t end_i = (uint64_t)m.arrays[i].base_bytes +
                          2ull * start_stride * m.arrays[i].elem_bytes;
         uint64_t limit_i =
            t->deref_mode
               ? (uint64_t)glsl_get_length(m.arrays[i].var->type) *
                    m.arrays[i].elem_bytes
               : shader->info.shared_size;
         if (end_i > limit_i)
            goto cleanup_fail;
         for (unsigned j = i + 1; j < m.num_arrays; j++) {
            if (m.arrays[i].var != m.arrays[j].var)
               continue;
            uint64_t end_j = (uint64_t)m.arrays[j].base_bytes +
                             2ull * start_stride * m.arrays[j].elem_bytes;
            if (ranges_overlap(m.arrays[i].base_bytes, (uint32_t)end_i,
                               m.arrays[j].base_bytes, (uint32_t)end_j))
               goto cleanup_fail;
         }
      }

      m.start_stride = start_stride;
      m.num_steps = 0;

      /* Match all halving steps: S, S/2, ..., 1 (or stop at 2 when the final
       * stride == 1 pair reduction is folded directly into a tid == 0
       * consumer block). */
      unsigned stride = start_stride;
      nir_intrinsic_instr *step_bar = first_bar;
      nir_cf_node *step_node = cur;
      bool matched_all = true;
      while (true) {
         if (!step_node || step_node->type != nir_cf_node_if ||
             m.num_steps >= MAX_REDUCE_STEPS) {
            if (!t->deref_mode && stride == 1 && m.num_steps > 0) {
               m.folded_final_step = true;
               break;
            }
            matched_all = false;
            break;
         }
         nir_if *sif = nir_cf_node_as_if(step_node);
         nir_block *sthen = NULL;
         uint32_t sbound = 0;
         nir_block *smerge =
            nir_cf_node_as_block(nir_cf_node_next(&sif->cf_node));
         nir_instr *smerge_first = nir_block_first_instr(smerge);
         if ((smerge_first && smerge_first->type == nir_instr_type_phi) ||
             !is_single_block_empty_else(sif, &sthen) ||
             !cond_exact_tid_lt(t, nir_get_scalar(sif->condition.ssa, 0), true,
                                6, &sbound) ||
             sbound != stride ||
             !match_step_block(shader, t, sthen, stride, &m)) {
            if (!t->deref_mode && stride == 1 && m.num_steps > 0) {
               m.folded_final_step = true;
               break;
            }
            matched_all = false;
            break;
         }

         m.step_barriers[m.num_steps] = step_bar;
         m.step_ifs[m.num_steps] = sif;
         m.num_steps++;

         if (stride == 1)
            break;

         stride >>= 1;
         nir_cf_node *bar_node = nir_cf_node_next(step_node);
         if (!bar_node || bar_node->type != nir_cf_node_block ||
             !block_has_single_shared_barrier(t, nir_cf_node_as_block(bar_node),
                                              &step_bar)) {
            if (!t->deref_mode && stride == 1 && m.num_steps > 0) {
               m.folded_final_step = true;
               break;
            }
            matched_all = false;
            break;
         }
         step_node = nir_cf_node_next(bar_node);
      }

      if (matched_all && audit_and_lower_reduction(shader, impl, t, &m)) {
         for (unsigned k = 0; k < m.num_arrays; k++) {
            util_dynarray_fini(&m.arrays[k].slot0_readers);
            util_dynarray_fini(&m.arrays[k].folded_loads);
            util_dynarray_fini(&m.arrays[k].folded_consumers);
         }
         return true;
      }

   cleanup_fail:
      for (unsigned k = 0; k < m.num_arrays; k++) {
         util_dynarray_fini(&m.arrays[k].slot0_readers);
         util_dynarray_fini(&m.arrays[k].folded_loads);
         util_dynarray_fini(&m.arrays[k].folded_consumers);
      }
   }

   return false;
}

/*
 * Flat reductions: every lane stores one value to its own slot, and after a
 * barrier a single lane combines all of the slots.
 *
 *    shared[tid] = val;
 *    barrier();
 *    if (tid == lane)
 *       total = shared[0] op shared[1] op ... op shared[N - 1];
 *
 * An associative and commutative op can combine the values of a subgroup before
 * they reach shared memory:
 *
 *    partial = reduce(op, val);
 *    if (subgroup_invocation == 0)
 *       shared[subgroup_id] = partial;
 *    barrier();
 *    if (tid == lane)
 *       total = shared[0] op ... op shared[N / 32 - 1];
 *
 * With a single subgroup, partial is the total. Only wrapping 32-bit integer
 * operations qualify: reordering a float reduction changes its rounding, and
 * for minimum and maximum which zero or NaN it returns.
 */
#define FLAT_MIN_INVOCATIONS 4

enum flat_node_kind {
   FLAT_NONE = 0,
   FLAT_LOAD, /* loads one or more slots */
   FLAT_MOV,  /* copies one channel of another node */
   FLAT_OP,   /* combines other nodes, or a node and the lane's own value */
};

/* An instruction of the block that combines the slots. */
struct flat_node {
   nir_instr *instr;
   uint16_t slot; /* FLAT_LOAD: slot of the first channel */
   uint8_t kind;
   uint8_t weight; /* times the total includes this node; 2 means several */
};

struct flat_reduce {
   nir_intrinsic_instr *store;
   nir_intrinsic_instr *barrier;
   nir_block *block; /* combines the slots; only `lane` runs it */
   uint32_t lane;
   uint32_t lo, hi; /* the slots, in bytes */
   nir_op op;
   unsigned num_nodes;
   struct flat_node *nodes;
   nir_def *total;
};

/* Number the instructions of a block from zero, to index arrays by them. */
static unsigned
index_block_instrs(nir_block *block)
{
   unsigned count = 0;
   nir_foreach_instr(instr, block)
      instr->index = count++;

   block->impl->valid_metadata &= ~nir_metadata_instr_index;
   return count;
}

/* The bytes any lane may access: all of them for an unknown address. */
static void
shared_access_range(const nir_shader *shader, const struct tid_info *t,
                    const nir_intrinsic_instr *intr, uint32_t *lo, uint32_t *hi)
{
   *lo = 0;
   *hi = UINT32_MAX;
   if (parse_shared_atomic_range(t, intr, lo, hi))
      return;

   /* An earlier flat reduction indexes its partial results by subgroup. */
   const struct tid_info by_subgroup = {
      .subgroup_id = true,
      .invocations = DIV_ROUND_UP(t->invocations, 32),
   };
   struct shared_addr addr;
   const struct tid_info *used = t;
   if (!parse_shared_access(shader, t, intr, &addr)) {
      used = &by_subgroup;
      if (!parse_shared_access(shader, used, intr, &addr))
         return;
   }
   *lo = addr.base_bytes;
   *hi = addr.base_bytes + (used->invocations - 1) * addr.tid_stride_bytes +
         addr.access_bytes;
}

static struct flat_node *
flat_src_node(const struct flat_reduce *r, nir_scalar src)
{
   nir_instr *instr = nir_def_instr(src.def);
   if (instr->block != r->block || r->nodes[instr->index].kind == FLAT_NONE)
      return NULL;
   return &r->nodes[instr->index];
}

/* The lane that combines the slots may use the value it stored directly. */
static bool
flat_src_is_own_value(const struct flat_reduce *r, nir_scalar src)
{
   return nir_scalar_equal(nir_scalar_chase_movs(src),
                           nir_scalar_resolved(r->store->src[0].ssa, 0));
}

/* False if the load reads the slots in a way the reduction cannot replace. */
static bool
classify_flat_load(const nir_shader *shader, const struct tid_info *t,
                   const struct flat_reduce *r, struct flat_node *node)
{
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(node->instr);
   uint32_t lo, hi;
   shared_access_range(shader, t, load, &lo, &hi);
   if (!ranges_overlap(lo, hi, r->lo, r->hi))
      return true;

   struct shared_addr addr;
   if (!parse_shared_access(shader, t, load, &addr) || addr.tid_stride_bytes ||
       lo < r->lo || hi > r->hi || (lo - r->lo) % 4)
      return false;

   node->kind = FLAT_LOAD;
   node->slot = (lo - r->lo) / 4;
   return true;
}

static void
classify_flat_alu(struct flat_reduce *r, struct flat_node *node)
{
   nir_alu_instr *alu = nir_instr_as_alu(node->instr);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return;

   const nir_scalar def = nir_get_scalar(&alu->def, 0);
   if (alu->op == nir_op_mov) {
      if (flat_src_node(r, nir_scalar_chase_alu_src(def, 0)))
         node->kind = FLAT_MOV;
      return;
   }

   bool is_int_assoc = false;
   if (!is_supported_reduce_op(alu->op, &is_int_assoc) || !is_int_assoc ||
       (r->op != nir_num_opcodes && r->op != alu->op))
      return;

   bool uses_node = false;
   for (unsigned s = 0; s < 2; s++) {
      const nir_scalar src = nir_scalar_chase_alu_src(def, s);
      if (flat_src_node(r, src))
         uses_node = true;
      else if (!flat_src_is_own_value(r, src))
         return;
   }
   if (uses_node) {
      r->op = alu->op;
      node->kind = FLAT_OP;
   }
}

/* Find the only node with a use outside the reduction. It must not be a load:
 * a slot read for anything else has to stay. */
static struct flat_node *
find_flat_total(const struct flat_reduce *r)
{
   struct flat_node *total = NULL;
   for (unsigned i = 0; i < r->num_nodes; i++) {
      struct flat_node *node = &r->nodes[i];
      if (node->kind == FLAT_NONE)
         continue;

      bool escapes = false;
      nir_foreach_use_including_if(use, nir_instr_def(node->instr)) {
         if (nir_src_is_if(use)) {
            escapes = true;
            break;
         }
         const nir_instr *user = nir_src_use_instr(use);
         if (user->block != r->block || r->nodes[user->index].kind < FLAT_MOV) {
            escapes = true;
            break;
         }
      }
      if (!escapes)
         continue;
      if (total || node->kind == FLAT_LOAD)
         return NULL;
      total = node;
   }
   return total;
}

static bool
is_idempotent_reduce_op(nir_op op)
{
   return op != nir_op_iadd && op != nir_op_ixor;
}

/* Whether the total combines every slot: exactly once, unless repeating a value
 * leaves the result unchanged. */
static bool
flat_total_covers_slots(const struct tid_info *t, const struct flat_reduce *r,
                        struct flat_node *total, uint8_t *slots)
{
   /* Sources come before their uses, so walking backwards reaches each node
    * with its final weight. */
   total->weight = 1;
   for (unsigned i = total - r->nodes + 1; i-- > 0;) {
      const struct flat_node *node = &r->nodes[i];
      if (!node->weight || node->kind == FLAT_LOAD)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(node->instr);
      const nir_scalar def = nir_get_scalar(&alu->def, 0);
      for (unsigned s = 0; s < (node->kind == FLAT_MOV ? 1 : 2); s++) {
         const nir_scalar src = nir_scalar_chase_alu_src(def, s);
         struct flat_node *from = flat_src_node(r, src);
         uint8_t *weight;
         if (!from)
            weight = &slots[r->lane];
         else if (from->kind == FLAT_LOAD)
            weight = &slots[from->slot + src.comp];
         else
            weight = &from->weight;
         *weight = MIN2(*weight + node->weight, 2);
      }
   }

   for (unsigned i = 0; i < t->invocations; i++) {
      if (!slots[i] || (slots[i] > 1 && !is_idempotent_reduce_op(r->op)))
         return false;
   }
   return true;
}

static bool
match_flat_reduce(const nir_shader *shader, const struct tid_info *t,
                  struct flat_reduce *r, void *mem_ctx)
{
   r->op = nir_num_opcodes;
   r->num_nodes = index_block_instrs(r->block);
   r->nodes = rzalloc_array(mem_ctx, struct flat_node, r->num_nodes);

   nir_foreach_instr(instr, r->block) {
      struct flat_node *node = &r->nodes[instr->index];
      node->instr = instr;
      if (instr->type == nir_instr_type_alu)
         classify_flat_alu(r, node);
      else if (instr->type == nir_instr_type_intrinsic &&
               nir_instr_as_intrinsic(instr)->intrinsic ==
                  nir_intrinsic_load_shared &&
               !classify_flat_load(shader, t, r, node))
         return false;
   }

   struct flat_node *total = find_flat_total(r);
   if (!total)
      return false;

   r->total = nir_instr_def(total->instr);
   uint8_t *slots = rzalloc_array(mem_ctx, uint8_t, t->invocations);
   return flat_total_covers_slots(t, r, total, slots);
}

/* Whether anything besides the reduction may access its slots. Sets
 * other_traffic if the barrier has any other shared access to order. */
static bool
flat_slots_are_shared(const nir_shader *shader, nir_function_impl *impl,
                      const struct tid_info *t, const struct flat_reduce *r,
                      bool *other_traffic)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            return true;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_tile_or_unknown_shared(intr))
            return true;
         if (!nir_is_shared_access(intr) || intr == r->store ||
             (block == r->block && r->nodes[instr->index].kind == FLAT_LOAD))
            continue;

         uint32_t lo, hi;
         shared_access_range(shader, t, intr, &lo, &hi);
         if (ranges_overlap(lo, hi, r->lo, r->hi))
            return true;
         *other_traffic = true;
      }
   }
   return false;
}

static void
lower_flat_reduce(const nir_shader *shader, const struct tid_info *t,
                  const struct flat_reduce *r, bool other_traffic)
{
   const bool single_subgroup = t->invocations <= 32;

   nir_builder b = nir_builder_at(nir_before_instr(&r->store->instr));
   nir_def *total = nir_reduce(&b, r->store->src[0].ssa, .reduction_op = r->op,
                               .cluster_size = 0);

   if (!single_subgroup) {
      /* Both forms of address are 16 bits wide by now. */
      const bool elements = shader->info.shared_element_index_agx;
      const unsigned unit = elements ? 4 : 1;

      nir_push_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
      nir_def *index =
         nir_ishl_imm(&b, nir_load_subgroup_id(&b), elements ? 0 : 2);
      index = nir_u2u16(&b, nir_iadd_imm(&b, index, r->lo / unit));
      nir_store_shared(&b, total, index, .base = 0,
                       .access = nir_intrinsic_access(r->store),
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      b.cursor = nir_before_instr(nir_def_instr(r->total));
      total = NULL;
      const unsigned subgroups = t->invocations / 32;
      for (unsigned first = 0; first < subgroups; first += 4) {
         const unsigned comps = MIN2(subgroups - first, 4);
         nir_def *partials = nir_load_shared(
            &b, comps, 32, nir_imm_intN_t(&b, (r->lo + first * 4) / unit, 16),
            .base = 0, .access = ACCESS_CAN_SPECULATE, .align_mul = 4);
         for (unsigned c = 0; c < comps; c++) {
            nir_def *partial = nir_channel(&b, partials, c);
            total = total ? nir_build_alu2(&b, r->op, total, partial) : partial;
         }
      }
   }

   nir_def_rewrite_uses(r->total, total);

   /* Everything that used a node is a later node, already removed. */
   for (unsigned i = r->num_nodes; i-- > 0;) {
      if (r->nodes[i].kind == FLAT_NONE)
         continue;
      assert(nir_def_is_unused(nir_instr_def(r->nodes[i].instr)));
      nir_instr_remove(r->nodes[i].instr);
   }

   /* One subgroup runs in lockstep, so its barrier ordered nothing else. */
   nir_instr_remove(&r->store->instr);
   if (single_subgroup && !other_traffic)
      nir_instr_remove(&r->barrier->instr);
}

/* Find the barrier that makes the values stored by the workgroup visible. */
static nir_intrinsic_instr *
find_flat_barrier(const struct tid_info *t, nir_instr *store)
{
   for (nir_instr *instr = nir_instr_next(store); instr;
        instr = nir_instr_next(instr)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_plain_shared_barrier(intr) &&
          (t->invocations <= 32 ||
           (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
            nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP)))
         return intr;
   }
   return NULL;
}

static bool
try_flat_reduce_in_cf_list(nir_shader *shader, nir_function_impl *impl,
                           const struct tid_info *t, struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         /* Every lane has to store its value, so only enter convergent ifs. */
         nir_if *nif = nir_cf_node_as_if(node);
         if (!nir_src_is_divergent(&nif->condition) &&
             (try_flat_reduce_in_cf_list(shader, impl, t, &nif->then_list) ||
              try_flat_reduce_in_cf_list(shader, impl, t, &nif->else_list)))
            return true;
         continue;
      }

      nir_cf_node *next = nir_cf_node_next(node);
      if (node->type != nir_cf_node_block || !next ||
          next->type != nir_cf_node_if)
         continue;
      nir_block *stores = nir_cf_node_as_block(node);
      if (stores->divergent || nir_block_ends_in_jump(stores))
         continue;

      struct flat_reduce r = {0};
      nir_if *nif = nir_cf_node_as_if(next);
      const nir_scalar cond = nir_get_scalar(nif->condition.ssa, 0);
      if (cond_exact_tid_eq(t, cond, true, 6, &r.lane))
         r.block = nir_if_first_then_block(nif);
      else if (cond_exact_tid_eq(t, cond, false, 6, &r.lane))
         r.block = nir_if_first_else_block(nif);
      else
         continue;

      nir_foreach_instr(instr, stores) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_store_shared)
            continue;

         struct shared_addr addr;
         r.store = nir_instr_as_intrinsic(instr);
         if (!parse_shared_access(shader, t, r.store, &addr) ||
             addr.access_bytes != 4 || addr.tid_stride_bytes != 4 ||
             addr.base_bytes % 4)
            continue;

         r.lo = addr.base_bytes;
         r.hi = r.lo + 4 * t->invocations;
         r.barrier = find_flat_barrier(t, instr);
         if (!r.barrier || r.hi > shader->info.shared_size)
            continue;

         void *mem_ctx = ralloc_context(NULL);
         bool other_traffic = false;
         const bool lower =
            match_flat_reduce(shader, t, &r, mem_ctx) &&
            !flat_slots_are_shared(shader, impl, t, &r, &other_traffic);
         if (lower)
            lower_flat_reduce(shader, t, &r, other_traffic);
         ralloc_free(mem_ctx);
         if (lower)
            return true;
      }
   }

   return false;
}

/* Remove a leading plain shared-memory barrier that has zero shared-memory
 * accesses before it (from entrypoint) and no non-shared memory write-read /
 * write-write / read-write ordering conflict across it. */
static bool
remove_dead_leading_shared_barrier(nir_function_impl *impl,
                                   const struct tid_info *t)
{
   nir_intrinsic_instr *first_bar = NULL;
   bool shared_before = false;
   bool pre_writes = false, pre_reads = false;
   bool post_writes = false, post_reads = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            return false;
         if (instr->type == nir_instr_type_tex) {
            if (!is_tex_memory_read(nir_instr_as_tex(instr)))
               continue;
            if (!first_bar)
               pre_reads = true;
            else
               post_reads = true;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!first_bar) {
            if (is_plain_shared_barrier(intr)) {
               /* Must not be inside a loop. */
               for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
                  if (n->type == nir_cf_node_loop)
                     return false;
               }
               first_bar = intr;
               continue;
            }
            if (is_any_shared_op(t, intr) || is_tile_or_unknown_shared(intr))
               shared_before = true;
            else if (intr->intrinsic == nir_intrinsic_barrier)
               return false;
            else
               classify_non_shared(intr, &pre_writes, &pre_reads);
         } else {
            if (intr->intrinsic == nir_intrinsic_barrier) {
               if (block == first_bar->instr.block &&
                   nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
                  goto done_scan;
               if ((nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared) &&
                   nir_intrinsic_memory_semantics(intr) != 0) {
                  post_writes = true;
                  post_reads = true;
               }
               continue;
            }
            if (!is_any_shared_op(t, intr) && !is_tile_or_unknown_shared(intr))
               classify_non_shared(intr, &post_writes, &post_reads);
         }
      }
   }

done_scan:
   if (!first_bar || shared_before)
      return false;

   const bool ordered = (pre_writes && (post_writes || post_reads)) ||
                        (post_writes && pre_reads);
   if (t->invocations > 32 && ordered)
      return false;

   nir_instr_remove(&first_bar->instr);
   return true;
}

static bool
shader_has_any_shared_access(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nir_is_shared_access(intr) || is_tile_or_unknown_shared(intr))
            return true;
      }
   }
   return false;
}

struct shared_reduce_scan {
   bool has_if;
   bool has_barrier;
   bool has_store;
   bool has_load;
};

static bool
scan_cf_list_for_shared_reduce(const struct tid_info *t,
                               struct exec_list *cf_list,
                               struct shared_reduce_scan *s)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_shared_store_op(t, intr))
               s->has_store = true;
            else if (is_shared_load_op(t, intr))
               s->has_load = true;
            else if (is_plain_shared_barrier(intr))
               s->has_barrier = true;
            if (s->has_if && s->has_barrier && s->has_store && s->has_load)
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         s->has_if = true;
         if (s->has_if && s->has_barrier && s->has_store && s->has_load)
            return true;
         nir_if *nif = nir_cf_node_as_if(node);
         if (scan_cf_list_for_shared_reduce(t, &nif->then_list, s) ||
             scan_cf_list_for_shared_reduce(t, &nif->else_list, s))
            return true;
      }
   }
   return s->has_if && s->has_barrier && s->has_store && s->has_load;
}

/* Return the entrypoint, with its divergence analyzed, if it may contain a
 * shared-memory reduction. */
static nir_function_impl *
begin_shared_reduce(nir_shader *shader, struct tid_info *t, bool deref_mode)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return NULL;

   if (deref_mode) {
      bool has_shared_var = false;
      nir_foreach_variable_with_modes(var, shader, nir_var_mem_shared) {
         has_shared_var = true;
         break;
      }
      if (!has_shared_var)
         return NULL;
   } else if (!shader->info.shared_size) {
      return NULL;
   }

   *t = make_tid_info(shader, deref_mode);
   if (t->invocations < 2)
      return NULL;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return NULL;

   struct shared_reduce_scan scan = {0};
   if (!scan_cf_list_for_shared_reduce(t, &impl->body, &scan)) {
      nir_foreach_function_impl(other, shader)
         nir_no_progress(other);
      return NULL;
   }

   nir_divergence_analysis(shader);
   return impl;
}

static bool
finish_shared_reduce(nir_shader *shader, nir_function_impl *impl,
                     const struct tid_info *t, bool progress)
{
   if (progress) {
      if (remove_dead_leading_shared_barrier(impl, t))
         nir_progress(true, impl, nir_metadata_none);
      if (!t->deref_mode && !shader_has_any_shared_access(impl))
         shader->info.shared_size = 0;
   }

   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_none);
}

static bool
agx_nir_opt_shared_tree_reduce_impl(nir_shader *shader, bool deref_mode,
                                    bool allow_shuffle)
{
   struct tid_info t;
   nir_function_impl *impl = begin_shared_reduce(shader, &t, deref_mode);
   if (!impl)
      return false;
   t.allow_shuffle = allow_shuffle;

   bool progress = false;
   while (try_match_in_cf_list(shader, impl, &t, &impl->body)) {
      progress = true;
      nir_progress(true, impl, nir_metadata_none);
      nir_divergence_analysis(shader);
   }
   return finish_shared_reduce(shader, impl, &t, progress);
}

bool
agx_nir_opt_shared_tree_reduce(nir_shader *shader)
{
   return agx_nir_opt_shared_tree_reduce_impl(shader, false, true);
}

bool
agx_nir_opt_shared_tree_reduce_int(nir_shader *shader)
{
   return agx_nir_opt_shared_tree_reduce_impl(shader, false, false);
}

bool
agx_nir_opt_shared_var_tree_reduce(nir_shader *shader)
{
   return agx_nir_opt_shared_tree_reduce_impl(shader, true, true);
}

bool
agx_nir_opt_shared_var_tree_reduce_int(nir_shader *shader)
{
   return agx_nir_opt_shared_tree_reduce_impl(shader, true, false);
}

bool
agx_nir_opt_shared_flat_reduce(nir_shader *shader)
{
   struct tid_info t;
   nir_function_impl *impl = begin_shared_reduce(shader, &t, false);
   if (!impl)
      return false;

   /* The partial results need one full subgroup per 32 invocations. */
   if (t.invocations < FLAT_MIN_INVOCATIONS ||
       (t.invocations > 32 && t.invocations % 32))
      return finish_shared_reduce(shader, impl, &t, false);

   bool progress = false;
   while (try_flat_reduce_in_cf_list(shader, impl, &t, &impl->body)) {
      progress = true;
      nir_progress(true, impl, nir_metadata_none);
      nir_divergence_analysis(shader);
   }
   return finish_shared_reduce(shader, impl, &t, progress);
}

/*
 * Sink a large pure ALU dependency cone feeding only bcsel(tid == c, val, else)
 * instructions into an explicit if (tid == c) block in multi-subgroup compute
 * shaders, so all other subgroups skip the computation via jmp_exec_none.
 */
static bool
is_pure_sinkable_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      return op == nir_intrinsic_load_preamble;
   }
   return false;
}

static bool
is_nontrivial_alu(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_instr_as_alu(instr)->op;
   return op != nir_op_mov && op != nir_op_vec2 && op != nir_op_vec3 &&
          op != nir_op_vec4;
}

static bool
block_is_in_loop(const nir_block *block)
{
   for (const nir_cf_node *n = &block->cf_node; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static bool
match_single_lane_bcsel_cond(const struct tid_info *t, nir_def *cond,
                             bool *sink_else_out)
{
   if (cond->num_components != 1)
      return false;

   uint32_t lane = 0;
   if (cond_exact_tid_eq(t, nir_get_scalar(cond, 0), true, 6, &lane)) {
      *sink_else_out = false;
      return true;
   }
   if (cond_exact_tid_eq(t, nir_get_scalar(cond, 0), false, 6, &lane)) {
      *sink_else_out = true;
      return true;
   }
   return false;
}

static bool
block_has_single_lane_select_candidate(nir_block *block,
                                       const struct tid_info *t)
{
   if (block_is_in_loop(block))
      return false;

   unsigned count = 0;
   bool found = false;
   nir_foreach_instr(instr, block) {
      count++;
      if (!found && instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         bool sink_else = false;
         if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
             match_single_lane_bcsel_cond(t, alu->src[0].src.ssa, &sink_else))
            found = true;
      }
   }
   return found && count >= SINGLE_LANE_SINK_MIN_ALU + 2;
}

static bool
try_sink_selects_in_block(nir_block *block, const struct tid_info *t)
{
   if (block->divergent)
      return false;

   /* Do not split blocks inside loops or allocate arrays for blocks without a
    * candidate single-lane bcsel. */
   if (!block_has_single_lane_select_candidate(block, t))
      return false;

   const unsigned count = index_block_instrs(block);
   if (count < SINGLE_LANE_SINK_MIN_ALU + 2)
      return false;

   nir_instr **instrs = malloc(count * sizeof(*instrs));
   bool *in_cone = calloc(count, sizeof(*in_cone));
   bool *is_root = calloc(count, sizeof(*is_root));
   if (!instrs || !in_cone || !is_root) {
      free(instrs);
      free(in_cone);
      free(is_root);
      return false;
   }
   unsigned idx = 0;
   nir_foreach_instr(instr, block)
      instrs[idx++] = instr;

   bool progress = false;
   for (unsigned i = 0; i < count; i++) {
      if (instrs[i]->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *first = nir_instr_as_alu(instrs[i]);
      if (first->op != nir_op_bcsel || first->def.num_components != 1)
         continue;

      nir_def *cond = first->src[0].src.ssa;
      bool sink_else = false;
      if (!match_single_lane_bcsel_cond(t, cond, &sink_else))
         continue;

      const unsigned sink_src = sink_else ? 2 : 1;
      const unsigned keep_src = sink_else ? 1 : 2;

      /* Group contiguous bcsel instructions sharing the exact same cond whose
       * operands are already defined before `first`. */
      memset(is_root, 0, count * sizeof(*is_root));
      unsigned last_root = i;
      unsigned num_roots = 0;
      for (unsigned j = i; j < count; j++) {
         if (instrs[j]->type != nir_instr_type_alu)
            break;
         nir_alu_instr *cand = nir_instr_as_alu(instrs[j]);
         if (cand->op != nir_op_bcsel || cand->def.num_components != 1 ||
             cand->src[0].src.ssa != cond)
            break;
         nir_instr *else_parent = nir_def_instr(cand->src[keep_src].src.ssa);
         if (else_parent->block == block && else_parent->index >= i)
            break;
         nir_instr *then_parent = nir_def_instr(cand->src[sink_src].src.ssa);
         if (then_parent->block == block && then_parent->index >= i)
            break;
         is_root[j] = true;
         last_root = j;
         num_roots++;
      }
      if (num_roots == 0)
         continue;

      /* Reverse-order closure in [0..i-1]: mark any pure instruction whose ALL
       * uses are inside the cone or are the single-lane arm (sink_src) of a
       * root bcsel. */
      memset(in_cone, 0, count * sizeof(*in_cone));
      unsigned alu_count = 0;
      for (int k = (int)i - 1; k >= 0; k--) {
         nir_instr *cand = instrs[k];
         if (!is_pure_sinkable_instr(cand))
            continue;
         nir_def *def = nir_instr_def(cand);
         if (!def || list_is_empty(&def->uses))
            continue;

         bool has_if_use = false;
         nir_foreach_if_use(src, def) {
            has_if_use = true;
            break;
         }
         if (has_if_use)
            continue;

         bool all_private = true;
         nir_foreach_use(src, def) {
            nir_instr *user = nir_src_use_instr(src);
            if (user->block != block) {
               all_private = false;
               break;
            }
            unsigned uidx = user->index;
            if (in_cone[uidx])
               continue;
            if (is_root[uidx]) {
               nir_alu_instr *ralu = nir_instr_as_alu(user);
               /* Must feed ONLY the single-lane arm (sink_src), not cond or
                * keep_src. */
               if (src == &ralu->src[sink_src].src &&
                   &ralu->src[0].src != src && &ralu->src[keep_src].src != src)
                  continue;
            }
            all_private = false;
            break;
         }

         if (all_private) {
            in_cone[k] = true;
            if (is_nontrivial_alu(cand))
               alu_count++;
         }
      }

      if (alu_count < SINGLE_LANE_SINK_MIN_ALU) {
         i = last_root;
         continue;
      }

      /* Split block right before `first`, move cone into then_block, replace
       * each root bcsel with a scalar nir_if_phi. For inverted predicates
       * (e.g. tid != c), negate cond so the cone stays in the non-empty then
       * arm and empty else avoids extra control flow. */
      nir_builder b = nir_builder_at(nir_before_instr(&first->instr));
      nir_def *branch_cond = sink_else ? nir_inot(&b, cond) : cond;
      nir_if *nif = nir_push_if(&b, branch_cond);
      nir_block *then_blk = nir_if_first_then_block(nif);

      for (unsigned k = 0; k < i; k++) {
         if (in_cone[k])
            nir_instr_move(nir_after_block(then_blk), instrs[k]);
      }

      nir_pop_if(&b, nif);

      for (unsigned j = i; j <= last_root; j++) {
         nir_alu_instr *ralu = nir_instr_as_alu(instrs[j]);
         nir_def *then_val;
         nir_def *else_val;
         if (ralu->src[sink_src].src.ssa->num_components > 1) {
            nir_builder bt = nir_builder_at(nir_after_block(then_blk));
            then_val = nir_channel(&bt, ralu->src[sink_src].src.ssa,
                                   ralu->src[sink_src].swizzle[0]);
         } else {
            then_val = ralu->src[sink_src].src.ssa;
         }
         if (ralu->src[keep_src].src.ssa->num_components > 1) {
            nir_builder be =
               nir_builder_at(nir_after_block(nir_if_first_else_block(nif)));
            else_val = nir_channel(&be, ralu->src[keep_src].src.ssa,
                                   ralu->src[keep_src].swizzle[0]);
         } else {
            else_val = ralu->src[keep_src].src.ssa;
         }

         nir_def *phi = nir_if_phi(&b, then_val, else_val);
         nir_def_rewrite_uses(&ralu->def, phi);
         nir_instr_remove(&ralu->instr);
      }

      progress = true;
      break; /* Block was split; caller will re-scan if needed. */
   }

   free(instrs);
   free(in_cone);
   free(is_root);
   return progress;
}

bool
agx_nir_opt_sink_single_lane_select(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return false;

   const unsigned invocations = shader->info.workgroup_size[0] *
                                shader->info.workgroup_size[1] *
                                shader->info.workgroup_size[2];
   /* Single-subgroup workgroups always execute lane 0 in subgroup 0, so
    * wrapping a bcsel in an if would not skip any subgroup. */
   if (invocations <= 32)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   const struct tid_info t = make_tid_info(shader, false);

   bool any_candidate = false;
   nir_foreach_block(block, impl) {
      if (block_has_single_lane_select_candidate(block, &t)) {
         any_candidate = true;
         break;
      }
   }
   if (!any_candidate) {
      nir_foreach_function_impl(other, shader)
         nir_no_progress(other);
      return false;
   }

   nir_divergence_analysis(shader);

   bool progress = false;
   bool iter;
   do {
      iter = false;
      nir_foreach_block_safe(block, impl) {
         if (try_sink_selects_in_block(block, &t)) {
            iter = true;
            progress = true;
            nir_progress(true, impl, nir_metadata_none);
            nir_divergence_analysis(shader);
            break;
         }
      }
   } while (iter);

   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_none);
}
