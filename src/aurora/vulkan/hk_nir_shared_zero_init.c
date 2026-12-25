/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_shared_zero_init.h"

#include <stdlib.h>

#include "nir.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"

#define HK_SHARED_ZERO_INIT_MAX_BYTES       (64u * 1024u)
#define HK_SHARED_ZERO_INIT_MAX_COV_WORDS   (HK_SHARED_ZERO_INIT_MAX_BYTES / 64u)
#define HK_SHARED_ZERO_INIT_MAX_DIRTY_WORDS (HK_SHARED_ZERO_INIT_MAX_COV_WORDS / 64u)
#define HK_SHARED_ZERO_INIT_MAX_THREADS     1024u
#define HK_SHARED_ZERO_INIT_MAX_ITERS       64u
#define HK_SHARED_ZERO_INIT_MAX_DEPTH       16u
#define HK_SHARED_ZERO_INIT_MAX_IF_DEPTH    4u
#define HK_SHARED_ZERO_INIT_MAX_EVAL_NODES  128u
#define HK_SHARED_ZERO_INIT_MAX_STORE_EVALS (1u << 19)

struct eval_env {
   nir_def *iv;
   const uint16_t *wg;
   uint32_t x;
   uint32_t y;
   uint32_t z;
   uint32_t idx;
   uint32_t iv_val;
};

struct count_loop {
   nir_def *iv;
   nir_def *init_def;
   nir_cf_node *body_first;
   uint32_t step;
   int64_t limit;
   bool is_unsigned;
   bool has_store;
};

struct zero_init_ctx {
   uint16_t wg[3];
   uint32_t shared_size;
   uint32_t cov_words;
   uint32_t dirty_words;
   uint32_t store_eval_budget;
   uint64_t *covered;
   uint64_t *scratch_then[HK_SHARED_ZERO_INIT_MAX_IF_DEPTH];
   uint64_t *scratch_else[HK_SHARED_ZERO_INIT_MAX_IF_DEPTH];
};

static bool
alu_op_supported(nir_op op, unsigned dst_bits)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_bcsel:
      return dst_bits <= 32;
   case nir_op_u2u32:
   case nir_op_i2i32:
   case nir_op_u2u16:
   case nir_op_i2i16:
   case nir_op_u2u8:
   case nir_op_i2i8:
      return true;
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
      return dst_bits == 1;
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
      return dst_bits == 1 || dst_bits == 32;
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_imad:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_udiv:
   case nir_op_umod:
      return dst_bits == 32;
   default:
      return false;
   }
}

/* Evaluate a pure workgroup-local integer or boolean expression for thread
 * (x, y, z, idx) and optional counting-loop induction variable iv_val,
 * matching exact 32-bit GPU wrap-around semantics. The result is the value
 * zero-extended from def->bit_size. Arithmetic is only evaluated at 32 bits
 * (and bitwise/comparison ops at 1 or 32 bits). Returns false on any non-local
 * or unsupported op, or when the per-evaluation node budget runs out.
 */
static bool
eval_u32_rec(nir_def *def, uint8_t swiz, const struct eval_env *env,
             unsigned depth, unsigned *budget, uint32_t *out)
{
   if (!def || swiz >= def->num_components ||
       depth > HK_SHARED_ZERO_INIT_MAX_DEPTH || !budget || !*budget)
      return false;

   --*budget;

   if (env->iv && def == env->iv) {
      if (swiz != 0)
         return false;
      *out = env->iv_val;
      return true;
   }

   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (def->bit_size > 32)
         return false;
      *out = (uint32_t)nir_const_value_as_uint(lc->value[swiz], def->bit_size);
      return true;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      /* Local IDs, indices, and fixed workgroup sizes fit cleanly in 16/32b. */
      if (def->bit_size != 16 && def->bit_size != 32)
         return false;
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
         if (swiz != 0)
            return false;
         *out = env->idx;
         return true;
      }
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
         if (swiz == 0)
            *out = env->x;
         else if (swiz == 1)
            *out = env->y;
         else if (swiz == 2)
            *out = env->z;
         else
            return false;
         return true;
      }
      if (intr->intrinsic == nir_intrinsic_load_workgroup_size) {
         if (swiz >= 3 || !env->wg)
            return false;
         *out = env->wg[swiz];
         return true;
      }
      return false;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4) {
         return eval_u32_rec(alu->src[swiz].src.ssa, alu->src[swiz].swizzle[0],
                             env, depth + 1, budget, out);
      }

      const unsigned dst_bits = alu->def.bit_size;
      if (!alu_op_supported(alu->op, dst_bits))
         return false;

      const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      if (nsrc == 0 || nsrc > 3)
         return false;

      uint32_t s[3] = {0, 0, 0};
      for (unsigned i = 0; i < nsrc; ++i) {
         if (!eval_u32_rec(alu->src[i].src.ssa, alu->src[i].swizzle[swiz], env,
                           depth + 1, budget, &s[i]))
            return false;
      }

      /* Conversions extend/truncate from the source width; comparisons operate
       * on their source width (<= 32); arithmetic is evaluated at 32 bits. */
      const unsigned src_bits = alu->src[0].src.ssa->bit_size;
      switch (alu->op) {
      case nir_op_mov:
         *out = s[0];
         return true;
      case nir_op_bcsel:
         if (src_bits != 1)
            return false;
         *out = (s[0] & 1u) ? s[1] : s[2];
         return true;
      case nir_op_u2u32:
         if (src_bits > 32)
            return false;
         *out = s[0];
         return true;
      case nir_op_i2i32:
         if (src_bits > 32)
            return false;
         *out = (uint32_t)util_sign_extend(s[0], src_bits);
         return true;
      case nir_op_u2u16:
         if (src_bits > 32)
            return false;
         *out = s[0] & 0xffffu;
         return true;
      case nir_op_i2i16:
         if (src_bits > 32)
            return false;
         *out = ((uint32_t)util_sign_extend(s[0], src_bits)) & 0xffffu;
         return true;
      case nir_op_u2u8:
         if (src_bits > 32)
            return false;
         *out = s[0] & 0xffu;
         return true;
      case nir_op_i2i8:
         if (src_bits > 32)
            return false;
         *out = ((uint32_t)util_sign_extend(s[0], src_bits)) & 0xffu;
         return true;
      case nir_op_ieq:
         if (src_bits > 32)
            return false;
         *out = s[0] == s[1] ? 1u : 0u;
         return true;
      case nir_op_ine:
         if (src_bits > 32)
            return false;
         *out = s[0] != s[1] ? 1u : 0u;
         return true;
      case nir_op_ult:
         if (src_bits > 32)
            return false;
         *out = s[0] < s[1] ? 1u : 0u;
         return true;
      case nir_op_uge:
         if (src_bits > 32)
            return false;
         *out = s[0] >= s[1] ? 1u : 0u;
         return true;
      case nir_op_ilt:
         if (src_bits > 32)
            return false;
         *out = util_sign_extend(s[0], src_bits) <
                util_sign_extend(s[1], src_bits)
                   ? 1u
                   : 0u;
         return true;
      case nir_op_ige:
         if (src_bits > 32)
            return false;
         *out = util_sign_extend(s[0], src_bits) >=
                util_sign_extend(s[1], src_bits)
                   ? 1u
                   : 0u;
         return true;
      case nir_op_inot:
         *out = dst_bits == 1 ? ((s[0] & 1u) ^ 1u) : ~s[0];
         return true;
      case nir_op_iadd:
         *out = s[0] + s[1];
         return true;
      case nir_op_isub:
         *out = s[0] - s[1];
         return true;
      case nir_op_imul:
      case nir_op_amul:
         *out = s[0] * s[1];
         return true;
      case nir_op_imad:
         *out = s[0] * s[1] + s[2];
         return true;
      case nir_op_ishl:
         *out = s[0] << (s[1] & 31u);
         return true;
      case nir_op_ushr:
         *out = s[0] >> (s[1] & 31u);
         return true;
      case nir_op_iand:
         *out = s[0] & s[1];
         return true;
      case nir_op_ior:
         *out = s[0] | s[1];
         return true;
      case nir_op_ixor:
         *out = s[0] ^ s[1];
         return true;
      case nir_op_umin:
         *out = MIN2(s[0], s[1]);
         return true;
      case nir_op_umax:
         *out = MAX2(s[0], s[1]);
         return true;
      case nir_op_imin:
         *out = (uint32_t)MIN2((int32_t)s[0], (int32_t)s[1]);
         return true;
      case nir_op_imax:
         *out = (uint32_t)MAX2((int32_t)s[0], (int32_t)s[1]);
         return true;
      case nir_op_udiv:
         if (s[1] == 0)
            return false;
         *out = s[0] / s[1];
         return true;
      case nir_op_umod:
         if (s[1] == 0)
            return false;
         *out = s[0] % s[1];
         return true;
      default:
         return false;
      }
   }

   default:
      return false;
   }
}

static bool
eval_u32(nir_def *def, uint8_t swiz, const struct eval_env *env, uint32_t *out)
{
   unsigned budget = HK_SHARED_ZERO_INIT_MAX_EVAL_NODES;
   return eval_u32_rec(def, swiz, env, 0, &budget, out);
}

/* Quick structural check that def depends only on constants, local thread
 * coordinates, and optional iv before running per-thread evaluation. */
static bool
expr_is_local(nir_def *def, nir_def *iv, const uint16_t wg[3])
{
   const struct eval_env env = {.iv = iv, .wg = wg};
   uint32_t dummy;
   return eval_u32(def, 0, &env, &dummy);
}

static bool
src_deref_may_be_shared(nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   return !deref || nir_deref_mode_may_be(deref, nir_var_mem_shared);
}

static bool
instr_blocks_elision(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_load_shared_ir3:
   case nir_intrinsic_load_shared2_amd:
   case nir_intrinsic_load_shared_block_intel:
   case nir_intrinsic_load_shared_lock_nv:
   case nir_intrinsic_load_shared_nv:
   case nir_intrinsic_load_shared_uniform_block_intel:
   case nir_intrinsic_load_shared_base_ptr:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_nv:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_shared_atomic_swap_nv:
   case nir_intrinsic_shared_append_amd:
   case nir_intrinsic_shared_consume_amd:
   case nir_intrinsic_cmat_load_shared_nv:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      return true;
   case nir_intrinsic_load_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      return src_deref_may_be_shared(intr->src[0]);
   case nir_intrinsic_copy_deref:
   case nir_intrinsic_cmat_load:
      return src_deref_may_be_shared(intr->src[1]);
   default:
      return false;
   }
}

static bool
is_workgroup_shared_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;
   return nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
          (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared) &&
          (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_ACQUIRE) &&
          (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_RELEASE);
}

static nir_scalar
chase_mov(nir_scalar s)
{
   for (unsigned depth = 0; depth < HK_SHARED_ZERO_INIT_MAX_DEPTH; ++depth) {
      if (!s.def || s.comp >= s.def->num_components)
         break;
      nir_alu_instr *alu = nir_def_as_alu_or_null(s.def);
      /* Only plain moves: a conversion would change the width or signedness
       * the caller reads a constant at. */
      if (!alu || alu->op != nir_op_mov)
         return s;

      s = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[s.comp]);
   }
   return (nir_scalar){0};
}

/* The matched comparisons and iadd are per-component ALU operations. */
static nir_scalar
chase_alu_src(const nir_alu_src *src, unsigned comp)
{
   if (comp >= NIR_MAX_VEC_COMPONENTS)
      return (nir_scalar){0};
   return chase_mov(nir_get_scalar(src->src.ssa, src->swizzle[comp]));
}

static bool
match_iv_const(nir_alu_instr *alu, unsigned comp, nir_def *iv,
               bool *iv_lhs, nir_scalar *constant)
{
   const nir_scalar lhs = chase_alu_src(&alu->src[0], comp);
   const nir_scalar rhs = chase_alu_src(&alu->src[1], comp);

   *iv_lhs = lhs.def == iv && lhs.comp == 0;
   if (!*iv_lhs && (rhs.def != iv || rhs.comp != 0))
      return false;

   *constant = *iv_lhs ? rhs : lhs;
   return constant->def && constant->def->bit_size == iv->bit_size &&
          nir_scalar_is_const(*constant);
}

static bool
match_break_cond(nir_def *cond, bool invert, nir_def *iv, int64_t *limit_out,
                 bool *unsigned_out)
{
   if (!cond || cond->num_components != 1 || cond->bit_size != 1)
      return false;

   nir_scalar s = chase_mov(nir_get_scalar(cond, 0));
   nir_alu_instr *alu;
   for (unsigned depth = 0; ; ++depth) {
      if (depth >= HK_SHARED_ZERO_INIT_MAX_DEPTH || !s.def)
         return false;
      alu = nir_def_as_alu_or_null(s.def);
      if (!alu)
         return false;
      if (alu->op != nir_op_inot)
         break;
      if (alu->def.bit_size != 1)
         return false;

      invert = !invert;
      s = chase_alu_src(&alu->src[0], s.comp);
   }

   if (alu->op != nir_op_ige && alu->op != nir_op_uge &&
       alu->op != nir_op_ilt && alu->op != nir_op_ult)
      return false;

   bool iv_lhs;
   nir_scalar constant;
   if (!match_iv_const(alu, s.comp, iv, &iv_lhs, &constant))
      return false;

   /* Break condition:
    *   iv >= limit:
    *     !invert: ige(iv, L), uge(iv, L), ilt(L-1, iv), ult(L-1, iv)
    *      invert: ilt(iv, L), ult(iv, L), ige(L-1, iv), uge(L-1, iv)
    */
   bool is_unsigned = false;
   int64_t adj = 0;
   if (iv_lhs) {
      if (!invert && (alu->op == nir_op_ige || alu->op == nir_op_uge)) {
         is_unsigned = (alu->op == nir_op_uge);
      } else if (invert && (alu->op == nir_op_ilt || alu->op == nir_op_ult)) {
         is_unsigned = (alu->op == nir_op_ult);
      } else {
         return false;
      }
   } else {
      if (!invert && (alu->op == nir_op_ilt || alu->op == nir_op_ult)) {
         is_unsigned = (alu->op == nir_op_ult);
         adj = 1;
      } else if (invert && (alu->op == nir_op_ige || alu->op == nir_op_uge)) {
         is_unsigned = (alu->op == nir_op_uge);
         adj = 1;
      } else {
         return false;
      }
   }

   const int64_t lim =
      (is_unsigned ? (int64_t)nir_scalar_as_uint(constant)
                   : nir_scalar_as_int(constant)) +
      adj;
   if (lim <= 0 || lim > (int64_t)HK_SHARED_ZERO_INIT_MAX_BYTES)
      return false;

   *limit_out = lim;
   *unsigned_out = is_unsigned;
   return true;
}

static bool
scan_cf_node_no_barrier_or_loop(const nir_cf_node *node, unsigned if_depth,
                                bool *has_store_out);

static bool
scan_cf_list_no_barrier_or_loop(const struct exec_list *cf_list,
                                unsigned if_depth, bool *has_store_out)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (!scan_cf_node_no_barrier_or_loop(node, if_depth, has_store_out))
         return false;
   }
   return true;
}

static bool
scan_cf_node_no_barrier_or_loop(const nir_cf_node *node, unsigned if_depth,
                                bool *has_store_out)
{
   switch (node->type) {
   case nir_cf_node_block: {
      const nir_block *blk = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, blk) {
         if (instr_blocks_elision(instr) || is_workgroup_shared_barrier(instr))
            return false;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_shared)
            *has_store_out = true;
      }
      return true;
   }

   case nir_cf_node_if: {
      if (if_depth >= HK_SHARED_ZERO_INIT_MAX_IF_DEPTH)
         return false;
      const nir_if *nif = nir_cf_node_as_if(node);
      return scan_cf_list_no_barrier_or_loop(&nif->then_list, if_depth + 1,
                                             has_store_out) &&
             scan_cf_list_no_barrier_or_loop(&nif->else_list, if_depth + 1,
                                             has_store_out);
   }

   default:
      return false;
   }
}

static bool
cf_list_has_store_shared(const struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         const nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_shared)
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_store_shared(&nif->then_list) ||
             cf_list_has_store_shared(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
match_counting_loop(nir_loop *loop, const uint16_t wg[3],
                    struct count_loop *out)
{
   if (nir_loop_has_continue_construct(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);

   nir_cf_node *second = nir_cf_node_next(&header->cf_node);
   if (!second || second->type != nir_cf_node_if)
      return false;
   nir_if *break_if = nir_cf_node_as_if(second);

   nir_block *then_blk = nir_if_first_then_block(break_if);
   nir_block *else_blk = nir_if_first_else_block(break_if);
   if (then_blk != nir_if_last_then_block(break_if) ||
       else_blk != nir_if_last_else_block(break_if))
      return false;

   bool invert = false;
   if (nir_block_ends_in_break(then_blk) &&
       exec_list_is_empty(&else_blk->instr_list)) {
      invert = false;
   } else if (nir_block_ends_in_break(else_blk) &&
              exec_list_is_empty(&then_blk->instr_list)) {
      invert = true;
   } else {
      return false;
   }

   nir_block *brk_blk = invert ? else_blk : then_blk;
   nir_foreach_instr(instr, brk_blk) {
      if (instr->type != nir_instr_type_jump)
         return false;
   }

   nir_cf_node *body_first = nir_cf_node_next(&break_if->cf_node);
   if (!body_first)
      return false;

   nir_foreach_instr(instr, header) {
      if (instr_blocks_elision(instr) || is_workgroup_shared_barrier(instr))
         return false;
   }

   bool saw_latch = false;
   bool body_has_store = false;
   for (nir_cf_node *n = body_first; n != NULL; n = nir_cf_node_next(n)) {
      if (!scan_cf_node_no_barrier_or_loop(n, 0, &body_has_store))
         return false;
      if (n == &latch->cf_node)
         saw_latch = true;
   }
   if (!saw_latch)
      return false;

   nir_foreach_phi(phi, header) {
      if (phi->def.num_components != 1 || phi->def.bit_size != 32)
         continue;
      if (exec_list_length(&phi->srcs) != 2)
         continue;

      nir_def *init_def = NULL;
      nir_def *latch_def = NULL;
      nir_foreach_phi_src(src, phi) {
         if (src->pred == latch)
            latch_def = src->src.ssa;
         else
            init_def = src->src.ssa;
      }
      if (!init_def || !latch_def)
         continue;

      int64_t limit = 0;
      bool is_unsigned = false;
      if (!match_break_cond(break_if->condition.ssa, invert, &phi->def, &limit,
                            &is_unsigned))
         continue;

      const nir_scalar next = chase_mov(nir_get_scalar(latch_def, 0));
      nir_alu_instr *step_alu = next.def ? nir_def_as_alu_or_null(next.def)
                                       : NULL;
      if (!step_alu || step_alu->op != nir_op_iadd)
         continue;

      bool iv_lhs;
      nir_scalar constant;
      if (!match_iv_const(step_alu, next.comp, &phi->def, &iv_lhs, &constant))
         continue;
      const int64_t step = nir_scalar_as_int(constant);
      if (step <= 0 || step > (int64_t)HK_SHARED_ZERO_INIT_MAX_BYTES)
         continue;

      if (!expr_is_local(init_def, NULL, wg))
         continue;

      *out = (struct count_loop){
         .iv = &phi->def,
         .init_def = init_def,
         .body_first = body_first,
         .step = (uint32_t)step,
         .limit = limit,
         .is_unsigned = is_unsigned,
         .has_store = body_has_store,
      };
      return true;
   }

   return false;
}

static void
mark_byte_range(uint64_t *cov, uint64_t *dirty, uint32_t start, uint32_t len)
{
   uint32_t pos = start;
   uint32_t rem = len;
   while (rem > 0) {
      const uint32_t w = pos / 64u;
      const uint32_t bit = pos % 64u;
      const uint32_t take = MIN2(rem, 64u - bit);
      const uint64_t mask =
         (take == 64u ? UINT64_MAX : BITFIELD64_MASK(take)) << bit;
      cov[w] |= mask;
      if (dirty)
         dirty[w / 64u] |= BITFIELD64_BIT(w % 64u);
      pos += take;
      rem -= take;
   }
}

static bool
mark_store_for_thread(const nir_intrinsic_instr *intr,
                      const struct eval_env *env, struct zero_init_ctx *ctx,
                      uint64_t *dst_cov, uint64_t *dst_dirty)
{
   if (intr->intrinsic != nir_intrinsic_store_shared)
      return true;

   if (!ctx->store_eval_budget)
      return false;
   --ctx->store_eval_budget;

   const unsigned bit_size = intr->src[0].ssa->bit_size;
   if (bit_size != 8 && bit_size != 16 && bit_size != 32 && bit_size != 64)
      return true;

   const unsigned num_comps = intr->src[0].ssa->num_components;
   const nir_component_mask_t wrmask = nir_intrinsic_write_mask(intr);
   if (!wrmask || (wrmask & ~BITFIELD_MASK(num_comps)))
      return true;

   const int raw_base = nir_intrinsic_base(intr);
   if (raw_base < 0)
      return true;

   uint32_t rel = 0;
   if (!eval_u32(intr->src[1].ssa, 0, env, &rel))
      return true;

   const uint32_t base = (uint32_t)raw_base;
   const uint32_t elem_bytes = bit_size / 8u;
   unsigned mask = wrmask;
   while (mask) {
      int first = 0, run = 0;
      u_bit_scan_consecutive_range(&mask, &first, &run);
      const uint64_t start =
         (uint64_t)rel + base + (uint64_t)(unsigned)first * elem_bytes;
      const uint32_t len = (uint32_t)run * elem_bytes;
      if (start < ctx->shared_size && ctx->shared_size - start >= len)
         mark_byte_range(dst_cov, dst_dirty, (uint32_t)start, len);
   }
   return true;
}

static bool
ensure_if_scratch(struct zero_init_ctx *ctx, unsigned if_depth)
{
   if (if_depth >= HK_SHARED_ZERO_INIT_MAX_IF_DEPTH)
      return false;
   if (!ctx->scratch_then[if_depth]) {
      ctx->scratch_then[if_depth] = calloc(ctx->cov_words, sizeof(uint64_t));
      if (!ctx->scratch_then[if_depth])
         return false;
   }
   if (!ctx->scratch_else[if_depth]) {
      ctx->scratch_else[if_depth] = calloc(ctx->cov_words, sizeof(uint64_t));
      if (!ctx->scratch_else[if_depth])
         return false;
   }
   return true;
}

static bool
eval_cf_list_for_thread(const struct exec_list *cf_list,
                        const struct eval_env *env, unsigned if_depth,
                        struct zero_init_ctx *ctx, uint64_t *dst_cov,
                        uint64_t *dst_dirty);

static bool
eval_cf_node_for_thread(const nir_cf_node *node, const struct eval_env *env,
                        unsigned if_depth, struct zero_init_ctx *ctx,
                        uint64_t *dst_cov, uint64_t *dst_dirty)
{
   switch (node->type) {
   case nir_cf_node_block: {
      const nir_block *blk = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             !mark_store_for_thread(nir_instr_as_intrinsic(instr), env, ctx,
                                    dst_cov, dst_dirty))
            return false;
      }
      return true;
   }

   case nir_cf_node_if: {
      const nir_if *nif = nir_cf_node_as_if(node);
      nir_def *cond = nif->condition.ssa;
      uint32_t cond_val = 0;
      if (cond->bit_size == 1 && cond->num_components == 1 &&
          eval_u32(cond, 0, env, &cond_val)) {
         return eval_cf_list_for_thread(cond_val ? &nif->then_list
                                                 : &nif->else_list,
                                        env, if_depth + 1, ctx, dst_cov,
                                        dst_dirty);
      }

      /* Non-local condition: a thread's runtime branch choice is unknown and
       * may diverge across the workgroup. Only bytes written in BOTH arms by
       * the SAME thread are guaranteed initialized. */
      if (!cf_list_has_store_shared(&nif->then_list) ||
          !cf_list_has_store_shared(&nif->else_list))
         return true;

      if (!ensure_if_scratch(ctx, if_depth))
         return false;

      uint64_t *then_cov = ctx->scratch_then[if_depth];
      uint64_t *else_cov = ctx->scratch_else[if_depth];
      uint64_t then_dirty[HK_SHARED_ZERO_INIT_MAX_DIRTY_WORDS] = {0};
      uint64_t else_dirty[HK_SHARED_ZERO_INIT_MAX_DIRTY_WORDS] = {0};

      if (!eval_cf_list_for_thread(&nif->then_list, env, if_depth + 1, ctx,
                                   then_cov, then_dirty) ||
          !eval_cf_list_for_thread(&nif->else_list, env, if_depth + 1, ctx,
                                   else_cov, else_dirty))
         return false;

      for (uint32_t d = 0; d < ctx->dirty_words; ++d) {
         uint64_t both = then_dirty[d] & else_dirty[d];
         while (both) {
            const unsigned bit = u_bit_scan64(&both);
            const uint32_t w = d * 64u + bit;
            const uint64_t common = then_cov[w] & else_cov[w];
            if (common) {
               dst_cov[w] |= common;
               if (dst_dirty)
                  dst_dirty[d] |= BITFIELD64_BIT(bit);
            }
         }
         uint64_t td = then_dirty[d];
         while (td) {
            const unsigned bit = u_bit_scan64(&td);
            then_cov[d * 64u + bit] = 0;
         }
         uint64_t ed = else_dirty[d];
         while (ed) {
            const unsigned bit = u_bit_scan64(&ed);
            else_cov[d * 64u + bit] = 0;
         }
      }
      return true;
   }

   default:
      return false;
   }
}

static bool
eval_cf_list_for_thread(const struct exec_list *cf_list,
                        const struct eval_env *env, unsigned if_depth,
                        struct zero_init_ctx *ctx, uint64_t *dst_cov,
                        uint64_t *dst_dirty)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (!eval_cf_node_for_thread(node, env, if_depth, ctx, dst_cov,
                                   dst_dirty))
         return false;
   }
   return true;
}

static bool
mark_store_coverage_all_threads(const nir_intrinsic_instr *intr,
                                struct zero_init_ctx *ctx)
{
   if (intr->intrinsic != nir_intrinsic_store_shared)
      return true;

   const unsigned bit_size = intr->src[0].ssa->bit_size;
   if (bit_size != 8 && bit_size != 16 && bit_size != 32 && bit_size != 64)
      return true;
   const unsigned num_comps = intr->src[0].ssa->num_components;
   const nir_component_mask_t wrmask = nir_intrinsic_write_mask(intr);
   if (!wrmask || (wrmask & ~BITFIELD_MASK(num_comps)))
      return true;
   if (nir_intrinsic_base(intr) < 0)
      return true;
   if (!expr_is_local(intr->src[1].ssa, NULL, ctx->wg))
      return true;

   for (uint32_t z = 0; z < ctx->wg[2]; ++z) {
      for (uint32_t y = 0; y < ctx->wg[1]; ++y) {
         for (uint32_t x = 0; x < ctx->wg[0]; ++x) {
            const struct eval_env env = {
               .iv = NULL,
               .wg = ctx->wg,
               .x = x,
               .y = y,
               .z = z,
               .idx = (z * ctx->wg[1] + y) * ctx->wg[0] + x,
               .iv_val = 0,
            };
            if (!mark_store_for_thread(intr, &env, ctx, ctx->covered, NULL))
               return false;
         }
      }
   }
   return true;
}

static bool
all_bytes_covered(const uint64_t *covered, uint32_t shared_size)
{
   const uint32_t full_words = shared_size / 64u;
   for (uint32_t w = 0; w < full_words; ++w) {
      if (covered[w] != UINT64_MAX)
         return false;
   }
   const uint32_t rem = shared_size % 64u;
   if (rem &&
       (covered[full_words] & BITFIELD64_MASK(rem)) != BITFIELD64_MASK(rem))
      return false;
   return true;
}

static void
zero_init_ctx_fini(struct zero_init_ctx *ctx)
{
   free(ctx->covered);
   for (unsigned d = 0; d < HK_SHARED_ZERO_INIT_MAX_IF_DEPTH; ++d) {
      free(ctx->scratch_then[d]);
      free(ctx->scratch_else[d]);
   }
}

bool
hk_nir_shared_memory_fully_initialized(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE ||
       nir->info.workgroup_size_variable || nir->info.shared_size == 0 ||
       nir->info.shared_size > HK_SHARED_ZERO_INIT_MAX_BYTES)
      return false;

   const uint16_t wg[3] = {
      nir->info.workgroup_size[0],
      nir->info.workgroup_size[1],
      nir->info.workgroup_size[2],
   };
   const uint64_t local_count = (uint64_t)wg[0] * wg[1] * wg[2];
   if (!local_count || local_count > HK_SHARED_ZERO_INIT_MAX_THREADS)
      return false;

   const nir_function_impl *impl = NULL;
   nir_foreach_function(fn, nir) {
      if (fn->is_entrypoint) {
         impl = fn->impl;
         break;
      }
   }
   if (!impl)
      return false;

   const uint32_t shared_size = nir->info.shared_size;
   const uint32_t cov_words = DIV_ROUND_UP(shared_size, 64u);
   struct zero_init_ctx ctx = {
      .wg = {wg[0], wg[1], wg[2]},
      .shared_size = shared_size,
      .cov_words = cov_words,
      .dirty_words = DIV_ROUND_UP(cov_words, 64u),
      .store_eval_budget = HK_SHARED_ZERO_INIT_MAX_STORE_EVALS,
      .covered = calloc(cov_words, sizeof(uint64_t)),
   };
   if (!ctx.covered)
      return false;

   bool result = false;

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (is_workgroup_shared_barrier(instr)) {
               result = all_bytes_covered(ctx.covered, shared_size);
               goto out;
            }
            if (instr_blocks_elision(instr))
               goto out;
            if (instr->type == nir_instr_type_intrinsic &&
                !mark_store_coverage_all_threads(nir_instr_as_intrinsic(instr),
                                                 &ctx))
               goto out;
         }
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_has_store = false;
         bool else_has_store = false;
         if (!scan_cf_list_no_barrier_or_loop(&nif->then_list, 1,
                                              &then_has_store) ||
             !scan_cf_list_no_barrier_or_loop(&nif->else_list, 1,
                                              &else_has_store))
            goto out;

         if (!then_has_store && !else_has_store)
            break;

         nir_def *cond = nif->condition.ssa;
         const bool local_cond = cond->bit_size == 1 &&
                                 cond->num_components == 1 &&
                                 expr_is_local(cond, NULL, ctx.wg);
         if (!local_cond && (!then_has_store || !else_has_store))
            break;

         for (uint32_t z = 0; z < ctx.wg[2]; ++z) {
            for (uint32_t y = 0; y < ctx.wg[1]; ++y) {
               for (uint32_t x = 0; x < ctx.wg[0]; ++x) {
                  const struct eval_env env = {
                     .iv = NULL,
                     .wg = ctx.wg,
                     .x = x,
                     .y = y,
                     .z = z,
                     .idx = (z * ctx.wg[1] + y) * ctx.wg[0] + x,
                     .iv_val = 0,
                  };
                  if (!eval_cf_node_for_thread(node, &env, 0, &ctx, ctx.covered,
                                               NULL))
                     goto out;
               }
            }
         }
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         struct count_loop cl;
         if (!match_counting_loop(loop, ctx.wg, &cl))
            goto out;
         if (!cl.has_store)
            break;

         for (uint32_t z = 0; z < ctx.wg[2]; ++z) {
            for (uint32_t y = 0; y < ctx.wg[1]; ++y) {
               for (uint32_t x = 0; x < ctx.wg[0]; ++x) {
                  const uint32_t idx = (z * ctx.wg[1] + y) * ctx.wg[0] + x;
                  const struct eval_env init_env = {
                     .iv = NULL,
                     .wg = ctx.wg,
                     .x = x,
                     .y = y,
                     .z = z,
                     .idx = idx,
                     .iv_val = 0,
                  };
                  uint32_t iv_u = 0;
                  if (!eval_u32(cl.init_def, 0, &init_env, &iv_u))
                     goto out;
                  const int64_t iv0 = cl.is_unsigned
                                         ? (int64_t)iv_u
                                         : (int64_t)(int32_t)iv_u;
                  if (iv0 < cl.limit) {
                     const int64_t span = cl.limit - iv0;
                     const int64_t iters = (span + cl.step - 1) / cl.step;
                     if (iters > (int64_t)HK_SHARED_ZERO_INIT_MAX_ITERS)
                        goto out;
                  }

                  int64_t iv = iv0;
                  for (unsigned iter = 0;
                       iter < HK_SHARED_ZERO_INIT_MAX_ITERS && iv < cl.limit;
                       ++iter, iv += cl.step) {
                     const struct eval_env env = {
                        .iv = cl.iv,
                        .wg = ctx.wg,
                        .x = x,
                        .y = y,
                        .z = z,
                        .idx = idx,
                        .iv_val = (uint32_t)iv,
                     };
                     for (nir_cf_node *n = cl.body_first; n != NULL;
                          n = nir_cf_node_next(n)) {
                        if (!eval_cf_node_for_thread(n, &env, 0, &ctx,
                                                     ctx.covered, NULL))
                           goto out;
                     }
                  }
               }
            }
         }
         break;
      }

      default:
         goto out;
      }
   }

out:
   zero_init_ctx_fini(&ctx);
   return result;
}
