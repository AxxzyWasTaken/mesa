/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * CSE identical guarded pure/readonly-load if-diamonds across dominating CF.
 *
 * Unrolled loops with guarded indirections (for example paged or viewed KV
 * lookups in FlashAttention) emit repeated single-block if-diamonds with the
 * same guard condition:
 *
 *    if (cond) {
 *       idx = load_agx(page_table, addr);  // readonly | reorderable
 *       valid = idx < limit;
 *       clamped = valid ? idx : 0;
 *    }
 *    v0 = phi(valid, false);
 *    p0 = phi(clamped, 0);
 *    ... shared-memory stores / workgroup shared barriers / cmat ops ...
 *    if (cond) {
 *       idx2 = load_agx(page_table, addr); // identical!
 *       valid2 = idx2 < limit;
 *       clamped2 = valid2 ? idx2 : 0;
 *    }
 *    v1 = phi(valid2, false);
 *    p1 = phi(clamped2, 0);
 *
 * nir_opt_cse() cannot deduplicate instructions inside the second if because
 * the first if's then-block does not dominate the second if's then-block.
 *
 * Walk the structured CF tree in dominator order, tracking an external-memory
 * hazard epoch (bumped on any non-shared store, non-shared atomic, non-shared
 * barrier, or side-effecting intrinsic). Whenever a dominated single-block
 * if-diamond has the same condition, the same external-memory epoch, only pure
 * ALU / readonly reorderable loads, and all of its merge phis match merge phis
 * of an earlier dominating diamond, rewrite the duplicate phis to reuse the
 * dominating diamond's outputs so dead-CF removes the redundant diamond and
 * its loads.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

#define MAX_DIAMOND_ARM_INSTRS 32
#define MAX_DIAMOND_PHI_HALVES 8

struct def_pair {
   const nir_def *src;
   const nir_def *dst;
};

struct guarded_if_entry {
   nir_if *nif;
   nir_block *then_blk;
   nir_block *else_blk;
   nir_block *merge_blk;
   const nir_def *cond;
   uint32_t mem_epoch;
   unsigned phi_halves;
};

static unsigned
def_halves(const nir_def *def)
{
   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16));
}

static bool
instr_is_diamond_safe(const nir_instr *instr, bool *has_load)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_constant:
         return true;
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
         *has_load = true;
         return true;
      case nir_intrinsic_load_constant_agx: {
         const enum gl_access_qualifier acc =
            nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : 0;
         if (acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
            return false;
         *has_load = true;
         return true;
      }
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant: {
         const enum gl_access_qualifier acc =
            nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : 0;
         if (intr->intrinsic != nir_intrinsic_load_global_constant &&
             (acc & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)) !=
                (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER))
            return false;
         if (acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
            return false;
         *has_load = true;
         return true;
      }
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
instr_has_ext_mem_hazard(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_jump:
   case nir_instr_type_tex:
      return false;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_shared:
      case nir_intrinsic_store_shared:
      case nir_intrinsic_shared_atomic:
      case nir_intrinsic_shared_atomic_swap:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_cmat_muladd_agx:
      case nir_intrinsic_ballot:
      case nir_intrinsic_vote_any:
      case nir_intrinsic_vote_all:
      case nir_intrinsic_vote_ieq:
      case nir_intrinsic_vote_feq:
      case nir_intrinsic_read_invocation:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_shuffle:
      case nir_intrinsic_shuffle_xor:
      case nir_intrinsic_shuffle_up:
      case nir_intrinsic_shuffle_down:
      case nir_intrinsic_quad_broadcast:
      case nir_intrinsic_quad_swap_horizontal:
      case nir_intrinsic_quad_swap_vertical:
      case nir_intrinsic_quad_swap_diagonal:
      case nir_intrinsic_reduce:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_exclusive_scan:
      case nir_intrinsic_elect:
      case nir_intrinsic_first_invocation:
         return false;
      case nir_intrinsic_barrier:
         return (nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared) != 0;
      default:
         return true;
      }
   }
   default:
      return true;
   }
}

static bool
cf_list_has_ext_mem_hazard(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr_has_ext_mem_hazard(instr))
               return true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_ext_mem_hazard(&nif->then_list) ||
             cf_list_has_ext_mem_hazard(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_ext_mem_hazard(&loop->body) ||
             cf_list_has_ext_mem_hazard(&loop->continue_list))
            return true;
         break;
      }
      default:
         return true;
      }
   }
   return false;
}

static bool
const_defs_equal(const nir_def *a, const nir_def *b)
{
   if (a == b)
      return true;
   if (a->bit_size != b->bit_size || a->num_components != b->num_components)
      return false;
   const nir_instr *ia = nir_def_instr(a);
   const nir_instr *ib = nir_def_instr(b);
   if (ia->type != nir_instr_type_load_const ||
       ib->type != nir_instr_type_load_const)
      return false;

   const nir_load_const_instr *ca = nir_instr_as_load_const(ia);
   const nir_load_const_instr *cb = nir_instr_as_load_const(ib);
   for (unsigned i = 0; i < a->num_components; i++) {
      if (nir_const_value_as_uint(ca->value[i], a->bit_size) !=
          nir_const_value_as_uint(cb->value[i], b->bit_size))
         return false;
   }
   return true;
}

static const nir_def *
lookup_mapped_def(const struct def_pair *map, unsigned map_len,
                  const nir_def *def)
{
   for (unsigned i = 0; i < map_len; i++) {
      if (map[i].src == def)
         return map[i].dst;
   }
   return def;
}

static bool
defs_match(const nir_def *d1, const nir_def *d2, const struct def_pair *map,
           unsigned map_len)
{
   const nir_def *mapped = lookup_mapped_def(map, map_len, d2);
   return const_defs_equal(d1, mapped);
}

static bool
alu_srcs_match(const nir_alu_src *s1, const nir_alu_src *s2, unsigned comps,
               const struct def_pair *map, unsigned map_len)
{
   if (!defs_match(s1->src.ssa, s2->src.ssa, map, map_len))
      return false;
   for (unsigned c = 0; c < comps; c++) {
      if (s1->swizzle[c] != s2->swizzle[c])
         return false;
   }
   return true;
}

static bool
instrs_match(const nir_instr *i1, const nir_instr *i2,
             const struct def_pair *map, unsigned map_len)
{
   if (i1->type != i2->type)
      return false;

   switch (i1->type) {
   case nir_instr_type_load_const:
      return const_defs_equal(&nir_instr_as_load_const(i1)->def,
                              &nir_instr_as_load_const(i2)->def);
   case nir_instr_type_undef: {
      const nir_undef_instr *u1 = nir_instr_as_undef(i1);
      const nir_undef_instr *u2 = nir_instr_as_undef(i2);
      return u1->def.bit_size == u2->def.bit_size &&
             u1->def.num_components == u2->def.num_components;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *a1 = nir_instr_as_alu(i1);
      const nir_alu_instr *a2 = nir_instr_as_alu(i2);
      if (a1->op != a2->op ||
          a1->fp_math_ctrl != a2->fp_math_ctrl ||
          a1->def.bit_size != a2->def.bit_size ||
          a1->def.num_components != a2->def.num_components)
         return false;

      const unsigned n = nir_op_infos[a1->op].num_inputs;
      bool direct = true;
      for (unsigned s = 0; s < n; s++) {
         const unsigned comps = nir_ssa_alu_instr_src_components(a1, s);
         if (!alu_srcs_match(&a1->src[s], &a2->src[s], comps, map, map_len)) {
            direct = false;
            break;
         }
      }
      if (direct)
         return true;

      if (n == 2 &&
          (nir_op_infos[a1->op].algebraic_properties &
           NIR_OP_IS_2SRC_COMMUTATIVE)) {
         const unsigned c0 = nir_ssa_alu_instr_src_components(a1, 0);
         const unsigned c1 = nir_ssa_alu_instr_src_components(a1, 1);
         if (c0 == c1 &&
             alu_srcs_match(&a1->src[0], &a2->src[1], c0, map, map_len) &&
             alu_srcs_match(&a1->src[1], &a2->src[0], c1, map, map_len))
            return true;
      }
      return false;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *n1 = nir_instr_as_intrinsic(i1);
      const nir_intrinsic_instr *n2 = nir_instr_as_intrinsic(i2);
      if (n1->intrinsic != n2->intrinsic ||
          n1->num_components != n2->num_components ||
          n1->def.bit_size != n2->def.bit_size ||
          n1->def.num_components != n2->def.num_components)
         return false;

      const nir_intrinsic_info *info = &nir_intrinsic_infos[n1->intrinsic];
      const unsigned acc_slot = info->index_map[NIR_INTRINSIC_ACCESS];
      for (unsigned i = 0; i < info->num_index_slots; i++) {
         if (acc_slot && i == acc_slot - 1)
            continue;
         if (n1->const_index[i] != n2->const_index[i])
            return false;
      }
      for (unsigned s = 0; s < info->num_srcs; s++) {
         if (!defs_match(n1->src[s].ssa, n2->src[s].ssa, map, map_len))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static bool
match_arm_block(const nir_block *arm1, const nir_block *arm2,
                struct def_pair *map, unsigned *map_len)
{
   nir_foreach_instr(i2, arm2) {
      if (i2->type == nir_instr_type_load_const)
         continue;
      const nir_def *d2 = nir_instr_def(i2);
      if (!d2)
         return false;

      const nir_def *matched = NULL;
      nir_foreach_instr(i1, arm1) {
         if (instrs_match(i1, i2, map, *map_len)) {
            matched = nir_instr_def(i1);
            break;
         }
      }
      if (!matched || *map_len >= MAX_DIAMOND_ARM_INSTRS)
         return false;

      map[(*map_len)++] = (struct def_pair){.src = d2, .dst = matched};
   }
   return true;
}

static const nir_def *
phi_src_for_block(const nir_phi_instr *phi, const nir_block *blk)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == blk)
         return src->src.ssa;
   }
   return NULL;
}

static bool
try_cse_diamond_against(const struct guarded_if_entry *e1,
                        const struct guarded_if_entry *e2)
{
   struct def_pair then_map[MAX_DIAMOND_ARM_INSTRS];
   struct def_pair else_map[MAX_DIAMOND_ARM_INSTRS];
   unsigned then_len = 0, else_len = 0;

   if (!match_arm_block(e1->then_blk, e2->then_blk, then_map, &then_len))
      return false;
   if (!match_arm_block(e1->else_blk, e2->else_blk, else_map, &else_len))
      return false;

   /* Verify every phi in e2->merge_blk matches a phi in e1->merge_blk before
    * mutating anything so we never leave a half-rewritten diamond. */
   struct {
      nir_phi_instr *phi2;
      nir_def *repl;
   } rewrites[MAX_DIAMOND_PHI_HALVES];
   unsigned nr_rewrites = 0;

   nir_foreach_phi(phi2, e2->merge_blk) {
      const nir_def *t2 = phi_src_for_block(phi2, e2->then_blk);
      const nir_def *el2 = phi_src_for_block(phi2, e2->else_blk);
      if (!t2 || !el2)
         return false;

      nir_def *repl = NULL;
      nir_foreach_phi(phi1, e1->merge_blk) {
         if (phi1->def.bit_size != phi2->def.bit_size ||
             phi1->def.num_components != phi2->def.num_components)
            continue;
         const nir_def *t1 = phi_src_for_block(phi1, e1->then_blk);
         const nir_def *el1 = phi_src_for_block(phi1, e1->else_blk);
         if (!t1 || !el1)
            continue;
         if (defs_match(t1, t2, then_map, then_len) &&
             defs_match(el1, el2, else_map, else_len)) {
            repl = &phi1->def;
            break;
         }
      }
      if (!repl || nr_rewrites >= ARRAY_SIZE(rewrites))
         return false;

      rewrites[nr_rewrites].phi2 = phi2;
      rewrites[nr_rewrites].repl = repl;
      nr_rewrites++;
   }

   if (nr_rewrites == 0)
      return false;

   for (unsigned i = 0; i < nr_rewrites; i++) {
      nir_def_rewrite_uses(&rewrites[i].phi2->def, rewrites[i].repl);
      nir_instr_remove(&rewrites[i].phi2->instr);
   }

   return true;
}

static bool
analyze_diamond(nir_if *nif, uint32_t mem_epoch,
                struct guarded_if_entry *out)
{
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   if (nir_block_ends_in_jump(then_blk) || nir_block_ends_in_jump(else_blk))
      return false;

   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;
   nir_block *merge_blk = nir_cf_node_as_block(next);

   unsigned nr_phis = 0;
   unsigned phi_halves = 0;
   nir_foreach_phi(phi, merge_blk) {
      nr_phis++;
      phi_halves += def_halves(&phi->def);
   }
   if (nr_phis == 0 || phi_halves > MAX_DIAMOND_PHI_HALVES)
      return false;

   bool has_load = false;
   unsigned then_cnt = 0;
   nir_foreach_instr(instr, then_blk) {
      if (++then_cnt > MAX_DIAMOND_ARM_INSTRS ||
          !instr_is_diamond_safe(instr, &has_load))
         return false;
   }
   unsigned else_cnt = 0;
   nir_foreach_instr(instr, else_blk) {
      if (++else_cnt > MAX_DIAMOND_ARM_INSTRS ||
          !instr_is_diamond_safe(instr, &has_load))
         return false;
   }

   if (!has_load)
      return false;

   *out = (struct guarded_if_entry){
      .nif = nif,
      .then_blk = then_blk,
      .else_blk = else_blk,
      .merge_blk = merge_blk,
      .cond = nif->condition.ssa,
      .mem_epoch = mem_epoch,
      .phi_halves = phi_halves,
   };
   return true;
}

static bool
walk_cf_list(struct exec_list *cf_list, struct util_dynarray *entries,
             uint32_t *mem_epoch)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr_has_ext_mem_hazard(instr))
               (*mem_epoch)++;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         struct guarded_if_entry cand;
         if (analyze_diamond(nif, *mem_epoch, &cand)) {
            bool matched = false;
            util_dynarray_foreach(entries, struct guarded_if_entry, prev) {
               if (prev->cond == cand.cond &&
                   prev->mem_epoch == cand.mem_epoch &&
                   try_cse_diamond_against(prev, &cand)) {
                  matched = true;
                  progress = true;
                  break;
               }
            }
            if (!matched)
               util_dynarray_append(entries, cand);
            /* Safe diamonds have no external-memory hazards and no nested CF. */
            break;
         }

         const unsigned mark = entries->size;
         const uint32_t pre_epoch = *mem_epoch;
         progress |= walk_cf_list(&nif->then_list, entries, mem_epoch);
         entries->size = mark;
         uint32_t else_epoch = pre_epoch;
         progress |= walk_cf_list(&nif->else_list, entries, &else_epoch);
         entries->size = mark;
         if (*mem_epoch != pre_epoch || else_epoch != pre_epoch)
            *mem_epoch = MAX2(*mem_epoch, else_epoch) + 1;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         const bool hazard =
            cf_list_has_ext_mem_hazard(&loop->body) ||
            cf_list_has_ext_mem_hazard(&loop->continue_list);
         if (hazard)
            (*mem_epoch)++;
         const unsigned mark = entries->size;
         progress |= walk_cf_list(&loop->body, entries, mem_epoch);
         entries->size = mark;
         progress |= walk_cf_list(&loop->continue_list, entries, mem_epoch);
         entries->size = mark;
         if (hazard)
            (*mem_epoch)++;
         break;
      }
      default:
         (*mem_epoch)++;
         break;
      }
   }

   return progress;
}

bool
agx_nir_opt_cse_guarded_ifs(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray entries = UTIL_DYNARRAY_INIT;
      uint32_t mem_epoch = 0;

      const bool impl_progress = walk_cf_list(&impl->body, &entries, &mem_epoch);
      util_dynarray_fini(&entries);

      progress |= nir_progress(impl_progress, impl,
                               nir_metadata_control_flow);
   }

   return progress;
}

#define MAX_SIBLING_ALU_EXPRS 256
#define MAX_HOISTED_ALU_ROOTS 8

struct alu_leaf_key {
   uint8_t kind; /* 0 = ssa, 1 = const, 2 = expr */
   uint8_t bit_size;
   uint8_t num_components;
   uint8_t swizzle;
   uint64_t val; /* pointer bits for ssa, u64 for const, expr_id for expr */
};

struct sibling_alu_expr {
   nir_op op;
   uint8_t fp_math_ctrl;
   uint8_t bit_size;
   uint8_t num_components;
   uint8_t nr_srcs;
   struct alu_leaf_key srcs[4];
   unsigned first_if_idx;
   unsigned last_if_idx;
   unsigned if_count;
   unsigned tree_ops;
   bool all_uses_in_shared_parent;
   nir_def *hoisted_def;
};

struct sibling_alu_occ {
   unsigned expr_id;
   unsigned if_idx;
   nir_alu_instr *alu;
};

static bool
alu_op_is_hoistable(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
   case nir_op_fdiv:
   case nir_op_fmod:
   case nir_op_frem:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fpow:
      return false;
   default:
      return true;
   }
}

static bool
leaf_key_equal(struct alu_leaf_key a, struct alu_leaf_key b)
{
   return a.kind == b.kind && a.bit_size == b.bit_size &&
          a.num_components == b.num_components && a.swizzle == b.swizzle &&
          a.val == b.val;
}

static bool
leaf_key_less(struct alu_leaf_key a, struct alu_leaf_key b)
{
   if (a.kind != b.kind)
      return a.kind < b.kind;
   if (a.bit_size != b.bit_size)
      return a.bit_size < b.bit_size;
   if (a.num_components != b.num_components)
      return a.num_components < b.num_components;
   if (a.swizzle != b.swizzle)
      return a.swizzle < b.swizzle;
   return a.val < b.val;
}

static bool
expr_equal(const struct sibling_alu_expr *a, const struct sibling_alu_expr *b)
{
   if (a->op != b->op || a->fp_math_ctrl != b->fp_math_ctrl ||
       a->bit_size != b->bit_size || a->num_components != b->num_components ||
       a->nr_srcs != b->nr_srcs)
      return false;
   for (unsigned i = 0; i < a->nr_srcs; i++) {
      if (!leaf_key_equal(a->srcs[i], b->srcs[i]))
         return false;
   }
   return true;
}

static bool
expr_leaves_dominate(const struct sibling_alu_expr *exprs, unsigned id,
                     nir_block *target_blk)
{
   const struct sibling_alu_expr *e = &exprs[id];
   for (unsigned i = 0; i < e->nr_srcs; i++) {
      if (e->srcs[i].kind == 0) {
         const nir_def *def = (const nir_def *)(uintptr_t)e->srcs[i].val;
         if (!nir_block_dominates(nir_def_instr(def)->block, target_blk))
            return false;
      } else if (e->srcs[i].kind == 2) {
         if (!expr_leaves_dominate(exprs, (unsigned)e->srcs[i].val, target_blk))
            return false;
      }
   }
   return true;
}

static nir_def *
materialize_expr(nir_builder *b, struct sibling_alu_expr *exprs, unsigned id,
                 nir_block *target_blk)
{
   struct sibling_alu_expr *e = &exprs[id];
   if (e->hoisted_def &&
       nir_block_dominates(nir_def_instr(e->hoisted_def)->block, target_blk))
      return e->hoisted_def;

   nir_alu_instr *alu = nir_alu_instr_create(b->shader, e->op);
   alu->fp_math_ctrl = e->fp_math_ctrl;
   nir_def_init(&alu->instr, &alu->def, e->num_components, e->bit_size);

   for (unsigned i = 0; i < e->nr_srcs; i++) {
      nir_def *sdef = NULL;
      if (e->srcs[i].kind == 0) {
         sdef = (nir_def *)(uintptr_t)e->srcs[i].val;
      } else if (e->srcs[i].kind == 1) {
         nir_const_value cv =
            nir_const_value_for_raw_uint(e->srcs[i].val, e->srcs[i].bit_size);
         sdef = nir_build_imm(b, 1, e->srcs[i].bit_size, &cv);
      } else {
         sdef = materialize_expr(b, exprs, (unsigned)e->srcs[i].val, target_blk);
      }
      alu->src[i].src = nir_src_for_ssa(sdef);
      alu->src[i].swizzle[0] = e->srcs[i].swizzle;
   }

   nir_builder_instr_insert(b, &alu->instr);
   if (!e->hoisted_def ||
       nir_block_dominates(target_blk, nir_def_instr(e->hoisted_def)->block))
      e->hoisted_def = &alu->def;
   return &alu->def;
}

static bool
hoist_shared_sibling_if_alu_in_list(nir_builder *b, struct exec_list *cf_list)
{
   bool progress = false;

   /* Recurse into nested CF first. */
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_shared_sibling_if_alu_in_list(b, &nif->then_list);
         progress |= hoist_shared_sibling_if_alu_in_list(b, &nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_shared_sibling_if_alu_in_list(b, &loop->body);
         progress |=
            hoist_shared_sibling_if_alu_in_list(b, &loop->continue_list);
      }
   }

   struct util_dynarray ifs = UTIL_DYNARRAY_INIT;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      if (!exec_list_is_singular(&nif->then_list))
         continue;
      nir_block *then_blk = nir_if_first_then_block(nif);
      if (nir_block_ends_in_jump(then_blk))
         continue;
      util_dynarray_append(&ifs, nif);
   }

   const unsigned nr_ifs = util_dynarray_num_elements(&ifs, nir_if *);
   if (nr_ifs < 2) {
      util_dynarray_fini(&ifs);
      return progress;
   }

   nir_if **if_arr = ifs.data;
   struct sibling_alu_expr *exprs =
      rzalloc_array(NULL, struct sibling_alu_expr, MAX_SIBLING_ALU_EXPRS);
   unsigned nr_exprs = 0;
   struct util_dynarray occs = UTIL_DYNARRAY_INIT;

   /* Per-if map from local alu def -> expr_id */
   struct {
      const nir_def *def;
      unsigned expr_id;
   } local_map[256];

   for (unsigned k = 0; k < nr_ifs; k++) {
      nir_block *then_blk = nir_if_first_then_block(if_arr[k]);
      unsigned local_len = 0;

      nir_foreach_instr(instr, then_blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size > 32 ||
             !alu_op_is_hoistable(alu->op))
            continue;

         const unsigned n = nir_op_infos[alu->op].num_inputs;
         if (n == 0 || n > 4)
            continue;

         struct sibling_alu_expr key = {
            .op = alu->op,
            .fp_math_ctrl = alu->fp_math_ctrl,
            .bit_size = alu->def.bit_size,
            .num_components = 1,
            .nr_srcs = n,
         };

         bool ok = true;
         unsigned tree_ops = 1;
         for (unsigned s = 0; s < n; s++) {
            /* Only single-component sources are keyed/reconstructed; reject
             * scalar-output vector-input ops such as fdot* or pack_32_2x16
             * whose multi-channel swizzles cannot be represented by swizzle[0]. */
            if (nir_ssa_alu_instr_src_components(alu, s) != 1) {
               ok = false;
               break;
            }
            const nir_def *sdef = alu->src[s].src.ssa;
            const uint8_t sw = alu->src[s].swizzle[0];
            const nir_instr *sinstr = nir_def_instr(sdef);

            if (sinstr->type == nir_instr_type_load_const) {
               const nir_load_const_instr *lc =
                  nir_instr_as_load_const(sinstr);
               key.srcs[s] = (struct alu_leaf_key){
                  .kind = 1,
                  .bit_size = sdef->bit_size,
                  .num_components = 1,
                  .swizzle = 0,
                  .val = nir_const_value_as_uint(lc->value[sw], sdef->bit_size),
               };
            } else if (sinstr->block == then_blk) {
               bool found = false;
               for (unsigned li = 0; li < local_len; li++) {
                  if (local_map[li].def == sdef) {
                     const unsigned cid = local_map[li].expr_id;
                     key.srcs[s] = (struct alu_leaf_key){
                        .kind = 2,
                        .bit_size = sdef->bit_size,
                        .num_components = 1,
                        .swizzle = sw,
                        .val = cid,
                     };
                     tree_ops = MIN2(16u, tree_ops + exprs[cid].tree_ops);
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  ok = false;
                  break;
               }
            } else {
               key.srcs[s] = (struct alu_leaf_key){
                  .kind = 0,
                  .bit_size = sdef->bit_size,
                  .num_components = sdef->num_components,
                  .swizzle = sw,
                  .val = (uint64_t)(uintptr_t)sdef,
               };
            }
         }
         if (!ok)
            continue;

         if (n == 2 &&
             (nir_op_infos[alu->op].algebraic_properties &
              NIR_OP_IS_2SRC_COMMUTATIVE) &&
             leaf_key_less(key.srcs[1], key.srcs[0])) {
            struct alu_leaf_key tmp = key.srcs[0];
            key.srcs[0] = key.srcs[1];
            key.srcs[1] = tmp;
         }

         unsigned eid = UINT_MAX;
         for (unsigned ei = 0; ei < nr_exprs; ei++) {
            if (expr_equal(&exprs[ei], &key)) {
               eid = ei;
               break;
            }
         }
         if (eid == UINT_MAX) {
            if (nr_exprs >= MAX_SIBLING_ALU_EXPRS)
               continue;
            eid = nr_exprs++;
            exprs[eid] = key;
            exprs[eid].first_if_idx = k;
            exprs[eid].last_if_idx = k;
            exprs[eid].if_count = 1;
            exprs[eid].tree_ops = tree_ops;
            exprs[eid].all_uses_in_shared_parent = true;
         } else if (exprs[eid].last_if_idx != k) {
            exprs[eid].last_if_idx = k;
            exprs[eid].if_count++;
         }

         if (local_len < ARRAY_SIZE(local_map)) {
            local_map[local_len].def = &alu->def;
            local_map[local_len].expr_id = eid;
            local_len++;
         }
         struct sibling_alu_occ occ = {.expr_id = eid, .if_idx = k, .alu = alu};
         util_dynarray_append(&occs, occ);
      }
   }

   /* Determine which shared exprs are strictly internal to a larger shared
    * parent expression so we only hoist maximal shared roots. */
   const unsigned nr_occs =
      util_dynarray_num_elements(&occs, struct sibling_alu_occ);
   struct sibling_alu_occ *occ_arr = occs.data;

   for (unsigned oi = 0; oi < nr_occs; oi++) {
      const unsigned eid = occ_arr[oi].expr_id;
      if (exprs[eid].if_count < 2)
         continue;
      nir_alu_instr *alu = occ_arr[oi].alu;
      nir_block *blk = alu->instr.block;

      nir_foreach_use_including_if(use, &alu->def) {
         bool parent_shared = false;
         if (!nir_src_is_if(use)) {
            nir_instr *parent = nir_src_use_instr(use);
            if (parent->block == blk && parent->type == nir_instr_type_alu) {
               nir_alu_instr *palu = nir_instr_as_alu(parent);
               for (unsigned oj = oi + 1;
                    oj < nr_occs && occ_arr[oj].if_idx == occ_arr[oi].if_idx;
                    oj++) {
                  if (occ_arr[oj].alu == palu &&
                      exprs[occ_arr[oj].expr_id].if_count >= 2) {
                     parent_shared = true;
                     break;
                  }
               }
            }
         }
         if (!parent_shared) {
            exprs[eid].all_uses_in_shared_parent = false;
            break;
         }
      }
   }

   /* Greedily pick up to MAX_HOISTED_ALU_ROOTS maximal shared roots with
    * highest saved ops = (if_count - 1) * tree_ops >= 4. */
   unsigned chosen[MAX_HOISTED_ALU_ROOTS];
   unsigned nr_chosen = 0;
   bool picked[MAX_SIBLING_ALU_EXPRS] = {false};

   while (nr_chosen < MAX_HOISTED_ALU_ROOTS) {
      unsigned best_eid = UINT_MAX;
      unsigned best_score = 3; /* require >= 4 ops saved */
      for (unsigned ei = 0; ei < nr_exprs; ei++) {
         if (picked[ei] || exprs[ei].if_count < 2 ||
             exprs[ei].all_uses_in_shared_parent)
            continue;
         const unsigned score = (exprs[ei].if_count - 1) * exprs[ei].tree_ops;
         if (score <= best_score)
            continue;
         nir_cf_node *prev =
            nir_cf_node_prev(&if_arr[exprs[ei].first_if_idx]->cf_node);
         if (!prev || prev->type != nir_cf_node_block)
            continue;
         if (!expr_leaves_dominate(exprs, ei, nir_cf_node_as_block(prev)))
            continue;
         best_score = score;
         best_eid = ei;
      }
      if (best_eid == UINT_MAX)
         break;
      picked[best_eid] = true;
      chosen[nr_chosen++] = best_eid;
   }

   /* Sort chosen roots by first_if_idx ascending so shared sub-expressions
    * materialized for an earlier root dominate later roots. */
   for (unsigned i = 1; i < nr_chosen; i++) {
      unsigned key_eid = chosen[i];
      unsigned j = i;
      while (j > 0 && exprs[chosen[j - 1]].first_if_idx >
                         exprs[key_eid].first_if_idx) {
         chosen[j] = chosen[j - 1];
         j--;
      }
      chosen[j] = key_eid;
   }

   for (unsigned ci = 0; ci < nr_chosen; ci++) {
      const unsigned eid = chosen[ci];
      nir_if *first_if = if_arr[exprs[eid].first_if_idx];
      nir_block *pre_blk =
         nir_cf_node_as_block(nir_cf_node_prev(&first_if->cf_node));
      b->cursor = nir_after_block_before_jump(pre_blk);
      nir_def *hoisted = materialize_expr(b, exprs, eid, pre_blk);

      for (unsigned oi = 0; oi < nr_occs; oi++) {
         if (occ_arr[oi].expr_id == eid) {
            nir_def_rewrite_uses(&occ_arr[oi].alu->def, hoisted);
            progress = true;
         }
      }
   }

   ralloc_free(exprs);
   util_dynarray_fini(&occs);
   util_dynarray_fini(&ifs);
   return progress;
}

bool
agx_nir_opt_hoist_sibling_if_alu(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      const bool impl_progress =
         hoist_shared_sibling_if_alu_in_list(&b, &impl->body);
      progress |= nir_progress(impl_progress, impl,
                               nir_metadata_control_flow);
   }

   return progress;
}
