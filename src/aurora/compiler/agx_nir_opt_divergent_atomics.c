/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Subgroup coalescing for dead-return 32-bit global atomics with divergent
 * addresses.
 *
 * nir_opt_uniform_atomics() only optimizes atomics whose address is statically
 * subgroup-uniform. Shaders frequently execute dead-return associative global
 * atomics (such as texture residency/feedback counters, histogram updates, or
 * bin accumulators) with a uniform base pointer and a dynamically convergent
 * index (e.g. a 16-bit texture or material ID). Without coalescing, up to 32
 * lanes in a SIMD group issue serialized coherent global atomics to the same
 * 4-byte address.
 *
 * For each eligible dead-return 32-bit global_atomic_agx, this pass peels up
 * to two active address groups per subgroup before executing a single
 * predicated global_atomic_agx in parallel across all elected group leaders and
 * any remaining distinct-address lanes:
 *   - Broadcasts the elected lane's address key using
 *     nir_reduce(bcsel(elect, key, 0), iadd), avoiding shuffles and their
 *     shader-wide divergent-shuffle scratch register reservation.
 *   - Combines matching lanes using popcount(ballot(same)) for uniform-value
 *     iadd/ixor, zero-reduction forwarding for uniform-value idempotent ops
 *     (imin/imax/umin/umax/iand/ior/xchg), or a single native 32-bit
 *     nir_reduce() for divergent values.
 *   - Skips the second peel via hardware jmp_exec_none when all active lanes
 *     share one address, collapses two-address groups to two parallel atomics,
 *     and falls through in parallel (never serializing in a loop) when every
 *     lane targets a distinct address.
 */

#include <limits.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

#define AGX_DIVERGENT_ATOMIC_MAX_PEELS 2u

struct divergent_atomic_cand {
   nir_intrinsic_instr *intr;
   nir_scalar key_idx;
   bool base_div;
   bool idx_div;
   bool val_div;
};

struct peel_result {
   nir_def *do_atomic;
   nir_def *val;
};

static bool
cf_node_is_inside_loop(const nir_cf_node *node, const nir_loop *loop)
{
   for (const nir_cf_node *n = node; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
same_execution_at_if(const nir_instr *def_instr, const nir_if *nif)
{
   for (const nir_cf_node *n = def_instr->block->cf_node.parent; n;
        n = n->parent) {
      if (n->type == nir_cf_node_loop &&
          !cf_node_is_inside_loop(&nif->cf_node, nir_cf_node_as_loop(n)))
         return false;
   }
   return true;
}

static unsigned
get_invocation_dim(nir_scalar scalar, const nir_if *nif,
                   const nir_block *cond_block)
{
   if (!nir_def_is_divergent_at_use_block(scalar.def, cond_block))
      return 0;

   if (nir_scalar_is_intrinsic(scalar)) {
      switch (nir_scalar_intrinsic_op(scalar)) {
      case nir_intrinsic_load_subgroup_invocation:
         return 0x8;
      case nir_intrinsic_load_active_subgroup_invocation_agx:
         return same_execution_at_if(nir_def_instr(scalar.def), nif) ? 0x8 : 0;
      case nir_intrinsic_load_global_invocation_index:
      case nir_intrinsic_load_local_invocation_index:
         return 0x7;
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
         return 1u << scalar.comp;
      default:
         break;
      }
   } else if (nir_scalar_is_alu(scalar)) {
      nir_op op = nir_scalar_alu_op(scalar);
      if (op == nir_op_iadd || op == nir_op_imul) {
         nir_scalar s0 = nir_scalar_chase_alu_src(scalar, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(scalar, 1);
         unsigned d0 = get_invocation_dim(s0, nif, cond_block);
         if (!d0 && nir_def_is_divergent_at_use_block(s0.def, cond_block))
            return 0;
         unsigned d1 = get_invocation_dim(s1, nif, cond_block);
         if (!d1 && nir_def_is_divergent_at_use_block(s1.def, cond_block))
            return 0;
         return d0 | d1;
      } else if (op == nir_op_ishl) {
         nir_scalar s0 = nir_scalar_chase_alu_src(scalar, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(scalar, 1);
         return nir_def_is_divergent_at_use_block(s1.def, cond_block)
                   ? 0
                   : get_invocation_dim(s0, nif, cond_block);
      } else if (op == nir_op_mov || op == nir_op_u2u16 || op == nir_op_u2u32 ||
                 op == nir_op_u2u64 || op == nir_op_i2i16 ||
                 op == nir_op_i2i32 || op == nir_op_i2i64) {
         nir_scalar s0 = nir_scalar_chase_alu_src(scalar, 0);
         if (scalar.def->bit_size >= s0.def->bit_size)
            return get_invocation_dim(s0, nif, cond_block);
      }
   }

   return 0;
}

static unsigned
match_invocation_comparison(nir_scalar scalar, const nir_if *nif,
                            const nir_block *cond_block, bool expect_true,
                            unsigned depth)
{
   if (depth == 0)
      return 0;

   scalar = nir_scalar_chase_movs(scalar);
   if (nir_scalar_is_alu(scalar)) {
      nir_op op = nir_scalar_alu_op(scalar);
      if (op == nir_op_inot) {
         return match_invocation_comparison(nir_scalar_chase_alu_src(scalar, 0),
                                            nif, cond_block, !expect_true,
                                            depth - 1);
      } else if ((expect_true && op == nir_op_iand) ||
                 (!expect_true && op == nir_op_ior)) {
         return match_invocation_comparison(nir_scalar_chase_alu_src(scalar, 0),
                                            nif, cond_block, expect_true,
                                            depth - 1) |
                match_invocation_comparison(nir_scalar_chase_alu_src(scalar, 1),
                                            nif, cond_block, expect_true,
                                            depth - 1);
      } else if (op == nir_op_bcsel && scalar.def->bit_size == 1) {
         nir_scalar s0 = nir_scalar_chase_alu_src(scalar, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(scalar, 1);
         nir_scalar s2 = nir_scalar_chase_alu_src(scalar, 2);
         if (expect_true) {
            if (nir_scalar_is_const(s2) && !nir_scalar_as_bool(s2)) {
               return match_invocation_comparison(s0, nif, cond_block, true,
                                                  depth - 1) |
                      match_invocation_comparison(s1, nif, cond_block, true,
                                                  depth - 1);
            }
            if (nir_scalar_is_const(s1) && !nir_scalar_as_bool(s1)) {
               return match_invocation_comparison(s0, nif, cond_block, false,
                                                  depth - 1) |
                      match_invocation_comparison(s2, nif, cond_block, true,
                                                  depth - 1);
            }
         } else {
            if (nir_scalar_is_const(s1) && nir_scalar_as_bool(s1)) {
               return match_invocation_comparison(s0, nif, cond_block, false,
                                                  depth - 1) |
                      match_invocation_comparison(s2, nif, cond_block, false,
                                                  depth - 1);
            }
            if (nir_scalar_is_const(s2) && nir_scalar_as_bool(s2)) {
               return match_invocation_comparison(s0, nif, cond_block, true,
                                                  depth - 1) |
                      match_invocation_comparison(s1, nif, cond_block, false,
                                                  depth - 1);
            }
         }
      } else if ((expect_true && op == nir_op_ieq) ||
                 (!expect_true && op == nir_op_ine)) {
         nir_scalar s0 = nir_scalar_chase_alu_src(scalar, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(scalar, 1);
         if (!nir_def_is_divergent_at_use_block(s0.def, cond_block))
            return get_invocation_dim(s1, nif, cond_block);
         if (!nir_def_is_divergent_at_use_block(s1.def, cond_block))
            return get_invocation_dim(s0, nif, cond_block);
      }
   } else if (expect_true && nir_def_is_intrinsic(scalar.def)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(scalar.def);
      if (intr->intrinsic == nir_intrinsic_elect) {
         return same_execution_at_if(nir_def_instr(scalar.def), nif) ? 0x8 : 0;
      } else if (intr->intrinsic == nir_intrinsic_inverse_ballot) {
         unsigned bitcount = 0;
         for (unsigned i = 0; i < intr->src[0].ssa->num_components; i++) {
            nir_scalar c = nir_scalar_resolved(intr->src[0].ssa, i);
            if (!nir_scalar_is_const(c))
               return 0;
            bitcount += util_bitcount64(nir_scalar_as_uint(c));
         }
         if (bitcount <= 1)
            return 0x8;
      }
   }

   return 0;
}

static bool
is_atomic_single_lane(const nir_shader *shader, const nir_intrinsic_instr *intr)
{
   unsigned dims = 0;
   for (const nir_cf_node *cf = &intr->instr.block->cf_node; cf;
        cf = cf->parent) {
      if (cf->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(cf);
         const nir_block *first_then = nir_if_first_then_block((nir_if *)nif);
         const nir_block *last_then = nir_if_last_then_block((nir_if *)nif);
         bool within_then = intr->instr.block->index >= first_then->index &&
                            intr->instr.block->index <= last_then->index;
         const nir_block *cond_block = nir_src_get_block(&nif->condition);

         nir_scalar cond = {nif->condition.ssa, 0};
         dims |=
            match_invocation_comparison(cond, nif, cond_block, within_then, 16);
      }
   }

   if (mesa_shader_stage_uses_workgroup(shader->info.stage)) {
      unsigned dims_needed = 0;
      for (unsigned i = 0; i < 3; i++) {
         dims_needed |= (shader->info.workgroup_size_variable ||
                         shader->info.workgroup_size[i] > 1)
                        << i;
      }
      /* As in nir_opt_uniform_atomics(): a component that is uniform does not
       * tell lanes of the subgroup apart. */
      dims_needed &= ~nir_uniform_local_invocation_id_components(
         shader, shader->options->divergence_analysis_options);
      if ((dims & dims_needed) == dims_needed)
         return true;
   }

   return (dims & 0x8) != 0;
}

static bool
atomic_op_supported(nir_atomic_op op, bool val_div)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umin:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
      return true;
   case nir_atomic_op_xchg:
      return !val_div;
   default:
      return false;
   }
}

static uint32_t
atomic_op_identity(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_umax:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
      return 0u;
   case nir_atomic_op_imin:
      return (uint32_t)INT32_MAX;
   case nir_atomic_op_imax:
      return (uint32_t)INT32_MIN;
   case nir_atomic_op_umin:
   case nir_atomic_op_iand:
      return UINT32_MAX;
   default:
      UNREACHABLE("unsupported divergent atomic op");
   }
}

/* Narrow a 32-bit divergent index to an injective 16-bit comparison key when
 * it is a zero- or sign-extension from 16-bit (optionally offset by an
 * add/sub/xor operand that is subgroup-uniform at the atomic's use block).
 * Comparing the 16-bit key halves register footprint on the broadcast reduction
 * and comparison while preserving exact address equality.
 */
static nir_scalar
select_index_key(nir_def *idx, const nir_block *use_block)
{
   nir_scalar orig = nir_get_scalar(idx, 0);
   nir_scalar s = nir_scalar_chase_movs(orig);

   for (unsigned depth = 0; depth < 2 && nir_scalar_is_alu(s); ++depth) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_u2u32 || op == nir_op_i2i32) {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (inner.def->bit_size == 16)
            return inner;
         return orig;
      }

      if (op == nir_op_iadd || op == nir_op_ixor || op == nir_op_isub) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar c = nir_scalar_chase_alu_src(s, 1);
         const bool a_div =
            nir_def_is_divergent_at_use_block(a.def, use_block);
         const bool c_div =
            nir_def_is_divergent_at_use_block(c.def, use_block);
         if (!a_div && c_div) {
            s = nir_scalar_chase_movs(c);
            continue;
         }
         if (!c_div && a_div) {
            s = nir_scalar_chase_movs(a);
            continue;
         }
      }
      break;
   }

   return orig;
}

/* Broadcast a 16- or 32-bit scalar from the unique active lane where `elect`
 * is true using a single native integer sum reduction. Inactive lanes are
 * excluded by hardware and every non-elected active lane contributes zero, so
 * the reduction equals the elected lane's bits without emitting a shuffle.
 */
static nir_def *
broadcast_elected(nir_builder *b, nir_def *elect, nir_def *x)
{
   nir_def *masked = nir_bcsel(b, elect, x, nir_imm_intN_t(b, 0, x->bit_size));
   return nir_reduce(b, masked, .reduction_op = nir_op_iadd);
}

static nir_def *
match_elected_address(nir_builder *b, nir_def *elect, nir_def *base,
                      bool base_div, nir_def *key_idx, bool idx_div)
{
   nir_def *same = NULL;

   if (base_div) {
      nir_def *lo = nir_unpack_64_2x32_split_x(b, base);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, base);
      nir_def *eq_lo = nir_ieq(b, lo, broadcast_elected(b, elect, lo));
      nir_def *eq_hi = nir_ieq(b, hi, broadcast_elected(b, elect, hi));
      same = nir_iand(b, eq_lo, eq_hi);
   }

   if (idx_div) {
      nir_def *eq_idx =
         nir_ieq(b, key_idx, broadcast_elected(b, elect, key_idx));
      same = same ? nir_iand(b, same, eq_idx) : eq_idx;
   }

   assert(same != NULL);
   return same;
}

static void
combine_matching_lanes(nir_builder *b, nir_atomic_op atomic_op, nir_def *same,
                       nir_def *val, bool val_div, nir_def *elect,
                       nir_def **do_leader_out, nir_def **comb_out)
{
   switch (atomic_op) {
   case nir_atomic_op_iadd:
      if (!val_div) {
         nir_def *mask = nir_ballot(b, 1, 32, same);
         nir_def *cnt = nir_bit_count(b, mask);
         nir_scalar vs = nir_scalar_resolved(val, 0);
         if (nir_scalar_is_const(vs)) {
            uint32_t c = (uint32_t)nir_scalar_as_uint(vs);
            if (c == 1u)
               *comb_out = cnt;
            else if (c == 0u)
               *comb_out = val;
            else
               *comb_out = nir_imul_imm(b, cnt, c);
         } else {
            *comb_out = nir_imul(b, cnt, val);
         }
         *do_leader_out = elect;
      } else {
         nir_def *masked = nir_bcsel(b, same, val, nir_imm_int(b, 0));
         *comb_out = nir_reduce(b, masked, .reduction_op = nir_op_iadd);
         *do_leader_out = elect;
      }
      return;

   case nir_atomic_op_imin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umin:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
      if (!val_div) {
         *comb_out = val;
         *do_leader_out = elect;
      } else {
         nir_def *ident = nir_imm_int(b, atomic_op_identity(atomic_op));
         nir_def *masked = nir_bcsel(b, same, val, ident);
         *comb_out = nir_reduce(b, masked,
                                .reduction_op = nir_atomic_op_to_alu(atomic_op));
         *do_leader_out = elect;
      }
      return;

   case nir_atomic_op_ixor:
      if (!val_div) {
         nir_def *mask = nir_ballot(b, 1, 32, same);
         nir_def *cnt = nir_bit_count(b, mask);
         nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, cnt, 1u), 0u);
         *comb_out = val;
         *do_leader_out = nir_iand(b, elect, odd);
      } else {
         nir_def *masked = nir_bcsel(b, same, val, nir_imm_int(b, 0));
         *comb_out = nir_reduce(b, masked, .reduction_op = nir_op_ixor);
         *do_leader_out = elect;
      }
      return;

   case nir_atomic_op_xchg:
      assert(!val_div);
      *comb_out = val;
      *do_leader_out = elect;
      return;

   default:
      UNREACHABLE("unsupported divergent atomic op");
   }
}

static struct peel_result
emit_peel_chain(nir_builder *b, nir_atomic_op atomic_op, nir_def *base,
                bool base_div, nir_def *key_idx, bool idx_div, nir_def *val,
                bool val_div, unsigned peels_left)
{
   assert(peels_left >= 1);

   nir_def *elect = nir_elect(b, 1);
   nir_def *same =
      match_elected_address(b, elect, base, base_div, key_idx, idx_div);

   nir_def *do_leader = NULL;
   nir_def *comb = NULL;
   combine_matching_lanes(b, atomic_op, same, val, val_div, elect, &do_leader,
                          &comb);

   struct peel_result res;
   if (peels_left == 1) {
      res.do_atomic = nir_ior(b, do_leader, nir_inot(b, same));
      res.val = (comb == val) ? val : nir_bcsel(b, same, comb, val);
      return res;
   }

   nir_if *nif_rem = nir_push_if(b, nir_inot(b, same));
   struct peel_result rem = emit_peel_chain(b, atomic_op, base, base_div,
                                            key_idx, idx_div, val, val_div,
                                            peels_left - 1);
   nir_pop_if(b, nif_rem);

   res.do_atomic = nir_if_phi(b, rem.do_atomic, do_leader);
   res.val = (comb == val && rem.val == val) ? val
                                             : nir_if_phi(b, rem.val, comb);
   return res;
}

static void
rewrite_divergent_atomic(nir_builder *b,
                         const struct divergent_atomic_cand *cand,
                         unsigned max_peels)
{
   nir_intrinsic_instr *intr = cand->intr;
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *base = intr->src[0].ssa;
   nir_def *val = intr->src[2].ssa;
   nir_def *key_idx =
      cand->idx_div ? nir_channel(b, cand->key_idx.def, cand->key_idx.comp)
                    : NULL;

   struct peel_result res = emit_peel_chain(
      b, nir_intrinsic_atomic_op(intr), base, cand->base_div, key_idx,
      cand->idx_div, val, cand->val_div, max_peels);

   if (res.val != val)
      nir_src_rewrite(&intr->src[2], res.val);

   nir_if *nif_exec = nir_push_if(b, res.do_atomic);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);
   nir_pop_if(b, nif_exec);
}

static bool
opt_divergent_atomics_impl(nir_function_impl *impl, unsigned max_peels)
{
   if (impl->function->is_preamble || !impl->structured)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index);

   struct util_dynarray cands = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_global_atomic_agx)
            continue;

         if (intr->def.bit_size != 32 || intr->def.num_components != 1)
            continue;

         if (!nir_def_is_unused(&intr->def))
            continue;

         if (nir_intrinsic_access(intr) & ACCESS_VOLATILE)
            continue;

         const bool base_div = nir_src_is_divergent(&intr->src[0]);
         const bool idx_div = nir_src_is_divergent(&intr->src[1]);
         if (!base_div && !idx_div)
            continue;

         const bool val_div = nir_src_is_divergent(&intr->src[2]);
         if (!atomic_op_supported(nir_intrinsic_atomic_op(intr), val_div))
            continue;

         if (is_atomic_single_lane(impl->function->shader, intr))
            continue;

         struct divergent_atomic_cand cand = {
            .intr = intr,
            .key_idx = idx_div ? select_index_key(intr->src[1].ssa, block)
                               : (nir_scalar){0},
            .base_div = base_div,
            .idx_div = idx_div,
            .val_div = val_div,
         };
         util_dynarray_append(&cands, cand);
      }
   }

   if (util_dynarray_num_elements(&cands, struct divergent_atomic_cand) == 0) {
      util_dynarray_fini(&cands);
      return false;
   }

   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&cands, struct divergent_atomic_cand, cand) {
      rewrite_divergent_atomic(&b, cand, max_peels);
   }

   util_dynarray_fini(&cands);
   return true;
}

static bool
shader_has_candidate_global_atomic(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !impl->structured)
         continue;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_global_atomic_agx &&
                intr->def.bit_size == 32 && intr->def.num_components == 1 &&
                nir_def_is_unused(&intr->def) &&
                !(nir_intrinsic_access(intr) & ACCESS_VOLATILE))
               return true;
         }
      }
   }
   return false;
}

bool
agx_nir_opt_divergent_atomics(nir_shader *shader)
{
   /* A 1x1x1 workgroup only ever has one active lane. */
   if (mesa_shader_stage_uses_workgroup(shader->info.stage) &&
       !shader->info.workgroup_size_variable &&
       shader->info.workgroup_size[0] == 1 &&
       shader->info.workgroup_size[1] == 1 &&
       shader->info.workgroup_size[2] == 1)
      return false;

   if (!shader_has_candidate_global_atomic(shader))
      return false;

   nir_divergence_analysis(shader);

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool impl_progress =
         opt_divergent_atomics_impl(impl, AGX_DIVERGENT_ATOMIC_MAX_PEELS);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
