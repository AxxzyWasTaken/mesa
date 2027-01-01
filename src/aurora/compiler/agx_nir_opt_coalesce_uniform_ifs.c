/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Coalesce adjacent subgroup-uniform `if` statements sharing the exact same
 * condition SSA def within the same structured control-flow list.
 *
 * Lowering of sparse-residency checks (`mask_unbound_buffer_texel`,
 * `buffer_texel_write_resident`) and storage-texel-buffer raw/image dispatch
 * (`is_fast_raw`) frequently produces long runs of adjacent uniform `if (u)`
 * nodes in the same block sequence:
 *
 * Case A (hoist independent read-only/pure `mid` blocks before `if_0`):
 *   raw_0 = load(...);
 *   if (u) { slow_0(raw_0); } else { ... }
 *   raw_1 = load(...);
 *   if (u) { slow_1(raw_1); } else { ... }
 *   ==>
 *   raw_0 = load(...);
 *   raw_1 = load(...);
 *   if (u) { slow_0(raw_0); slow_1(raw_1); } else { ... }
 *
 *   Batching is gated by both per-batch live-out GPR half-registers and
 *   estimated local live register pressure against AGX3B occupancy-tier
 *   boundaries and the 192-half register-file budget. Grouping loads
 *   ahead of one uniform branch reduces repeated control-flow load-drain
 *   stalls on the fast path and lets CSE collapse duplicate preamble/address
 *   loads inside the fused slow path.
 *
 * Case B (clone small pure `mid` blocks into both arms):
 *   if (u) { A_0; } else { B_0; }
 *   mid_0;  // small pure ALU/const/uniform ops (may use if_0 merge phis)
 *   if (u) { A_1; } else { B_1; }
 *   ==>
 *   if (u) { A_0; mid_0'; A_1; } else { B_0; mid_0''; B_1; }
 *
 *   Preserves exact program order on both paths (so side-effecting stores,
 *   fences, and nested control flow inside `A_i`/`B_i` stay ordered) and
 *   avoids stretching live ranges across `if_0`. Capped per round by batch
 *   length (MAX_CASE_B_BATCH_IFS), duplicated instruction count, escaping
 *   merge-phi width, and re-estimated local/shader live-register pressure
 *   between rounds so cloning does not bloat instruction cache or push
 *   register pressure across occupancy/spill boundaries.
 *
 * Strict precondition: `if_0->condition.ssa == if_1->condition.ssa` AND
 * `!if_0->condition.ssa->divergent` (subgroup-uniform).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"

/* Case A budgets (hoisting pure/read-only `mid` blocks before `if_0`).
 * 16 half-registers = 8x 32-bit scalar values. */
#define MAX_CASE_A_LIVE_OUT_HALVES    16u
#define MAX_CASE_A_MID_INSTRS         16u
#define MAX_CASE_A_TOTAL_HOIST_INSTRS 64u
#define MAX_CASE_A_BATCH_IFS          8u

/* Case B budgets (cloning small pure `mid` blocks into both arms). */
#define MAX_CASE_B_MID_INSTRS         8u
#define MAX_CASE_B_ESCAPING_HALVES    8u
#define MAX_CASE_B_BATCH_IFS          8u

/* Pre-RA live-pressure guard margins (in half-registers). */
#define PRESSURE_RESERVE_HALVES       6u
#define PRESSURE_OCC_MARGIN_HALVES    12u
#define PRESSURE_SPILL_GUARD_HALVES   174u

struct mid_def_entry {
   nir_def *orig;
   nir_def *then_val;
   nir_def *else_val;
};

struct after_phi_entry {
   nir_phi_instr *phi;
   nir_def *then_val;
   nir_def *else_val;
};

struct src_depends_ctx {
   struct set *forbidden_phis;
   bool depends;
};

struct pressure_info {
   unsigned *out_halves;
   unsigned *peak_halves;
   unsigned num_blocks;
   unsigned shader_peak;
};

struct live_walk {
   BITSET_WORD *live;
   unsigned halves;
};

static inline void *
coalesce_ralloc_context(bool (*alloc_fail_hook)(void *), void *alloc_fail_data)
{
   if (unlikely(alloc_fail_hook && alloc_fail_hook(alloc_fail_data)))
      return NULL;
   return ralloc_context(NULL);
}

static inline void *
coalesce_rzalloc_array_size(const void *ctx, size_t size, unsigned count,
                            bool (*alloc_fail_hook)(void *),
                            void *alloc_fail_data)
{
   if (unlikely(alloc_fail_hook && alloc_fail_hook(alloc_fail_data)))
      return NULL;
   return rzalloc_array_size(ctx, size, count);
}

static inline void *
coalesce_ralloc_array_size(const void *ctx, size_t size, unsigned count,
                           bool (*alloc_fail_hook)(void *),
                           void *alloc_fail_data)
{
   if (unlikely(alloc_fail_hook && alloc_fail_hook(alloc_fail_data)))
      return NULL;
   return ralloc_array_size(ctx, size, count);
}

static bool
check_src_not_in_set(nir_src *src, void *data)
{
   struct src_depends_ctx *ctx = data;
   if (_mesa_set_search(ctx->forbidden_phis, src->ssa)) {
      ctx->depends = true;
      return false;
   }
   return true;
}

static bool
instr_must_never_become_phi(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         break;
      }
   }
   return false;
}

static unsigned
def_live_halves(const nir_def *def)
{
   if (def->bit_size == 1)
      return 1;
   const nir_component_mask_t read = nir_def_components_read(def);
   const unsigned comps = read ? util_bitcount(read) : def->num_components;
   return comps * DIV_ROUND_UP(def->bit_size, 16);
}

static unsigned
def_reg_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr_must_never_become_phi(instr))
      return 0;
   if (def->bit_size == 1)
      return 1;
   const nir_component_mask_t read = nir_def_components_read(def);
   const unsigned comps = read ? util_bitcount(read) : def->num_components;
   return util_next_power_of_two(comps * DIV_ROUND_UP(def->bit_size, 16));
}

static bool
live_walk_add_src(nir_src *src, void *data)
{
   struct live_walk *walk = data;
   const unsigned idx = src->ssa->index;
   if (!BITSET_TEST(walk->live, idx)) {
      BITSET_SET(walk->live, idx);
      walk->halves += def_reg_halves(src->ssa);
   }
   return true;
}

static bool
estimate_live_pressure(void *mem_ctx, nir_function_impl *impl,
                       struct pressure_info *p,
                       bool (*alloc_fail_hook)(void *),
                       void *alloc_fail_data)
{
   if (!mem_ctx)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_live_defs);

   p->num_blocks = impl->num_blocks;
   p->shader_peak = 0;
   p->out_halves = coalesce_rzalloc_array_size(
      mem_ctx, sizeof(unsigned), impl->num_blocks, alloc_fail_hook,
      alloc_fail_data);
   if (!p->out_halves)
      return false;

   p->peak_halves = coalesce_rzalloc_array_size(
      mem_ctx, sizeof(unsigned), impl->num_blocks, alloc_fail_hook,
      alloc_fail_data);
   if (!p->peak_halves)
      return false;

   if (impl->ssa_alloc == 0)
      return true;

   nir_def **defs = coalesce_rzalloc_array_size(
      mem_ctx, sizeof(nir_def *), impl->ssa_alloc, alloc_fail_hook,
      alloc_fail_data);
   if (!defs)
      return false;

   const unsigned words = BITSET_WORDS(impl->ssa_alloc);
   struct live_walk walk = {
      .live = coalesce_ralloc_array_size(mem_ctx, sizeof(BITSET_WORD), words,
                                         alloc_fail_hook, alloc_fail_data),
      .halves = 0,
   };
   if (!walk.live)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   nir_foreach_block(block, impl) {
      memset(walk.live, 0, words * sizeof(BITSET_WORD));
      walk.halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (i < impl->ssa_alloc && defs[i]) {
            BITSET_SET(walk.live, i);
            walk.halves += def_reg_halves(defs[i]);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         live_walk_add_src(&nif->condition, &walk);

      p->out_halves[block->index] = walk.halves;
      unsigned peak = walk.halves;

      nir_foreach_instr_reverse(instr, block) {
         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, live_walk_add_src, &walk);
         if (walk.halves > peak)
            peak = walk.halves;

         nir_def *def = nir_instr_def(instr);
         if (def && BITSET_TEST(walk.live, def->index)) {
            BITSET_CLEAR(walk.live, def->index);
            walk.halves -= def_reg_halves(def);
         }
      }

      p->peak_halves[block->index] = peak;
      if (peak > p->shader_peak)
         p->shader_peak = peak;
   }

   ralloc_free(walk.live);
   ralloc_free(defs);
   return true;
}

static unsigned
block_live_out_halves(const struct pressure_info *p, const nir_block *blk)
{
   return blk->index < p->num_blocks ? p->out_halves[blk->index] : p->shader_peak;
}

static unsigned
block_peak_halves(const struct pressure_info *p, const nir_block *blk)
{
   return blk->index < p->num_blocks ? p->peak_halves[blk->index]
                                     : p->shader_peak;
}

static void
block_merge_peak_halves(struct pressure_info *p, const nir_block *dst,
                        unsigned peak)
{
   if (dst->index < p->num_blocks && peak > p->peak_halves[dst->index])
      p->peak_halves[dst->index] = peak;
}

static void
block_set_out_halves(struct pressure_info *p, const nir_block *dst,
                     unsigned out)
{
   if (dst->index < p->num_blocks)
      p->out_halves[dst->index] = out;
}

static unsigned
cf_list_peak_halves(const struct pressure_info *p, const struct exec_list *list)
{
   unsigned peak = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         const nir_block *blk = nir_cf_node_as_block(node);
         unsigned bp =
            blk->index < p->num_blocks ? p->peak_halves[blk->index] : p->shader_peak;
         if (bp > peak)
            peak = bp;
         break;
      }
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(node);
         unsigned tp = cf_list_peak_halves(p, &nif->then_list);
         unsigned ep = cf_list_peak_halves(p, &nif->else_list);
         if (tp > peak)
            peak = tp;
         if (ep > peak)
            peak = ep;
         break;
      }
      case nir_cf_node_loop: {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned bp = cf_list_peak_halves(p, &loop->body);
         unsigned cp = cf_list_peak_halves(p, &loop->continue_list);
         if (bp > peak)
            peak = bp;
         if (cp > peak)
            peak = cp;
         break;
      }
      default:
         break;
      }
   }
   return peak;
}

static unsigned
if_peak_halves(const struct pressure_info *p, const nir_if *nif)
{
   unsigned tp = cf_list_peak_halves(p, &nif->then_list);
   unsigned ep = cf_list_peak_halves(p, &nif->else_list);
   return MAX2(tp, ep);
}

/* Compute the local GPR half-register headroom available without crossing the
 * local region's AGX3B occupancy tier (or Dynamic Caching 96-half granule) or
 * approaching the 192-half AGX3B register-file spill boundary.
 *
 * Derive the tier strictly from `local_peak` rather than `p->shader_peak`,
 * because downstream scheduling or sinking can shrink a distant peak below its
 * NIR estimate. */
static unsigned
local_pressure_headroom(unsigned local_peak)
{
   const unsigned est_local = local_peak + PRESSURE_RESERVE_HALVES;
   if (est_local >= PRESSURE_SPILL_GUARD_HALVES)
      return 0;

   const unsigned base_demand = MIN2(est_local, (unsigned)AGX_NUM_REGS);
   unsigned occ_ceil =
      agx_occupancy_for_register_count(base_demand).max_registers;
   if (base_demand <= 96u)
      occ_ceil = MIN2(occ_ceil, 96u);

   const unsigned safe_occ = occ_ceil > PRESSURE_OCC_MARGIN_HALVES
                                ? occ_ceil - PRESSURE_OCC_MARGIN_HALVES
                                : 0u;
   const unsigned safe_ceil = MIN2(safe_occ, PRESSURE_SPILL_GUARD_HALVES);
   return est_local < safe_ceil ? safe_ceil - est_local : 0u;
}

static unsigned
if_merge_phi_halves(nir_if *nif)
{
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   unsigned halves = 0;
   nir_foreach_phi(phi, after) {
      if (!nir_def_is_unused(&phi->def))
         halves += def_live_halves(&phi->def);
   }
   return halves;
}

static bool
block_has_phis(const nir_block *blk)
{
   nir_instr *first = nir_block_first_instr((nir_block *)blk);
   return first && first->type == nir_instr_type_phi;
}

static bool
block_is_phis_only(const nir_block *blk)
{
   nir_instr *last = nir_block_last_instr((nir_block *)blk);
   return !last || last->type == nir_instr_type_phi;
}

static bool
list_is_single_empty_block(struct exec_list *list)
{
   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   nir_cf_node *last = exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (first != last || first->type != nir_cf_node_block)
      return false;
   return exec_list_is_empty(&nir_cf_node_as_block(first)->instr_list);
}

static bool
list_is_trivial_arm(struct exec_list *list)
{
   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   nir_cf_node *last = exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (first != last || first->type != nir_cf_node_block)
      return false;
   const nir_block *blk = nir_cf_node_as_block(first);
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef)
         continue;
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_mov) {
         if (++n > 2)
            return false;
         continue;
      }
      return false;
   }
   return true;
}

static bool
cf_list_has_adjacent_same_cond_ifs(const struct exec_list *list,
                                   bool check_uniform)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (!check_uniform || !nir_src_is_divergent(&nif->condition)) {
            nir_cf_node *mid = nir_cf_node_next(&((nir_if *)nif)->cf_node);
            if (mid && mid->type == nir_cf_node_block) {
               nir_cf_node *next = nir_cf_node_next(mid);
               if (next && next->type == nir_cf_node_if &&
                   nir_cf_node_as_if(next)->condition.ssa == nif->condition.ssa)
                  return true;
            }
         }
         if (cf_list_has_adjacent_same_cond_ifs(&nif->then_list, check_uniform) ||
             cf_list_has_adjacent_same_cond_ifs(&nif->else_list, check_uniform))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_adjacent_same_cond_ifs(&loop->body, check_uniform) ||
             cf_list_has_adjacent_same_cond_ifs(&loop->continue_list,
                                                check_uniform))
            return true;
      }
   }
   return false;
}

static bool
cf_list_has_exiting_jump(const struct exec_list *list, unsigned loop_depth)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         const nir_block *blk = nir_cf_node_as_block(node);
         if (!nir_block_ends_in_jump((nir_block *)blk))
            break;
         const nir_jump_instr *jmp =
            nir_instr_as_jump(nir_block_last_instr((nir_block *)blk));
         switch (jmp->type) {
         case nir_jump_break:
         case nir_jump_continue:
            if (loop_depth == 0)
               return true;
            break;
         default:
            return true;
         }
         break;
      }
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_exiting_jump(&nif->then_list, loop_depth) ||
             cf_list_has_exiting_jump(&nif->else_list, loop_depth))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_exiting_jump(&loop->body, loop_depth + 1) ||
             cf_list_has_exiting_jump(&loop->continue_list, loop_depth + 1))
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
block_has_pred(const nir_block *blk, const nir_block *pred)
{
   util_dynarray_foreach(&blk->predecessors, nir_block *, p) {
      if (*p == pred)
         return true;
   }
   return false;
}

static bool
if_is_mergeable_base(nir_if *nif)
{
   if (nir_src_is_divergent(&nif->condition))
      return false;

   nir_cf_node *prev_cf = nir_cf_node_prev(&nif->cf_node);
   if (!prev_cf || prev_cf->type != nir_cf_node_block ||
       nir_block_ends_in_jump(nir_cf_node_as_block(prev_cf)))
      return false;

   nir_block *first_then = nir_if_first_then_block(nif);
   nir_block *last_then = nir_if_last_then_block(nif);
   nir_block *first_else = nir_if_first_else_block(nif);
   nir_block *last_else = nir_if_last_else_block(nif);
   nir_cf_node *next_cf = nir_cf_node_next(&nif->cf_node);
   if (!next_cf || next_cf->type != nir_cf_node_block)
      return false;

   nir_block *merge = nir_cf_node_as_block(next_cf);
   if (nir_block_ends_in_jump(last_then) || nir_block_ends_in_jump(last_else))
      return false;
   if (nir_block_num_preds(merge) != 2 ||
       !block_has_pred(merge, last_then) ||
       !block_has_pred(merge, last_else))
      return false;
   if (block_has_phis(first_then) || block_has_phis(first_else))
      return false;
   if (cf_list_has_exiting_jump(&nif->then_list, 0) ||
       cf_list_has_exiting_jump(&nif->else_list, 0))
      return false;
   /* Skip degenerate empty ifs (dead_cf cleans them up). */
   if (list_is_single_empty_block(&nif->then_list) &&
       list_is_single_empty_block(&nif->else_list))
      return false;

   return true;
}

static bool
instr_is_pure_readonly(const nir_instr *instr, bool *is_mem_or_tex_load)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_tex: {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (nir_tex_instr_has_implicit_derivative(tex))
         return false;
      if (is_mem_or_tex_load)
         *is_mem_or_tex_load = true;
      return true;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const enum gl_access_qualifier acc =
         nir_intrinsic_has_access(intr) ? nir_intrinsic_access(intr) : 0;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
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
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_instance_id:
         return true;
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_global_constant:
         if (acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
            return false;
         if (is_mem_or_tex_load)
            *is_mem_or_tex_load = true;
         return true;
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_shared:
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_image_load:
         if (acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
            return false;
         if (is_mem_or_tex_load)
            *is_mem_or_tex_load = true;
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
cf_list_is_case_a_readonly(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         const nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (!instr_is_pure_readonly(instr, NULL))
               return false;
         }
         break;
      }
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_is_case_a_readonly(&nif->then_list) ||
             !cf_list_is_case_a_readonly(&nif->else_list))
            return false;
         break;
      }
      case nir_cf_node_loop:
         /* Never hoist values across a loop (could stretch live ranges across
          * loop iterations or speculate across a non-terminating loop). */
         return false;
      default:
         return false;
      }
   }
   return true;
}

static bool
if_is_case_a_readonly(const nir_if *nif)
{
   return cf_list_is_case_a_readonly(&nif->then_list) &&
          cf_list_is_case_a_readonly(&nif->else_list);
}

static bool
instr_hoist_free_before_if(const nir_instr *instr, const struct set *not_pre_if0)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
         return true;
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx: {
         if (!not_pre_if0)
            return true;
         struct src_depends_ctx dctx = {
            .forbidden_phis = (struct set *)not_pre_if0,
            .depends = false,
         };
         nir_foreach_src((nir_instr *)instr, check_src_not_in_set, &dctx);
         return !dctx.depends;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
instr_is_case_b_cloneable(const nir_instr *instr)
{
   if (!nir_instr_def((nir_instr *)instr))
      return false;
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static unsigned
cf_list_count_instrs_capped(const struct exec_list *list, unsigned cap)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         const nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (++n >= cap)
               return cap;
         }
         break;
      }
      case nir_cf_node_if: {
         const nir_if *nif = nir_cf_node_as_if(node);
         n += cf_list_count_instrs_capped(&nif->then_list, cap - n);
         if (n >= cap)
            return cap;
         n += cf_list_count_instrs_capped(&nif->else_list, cap - n);
         if (n >= cap)
            return cap;
         break;
      }
      case nir_cf_node_loop:
         return cap;
      default:
         break;
      }
   }
   return n;
}

static nir_def *
lookup_remap_or_self(struct hash_table *map, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, def);
   return entry ? (nir_def *)entry->data : def;
}

static bool
rewrite_src_from_map(nir_src *src, void *data)
{
   struct hash_table *map = data;
   struct hash_entry *entry = _mesa_hash_table_search(map, src->ssa);
   if (entry)
      nir_src_rewrite(src, (nir_def *)entry->data);
   return true;
}

static void
cf_list_rewrite_uses(struct exec_list *list, struct hash_table *map)
{
   if (map->entries == 0)
      return;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            nir_foreach_src(instr, rewrite_src_from_map, map);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         rewrite_src_from_map(&nif->condition, map);
         cf_list_rewrite_uses(&nif->then_list, map);
         cf_list_rewrite_uses(&nif->else_list, map);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         cf_list_rewrite_uses(&loop->body, map);
         cf_list_rewrite_uses(&loop->continue_list, map);
         break;
      }
      default:
         break;
      }
   }
}

static bool
find_phi_src_for_pred(const nir_phi_instr *phi, const nir_block *pred,
                      nir_def **val_out)
{
   nir_foreach_phi_src(psrc, (nir_phi_instr *)phi) {
      if (psrc->pred == pred) {
         *val_out = psrc->src.ssa;
         return true;
      }
   }
   return false;
}

/* Fuse adjacent identical-condition uniform `if0` and `if1` separated by `mid`.
 * Any non-phi instructions remaining in `mid` (0 in Case A, <= MAX_CASE_B in
 * Case B) are cloned into both `if0->then_list` and `if0->else_list` right
 * before splicing `if1`'s arms. Updates all merge phis, folds absorbed block
 * pressure peaks into surviving stitched blocks, and removes `if1`. */
static bool
fuse_if_pair(nir_shader *shader, nir_if *if0, nir_if *if1,
             struct pressure_info *pressure)
{
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&if0->cf_node));
   nir_block *mid = nir_cf_node_as_block(nir_cf_node_next(&if0->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&if1->cf_node));
   nir_block *then_end0 = nir_if_last_then_block(if0);
   nir_block *else_end0 = nir_if_last_else_block(if0);
   nir_block *first_then1 = nir_if_first_then_block(if1);
   nir_block *first_else1 = nir_if_first_else_block(if1);
   nir_block *then_end1 = nir_if_last_then_block(if1);
   nir_block *else_end1 = nir_if_last_else_block(if1);

   const unsigned first_then1_peak = block_peak_halves(pressure, first_then1);
   const unsigned first_then1_out = block_live_out_halves(pressure, first_then1);
   const unsigned first_else1_peak = block_peak_halves(pressure, first_else1);
   const unsigned first_else1_out = block_live_out_halves(pressure, first_else1);
   const unsigned mid_peak = block_peak_halves(pressure, mid);
   const unsigned after_peak = block_peak_halves(pressure, after);
   const unsigned after_out = block_live_out_halves(pressure, after);

   struct hash_table *then_map = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *else_map = _mesa_pointer_hash_table_create(NULL);
   struct set *not_pre_if0 = _mesa_pointer_set_create(NULL);
   if (!then_map || !else_map || !not_pre_if0) {
      _mesa_hash_table_destroy(then_map, NULL);
      _mesa_hash_table_destroy(else_map, NULL);
      _mesa_set_destroy(not_pre_if0, NULL);
      return false;
   }
   struct util_dynarray mid_entries = UTIL_DYNARRAY_INIT;
   struct util_dynarray after_phis = UTIL_DYNARRAY_INIT;
   struct util_dynarray t_clones = UTIL_DYNARRAY_INIT;
   struct util_dynarray e_clones = UTIL_DYNARRAY_INIT;

   /* 1. Record merge phis of if0 in mid. */
   nir_foreach_phi(phi, mid) {
      nir_def *t_val = NULL, *e_val = NULL;
      bool ok_t = find_phi_src_for_pred(phi, then_end0, &t_val);
      bool ok_e = find_phi_src_for_pred(phi, else_end0, &e_val);
      assert(ok_t && ok_e);
      (void)ok_t;
      (void)ok_e;
      _mesa_set_add(not_pre_if0, &phi->def);
      _mesa_hash_table_insert(then_map, &phi->def, t_val);
      _mesa_hash_table_insert(else_map, &phi->def, e_val);
      struct mid_def_entry entry = {
         .orig = &phi->def,
         .then_val = t_val,
         .else_val = e_val,
      };
      util_dynarray_append(&mid_entries, entry);
   }

   /* 2. Hoist zero-GPR / must-not-phi instructions (load_const, undef,
    * load_preamble, pre-if0 bindless handles) before if0 so constants and
    * chased handles never turn into merge phis. Clone remaining small pure
    * instructions of mid into the tails of both arms of if0. */
   nir_foreach_instr_safe(instr, mid) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (instr_hoist_free_before_if(instr, not_pre_if0)) {
         exec_node_remove(&instr->node);
         instr->block = pre;
         exec_list_push_tail(&pre->instr_list, &instr->node);
         continue;
      }

      nir_def *orig_def = nir_instr_def(instr);
      assert(orig_def != NULL);
      _mesa_set_add(not_pre_if0, orig_def);

      nir_instr *t_clone = nir_instr_clone_deep(shader, instr, then_map);
      nir_instr_insert(nir_after_block(then_end0), t_clone);
      util_dynarray_append(&t_clones, t_clone);

      nir_instr *e_clone = nir_instr_clone_deep(shader, instr, else_map);
      nir_instr_insert(nir_after_block(else_end0), e_clone);
      util_dynarray_append(&e_clones, e_clone);

      struct mid_def_entry entry = {
         .orig = orig_def,
         .then_val = nir_instr_def(t_clone),
         .else_val = nir_instr_def(e_clone),
      };
      util_dynarray_append(&mid_entries, entry);
   }
   _mesa_set_destroy(not_pre_if0, NULL);

   /* 3. Rewrite uses of mid's phis and cloned defs inside if1's arms. */
   cf_list_rewrite_uses(&if1->then_list, then_map);
   cf_list_rewrite_uses(&if1->else_list, else_map);

   /* 4. Record merge phis of if1 in `after`, resolving any references to mid. */
   nir_foreach_phi(phi, after) {
      nir_def *t_val = NULL, *e_val = NULL;
      bool ok_t = find_phi_src_for_pred(phi, then_end1, &t_val);
      bool ok_e = find_phi_src_for_pred(phi, else_end1, &e_val);
      assert(ok_t && ok_e);
      (void)ok_t;
      (void)ok_e;
      struct after_phi_entry ap = {
         .phi = phi,
         .then_val = lookup_remap_or_self(then_map, t_val),
         .else_val = lookup_remap_or_self(else_map, e_val),
      };
      util_dynarray_append(&after_phis, ap);
   }

   /* 5. Reconcile selection control: preserve dont_flatten if either if
    * required it (so unbound sparse loads are never speculated), and never
    * spread a `flatten` hint from one if to a merged if whose partner did not
    * request flattening. */
   if (if0->control == nir_selection_control_dont_flatten ||
       if1->control == nir_selection_control_dont_flatten)
      if0->control = nir_selection_control_dont_flatten;
   else if (if0->control != if1->control)
      if0->control = nir_selection_control_none;

   /* 6. Splice if1->then_list and if1->else_list onto if0's arms.
    * nir_cf_reinsert stitches first_then1/first_else1 into then_end0/else_end0;
    * propagate the absorbed block peaks and live-out figures so subsequent
    * sibling and enclosing-parent pressure checks remain sound. */
   const bool had_clones = t_clones.size > 0;
   nir_cf_list then1_cf, else1_cf;
   nir_cf_extract(&then1_cf, nir_before_cf_list(&if1->then_list),
                  nir_after_cf_list(&if1->then_list));
   nir_cf_reinsert(&then1_cf, nir_after_cf_list(&if0->then_list));
   block_merge_peak_halves(pressure, then_end0, first_then1_peak);
   if (had_clones)
      block_merge_peak_halves(pressure, then_end0, mid_peak);
   block_set_out_halves(pressure, then_end0, first_then1_out);

   nir_cf_extract(&else1_cf, nir_before_cf_list(&if1->else_list),
                  nir_after_cf_list(&if1->else_list));
   nir_cf_reinsert(&else1_cf, nir_after_cf_list(&if0->else_list));
   block_merge_peak_halves(pressure, else_end0, first_else1_peak);
   if (had_clones)
      block_merge_peak_halves(pressure, else_end0, mid_peak);
   block_set_out_halves(pressure, else_end0, first_else1_out);

   nir_block *new_then_end = nir_if_last_then_block(if0);
   nir_block *new_else_end = nir_if_last_else_block(if0);

   /* 7. Materialize if1's merge phis at the top of mid and remove them from
    * `after` so `after` has zero phis when stitched onto `mid`. */
   util_dynarray_foreach(&after_phis, struct after_phi_entry, ap) {
      if (ap->then_val == ap->else_val) {
         nir_def_rewrite_uses(&ap->phi->def, ap->then_val);
      } else {
         nir_phi_instr *new_phi = nir_phi_instr_create(shader);
         nir_def_init(&new_phi->instr, &new_phi->def,
                      ap->phi->def.num_components, ap->phi->def.bit_size);
         nir_phi_instr_add_src(new_phi, new_then_end, ap->then_val);
         nir_phi_instr_add_src(new_phi, new_else_end, ap->else_val);
         nir_instr_insert(nir_before_block(mid), &new_phi->instr);
         nir_def_rewrite_uses(&ap->phi->def, &new_phi->def);
      }
      nir_instr_remove(&ap->phi->instr);
   }

   /* 8. Walk mid's old entries in reverse (non-phis last-to-first, then old
    * phis). Any def still used outside the fused pair gets a merge phi at the
    * top of mid; then remove the old instruction. */
   const unsigned n_mid =
      util_dynarray_num_elements(&mid_entries, struct mid_def_entry);
   struct mid_def_entry *entries = util_dynarray_begin(&mid_entries);
   for (unsigned i = n_mid; i-- > 0;) {
      struct mid_def_entry *e = &entries[i];
      if (!nir_def_is_unused(e->orig)) {
         if (e->then_val == e->else_val) {
            nir_def_rewrite_uses(e->orig, e->then_val);
         } else {
            nir_phi_instr *new_phi = nir_phi_instr_create(shader);
            nir_def_init(&new_phi->instr, &new_phi->def,
                         e->orig->num_components, e->orig->bit_size);
            nir_phi_instr_add_src(new_phi, new_then_end, e->then_val);
            nir_phi_instr_add_src(new_phi, new_else_end, e->else_val);
            nir_instr_insert(nir_before_block(mid), &new_phi->instr);
            nir_def_rewrite_uses(e->orig, &new_phi->def);
         }
      }
      assert(nir_def_is_unused(e->orig));
      nir_instr_remove(nir_def_instr(e->orig));
   }

   /* 9. Remove dead clones in reverse order (keeps an unused empty arm clean). */
   const unsigned n_clones = util_dynarray_num_elements(&t_clones, nir_instr *);
   nir_instr **t_arr = util_dynarray_begin(&t_clones);
   nir_instr **e_arr = util_dynarray_begin(&e_clones);
   for (unsigned i = n_clones; i-- > 0;) {
      if (nir_def_is_unused(nir_instr_def(t_arr[i])))
         nir_instr_remove(t_arr[i]);
      if (nir_def_is_unused(nir_instr_def(e_arr[i])))
         nir_instr_remove(e_arr[i]);
   }

   /* 10. Remove now-empty if1; mid (phis-only) stitches cleanly with after
    * (no phis). Update mid's pressure metadata with after's absorbed figures. */
   nir_cf_list dead_if1;
   nir_cf_extract(&dead_if1, nir_before_cf_node(&if1->cf_node),
                  nir_after_cf_node(&if1->cf_node));
   nir_cf_delete(&dead_if1);
   block_merge_peak_halves(pressure, mid, after_peak);
   block_set_out_halves(pressure, mid, after_out);

   _mesa_hash_table_destroy(then_map, NULL);
   _mesa_hash_table_destroy(else_map, NULL);
   util_dynarray_fini(&mid_entries);
   util_dynarray_fini(&after_phis);
   util_dynarray_fini(&t_clones);
   util_dynarray_fini(&e_clones);
   return true;
}

static bool
def_used_outside_block(const nir_def *def, const nir_block *blk)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return true;
      if (nir_src_use_instr(use)->block != blk)
         return true;
   }
   return false;
}

/* Try Case A batching starting at `if0`: hoist independent pure/read-only
 * `mid_0..mid_{k-2}` into `prev_block` (within live-out GPR, local
 * occupancy-tier headroom, and instruction budgets) and fuse `if_0..if_{k-1}`.
 * Returns true if the IR was modified (hoisted and/or fused). */
static bool
try_case_a_batch(nir_shader *shader, nir_if *if0, bool if0_readonly,
                 unsigned initial_local_peak, struct pressure_info *pressure)
{
   if (!if0_readonly)
      return false;

   nir_cf_node *prev_cf = nir_cf_node_prev(&if0->cf_node);
   if (!prev_cf || prev_cf->type != nir_cf_node_block)
      return false;
   nir_block *prev_block = nir_cf_node_as_block(prev_cf);
   if (nir_block_ends_in_jump(prev_block))
      return false;

   nir_def *cond = if0->condition.ssa;
   nir_block *mid0 = nir_cf_node_as_block(nir_cf_node_next(&if0->cf_node));
   nir_cf_node *if1_cf = nir_cf_node_next(&mid0->cf_node);
   if (!if1_cf || if1_cf->type != nir_cf_node_if)
      return false;
   nir_if *if1 = nir_cf_node_as_if(if1_cf);
   if (if1->condition.ssa != cond || !if_is_mergeable_base(if1) ||
       !if_is_case_a_readonly(if1))
      return false;

   /* Decide whether Case A is preferable to Case B for this pair:
    * Use Case A when `mid0` has a memory/texture load (which Case B must never
    * duplicate), OR when `if0` & `if1` have at least one empty/trivial arm
    * (so hoisting avoids duplicating `mid0` and keeps the fast arm empty). */
   bool mid0_has_load = false;
   nir_foreach_instr(instr, mid0) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (!instr_is_pure_readonly(instr, &mid0_has_load))
         return false;
   }
   const bool if0_one_sided_like = list_is_trivial_arm(&if0->then_list) ||
                                   list_is_trivial_arm(&if0->else_list);
   const bool if1_one_sided_like = list_is_trivial_arm(&if1->then_list) ||
                                   list_is_trivial_arm(&if1->else_list);
   if (!mid0_has_load && !(if0_one_sided_like && if1_one_sided_like))
      return false;

   /* Track both per-batch live-out half-registers and local peak pressure
    * across prev_block and the fused arms so hoisting stays inside the
    * shader's current occupancy tier and below the spill guard. */
   unsigned live_halves = 0;
   nir_foreach_phi(phi, mid0) {
      if (!nir_def_is_unused(&phi->def))
         live_halves += def_live_halves(&phi->def);
   }
   const unsigned orig_prev_out = block_live_out_halves(pressure, prev_block);
   unsigned hoisted_reg_halves = 0;
   unsigned max_hoisted_prev_peak = orig_prev_out;
   unsigned local_peak =
      MAX2(initial_local_peak,
           MAX2(orig_prev_out, if_peak_halves(pressure, if0)));
   unsigned hoisted_pressure_cost = 0;

   nir_if *ifs[MAX_CASE_A_BATCH_IFS];
   ifs[0] = if0;
   unsigned k = 1;
   unsigned total_hoist_instrs = 0;

   struct set *forbidden_phis = _mesa_pointer_set_create(NULL);
   if (!forbidden_phis)
      return false;
   struct util_dynarray hoist_instrs = UTIL_DYNARRAY_INIT;

   nir_block *cur_mid = mid0;
   while (k < MAX_CASE_A_BATCH_IFS) {
      nir_cf_node *next_cf = nir_cf_node_next(&cur_mid->cf_node);
      if (!next_cf || next_cf->type != nir_cf_node_if)
         break;
      nir_if *next_if = nir_cf_node_as_if(next_cf);
      if (next_if->condition.ssa != cond || !if_is_mergeable_base(next_if) ||
          !if_is_case_a_readonly(next_if))
         break;

      const unsigned arm_peak =
         MAX2(local_peak, if_peak_halves(pressure, next_if));
      const unsigned mid_peak = block_peak_halves(pressure, cur_mid);
      const unsigned mid_out = block_live_out_halves(pressure, cur_mid);
      const unsigned mid_internal = mid_peak > mid_out ? mid_peak - mid_out : 0u;
      const unsigned base_peak = MAX2(arm_peak, mid_peak);

      /* Phis of `cur_mid` cannot be used by hoisted instructions in `cur_mid`
       * or any subsequent `mid` in this batch. */
      nir_foreach_phi(phi, cur_mid) {
         _mesa_set_add(forbidden_phis, &phi->def);
      }

      unsigned mid_non_phis = 0;
      unsigned mid_live_out_halves = 0;
      unsigned mid_reg_out_halves = 0;
      bool mid_ok = true;
      struct util_dynarray mid_cand = UTIL_DYNARRAY_INIT;

      nir_foreach_instr(instr, cur_mid) {
         if (instr->type == nir_instr_type_phi)
            continue;
         if (++mid_non_phis > MAX_CASE_A_MID_INSTRS ||
             total_hoist_instrs + mid_non_phis > MAX_CASE_A_TOTAL_HOIST_INSTRS) {
            mid_ok = false;
            break;
         }
         if (!instr_is_pure_readonly(instr, NULL)) {
            mid_ok = false;
            break;
         }
         struct src_depends_ctx dctx = {
            .forbidden_phis = forbidden_phis,
            .depends = false,
         };
         nir_foreach_src(instr, check_src_not_in_set, &dctx);
         if (dctx.depends) {
            mid_ok = false;
            break;
         }
         nir_def *def = nir_instr_def(instr);
         if (def && !instr_must_never_become_phi(instr) &&
             def_used_outside_block(def, cur_mid)) {
            mid_live_out_halves += def_live_halves(def);
            mid_reg_out_halves += def_reg_halves(def);
         }

         util_dynarray_append(&mid_cand, instr);
      }

      /* Fusing `next_if` keeps `cur_mid`'s live-out values live into the fused
       * arms while `next_if`'s merge phis and latency-hidden inner loads also
       * overlap inside the fused body; charge 2x hoisted halves + merge phis
       * against local occupancy-tier headroom.
       *
       * Also account for hoisting `cur_mid`'s own internal temporary peak
       * (`mid_reg_out_halves + mid_internal`) on top of `prev_block`'s live-out
       * set (`orig_prev_out + hoisted_reg_halves`), since values consumed only
       * inside `if0` are live in `prev_block` even though they are dead in
       * `cur_mid`. Check against both `arm_peak` and `base_peak` so a higher
       * sinkable `mid_peak` cannot relax `arm_peak`'s occupancy tier. */
      const unsigned cand_pressure_add =
         mid_live_out_halves > 0
            ? 2u * mid_live_out_halves + if_merge_phi_halves(next_if)
            : 0u;
      const unsigned next_hoist_cost = hoisted_pressure_cost + cand_pressure_add;
      const unsigned cand_prev_peak =
         orig_prev_out + hoisted_reg_halves + mid_reg_out_halves + mid_internal;
      const unsigned arm_excess =
         cand_prev_peak > arm_peak ? cand_prev_peak - arm_peak : 0u;
      const unsigned prev_excess =
         cand_prev_peak > base_peak ? cand_prev_peak - base_peak : 0u;
      const unsigned needed_arm = MAX2(next_hoist_cost, arm_excess);
      const unsigned needed_base = MAX2(next_hoist_cost, prev_excess);

      if (!mid_ok ||
          (mid_non_phis > 0 &&
           (live_halves + mid_live_out_halves > MAX_CASE_A_LIVE_OUT_HALVES ||
            (needed_arm > 0 &&
             needed_arm > local_pressure_headroom(arm_peak)) ||
            (needed_base > 0 &&
             needed_base > local_pressure_headroom(base_peak))))) {
         util_dynarray_fini(&mid_cand);
         break;
      }

      util_dynarray_foreach(&mid_cand, nir_instr *, ip) {
         util_dynarray_append(&hoist_instrs, *ip);
      }
      util_dynarray_fini(&mid_cand);

      total_hoist_instrs += mid_non_phis;
      live_halves += mid_live_out_halves;
      hoisted_reg_halves += mid_reg_out_halves;
      hoisted_pressure_cost = next_hoist_cost;
      if (mid_non_phis > 0 && cand_prev_peak > max_hoisted_prev_peak)
         max_hoisted_prev_peak = cand_prev_peak;
      local_peak = mid_non_phis > 0 ? arm_peak : base_peak;
      ifs[k++] = next_if;

      cur_mid = nir_cf_node_as_block(nir_cf_node_next(&next_if->cf_node));
   }

   _mesa_set_destroy(forbidden_phis, NULL);

   if (k < 2) {
      util_dynarray_fini(&hoist_instrs);
      return false;
   }

   /* Hoist all validated non-phi instructions from mid_0..mid_{k-2} to the end
    * of prev_block, leaving every intermediate mid block phis-only. */
   const bool did_hoist = hoist_instrs.size > 0;
   util_dynarray_foreach(&hoist_instrs, nir_instr *, ip) {
      nir_instr *instr = *ip;
      exec_node_remove(&instr->node);
      instr->block = prev_block;
      exec_list_push_tail(&prev_block->instr_list, &instr->node);
   }
   util_dynarray_fini(&hoist_instrs);

   /* Fuse if_1 .. if_{k-1} into if_0 (each intermediate mid is now phis-only). */
   bool did_fuse = false;
   for (unsigned j = 1; j < k; j++) {
      if (!fuse_if_pair(shader, if0, ifs[j], pressure))
         break;
      did_fuse = true;
   }

   if (!did_hoist && !did_fuse)
      return false;

   /* Reflect hoisted live values and internal peaks in prev_block and if0's
    * arms so subsequent sibling batches and enclosing parent ifs observe the
    * post-hoist peak. */
   const unsigned new_prev_out = orig_prev_out + hoisted_reg_halves;
   block_set_out_halves(pressure, prev_block, new_prev_out);
   block_merge_peak_halves(pressure, prev_block,
                           MAX2(new_prev_out, max_hoisted_prev_peak));
   if (did_fuse) {
      const unsigned post_hoist_peak = local_peak + hoisted_pressure_cost;
      block_merge_peak_halves(pressure, nir_if_last_then_block(if0),
                              post_hoist_peak);
      block_merge_peak_halves(pressure, nir_if_last_else_block(if0),
                              post_hoist_peak);
   }

   return true;
}

static bool
block_is_inside_cf_node(const nir_block *blk, const nir_cf_node *root)
{
   for (const nir_cf_node *n = &blk->cf_node; n != NULL; n = n->parent) {
      if (n == root)
         return true;
   }
   return false;
}

/* Check if Case B (cloning small pure `mid` into both arms of `if0`) is legal
 * and profitable for `(if0, mid, if1)`. */
static bool
can_fuse_case_b(nir_if *if0, nir_block *mid, nir_if *if1,
                const struct pressure_info *pressure, unsigned local_peak)
{
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&if1->cf_node));
   struct set *not_pre_if0 = _mesa_pointer_set_create(NULL);
   if (!not_pre_if0)
      return false;
   nir_foreach_phi(phi, mid) {
      _mesa_set_add(not_pre_if0, &phi->def);
   }

   unsigned mid_non_phis = 0;
   unsigned escaping_halves = 0;
   bool ok = true;
   nir_foreach_instr(instr, mid) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (instr_hoist_free_before_if(instr, not_pre_if0))
         continue;
      if (++mid_non_phis > MAX_CASE_B_MID_INSTRS ||
          !instr_is_case_b_cloneable(instr)) {
         ok = false;
         break;
      }

      nir_def *def = nir_instr_def(instr);
      _mesa_set_add(not_pre_if0, def);
      bool escapes = false;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            nir_if *uif = nir_src_use_if(use);
            if (!block_is_inside_cf_node(nir_if_first_then_block(uif),
                                         &if1->cf_node)) {
               escapes = true;
               break;
            }
         } else {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block == mid)
               continue;
            if (block_is_inside_cf_node(ui->block, &if1->cf_node))
               continue;
            if (ui->block == after && ui->type == nir_instr_type_phi) {
               /* Even an uncleaned trivial phi(h, h) in `after` would
                * materialize as phi(t_h, e_h) in fuse_if_pair Step 7. */
               if (instr_must_never_become_phi(instr)) {
                  ok = false;
                  break;
               }
               continue;
            }
            escapes = true;
            break;
         }
      }
      if (!ok)
         break;
      if (escapes) {
         /* Never wrap chased bindless handles or constants in a merge phi. */
         if (instr_must_never_become_phi(instr)) {
            ok = false;
            break;
         }
         escaping_halves += def_live_halves(def);
         if (escaping_halves > MAX_CASE_B_ESCAPING_HALVES) {
            ok = false;
            break;
         }
      }
   }

   _mesa_set_destroy(not_pre_if0, NULL);
   if (!ok)
      return false;

   const unsigned headroom = local_pressure_headroom(local_peak);
   if (pressure->shader_peak + PRESSURE_RESERVE_HALVES >=
          PRESSURE_SPILL_GUARD_HALVES ||
       headroom == 0 || escaping_halves > headroom)
      return false;

   /* For medium-sized mid blocks (5..8 instrs), avoid duplicating into two
    * tiny ifs where branch overhead does not outweigh code duplication. */
   if (mid_non_phis > 4) {
      unsigned arm_work =
         cf_list_count_instrs_capped(&if0->then_list, 4) +
         cf_list_count_instrs_capped(&if0->else_list, 4);
      if (arm_work < 4)
         return false;
   }

   return true;
}

static bool
coalesce_uniform_ifs_in_list(nir_shader *shader, struct exec_list *list,
                             struct pressure_info *pressure)
{
   bool progress = false;

   /* Recurse bottom-up into nested CF first. */
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            coalesce_uniform_ifs_in_list(shader, &nif->then_list, pressure);
         progress |=
            coalesce_uniform_ifs_in_list(shader, &nif->else_list, pressure);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            coalesce_uniform_ifs_in_list(shader, &loop->body, pressure);
         progress |=
            coalesce_uniform_ifs_in_list(shader, &loop->continue_list, pressure);
      }
   }

   for (nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
        node != NULL;) {
      if (node->type != nir_cf_node_if) {
         node = nir_cf_node_next(node);
         continue;
      }

      nir_if *if0 = nir_cf_node_as_if(node);
      if (!if_is_mergeable_base(if0)) {
         node = nir_cf_node_next(node);
         continue;
      }

      nir_block *prev_block =
         nir_cf_node_as_block(nir_cf_node_prev(&if0->cf_node));
      bool if0_readonly = if_is_case_a_readonly(if0);
      unsigned local_peak =
         MAX2(block_live_out_halves(pressure, prev_block),
              if_peak_halves(pressure, if0));
      unsigned fused_count = 1;
      bool advance_past_if0 = false;

      while (!advance_past_if0) {
         nir_cf_node *mid_cf = nir_cf_node_next(&if0->cf_node);
         if (!mid_cf || mid_cf->type != nir_cf_node_block)
            break;
         nir_block *mid = nir_cf_node_as_block(mid_cf);
         nir_cf_node *if1_cf = nir_cf_node_next(&mid->cf_node);
         if (!if1_cf || if1_cf->type != nir_cf_node_if)
            break;
         nir_if *if1 = nir_cf_node_as_if(if1_cf);
         if (if1->condition.ssa != if0->condition.ssa ||
             !if_is_mergeable_base(if1))
            break;

         if (block_is_phis_only(mid)) {
            if (fused_count >= MAX_CASE_B_BATCH_IFS)
               break;
            bool if1_ro = if0_readonly && if_is_case_a_readonly(if1);
            const unsigned cand_peak =
               MAX2(local_peak, MAX2(block_peak_halves(pressure, mid),
                                     if_peak_halves(pressure, if1)));
            if (!if1_ro &&
                (pressure->shader_peak + PRESSURE_RESERVE_HALVES >=
                    PRESSURE_SPILL_GUARD_HALVES ||
                 local_pressure_headroom(cand_peak) == 0))
               break;
            if (!fuse_if_pair(shader, if0, if1, pressure))
               break;
            local_peak = cand_peak;
            if0_readonly = if1_ro;
            fused_count++;
            progress = true;
            continue;
         }

         if (try_case_a_batch(shader, if0, if0_readonly, local_peak, pressure)) {
            progress = true;
            /* Finish this GPR-capped batch and start a fresh batch at the
             * next uniform if so register pressure never accumulates across
             * consecutive batches. */
            advance_past_if0 = true;
            break;
         }

         if (fused_count < MAX_CASE_B_BATCH_IFS) {
            const unsigned cand_peak =
               MAX2(local_peak, MAX2(block_peak_halves(pressure, mid),
                                     if_peak_halves(pressure, if1)));
            if (can_fuse_case_b(if0, mid, if1, pressure, cand_peak)) {
               bool if1_ro = if0_readonly && if_is_case_a_readonly(if1);
               if (!fuse_if_pair(shader, if0, if1, pressure))
                  break;
               if0_readonly = if1_ro;
               local_peak = cand_peak;
               fused_count++;
               progress = true;
               continue;
            }
         }

         break;
      }

      node = nir_cf_node_next(&if0->cf_node);
   }

   return progress;
}

static bool
agx_nir_opt_coalesce_uniform_ifs_impl(nir_shader *shader,
                                      bool (*alloc_fail_hook)(void *),
                                      void *alloc_fail_data)
{
   bool progress = false;
   nir_function_impl *entry = nir_shader_get_entrypoint(shader);

   nir_foreach_function_impl(impl, shader) {
      const bool have_div =
         (impl->valid_metadata & nir_metadata_divergence) != 0;
      if (impl != entry ||
          !cf_list_has_adjacent_same_cond_ifs(&impl->body, have_div)) {
         nir_no_progress(impl);
         continue;
      }

      if (!have_div) {
         if (shader->options)
            nir_metadata_require(impl, nir_metadata_divergence);
         else
            nir_divergence_analysis_impl(impl, 0);

         if (!cf_list_has_adjacent_same_cond_ifs(&impl->body, true)) {
            nir_no_progress(impl);
            continue;
         }
      }

      void *mem_ctx = coalesce_ralloc_context(alloc_fail_hook, alloc_fail_data);
      struct pressure_info pressure = {0};
      if (!mem_ctx ||
          !estimate_live_pressure(mem_ctx, impl, &pressure, alloc_fail_hook,
                                  alloc_fail_data)) {
         ralloc_free(mem_ctx);
         nir_no_progress(impl);
         continue;
      }

      if (coalesce_uniform_ifs_in_list(shader, &impl->body, &pressure)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }

      ralloc_free(mem_ctx);
   }

   return progress;
}

bool
agx_nir_opt_coalesce_uniform_ifs(nir_shader *shader)
{
   return agx_nir_opt_coalesce_uniform_ifs_impl(shader, NULL, NULL);
}

bool
agx_nir_opt_coalesce_uniform_ifs_with_alloc_hook(nir_shader *shader,
                                                 bool (*should_fail)(void *),
                                                 void *data)
{
   return agx_nir_opt_coalesce_uniform_ifs_impl(shader, should_fail, data);
}
