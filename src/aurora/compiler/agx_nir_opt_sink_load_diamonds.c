/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Shrink live-register peaks created by wide readonly load diamonds:
 *
 * 1. Parallel two-arm load-diamond merge & LCA sink:
 *    When a single-block if/else diamond loads many scalar fields from two
 *    different readonly buffers/structs that share identical per-field byte
 *    deltas relative to each arm's (base, offset) — optionally wrapped in
 *    matching bounds_agx checks and/or identical unary f2f16 conversions —
 *    replace the wide bank of merged field PHIs with a single 64-bit struct
 *    base pointer PHI (plus a single 32-bit remaining-bounds PHI if bounded).
 *    Materialize each field load (coalesced up to vec4) at the safe dominance
 *    LCA of its uses, clamped to the merge block's loop depth. This halves
 *    load count across the diamond, skips loads for untaken downstream
 *    branches, and collapses dozens of long-lived PHIs into one pointer.
 *
 * 2. One-arm load-or-zero late-field deferral:
 *    When a chain of one-arm if (cond_k) { readonly loads } else { 0 }
 *    diamonds (optionally wrapped in an outer one-arm zero guard) feeds a
 *    large bank of scalar PHIs into a merge block M, and whole loads in the
 *    chain have all of their PHI consumers strictly late in M (after many
 *    earlier PHIs have already died and with no interfering stores, atomics,
 *    barriers, or coverage changes before the split point), defer those whole
 *    loads into matching conditional diamonds right before their earliest use.
 *    This splits the live-range peak without duplicating any memory loads.
 */

#include <stdlib.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"

#define MAX_CF_DEPTH 32
#define PART_A_MIN_PHIS 6
#define PART_A_COALESCE_WINDOW 32
#define PART_B_MAX_DIAMONDS 8
#define PART_B_MIN_TOTAL_HALVES 24
#define PART_B_MIN_SPLIT_IDX 64
#define PART_B_MIN_DEFERRED_HALVES 24
#define PART_B_MIN_NET_SAVED_HALVES 16
#define PART_B_DEFER_SCRATCH_HALVES 12

static nir_loop *
innermost_loop(nir_cf_node *node)
{
   for (; node != NULL; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

static bool
use_is_cross_lane_or_deriv(const nir_src *use)
{
   if (nir_src_is_if(use))
      return false;

   const nir_instr *user = nir_src_use_instr(use);
   if (user->type == nir_instr_type_tex)
      return nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(user));

   if (user->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
      if (nir_intrinsic_has_semantic(
             intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP) ||
          intr->intrinsic == nir_intrinsic_quad_ballot_agx)
         return true;

      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
         return true;
      default:
         break;
      }
   }

   return false;
}

static bool
instr_may_interfere_global(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return true;

   if (nir_intrinsic_infos[intr->intrinsic].flags &
       NIR_INTRINSIC_CAN_ELIMINATE)
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_store_uvs_agx:
   case nir_intrinsic_store_preamble:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
      return false;

   case nir_intrinsic_store_deref: {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!deref)
         return true;
      if (nir_deref_mode_must_be(deref, nir_var_shader_out |
                                           nir_var_mem_shared |
                                           nir_var_function_temp))
         return false;
      return true;
   }

   default:
      /* Global/SSBO/image/AGX stores, barriers, atomics, discards, demotes,
       * sample_mask_agx, tilebuffer/depth ops, and unknown intrinsics. */
      return true;
   }
}

static bool
cf_node_may_interfere_global(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr_may_interfere_global(instr))
            return true;
      }
   }
   return false;
}

static bool
path_is_safe_for_global_load(nir_block *from, nir_block *to,
                             bool forbid_divergent_if, bool has_div)
{
   if (to == from)
      return true;

   nir_cf_node *parent = from->cf_node.parent;
   nir_cf_node *chain[MAX_CF_DEPTH];
   unsigned depth = 0;

   for (nir_cf_node *node = &to->cf_node; node != parent; node = node->parent) {
      if (!node || depth == MAX_CF_DEPTH)
         return false;
      if (depth > 0) {
         if (node->type != nir_cf_node_if)
            return false;
         if (forbid_divergent_if &&
             (!has_div || nir_cf_node_as_if(node)->condition.ssa->divergent))
            return false;
      }
      chain[depth++] = node;
   }

   if (depth == 0)
      return false;

   nir_foreach_instr(instr, from) {
      if (instr->type != nir_instr_type_phi &&
          instr_may_interfere_global(instr))
         return false;
   }

   nir_cf_node *outer = chain[depth - 1];
   bool reached = false;
   for (nir_cf_node *s = nir_cf_node_next(&from->cf_node); s != NULL;
        s = nir_cf_node_next(s)) {
      if (s == outer) {
         reached = true;
         break;
      }
      if (cf_node_may_interfere_global(s))
         return false;
   }
   if (!reached)
      return false;

   for (unsigned d = depth - 1; d-- > 0;) {
      for (nir_cf_node *s = nir_cf_node_prev(chain[d]); s != NULL;
           s = nir_cf_node_prev(s)) {
         if (cf_node_may_interfere_global(s))
            return false;
      }
   }

   return true;
}

static bool
is_readonly_agx_load(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_agx &&
       intr->intrinsic != nir_intrinsic_load_constant_agx)
      return false;

   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
      return false;

   if ((access & (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE)) !=
       (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE))
      return false;

   return true;
}

static bool
is_zero_const(nir_def *def)
{
   if (def->num_components != 1)
      return false;
   nir_scalar s = nir_scalar_resolved(def, 0);
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0;
}

static unsigned
block_num_preds(const nir_block *blk)
{
   return util_dynarray_num_elements(&blk->predecessors, nir_block *);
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

static nir_phi_src *
find_phi_src(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src;
   }
   return NULL;
}

/* =========================================================================
 * Part A: Parallel two-arm load-diamond merge & LCA sink
 * ========================================================================= */

struct agx_load_addr {
   nir_intrinsic_instr *load;
   nir_def *base;
   nir_def *dyn_off; /* NULL if offset src is compile-time constant */
   uint8_t dyn_scale;
   bool dyn_sext;
   int64_t const_byte_off;
   bool is_constant_load;
   enum gl_access_qualifier access;
};

static bool
decode_agx_load_addr(nir_intrinsic_instr *ld, unsigned comp,
                     struct agx_load_addr *out)
{
   if (!is_readonly_agx_load(ld))
      return false;
   if (nir_intrinsic_format(ld) != PIPE_FORMAT_R32_UINT ||
       ld->def.bit_size != 32 || comp >= ld->def.num_components)
      return false;

   const uint32_t mem_base = nir_intrinsic_base(ld);
   if (mem_base & (AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                   AGX_NIR_MEMORY_UNPACK_W8_WORD))
      return false;

   const bool index_bytes = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned shift = mem_base & 3u;
   if (!index_bytes && shift > 3u)
      return false;

   const unsigned scale = index_bytes ? 0u : (2u + shift);
   const int32_t byte_offset =
      (int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const bool sext = nir_intrinsic_sign_extend(ld);

   nir_def *base_def = ld->src[0].ssa;
   nir_def *off_def = ld->src[1].ssa;
   if (base_def->bit_size != 64 || base_def->num_components != 1 ||
       off_def->bit_size != 32 || off_def->num_components != 1)
      return false;

   out->load = ld;
   out->base = base_def;
   out->is_constant_load = (ld->intrinsic == nir_intrinsic_load_constant_agx);
   out->access = nir_intrinsic_access(ld);

   nir_scalar off_s = nir_scalar_resolved(off_def, 0);
   if (nir_scalar_is_const(off_s)) {
      int64_t raw = sext ? (int64_t)(int32_t)nir_scalar_as_uint(off_s)
                         : (int64_t)nir_scalar_as_uint(off_s);
      out->dyn_off = NULL;
      out->dyn_scale = 0;
      out->dyn_sext = false;
      out->const_byte_off = (raw << scale) + (int64_t)byte_offset +
                            (int64_t)comp * 4;
   } else {
      out->dyn_off = off_def;
      out->dyn_scale = (uint8_t)scale;
      out->dyn_sext = sext;
      out->const_byte_off = (int64_t)byte_offset + (int64_t)comp * 4;
   }

   return true;
}

struct arm_field_match {
   nir_op post_op; /* nir_num_opcodes if none, else f2f16/f2f16_rtne/f2f16_rtz */
   bool has_bounds;
   uint32_t bounds_end;
   nir_def *bounds_rem;
   struct agx_load_addr addr;
};

static bool
is_supported_post_op(nir_op op)
{
   return op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz;
}

static bool
match_arm_field(nir_def *val, nir_block *arm_blk, struct arm_field_match *out)
{
   memset(out, 0, sizeof(*out));
   out->post_op = nir_num_opcodes;

   nir_scalar cur = nir_scalar_resolved(val, 0);

   /* Optional unary f2f16 post-op inside arm_blk. */
   if (nir_scalar_is_alu(cur)) {
      nir_alu_instr *alu = nir_def_as_alu(cur.def);
      if (is_supported_post_op(alu->op) && alu->instr.block == arm_blk &&
          !alu->fp_math_ctrl) {
         out->post_op = alu->op;
         cur = nir_scalar_chase_alu_src(cur, 0);
      }
   }

   /* Optional bounds_agx(load.c, const_end, rem) inside arm_blk. */
   if (nir_scalar_is_alu(cur)) {
      nir_alu_instr *alu = nir_def_as_alu(cur.def);
      if (alu->op == nir_op_bounds_agx && alu->instr.block == arm_blk) {
         nir_scalar end_s = nir_scalar_chase_alu_src(cur, 1);
         nir_scalar rem_s = nir_scalar_chase_alu_src(cur, 2);
         if (!nir_scalar_is_const(end_s) || rem_s.def->num_components != 1 ||
             rem_s.def->bit_size != 32)
            return false;
         uint64_t end_v = nir_scalar_as_uint(end_s);
         if (end_v < 4 || end_v > 65535)
            return false;
         if (!nir_block_dominates(nir_def_block(rem_s.def), arm_blk))
            return false;
         out->has_bounds = true;
         out->bounds_end = (uint32_t)end_v;
         out->bounds_rem = rem_s.def;
         cur = nir_scalar_chase_alu_src(cur, 0);
      }
   }

   nir_instr *cur_instr = nir_def_instr(cur.def);
   if (cur_instr->type != nir_instr_type_intrinsic ||
       cur_instr->block != arm_blk)
      return false;

   return decode_agx_load_addr(nir_instr_as_intrinsic(cur_instr),
                               cur.comp, &out->addr);
}

struct parallel_phi_entry {
   nir_phi_instr *phi;
   struct arm_field_match then_m;
   struct arm_field_match else_m;
   int64_t diff; /* then.const_byte_off - else.const_byte_off */
   int64_t bounds_k_then; /* bounds_end - const_byte_off (when bounded) */
   int64_t bounds_k_else;
   uint32_t delta; /* then.const_byte_off - min_then_off */
   nir_block *target_blk;
   nir_instr *first_use_instr;
   unsigned first_use_idx;
};

static bool
entries_same_group(const struct parallel_phi_entry *a,
                   const struct parallel_phi_entry *b)
{
   if (a->diff != b->diff)
      return false;
   if (a->then_m.addr.base != b->then_m.addr.base ||
       a->then_m.addr.dyn_off != b->then_m.addr.dyn_off ||
       a->then_m.addr.dyn_scale != b->then_m.addr.dyn_scale ||
       a->then_m.addr.dyn_sext != b->then_m.addr.dyn_sext)
      return false;
   if (a->else_m.addr.base != b->else_m.addr.base ||
       a->else_m.addr.dyn_off != b->else_m.addr.dyn_off ||
       a->else_m.addr.dyn_scale != b->else_m.addr.dyn_scale ||
       a->else_m.addr.dyn_sext != b->else_m.addr.dyn_sext)
      return false;
   if (a->then_m.has_bounds != b->then_m.has_bounds ||
       a->else_m.has_bounds != b->else_m.has_bounds)
      return false;
   if (a->then_m.has_bounds &&
       (a->then_m.bounds_rem != b->then_m.bounds_rem ||
        a->bounds_k_then != b->bounds_k_then))
      return false;
   if (a->else_m.has_bounds &&
       (a->else_m.bounds_rem != b->else_m.bounds_rem ||
        a->bounds_k_else != b->bounds_k_else))
      return false;
   return true;
}

static int
cmp_entry_by_block_and_delta(const void *pa, const void *pb)
{
   const struct parallel_phi_entry *a = *(const struct parallel_phi_entry *const *)pa;
   const struct parallel_phi_entry *b = *(const struct parallel_phi_entry *const *)pb;
   if (a->target_blk->index != b->target_blk->index)
      return a->target_blk->index < b->target_blk->index ? -1 : 1;
   if (a->delta != b->delta)
      return a->delta < b->delta ? -1 : 1;
   if (a->first_use_idx != b->first_use_idx)
      return a->first_use_idx < b->first_use_idx ? -1 : 1;
   return 0;
}

static nir_def *
build_arm_ptr(nir_builder *b, nir_def *base, nir_def *dyn_off, uint8_t scale,
              bool sext, int64_t const_byte_off)
{
   nir_def *ptr = base;
   if (dyn_off != NULL) {
      nir_def *off64 = sext ? nir_i2i64(b, dyn_off) : nir_u2u64(b, dyn_off);
      if (scale > 0)
         off64 = nir_ishl_imm(b, off64, scale);
      ptr = nir_iadd(b, ptr, off64);
   }
   if (const_byte_off != 0)
      ptr = nir_iadd_imm(b, ptr, (uint64_t)const_byte_off);
   return ptr;
}

static void
find_placement_in_block(nir_phi_instr *phi, nir_block *blk,
                        nir_instr **first_use_out,
                        unsigned *first_use_idx_out)
{
   /* Find earliest direct non-PHI instruction use or interfering op in blk. */
   unsigned idx = 0;
   nir_instr *earliest = NULL;
   unsigned earliest_idx = UINT_MAX;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_phi)
         continue;
      idx++;
      if (instr_may_interfere_global(instr)) {
         earliest = instr;
         earliest_idx = idx;
         break;
      }
      bool uses_phi = false;
      nir_foreach_use(use, &phi->def) {
         if (nir_src_use_instr(use) == instr) {
            uses_phi = true;
            break;
         }
      }
      if (uses_phi) {
         earliest = instr;
         earliest_idx = idx;
         break;
      }
   }

   *first_use_out = earliest;
   *first_use_idx_out = earliest_idx;
}

static void
find_phi_sink_location(nir_phi_instr *phi, nir_block *merge, bool has_div,
                       nir_block **target_out, nir_instr **first_use_out,
                       unsigned *first_use_idx_out)
{
   bool forbid_div = false;
   nir_block *lca = NULL;
   bool reachable = true;

   nir_foreach_use_including_if(use, &phi->def) {
      nir_block *use_blk = nir_src_get_block(use);
      if (nir_block_is_unreachable(use_blk)) {
         reachable = false;
         break;
      }
      if (use_is_cross_lane_or_deriv(use))
         forbid_div = true;
      lca = lca ? nir_dominance_lca(lca, use_blk) : use_blk;
   }

   if (!reachable || !lca || !nir_block_dominates(merge, lca))
      lca = merge;

   nir_loop *merge_loop = innermost_loop(&merge->cf_node);
   while (lca && lca != merge && innermost_loop(&lca->cf_node) != merge_loop)
      lca = lca->imm_dom;
   if (!lca || !nir_block_dominates(merge, lca))
      lca = merge;

   while (lca != merge &&
          !path_is_safe_for_global_load(merge, lca, forbid_div, has_div)) {
      lca = lca->imm_dom;
      if (!lca || !nir_block_dominates(merge, lca)) {
         lca = merge;
         break;
      }
   }

   *target_out = lca;
   find_placement_in_block(phi, lca, first_use_out, first_use_idx_out);
}

static bool
try_merge_parallel_load_diamond(nir_shader *shader, nir_if *nif, bool has_div)
{
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   if (then_blk != nir_if_last_then_block(nif) ||
       else_blk != nir_if_last_else_block(nif))
      return false;

   nir_cf_node *next_cf = nir_cf_node_next(&nif->cf_node);
   if (!next_cf || next_cf->type != nir_cf_node_block)
      return false;
   nir_block *merge = nir_cf_node_as_block(next_cf);
   if (block_num_preds(merge) != 2 || !block_has_pred(merge, then_blk) ||
       !block_has_pred(merge, else_blk))
      return false;

   struct util_dynarray all_entries = UTIL_DYNARRAY_INIT;

   nir_foreach_phi(phi, merge) {
      if (phi->def.num_components != 1 ||
          (phi->def.bit_size != 16 && phi->def.bit_size != 32))
         continue;

      nir_phi_src *src_then = find_phi_src(phi, then_blk);
      nir_phi_src *src_else = find_phi_src(phi, else_blk);
      if (!src_then || !src_else)
         continue;

      struct parallel_phi_entry e = { .phi = phi };
      if (!match_arm_field(src_then->src.ssa, then_blk, &e.then_m) ||
          !match_arm_field(src_else->src.ssa, else_blk, &e.else_m))
         continue;

      if (e.then_m.post_op != e.else_m.post_op)
         continue;

      e.diff = e.then_m.addr.const_byte_off - e.else_m.addr.const_byte_off;
      if (e.then_m.has_bounds)
         e.bounds_k_then =
            (int64_t)e.then_m.bounds_end - e.then_m.addr.const_byte_off;
      if (e.else_m.has_bounds)
         e.bounds_k_else =
            (int64_t)e.else_m.bounds_end - e.else_m.addr.const_byte_off;

      util_dynarray_append(&all_entries, e);
   }

   unsigned total =
      util_dynarray_num_elements(&all_entries, struct parallel_phi_entry);
   if (total < PART_A_MIN_PHIS) {
      util_dynarray_fini(&all_entries);
      return false;
   }

   struct parallel_phi_entry *entries = all_entries.data;
   bool *visited = calloc(total, sizeof(bool));
   bool progress = false;

   for (unsigned i = 0; i < total; i++) {
      if (visited[i])
         continue;

      struct util_dynarray group = UTIL_DYNARRAY_INIT;
      for (unsigned j = i; j < total; j++) {
         if (!visited[j] && entries_same_group(&entries[i], &entries[j])) {
            visited[j] = true;
            struct parallel_phi_entry *ep = &entries[j];
            util_dynarray_append(&group, ep);
         }
      }

      unsigned count =
         util_dynarray_num_elements(&group, struct parallel_phi_entry *);
      if (count < PART_A_MIN_PHIS) {
         util_dynarray_fini(&group);
         continue;
      }

      struct parallel_phi_entry **g = group.data;
      int64_t min_then = INT64_MAX;
      int64_t max_then = INT64_MIN;
      bool valid = true;
      for (unsigned k = 0; k < count; k++) {
         int64_t off = g[k]->then_m.addr.const_byte_off;
         if (off < min_then)
            min_then = off;
         if (off > max_then)
            max_then = off;
      }

      int64_t min_else = min_then - g[0]->diff;
      bool bounded = g[0]->then_m.has_bounds || g[0]->else_m.has_bounds;
      int64_t sub_then = 0, sub_else = 0;
      if (g[0]->then_m.has_bounds) {
         sub_then = min_then + g[0]->bounds_k_then - 4;
         if (sub_then < 0 || sub_then > (int64_t)UINT32_MAX - 255)
            valid = false;
      }
      if (g[0]->else_m.has_bounds) {
         sub_else = min_else + g[0]->bounds_k_else - 4;
         if (sub_else < 0 || sub_else > (int64_t)UINT32_MAX - 255)
            valid = false;
      }

      for (unsigned k = 0; k < count && valid; k++) {
         int64_t d = g[k]->then_m.addr.const_byte_off - min_then;
         if (d < 0 || (d & 3) != 0)
            valid = false;
         if (bounded && d + 4 > 255)
            valid = false;
         if (!bounded && (d / 4) > 65535)
            valid = false;
         g[k]->delta = (uint32_t)d;
      }

      if (!valid) {
         util_dynarray_fini(&group);
         continue;
      }

      /* Compute merged load properties across all entries in the group. */
      bool all_const_load = true;
      enum gl_access_qualifier inter_access =
         ACCESS_IN_BOUNDS | ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER |
         ACCESS_NON_WRITEABLE;
      enum gl_access_qualifier robust_access = 0;
      for (unsigned k = 0; k < count; k++) {
         all_const_load &= g[k]->then_m.addr.is_constant_load &&
                           g[k]->else_m.addr.is_constant_load;
         inter_access &= g[k]->then_m.addr.access & g[k]->else_m.addr.access;
         robust_access |= (g[k]->then_m.addr.access | g[k]->else_m.addr.access) &
                          (ACCESS_ROBUST_PER_COMPONENT |
                           ACCESS_ROBUST_PER_ELEMENT);
      }
      enum gl_access_qualifier merged_access = inter_access | robust_access;

      /* Compute sink targets before modifying merge PHIs. */
      for (unsigned k = 0; k < count; k++) {
         find_phi_sink_location(g[k]->phi, merge, has_div, &g[k]->target_blk,
                                &g[k]->first_use_instr, &g[k]->first_use_idx);
      }

      /* Tail-pointer-lifetime clamp: keeping the 64-bit pointer PHI (plus
       * optional 32-bit bounds PHI) live across a long downstream stretch just
       * to defer 1-2 late scalar fields increases peak live pressure across all
       * intervening high-pressure regions. Find the earliest target block (or
       * merge) whose strict tail costs less than the carrier (or ties it across
       * a multi-block gap) and pull those tail fields back along their safe
       * merge -> target_blk dominator chain so the pointer PHI dies early. */
      const unsigned carrier_halves = bounded ? 6u : 4u;
      nir_block *cut_blk = NULL;
      unsigned cut_idx = UINT_MAX;
      for (unsigned ci = 0; ci <= count; ci++) {
         nir_block *cand = (ci == count) ? merge : g[ci]->target_blk;
         if (cand->index >= cut_idx)
            continue;

         unsigned tail_halves = 0;
         unsigned min_tail_idx = UINT_MAX;
         for (unsigned k = 0; k < count; k++) {
            if (g[k]->target_blk->index > cand->index) {
               tail_halves += DIV_ROUND_UP(g[k]->phi->def.bit_size, 16);
               if (g[k]->target_blk->index < min_tail_idx)
                  min_tail_idx = g[k]->target_blk->index;
            }
         }

         if (tail_halves > 0 &&
             (tail_halves < carrier_halves ||
              (tail_halves == carrier_halves &&
               min_tail_idx > cand->index + 4u))) {
            cut_blk = cand;
            cut_idx = cand->index;
         }
      }

      if (cut_blk) {
         for (unsigned k = 0; k < count; k++) {
            if (g[k]->target_blk->index <= cut_blk->index)
               continue;
            nir_block *d = g[k]->target_blk;
            while (d != merge && d->imm_dom &&
                   d->imm_dom->index > cut_blk->index)
               d = d->imm_dom;
            if (d != merge && d->imm_dom == cut_blk)
               d = cut_blk;
            if (d != g[k]->target_blk && nir_block_dominates(merge, d)) {
               g[k]->target_blk = d;
               find_placement_in_block(g[k]->phi, d, &g[k]->first_use_instr,
                                       &g[k]->first_use_idx);
            }
         }
      }

      /* Emit unified base pointer in each arm and merge via 64-bit PHI. */
      nir_builder b_then =
         nir_builder_at(nir_after_block_before_jump(then_blk));
      nir_def *ptr_then = build_arm_ptr(&b_then, g[0]->then_m.addr.base,
                                        g[0]->then_m.addr.dyn_off,
                                        g[0]->then_m.addr.dyn_scale,
                                        g[0]->then_m.addr.dyn_sext, min_then);
      nir_def *rem_then = NULL;
      if (bounded) {
         if (!g[0]->then_m.has_bounds)
            rem_then = nir_imm_int(&b_then, UINT32_MAX);
         else if (sub_then == 0)
            rem_then = g[0]->then_m.bounds_rem;
         else
            rem_then = nir_usub_sat(&b_then, g[0]->then_m.bounds_rem,
                                    nir_imm_int(&b_then, (uint32_t)sub_then));
      }

      nir_builder b_else =
         nir_builder_at(nir_after_block_before_jump(else_blk));
      nir_def *ptr_else = build_arm_ptr(&b_else, g[0]->else_m.addr.base,
                                        g[0]->else_m.addr.dyn_off,
                                        g[0]->else_m.addr.dyn_scale,
                                        g[0]->else_m.addr.dyn_sext, min_else);
      nir_def *rem_else = NULL;
      if (bounded) {
         if (!g[0]->else_m.has_bounds)
            rem_else = nir_imm_int(&b_else, UINT32_MAX);
         else if (sub_else == 0)
            rem_else = g[0]->else_m.bounds_rem;
         else
            rem_else = nir_usub_sat(&b_else, g[0]->else_m.bounds_rem,
                                    nir_imm_int(&b_else, (uint32_t)sub_else));
      }

      nir_phi_instr *ptr_phi = nir_phi_instr_create(shader);
      nir_def_init(&ptr_phi->instr, &ptr_phi->def, 1, 64);
      nir_phi_instr_add_src(ptr_phi, then_blk, ptr_then);
      nir_phi_instr_add_src(ptr_phi, else_blk, ptr_else);
      nir_instr_insert(nir_before_block(merge), &ptr_phi->instr);

      nir_phi_instr *rem_phi = NULL;
      if (bounded) {
         rem_phi = nir_phi_instr_create(shader);
         nir_def_init(&rem_phi->instr, &rem_phi->def, 1, 32);
         nir_phi_instr_add_src(rem_phi, then_blk, rem_then);
         nir_phi_instr_add_src(rem_phi, else_blk, rem_else);
         nir_instr_insert(nir_before_block(merge), &rem_phi->instr);
      }

      /* Sort entries by (target_blk, delta) and emit coalesced vector loads. */
      qsort(g, count, sizeof(*g), cmp_entry_by_block_and_delta);

      unsigned k = 0;
      while (k < count) {
         nir_block *blk = g[k]->target_blk;
         uint32_t start_delta = g[k]->delta;
         uint32_t end_delta = start_delta;
         nir_instr *place_before = g[k]->first_use_instr;
         unsigned min_idx = g[k]->first_use_idx;
         unsigned max_idx = g[k]->first_use_idx;

         unsigned end_k = k + 1;
         while (end_k < count && g[end_k]->target_blk == blk) {
            uint32_t d = g[end_k]->delta;
            if (d > end_delta + 4)
               break;
            if ((d - start_delta) / 4 >= 4)
               break;

            /* Only coalesce entries with compatible placement positions. */
            unsigned cur_idx = g[end_k]->first_use_idx;
            if ((min_idx == UINT_MAX) != (cur_idx == UINT_MAX))
               break;
            if (cur_idx != UINT_MAX) {
               unsigned new_min = MIN2(min_idx, cur_idx);
               unsigned new_max = MAX2(max_idx, cur_idx);
               if (new_max - new_min > PART_A_COALESCE_WINDOW)
                  break;
               min_idx = new_min;
               max_idx = new_max;
               if (cur_idx < (place_before ? min_idx + 1 : UINT_MAX) &&
                   cur_idx == new_min)
                  place_before = g[end_k]->first_use_instr;
            }
            if (d > end_delta)
               end_delta = d;
            end_k++;
         }

         /* Recompute exact earliest place_before across [k, end_k). */
         place_before = NULL;
         unsigned best_idx = UINT_MAX;
         for (unsigned m = k; m < end_k; m++) {
            if (g[m]->first_use_idx < best_idx) {
               best_idx = g[m]->first_use_idx;
               place_before = g[m]->first_use_instr;
            }
         }

         nir_builder b = place_before
                            ? nir_builder_at(nir_before_instr(place_before))
                            : nir_builder_at(nir_after_block_before_jump(blk));

         unsigned ncomp = (end_delta - start_delta) / 4 + 1;
         assert(ncomp >= 1 && ncomp <= 4);
         uint32_t word_off = start_delta / 4;
         bool sext_imm = word_off <= 32767;
         nir_def *off_imm = nir_imm_int(&b, word_off);

         nir_def *loaded =
            all_const_load
               ? nir_load_constant_agx(&b, ncomp, 32, &ptr_phi->def, off_imm,
                                       .access = merged_access, .base = 0,
                                       .format = PIPE_FORMAT_R32_UINT,
                                       .sign_extend = sext_imm)
               : nir_load_agx(&b, ncomp, 32, &ptr_phi->def, off_imm,
                              .access = merged_access, .base = 0,
                              .format = PIPE_FORMAT_R32_UINT,
                              .sign_extend = sext_imm);

         for (unsigned m = k; m < end_k; m++) {
            unsigned comp = (g[m]->delta - start_delta) / 4;
            nir_def *val = nir_channel(&b, loaded, comp);
            if (bounded) {
               val = nir_bounds_agx(&b, val, nir_imm_int(&b, g[m]->delta + 4),
                                    &rem_phi->def);
            }
            if (g[m]->then_m.post_op != nir_num_opcodes)
               val = nir_build_alu1(&b, g[m]->then_m.post_op, val);

            nir_def_rewrite_uses(&g[m]->phi->def, val);
            nir_instr_remove(&g[m]->phi->instr);
         }

         k = end_k;
      }

      progress = true;
      util_dynarray_fini(&group);
   }

   free(visited);
   util_dynarray_fini(&all_entries);
   return progress;
}

static bool
walk_cf_list_part_a(nir_shader *shader, struct exec_list *cf_list, bool has_div)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= walk_cf_list_part_a(shader, &nif->then_list, has_div);
         progress |= walk_cf_list_part_a(shader, &nif->else_list, has_div);
         progress |= try_merge_parallel_load_diamond(shader, nif, has_div);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= walk_cf_list_part_a(shader, &loop->body, has_div);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/* =========================================================================
 * Part B: One-arm load-or-zero late-field deferral
 * ========================================================================= */

struct one_arm_diamond {
   nir_if *nif;
   nir_block *arm_blk;
   nir_block *empty_blk;
   nir_block *join_blk;
   bool invert_cond; /* true if non-empty arm was else */
   nir_def *cond_def;
};

struct zero_arm_phi_info {
   nir_phi_instr *outer_phi; /* PHI consumed by merge M (== inner_phi for Form 1) */
   nir_phi_instr *inner_phi; /* PHI in join_blk of diamond_idx */
   nir_def *arm_val;
   unsigned diamond_idx;
   unsigned first_use_idx;
   unsigned last_use_idx;
   unsigned halves;
   bool deferrable;
   struct util_dynarray slice_loads; /* nir_instr * loads inside arm_blk */
   nir_def *deferred_inner_def;
};

static bool
match_one_arm_diamond(nir_if *nif, struct one_arm_diamond *out)
{
   nir_block *t_first = nir_if_first_then_block(nif);
   nir_block *t_last = nir_if_last_then_block(nif);
   nir_block *e_first = nir_if_first_else_block(nif);
   nir_block *e_last = nir_if_last_else_block(nif);
   if (t_first != t_last || e_first != e_last)
      return false;

   nir_cf_node *next_cf = nir_cf_node_next(&nif->cf_node);
   if (!next_cf || next_cf->type != nir_cf_node_block)
      return false;
   nir_block *join = nir_cf_node_as_block(next_cf);
   if (block_num_preds(join) != 2 || !block_has_pred(join, t_first) ||
       !block_has_pred(join, e_first))
      return false;

   bool t_empty = exec_list_is_empty(&t_first->instr_list);
   bool e_empty = exec_list_is_empty(&e_first->instr_list);
   if (t_empty == e_empty)
      return false;

   out->nif = nif;
   out->join_blk = join;
   out->cond_def = nif->condition.ssa;
   if (e_empty) {
      out->arm_blk = t_first;
      out->empty_blk = e_first;
      out->invert_cond = false;
   } else {
      out->arm_blk = e_first;
      out->empty_blk = t_first;
      out->invert_cond = true;
   }
   return true;
}

static bool
instr_is_pure_clonable(const nir_instr *instr, bool allow_loads)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov || alu->op == nir_op_bcsel ||
          alu->op == nir_op_bounds_agx)
         return true;
      /* Exclude anything exotic; standard scalar/vector pure ALU is fine. */
      return true;
   }

   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble)
         return true;
      if (allow_loads && is_readonly_agx_load(intr))
         return true;
      return false;
   }

   default:
      return false;
   }
}

static bool
block_is_pure_join(nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (!instr_is_pure_clonable(instr, false))
         return false;
   }
   return true;
}

struct slice_collect_ctx {
   nir_block *dom_boundary; /* External inputs must dominate dom_boundary */
   nir_block *allowed_blk;  /* NULL => any block inside outer_arm; else single block */
   nir_cf_node *outer_if_cf;
   bool allow_loads;
   struct set *visited;
   struct util_dynarray *loads_out;
   bool ok;
};

static bool
collect_slice_src_cb(nir_src *src, void *state)
{
   struct slice_collect_ctx *ctx = state;
   if (!ctx->ok)
      return false;

   nir_instr *def_instr = nir_def_instr(src->ssa);
   nir_block *def_blk = def_instr->block;

   /* Already dominates the insertion boundary -> external invariant input. */
   if (nir_block_dominates(def_blk, ctx->dom_boundary))
      return true;

   /* Otherwise must lie inside the allowed clonable region. */
   if (ctx->allowed_blk) {
      if (def_blk != ctx->allowed_blk) {
         ctx->ok = false;
         return false;
      }
   } else {
      /* Must be a pure block directly inside outer_if's non-empty arm (not a PHI). */
      if (def_instr->type == nir_instr_type_phi) {
         ctx->ok = false;
         return false;
      }
      if (!ctx->outer_if_cf || def_blk->cf_node.parent != ctx->outer_if_cf) {
         ctx->ok = false;
         return false;
      }
   }

   if (!instr_is_pure_clonable(def_instr, ctx->allow_loads)) {
      ctx->ok = false;
      return false;
   }

   if (_mesa_set_search(ctx->visited, def_instr))
      return true;

   _mesa_set_add(ctx->visited, def_instr);
   if (ctx->loads_out && def_instr->type == nir_instr_type_intrinsic &&
       is_readonly_agx_load(nir_instr_as_intrinsic(def_instr))) {
      util_dynarray_append(ctx->loads_out, def_instr);
   }

   return nir_foreach_src(def_instr, collect_slice_src_cb, ctx);
}

static bool
collect_backward_slice(nir_def *root, nir_block *dom_boundary,
                       nir_block *allowed_blk, nir_cf_node *outer_if_cf,
                       bool allow_loads, struct set *visited,
                       struct util_dynarray *loads_out)
{
   nir_instr *root_instr = nir_def_instr(root);
   if (nir_block_dominates(root_instr->block, dom_boundary))
      return true;

   if (allowed_blk) {
      if (root_instr->block != allowed_blk)
         return false;
   } else {
      if (root_instr->type == nir_instr_type_phi || !outer_if_cf ||
          root_instr->block->cf_node.parent != outer_if_cf)
         return false;
   }

   if (!instr_is_pure_clonable(root_instr, allow_loads))
      return false;

   if (!_mesa_set_search(visited, root_instr)) {
      _mesa_set_add(visited, root_instr);
      if (loads_out && root_instr->type == nir_instr_type_intrinsic &&
          is_readonly_agx_load(nir_instr_as_intrinsic(root_instr))) {
         util_dynarray_append(loads_out, root_instr);
      }
      struct slice_collect_ctx ctx = {
         .dom_boundary = dom_boundary,
         .allowed_blk = allowed_blk,
         .outer_if_cf = outer_if_cf,
         .allow_loads = allow_loads,
         .visited = visited,
         .loads_out = loads_out,
         .ok = true,
      };
      nir_foreach_src(root_instr, collect_slice_src_cb, &ctx);
      return ctx.ok;
   }
   return true;
}

/* Check that every transitive consumer of `load` inside `arm_blk` reaches ONLY
 * PHIs belonging to `allowed_phis` (and never escapes to an untracked user or
 * side effect). */
static bool
load_exclusively_feeds_phis(nir_instr *load, nir_block *arm_blk,
                            struct set *allowed_inner_phis)
{
   nir_def *ld_def = nir_instr_def(load);
   if (!ld_def)
      return false;

   struct util_dynarray worklist = UTIL_DYNARRAY_INIT;
   struct set *seen = _mesa_pointer_set_create(NULL);
   util_dynarray_append(&worklist, ld_def);
   _mesa_set_add(seen, ld_def);

   bool ok = true;
   while (ok && util_dynarray_num_elements(&worklist, nir_def *) > 0) {
      nir_def *cur = util_dynarray_pop(&worklist, nir_def *);
      nir_foreach_use_including_if(use, cur) {
         if (nir_src_is_if(use)) {
            ok = false;
            break;
         }
         nir_instr *user = nir_src_use_instr(use);
         if (user->type == nir_instr_type_phi) {
            if (!_mesa_set_search(allowed_inner_phis, user)) {
               ok = false;
               break;
            }
            continue;
         }
         if (user->block != arm_blk || !instr_is_pure_clonable(user, false)) {
            ok = false;
            break;
         }
         nir_def *udef = nir_instr_def(user);
         if (!udef) {
            ok = false;
            break;
         }
         if (!_mesa_set_search(seen, udef)) {
            _mesa_set_add(seen, udef);
            util_dynarray_append(&worklist, udef);
         }
      }
   }

   _mesa_set_destroy(seen, NULL);
   util_dynarray_fini(&worklist);
   return ok;
}

static nir_def *
clone_slice_in_block(nir_shader *shader, nir_builder *b, nir_block *src_blk,
                     struct set *slice_instrs, nir_def *root_def,
                     struct hash_table *remap)
{
   nir_foreach_instr(instr, src_blk) {
      if (!_mesa_set_search(slice_instrs, instr))
         continue;
      nir_def *orig_def = nir_instr_def(instr);
      if (orig_def && _mesa_hash_table_search(remap, orig_def))
         continue;
      nir_instr *cloned = nir_instr_clone_deep(shader, instr, remap);
      nir_builder_instr_insert(b, cloned);
   }

   struct hash_entry *he = _mesa_hash_table_search(remap, root_def);
   return he ? (nir_def *)he->data : root_def;
}

static nir_def *
clone_outer_cond_slice(nir_shader *shader, nir_builder *b,
                       struct exec_list *outer_arm_list,
                       nir_block *outer_pred, nir_cf_node *outer_if_cf,
                       nir_def *cond_def)
{
   if (nir_block_dominates(nir_def_block(cond_def), outer_pred))
      return cond_def;

   struct set *slice = _mesa_pointer_set_create(NULL);
   bool ok = collect_backward_slice(cond_def, outer_pred, NULL, outer_if_cf,
                                    false, slice, NULL);
   assert(ok);
   (void)ok;

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   foreach_list_typed(nir_cf_node, cf, node, outer_arm_list) {
      if (cf->type != nir_cf_node_block)
         continue;
      nir_block *blk = nir_cf_node_as_block(cf);
      nir_foreach_instr(instr, blk) {
         if (!_mesa_set_search(slice, instr))
            continue;
         nir_instr *cloned = nir_instr_clone_deep(shader, instr, remap);
         nir_builder_instr_insert(b, cloned);
      }
   }

   struct hash_entry *he = _mesa_hash_table_search(remap, cond_def);
   nir_def *res = he ? (nir_def *)he->data : cond_def;
   _mesa_hash_table_destroy(remap, NULL);
   _mesa_set_destroy(slice, NULL);
   return res;
}

static unsigned
part_b_def_halves(const nir_def *def)
{
   if (!def || def->bit_size == 1)
      return 0;
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return 0;
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_preamble)
      return 0;
   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

struct part_b_ext_live_ctx {
   nir_block *merge;
   struct hash_table *instr_to_idx;
   struct set *tracked_outer_phis;
   struct set *seen_ext;
   int32_t *live_delta;
   unsigned body_len;
};

static bool
part_b_record_ext_src_cb(nir_src *src, void *state)
{
   struct part_b_ext_live_ctx *ctx = state;
   nir_def *def = src->ssa;
   unsigned h = part_b_def_halves(def);
   if (h == 0)
      return true;
   if (_mesa_set_search(ctx->tracked_outer_phis, def))
      return true;

   nir_instr *dinstr = nir_def_instr(def);
   if (dinstr->block == ctx->merge && dinstr->type != nir_instr_type_phi)
      return true;

   if (_mesa_set_search(ctx->seen_ext, def))
      return true;
   _mesa_set_add(ctx->seen_ext, def);

   unsigned last_use = 0;
   bool all_in_merge = true;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         all_in_merge = false;
         break;
      }
      nir_instr *user = nir_src_use_instr(use);
      if (user->block != ctx->merge || user->type == nir_instr_type_phi) {
         all_in_merge = false;
         break;
      }
      struct hash_entry *he = _mesa_hash_table_search(ctx->instr_to_idx, user);
      if (!he) {
         all_in_merge = false;
         break;
      }
      unsigned u_idx = (unsigned)((uintptr_t)he->data - 1);
      if (u_idx > last_use)
         last_use = u_idx;
   }

   if (all_in_merge && last_use < ctx->body_len) {
      ctx->live_delta[0] += (int32_t)h;
      ctx->live_delta[last_use + 1] -= (int32_t)h;
   }
   return true;
}

static bool
try_defer_merge_block_chain(nir_shader *shader, nir_block *merge)
{
   nir_cf_node *prev_cf = nir_cf_node_prev(&merge->cf_node);
   if (!prev_cf || prev_cf->type != nir_cf_node_if)
      return false;

   /* Try Form 2 (outer one-arm zero guard containing sequential 1-arm
    * diamonds) first, then Form 1 (direct sequential 1-arm diamonds). */
   nir_if *outer_if = NULL;
   bool outer_invert = false;
   nir_block *outer_empty = NULL;
   nir_block *outer_last = NULL;
   nir_block *dom_boundary = merge;
   struct exec_list *outer_arm_list = NULL;

   struct one_arm_diamond diamonds[PART_B_MAX_DIAMONDS];
   unsigned num_diamonds = 0;

   nir_if *prev_if = nir_cf_node_as_if(prev_cf);
   bool prev_t_empty =
      nir_if_first_then_block(prev_if) == nir_if_last_then_block(prev_if) &&
      exec_list_is_empty(&nir_if_first_then_block(prev_if)->instr_list);
   bool prev_e_empty =
      nir_if_first_else_block(prev_if) == nir_if_last_else_block(prev_if) &&
      exec_list_is_empty(&nir_if_first_else_block(prev_if)->instr_list);

   if (prev_t_empty != prev_e_empty && block_num_preds(merge) == 2) {
      struct exec_list *cand_arm =
         prev_e_empty ? &prev_if->then_list : &prev_if->else_list;
      nir_block *cand_empty = prev_e_empty ? nir_if_first_else_block(prev_if)
                                           : nir_if_first_then_block(prev_if);
      nir_block *cand_last = prev_e_empty ? nir_if_last_then_block(prev_if)
                                          : nir_if_last_else_block(prev_if);

      /* Check if cand_arm contains a multi-CF chain of inner 1-arm diamonds. */
      if (cand_last !=
          (prev_e_empty ? nir_if_first_then_block(prev_if)
                        : nir_if_first_else_block(prev_if))) {
         bool chain_ok = true;
         nir_block *cur_join = cand_last;
         while (num_diamonds < PART_B_MAX_DIAMONDS) {
            if (!block_is_pure_join(cur_join)) {
               chain_ok = false;
               break;
            }
            nir_cf_node *p = nir_cf_node_prev(&cur_join->cf_node);
            if (!p)
               break;
            if (p->type != nir_cf_node_if) {
               chain_ok = false;
               break;
            }
            struct one_arm_diamond d;
            if (!match_one_arm_diamond(nir_cf_node_as_if(p), &d)) {
               chain_ok = false;
               break;
            }
            diamonds[num_diamonds++] = d;
            nir_cf_node *before_d = nir_cf_node_prev(p);
            if (!before_d || before_d->type != nir_cf_node_block) {
               chain_ok = false;
               break;
            }
            cur_join = nir_cf_node_as_block(before_d);
            if (!nir_cf_node_prev(&cur_join->cf_node)) {
               if (!block_is_pure_join(cur_join))
                  chain_ok = false;
               break;
            }
         }

         if (chain_ok && num_diamonds >= 1 &&
             block_has_pred(merge, cand_last) &&
             block_has_pred(merge, cand_empty)) {
            nir_cf_node *before_outer = nir_cf_node_prev(&prev_if->cf_node);
            if (before_outer && before_outer->type == nir_cf_node_block) {
               outer_if = prev_if;
               outer_invert = prev_t_empty;
               outer_empty = cand_empty;
               outer_last = cand_last;
               outer_arm_list = cand_arm;
               dom_boundary = nir_cf_node_as_block(before_outer);
            } else {
               num_diamonds = 0;
            }
         } else {
            num_diamonds = 0;
         }
      }
   }

   /* Form 1: walk backward through direct sibling 1-arm diamonds before merge. */
   if (!outer_if) {
      nir_block *cur_join = merge;
      while (num_diamonds < PART_B_MAX_DIAMONDS) {
         nir_cf_node *p = nir_cf_node_prev(&cur_join->cf_node);
         if (!p || p->type != nir_cf_node_if)
            break;
         struct one_arm_diamond d;
         if (!match_one_arm_diamond(nir_cf_node_as_if(p), &d))
            break;
         diamonds[num_diamonds++] = d;
         nir_cf_node *before_d = nir_cf_node_prev(p);
         if (!before_d || before_d->type != nir_cf_node_block)
            break;
         cur_join = nir_cf_node_as_block(before_d);
         if (!block_is_pure_join(cur_join))
            break;
      }
   }

   if (num_diamonds == 0)
      return false;

   /* Reverse diamonds[] into program order 0..num_diamonds-1. */
   for (unsigned i = 0; i < num_diamonds / 2; i++) {
      struct one_arm_diamond tmp = diamonds[i];
      diamonds[i] = diamonds[num_diamonds - 1 - i];
      diamonds[num_diamonds - 1 - i] = tmp;
   }

   /* Ensure no diamond arm contains interfering stores/atomics/barriers/masks. */
   for (unsigned i = 0; i < num_diamonds; i++) {
      if (cf_node_may_interfere_global(&diamonds[i].nif->cf_node))
         return false;
   }

   /* In Form 2, verify every inner diamond's condition can be cloned from
    * outer_if's pure join blocks using inputs dominating dom_boundary. */
   if (outer_if) {
      for (unsigned i = 0; i < num_diamonds; i++) {
         struct set *cslice = _mesa_pointer_set_create(NULL);
         bool cok = collect_backward_slice(diamonds[i].cond_def, dom_boundary,
                                           NULL, &outer_if->cf_node, false,
                                           cslice, NULL);
         _mesa_set_destroy(cslice, NULL);
         if (!cok)
            return false;
      }
   }

   /* Index non-PHI instructions in merge and locate first interfering op. */
   struct hash_table *instr_to_idx = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray body_instrs = UTIL_DYNARRAY_INIT;
   unsigned first_interfere_idx = UINT_MAX;

   nir_foreach_instr(instr, merge) {
      if (instr->type == nir_instr_type_phi)
         continue;
      unsigned idx = util_dynarray_num_elements(&body_instrs, nir_instr *);
      if (first_interfere_idx == UINT_MAX && instr_may_interfere_global(instr))
         first_interfere_idx = idx;
      util_dynarray_append(&body_instrs, instr);
      _mesa_hash_table_insert(instr_to_idx, instr, (void *)(uintptr_t)(idx + 1));
   }

   unsigned body_len = util_dynarray_num_elements(&body_instrs, nir_instr *);
   if (first_interfere_idx == UINT_MAX)
      first_interfere_idx = body_len;

   if (body_len <= PART_B_MIN_SPLIT_IDX ||
       first_interfere_idx <= PART_B_MIN_SPLIT_IDX) {
      _mesa_hash_table_destroy(instr_to_idx, NULL);
      util_dynarray_fini(&body_instrs);
      return false;
   }

   /* Collect all zero-arm PHIs belonging to the chain. */
   struct util_dynarray phis = UTIL_DYNARRAY_INIT;
   struct set *tracked_inner_phis = _mesa_pointer_set_create(NULL);
   unsigned total_halves = 0;

   if (outer_if) {
      nir_foreach_phi(phi, merge) {
         if (phi->def.num_components != 1 ||
             (phi->def.bit_size != 16 && phi->def.bit_size != 32))
            continue;
         nir_phi_src *s_val = find_phi_src(phi, outer_last);
         nir_phi_src *s_zero = find_phi_src(phi, outer_empty);
         if (!s_val || !s_zero || !is_zero_const(s_zero->src.ssa))
            continue;
         nir_instr *val_instr = nir_def_instr(s_val->src.ssa);
         if (val_instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *inner = nir_instr_as_phi(val_instr);
         unsigned d_idx = num_diamonds;
         for (unsigned i = 0; i < num_diamonds; i++) {
            if (inner->instr.block == diamonds[i].join_blk) {
               d_idx = i;
               break;
            }
         }
         if (d_idx == num_diamonds)
            continue;
         nir_phi_src *is_arm = find_phi_src(inner, diamonds[d_idx].arm_blk);
         nir_phi_src *is_zero = find_phi_src(inner, diamonds[d_idx].empty_blk);
         if (!is_arm || !is_zero || !is_zero_const(is_zero->src.ssa))
            continue;
         /* Require inner PHI to feed ONLY this outer PHI. */
         if (!list_is_singular(&inner->def.uses))
            continue;

         struct zero_arm_phi_info info = {
            .outer_phi = phi,
            .inner_phi = inner,
            .arm_val = is_arm->src.ssa,
            .diamond_idx = d_idx,
            .first_use_idx = UINT_MAX,
            .last_use_idx = 0,
            .halves = DIV_ROUND_UP(phi->def.bit_size, 16),
            .deferrable = true,
            .slice_loads = UTIL_DYNARRAY_INIT,
         };
         total_halves += info.halves;
         _mesa_set_add(tracked_inner_phis, &inner->instr);
         util_dynarray_append(&phis, info);
      }
   } else {
      for (unsigned i = 0; i < num_diamonds; i++) {
         nir_foreach_phi(phi, diamonds[i].join_blk) {
            if (phi->def.num_components != 1 ||
                (phi->def.bit_size != 16 && phi->def.bit_size != 32))
               continue;
            nir_phi_src *s_arm = find_phi_src(phi, diamonds[i].arm_blk);
            nir_phi_src *s_zero = find_phi_src(phi, diamonds[i].empty_blk);
            if (!s_arm || !s_zero || !is_zero_const(s_zero->src.ssa))
               continue;

            struct zero_arm_phi_info info = {
               .outer_phi = phi,
               .inner_phi = phi,
               .arm_val = s_arm->src.ssa,
               .diamond_idx = i,
               .first_use_idx = UINT_MAX,
               .last_use_idx = 0,
               .halves = DIV_ROUND_UP(phi->def.bit_size, 16),
               .deferrable = true,
               .slice_loads = UTIL_DYNARRAY_INIT,
            };
            total_halves += info.halves;
            _mesa_set_add(tracked_inner_phis, &phi->instr);
            util_dynarray_append(&phis, info);
         }
      }
   }

   unsigned num_phis =
      util_dynarray_num_elements(&phis, struct zero_arm_phi_info);
   if (total_halves < PART_B_MIN_TOTAL_HALVES)
      goto cleanup_none;

   struct zero_arm_phi_info *phi_arr = phis.data;

   /* Analyze each PHI's live range in M and its clonable load slice. */
   struct hash_table *load_min_first_use = _mesa_pointer_hash_table_create(NULL);
   struct set *bad_loads = _mesa_pointer_set_create(NULL);

   for (unsigned i = 0; i < num_phis; i++) {
      struct zero_arm_phi_info *p = &phi_arr[i];
      bool has_use = false;

      nir_foreach_use_including_if(use, &p->outer_phi->def) {
         has_use = true;
         if (use_is_cross_lane_or_deriv(use)) {
            p->deferrable = false;
            continue;
         }
         if (nir_src_is_if(use)) {
            nir_block *ublk = nir_src_get_block(use);
            if (nir_block_dominates(merge, ublk)) {
               p->first_use_idx = MIN2(p->first_use_idx, body_len);
               p->last_use_idx = MAX2(p->last_use_idx, body_len);
            } else {
               p->deferrable = false;
            }
            continue;
         }
         nir_instr *user = nir_src_use_instr(use);
         if (user->block == merge) {
            if (user->type == nir_instr_type_phi) {
               p->deferrable = false;
               continue;
            }
            struct hash_entry *he = _mesa_hash_table_search(instr_to_idx, user);
            if (!he) {
               p->deferrable = false;
               continue;
            }
            unsigned u_idx = (unsigned)((uintptr_t)he->data - 1);
            p->first_use_idx = MIN2(p->first_use_idx, u_idx);
            p->last_use_idx = MAX2(p->last_use_idx, u_idx);
         } else if (nir_block_dominates(merge, user->block)) {
            p->first_use_idx = MIN2(p->first_use_idx, body_len);
            p->last_use_idx = MAX2(p->last_use_idx, body_len);
         } else {
            p->deferrable = false;
         }
      }

      if (!has_use)
         p->deferrable = false;

      /* Collect the backward slice inside arm_blk even for non-deferrable PHIs
       * so any shared load gets its minimum first-use tracked accurately. */
      struct set *slice = _mesa_pointer_set_create(NULL);
      nir_block *arm_blk = diamonds[p->diamond_idx].arm_blk;
      bool slice_ok = collect_backward_slice(
         p->arm_val, dom_boundary, arm_blk, NULL, true, slice, &p->slice_loads);
      _mesa_set_destroy(slice, NULL);

      unsigned nloads = util_dynarray_num_elements(&p->slice_loads, nir_instr *);
      if (!slice_ok || nloads == 0)
         p->deferrable = false;

      nir_instr **loads = p->slice_loads.data;
      for (unsigned l = 0; l < nloads; l++) {
         if (!p->deferrable ||
             !load_exclusively_feeds_phis(loads[l], arm_blk,
                                          tracked_inner_phis)) {
            _mesa_set_add(bad_loads, loads[l]);
         } else {
            struct hash_entry *he =
               _mesa_hash_table_search(load_min_first_use, loads[l]);
            unsigned prev_min =
               he ? (unsigned)((uintptr_t)he->data - 1) : UINT_MAX;
            unsigned new_min = MIN2(prev_min, p->first_use_idx);
            if (he)
               he->data = (void *)(uintptr_t)(new_min + 1);
            else
               _mesa_hash_table_insert(load_min_first_use, loads[l],
                                       (void *)(uintptr_t)(new_min + 1));
         }
      }
   }

   /* Build the exact relative intra-block live-half profile across merge so
    * split selection only accepts true register-pressure valleys and rejects
    * mid-block peaks where newly computed internal temporaries outweigh early
    * dead chain PHIs (values live across all of merge cancel out of the peak
    * delta). */
   int32_t *live_delta = calloc(body_len + 2, sizeof(int32_t));
   struct set *tracked_outer_phis = _mesa_pointer_set_create(NULL);
   struct set *seen_ext = _mesa_pointer_set_create(NULL);

   for (unsigned i = 0; i < num_phis; i++) {
      _mesa_set_add(tracked_outer_phis, &phi_arr[i].outer_phi->def);
      if (phi_arr[i].first_use_idx < UINT_MAX) {
         live_delta[0] += (int32_t)phi_arr[i].halves;
         if (phi_arr[i].last_use_idx < body_len)
            live_delta[phi_arr[i].last_use_idx + 1] -= (int32_t)phi_arr[i].halves;
      }
   }

   struct part_b_ext_live_ctx ext_ctx = {
      .merge = merge,
      .instr_to_idx = instr_to_idx,
      .tracked_outer_phis = tracked_outer_phis,
      .seen_ext = seen_ext,
      .live_delta = live_delta,
      .body_len = body_len,
   };

   nir_instr **body_arr = body_instrs.data;
   for (unsigned d = 0; d < body_len; d++) {
      nir_instr *instr = body_arr[d];
      nir_foreach_src(instr, part_b_record_ext_src_cb, &ext_ctx);

      nir_def *def = nir_instr_def(instr);
      unsigned h = part_b_def_halves(def);
      if (h == 0)
         continue;

      unsigned last_use = 0;
      bool has_use = false;
      nir_foreach_use_including_if(use, def) {
         has_use = true;
         if (nir_src_is_if(use)) {
            last_use = body_len;
            break;
         }
         nir_instr *user = nir_src_use_instr(use);
         if (user->block != merge || user->type == nir_instr_type_phi) {
            last_use = body_len;
            break;
         }
         struct hash_entry *he = _mesa_hash_table_search(instr_to_idx, user);
         if (!he) {
            last_use = body_len;
            break;
         }
         unsigned u_idx = (unsigned)((uintptr_t)he->data - 1);
         if (u_idx > last_use)
            last_use = u_idx;
      }

      if (has_use && last_use > d) {
         live_delta[d + 1] += (int32_t)h;
         if (last_use < body_len)
            live_delta[last_use + 1] -= (int32_t)h;
      }
   }

   unsigned *live_before = calloc(body_len + 1, sizeof(unsigned));
   unsigned *prefix_max = calloc(body_len + 1, sizeof(unsigned));
   unsigned *suffix_max = calloc(body_len + 1, sizeof(unsigned));
   int32_t cur_live = 0;
   for (unsigned t = 0; t <= body_len; t++) {
      cur_live += live_delta[t];
      live_before[t] = cur_live > 0 ? (unsigned)cur_live : 0u;
   }
   prefix_max[0] = 0;
   for (unsigned t = 1; t <= body_len; t++)
      prefix_max[t] = MAX2(prefix_max[t - 1], live_before[t - 1]);
   suffix_max[body_len] = live_before[body_len];
   for (unsigned t = body_len; t-- > 0;)
      suffix_max[t] = MAX2(live_before[t], suffix_max[t + 1]);
   const unsigned old_peak = suffix_max[0];

   /* Search for the best split point T in [PART_B_MIN_SPLIT_IDX, first_interfere_idx). */
   unsigned best_T = UINT_MAX;
   unsigned best_score = 0;
   unsigned best_deferred = 0;

   for (unsigned ci = 0; ci < num_phis; ci++) {
      if (!phi_arr[ci].deferrable)
         continue;
      unsigned T = phi_arr[ci].first_use_idx;
      if (T < PART_B_MIN_SPLIT_IDX || T >= first_interfere_idx || T >= body_len)
         continue;

      unsigned deferred_halves = 0;
      unsigned early_dead_halves = 0;

      for (unsigned i = 0; i < num_phis; i++) {
         struct zero_arm_phi_info *p = &phi_arr[i];
         bool def_at_T = p->deferrable && p->first_use_idx >= T;
         if (def_at_T) {
            unsigned nloads =
               util_dynarray_num_elements(&p->slice_loads, nir_instr *);
            nir_instr **loads = p->slice_loads.data;
            for (unsigned l = 0; l < nloads; l++) {
               if (_mesa_set_search(bad_loads, loads[l])) {
                  def_at_T = false;
                  break;
               }
               struct hash_entry *he =
                  _mesa_hash_table_search(load_min_first_use, loads[l]);
               unsigned lmin = he ? (unsigned)((uintptr_t)he->data - 1) : 0;
               if (lmin < T) {
                  def_at_T = false;
                  break;
               }
            }
         }

         if (def_at_T)
            deferred_halves += p->halves;
         else if (p->first_use_idx < UINT_MAX && p->last_use_idx < T)
            early_dead_halves += p->halves;
      }

      unsigned early_peak = prefix_max[T];
      unsigned early_after =
         early_peak > deferred_halves ? (early_peak - deferred_halves) : 0u;
      unsigned split_peak = live_before[T] + PART_B_DEFER_SCRATCH_HALVES;
      unsigned late_peak = suffix_max[T];
      unsigned new_peak = MAX2(MAX2(early_after, split_peak), late_peak);
      unsigned score = old_peak > new_peak ? (old_peak - new_peak) : 0u;

      if (deferred_halves >= PART_B_MIN_DEFERRED_HALVES &&
          early_dead_halves >= PART_B_MIN_NET_SAVED_HALVES &&
          score >= PART_B_MIN_NET_SAVED_HALVES) {
         if (score > best_score ||
             (score == best_score && deferred_halves > best_deferred) ||
             (score == best_score && deferred_halves == best_deferred &&
              T > best_T)) {
            best_score = score;
            best_deferred = deferred_halves;
            best_T = T;
         }
      }
   }

   free(live_delta);
   free(live_before);
   free(prefix_max);
   free(suffix_max);
   _mesa_set_destroy(tracked_outer_phis, NULL);
   _mesa_set_destroy(seen_ext, NULL);

   if (best_T == UINT_MAX) {
      _mesa_hash_table_destroy(load_min_first_use, NULL);
      _mesa_set_destroy(bad_loads, NULL);
      goto cleanup_none;
   }

   /* Mark the exact set of PHIs deferred at best_T. */
   bool *is_deferred = calloc(num_phis, sizeof(bool));
   bool diamond_has_deferred[PART_B_MAX_DIAMONDS] = { false };

   for (unsigned i = 0; i < num_phis; i++) {
      struct zero_arm_phi_info *p = &phi_arr[i];
      bool ok = p->deferrable && p->first_use_idx >= best_T;
      if (ok) {
         unsigned nloads =
            util_dynarray_num_elements(&p->slice_loads, nir_instr *);
         nir_instr **loads = p->slice_loads.data;
         for (unsigned l = 0; l < nloads; l++) {
            if (_mesa_set_search(bad_loads, loads[l])) {
               ok = false;
               break;
            }
            struct hash_entry *he =
               _mesa_hash_table_search(load_min_first_use, loads[l]);
            unsigned lmin = he ? (unsigned)((uintptr_t)he->data - 1) : 0;
            if (lmin < best_T) {
               ok = false;
               break;
            }
         }
      }
      is_deferred[i] = ok;
      if (ok)
         diamond_has_deferred[p->diamond_idx] = true;
   }

   nir_instr *split_instr =
      *util_dynarray_element(&body_instrs, nir_instr *, best_T);
   nir_builder b = nir_builder_at(nir_before_instr(split_instr));

   /* Pre-create shared zero constants before any new control flow. */
   nir_def *zero16 = NULL;
   nir_def *zero32 = NULL;
   for (unsigned i = 0; i < num_phis; i++) {
      if (!is_deferred[i])
         continue;
      if (phi_arr[i].outer_phi->def.bit_size == 16 && !zero16)
         zero16 = nir_imm_zero(&b, 1, 16);
      if (phi_arr[i].outer_phi->def.bit_size == 32 && !zero32)
         zero32 = nir_imm_zero(&b, 1, 32);
   }

   nir_if *new_outer_if = NULL;
   if (outer_if) {
      nir_def *oc = outer_if->condition.ssa;
      if (outer_invert)
         oc = nir_inot(&b, oc);
      new_outer_if = nir_push_if(&b, oc);
   }

   for (unsigned d = 0; d < num_diamonds; d++) {
      if (!diamond_has_deferred[d])
         continue;

      /* Collect union of backward slices in diamonds[d].arm_blk for all
       * deferred PHIs of diamond d. */
      struct set *union_slice = _mesa_pointer_set_create(NULL);
      for (unsigned i = 0; i < num_phis; i++) {
         if (!is_deferred[i] || phi_arr[i].diamond_idx != d)
            continue;
         bool ok = collect_backward_slice(phi_arr[i].arm_val, dom_boundary,
                                          diamonds[d].arm_blk, NULL, true,
                                          union_slice, NULL);
         assert(ok);
         (void)ok;
      }

      nir_def *c = outer_if
                      ? clone_outer_cond_slice(shader, &b, outer_arm_list,
                                               dom_boundary, &outer_if->cf_node,
                                               diamonds[d].cond_def)
                      : diamonds[d].cond_def;
      if (diamonds[d].invert_cond)
         c = nir_inot(&b, c);

      nir_if *nif = nir_push_if(&b, c);
      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);

      for (unsigned i = 0; i < num_phis; i++) {
         if (!is_deferred[i] || phi_arr[i].diamond_idx != d)
            continue;
         phi_arr[i].deferred_inner_def = clone_slice_in_block(
            shader, &b, diamonds[d].arm_blk, union_slice, phi_arr[i].arm_val,
            remap);
      }

      nir_pop_if(&b, nif);

      nir_block *then_end = nir_if_last_then_block(nif);
      nir_block *else_end = nir_if_last_else_block(nif);
      nir_block *after_blk =
         nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

      for (unsigned i = 0; i < num_phis; i++) {
         if (!is_deferred[i] || phi_arr[i].diamond_idx != d)
            continue;
         unsigned bs = phi_arr[i].outer_phi->def.bit_size;
         nir_phi_instr *new_phi = nir_phi_instr_create(shader);
         nir_def_init(&new_phi->instr, &new_phi->def, 1, bs);
         nir_phi_instr_add_src(new_phi, then_end, phi_arr[i].deferred_inner_def);
         nir_phi_instr_add_src(new_phi, else_end, bs == 16 ? zero16 : zero32);
         nir_instr_insert(nir_before_block(after_blk), &new_phi->instr);
         phi_arr[i].deferred_inner_def = &new_phi->def;
      }

      if (outer_if)
         b.cursor = nir_after_block(after_blk);
      else
         b.cursor = nir_before_instr(split_instr);

      _mesa_hash_table_destroy(remap, NULL);
      _mesa_set_destroy(union_slice, NULL);
   }

   if (new_outer_if) {
      nir_pop_if(&b, new_outer_if);
      nir_block *othen_end = nir_if_last_then_block(new_outer_if);
      nir_block *oelse_end = nir_if_last_else_block(new_outer_if);
      nir_block *oafter_blk =
         nir_cf_node_as_block(nir_cf_node_next(&new_outer_if->cf_node));

      for (unsigned i = 0; i < num_phis; i++) {
         if (!is_deferred[i])
            continue;
         unsigned bs = phi_arr[i].outer_phi->def.bit_size;
         nir_phi_instr *new_phi = nir_phi_instr_create(shader);
         nir_def_init(&new_phi->instr, &new_phi->def, 1, bs);
         nir_phi_instr_add_src(new_phi, othen_end,
                               phi_arr[i].deferred_inner_def);
         nir_phi_instr_add_src(new_phi, oelse_end, bs == 16 ? zero16 : zero32);
         nir_instr_insert(nir_before_block(oafter_blk), &new_phi->instr);
         nir_def_rewrite_uses(&phi_arr[i].outer_phi->def, &new_phi->def);
      }
   } else {
      for (unsigned i = 0; i < num_phis; i++) {
         if (!is_deferred[i])
            continue;
         nir_def_rewrite_uses(&phi_arr[i].outer_phi->def,
                              phi_arr[i].deferred_inner_def);
      }
   }

   free(is_deferred);
   _mesa_hash_table_destroy(load_min_first_use, NULL);
   _mesa_set_destroy(bad_loads, NULL);
   for (unsigned i = 0; i < num_phis; i++)
      util_dynarray_fini(&phi_arr[i].slice_loads);
   util_dynarray_fini(&phis);
   _mesa_set_destroy(tracked_inner_phis, NULL);
   _mesa_hash_table_destroy(instr_to_idx, NULL);
   util_dynarray_fini(&body_instrs);
   return true;

cleanup_none: {
   struct zero_arm_phi_info *arr = phis.data;
   for (unsigned i = 0; i < num_phis; i++)
      util_dynarray_fini(&arr[i].slice_loads);
   util_dynarray_fini(&phis);
   _mesa_set_destroy(tracked_inner_phis, NULL);
   _mesa_hash_table_destroy(instr_to_idx, NULL);
   util_dynarray_fini(&body_instrs);
   return false;
}
}

static bool
opt_defer_late_zero_arm_diamonds_impl(nir_shader *shader,
                                      nir_function_impl *impl)
{
   bool progress = false;
   bool round_progress;
   unsigned rounds = 0;

   do {
      round_progress = false;
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_block_index);

      struct util_dynarray blocks = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl)
         util_dynarray_append(&blocks, block);

      unsigned nblocks = util_dynarray_num_elements(&blocks, nir_block *);
      nir_block **blk_arr = blocks.data;
      for (unsigned i = 0; i < nblocks; i++) {
         if (try_defer_merge_block_chain(shader, blk_arr[i])) {
            round_progress = true;
            progress = true;
            nir_progress(true, impl, nir_metadata_none);
            break;
         }
      }
      util_dynarray_fini(&blocks);
   } while (round_progress && ++rounds < 8);

   return progress;
}

bool
agx_nir_opt_sink_load_diamonds(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      bool has_div = (impl->valid_metadata & nir_metadata_divergence) != 0;
      bool impl_progress = false;

      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_block_index);
      if (walk_cf_list_part_a(shader, &impl->body, has_div)) {
         impl_progress = true;
         nir_progress(true, impl,
                      nir_metadata_control_flow | nir_metadata_dominance |
                         nir_metadata_dominance_lca |
                         nir_metadata_block_index);
      }

      if (opt_defer_late_zero_arm_diamonds_impl(shader, impl))
         impl_progress = true;

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
