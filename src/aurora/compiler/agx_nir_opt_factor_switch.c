/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Multi-arm divergent switch leading control-flow diamond factoring.
 *
 * Ray-tracing megakernels and uber-shaders frequently dispatch across N >= 3
 * shaders or material cases via a binary decision tree or if/else-if chain on
 * a single divergent integer key. Pairwise 2-way if-hoisting cannot hoist
 * structured control-flow diamonds (such as guarded instance-header loads or
 * guarded coherent visibility-buffer atomics) across an N-arm switch tree,
 * leaving N duplicate divergent diamonds inside the switch.
 *
 * This pass recognizes multi-arm divergent switch trees on a single SSA key
 * and hoists leading simple structured CF diamonds that execute identically
 * across all N arms before the switch root (bounded by a small live-out phi
 * budget so live ranges across the switch are never widened):
 *   - Scans past up to a small bounded number of pure/readonly leading
 *     diamonds per arm so arm-specific readonly loads never block hoisting a
 *     shared diamond (such as a visibility-buffer atomic).
 *   - Picks the minimum-phi arm as reference and allows a strict minority of
 *     arms to cover the reference load with a wider readonly load (keeping
 *     those minority diamonds in place for their unmatched phis without
 *     widening the majority of arms).
 *   - Recurses into leaf arms after factoring a switch root so nested or
 *     subtree-split switches are factored as well.
 */

#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_lanes.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include <string.h>

#define MAX_SW_ARMS          128u
#define MAX_SW_DEPTH         32u
#define MAX_LEAD_CF_LIVE_OUT 16u
#define MAX_LEAD_CF_ITERS    8u
#define MAX_LEAD_CF_CANDS    3u
#define MAX_LEAD_CF_INSTRS   24u
#define MAX_WIDE_LOADS       8u

struct switch_arm {
   struct exec_list *list;
   nir_block *anc_pre[MAX_SW_DEPTH];
   unsigned num_anc_pre;
};

struct switch_tree {
   nir_if *root_if;
   nir_def *key;
   struct switch_arm arms[MAX_SW_ARMS];
   unsigned num_arms;
};

struct wide_load_slice {
   nir_def *wide_def;
   uint32_t ref_vn;
   uint8_t comp_off;
   uint8_t ref_comps;
};

struct lead_cf_cand {
   nir_if *nif;
   nir_block *merge;
   bool has_sidefx;
   unsigned num_phis;
   unsigned num_pre_blocks;
   nir_block *pre_blocks[MAX_LEAD_CF_CANDS + 1];
   nir_if *skipped_ifs[MAX_LEAD_CF_CANDS];
   unsigned num_skipped_ifs;
};

/* Heap-allocated scratch workspace shared across the top-down walk so recursive
 * walk_cf_list() frames stay tiny even on deeply nested else-if chains. */
struct factor_switch_ws {
   struct switch_tree sw;
   nir_block *anc_pre[MAX_SW_DEPTH];
   struct lead_cf_cand arm_cands[MAX_SW_ARMS][MAX_LEAD_CF_CANDS];
   unsigned arm_num_cands[MAX_SW_ARMS];
   struct hash_table_u64 *arm_vn_map[MAX_SW_ARMS];
   const struct lead_cf_cand *picked[MAX_SW_ARMS];
   bool arm_partial[MAX_SW_ARMS];
   struct wide_load_slice wide_loads[MAX_WIDE_LOADS];
};

static unsigned
def_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return 0;

   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16));
}

static bool
is_agx_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_agx || op == nir_intrinsic_load_constant_agx;
}

static bool
is_readonly_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return true;
   return intr->intrinsic == nir_intrinsic_load_agx &&
          (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) != 0;
}

static bool
is_movable_load(const nir_instr *instr)
{
   if (!is_agx_load(instr))
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return nir_intrinsic_can_reorder(intr) &&
          !(nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE));
}

static bool
is_scs_sysval(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_scs_thread_index_agx:
   case nir_intrinsic_load_scs_batch_index_agx:
   case nir_intrinsic_load_scs_ray_index_agx:
      return true;
   default:
      return false;
   }
}

static bool
is_pure_scs_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_scs_agx:
      return true;
   case nir_intrinsic_load_scs_indexed_agx:
   case nir_intrinsic_load_scs_base_agx:
   case nir_intrinsic_load_scs_register_agx:
      return nir_intrinsic_flags(intr) == 0;
   default:
      return false;
   }
}

static bool
is_movable_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_preamble ||
       is_scs_sysval(instr) || is_pure_scs_load(instr))
      return true;
   return is_movable_load(instr);
}

static bool
is_global_atomic_unused(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_global_atomic_agx &&
          nir_def_is_unused((nir_def *)&intr->def) &&
          !(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
}

static enum gl_access_qualifier
combine_access(enum gl_access_qualifier a, enum gl_access_qualifier b)
{
   /* Preserve stricter ordering/uniformity/helper flags (OR) while keeping
    * optimization assumptions only when they hold in every arm (AND). */
   const enum gl_access_qualifier union_mask =
      ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_NON_UNIFORM |
      ACCESS_INCLUDE_HELPERS | ACCESS_SKIP_HELPERS | ACCESS_KEEP_SCALAR;
   return ((a | b) & union_mask) | ((a & b) & ~union_mask);
}

static bool
is_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
      return true;
   default:
      return false;
   }
}

static bool
may_write_memory(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_barrier(instr))
         return true;
      if (is_pure_scs_load(instr))
         return false;
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
   default:
      return false;
   }
}

static bool
may_stop_lanes(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

/* ============================================================================
 * Multi-arm divergent switch tree recognition.
 * ============================================================================ */

static nir_def *
extract_key_from_cmp(nir_def *cond)
{
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1 || alu->def.bit_size != 1)
      return NULL;

   switch (alu->op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
      break;
   default:
      return NULL;
   }

   nir_def *s0 = alu->src[0].src.ssa;
   nir_def *s1 = alu->src[1].src.ssa;
   if (s0->bit_size != s1->bit_size || s0->bit_size < 8 || s0->bit_size > 64)
      return NULL;

   const bool c0 = nir_src_is_const(alu->src[0].src);
   const bool c1 = nir_src_is_const(alu->src[1].src);
   if (c0 == c1)
      return NULL;

   nir_def *lhs = c1 ? s0 : s1;
   if (lhs->num_components != 1)
      return NULL;

   return lhs;
}

static bool
pre_block_is_switch_dispatch_safe(nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (!is_movable_instr(instr))
         return false;
   }
   return true;
}

static bool
match_child_switch(struct exec_list *list, nir_def *key, nir_block *root_pre,
                   nir_block **pre_out, nir_if **child_out)
{
   if (exec_list_length(list) != 3)
      return false;

   nir_cf_node *n0 = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   nir_cf_node *n1 = nir_cf_node_next(n0);
   nir_cf_node *n2 = nir_cf_node_next(n1);
   if (n0->type != nir_cf_node_block || n1->type != nir_cf_node_if ||
       n2->type != nir_cf_node_block)
      return false;

   nir_block *pre = nir_cf_node_as_block(n0);
   nir_if *cif = nir_cf_node_as_if(n1);

   if (!pre_block_is_switch_dispatch_safe(pre))
      return false;

   if (extract_key_from_cmp(cif->condition.ssa) != key)
      return false;

   nir_block *cblk = nir_def_block(cif->condition.ssa);
   if (cblk != pre && !nir_block_dominates(cblk, root_pre))
      return false;

   *pre_out = pre;
   *child_out = cif;
   return true;
}

static bool
collect_switch_rec(struct switch_tree *sw, nir_if *nif, nir_block **anc_pre,
                   unsigned depth, nir_block *root_pre)
{
   if (depth >= MAX_SW_DEPTH)
      return false;

   /* Both branch ends must reach the merge block (no unconditional jump out). */
   if (nir_block_ends_in_jump(nir_if_last_then_block(nif)) ||
       nir_block_ends_in_jump(nir_if_last_else_block(nif)))
      return false;

   for (unsigned side = 0; side < 2; ++side) {
      struct exec_list *list = (side == 0) ? &nif->then_list : &nif->else_list;
      nir_block *child_pre = NULL;
      nir_if *child_if = NULL;
      if (match_child_switch(list, sw->key, root_pre, &child_pre, &child_if)) {
         anc_pre[depth] = child_pre;
         if (!collect_switch_rec(sw, child_if, anc_pre, depth + 1, root_pre))
            return false;
      } else {
         if (sw->num_arms >= MAX_SW_ARMS)
            return false;
         struct switch_arm *arm = &sw->arms[sw->num_arms++];
         arm->list = list;
         arm->num_anc_pre = depth;
         if (depth)
            memcpy(arm->anc_pre, anc_pre, depth * sizeof(nir_block *));
      }
   }

   return true;
}

static bool
collect_switch_tree(nir_if *root_if, struct switch_tree *sw,
                    nir_block **anc_pre)
{
   if (!nir_src_is_divergent(&root_if->condition))
      return false;

   nir_block *root_pre =
      nir_cf_node_as_block(nir_cf_node_prev(&root_if->cf_node));
   if (nir_block_is_unreachable(root_pre))
      return false;

   nir_def *key = extract_key_from_cmp(root_if->condition.ssa);
   if (!key || !nir_block_dominates(nir_def_block(key), root_pre))
      return false;

   sw->root_if = root_if;
   sw->key = key;
   sw->num_arms = 0;

   if (!collect_switch_rec(sw, root_if, anc_pre, 0, root_pre))
      return false;

   return sw->num_arms >= 3;
}

/* ============================================================================
 * Zero-collision GVN for leading diamond expressions, loads, and atomics.
 * ============================================================================ */

enum gvn_kind {
   GVN_CONST = 1,
   GVN_PREAMBLE,
   GVN_SCS,
   GVN_ALU,
   GVN_LOAD,
   GVN_ATOMIC,
};

struct gvn_src {
   uint32_t vn;
   uint8_t swiz[4];
   uint8_t comps;
};

struct gvn_key {
   enum gvn_kind kind;
   uint8_t num_components;
   uint8_t bit_size;
   union {
      struct {
         uint64_t vals[4];
      } c;
      struct {
         uint32_t base;
      } pre;
      struct {
         nir_intrinsic_op op;
         uint8_t num_indices;
         uint8_t num_srcs;
         uint32_t const_index[4];
         uint32_t src_vns[2];
      } scs;
      struct {
         nir_op op;
         uint8_t fp_math_ctrl;
         bool nsw;
         bool nuw;
         uint8_t num_srcs;
         struct gvn_src srcs[4];
      } alu;
      struct {
         nir_intrinsic_op op;
         enum pipe_format format;
         uint32_t base_ptr_vn;
         uint32_t helper_flags;
         bool has_const_byte_off;
         int64_t total_byte_off;
         uint32_t idx_vn;
         uint32_t raw_base;
         bool sign_extend;
         uint8_t packed_count;
         bool unpack_w8;
      } load;
      struct {
         nir_intrinsic_op op;
         nir_atomic_op atomic_op;
         uint32_t helper_flags;
         bool sign_extend;
         uint8_t num_srcs;
         struct gvn_src srcs[4];
      } atomic;
   };
};

struct gvn_entry {
   struct gvn_key key;
   uint32_t next_chain; /* 1-based next entry index in hash bucket, or 0 */
};

struct vn_slot {
   uint32_t vn_id; /* 1-based into gvn->entries */
};

#define GVN_DOM_TAG (1u << 31)
#define GVN_HELPER_ACCESS_MASK (ACCESS_INCLUDE_HELPERS | ACCESS_SKIP_HELPERS)

struct gvn_ctx {
   nir_block *root_pre;
   uint32_t ssa_alloc;
   struct vn_slot *slots;
   struct util_dynarray entries; /* struct gvn_entry */
   struct hash_table_u64 *buckets;
};

static uint64_t
mix64(uint64_t h, uint64_t x)
{
   h = (h ^ x) * 0x9e3779b97f4a7c15ull;
   return h ^ (h >> 29);
}

static uint64_t
hash_gvn_key(const struct gvn_key *k)
{
   uint64_t h = mix64(k->kind, ((uint64_t)k->num_components << 8) | k->bit_size);
   switch (k->kind) {
   case GVN_CONST:
      for (unsigned i = 0; i < k->num_components; ++i)
         h = mix64(h, k->c.vals[i]);
      break;
   case GVN_PREAMBLE:
      h = mix64(h, k->pre.base);
      break;
   case GVN_SCS:
      h = mix64(h, k->scs.op);
      h = mix64(h, ((uint64_t)k->scs.num_indices << 8) | k->scs.num_srcs);
      for (unsigned i = 0; i < k->scs.num_indices; ++i)
         h = mix64(h, k->scs.const_index[i]);
      for (unsigned i = 0; i < k->scs.num_srcs; ++i)
         h = mix64(h, k->scs.src_vns[i]);
      break;
   case GVN_ALU:
      h = mix64(h, k->alu.op);
      h = mix64(h, ((uint64_t)k->alu.fp_math_ctrl << 2) |
                      ((uint64_t)k->alu.nsw << 1) | k->alu.nuw);
      for (unsigned i = 0; i < k->alu.num_srcs; ++i) {
         h = mix64(h, k->alu.srcs[i].vn);
         uint64_t sw = k->alu.srcs[i].comps;
         for (unsigned c = 0; c < k->alu.srcs[i].comps; ++c)
            sw = (sw << 8) | k->alu.srcs[i].swiz[c];
         h = mix64(h, sw);
      }
      break;
   case GVN_LOAD:
      h = mix64(h, k->load.op);
      h = mix64(h, k->load.format);
      h = mix64(h, k->load.base_ptr_vn);
      h = mix64(h, k->load.helper_flags);
      h = mix64(h, ((uint64_t)k->load.has_const_byte_off << 16) |
                      ((uint64_t)k->load.packed_count << 8) |
                      k->load.unpack_w8);
      if (k->load.has_const_byte_off) {
         h = mix64(h, (uint64_t)k->load.total_byte_off);
      } else {
         h = mix64(h, k->load.idx_vn);
         h = mix64(h, ((uint64_t)k->load.raw_base << 1) | k->load.sign_extend);
      }
      break;
   case GVN_ATOMIC:
      h = mix64(h, k->atomic.op);
      h = mix64(h, k->atomic.helper_flags);
      h = mix64(h, ((uint64_t)k->atomic.atomic_op << 1) | k->atomic.sign_extend);
      for (unsigned i = 0; i < k->atomic.num_srcs; ++i)
         h = mix64(h, k->atomic.srcs[i].vn);
      break;
   }
   return h ? h : 1ull;
}

static bool
gvn_key_equal(const struct gvn_key *a, const struct gvn_key *b)
{
   if (a->kind != b->kind || a->num_components != b->num_components ||
       a->bit_size != b->bit_size)
      return false;

   switch (a->kind) {
   case GVN_CONST:
      for (unsigned i = 0; i < a->num_components; ++i) {
         if (a->c.vals[i] != b->c.vals[i])
            return false;
      }
      return true;
   case GVN_PREAMBLE:
      return a->pre.base == b->pre.base;
   case GVN_SCS:
      if (a->scs.op != b->scs.op ||
          a->scs.num_indices != b->scs.num_indices ||
          a->scs.num_srcs != b->scs.num_srcs)
         return false;
      for (unsigned i = 0; i < a->scs.num_indices; ++i) {
         if (a->scs.const_index[i] != b->scs.const_index[i])
            return false;
      }
      for (unsigned i = 0; i < a->scs.num_srcs; ++i) {
         if (a->scs.src_vns[i] != b->scs.src_vns[i])
            return false;
      }
      return true;
   case GVN_ALU:
      if (a->alu.op != b->alu.op ||
          a->alu.fp_math_ctrl != b->alu.fp_math_ctrl ||
          a->alu.nsw != b->alu.nsw || a->alu.nuw != b->alu.nuw ||
          a->alu.num_srcs != b->alu.num_srcs)
         return false;
      for (unsigned i = 0; i < a->alu.num_srcs; ++i) {
         if (a->alu.srcs[i].vn != b->alu.srcs[i].vn ||
             a->alu.srcs[i].comps != b->alu.srcs[i].comps)
            return false;
         for (unsigned c = 0; c < a->alu.srcs[i].comps; ++c) {
            if (a->alu.srcs[i].swiz[c] != b->alu.srcs[i].swiz[c])
               return false;
         }
      }
      return true;
   case GVN_LOAD:
      if (a->load.op != b->load.op || a->load.format != b->load.format ||
          a->load.base_ptr_vn != b->load.base_ptr_vn ||
          a->load.helper_flags != b->load.helper_flags ||
          a->load.has_const_byte_off != b->load.has_const_byte_off ||
          a->load.packed_count != b->load.packed_count ||
          a->load.unpack_w8 != b->load.unpack_w8)
         return false;
      if (a->load.has_const_byte_off)
         return a->load.total_byte_off == b->load.total_byte_off;
      return a->load.idx_vn == b->load.idx_vn &&
             a->load.raw_base == b->load.raw_base &&
             a->load.sign_extend == b->load.sign_extend;
   case GVN_ATOMIC:
      if (a->atomic.op != b->atomic.op ||
          a->atomic.atomic_op != b->atomic.atomic_op ||
          a->atomic.helper_flags != b->atomic.helper_flags ||
          a->atomic.sign_extend != b->atomic.sign_extend ||
          a->atomic.num_srcs != b->atomic.num_srcs)
         return false;
      for (unsigned i = 0; i < a->atomic.num_srcs; ++i) {
         if (a->atomic.srcs[i].vn != b->atomic.srcs[i].vn ||
             a->atomic.srcs[i].comps != b->atomic.srcs[i].comps)
            return false;
         for (unsigned c = 0; c < a->atomic.srcs[i].comps; ++c) {
            if (a->atomic.srcs[i].swiz[c] != b->atomic.srcs[i].swiz[c])
               return false;
         }
      }
      return true;
   }
   return false;
}

static uint32_t
gvn_intern(struct gvn_ctx *gvn, const struct gvn_key *k)
{
   const uint64_t h = hash_gvn_key(k);
   uint32_t head = (uint32_t)(uintptr_t)_mesa_hash_table_u64_search(gvn->buckets, h);
   struct gvn_entry *entries = util_dynarray_begin(&gvn->entries);

   for (uint32_t cur = head; cur != 0; cur = entries[cur - 1].next_chain) {
      if (gvn_key_equal(&entries[cur - 1].key, k))
         return cur;
   }

   struct gvn_entry ne = {.key = *k, .next_chain = head};
   util_dynarray_append(&gvn->entries, ne);
   const uint32_t id =
      util_dynarray_num_elements(&gvn->entries, struct gvn_entry);
   _mesa_hash_table_u64_insert(gvn->buckets, h, (void *)(uintptr_t)id);
   return id;
}

static void
gvn_init(struct gvn_ctx *gvn, void *mem_ctx, nir_function_impl *impl,
         nir_block *root_pre)
{
   memset(gvn, 0, sizeof(*gvn));
   gvn->root_pre = root_pre;
   gvn->ssa_alloc = impl->ssa_alloc;
   gvn->slots = rzalloc_array(mem_ctx, struct vn_slot, impl->ssa_alloc);
   util_dynarray_init(&gvn->entries, mem_ctx);
   gvn->buckets = _mesa_hash_table_u64_create(mem_ctx);
}

static bool
gvn_lookup_def(struct gvn_ctx *gvn, nir_def *def, uint32_t *vn_out)
{
   if (def->index < gvn->ssa_alloc && gvn->slots[def->index].vn_id != 0) {
      *vn_out = gvn->slots[def->index].vn_id;
      return true;
   }

   /* Constants defined anywhere dominating root_pre hash by value so
    * dominating and arm-local load_const match identically. */
   nir_instr *di = nir_def_instr(def);
   if (di->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(di);
      if (def->num_components <= 4) {
         struct gvn_key k;
         memset(&k, 0, sizeof(k));
         k.kind = GVN_CONST;
         k.num_components = def->num_components;
         k.bit_size = def->bit_size;
         for (unsigned c = 0; c < def->num_components; ++c)
            k.c.vals[c] = nir_const_value_as_uint(lc->value[c], def->bit_size);
         *vn_out = gvn_intern(gvn, &k);
         return true;
      }
   }

   if (di->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(di)->intrinsic == nir_intrinsic_load_preamble &&
       nir_block_dominates(di->block, gvn->root_pre)) {
      struct gvn_key k;
      memset(&k, 0, sizeof(k));
      k.kind = GVN_PREAMBLE;
      k.num_components = def->num_components;
      k.bit_size = def->bit_size;
      k.pre.base = nir_intrinsic_base(nir_instr_as_intrinsic(di));
      *vn_out = gvn_intern(gvn, &k);
      return true;
   }

   if (is_scs_sysval(di) && nir_block_dominates(di->block, gvn->root_pre)) {
      struct gvn_key k;
      memset(&k, 0, sizeof(k));
      k.kind = GVN_SCS;
      k.num_components = def->num_components;
      k.bit_size = def->bit_size;
      k.scs.op = nir_instr_as_intrinsic(di)->intrinsic;
      *vn_out = gvn_intern(gvn, &k);
      return true;
   }

   if (nir_block_dominates(nir_def_block(def), gvn->root_pre)) {
      *vn_out = GVN_DOM_TAG | def->index;
      return true;
   }

   return false;
}

static bool
gvn_src_less(const struct gvn_src *a, const struct gvn_src *b)
{
   if (a->vn != b->vn)
      return a->vn < b->vn;
   if (a->comps != b->comps)
      return a->comps < b->comps;
   for (unsigned i = 0; i < a->comps; ++i) {
      if (a->swiz[i] != b->swiz[i])
         return a->swiz[i] < b->swiz[i];
   }
   return false;
}

static unsigned
agx_load_format_elem_bytes(enum pipe_format fmt)
{
   switch (fmt) {
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
      return 1;
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_FLOAT:
      return 2;
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
      return 4;
   default:
      return 0;
   }
}

static bool
decode_agx_load_const_byte_offset(const nir_intrinsic_instr *intr,
                                  int64_t *byte_off_out)
{
   if (!nir_src_is_const(intr->src[1]))
      return false;

   const unsigned raw_base = nir_intrinsic_base(intr);
   const bool index_bytes = (raw_base & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned packed_count =
      (raw_base & AGX_NIR_MEMORY_PACKED_COUNT_MASK) >>
      AGX_NIR_MEMORY_PACKED_COUNT_SHIFT;
   const bool unpack_w8 = (raw_base & AGX_NIR_MEMORY_UNPACK_W8_WORD) != 0;
   if (packed_count || unpack_w8)
      return false;

   const int64_t imm_byte_off =
      (int16_t)(raw_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const unsigned shift =
      raw_base & ~(AGX_NIR_MEMORY_INDEX_BYTES | AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                   AGX_NIR_MEMORY_UNPACK_W8_WORD |
                   AGX_NIR_MEMORY_BYTE_OFFSET_MASK);
   if (shift > 3)
      return false;

   const unsigned elem_bytes =
      agx_load_format_elem_bytes(nir_intrinsic_format(intr));
   if (elem_bytes == 0)
      return false;

   if (intr->src[1].ssa->bit_size > 32)
      return false;

   int64_t idx = 0;
   if (nir_intrinsic_sign_extend(intr))
      idx = nir_src_as_int(intr->src[1]);
   else
      idx = (int64_t)nir_src_as_uint(intr->src[1]);

   const int64_t scale =
      (int64_t)(1u << shift) * (int64_t)(index_bytes ? 1u : elem_bytes);
   *byte_off_out = imm_byte_off + idx * scale;
   return true;
}

/* Assign a canonical VN to `instr`, optionally matching ALU consumers of wider
 * readonly loads against the narrower reference load's VN. */
static uint32_t
gvn_number_instr(struct gvn_ctx *gvn, nir_instr *instr, bool allow_atomic,
                 const struct wide_load_slice *wide_loads,
                 unsigned num_wide_loads)
{
   struct gvn_key k;
   memset(&k, 0, sizeof(k));

   switch (instr->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (lc->def.num_components > 4)
         return 0;
      k.kind = GVN_CONST;
      k.num_components = lc->def.num_components;
      k.bit_size = lc->def.bit_size;
      for (unsigned c = 0; c < lc->def.num_components; ++c)
         k.c.vals[c] = nir_const_value_as_uint(lc->value[c], lc->def.bit_size);
      break;
   }

   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      if (alu->def.num_components > 4 || nsrcs > 4)
         return 0;

      /* Unwrap an identity slice `mov %wide.slice` directly to `ref_vn`. */
      if (num_wide_loads && alu->op == nir_op_mov) {
         nir_def *sd = alu->src[0].src.ssa;
         for (unsigned w = 0; w < num_wide_loads; ++w) {
            const struct wide_load_slice *wl = &wide_loads[w];
            if (wl->wide_def == sd && alu->def.num_components == wl->ref_comps) {
               bool identity = true;
               for (unsigned c = 0; c < wl->ref_comps; ++c) {
                  if (alu->src[0].swizzle[c] != wl->comp_off + c) {
                     identity = false;
                     break;
                  }
               }
               if (identity) {
                  if (alu->def.index < gvn->ssa_alloc)
                     gvn->slots[alu->def.index].vn_id = wl->ref_vn;
                  return wl->ref_vn;
               }
            }
         }
      }

      k.kind = GVN_ALU;
      k.num_components = alu->def.num_components;
      k.bit_size = alu->def.bit_size;
      k.alu.op = alu->op;
      k.alu.fp_math_ctrl = alu->fp_math_ctrl;
      k.alu.nsw = alu->no_signed_wrap;
      k.alu.nuw = alu->no_unsigned_wrap;
      k.alu.num_srcs = nsrcs;
      for (unsigned i = 0; i < nsrcs; ++i) {
         nir_def *sd = alu->src[i].src.ssa;
         const unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
         if (comps > 4)
            return 0;

         const struct wide_load_slice *wl = NULL;
         for (unsigned w = 0; w < num_wide_loads; ++w) {
            if (wide_loads[w].wide_def == sd) {
               wl = &wide_loads[w];
               break;
            }
         }
         if (wl) {
            bool in_slice = true;
            for (unsigned c = 0; c < comps; ++c) {
               const unsigned sw = alu->src[i].swizzle[c];
               if (sw < wl->comp_off || sw >= wl->comp_off + wl->ref_comps) {
                  in_slice = false;
                  break;
               }
            }
            if (in_slice) {
               k.alu.srcs[i].vn = wl->ref_vn;
               k.alu.srcs[i].comps = comps;
               for (unsigned c = 0; c < comps; ++c)
                  k.alu.srcs[i].swiz[c] = alu->src[i].swizzle[c] - wl->comp_off;
               continue;
            }
         }

         uint32_t svn = 0;
         if (!gvn_lookup_def(gvn, sd, &svn))
            return 0;
         k.alu.srcs[i].vn = svn;
         k.alu.srcs[i].comps = comps;
         for (unsigned c = 0; c < comps; ++c)
            k.alu.srcs[i].swiz[c] = alu->src[i].swizzle[c];
      }

      /* Canonicalize commutative operand order. */
      const bool comm2 =
         (nsrcs == 2 &&
          (nir_op_infos[alu->op].algebraic_properties &
           NIR_OP_IS_2SRC_COMMUTATIVE)) ||
         alu->op == nir_op_ffma;
      if (comm2 && gvn_src_less(&k.alu.srcs[1], &k.alu.srcs[0])) {
         struct gvn_src tmp = k.alu.srcs[0];
         k.alu.srcs[0] = k.alu.srcs[1];
         k.alu.srcs[1] = tmp;
      }
      break;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble) {
         if (intr->def.num_components > 4)
            return 0;
         k.kind = GVN_PREAMBLE;
         k.num_components = intr->def.num_components;
         k.bit_size = intr->def.bit_size;
         k.pre.base = nir_intrinsic_base(intr);
         break;
      }

      if (is_scs_sysval(instr) || is_pure_scs_load(instr)) {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         if (intr->def.num_components > 4 ||
             info->num_index_slots > ARRAY_SIZE(k.scs.const_index) ||
             info->num_srcs > ARRAY_SIZE(k.scs.src_vns))
            return 0;
         k.kind = GVN_SCS;
         k.num_components = intr->def.num_components;
         k.bit_size = intr->def.bit_size;
         k.scs.op = intr->intrinsic;
         k.scs.num_indices = info->num_index_slots;
         k.scs.num_srcs = info->num_srcs;
         for (unsigned i = 0; i < info->num_index_slots; ++i)
            k.scs.const_index[i] = (uint32_t)intr->const_index[i];
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (intr->src[i].ssa->num_components != 1)
               return 0;
            uint32_t svn = 0;
            if (!gvn_lookup_def(gvn, intr->src[i].ssa, &svn))
               return 0;
            k.scs.src_vns[i] = svn;
         }
         break;
      }

      if (is_movable_load(instr)) {
         if (intr->def.num_components > 4)
            return 0;
         uint32_t bvn = 0;
         if (!gvn_lookup_def(gvn, intr->src[0].ssa, &bvn))
            return 0;

         const unsigned raw_base = nir_intrinsic_base(intr);
         k.kind = GVN_LOAD;
         k.num_components = intr->def.num_components;
         k.bit_size = intr->def.bit_size;
         k.load.op = intr->intrinsic;
         k.load.format = nir_intrinsic_format(intr);
         k.load.base_ptr_vn = bvn;
         k.load.helper_flags =
            nir_intrinsic_access(intr) & GVN_HELPER_ACCESS_MASK;
         k.load.packed_count =
            (raw_base & AGX_NIR_MEMORY_PACKED_COUNT_MASK) >>
            AGX_NIR_MEMORY_PACKED_COUNT_SHIFT;
         k.load.unpack_w8 = (raw_base & AGX_NIR_MEMORY_UNPACK_W8_WORD) != 0;

         int64_t total_off = 0;
         if (decode_agx_load_const_byte_offset(intr, &total_off)) {
            k.load.has_const_byte_off = true;
            k.load.total_byte_off = total_off;
         } else {
            uint32_t ivn = 0;
            if (!gvn_lookup_def(gvn, intr->src[1].ssa, &ivn))
               return 0;
            k.load.has_const_byte_off = false;
            k.load.idx_vn = ivn;
            k.load.raw_base = raw_base;
            k.load.sign_extend = nir_intrinsic_sign_extend(intr);
         }
         break;
      }

      if (allow_atomic && is_global_atomic_unused(instr)) {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         if (info->num_srcs > 4)
            return 0;
         k.kind = GVN_ATOMIC;
         k.num_components = intr->def.num_components;
         k.bit_size = intr->def.bit_size;
         k.atomic.op = intr->intrinsic;
         k.atomic.atomic_op = nir_intrinsic_atomic_op(intr);
         k.atomic.helper_flags =
            nir_intrinsic_access(intr) & GVN_HELPER_ACCESS_MASK;
         k.atomic.sign_extend = nir_intrinsic_sign_extend(intr);
         k.atomic.num_srcs = info->num_srcs;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            uint32_t svn = 0;
            if (!gvn_lookup_def(gvn, intr->src[i].ssa, &svn))
               return 0;
            if (intr->src[i].ssa->num_components != 1)
               return 0;
            k.atomic.srcs[i].vn = svn;
            k.atomic.srcs[i].comps = 1;
            k.atomic.srcs[i].swiz[0] = 0;
         }
         break;
      }

      return 0;
   }

   default:
      return 0;
   }

   const uint32_t vn = gvn_intern(gvn, &k);
   nir_def *def = nir_instr_def(instr);
   if (def && def->index < gvn->ssa_alloc)
      gvn->slots[def->index].vn_id = vn;
   return vn;
}

static bool
load_covers_ref_load(const struct gvn_ctx *gvn, uint32_t arm_vn,
                     uint32_t ref_vn, uint8_t *comp_off_out,
                     uint8_t *ref_comps_out)
{
   if (arm_vn == 0 || ref_vn == 0 || (arm_vn & GVN_DOM_TAG) ||
       (ref_vn & GVN_DOM_TAG))
      return false;
   const struct gvn_entry *ae =
      util_dynarray_element(&gvn->entries, struct gvn_entry, arm_vn - 1);
   const struct gvn_entry *re =
      util_dynarray_element(&gvn->entries, struct gvn_entry, ref_vn - 1);
   if (ae->key.kind != GVN_LOAD || re->key.kind != GVN_LOAD)
      return false;
   if (ae->key.load.op != re->key.load.op ||
       ae->key.load.format != re->key.load.format ||
       ae->key.bit_size != re->key.bit_size ||
       ae->key.load.base_ptr_vn != re->key.load.base_ptr_vn ||
       ae->key.load.helper_flags != re->key.load.helper_flags ||
       !ae->key.load.has_const_byte_off || !re->key.load.has_const_byte_off ||
       ae->key.load.packed_count != 0 || re->key.load.packed_count != 0 ||
       ae->key.load.unpack_w8 || re->key.load.unpack_w8)
      return false;
   if (ae->key.num_components <= re->key.num_components)
      return false;

   const int64_t elem = agx_load_format_elem_bytes(ae->key.load.format);
   if (elem == 0 || elem * 8 != ae->key.bit_size)
      return false;
   const int64_t a_start = ae->key.load.total_byte_off;
   const int64_t a_end = a_start + (int64_t)ae->key.num_components * elem;
   const int64_t r_start = re->key.load.total_byte_off;
   const int64_t r_end = r_start + (int64_t)re->key.num_components * elem;
   if (r_start < a_start || r_end > a_end || ((r_start - a_start) % elem) != 0)
      return false;

   *comp_off_out = (uint8_t)((r_start - a_start) / elem);
   *ref_comps_out = re->key.num_components;
   return true;
}

/* ============================================================================
 * Leading structured CF diamond factoring.
 * ============================================================================ */

static bool
is_simple_lead_if_instr_ok(const nir_instr *instr, bool *has_sidefx)
{
   if (may_stop_lanes(instr) || is_barrier(instr))
      return false;
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (agx_nir_lane_dependent(intr))
      return false;

   if (intr->intrinsic == nir_intrinsic_load_preamble ||
       is_scs_sysval(instr) || is_movable_load(instr))
      return true;

   if (is_global_atomic_unused(instr)) {
      *has_sidefx = true;
      return true;
   }

   return false;
}

static bool
check_simple_diamond(nir_if *nif, bool *has_sidefx)
{
   if (exec_list_length(&nif->then_list) != 1 ||
       exec_list_length(&nif->else_list) != 1)
      return false;

   nir_block *tb = nir_if_first_then_block(nif);
   nir_block *eb = nir_if_first_else_block(nif);
   if (nir_block_ends_in_jump(tb) || nir_block_ends_in_jump(eb))
      return false;

   unsigned count = 0;
   nir_foreach_instr(instr, tb) {
      if (!is_simple_lead_if_instr_ok(instr, has_sidefx))
         return false;
      if (++count > MAX_LEAD_CF_INSTRS)
         return false;
   }
   nir_foreach_instr(instr, eb) {
      if (!is_simple_lead_if_instr_ok(instr, has_sidefx))
         return false;
      if (++count > MAX_LEAD_CF_INSTRS)
         return false;
   }
   return count > 0;
}

static bool
diamond_is_pure_readonly(nir_if *nif)
{
   for (unsigned side = 0; side < 2; ++side) {
      nir_block *b = (side == 0) ? nir_if_first_then_block(nif)
                                 : nir_if_first_else_block(nif);
      nir_foreach_instr(instr, b) {
         if (may_stop_lanes(instr) || may_write_memory(instr) ||
             is_barrier(instr))
            return false;
         if (is_agx_load(instr) && !is_readonly_load(instr))
            return false;
         if (is_pure_scs_load(instr))
            return false;
         if (!is_movable_instr(instr))
            return false;
      }
   }
   return true;
}

static bool
block_precedes_picked(const struct switch_arm *arm,
                      const struct lead_cf_cand *cand, const nir_block *blk)
{
   for (unsigned d = 0; d < arm->num_anc_pre; ++d) {
      if (arm->anc_pre[d] == blk)
         return true;
   }
   for (unsigned b = 0; b < cand->num_pre_blocks; ++b) {
      if (cand->pre_blocks[b] == blk)
         return true;
   }
   return false;
}

static unsigned
collect_arm_lead_cands(const struct switch_arm *arm,
                       struct lead_cf_cand *out_cands)
{
   unsigned num = 0;
   nir_block *pre_blocks[MAX_LEAD_CF_CANDS + 1];
   unsigned num_pre = 0;
   nir_if *skipped[MAX_LEAD_CF_CANDS];
   unsigned num_skipped = 0;

   foreach_list_typed(nir_cf_node, node, node, arm->list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (may_stop_lanes(instr) || may_write_memory(instr) ||
                is_barrier(instr))
               return num;
            if (is_agx_load(instr) &&
                (nir_intrinsic_access(nir_instr_as_intrinsic(instr)) &
                 ACCESS_VOLATILE))
               return num;
         }
         if (num_pre < ARRAY_SIZE(pre_blocks))
            pre_blocks[num_pre++] = blk;
         else
            return num;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_cf_node *next = nir_cf_node_next(node);
         if (!next || next->type != nir_cf_node_block)
            return num;
         bool if_sidefx = false;
         if (!check_simple_diamond(nif, &if_sidefx))
            return num;

         nir_block *merge = nir_cf_node_as_block(next);
         unsigned nphis = 0;
         nir_foreach_phi(phi, merge)
            nphis++;

         struct lead_cf_cand *c = &out_cands[num++];
         c->nif = nif;
         c->merge = merge;
         c->has_sidefx = if_sidefx;
         c->num_phis = nphis;
         c->num_pre_blocks = num_pre;
         memcpy(c->pre_blocks, pre_blocks, num_pre * sizeof(nir_block *));
         c->num_skipped_ifs = num_skipped;
         memcpy(c->skipped_ifs, skipped, num_skipped * sizeof(nir_if *));

         if (num >= MAX_LEAD_CF_CANDS || if_sidefx ||
             !diamond_is_pure_readonly(nif))
            return num;
         skipped[num_skipped++] = nif;
      } else {
         return num;
      }
   }
   return num;
}

/* Collect transitive pure/readonly dependencies of `def` inside `root_if`
 * (from ref_arm's anc_pre + pre_blocks) into `deps` in topological order. */
struct dep_collect_ctx {
   nir_block *root_pre;
   nir_block *then_blk;
   nir_block *else_blk;
   const struct switch_arm *ref_arm;
   const struct lead_cf_cand *ref_cand;
   struct set *visited;
   struct util_dynarray *deps;
   struct gvn_ctx *gvn;
   bool ok;
};

static bool collect_deps_rec(nir_def *def, struct dep_collect_ctx *ctx);

static bool
collect_deps_src_cb(nir_src *src, void *data)
{
   struct dep_collect_ctx *ctx = data;
   return collect_deps_rec(src->ssa, ctx);
}

static bool
collect_deps_rec(nir_def *def, struct dep_collect_ctx *ctx)
{
   nir_block *dblk = nir_def_block(def);
   if (dblk == ctx->then_blk || dblk == ctx->else_blk)
      return true;
   if (nir_block_dominates(dblk, ctx->root_pre))
      return true;

   nir_instr *instr = nir_def_instr(def);
   if (_mesa_set_search(ctx->visited, instr))
      return true;

   if (!is_movable_instr(instr) ||
       !block_precedes_picked(ctx->ref_arm, ctx->ref_cand, dblk)) {
      ctx->ok = false;
      return false;
   }

   if (def->index >= ctx->gvn->ssa_alloc ||
       ctx->gvn->slots[def->index].vn_id == 0) {
      ctx->ok = false;
      return false;
   }

   _mesa_set_add(ctx->visited, instr);
   if (!nir_foreach_src(instr, collect_deps_src_cb, ctx)) {
      ctx->ok = false;
      return false;
   }
   util_dynarray_append(ctx->deps, instr);
   return true;
}

static nir_def *
find_phi_src_for_block(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src->src.ssa;
   }
   return NULL;
}

static ATTRIBUTE_NOINLINE bool
try_factor_one_leading_cf(nir_shader *shader, nir_function_impl *impl,
                          struct factor_switch_ws *ws)
{
   void *tmp = ralloc_context(NULL);
   bool progress = false;
   struct switch_tree *sw = &ws->sw;

   nir_block *root_pre =
      nir_cf_node_as_block(nir_cf_node_prev(&sw->root_if->cf_node));

   /* Step 1: Collect up to MAX_LEAD_CF_CANDS leading simple diamonds per arm. */
   for (unsigned a = 0; a < sw->num_arms; ++a) {
      ws->arm_num_cands[a] =
         collect_arm_lead_cands(&sw->arms[a], ws->arm_cands[a]);
      if (ws->arm_num_cands[a] == 0)
         goto done;
   }

   /* Step 2: Run GVN on every arm's anc_pre + candidate straight-line prefix
    * blocks so condition VNs match across arms. */
   struct gvn_ctx gvn;
   gvn_init(&gvn, tmp, impl, root_pre);

   for (unsigned a = 0; a < sw->num_arms; ++a) {
      ws->arm_vn_map[a] = _mesa_hash_table_u64_create(tmp);
      for (unsigned d = 0; d < sw->arms[a].num_anc_pre; ++d) {
         nir_foreach_instr(instr, sw->arms[a].anc_pre[d]) {
            if (!is_movable_instr(instr))
               continue;
            const uint32_t vn = gvn_number_instr(&gvn, instr, false, NULL, 0);
            if (vn && !_mesa_hash_table_u64_search(ws->arm_vn_map[a], vn))
               _mesa_hash_table_u64_insert(ws->arm_vn_map[a], vn, instr);
         }
      }
      const struct lead_cf_cand *last_c =
         &ws->arm_cands[a][ws->arm_num_cands[a] - 1];
      for (unsigned b = 0; b < last_c->num_pre_blocks; ++b) {
         nir_foreach_instr(instr, last_c->pre_blocks[b]) {
            if (!is_movable_instr(instr))
               continue;
            const uint32_t vn = gvn_number_instr(&gvn, instr, false, NULL, 0);
            if (vn && !_mesa_hash_table_u64_search(ws->arm_vn_map[a], vn))
               _mesa_hash_table_u64_insert(ws->arm_vn_map[a], vn, instr);
         }
      }
   }

   /* Step 3: Try each candidate diamond in arm 0 and match by condition VN in
    * every other arm. Pick the arm with the fewest merge phis as reference so
    * a minority arm with a wider load/extra phi does not block hoisting. */
   for (unsigned c0 = 0; c0 < ws->arm_num_cands[0]; ++c0) {
      uint32_t cond_vn0 = 0;
      if (!gvn_lookup_def(&gvn, ws->arm_cands[0][c0].nif->condition.ssa,
                          &cond_vn0))
         continue;

      const struct lead_cf_cand **picked = ws->picked;
      picked[0] = &ws->arm_cands[0][c0];
      bool all_cond_match = true;
      bool any_sidefx = picked[0]->has_sidefx;
      unsigned ref_arm = 0;

      for (unsigned a = 1; a < sw->num_arms; ++a) {
         const struct lead_cf_cand *found = NULL;
         for (unsigned ca = 0; ca < ws->arm_num_cands[a]; ++ca) {
            uint32_t cvn = 0;
            if (gvn_lookup_def(&gvn, ws->arm_cands[a][ca].nif->condition.ssa,
                               &cvn) &&
                cvn == cond_vn0) {
               found = &ws->arm_cands[a][ca];
               break;
            }
         }
         if (!found) {
            all_cond_match = false;
            break;
         }
         picked[a] = found;
         any_sidefx |= found->has_sidefx;
         if (found->num_phis < picked[ref_arm]->num_phis)
            ref_arm = a;
      }
      if (!all_cond_match)
         continue;

      /* When the diamond has side effects (e.g. an atomic), forbid any
       * non-readonly load or non-movable intrinsic before the picked diamond
       * in every arm so writes can never reorder past potentially aliasing
       * reads. */
      bool sidefx_safe = true;
      if (any_sidefx) {
         for (unsigned a = 0; a < sw->num_arms && sidefx_safe; ++a) {
            for (unsigned d = 0; d < sw->arms[a].num_anc_pre; ++d) {
               nir_foreach_instr(instr, sw->arms[a].anc_pre[d]) {
                  if (is_agx_load(instr) && !is_readonly_load(instr)) {
                     sidefx_safe = false;
                     break;
                  }
               }
            }
            for (unsigned b = 0; b < picked[a]->num_pre_blocks && sidefx_safe;
                 ++b) {
               nir_foreach_instr(instr, picked[a]->pre_blocks[b]) {
                  if (is_agx_load(instr) && !is_readonly_load(instr)) {
                     sidefx_safe = false;
                     break;
                  }
                  if (instr->type == nir_instr_type_intrinsic &&
                      !is_movable_instr(instr)) {
                     sidefx_safe = false;
                     break;
                  }
               }
            }
            for (unsigned s = 0; s < picked[a]->num_skipped_ifs && sidefx_safe;
                 ++s) {
               if (!diamond_is_pure_readonly(picked[a]->skipped_ifs[s]))
                  sidefx_safe = false;
            }
         }
      }
      if (!sidefx_safe)
         continue;

      /* Step 4: Match memory/side-effect ops in order across all N arms.
       * When !any_sidefx, allow a minority of arms to cover a reference
       * readonly load with a wider readonly load (leaving the unmatched extra
       * components in place as arm_partial[a]). */
      struct util_dynarray ref_vns[2];
      util_dynarray_init(&ref_vns[0], tmp);
      util_dynarray_init(&ref_vns[1], tmp);

      bool step4_ok = true;
      for (unsigned side = 0; side < 2 && step4_ok; ++side) {
         nir_block *bref = (side == 0)
                              ? nir_if_first_then_block(picked[ref_arm]->nif)
                              : nir_if_first_else_block(picked[ref_arm]->nif);
         nir_foreach_instr(instr, bref) {
            const uint32_t vn = gvn_number_instr(&gvn, instr, true, NULL, 0);
            if (!vn) {
               step4_ok = false;
               break;
            }
            if (is_agx_load(instr) || is_global_atomic_unused(instr))
               util_dynarray_append(&ref_vns[side], vn);
         }
      }
      if (!step4_ok)
         continue;

      memset(ws->arm_partial, 0, sw->num_arms * sizeof(ws->arm_partial[0]));
      unsigned num_partial = 0;

      for (unsigned a = 0; a < sw->num_arms && step4_ok; ++a) {
         if (a == ref_arm)
            continue;
         for (unsigned side = 0; side < 2 && step4_ok; ++side) {
            const unsigned ref_n =
               util_dynarray_num_elements(&ref_vns[side], uint32_t);
            const uint32_t *ref_arr = util_dynarray_begin(&ref_vns[side]);
            nir_block *ba = (side == 0) ? nir_if_first_then_block(picked[a]->nif)
                                        : nir_if_first_else_block(picked[a]->nif);
            unsigned num_wide = 0;
            unsigned idx = 0;

            nir_foreach_instr(instr, ba) {
               const uint32_t vn =
                  gvn_number_instr(&gvn, instr, true, ws->wide_loads, num_wide);
               if (!vn) {
                  step4_ok = false;
                  break;
               }
               if (!is_agx_load(instr) && !is_global_atomic_unused(instr))
                  continue;
               if (idx >= ref_n) {
                  step4_ok = false;
                  break;
               }
               if (ref_arr[idx] == vn) {
                  idx++;
                  continue;
               }
               uint8_t coff = 0, rcomps = 0;
               if (!any_sidefx && is_readonly_load(instr) &&
                   num_wide < ARRAY_SIZE(ws->wide_loads) &&
                   load_covers_ref_load(&gvn, vn, ref_arr[idx], &coff,
                                        &rcomps)) {
                  ws->wide_loads[num_wide++] = (struct wide_load_slice){
                     .wide_def = nir_instr_def(instr),
                     .ref_vn = ref_arr[idx],
                     .comp_off = coff,
                     .ref_comps = rcomps,
                  };
                  ws->arm_partial[a] = true;
                  idx++;
                  continue;
               }
               step4_ok = false;
               break;
            }
            if (idx != ref_n)
               step4_ok = false;
         }
         if (ws->arm_partial[a])
            num_partial++;
      }
      if (!step4_ok)
         continue;

      /* Step 5: Match merge phis across all N arms & check live-out budget. */
      struct util_dynarray ref_phis;
      util_dynarray_init(&ref_phis, tmp);
      unsigned phi_halves = 0;
      bool step5_ok = true;

      nir_foreach_phi(phi0, picked[ref_arm]->merge) {
         nir_def *t0 = find_phi_src_for_block(
            phi0, nir_if_last_then_block(picked[ref_arm]->nif));
         nir_def *e0 = find_phi_src_for_block(
            phi0, nir_if_last_else_block(picked[ref_arm]->nif));
         if (!t0 || !e0) {
            step5_ok = false;
            break;
         }
         uint32_t tvn = 0, evn = 0;
         if (!gvn_lookup_def(&gvn, t0, &tvn) ||
             !gvn_lookup_def(&gvn, e0, &evn)) {
            step5_ok = false;
            break;
         }
         phi_halves += def_halves(&phi0->def);
         util_dynarray_append(&ref_phis, phi0);
      }
      if (!step5_ok || phi_halves > MAX_LEAD_CF_LIVE_OUT)
         continue;

      const unsigned num_phis =
         util_dynarray_num_elements(&ref_phis, nir_phi_instr *);
      nir_phi_instr **ref_phi_arr = util_dynarray_begin(&ref_phis);

      nir_phi_instr **arm_phis =
         rzalloc_array(tmp, nir_phi_instr *, sw->num_arms * MAX2(num_phis, 1u));
      for (unsigned p = 0; p < num_phis; ++p)
         arm_phis[ref_arm * MAX2(num_phis, 1u) + p] = ref_phi_arr[p];

      for (unsigned a = 0; a < sw->num_arms && step5_ok; ++a) {
         if (a == ref_arm)
            continue;
         unsigned total_a_phis = 0;
         unsigned matched = 0;
         bool used_p[MAX_LEAD_CF_LIVE_OUT + 1] = {false};

         nir_foreach_phi(phia, picked[a]->merge) {
            total_a_phis++;
            nir_def *ta = find_phi_src_for_block(
               phia, nir_if_last_then_block(picked[a]->nif));
            nir_def *ea = find_phi_src_for_block(
               phia, nir_if_last_else_block(picked[a]->nif));
            if (!ta || !ea) {
               step5_ok = false;
               break;
            }
            uint32_t tvna = 0, evna = 0;
            if (!gvn_lookup_def(&gvn, ta, &tvna) ||
                !gvn_lookup_def(&gvn, ea, &evna))
               continue;

            for (unsigned p = 0; p < num_phis; ++p) {
               if (p < ARRAY_SIZE(used_p) && used_p[p])
                  continue;
               nir_phi_instr *phi0 = ref_phi_arr[p];
               if (phia->def.num_components != phi0->def.num_components ||
                   phia->def.bit_size != phi0->def.bit_size)
                  continue;
               nir_def *t0 = find_phi_src_for_block(
                  phi0, nir_if_last_then_block(picked[ref_arm]->nif));
               nir_def *e0 = find_phi_src_for_block(
                  phi0, nir_if_last_else_block(picked[ref_arm]->nif));
               uint32_t tvn0 = 0, evn0 = 0;
               gvn_lookup_def(&gvn, t0, &tvn0);
               gvn_lookup_def(&gvn, e0, &evn0);
               if (tvn0 == tvna && evn0 == evna) {
                  arm_phis[a * MAX2(num_phis, 1u) + p] = phia;
                  if (p < ARRAY_SIZE(used_p))
                     used_p[p] = true;
                  matched++;
                  break;
               }
            }
         }

         if (matched != num_phis) {
            step5_ok = false;
            break;
         }
         if (total_a_phis > num_phis) {
            if (any_sidefx) {
               step5_ok = false;
               break;
            }
            if (!ws->arm_partial[a]) {
               ws->arm_partial[a] = true;
               num_partial++;
            }
         }
      }
      /* Must completely eliminate the diamond in at least a strict majority of
       * arms so partial matching never increases total dynamic diamonds. */
      if (!step5_ok || num_partial * 2 >= sw->num_arms)
         continue;

      /* Step 6: Collect minimal dependency slice in ref_arm feeding its diamond. */
      struct util_dynarray deps;
      util_dynarray_init(&deps, tmp);
      struct dep_collect_ctx dctx = {
         .root_pre = root_pre,
         .then_blk = nir_if_first_then_block(picked[ref_arm]->nif),
         .else_blk = nir_if_first_else_block(picked[ref_arm]->nif),
         .ref_arm = &sw->arms[ref_arm],
         .ref_cand = picked[ref_arm],
         .visited = _mesa_pointer_set_create(tmp),
         .deps = &deps,
         .gvn = &gvn,
         .ok = true,
      };

      if (!collect_deps_rec(picked[ref_arm]->nif->condition.ssa, &dctx))
         continue;

      bool step6_ok = true;
      for (unsigned side = 0; side < 2 && step6_ok; ++side) {
         nir_block *b0 = (side == 0)
                            ? nir_if_first_then_block(picked[ref_arm]->nif)
                            : nir_if_first_else_block(picked[ref_arm]->nif);
         nir_foreach_instr(instr, b0) {
            if (!nir_foreach_src(instr, collect_deps_src_cb, &dctx)) {
               step6_ok = false;
               break;
            }
         }
      }
      for (unsigned p = 0; p < num_phis && step6_ok; ++p) {
         nir_def *t0 = find_phi_src_for_block(
            ref_phi_arr[p], nir_if_last_then_block(picked[ref_arm]->nif));
         nir_def *e0 = find_phi_src_for_block(
            ref_phi_arr[p], nir_if_last_else_block(picked[ref_arm]->nif));
         if (nir_def_block(t0) != nir_if_first_then_block(picked[ref_arm]->nif) &&
             !collect_deps_rec(t0, &dctx))
            step6_ok = false;
         if (nir_def_block(e0) != nir_if_first_else_block(picked[ref_arm]->nif) &&
             !collect_deps_rec(e0, &dctx))
            step6_ok = false;
      }
      if (!step6_ok || !dctx.ok)
         continue;

      /* Verify every load dependency in ref_arm precedes picked[a] in all N
       * arms so no load is ever speculated or reordered past the diamond. */
      util_dynarray_foreach(&deps, nir_instr *, it) {
         nir_instr *di = *it;
         if (!is_agx_load(di) && !is_pure_scs_load(di))
            continue;
         nir_def *d = nir_instr_def(di);
         const uint32_t vn = gvn.slots[d->index].vn_id;
         for (unsigned a = 0; a < sw->num_arms; ++a) {
            if (a == ref_arm)
               continue;
            nir_instr *ai = _mesa_hash_table_u64_search(ws->arm_vn_map[a], vn);
            if (!ai || !(is_agx_load(ai) || is_pure_scs_load(ai)) ||
                !block_precedes_picked(&sw->arms[a], picked[a], ai->block)) {
               step6_ok = false;
               break;
            }
         }
         if (!step6_ok)
            break;
      }
      if (!step6_ok)
         continue;

      /* Step 7: Commit — emit hoisted deps + hoisted if diamond before root_if. */
      struct hash_table *remap = _mesa_pointer_hash_table_create(tmp);
      nir_builder b = nir_builder_at(nir_before_cf_node(&sw->root_if->cf_node));
      struct set *to_remove = _mesa_pointer_set_create(tmp);

      util_dynarray_foreach(&deps, nir_instr *, it) {
         nir_instr *orig = *it;
         nir_def *orig_def = nir_instr_def(orig);
         const uint32_t vn = gvn.slots[orig_def->index].vn_id;

         nir_instr *cloned = nir_instr_clone_deep(shader, orig, remap);
         if (is_agx_load(cloned)) {
            nir_intrinsic_instr *ci = nir_instr_as_intrinsic(cloned);
            enum gl_access_qualifier acc = nir_intrinsic_access(ci);
            for (unsigned a = 0; a < sw->num_arms; ++a) {
               if (a == ref_arm)
                  continue;
               nir_instr *ai = _mesa_hash_table_u64_search(ws->arm_vn_map[a], vn);
               if (ai && is_agx_load(ai)) {
                  acc = combine_access(
                     acc, nir_intrinsic_access(nir_instr_as_intrinsic(ai)));
               }
            }
            nir_intrinsic_set_access(ci, acc);
         }
         nir_builder_instr_insert(&b, cloned);
         nir_def *new_def = nir_instr_def(cloned);
         _mesa_hash_table_insert(remap, orig_def, new_def);

         if (orig->type != nir_instr_type_load_const) {
            for (unsigned a = 0; a < sw->num_arms; ++a) {
               nir_instr *ai = _mesa_hash_table_u64_search(ws->arm_vn_map[a], vn);
               if (ai && ai != cloned &&
                   block_precedes_picked(&sw->arms[a], picked[a], ai->block)) {
                  nir_def *ad = nir_instr_def(ai);
                  if (ad) {
                     nir_def_rewrite_uses(ad, new_def);
                     _mesa_set_add(to_remove, ai);
                  }
               }
            }
         }
      }

      nir_def *cond_ssa = picked[ref_arm]->nif->condition.ssa;
      struct hash_entry *che = _mesa_hash_table_search(remap, cond_ssa);
      nir_def *new_cond = che ? che->data : cond_ssa;

      nir_push_if(&b, new_cond);
      for (unsigned side = 0; side < 2; ++side) {
         if (side == 1)
            nir_push_else(&b, NULL);
         nir_block *b0 = (side == 0)
                            ? nir_if_first_then_block(picked[ref_arm]->nif)
                            : nir_if_first_else_block(picked[ref_arm]->nif);
         unsigned mem_idx = 0;
         nir_foreach_instr(instr, b0) {
            nir_instr *cl = nir_instr_clone_deep(shader, instr, remap);
            if (is_agx_load(cl) || is_global_atomic_unused(cl)) {
               nir_intrinsic_instr *ci = nir_instr_as_intrinsic(cl);
               enum gl_access_qualifier acc = nir_intrinsic_access(ci);
               for (unsigned a = 0; a < sw->num_arms; ++a) {
                  if (a == ref_arm)
                     continue;
                  nir_block *ba = (side == 0)
                                     ? nir_if_first_then_block(picked[a]->nif)
                                     : nir_if_first_else_block(picked[a]->nif);
                  unsigned cur = 0;
                  nir_foreach_instr(ia, ba) {
                     if (!is_agx_load(ia) && !is_global_atomic_unused(ia))
                        continue;
                     if (cur == mem_idx) {
                        acc = combine_access(
                           acc,
                           nir_intrinsic_access(nir_instr_as_intrinsic(ia)));
                        break;
                     }
                     cur++;
                  }
               }
               nir_intrinsic_set_access(ci, acc);
               mem_idx++;
            }
            nir_builder_instr_insert(&b, cl);
            nir_def *od = nir_instr_def(instr);
            nir_def *nd = nir_instr_def(cl);
            if (od && nd)
               _mesa_hash_table_insert(remap, od, nd);
         }
      }
      nir_pop_if(&b, NULL);

      nir_def **hoisted_phis = rzalloc_array(tmp, nir_def *, MAX2(num_phis, 1u));
      for (unsigned p = 0; p < num_phis; ++p) {
         nir_def *t0 = find_phi_src_for_block(
            ref_phi_arr[p], nir_if_last_then_block(picked[ref_arm]->nif));
         nir_def *e0 = find_phi_src_for_block(
            ref_phi_arr[p], nir_if_last_else_block(picked[ref_arm]->nif));
         struct hash_entry *the = _mesa_hash_table_search(remap, t0);
         struct hash_entry *ehe = _mesa_hash_table_search(remap, e0);
         nir_def *nt = the ? the->data : t0;
         nir_def *ne = ehe ? ehe->data : e0;
         hoisted_phis[p] = nir_if_phi(&b, nt, ne);
      }

      /* Rewrite & delete picked[a]->nif in all full-match arms; in partial
       * arms keep the diamond for its remaining unmatched phi(s). */
      for (unsigned a = 0; a < sw->num_arms; ++a) {
         for (unsigned p = 0; p < num_phis; ++p) {
            nir_phi_instr *phia = arm_phis[a * MAX2(num_phis, 1u) + p];
            nir_def_rewrite_uses(&phia->def, hoisted_phis[p]);
            nir_instr_remove(&phia->instr);
         }
         if (!ws->arm_partial[a]) {
            nir_cf_list dead;
            nir_cf_extract(&dead, nir_before_cf_node(&picked[a]->nif->cf_node),
                           nir_after_cf_node(&picked[a]->nif->cf_node));
            nir_cf_delete(&dead);
         }
      }

      set_foreach(to_remove, se) {
         nir_instr *rm = (nir_instr *)se->key;
         nir_def *d = nir_instr_def(rm);
         if (d && nir_def_is_unused(d))
            nir_instr_remove(rm);
      }

      progress = true;
      break;
   }

done:
   ralloc_free(tmp);
   return progress;
}

/* ============================================================================
 * Top-level switch tree walk & entry point.
 * ============================================================================ */

static ATTRIBUTE_NOINLINE bool
process_switch_root(nir_shader *shader, nir_function_impl *impl,
                    nir_if *root_if, struct factor_switch_ws *ws)
{
   bool progress = false;

   for (unsigned it = 0; it < MAX_LEAD_CF_ITERS; ++it) {
      nir_metadata_require(impl, nir_metadata_dominance);
      if (!collect_switch_tree(root_if, &ws->sw, ws->anc_pre))
         break;
      if (!try_factor_one_leading_cf(shader, impl, ws))
         break;
      progress = true;
      nir_progress(true, impl, nir_metadata_none);
   }

   return progress;
}

static bool
walk_cf_list(nir_shader *shader, nir_function_impl *impl,
             struct exec_list *list, struct factor_switch_ws *ws)
{
   bool has_cf = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if || node->type == nir_cf_node_loop) {
         has_cf = true;
         break;
      }
   }
   if (!has_cf)
      return false;

   bool progress = false;

   /* Snapshot child CF nodes since factoring inserts diamonds before root_if. */
   void *tmp = ralloc_context(NULL);
   struct util_dynarray ifs_and_loops;
   util_dynarray_init(&ifs_and_loops, tmp);
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if || node->type == nir_cf_node_loop)
         util_dynarray_append(&ifs_and_loops, node);
   }

   util_dynarray_foreach(&ifs_and_loops, nir_cf_node *, it) {
      nir_cf_node *node = *it;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_switch_root(shader, impl, nif, ws);
         /* Always recurse top-down into both branches so switches nested
          * under an enclosing range guard, peeled stub arm, or subtree
          * dispatch split are factored as well. */
         progress |= walk_cf_list(shader, impl, &nif->then_list, ws);
         progress |= walk_cf_list(shader, impl, &nif->else_list, ws);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= walk_cf_list(shader, impl, &loop->body, ws);
         progress |= walk_cf_list(shader, impl, &loop->continue_list, ws);
      }
   }

   ralloc_free(tmp);
   return progress;
}

static bool
factor_switch_impl(nir_shader *shader, nir_function_impl *impl)
{
   if (shader->options)
      nir_metadata_require(impl, nir_metadata_divergence);
   else
      nir_divergence_analysis_impl(impl, 0);

   struct factor_switch_ws *ws = rzalloc(NULL, struct factor_switch_ws);
   if (!ws)
      return false;

   const bool progress = walk_cf_list(shader, impl, &impl->body, ws);
   ralloc_free(ws);
   return progress;
}

bool
agx_nir_opt_factor_switch(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }
      const bool p = factor_switch_impl(shader, impl);
      progress |= nir_progress(p, impl, nir_metadata_none);
   }

   return progress;
}
