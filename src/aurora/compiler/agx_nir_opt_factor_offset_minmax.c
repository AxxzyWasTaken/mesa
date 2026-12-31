/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

/*
 * Factor common integer subtraction offsets out of signed min/max DAGs when
 * both operands are provably non-negative (<= INT_MAX, so a - b lies in
 * [-INT_MAX, +INT_MAX] and cannot signed-overflow):
 *
 *   imin(x - c, y - c) == imin(x, y) - c
 *   imax(x - c, y - c) == imax(x, y) - c
 *   imin(c - x, c - y) == c - imax(x, y)
 *   imax(c - x, c - y) == c - imin(x, y)
 *
 * Also eliminates redundant upper bounds imin(C, x - c) -> x - c (when
 * ub(x) <= C) and imin(C, c - x) -> c - x (when ub(c) <= C) inside such DAGs.
 *
 * A per-block group for a common (offset_def, polarity) is only rewritten when
 * the number of boundary isubs needed for external uses is strictly smaller
 * than the number of original isubs eliminated, guaranteeing instruction count
 * never increases even with shared multi-use leaves.
 */

enum offset_polarity {
   POL_SUB_COMMON = 0, /* x - c */
   POL_COMMON_SUB = 1, /* c - x */
};

struct offset_node {
   nir_def *orig;       /* original SSA def (isub or imin/imax) */
   nir_def *raw_arg;    /* for isub: x; for imin/imax: NULL until rebuilt */
   nir_def *rebuilt;    /* raw (un-offset) rebuilt SSA def */
   nir_op raw_op;       /* for imin/imax: op on raw values; nir_op_mov for copy */
   int src_idx[2];      /* indices into nodes[] for imin/imax, or -1 */
   bool is_isub;
   bool is_redundant_clamp;
   bool has_ext_use;    /* consumed outside the group */
};

static uint32_t
nonneg_limit(unsigned bit_size)
{
   return (UINT32_C(1) << (bit_size - 1u)) - 1u;
}

static bool
get_nonneg_ub(nir_shader *shader, struct hash_table *ub_ht, nir_def *def,
              uint32_t *ub_out)
{
   if (def->num_components != 1 ||
       (def->bit_size != 16 && def->bit_size != 32))
      return false;

   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   uint32_t ub = nir_scalar_is_const(s)
                    ? (uint32_t)nir_scalar_as_uint(s)
                    : nir_unsigned_upper_bound(shader, ub_ht, s);
   if (ub > nonneg_limit(def->bit_size))
      return false;

   if (ub_out)
      *ub_out = ub;
   return true;
}

static bool
match_scalar_isub(nir_instr *instr, nir_def **a_out, nir_def **b_out)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_isub || alu->def.num_components != 1 ||
       (alu->def.bit_size != 16 && alu->def.bit_size != 32))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
   if (s0.def->num_components != 1 || s1.def->num_components != 1)
      return false;

   *a_out = s0.def;
   *b_out = s1.def;
   return true;
}

static bool
process_block_group(nir_shader *shader, nir_block *block,
                    struct hash_table *ub_ht, nir_def *common,
                    uint32_t common_ub, enum offset_polarity pol)
{
   struct util_dynarray nodes;
   util_dynarray_init(&nodes, NULL);
   struct hash_table *def_to_idx = _mesa_pointer_hash_table_create(NULL);

   unsigned orig_isubs = 0;

   /* Forward pass through block: collect matching isubs and propagate through
    * imin/imax nodes whose inputs are both in this group (or a redundant upper
    * constant clamp). */
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 ||
          alu->def.bit_size != common->bit_size)
         continue;

      nir_def *a = NULL, *b = NULL;
      if (match_scalar_isub(instr, &a, &b)) {
         nir_def *var = NULL;
         if (pol == POL_SUB_COMMON && b == common)
            var = a;
         else if (pol == POL_COMMON_SUB && a == common)
            var = b;
         else
            continue;

         uint32_t var_ub = 0;
         if (!get_nonneg_ub(shader, ub_ht, var, &var_ub))
            continue;

         /* Avoid duplicating a trivial constant subtraction. */
         if (nir_src_is_const(alu->src[0].src) &&
             nir_src_is_const(alu->src[1].src))
            continue;

         struct offset_node n = {
            .orig = &alu->def,
            .raw_arg = var,
            .src_idx = {-1, -1},
            .is_isub = true,
         };
         int idx = (int)util_dynarray_num_elements(&nodes, struct offset_node);
         util_dynarray_append(&nodes, n);
         _mesa_hash_table_insert(def_to_idx, &alu->def,
                                 (void *)(uintptr_t)(idx + 1));
         orig_isubs++;
         continue;
      }

      if (alu->op != nir_op_imin && alu->op != nir_op_imax)
         continue;

      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));

      struct hash_entry *e0 = _mesa_hash_table_search(def_to_idx, s0.def);
      struct hash_entry *e1 = _mesa_hash_table_search(def_to_idx, s1.def);

      if (e0 && e1) {
         int i0 = (int)(uintptr_t)e0->data - 1;
         int i1 = (int)(uintptr_t)e1->data - 1;
         nir_op rop = alu->op;
         if (pol == POL_COMMON_SUB)
            rop = (alu->op == nir_op_imin) ? nir_op_imax : nir_op_imin;

         struct offset_node n = {
            .orig = &alu->def,
            .raw_op = rop,
            .src_idx = {i0, i1},
         };
         int idx = (int)util_dynarray_num_elements(&nodes, struct offset_node);
         util_dynarray_append(&nodes, n);
         _mesa_hash_table_insert(def_to_idx, &alu->def,
                                 (void *)(uintptr_t)(idx + 1));
         continue;
      }

      /* Zero equals (common - common) for both polarities, keeping
       * imax(0, m) / imin(0, m) inside the group without splitting it. */
      if ((e0 != NULL) != (e1 != NULL)) {
         nir_scalar c_sc = e0 ? s1 : s0;
         int g_idx = (int)(uintptr_t)(e0 ? e0->data : e1->data) - 1;
         if (nir_scalar_is_const(c_sc)) {
            int64_t cval = nir_scalar_as_int(c_sc);
            if (cval == 0) {
               nir_op rop = alu->op;
               if (pol == POL_COMMON_SUB)
                  rop = (alu->op == nir_op_imin) ? nir_op_imax : nir_op_imin;
               struct offset_node n = {
                  .orig = &alu->def,
                  .raw_arg = common,
                  .raw_op = rop,
                  .src_idx = {g_idx, -1},
               };
               int idx =
                  (int)util_dynarray_num_elements(&nodes, struct offset_node);
               util_dynarray_append(&nodes, n);
               _mesa_hash_table_insert(def_to_idx, &alu->def,
                                       (void *)(uintptr_t)(idx + 1));
               continue;
            }
            /* Redundant upper clamp: imin(C, x - c) == x - c when ub(x) <= C,
             * and imin(C, c - x) == c - x when ub(c) <= C. */
            if (alu->op == nir_op_imin && cval > 0 &&
                (uint64_t)cval <= nonneg_limit(common->bit_size)) {
               bool redundant = false;
               if (pol == POL_COMMON_SUB) {
                  redundant = common_ub <= (uint32_t)cval;
               } else {
                  struct offset_node *arr = util_dynarray_begin(&nodes);
                  if (arr[g_idx].is_isub) {
                     uint32_t xub = 0;
                     if (get_nonneg_ub(shader, ub_ht, arr[g_idx].raw_arg, &xub) &&
                         xub <= (uint32_t)cval)
                        redundant = true;
                  }
               }
               if (redundant) {
                  struct offset_node n = {
                     .orig = &alu->def,
                     .raw_op = nir_op_mov,
                     .src_idx = {g_idx, -1},
                     .is_redundant_clamp = true,
                  };
                  int idx =
                     (int)util_dynarray_num_elements(&nodes, struct offset_node);
                  util_dynarray_append(&nodes, n);
                  _mesa_hash_table_insert(def_to_idx, &alu->def,
                                          (void *)(uintptr_t)(idx + 1));
               }
            }
         }
      }
   }

   unsigned count = util_dynarray_num_elements(&nodes, struct offset_node);
   if (orig_isubs < 2 || count == orig_isubs) {
      _mesa_hash_table_destroy(def_to_idx, NULL);
      util_dynarray_fini(&nodes);
      return false;
   }

   /* Determine which nodes have uses outside the group (boundary roots).
    * Note: an isub that itself has external uses stays alive anyway; only
    * non-isub boundary roots need a newly materialized isub. */
   struct offset_node *arr = util_dynarray_begin(&nodes);
   unsigned new_boundary_isubs = 0;
   unsigned dead_orig_isubs = 0;
   unsigned eliminated_clamps = 0;

   for (unsigned i = 0; i < count; ++i) {
      bool ext = false;
      nir_foreach_use(u, arr[i].orig) {
         if (nir_src_is_if(u)) {
            ext = true;
            break;
         }
         nir_instr *parent = nir_src_use_instr(u);
         if (parent->type != nir_instr_type_alu ||
             !_mesa_hash_table_search(def_to_idx,
                                      &nir_instr_as_alu(parent)->def)) {
            ext = true;
            break;
         }
      }
      arr[i].has_ext_use = ext;
      if (arr[i].is_isub) {
         if (!ext)
            dead_orig_isubs++;
      } else {
         if (ext)
            new_boundary_isubs++;
         if (arr[i].is_redundant_clamp)
            eliminated_clamps++;
      }
   }

   /* Require strict net savings in isub (+ eliminated redundant clamp) ops. */
   if (new_boundary_isubs >= dead_orig_isubs + eliminated_clamps ||
       dead_orig_isubs == 0) {
      _mesa_hash_table_destroy(def_to_idx, NULL);
      util_dynarray_fini(&nodes);
      return false;
   }

   /* Emit raw (un-offset) operations in original topological order and
    * materialize one isub at each non-isub boundary root. */
   for (unsigned i = 0; i < count; ++i) {
      if (arr[i].is_isub) {
         arr[i].rebuilt = arr[i].raw_arg;
         continue;
      }

      nir_builder b = nir_builder_at(nir_before_def(arr[i].orig));
      if (arr[i].is_redundant_clamp) {
         arr[i].rebuilt = arr[arr[i].src_idx[0]].rebuilt;
      } else {
         nir_def *r0 = arr[arr[i].src_idx[0]].rebuilt;
         nir_def *r1 = arr[i].src_idx[1] >= 0 ? arr[arr[i].src_idx[1]].rebuilt
                                              : arr[i].raw_arg;
         arr[i].rebuilt =
            arr[i].raw_op == nir_op_imin ? nir_imin(&b, r0, r1)
                                         : nir_imax(&b, r0, r1);
      }

      if (arr[i].has_ext_use) {
         nir_def *final_def =
            pol == POL_SUB_COMMON ? nir_isub(&b, arr[i].rebuilt, common)
                                  : nir_isub(&b, common, arr[i].rebuilt);
         nir_def_rewrite_uses(arr[i].orig, final_def);
      }
   }

   _mesa_hash_table_destroy(def_to_idx, NULL);
   util_dynarray_fini(&nodes);
   return true;
}

bool
agx_nir_opt_factor_offset_minmax(nir_shader *shader)
{
   bool progress = false;

   /* nir_unsigned_upper_bound() caches by SSA index, which every
    * implementation numbers from zero, so each gets a table of its own.
    */
   nir_foreach_function_impl(impl, shader) {
      struct hash_table *ub_ht = _mesa_pointer_hash_table_create(NULL);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         /* Collect distinct candidate (common, polarity) keys that appear in
          * >= 2 non-negative isub instructions in this block. */
         struct cand_key {
            nir_def *common;
            uint32_t common_ub;
            enum offset_polarity pol;
            unsigned count;
         };
         struct util_dynarray cands;
         util_dynarray_init(&cands, NULL);

         nir_foreach_instr(instr, block) {
            nir_def *a = NULL, *b = NULL;
            if (!match_scalar_isub(instr, &a, &b))
               continue;
            uint32_t ub_a = 0, ub_b = 0;
            if (!get_nonneg_ub(shader, ub_ht, a, &ub_a) ||
                !get_nonneg_ub(shader, ub_ht, b, &ub_b))
               continue;

            nir_def *keys[2] = {b, a};
            uint32_t ubs[2] = {ub_b, ub_a};
            enum offset_polarity pols[2] = {POL_SUB_COMMON, POL_COMMON_SUB};
            for (unsigned k = 0; k < 2; ++k) {
               bool found = false;
               util_dynarray_foreach(&cands, struct cand_key, ck) {
                  if (ck->common == keys[k] && ck->pol == pols[k]) {
                     ck->count++;
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  struct cand_key ck = {
                     .common = keys[k],
                     .common_ub = ubs[k],
                     .pol = pols[k],
                     .count = 1,
                  };
                  util_dynarray_append(&cands, ck);
               }
            }
         }

         util_dynarray_foreach(&cands, struct cand_key, ck) {
            if (ck->count < 2)
               continue;
            if (process_block_group(shader, block, ub_ht, ck->common,
                                    ck->common_ub, ck->pol))
               impl_progress = true;
         }

         util_dynarray_fini(&cands);
      }
      _mesa_hash_table_destroy(ub_ht, NULL);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}
