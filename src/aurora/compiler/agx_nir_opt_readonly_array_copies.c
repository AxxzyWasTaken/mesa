/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * Eliminate scratch-sized read-only function_temp arrays copied element-wise
 * or via whole-array copy_deref from an immutable memory array (UBO or
 * constant buffer).
 *
 * GLSL and HLSL pass array function parameters by value; glslang lowers calls
 * such as helper(ubo.frustums) into an element-wise copy from the UBO array
 * into a local function_temp array before inlining.  Standard NIR
 * nir_opt_find_array_copies() skips UBO derefs because Vulkan UBO pointers
 * start with nir_deref_type_cast, which nir_deref_instr_has_indirect() treats
 * as indirect.  When the local array exceeds AGX_SCRATCH_ARRAY_THRESHOLD_B
 * (256 B) and has any dynamic read, nir_lower_vars_to_scratch() spills the
 * entire array to per-thread scratch memory (emitting N scratch stores per
 * copy and scratch loads per read).
 *
 * Only arrays above AGX_SCRATCH_ARRAY_THRESHOLD_B with at least one dynamic
 * read are eligible: smaller arrays stay on the csel-over-uniform-registers
 * ladder instead of turning into divergent memory loads.  When the source
 * UBO deref uses a 32x4+ pointer that may lower to 64bit_bounded_global under
 * robustBufferAccess, inspect every loop containing a dynamic load that does
 * not also contain the copy block (catching both nested and sibling loops),
 * require a provable trip bound, and cap the trip-weighted dynamic load count
 * against the eliminated store count so per-load bounds checks stay bounded
 * relative to the removed copy.
 */

#define MAX_RO_ARRAY_LEAVES 1024u
#define MAX_RO_ARRAY_ITERS  4u

struct ro_array_cand {
   nir_variable *var;
   const struct glsl_type *leaf_type;
   unsigned len;
   unsigned cols;
   unsigned total_leaves;

   bool valid;
   bool has_indirect_load;

   nir_deref_instr *src_arr;
   nir_block *init_block;
   unsigned max_write_index;

   enum gl_access_qualifier src_access_or;
   enum gl_access_qualifier src_access_and;

   BITSET_WORD *written;
   unsigned written_count;

   struct util_dynarray stores;
   struct util_dynarray loads;
};

static bool
matrix_type_is_row_major(const struct glsl_type *t)
{
   return glsl_type_is_matrix(t) && glsl_get_explicit_stride(t) != 0 &&
          glsl_matrix_type_is_row_major(t);
}

static bool
is_supported_src_array(const struct ro_array_cand *cand,
                       nir_deref_instr *src_arr)
{
   if (!src_arr)
      return false;

   if (!nir_deref_mode_must_be(src_arr, nir_var_mem_ubo | nir_var_mem_constant))
      return false;

   if (!glsl_type_is_array(src_arr->type) ||
       glsl_get_length(src_arr->type) != cand->len)
      return false;

   const struct glsl_type *src_elem = glsl_get_array_element(src_arr->type);
   if (cand->cols == 1) {
      if (!glsl_type_is_vector_or_scalar(src_elem) ||
          glsl_get_bare_type(src_elem) != glsl_get_bare_type(cand->leaf_type))
         return false;
   } else {
      if (!glsl_type_is_matrix(src_elem) ||
          matrix_type_is_row_major(src_elem) ||
          glsl_get_matrix_columns(src_elem) != cand->cols ||
          glsl_get_bare_type(src_elem) !=
             glsl_get_bare_type(glsl_get_array_element(cand->var->type)))
         return false;
   }

   /* Ensure no wildcard exists above the source array base. */
   for (nir_deref_instr *d = src_arr; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_array_wildcard)
         return false;
   }

   return true;
}

static bool
record_source_array(struct ro_array_cand *cand, nir_deref_instr *src_arr,
                    nir_block *write_block, enum gl_access_qualifier src_access)
{
   if (src_access & ACCESS_VOLATILE)
      return false;

   if (!is_supported_src_array(cand, src_arr))
      return false;

   if (!cand->src_arr) {
      cand->src_arr = src_arr;
      cand->init_block = write_block;
      cand->src_access_or = src_access;
      cand->src_access_and = src_access;
      return true;
   }

   if (write_block != cand->init_block)
      return false;

   if (src_arr != cand->src_arr &&
       !(nir_compare_derefs(cand->src_arr, src_arr) & nir_derefs_equal_bit))
      return false;

   cand->src_access_or |= src_access;
   cand->src_access_and &= src_access;
   return true;
}

static nir_deref_instr *
extract_source_array_from_leaf(const struct ro_array_cand *cand,
                               nir_deref_instr *src_leaf, unsigned idx0,
                               unsigned idx1)
{
   if (!src_leaf ||
       glsl_get_bare_type(src_leaf->type) != glsl_get_bare_type(cand->leaf_type))
      return NULL;

   if (cand->cols == 1) {
      if (src_leaf->deref_type != nir_deref_type_array ||
          !nir_src_is_const(src_leaf->arr.index) ||
          nir_src_as_uint(src_leaf->arr.index) != idx0)
         return NULL;

      return nir_deref_instr_parent(src_leaf);
   }

   if (src_leaf->deref_type != nir_deref_type_array ||
       !nir_src_is_const(src_leaf->arr.index) ||
       nir_src_as_uint(src_leaf->arr.index) != idx1)
      return NULL;

   nir_deref_instr *src_mat = nir_deref_instr_parent(src_leaf);
   if (!src_mat || src_mat->deref_type != nir_deref_type_array ||
       !nir_src_is_const(src_mat->arr.index) ||
       nir_src_as_uint(src_mat->arr.index) != idx0 ||
       !glsl_type_is_matrix(src_mat->type) ||
       matrix_type_is_row_major(src_mat->type) ||
       glsl_get_matrix_columns(src_mat->type) != cand->cols)
      return NULL;

   return nir_deref_instr_parent(src_mat);
}

static void
record_leaf_write(struct ro_array_cand *cand, nir_intrinsic_instr *write_intrin,
                  unsigned idx0, unsigned idx1)
{
   unsigned leaf = idx0 * cand->cols + idx1;
   if (!BITSET_TEST(cand->written, leaf)) {
      BITSET_SET(cand->written, leaf);
      cand->written_count++;
   }

   if (write_intrin->instr.index > cand->max_write_index)
      cand->max_write_index = write_intrin->instr.index;

   util_dynarray_append(&cand->stores, write_intrin);
}

static void
handle_leaf_store(struct ro_array_cand *cand, nir_intrinsic_instr *store,
                  bool const_idx, unsigned idx0, unsigned idx1)
{
   if (!const_idx || idx0 >= cand->len || idx1 >= cand->cols) {
      cand->valid = false;
      return;
   }

   if (nir_intrinsic_access(store) & ACCESS_VOLATILE) {
      cand->valid = false;
      return;
   }

   unsigned expected_comps = glsl_get_vector_elements(cand->leaf_type);
   unsigned expected_bits = glsl_get_bit_size(cand->leaf_type);
   if (nir_intrinsic_write_mask(store) != nir_component_mask(expected_comps)) {
      cand->valid = false;
      return;
   }

   nir_intrinsic_instr *src_load = nir_src_as_intrinsic(store->src[1]);
   if (!src_load || src_load->intrinsic != nir_intrinsic_load_deref ||
       src_load->num_components != expected_comps ||
       src_load->def.bit_size != expected_bits) {
      cand->valid = false;
      return;
   }

   nir_deref_instr *src_leaf = nir_src_as_deref(src_load->src[0]);
   nir_deref_instr *src_arr =
      extract_source_array_from_leaf(cand, src_leaf, idx0, idx1);
   if (!record_source_array(cand, src_arr, store->instr.block,
                            nir_intrinsic_access(src_load))) {
      cand->valid = false;
      return;
   }

   record_leaf_write(cand, store, idx0, idx1);
}

static void
handle_leaf_copy(struct ro_array_cand *cand, nir_intrinsic_instr *copy,
                 bool const_idx, unsigned idx0, unsigned idx1)
{
   if (!const_idx || idx0 >= cand->len || idx1 >= cand->cols) {
      cand->valid = false;
      return;
   }

   if (nir_intrinsic_dst_access(copy) & ACCESS_VOLATILE) {
      cand->valid = false;
      return;
   }

   nir_deref_instr *src_leaf = nir_src_as_deref(copy->src[1]);
   nir_deref_instr *src_arr =
      extract_source_array_from_leaf(cand, src_leaf, idx0, idx1);
   if (!record_source_array(cand, src_arr, copy->instr.block,
                            nir_intrinsic_src_access(copy))) {
      cand->valid = false;
      return;
   }

   record_leaf_write(cand, copy, idx0, idx1);
}

static void
handle_load_use(struct ro_array_cand *cand, nir_intrinsic_instr *load,
                nir_deref_instr *deref, bool has_indirect)
{
   if ((nir_intrinsic_access(load) & ACCESS_VOLATILE) ||
       load->def.bit_size != glsl_get_bit_size(deref->type) ||
       load->num_components != glsl_get_vector_elements(deref->type)) {
      cand->valid = false;
      return;
   }

   cand->has_indirect_load |= has_indirect;
   util_dynarray_append(&cand->loads, load);
}

static void
collect_scalar_comp_uses(struct ro_array_cand *cand, nir_deref_instr *comp_deref,
                         bool has_indirect)
{
   nir_foreach_use_including_if(use, &comp_deref->def) {
      if (nir_src_is_if(use)) {
         cand->valid = false;
         return;
      }

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type != nir_instr_type_intrinsic) {
         cand->valid = false;
         return;
      }

      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(use_instr);
      if (intrin->intrinsic != nir_intrinsic_load_deref ||
          use != &intrin->src[0]) {
         cand->valid = false;
         return;
      }

      handle_load_use(cand, intrin, comp_deref, has_indirect);
      if (!cand->valid)
         return;
   }
}

static void
collect_leaf_uses(struct ro_array_cand *cand, nir_deref_instr *leaf_deref,
                  bool const_idx, unsigned idx0, unsigned idx1)
{
   nir_foreach_use_including_if(use, &leaf_deref->def) {
      if (nir_src_is_if(use)) {
         cand->valid = false;
         return;
      }

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type == nir_instr_type_deref) {
         nir_deref_instr *child = nir_instr_as_deref(use_instr);
         if (child->deref_type != nir_deref_type_array ||
             !glsl_type_is_vector(leaf_deref->type)) {
            cand->valid = false;
            return;
         }

         bool child_indirect = !const_idx || !nir_src_is_const(child->arr.index);
         collect_scalar_comp_uses(cand, child, child_indirect);
         if (!cand->valid)
            return;
         continue;
      }

      if (use_instr->type != nir_instr_type_intrinsic) {
         cand->valid = false;
         return;
      }

      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(use_instr);
      if (use != &intrin->src[0]) {
         cand->valid = false;
         return;
      }

      switch (intrin->intrinsic) {
      case nir_intrinsic_load_deref:
         handle_load_use(cand, intrin, leaf_deref, !const_idx);
         break;
      case nir_intrinsic_store_deref:
         handle_leaf_store(cand, intrin, const_idx, idx0, idx1);
         break;
      case nir_intrinsic_copy_deref:
         handle_leaf_copy(cand, intrin, const_idx, idx0, idx1);
         break;
      default:
         cand->valid = false;
         return;
      }

      if (!cand->valid)
         return;
   }
}

static void
handle_whole_array_copy(struct ro_array_cand *cand, nir_intrinsic_instr *copy,
                        nir_deref_instr *src_arr)
{
   if (nir_intrinsic_dst_access(copy) & ACCESS_VOLATILE) {
      cand->valid = false;
      return;
   }

   if (!record_source_array(cand, src_arr, copy->instr.block,
                            nir_intrinsic_src_access(copy))) {
      cand->valid = false;
      return;
   }

   BITSET_SET_RANGE(cand->written, 0, cand->total_leaves - 1);
   cand->written_count = cand->total_leaves;
   if (copy->instr.index > cand->max_write_index)
      cand->max_write_index = copy->instr.index;
   util_dynarray_append(&cand->stores, copy);
}

static void
collect_wildcard_uses(struct ro_array_cand *cand, nir_deref_instr *wc_deref)
{
   nir_foreach_use_including_if(use, &wc_deref->def) {
      if (nir_src_is_if(use)) {
         cand->valid = false;
         return;
      }

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type != nir_instr_type_intrinsic) {
         cand->valid = false;
         return;
      }

      nir_intrinsic_instr *copy = nir_instr_as_intrinsic(use_instr);
      if (copy->intrinsic != nir_intrinsic_copy_deref ||
          use != &copy->src[0]) {
         cand->valid = false;
         return;
      }

      nir_deref_instr *src_wc = nir_src_as_deref(copy->src[1]);
      if (!src_wc || src_wc->deref_type != nir_deref_type_array_wildcard) {
         cand->valid = false;
         return;
      }

      handle_whole_array_copy(cand, copy, nir_deref_instr_parent(src_wc));
      if (!cand->valid)
         return;
   }
}

static void
collect_var_deref_uses(struct ro_array_cand *cand, nir_deref_instr *var_deref)
{
   nir_foreach_use_including_if(use, &var_deref->def) {
      if (nir_src_is_if(use)) {
         cand->valid = false;
         return;
      }

      nir_instr *use_instr = nir_src_use_instr(use);
      if (use_instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *copy = nir_instr_as_intrinsic(use_instr);
         if (copy->intrinsic != nir_intrinsic_copy_deref ||
             use != &copy->src[0]) {
            cand->valid = false;
            return;
         }

         handle_whole_array_copy(cand, copy, nir_src_as_deref(copy->src[1]));
         if (!cand->valid)
            return;
         continue;
      }

      if (use_instr->type != nir_instr_type_deref) {
         cand->valid = false;
         return;
      }

      nir_deref_instr *d1 = nir_instr_as_deref(use_instr);
      if (d1->deref_type == nir_deref_type_array_wildcard) {
         collect_wildcard_uses(cand, d1);
         if (!cand->valid)
            return;
         continue;
      }

      if (d1->deref_type != nir_deref_type_array) {
         cand->valid = false;
         return;
      }

      bool c0 = nir_src_is_const(d1->arr.index);
      unsigned idx0 = c0 ? nir_src_as_uint(d1->arr.index) : 0;

      if (cand->cols == 1) {
         collect_leaf_uses(cand, d1, c0, idx0, 0);
         if (!cand->valid)
            return;
         continue;
      }

      /* Array of column-major matrices: next deref selects column. */
      nir_foreach_use_including_if(u2, &d1->def) {
         if (nir_src_is_if(u2)) {
            cand->valid = false;
            return;
         }

         nir_instr *u2_instr = nir_src_use_instr(u2);
         if (u2_instr->type != nir_instr_type_deref) {
            cand->valid = false;
            return;
         }

         nir_deref_instr *d2 = nir_instr_as_deref(u2_instr);
         if (d2->deref_type != nir_deref_type_array) {
            cand->valid = false;
            return;
         }

         bool c1 = c0 && nir_src_is_const(d2->arr.index);
         unsigned idx1 = nir_src_is_const(d2->arr.index)
                            ? nir_src_as_uint(d2->arr.index)
                            : 0;
         collect_leaf_uses(cand, d2, c1, idx0, idx1);
         if (!cand->valid)
            return;
      }
   }
}

static const nir_loop *
enclosing_loop(const nir_cf_node *node)
{
   for (const nir_cf_node *cf = node->parent;
        cf && cf->type != nir_cf_node_function; cf = cf->parent) {
      if (cf->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(cf);
   }
   return NULL;
}

static bool
block_in_loop(const nir_block *block, const nir_loop *loop)
{
   for (const nir_cf_node *cf = block->cf_node.parent;
        cf && cf->type != nir_cf_node_function; cf = cf->parent) {
      if (cf == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
cf_list_has_continue_construct(const struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, cf, node, cf_list) {
      if (cf->type == nir_cf_node_loop) {
         const nir_loop *loop = nir_cf_node_as_loop(cf);
         if (nir_loop_has_continue_construct(loop) ||
             cf_list_has_continue_construct(&loop->body))
            return true;
      } else if (cf->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(cf);
         if (cf_list_has_continue_construct(&nif->then_list) ||
             cf_list_has_continue_construct(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
def_is_loop_invariant(const nir_def *def, const nir_loop *loop, unsigned depth)
{
   if (!block_in_loop(nir_def_block(def), loop))
      return true;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return true;

   if (depth >= 4 || instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (!def_is_loop_invariant(alu->src[i].src.ssa, loop, depth + 1))
         return false;
   }
   return true;
}

static nir_scalar
strip_scalar_int_widening(nir_scalar s)
{
   for (unsigned depth = 0; depth < 4 && nir_scalar_is_alu(s); depth++) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_mov || op == nir_op_u2u64 || op == nir_op_i2i64) {
         s = nir_scalar_chase_alu_src(s, 0);
         continue;
      }
      break;
   }
   return s;
}

/* If a dynamic-trip inner loop linearly scans cand->var via a strictly
 * monotonic induction index (inv_base + (iv * scale) / div, no wraparound),
 * return the conservative in-bounds iteration bound ceil(arr_len / stride).
 * Returns 0 if the index is not a strictly monotonic induction scan. */
static uint64_t
monotonic_scan_trip_bound(const nir_loop *loop,
                          const nir_deref_instr *outer_arr_deref,
                          unsigned arr_len)
{
   if (!loop->info || loop->info->complex_loop || !loop->info->induction_vars ||
       !outer_arr_deref || outer_arr_deref->deref_type != nir_deref_type_array)
      return 0;

   nir_scalar s =
      strip_scalar_int_widening(nir_get_scalar(outer_arr_deref->arr.index.ssa, 0));

   /* Peel loop-invariant additive offsets (e.g. (i * 5 + 1) + (j / 2)). */
   for (unsigned depth = 0; depth < 8 && nir_scalar_is_alu(s); depth++) {
      if (nir_scalar_alu_op(s) != nir_op_iadd)
         break;

      nir_scalar lhs = nir_scalar_chase_alu_src(s, 0);
      nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
      bool lhs_inv = def_is_loop_invariant(lhs.def, loop, 0);
      bool rhs_inv = def_is_loop_invariant(rhs.def, loop, 0);
      if (lhs_inv && !rhs_inv)
         s = strip_scalar_int_widening(rhs);
      else if (rhs_inv && !lhs_inv)
         s = strip_scalar_int_widening(lhs);
      else
         break;
   }

   uint64_t scale = 1;
   uint64_t div = 1;
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_udiv || op == nir_op_idiv) {
         nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(rhs))
            return 0;
         int64_t d = (op == nir_op_idiv) ? nir_scalar_as_int(rhs)
                                         : (int64_t)nir_scalar_as_uint(rhs);
         if (d <= 0 || d > INT32_MAX)
            return 0;
         div = (uint64_t)d;
         s = strip_scalar_int_widening(nir_scalar_chase_alu_src(s, 0));
      } else if (op == nir_op_ushr || op == nir_op_ishr) {
         nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(rhs))
            return 0;
         uint64_t sh = nir_scalar_as_uint(rhs);
         if (sh >= 31)
            return 0;
         div = 1ull << sh;
         s = strip_scalar_int_widening(nir_scalar_chase_alu_src(s, 0));
      } else if (op == nir_op_ishl) {
         nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(rhs))
            return 0;
         uint64_t sh = nir_scalar_as_uint(rhs);
         if (sh >= 31)
            return 0;
         scale = 1ull << sh;
         s = strip_scalar_int_widening(nir_scalar_chase_alu_src(s, 0));
      } else if (op == nir_op_imul) {
         nir_scalar lhs = nir_scalar_chase_alu_src(s, 0);
         nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(rhs) && nir_scalar_as_int(rhs) > 0 &&
             nir_scalar_as_int(rhs) <= INT32_MAX) {
            scale = (uint64_t)nir_scalar_as_int(rhs);
            s = strip_scalar_int_widening(lhs);
         } else if (nir_scalar_is_const(lhs) && nir_scalar_as_int(lhs) > 0 &&
                    nir_scalar_as_int(lhs) <= INT32_MAX) {
            scale = (uint64_t)nir_scalar_as_int(lhs);
            s = strip_scalar_int_widening(rhs);
         } else {
            return 0;
         }
      }
   }

   if (s.def->num_components != 1)
      return 0;

   struct hash_entry *he =
      _mesa_hash_table_search(loop->info->induction_vars, s.def);
   if (!he)
      return 0;

   const nir_loop_induction_variable *iv = he->data;
   if (!iv || (iv->basis != s.def && iv->def != s.def) || !iv->init_src ||
       !iv->update_src || iv->basis->num_components != 1)
      return 0;

   if (!nir_src_is_const(*iv->init_src) || nir_src_as_int(*iv->init_src) < 0)
      return 0;

   nir_instr *upd_instr = nir_src_use_instr(&iv->update_src->src);
   if (!upd_instr || upd_instr->type != nir_instr_type_alu)
      return 0;

   nir_alu_instr *upd_alu = nir_instr_as_alu(upd_instr);
   if (upd_alu->op != nir_op_iadd || !nir_src_is_const(iv->update_src->src))
      return 0;

   int64_t step =
      nir_src_comp_as_int(iv->update_src->src, iv->update_src->swizzle[0]);
   if (step <= 0 || step > INT32_MAX)
      return 0;

   uint64_t num = (uint64_t)step * scale;
   if (num < div)
      return 0;

   uint64_t elem_stride = num / div;
   return DIV_ROUND_UP(arr_len, elem_stride);
}

static bool
verify_candidate(nir_function_impl *impl, struct ro_array_cand *cand)
{
   if (!cand->valid || !cand->has_indirect_load || !cand->src_arr ||
       !cand->init_block || cand->written_count != cand->total_leaves)
      return false;

   /* Verify that init_block (and all its writes) as well as src_arr dominate
    * every load, and that dynamic index widening in nir_build_deref_follower()
    * cannot sign-extend a narrow unsigned index into a negative offset. */
   const unsigned src_bits = cand->src_arr->def.bit_size;
   const bool may_be_bounded =
      nir_deref_mode_may_be(cand->src_arr, nir_var_mem_ubo) &&
      src_bits == 32 && cand->src_arr->def.num_components >= 4;
   const nir_loop *init_loop = enclosing_loop(&cand->init_block->cf_node);
   bool loop_info_ready = false;
   bool has_continue_construct = false;
   uint64_t static_weighted_loads = 0;
   uint64_t scan_weighted_loads = 0;

   util_dynarray_foreach(&cand->loads, nir_intrinsic_instr *, load_ptr) {
      nir_intrinsic_instr *load = *load_ptr;

      if (load->instr.block == cand->init_block) {
         if (load->instr.index <= cand->max_write_index)
            return false;
      } else {
         if (!nir_block_dominates(cand->init_block, load->instr.block))
            return false;
      }

      if (cand->src_arr->instr.block == load->instr.block) {
         if (cand->src_arr->instr.index >= load->instr.index)
            return false;
      } else {
         if (!nir_block_dominates(cand->src_arr->instr.block,
                                  load->instr.block))
            return false;
      }

      bool is_dynamic = false;
      nir_deref_instr *outer_arr_deref = NULL;
      for (nir_deref_instr *d = nir_src_as_deref(load->src[0]);
           d && d->deref_type != nir_deref_type_var;
           d = nir_deref_instr_parent(d)) {
         if (d->deref_type == nir_deref_type_array) {
            if (!nir_src_is_const(d->arr.index))
               is_dynamic = true;
            if (d->arr.index.ssa->bit_size < src_bits &&
                d->arr.index.ssa->bit_size < 32)
               return false;
            nir_deref_instr *parent = nir_deref_instr_parent(d);
            if (parent && parent->deref_type == nir_deref_type_var)
               outer_arr_deref = d;
         }
      }

      if (!may_be_bounded || !is_dynamic)
         continue;

      /* Collect every loop containing this load that does NOT also contain
       * init_block. Comparing actual nir_loop pointers catches both nested
       * inner loops and sibling loops at the same depth (loop A -> loop B). */
      unsigned extra_depth = 0;
      const nir_loop *extra_loops[8];
      for (const nir_cf_node *cf = load->instr.block->cf_node.parent;
           cf && cf->type != nir_cf_node_function; cf = cf->parent) {
         if (cf->type != nir_cf_node_loop)
            continue;
         const nir_loop *loop = nir_cf_node_as_loop(cf);
         if (block_in_loop(cand->init_block, loop))
            break;
         if (extra_depth >= ARRAY_SIZE(extra_loops))
            return false;
         extra_loops[extra_depth++] = loop;
      }

      if (extra_depth == 0) {
         static_weighted_loads++;
         continue;
      }

      if (!loop_info_ready) {
         has_continue_construct = cf_list_has_continue_construct(&impl->body);
         if (!has_continue_construct) {
            nir_metadata_require(
               impl, nir_metadata_loop_analysis,
               impl->function->shader->options->force_indirect_unrolling,
               (int)impl->function->shader->options->force_indirect_unrolling_sampler);
         }
         loop_info_ready = true;
      }
      if (has_continue_construct)
         return false;

      uint64_t mult = 1;
      bool all_static = true;
      for (unsigned i = 0; i < extra_depth; i++) {
         const nir_loop *loop = extra_loops[i];
         if (loop->info && !loop->info->complex_loop &&
             loop->info->limiting_terminator != NULL) {
            uint64_t trips = loop->info->max_trip_count;
            if (!nir_block_dominates(
                   loop->info->limiting_terminator->continue_from_block,
                   load->instr.block))
               trips++;
            trips = MAX2(trips, 1u);
            if (trips > cand->total_leaves ||
                mult > cand->total_leaves / trips)
               return false;
            mult *= trips;
         } else {
            all_static = false;
            break;
         }
      }

      if (all_static) {
         static_weighted_loads += mult;
         continue;
      }

      /* Dynamic-trip extra loop: never allow for depth-0 copies, sibling
       * loops, or doubly nested loops. Only accept a direct nested child of
       * init_loop whose array index is a strictly monotonic induction scan
       * of cand->var (bounding in-bounds trips to <= ceil(len / stride)). */
      if (!init_loop || extra_depth != 1 ||
          enclosing_loop(&extra_loops[0]->cf_node) != init_loop)
         return false;

      uint64_t scan_trips =
         monotonic_scan_trip_bound(extra_loops[0], outer_arr_deref, cand->len);
      if (scan_trips == 0 || scan_trips > cand->total_leaves)
         return false;
      scan_weighted_loads += scan_trips;
   }

   if (may_be_bounded) {
      /* Under robustBufferAccess (64bit_bounded_global), every rewritten
       * dynamic UBO load expands to bounds clamping (~9-10 native insts),
       * whereas stack_load is unguarded because the copy was already bounded.
       * Cap statically trip-weighted dynamic loads at half the eliminated
       * leaves (well below the ~18/20 break-even), and when a direct nested
       * monotonic scan is present allow at most one scan per eliminated leaf
       * alongside bounded same-loop reads. */
      if (static_weighted_loads * 2u > cand->total_leaves)
         return false;
      if (scan_weighted_loads > 0 &&
          (scan_weighted_loads > cand->total_leaves ||
           static_weighted_loads * 4u > cand->total_leaves))
         return false;
   }

   return true;
}

static void
rewrite_candidate(nir_builder *b, struct ro_array_cand *cand)
{
   const enum gl_access_qualifier propagated_access =
      (cand->src_access_or &
       (ACCESS_NON_UNIFORM | ACCESS_COHERENT | ACCESS_RESTRICT)) |
      (cand->src_access_and & (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
   const bool src_vec_indexable =
      nir_deref_mode_must_be(cand->src_arr, nir_var_vec_indexable_modes);

   util_dynarray_foreach(&cand->loads, nir_intrinsic_instr *, load_ptr) {
      nir_intrinsic_instr *load = *load_ptr;
      nir_deref_instr *old_deref = nir_src_as_deref(load->src[0]);

      nir_deref_path path;
      nir_deref_path_init(&path, old_deref, NULL);

      b->cursor = nir_before_instr(&load->instr);
      const enum gl_access_qualifier new_access =
         (nir_intrinsic_access(load) & ACCESS_NON_UNIFORM) | propagated_access;
      nir_deref_instr *new_deref = cand->src_arr;
      nir_def *vec_comp_idx = NULL;
      for (unsigned i = 1; path.path[i] != NULL; i++) {
         nir_deref_instr *step = path.path[i];
         if (!src_vec_indexable && step->deref_type == nir_deref_type_array &&
             glsl_type_is_vector(new_deref->type)) {
            /* Modes outside nir_var_vec_indexable_modes (e.g.
             * nir_var_mem_constant) disallow array derefs on vectors; load the
             * vector element and extract the scalar component instead. */
            assert(path.path[i + 1] == NULL);
            vec_comp_idx = step->arr.index.ssa;
            break;
         }
         if (step->deref_type == nir_deref_type_array &&
             nir_src_is_const(step->arr.index)) {
            new_deref = nir_build_deref_array_imm(
               b, new_deref, nir_src_as_uint(step->arr.index));
         } else {
            new_deref = nir_build_deref_follower(b, new_deref, step);
         }
      }

      nir_deref_path_finish(&path);

      if (vec_comp_idx) {
         nir_def *vec_val =
            nir_load_deref_with_access(b, new_deref, new_access);
         nir_def *comp_val = nir_vector_extract(b, vec_val, vec_comp_idx);
         nir_def_replace(&load->def, comp_val);
      } else {
         nir_src_rewrite(&load->src[0], &new_deref->def);
         nir_intrinsic_set_access(load, new_access);
      }
      nir_deref_instr_remove_if_unused(old_deref);
   }

   util_dynarray_foreach(&cand->stores, nir_intrinsic_instr *, store_ptr) {
      nir_intrinsic_instr *store = *store_ptr;
      nir_deref_instr *dst_deref = nir_src_as_deref(store->src[0]);
      nir_deref_instr *src_copy_deref =
         store->intrinsic == nir_intrinsic_copy_deref
            ? nir_src_as_deref(store->src[1])
            : NULL;

      nir_instr_remove(&store->instr);
      nir_deref_instr_remove_if_unused(dst_deref);
      if (src_copy_deref)
         nir_deref_instr_remove_if_unused(src_copy_deref);
   }
}

static bool
opt_readonly_array_copies_impl(nir_function_impl *impl)
{
   bool total_progress = false;

   for (unsigned iter = 0; iter < MAX_RO_ARRAY_ITERS; iter++) {
      void *mem_ctx = NULL;
      struct hash_table *cand_map = NULL;
      struct util_dynarray cands;

      nir_foreach_function_temp_variable(var, impl) {
         if (!glsl_type_is_array(var->type))
            continue;

         unsigned len = glsl_get_length(var->type);
         if (len < 2 || len > MAX_RO_ARRAY_LEAVES)
            continue;

         const struct glsl_type *elem_type = glsl_get_array_element(var->type);
         const struct glsl_type *leaf_type = NULL;
         unsigned cols = 1;
         if (glsl_type_is_vector_or_scalar(elem_type) &&
             !glsl_type_is_cmat(elem_type)) {
            leaf_type = elem_type;
         } else if (glsl_type_is_matrix(elem_type) &&
                    !matrix_type_is_row_major(elem_type)) {
            cols = glsl_get_matrix_columns(elem_type);
            leaf_type = glsl_get_column_type(elem_type);
         } else {
            continue;
         }

         if (glsl_type_is_boolean(leaf_type) ||
             (uint64_t)len * cols > MAX_RO_ARRAY_LEAVES)
            continue;

         unsigned size = 0;
         UNUSED unsigned align = 0;
         glsl_get_natural_size_align_bytes(var->type, &size, &align);
         if (size <= AGX_SCRATCH_ARRAY_THRESHOLD_B)
            continue;

         if (!mem_ctx) {
            mem_ctx = ralloc_context(NULL);
            cand_map = _mesa_pointer_hash_table_create(mem_ctx);
            util_dynarray_init(&cands, mem_ctx);
         }

         struct ro_array_cand *cand = rzalloc(mem_ctx, struct ro_array_cand);
         cand->var = var;
         cand->leaf_type = leaf_type;
         cand->len = len;
         cand->cols = cols;
         cand->total_leaves = len * cols;
         cand->valid = true;
         cand->written = rzalloc_array(mem_ctx, BITSET_WORD,
                                       BITSET_WORDS(cand->total_leaves));
         util_dynarray_init(&cand->stores, mem_ctx);
         util_dynarray_init(&cand->loads, mem_ctx);

         _mesa_hash_table_insert(cand_map, var, cand);
         util_dynarray_append(&cands, cand);
      }

      if (!mem_ctx)
         break;

      nir_index_instrs(impl);
      nir_metadata_require(impl, nir_metadata_dominance);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;

            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var)
               continue;

            struct hash_entry *entry =
               _mesa_hash_table_search(cand_map, deref->var);
            if (!entry)
               continue;

            struct ro_array_cand *cand = entry->data;
            if (cand->valid)
               collect_var_deref_uses(cand, deref);
         }
      }

      bool iter_progress = false;
      nir_builder b = nir_builder_create(impl);
      util_dynarray_foreach(&cands, struct ro_array_cand *, cand_ptr) {
         struct ro_array_cand *cand = *cand_ptr;
         if (!verify_candidate(impl, cand))
            continue;

         rewrite_candidate(&b, cand);
         iter_progress = true;
      }

      ralloc_free(mem_ctx);
      if (!iter_progress)
         break;
      nir_progress(true, impl, nir_metadata_control_flow);
      total_progress = true;
   }

   return nir_progress(total_progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_readonly_array_copies(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir)
      progress |= opt_readonly_array_copies_impl(impl);
   return progress;
}
