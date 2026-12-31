/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Structural if/else tail merging (NIR CFG suffix sinking).
 *
 * DXIL->SPIR-V and structured control-flow legalization frequently emit large
 * if/else diamonds whose trailing suffix (blocks, nested ifs, and loops) is
 * structurally identical across both arms, differing only in a small set of
 * SSA inputs computed in the arm prefixes.
 *
 * Walk nir_if nodes bottom-up. Compare then_list and else_list backwards by
 * CF nodes and instructions (ignoring load_const placement differences), then
 * verify exact structural isomorphism and SSA bijection forwards from the
 * candidate split point. When the matched suffix is profitable, sink the
 * then-arm suffix immediately after the nir_if's merge phis, delete the
 * else-arm suffix, insert merge phis at the nir_if exit block for the
 * boundary inputs that differ between arms, and collapse after-if phis whose
 * inputs were paired definitions inside the merged suffix.
 */

#include "agx_nir.h"
#include "agx_nir_lanes.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include <string.h>

#define TAIL_MERGE_MIN_INSTRS          24u
#define TAIL_MERGE_MIN_LOOP_TEX_INSTRS 8u
#define TAIL_MERGE_MAX_BOUNDARY_PHIS   32u
#define TAIL_MERGE_MAX_RETRIES         8u
#define TAIL_MERGE_MAX_HOIST_PREFIX    8u
#define TAIL_MERGE_PREAMBLE_SLACK      4u

static bool
const_values_equal(const nir_def *a, const nir_def *b)
{
   if (a->num_components != b->num_components || a->bit_size != b->bit_size)
      return false;

   const nir_instr *ia = nir_def_instr(a);
   const nir_instr *ib = nir_def_instr(b);
   if (ia->type != nir_instr_type_load_const ||
       ib->type != nir_instr_type_load_const)
      return false;

   const nir_load_const_instr *ca = nir_instr_as_load_const(ia);
   const nir_load_const_instr *cb = nir_instr_as_load_const(ib);
   const uint64_t mask =
      a->bit_size == 64 ? UINT64_MAX : ((1ull << a->bit_size) - 1ull);

   for (unsigned i = 0; i < a->num_components; i++) {
      if (a->bit_size == 1) {
         if (ca->value[i].b != cb->value[i].b)
            return false;
      } else {
         if ((ca->value[i].u64 & mask) != (cb->value[i].u64 & mask))
            return false;
      }
   }
   return true;
}

static nir_instr *
prev_non_const_instr(nir_instr *instr)
{
   for (nir_instr *p = nir_instr_prev(instr); p; p = nir_instr_prev(p)) {
      if (p->type != nir_instr_type_load_const)
         return p;
   }
   return NULL;
}

static nir_instr *
last_non_const_instr(nir_block *block)
{
   for (nir_instr *p = nir_block_last_instr(block); p; p = nir_instr_prev(p)) {
      if (p->type != nir_instr_type_load_const)
         return p;
   }
   return NULL;
}

static nir_instr *
next_non_const_instr(nir_instr *instr)
{
   for (nir_instr *n = nir_instr_next(instr); n; n = nir_instr_next(n)) {
      if (n->type != nir_instr_type_load_const)
         return n;
   }
   return NULL;
}

static nir_instr *
first_non_const_instr(nir_block *block)
{
   for (nir_instr *n = nir_block_first_instr(block); n; n = nir_instr_next(n)) {
      if (n->type != nir_instr_type_load_const)
         return n;
   }
   return NULL;
}

static nir_cf_node *
cf_list_first(struct exec_list *list)
{
   if (exec_list_is_empty(list))
      return NULL;
   return exec_node_data(nir_cf_node, exec_list_get_head(list), node);
}

static bool
block_has_exact_two_preds(const nir_block *block, const nir_block *p0,
                          const nir_block *p1)
{
   if (util_dynarray_num_elements(&block->predecessors, nir_block *) != 2)
      return false;
   nir_block *const *preds = block->predecessors.data;
   return (preds[0] == p0 && preds[1] == p1) ||
          (preds[0] == p1 && preds[1] == p0);
}

static bool
intrinsic_disallowed(const nir_intrinsic_instr *intr, bool if_is_divergent)
{
   if (intr->intrinsic == nir_intrinsic_barrier &&
       nir_intrinsic_execution_scope(intr) != SCOPE_NONE)
      return true;

   /* Unconditionally reject workgroup/phase barriers, interlocks, paired
    * hardware transactions, shader-part boundary exports, and mesh/GS/helper
    * protocol intrinsics that must not be reordered across control flow. */
   switch (intr->intrinsic) {
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_allocate_mesh_uvb_agx:
   case nir_intrinsic_store_mesh_uvb_agx:
   case nir_intrinsic_store_object_childcount_agx:
   case nir_intrinsic_zs_transaction_agx:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_load_exported_agx:
   case nir_intrinsic_doorbell_agx:
   case nir_intrinsic_stack_map_agx:
   case nir_intrinsic_stack_unmap_agx:
   case nir_intrinsic_launch_mesh_workgroups:
   case nir_intrinsic_launch_mesh_workgroups_with_payload_deref:
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_end_primitive:
   case nir_intrinsic_emit_vertex_with_counter:
   case nir_intrinsic_end_primitive_with_counter:
      return true;
   default:
      break;
   }

   if (if_is_divergent) {
      if (agx_nir_reads_active_lanes(intr))
         return true;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_eq_mask:
      case nir_intrinsic_load_subgroup_ge_mask:
      case nir_intrinsic_load_subgroup_gt_mask:
      case nir_intrinsic_load_subgroup_le_mask:
      case nir_intrinsic_load_subgroup_lt_mask:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_intersect_ray_agx:
      case nir_intrinsic_continue_ray_agx:
      case nir_intrinsic_intersect_ray_gen1_agx:
      case nir_intrinsic_continue_ray_gen1_agx:
      case nir_intrinsic_enter_query_agx:
      case nir_intrinsic_load_scs_agx:
      case nir_intrinsic_store_scs_agx:
      case nir_intrinsic_load_scs_indexed_agx:
      case nir_intrinsic_store_scs_indexed_agx:
      case nir_intrinsic_load_scs_uniform_agx:
      case nir_intrinsic_store_scs_uniform_agx:
      case nir_intrinsic_load_scs_base_agx:
      case nir_intrinsic_store_scs_base_agx:
      case nir_intrinsic_load_scs_register_agx:
      case nir_intrinsic_shader_clock:
      case nir_intrinsic_as_uniform:
      case nir_intrinsic_terminate_ray:
      case nir_intrinsic_ignore_ray_intersection:
      case nir_intrinsic_accept_ray_intersection:
      case nir_intrinsic_report_ray_intersection:
      case nir_intrinsic_trace_ray:
      case nir_intrinsic_rt_trace_ray:
      case nir_intrinsic_execute_callable:
      case nir_intrinsic_rt_execute_callable:
      case nir_intrinsic_rt_resume:
      case nir_intrinsic_hit_object_trace_ray:
      case nir_intrinsic_hit_object_record_miss:
      case nir_intrinsic_hit_object_record_empty:
      case nir_intrinsic_hit_object_record_from_query:
      case nir_intrinsic_hit_object_execute_shader:
      case nir_intrinsic_hit_object_load:
      case nir_intrinsic_hit_object_load_attributes:
      case nir_intrinsic_hit_object_set_sbt_record_index:
      case nir_intrinsic_select_vertex_poly:
      case nir_intrinsic_debug_break:
      case nir_intrinsic_cmat_construct:
      case nir_intrinsic_cmat_load:
      case nir_intrinsic_cmat_store:
      case nir_intrinsic_cmat_length:
      case nir_intrinsic_cmat_muladd:
      case nir_intrinsic_cmat_convert:
      case nir_intrinsic_cmat_unary_op:
      case nir_intrinsic_cmat_binary_op:
      case nir_intrinsic_cmat_scalar_op:
      case nir_intrinsic_cmat_bitcast:
      case nir_intrinsic_cmat_extract:
      case nir_intrinsic_cmat_insert:
      case nir_intrinsic_cmat_copy:
      case nir_intrinsic_cmat_transpose:
      case nir_intrinsic_cmat_get_coordinate:
         return true;
      default:
         break;
      }
   }

   return false;
}

static bool
instrs_structurally_equal(const nir_instr *a, const nir_instr *b,
                          bool allow_phi, unsigned nested_loop_depth,
                          bool if_is_divergent)
{
   if (a->type != b->type)
      return false;

   switch (a->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *aa = nir_instr_as_alu(a);
      const nir_alu_instr *ab = nir_instr_as_alu(b);

      if (aa->op != ab->op ||
          aa->fp_math_ctrl != ab->fp_math_ctrl ||
          aa->no_signed_wrap != ab->no_signed_wrap ||
          aa->no_unsigned_wrap != ab->no_unsigned_wrap ||
          aa->def.num_components != ab->def.num_components ||
          aa->def.bit_size != ab->def.bit_size)
         return false;

      const unsigned num_inputs = nir_op_infos[aa->op].num_inputs;
      for (unsigned i = 0; i < num_inputs; i++) {
         const unsigned ncomp = nir_ssa_alu_instr_src_components(aa, i);
         if (nir_ssa_alu_instr_src_components(ab, i) != ncomp)
            return false;
         if (aa->src[i].src.ssa->bit_size != ab->src[i].src.ssa->bit_size ||
             aa->src[i].src.ssa->num_components !=
                ab->src[i].src.ssa->num_components)
            return false;
         if (memcmp(aa->src[i].swizzle, ab->src[i].swizzle, ncomp) != 0)
            return false;
      }
      return true;
   }

   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *ia = nir_instr_as_intrinsic(a);
      const nir_intrinsic_instr *ib = nir_instr_as_intrinsic(b);

      if (ia->intrinsic != ib->intrinsic ||
          ia->num_components != ib->num_components)
         return false;

      if (intrinsic_disallowed(ia, if_is_divergent))
         return false;

      const nir_intrinsic_info *info = &nir_intrinsic_infos[ia->intrinsic];
      if (info->has_dest &&
          (ia->def.num_components != ib->def.num_components ||
           ia->def.bit_size != ib->def.bit_size))
         return false;

      if (memcmp(ia->const_index, ib->const_index,
                 info->num_index_slots * sizeof(ia->const_index[0])) != 0)
         return false;

      for (unsigned i = 0; i < info->num_srcs; i++) {
         if (ia->src[i].ssa->bit_size != ib->src[i].ssa->bit_size ||
             ia->src[i].ssa->num_components != ib->src[i].ssa->num_components)
            return false;
      }
      return true;
   }

   case nir_instr_type_tex: {
      const nir_tex_instr *ta = nir_instr_as_tex(a);
      const nir_tex_instr *tb = nir_instr_as_tex(b);

      if (if_is_divergent && nir_tex_instr_has_implicit_derivative(ta))
         return false;

      if (ta->op != tb->op ||
          ta->sampler_dim != tb->sampler_dim ||
          ta->dest_type != tb->dest_type ||
          ta->num_srcs != tb->num_srcs ||
          ta->coord_components != tb->coord_components ||
          ta->is_array != tb->is_array ||
          ta->is_shadow != tb->is_shadow ||
          ta->is_new_style_shadow != tb->is_new_style_shadow ||
          ta->is_sparse != tb->is_sparse ||
          ta->component != tb->component ||
          ta->array_is_lowered_cube != tb->array_is_lowered_cube ||
          ta->is_gather_implicit_lod != tb->is_gather_implicit_lod ||
          ta->skip_helpers != tb->skip_helpers ||
          ta->texture_non_uniform != tb->texture_non_uniform ||
          ta->sampler_non_uniform != tb->sampler_non_uniform ||
          ta->texture_2_non_uniform != tb->texture_2_non_uniform ||
          ta->sampler_2_non_uniform != tb->sampler_2_non_uniform ||
          ta->embedded_sampler != tb->embedded_sampler ||
          ta->embedded_sampler_2 != tb->embedded_sampler_2 ||
          ta->can_speculate != tb->can_speculate ||
          ta->input_attachment_index != tb->input_attachment_index ||
          ta->input_attachment_depth != tb->input_attachment_depth ||
          ta->input_attachment_stencil != tb->input_attachment_stencil ||
          ta->texture_index != tb->texture_index ||
          ta->texture_array_size != tb->texture_array_size ||
          ta->sampler_index != tb->sampler_index ||
          ta->backend_flags != tb->backend_flags ||
          ta->def.num_components != tb->def.num_components ||
          ta->def.bit_size != tb->def.bit_size)
         return false;

      if (memcmp(ta->tg4_offsets, tb->tg4_offsets, sizeof(ta->tg4_offsets)) !=
          0)
         return false;

      for (unsigned i = 0; i < ta->num_srcs; i++) {
         if (ta->src[i].src_type != tb->src[i].src_type ||
             ta->src[i].src.ssa->bit_size != tb->src[i].src.ssa->bit_size ||
             ta->src[i].src.ssa->num_components !=
                tb->src[i].src.ssa->num_components)
            return false;
      }
      return true;
   }

   case nir_instr_type_deref: {
      const nir_deref_instr *da = nir_instr_as_deref(a);
      const nir_deref_instr *db = nir_instr_as_deref(b);

      if (da->deref_type != db->deref_type ||
          da->modes != db->modes ||
          da->type != db->type ||
          da->def.num_components != db->def.num_components ||
          da->def.bit_size != db->def.bit_size)
         return false;

      if (da->deref_type == nir_deref_type_var)
         return da->var == db->var;

      if (da->parent.ssa->bit_size != db->parent.ssa->bit_size ||
          da->parent.ssa->num_components != db->parent.ssa->num_components)
         return false;

      switch (da->deref_type) {
      case nir_deref_type_struct:
         return da->strct.index == db->strct.index;
      case nir_deref_type_array:
      case nir_deref_type_ptr_as_array:
         return da->arr.in_bounds == db->arr.in_bounds &&
                da->arr.index.ssa->bit_size == db->arr.index.ssa->bit_size &&
                da->arr.index.ssa->num_components ==
                   db->arr.index.ssa->num_components;
      case nir_deref_type_cast:
         return da->cast.ptr_stride == db->cast.ptr_stride &&
                da->cast.align_mul == db->cast.align_mul &&
                da->cast.align_offset == db->cast.align_offset;
      case nir_deref_type_array_wildcard:
         return true;
      default:
         return false;
      }
   }

   case nir_instr_type_undef: {
      const nir_undef_instr *ua = nir_instr_as_undef(a);
      const nir_undef_instr *ub = nir_instr_as_undef(b);
      return ua->def.num_components == ub->def.num_components &&
             ua->def.bit_size == ub->def.bit_size;
   }

   case nir_instr_type_phi: {
      if (!allow_phi)
         return false;
      const nir_phi_instr *pa = nir_instr_as_phi(a);
      const nir_phi_instr *pb = nir_instr_as_phi(b);
      return pa->def.num_components == pb->def.num_components &&
             pa->def.bit_size == pb->def.bit_size &&
             exec_list_length(&pa->srcs) == exec_list_length(&pb->srcs);
   }

   case nir_instr_type_jump: {
      const nir_jump_instr *ja = nir_instr_as_jump(a);
      const nir_jump_instr *jb = nir_instr_as_jump(b);
      if (ja->type != jb->type)
         return false;
      if (nested_loop_depth == 0)
         return false;
      return ja->type == nir_jump_break || ja->type == nir_jump_continue;
   }

   default:
      return false;
   }
}

struct match_options {
   bool divergent;
   bool loop_pair;
};

static bool block_phis_structurally_equal(nir_block *ba, nir_block *bb);
static bool cf_lists_structurally_equal(struct exec_list *la,
                                        struct exec_list *lb,
                                        unsigned nested_loop_depth,
                                        struct match_options opts);

static bool
instr_is_hoistable_speculatable(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_deref:
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic((nir_instr *)instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble)
         return true;
      if (intrinsic_disallowed(intr, true))
         return false;
      if (!nir_intrinsic_can_reorder(intr))
         return false;
      return nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE);
   }
   default:
      return false;
   }
}

static bool
block_match_with_hoist_prefix(nir_block *ba, nir_block *bb, bool allow_phi,
                              unsigned nested_loop_depth,
                              struct match_options opts,
                              nir_instr **start_a_out, nir_instr **start_b_out)
{
   if (allow_phi && !block_phis_structurally_equal(ba, bb))
      return false;

   nir_instr *ia = first_non_const_instr(ba);
   nir_instr *ib = first_non_const_instr(bb);

   if (allow_phi) {
      while (ia && ia->type == nir_instr_type_phi)
         ia = next_non_const_instr(ia);
      while (ib && ib->type == nir_instr_type_phi)
         ib = next_non_const_instr(ib);
   }

   unsigned na = 0, nb = 0;
   for (nir_instr *i = ia; i; i = next_non_const_instr(i))
      na++;
   for (nir_instr *i = ib; i; i = next_non_const_instr(i))
      nb++;

   if (na != nb) {
      nir_instr **prefix = na > nb ? &ia : &ib;
      unsigned diff = na > nb ? na - nb : nb - na;

      /* Preamble loads read existing uniforms. Charge the usual budget for
       * real work and allow up to four extra uniform references.
       */
      unsigned slack = opts.loop_pair ? TAIL_MERGE_PREAMBLE_SLACK : 0;
      if (diff > TAIL_MERGE_MAX_HOIST_PREFIX + slack)
         return false;
      unsigned work = 0;
      for (unsigned k = 0; k < diff; k++) {
         nir_instr *i = *prefix;
         if (!instr_is_hoistable_speculatable(i))
            return false;
         if (i->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(i)->intrinsic != nir_intrinsic_load_preamble)
            work++;
         *prefix = next_non_const_instr(i);
      }
      if (work > TAIL_MERGE_MAX_HOIST_PREFIX)
         return false;
   }

   if (start_a_out)
      *start_a_out = ia;
   if (start_b_out)
      *start_b_out = ib;

   while (ia && ib) {
      if (!instrs_structurally_equal(ia, ib, false, nested_loop_depth,
                                     opts.divergent))
         return false;
      ia = next_non_const_instr(ia);
      ib = next_non_const_instr(ib);
   }

   return ia == NULL && ib == NULL;
}

static bool
blocks_structurally_equal(nir_block *ba, nir_block *bb, bool allow_phi,
                          unsigned nested_loop_depth, struct match_options opts)
{
   return block_match_with_hoist_prefix(ba, bb, allow_phi, nested_loop_depth,
                                        opts, NULL, NULL);
}

static bool
cf_nodes_structurally_equal(nir_cf_node *na, nir_cf_node *nb,
                            unsigned nested_loop_depth, struct match_options opts)
{
   if (na->type != nb->type)
      return false;

   switch (na->type) {
   case nir_cf_node_block:
      return blocks_structurally_equal(nir_cf_node_as_block(na),
                                       nir_cf_node_as_block(nb), true,
                                       nested_loop_depth, opts);

   case nir_cf_node_if: {
      nir_if *ifa = nir_cf_node_as_if(na);
      nir_if *ifb = nir_cf_node_as_if(nb);
      if (ifa->condition.ssa->bit_size != ifb->condition.ssa->bit_size ||
          ifa->condition.ssa->num_components !=
             ifb->condition.ssa->num_components)
         return false;
      return cf_lists_structurally_equal(&ifa->then_list, &ifb->then_list,
                                         nested_loop_depth, opts) &&
             cf_lists_structurally_equal(&ifa->else_list, &ifb->else_list,
                                         nested_loop_depth, opts);
   }

   case nir_cf_node_loop: {
      nir_loop *la = nir_cf_node_as_loop(na);
      nir_loop *lb = nir_cf_node_as_loop(nb);
      if (la->control != lb->control ||
          nir_loop_has_continue_construct(la) !=
             nir_loop_has_continue_construct(lb))
         return false;
      if (!cf_lists_structurally_equal(&la->body, &lb->body,
                                       nested_loop_depth + 1, opts))
         return false;
      if (nir_loop_has_continue_construct(la) &&
          !cf_lists_structurally_equal(&la->continue_list, &lb->continue_list,
                                       nested_loop_depth + 1, opts))
         return false;
      return true;
   }

   default:
      return false;
   }
}

static bool
cf_lists_structurally_equal(struct exec_list *la, struct exec_list *lb,
                            unsigned nested_loop_depth, struct match_options opts)
{
   nir_cf_node *na = cf_list_first(la);
   nir_cf_node *nb = cf_list_first(lb);

   while (na && nb) {
      if (!cf_nodes_structurally_equal(na, nb, nested_loop_depth,
                                       opts))
         return false;
      na = nir_cf_node_next(na);
      nb = nir_cf_node_next(nb);
   }

   return na == NULL && nb == NULL;
}

static bool
block_phis_structurally_equal(nir_block *ba, nir_block *bb)
{
   unsigned na = 0, nb = 0;
   nir_foreach_phi(p, ba)
      na++;
   nir_foreach_phi(p, bb)
      nb++;
   return na == nb;
}

enum boundary_kind {
   BOUNDARY_EQUAL_CONST,
   BOUNDARY_PHI,
   BOUNDARY_BINDLESS_IMAGE,
   BOUNDARY_BINDLESS_SAMPLER,
};

struct boundary_pair {
   enum boundary_kind kind;
   nir_def *t_def;
   nir_def *e_def;
   bool t_clone_const;
   bool e_clone_const;
   unsigned desc_set;
   int payload_boundary[2];
   nir_def *direct_payload[2];
   nir_def *replacement;
};

struct src_rewrite {
   nir_src *src;
   unsigned boundary_idx;
};

struct after_phi_action {
   nir_phi_instr *phi;
   enum {
      AFTER_PHI_KEEP,
      AFTER_PHI_REPLACE_WITH_THEN,
      AFTER_PHI_REPLACE_WITH_CONST,
      AFTER_PHI_KEEP_CLONE_THEN_CONST,
      AFTER_PHI_KEEP_CLONE_ELSE_CONST,
      AFTER_PHI_KEEP_CLONE_BOTH_CONST,
   } kind;
   nir_def *t_def;
   nir_def *e_def;
   bool old_divergent;
   bool had_uses;
};

struct tail_match_ctx {
   nir_shader *shader;
   nir_if *nif;
   nir_block *before_if;
   nir_block *split_t_block;
   nir_block *split_e_block;
   struct match_options opts;

   struct hash_table *t_to_e;
   struct hash_table *e_to_t;
   struct hash_table *block_t_to_e;
   struct set *const_in_t;
   struct set *const_in_e;

   struct util_dynarray boundaries;     /* struct boundary_pair */
   struct util_dynarray src_rewrites;   /* struct src_rewrite */
   struct util_dynarray after_actions;  /* struct after_phi_action */
   struct util_dynarray phi_blocks;     /* nir_block * (then blocks with phis) */
   struct util_dynarray hoist_t;        /* nir_instr * hoisted to then_prefix */
   struct util_dynarray hoist_e;        /* nir_instr * hoisted to else_prefix */
   struct hash_table *block_start_t;    /* nir_block * -> first matched nir_instr * */
   struct hash_table *block_start_e;    /* nir_block * -> first matched nir_instr * */

   unsigned matched_instrs;
   unsigned num_boundary_phis;
   bool has_tex;
   bool has_loop;

   /* If verification fails at an instruction in the split block, remember it
    * so the caller can advance the split point past it and retry. */
   nir_instr *fail_split_t;
   nir_instr *fail_split_e;
};

static bool
instr_counts_for_threshold(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return false;
   case nir_instr_type_alu:
      return nir_instr_as_alu(instr)->op != nir_op_mov;
   default:
      return true;
   }
}

static void
register_instr_pair(struct tail_match_ctx *ctx, nir_instr *it, nir_instr *ie)
{
   nir_def *dt = nir_instr_def(it);
   nir_def *de = nir_instr_def(ie);
   if (dt && de) {
      _mesa_hash_table_insert(ctx->t_to_e, dt, de);
      _mesa_hash_table_insert(ctx->e_to_t, de, dt);
   }
   if (instr_counts_for_threshold(it))
      ctx->matched_instrs++;
   if (it->type == nir_instr_type_tex)
      ctx->has_tex = true;
}

static void
register_block_consts(struct set *const_set, nir_block *block,
                      nir_instr *start_instr)
{
   for (nir_instr *i = start_instr ? start_instr : nir_block_first_instr(block);
        i; i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_load_const)
         _mesa_set_add(const_set, &nir_instr_as_load_const(i)->def);
   }
}

static void
collect_hoist_prefix(struct util_dynarray *hoist_arr, nir_block *block,
                     nir_instr *start_instr)
{
   nir_instr *i = nir_block_first_instr(block);
   while (i && i->type == nir_instr_type_phi)
      i = nir_instr_next(i);
   while (i && i != start_instr) {
      util_dynarray_append(hoist_arr, i);
      i = nir_instr_next(i);
   }
}

static void
register_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                 struct exec_list *le, unsigned nested_loop_depth);

static void
register_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt, nir_cf_node *ne,
                 unsigned nested_loop_depth)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      _mesa_hash_table_insert(ctx->block_t_to_e, bt, be);

      nir_instr *start_t = NULL, *start_e = NULL;
      bool ok = block_match_with_hoist_prefix(
         bt, be, true, nested_loop_depth, ctx->opts, &start_t, &start_e);
      assert(ok);
      (void)ok;

      _mesa_hash_table_insert(ctx->block_start_t, bt, start_t);
      _mesa_hash_table_insert(ctx->block_start_e, be, start_e);

      nir_instr *first_t = nir_block_first_instr(bt);
      nir_instr *first_e = nir_block_first_instr(be);
      if ((first_t && first_t->type == nir_instr_type_phi) ||
          (first_e && first_e->type == nir_instr_type_phi))
         util_dynarray_append(&ctx->phi_blocks, bt);

      if (start_t) {
         collect_hoist_prefix(&ctx->hoist_t, bt, start_t);
         register_block_consts(ctx->const_in_t, bt, start_t);
      } else {
         collect_hoist_prefix(&ctx->hoist_t, bt, NULL);
      }
      if (start_e) {
         collect_hoist_prefix(&ctx->hoist_e, be, start_e);
         register_block_consts(ctx->const_in_e, be, start_e);
      } else {
         collect_hoist_prefix(&ctx->hoist_e, be, NULL);
      }

      nir_instr *it = start_t;
      nir_instr *ie = start_e;
      while (it && ie) {
         register_instr_pair(ctx, it, ie);
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      register_cf_list(ctx, &ift->then_list, &ife->then_list, nested_loop_depth);
      register_cf_list(ctx, &ift->else_list, &ife->else_list, nested_loop_depth);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      ctx->has_loop = true;
      register_cf_list(ctx, &lt->body, &le->body, nested_loop_depth + 1);
      if (nir_loop_has_continue_construct(lt))
         register_cf_list(ctx, &lt->continue_list, &le->continue_list,
                          nested_loop_depth + 1);
      break;
   }
   default:
      UNREACHABLE("invalid cf node");
   }
}

static void
register_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                 struct exec_list *le, unsigned nested_loop_depth)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      register_cf_node(ctx, nt, ne, nested_loop_depth);
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
}

static bool
def_is_opaque_token(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_deref)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;
   default:
      return false;
   }
}

static bool
tex_src_requires_opaque_token(nir_tex_src_type st)
{
   switch (st) {
   case nir_tex_src_texture_handle:
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
      return true;
   default:
      return false;
   }
}

static bool
intrinsic_src_requires_opaque_token(const nir_intrinsic_instr *intr,
                                    unsigned src_idx)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_copy_deref:
      return src_idx == 0 || src_idx == 1;
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_format:
   case nir_intrinsic_bindless_image_order:
   case nir_intrinsic_bindless_image_texel_address:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_bindless_image_fragment_mask_load_amd:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_format:
   case nir_intrinsic_image_deref_order:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_deref_fragment_mask_load_amd:
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_generate_intersection:
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_load:
      return src_idx == 0;
   default:
      return false;
   }
}

static unsigned
find_or_add_boundary(struct tail_match_ctx *ctx, enum boundary_kind kind,
                     nir_def *ut, nir_def *ue, bool t_clone_const,
                     bool e_clone_const)
{
   unsigned n = util_dynarray_num_elements(&ctx->boundaries,
                                           struct boundary_pair);
   struct boundary_pair *arr = ctx->boundaries.data;
   for (unsigned i = 0; i < n; i++) {
      if (arr[i].kind == kind && arr[i].t_def == ut && arr[i].e_def == ue)
         return i;
   }

   struct boundary_pair bp = {
      .kind = kind,
      .t_def = ut,
      .e_def = ue,
      .t_clone_const = t_clone_const,
      .e_clone_const = e_clone_const,
      .payload_boundary = { -1, -1 },
      .direct_payload = { NULL, NULL },
      .replacement = NULL,
   };
   util_dynarray_append(&ctx->boundaries, bp);
   if (kind == BOUNDARY_PHI)
      ctx->num_boundary_phis++;
   return n;
}

static bool
block_inside_cf_node(const nir_block *b, const nir_cf_node *target)
{
   for (const nir_cf_node *p = b->cf_node.parent; p; p = p->parent) {
      if (p == target)
         return true;
   }
   return false;
}

/* Given a block `b` that already dominates some instruction inside one of
 * `nif`'s arms after `split_block` (a direct block child of `nif`), check
 * whether `b` dominates `split_block` without requiring shader-wide
 * dominance metadata. Conservatively returns false for blocks nested inside
 * inner CF nodes of `nif` (such as an inner loop header). */
static bool
block_dominates_arm_block(const nir_block *b, const nir_block *split_block,
                          const nir_if *nif)
{
   if (b == split_block)
      return true;
   if (!block_inside_cf_node(b, &nif->cf_node))
      return true;
   if (b->cf_node.parent != &nif->cf_node)
      return false;
   for (nir_cf_node *n = nir_cf_node_prev((nir_cf_node *)&split_block->cf_node);
        n; n = nir_cf_node_prev(n)) {
      if (n == &b->cf_node)
         return true;
   }
   return false;
}

static bool
resolve_payload_boundary(struct tail_match_ctx *ctx, nir_def *ut, nir_def *ue,
                         int *boundary_idx_out, nir_def **direct_def_out)
{
   if (ut->num_components != ue->num_components || ut->bit_size != ue->bit_size)
      return false;

   if (def_is_opaque_token(ut) || def_is_opaque_token(ue))
      return false;

   if (_mesa_hash_table_search(ctx->t_to_e, ut) ||
       _mesa_hash_table_search(ctx->e_to_t, ue) ||
       _mesa_set_search(ctx->const_in_t, ut) ||
       _mesa_set_search(ctx->const_in_e, ue))
      return false;

   if (ut == ue) {
      *boundary_idx_out = -1;
      *direct_def_out = ut;
      return true;
   }

   if (const_values_equal(ut, ue)) {
      if (!block_inside_cf_node(nir_def_instr(ut)->block, &ctx->nif->cf_node)) {
         *boundary_idx_out = -1;
         *direct_def_out = ut;
         return true;
      }
      *boundary_idx_out = (int)find_or_add_boundary(
         ctx, BOUNDARY_EQUAL_CONST, ut, ue, true, false);
      *direct_def_out = NULL;
      return true;
   }

   *boundary_idx_out =
      (int)find_or_add_boundary(ctx, BOUNDARY_PHI, ut, ue, false, false);
   *direct_def_out = NULL;
   return ctx->num_boundary_phis <= TAIL_MERGE_MAX_BOUNDARY_PHIS;
}

static bool
try_add_bindless_boundary(struct tail_match_ctx *ctx, nir_src *src_t,
                          nir_def *ut, nir_def *ue)
{
   nir_intrinsic_instr *it = nir_def_as_intrinsic_or_null(ut);
   nir_intrinsic_instr *ie = nir_def_as_intrinsic_or_null(ue);
   if (!it || !ie || it->intrinsic != ie->intrinsic)
      return false;

   enum boundary_kind kind;
   unsigned num_payloads;
   if (it->intrinsic == nir_intrinsic_bindless_image_agx) {
      kind = BOUNDARY_BINDLESS_IMAGE;
      num_payloads = 1;
   } else if (it->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      kind = BOUNDARY_BINDLESS_SAMPLER;
      num_payloads = 2;
   } else {
      return false;
   }

   const unsigned desc_set = nir_intrinsic_desc_set(it);
   if (desc_set != nir_intrinsic_desc_set(ie))
      return false;

   /* Reuse an existing reconstructed bindless token for the same pair. */
   unsigned n = util_dynarray_num_elements(&ctx->boundaries,
                                           struct boundary_pair);
   struct boundary_pair *arr = ctx->boundaries.data;
   for (unsigned i = 0; i < n; i++) {
      if (arr[i].kind == kind && arr[i].t_def == ut && arr[i].e_def == ue) {
         struct src_rewrite rw = { .src = src_t, .boundary_idx = i };
         util_dynarray_append(&ctx->src_rewrites, rw);
         return true;
      }
   }

   int payload_idx[2] = { -1, -1 };
   nir_def *direct_payload[2] = { NULL, NULL };
   for (unsigned p = 0; p < num_payloads; p++) {
      if (!resolve_payload_boundary(ctx, it->src[p].ssa, ie->src[p].ssa,
                                    &payload_idx[p], &direct_payload[p]))
         return false;
   }

   unsigned idx = util_dynarray_num_elements(&ctx->boundaries,
                                             struct boundary_pair);
   struct boundary_pair bp = {
      .kind = kind,
      .t_def = ut,
      .e_def = ue,
      .desc_set = desc_set,
      .payload_boundary = { payload_idx[0], payload_idx[1] },
      .direct_payload = { direct_payload[0], direct_payload[1] },
      .replacement = NULL,
   };
   util_dynarray_append(&ctx->boundaries, bp);

   struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
   util_dynarray_append(&ctx->src_rewrites, rw);
   return true;
}

static bool
check_src_pair(struct tail_match_ctx *ctx, nir_src *src_t, nir_src *src_e,
               bool require_opaque)
{
   nir_def *ut = src_t->ssa;
   nir_def *ue = src_e->ssa;

   if (ut->num_components != ue->num_components || ut->bit_size != ue->bit_size)
      return false;

   /* Equal compile-time constants need no boundary phi. */
   if (const_values_equal(ut, ue)) {
      if (_mesa_set_search(ctx->const_in_t, ut) ||
          !block_inside_cf_node(nir_def_instr(ut)->block, &ctx->nif->cf_node))
         return true;

      unsigned idx = find_or_add_boundary(ctx, BOUNDARY_EQUAL_CONST, ut, ue,
                                          true, false);
      struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
      util_dynarray_append(&ctx->src_rewrites, rw);
      return true;
   }

   struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, ut);
   struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ue);
   if (et || ee) {
      if (!et || !ee)
         return false;
      return et->data == ue && ee->data == ut;
   }

   if (ut == ue)
      return true;

   /* Opaque tokens (derefs, bindless_image_agx, bindless_sampler_agx,
    * barycentrics, Vulkan resource descriptors) are never legal phi inputs.
    * For matching same-heap bindless_image_agx / bindless_sampler_agx pairs,
    * phi their integer payloads and recreate the opaque token in after_if;
    * otherwise reject this boundary pair. */
   if (def_is_opaque_token(ut) || def_is_opaque_token(ue) || require_opaque)
      return try_add_bindless_boundary(ctx, src_t, ut, ue);

   bool t_in_const = _mesa_set_search(ctx->const_in_t, ut) != NULL;
   bool e_in_const = _mesa_set_search(ctx->const_in_e, ue) != NULL;

   unsigned idx = find_or_add_boundary(ctx, BOUNDARY_PHI, ut, ue, t_in_const,
                                       e_in_const);
   if (ctx->num_boundary_phis > TAIL_MERGE_MAX_BOUNDARY_PHIS)
      return false;

   struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
   util_dynarray_append(&ctx->src_rewrites, rw);
   return true;
}

static bool
alu_src_must_preserve_const(nir_op op, unsigned s)
{
   switch (op) {
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_extr_agx:
      return s == 3;
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
   case nir_op_ubfe:
   case nir_op_ibfe:
      return s == 2;
   case nir_op_bittest_select_agx3:
   case nir_op_extract_u8:
   case nir_op_extract_i8:
   case nir_op_extract_u16:
   case nir_op_extract_i16:
   case nir_op_insert_u8:
   case nir_op_insert_u16:
   case nir_op_bounds_agx:
   case nir_op_bounds_lt_agx:
      return s == 1;
   default:
      return false;
   }
}

static bool
verify_instr_pair(struct tail_match_ctx *ctx, nir_instr *it, nir_instr *ie)
{
   switch (it->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *at = nir_instr_as_alu(it);
      nir_alu_instr *ae = nir_instr_as_alu(ie);
      unsigned num_inputs = nir_op_infos[at->op].num_inputs;
      for (unsigned i = 0; i < num_inputs; i++) {
         if (alu_src_must_preserve_const(at->op, i)) {
            nir_def *ut = at->src[i].src.ssa;
            nir_def *ue = ae->src[i].src.ssa;
            if ((nir_def_instr(ut)->type == nir_instr_type_load_const ||
                 nir_def_instr(ue)->type == nir_instr_type_load_const) &&
                !const_values_equal(ut, ue))
               return false;
         }
         if (!check_src_pair(ctx, &at->src[i].src, &ae->src[i].src, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intrt = nir_instr_as_intrinsic(it);
      nir_intrinsic_instr *intre = nir_instr_as_intrinsic(ie);
      unsigned num_srcs = nir_intrinsic_infos[intrt->intrinsic].num_srcs;
      for (unsigned i = 0; i < num_srcs; i++) {
         bool req = intrinsic_src_requires_opaque_token(intrt, i);
         if (!check_src_pair(ctx, &intrt->src[i], &intre->src[i], req))
            return false;
      }
      return true;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tt = nir_instr_as_tex(it);
      nir_tex_instr *te = nir_instr_as_tex(ie);
      /* agx_nir_lower_texture encodes constant vs runtime offsets into
       * nir_tex_src_backend2 with incompatible layouts (nibble-packed SMP
       * immediate vs unpacked ivec2 / bank-6 word / gather 2x16), and skips
       * bank-6 LOD/bias packing when lod/bias is constant alongside a runtime
       * backend2. Never turn these compile-time constants into boundary phis. */
      const int b2_idx = nir_tex_instr_src_index(tt, nir_tex_src_backend2);
      const bool has_runtime_backend2 =
         b2_idx >= 0 &&
         (nir_def_instr(tt->src[b2_idx].src.ssa)->type !=
             nir_instr_type_load_const ||
          nir_def_instr(te->src[b2_idx].src.ssa)->type !=
             nir_instr_type_load_const);
      for (unsigned i = 0; i < tt->num_srcs; i++) {
         nir_tex_src_type st = tt->src[i].src_type;
         if (st == nir_tex_src_backend2 || st == nir_tex_src_offset ||
             (has_runtime_backend2 &&
              (st == nir_tex_src_lod || st == nir_tex_src_bias))) {
            nir_def *ut = tt->src[i].src.ssa;
            nir_def *ue = te->src[i].src.ssa;
            if ((nir_def_instr(ut)->type == nir_instr_type_load_const ||
                 nir_def_instr(ue)->type == nir_instr_type_load_const) &&
                !const_values_equal(ut, ue))
               return false;
         }
         bool req = tex_src_requires_opaque_token(st);
         if (!check_src_pair(ctx, &tt->src[i].src, &te->src[i].src, req))
            return false;
      }
      return true;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *dt = nir_instr_as_deref(it);
      nir_deref_instr *de = nir_instr_as_deref(ie);
      if (dt->deref_type == nir_deref_type_var)
         return true;
      if (!check_src_pair(ctx, &dt->parent, &de->parent, true))
         return false;
      if (dt->deref_type == nir_deref_type_array ||
          dt->deref_type == nir_deref_type_ptr_as_array) {
         /* Keep direct variable array indices direct: turning differing
          * constant indices into arr[phi(c0, c1)] forces later indirect-deref
          * lowering to expand the entire array into an if-else tree. */
         if (nir_deref_mode_may_be(dt, nir_var_shader_in | nir_var_shader_out |
                                          nir_var_function_temp |
                                          nir_var_shader_temp)) {
            nir_def *ut = dt->arr.index.ssa;
            nir_def *ue = de->arr.index.ssa;
            if ((nir_def_instr(ut)->type == nir_instr_type_load_const ||
                 nir_def_instr(ue)->type == nir_instr_type_load_const) &&
                !const_values_equal(ut, ue))
               return false;
         }
         if (!check_src_pair(ctx, &dt->arr.index, &de->arr.index, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_phi: {
      nir_phi_instr *pt = nir_instr_as_phi(it);
      nir_phi_instr *pe = nir_instr_as_phi(ie);
      nir_foreach_phi_src(st, pt) {
         struct hash_entry *be_ent =
            _mesa_hash_table_search(ctx->block_t_to_e, st->pred);
         if (!be_ent)
            return false;
         nir_block *e_pred = be_ent->data;
         nir_phi_src *se = nir_phi_get_src_from_block(pe, e_pred);
         if (!se)
            return false;
         if (!check_src_pair(ctx, &st->src, &se->src, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_undef:
   case nir_instr_type_jump:
      return true;

   default:
      return false;
   }
}

static bool
verify_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
               struct exec_list *le);

static bool
try_pair_phi_defs(struct tail_match_ctx *ctx, nir_def *ut, nir_def *ue)
{
   nir_instr *it = nir_def_instr(ut);
   nir_instr *ie = nir_def_instr(ue);
   if (it->type != nir_instr_type_phi || ie->type != nir_instr_type_phi)
      return true;
   /* Phis in the split block itself remain in then_prefix / else_prefix and
    * are external boundary inputs, NOT internal suffix phis. */
   if (it->block == ctx->split_t_block || ie->block == ctx->split_e_block)
      return true;
   struct hash_entry *be_ent =
      _mesa_hash_table_search(ctx->block_t_to_e, it->block);
   if (!be_ent || be_ent->data != ie->block)
      return true;

   struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, ut);
   struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ue);
   if (et || ee)
      return et && ee && et->data == ue && ee->data == ut;

   nir_phi_instr *pt = nir_instr_as_phi(it);
   nir_phi_instr *pe = nir_instr_as_phi(ie);
   if (pt->def.num_components != pe->def.num_components ||
       pt->def.bit_size != pe->def.bit_size ||
       exec_list_length(&pt->srcs) != exec_list_length(&pe->srcs))
      return false;

   _mesa_hash_table_insert(ctx->t_to_e, ut, ue);
   _mesa_hash_table_insert(ctx->e_to_t, ue, ut);
   return true;
}

static bool
infer_phi_pairs_from_instr(struct tail_match_ctx *ctx, nir_instr *it,
                           nir_instr *ie)
{
   switch (it->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *at = nir_instr_as_alu(it);
      nir_alu_instr *ae = nir_instr_as_alu(ie);
      unsigned n = nir_op_infos[at->op].num_inputs;
      for (unsigned i = 0; i < n; i++) {
         if (!try_pair_phi_defs(ctx, at->src[i].src.ssa, ae->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intrt = nir_instr_as_intrinsic(it);
      nir_intrinsic_instr *intre = nir_instr_as_intrinsic(ie);
      unsigned n = nir_intrinsic_infos[intrt->intrinsic].num_srcs;
      for (unsigned i = 0; i < n; i++) {
         if (!try_pair_phi_defs(ctx, intrt->src[i].ssa, intre->src[i].ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_tex: {
      nir_tex_instr *tt = nir_instr_as_tex(it);
      nir_tex_instr *te = nir_instr_as_tex(ie);
      for (unsigned i = 0; i < tt->num_srcs; i++) {
         if (!try_pair_phi_defs(ctx, tt->src[i].src.ssa, te->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_deref: {
      nir_deref_instr *dt = nir_instr_as_deref(it);
      nir_deref_instr *de = nir_instr_as_deref(ie);
      if (dt->deref_type == nir_deref_type_var)
         return true;
      if (!try_pair_phi_defs(ctx, dt->parent.ssa, de->parent.ssa))
         return false;
      if (dt->deref_type == nir_deref_type_array ||
          dt->deref_type == nir_deref_type_ptr_as_array) {
         if (!try_pair_phi_defs(ctx, dt->arr.index.ssa, de->arr.index.ssa))
            return false;
      }
      return true;
   }
   default:
      return true;
   }
}

static bool
infer_phi_pairs_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                        struct exec_list *le);

static bool
infer_phi_pairs_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt,
                        nir_cf_node *ne)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      nir_instr *it = _mesa_hash_table_search(ctx->block_start_t, bt)->data;
      nir_instr *ie = _mesa_hash_table_search(ctx->block_start_e, be)->data;
      while (it && ie) {
         if (!infer_phi_pairs_from_instr(ctx, it, ie))
            return false;
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      return true;
   }
   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      if (!try_pair_phi_defs(ctx, ift->condition.ssa, ife->condition.ssa))
         return false;
      return infer_phi_pairs_cf_list(ctx, &ift->then_list, &ife->then_list) &&
             infer_phi_pairs_cf_list(ctx, &ift->else_list, &ife->else_list);
   }
   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      if (!infer_phi_pairs_cf_list(ctx, &lt->body, &le->body))
         return false;
      if (nir_loop_has_continue_construct(lt) &&
          !infer_phi_pairs_cf_list(ctx, &lt->continue_list, &le->continue_list))
         return false;
      return true;
   }
   default:
      return true;
   }
}

static bool
infer_phi_pairs_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                        struct exec_list *le)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      if (!infer_phi_pairs_cf_node(ctx, nt, ne))
         return false;
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
   return true;
}

static bool
pair_remaining_phis(struct tail_match_ctx *ctx, nir_block *then_last,
                    nir_block *else_last, nir_block *after_if)
{
   /* Also infer phi pairs from after_if phis (e.g. a nested if merge phi used
    * directly by an after_if phi!). */
   nir_foreach_phi(phi, after_if) {
      nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
      nir_phi_src *se = nir_phi_get_src_from_block(phi, else_last);
      if (st && se && !try_pair_phi_defs(ctx, st->src.ssa, se->src.ssa))
         return false;
   }

   /* Propagate through phi->phi uses (fixed point). */
   bool changed;
   do {
      changed = false;
      util_dynarray_foreach(&ctx->phi_blocks, nir_block *, bt_ptr) {
         nir_block *bt = *bt_ptr;
         nir_foreach_phi(pt, bt) {
            struct hash_entry *he = _mesa_hash_table_search(ctx->t_to_e, &pt->def);
            if (!he)
               continue;
            nir_phi_instr *pe = nir_instr_as_phi(nir_def_instr((nir_def *)he->data));
            nir_foreach_phi_src(st, pt) {
               struct hash_entry *be_ent =
                  _mesa_hash_table_search(ctx->block_t_to_e, st->pred);
               if (!be_ent)
                  continue;
               nir_phi_src *se = nir_phi_get_src_from_block(pe, be_ent->data);
               if (!se)
                  continue;
               bool had = _mesa_hash_table_search(ctx->t_to_e, st->src.ssa) != NULL;
               if (!try_pair_phi_defs(ctx, st->src.ssa, se->src.ssa))
                  return false;
               if (!had && _mesa_hash_table_search(ctx->t_to_e, st->src.ssa))
                  changed = true;
            }
         }
      }
   } while (changed);

   /* Any still-unpaired (e.g. dead) phis in matched blocks: pair in order by
    * shape so every phi in bt has a partner in be. */
   util_dynarray_foreach(&ctx->phi_blocks, nir_block *, bt_ptr) {
      nir_block *bt = *bt_ptr;
      nir_block *be = _mesa_hash_table_search(ctx->block_t_to_e, bt)->data;
      nir_foreach_phi(pt, bt) {
         if (_mesa_hash_table_search(ctx->t_to_e, &pt->def))
            continue;
         bool matched = false;
         nir_foreach_phi(pe, be) {
            if (_mesa_hash_table_search(ctx->e_to_t, &pe->def))
               continue;
            if (pt->def.num_components == pe->def.num_components &&
                pt->def.bit_size == pe->def.bit_size &&
                exec_list_length(&pt->srcs) == exec_list_length(&pe->srcs)) {
               _mesa_hash_table_insert(ctx->t_to_e, &pt->def, &pe->def);
               _mesa_hash_table_insert(ctx->e_to_t, &pe->def, &pt->def);
               matched = true;
               break;
            }
         }
         if (!matched)
            return false;
      }
   }
   return true;
}

static bool
verify_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt, nir_cf_node *ne)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      nir_foreach_phi(pt, bt) {
         struct hash_entry *he = _mesa_hash_table_search(ctx->t_to_e, &pt->def);
         if (!he)
            return false;
         nir_instr *pe_instr = nir_def_instr((nir_def *)he->data);
         if (pe_instr->type != nir_instr_type_phi || pe_instr->block != be)
            return false;
         if (!verify_instr_pair(ctx, &pt->instr, pe_instr))
            return false;
      }
      nir_instr *it = _mesa_hash_table_search(ctx->block_start_t, bt)->data;
      nir_instr *ie = _mesa_hash_table_search(ctx->block_start_e, be)->data;
      while (it && ie) {
         if (!verify_instr_pair(ctx, it, ie))
            return false;
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      return it == NULL && ie == NULL;
   }

   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      if (!check_src_pair(ctx, &ift->condition, &ife->condition, false))
         return false;
      return verify_cf_list(ctx, &ift->then_list, &ife->then_list) &&
             verify_cf_list(ctx, &ift->else_list, &ife->else_list);
   }

   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      if (!verify_cf_list(ctx, &lt->body, &le->body))
         return false;
      if (nir_loop_has_continue_construct(lt) &&
          !verify_cf_list(ctx, &lt->continue_list, &le->continue_list))
         return false;
      return true;
   }

   default:
      return false;
   }
}

static bool
verify_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
               struct exec_list *le)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      if (!verify_cf_node(ctx, nt, ne))
         return false;
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
   return nt == NULL && ne == NULL;
}

static nir_def *
clone_load_const(nir_shader *shader, nir_cursor cursor, nir_def *const_def)
{
   nir_load_const_instr *orig =
      nir_instr_as_load_const(nir_def_instr(const_def));
   nir_load_const_instr *copy = nir_load_const_instr_create(
      shader, orig->def.num_components, orig->def.bit_size);
   memcpy(copy->value, orig->value,
          orig->def.num_components * sizeof(nir_const_value));
   nir_instr_insert(cursor, &copy->instr);
   return &copy->def;
}

struct hoist_src_check {
   struct set *hoisted_defs;
   struct hash_table *suffix_defs;
   struct set *suffix_consts;
   nir_block *split_block;
   nir_if *nif;
   bool ok;
};

static bool
check_hoist_src_cb(nir_src *src, void *state)
{
   struct hoist_src_check *c = state;
   nir_def *d = src->ssa;
   if (_mesa_set_search(c->hoisted_defs, d))
      return true;
   if (_mesa_hash_table_search(c->suffix_defs, d) ||
       _mesa_set_search(c->suffix_consts, d)) {
      c->ok = false;
      return false;
   }
   if (!block_dominates_arm_block(nir_def_instr(d)->block, c->split_block,
                                  c->nif)) {
      c->ok = false;
      return false;
   }
   return true;
}

static bool
verify_hoist_list(struct util_dynarray *hoist_arr,
                  struct hash_table *suffix_defs, struct set *suffix_consts,
                  nir_block *split_block, nir_if *nif)
{
   if (util_dynarray_num_elements(hoist_arr, nir_instr *) == 0)
      return true;
   struct set *hoisted_defs = _mesa_pointer_set_create(NULL);
   struct hoist_src_check chk = {
      .hoisted_defs = hoisted_defs,
      .suffix_defs = suffix_defs,
      .suffix_consts = suffix_consts,
      .split_block = split_block,
      .nif = nif,
      .ok = true,
   };
   util_dynarray_foreach(hoist_arr, nir_instr *, ip) {
      nir_instr *instr = *ip;
      nir_foreach_src(instr, check_hoist_src_cb, &chk);
      if (!chk.ok)
         break;
      nir_def *def = nir_instr_def(instr);
      if (def)
         _mesa_set_add(hoisted_defs, def);
   }
   _mesa_set_destroy(hoisted_defs, NULL);
   return chk.ok;
}

static bool
verify_suffix_and_after_phis(struct tail_match_ctx *ctx,
                             nir_block *split_t_block,
                             nir_instr *split_t_instr,
                             nir_block *split_e_block,
                             nir_instr *split_e_instr,
                             nir_block *then_last, nir_block *else_last,
                             nir_block *after_if)
{
   _mesa_hash_table_clear(ctx->t_to_e, NULL);
   _mesa_hash_table_clear(ctx->e_to_t, NULL);
   _mesa_hash_table_clear(ctx->block_t_to_e, NULL);
   _mesa_hash_table_clear(ctx->block_start_t, NULL);
   _mesa_hash_table_clear(ctx->block_start_e, NULL);
   _mesa_set_clear(ctx->const_in_t, NULL);
   _mesa_set_clear(ctx->const_in_e, NULL);
   util_dynarray_clear(&ctx->boundaries);
   util_dynarray_clear(&ctx->src_rewrites);
   util_dynarray_clear(&ctx->after_actions);
   util_dynarray_clear(&ctx->phi_blocks);
   util_dynarray_clear(&ctx->hoist_t);
   util_dynarray_clear(&ctx->hoist_e);
   ctx->matched_instrs = 0;
   ctx->num_boundary_phis = 0;
   ctx->has_tex = false;
   ctx->has_loop = false;
   ctx->fail_split_t = NULL;
   ctx->fail_split_e = NULL;

   ctx->split_t_block = split_t_block;
   ctx->split_e_block = split_e_block;

   /* Entry predecessor mapping for any loop immediately following the split
    * block. */
   _mesa_hash_table_insert(ctx->block_t_to_e, split_t_block, split_e_block);

   /* Pass 2a: register defs and blocks in the matched suffix. */
   if (split_t_instr) {
      assert(split_e_instr != NULL);
      register_block_consts(ctx->const_in_t, split_t_block, split_t_instr);
      register_block_consts(ctx->const_in_e, split_e_block, split_e_instr);
      nir_instr *it = split_t_instr;
      nir_instr *ie = split_e_instr;
      while (it && ie) {
         register_instr_pair(ctx, it, ie);
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      if (it || ie)
         return false;
   }

   for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                    *ne = nir_cf_node_next(&split_e_block->cf_node);
        nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
      register_cf_node(ctx, nt, ne, 0);
   }

   /* Verify any hoisted speculatable nested-block prefixes only depend on
    * values dominating split_t_block / split_e_block. */
   if (!verify_hoist_list(&ctx->hoist_t, ctx->t_to_e, ctx->const_in_t,
                          split_t_block, ctx->nif) ||
       !verify_hoist_list(&ctx->hoist_e, ctx->e_to_t, ctx->const_in_e,
                          split_e_block, ctx->nif))
      return false;

   /* Quick profitability gate before full operand check. */
   if (ctx->opts.loop_pair && !ctx->has_loop)
      return false;

   if (ctx->matched_instrs < TAIL_MERGE_MIN_INSTRS &&
       !((ctx->has_loop || ctx->has_tex) &&
         ctx->matched_instrs >= TAIL_MERGE_MIN_LOOP_TEX_INSTRS))
      return false;

   /* Pass 2a.5: pair block phis independent of phi-list ordering. */
   if (util_dynarray_num_elements(&ctx->phi_blocks, nir_block *) > 0) {
      for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                       *ne = nir_cf_node_next(&split_e_block->cf_node);
           nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
         if (!infer_phi_pairs_cf_node(ctx, nt, ne))
            return false;
      }
      if (!pair_remaining_phis(ctx, then_last, else_last, after_if))
         return false;
   }

   /* Pass 2b: verify SSA bijection and collect boundary inputs. */
   if (split_t_instr) {
      nir_instr *it = split_t_instr;
      nir_instr *ie = split_e_instr;
      while (it && ie) {
         if (!verify_instr_pair(ctx, it, ie)) {
            ctx->fail_split_t = it;
            ctx->fail_split_e = ie;
            return false;
         }
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
   }

   for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                    *ne = nir_cf_node_next(&split_e_block->cf_node);
        nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
      if (!verify_cf_node(ctx, nt, ne))
         return false;
   }

   /* Pass 2c: verify after_if phis. */
   nir_foreach_phi(phi, after_if) {
      nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
      nir_phi_src *se = nir_phi_get_src_from_block(phi, else_last);
      if (!st || !se)
         return false;

      nir_def *vt = st->src.ssa;
      nir_def *ve = se->src.ssa;

      if (const_values_equal(vt, ve)) {
         struct after_phi_action act = {
            .phi = phi,
            .kind = AFTER_PHI_REPLACE_WITH_CONST,
            .t_def = vt,
            .e_def = ve,
         };
         util_dynarray_append(&ctx->after_actions, act);
         continue;
      }

      struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, vt);
      struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ve);
      if (et && ee && et->data == ve && ee->data == vt) {
         struct after_phi_action act = {
            .phi = phi,
            .kind = AFTER_PHI_REPLACE_WITH_THEN,
            .t_def = vt,
            .e_def = ve,
         };
         util_dynarray_append(&ctx->after_actions, act);
         continue;
      }

      if (et || ee) {
         /* One side is defined in the suffix and the other is not its
          * matched partner: reject this split point. */
         return false;
      }

      bool t_in_c = _mesa_set_search(ctx->const_in_t, vt) != NULL;
      bool e_in_c = _mesa_set_search(ctx->const_in_e, ve) != NULL;
      struct after_phi_action act = {
         .phi = phi,
         .kind = (t_in_c && e_in_c) ? AFTER_PHI_KEEP_CLONE_BOTH_CONST
                 : t_in_c           ? AFTER_PHI_KEEP_CLONE_THEN_CONST
                 : e_in_c           ? AFTER_PHI_KEEP_CLONE_ELSE_CONST
                                    : AFTER_PHI_KEEP,
         .t_def = vt,
         .e_def = ve,
      };
      util_dynarray_append(&ctx->after_actions, act);
   }

   /* Profitability check with boundary phi count. */
   if (ctx->num_boundary_phis > TAIL_MERGE_MAX_BOUNDARY_PHIS)
      return false;
   if (ctx->matched_instrs < ctx->num_boundary_phis * 2u)
      return false;

   return true;
}

static void
ensure_divergence(nir_function_impl *impl, bool *divergence_valid)
{
   if (*divergence_valid)
      return;
   nir_shader *shader = impl->function->shader;
   if (shader->options) {
      nir_metadata_require(impl, nir_metadata_divergence);
   } else {
      nir_divergence_analysis_impl(impl, 0);
   }
   *divergence_valid = true;
}

static int
intrinsic_non_uniform_resource_src(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_ssbo:
      return 1;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_deref_buffer_address:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_load_heap_descriptor_deref:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_texel_address:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_image_format:
   case nir_intrinsic_image_order:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_deref_format:
   case nir_intrinsic_image_deref_order:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_texel_address:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_bindless_image_format:
   case nir_intrinsic_bindless_image_order:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_heap_texel_address:
   case nir_intrinsic_image_heap_samples_identical:
   case nir_intrinsic_image_heap_format:
   case nir_intrinsic_image_heap_order:
      return 0;
   default:
      return -1;
   }
}

struct div_src_check {
   struct set *div_defs;
   bool found;
};

static bool
check_src_in_div_set_cb(nir_src *src, void *state)
{
   struct div_src_check *c = state;
   if (_mesa_set_search(c->div_defs, src->ssa)) {
      c->found = true;
      return false;
   }
   return true;
}

static bool
mark_block_phis_div(nir_block *block, struct set *div_defs)
{
   bool changed = false;
   nir_foreach_phi(phi, block) {
      if (!_mesa_set_search(div_defs, &phi->def)) {
         _mesa_set_add(div_defs, &phi->def);
         changed = true;
      }
   }
   return changed;
}

static bool
cf_list_has_jump(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return true;
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_jump(&nif->then_list) ||
             cf_list_has_jump(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop:
         /* Jumps inside an inner loop target that inner loop. */
         break;
      default:
         break;
      }
   }
   return false;
}

static bool
propagate_div_cf_list(struct exec_list *list, struct set *div_defs,
                      bool *loop_div_jump_out)
{
   bool changed = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || _mesa_set_search(div_defs, def))
               continue;
            struct div_src_check chk = { .div_defs = div_defs, .found = false };
            nir_foreach_src(instr, check_src_in_div_set_cb, &chk);
            if (chk.found) {
               _mesa_set_add(div_defs, def);
               changed = true;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool cond_div = _mesa_set_search(div_defs, nif->condition.ssa) != NULL;
         changed |= propagate_div_cf_list(&nif->then_list, div_defs,
                                          loop_div_jump_out);
         changed |= propagate_div_cf_list(&nif->else_list, div_defs,
                                          loop_div_jump_out);
         if (cond_div) {
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block)
               changed |= mark_block_phis_div(nir_cf_node_as_block(next), div_defs);
            if (loop_div_jump_out &&
                (cf_list_has_jump(&nif->then_list) ||
                 cf_list_has_jump(&nif->else_list)))
               *loop_div_jump_out = true;
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool inner_div_jump = false;
         changed |= propagate_div_cf_list(&loop->body, div_defs, &inner_div_jump);
         if (nir_loop_has_continue_construct(loop))
            changed |= propagate_div_cf_list(&loop->continue_list, div_defs,
                                             &inner_div_jump);
         if (inner_div_jump) {
            changed |= mark_block_phis_div(nir_loop_first_block(loop), div_defs);
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block)
               changed |= mark_block_phis_div(nir_cf_node_as_block(next), div_defs);
         }
         break;
      }
      default:
         break;
      }
   }
   return changed;
}

static void
apply_non_uniform_flags_cf_list(struct exec_list *list, struct set *div_defs)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; i++) {
                  if (!_mesa_set_search(div_defs, tex->src[i].src.ssa))
                     continue;
                  switch (tex->src[i].src_type) {
                  case nir_tex_src_texture_deref:
                  case nir_tex_src_texture_handle:
                  case nir_tex_src_texture_offset:
                  case nir_tex_src_texture_heap_offset:
                  case nir_tex_src_texture_deref_intrinsic:
                     tex->texture_non_uniform = true;
                     break;
                  case nir_tex_src_sampler_deref:
                  case nir_tex_src_sampler_handle:
                  case nir_tex_src_sampler_offset:
                  case nir_tex_src_sampler_heap_offset:
                  case nir_tex_src_sampler_deref_intrinsic:
                     tex->sampler_non_uniform = true;
                     break;
                  case nir_tex_src_texture_2_deref:
                  case nir_tex_src_texture_2_handle:
                  case nir_tex_src_texture_2_heap_offset:
                     tex->texture_2_non_uniform = true;
                     break;
                  case nir_tex_src_sampler_2_deref:
                  case nir_tex_src_sampler_2_handle:
                  case nir_tex_src_sampler_2_heap_offset:
                     tex->sampler_2_non_uniform = true;
                     break;
                  default:
                     break;
                  }
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_copy_deref ||
                   intr->intrinsic == nir_intrinsic_memcpy_deref) {
                  if (_mesa_set_search(div_defs, intr->src[0].ssa)) {
                     nir_intrinsic_set_dst_access(
                        intr, nir_intrinsic_dst_access(intr) |
                                 ACCESS_NON_UNIFORM);
                  }
                  if (_mesa_set_search(div_defs, intr->src[1].ssa)) {
                     nir_intrinsic_set_src_access(
                        intr, nir_intrinsic_src_access(intr) |
                                 ACCESS_NON_UNIFORM);
                  }
               } else if (nir_intrinsic_has_access(intr)) {
                  int res_src =
                     intrinsic_non_uniform_resource_src(intr->intrinsic);
                  if (res_src >= 0 &&
                      _mesa_set_search(div_defs, intr->src[res_src].ssa)) {
                     nir_intrinsic_set_access(
                        intr, nir_intrinsic_access(intr) | ACCESS_NON_UNIFORM);
                  }
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         apply_non_uniform_flags_cf_list(&nif->then_list, div_defs);
         apply_non_uniform_flags_cf_list(&nif->else_list, div_defs);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         apply_non_uniform_flags_cf_list(&loop->body, div_defs);
         if (nir_loop_has_continue_construct(loop))
            apply_non_uniform_flags_cf_list(&loop->continue_list, div_defs);
         break;
      }
      default:
         break;
      }
   }
}

static bool
propagate_suffix_divergence(struct tail_match_ctx *ctx,
                            nir_cf_list *then_suffix, bool if_divergent)
{
   struct set *div_defs = _mesa_pointer_set_create(NULL);
   struct boundary_pair *bp_arr = ctx->boundaries.data;

   /* Seed with every boundary phi that is divergent across a divergent if
    * (needed for non-uniform resource flags) or newly became divergent
    * compared to the original then-arm value (for cached .divergent bits). */
   util_dynarray_foreach(&ctx->boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_PHI && bp->replacement &&
          (if_divergent || (bp->replacement->divergent && !bp->t_def->divergent)))
         _mesa_set_add(div_defs, bp->replacement);
   }

   /* Reconstructed bindless handles consuming a divergent boundary phi are
    * also divergent. */
   util_dynarray_foreach(&ctx->boundaries, struct boundary_pair, bp) {
      if (bp->kind != BOUNDARY_BINDLESS_IMAGE &&
          bp->kind != BOUNDARY_BINDLESS_SAMPLER)
         continue;
      unsigned num_payloads = bp->kind == BOUNDARY_BINDLESS_SAMPLER ? 2 : 1;
      for (unsigned p = 0; p < num_payloads; p++) {
         int pb = bp->payload_boundary[p];
         if (pb >= 0 && bp_arr[pb].replacement &&
             _mesa_set_search(div_defs, bp_arr[pb].replacement)) {
            _mesa_set_add(div_defs, bp->replacement);
            break;
         }
      }
   }

   bool need_recompute = false;
   if (div_defs->entries > 0) {
      while (propagate_div_cf_list(&then_suffix->list, div_defs, NULL))
         ;
      if (if_divergent)
         apply_non_uniform_flags_cf_list(&then_suffix->list, div_defs);
      set_foreach(div_defs, entry) {
         nir_def *d = (nir_def *)entry->key;
         if (!if_divergent) {
            nir_instr *parent = nir_def_instr(d);
            if (parent->type == nir_instr_type_intrinsic &&
                intrinsic_disallowed(nir_instr_as_intrinsic(parent), true)) {
               need_recompute = true;
               continue;
            }
         }
         d->divergent = true;
      }
   }

   _mesa_set_destroy(div_defs, NULL);
   return need_recompute;
}

static bool
try_tail_merge_if(nir_shader *shader, nir_function_impl *impl, nir_if *nif,
                  bool *divergence_valid, bool loop_pair,
                  nir_block **resume_block_out)
{
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   /* Both arms must fall through cleanly into after_if. */
   if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
      return false;

   if (!block_has_exact_two_preds(after_if, then_last, else_last))
      return false;

   /* Fast pre-check before computing shader-wide divergence: if the arms
    * cannot even begin a suffix match under the most permissive (uniform)
    * rules, skip without forcing nir_divergence_analysis. */
   nir_instr *ti0 = last_non_const_instr(then_last);
   nir_instr *ei0 = last_non_const_instr(else_last);
   if (ti0 && ei0 && ti0->type != nir_instr_type_phi &&
       ei0->type != nir_instr_type_phi) {
      if (!instrs_structurally_equal(ti0, ei0, false, 0, false))
         return false;
   } else {
      const bool tb_done = !ti0 || ti0->type == nir_instr_type_phi;
      const bool eb_done = !ei0 || ei0->type == nir_instr_type_phi;
      if (!tb_done || !eb_done ||
          !nir_cf_node_prev(&then_last->cf_node) ||
          !nir_cf_node_prev(&else_last->cf_node))
         return false;
   }

   ensure_divergence(impl, divergence_valid);
   const struct match_options opts = {
      .divergent = nif->condition.ssa->divergent,
      .loop_pair = loop_pair,
   };

   /* Phase 1: walk backwards from the ends of then_list and else_list to find
    * the maximal structurally matching suffix. */
   nir_block *split_t_block = then_last;
   nir_instr *split_t_instr = NULL;
   nir_block *split_e_block = else_last;
   nir_instr *split_e_instr = NULL;

   nir_cf_node *tn = &then_last->cf_node;
   nir_cf_node *en = &else_last->cf_node;

   while (tn && en) {
      assert(tn->type == nir_cf_node_block && en->type == nir_cf_node_block);
      nir_block *tb = nir_cf_node_as_block(tn);
      nir_block *eb = nir_cf_node_as_block(en);

      nir_instr *ti = last_non_const_instr(tb);
      nir_instr *ei = last_non_const_instr(eb);

      while (ti && ei &&
             ti->type != nir_instr_type_phi &&
             ei->type != nir_instr_type_phi &&
             instrs_structurally_equal(ti, ei, false, 0, opts.divergent)) {
         split_t_block = tb;
         split_t_instr = ti;
         split_e_block = eb;
         split_e_instr = ei;
         ti = prev_non_const_instr(ti);
         ei = prev_non_const_instr(ei);
      }

      /* If either block still has unmatched non-phi instructions before the
       * split point, we cannot extend backwards across the preceding CF node. */
      const bool tb_done = !ti || ti->type == nir_instr_type_phi;
      const bool eb_done = !ei || ei->type == nir_instr_type_phi;
      if (!tb_done || !eb_done)
         break;

      nir_cf_node *t_prev = nir_cf_node_prev(tn);
      nir_cf_node *e_prev = nir_cf_node_prev(en);
      if (!t_prev || !e_prev)
         break;

      /* To pull t_prev/e_prev into the suffix, any phis at the start of tb/eb
       * (which merge t_prev/e_prev) must also match structurally. */
      if (!block_phis_structurally_equal(tb, eb))
         break;

      if (!cf_nodes_structurally_equal(t_prev, e_prev, 0, opts))
         break;

      /* In NIR, the node preceding an if or loop is always a block. */
      nir_cf_node *t_before = nir_cf_node_prev(t_prev);
      nir_cf_node *e_before = nir_cf_node_prev(e_prev);
      if (!t_before || !e_before ||
          t_before->type != nir_cf_node_block ||
          e_before->type != nir_cf_node_block)
         break;

      if (nir_block_ends_in_jump(nir_cf_node_as_block(t_before)) ||
          nir_block_ends_in_jump(nir_cf_node_as_block(e_before)))
         break;

      split_t_block = nir_cf_node_as_block(t_before);
      split_t_instr = NULL;
      split_e_block = nir_cf_node_as_block(e_before);
      split_e_instr = NULL;

      tn = t_before;
      en = e_before;
   }

   /* Nothing matched at all. */
   if (split_t_block == then_last && split_t_instr == NULL)
      return false;

   struct tail_match_ctx ctx = {
      .shader = shader,
      .nif = nif,
      .before_if = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node)),
      .opts = opts,
      .t_to_e = _mesa_pointer_hash_table_create(NULL),
      .e_to_t = _mesa_pointer_hash_table_create(NULL),
      .block_t_to_e = _mesa_pointer_hash_table_create(NULL),
      .block_start_t = _mesa_pointer_hash_table_create(NULL),
      .block_start_e = _mesa_pointer_hash_table_create(NULL),
      .const_in_t = _mesa_pointer_set_create(NULL),
      .const_in_e = _mesa_pointer_set_create(NULL),
   };
   util_dynarray_init(&ctx.boundaries, NULL);
   util_dynarray_init(&ctx.src_rewrites, NULL);
   util_dynarray_init(&ctx.after_actions, NULL);
   util_dynarray_init(&ctx.phi_blocks, NULL);
   util_dynarray_init(&ctx.hoist_t, NULL);
   util_dynarray_init(&ctx.hoist_e, NULL);

   bool valid = false;
   for (unsigned attempt = 0; attempt < TAIL_MERGE_MAX_RETRIES; attempt++) {
      if (split_t_block == then_last && split_t_instr == NULL)
         break;

      if (verify_suffix_and_after_phis(&ctx, split_t_block, split_t_instr,
                                       split_e_block, split_e_instr,
                                       then_last, else_last, after_if)) {
         valid = true;
         break;
      }

      /* If verification failed on an instruction in the split block, advance
       * the split point past that instruction and retry. */
      if (ctx.fail_split_t && ctx.fail_split_e) {
         split_t_instr = next_non_const_instr(ctx.fail_split_t);
         split_e_instr = next_non_const_instr(ctx.fail_split_e);
         continue;
      }

      /* Otherwise, if there are trailing CF nodes after split_t_block, try
       * dropping the partial split block (or advancing past the next CF node). */
      if (split_t_instr) {
         split_t_instr = NULL;
         split_e_instr = NULL;
         continue;
      }

      nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node);
      nir_cf_node *ne = nir_cf_node_next(&split_e_block->cf_node);
      if (!nt || !ne)
         break;
      nir_cf_node *nt_after = nir_cf_node_next(nt);
      nir_cf_node *ne_after = nir_cf_node_next(ne);
      if (!nt_after || !ne_after ||
          nt_after->type != nir_cf_node_block ||
          ne_after->type != nir_cf_node_block)
         break;
      split_t_block = nir_cf_node_as_block(nt_after);
      split_e_block = nir_cf_node_as_block(ne_after);
      /* Start at first non-phi, non-const instruction of the block after the
       * skipped CF node so its phis remain attached to that CF node. */
      nir_instr *ti = first_non_const_instr(split_t_block);
      nir_instr *ei = first_non_const_instr(split_e_block);
      while (ti && ti->type == nir_instr_type_phi)
         ti = next_non_const_instr(ti);
      while (ei && ei->type == nir_instr_type_phi)
         ei = next_non_const_instr(ei);
      split_t_instr = ti;
      split_e_instr = ei;
      if ((split_t_instr == NULL) != (split_e_instr == NULL))
         break;
   }

   if (!valid) {
      _mesa_hash_table_destroy(ctx.t_to_e, NULL);
      _mesa_hash_table_destroy(ctx.e_to_t, NULL);
      _mesa_hash_table_destroy(ctx.block_t_to_e, NULL);
      _mesa_hash_table_destroy(ctx.block_start_t, NULL);
      _mesa_hash_table_destroy(ctx.block_start_e, NULL);
      _mesa_set_destroy(ctx.const_in_t, NULL);
      _mesa_set_destroy(ctx.const_in_e, NULL);
      util_dynarray_fini(&ctx.boundaries);
      util_dynarray_fini(&ctx.src_rewrites);
      util_dynarray_fini(&ctx.after_actions);
      util_dynarray_fini(&ctx.phi_blocks);
      util_dynarray_fini(&ctx.hoist_t);
      util_dynarray_fini(&ctx.hoist_e);
      return false;
   }

   /* Step 1: resolve after_if phis before extracting/deleting CF. */
   nir_cursor before_if_cursor = nir_before_cf_node(&nif->cf_node);
   util_dynarray_foreach(&ctx.after_actions, struct after_phi_action, act) {
      act->old_divergent = act->phi->def.divergent;
      act->had_uses = !nir_def_is_unused(&act->phi->def);
      switch (act->kind) {
      case AFTER_PHI_REPLACE_WITH_THEN:
         nir_def_rewrite_uses(&act->phi->def, act->t_def);
         nir_instr_remove(&act->phi->instr);
         break;
      case AFTER_PHI_REPLACE_WITH_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->t_def);
         c->divergent = false;
         nir_def_rewrite_uses(&act->phi->def, c);
         nir_instr_remove(&act->phi->instr);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_THEN_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->t_def);
         c->divergent = false;
         nir_phi_src *st = nir_phi_get_src_from_block(act->phi, then_last);
         nir_src_rewrite(&st->src, c);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_ELSE_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->e_def);
         c->divergent = false;
         nir_phi_src *se = nir_phi_get_src_from_block(act->phi, else_last);
         nir_src_rewrite(&se->src, c);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_BOTH_CONST: {
         nir_def *ct = clone_load_const(shader, before_if_cursor, act->t_def);
         nir_def *ce = clone_load_const(shader, before_if_cursor, act->e_def);
         ct->divergent = false;
         ce->divergent = false;
         nir_phi_src *st = nir_phi_get_src_from_block(act->phi, then_last);
         nir_phi_src *se = nir_phi_get_src_from_block(act->phi, else_last);
         nir_src_rewrite(&st->src, ct);
         nir_src_rewrite(&se->src, ce);
         break;
      }
      case AFTER_PHI_KEEP:
         break;
      }
   }

   /* Step 2: clone any boundary constants that live inside the suffixes before
    * we extract/delete the suffixes. */
   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_EQUAL_CONST) {
         bp->replacement = clone_load_const(shader, before_if_cursor, bp->t_def);
         bp->replacement->divergent = false;
      } else if (bp->kind == BOUNDARY_PHI) {
         if (bp->t_clone_const) {
            bp->t_def = clone_load_const(shader, before_if_cursor, bp->t_def);
            bp->t_def->divergent = false;
         }
         if (bp->e_clone_const) {
            bp->e_def = clone_load_const(shader, before_if_cursor, bp->e_def);
            bp->e_def->divergent = false;
         }
      }
   }

   /* Step 2.5: hoist any matched speculatable nested-block prefixes to the end
    * of then_prefix / else_prefix before extracting/deleting the suffixes. */
   nir_cursor then_begin = split_t_instr ? nir_before_instr(split_t_instr)
                                         : nir_after_block(split_t_block);
   nir_cursor else_begin = split_e_instr ? nir_before_instr(split_e_instr)
                                         : nir_after_block(split_e_block);

   util_dynarray_foreach(&ctx.hoist_t, nir_instr *, ip) {
      nir_instr_move(then_begin, *ip);
   }
   util_dynarray_foreach(&ctx.hoist_e, nir_instr *, ip) {
      nir_instr_move(else_begin, *ip);
   }

   /* Step 3: extract then_suffix and delete else_suffix. */
   nir_cf_list then_suffix;
   nir_cf_extract(&then_suffix, then_begin, nir_after_block(then_last));

   nir_cf_list else_suffix;
   nir_cf_extract(&else_suffix, else_begin, nir_after_block(else_last));
   nir_cf_delete(&else_suffix);

   /* Step 4: insert boundary phis and reconstructed bindless handle tokens at
    * after_if, then rewrite uses in then_suffix. */
   nir_block *new_then_last = nir_if_last_then_block(nif);
   nir_block *new_else_last = nir_if_last_else_block(nif);

   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind != BOUNDARY_PHI)
         continue;
      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def, bp->t_def->num_components,
                   bp->t_def->bit_size);
      phi->def.divergent = opts.divergent || bp->t_def->divergent ||
                           bp->e_def->divergent;
      nir_phi_instr_add_src(phi, new_then_last, bp->t_def);
      nir_phi_instr_add_src(phi, new_else_last, bp->e_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);
      bp->replacement = &phi->def;
   }

   nir_cursor reinsert_cursor = nir_after_phis(after_if);
   struct boundary_pair *bp_arr = ctx.boundaries.data;
   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_BINDLESS_IMAGE) {
         nir_builder b = nir_builder_at(reinsert_cursor);
         nir_def *p0 = bp->payload_boundary[0] >= 0
                          ? bp_arr[bp->payload_boundary[0]].replacement
                          : bp->direct_payload[0];
         bp->replacement =
            nir_bindless_image_agx(&b, p0, .desc_set = bp->desc_set);
         bp->replacement->divergent = p0->divergent;
         reinsert_cursor = nir_after_instr(nir_def_instr(bp->replacement));
      } else if (bp->kind == BOUNDARY_BINDLESS_SAMPLER) {
         nir_builder b = nir_builder_at(reinsert_cursor);
         nir_def *p0 = bp->payload_boundary[0] >= 0
                          ? bp_arr[bp->payload_boundary[0]].replacement
                          : bp->direct_payload[0];
         nir_def *p1 = bp->payload_boundary[1] >= 0
                          ? bp_arr[bp->payload_boundary[1]].replacement
                          : bp->direct_payload[1];
         bp->replacement =
            nir_bindless_sampler_agx(&b, p0, p1, .desc_set = bp->desc_set);
         bp->replacement->divergent = p0->divergent || p1->divergent;
         reinsert_cursor = nir_after_instr(nir_def_instr(bp->replacement));
      }
   }

   util_dynarray_foreach(&ctx.src_rewrites, struct src_rewrite, rw) {
      nir_src_rewrite(rw->src, bp_arr[rw->boundary_idx].replacement);
   }

   /* Propagate boundary-phi divergence through then_suffix (and mark
    * non-uniform descriptor/resource handles when sinking across a divergent
    * if). Within this pass, only nif->condition.ssa->divergent is consulted
    * (nothing reads block->divergent, loop_invariant, or nir_src_is_divergent),
    * and any def escaping the suffix does so solely through ctx.after_actions.
    * Keep cached shader-wide divergence valid unless an escaping after-if phi
    * changed its divergence bit or (defensively) the suffix contains an outer
    * jump. */
   bool divergence_changed =
      propagate_suffix_divergence(&ctx, &then_suffix, opts.divergent);
   if (opts.divergent && split_t_block != then_last &&
       cf_list_has_jump(&then_suffix.list))
      divergence_changed = true;
   util_dynarray_foreach(&ctx.after_actions, struct after_phi_action, act) {
      if (!act->had_uses)
         continue;
      if (act->kind == AFTER_PHI_REPLACE_WITH_THEN &&
          act->t_def->divergent != act->old_divergent)
         divergence_changed = true;
      else if (act->kind == AFTER_PHI_REPLACE_WITH_CONST && act->old_divergent)
         divergence_changed = true;
   }

   /* Step 5: reinsert then_suffix right after after_if's phis and any
    * reconstructed bindless handle tokens. */
   nir_cursor end_cursor = nir_cf_reinsert(&then_suffix, reinsert_cursor);
   if (resume_block_out)
      *resume_block_out = nir_cursor_current_block(end_cursor);

   /* Invalidate block indices and dominance immediately after every merge so
    * subsequent merges recompute fresh dominance for split/moved blocks.
    * Only invalidate divergence when this merge could change an SSA def's
    * divergence bit (e.g. a boundary phi turning a uniform def divergent, a
    * collapsed after-if phi turning uniform, or moving nested CF out of a
    * divergent if); straight-line merges preserving divergence bits keep
    * cached divergence valid within this pass. */
   nir_progress(true, impl, nir_metadata_none);
   if (divergence_changed)
      *divergence_valid = false;

   _mesa_hash_table_destroy(ctx.t_to_e, NULL);
   _mesa_hash_table_destroy(ctx.e_to_t, NULL);
   _mesa_hash_table_destroy(ctx.block_t_to_e, NULL);
   _mesa_hash_table_destroy(ctx.block_start_t, NULL);
   _mesa_hash_table_destroy(ctx.block_start_e, NULL);
   _mesa_set_destroy(ctx.const_in_t, NULL);
   _mesa_set_destroy(ctx.const_in_e, NULL);
   util_dynarray_fini(&ctx.boundaries);
   util_dynarray_fini(&ctx.src_rewrites);
   util_dynarray_fini(&ctx.after_actions);
   util_dynarray_fini(&ctx.phi_blocks);
   util_dynarray_fini(&ctx.hoist_t);
   util_dynarray_fini(&ctx.hoist_e);

   return true;
}

#define TAIL_DAG_MAX_PAIRS   192u
#define TAIL_DAG_MIN_MATCHED 6u

struct tail_dag_pair {
   nir_alu_instr *t;
   nir_alu_instr *e;
   bool swap_e;
   bool alive;
   uint8_t visit;
};

static bool
dag_alu_pair_match_dir(const nir_alu_instr *at, const nir_alu_instr *ae,
                       bool swap_e)
{
   if (at->op != ae->op || at->fp_math_ctrl != ae->fp_math_ctrl ||
       at->no_signed_wrap != ae->no_signed_wrap ||
       at->no_unsigned_wrap != ae->no_unsigned_wrap ||
       at->def.num_components != ae->def.num_components ||
       at->def.bit_size != ae->def.bit_size)
      return false;

   const unsigned num_inputs = nir_op_infos[at->op].num_inputs;
   if (swap_e &&
       (num_inputs != 2 || !(nir_op_infos[at->op].algebraic_properties &
                             NIR_OP_IS_2SRC_COMMUTATIVE)))
      return false;

   for (unsigned i = 0; i < num_inputs; i++) {
      const unsigned ei = swap_e ? (1u - i) : i;
      nir_def *st = at->src[i].src.ssa;
      nir_def *se = ae->src[ei].src.ssa;
      if (st->num_components != se->num_components ||
          st->bit_size != se->bit_size)
         return false;

      const unsigned comps = nir_ssa_alu_instr_src_components(at, i);
      if (comps != nir_ssa_alu_instr_src_components(ae, ei))
         return false;
      for (unsigned c = 0; c < comps; c++) {
         if (at->src[i].swizzle[c] != ae->src[ei].swizzle[c])
            return false;
      }

      if (alu_src_must_preserve_const(at->op, i) && !const_values_equal(st, se))
         return false;
   }

   return true;
}

static unsigned
dag_score_src_pair(nir_def *st, nir_def *se, nir_block *then_last,
                   nir_block *else_last, struct hash_table *t_to_idx,
                   struct tail_dag_pair *pairs)
{
   if (st == se || const_values_equal(st, se))
      return 1;
   nir_instr *it = nir_def_instr(st);
   nir_instr *ie = nir_def_instr(se);
   if (it->block == then_last && ie->block == else_last &&
       it->type == nir_instr_type_alu && ie->type == nir_instr_type_alu) {
      struct hash_entry *he = _mesa_hash_table_search(t_to_idx, it);
      if (he) {
         unsigned idx = (unsigned)(uintptr_t)he->data - 1u;
         if (pairs[idx].e == nir_instr_as_alu(ie))
            return 4;
      }
      if (nir_instr_as_alu(it)->op == nir_instr_as_alu(ie)->op)
         return 2;
   }
   return 0;
}

static bool
dag_match_alu_pair(nir_alu_instr *at, nir_alu_instr *ae, nir_block *then_last,
                   nir_block *else_last, struct hash_table *t_to_idx,
                   struct tail_dag_pair *pairs, bool *swap_e_out)
{
   bool direct_ok = dag_alu_pair_match_dir(at, ae, false);
   bool swap_ok = dag_alu_pair_match_dir(at, ae, true);
   if (!direct_ok && !swap_ok)
      return false;

   if (direct_ok && swap_ok) {
      unsigned direct_score =
         dag_score_src_pair(at->src[0].src.ssa, ae->src[0].src.ssa, then_last,
                            else_last, t_to_idx, pairs) +
         dag_score_src_pair(at->src[1].src.ssa, ae->src[1].src.ssa, then_last,
                            else_last, t_to_idx, pairs);
      unsigned swap_score =
         dag_score_src_pair(at->src[0].src.ssa, ae->src[1].src.ssa, then_last,
                            else_last, t_to_idx, pairs) +
         dag_score_src_pair(at->src[1].src.ssa, ae->src[0].src.ssa, then_last,
                            else_last, t_to_idx, pairs);
      *swap_e_out = swap_score > direct_score;
   } else {
      *swap_e_out = swap_ok;
   }

   return true;
}

static bool
dag_uses_stay_in_cone(nir_def *def, nir_def *partner_def, nir_block *own_block,
                      nir_block *other_block, nir_block *after_if,
                      struct hash_table *own_to_idx,
                      const struct tail_dag_pair *pairs)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *u = nir_src_use_instr(use);
      if (u->block == after_if && u->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(u);
         nir_phi_src *s_own = nir_phi_get_src_from_block(phi, own_block);
         nir_phi_src *s_other = nir_phi_get_src_from_block(phi, other_block);
         if (!s_own || !s_other || s_own->src.ssa != def ||
             s_other->src.ssa != partner_def)
            return false;
         continue;
      }

      if (u->block == own_block && u->type == nir_instr_type_alu) {
         struct hash_entry *he = _mesa_hash_table_search(own_to_idx, u);
         if (he) {
            unsigned idx = (unsigned)(uintptr_t)he->data - 1u;
            if (pairs[idx].alive)
               continue;
         }
      }

      return false;
   }

   return true;
}

static bool
dag_topo_visit(unsigned idx, struct tail_dag_pair *pairs,
               struct hash_table *t_to_idx, unsigned *order,
               unsigned *order_len)
{
   if (pairs[idx].visit == 2)
      return true;
   if (pairs[idx].visit == 1)
      return false;

   pairs[idx].visit = 1;
   nir_alu_instr *at = pairs[idx].t;
   const unsigned num_inputs = nir_op_infos[at->op].num_inputs;
   for (unsigned i = 0; i < num_inputs; i++) {
      nir_instr *si = nir_def_instr(at->src[i].src.ssa);
      struct hash_entry *he = _mesa_hash_table_search(t_to_idx, si);
      if (!he)
         continue;
      unsigned child = (unsigned)(uintptr_t)he->data - 1u;
      if (!pairs[child].alive)
         continue;
      if (!dag_topo_visit(child, pairs, t_to_idx, order, order_len))
         return false;
   }

   pairs[idx].visit = 2;
   order[(*order_len)++] = idx;
   return true;
}

static bool
op_is_assoc_comm_int(nir_op op)
{
   return op == nir_op_ior || op == nir_op_iand || op == nir_op_ixor ||
          op == nir_op_iadd;
}

static unsigned
dag_deep_leaf_score(nir_def *st, nir_def *se, nir_block *then_last,
                    nir_block *else_last)
{
   if (st == se || const_values_equal(st, se))
      return 2;
   nir_instr *it = nir_def_instr(st);
   nir_instr *ie = nir_def_instr(se);
   if (it->block != then_last || ie->block != else_last ||
       it->type != nir_instr_type_alu || ie->type != nir_instr_type_alu)
      return 0;
   nir_alu_instr *at = nir_instr_as_alu(it);
   nir_alu_instr *ae = nir_instr_as_alu(ie);
   if (at->op != ae->op || at->def.bit_size != ae->def.bit_size ||
       at->def.num_components != ae->def.num_components)
      return 0;

   unsigned score = 4;
   unsigned n = nir_op_infos[at->op].num_inputs;
   for (unsigned i = 0; i < n; i++) {
      nir_def *cst = at->src[i].src.ssa;
      nir_def *cse = ae->src[i].src.ssa;
      if (cst == cse || const_values_equal(cst, cse)) {
         score += 2;
      } else {
         nir_instr *cit = nir_def_instr(cst);
         nir_instr *cie = nir_def_instr(cse);
         if (cit->block == then_last && cie->block == else_last &&
             cit->type == nir_instr_type_alu &&
             cie->type == nir_instr_type_alu &&
             nir_instr_as_alu(cit)->op == nir_instr_as_alu(cie)->op)
            score += 4;
      }
   }
   return score;
}

static nir_instr *
block_last_sink_barrier(const nir_block *blk)
{
   nir_foreach_instr_reverse(instr, blk) {
      if (instr->type == nir_instr_type_jump ||
          instr->type == nir_instr_type_call)
         return instr;
      if (instr->type == nir_instr_type_intrinsic &&
          intrinsic_disallowed(nir_instr_as_intrinsic(instr), true))
         return instr;
   }
   return NULL;
}

static inline bool
dag_instr_allowed(const nir_instr *instr, const nir_block *blk,
                  const struct set *allowed)
{
   return instr->block == blk &&
          (!allowed || _mesa_set_search(allowed, instr) != NULL);
}

enum tail_dag_undo_kind {
   TAIL_DAG_UNDO_MOVE,
   TAIL_DAG_UNDO_SWAP,
   TAIL_DAG_UNDO_REASSOC,
};

struct tail_dag_undo {
   enum tail_dag_undo_kind kind;
   union {
      struct {
         nir_block *blk;
         nir_instr *instr;
         nir_instr *prev; /* NULL => nir_before_block */
      } move;
      struct {
         nir_alu_instr *alu;
      } swap;
      struct {
         nir_block *blk;
         nir_alu_instr *ae;
         nir_alu_instr *ae_in;
         nir_instr *ae_in_prev; /* NULL => nir_before_block */
         nir_def *ae_in_s0;
         nir_def *ae_in_s1;
         nir_def *ae_s0;
         nir_def *ae_s1;
         uint8_t ae_in_sw0;
         uint8_t ae_in_sw1;
         uint8_t ae_sw0;
         uint8_t ae_sw1;
         bool ae_in_divergent;
      } reassoc;
   };
};

static void
tail_dag_undo_rollback(struct util_dynarray *undo, unsigned mark)
{
   unsigned n = util_dynarray_num_elements(undo, struct tail_dag_undo);
   struct tail_dag_undo *arr = undo->data;
   for (unsigned i = n; i-- > mark;) {
      struct tail_dag_undo *u = &arr[i];
      switch (u->kind) {
      case TAIL_DAG_UNDO_MOVE:
         nir_instr_move(u->move.prev ? nir_after_instr(u->move.prev)
                                     : nir_before_block(u->move.blk),
                        u->move.instr);
         break;
      case TAIL_DAG_UNDO_SWAP: {
         nir_alu_instr *alu = u->swap.alu;
         nir_def *d0 = alu->src[0].src.ssa;
         nir_def *d1 = alu->src[1].src.ssa;
         uint8_t sw0[NIR_MAX_VEC_COMPONENTS];
         memcpy(sw0, alu->src[0].swizzle, sizeof(sw0));
         memcpy(alu->src[0].swizzle, alu->src[1].swizzle, sizeof(sw0));
         memcpy(alu->src[1].swizzle, sw0, sizeof(sw0));
         nir_src_rewrite(&alu->src[0].src, d1);
         nir_src_rewrite(&alu->src[1].src, d0);
         break;
      }
      case TAIL_DAG_UNDO_REASSOC: {
         nir_alu_instr *ae = u->reassoc.ae;
         nir_alu_instr *ae_in = u->reassoc.ae_in;
         nir_src_rewrite(&ae->src[0].src, u->reassoc.ae_s0);
         nir_src_rewrite(&ae->src[1].src, u->reassoc.ae_s1);
         ae->src[0].swizzle[0] = u->reassoc.ae_sw0;
         ae->src[1].swizzle[0] = u->reassoc.ae_sw1;
         nir_src_rewrite(&ae_in->src[0].src, u->reassoc.ae_in_s0);
         nir_src_rewrite(&ae_in->src[1].src, u->reassoc.ae_in_s1);
         ae_in->src[0].swizzle[0] = u->reassoc.ae_in_sw0;
         ae_in->src[1].swizzle[0] = u->reassoc.ae_in_sw1;
         ae_in->def.divergent = u->reassoc.ae_in_divergent;
         nir_instr_move(u->reassoc.ae_in_prev
                           ? nir_after_instr(u->reassoc.ae_in_prev)
                           : nir_before_block(u->reassoc.blk),
                        &ae_in->instr);
         break;
      }
      }
   }
   undo->size = mark * sizeof(struct tail_dag_undo);
}

/* Reassociate a 3-way integer associative/commutative chain `op(b0, op(b1, b2))`
 * in else_last to match `op(a0, op(a1, a2))` in then_last when the inner op
 * has a single use and reassociation strictly improves operand matching (e.g.
 * bitfield packing `ior(x, ior(const_rough, y<<12))` vs `ior(y<<12, ior(x, r<<24))`). */
static bool
try_reassoc_3way_root(nir_alu_instr *at, nir_alu_instr *ae,
                      nir_block *then_last, nir_block *else_last,
                      const struct set *allowed_t, const struct set *allowed_e,
                      struct util_dynarray *undo)
{
   if (at->op != ae->op || !op_is_assoc_comm_int(at->op) ||
       at->def.num_components != 1 || ae->def.num_components != 1 ||
       at->def.bit_size != ae->def.bit_size)
      return false;
   if (at->op == nir_op_iadd &&
       (at->no_signed_wrap || at->no_unsigned_wrap ||
        ae->no_signed_wrap || ae->no_unsigned_wrap))
      return false;

   int ta_in = -1, ea_in = -1;
   nir_alu_instr *at_in = NULL, *ae_in = NULL;
   for (int s = 0; s < 2; s++) {
      nir_def *d = at->src[s].src.ssa;
      nir_instr *di = nir_def_instr(d);
      if (dag_instr_allowed(di, then_last, allowed_t) &&
          di->type == nir_instr_type_alu &&
          nir_instr_as_alu(di)->op == at->op && d->num_components == 1 &&
          list_is_singular(&d->uses)) {
         nir_alu_instr *sub = nir_instr_as_alu(di);
         if (at->op == nir_op_iadd &&
             (sub->no_signed_wrap || sub->no_unsigned_wrap))
            continue;
         ta_in = s;
         at_in = sub;
         break;
      }
   }
   for (int s = 0; s < 2; s++) {
      nir_def *d = ae->src[s].src.ssa;
      nir_instr *di = nir_def_instr(d);
      if (dag_instr_allowed(di, else_last, allowed_e) &&
          di->type == nir_instr_type_alu &&
          nir_instr_as_alu(di)->op == ae->op && d->num_components == 1 &&
          list_is_singular(&d->uses)) {
         nir_alu_instr *sub = nir_instr_as_alu(di);
         if (ae->op == nir_op_iadd &&
             (sub->no_signed_wrap || sub->no_unsigned_wrap))
            continue;
         ea_in = s;
         ae_in = sub;
         break;
      }
   }
   if (!at_in || !ae_in)
      return false;

   nir_def *a[3] = {
      at->src[1 - ta_in].src.ssa,
      at_in->src[0].src.ssa,
      at_in->src[1].src.ssa,
   };
   nir_def *b[3] = {
      ae->src[1 - ea_in].src.ssa,
      ae_in->src[0].src.ssa,
      ae_in->src[1].src.ssa,
   };
   for (int k = 0; k < 3; k++) {
      if (a[k]->num_components != 1 || b[k]->num_components != 1)
         return false;
   }

   unsigned sc[3][3];
   for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
         sc[i][j] = dag_deep_leaf_score(a[i], b[j], then_last, else_last);

   unsigned direct_score =
      sc[0][0] + MAX2(sc[1][1] + sc[2][2], sc[1][2] + sc[2][1]);

   static const uint8_t perms[6][3] = {
      { 0, 1, 2 }, { 0, 2, 1 },
      { 1, 0, 2 }, { 1, 2, 0 },
      { 2, 0, 1 }, { 2, 1, 0 },
   };
   unsigned best_score = direct_score;
   int best_p = -1;
   for (int p = 2; p < 6; p++) {
      unsigned s = sc[0][perms[p][0]] + sc[1][perms[p][1]] + sc[2][perms[p][2]];
      if (s > best_score) {
         best_score = s;
         best_p = p;
      }
   }
   if (best_p < 0 || best_score < 8)
      return false;

   struct tail_dag_undo rec = {
      .kind = TAIL_DAG_UNDO_REASSOC,
      .reassoc = {
         .blk = else_last,
         .ae = ae,
         .ae_in = ae_in,
         .ae_in_prev = nir_instr_prev(&ae_in->instr),
         .ae_in_s0 = ae_in->src[0].src.ssa,
         .ae_in_s1 = ae_in->src[1].src.ssa,
         .ae_s0 = ae->src[0].src.ssa,
         .ae_s1 = ae->src[1].src.ssa,
         .ae_in_sw0 = ae_in->src[0].swizzle[0],
         .ae_in_sw1 = ae_in->src[1].swizzle[0],
         .ae_sw0 = ae->src[0].swizzle[0],
         .ae_sw1 = ae->src[1].swizzle[0],
         .ae_in_divergent = ae_in->def.divergent,
      },
   };
   util_dynarray_append(undo, rec);

   /* Move ae_in immediately before ae so all three leaves b[0..2] dominate ae_in,
    * then rewrite ae_in = op(b[p1], b[p2]) and ae = op(b[p0], ae_in). */
   nir_instr_move(nir_before_instr(&ae->instr), &ae_in->instr);
   nir_src_rewrite(&ae_in->src[0].src, b[perms[best_p][1]]);
   nir_src_rewrite(&ae_in->src[1].src, b[perms[best_p][2]]);
   ae_in->src[0].swizzle[0] = 0;
   ae_in->src[1].swizzle[0] = 0;
   nir_src_rewrite(&ae->src[1 - ea_in].src, b[perms[best_p][0]]);
   ae->src[1 - ea_in].swizzle[0] = 0;
   nir_src_rewrite(&ae->src[ea_in].src, &ae_in->def);
   ae->src[ea_in].swizzle[0] = 0;
   ae_in->def.divergent =
      b[perms[best_p][1]]->divergent || b[perms[best_p][2]]->divergent;
   return true;
}

/* Evaluate a single after_if phi root (it, ie) in (then_last, else_last) and,
 * if its own isomorphic pure-ALU DAG cone is independently profitable (never
 * cross-subsidizing a 1-op split on an unrelated phi), sink that cone to the
 * ends of then_last / else_last in identical topological order. */
static bool
canonicalize_single_alu_tail_cone(nir_block *then_last, nir_block *else_last,
                                  nir_block *after_if, nir_alu_instr *root_t,
                                  nir_alu_instr *root_e,
                                  const struct set *allowed_t,
                                  const struct set *allowed_e,
                                  struct util_dynarray *undo)
{
   struct tail_dag_pair pairs[TAIL_DAG_MAX_PAIRS];
   unsigned num_pairs = 0;
   unsigned undo_mark = util_dynarray_num_elements(undo, struct tail_dag_undo);

   struct hash_table *t_to_idx = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *e_to_idx = _mesa_pointer_hash_table_create(NULL);

   bool reassoc_mutated =
      try_reassoc_3way_root(root_t, root_e, then_last, else_last, allowed_t,
                            allowed_e, undo);

   bool swap_root = false;
   if (!dag_match_alu_pair(root_t, root_e, then_last, else_last, t_to_idx,
                           pairs, &swap_root))
      goto fail;

   pairs[num_pairs++] = (struct tail_dag_pair){
      .t = root_t,
      .e = root_e,
      .swap_e = swap_root,
      .alive = true,
      .visit = 0,
   };
   _mesa_hash_table_insert(t_to_idx, &root_t->instr, (void *)(uintptr_t)1u);
   _mesa_hash_table_insert(e_to_idx, &root_e->instr, (void *)(uintptr_t)1u);

   /* BFS backwards through matched pure-ALU operands inside then_last/else_last. */
   for (unsigned q = 0; q < num_pairs && num_pairs < TAIL_DAG_MAX_PAIRS; q++) {
      nir_alu_instr *at = pairs[q].t;
      nir_alu_instr *ae = pairs[q].e;
      const unsigned num_inputs = nir_op_infos[at->op].num_inputs;

      for (unsigned i = 0; i < num_inputs && num_pairs < TAIL_DAG_MAX_PAIRS; i++) {
         const unsigned ei = pairs[q].swap_e ? (1u - i) : i;
         nir_def *st = at->src[i].src.ssa;
         nir_def *se = ae->src[ei].src.ssa;
         if (st == se || const_values_equal(st, se))
            continue;

         nir_instr *sit = nir_def_instr(st);
         nir_instr *sie = nir_def_instr(se);
         if (!dag_instr_allowed(sit, then_last, allowed_t) ||
             !dag_instr_allowed(sie, else_last, allowed_e) ||
             sit->type != nir_instr_type_alu || sie->type != nir_instr_type_alu)
            continue;

         if (_mesa_hash_table_search(t_to_idx, sit) ||
             _mesa_hash_table_search(e_to_idx, sie))
            continue;

         bool swap_e = false;
         if (!dag_match_alu_pair(nir_instr_as_alu(sit), nir_instr_as_alu(sie),
                                 then_last, else_last, t_to_idx, pairs, &swap_e))
            continue;

         unsigned idx = num_pairs++;
         pairs[idx] = (struct tail_dag_pair){
            .t = nir_instr_as_alu(sit),
            .e = nir_instr_as_alu(sie),
            .swap_e = swap_e,
            .alive = true,
            .visit = 0,
         };
         _mesa_hash_table_insert(t_to_idx, sit, (void *)(uintptr_t)(idx + 1u));
         _mesa_hash_table_insert(e_to_idx, sie, (void *)(uintptr_t)(idx + 1u));
      }
   }

   /* Fixed-point soundness pruning: every surviving pair must have all uses
    * inside the surviving cone (or matched after_if phis) and consistent
    * in-cone operand edges across both arms. */
   bool changed;
   do {
      changed = false;
      for (unsigned k = 0; k < num_pairs; k++) {
         if (!pairs[k].alive)
            continue;

         nir_alu_instr *at = pairs[k].t;
         nir_alu_instr *ae = pairs[k].e;
         bool ok = dag_uses_stay_in_cone(&at->def, &ae->def, then_last,
                                         else_last, after_if, t_to_idx, pairs) &&
                   dag_uses_stay_in_cone(&ae->def, &at->def, else_last,
                                         then_last, after_if, e_to_idx, pairs);

         if (ok) {
            const unsigned num_inputs = nir_op_infos[at->op].num_inputs;
            for (unsigned i = 0; i < num_inputs; i++) {
               const unsigned ei = pairs[k].swap_e ? (1u - i) : i;
               nir_def *st = at->src[i].src.ssa;
               nir_def *se = ae->src[ei].src.ssa;

               int pt = -1, pe = -1;
               struct hash_entry *ht =
                  _mesa_hash_table_search(t_to_idx, nir_def_instr(st));
               if (ht) {
                  unsigned idx = (unsigned)(uintptr_t)ht->data - 1u;
                  if (pairs[idx].alive)
                     pt = (int)idx;
               }
               struct hash_entry *he =
                  _mesa_hash_table_search(e_to_idx, nir_def_instr(se));
               if (he) {
                  unsigned idx = (unsigned)(uintptr_t)he->data - 1u;
                  if (pairs[idx].alive)
                     pe = (int)idx;
               }

               if (pt != pe) {
                  ok = false;
                  break;
               }
               if (pt < 0 && (def_is_opaque_token(st) || def_is_opaque_token(se))) {
                  ok = false;
                  break;
               }
            }
         }

         if (!ok) {
            pairs[k].alive = false;
            changed = true;
         }
      }
   } while (changed);

   unsigned alive_count = 0;
   unsigned num_boundaries = 0;
   nir_def *bound_t[TAIL_MERGE_MAX_BOUNDARY_PHIS + 1];
   nir_def *bound_e[TAIL_MERGE_MAX_BOUNDARY_PHIS + 1];

   for (unsigned k = 0; k < num_pairs; k++) {
      if (!pairs[k].alive)
         continue;
      alive_count++;
      nir_alu_instr *at = pairs[k].t;
      nir_alu_instr *ae = pairs[k].e;
      const unsigned num_inputs = nir_op_infos[at->op].num_inputs;
      for (unsigned i = 0; i < num_inputs; i++) {
         const unsigned ei = pairs[k].swap_e ? (1u - i) : i;
         nir_def *st = at->src[i].src.ssa;
         nir_def *se = ae->src[ei].src.ssa;
         if (st == se || const_values_equal(st, se))
            continue;

         struct hash_entry *ht =
            _mesa_hash_table_search(t_to_idx, nir_def_instr(st));
         if (ht && pairs[(unsigned)(uintptr_t)ht->data - 1u].alive)
            continue;

         bool found = false;
         for (unsigned b = 0; b < num_boundaries; b++) {
            if (bound_t[b] == st && bound_e[b] == se) {
               found = true;
               break;
            }
         }
         if (!found) {
            if (num_boundaries >= TAIL_MERGE_MAX_BOUNDARY_PHIS)
               goto fail;
            bound_t[num_boundaries] = st;
            bound_e[num_boundaries] = se;
            num_boundaries++;
         }
      }
   }

   if (alive_count < TAIL_DAG_MIN_MATCHED ||
       num_boundaries > TAIL_MERGE_MAX_BOUNDARY_PHIS ||
       alive_count < num_boundaries * 2u)
      goto fail;

   /* Count how many after_if phis this cone eliminates so net boundary phi
    * growth stays bounded. */
   unsigned num_root_phis = 0;
   nir_foreach_phi(phi, after_if) {
      nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
      if (!st)
         continue;
      struct hash_entry *ht =
         _mesa_hash_table_search(t_to_idx, nir_def_instr(st->src.ssa));
      if (ht && pairs[(unsigned)(uintptr_t)ht->data - 1u].alive)
         num_root_phis++;
   }
   unsigned net_phis =
      num_boundaries > num_root_phis ? num_boundaries - num_root_phis : 0;
   if (num_root_phis == 0 || net_phis > 3u || alive_count < net_phis * 6u)
      goto fail;

   unsigned order[TAIL_DAG_MAX_PAIRS];
   unsigned order_len = 0;
   for (unsigned k = 0; k < num_pairs; k++) {
      if (!pairs[k].alive)
         continue;
      if (!dag_topo_visit(k, pairs, t_to_idx, order, &order_len))
         goto fail;
   }
   assert(order_len == alive_count);

   bool already_in_place = true;
   nir_instr *ct = nir_block_last_instr(then_last);
   nir_instr *ce = nir_block_last_instr(else_last);
   for (unsigned o = order_len; o-- > 0;) {
      struct tail_dag_pair *p = &pairs[order[o]];
      if (p->swap_e || ct != &p->t->instr || ce != &p->e->instr) {
         already_in_place = false;
         break;
      }
      ct = nir_instr_prev(ct);
      ce = nir_instr_prev(ce);
   }
   if (already_in_place && !reassoc_mutated)
      goto fail;

   /* Sink matched pairs to the ends of then_last / else_last in identical
    * topological order (and canonicalize commutative operand order on else). */
   if (!already_in_place) {
      for (unsigned o = 0; o < order_len; o++) {
         struct tail_dag_pair *p = &pairs[order[o]];
         if (p->swap_e) {
            struct tail_dag_undo u = {
               .kind = TAIL_DAG_UNDO_SWAP,
               .swap = { .alu = p->e },
            };
            util_dynarray_append(undo, u);
            nir_def *d0 = p->e->src[0].src.ssa;
            nir_def *d1 = p->e->src[1].src.ssa;
            uint8_t sw0[NIR_MAX_VEC_COMPONENTS];
            memcpy(sw0, p->e->src[0].swizzle, sizeof(sw0));
            memcpy(p->e->src[0].swizzle, p->e->src[1].swizzle, sizeof(sw0));
            memcpy(p->e->src[1].swizzle, sw0, sizeof(sw0));
            nir_src_rewrite(&p->e->src[0].src, d1);
            nir_src_rewrite(&p->e->src[1].src, d0);
         }
         if (nir_instr_next(&p->t->instr)) {
            struct tail_dag_undo u = {
               .kind = TAIL_DAG_UNDO_MOVE,
               .move = {
                  .blk = then_last,
                  .instr = &p->t->instr,
                  .prev = nir_instr_prev(&p->t->instr),
               },
            };
            util_dynarray_append(undo, u);
            nir_instr_move(nir_after_block(then_last), &p->t->instr);
         }
         if (nir_instr_next(&p->e->instr)) {
            struct tail_dag_undo u = {
               .kind = TAIL_DAG_UNDO_MOVE,
               .move = {
                  .blk = else_last,
                  .instr = &p->e->instr,
                  .prev = nir_instr_prev(&p->e->instr),
               },
            };
            util_dynarray_append(undo, u);
            nir_instr_move(nir_after_block(else_last), &p->e->instr);
         }
      }
   }

   _mesa_hash_table_destroy(t_to_idx, NULL);
   _mesa_hash_table_destroy(e_to_idx, NULL);
   return true;

fail:
   tail_dag_undo_rollback(undo, undo_mark);
   _mesa_hash_table_destroy(t_to_idx, NULL);
   _mesa_hash_table_destroy(e_to_idx, NULL);
   return false;
}

/* When textual suffix matching stops early because independent pure-ALU
 * instructions (e.g. a second phi output or interleaved roughness math) sit
 * inside then_last / else_last, find each independently profitable isomorphic
 * pure-ALU DAG cone feeding an after_if phi and merge it via try_tail_merge_if. */
static bool
try_tail_merge_alu_dags(nir_shader *shader, nir_function_impl *impl,
                        nir_if *nif, bool *divergence_valid,
                        nir_block **resume_block_out)
{
   /* Pure-ALU DAG tail sinking accepts extra boundary phis/wait carriers to
    * avoid executing the same ALU in both arms of a divergent branch. On a
    * uniform branch only one arm executes per subgroup, so sinking saves zero
    * dynamic ALU while risking extra wait carriers and control-flow drains. */
   ensure_divergence(impl, divergence_valid);
   if (!nif->condition.ssa->divergent)
      return false;

   bool merged_any = false;

   for (unsigned iter = 0; iter < 8; iter++) {
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

      if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
         break;
      if (!block_has_exact_two_preds(after_if, then_last, else_last))
         break;

      nir_instr *bar_t = block_last_sink_barrier(then_last);
      nir_instr *bar_e = block_last_sink_barrier(else_last);
      if ((bar_t && !nir_instr_next(bar_t)) ||
          (bar_e && !nir_instr_next(bar_e)))
         break;

      struct set *allowed_t = NULL;
      struct set *allowed_e = NULL;
      if (bar_t) {
         allowed_t = _mesa_pointer_set_create(NULL);
         for (nir_instr *i = nir_instr_next(bar_t); i; i = nir_instr_next(i))
            _mesa_set_add(allowed_t, i);
      }
      if (bar_e) {
         allowed_e = _mesa_pointer_set_create(NULL);
         for (nir_instr *i = nir_instr_next(bar_e); i; i = nir_instr_next(i))
            _mesa_set_add(allowed_e, i);
      }

      struct util_dynarray undo = UTIL_DYNARRAY_INIT;
      bool merged_one = false;
      nir_foreach_phi_safe(phi, after_if) {
         nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
         nir_phi_src *se = nir_phi_get_src_from_block(phi, else_last);
         if (!st || !se || st->src.ssa == se->src.ssa)
            continue;
         nir_instr *it = nir_def_instr(st->src.ssa);
         nir_instr *ie = nir_def_instr(se->src.ssa);
         if (!dag_instr_allowed(it, then_last, allowed_t) ||
             !dag_instr_allowed(ie, else_last, allowed_e) ||
             it->type != nir_instr_type_alu || ie->type != nir_instr_type_alu ||
             nir_instr_as_alu(it)->op != nir_instr_as_alu(ie)->op)
            continue;

         if (!canonicalize_single_alu_tail_cone(then_last, else_last, after_if,
                                                nir_instr_as_alu(it),
                                                nir_instr_as_alu(ie),
                                                allowed_t, allowed_e, &undo))
            continue;

         nir_block *dag_resume = NULL;
         if (try_tail_merge_if(shader, impl, nif, divergence_valid, false,
                               &dag_resume)) {
            merged_any = true;
            merged_one = true;
            /* If *resume_block_out was NULL or pointed to after_if (from an
             * earlier straight-line merge), nir_cf_reinsert split and unlinked
             * after_if via stitch_blocks, so advance to the live successor
             * dag_resume. If an earlier merge reinserted nested CF nodes
             * (*resume_block_out != after_if), that later block remains live. */
            if (resume_block_out &&
                (!*resume_block_out || *resume_block_out == after_if))
               *resume_block_out = dag_resume;
            break;
         }
      }

      if (!merged_one)
         tail_dag_undo_rollback(&undo, 0);
      util_dynarray_fini(&undo);

      if (allowed_t)
         _mesa_set_destroy(allowed_t, NULL);
      if (allowed_e)
         _mesa_set_destroy(allowed_e, NULL);

      if (!merged_one)
         break;
   }

   return merged_any;
}

static bool
tail_merge_cf_list(nir_shader *shader, nir_function_impl *impl,
                   struct exec_list *cf_list, bool *divergence_valid)
{
   bool progress = false;

   nir_cf_node *node = cf_list_first(cf_list);
   while (node) {
      switch (node->type) {
      case nir_cf_node_block:
         node = nir_cf_node_next(node);
         break;

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            tail_merge_cf_list(shader, impl, &loop->body, divergence_valid);
         if (nir_loop_has_continue_construct(loop))
            progress |= tail_merge_cf_list(shader, impl, &loop->continue_list,
                                           divergence_valid);
         node = nir_cf_node_next(node);
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Bottom-up: process children before the enclosing if. */
         progress |= tail_merge_cf_list(shader, impl, &nif->then_list,
                                        divergence_valid);
         progress |= tail_merge_cf_list(shader, impl, &nif->else_list,
                                        divergence_valid);

         nir_block *resume_block = NULL;
         bool merged = try_tail_merge_if(shader, impl, nif, divergence_valid,
                                         false, &resume_block);
         if (try_tail_merge_alu_dags(shader, impl, nif, divergence_valid,
                                     &resume_block))
            merged = true;
         if (merged) {
            progress = true;
            /* Advance past the reinserted suffix (whose nested ifs were
             * already visited while inside then_list). */
            node = nir_cf_node_next(&resume_block->cf_node);
         } else {
            node = nir_cf_node_next(node);
         }
         break;
      }

      default:
         UNREACHABLE("invalid cf node");
      }
   }

   return progress;
}

static nir_def *
phi_src_for_pred(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src->src.ssa;
   }
   return NULL;
}

#define SWITCH_MAX_CONST_SET          64u
#define SWITCH_OUTLIER_MAX_SMALL      48u
#define SWITCH_OUTLIER_MIN_BIG        120u
#define SWITCH_OUTLIER_MAX_PRE_INSTRS 8u

struct switch_const_set {
   nir_def *var;
   uint8_t comp;
   uint8_t bit_size;
   unsigned count;
   uint64_t values[SWITCH_MAX_CONST_SET];
};

static bool
block_is_reachable_local(const nir_block *blk, const nir_function_impl *impl)
{
   return blk == nir_start_block((nir_function_impl *)impl) ||
          util_dynarray_num_elements(&blk->predecessors, nir_block *) > 0;
}

static bool
block_is_inside_if(const nir_block *blk, const nir_if *nif)
{
   for (const nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n == &nif->cf_node)
         return true;
   }
   return false;
}

static bool
cf_list_is_single_empty_block(struct exec_list *list)
{
   if (exec_list_is_empty(list))
      return false;
   nir_cf_node *first = cf_list_first(list);
   if (!nir_cf_node_is_last(first) || first->type != nir_cf_node_block)
      return false;
   return exec_list_is_empty(&nir_cf_node_as_block(first)->instr_list);
}

static bool
is_alu_pure_movable(const nir_alu_instr *alu, bool allow_speculate)
{
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return !allow_speculate;
   default:
      return true;
   }
}

static bool
is_mid_movable_instr(const nir_instr *instr, bool need_speculate)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu:
      return is_alu_pure_movable(nir_instr_as_alu(instr), need_speculate);
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
         return true;
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_global_constant:
         return !need_speculate ||
                (nir_intrinsic_has_access(intr) &&
                 (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE));
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_ssbo: {
         if (!nir_intrinsic_has_access(intr))
            return false;
         enum gl_access_qualifier acc = nir_intrinsic_access(intr);
         if (!(acc & ACCESS_NON_WRITEABLE) || !(acc & ACCESS_CAN_REORDER))
            return false;
         return !need_speculate || (acc & ACCESS_CAN_SPECULATE);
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
cf_list_has_switch_blocker(struct exec_list *list, bool inside_loop)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            switch (instr->type) {
            case nir_instr_type_call:
               return true;
            case nir_instr_type_jump: {
               nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt == nir_jump_break || jt == nir_jump_continue) {
                  if (!inside_loop)
                     return true;
               } else {
                  return true;
               }
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intrinsic_disallowed(intr, false))
                  return true;
               switch (intr->intrinsic) {
               case nir_intrinsic_demote:
               case nir_intrinsic_demote_if:
               case nir_intrinsic_demote_samples:
               case nir_intrinsic_sample_mask_agx:
               case nir_intrinsic_terminate:
               case nir_intrinsic_terminate_if:
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddy_fine:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddy_coarse:
                  return true;
               default:
                  break;
               }
               break;
            }
            case nir_instr_type_tex:
               if (nir_tex_instr_has_implicit_derivative(
                      nir_instr_as_tex(instr)))
                  return true;
               break;
            default:
               break;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_switch_blocker(&nif->then_list, inside_loop) ||
             cf_list_has_switch_blocker(&nif->else_list, inside_loop))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_switch_blocker(&loop->body, true))
            return true;
         if (nir_loop_has_continue_construct(loop) &&
             cf_list_has_switch_blocker(&loop->continue_list, true))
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
switch_const_set_add(struct switch_const_set *set, uint64_t val)
{
   for (unsigned i = 0; i < set->count; i++) {
      if (set->values[i] == val)
         return true;
   }
   if (set->count >= SWITCH_MAX_CONST_SET)
      return false;
   set->values[set->count++] = val;
   return true;
}

static bool
switch_const_set_disjoint(const struct switch_const_set *a,
                          const struct switch_const_set *b)
{
   if (a->var != b->var || a->comp != b->comp)
      return false;
   for (unsigned i = 0; i < a->count; i++) {
      for (unsigned j = 0; j < b->count; j++) {
         if (a->values[i] == b->values[j])
            return false;
      }
   }
   return true;
}

static bool
switch_const_set_is_subset(const struct switch_const_set *sub,
                           const struct switch_const_set *sup)
{
   if (sub->var != sup->var || sub->comp != sup->comp)
      return false;
   for (unsigned i = 0; i < sub->count; i++) {
      bool found = false;
      for (unsigned j = 0; j < sup->count; j++) {
         if (sub->values[i] == sup->values[j]) {
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }
   return true;
}

static bool
match_const_set_rec(nir_def *cond, struct switch_const_set *out, unsigned depth)
{
   if (depth > 64 || cond->num_components != 1 || cond->bit_size != 1)
      return false;

   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_ieq: {
      bool c0 = nir_src_is_const(alu->src[0].src);
      bool c1 = nir_src_is_const(alu->src[1].src);
      if (c0 == c1)
         return false;

      int c_idx = c1 ? 1 : 0;
      int v_idx = 1 - c_idx;
      nir_def *var = alu->src[v_idx].src.ssa;
      if (nir_def_instr(var)->type == nir_instr_type_undef)
         return false;
      uint8_t comp = alu->src[v_idx].swizzle[0];
      uint64_t val =
         nir_src_comp_as_uint(alu->src[c_idx].src, alu->src[c_idx].swizzle[0]);

      if (!out->var) {
         out->var = var;
         out->comp = comp;
         out->bit_size = var->bit_size;
      } else if (out->var != var || out->comp != comp) {
         return false;
      }
      return switch_const_set_add(out, val);
   }
   case nir_op_ior:
      if (alu->src[0].src.ssa->num_components != 1 ||
          alu->src[1].src.ssa->num_components != 1)
         return false;
      return match_const_set_rec(alu->src[0].src.ssa, out, depth + 1) &&
             match_const_set_rec(alu->src[1].src.ssa, out, depth + 1);
   case nir_op_bcsel:
      if (alu->src[0].src.ssa->num_components != 1 ||
          alu->src[2].src.ssa->num_components != 1)
         return false;
      if (nir_src_is_const(alu->src[1].src) &&
          nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
         return match_const_set_rec(alu->src[0].src.ssa, out, depth + 1) &&
                match_const_set_rec(alu->src[2].src.ssa, out, depth + 1);
      }
      return false;
   default:
      return false;
   }
}

static bool
match_const_set_cond(nir_def *cond, struct switch_const_set *out)
{
   memset(out, 0, sizeof(*out));
   return match_const_set_rec(cond, out, 0) && out->count > 0;
}

/* Trace the value produced by `val` when `nif` and every nested right-spine
 * `else` if inside `nif->else_list` take their `else` branch (fallthrough). */
static nir_def *
find_else_fallthrough(nir_if *root_if, nir_def *val)
{
   nir_if *cur = root_if;
   while (block_is_inside_if(nir_def_block(val), cur)) {
      nir_instr *instr = nir_def_instr(val);
      if (instr->type != nir_instr_type_phi)
         return NULL;

      nir_block *blk = instr->block;
      nir_cf_node *prev = nir_cf_node_prev(&blk->cf_node);
      if (!prev || prev->type != nir_cf_node_if)
         return NULL;

      nir_if *inner = nir_cf_node_as_if(prev);
      if (inner->cf_node.parent != &cur->cf_node)
         return NULL;

      nir_block *inner_else = nir_if_last_else_block(inner);
      nir_def *ev = phi_src_for_pred(nir_instr_as_phi(instr), inner_else);
      if (!ev)
         return NULL;

      cur = inner;
      val = ev;
   }

   /* Ensure the resolved fallthrough value is truly outside root_if (not an
    * instruction moved into an intermediate else block). */
   if (block_is_inside_if(nir_def_block(val), root_if))
      return NULL;

   return val;
}

enum mid_instr_bucket {
   MID_BUCKET_ELSE_A = 0,
   MID_BUCKET_SINK,
   MID_BUCKET_HOIST,
};

struct mid_instr_entry {
   nir_instr *instr;
   enum mid_instr_bucket bucket;
   bool reads_mid_phi;
};

struct mid_phi_check_ctx {
   nir_block *mid;
   bool reads_phi;
};

static bool
check_src_is_mid_phi_cb(nir_src *src, void *state)
{
   struct mid_phi_check_ctx *ctx = state;
   nir_instr *def_instr = nir_def_instr(src->ssa);
   if (def_instr->block == ctx->mid && def_instr->type == nir_instr_type_phi) {
      ctx->reads_phi = true;
      return false;
   }
   return true;
}

struct mid_phi_snap {
   nir_phi_instr *phi;
   nir_def *then_val;
   nir_def *else_val;
};

struct after_b_phi_snap {
   nir_phi_instr *phi;
   nir_def *then_a_val;
};

/* Fold a pair of adjacent mutually-exclusive ifs (if_a followed by mid followed
 * by if_b), where if_a has an empty else_list, by moving if_b (and after_b's
 * merge phis) into if_a->else_list. */
static bool
fold_disjoint_if_pair(nir_shader *shader, nir_function_impl *impl,
                      nir_if *if_a, nir_if *if_b)
{
   nir_block *pre_a = nir_cf_node_as_block(nir_cf_node_prev(&if_a->cf_node));
   nir_block *mid = nir_cf_node_as_block(nir_cf_node_next(&if_a->cf_node));
   nir_block *after_b = nir_cf_node_as_block(nir_cf_node_next(&if_b->cf_node));

   if (!pre_a || !mid || !after_b ||
       nir_cf_node_next(&mid->cf_node) != &if_b->cf_node)
      return false;

   if (!cf_list_is_single_empty_block(&if_a->else_list))
      return false;

   nir_block *last_then_a = nir_if_last_then_block(if_a);
   nir_block *else_a = nir_if_first_else_block(if_a);
   nir_block *last_then_b = nir_if_last_then_block(if_b);
   nir_block *last_else_b = nir_if_last_else_block(if_b);

   if (!block_is_reachable_local(pre_a, impl) ||
       !block_is_reachable_local(mid, impl) ||
       !block_is_reachable_local(after_b, impl) ||
       !block_is_reachable_local(last_then_a, impl) ||
       !block_is_reachable_local(last_then_b, impl) ||
       !block_is_reachable_local(last_else_b, impl))
      return false;

   if (nir_block_ends_in_jump(pre_a) || nir_block_ends_in_jump(mid) ||
       nir_block_ends_in_jump(last_then_a) ||
       nir_block_ends_in_jump(last_then_b) ||
       nir_block_ends_in_jump(last_else_b))
      return false;

   if (!block_has_exact_two_preds(mid, last_then_a, else_a) ||
       !block_has_exact_two_preds(after_b, last_then_b, last_else_b))
      return false;

   struct util_dynarray mid_phis = UTIL_DYNARRAY_INIT;
   struct util_dynarray mid_instrs = UTIL_DYNARRAY_INIT;
   struct util_dynarray after_b_phis = UTIL_DYNARRAY_INIT;
   bool ok = false;

   nir_foreach_instr(instr, mid) {
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *pa = nir_instr_as_phi(instr);
         nir_def *tv = phi_src_for_pred(pa, last_then_a);
         nir_def *ev = phi_src_for_pred(pa, else_a);
         if (!tv || !ev)
            goto cleanup;
         struct mid_phi_snap snap = {
            .phi = pa,
            .then_val = tv,
            .else_val = ev,
         };
         util_dynarray_append(&mid_phis, snap);
      } else {
         if (!is_mid_movable_instr(instr, false))
            goto cleanup;
         struct mid_phi_check_ctx pctx = {.mid = mid, .reads_phi = false};
         nir_foreach_src(instr, check_src_is_mid_phi_cb, &pctx);
         struct mid_instr_entry ent = {
            .instr = instr,
            .bucket = MID_BUCKET_SINK,
            .reads_mid_phi = pctx.reads_phi,
         };
         util_dynarray_append(&mid_instrs, ent);
      }
   }

   /* Resolve fallthrough values for every merge phi of after_b BEFORE
    * classifying mid instructions so any non-phi mid instruction referenced as
    * a fallthrough value is promoted to MID_BUCKET_HOIST along with its
    * mid-block dependencies. */
   unsigned n_mid = util_dynarray_num_elements(&mid_instrs, struct mid_instr_entry);
   struct mid_instr_entry *ents = mid_instrs.data;

   nir_foreach_phi(pb, after_b) {
      nir_def *eb = phi_src_for_pred(pb, last_else_b);
      if (!eb)
         goto cleanup;

      nir_def *ft = find_else_fallthrough(if_b, eb);
      if (!ft)
         goto cleanup;

      nir_def *then_a_val = ft;
      if (nir_def_block(ft) == mid) {
         nir_instr *fti = nir_def_instr(ft);
         if (fti->type == nir_instr_type_phi) {
            nir_phi_instr *pa = nir_instr_as_phi(fti);
            then_a_val = phi_src_for_pred(pa, last_then_a);
            if (!then_a_val)
               goto cleanup;
         } else {
            bool found = false;
            for (unsigned k = 0; k < n_mid; k++) {
               if (ents[k].instr == fti) {
                  ents[k].bucket = MID_BUCKET_HOIST;
                  found = true;
                  break;
               }
            }
            if (!found)
               goto cleanup;
         }
      }

      struct after_b_phi_snap snap = {
         .phi = pb,
         .then_a_val = then_a_val,
      };
      util_dynarray_append(&after_b_phis, snap);
   }

   /* Classify non-phi mid instructions in reverse order so dependencies between
    * mid instructions preserve dominance across buckets. */
   for (unsigned k = n_mid; k-- > 0;) {
      nir_def *def = nir_instr_def(ents[k].instr);
      if (!def)
         goto cleanup;

      bool used_in_b = (ents[k].bucket == MID_BUCKET_HOIST);
      bool used_after_b = (ents[k].bucket == MID_BUCKET_HOIST);
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            nir_if *uif = nir_src_use_if(use);
            if (uif == if_b ||
                block_is_inside_if(nir_if_first_then_block(uif), if_b)) {
               used_in_b = true;
            } else {
               used_after_b = true;
            }
            continue;
         }

         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == mid) {
            bool found_later = false;
            for (unsigned j = k + 1; j < n_mid; j++) {
               if (ents[j].instr == ui) {
                  found_later = true;
                  if (ents[j].bucket == MID_BUCKET_ELSE_A)
                     used_in_b = true;
                  else if (ents[j].bucket == MID_BUCKET_SINK)
                     used_after_b = true;
                  else {
                     used_in_b = true;
                     used_after_b = true;
                  }
                  break;
               }
            }
            if (!found_later)
               goto cleanup;
         } else if (block_is_inside_if(ui->block, if_b) ||
                    (ui->block == after_b && ui->type == nir_instr_type_phi)) {
            used_in_b = true;
         } else {
            used_after_b = true;
         }
      }

      if (used_in_b && used_after_b) {
         if (ents[k].reads_mid_phi ||
             !is_mid_movable_instr(ents[k].instr, true))
            goto cleanup;
         ents[k].bucket = MID_BUCKET_HOIST;
      } else if (used_in_b) {
         ents[k].bucket = MID_BUCKET_ELSE_A;
      } else {
         ents[k].bucket = MID_BUCKET_SINK;
      }
   }

   /* All checks passed — commit the fold! */
   nir_cursor hoist_cur = nir_after_block_before_jump(pre_a);
   nir_cursor else_cur = nir_after_block(else_a);
   nir_cursor sink_cur = nir_after_phis(after_b);
   for (unsigned k = 0; k < n_mid; k++) {
      nir_instr *mi = ents[k].instr;
      nir_instr_remove(mi);
      switch (ents[k].bucket) {
      case MID_BUCKET_HOIST:
         nir_instr_insert(hoist_cur, mi);
         hoist_cur = nir_after_instr(mi);
         break;
      case MID_BUCKET_ELSE_A:
         nir_instr_insert(else_cur, mi);
         else_cur = nir_after_instr(mi);
         break;
      case MID_BUCKET_SINK:
         nir_instr_insert(sink_cur, mi);
         sink_cur = nir_after_instr(mi);
         break;
      }
   }

   /* Inside else_a, if_b, and after_b's phis, if_a was not taken, so every
    * mid phi pa resolves directly to its else_val. */
   util_dynarray_foreach(&mid_phis, struct mid_phi_snap, mp) {
      nir_foreach_use_including_if_safe(use, &mp->phi->def) {
         if (nir_src_is_if(use)) {
            nir_if *uif = nir_src_use_if(use);
            if (uif == if_b ||
                block_is_inside_if(nir_if_first_then_block(uif), if_b))
               nir_src_rewrite(use, mp->else_val);
            continue;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == else_a || block_is_inside_if(ui->block, if_b) ||
             (ui->block == after_b && ui->type == nir_instr_type_phi))
            nir_src_rewrite(use, mp->else_val);
      }
   }

   /* Extract [if_b .. after_b's phis] and reinsert at the end of else_a. */
   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_before_cf_node(&if_b->cf_node),
                  nir_after_phis(after_b));
   nir_cf_reinsert(&extracted, nir_after_block(else_a));

   nir_block *new_else_end = nir_if_last_else_block(if_a);

   /* Wrap each moved after_b phi with an outer merge phi in mid. */
   util_dynarray_foreach(&after_b_phis, struct after_b_phi_snap, abp) {
      nir_phi_instr *pb = abp->phi;
      nir_phi_instr *p_outer = nir_phi_instr_create(shader);
      nir_def_init(&p_outer->instr, &p_outer->def, pb->def.num_components,
                   pb->def.bit_size);
      nir_def_rewrite_uses(&pb->def, &p_outer->def);
      nir_phi_instr_add_src(p_outer, last_then_a, abp->then_a_val);
      nir_phi_instr_add_src(p_outer, new_else_end, &pb->def);
      nir_instr_insert(nir_before_block(mid), &p_outer->instr);
   }

   /* Remove any mid phis that are now dead (all uses were subsumed by if_b). */
   util_dynarray_foreach(&mid_phis, struct mid_phi_snap, mp) {
      if (nir_def_is_unused(&mp->phi->def))
         nir_instr_remove(&mp->phi->instr);
   }

   ok = true;

cleanup:
   util_dynarray_fini(&mid_phis);
   util_dynarray_fini(&mid_instrs);
   util_dynarray_fini(&after_b_phis);
   return ok;
}

/* nir_cf_extract(nir_before_cf_list(list), ...) calls split_block_beginning
 * on the first block, leaving any legal 1-src phis outside the extracted list
 * (where deleting the enclosing if would turn their uses into undef). */
static bool
cf_list_first_block_has_phi(struct exec_list *list)
{
   nir_cf_node *first = cf_list_first(list);
   if (!first || first->type != nir_cf_node_block)
      return false;
   nir_instr *instr = nir_block_first_instr(nir_cf_node_as_block(first));
   return instr && instr->type == nir_instr_type_phi;
}

static bool
can_unwrap_always_true_empty_else_if(nir_function_impl *impl, nir_if *nif)
{
   if (!cf_list_is_single_empty_block(&nif->else_list))
      return false;
   if (cf_list_first_block_has_phi(&nif->then_list))
      return false;

   nir_block *last_then = nir_if_last_then_block(nif);
   nir_block *last_else = nir_if_last_else_block(nif);
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   if (!after || !block_is_reachable_local(last_then, impl) ||
       !block_is_reachable_local(after, impl) ||
       nir_block_ends_in_jump(last_then) ||
       !block_has_exact_two_preds(after, last_then, last_else))
      return false;

   nir_foreach_phi(phi, after) {
      if (!phi_src_for_pred(phi, last_then))
         return false;
   }

   return true;
}

/* Unwrap an empty-else if whose condition is guaranteed true by an enclosing
 * guard plus prior mutually-exclusive else branches. */
static bool
unwrap_always_true_empty_else_if(nir_function_impl *impl, nir_if *nif)
{
   if (!can_unwrap_always_true_empty_else_if(impl, nif))
      return false;

   nir_block *last_then = nir_if_last_then_block(nif);
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   nir_foreach_phi_safe(phi, after) {
      nir_def *tval = phi_src_for_pred(phi, last_then);
      nir_def_rewrite_uses(&phi->def, tval);
      nir_instr_remove(&phi->instr);
   }

   nir_cf_list then_cf;
   nir_cf_extract(&then_cf, nir_before_cf_list(&nif->then_list),
                  nir_after_cf_list(&nif->then_list));
   nir_cf_reinsert(&then_cf, nir_before_cf_node(&nif->cf_node));

   nir_cf_list dead;
   nir_cf_extract(&dead, nir_before_cf_node(&nif->cf_node),
                  nir_after_cf_node(&nif->cf_node));
   nir_cf_delete(&dead);
   return true;
}

static bool
is_empty_else_switch_candidate(nir_if *nif, struct switch_const_set *set_out)
{
   if (!cf_list_is_single_empty_block(&nif->else_list))
      return false;
   if (!match_const_set_cond(nif->condition.ssa, set_out))
      return false;
   if (cf_list_has_switch_blocker(&nif->then_list, false))
      return false;
   return true;
}

/* Reconstruct nested if/else switches from sequential empty-else ifs testing
 * pairwise-disjoint constant sets of the same scalar SSA value. */
static bool
nest_mutually_exclusive_in_cf_list(nir_shader *shader, nir_function_impl *impl,
                                   struct exec_list *list,
                                   const struct switch_const_set *enclosing_guard)
{
   bool progress = false;

   /* Bottom-up: fold nested chains inside inner control flow first. */
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         struct switch_const_set guard;
         bool has_guard = match_const_set_cond(nif->condition.ssa, &guard);
         progress |= nest_mutually_exclusive_in_cf_list(
            shader, impl, &nif->then_list, has_guard ? &guard : NULL);
         progress |= nest_mutually_exclusive_in_cf_list(
            shader, impl, &nif->else_list, NULL);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= nest_mutually_exclusive_in_cf_list(shader, impl,
                                                        &loop->body, NULL);
         if (nir_loop_has_continue_construct(loop))
            progress |= nest_mutually_exclusive_in_cf_list(
               shader, impl, &loop->continue_list, NULL);
         break;
      }
      default:
         break;
      }
   }

   /* Scan this CF list for maximal adjacent runs of disjoint empty-else ifs. */
   nir_cf_node *node = cf_list_first(list);
   while (node) {
      if (node->type != nir_cf_node_if) {
         node = nir_cf_node_next(node);
         continue;
      }

      nir_if *first_if = nir_cf_node_as_if(node);
      struct switch_const_set union_set;
      if (!is_empty_else_switch_candidate(first_if, &union_set)) {
         node = nir_cf_node_next(node);
         continue;
      }

      nir_if *run[SWITCH_MAX_CONST_SET];
      unsigned run_len = 0;
      run[run_len++] = first_if;

      nir_cf_node *scan = nir_cf_node_next(&first_if->cf_node);
      while (run_len < SWITCH_MAX_CONST_SET && scan &&
             scan->type == nir_cf_node_block) {
         nir_cf_node *next_cf = nir_cf_node_next(scan);
         if (!next_cf || next_cf->type != nir_cf_node_if)
            break;

         nir_if *cand = nir_cf_node_as_if(next_cf);
         struct switch_const_set cand_set;
         if (!is_empty_else_switch_candidate(cand, &cand_set) ||
             !switch_const_set_disjoint(&union_set, &cand_set))
            break;

         bool added_all = true;
         for (unsigned i = 0; i < cand_set.count; i++) {
            if (!switch_const_set_add(&union_set, cand_set.values[i])) {
               added_all = false;
               break;
            }
         }
         if (!added_all)
            break;

         run[run_len++] = cand;
         scan = nir_cf_node_next(&cand->cf_node);
      }

      if (run_len < 2) {
         node = nir_cf_node_next(node);
         continue;
      }

      /* An uncovered 2-if pair `if (A) { T1 }; if (B) { T2 }` saves zero
       * branches when nested into `if (A) { T1 } else { if (B) { T2 } }` and
       * unlocks no cross-arm load/ALU hoisting or tail-merging (the else arm
       * remains a conditional empty-else if), while keeping fallthrough values
       * live across both arms and adding an extra layer of merge phis / CF
       * drains. Require either full enclosing-guard coverage (so the innermost
       * if unwraps into a true balanced else arm) or a genuine >= 3-arm switch. */
      bool is_covered = enclosing_guard &&
                        switch_const_set_is_subset(enclosing_guard, &union_set);
      if (run_len == 2 &&
          (!is_covered ||
           !can_unwrap_always_true_empty_else_if(impl, run[run_len - 1]))) {
         node = nir_cf_node_next(node);
         continue;
      }

      /* Fold right-to-left so run[i+1..run_len-1] nest cleanly inside
       * run[i]->else_list. */
      unsigned folded_from = run_len - 1;
      for (unsigned i = run_len - 1; i-- > 0;) {
         if (fold_disjoint_if_pair(shader, impl, run[i], run[i + 1])) {
            folded_from = i;
            progress = true;
         } else {
            break;
         }
      }

      /* If the full run folded and covers the enclosing guard's constant set,
       * the innermost case is unconditionally taken and its if can be unwrapped. */
      if (folded_from == 0 && is_covered) {
         if (unwrap_always_true_empty_else_if(impl, run[run_len - 1]))
            progress = true;
      }

      /* Advance past the surviving head of the folded suffix. */
      node = nir_cf_node_next(&run[folded_from]->cf_node);
   }

   return progress;
}

enum switch_cmp_kind {
   SW_CMP_IEQ,
   SW_CMP_INE,
   SW_CMP_ULT,
   SW_CMP_UGE,
   SW_CMP_ILT,
   SW_CMP_IGE,
};

struct switch_cmp {
   nir_def *var;
   uint8_t comp;
   uint8_t bit_size;
   enum switch_cmp_kind kind;
   uint64_t imm;
};

static enum switch_cmp_kind
invert_switch_cmp(enum switch_cmp_kind k)
{
   switch (k) {
   case SW_CMP_IEQ: return SW_CMP_INE;
   case SW_CMP_INE: return SW_CMP_IEQ;
   case SW_CMP_ULT: return SW_CMP_UGE;
   case SW_CMP_UGE: return SW_CMP_ULT;
   case SW_CMP_ILT: return SW_CMP_IGE;
   case SW_CMP_IGE: return SW_CMP_ILT;
   }
   UNREACHABLE("invalid switch_cmp_kind");
}

static bool
match_switch_cmp(nir_def *cond, struct switch_cmp *out)
{
   if (cond->num_components != 1 || cond->bit_size != 1)
      return false;
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
      break;
   default:
      return false;
   }

   bool c0 = nir_src_is_const(alu->src[0].src);
   bool c1 = nir_src_is_const(alu->src[1].src);
   if (c0 == c1)
      return false;

   int c_idx = c1 ? 1 : 0;
   int v_idx = 1 - c_idx;
   nir_def *var = alu->src[v_idx].src.ssa;
   if (nir_def_instr(var)->type == nir_instr_type_undef)
      return false;
   uint8_t comp = alu->src[v_idx].swizzle[0];
   uint64_t imm =
      nir_src_comp_as_uint(alu->src[c_idx].src, alu->src[c_idx].swizzle[0]);

   enum switch_cmp_kind kind;
   switch (alu->op) {
   case nir_op_ieq:
      kind = SW_CMP_IEQ;
      break;
   case nir_op_ine:
      kind = SW_CMP_INE;
      break;
   case nir_op_ult:
      if (c_idx == 1) {
         kind = SW_CMP_ULT;
      } else {
         /* imm < var  <==>  var >= imm + 1 (if imm != max) */
         uint64_t max_u =
            var->bit_size == 64 ? UINT64_MAX : ((1ull << var->bit_size) - 1ull);
         if (imm == max_u)
            return false;
         kind = SW_CMP_UGE;
         imm += 1;
      }
      break;
   case nir_op_uge:
      if (c_idx == 1) {
         kind = SW_CMP_UGE;
      } else {
         /* imm >= var  <==>  var < imm + 1 (if imm != max) */
         uint64_t max_u =
            var->bit_size == 64 ? UINT64_MAX : ((1ull << var->bit_size) - 1ull);
         if (imm == max_u)
            return false;
         kind = SW_CMP_ULT;
         imm += 1;
      }
      break;
   case nir_op_ilt:
      if (c_idx == 1) {
         kind = SW_CMP_ILT;
      } else {
         int64_t s = nir_src_comp_as_int(alu->src[c_idx].src,
                                         alu->src[c_idx].swizzle[0]);
         int64_t max_s = (int64_t)((1ull << (var->bit_size - 1)) - 1ull);
         if (s == max_s)
            return false;
         kind = SW_CMP_IGE;
         imm = (uint64_t)(s + 1);
      }
      break;
   case nir_op_ige:
      if (c_idx == 1) {
         kind = SW_CMP_IGE;
      } else {
         int64_t s = nir_src_comp_as_int(alu->src[c_idx].src,
                                         alu->src[c_idx].swizzle[0]);
         int64_t max_s = (int64_t)((1ull << (var->bit_size - 1)) - 1ull);
         if (s == max_s)
            return false;
         kind = SW_CMP_ILT;
         imm = (uint64_t)(s + 1);
      }
      break;
   default:
      return false;
   }

   *out = (struct switch_cmp){
      .var = var,
      .comp = comp,
      .bit_size = var->bit_size,
      .kind = kind,
      .imm = imm,
   };
   return true;
}

static int64_t
sext_val(uint64_t v, uint8_t bits)
{
   if (bits == 64)
      return (int64_t)v;
   uint64_t sign = 1ull << (bits - 1);
   v &= (1ull << bits) - 1ull;
   return (int64_t)((v ^ sign) - sign);
}

/* Return true iff `inner` holding guarantees `outer` holds on the same var. */
static bool
switch_cmp_implies(const struct switch_cmp *inner,
                   const struct switch_cmp *outer)
{
   if (inner->var != outer->var || inner->comp != outer->comp ||
       inner->bit_size != outer->bit_size)
      return false;

   uint8_t bits = inner->bit_size;
   uint64_t mask = bits == 64 ? UINT64_MAX : ((1ull << bits) - 1ull);
   uint64_t ki = inner->imm & mask;
   uint64_t ko = outer->imm & mask;

   if (inner->kind == SW_CMP_IEQ) {
      switch (outer->kind) {
      case SW_CMP_IEQ: return ki == ko;
      case SW_CMP_INE: return ki != ko;
      case SW_CMP_ULT: return ki < ko;
      case SW_CMP_UGE: return ki >= ko;
      case SW_CMP_ILT: return sext_val(ki, bits) < sext_val(ko, bits);
      case SW_CMP_IGE: return sext_val(ki, bits) >= sext_val(ko, bits);
      }
   }

   if (inner->kind == SW_CMP_ULT && outer->kind == SW_CMP_ULT)
      return ki <= ko;
   if (inner->kind == SW_CMP_UGE && outer->kind == SW_CMP_UGE)
      return ki >= ko;
   if (inner->kind == SW_CMP_ILT && outer->kind == SW_CMP_ILT)
      return sext_val(ki, bits) <= sext_val(ko, bits);
   if (inner->kind == SW_CMP_IGE && outer->kind == SW_CMP_IGE)
      return sext_val(ki, bits) >= sext_val(ko, bits);

   return false;
}

static unsigned
count_non_const_instrs_cf_list(struct exec_list *list, unsigned cap)
{
   unsigned cnt = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_load_const &&
                instr->type != nir_instr_type_phi &&
                instr->type != nir_instr_type_undef) {
               if (++cnt >= cap)
                  return cap;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         cnt += count_non_const_instrs_cf_list(&nif->then_list, cap - cnt);
         if (cnt >= cap)
            return cap;
         cnt += count_non_const_instrs_cf_list(&nif->else_list, cap - cnt);
         if (cnt >= cap)
            return cap;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         cnt += count_non_const_instrs_cf_list(&loop->body, cap - cnt);
         if (cnt >= cap)
            return cap;
         if (nir_loop_has_continue_construct(loop)) {
            cnt += count_non_const_instrs_cf_list(&loop->continue_list,
                                                  cap - cnt);
            if (cnt >= cap)
               return cap;
         }
         break;
      }
      default:
         break;
      }
   }
   return cnt;
}

struct rotate_phi_snap {
   nir_phi_instr *po;
   nir_def *v_small;
   nir_def *v_big1;
   nir_def *v_big2;
};

/* Rotate a tiny outlier arm out of a binary switch tree when its condition is
 * implied by the enclosing switch branch:
 *
 *   if (C1) { if (C2) { SMALL } else { BIG1 } } else { BIG2 }
 *     -> if (C2) { SMALL } else { if (C1) { BIG1 } else { BIG2 } }
 *
 * (and all 4 symmetric then/else polarities). Bubbling a small leaf arm to the
 * root of a large switch tree both cuts dispatch latency for that arm and lets
 * load/ALU hoisting and tail-merging converge across all remaining large arms.
 */
static nir_if *
try_hoist_trivial_switch_arm(nir_shader *shader, nir_function_impl *impl,
                             nir_if *outer)
{
   struct switch_cmp outer_cmp;
   if (!match_switch_cmp(outer->condition.ssa, &outer_cmp))
      return NULL;

   nir_block *pre_outer = nir_cf_node_as_block(nir_cf_node_prev(&outer->cf_node));
   nir_block *after_outer =
      nir_cf_node_as_block(nir_cf_node_next(&outer->cf_node));
   if (!pre_outer || !after_outer ||
       !block_is_reachable_local(pre_outer, impl) ||
       !block_is_reachable_local(after_outer, impl) ||
       nir_block_ends_in_jump(pre_outer))
      return NULL;

   for (unsigned outer_side = 0; outer_side < 2; outer_side++) {
      bool outer_in_then = (outer_side == 0);
      struct exec_list *arm_list =
         outer_in_then ? &outer->then_list : &outer->else_list;
      struct exec_list *big2_list =
         outer_in_then ? &outer->else_list : &outer->then_list;

      /* Arm must have exact 3 CF nodes: [pre_inner, inner, post_inner]. */
      nir_cf_node *n0 = cf_list_first(arm_list);
      if (!n0 || n0->type != nir_cf_node_block)
         continue;
      nir_cf_node *n1 = nir_cf_node_next(n0);
      if (!n1 || n1->type != nir_cf_node_if)
         continue;
      nir_cf_node *n2 = nir_cf_node_next(n1);
      if (!n2 || n2->type != nir_cf_node_block || !nir_cf_node_is_last(n2))
         continue;

      nir_block *pre_inner = nir_cf_node_as_block(n0);
      nir_if *inner = nir_cf_node_as_if(n1);
      nir_block *post_inner = nir_cf_node_as_block(n2);

      /* post_inner must contain ONLY phis and no jump. */
      if (nir_block_ends_in_jump(post_inner) ||
          !block_is_reachable_local(post_inner, impl))
         continue;
      bool post_has_non_phi = false;
      nir_foreach_instr(instr, post_inner) {
         if (instr->type != nir_instr_type_phi) {
            post_has_non_phi = true;
            break;
         }
      }
      if (post_has_non_phi)
         continue;

      /* pre_inner must contain at most SWITCH_OUTLIER_MAX_PRE_INSTRS pure
       * speculatable non-const instructions (no loads, phis, or side effects). */
      if (nir_block_ends_in_jump(pre_inner))
         continue;
      unsigned pre_non_const = 0;
      bool pre_ok = true;
      nir_foreach_instr(instr, pre_inner) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef) {
            continue;
         } else if (instr->type == nir_instr_type_alu &&
                    is_alu_pure_movable(nir_instr_as_alu(instr), true)) {
            pre_non_const++;
         } else if (instr->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(instr)->intrinsic ==
                       nir_intrinsic_load_preamble) {
            pre_non_const++;
         } else {
            pre_ok = false;
            break;
         }
         if (pre_non_const > SWITCH_OUTLIER_MAX_PRE_INSTRS) {
            pre_ok = false;
            break;
         }
      }
      if (!pre_ok)
         continue;

      struct switch_cmp inner_cmp;
      if (!match_switch_cmp(inner->condition.ssa, &inner_cmp))
         continue;
      if (inner_cmp.var != outer_cmp.var || inner_cmp.comp != outer_cmp.comp)
         continue;

      /* Check reachability and predecessors of both inner and outer merges. */
      nir_block *last_inner_then = nir_if_last_then_block(inner);
      nir_block *last_inner_else = nir_if_last_else_block(inner);
      nir_block *last_big2 = outer_in_then ? nir_if_last_else_block(outer)
                                           : nir_if_last_then_block(outer);
      if (!block_is_reachable_local(last_inner_then, impl) ||
          !block_is_reachable_local(last_inner_else, impl) ||
          !block_is_reachable_local(last_big2, impl) ||
          nir_block_ends_in_jump(last_inner_then) ||
          nir_block_ends_in_jump(last_inner_else) ||
          nir_block_ends_in_jump(last_big2))
         continue;
      if (!block_has_exact_two_preds(post_inner, last_inner_then,
                                     last_inner_else) ||
          !block_has_exact_two_preds(after_outer, post_inner, last_big2))
         continue;

      /* Check which side of inner is the small outlier arm. */
      unsigned t_cnt = count_non_const_instrs_cf_list(
         &inner->then_list, SWITCH_OUTLIER_MIN_BIG);
      unsigned e_cnt = count_non_const_instrs_cf_list(
         &inner->else_list, SWITCH_OUTLIER_MIN_BIG);

      bool small_in_then;
      unsigned small_cnt, big1_cnt;
      if (t_cnt <= SWITCH_OUTLIER_MAX_SMALL && e_cnt >= SWITCH_OUTLIER_MIN_BIG) {
         small_in_then = true;
         small_cnt = t_cnt;
         big1_cnt = e_cnt;
      } else if (e_cnt <= SWITCH_OUTLIER_MAX_SMALL &&
                 t_cnt >= SWITCH_OUTLIER_MIN_BIG) {
         small_in_then = false;
         small_cnt = e_cnt;
         big1_cnt = t_cnt;
      } else {
         continue;
      }

      unsigned big2_cnt =
         count_non_const_instrs_cf_list(big2_list, SWITCH_OUTLIER_MIN_BIG);
      if (big2_cnt < SWITCH_OUTLIER_MIN_BIG ||
          small_cnt * 4 > MIN2(big1_cnt, big2_cnt))
         continue;

      /* Verify small_cond => outer_domain so no extra boolean AND is needed. */
      struct switch_cmp outer_dom = outer_cmp;
      if (!outer_in_then)
         outer_dom.kind = invert_switch_cmp(outer_dom.kind);

      struct switch_cmp small_dom = inner_cmp;
      if (!small_in_then)
         small_dom.kind = invert_switch_cmp(small_dom.kind);

      if (!switch_cmp_implies(&small_dom, &outer_dom))
         continue;

      struct exec_list *small_list =
         small_in_then ? &inner->then_list : &inner->else_list;
      struct exec_list *big1_list =
         small_in_then ? &inner->else_list : &inner->then_list;
      nir_block *last_small =
         small_in_then ? last_inner_then : last_inner_else;
      nir_block *last_big1 =
         small_in_then ? last_inner_else : last_inner_then;

      if (cf_list_has_switch_blocker(small_list, false) ||
          cf_list_has_switch_blocker(big1_list, false) ||
          cf_list_has_switch_blocker(big2_list, false) ||
          cf_list_first_block_has_phi(small_list) ||
          cf_list_first_block_has_phi(big1_list) ||
          cf_list_first_block_has_phi(big2_list))
         continue;

      /* Ensure every phi in post_inner is only consumed by after_outer phis. */
      bool post_phis_ok = true;
      nir_foreach_phi(pi, post_inner) {
         nir_foreach_use_including_if(use, &pi->def) {
            if (nir_src_is_if(use)) {
               post_phis_ok = false;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block != after_outer || ui->type != nir_instr_type_phi) {
               post_phis_ok = false;
               break;
            }
         }
         if (!post_phis_ok)
            break;
      }
      if (!post_phis_ok)
         continue;

      /* Snapshot every merge phi in after_outer. */
      struct util_dynarray phi_snaps = UTIL_DYNARRAY_INIT;
      bool snaps_ok = true;
      nir_foreach_phi(po, after_outer) {
         nir_def *v_arm = phi_src_for_pred(po, post_inner);
         nir_def *v_big2 = phi_src_for_pred(po, last_big2);
         if (!v_arm || !v_big2) {
            snaps_ok = false;
            break;
         }

         nir_def *v_small = v_arm;
         nir_def *v_big1 = v_arm;
         if (nir_def_block(v_arm) == post_inner) {
            nir_phi_instr *pi = nir_instr_as_phi(nir_def_instr(v_arm));
            v_small = phi_src_for_pred(pi, last_small);
            v_big1 = phi_src_for_pred(pi, last_big1);
            if (!v_small || !v_big1) {
               snaps_ok = false;
               break;
            }
         } else if (block_is_inside_if(nir_def_block(v_arm), inner)) {
            snaps_ok = false;
            break;
         }

         struct rotate_phi_snap snap = {
            .po = po,
            .v_small = v_small,
            .v_big1 = v_big1,
            .v_big2 = v_big2,
         };
         util_dynarray_append(&phi_snaps, snap);
      }
      if (!snaps_ok) {
         util_dynarray_fini(&phi_snaps);
         continue;
      }

      /* All checks passed — commit rotation! */
      nir_def *outer_cond = outer->condition.ssa;
      nir_def *inner_cond = inner->condition.ssa;
      bool sink_outer_cond =
         nir_def_block(outer_cond) == pre_outer &&
         nir_def_instr(outer_cond)->type == nir_instr_type_alu &&
         list_is_singular(&outer_cond->uses);

      /* Hoist pre_inner instructions into pre_outer. */
      nir_cursor hoist_cur = nir_after_block_before_jump(pre_outer);
      nir_foreach_instr_safe(instr, pre_inner) {
         nir_instr_remove(instr);
         nir_instr_insert(hoist_cur, instr);
         hoist_cur = nir_after_instr(instr);
      }

      /* Extract the three subtrees before building new_outer/new_inner. */
      nir_cf_list cf_small, cf_big1, cf_big2;
      nir_cf_extract(&cf_small, nir_before_cf_list(small_list),
                     nir_after_cf_list(small_list));
      nir_cf_extract(&cf_big1, nir_before_cf_list(big1_list),
                     nir_after_cf_list(big1_list));
      nir_cf_extract(&cf_big2, nir_before_cf_list(big2_list),
                     nir_after_cf_list(big2_list));

      nir_if *new_outer = nir_if_create(impl);
      new_outer->condition = nir_src_for_ssa(inner_cond);
      nir_cf_node_insert(nir_before_cf_node(&outer->cf_node),
                         &new_outer->cf_node);

      struct exec_list *new_small_list =
         small_in_then ? &new_outer->then_list : &new_outer->else_list;
      struct exec_list *new_other_list =
         small_in_then ? &new_outer->else_list : &new_outer->then_list;

      nir_cf_reinsert(&cf_small, nir_after_cf_list(new_small_list));

      nir_if *new_inner = nir_if_create(impl);
      new_inner->condition = nir_src_for_ssa(outer_cond);
      nir_cf_node_insert(nir_after_cf_list(new_other_list),
                         &new_inner->cf_node);

      nir_cf_reinsert(&cf_big1,
                      nir_after_cf_list(outer_in_then ? &new_inner->then_list
                                                      : &new_inner->else_list));
      nir_cf_reinsert(&cf_big2,
                      nir_after_cf_list(outer_in_then ? &new_inner->else_list
                                                      : &new_inner->then_list));

      nir_block *new_last_small = small_in_then
                                     ? nir_if_last_then_block(new_outer)
                                     : nir_if_last_else_block(new_outer);
      nir_block *new_last_big1 = outer_in_then
                                    ? nir_if_last_then_block(new_inner)
                                    : nir_if_last_else_block(new_inner);
      nir_block *new_last_big2 = outer_in_then
                                    ? nir_if_last_else_block(new_inner)
                                    : nir_if_last_then_block(new_inner);
      nir_block *new_inner_merge =
         nir_cf_node_as_block(nir_cf_node_next(&new_inner->cf_node));
      nir_block *new_outer_merge =
         nir_cf_node_as_block(nir_cf_node_next(&new_outer->cf_node));

      util_dynarray_foreach(&phi_snaps, struct rotate_phi_snap, s) {
         nir_def *v_big;
         if (s->v_big1 == s->v_big2) {
            v_big = s->v_big1;
         } else {
            nir_phi_instr *p_big = nir_phi_instr_create(shader);
            nir_def_init(&p_big->instr, &p_big->def, s->po->def.num_components,
                         s->po->def.bit_size);
            nir_phi_instr_add_src(p_big, new_last_big1, s->v_big1);
            nir_phi_instr_add_src(p_big, new_last_big2, s->v_big2);
            nir_instr_insert(nir_before_block(new_inner_merge), &p_big->instr);
            v_big = &p_big->def;
         }

         nir_phi_instr *p_top = nir_phi_instr_create(shader);
         nir_def_init(&p_top->instr, &p_top->def, s->po->def.num_components,
                      s->po->def.bit_size);
         nir_def_rewrite_uses(&s->po->def, &p_top->def);
         nir_phi_instr_add_src(p_top, new_last_small, s->v_small);
         nir_phi_instr_add_src(p_top, new_inner_merge, v_big);
         nir_instr_insert(nir_before_block(new_outer_merge), &p_top->instr);
         nir_instr_remove(&s->po->instr);
      }

      util_dynarray_fini(&phi_snaps);

      /* Delete the emptied old outer if and stitch new_outer_merge with
       * after_outer. */
      nir_cf_list dead;
      nir_cf_extract(&dead, nir_before_cf_node(&outer->cf_node),
                     nir_after_cf_node(&outer->cf_node));
      nir_cf_delete(&dead);

      /* Sink single-use outer_cond right before new_inner so the small arm
       * neither computes it nor keeps its predicate live across SMALL. */
      if (sink_outer_cond) {
         nir_instr *ci = nir_def_instr(outer_cond);
         nir_instr_remove(ci);
         nir_instr_insert(nir_before_cf_node(&new_inner->cf_node), ci);
      }

      return new_outer;
   }

   return NULL;
}

static bool
hoist_trivial_switch_arm_in_cf_list(nir_shader *shader, nir_function_impl *impl,
                                    struct exec_list *list)
{
   bool progress = false;

   nir_cf_node *node = cf_list_first(list);
   while (node) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Bottom-up so tiny outlier arms bubble all the way up a switch tree
          * in a single pass. */
         progress |=
            hoist_trivial_switch_arm_in_cf_list(shader, impl, &nif->then_list);
         progress |=
            hoist_trivial_switch_arm_in_cf_list(shader, impl, &nif->else_list);

         nir_if *replacement = try_hoist_trivial_switch_arm(shader, impl, nif);
         if (replacement) {
            progress = true;
            node = nir_cf_node_next(&replacement->cf_node);
         } else {
            node = nir_cf_node_next(node);
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            hoist_trivial_switch_arm_in_cf_list(shader, impl, &loop->body);
         if (nir_loop_has_continue_construct(loop))
            progress |= hoist_trivial_switch_arm_in_cf_list(
               shader, impl, &loop->continue_list);
         node = nir_cf_node_next(node);
         break;
      }
      default:
         node = nir_cf_node_next(node);
         break;
      }
   }

   return progress;
}

static bool
normalize_switch_cf_impl(nir_shader *shader, nir_function_impl *impl)
{
   bool progress = false;
   progress |=
      nest_mutually_exclusive_in_cf_list(shader, impl, &impl->body, NULL);
   progress |= hoist_trivial_switch_arm_in_cf_list(shader, impl, &impl->body);
   return progress;
}

bool
agx_nir_opt_normalize_switch_cf(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      if (normalize_switch_cf_impl(shader, impl)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

bool
agx_nir_opt_tail_merge_if_ex(nir_shader *shader, bool normalize_switches)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      if (normalize_switches && !impl->function->is_preamble)
         impl_progress |= normalize_switch_cf_impl(shader, impl);

      bool divergence_valid = false;
      if (tail_merge_cf_list(shader, impl, &impl->body, &divergence_valid))
         impl_progress = true;

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}

bool
agx_nir_opt_tail_merge_if(nir_shader *shader)
{
   return agx_nir_opt_tail_merge_if_ex(shader, true);
}

/* Only retry the enclosing branch of an isolated loop pair. Merging a tail
 * when another loop is present can extend live ranges and lower occupancy.
 * Leave the preamble and any unrelated branches alone.
 */
bool
agx_nir_opt_tail_merge_loop_pair(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_cf_node *parents[2];
   unsigned count = 0;

   nir_foreach_loop(loop, impl) {
      if (count == ARRAY_SIZE(parents))
         return nir_no_progress(impl);
      parents[count++] = loop->cf_node.parent;
   }

   if (count != 2)
      return nir_no_progress(impl);

   /* Each loop may have its own guard. Matching suffixes have equal
    * nesting depth, so walk both arms up to their common branch together.
    */
   nir_cf_node *parent = parents[0], *other = parents[1];
   while (parent != other) {
      if (parent->type != nir_cf_node_if || other->type != nir_cf_node_if)
         return nir_no_progress(impl);
      parent = parent->parent;
      other = other->parent;
   }
   if (parent->type != nir_cf_node_if)
      return nir_no_progress(impl);

   bool divergence_valid = false;
   if (!try_tail_merge_if(shader, impl, nir_cf_node_as_if(parent),
                          &divergence_valid, true, NULL))
      return nir_no_progress(impl);

   /* try_tail_merge_if invalidated the entrypoint. Preserve the untouched
    * preamble and any other functions for the shader-wide pass validator.
    */
   nir_foreach_function_impl(other_impl, shader) {
      if (other_impl != impl)
         nir_no_progress(other_impl);
   }

   return true;
}

#define AGX_HOIST_IF_COMMON_MAX_PAIRS 64

struct hoist_if_pair {
   nir_instr *t;
   nir_instr *e;
};

static bool
hoist_if_instr_eligible(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         return false;
      default:
         return true;
      }
   }
   default:
      return false;
   }
}

static bool
hoist_if_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
      return true;
   default:
      return false;
   }
}

static int
hoist_if_find_then_pair(const struct hoist_if_pair *pairs, unsigned n_pairs,
                        const nir_def *def)
{
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (nir_instr_def(pairs[i].t) == def)
         return (int)i;
   }
   return -1;
}

static int
hoist_if_find_else_pair(const struct hoist_if_pair *pairs, unsigned n_pairs,
                        const nir_instr *instr)
{
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].e == instr)
         return (int)i;
   }
   return -1;
}

static bool
hoist_if_defs_match(nir_def *d1, nir_def *d2, nir_block *pre_blk,
                    const struct hoist_if_pair *pairs, unsigned n_pairs)
{
   if (d1 == d2 && nir_block_dominates(nir_def_block(d1), pre_blk))
      return true;
   int idx = hoist_if_find_then_pair(pairs, n_pairs, d1);
   return idx >= 0 && nir_instr_def(pairs[idx].e) == d2;
}

static bool
hoist_if_alu_srcs_match(const nir_alu_instr *a1, unsigned s1,
                        const nir_alu_instr *a2, unsigned s2,
                        nir_block *pre_blk, const struct hoist_if_pair *pairs,
                        unsigned n_pairs)
{
   unsigned comps = nir_ssa_alu_instr_src_components(a1, s1);
   if (comps != nir_ssa_alu_instr_src_components(a2, s2))
      return false;
   for (unsigned c = 0; c < comps; ++c) {
      if (a1->src[s1].swizzle[c] != a2->src[s2].swizzle[c])
         return false;
   }
   return hoist_if_defs_match(a1->src[s1].src.ssa, a2->src[s2].src.ssa, pre_blk,
                              pairs, n_pairs);
}

static bool
hoist_if_instrs_match(const nir_instr *ti, const nir_instr *ei,
                      nir_block *pre_blk, const struct hoist_if_pair *pairs,
                      unsigned n_pairs)
{
   if (ti->type != ei->type)
      return false;

   switch (ti->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *c1 = nir_instr_as_load_const(ti);
      const nir_load_const_instr *c2 = nir_instr_as_load_const(ei);
      return c1->def.num_components == c2->def.num_components &&
             c1->def.bit_size == c2->def.bit_size &&
             memcmp(c1->value, c2->value,
                    c1->def.num_components * sizeof(nir_const_value)) == 0;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *i1 = nir_instr_as_intrinsic(ti);
      const nir_intrinsic_instr *i2 = nir_instr_as_intrinsic(ei);
      return i1->intrinsic == nir_intrinsic_load_preamble &&
             i2->intrinsic == nir_intrinsic_load_preamble &&
             i1->def.num_components == i2->def.num_components &&
             i1->def.bit_size == i2->def.bit_size &&
             nir_intrinsic_base(i1) == nir_intrinsic_base(i2);
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *a1 = nir_instr_as_alu(ti);
      const nir_alu_instr *a2 = nir_instr_as_alu(ei);
      if (a1->op != a2->op ||
          a1->def.num_components != a2->def.num_components ||
          a1->def.bit_size != a2->def.bit_size ||
          a1->fp_math_ctrl != a2->fp_math_ctrl ||
          a1->no_signed_wrap != a2->no_signed_wrap ||
          a1->no_unsigned_wrap != a2->no_unsigned_wrap)
         return false;

      unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
      bool direct = true;
      for (unsigned s = 0; s < num_inputs; ++s) {
         if (!hoist_if_alu_srcs_match(a1, s, a2, s, pre_blk, pairs, n_pairs)) {
            direct = false;
            break;
         }
      }
      if (direct)
         return true;

      if (nir_op_infos[a1->op].algebraic_properties & NIR_OP_IS_2SRC_COMMUTATIVE) {
         if (hoist_if_alu_srcs_match(a1, 0, a2, 1, pre_blk, pairs, n_pairs) &&
             hoist_if_alu_srcs_match(a1, 1, a2, 0, pre_blk, pairs, n_pairs)) {
            bool rest = true;
            for (unsigned s = 2; s < num_inputs; ++s) {
               if (!hoist_if_alu_srcs_match(a1, s, a2, s, pre_blk, pairs,
                                            n_pairs)) {
                  rest = false;
                  break;
               }
            }
            if (rest)
               return true;
         }
      }
      return false;
   }
   default:
      return false;
   }
}

static bool
hoist_if_then_srcs_ready(const nir_instr *ti, nir_block *pre_blk,
                         const struct hoist_if_pair *pairs, unsigned n_pairs)
{
   if (ti->type != nir_instr_type_alu)
      return true;
   const nir_alu_instr *a1 = nir_instr_as_alu(ti);
   unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
   for (unsigned s = 0; s < num_inputs; ++s) {
      nir_def *sd = a1->src[s].src.ssa;
      if (!nir_block_dominates(nir_def_block(sd), pre_blk) &&
          hoist_if_find_then_pair(pairs, n_pairs, sd) < 0)
         return false;
   }
   return true;
}

static bool
try_hoist_if_common_alu(nir_if *nif)
{
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_block *pre_blk = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   if (!then_blk || !else_blk || !pre_blk ||
       nir_block_is_unreachable(then_blk) ||
       nir_block_is_unreachable(else_blk) ||
       exec_list_is_empty(&then_blk->instr_list) ||
       exec_list_is_empty(&else_blk->instr_list))
      return false;

   struct hoist_if_pair pairs[AGX_HOIST_IF_COMMON_MAX_PAIRS];
   unsigned n_pairs = 0;

   nir_foreach_instr(ti, then_blk) {
      if (n_pairs >= AGX_HOIST_IF_COMMON_MAX_PAIRS)
         break;
      if (!hoist_if_instr_eligible(ti) ||
          !hoist_if_then_srcs_ready(ti, pre_blk, pairs, n_pairs))
         continue;

      nir_foreach_instr(ei, else_blk) {
         if (!hoist_if_instr_eligible(ei) ||
             hoist_if_find_else_pair(pairs, n_pairs, ei) >= 0)
            continue;
         if (hoist_if_instrs_match(ti, ei, pre_blk, pairs, n_pairs)) {
            pairs[n_pairs++] = (struct hoist_if_pair){.t = ti, .e = ei};
            break;
         }
      }
   }

   unsigned alu_pairs = 0;
   unsigned sfu_pairs = 0;
   unsigned exported_halves = 0;

   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].t->type != nir_instr_type_alu)
         continue;
      alu_pairs++;
      if (hoist_if_is_sfu(nir_instr_as_alu(pairs[i].t)->op))
         sfu_pairs++;

      bool exported = false;
      nir_def *td = nir_instr_def(pairs[i].t);
      nir_foreach_use_including_if(use, td) {
         if (nir_src_is_if(use) ||
             hoist_if_find_then_pair(pairs, n_pairs,
                                     nir_instr_def(nir_src_use_instr(use))) < 0) {
            exported = true;
            break;
         }
      }
      if (!exported) {
         nir_def *ed = nir_instr_def(pairs[i].e);
         nir_foreach_use_including_if(use, ed) {
            if (nir_src_is_if(use) ||
                hoist_if_find_else_pair(pairs, n_pairs,
                                        nir_src_use_instr(use)) < 0) {
               exported = true;
               break;
            }
         }
      }
      if (exported) {
         unsigned halves =
            td->num_components * DIV_ROUND_UP(td->bit_size, 16);
         exported_halves += halves ? util_next_power_of_two(halves) : 0;
      }
   }

   if ((alu_pairs < 4 && (sfu_pairs == 0 || alu_pairs < 2)) ||
       exported_halves > 8)
      return false;

   /* Count pre-branch GPR inputs that die completely once the matched pairs
    * hoist before the branch so we never inflate live-through pressure across
    * tight if/else diamonds for small subexpressions. */
   nir_def *seen_inputs[AGX_HOIST_IF_COMMON_MAX_PAIRS * 2];
   unsigned n_seen_inputs = 0;
   unsigned freed_input_halves = 0;
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].t->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *a1 = nir_instr_as_alu(pairs[i].t);
      unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
      for (unsigned s = 0; s < num_inputs; ++s) {
         nir_def *sd = a1->src[s].src.ssa;
         if (!nir_block_dominates(nir_def_block(sd), pre_blk))
            continue;
         nir_instr *si = nir_def_instr(sd);
         if (si->type == nir_instr_type_load_const ||
             si->type == nir_instr_type_undef ||
             (si->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(si)->intrinsic ==
                 nir_intrinsic_load_preamble))
            continue;
         bool dup = false;
         for (unsigned k = 0; k < n_seen_inputs; ++k) {
            if (seen_inputs[k] == sd) {
               dup = true;
               break;
            }
         }
         if (dup || n_seen_inputs >= ARRAY_SIZE(seen_inputs))
            continue;
         seen_inputs[n_seen_inputs++] = sd;

         bool all_in_pairs = true;
         nir_foreach_use_including_if(use, sd) {
            if (nir_src_is_if(use)) {
               all_in_pairs = false;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (hoist_if_find_then_pair(pairs, n_pairs, nir_instr_def(ui)) < 0 &&
                hoist_if_find_else_pair(pairs, n_pairs, ui) < 0) {
               all_in_pairs = false;
               break;
            }
         }
         if (all_in_pairs) {
            unsigned halves =
               sd->num_components * DIV_ROUND_UP(sd->bit_size, 16);
            freed_input_halves += halves ? util_next_power_of_two(halves) : 0;
         }
      }
   }

   unsigned max_net_growth = (alu_pairs >= 20) ? 2 : 0;
   if (exported_halves > freed_input_halves + max_net_growth)
      return false;

   nir_cursor cur = nir_after_block_before_jump(pre_blk);
   for (unsigned i = 0; i < n_pairs; ++i) {
      nir_instr *ti = pairs[i].t;
      nir_instr *ei = pairs[i].e;
      nir_instr_remove(ti);
      nir_instr_insert(cur, ti);
      cur = nir_after_instr(ti);
      nir_def_rewrite_uses(nir_instr_def(ei), nir_instr_def(ti));
      nir_instr_remove(ei);
   }

   return true;
}

static bool
hoist_if_common_in_cf_list(struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Bottom-up so common ALU hoisted from inner switch arms climbs
          * enclosing branches in a single pass. */
         progress |= hoist_if_common_in_cf_list(&nif->then_list);
         progress |= hoist_if_common_in_cf_list(&nif->else_list);
         progress |= try_hoist_if_common_alu(nif);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_if_common_in_cf_list(&loop->body);
         progress |= hoist_if_common_in_cf_list(&loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/*
 * Hoist identical pure ALU subexpressions (along with their local constants
 * and preamble loads) out of both entry blocks of an if/else branch into the
 * predecessor block. Because both arms unconditionally evaluate the expression
 * before any branch-local control flow, hoisting never speculates and removes
 * duplicate execution whenever a subgroup diverges across the branch, while
 * capping the number of live halves exported into the arms (<= 8 halves).
 */
bool
agx_nir_opt_hoist_if_common_alu(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      bool cfg_changed = normalize_switch_cf_impl(shader, impl);
      nir_metadata_require(impl, nir_metadata_dominance);

      bool hoisted = hoist_if_common_in_cf_list(&impl->body);
      if (cfg_changed) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else if (hoisted) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

#define AGX_SINK_PHI_BCSEL_MAX_PHIS 64

struct phi_bcsel_match {
   nir_phi_instr *phi;
   nir_def *c_then; /* NULL => constant bool (inv_then) */
   bool inv_then;
   nir_def *c_else; /* NULL => constant bool (inv_else) */
   bool inv_else;
   nir_def *a;
   nir_def *b;
   bool both_arms_single_use_bcsel;
   unsigned group;
};

static bool
match_arm_scalar_bcsel(nir_def *val, nir_block *arm_blk, nir_block *pre_blk,
                       nir_def **cond_out, nir_def **a_out, nir_def **b_out,
                       bool *single_use_out)
{
   if (val->num_components != 1 || nir_def_block(val) != arm_blk)
      return false;
   nir_instr *instr = nir_def_instr(val);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel)
      return false;

   nir_def *c = alu->src[0].src.ssa;
   nir_def *a = alu->src[1].src.ssa;
   nir_def *b = alu->src[2].src.ssa;
   if (c->bit_size != 1 || c->num_components != 1 || alu->src[0].swizzle[0] != 0 ||
       a->num_components != 1 || alu->src[1].swizzle[0] != 0 ||
       b->num_components != 1 || alu->src[2].swizzle[0] != 0)
      return false;
   if (!nir_block_dominates(nir_def_block(a), pre_blk) ||
       !nir_block_dominates(nir_def_block(b), pre_blk))
      return false;

   *cond_out = c;
   *a_out = a;
   *b_out = b;
   *single_use_out = list_is_singular(&val->uses);
   return true;
}

static bool
try_sink_phi_bcsel_if(nir_builder *b, nir_if *nif, bool in_loop)
{
   nir_block *pre_blk = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *then_pred = nir_if_last_then_block(nif);
   nir_block *else_pred = nir_if_last_else_block(nif);
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   if (!pre_blk || !then_pred || !else_pred || !merge ||
       nir_block_is_unreachable(then_pred) ||
       nir_block_is_unreachable(else_pred) ||
       nir_block_is_unreachable(merge) ||
       nir_block_ends_in_jump(then_pred) ||
       nir_block_ends_in_jump(else_pred))
      return false;

   struct phi_bcsel_match matches[AGX_SINK_PHI_BCSEL_MAX_PHIS];
   unsigned n_matches = 0;

   struct {
      nir_def *c_then;
      bool inv_then;
      nir_def *c_else;
      bool inv_else;
      unsigned count;
      bool any_both_single;
   } groups[AGX_SINK_PHI_BCSEL_MAX_PHIS];
   unsigned n_groups = 0;

   nir_foreach_phi(phi, merge) {
      if (n_matches >= AGX_SINK_PHI_BCSEL_MAX_PHIS)
         break;
      if (phi->def.num_components != 1 || phi->def.bit_size == 1)
         continue;

      nir_def *vt = phi_src_for_pred(phi, then_pred);
      nir_def *ve = phi_src_for_pred(phi, else_pred);
      if (!vt || !ve || vt == ve)
         continue;

      nir_def *ct = NULL, *at = NULL, *bt = NULL;
      nir_def *ce = NULL, *ae = NULL, *be = NULL;
      bool su_t = false, su_e = false;
      bool mt = match_arm_scalar_bcsel(vt, then_pred, pre_blk, &ct, &at, &bt,
                                       &su_t);
      bool me = match_arm_scalar_bcsel(ve, else_pred, pre_blk, &ce, &ae, &be,
                                       &su_e);

      struct phi_bcsel_match m = {.phi = phi};
      bool ok = false;

      if (mt && me) {
         if (at == ae && bt == be) {
            m.c_then = ct;
            m.inv_then = false;
            m.c_else = ce;
            m.inv_else = false;
            m.a = at;
            m.b = bt;
            m.both_arms_single_use_bcsel = su_t && su_e;
            ok = true;
         } else if (at == be && bt == ae) {
            m.c_then = ct;
            m.inv_then = false;
            m.c_else = ce;
            m.inv_else = true;
            m.a = at;
            m.b = bt;
            m.both_arms_single_use_bcsel = su_t && su_e;
            ok = true;
         }
      } else if (!in_loop && mt && su_t && (ve == bt || ve == at)) {
         m.c_then = ct;
         m.inv_then = false;
         m.c_else = NULL;
         m.inv_else = (ve == at);
         m.a = at;
         m.b = bt;
         ok = true;
      } else if (!in_loop && me && su_e && (vt == be || vt == ae)) {
         m.c_then = NULL;
         m.inv_then = (vt == ae);
         m.c_else = ce;
         m.inv_else = false;
         m.a = ae;
         m.b = be;
         ok = true;
      }

      if (!ok)
         continue;

      unsigned g = n_groups;
      for (unsigned i = 0; i < n_groups; ++i) {
         if (groups[i].c_then == m.c_then &&
             groups[i].inv_then == m.inv_then &&
             groups[i].c_else == m.c_else &&
             groups[i].inv_else == m.inv_else) {
            g = i;
            break;
         }
      }
      if (g == n_groups) {
         groups[n_groups].c_then = m.c_then;
         groups[n_groups].inv_then = m.inv_then;
         groups[n_groups].c_else = m.c_else;
         groups[n_groups].inv_else = m.inv_else;
         groups[n_groups].count = 0;
         groups[n_groups].any_both_single = false;
         n_groups++;
      }
      groups[g].count++;
      groups[g].any_both_single |= m.both_arms_single_use_bcsel;
      m.group = g;
      matches[n_matches++] = m;
   }

   bool progress = false;
   for (unsigned g = 0; g < n_groups; ++g) {
      if (groups[g].count < 2 && !groups[g].any_both_single)
         continue;

      b->cursor = nir_after_block_before_jump(then_pred);
      nir_def *cond_t;
      if (!groups[g].c_then)
         cond_t = nir_imm_bool(b, groups[g].inv_then);
      else if (groups[g].inv_then)
         cond_t = nir_inot(b, groups[g].c_then);
      else
         cond_t = groups[g].c_then;

      b->cursor = nir_after_block_before_jump(else_pred);
      nir_def *cond_e;
      if (!groups[g].c_else)
         cond_e = nir_imm_bool(b, groups[g].inv_else);
      else if (groups[g].inv_else)
         cond_e = nir_inot(b, groups[g].c_else);
      else
         cond_e = groups[g].c_else;

      nir_phi_instr *cphi = nir_phi_instr_create(b->shader);
      nir_def_init(&cphi->instr, &cphi->def, 1, 1);
      nir_phi_instr_add_src(cphi, then_pred, cond_t);
      nir_phi_instr_add_src(cphi, else_pred, cond_e);
      nir_instr_insert(nir_before_block(merge), &cphi->instr);

      b->cursor = nir_after_phis(merge);
      for (unsigned i = 0; i < n_matches; ++i) {
         if (matches[i].group != g)
            continue;
         nir_def *sel =
            nir_bcsel(b, &cphi->def, matches[i].a, matches[i].b);
         nir_def_rewrite_uses(&matches[i].phi->def, sel);
         nir_instr_remove(&matches[i].phi->instr);
      }
      progress = true;
   }

   return progress;
}

static bool
sink_phi_bcsel_in_cf_list(nir_builder *b, struct exec_list *list, bool in_loop)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Process inner branches first so sunk bcsels become visible to the
          * enclosing branch's merge phis in the same pass. */
         progress |= sink_phi_bcsel_in_cf_list(b, &nif->then_list, in_loop);
         progress |= sink_phi_bcsel_in_cf_list(b, &nif->else_list, in_loop);
         progress |= try_sink_phi_bcsel_if(b, nif, in_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= sink_phi_bcsel_in_cf_list(b, &loop->body, true);
         progress |= sink_phi_bcsel_in_cf_list(b, &loop->continue_list, true);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/*
 * Sink shared-condition bcsel trees across if/else merge phis:
 *
 *    phi(then: bcsel(c1, A, B), else: bcsel(c2, A, B))
 *       -> bcsel(phi(then: c1, else: c2), A, B)
 *
 * and likewise when one arm passes A or B directly or swaps (B, A). When many
 * wide (32-bit) phis select between pre-branch values under a small number of
 * per-arm boolean predicates, this collapses dozens of 32-bit phis into a
 * handful of 1-bit boolean phis, eliminates duplicate arm selects, and lets
 * the pre-branch inputs die in place at the merge block instead of staying
 * live alongside all arm outputs across divergent if/else execution.
 *
 * Inside loops, skip the one-arm (pass-through) case: sinking selects out of a
 * guarded arm into the unconditional loop merge executes them on every
 * pass-through iteration and breaks loop-phi coalescing. Two-arm matches still
 * sink inside loops because both arms already execute selects.
 */
bool
agx_nir_opt_sink_phi_bcsel(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      if (sink_phi_bcsel_in_cf_list(&b, &impl->body, false)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
