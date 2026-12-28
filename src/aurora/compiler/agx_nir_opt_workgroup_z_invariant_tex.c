/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Deduplicate z-invariant explicit-LOD texture regions across the Z slices of
 * a 3D compute workgroup (`workgroup_size[2] >= 2`).
 *
 * Volumetric and froxel compute shaders commonly launch a 3D workgroup (for
 * example 4x4x4) where every Z slice along the same (local_x, local_y) column
 * evaluates an identical 2D texture pyramid or fetch-and-reduce block (such as
 * a 3x3 depth-max footprint) guarded by a top-level `if (cond)`. Because the
 * coordinates and inputs depend only on X, Y, and workgroup-uniform values, all
 * `workgroup_size[2]` slices issue identical texture fetches.
 *
 * When a top-level `if (cond)` has a single-block pure `then` arm containing
 * >= 4 explicit-LOD texture instructions whose results are transitively
 * independent of Z and export 1..4 32-bit scalar values via merge-block phis:
 *   - Elect only the `local_invocation_id.z == 0` slice (Wx * Wy lanes) to
 *     evaluate the texture region and publish each exported scalar into a
 *     small threadgroup-memory table indexed by `lid.x + lid.y * Wx`.
 *   - If `cond` is not workgroup-uniform, first reduce `cond` across subgroups
 *     with `ballot` + per-subgroup threadgroup flags so workgroups where no
 *     invocation satisfies `cond` skip both the texture region and the second
 *     barrier.
 *   - All invocations with `cond` true read their `(lid.x, lid.y)` column's
 *     result from threadgroup memory.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#define MIN_TEX_OPS        4u
#define MAX_EXPORT_SCALARS 4u
#define MAX_XY_LANES       64u
#define MAX_SHARED_BYTES   16384u

enum inv_state {
   INV_UNKNOWN = 0,
   INV_VISITING = 1,
   INV_YES = 2,
   INV_NO = 3,
};

static bool
tex_op_is_explicit_lod(nir_texop op)
{
   switch (op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txl:
   case nir_texop_tg4:
   case nir_texop_txd:
      return true;
   default:
      return false;
   }
}

static bool
tex_src_is_descriptor(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
   case nir_tex_src_texture_offset:
   case nir_tex_src_sampler_offset:
   case nir_tex_src_texture_handle:
   case nir_tex_src_sampler_handle:
      return true;
   default:
      return false;
   }
}

struct inv_ctx {
   uint8_t *memo;
   unsigned n_defs;
   bool require_wg_uniform;
};

static bool scalar_is_inv(nir_def *def, unsigned comp, struct inv_ctx *ctx);

static bool
def_all_comps_inv(nir_def *def, struct inv_ctx *ctx)
{
   if (def->num_components > 4)
      return false;
   for (unsigned c = 0; c < def->num_components; c++) {
      if (!scalar_is_inv(def, c, ctx))
         return false;
   }
   return true;
}

static bool
scalar_is_inv(nir_def *def, unsigned comp, struct inv_ctx *ctx)
{
   if (!def || comp >= 4 || def->index >= ctx->n_defs)
      return false;

   uint8_t *slot = &ctx->memo[def->index * 4 + comp];
   if (*slot == INV_YES)
      return true;
   if (*slot == INV_NO || *slot == INV_VISITING)
      return false;

   *slot = INV_VISITING;

   nir_instr *instr = nir_def_instr(def);
   bool ok = false;

   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;

   case nir_instr_type_undef:
      /* An undef SSA value may materialize differently per lane, so never
       * treat it as workgroup-uniform (e.g., for barrier-guarded conditions
       * or descriptor handles). */
      ok = !ctx->require_wg_uniform;
      break;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec(alu->op)) {
         if (comp < nir_op_infos[alu->op].num_inputs) {
            ok = scalar_is_inv(alu->src[comp].src.ssa,
                               alu->src[comp].swizzle[0], ctx);
         }
      } else if (nir_op_infos[alu->op].output_size == 0) {
         ok = true;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (nir_op_infos[alu->op].input_sizes[i] == 0) {
               if (!scalar_is_inv(alu->src[i].src.ssa,
                                  alu->src[i].swizzle[comp], ctx)) {
                  ok = false;
                  break;
               }
            } else {
               const unsigned ncomp = nir_ssa_alu_instr_src_components(alu, i);
               for (unsigned c = 0; c < ncomp; c++) {
                  if (!scalar_is_inv(alu->src[i].src.ssa,
                                     alu->src[i].swizzle[c], ctx)) {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
            }
         }
      } else {
         ok = true;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            const unsigned ncomp = nir_ssa_alu_instr_src_components(alu, i);
            for (unsigned c = 0; c < ncomp; c++) {
               if (!scalar_is_inv(alu->src[i].src.ssa, alu->src[i].swizzle[c],
                                  ctx)) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               break;
         }
      }
      break;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_work_dim:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_preamble:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 0);
         ok = true;
         break;

      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 0);
         ok = !ctx->require_wg_uniform && comp < 2;
         break;

      case nir_intrinsic_load_vbo_base_agx:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant: {
         ok = true;
         const unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
         for (unsigned i = 0; i < nsrc; i++) {
            if (!def_all_comps_inv(intr->src[i].ssa, ctx)) {
               ok = false;
               break;
            }
         }
         break;
      }

      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_ssbo: {
         const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
         if ((acc & ACCESS_NON_WRITEABLE) && (acc & ACCESS_CAN_REORDER)) {
            ok = true;
            const unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
            for (unsigned i = 0; i < nsrc; i++) {
               if (!def_all_comps_inv(intr->src[i].ssa, ctx)) {
                  ok = false;
                  break;
               }
            }
         }
         break;
      }

      default:
         ok = false;
         break;
      }
      break;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!tex->is_sparse && tex_op_is_explicit_lod(tex->op)) {
         ok = true;
         for (unsigned i = 0; i < tex->num_srcs; i++) {
            if (!def_all_comps_inv(tex->src[i].src.ssa, ctx)) {
               ok = false;
               break;
            }
         }
      }
      break;
   }

   default:
      ok = false;
      break;
   }

   *slot = ok ? INV_YES : INV_NO;
   return ok;
}

static bool
cf_node_has_early_exit(nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt)
               return true;
         } else if (instr->type == nir_instr_type_call ||
                    instr->type == nir_instr_type_cmat_call) {
            return true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_terminate ||
                op == nir_intrinsic_terminate_if ||
                op == nir_intrinsic_demote || op == nir_intrinsic_demote_if)
               return true;
         }
      }
      return false;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      return false;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      return false;
   }
   default:
      return true;
   }
}

static bool
instr_allowed_in_region(nir_instr *instr, struct inv_ctx *z_ctx,
                        struct inv_ctx *wg_ctx, unsigned *tex_count)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      return def_all_comps_inv(&alu->def, z_ctx);
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (tex->is_sparse || !tex_op_is_explicit_lod(tex->op))
         return false;
      /* Texture and sampler descriptors must be workgroup-uniform so
       * executing on `lid.z == 0` when another slice in the same workgroup
       * satisfied `cond` never dereferences an uninitialized binding. */
      for (unsigned i = 0; i < tex->num_srcs; i++) {
         if (tex_src_is_descriptor(tex->src[i].src_type) &&
             !def_all_comps_inv(tex->src[i].src.ssa, wg_ctx))
            return false;
      }
      if (!def_all_comps_inv(&tex->def, z_ctx))
         return false;
      (*tex_count)++;
      return true;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_work_dim:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
         return def_all_comps_inv(&intr->def, z_ctx);

      case nir_intrinsic_load_vbo_base_agx:
         if (!nir_src_is_const(intr->src[0]))
            return false;
         return def_all_comps_inv(&intr->def, z_ctx);

      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
         /* Avoid speculative OOB reads on inactive `lid.z == 0` lanes when
          * `cond` is not workgroup-uniform. */
         if (!nir_src_is_const(intr->src[0]) &&
             !(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            return false;
         return def_all_comps_inv(&intr->def, z_ctx);

      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
         if (!(nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
            return false;
         return def_all_comps_inv(&intr->def, z_ctx);

      default:
         return false;
      }
   }

   default:
      return false;
   }
}

static nir_def *
make_shared_offset(nir_builder *b, unsigned base_bytes, nir_def *elem_idx)
{
   if (b->shader->info.shared_element_index_agx) {
      nir_def *elem = nir_iadd_imm(b, elem_idx, base_bytes / 4u);
      return nir_u2u16(b, elem);
   }
   return nir_iadd_imm(b, nir_ishl_imm(b, elem_idx, 2), base_bytes);
}

static nir_def *
make_shared_const_offset(nir_builder *b, unsigned base_bytes, unsigned elem_idx)
{
   if (b->shader->info.shared_element_index_agx)
      return nir_imm_intN_t(b, base_bytes / 4u + elem_idx, 16);
   return nir_imm_int(b, base_bytes + elem_idx * 4u);
}

static void
emit_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static nir_def *
compute_xy_index(nir_builder *b, nir_def *lid, unsigned wx)
{
   nir_def *lx = nir_channel(b, lid, 0);
   nir_def *ly = nir_channel(b, lid, 1);
   if (wx == 1)
      return ly;
   if (util_is_power_of_two_nonzero(wx))
      return nir_iadd(b, lx, nir_ishl_imm(b, ly, ffs(wx) - 1));
   return nir_iadd(b, lx, nir_imul_imm(b, ly, wx));
}

static bool
is_invocation_z_scalar(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.comp != 2 || !nir_def_is_intrinsic(s.def))
      return false;
   const nir_intrinsic_op op = nir_def_as_intrinsic(s.def)->intrinsic;
   return op == nir_intrinsic_load_local_invocation_id ||
          op == nir_intrinsic_load_global_invocation_id;
}

/* Skip `if (lid.z == const)` / `if (gid.z == const)` regions that already run
 * on at most one Z slice per workgroup. */
static bool
cond_is_single_z_slice(nir_def *cond_def)
{
   nir_scalar s = nir_scalar_resolved(cond_def, 0);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ieq)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   return (is_invocation_z_scalar(a) && nir_scalar_is_const(b)) ||
          (is_invocation_z_scalar(b) && nir_scalar_is_const(a));
}

static bool
try_dedup_if(nir_shader *shader, nir_if *nif, struct inv_ctx *z_ctx,
             struct inv_ctx *wg_ctx)
{
   if (!exec_list_is_singular(&nif->then_list))
      return false;
   if (cond_is_single_z_slice(nif->condition.ssa))
      return false;
   nir_cf_node *then_cf =
      exec_node_data(nir_cf_node, exec_list_get_head(&nif->then_list), node);
   if (then_cf->type != nir_cf_node_block)
      return false;

   nir_block *then_block = nir_cf_node_as_block(then_cf);
   nir_cf_node *next_cf = nir_cf_node_next(&nif->cf_node);
   if (!next_cf || next_cf->type != nir_cf_node_block)
      return false;
   nir_block *after_block = nir_cf_node_as_block(next_cf);

   unsigned tex_count = 0;
   nir_def *exports[MAX_EXPORT_SCALARS];
   unsigned num_exports = 0;
   unsigned total_scalars = 0;

   nir_foreach_instr(instr, then_block) {
      if (!instr_allowed_in_region(instr, z_ctx, wg_ctx, &tex_count))
         return false;

      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;

      bool exported = false;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == then_block)
            continue;
         if (ui->block != after_block || ui->type != nir_instr_type_phi)
            return false;
         exported = true;
      }

      if (exported) {
         if (def->bit_size != 32 || def->num_components > MAX_EXPORT_SCALARS)
            return false;
         if (total_scalars + def->num_components > MAX_EXPORT_SCALARS ||
             num_exports >= MAX_EXPORT_SCALARS)
            return false;
         exports[num_exports++] = def;
         total_scalars += def->num_components;
      }
   }

   if (tex_count < MIN_TEX_OPS || num_exports == 0)
      return false;

   const unsigned wx = shader->info.workgroup_size[0];
   const unsigned wy = shader->info.workgroup_size[1];
   const unsigned wz = shader->info.workgroup_size[2];
   const unsigned xy_lanes = wx * wy;
   const unsigned wg_size = xy_lanes * wz;
   const unsigned num_sg = DIV_ROUND_UP(wg_size, 32u);

   const bool cond_wg_uniform = scalar_is_inv(nif->condition.ssa, 0, wg_ctx);
   const bool need_flag_shared = !cond_wg_uniform && num_sg > 1;

   const unsigned table_base = ALIGN_POT(shader->info.shared_size, 4u);
   const unsigned table_bytes = xy_lanes * total_scalars * 4u;
   const unsigned flag_base = table_base + table_bytes;
   const unsigned flag_bytes = need_flag_shared ? num_sg * 4u : 0u;
   const unsigned new_shared_size = flag_base + flag_bytes;

   if (new_shared_size > MAX_SHARED_BYTES)
      return false;

   /* Record the original instructions before mutating CF so we can move them
    * cleanly into the `lid.z == 0` block with nir_instr_move(). */
   struct util_dynarray orig_instrs = UTIL_DYNARRAY_INIT;
   nir_foreach_instr(instr, then_block)
      util_dynarray_append(&orig_instrs, instr);

   nir_builder b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lid_z = nir_channel(&b, lid, 2);
   nir_def *xy_idx = compute_xy_index(&b, lid, wx);
   nir_def *base_slot =
      total_scalars == 1
         ? xy_idx
         : (util_is_power_of_two_nonzero(total_scalars)
               ? nir_ishl_imm(&b, xy_idx, ffs(total_scalars) - 1)
               : nir_imul_imm(&b, xy_idx, total_scalars));

   BITSET_SET(shader->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_ID);

   nir_def *loaded[MAX_EXPORT_SCALARS];

   if (cond_wg_uniform) {
      /* `nif->condition` is workgroup-uniform: run the single-slice compute
       * and barrier directly inside `nif->then_list`. */
      b.cursor = nir_before_block(then_block);
      nir_push_if(&b, nir_ieq_imm(&b, lid_z, 0));
      nir_block *slice0_block = nir_cursor_current_block(b.cursor);
      util_dynarray_foreach(&orig_instrs, nir_instr *, p)
         nir_instr_move(nir_after_block(slice0_block), *p);
      b.cursor = nir_after_block(slice0_block);
      unsigned slot = 0;
      for (unsigned e = 0; e < num_exports; e++) {
         for (unsigned c = 0; c < exports[e]->num_components; c++) {
            nir_def *elem =
               slot == 0 ? base_slot : nir_iadd_imm(&b, base_slot, slot);
            nir_store_shared(&b, nir_channel(&b, exports[e], c),
                             make_shared_offset(&b, table_base, elem),
                             .write_mask = 1, .align_mul = 4);
            slot++;
         }
      }
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      slot = 0;
      for (unsigned e = 0; e < num_exports; e++) {
         nir_def *comps[MAX_EXPORT_SCALARS];
         for (unsigned c = 0; c < exports[e]->num_components; c++) {
            nir_def *elem =
               slot == 0 ? base_slot : nir_iadd_imm(&b, base_slot, slot);
            comps[c] = nir_load_shared(&b, 1, 32,
                                       make_shared_offset(&b, table_base, elem),
                                       .align_mul = 4);
            slot++;
         }
         loaded[e] = exports[e]->num_components == 1
                        ? comps[0]
                        : nir_vec(&b, comps, exports[e]->num_components);
      }
   } else {
      /* Reduce `cond` to a workgroup-uniform predicate `wg_any` before `nif`
       * so workgroups where no lane takes `nif` skip both the texture region
       * and the second barrier. */
      nir_def *any_sg =
         nir_ine_imm(&b, nir_ballot(&b, 1, 32, nif->condition.ssa), 0);
      nir_def *wg_any;
      if (num_sg == 1) {
         wg_any = any_sg;
      } else {
         BITSET_SET(shader->info.system_values_read,
                    SYSTEM_VALUE_SUBGROUP_INVOCATION);
         BITSET_SET(shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID);
         nir_push_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
         nir_def *sg_id = nir_load_subgroup_id(&b);
         nir_store_shared(&b, nir_b2i32(&b, any_sg),
                          make_shared_offset(&b, flag_base, sg_id),
                          .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);

         nir_def *any_bits = NULL;
         for (unsigned first = 0; first < num_sg; first += 4) {
            const unsigned comps = MIN2(num_sg - first, 4u);
            nir_def *flags = nir_load_shared(
               &b, comps, 32, make_shared_const_offset(&b, flag_base, first),
               .access = ACCESS_CAN_SPECULATE, .align_mul = 4);
            for (unsigned c = 0; c < comps; c++) {
               nir_def *f = nir_channel(&b, flags, c);
               any_bits = any_bits ? nir_ior(&b, any_bits, f) : f;
            }
         }
         wg_any = nir_ine_imm(&b, any_bits, 0);
      }

      nir_push_if(&b, wg_any);
      nir_push_if(&b, nir_ieq_imm(&b, lid_z, 0));
      nir_block *slice0_block = nir_cursor_current_block(b.cursor);
      util_dynarray_foreach(&orig_instrs, nir_instr *, p)
         nir_instr_move(nir_after_block(slice0_block), *p);
      b.cursor = nir_after_block(slice0_block);
      unsigned slot = 0;
      for (unsigned e = 0; e < num_exports; e++) {
         for (unsigned c = 0; c < exports[e]->num_components; c++) {
            nir_def *elem =
               slot == 0 ? base_slot : nir_iadd_imm(&b, base_slot, slot);
            nir_store_shared(&b, nir_channel(&b, exports[e], c),
                             make_shared_offset(&b, table_base, elem),
                             .write_mask = 1, .align_mul = 4);
            slot++;
         }
      }
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      nir_pop_if(&b, NULL);

      /* Replace the original `then_block` body with reads from the table. */
      b.cursor = nir_before_block(then_block);
      slot = 0;
      for (unsigned e = 0; e < num_exports; e++) {
         nir_def *comps[MAX_EXPORT_SCALARS];
         for (unsigned c = 0; c < exports[e]->num_components; c++) {
            nir_def *elem =
               slot == 0 ? base_slot : nir_iadd_imm(&b, base_slot, slot);
            comps[c] = nir_load_shared(&b, 1, 32,
                                       make_shared_offset(&b, table_base, elem),
                                       .align_mul = 4);
            slot++;
         }
         loaded[e] = exports[e]->num_components == 1
                        ? comps[0]
                        : nir_vec(&b, comps, exports[e]->num_components);
      }
   }

   util_dynarray_fini(&orig_instrs);

   /* Rewrite merge-block phis to consume the threadgroup-memory loads. */
   nir_foreach_phi(phi, after_block) {
      nir_foreach_phi_src(psrc, phi) {
         for (unsigned e = 0; e < num_exports; e++) {
            if (psrc->src.ssa == exports[e]) {
               nir_src_rewrite(&psrc->src, loaded[e]);
               break;
            }
         }
      }
   }

   shader->info.shared_size = new_shared_size;
   shader->info.uses_control_barrier = true;
   return true;
}

bool
agx_nir_opt_workgroup_z_invariant_tex(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable || shader->info.internal)
      return false;

   const unsigned wx = shader->info.workgroup_size[0];
   const unsigned wy = shader->info.workgroup_size[1];
   const unsigned wz = shader->info.workgroup_size[2];
   if (wx == 0 || wy == 0 || wz < 2)
      return false;
   if (wx * wy > MAX_XY_LANES)
      return false;
   const unsigned wg_size = wx * wy * wz;
   if (wg_size < 16 || wg_size > 1024)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   bool progress = false;
   bool pass_progress;
   do {
      pass_progress = false;
      nir_index_ssa_defs(impl);
      const unsigned n_defs = impl->ssa_alloc;
      if (n_defs == 0)
         break;

      uint8_t *z_memo = calloc(n_defs * 4u, sizeof(uint8_t));
      uint8_t *wg_memo = calloc(n_defs * 4u, sizeof(uint8_t));
      if (!z_memo || !wg_memo) {
         free(z_memo);
         free(wg_memo);
         break;
      }

      struct inv_ctx z_ctx = {
         .memo = z_memo,
         .n_defs = n_defs,
         .require_wg_uniform = false,
      };
      struct inv_ctx wg_ctx = {
         .memo = wg_memo,
         .n_defs = n_defs,
         .require_wg_uniform = true,
      };

      foreach_list_typed_safe(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            if (try_dedup_if(shader, nif, &z_ctx, &wg_ctx)) {
               progress = true;
               pass_progress = true;
               break;
            }
         }
         if (cf_node_has_early_exit(node))
            break;
      }

      free(z_memo);
      free(wg_memo);
   } while (pass_progress);

   return nir_progress(progress, impl, nir_metadata_none);
}
