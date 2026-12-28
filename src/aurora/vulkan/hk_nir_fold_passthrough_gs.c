/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold 1:1 passthrough layer/viewport-routing geometry shaders into their
 * linked vertex shader so draws execute natively on the vertex/rasterizer
 * pipeline without a compute pre-pass or scratch buffer.
 */

#include "hk_nir_fold_passthrough_gs.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#define HK_FOLD_GS_MAX_VERTS            3u
#define HK_FOLD_GS_MAX_EXPR_NODES       64u
#define HK_FOLD_GS_MAX_TOTAL_EXPR_NODES 256u
#define HK_FOLD_GS_MAX_EXPR_DEPTH       32u

struct hk_vs_comp_out {
   bool written;
   uint8_t bit_size;
   nir_scalar val;
   nir_alu_type src_type;
   nir_io_semantics sem;
};

struct hk_gs_comp_out {
   bool written;
   uint8_t bit_size;
   nir_scalar val;
   nir_alu_type src_type;
   nir_io_semantics sem;
};

enum hk_fold_out_kind {
   HK_FOLD_OUT_NONE = 0,
   HK_FOLD_OUT_PASSTHROUGH,
   HK_FOLD_OUT_CONST,
   HK_FOLD_OUT_EXPR,
};

struct hk_fold_out_comp {
   enum hk_fold_out_kind kind;
   uint8_t bit_size;
   uint8_t src_slot;
   uint8_t src_comp;
   nir_alu_type src_type;
   nir_io_semantics sem;
   nir_const_value const_val;
   nir_scalar gs_expr; /* rooted in emitted vertex 0 for HK_FOLD_OUT_EXPR */
};

static bool
hk_fold_gs_slot_allowed(unsigned loc)
{
   if (loc >= VARYING_SLOT_MAX)
      return false;

   switch (loc) {
   case VARYING_SLOT_POS:
   case VARYING_SLOT_PSIZ:
   case VARYING_SLOT_LAYER:
   case VARYING_SLOT_VIEWPORT:
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
   case VARYING_SLOT_CULL_DIST0:
   case VARYING_SLOT_CULL_DIST1:
      return true;
   default:
      return loc >= VARYING_SLOT_VAR0 && loc < VARYING_SLOT_MAX;
   }
}

static bool
hk_fold_gs_is_fixed_identity_slot(unsigned loc)
{
   switch (loc) {
   case VARYING_SLOT_POS:
   case VARYING_SLOT_PSIZ:
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
   case VARYING_SLOT_CULL_DIST0:
   case VARYING_SLOT_CULL_DIST1:
      return true;
   default:
      return false;
   }
}

static bool
hk_fold_gs_alu_scalar_pure(nir_op op)
{
   const nir_op_info *info = &nir_op_infos[op];
   if (info->output_size != 0 || info->num_inputs > NIR_MAX_VEC_COMPONENTS)
      return false;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i] != 0)
         return false;
   }

   return true;
}

static bool
hk_fold_gs_decode_per_vertex_load(nir_scalar s, unsigned verts_in,
                                  unsigned *vtx_out, unsigned *slot_out,
                                  unsigned *comp_out, uint8_t *bits_out)
{
   s = nir_scalar_chase_movs(s);
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;

   if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
      return false;

   const uint64_t vtx = nir_src_as_uint(intr->src[0]);
   const uint64_t off = nir_src_as_uint(intr->src[1]);
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (vtx >= verts_in || sem.high_16bits || sem.per_view)
      return false;

   if (off >= VARYING_SLOT_MAX || sem.location + off >= VARYING_SLOT_MAX)
      return false;

   const unsigned loc = (unsigned)(sem.location + off);
   if (!hk_fold_gs_slot_allowed(loc))
      return false;

   const unsigned comp = nir_intrinsic_component(intr) + s.comp;
   if (comp >= 4)
      return false;

   if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
      return false;

   *vtx_out = (unsigned)vtx;
   *slot_out = loc;
   *comp_out = comp;
   *bits_out = intr->def.bit_size;
   return true;
}

/* Check that `vs` has no early returns/halts, no load_output, and that every
 * store_output lives in a top-level block of entrypoint->body with a constant
 * offset. Collect the final SSA value written to each (slot, comp). */
static bool
hk_fold_vs_collect_outputs(nir_shader *vs,
                           struct hk_vs_comp_out vs_out[VARYING_SLOT_MAX][4])
{
   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   if (!impl)
      return false;

   /* Reject shaders with multiple functions or early returns/halts so the
    * exit block is guaranteed to be post-dominated by all top-level stores
    * and dominated by every SSA value they consume. */
   unsigned func_count = 0;
   nir_foreach_function(fn, vs) {
      if (fn->impl)
         func_count++;
   }
   if (func_count != 1)
      return false;

   nir_foreach_block(block, impl) {
      const bool top_level = block->cf_node.parent == &impl->cf_node;

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            if (jump->type == nir_jump_return || jump->type == nir_jump_halt)
               return false;
            continue;
         }

         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_output ||
             intr->intrinsic == nir_intrinsic_load_per_vertex_output ||
             intr->intrinsic == nir_intrinsic_terminate ||
             intr->intrinsic == nir_intrinsic_terminate_if ||
             intr->intrinsic == nir_intrinsic_demote ||
             intr->intrinsic == nir_intrinsic_demote_if)
            return false;

         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;

         if (!top_level || !nir_src_is_const(intr->src[1]))
            return false;

         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         if (sem.high_16bits || sem.per_view)
            return false;

         const uint64_t off = nir_src_as_uint(intr->src[1]);
         if (off >= VARYING_SLOT_MAX || sem.location + off >= VARYING_SLOT_MAX)
            return false;

         const unsigned loc = (unsigned)(sem.location + off);
         const unsigned base_comp = nir_intrinsic_component(intr);
         const unsigned wmask = nir_intrinsic_write_mask(intr);
         const uint8_t bit_size = intr->src[0].ssa->bit_size;
         if (bit_size != 16 && bit_size != 32)
            return false;

         u_foreach_bit(c, wmask) {
            const unsigned comp = base_comp + c;
            if (comp >= 4)
               return false;

            nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, c);
            if (nir_def_instr(s.def)->type == nir_instr_type_undef)
               return false;

            vs_out[loc][comp] = (struct hk_vs_comp_out){
               .written = true,
               .bit_size = bit_size,
               .val = s,
               .src_type = nir_intrinsic_src_type(intr),
               .sem = sem,
            };
         }
      }
   }

   return true;
}

enum hk_unif_state {
   HK_UNIF_UNKNOWN = 0,
   HK_UNIF_IN_PROGRESS,
   HK_UNIF_TRUE,
   HK_UNIF_FALSE,
};

struct hk_vs_unif_ctx {
   uint8_t *state; /* indexed by def->index * 4 + comp */
   unsigned max_defs;
};

/* Prove that scalar `s` in `vs` is instance-uniform (identical across all
 * vertices of any primitive in the same instance). Fail closed on any
 * vertex-varying input, mutable memory load, loop phi, texture op, or
 * unrecognized intrinsic. */
static bool
hk_fold_vs_scalar_is_instance_uniform(struct hk_vs_unif_ctx *ctx, nir_scalar s,
                                      unsigned depth)
{
   if (depth > HK_FOLD_GS_MAX_EXPR_DEPTH)
      return false;

   s = nir_scalar_chase_movs(s);
   if (s.comp >= 4 || s.def->index >= ctx->max_defs)
      return false;

   const unsigned idx = s.def->index * 4u + s.comp;
   if (ctx->state[idx] == HK_UNIF_TRUE)
      return true;
   if (ctx->state[idx] == HK_UNIF_FALSE || ctx->state[idx] == HK_UNIF_IN_PROGRESS)
      return false;

   ctx->state[idx] = HK_UNIF_IN_PROGRESS;

   bool uniform = false;
   nir_instr *instr = nir_def_instr(s.def);

   switch (instr->type) {
   case nir_instr_type_load_const:
      uniform = true;
      break;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];
      uniform = true;
      for (unsigned i = 0; i < info->num_inputs && uniform; ++i) {
         if (info->input_sizes[i] == 0) {
            nir_scalar src =
               nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[s.comp]);
            uniform = hk_fold_vs_scalar_is_instance_uniform(ctx, src, depth + 1);
         } else {
            for (unsigned c = 0; c < info->input_sizes[i] && uniform; ++c) {
               nir_scalar src =
                  nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[c]);
               uniform =
                  hk_fold_vs_scalar_is_instance_uniform(ctx, src, depth + 1);
            }
         }
      }
      break;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      bool check_srcs = false;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_base_instance:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_first_vertex:
      case nir_intrinsic_load_draw_id:
      case nir_intrinsic_load_view_index:
      case nir_intrinsic_load_root_agx:
      case nir_intrinsic_load_descriptor_set_agx:
      case nir_intrinsic_load_preamble:
         uniform = true;
         break;

      case nir_intrinsic_load_deref: {
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (deref &&
             nir_deref_mode_must_be(deref, nir_var_mem_ubo |
                                              nir_var_mem_push_const |
                                              nir_var_mem_constant))
            check_srcs = true;
         break;
      }

      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global_constant_offset:
      case nir_intrinsic_load_global_constant_bounded:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_kernel_input:
         check_srcs = true;
         break;

      default:
         uniform = false;
         break;
      }

      if (check_srcs) {
         uniform = true;
         const unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
         for (unsigned i = 0; i < num_srcs && uniform; ++i) {
            nir_def *src_def = intr->src[i].ssa;
            for (unsigned c = 0; c < src_def->num_components && uniform; ++c) {
               uniform = hk_fold_vs_scalar_is_instance_uniform(
                  ctx, nir_get_scalar(src_def, c), depth + 1);
            }
         }
      }
      break;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (!nir_deref_mode_must_be(deref, nir_var_mem_ubo |
                                            nir_var_mem_push_const |
                                            nir_var_mem_constant))
         break;

      switch (deref->deref_type) {
      case nir_deref_type_var:
         uniform = true;
         break;
      case nir_deref_type_struct:
      case nir_deref_type_cast: {
         uniform = true;
         nir_def *parent_def = deref->parent.ssa;
         for (unsigned c = 0; c < parent_def->num_components && uniform; ++c) {
            uniform = hk_fold_vs_scalar_is_instance_uniform(
               ctx, nir_get_scalar(parent_def, c), depth + 1);
         }
         break;
      }
      case nir_deref_type_array:
      case nir_deref_type_ptr_as_array: {
         uniform = true;
         nir_def *parent_def = deref->parent.ssa;
         for (unsigned c = 0; c < parent_def->num_components && uniform; ++c) {
            uniform = hk_fold_vs_scalar_is_instance_uniform(
               ctx, nir_get_scalar(parent_def, c), depth + 1);
         }
         nir_def *index_def = deref->arr.index.ssa;
         for (unsigned c = 0; c < index_def->num_components && uniform; ++c) {
            uniform = hk_fold_vs_scalar_is_instance_uniform(
               ctx, nir_get_scalar(index_def, c), depth + 1);
         }
         break;
      }
      default:
         uniform = false;
         break;
      }
      break;
   }

   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
      if (prev && prev->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(prev);
         uniform = hk_fold_vs_scalar_is_instance_uniform(
            ctx, nir_get_scalar(nif->condition.ssa, 0), depth + 1);
         nir_foreach_phi_src(psrc, phi) {
            if (!uniform)
               break;
            uniform = hk_fold_vs_scalar_is_instance_uniform(
               ctx, nir_get_scalar(psrc->src.ssa, s.comp), depth + 1);
         }
      }
      break;
   }

   default:
      uniform = false;
      break;
   }

   ctx->state[idx] = uniform ? HK_UNIF_TRUE : HK_UNIF_FALSE;
   return uniform;
}

/* Recursively validate that the GS expression DAGs for all vertices
 * v = 0..verts_in-1 have identical structure (pure scalar ALU + constants +
 * load_per_vertex_input), that every referenced VS output exists with matching
 * bit_size, and that every leaf's vertex-index pattern is provably equivalent
 * when evaluated per vertex in VS. */
static bool
hk_fold_gs_match_expr_dag(const nir_scalar exprs[HK_FOLD_GS_MAX_VERTS],
                          unsigned verts_in,
                          bool allow_provoking_non_uniform,
                          bool float_controls_match,
                          const struct hk_vs_comp_out vs_out[VARYING_SLOT_MAX][4],
                          struct hk_vs_unif_ctx *unif_ctx, unsigned depth,
                          unsigned *node_budget)
{
   if (depth > HK_FOLD_GS_MAX_EXPR_DEPTH || *node_budget == 0)
      return false;
   (*node_budget)--;

   nir_scalar s[HK_FOLD_GS_MAX_VERTS];
   for (unsigned v = 0; v < verts_in; ++v)
      s[v] = nir_scalar_chase_movs(exprs[v]);

   const uint8_t bit_size = s[0].def->bit_size;
   for (unsigned v = 1; v < verts_in; ++v) {
      if (s[v].def->bit_size != bit_size)
         return false;
   }

   nir_instr *instr0 = nir_def_instr(s[0].def);

   switch (instr0->type) {
   case nir_instr_type_load_const: {
      const uint64_t val0 = nir_scalar_as_uint(s[0]);
      for (unsigned v = 1; v < verts_in; ++v) {
         if (!nir_scalar_is_const(s[v]) || nir_scalar_as_uint(s[v]) != val0)
            return false;
      }
      return true;
   }

   case nir_instr_type_intrinsic: {
      unsigned vtx[HK_FOLD_GS_MAX_VERTS];
      unsigned slot0 = 0, comp0 = 0;
      uint8_t bits0 = 0;
      if (!hk_fold_gs_decode_per_vertex_load(s[0], verts_in, &vtx[0], &slot0,
                                             &comp0, &bits0))
         return false;

      for (unsigned v = 1; v < verts_in; ++v) {
         unsigned slot_v = 0, comp_v = 0;
         uint8_t bits_v = 0;
         if (!hk_fold_gs_decode_per_vertex_load(s[v], verts_in, &vtx[v],
                                                &slot_v, &comp_v, &bits_v))
            return false;
         if (slot_v != slot0 || comp_v != comp0 || bits_v != bits0)
            return false;
      }

      const struct hk_vs_comp_out *vs_comp = &vs_out[slot0][comp0];
      if (!vs_comp->written || vs_comp->bit_size != bits0)
         return false;

      /* Mode A: every emitted vertex v reads its own input vertex v. */
      bool all_per_vertex = true;
      for (unsigned v = 0; v < verts_in; ++v) {
         if (vtx[v] != v)
            all_per_vertex = false;
      }
      if (all_per_vertex)
         return true;

      /* Otherwise all emitted vertices must read the same constant input
       * vertex k (typically k == 0, e.g. In[0].LayerIndex). */
      for (unsigned v = 1; v < verts_in; ++v) {
         if (vtx[v] != vtx[0])
            return false;
      }

      /* Mode B1/C: if VS's value for (slot0, comp0) is provably uniform across
       * every vertex of the instance/primitive, in[k] == in[v] for all k, v
       * under every topology and every provoking-vertex mode. */
      if (hk_fold_vs_scalar_is_instance_uniform(unif_ctx, vs_comp->val, 0))
         return true;

      /* Mode B2: non-uniform in[0] matches hardware VS evaluation at the
       * provoking vertex only when provoking-vertex mode is statically
       * VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT and input-assembly topology
       * is statically VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST. For TRIANGLE_FAN
       * (provoking vertex is in[1]) and odd triangles of TRIANGLE_STRIP (GS
       * receives reversed winding so provoking vertex is in[1]), as well as
       * dynamic topology, in[0] does not match the hardware provoking vertex
       * and must be rejected. (For verts_in == 1 / POINTS, Mode A already
       * handled in[0] == in[v] above.) */
      return vtx[0] == 0 && allow_provoking_non_uniform;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu0 = nir_instr_as_alu(instr0);
      if (!hk_fold_gs_alu_scalar_pure(alu0->op))
         return false;

      const nir_op_info *info = &nir_op_infos[alu0->op];
      if (!float_controls_match) {
         bool uses_float =
            nir_alu_type_get_base_type(info->output_type) == nir_type_float ||
            alu0->fp_math_ctrl != 0;
         for (unsigned i = 0; i < info->num_inputs && !uses_float; ++i) {
            if (nir_alu_type_get_base_type(info->input_types[i]) ==
                nir_type_float)
               uses_float = true;
         }
         if (uses_float)
            return false;
      }

      const unsigned num_inputs = info->num_inputs;
      for (unsigned v = 1; v < verts_in; ++v) {
         nir_instr *iv = nir_def_instr(s[v].def);
         if (iv->type != nir_instr_type_alu)
            return false;
         nir_alu_instr *aluv = nir_instr_as_alu(iv);
         if (aluv->op != alu0->op || aluv->fp_math_ctrl != alu0->fp_math_ctrl ||
             aluv->no_signed_wrap != alu0->no_signed_wrap ||
             aluv->no_unsigned_wrap != alu0->no_unsigned_wrap)
            return false;
      }

      for (unsigned i = 0; i < num_inputs; ++i) {
         nir_scalar child[HK_FOLD_GS_MAX_VERTS];
         for (unsigned v = 0; v < verts_in; ++v) {
            nir_alu_instr *aluv = nir_instr_as_alu(nir_def_instr(s[v].def));
            child[v] = nir_get_scalar(aluv->src[i].src.ssa,
                                      aluv->src[i].swizzle[s[v].comp]);
         }
         if (!hk_fold_gs_match_expr_dag(child, verts_in,
                                        allow_provoking_non_uniform,
                                        float_controls_match, vs_out, unif_ctx,
                                        depth + 1, node_budget))
            return false;
      }
      return true;
   }

   default:
      return false;
   }
}

struct hk_expr_clone_entry {
   unsigned def_index;
   uint8_t comp;
   nir_def *vs_def;
};

struct hk_expr_clone_ctx {
   struct hk_expr_clone_entry entries[HK_FOLD_GS_MAX_TOTAL_EXPR_NODES];
   unsigned count;
   unsigned verts_in;
   const struct hk_vs_comp_out (*vs_out)[4];
};

static nir_def *
hk_fold_clone_gs_expr_to_vs(nir_builder *b, nir_scalar s,
                            struct hk_expr_clone_ctx *ctx)
{
   s = nir_scalar_chase_movs(s);

   for (unsigned i = 0; i < ctx->count; ++i) {
      if (ctx->entries[i].def_index == s.def->index &&
          ctx->entries[i].comp == s.comp)
         return ctx->entries[i].vs_def;
   }

   nir_def *result = NULL;
   nir_instr *instr = nir_def_instr(s.def);

   switch (instr->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      result = nir_build_imm(b, 1, s.def->bit_size, &lc->value[s.comp]);
      break;
   }

   case nir_instr_type_intrinsic: {
      unsigned vtx = 0, slot = 0, comp = 0;
      uint8_t bits = 0;
      ASSERTED bool ok = hk_fold_gs_decode_per_vertex_load(
         s, ctx->verts_in, &vtx, &slot, &comp, &bits);
      assert(ok);

      const struct hk_vs_comp_out *vs_comp = &ctx->vs_out[slot][comp];
      assert(vs_comp->written && vs_comp->bit_size == bits);
      result = nir_channel(b, vs_comp->val.def, vs_comp->val.comp);
      break;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
      nir_def *srcs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < num_inputs; ++i) {
         nir_scalar child =
            nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[s.comp]);
         srcs[i] = hk_fold_clone_gs_expr_to_vs(b, child, ctx);
      }

      nir_alu_instr *cloned = nir_alu_instr_create(b->shader, alu->op);
      cloned->no_signed_wrap = alu->no_signed_wrap;
      cloned->no_unsigned_wrap = alu->no_unsigned_wrap;
      cloned->fp_math_ctrl = alu->fp_math_ctrl;
      for (unsigned i = 0; i < num_inputs; ++i) {
         cloned->src[i].src = nir_src_for_ssa(srcs[i]);
         memset(cloned->src[i].swizzle, 0, sizeof(cloned->src[i].swizzle));
      }
      nir_def_init(&cloned->instr, &cloned->def, 1, alu->def.bit_size);
      nir_builder_instr_insert(b, &cloned->instr);
      result = &cloned->def;
      break;
   }

   default:
      UNREACHABLE("validated GS expression node");
   }

   if (ctx->count < ARRAY_SIZE(ctx->entries)) {
      ctx->entries[ctx->count++] = (struct hk_expr_clone_entry){
         .def_index = s.def->index,
         .comp = s.comp,
         .vs_def = result,
      };
   }

   return result;
}

bool
hk_nir_try_fold_passthrough_layer_gs(nir_shader *vs, nir_shader *gs,
                                     bool static_first_provoking_tri_list)
{
   if (!vs || !gs || vs->info.stage != MESA_SHADER_VERTEX ||
       gs->info.stage != MESA_SHADER_GEOMETRY)
      return false;

   if (vs->info.internal || gs->info.internal)
      return false;

   if (vs->xfb_info || gs->xfb_info ||
       vs->info.has_transform_feedback_varyings ||
       gs->info.has_transform_feedback_varyings)
      return false;

   if (vs->info.ray_queries > 0 || gs->info.ray_queries > 0)
      return false;

   if (gs->info.shared_size != 0 || gs->info.uses_control_barrier ||
       gs->info.uses_memory_barrier || gs->info.writes_memory ||
       gs->info.uses_bindless || gs->info.layer_viewport_relative)
      return false;

   /* Strict 1:1 primitive geometry preconditions. */
   if (gs->info.gs.invocations != 1 || gs->info.gs.active_stream_mask != 1)
      return false;

   unsigned verts_in = 0;
   switch (gs->info.gs.input_primitive) {
   case MESA_PRIM_POINTS:
      if (gs->info.gs.output_primitive != MESA_PRIM_POINTS)
         return false;
      verts_in = 1;
      break;
   case MESA_PRIM_TRIANGLES:
      /* Real SPIR-V geometry shaders always emit OutputTriangleStrip
       * (MESA_PRIM_TRIANGLE_STRIP); accept MESA_PRIM_TRIANGLES as well for
       * synthetic NIR tests. Lines are excluded because a GS outputting a
       * 2-vertex line strip resets line stipple per primitive, unlike native
       * LINE_STRIP draws. */
      if (gs->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP &&
          gs->info.gs.output_primitive != MESA_PRIM_TRIANGLES)
         return false;
      verts_in = 3;
      break;
   default:
      return false;
   }

   if (gs->info.gs.vertices_in != verts_in ||
       gs->info.gs.vertices_out != verts_in)
      return false;

   nir_function_impl *vs_impl = nir_shader_get_entrypoint(vs);
   nir_function_impl *gs_impl = nir_shader_get_entrypoint(gs);
   if (!vs_impl || !gs_impl)
      return false;

   unsigned gs_func_count = 0;
   nir_foreach_function(fn, gs) {
      if (fn->impl)
         gs_func_count++;
   }
   if (gs_func_count != 1)
      return false;

   nir_shader_gather_info(vs, vs_impl);
   nir_shader_gather_info(gs, gs_impl);

   if (gs->info.writes_memory || gs->info.uses_control_barrier ||
       gs->info.uses_memory_barrier)
      return false;

   if ((gs->info.inputs_read & VARYING_BIT_PRIMITIVE_ID) ||
       (gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       BITSET_TEST(gs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID))
      return false;

   if (!(gs->info.outputs_written & VARYING_BIT_POS))
      return false;

   if ((gs->info.clip_distance_array_size &&
        vs->info.clip_distance_array_size !=
           gs->info.clip_distance_array_size) ||
       (gs->info.cull_distance_array_size &&
        vs->info.cull_distance_array_size != gs->info.cull_distance_array_size))
      return false;

   /* GS must be a single unconditional basic block (no branches, loops,
    * conditional emits, discards, or early returns). */
   foreach_list_typed(nir_cf_node, node, node, &gs_impl->body) {
      if (node->type != nir_cf_node_block)
         return false;
   }
   nir_block *gs_block = nir_start_block(gs_impl);
   if (gs_block != nir_impl_last_block(gs_impl))
      return false;

   /* Walk every instruction in GS under a strict whitelist and record the
    * outputs stored before each emit_vertex. */
   struct hk_gs_comp_out gs_out[HK_FOLD_GS_MAX_VERTS][VARYING_SLOT_MAX][4];
   memset(gs_out, 0, sizeof(gs_out));

   unsigned emit_idx = 0;
   bool ended_prim = false;

   nir_foreach_instr(instr, gs_block) {
      switch (instr->type) {
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;

      case nir_instr_type_alu:
         /* Individual ALU ops reaching outputs are validated in the DAG pass;
          * all NIR ALU ops are pure and side-effect-free. */
         break;

      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input: {
            if (!nir_src_is_const(intr->src[0]) ||
                !nir_src_is_const(intr->src[1]))
               return false;
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            const uint64_t vtx = nir_src_as_uint(intr->src[0]);
            const uint64_t off = nir_src_as_uint(intr->src[1]);
            if (vtx >= verts_in || sem.high_16bits || sem.per_view ||
                off >= VARYING_SLOT_MAX ||
                sem.location + off >= VARYING_SLOT_MAX ||
                !hk_fold_gs_slot_allowed((unsigned)(sem.location + off)))
               return false;
            break;
         }

         case nir_intrinsic_store_output: {
            if (ended_prim || emit_idx >= verts_in ||
                !nir_src_is_const(intr->src[1]))
               return false;

            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.high_16bits || sem.per_view || sem.no_sysval_output)
               return false;

            if (nir_instr_xfb_write_mask(intr) != 0)
               return false;

            const uint64_t off = nir_src_as_uint(intr->src[1]);
            if (off >= VARYING_SLOT_MAX ||
                sem.location + off >= VARYING_SLOT_MAX)
               return false;

            const unsigned loc = (unsigned)(sem.location + off);
            if (!hk_fold_gs_slot_allowed(loc))
               return false;

            const unsigned base_comp = nir_intrinsic_component(intr);
            const unsigned wmask = nir_intrinsic_write_mask(intr);
            const uint8_t bit_size = intr->src[0].ssa->bit_size;
            if (bit_size != 16 && bit_size != 32)
               return false;

            u_foreach_bit(c, wmask) {
               const unsigned comp = base_comp + c;
               if (comp >= 4)
                  return false;
               nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, c);
               if (nir_def_instr(s.def)->type == nir_instr_type_undef)
                  return false;
               gs_out[emit_idx][loc][comp] = (struct hk_gs_comp_out){
                  .written = true,
                  .bit_size = bit_size,
                  .val = s,
                  .src_type = nir_intrinsic_src_type(intr),
                  .sem = sem,
               };
            }
            break;
         }

         case nir_intrinsic_emit_vertex:
            if (ended_prim || nir_intrinsic_stream_id(intr) != 0 ||
                emit_idx >= verts_in)
               return false;
            emit_idx++;
            break;

         case nir_intrinsic_end_primitive:
            if (ended_prim || nir_intrinsic_stream_id(intr) != 0 ||
                emit_idx != verts_in)
               return false;
            ended_prim = true;
            break;

         default:
            /* Reject any other intrinsic (SSBO/image/shared/global/UBO/push
             * constant/barrier/atomic/ray-query/system value/etc.). */
            return false;
         }
         break;
      }

      default:
         return false;
      }
   }

   if (emit_idx != verts_in)
      return false;

   /* Collect VS outputs without mutating `vs`. */
   struct hk_vs_comp_out vs_out[VARYING_SLOT_MAX][4];
   memset(vs_out, 0, sizeof(vs_out));
   if (!hk_fold_vs_collect_outputs(vs, vs_out))
      return false;

   /* Index VS SSA defs once for O(N) memoized instance-uniformity queries. */
   nir_index_ssa_defs(vs_impl);
   struct hk_vs_unif_ctx unif_ctx = {
      .state = calloc(MAX2(vs_impl->ssa_alloc, 1u) * 4u, sizeof(uint8_t)),
      .max_defs = vs_impl->ssa_alloc,
   };
   if (!unif_ctx.state)
      return false;

   struct hk_fold_out_comp plan[VARYING_SLOT_MAX][4];
   memset(plan, 0, sizeof(plan));

   bool matched = true;
   unsigned total_expr_budget = HK_FOLD_GS_MAX_TOTAL_EXPR_NODES;
   const bool float_controls_match =
      vs->info.float_controls_execution_mode ==
      gs->info.float_controls_execution_mode;

   /* Require all 4 position components to be emitted on vertex 0 (and hence all
    * vertices below). */
   for (unsigned c = 0; c < 4; ++c) {
      if (!gs_out[0][VARYING_SLOT_POS][c].written) {
         matched = false;
         break;
      }
   }

   for (unsigned loc = 0; loc < VARYING_SLOT_MAX && matched; ++loc) {
      for (unsigned comp = 0; comp < 4 && matched; ++comp) {
         const bool w0 = gs_out[0][loc][comp].written;
         for (unsigned v = 1; v < verts_in; ++v) {
            if (gs_out[v][loc][comp].written != w0) {
               matched = false;
               break;
            }
         }
         if (!matched || !w0)
            continue;

         const uint8_t bit_size = gs_out[0][loc][comp].bit_size;
         const nir_alu_type src_type = gs_out[0][loc][comp].src_type;
         for (unsigned v = 1; v < verts_in; ++v) {
            if (gs_out[v][loc][comp].bit_size != bit_size ||
                gs_out[v][loc][comp].src_type != src_type) {
               matched = false;
               break;
            }
         }
         if (!matched)
            break;

         if (loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT) {
            if (comp != 0 || bit_size != 32) {
               matched = false;
               break;
            }
            nir_scalar exprs[HK_FOLD_GS_MAX_VERTS];
            for (unsigned v = 0; v < verts_in; ++v)
               exprs[v] = gs_out[v][loc][comp].val;

            unsigned budget = MIN2(HK_FOLD_GS_MAX_EXPR_NODES, total_expr_budget);
            const unsigned start_budget = budget;
            if (!hk_fold_gs_match_expr_dag(exprs, verts_in,
                                           static_first_provoking_tri_list,
                                           float_controls_match, vs_out,
                                           &unif_ctx, 0, &budget)) {
               matched = false;
               break;
            }
            total_expr_budget -= (start_budget - budget);

            plan[loc][comp] = (struct hk_fold_out_comp){
               .kind = HK_FOLD_OUT_EXPR,
               .bit_size = bit_size,
               .src_type = src_type,
               .sem = gs_out[0][loc][comp].sem,
               .gs_expr = gs_out[0][loc][comp].val,
            };
            continue;
         }

         /* Try exact 1:1 per-vertex passthrough first (in[v] -> out[v]). Keep
          * fixed identity slots (POS, PSIZ, CLIP/CULL_DIST*) strictly 1:1 so
          * VS geometry/coverage properties remain unchanged. For user varyings
          * (VAR0..), fall through on mismatch to handle compile-time constants
          * and pure scalar expressions (per-vertex ALU over in[v] and/or
          * instance-uniform broadcasts from in[k]). */
         unsigned src_vtx0 = 0, src_slot0 = 0, src_comp0 = 0;
         uint8_t src_bits0 = 0;
         bool is_passthrough = false;
         if (hk_fold_gs_decode_per_vertex_load(gs_out[0][loc][comp].val,
                                               verts_in, &src_vtx0, &src_slot0,
                                               &src_comp0, &src_bits0) &&
             src_vtx0 == 0 && src_bits0 == bit_size &&
             (!hk_fold_gs_is_fixed_identity_slot(loc) ||
              (src_slot0 == loc && src_comp0 == comp)) &&
             vs_out[src_slot0][src_comp0].written &&
             vs_out[src_slot0][src_comp0].bit_size == bit_size) {
            is_passthrough = true;
            for (unsigned v = 1; v < verts_in; ++v) {
               unsigned vtx_v = 0, slot_v = 0, comp_v = 0;
               uint8_t bits_v = 0;
               if (!hk_fold_gs_decode_per_vertex_load(
                      gs_out[v][loc][comp].val, verts_in, &vtx_v, &slot_v,
                      &comp_v, &bits_v) ||
                   vtx_v != v || slot_v != src_slot0 || comp_v != src_comp0 ||
                   bits_v != bit_size) {
                  is_passthrough = false;
                  break;
               }
            }
         }

         if (is_passthrough) {
            plan[loc][comp] = (struct hk_fold_out_comp){
               .kind = HK_FOLD_OUT_PASSTHROUGH,
               .bit_size = bit_size,
               .src_slot = src_slot0,
               .src_comp = src_comp0,
               .src_type = src_type,
               .sem = gs_out[0][loc][comp].sem,
            };
            continue;
         }

         if (loc < VARYING_SLOT_VAR0) {
            matched = false;
            break;
         }

         if (nir_scalar_is_const(gs_out[0][loc][comp].val)) {
            const uint64_t val0 = nir_scalar_as_uint(gs_out[0][loc][comp].val);
            for (unsigned v = 1; v < verts_in; ++v) {
               if (!nir_scalar_is_const(gs_out[v][loc][comp].val) ||
                   nir_scalar_as_uint(gs_out[v][loc][comp].val) != val0) {
                  matched = false;
                  break;
               }
            }
            if (!matched)
               break;

            nir_load_const_instr *lc =
               nir_instr_as_load_const(nir_def_instr(gs_out[0][loc][comp].val.def));
            plan[loc][comp] = (struct hk_fold_out_comp){
               .kind = HK_FOLD_OUT_CONST,
               .bit_size = bit_size,
               .src_type = src_type,
               .sem = gs_out[0][loc][comp].sem,
               .const_val = lc->value[gs_out[0][loc][comp].val.comp],
            };
            continue;
         }

         /* Allow pure scalar ALU and/or instance-uniform in[k] broadcasts on
          * user varyings (VAR0..). Never allow non-uniform provoking-vertex
          * broadcast here because FS may smoothly interpolate user varyings
          * rather than reading a flat provoking value. */
         nir_scalar exprs[HK_FOLD_GS_MAX_VERTS];
         for (unsigned v = 0; v < verts_in; ++v)
            exprs[v] = gs_out[v][loc][comp].val;

         unsigned budget = MIN2(HK_FOLD_GS_MAX_EXPR_NODES, total_expr_budget);
         const unsigned start_budget = budget;
         if (!hk_fold_gs_match_expr_dag(exprs, verts_in, false,
                                        float_controls_match, vs_out, &unif_ctx,
                                        0, &budget)) {
            matched = false;
            break;
         }
         total_expr_budget -= (start_budget - budget);

         plan[loc][comp] = (struct hk_fold_out_comp){
            .kind = HK_FOLD_OUT_EXPR,
            .bit_size = bit_size,
            .src_type = src_type,
            .sem = gs_out[0][loc][comp].sem,
            .gs_expr = gs_out[0][loc][comp].val,
         };
      }
   }

   free(unif_ctx.state);
   if (!matched)
      return false;

   /* Everything proved! Collect old VS store_output intrinsics before mutating
    * `vs`, then emit the new output interface at the end of `vs`. */
   struct util_dynarray old_stores;
   util_dynarray_init(&old_stores, NULL);
   nir_foreach_block(block, vs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_output) {
            util_dynarray_append(&old_stores, instr);
         }
      }
   }

   nir_index_ssa_defs(gs_impl);
   struct hk_expr_clone_ctx clone_ctx = {
      .verts_in = verts_in,
      .vs_out = vs_out,
   };

   nir_builder b =
      nir_builder_at(nir_after_block_before_jump(nir_impl_last_block(vs_impl)));

   for (unsigned loc = 0; loc < VARYING_SLOT_MAX; ++loc) {
      unsigned comp = 0;
      while (comp < 4) {
         if (plan[loc][comp].kind == HK_FOLD_OUT_NONE) {
            comp++;
            continue;
         }

         const uint8_t bit_size = plan[loc][comp].bit_size;
         const nir_alu_type src_type = plan[loc][comp].src_type;
         const bool medp = plan[loc][comp].sem.medium_precision;

         /* Group contiguous components of the same slot/bit_size/src_type into
          * a single store_output (e.g. vec4 POS, vec2 UV, scalar LAYER). */
         unsigned end = comp + 1;
         while (end < 4 && plan[loc][end].kind != HK_FOLD_OUT_NONE &&
                plan[loc][end].bit_size == bit_size &&
                plan[loc][end].src_type == src_type &&
                plan[loc][end].sem.medium_precision == medp) {
            end++;
         }

         const unsigned n = end - comp;
         nir_def *chans[4];
         for (unsigned i = 0; i < n; ++i) {
            const struct hk_fold_out_comp *p = &plan[loc][comp + i];
            switch (p->kind) {
            case HK_FOLD_OUT_PASSTHROUGH: {
               const struct hk_vs_comp_out *src =
                  &vs_out[p->src_slot][p->src_comp];
               chans[i] = nir_channel(&b, src->val.def, src->val.comp);
               break;
            }
            case HK_FOLD_OUT_CONST:
               chans[i] = nir_build_imm(&b, 1, bit_size, &p->const_val);
               break;
            case HK_FOLD_OUT_EXPR:
               chans[i] = hk_fold_clone_gs_expr_to_vs(&b, p->gs_expr,
                                                      &clone_ctx);
               break;
            default:
               UNREACHABLE("invalid fold plan kind");
            }
         }

         nir_def *val = nir_vec(&b, chans, n);
         nir_io_semantics sem = {
            .location = loc,
            .num_slots = 1,
            .medium_precision = medp,
         };
         nir_store_output(&b, val, nir_imm_int(&b, 0),
                          .base = 0,
                          .write_mask = BITFIELD_MASK(n),
                          .component = comp,
                          .src_type = src_type,
                          .io_semantics = sem);
         comp = end;
      }
   }

   util_dynarray_foreach(&old_stores, nir_instr *, instr_ptr) {
      nir_instr_remove(*instr_ptr);
   }
   util_dynarray_fini(&old_stores);

   vs->info.clip_distance_array_size = gs->info.clip_distance_array_size;
   vs->info.cull_distance_array_size = gs->info.cull_distance_array_size;
   vs->info.next_stage = gs->info.next_stage;

   nir_progress(true, vs_impl, nir_metadata_control_flow);
   NIR_PASS(_, vs, nir_opt_copy_prop);
   NIR_PASS(_, vs, nir_opt_constant_folding);
   NIR_PASS(_, vs, nir_opt_dce);
   NIR_PASS(_, vs, nir_recompute_io_bases, nir_var_shader_out);
   nir_shader_gather_info(vs, vs_impl);
   nir_validate_shader(vs, "after hk_nir_try_fold_passthrough_layer_gs");
   return true;
}
