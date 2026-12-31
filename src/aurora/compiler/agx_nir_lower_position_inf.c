/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Replace constant +/-infinity values flowing into VARYING_SLOT_POS with
 * quiet NaN.
 *
 * Vulkan applications such as DOOM: The Dark Ages use an infinite clip-space
 * component (commonly gl_Position = vec4(0, 0, 0, -INFINITY)) as a vertex
 * culling sentinel so triangles referencing invalid mesh vertices are dropped
 * by primitive clipping. On Apple AGX hardware with an active depth/stencil
 * attachment, the fixed-function clipper does not reject +/-infinity in
 * gl_Position and instead rasterizes the primitive as if the coordinate were
 * a large finite value, whereas quiet NaN in any component of gl_Position
 * reliably culls the primitive with zero fragments.
 *
 * Rewriting only constant +/-infinity leaves that reach VARYING_SLOT_POS
 * through mov/vec/phi/bcsel/fneg/fabs adds zero instructions to shaders that
 * do not emit infinite positions and leaves non-position consumers untouched.
 */

#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"

#define AGX_POS_QNAN_U32 UINT32_C(0x7fc00000)

struct pos_inf_node {
   nir_def *def;
   uint8_t comp;
   bool has_inf;
   bool phi_populated;
   nir_def *rewritten;
};

struct pos_inf_ctx {
   nir_shader *shader;
   nir_function_impl *impl;
   nir_def *qnan;
   struct util_dynarray nodes;
   struct hash_table_u64 *map;
};

static inline bool
u32_is_inf(uint32_t bits)
{
   return (bits & UINT32_C(0x7fffffff)) == UINT32_C(0x7f800000);
}

static inline uint64_t
node_key(const nir_def *def, unsigned comp)
{
   return ((uint64_t)(def->index + 1u) << 4) | (comp & 0xfu);
}

static bool
shader_has_f32_inf_const(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size != 32)
               continue;
            for (unsigned i = 0; i < lc->def.num_components; ++i) {
               if (u32_is_inf(lc->value[i].u32))
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
is_pos_store(const nir_intrinsic_instr *intr)
{
   return (intr->intrinsic == nir_intrinsic_store_output ||
           intr->intrinsic == nir_intrinsic_store_per_vertex_output) &&
          nir_intrinsic_has_io_semantics(intr) &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS &&
          intr->src[0].ssa->bit_size == 32;
}

static int
lookup_node(const struct pos_inf_ctx *ctx, const nir_def *def, unsigned comp)
{
   if (comp >= 16)
      return -1;
   void *val = _mesa_hash_table_u64_search(ctx->map, node_key(def, comp));
   return val ? (int)(uintptr_t)val - 1 : -1;
}

static int
intern_node(struct pos_inf_ctx *ctx, nir_def *def, unsigned comp)
{
   if (comp >= 16 || comp >= def->num_components)
      return -1;

   int idx = lookup_node(ctx, def, comp);
   if (idx >= 0)
      return idx;

   idx = (int)util_dynarray_num_elements(&ctx->nodes, struct pos_inf_node);
   struct pos_inf_node node = {
      .def = def,
      .comp = (uint8_t)comp,
   };
   util_dynarray_append(&ctx->nodes, node);
   _mesa_hash_table_u64_insert(ctx->map, node_key(def, comp),
                               (void *)(uintptr_t)(idx + 1));
   return idx;
}

static struct pos_inf_node *
get_node(struct pos_inf_ctx *ctx, int idx)
{
   return util_dynarray_element(&ctx->nodes, struct pos_inf_node, idx);
}

static void
enqueue_children(struct pos_inf_ctx *ctx, int idx)
{
   nir_def *def = get_node(ctx, idx)->def;
   const unsigned comp = get_node(ctx, idx)->comp;
   nir_instr *instr = nir_def_instr(def);

   switch (instr->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (lc->def.bit_size == 32 && comp < lc->def.num_components &&
          u32_is_inf(lc->value[comp].u32)) {
         get_node(ctx, idx)->has_inf = true;
      }
      break;
   }

   case nir_instr_type_alu: {
      if (def->bit_size != 32)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov || alu->op == nir_op_fneg ||
          alu->op == nir_op_fabs) {
         intern_node(ctx, alu->src[0].src.ssa, alu->src[0].swizzle[comp]);
      } else if (nir_op_is_vec(alu->op)) {
         if (comp < nir_op_infos[alu->op].num_inputs) {
            intern_node(ctx, alu->src[comp].src.ssa, alu->src[comp].swizzle[0]);
         }
      } else if (alu->op == nir_op_bcsel) {
         intern_node(ctx, alu->src[1].src.ssa, alu->src[1].swizzle[comp]);
         intern_node(ctx, alu->src[2].src.ssa, alu->src[2].swizzle[comp]);
      }
      break;
   }

   case nir_instr_type_phi: {
      if (def->bit_size != 32)
         break;
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         intern_node(ctx, src->src.ssa, comp);
      }
      break;
   }

   default:
      break;
   }
}

static bool
node_child_has_inf(const struct pos_inf_ctx *ctx, const nir_def *def,
                   unsigned comp)
{
   int cidx = lookup_node(ctx, def, comp);
   if (cidx < 0)
      return false;
   return util_dynarray_element(&ctx->nodes, struct pos_inf_node, cidx)->has_inf;
}

static bool
propagate_has_inf(struct pos_inf_ctx *ctx)
{
   bool any = false;
   bool changed;
   do {
      changed = false;
      const unsigned n =
         util_dynarray_num_elements(&ctx->nodes, struct pos_inf_node);
      for (unsigned i = 0; i < n; ++i) {
         struct pos_inf_node *node = get_node(ctx, (int)i);
         if (node->has_inf) {
            any = true;
            continue;
         }

         nir_def *def = node->def;
         const unsigned comp = node->comp;
         nir_instr *instr = nir_def_instr(def);
         bool inf = false;

         if (instr->type == nir_instr_type_alu && def->bit_size == 32) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_mov || alu->op == nir_op_fneg ||
                alu->op == nir_op_fabs) {
               inf = node_child_has_inf(ctx, alu->src[0].src.ssa,
                                        alu->src[0].swizzle[comp]);
            } else if (nir_op_is_vec(alu->op)) {
               if (comp < nir_op_infos[alu->op].num_inputs) {
                  inf = node_child_has_inf(ctx, alu->src[comp].src.ssa,
                                           alu->src[comp].swizzle[0]);
               }
            } else if (alu->op == nir_op_bcsel) {
               inf = node_child_has_inf(ctx, alu->src[1].src.ssa,
                                        alu->src[1].swizzle[comp]) ||
                     node_child_has_inf(ctx, alu->src[2].src.ssa,
                                        alu->src[2].swizzle[comp]);
            }
         } else if (instr->type == nir_instr_type_phi && def->bit_size == 32) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi) {
               if (node_child_has_inf(ctx, src->src.ssa, comp)) {
                  inf = true;
                  break;
               }
            }
         }

         if (inf) {
            node->has_inf = true;
            changed = true;
            any = true;
         }
      }
   } while (changed);
   return any;
}

static nir_def *
extract_scalar(nir_function_impl *impl, nir_def *def, unsigned comp)
{
   if (def->num_components == 1) {
      assert(comp == 0);
      return def;
   }

   nir_instr *parent = nir_def_instr(def);
   nir_cursor cursor = parent->type == nir_instr_type_phi
                          ? nir_after_phis(parent->block)
                          : nir_after_instr(parent);
   nir_builder b = nir_builder_at(cursor);
   return nir_channel(&b, def, comp);
}

static nir_def *
rewrite_scalar(struct pos_inf_ctx *ctx, nir_def *def, unsigned comp)
{
   int idx = lookup_node(ctx, def, comp);
   if (idx < 0 || !get_node(ctx, idx)->has_inf)
      return extract_scalar(ctx->impl, def, comp);

   struct pos_inf_node *node = get_node(ctx, idx);
   nir_instr *instr = nir_def_instr(def);

   if (node->rewritten &&
       (instr->type != nir_instr_type_phi || node->phi_populated))
      return node->rewritten;

   switch (instr->type) {
   case nir_instr_type_load_const:
      node->rewritten = ctx->qnan;
      return ctx->qnan;

   case nir_instr_type_phi: {
      nir_phi_instr *orig = nir_instr_as_phi(instr);
      nir_phi_instr *clone = nir_instr_as_phi(nir_def_instr(node->rewritten));
      node->phi_populated = true;
      nir_foreach_phi_src(src, orig) {
         nir_def *val = rewrite_scalar(ctx, src->src.ssa, comp);
         nir_phi_instr_add_src(clone, src->pred, val);
      }
      nir_instr_insert_after(&orig->instr, &clone->instr);
      return &clone->def;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_def *res = NULL;

      if (alu->op == nir_op_mov) {
         res = rewrite_scalar(ctx, alu->src[0].src.ssa,
                              alu->src[0].swizzle[comp]);
      } else if (nir_op_is_vec(alu->op)) {
         res = rewrite_scalar(ctx, alu->src[comp].src.ssa,
                              alu->src[comp].swizzle[0]);
      } else if (alu->op == nir_op_fneg || alu->op == nir_op_fabs) {
         nir_def *inner = rewrite_scalar(ctx, alu->src[0].src.ssa,
                                         alu->src[0].swizzle[comp]);
         if (inner == ctx->qnan) {
            res = ctx->qnan;
         } else {
            nir_builder b = nir_builder_at(nir_after_instr(&alu->instr));
            b.fp_math_ctrl = alu->fp_math_ctrl;
            res = alu->op == nir_op_fneg ? nir_fneg(&b, inner)
                                         : nir_fabs(&b, inner);
         }
      } else if (alu->op == nir_op_bcsel) {
         nir_def *cond = extract_scalar(ctx->impl, alu->src[0].src.ssa,
                                        alu->src[0].swizzle[comp]);
         nir_def *t = rewrite_scalar(ctx, alu->src[1].src.ssa,
                                     alu->src[1].swizzle[comp]);
         nir_def *f = rewrite_scalar(ctx, alu->src[2].src.ssa,
                                     alu->src[2].swizzle[comp]);
         nir_builder b = nir_builder_at(nir_after_instr(&alu->instr));
         b.fp_math_ctrl = alu->fp_math_ctrl;
         res = nir_bcsel(&b, cond, t, f);
      } else {
         UNREACHABLE("unexpected ALU opcode in pos_inf rewrite");
      }

      get_node(ctx, idx)->rewritten = res;
      return res;
   }

   default:
      UNREACHABLE("unexpected instruction type in pos_inf rewrite");
   }
}

static bool
lower_impl(nir_shader *s, nir_function_impl *impl)
{
   struct util_dynarray stores;
   util_dynarray_init(&stores, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_pos_store(intr))
            util_dynarray_append(&stores, intr);
      }
   }

   if (util_dynarray_num_elements(&stores, nir_intrinsic_instr *) == 0) {
      util_dynarray_fini(&stores);
      return false;
   }

   nir_index_ssa_defs(impl);

   struct pos_inf_ctx ctx = {
      .shader = s,
      .impl = impl,
      .map = _mesa_hash_table_u64_create(NULL),
   };
   util_dynarray_init(&ctx.nodes, NULL);

   util_dynarray_foreach(&stores, nir_intrinsic_instr *, intr_p) {
      nir_intrinsic_instr *intr = *intr_p;
      const unsigned base_comp = nir_intrinsic_component(intr);
      const unsigned mask = nir_intrinsic_write_mask(intr);
      nir_def *pos = intr->src[0].ssa;

      u_foreach_bit(c, mask) {
         if (base_comp + c < 4 && c < pos->num_components)
            intern_node(&ctx, pos, c);
      }
   }

   for (unsigned i = 0;
        i < util_dynarray_num_elements(&ctx.nodes, struct pos_inf_node); ++i) {
      enqueue_children(&ctx, (int)i);
   }

   bool progress = false;
   if (propagate_has_inf(&ctx)) {
      nir_builder b_top = nir_builder_at(nir_before_impl(impl));
      ctx.qnan = nir_imm_int(&b_top, AGX_POS_QNAN_U32);

      /* Pre-create cloned phis so loop back-edges resolve cleanly; each clone
       * is inserted into its block once all phi sources are populated so NIR
       * registers every source's use link. */
      const unsigned n =
         util_dynarray_num_elements(&ctx.nodes, struct pos_inf_node);
      for (unsigned i = 0; i < n; ++i) {
         struct pos_inf_node *node = get_node(&ctx, (int)i);
         if (!node->has_inf ||
             nir_def_instr(node->def)->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *clone = nir_phi_instr_create(s);
         nir_def_init(&clone->instr, &clone->def, 1, 32);
         node->rewritten = &clone->def;
      }

      util_dynarray_foreach(&stores, nir_intrinsic_instr *, intr_p) {
         nir_intrinsic_instr *intr = *intr_p;
         const unsigned base_comp = nir_intrinsic_component(intr);
         const unsigned mask = nir_intrinsic_write_mask(intr);
         nir_def *pos = intr->src[0].ssa;

         bool store_has_inf = false;
         u_foreach_bit(c, mask) {
            if (base_comp + c < 4 && c < pos->num_components &&
                node_child_has_inf(&ctx, pos, c)) {
               store_has_inf = true;
               break;
            }
         }
         if (!store_has_inf)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < pos->num_components; ++c) {
            if ((mask & BITFIELD_BIT(c)) && base_comp + c < 4 &&
                node_child_has_inf(&ctx, pos, c)) {
               comps[c] = rewrite_scalar(&ctx, pos, c);
            } else {
               comps[c] = nir_channel(&b, pos, c);
            }
         }
         nir_src_rewrite(&intr->src[0],
                         nir_vec(&b, comps, pos->num_components));
         progress = true;
      }

      for (unsigned i = 0; i < n; ++i) {
         struct pos_inf_node *node = get_node(&ctx, (int)i);
         if (node->has_inf && !node->phi_populated && node->rewritten &&
             nir_def_instr(node->def)->type == nir_instr_type_phi) {
            nir_instr_free(nir_def_instr(node->rewritten));
         }
      }
   }

   util_dynarray_fini(&ctx.nodes);
   _mesa_hash_table_u64_destroy(ctx.map);
   util_dynarray_fini(&stores);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_lower_position_inf(nir_shader *s)
{
   if (!shader_has_f32_inf_const(s))
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      progress |= lower_impl(s, impl);
   }
   return progress;
}
