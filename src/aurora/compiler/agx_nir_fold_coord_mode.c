/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

struct coord_arm {
   nir_alu_instr *scale, *pick, *test, *add, *neg;
   nir_def *x, *limit, *factor;
};

static nir_alu_instr *
single_alu(nir_alu_src src, nir_op op)
{
   nir_alu_instr *alu = nir_src_as_alu(src.src);
   if (!alu || alu->op != op || alu->def.num_components != 1 ||
       !list_is_singular(&alu->def.uses))
      return NULL;

   for (unsigned i = 0; i < nir_op_infos[op].num_inputs; ++i) {
      if (alu->src[i].src.ssa->num_components != 1)
         return NULL;
   }

   return alu;
}

/* scale * (x >= limit ? x - limit : x) */
static bool
match_coord_arm(nir_alu_src src, struct coord_arm *a)
{
   a->scale = single_alu(src, nir_op_fmul);
   if (!a->scale)
      return false;

   a->pick = single_alu(a->scale->src[0], nir_op_bcsel);
   if (!a->pick)
      return false;

   a->test = single_alu(a->pick->src[0], nir_op_fge);
   a->add = single_alu(a->pick->src[1], nir_op_fadd);
   if (!a->test || !a->add)
      return false;

   a->neg = single_alu(a->add->src[1], nir_op_fneg);
   a->x = a->pick->src[2].src.ssa;
   a->limit = a->test->src[1].src.ssa;
   a->factor = a->scale->src[1].src.ssa;
   return a->neg && a->neg->src[0].src.ssa == a->limit &&
          a->test->src[0].src.ssa == a->x && a->add->src[0].src.ssa == a->x &&
          a->x->divergent && !a->limit->divergent;
}

/* The coordinate mode can become a uniform expression after preamble
 * formation. If all three inputs were exported solely for this expression,
 * publish the chosen limit in the last input's slot. This needs no new slot
 * or load, and keeps the per-fragment comparison and arithmetic unchanged.
 */
static nir_def *
preamble_coord_limit(nir_builder *b, nir_def *cond, nir_def *a, nir_def *c)
{
   if (!b->impl->preamble || !nir_def_is_alu(cond) ||
       !list_is_singular(&cond->uses))
      return NULL;

   nir_alu_instr *cmp = nir_def_as_alu(cond);
   if (cmp->op != nir_op_ine || !nir_src_is_const(cmp->src[1].src) ||
       cmp->src[1].src.ssa->bit_size != 32 ||
       cmp->src[1].src.ssa->num_components != 1 ||
       nir_src_as_uint(cmp->src[1].src) != 0)
      return NULL;

   /* The match already accounts for the mode comparison and both uses
    * of each threshold (test and negate). Do not redirect shared inputs.
    */
   nir_def *d[3] = {cmp->src[0].src.ssa, a, c};
   unsigned slots[3];
   for (unsigned i = 0; i < 3; ++i) {
      if (!nir_def_is_intrinsic(d[i]) || d[i]->num_components != 1 ||
          d[i]->bit_size != 32 || list_length(&d[i]->uses) != (i ? 2 : 1))
         return NULL;
      nir_intrinsic_instr *load = nir_def_as_intrinsic(d[i]);
      if (load->intrinsic != nir_intrinsic_load_preamble ||
          nir_intrinsic_preamble_class(load) != nir_preamble_class_general)
         return NULL;
      slots[i] = nir_intrinsic_base(load);
      if (slots[i] >= 512 || (slots[i] & 1))
         return NULL;
   }
   if (slots[0] == slots[1] || slots[0] == slots[2] || slots[1] == slots[2])
      return NULL;

   nir_function_impl *pre = b->impl->preamble->impl;
   nir_intrinsic_instr *stores[3] = {0};
   unsigned last = 0;

   /* Prove a single unconditional store per slot and no other consumer,
    * including wider loads, subwords and implicit bindless heap uses.
    */
   nir_foreach_function_impl(impl, b->shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool store = intr->intrinsic == nir_intrinsic_store_preamble;
            unsigned start, size;
            if (store || intr->intrinsic == nir_intrinsic_load_preamble) {
               if (nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
                  continue;
               start = nir_intrinsic_base(intr);
               nir_def *v = store ? intr->src[0].ssa : &intr->def;
               size = DIV_ROUND_UP(v->bit_size, 16) * v->num_components;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx ||
                       intr->intrinsic == nir_intrinsic_bindless_sampler_agx) {
               start = nir_intrinsic_desc_set(intr);
               size = 4;
            } else {
               continue;
            }

            for (unsigned i = 0; i < 3; ++i) {
               if (start >= slots[i] + 2 || start + size <= slots[i])
                  continue;
               if (!store) {
                  if (instr != nir_def_instr(d[i]))
                     return NULL;
                  continue;
               }
               nir_def *value = intr->src[0].ssa;
               if (impl != pre || block != nir_start_block(pre) || stores[i] ||
                   start != slots[i] || value->num_components != 1 ||
                   value->bit_size != 32)
                  return NULL;
               stores[i] = intr;
               last = i;
            }
         }
      }
   }
   if (!stores[0] || !stores[1] || !stores[2])
      return NULL;

   nir_builder pb = nir_builder_at(nir_before_instr(&stores[last]->instr));
   nir_def *test = nir_ine_imm(&pb, stores[0]->src[0].ssa, 0);
   nir_def *limit = nir_bcsel(&pb, test, stores[1]->src[0].ssa,
                              stores[2]->src[0].ssa);
   nir_src_rewrite(&stores[last]->src[0], limit);
   for (unsigned i = 0; i < 3; ++i) {
      if (i != last)
         nir_instr_remove(&stores[i]->instr);
   }
   nir_progress(true, pre, nir_metadata_control_flow);
   return d[last];
}

/* Both arms run unconditionally. Select the uniform threshold instead
 * of selecting their results. Reproduce each floating-point operation
 * and its controls, including the comparison for unordered operands.
 */
static bool
fold_coord_mode(nir_builder *b, nir_alu_instr *sel)
{
   if (sel->op != nir_op_bcsel || sel->def.num_components != 1 ||
       sel->def.bit_size != 32 || sel->src[0].src.ssa->num_components != 1 ||
       sel->src[0].src.ssa->divergent)
      return false;

   struct coord_arm a, c;
   if (!match_coord_arm(sel->src[1], &a) || !match_coord_arm(sel->src[2], &c) ||
       a.x != c.x || a.factor != c.factor || a.limit == c.limit ||
       a.neg->fp_math_ctrl != c.neg->fp_math_ctrl ||
       a.add->fp_math_ctrl != c.add->fp_math_ctrl ||
       a.test->fp_math_ctrl != c.test->fp_math_ctrl ||
       a.scale->fp_math_ctrl != c.scale->fp_math_ctrl)
      return false;

   b->cursor = nir_before_instr(&sel->instr);
   nir_def *cond = sel->src[0].src.ssa;
   nir_def *limit = preamble_coord_limit(b, cond, a.limit, c.limit);
   if (!limit)
      limit = nir_bcsel(b, cond, a.limit, c.limit);
   b->fp_math_ctrl = a.test->fp_math_ctrl;
   nir_def *test = nir_fge(b, a.x, limit);
   b->fp_math_ctrl = a.neg->fp_math_ctrl;
   nir_def *neg = nir_fneg(b, limit);
   b->fp_math_ctrl = a.add->fp_math_ctrl;
   nir_def *diff = nir_fadd(b, a.x, neg);
   nir_def *coord = nir_bcsel(b, test, diff, a.x);
   b->fp_math_ctrl = a.scale->fp_math_ctrl;
   nir_def_replace(&sel->def, nir_fmul(b, coord, a.factor));
   return true;
}

bool
agx_nir_fold_coord_mode(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   /* Limit the rewrite to small programs. In large materials it can
    * change scheduling enough to push allocation over a register tier.
    */
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(i, block) {
         if (++count > 1200)
            return false;
      }
   }

   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(i, block) {
         if (i->type == nir_instr_type_alu)
            progress |= fold_coord_mode(&b, nir_instr_as_alu(i));
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
