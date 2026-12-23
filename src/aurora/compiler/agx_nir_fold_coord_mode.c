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

struct released_limit {
   nir_def *word;
   unsigned slot[2];
};

/* Recover a complete, unconditionally written preamble value. For a slot
 * being repurposed, prove that we see its only load, including subwords,
 * vectors, and implicit bindless loads.
 */
static nir_intrinsic_instr *
pixel_input(nir_shader *nir, nir_def *word, bool exclusive)
{
   nir_intrinsic_instr *read = nir_def_as_intrinsic_or_null(word);
   if (!read || read->intrinsic != nir_intrinsic_load_preamble ||
       nir_intrinsic_preamble_class(read) != nir_preamble_class_general)
      return NULL;
   unsigned base = nir_intrinsic_base(read);
   unsigned halves = DIV_ROUND_UP(word->bit_size, 16) * word->num_components;
   if (base >= 512 || (word->bit_size == 32 && (base & 1)))
      return NULL;

   nir_function_impl *pre = nir_shader_get_entrypoint(nir)->preamble->impl;
   nir_intrinsic_instr *found = NULL;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(I, block) {
            if (I->type != nir_instr_type_intrinsic || I == &read->instr)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(I);
            bool store = intr->intrinsic == nir_intrinsic_store_preamble;
            if (!store && !exclusive)
               continue;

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

            if (start >= base + halves || start + size <= base)
               continue;
            if (!store || found || impl != pre || block != nir_start_block(pre) ||
                start != base || intr->src[0].ssa->bit_size != word->bit_size ||
                intr->src[0].ssa->num_components != word->num_components)
               return NULL;
            found = intr;
         }
      }
   }
   return found;
}

static bool
float_literal(nir_alu_src src, uint32_t bits)
{
   return src.src.ssa->bit_size == 32 && src.src.ssa->num_components == 1 &&
          nir_src_is_const(src.src) && nir_alu_src_as_uint(src) == bits;
}

static bool
pixel_centre(nir_def *x)
{
   nir_alu_instr *add = nir_def_as_alu_or_null(x);
   if (!add || add->op != nir_op_fadd || !float_literal(add->src[1], 0x3f000000))
      return false;
   nir_alu_instr *u = nir_src_as_alu(add->src[0].src);
   if (!u || u->op != nir_op_u2f32 || u->def.num_components != 1)
      return false;
   nir_intrinsic_instr *coord = nir_src_as_intrinsic(u->src[0].src);
   return coord && coord->intrinsic == nir_intrinsic_load_pixel_coord &&
          coord->def.bit_size == 16;
}

/* The wrapped centre is either x or twice the conditional difference.
 * To disable wrapping select zero as the threshold and one as the scale.
 * x comes from a 16-bit pixel centre, so subtracting zero and multiplying
 * by one are exact. For the inverse map pick the offset and scale in the
 * preamble too. Only rewrite values immediately converted to integers.
 */
static bool
pixel_transform(nir_shader *nir, struct released_limit r, nir_alu_instr *sel)
{
   if (sel->op != nir_op_bcsel || sel->def.num_components != 1 ||
       sel->def.bit_size != 32 || !pixel_centre(sel->src[2].src.ssa))
      return false;
   struct coord_arm a;
   if (!match_coord_arm(sel->src[1], &a) || a.limit != r.word ||
       a.x != sel->src[2].src.ssa ||
       !float_literal(a.scale->src[1], 0x40000000))
      return false;

   nir_def *cond = sel->src[0].src.ssa;
   nir_alu_instr *cmp = nir_def_as_alu_or_null(cond);
   if (!cmp || cmp->op != nir_op_ine || cond->num_components != 1 ||
       !float_literal(cmp->src[1], 0) || list_length(&cond->uses) != 3)
      return false;
   nir_def *mode = cmp->src[0].src.ssa;
   if (mode->num_components != 1 || !list_is_singular(&mode->uses))
      return false;

   nir_intrinsic_instr *offset = NULL, *flag = NULL;
   nir_alu_instr *inverse[2], *test = NULL;
   unsigned n = 0;
   nir_foreach_use_including_if(src, cond) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *I = nir_src_use_instr(src);
      if (I == &sel->instr)
         continue;
      if (I->type != nir_instr_type_alu || n >= 2)
         return false;
      nir_alu_instr *s = nir_instr_as_alu(I);
      if (s->op != nir_op_bcsel || s->src[0].src.ssa != cond ||
          s->src[2].src.ssa != &sel->def || s->def.num_components != 1 ||
          !list_is_singular(&s->def.uses))
         return false;
      nir_foreach_use_including_if(use, &s->def) {
         if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
            return false;
         nir_op op = nir_instr_as_alu(nir_src_use_instr(use))->op;
         if (op != nir_op_f2u32 && op != nir_op_f2i32)
            return false;
      }
      nir_alu_instr *mul = single_alu(s->src[1], nir_op_fmul);
      if (!mul || !float_literal(mul->src[1], 0x3f000000))
         return false;
      nir_alu_instr *pick = single_alu(mul->src[0], nir_op_bcsel);
      if (!pick || pick->src[2].src.ssa != &sel->def)
         return false;
      nir_alu_instr *add = nir_src_as_alu(pick->src[1].src);
      nir_alu_instr *yes = single_alu(pick->src[0], nir_op_fneu);
      if (!add || add->op != nir_op_fadd || add->src[1].src.ssa != &sel->def ||
          add->src[0].swizzle[0] || !yes || !nir_src_is_const(yes->src[1].src) ||
          nir_alu_src_as_uint(yes->src[1]) != 0)
         return false;

      nir_intrinsic_instr *o = pixel_input(nir, add->src[0].src.ssa, false);
      nir_intrinsic_instr *f = pixel_input(nir, yes->src[0].src.ssa, false);
      if (!o || !f || (n && (o != offset || f != flag ||
                             test->fp_math_ctrl != yes->fp_math_ctrl)))
         return false;
      inverse[n++] = s;
      offset = o;
      flag = f;
      test = yes;
   }
   if (n != 2)
      return false;

   nir_intrinsic_instr *m = pixel_input(nir, mode, true);
   nir_intrinsic_instr *limit = pixel_input(nir, r.word, true);
   if (!m || !limit || flag == m || flag == limit || offset == m ||
       offset == limit)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_function_impl *pre = impl->preamble->impl;
   nir_builder pb = nir_builder_at(nir_after_block_before_jump(nir_start_block(pre)));
   nir_def *on = nir_ine_imm(&pb, m->src[0].ssa, 0);
   nir_def *one = nir_imm_float(&pb, 1.0f);
   nir_def *zero = nir_imm_float(&pb, 0.0f);
   nir_def *scale = nir_bcsel(&pb, on, nir_imm_float(&pb, 2.0f), one);
   nir_def *half = nir_bcsel(&pb, on, nir_imm_float(&pb, 0.5f), one);
   nir_def *bound = nir_bcsel(&pb, on, limit->src[0].ssa, zero);
   pb.fp_math_ctrl = test->fp_math_ctrl;
   nir_def *side = nir_fneu_imm(&pb, flag->src[0].ssa, 0.0f);
   nir_def *delta = nir_bcsel(&pb, nir_iand(&pb, on, side),
                              nir_channel(&pb, offset->src[0].ssa, 0), zero);
   unsigned inv = nir_intrinsic_base(m);
   nir_store_preamble(&pb, half, .base = inv);
   nir_store_preamble(&pb, bound, .base = nir_intrinsic_base(limit));
   nir_store_preamble(&pb, scale, .base = r.slot[0]);
   nir_store_preamble(&pb, delta, .base = r.slot[1]);
   nir_instr_remove(&m->instr);
   nir_instr_remove(&limit->instr);
   nir_progress(true, pre, nir_metadata_control_flow);

   nir_builder b = nir_builder_at(nir_before_instr(&sel->instr));
   b.fp_math_ctrl = a.scale->fp_math_ctrl;
   nir_def *x = nir_fmul(&b, &a.pick->def,
                         nir_load_preamble(&b, 1, 32, .base = r.slot[0]));
   nir_def_replace(&sel->def, x);
   for (unsigned i = 0; i < n; ++i) {
      b.cursor = nir_before_instr(&inverse[i]->instr);
      b.fp_math_ctrl = nir_fp_exact;
      nir_def *sum = nir_fadd(&b, nir_load_preamble(&b, 1, 32, .base = r.slot[1]), x);
      nir_def_replace(&inverse[i]->def,
                      nir_fmul(&b, sum, nir_load_preamble(&b, 1, 32, .base = inv)));
   }
   return true;
}


/* The coordinate mode can become a uniform expression after preamble
 * formation. If all three inputs were exported solely for this expression,
 * publish the chosen limit in the last input's slot. This needs no new slot
 * or load, and keeps the per-fragment comparison and arithmetic unchanged.
 */
static nir_def *
preamble_coord_limit(nir_builder *b, nir_def *cond, nir_def *a, nir_def *c,
                     struct released_limit *r)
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
   r->word = d[last];
   r->slot[0] = slots[last == 0 ? 1 : 0];
   r->slot[1] = slots[last == 2 ? 1 : 2];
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
fold_coord_mode(nir_builder *b, nir_alu_instr *sel, struct released_limit *r)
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
   nir_def *limit = preamble_coord_limit(b, cond, a.limit, c.limit, r);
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
   struct released_limit r = {0};
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(i, block) {
         if (i->type == nir_instr_type_alu)
            progress |= fold_coord_mode(&b, nir_instr_as_alu(i), &r);
      }
   }

   if (r.word && nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(i, block) {
            if (i->type == nir_instr_type_alu &&
                pixel_transform(nir, r, nir_instr_as_alu(i)))
               return nir_progress(true, impl, nir_metadata_control_flow);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
