/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"
#include "agx_nir_lanes.h"

/*
 * A fragment shader that discards runs its depth/stencil test in the coverage
 * update after its last demote (agx_nir_lower_sample_mask.c). Until then the
 * fragment neither hides what lies behind it nor learns that it is hidden
 * itself, so everything above the last demote runs for every layer of overdraw.
 *
 * Material shaders often discard last, although they know early what to
 * discard: a dithered fade compares an opacity from a buffer with a pattern of
 * the pixel's position, and an alpha test needs one of many textures. Even a
 * draw that never discards waits for the end of the shader then.
 *
 * Move the demotes to the top of the shader together with what they are
 * computed from, in the same control flow, and leave the rest below:
 *
 *    A; B; if (c) { D; demote_if(d) }; E
 *
 * becomes, when neither c nor d needs B,
 *
 *    A; if (c) { D; demote_if(d) }; B; E
 */

/* As worth_moving() in agx_nir_lower_sample_mask.c. */
#define MIN_MOVED_COST 64

/* A sample costs far more than the instruction. */
#define TEXTURE_COST 16

/* Every fragment pays for an instruction that has to run twice, but only hidden
 * ones gain from an early test: break even with one in eight hidden. */
#define DUPLICATE_COST 8

/* Values that are known earlier also stay in registers for longer. Ask for a
 * quarter of the shader to run after the test instead of before it. */
#define MIN_MOVED_SHARE 4

/* instr->pass_flags */
#define NEEDED (1 << 0) /* a demote needs this instruction */
#define LIVE   (1 << 1) /* so does something else, which stays below */

struct exported {
   nir_def *def;
   nir_variable *var;
};

struct hoist {
   nir_function_impl *impl;
   nir_builder b;

   /* Needed instructions, in the order they were found and in program order */
   struct util_dynarray found;
   struct util_dynarray needed;

   /* Copies of what the demotes need */
   struct hash_table *remap;
   struct util_dynarray exports;
};

static nir_intrinsic_instr *
as_demote(nir_instr *instr)
{
   nir_intrinsic_instr *intr = instr->type == nir_instr_type_intrinsic
                                  ? nir_instr_as_intrinsic(instr)
                                  : NULL;

   return intr && intr->intrinsic == nir_intrinsic_demote_samples ? intr : NULL;
}

static bool
is_top_level(const nir_block *block)
{
   return block->cf_node.parent->type == nir_cf_node_function;
}

static bool
is_derivative(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

/* Whether the instruction gives the same result at the top of the shader, in a
 * copy of its control flow. */
static bool
can_move(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
      return true;
   case nir_instr_type_phi: {
      /* Not of a loop */
      nir_cf_node *prev = nir_cf_node_prev(&instr->block->cf_node);
      return prev && prev->type == nir_cf_node_if;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return as_demote(instr) || is_derivative(intr->intrinsic) ||
             nir_intrinsic_can_reorder(intr);
   }
   default:
      return false;
   }
}

static void
need(struct hoist *h, nir_instr *instr)
{
   if (!(instr->pass_flags & NEEDED)) {
      instr->pass_flags |= NEEDED;
      util_dynarray_append(&h->found, instr);
   }
}

static bool
need_src(nir_src *src, void *data)
{
   need(data, nir_def_instr(src->ssa));
   return true;
}

static nir_if *
if_above_phi(nir_instr *phi)
{
   return nir_cf_node_as_if(nir_cf_node_prev(&phi->block->cf_node));
}

/* Mark everything that the needed instructions from the given one on are
 * computed from. Returns false if some of it cannot move, or is a texture where
 * those are not wanted. */
static bool
need_sources(struct hoist *h, unsigned first, bool textures)
{
   for (unsigned i = first;
        i < util_dynarray_num_elements(&h->found, nir_instr *); ++i) {
      nir_instr *instr = *util_dynarray_element(&h->found, nir_instr *, i);

      if (!can_move(instr) || (instr->type == nir_instr_type_tex && !textures))
         return false;

      nir_foreach_src(instr, need_src, h);

      if (instr->type == nir_instr_type_phi)
         need_src(&if_above_phi(instr)->condition, h);

      for (nir_cf_node *node = instr->block->cf_node.parent;
           node->type != nir_cf_node_function; node = node->parent) {
         if (node->type != nir_cf_node_if)
            return false;

         need_src(&nir_cf_node_as_if(node)->condition, h);
      }
   }

   return true;
}

static bool
block_needed(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->pass_flags & NEEDED)
         return true;
   }

   return false;
}

static bool
if_needed(nir_if *nif)
{
   nir_foreach_block_in_cf_node(block, &nif->cf_node) {
      if (block_needed(block))
         return true;
   }

   nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node))) {
      if (phi->instr.pass_flags & NEEDED)
         return true;
   }

   return false;
}

static bool
need_whole_if(struct hoist *h, nir_if *nif)
{
   const unsigned first = util_dynarray_num_elements(&h->found, nir_instr *);

   nir_foreach_block_in_cf_node(block, &nif->cf_node) {
      nir_foreach_instr(instr, block)
         need(h, instr);
   }

   nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node)))
      need(h, &phi->instr);

   if (need_sources(h, first, false))
      return true;

   while (util_dynarray_num_elements(&h->found, nir_instr *) > first) {
      nir_instr *instr = util_dynarray_pop(&h->found, nir_instr *);
      instr->pass_flags = 0;
   }

   return false;
}

/* An if of which only a part is needed ends up as two, with values in registers
 * from one to the other. Move it as a whole where that takes no more textures
 * along: nothing in it runs earlier than it did. */
static void
need_whole_ifs(struct hoist *h, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      if (if_needed(nif) && !need_whole_if(h, nif)) {
         need_whole_ifs(h, &nif->then_list);
         need_whole_ifs(h, &nif->else_list);
      }
   }
}

struct cost {
   /* The work that the last demote waits for without needing it, or 0 if a
    * demote must not move above some of it */
   unsigned above;
   unsigned total;
};

static struct cost
find_cost(struct hoist *h, nir_instr *last_demote)
{
   struct cost cost = {0};
   unsigned above = 0;
   bool can_hoist = true, seen_last = false;

   nir_foreach_block(block, h->impl) {
      nir_foreach_instr(instr, block) {
         unsigned c = 1;

         if (instr == last_demote)
            seen_last = true;

         switch (instr->type) {
         case nir_instr_type_tex:
            c = TEXTURE_COST;
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            can_hoist &=
               seen_last || as_demote(instr) ||
               (nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
            break;
         }
         case nir_instr_type_call:
         case nir_instr_type_cmat_call:
            can_hoist &= seen_last;
            break;
         case nir_instr_type_jump: {
            /* Jumps of a loop stay in the loop, a halt does not. */
            nir_jump_type type = nir_instr_as_jump(instr)->type;
            can_hoist &=
               seen_last || (type != nir_jump_halt && type != nir_jump_return);
            c = 0;
            break;
         }
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
         case nir_instr_type_phi:
            c = 0;
            break;
         default:
            break;
         }

         cost.total += c;
         if (!seen_last && !(instr->pass_flags & NEEDED))
            above += c;
      }
   }

   cost.above = can_hoist ? above : 0;
   return cost;
}

/* Whether the early test is worth it to the visible fragments. */
static bool
should_hoist(struct cost cost, unsigned duplicates)
{
   return cost.above >= MIN_MOVED_COST + DUPLICATE_COST * duplicates &&
          cost.above * MIN_MOVED_SHARE >= cost.total;
}

static bool
used_below(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return true;

      nir_instr *instr = nir_src_use_instr(use);
      if (!(instr->pass_flags & NEEDED) || (instr->pass_flags & LIVE))
         return true;
   }

   return false;
}

/* Whether to carry a value from its copy to the uses below, rather than to
 * compute it again. */
static bool
should_export(nir_instr *instr)
{
   if (!(instr->pass_flags & LIVE) || nir_instr_def(instr)->bit_size == 1)
      return false;

   return instr->type == nir_instr_type_tex ||
          (instr->type == nir_instr_type_intrinsic &&
           nir_intrinsic_has_access(nir_instr_as_intrinsic(instr)));
}

/* The copy of an instruction outside of control flow replaces it. Inside of an
 * if the copy does not dominate the uses below. Find what those still need, and
 * return how many instructions run twice for it. */
static unsigned
mark_live(struct hoist *h)
{
   unsigned duplicates = 0;

   nir_foreach_block(block, h->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->pass_flags & NEEDED)
            util_dynarray_append(&h->needed, instr);
      }
   }

   util_dynarray_foreach_reverse(&h->needed, nir_instr *, instr) {
      if (is_top_level((*instr)->block) || as_demote(*instr) ||
          !used_below(nir_instr_def(*instr)))
         continue;

      (*instr)->pass_flags |= LIVE;
      if (!should_export(*instr) &&
          (*instr)->type != nir_instr_type_load_const &&
          (*instr)->type != nir_instr_type_undef)
         ++duplicates;
   }

   return duplicates;
}

static nir_def *
remap(struct hoist *h, nir_def *def)
{
   return _mesa_hash_table_search(h->remap, def)->data;
}

static void
copy_block(struct hoist *h, nir_block *block)
{
   nir_builder *b = &h->b;

   nir_foreach_instr(instr, block) {
      if (!(instr->pass_flags & NEEDED) || instr->type == nir_instr_type_phi)
         continue;

      nir_instr *copy = nir_instr_clone_deep(b->shader, instr, h->remap);
      copy->pass_flags = 0;
      nir_builder_instr_insert(b, copy);

      if (should_export(instr)) {
         nir_def *def = nir_instr_def(instr);
         struct exported e = {
            .def = def,
            .var = nir_local_variable_create(
               h->impl,
               glsl_vector_type(nir_get_glsl_base_type_for_nir_type(
                                   nir_type_uint | def->bit_size),
                                def->num_components),
               "hoisted"),
         };
         nir_store_var(b, e.var, nir_instr_def(copy),
                       nir_component_mask(def->num_components));
         util_dynarray_append(&h->exports, e);
      }
   }
}

static void
copy_list(struct hoist *h, struct exec_list *list)
{
   nir_builder *b = &h->b;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         copy_block(h, nir_cf_node_as_block(node));
         continue;
      }

      /* Nothing in a loop is needed. */
      if (node->type != nir_cf_node_if || !if_needed(nir_cf_node_as_if(node)))
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      nir_if *copy = nir_push_if(b, remap(h, nif->condition.ssa));
      copy->control = nif->control;
      copy_list(h, &nif->then_list);
      nir_push_else(b, copy);
      copy_list(h, &nif->else_list);
      nir_pop_if(b, copy);

      nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(node))) {
         if (!(phi->instr.pass_flags & NEEDED))
            continue;

         nir_def *then_def =
            nir_phi_get_src_from_block(phi, nir_if_last_then_block(nif))
               ->src.ssa;
         nir_def *else_def =
            nir_phi_get_src_from_block(phi, nir_if_last_else_block(nif))
               ->src.ssa;
         _mesa_hash_table_insert(
            h->remap, &phi->def,
            nir_if_phi(b, remap(h, then_def), remap(h, else_def)));
      }
   }
}

static void
move_needed(struct hoist *h)
{
   /* Take the shader out, so that the walk does not see the copies. */
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(h->impl), nir_after_impl(h->impl));
   h->b = nir_builder_at(nir_before_impl(h->impl));
   copy_list(h, &body.list);
   nir_cf_reinsert(&body, nir_after_impl(h->impl));

   util_dynarray_foreach(&h->exports, struct exported, e) {
      h->b.cursor = nir_before_instr(nir_def_instr(e->def));
      nir_def_rewrite_uses(e->def, nir_load_var(&h->b, e->var));
   }

   util_dynarray_foreach(&h->needed, nir_instr *, instr) {
      if (as_demote(*instr))
         nir_instr_remove(*instr);
      else if (is_top_level((*instr)->block))
         nir_def_rewrite_uses(nir_instr_def(*instr),
                              remap(h, nir_instr_def(*instr)));
   }
}

bool
agx_nir_opt_hoist_demotes(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   /* These do not test after the last demote, or need the fragments that fail
    * the test to run on. */
   if (!shader->info.fs.uses_discard || shader->info.fs.early_fragment_tests ||
       shader->info.fs.uses_sample_shading || shader->info.writes_memory ||
       (shader->info.outputs_written & (BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
                                        BITFIELD64_BIT(FRAG_RESULT_DEPTH))))
      return nir_no_progress(impl);

   struct hoist h = {.impl = impl};
   util_dynarray_init(&h.found, NULL);
   util_dynarray_init(&h.needed, NULL);
   util_dynarray_init(&h.exports, NULL);

   nir_instr *last_demote = NULL;
   bool lane_state = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         instr->pass_flags = 0;

         if (as_demote(instr)) {
            need(&h, instr);
            last_demote = instr;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            lane_state |= !is_derivative(intr->intrinsic) &&
                          agx_nir_reads_active_lanes(intr);
         }
      }
   }

   bool progress = last_demote && !lane_state && need_sources(&h, 0, true);

   if (progress) {
      need_whole_ifs(&h, &impl->body);
      progress = should_hoist(find_cost(&h, last_demote), mark_live(&h));
   }

   if (progress) {
      h.remap = _mesa_pointer_hash_table_create(NULL);
      move_needed(&h);
      _mesa_hash_table_destroy(h.remap, NULL);
   }

   util_dynarray_fini(&h.found);
   util_dynarray_fini(&h.needed);
   util_dynarray_fini(&h.exports);

   if (!progress)
      return nir_no_progress(impl);

   nir_progress(true, impl, nir_metadata_none);
   /* Not NIR_PASS: the caller's NIR_PASS checks metadata once around us. */
   nir_lower_vars_to_ssa(shader);
   nir_opt_dce(shader);
   nir_opt_dead_cf(shader);
   return true;
}
