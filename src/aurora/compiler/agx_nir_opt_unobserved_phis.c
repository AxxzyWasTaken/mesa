/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

/*
 * A variable declared outside a loop and written only on some paths becomes a
 * phi web that carries its previous value around the loop:
 *
 *    loop {
 *       old = phi(undef, value)
 *       hit = ...
 *       if (hit) { new = ... }
 *       value = phi(new, old)
 *       if (!hit) break;
 *       use(value)
 *    }
 *
 * The use only runs if hit is true, when value is new. Nothing ever reads old,
 * but it still occupies registers through the whole loop body. Helpers with
 * out parameters that return whether they wrote them ("if (!trace(ray, t, id))
 * break;") and search loops that set a found flag next to their result both
 * inline to this shape. Around a ray traversal, which dominates the lifetime
 * of the thread, each such value costs occupancy or a spill.
 *
 * DCE cannot remove the web because value has a real use. Find which phi
 * sources can reach a real use instead: walk back from every use through the
 * phis, and at each phi drop the sources that contradict a condition known to
 * hold at the use. A condition is known if the use is dominated by one side of
 * an if. It selects the source of a phi if
 *
 *  - the phi merges an if on the same condition, or
 *  - the condition is itself a phi in the same block, so that its constant
 *    sources name the edges that cannot have been taken. A non-constant source
 *    is then known to hold at the end of that predecessor.
 *
 * A def that dominates a phi's block is not executed again between the phi and
 * any use the phi dominates, or there would be a path to the use that avoids
 * the phi. The condition and the phi therefore belong to the same iteration.
 *
 * agx_nir_opt_unobserved_phis() turns loop-carried sources that reach no use into
 * undef, which leaves the rest of the web to DCE. If another phi in the block
 * has the same value on every edge that matters, it uses that one instead, so
 * that the value does not end up in two registers. No value any path can read
 * changes.
 *
 * What remains are phis that merge a value with nothing, such as the phi of
 * value above if new does not dominate it. The backend would have to write
 * something to the register on the other edge, on every iteration that does not
 * find a hit. agx_nir_mark_unobserved_phi_srcs() lets it leave the register
 * alone instead. This is not the same as ignoring undef: shaders that read
 * uninitialized variables keep reading zero.
 */

/* Distinct conditions tracked per phi before assuming all sources are read.
 * This bounds the walk, so that it stays linear in the number of phis. */
#define MAX_CONTEXTS 8

/* The 1-bit def is known to equal value. No condition if def is NULL. */
struct condition {
   nir_def *def;
   bool value;
};

struct context {
   nir_block *arm;
   struct condition cond;
};

struct phi_state {
   nir_phi_instr *phi;
   uint64_t observed;
   struct context contexts[MAX_CONTEXTS];
   uint8_t num_contexts;
   bool all_observed;
};

struct phi_use {
   nir_phi_instr *phi;
   nir_block *block;
   struct condition cond;
};

struct observe_state {
   /* Indexed by nir_def::index, 0 or 1 + the index of the phi in phis */
   uint32_t *phi_index;
   struct phi_state *phis;

   /* Indexed by nir_block::index, the closest dominator (or the block itself)
    * that is the first block of a then or an else. */
   nir_block **arm;

   struct util_dynarray worklist;
};

static struct condition
chase_inot(nir_def *def, bool value)
{
   while (nir_def_is_alu(def)) {
      nir_alu_instr *alu = nir_def_as_alu(def);
      if (alu->op != nir_op_inot || alu->def.bit_size != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;

      def = alu->src[0].src.ssa;
      value = !value;
   }

   return (struct condition){def, value};
}

static nir_if *
block_as_arm(nir_block *block)
{
   if (block->cf_node.parent->type != nir_cf_node_if)
      return NULL;

   nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
   return block == nir_if_first_then_block(nif) ||
                block == nir_if_first_else_block(nif)
             ? nif
             : NULL;
}

static bool
is_loop_header(const nir_block *block)
{
   return block->cf_node.parent->type == nir_cf_node_loop &&
          block ==
             nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent));
}

static nir_phi_instr *
def_as_phi(nir_def *def)
{
   return nir_def_is_phi(def) ? nir_def_as_phi(def) : NULL;
}

/* Given that cond holds at a use of phi, clear the sources of phi that cannot
 * be the value used. For the others, set known to what cond implies at the end
 * of the predecessor, unless something is already known there. */
static uint64_t
apply_condition(nir_phi_instr *phi, struct condition cond, uint64_t allowed,
                struct condition *known)
{
   nir_block *block = phi->instr.block;
   nir_phi_instr *cond_phi = def_as_phi(cond.def);

   if (cond_phi && cond_phi->instr.block == block) {
      unsigned i = 0;
      nir_foreach_phi_src(src, phi) {
         nir_phi_src *cond_src = nir_phi_get_src_from_block(cond_phi, src->pred);
         struct condition c = chase_inot(cond_src->src.ssa, cond.value);

         if (nir_def_is_const(c.def)) {
            /* Any nonzero value is true once booleans are lowered */
            if ((nir_src_as_uint(nir_src_for_ssa(c.def)) != 0) != c.value)
               allowed &= ~BITFIELD64_BIT(i);
         } else if (!known[i].def) {
            known[i] = c;
         }
         ++i;
      }

      return allowed;
   }

   /* Anything else defined here or later says nothing about the edge taken */
   if (nir_def_block(cond.def) == block ||
       !nir_block_dominates(nir_def_block(cond.def), block))
      return allowed;

   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   nir_block *not_taken = NULL;

   if (prev && prev->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(prev);
      struct condition then = chase_inot(nif->condition.ssa, true);

      if (then.def == cond.def) {
         not_taken = then.value == cond.value ? nir_if_last_else_block(nif)
                                              : nir_if_last_then_block(nif);
      }
   }

   unsigned i = 0;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == not_taken)
         allowed &= ~BITFIELD64_BIT(i);
      else if (!known[i].def)
         known[i] = cond;
      ++i;
   }

   return allowed;
}

/* phi is read in (or on the edge out of) use_block, where cond holds */
static void
observe_phi(struct observe_state *state, nir_phi_instr *phi,
            nir_block *use_block, struct condition cond)
{
   struct phi_state *st = &state->phis[state->phi_index[phi->def.index] - 1];
   if (st->all_observed)
      return;

   /* Only an if after the phi can tell the paths into the phi apart */
   nir_block *block = phi->instr.block;
   nir_block *arm = state->arm[use_block->index];
   if (arm && (arm == block || !nir_block_dominates(block, arm)))
      arm = NULL;

   const unsigned num_srcs = exec_list_length(&phi->srcs);
   for (unsigned i = 0; i < st->num_contexts; ++i) {
      const struct context *ctx = &st->contexts[i];
      if (ctx->arm == arm && ctx->cond.def == cond.def &&
          ctx->cond.value == cond.value)
         return;
   }

   struct condition known[64];
   uint64_t allowed = BITFIELD64_MASK(MIN2(num_srcs, 64));
   memset(known, 0, MIN2(num_srcs, 64) * sizeof(known[0]));

   if ((!arm && !cond.def) || num_srcs > 64 ||
       st->num_contexts == MAX_CONTEXTS) {
      st->all_observed = true;
   } else {
      st->contexts[st->num_contexts++] = (struct context){arm, cond};

      if (cond.def)
         allowed = apply_condition(phi, cond, allowed, known);

      while (arm && arm != block && nir_block_dominates(block, arm)) {
         nir_if *nif = block_as_arm(arm);
         struct condition c = chase_inot(nif->condition.ssa,
                                         arm == nir_if_first_then_block(nif));
         allowed = apply_condition(phi, c, allowed, known);
         arm = state->arm[arm->imm_dom->index];
      }
   }

   st->observed |= allowed;

   unsigned i = 0;
   nir_foreach_phi_src(src, phi) {
      nir_phi_instr *src_phi = def_as_phi(src->src.ssa);

      if (src_phi && (st->all_observed || (allowed & BITFIELD64_BIT(i)))) {
         struct phi_use use = {src_phi, src->pred};
         if (!st->all_observed)
            use.cond = known[i];
         util_dynarray_append(&state->worklist, use);
      }
      ++i;
   }
}

/* Fill in state for a function with loops. Returns the number of phis, or zero
 * if there is nothing to gain. */
static unsigned
find_observed(nir_function_impl *impl, struct observe_state *state,
              void *mem_ctx)
{
   bool has_loop = false;
   unsigned num_phis = 0;
   nir_foreach_block(block, impl) {
      has_loop |= is_loop_header(block);
      nir_foreach_phi(phi, block)
         ++num_phis;
   }

   if (!has_loop || !num_phis)
      return 0;

   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_dominance);

   *state = (struct observe_state){
      .phi_index = rzalloc_array(mem_ctx, uint32_t, impl->ssa_alloc),
      .phis = rzalloc_array(mem_ctx, struct phi_state, num_phis),
      .arm = rzalloc_array(mem_ctx, nir_block *, impl->num_blocks),
   };
   util_dynarray_init(&state->worklist, mem_ctx);

   num_phis = 0;
   nir_foreach_block(block, impl) {
      /* Dominators come first in source order */
      if (block_as_arm(block) && block->imm_dom)
         state->arm[block->index] = block;
      else if (block->imm_dom)
         state->arm[block->index] = state->arm[block->imm_dom->index];

      nir_foreach_phi(phi, block) {
         state->phis[num_phis].phi = phi;
         state->phi_index[phi->def.index] = ++num_phis;
      }
   }

   /* Start from the uses that are not phis */
   for (unsigned i = 0; i < num_phis; ++i) {
      nir_phi_instr *phi = state->phis[i].phi;

      nir_foreach_use_including_if(src, &phi->def) {
         if (nir_src_is_if(src) ||
             nir_src_use_instr(src)->type != nir_instr_type_phi) {
            observe_phi(state, phi, nir_src_get_block(src),
                        (struct condition){0});
         }
      }
   }

   while (util_dynarray_num_elements(&state->worklist, struct phi_use)) {
      struct phi_use use = util_dynarray_pop(&state->worklist, struct phi_use);
      observe_phi(state, use.phi, use.block, use.cond);
   }

   return num_phis;
}

static void
observe_src(struct phi_state *st, const nir_block *pred)
{
   unsigned s = 0;
   nir_foreach_phi_src(src, st->phi) {
      if (src->pred == pred)
         st->observed |= BITFIELD64_BIT(s);
      ++s;
   }
}

/* Find another phi in the block that equals phi on every edge observed */
static struct phi_state *
find_equal_phi(const struct observe_state *state, const struct phi_state *st)
{
   nir_foreach_phi(other, st->phi->instr.block) {
      if (other == st->phi ||
          other->def.num_components != st->phi->def.num_components ||
          other->def.bit_size != st->phi->def.bit_size)
         continue;

      bool equal = true;
      unsigned s = 0;
      nir_foreach_phi_src(src, st->phi) {
         if ((st->observed & BITFIELD64_BIT(s++)) &&
             nir_phi_get_src_from_block(other, src->pred)->src.ssa !=
                src->src.ssa) {
            equal = false;
            break;
         }
      }

      if (equal)
         return &state->phis[state->phi_index[other->def.index] - 1];
   }

   return NULL;
}

static bool
opt_unobserved_phis_impl(nir_function_impl *impl)
{
   void *mem_ctx = ralloc_context(NULL);
   struct observe_state state;
   const unsigned num_phis = find_observed(impl, &state, mem_ctx);
   bool progress = false;
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_state *st = &state.phis[i];
      if (st->all_observed || !st->observed)
         continue;

      struct phi_state *equal = find_equal_phi(&state, st);
      if (!equal)
         continue;

      /* The uses of phi are now uses of the other one. They observe the same
       * sources through it, so nothing changes for the phis before it. */
      unsigned s = 0;
      nir_foreach_phi_src(src, st->phi) {
         if (st->observed & BITFIELD64_BIT(s++))
            observe_src(equal, src->pred);
      }

      nir_def_replace(&st->phi->def, &equal->phi->def);
      st->phi = NULL;
      progress = true;
   }

   for (unsigned i = 0; i < num_phis; ++i) {
      const struct phi_state *st = &state.phis[i];
      if (st->all_observed || !st->phi)
         continue;

      unsigned s = 0;
      nir_foreach_phi_src(src, st->phi) {
         const bool observed = st->observed & BITFIELD64_BIT(s++);
         nir_phi_instr *src_phi = def_as_phi(src->src.ssa);
         if (observed || !src_phi)
            continue;

         /* Break the web where the loop carries it, or where it is dead. Other
          * sources are not live around the loop because of this phi, and are
          * cheaper to coalesce with it than to replace. */
         const struct phi_state *src_st =
            &state.phis[state.phi_index[src_phi->def.index] - 1];
         if (!is_loop_header(src_phi->instr.block) &&
             (src_st->all_observed || src_st->observed))
            continue;

         nir_src_rewrite(&src->src, nir_undef(&b, st->phi->def.num_components,
                                              st->phi->def.bit_size));
         progress = true;
      }
   }

   ralloc_free(mem_ctx);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_unobserved_phis(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader)
      progress |= opt_unobserved_phis_impl(impl);

   return progress;
}

/* Set nir_instr::pass_flags of each phi to a mask of the sources that no path
 * reads, in the order of nir_foreach_phi_src(). Sources that are phis are left
 * to agx_nir_opt_unobserved_phis(), because dropping the last use of a loop
 * header phi here would leave it dead, which the backend does not expect. */
void
agx_nir_mark_unobserved_phi_srcs(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block)
         phi->instr.pass_flags = 0;
   }

   void *mem_ctx = ralloc_context(NULL);
   struct observe_state state;
   const unsigned num_phis = find_observed(impl, &state, mem_ctx);

   for (unsigned i = 0; i < num_phis; ++i) {
      const struct phi_state *st = &state.phis[i];
      if (st->all_observed)
         continue;

      unsigned s = 0;
      nir_foreach_phi_src(src, st->phi) {
         if (s < 8 && !(st->observed & BITFIELD64_BIT(s)) &&
             !nir_def_is_phi(src->src.ssa))
            st->phi->instr.pass_flags |= BITFIELD_BIT(s);
         ++s;
      }
   }

   ralloc_free(mem_ctx);
}
