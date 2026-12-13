/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Hoist a value above a conditional when the conditional computes it too.
 *
 *    if (c) {
 *       a = load(base, i);      // or any pure expression
 *       ...
 *    }
 *    b = load(base, i);         // same expression, always runs
 *
 * CSE cannot merge the two, because neither dominates the other. The second
 * one runs whenever the block before the conditional runs, so computing it
 * before the conditional costs nothing, and then it dominates the first, which
 * becomes a copy. Shaders that call one function (a light-table lookup, a
 * probe evaluation) both inside a branch and after it repeat the address
 * arithmetic, the bounds guards and the loads of every call this way.
 *
 * Only values that read the same wherever they execute are moved: ALU
 * instructions and loads that may be reordered and speculated. The move is
 * upwards within the same control-flow list, so nothing new executes on any
 * path, except after a jump out of the conditional, where the moved value is
 * unused.
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_instr_set.h"
#include "util/set.h"
#include "util/u_dynarray.h"

static bool
is_candidate(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_ubo:
         return nir_instr_can_speculate(instr);
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
never(const nir_instr *a, const nir_instr *b)
{
   return false;
}

struct src_state {
   nir_block *before, *following;
   bool available;
};

/* A source has to dominate the block before the conditional, where its user
 * moves. One defined after the conditional would follow its user, and so would
 * one defined inside it: when a branch ends in a jump, the other branch
 * dominates the code after the conditional, which may then use its values. */
static bool
src_is_available(nir_src *src, void *data)
{
   struct src_state *state = data;
   nir_instr *def = nir_def_instr(src->ssa);

   /* Constants after the conditional move along with their user. */
   if (def->block == state->following && def->type == nir_instr_type_load_const)
      return true;

   if (!nir_block_dominates(def->block, state->before))
      state->available = false;
   return state->available;
}

struct const_state {
   nir_block *before, *following;
};

static bool
hoist_src_const(nir_src *src, void *data)
{
   struct const_state *state = data;
   nir_instr *def = nir_def_instr(src->ssa);

   /* A constant defined earlier already dominates the new position. */
   if (def->type == nir_instr_type_load_const && def->block == state->following)
      nir_instr_move(nir_after_block(state->before), def);
   return true;
}

struct collect_state {
   nir_block *before, *following;
   struct set *consts;
};

/* Only a constant that can stand in for one inside the conditional: it sits
 * after the conditional, from where share_constants() moves it in front, or
 * it dominates the conditional already. A constant inside the conditional
 * (which the code after it may use, when the other branch ends in a jump)
 * reaches neither the other branch nor the block in front. */
static bool
collect_src_const(nir_src *src, void *data)
{
   struct collect_state *state = data;
   nir_instr *def = nir_def_instr(src->ssa);

   if (def->type == nir_instr_type_load_const &&
       (def->block == state->following ||
        nir_block_dominates(def->block, state->before)))
      nir_instr_set_add_or_rewrite(state->consts, def, NULL, NULL, never);
   return true;
}

/* The two copies of an expression name their constants separately, since
 * neither copy dominates the other. Give the copy inside the conditional the
 * constants of the one after it, so equal expressions compare equal. The
 * shared constants are recorded for split_constants() to undo. */
static void
share_constants(nir_block *before, nir_if *nif, nir_block *following,
                struct util_dynarray *shared, void *mem_ctx)
{
   struct set consts;
   nir_instr_set_init(&consts, mem_ctx);
   struct collect_state state = {before, following, &consts};
   nir_foreach_instr(instr, following) {
      if (is_candidate(instr))
         nir_foreach_src(instr, collect_src_const, &state);
   }

   if (consts.entries) {
      nir_foreach_block_in_cf_node(block, &nif->cf_node) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;

            struct set_entry *entry = _mesa_set_search(&consts, instr);
            if (!entry)
               continue;

            nir_instr *keep = (nir_instr *)entry->key;
            if (keep->block == following)
               nir_instr_move(nir_after_block(before), keep);
            nir_def_replace(nir_instr_def(instr), nir_instr_def(keep));
            util_dynarray_append(shared, keep);
         }
      }
   }
   nir_instr_set_fini(&consts);
}

/* Give every remaining user inside the conditional its own constant again, so
 * a constant never stays live across the conditional because of this pass. */
static void
split_constants(nir_shader *shader, nir_if *nif, struct util_dynarray *shared)
{
   const unsigned first = nir_if_first_then_block(nif)->index;
   const unsigned last = nir_if_last_else_block(nif)->index;

   util_dynarray_foreach(shared, nir_instr *, it) {
      nir_load_const_instr *lc = nir_instr_as_load_const(*it);

      nir_foreach_use_safe(src, &lc->def) {
         nir_instr *user = nir_src_use_instr(src);
         if (user->type == nir_instr_type_phi || user->block->index < first ||
             user->block->index > last)
            continue;

         nir_load_const_instr *copy = nir_load_const_instr_create(
            shader, lc->def.num_components, lc->def.bit_size);
         memcpy(copy->value, lc->value,
                sizeof(nir_const_value) * lc->def.num_components);
         nir_instr_insert_before(user, &copy->instr);
         nir_src_rewrite(src, &copy->def);
      }
   }
}

static bool
hoist_after_if(nir_shader *shader, nir_block *before, nir_if *nif,
               void *mem_ctx, unsigned *moved)
{
   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;
   nir_block *following = nir_cf_node_as_block(next);

   /* Every block dominates an unreachable one, so the dominance tests below
    * say nothing there. Also skip conditionals after a terminating jump so
    * constant sharing and hoisting never insert past a terminator. */
   if (!nir_block_is_reachable(before) || nir_block_ends_in_jump(before))
      return false;

   bool progress = false;
   bool round;
   unsigned rounds = 0;
   const unsigned max_rounds = 32;
   struct util_dynarray shared;
   util_dynarray_init(&shared, mem_ctx);
   share_constants(before, nif, following, &shared, mem_ctx);

   do {
      round = false;
      struct set inside;
      nir_instr_set_init(&inside, mem_ctx);
      nir_foreach_block_in_cf_node(block, &nif->cf_node) {
         nir_foreach_instr(instr, block) {
            if (is_candidate(instr))
               nir_instr_set_add_or_rewrite(&inside, instr, NULL, NULL, never);
         }
      }

      if (inside.entries) {
         /* Collect first: moving instructions while walking the block would
          * derail the walk. */
         struct util_dynarray found;
         util_dynarray_init(&found, mem_ctx);
         nir_foreach_instr(instr, following) {
            if (!is_candidate(instr))
               continue;

            struct src_state state = {before, following, true};
            nir_foreach_src(instr, src_is_available, &state);
            if (state.available && _mesa_set_search(&inside, instr))
               util_dynarray_append(&found, instr);
         }

         util_dynarray_foreach(&found, nir_instr *, it) {
            nir_instr *instr = *it;
            struct set_entry *entry = _mesa_set_search(&inside, instr);
            if (!entry)
               continue;

            nir_instr *copy = (nir_instr *)entry->key;
            struct const_state consts = {before, following};
            nir_foreach_src(instr, hoist_src_const, &consts);
            nir_instr_move(nir_after_block(before), instr);

            /* The moved instruction now dominates the conditional. */
            nir_def *def = nir_instr_def(instr);
            nir_def *copy_def = nir_instr_def(copy);
            if (instr->type == nir_instr_type_alu) {
               /* As CSE does: the survivor keeps both sets of FP constraints. */
               nir_instr_as_alu(instr)->fp_math_ctrl |=
                  nir_instr_as_alu(copy)->fp_math_ctrl;
            }
            _mesa_set_remove(&inside, entry);
            nir_def_replace(copy_def, def);
            round = true;
            (*moved)++;
         }
         util_dynarray_fini(&found);
      }
      nir_instr_set_fini(&inside);
      progress |= round;
   } while (round && ++rounds < max_rounds);

   /* Sharing and splitting rewrites constants even when nothing moved. */
   progress |= util_dynarray_num_elements(&shared, nir_instr *) > 0;
   split_constants(shader, nif, &shared);
   util_dynarray_fini(&shared);
   return progress;
}

/* *moved counts the instructions hoisted. The return value also covers the
 * constants the pass rearranges while looking, so a caller that wants the
 * shader untouched unless something moves tries the pass on a clone first. */
bool
agx_nir_opt_hoist_repeated(nir_shader *shader, unsigned *moved)
{
   bool progress = false;
   void *mem_ctx = ralloc_context(NULL);

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;

      /* Instructions move between blocks; the blocks stay as they are, so
       * both stay valid while the pass runs. */
      nir_metadata_require(impl,
                           nir_metadata_block_index | nir_metadata_dominance);
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif)
            impl_progress |=
               hoist_after_if(shader, block, nif, mem_ctx, moved);
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   ralloc_free(mem_ctx);
   return progress;
}

/* Each move consumes an instruction from the block following an if. Check
 * this upper bound before paying for a clone or computing dominance. */
static bool
has_hoist_candidates(nir_shader *shader, unsigned required)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (!nif)
            continue;

         nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
         if (!next || next->type != nir_cf_node_block)
            continue;

         nir_foreach_instr(instr, nir_cf_node_as_block(next)) {
            if (is_candidate(instr) && --required == 0)
               return true;
         }
      }
   }
   return false;
}

nir_shader *
agx_nir_try_hoist_repeated(nir_shader *shader)
{
   /* A pair of moves can expose a much longer chain to CSE. Avoid
    * paying for a second backend for an isolated instruction. */
   const unsigned min_hoists = 2;
   if (!has_hoist_candidates(shader, min_hoists))
      return NULL;

   /* Even a failed trial can rearrange constants. Leave the original
    * intact and use the successful probe itself for code generation. */
   unsigned moved = 0;
   nir_shader *trial = nir_shader_clone(NULL, shader);
   agx_nir_opt_hoist_repeated(trial, &moved);
   if (moved < min_hoists) {
      ralloc_free(trial);
      return NULL;
   }

   return trial;
}

/* Estimate the register cost of values carried across control flow. Late
 * scheduling and rematerialization can still change it, so use this only
 * to avoid an optional trial. Constants and preamble reads can be sourced
 * directly and do not count toward the general register budget. */
unsigned
agx_nir_hoist_live_halves(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_live_defs);
   uint8_t *sizes = rzalloc_array(NULL, uint8_t, impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const)
            continue;
         if (instr->type == nir_instr_type_intrinsic) {
            /* Pixel and centroid coordinates are implicit in load_vary. */
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_preamble ||
                op == nir_intrinsic_load_barycentric_pixel ||
                op == nir_intrinsic_load_barycentric_centroid)
               continue;
         }

         nir_def *def = nir_instr_def(instr);
         if (def)
            sizes[def->index] = def->num_components * MAX2(def->bit_size / 16, 1);
      }
   }

   unsigned peak = 0;
   nir_foreach_block(block, impl) {
      unsigned live = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
         live += sizes[i];
      }
      peak = MAX2(peak, live);
   }

   ralloc_free(sizes);
   return peak;
}
