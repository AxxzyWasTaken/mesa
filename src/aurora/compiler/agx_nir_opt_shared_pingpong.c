/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "agx_nir_workgroup_eval.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/* Invocations that pass data around the workgroup several times in a row tend
 * to reuse the same bit of shared memory for it:
 *
 *    store A; barrier; load A;
 *    barrier;
 *    store A; barrier; load A;
 *    barrier;
 *    store A; barrier; load A;
 *    barrier;
 *
 * Call the first line an exchange. Every other barrier is there only to keep
 * the stores of an exchange from overtaking the loads of the last one. With a
 * second buffer to alternate with, there is nothing to overtake:
 *
 *    store A; barrier; load A;
 *    store B; barrier; load B;
 *    store A; barrier; load A;
 *    barrier;
 *
 * The first and the last line both access A, but the barrier in the middle one
 * is between them.
 *
 * Exchanges of the same data in a row merge into one.
 *
 * Not every invocation has to store. Often it is one of each subgroup:
 *
 *    if (gl_SubgroupInvocationID == 0)
 *       store A;
 *    barrier; load A;
 *    barrier;
 *
 * All this looks at one list of control flow at a time: the shader, a branch
 * of an if, or the body of a loop. An invocation cannot skip a workgroup
 * barrier that the others execute, so the whole workgroup runs from one barrier
 * of a list to the next, if there is no way out of the list in between. The ifs
 * in the list are fine if all they do to shared memory is store. Any other if,
 * and any loop, ends the row of exchanges.
 *
 * The barrier after the last exchange in a row always stays, so what follows
 * it, which may be the same list again in a loop, does not have to be looked
 * at. The second buffer is not used before the first barrier in the row for the
 * same reason. That way, all of them can share it.
 *
 * No load may look for the data of an exchange where it no longer is, so call
 * an exchange self-contained if its loads read nothing but what its own stores
 * write, in the invocations that do store. Only such an exchange moves, and all
 * the loads from the place it leaves have to be in self-contained exchanges,
 * too. Stores do not matter: nothing in the old place depends on the exchange
 * any more.
 */

/* An exchange of more than this is not worth the memory. */
#define MAX_BUFFER_BYTES 128

/* Moving an access keeps this alignment. */
#define BUFFER_ALIGN 16

/* Largest threadgroup memory of the hardware */
#define MAX_SHARED_BYTES 32768

struct range {
   uint32_t start, end;
};

struct exchange {
   /* The exchange ahead of this one, if there is nothing but its closing
    * barriers and code without shared accesses in between
    */
   struct exchange *prev;

   /* What the list of control flow it is in belongs to. The barriers and loads
    * are in blocks of that list, and the stores may be in an if of it.
    */
   nir_cf_node *parent;

   /* All nir_intrinsic_instr *. The stores come first, then the middle
    * barriers, the loads, and the closing barriers.
    */
   struct util_dynarray stores, middle, loads, closing;

   /* Whether something other than the exchanges has side effects between the
    * middle barrier of prev and the one of this, and between the middle and the
    * closing barrier of this.
    */
   bool effects_before, effects_after;

   /* Bytes it accesses, if known, and whether its loads only read what its
    * stores write
    */
   bool known, self_contained;
   struct range range;
};

struct state {
   nir_shader *shader;
   void *mem_ctx;

   /* struct exchange *, in program order */
   struct util_dynarray exchanges;

   /* struct range, of the loads that are not in self-contained exchanges */
   struct util_dynarray other_loads;

   /* Bytes of shared memory stored by the exchange being looked at */
   BITSET_WORD *written;
};

#define foreach_intr(arr, it) \
   util_dynarray_foreach(arr, nir_intrinsic_instr *, it)

static unsigned
count(const struct util_dynarray *arr)
{
   return util_dynarray_num_elements(arr, nir_intrinsic_instr *);
}

static void
remove_all(struct util_dynarray *arr)
{
   foreach_intr(arr, intr)
      nir_instr_remove(&(*intr)->instr);
   util_dynarray_clear(arr);
}

static struct exchange *
add_exchange(struct state *state, nir_cf_node *parent, struct exchange *prev)
{
   struct exchange *e = rzalloc(state->mem_ctx, struct exchange);
   e->prev = prev;
   e->parent = parent;
   util_dynarray_init(&e->stores, e);
   util_dynarray_init(&e->middle, e);
   util_dynarray_init(&e->loads, e);
   util_dynarray_init(&e->closing, e);
   util_dynarray_append(&state->exchanges, e);
   return e;
}

static bool
has_side_effects(const nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
      return true;

   return !(nir_intrinsic_infos[intr->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE);
}

static bool
is_exchange_store(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_shared &&
          !(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
}

/* Where in a row of exchanges the walk over a list of control flow is */
struct walk {
   struct state *state;
   nir_cf_node *parent;

   enum {
      PHASE_NONE,
      PHASE_STORES,
      PHASE_MIDDLE,
      PHASE_LOADS,
      PHASE_CLOSING,
   } phase;

   /* The last exchange, unless the phase is PHASE_NONE */
   struct exchange *e;

   /* Whether there were side effects since the last middle barrier */
   bool effects;
};

static void
add_store(struct walk *w, nir_intrinsic_instr *intr)
{
   if (w->phase != PHASE_STORES) {
      w->e = add_exchange(w->state, w->parent,
                          w->phase == PHASE_CLOSING ? w->e : NULL);
   }
   w->phase = PHASE_STORES;
   util_dynarray_append(&w->e->stores, intr);
}

static void
add_side_effect(struct walk *w)
{
   w->effects = true;
   if (w->phase == PHASE_MIDDLE || w->phase == PHASE_LOADS)
      w->e->effects_after = true;
}

static void
walk_block(struct walk *w, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const bool side_effects = has_side_effects(intr);

      if (is_exchange_store(intr)) {
         add_store(w, intr);
      } else if (intr->intrinsic == nir_intrinsic_load_shared &&
                 !side_effects &&
                 (w->phase == PHASE_MIDDLE || w->phase == PHASE_LOADS)) {
         w->phase = PHASE_LOADS;
         util_dynarray_append(&w->e->loads, intr);
      } else if (agx_is_shared_workgroup_barrier(intr)) {
         if (w->phase == PHASE_STORES) {
            w->phase = PHASE_MIDDLE;
            w->e->effects_before = w->effects;
            w->effects = false;
         } else if (w->phase == PHASE_LOADS) {
            w->phase = PHASE_CLOSING;
         }

         if (w->phase == PHASE_MIDDLE)
            util_dynarray_append(&w->e->middle, intr);
         else if (w->phase == PHASE_CLOSING)
            util_dynarray_append(&w->e->closing, intr);
      } else if (agx_is_shared_access(intr) ||
                 intr->intrinsic == nir_intrinsic_barrier) {
         w->phase = PHASE_NONE;
      } else if (side_effects) {
         add_side_effect(w);
      }
   }
}

/* Whether exchanges may go on across an if. It must not leave the list, which
 * would skip the barriers that stay. Take any jump for that, which refuses ifs
 * with loops too. The only shared accesses may be stores right in the branches,
 * where the condition says which invocations execute them.
 */
static bool
may_walk_if(nir_if *nif)
{
   nir_foreach_block_in_cf_node(block, &nif->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_exchange_store(intr)) {
            if (block->cf_node.parent != &nif->cf_node)
               return false;
         } else if (agx_is_shared_access(intr) ||
                    intr->intrinsic == nir_intrinsic_barrier) {
            return false;
         }
      }
   }
   return true;
}

static void
walk_if(struct walk *w, nir_if *nif)
{
   /* The stores may begin the next exchange. Count the side effects for the
    * last one too, wherever they are.
    */
   for (unsigned stores = 0; stores < 2; ++stores) {
      nir_foreach_block_in_cf_node(block, &nif->cf_node) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_exchange_store(intr)) {
               if (stores)
                  add_store(w, intr);
            } else if (!stores && has_side_effects(intr)) {
               add_side_effect(w);
            }
         }
      }
   }
}

static void
find_exchanges(struct state *state, nir_cf_node *parent, struct exec_list *list)
{
   struct walk w = {.state = state, .parent = parent, .phase = PHASE_NONE};

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         walk_block(&w, nir_cf_node_as_block(node));
         break;

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (may_walk_if(nif)) {
            walk_if(&w, nif);
         } else {
            w.phase = PHASE_NONE;
            find_exchanges(state, node, &nif->then_list);
            find_exchanges(state, node, &nif->else_list);
         }
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         w.phase = PHASE_NONE;
         find_exchanges(state, node, &loop->body);
         find_exchanges(state, node, &loop->continue_list);
         break;
      }

      default:
         UNREACHABLE("not in a list");
      }
   }
}

/* Barriers that order other memory too stay. */
static bool
order_only_shared(const struct util_dynarray *barriers)
{
   foreach_intr(barriers, intr) {
      if (nir_intrinsic_memory_modes(*intr) != nir_var_mem_shared)
         return false;
   }
   return true;
}

static bool
is_same_access(const nir_intrinsic_instr *a, const nir_intrinsic_instr *b)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[a->intrinsic];

   if (a->intrinsic != b->intrinsic || a->num_components != b->num_components ||
       (info->has_dest && a->def.bit_size != b->def.bit_size))
      return false;

   for (unsigned i = 0; i < info->num_srcs; ++i) {
      if (!nir_srcs_equal(a->src[i], b->src[i]))
         return false;
   }

   return !memcmp(a->const_index, b->const_index,
                  info->num_indices * sizeof(a->const_index[0]));
}

static nir_intrinsic_instr *
find_same_access(const struct util_dynarray *arr,
                 const nir_intrinsic_instr *needle)
{
   foreach_intr(arr, intr) {
      if (is_same_access(*intr, needle))
         return *intr;
   }
   return NULL;
}

/* Whether two stores of exchanges in the same list store the same data */
static bool
is_same_store(const struct exchange *e, nir_intrinsic_instr *a,
              nir_intrinsic_instr *b)
{
   nir_block *block_a = a->instr.block, *block_b = b->instr.block;
   nir_cf_node *parent_a = block_a->cf_node.parent;
   nir_cf_node *parent_b = block_b->cf_node.parent;

   if (!is_same_access(a, b))
      return false;
   if (parent_a == e->parent || parent_b == e->parent)
      return parent_a == parent_b;

   /* The same invocations have to do it. */
   return nir_srcs_equal(nir_cf_node_as_if(parent_a)->condition,
                         nir_cf_node_as_if(parent_b)->condition) &&
          agx_block_is_then(block_a) == agx_block_is_then(block_b);
}

/* Take the results of the last exchange if it exchanged the same. */
static bool
merge_into_prev(struct exchange *e)
{
   struct exchange *prev = e->prev;

   if (e->effects_before || e->effects_after ||
       count(&e->stores) != count(&prev->stores) ||
       !order_only_shared(&e->middle) || !order_only_shared(&prev->closing))
      return false;

   for (unsigned i = 0; i < count(&e->stores); ++i) {
      if (!is_same_store(
             e, *util_dynarray_element(&e->stores, nir_intrinsic_instr *, i),
             *util_dynarray_element(&prev->stores, nir_intrinsic_instr *, i)))
         return false;
   }

   foreach_intr(&e->loads, load) {
      if (!find_same_access(&prev->loads, *load))
         return false;
   }

   foreach_intr(&e->loads, load) {
      nir_def_rewrite_uses(&(*load)->def,
                           &find_same_access(&prev->loads, *load)->def);
   }

   remove_all(&e->stores);
   remove_all(&e->middle);
   remove_all(&e->loads);

   /* One set of closing barriers does. Keep the second if there is one, as it
    * may order other memory too.
    */
   if (count(&e->closing)) {
      remove_all(&prev->closing);
      SWAP(prev->closing, e->closing);
   }
   return true;
}

static bool
merge_duplicates(struct state *state)
{
   bool progress = false;

   util_dynarray_foreach(&state->exchanges, struct exchange *, it) {
      struct exchange *e = *it;

      /* The one ahead may be gone by now. */
      while (e->prev && !count(&e->prev->loads))
         e->prev = e->prev->prev;

      if (e->prev && count(&e->loads))
         progress |= merge_into_prev(e);
   }

   return progress;
}

static void
analyze_exchange(struct state *state, struct agx_workgroup_eval *eval,
                 struct exchange *e)
{
   struct util_dynarray *accesses[] = {&e->stores, &e->loads};

   e->range = (struct range){.start = UINT32_MAX, .end = 0};
   for (unsigned i = 0; i < ARRAY_SIZE(accesses); ++i) {
      foreach_intr(accesses[i], intr) {
         struct range r;
         if (!agx_workgroup_eval_shared_range(eval, *intr, &r.start, &r.end))
            return;

         e->range.start = MIN2(e->range.start, r.start);
         e->range.end = MAX2(e->range.end, r.end);
      }
   }

   e->known = true;

   const uint32_t shared_size = state->shader->info.shared_size;
   if (e->range.end > shared_size)
      return;

   memset(state->written, 0, BITSET_BYTES(shared_size));
   for (unsigned i = 0; i < ARRAY_SIZE(accesses); ++i) {
      const bool is_store = accesses[i] == &e->stores;

      foreach_intr(accesses[i], it) {
         nir_intrinsic_instr *intr = *it;
         const uint32_t *offsets = agx_workgroup_eval_scalar(
            eval, nir_get_scalar(nir_get_io_offset_src(intr)->ssa, 0));
         if (!offsets)
            return;

         /* Do not count on a store that may not happen. */
         nir_block *block = intr->instr.block;
         struct agx_wg_guard guard = {0};
         if (block->cf_node.parent != e->parent &&
             !agx_workgroup_eval_guard(eval, block, &guard))
            continue;

         /* Smaller ones have no known range. */
         const unsigned comp_bytes = agx_shared_access_bit_size(intr) / 8;
         assert(comp_bytes);

         const unsigned mask = is_store ? nir_intrinsic_write_mask(intr) : ~0u;
         const unsigned bytes = agx_shared_access_bytes(intr);

         for (unsigned inv = 0; inv < agx_workgroup_eval_invocations(eval);
              ++inv) {
            if (!agx_wg_guard_passes(&guard, inv))
               continue;

            const unsigned first = offsets[inv] + nir_intrinsic_base(intr);

            for (unsigned byte = 0; byte < bytes; ++byte) {
               if (!(mask & BITFIELD_BIT(byte / comp_bytes)))
                  continue;
               if (is_store)
                  BITSET_SET(state->written, first + byte);
               else if (!BITSET_TEST(state->written, first + byte))
                  return;
            }
         }
      }
   }

   e->self_contained = true;
}

static void
find_other_loads(struct state *state, struct agx_workgroup_eval *eval)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(state->shader);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         instr->pass_flags = 0;
   }

   util_dynarray_foreach(&state->exchanges, struct exchange *, e) {
      if ((*e)->self_contained) {
         foreach_intr(&(*e)->loads, intr)
            (*intr)->instr.pass_flags = 1;
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic || instr->pass_flags)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!agx_is_shared_access(intr) ||
             intr->intrinsic == nir_intrinsic_store_shared)
            continue;

         struct range r;
         if (!agx_workgroup_eval_shared_range(eval, intr, &r.start, &r.end))
            r = (struct range){.start = 0, .end = UINT32_MAX};
         util_dynarray_append(&state->other_loads, r);
      }
   }
}

static bool
overlaps(struct range a, struct range b)
{
   return a.start < b.end && b.start < a.end;
}

static bool
may_move(const struct state *state, const struct exchange *e)
{
   if (!e->self_contained)
      return false;

   util_dynarray_foreach(&state->other_loads, struct range, other) {
      if (overlaps(e->range, *other))
         return false;
   }
   return true;
}

/* With more threadgroup memory each, fewer threadgroups may fit. Grow it if the
 * allocation stays the same, which is at least 256 bytes and comes in steps of
 * 64 or more, or up to the 32 bytes per invocation that
 * agx_nir_opt_workgroup_tex_tile allows itself, too.
 */
static bool
may_grow(const nir_shader *shader, uint32_t new_size)
{
   const uint32_t old_size = shader->info.shared_size;
   if (new_size > MAX_SHARED_BYTES)
      return false;

   return MAX2(ALIGN_POT(new_size, 64), 256u) ==
             MAX2(ALIGN_POT(old_size, 64), 256u) ||
          new_size <= nir_static_workgroup_size(shader) * 32;
}

static void
move_accesses(struct util_dynarray *accesses, uint32_t delta)
{
   foreach_intr(accesses, it) {
      nir_intrinsic_instr *intr = *it;
      nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
      nir_src *offset = nir_get_io_offset_src(intr);
      nir_src_rewrite(offset, nir_iadd_imm(&b, offset->ssa, delta));

      if (nir_intrinsic_align_mul(intr) > BUFFER_ALIGN) {
         nir_intrinsic_set_align(
            intr, BUFFER_ALIGN,
            nir_intrinsic_align_offset(intr) % BUFFER_ALIGN);
      }
   }
}

static bool
alternate_buffers(struct state *state)
{
   nir_shader *shader = state->shader;
   const uint32_t buffer = ALIGN_POT(shader->info.shared_size, BUFFER_ALIGN);
   uint32_t new_size = shader->info.shared_size;
   bool progress = false;

   util_dynarray_foreach(&state->exchanges, struct exchange *, it) {
      struct exchange *e = *it, *prev = e->prev;

      if (!prev || !e->known || !prev->known || e->effects_before ||
          !order_only_shared(&prev->closing))
         continue;

      /* prev->range is where prev is now. */
      if (overlaps(e->range, prev->range)) {
         const uint32_t old_buffer =
            ROUND_DOWN_TO(e->range.start, BUFFER_ALIGN);
         const uint32_t bytes = e->range.end - old_buffer;

         if (!may_move(state, e) || bytes > MAX_BUFFER_BYTES ||
             !may_grow(shader, buffer + bytes))
            continue;

         const uint32_t delta = buffer - old_buffer;
         const struct range moved = {
            .start = e->range.start + delta,
            .end = e->range.end + delta,
         };
         if (overlaps(moved, prev->range))
            continue;

         move_accesses(&e->stores, delta);
         move_accesses(&e->loads, delta);
         e->range = moved;
         new_size = MAX2(new_size, moved.end);
      }

      remove_all(&prev->closing);
      progress = true;
   }

   shader->info.shared_size = new_size;
   return progress;
}

bool
agx_nir_opt_shared_pingpong(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE || !shader->info.shared_size)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct state state = {.shader = shader, .mem_ctx = ralloc_context(NULL)};
   util_dynarray_init(&state.exchanges, state.mem_ctx);
   util_dynarray_init(&state.other_loads, state.mem_ctx);
   bool progress = false, consecutive = false;

   find_exchanges(&state, &impl->cf_node, &impl->body);

   /* Without loads there is nothing to close. */
   util_dynarray_foreach(&state.exchanges, struct exchange *, e)
      consecutive |= (*e)->prev && count(&(*e)->loads);

   struct agx_workgroup_eval *eval =
      consecutive ? agx_workgroup_eval_create(shader) : NULL;
   if (eval) {
      state.written = ralloc_array(state.mem_ctx, BITSET_WORD,
                                   BITSET_WORDS(shader->info.shared_size));
      progress |= merge_duplicates(&state);

      util_dynarray_foreach(&state.exchanges, struct exchange *, e) {
         if (count(&(*e)->loads))
            analyze_exchange(&state, eval, *e);
      }

      find_other_loads(&state, eval);
      progress |= alternate_buffers(&state);
      agx_workgroup_eval_destroy(eval);
   }

   ralloc_free(state.mem_ctx);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
