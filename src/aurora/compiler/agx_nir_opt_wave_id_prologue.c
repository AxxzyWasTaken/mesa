/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "agx_nir_workgroup_eval.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/* Shaders written for waves wider than the subgroup need to know which
 * subgroups make up a wide wave. APIs do not promise that subgroup_id and
 * local_invocation_index agree, so portable code has the subgroups number
 * themselves, with a shared counter:
 *
 *    shared uint counter;
 *
 *    if (gl_LocalInvocationIndex == 0)
 *       counter = 0;
 *    barrier();
 *    uint base;
 *    if (subgroupElect())
 *       base = atomicAdd(counter, gl_SubgroupSize);
 *    base = subgroupBroadcastFirst(base);
 *
 * Each subgroup may just as well get the base it would get if the atomics ran
 * in order of subgroup_id:
 *
 *    uint base = gl_SubgroupID * gl_SubgroupSize;
 *
 * That is one of the orders they may run in, unless the shader can tell
 * otherwise. Everything ahead of the barrier happens before all of the atomics.
 * But a subgroup that looks at other memory between the barrier and its atomic
 * may find what another one stored after its own, and then it has to get the
 * higher base of the two. So nothing in between may see what other subgroups
 * do. Then no atomic has to wait for another one, and all of them may run right
 * behind the barrier, in any order.
 *
 * This is worth more than the atomic. Everything the shader derives from the
 * wide lane index has known bounds, and its bits above the subgroup size are
 * uniform, without a broadcast hiding either. The counter goes away too, and
 * the barrier with it if the counter was all it ordered.
 *
 * Nothing else may touch the counter. The other accesses to shared memory are
 * often addressed with the wide lane index itself, so bound them with the new
 * value in place. That is no circular argument: up to the first access that
 * hits the counter all the bases are right, and with those no access does.
 */

struct wave_id {
   struct agx_workgroup_eval *eval;

   /* Address of the counter */
   uint32_t counter;

   /* The barrier is the first one after the init. */
   nir_intrinsic_instr *init, *barrier, *atomic;

   /* Merges the result of an atomic in an if, or NULL */
   nir_phi_instr *phi;

   /* nir_intrinsic_instr *, the broadcasts of the result */
   struct util_dynarray reads;
};

#define COUNTER_BYTES 4

/* Find out which invocations execute a block, at most one if deep. */
static bool
get_execution(struct agx_workgroup_eval *eval, nir_block *block,
              struct agx_wg_guard *guard)
{
   *guard = (struct agx_wg_guard){0};
   if (agx_block_is_top_level(block))
      return true;

   nir_cf_node *parent = block->cf_node.parent;
   return parent->type == nir_cf_node_if &&
          parent->parent->type == nir_cf_node_function &&
          agx_workgroup_eval_guard(eval, block, guard);
}

/* Every use of the result has to take it from the lane that did the atomic. */
static bool
match_reads(struct wave_id *w, nir_def *result, const uint8_t *elected)
{
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);

   nir_foreach_use_including_if(src, result) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_phi) {
         /* Only the merge of the if around the atomic */
         nir_block *block = w->atomic->instr.block;
         if (w->phi || result != &w->atomic->def ||
             agx_block_is_top_level(block))
            return false;

         nir_cf_node *nif = block->cf_node.parent;
         if (use->block != nir_cf_node_as_block(nir_cf_node_next(nif)))
            return false;

         w->phi = nir_instr_as_phi(use);
         if (!match_reads(w, &w->phi->def, elected))
            return false;
         continue;
      }

      if (use->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *read = nir_instr_as_intrinsic(use);
      if (src != &read->src[0])
         return false;

      const uint32_t *lanes = NULL;
      if (read->intrinsic == nir_intrinsic_read_invocation) {
         lanes = agx_workgroup_eval_scalar(
            w->eval, nir_get_scalar(read->src[1].ssa, 0));
         if (!lanes)
            return false;
      } else if (read->intrinsic != nir_intrinsic_read_first_invocation ||
                 !agx_block_is_top_level(use->block)) {
         return false;
      }

      for (unsigned i = 0; i < invocations; ++i) {
         if (elected[i / AGX_WG_LANES] != (lanes ? lanes[i] : 0))
            return false;
      }

      util_dynarray_append(&w->reads, read);
   }

   return true;
}

static bool
is_counter_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_shared_atomic &&
          nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd &&
          intr->def.bit_size == 32 && nir_src_is_const(intr->src[0]) &&
          !(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
}

/* Look for one lane of each subgroup adding the subgroup size. */
static bool
match_atomic(struct wave_id *w, const nir_shader *shader,
             nir_intrinsic_instr *intr)
{
   uint32_t end;
   if (nir_def_is_unused(&intr->def) ||
       !agx_workgroup_eval_shared_range(w->eval, intr, &w->counter, &end) ||
       w->counter % COUNTER_BYTES || end > shader->info.shared_size)
      return false;

   struct agx_wg_guard guard;
   if (!get_execution(w->eval, intr->instr.block, &guard))
      return false;

   const uint32_t *data = agx_workgroup_eval_scalar(
      w->eval, nir_get_scalar(intr->src[1].ssa, 0));
   if (!data)
      return false;

   /* The lane that does it, for each subgroup */
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);
   uint8_t *elected =
      ralloc_array(w->eval, uint8_t, invocations / AGX_WG_LANES);

   for (unsigned first = 0; first < invocations; first += AGX_WG_LANES) {
      unsigned adders = 0;
      for (unsigned lane = 0; lane < AGX_WG_LANES; ++lane) {
         if (!agx_wg_guard_passes(&guard, first + lane) || !data[first + lane])
            continue;
         if (data[first + lane] != AGX_WG_LANES)
            return false;

         elected[first / AGX_WG_LANES] = lane;
         adders++;
      }

      if (adders != 1)
         return false;
   }

   w->atomic = intr;
   return match_reads(w, &intr->def, elected);
}

/* Whether other subgroups cannot observe an intrinsic, nor it them. The only
 * memory it may access is of the kinds that are always read-only.
 */
static bool
is_subgroup_local(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
      return true;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_constant_agx:
      return nir_intrinsic_can_reorder(intr);
   default:
      return !nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_can_reorder(intr) ||
              nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP));
   }
}

/* Whether an instruction may put what other subgroups do ahead of what follows
 * it
 */
static bool
may_order_subgroups(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return false;

   case nir_instr_type_intrinsic:
      return !is_subgroup_local(nir_instr_as_intrinsic(instr));

   default:
      return true;
   }
}

static bool
is_in_loop(const nir_block *block)
{
   const nir_cf_node *node = block->cf_node.parent;
   while (node->type == nir_cf_node_if)
      node = node->parent;
   return node->type == nir_cf_node_loop;
}

/* Look for loops and for instructions that may order subgroups in the else
 * branch, if the atomic is in the block of the then branch. Other lanes run the
 * else branch, and nothing puts what they do ahead of the atomic. But do not
 * depend on that, and treat both branches the same: the then branch is walked
 * ahead of an atomic in the else branch.
 */
static bool
else_may_order_subgroups(nir_block *block)
{
   if (agx_block_is_top_level(block) || !agx_block_is_then(block))
      return false;

   nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
   foreach_list_typed(nir_cf_node, node, node, &nif->else_list) {
      nir_foreach_block_in_cf_node(other, node) {
         if (is_in_loop(other))
            return true;

         nir_foreach_instr(instr, other) {
            if (may_order_subgroups(instr))
               return true;
         }
      }
   }
   return false;
}

/* Look for the counter being zeroed ahead of the atomic, with a barrier
 * between them, and nothing behind the last barrier that puts the atomics in an
 * order.
 */
static bool
match_init(struct wave_id *w, nir_function_impl *impl)
{
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);

   /* There is a barrier, and since the last one the subgroups are on their own.
    */
   bool unordered = false;

   nir_foreach_block(block, impl) {
      unordered &= !is_in_loop(block);

      nir_foreach_instr(instr, block) {
         if (instr == &w->atomic->instr)
            return unordered && !else_may_order_subgroups(block);

         nir_intrinsic_instr *intr = instr->type == nir_instr_type_intrinsic
                                        ? nir_instr_as_intrinsic(instr)
                                        : NULL;
         if (w->init) {
            if (intr && agx_block_is_top_level(block) &&
                agx_is_shared_workgroup_barrier(intr)) {
               if (!w->barrier)
                  w->barrier = intr;
               unordered = true;
            } else if (may_order_subgroups(instr)) {
               unordered = false;
            }
            continue;
         }

         if (!intr || intr->intrinsic != nir_intrinsic_store_shared ||
             !nir_src_is_const(intr->src[1]) ||
             nir_src_as_uint(intr->src[1]) + nir_intrinsic_base(intr) !=
                w->counter ||
             agx_shared_access_bytes(intr) != COUNTER_BYTES)
            continue;

         if (nir_src_num_components(intr->src[0]) != 1 ||
             !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) ||
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
            return false;

         /* At least one invocation has to get there. */
         struct agx_wg_guard guard;
         bool executed = false;
         if (!get_execution(w->eval, block, &guard))
            return false;
         for (unsigned i = 0; i < invocations; ++i)
            executed |= agx_wg_guard_passes(&guard, i);
         if (!executed)
            return false;

         w->init = intr;
      }
   }

   return false;
}

/* The barrier is not needed any more if there is nothing left ahead of it that
 * other invocations could observe, or that could observe them.
 */
static bool
barrier_only_orders_init(const struct wave_id *w, nir_function_impl *impl)
{
   if (nir_intrinsic_memory_modes(w->barrier) != nir_var_mem_shared)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr == &w->barrier->instr)
            return true;
         if (instr == &w->init->instr)
            continue;
         if (instr->type == nir_instr_type_tex)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier &&
             !is_subgroup_local(intr))
            return false;
      }
   }

   UNREACHABLE("the barrier is in the shader");
}

/* Check that nothing else hits the counter, and find the end of the shared
 * memory that is still used.
 */
static bool
counter_is_private(const struct wave_id *w, nir_shader *shader,
                   uint32_t *used_size)
{
   struct agx_workgroup_eval *eval = agx_workgroup_eval_create(shader);
   bool is_private = true;
   *used_size = 0;

   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!agx_is_shared_access(intr) || intr == w->init ||
             intr == w->atomic)
            continue;

         uint32_t start, end;
         is_private =
            agx_workgroup_eval_shared_range(eval, intr, &start, &end) &&
            (end <= w->counter || start >= w->counter + COUNTER_BYTES);
         if (!is_private)
            goto out;

         *used_size = MAX2(*used_size, end);
      }
   }

out:
   agx_workgroup_eval_destroy(eval);
   return is_private;
}

static bool
opt_wave_id(const struct wave_id *w, nir_shader *shader,
            nir_function_impl *impl)
{
   const unsigned num_reads =
      util_dynarray_num_elements(&w->reads, nir_intrinsic_instr *);
   nir_intrinsic_instr **reads = util_dynarray_begin(&w->reads);
   nir_def **bases = ralloc_array(w->eval, nir_def *, num_reads);

   /* Use the new base, and take that back if it does not work out. Each read
    * gets a shift of its own to tell their uses apart.
    */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *id = nir_load_subgroup_id(&b);
   nir_def *shift = nir_imm_int(&b, util_logbase2(AGX_WG_LANES));
   for (unsigned i = 0; i < num_reads; ++i) {
      b.cursor = nir_before_instr(&reads[i]->instr);
      bases[i] = nir_ishl(&b, id, shift);
      nir_def_rewrite_uses(&reads[i]->def, bases[i]);
   }

   uint32_t used_size;
   if (!counter_is_private(w, shader, &used_size)) {
      for (unsigned i = 0; i < num_reads; ++i) {
         nir_def_rewrite_uses(bases[i], &reads[i]->def);
         nir_instr_remove(nir_def_instr(bases[i]));
      }
      nir_instr_remove(nir_def_instr(shift));
      nir_instr_remove(nir_def_instr(id));
      return false;
   }

   for (unsigned i = 0; i < num_reads; ++i)
      nir_instr_remove(&reads[i]->instr);
   if (w->phi)
      nir_instr_remove(&w->phi->instr);
   if (barrier_only_orders_init(w, impl))
      nir_instr_remove(&w->barrier->instr);
   nir_instr_remove(&w->atomic->instr);
   nir_instr_remove(&w->init->instr);

   shader->info.shared_size =
      MIN2(shader->info.shared_size, ALIGN_POT(used_size, 16));
   BITSET_SET(shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID);
   return true;
}

bool
agx_nir_opt_wave_id_prologue(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.shared_size < COUNTER_BYTES)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct wave_id w = {0};
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_counter_atomic(intr))
            continue;

         /* Few shaders get here, so do the rest of the setup only now. */
         if (!w.eval) {
            w.eval = agx_workgroup_eval_create(shader);
            if (!w.eval)
               return false;
            util_dynarray_init(&w.reads, w.eval);
         }

         w.init = w.barrier = NULL;
         w.phi = NULL;
         util_dynarray_clear(&w.reads);

         if (match_atomic(&w, shader, intr) && match_init(&w, impl) &&
             opt_wave_id(&w, shader, impl)) {
            /* One is all it takes to tell wide waves apart. */
            progress = true;
            goto out;
         }
      }
   }

out:
   agx_workgroup_eval_destroy(w.eval);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
