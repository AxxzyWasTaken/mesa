/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Loads that both arms of a divergent if run, or that one arm and the
 * immediately following post-dominating merge block both run.
 *
 * A subgroup that diverges at an if runs both arms. What the arms have in
 * common then runs twice, and a load also waits twice. The usual source is a
 * switch over shaders that were written alike: every closest-hit shader of a
 * ray tracing pipeline reads the shader record, the indices and the vertices
 * of the triangle before it does anything of its own, and a subgroup whose
 * rays hit four materials reads all of that four times.
 *
 * Similarly, when an if (even with a uniform condition or an empty opposite
 * arm) never stops lanes and has an arm that computes the same load chain as
 * the immediately following merge block, every lane entering the if reaches
 * the merge block unconditionally. Hoisting the common load chain in front of
 * the if is non-speculative and eliminates the duplicate load on the taken
 * arm while keeping one execution on the untaken arm.
 *
 * Move such loads, and the arithmetic on the way to and from them, in front of
 * the if. Only what every lane computes in whichever arm it takes is moved, so
 * nothing is speculated: a load that must not run for a lane still does not.
 * Inner ifs come first, so that a value that all leaves of a tree of ifs
 * compute climbs to its root.
 *
 * Results that move are live from the start of both arms instead of from where
 * they were computed. This is limited to MAX_LIVE_HALVES for each if, and must
 * not need more registers than the shader does anyway, or than it may have
 * before it spills.
 *
 * Expects nir_opt_cse(): of two equal instructions in one arm only the first is
 * matched, and nothing that reads the second.
 *
 * agx_nir_opt_hoist_if_common_alu() handles arithmetic without loads.
 */

#include "compiler/nir/nir.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"

/* Registers that the moved results of one if may take. */
#define MAX_LIVE_HALVES 64

/* What a load costs, in ALU instructions. */
#define LOAD_COST 16

/* How many choices of what to move are tried for one if. */
#define MAX_TRIES 32

/* What is known of a def in the arms of the current if. */
struct value {
   /* The if that the rest is about. */
   uint32_t scan;
   /* 1 + index of the pair it is part of, or 0. */
   uint32_t pair;
   /* Equal for defs that compute the same. */
   uint64_t hash;
};

/* The same computation in both arms. */
struct pair {
   nir_instr *t, *e;
   /* The last pair that reads the result, or UINT32_MAX if others do. */
   uint32_t last;
   unsigned halves;
};

/* The first `count` pairs: halves that they leave live, and need meanwhile. */
struct prefix {
   uint32_t count;
   unsigned live, most;
};

struct hoist_state {
   void *mem_ctx;
   nir_function_impl *impl;
   uint32_t scan;

   /* By def->index. */
   struct value *values;

   /* Halves that are live: by instr->index, and at the end by block->index. */
   unsigned *at, *out;
   /* The most of these. */
   unsigned peak;

   struct hash_table_u64 *by_hash;
   struct util_dynarray then_instrs, else_instrs, pairs, freed, prefixes;
};

static unsigned
def_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);

   /* These become immediates and uniforms. */
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return 0;

   /* Register allocation rounds vectors up. */
   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16));
}

static bool
is_scs_sysval(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_scs_thread_index_agx:
   case nir_intrinsic_load_scs_batch_index_agx:
   case nir_intrinsic_load_scs_ray_index_agx:
      return true;
   default:
      return false;
   }
}

static bool
is_pure_scs_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_scs_agx:
      return true;
   case nir_intrinsic_load_scs_indexed_agx:
   case nir_intrinsic_load_scs_base_agx:
   case nir_intrinsic_load_scs_register_agx:
      return nir_intrinsic_flags(intr) == 0;
   default:
      return false;
   }
}

static bool
is_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   if (is_pure_scs_load(instr))
      return true;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_agx || op == nir_intrinsic_load_constant_agx;
}

static bool
is_movable(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_preamble ||
          is_scs_sysval(instr) || is_pure_scs_load(instr) ||
          (is_load(instr) && nir_intrinsic_can_reorder(intr));
}

static bool
is_readonly_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return true;
   return intr->intrinsic == nir_intrinsic_load_agx &&
          (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) != 0;
}

static bool
is_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
      return true;
   default:
      return false;
   }
}

static bool
may_write_memory(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_barrier(instr))
         return true;
      if (is_pure_scs_load(instr))
         return false;
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
   default:
      return false;
   }
}

/* Lanes may not get past this instruction. */
static bool
may_stop_lanes(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

static bool
cf_list_may_stop_lanes_ex(struct exec_list *list, bool stop_on_barrier)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (may_stop_lanes(instr) || (stop_on_barrier && is_barrier(instr)))
               return true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_stop_lanes_ex(&nif->then_list, stop_on_barrier) ||
             cf_list_may_stop_lanes_ex(&nif->else_list, stop_on_barrier))
            return true;
         break;
      }
      default:
         /* A loop need not end. */
         return true;
      }
   }
   return false;
}

static bool
cf_list_may_write_memory(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (may_write_memory(instr))
               return true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_write_memory(&nif->then_list) ||
             cf_list_may_write_memory(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_may_write_memory(&loop->body) ||
             cf_list_may_write_memory(&loop->continue_list))
            return true;
         break;
      }
      default:
         return true;
      }
   }
   return false;
}

static uint64_t
mix(uint64_t hash, uint64_t x)
{
   hash = (hash ^ x) * 0x9e3779b97f4a7c15ull;
   return hash ^ (hash >> 29);
}

static bool
hash_src(const struct hoist_state *s, nir_block *pre, nir_def *def,
         uint64_t *hash)
{
   if (nir_block_dominates(nir_def_block(def), pre)) {
      *hash = mix(*hash, def->index);
      return true;
   }

   const struct value *value = &s->values[def->index];
   *hash = mix(*hash, value->hash);
   return value->scan == s->scan;
}

/* False if something that cannot move in front of the if is an input. */
static bool
hash_instr(const struct hoist_state *s, nir_block *pre, nir_instr *instr,
           uint64_t *out)
{
   const nir_def *def = nir_instr_def(instr);
   uint64_t hash = mix(instr->type, def->num_components);
   hash = mix(hash, def->bit_size);

   switch (instr->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      for (unsigned c = 0; c < def->num_components; ++c)
         hash = mix(hash, nir_const_value_as_uint(lc->value[c], def->bit_size));
      break;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      hash = mix(hash, alu->op);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         const unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
         for (unsigned c = 0; c < comps; ++c)
            hash = mix(hash, alu->src[i].swizzle[c]);
         if (!hash_src(s, pre, alu->src[i].src.ssa, &hash))
            return false;
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      hash = mix(hash, intr->intrinsic);
      for (unsigned i = 0; i < info->num_index_slots; ++i)
         hash = mix(hash, (uint32_t)intr->const_index[i]);
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         if (!hash_src(s, pre, intr->src[i].ssa, &hash))
            return false;
      }
      break;
   }
   default:
      UNREACHABLE("not movable");
   }

   *out = hash;
   return true;
}

/* Collect the movable instructions that every lane in the arm runs. */
static void
gather_arm_ex(struct hoist_state *s, nir_block *pre, struct exec_list *list,
              struct util_dynarray *instrs, bool stop_on_barrier,
              bool disallow_writable_loads)
{
   util_dynarray_clear(instrs);
   bool seen_write = disallow_writable_loads;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_stop_lanes_ex(&nif->then_list, stop_on_barrier) ||
             cf_list_may_stop_lanes_ex(&nif->else_list, stop_on_barrier))
            return;
         if (cf_list_may_write_memory(&nif->then_list) ||
             cf_list_may_write_memory(&nif->else_list))
            seen_write = true;
         continue;
      }
      if (node->type != nir_cf_node_block)
         return;

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (may_stop_lanes(instr) || (stop_on_barrier && is_barrier(instr)))
            return;

         if (may_write_memory(instr))
            seen_write = true;

         if (!is_movable(instr))
            continue;
         if (disallow_writable_loads && is_load(instr) &&
             !is_readonly_load(instr))
            continue;
         if (seen_write && is_pure_scs_load(instr))
            continue;

         uint64_t hash;
         if (!hash_instr(s, pre, instr, &hash))
            continue;

         s->values[nir_instr_def(instr)->index] =
            (struct value){.scan = s->scan, .hash = hash};
         util_dynarray_append(instrs, instr);
      }
   }
}

static void
gather_arm(struct hoist_state *s, nir_block *pre, struct exec_list *list,
           struct util_dynarray *instrs)
{
   gather_arm_ex(s, pre, list, instrs, false, false);
}

/* Collect movable instructions in the post-dominating merge block up to the
 * first lane-stopping instruction or barrier, blocking non-read-only loads if
 * any write occurred in either arm or earlier in the merge block. */
static void
gather_merge(struct hoist_state *s, nir_block *pre, nir_block *merge,
             struct util_dynarray *instrs, bool arms_write_mem)
{
   util_dynarray_clear(instrs);
   bool seen_write = arms_write_mem;

   nir_foreach_instr(instr, merge) {
      if (may_stop_lanes(instr) || is_barrier(instr))
         return;

      if (may_write_memory(instr))
         seen_write = true;

      if (!is_movable(instr))
         continue;
      if (seen_write && is_load(instr) && !is_readonly_load(instr))
         continue;

      uint64_t hash;
      if (!hash_instr(s, pre, instr, &hash))
         continue;

      s->values[nir_instr_def(instr)->index] =
         (struct value){.scan = s->scan, .hash = hash};
      util_dynarray_append(instrs, instr);
   }
}

static bool
same_src(const struct hoist_state *s, nir_block *pre, nir_def *t, nir_def *e)
{
   if (t == e)
      return nir_block_dominates(nir_def_block(t), pre);

   const struct value *vt = &s->values[t->index], *ve = &s->values[e->index];
   return vt->scan == s->scan && ve->scan == s->scan && vt->pair &&
          vt->pair == ve->pair;
}

/* Whether two instructions compute the same. The inputs that are in the arms
 * must already be known to. */
static bool
same_instr(const struct hoist_state *s, nir_block *pre, nir_instr *t,
           nir_instr *e)
{
   const nir_def *dt = nir_instr_def(t), *de = nir_instr_def(e);
   if (t->type != e->type || dt->num_components != de->num_components ||
       dt->bit_size != de->bit_size)
      return false;

   switch (t->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lt = nir_instr_as_load_const(t);
      const nir_load_const_instr *le = nir_instr_as_load_const(e);
      for (unsigned c = 0; c < dt->num_components; ++c) {
         if (nir_const_value_as_uint(lt->value[c], dt->bit_size) !=
             nir_const_value_as_uint(le->value[c], dt->bit_size))
            return false;
      }
      return true;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *at = nir_instr_as_alu(t), *ae = nir_instr_as_alu(e);
      if (at->op != ae->op || at->fp_math_ctrl != ae->fp_math_ctrl ||
          at->no_signed_wrap != ae->no_signed_wrap ||
          at->no_unsigned_wrap != ae->no_unsigned_wrap)
         return false;
      for (unsigned i = 0; i < nir_op_infos[at->op].num_inputs; ++i) {
         const unsigned comps = nir_ssa_alu_instr_src_components(at, i);
         for (unsigned c = 0; c < comps; ++c) {
            if (at->src[i].swizzle[c] != ae->src[i].swizzle[c])
               return false;
         }
         if (!same_src(s, pre, at->src[i].src.ssa, ae->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *it = nir_instr_as_intrinsic(t);
      const nir_intrinsic_instr *ie = nir_instr_as_intrinsic(e);
      if (it->intrinsic != ie->intrinsic ||
          it->num_components != ie->num_components)
         return false;
      const nir_intrinsic_info *info = &nir_intrinsic_infos[it->intrinsic];
      for (unsigned i = 0; i < info->num_index_slots; ++i) {
         if (it->const_index[i] != ie->const_index[i])
            return false;
      }
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         if (!same_src(s, pre, it->src[i].ssa, ie->src[i].ssa))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

/* Find the pairs, in the order of the then arm. A pair comes after the pairs
 * that it reads, so any number of the first ones can move without the rest. */
static void
find_pairs(struct hoist_state *s, nir_block *pre)
{
   const uint32_t count =
      util_dynarray_num_elements(&s->then_instrs, nir_instr *);
   nir_instr **then_instrs = util_dynarray_begin(&s->then_instrs);

   _mesa_hash_table_u64_clear(s->by_hash);
   for (uint32_t i = count; i-- > 0;) {
      const uint64_t hash =
         s->values[nir_instr_def(then_instrs[i])->index].hash;
      _mesa_hash_table_u64_insert(s->by_hash, hash, (void *)(uintptr_t)(i + 1));
   }

   /* Number the pairs by the then arm first. */
   util_dynarray_clear(&s->pairs);
   if (!util_dynarray_resize(&s->pairs, struct pair, count))
      return;
   struct pair *pairs = util_dynarray_begin(&s->pairs);
   memset(pairs, 0, count * sizeof(*pairs));

   util_dynarray_foreach(&s->else_instrs, nir_instr *, it) {
      struct value *ve = &s->values[nir_instr_def(*it)->index];
      const uint32_t i =
         (uintptr_t)_mesa_hash_table_u64_search(s->by_hash, ve->hash);
      if (!i || pairs[i - 1].e || !same_instr(s, pre, then_instrs[i - 1], *it))
         continue;

      pairs[i - 1] = (struct pair){.t = then_instrs[i - 1], .e = *it};
      ve->pair = i;
      s->values[nir_instr_def(then_instrs[i - 1])->index].pair = i;
   }

   uint32_t n = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (!pairs[i].e)
         continue;
      pairs[n++] = pairs[i];
      s->values[nir_instr_def(pairs[i].t)->index].pair = n;
      s->values[nir_instr_def(pairs[i].e)->index].pair = n;
   }
   s->pairs.size = n * sizeof(*pairs);
}

static uint32_t
last_pair_to_read(const struct hoist_state *s, nir_def *def, uint32_t last)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return UINT32_MAX;

      const nir_def *user = nir_instr_def(nir_src_use_instr(use));
      const struct value *value = user ? &s->values[user->index] : NULL;
      if (!value || value->scan != s->scan || !value->pair)
         return UINT32_MAX;
      last = MAX2(last, value->pair - 1);
   }
   return last;
}

/* Find the prefixes of the pairs that are worth moving. */
static void
find_prefixes(struct hoist_state *s)
{
   util_dynarray_clear(&s->prefixes);

   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   const uint32_t count = util_dynarray_num_elements(&s->pairs, struct pair);
   util_dynarray_clear(&s->freed);
   unsigned *freed = util_dynarray_resize(&s->freed, unsigned, count);
   if (!freed)
      return;
   memset(freed, 0, count * sizeof(*freed));

   unsigned live = 0, most = 0, cost = 0;
   bool loads = false;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last > i) {
         live += pairs[i].halves;
         if (pairs[i].last != UINT32_MAX)
            freed[pairs[i].last] += pairs[i].halves;
      }
      most = MAX2(most, live);
      live -= freed[i];

      if (is_load(pairs[i].t)) {
         loads = true;
         cost += LOAD_COST;
      } else if (pairs[i].t->type == nir_instr_type_alu) {
         cost++;
      }

      if (loads && live <= MAX_LIVE_HALVES && cost >= live) {
         const struct prefix prefix = {i + 1, live, most};
         util_dynarray_append(&s->prefixes, prefix);
      }
   }
}

static nir_block *
first_block(struct exec_list *list)
{
   return nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));
}

static nir_block *
last_block(struct exec_list *list)
{
   return nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node));
}

static unsigned
block_peak(const struct hoist_state *s, nir_block *b)
{
   unsigned peak = s->out[b->index];
   nir_foreach_instr(instr, b)
      peak = MAX2(peak, s->at[instr->index]);
   return peak;
}

static unsigned
arm_peak(const struct hoist_state *s, struct exec_list *list)
{
   const nir_block *end = nir_block_cf_tree_next(last_block(list));
   unsigned peak = 0;
   for (nir_block *b = first_block(list); b != end;
        b = nir_block_cf_tree_next(b)) {
      peak = MAX2(peak, block_peak(s, b));
   }
   return peak;
}

/* Let the results of the first `count` pairs be live from the start of the arm
 * instead of from where they are computed. Return if the arm then still needs
 * no more than `limit` halves, or with `commit`, note that this is so. */
static bool
check_arm(struct hoist_state *s, struct exec_list *list, uint32_t count,
          unsigned limit, bool commit)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   unsigned more = 0;
   for (uint32_t i = 0; i < count; ++i) {
      /* Not live if only moved instructions read it. */
      if (pairs[i].last >= count)
         more += pairs[i].halves;
   }

   const nir_block *end = nir_block_cf_tree_next(last_block(list));
   for (nir_block *b = first_block(list); more && b != end;
        b = nir_block_cf_tree_next(b)) {
      nir_foreach_instr(instr, b) {
         const nir_def *def = nir_instr_def(instr);
         const struct value *value = def ? &s->values[def->index] : NULL;
         if (value && value->scan == s->scan && value->pair &&
             value->pair <= count) {
            /* It moves. From here on, its result was live before. */
            const struct pair *pair = &pairs[value->pair - 1];
            if (pair->last >= count)
               more -= pair->halves;
            continue;
         }

         if (commit)
            s->at[instr->index] += more;
         else if (more && s->at[instr->index] + more > limit)
            return false;
      }

      if (commit)
         s->out[b->index] += more;
      else if (more && s->out[b->index] + more > limit)
         return false;
   }
   return true;
}

static bool
try_hoist(struct hoist_state *s, nir_if *nif)
{
   /* If all lanes take the same arm, only that one runs. */
   if (!nir_src_is_divergent(&nif->condition))
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   if (nir_block_is_unreachable(pre))
      return false;

   s->scan++;
   gather_arm(s, pre, &nif->then_list, &s->then_instrs);
   gather_arm(s, pre, &nif->else_list, &s->else_instrs);
   if (!s->then_instrs.size || !s->else_instrs.size)
      return false;

   find_pairs(s, pre);
   bool any_load = false;
   util_dynarray_foreach(&s->pairs, struct pair, pair) {
      const uint32_t i = pair - (struct pair *)util_dynarray_begin(&s->pairs);
      nir_def *t = nir_instr_def(pair->t), *e = nir_instr_def(pair->e);
      pair->halves = def_halves(t);
      pair->last = last_pair_to_read(s, e, last_pair_to_read(s, t, i));
      any_load |= is_load(pair->t);
   }
   if (!any_load)
      return false;

   /* The shader has as many threads as its peak allows, so the rest of it can
    * use as many registers for free: up to where ray tracing shaders spill, and
    * at least as many as the hardware has for all of its threads. */
   const unsigned shared_limit =
      MAX2(MIN2(s->peak, AGX_AGX3B_RT_REGISTER_BUDGET),
           agx_occupancy_for_register_count(0).max_registers);
   const unsigned then_limit = MAX2(arm_peak(s, &nif->then_list), shared_limit);
   const unsigned else_limit = MAX2(arm_peak(s, &nif->else_list), shared_limit);
   const unsigned pre_limit = MAX2(then_limit, else_limit);

   find_prefixes(s);
   uint32_t count = 0;
   unsigned live = 0, most = 0, tries = 0;
   util_dynarray_foreach_reverse(&s->prefixes, struct prefix, prefix) {
      if (s->out[pre->index] + prefix->most > pre_limit)
         continue;
      if (check_arm(s, &nif->then_list, prefix->count, then_limit, false) &&
          check_arm(s, &nif->else_list, prefix->count, else_limit, false)) {
         count = prefix->count;
         live = prefix->live;
         most = prefix->most;
         break;
      }
      if (++tries == MAX_TRIES)
         break;
   }
   if (!count)
      return false;

   check_arm(s, &nif->then_list, count, then_limit, true);
   check_arm(s, &nif->else_list, count, else_limit, true);

   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   for (uint32_t i = 0; i < count; ++i) {
      s->at[pairs[i].t->index] = s->out[pre->index] + most;
      nir_instr_remove(pairs[i].t);
      nir_instr_insert_after_block(pre, pairs[i].t);
      nir_def_rewrite_uses(nir_instr_def(pairs[i].e),
                           nir_instr_def(pairs[i].t));
      nir_instr_remove(pairs[i].e);
   }
   s->out[pre->index] += live;
   return true;
}

struct postdom_use_info {
   int uses;
   bool live_out;
   bool active;
};

struct postdom_src_ctx {
   const struct hoist_state *s;
   const struct pair *pairs;
   struct postdom_use_info *info;
   const bool *needed_in_merge;
   uint32_t count;
   bool is_merge;
   int *delta;
};

static bool
postdom_consume_src(nir_src *src, void *data)
{
   struct postdom_src_ctx *ctx = data;
   const struct value *value = &ctx->s->values[src->ssa->index];
   if (value->scan != ctx->s->scan || !value->pair || value->pair > ctx->count)
      return true;

   const uint32_t p = value->pair - 1;
   nir_def *expected =
      nir_instr_def(ctx->is_merge ? ctx->pairs[p].e : ctx->pairs[p].t);
   if (src->ssa != expected)
      return true;

   if (ctx->info[p].active && ctx->info[p].uses > 0) {
      ctx->info[p].uses--;
      if (ctx->info[p].uses == 0 && !ctx->info[p].live_out) {
         if (ctx->is_merge) {
            if (ctx->pairs[p].last < ctx->count)
               *ctx->delta += (int)ctx->pairs[p].halves;
         } else {
            if (ctx->pairs[p].last < ctx->count || ctx->needed_in_merge[p])
               *ctx->delta += (int)ctx->pairs[p].halves;
         }
         ctx->info[p].active = false;
      }
   }
   return true;
}

/* Account for hoisting `count` pairs from `(arm_list, merge)` into `pre`.
 * Unlike `(then, else)` hoisting, results used in `merge` stay live past their
 * last use in `arm_list`, while hoisted intermediates are freed while they
 * were live in `arm_list`. */
static bool
check_arm_postdom(struct hoist_state *s, struct exec_list *arm_list,
                  uint32_t count, const bool *needed_in_merge, unsigned limit,
                  bool commit)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   struct postdom_use_info *info =
      rzalloc_array(s->mem_ctx, struct postdom_use_info, count);
   if (!info)
      return false;

   const bool single_block = first_block(arm_list) == last_block(arm_list);
   int delta = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last >= count)
         delta += (int)pairs[i].halves;

      nir_def *t = nir_instr_def(pairs[i].t);
      nir_block *t_blk = pairs[i].t->block;
      nir_foreach_use_including_if(use, t) {
         if (nir_src_is_if(use)) {
            info[i].live_out = true;
         } else if (nir_src_use_instr(use)->block == t_blk) {
            info[i].uses++;
         } else {
            info[i].live_out = true;
         }
      }
   }

   bool ok = true;
   const nir_block *end = nir_block_cf_tree_next(last_block(arm_list));
   for (nir_block *b = first_block(arm_list); b != end;
        b = nir_block_cf_tree_next(b)) {
      struct postdom_src_ctx src_ctx = {
         .s = s,
         .pairs = pairs,
         .info = info,
         .needed_in_merge = needed_in_merge,
         .count = count,
         .is_merge = false,
         .delta = &delta,
      };

      nir_foreach_instr(instr, b) {
         const nir_def *def = nir_instr_def(instr);
         const struct value *value = def ? &s->values[def->index] : NULL;
         if (value && value->scan == s->scan && value->pair &&
             value->pair <= count && pairs[value->pair - 1].t == instr) {
            const uint32_t p = value->pair - 1;
            nir_foreach_src(instr, postdom_consume_src, &src_ctx);

            if (pairs[p].last >= count) {
               if (!info[p].live_out) {
                  if (info[p].uses > 0 || !needed_in_merge[p]) {
                     delta -= (int)pairs[p].halves;
                     info[p].active = info[p].uses > 0;
                  }
               } else if (single_block) {
                  /* Already live out of the arm's single block (e.g. a merge
                   * phi), so from here on it adds zero extra pressure. */
                  delta -= (int)pairs[p].halves;
               }
            } else if (!info[p].live_out && info[p].uses > 0) {
               delta -= (int)pairs[p].halves;
               info[p].active = true;
            }
            continue;
         }

         const unsigned next_at =
            (unsigned)MAX2(0, (int)s->at[instr->index] + delta);
         if (commit) {
            s->at[instr->index] = next_at;
            s->peak = MAX2(s->peak, next_at);
         } else if (next_at > limit) {
            ok = false;
            goto done;
         }

         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, postdom_consume_src, &src_ctx);
      }

      const unsigned next_out =
         (unsigned)MAX2(0, (int)s->out[b->index] + delta);
      if (commit) {
         s->out[b->index] = next_out;
         s->peak = MAX2(s->peak, next_out);
      } else if (next_out > limit) {
         ok = false;
         goto done;
      }
   }

done:
   ralloc_free(info);
   return ok;
}

static bool
check_other_arm_postdom(struct hoist_state *s, struct exec_list *other_list,
                        unsigned extra_halves, unsigned limit, bool commit)
{
   if (!extra_halves)
      return true;

   const nir_block *end = nir_block_cf_tree_next(last_block(other_list));
   for (nir_block *b = first_block(other_list); b != end;
        b = nir_block_cf_tree_next(b)) {
      nir_foreach_instr(instr, b) {
         const unsigned next_at = s->at[instr->index] + extra_halves;
         if (commit) {
            s->at[instr->index] = next_at;
            s->peak = MAX2(s->peak, next_at);
         } else if (next_at > limit) {
            return false;
         }
      }

      const unsigned next_out = s->out[b->index] + extra_halves;
      if (commit) {
         s->out[b->index] = next_out;
         s->peak = MAX2(s->peak, next_out);
      } else if (next_out > limit) {
         return false;
      }
   }
   return true;
}

static bool
check_merge_postdom(struct hoist_state *s, nir_block *merge, uint32_t count,
                    const bool *needed_in_merge, unsigned limit, bool commit)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   struct postdom_use_info *info =
      rzalloc_array(s->mem_ctx, struct postdom_use_info, count);
   if (!info)
      return false;

   int delta = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last >= count && needed_in_merge[i])
         delta += (int)pairs[i].halves;

      if (pairs[i].last < count) {
         nir_def *e = nir_instr_def(pairs[i].e);
         nir_foreach_use_including_if(use, e) {
            if (nir_src_is_if(use) || nir_src_use_instr(use)->block != merge)
               info[i].live_out = true;
            else
               info[i].uses++;
         }
      }
   }

   struct postdom_src_ctx src_ctx = {
      .s = s,
      .pairs = pairs,
      .info = info,
      .needed_in_merge = needed_in_merge,
      .count = count,
      .is_merge = true,
      .delta = &delta,
   };

   bool ok = true;
   nir_foreach_instr(instr, merge) {
      const nir_def *def = nir_instr_def(instr);
      const struct value *value = def ? &s->values[def->index] : NULL;
      if (value && value->scan == s->scan && value->pair &&
          value->pair <= count && pairs[value->pair - 1].e == instr) {
         const uint32_t p = value->pair - 1;
         nir_foreach_src(instr, postdom_consume_src, &src_ctx);

         if (pairs[p].last >= count && needed_in_merge[p]) {
            delta -= (int)pairs[p].halves;
         } else if (pairs[p].last < count && !info[p].live_out &&
                    info[p].uses > 0) {
            delta -= (int)pairs[p].halves;
            info[p].active = true;
         }
         continue;
      }

      const unsigned next_at =
         (unsigned)MAX2(0, (int)s->at[instr->index] + delta);
      if (commit) {
         s->at[instr->index] = next_at;
         s->peak = MAX2(s->peak, next_at);
      } else if (next_at > limit) {
         ok = false;
         goto done;
      }
   }

done:
   ralloc_free(info);
   return ok;
}

static bool
try_hoist_postdom_arm(struct hoist_state *s, nir_block *pre,
                      struct exec_list *arm_list, struct exec_list *other_list,
                      nir_block *merge, bool arms_write_mem)
{
   s->scan++;
   gather_arm_ex(s, pre, arm_list, &s->then_instrs, true, arms_write_mem);
   if (!s->then_instrs.size)
      return false;

   gather_merge(s, pre, merge, &s->else_instrs, arms_write_mem);
   if (!s->else_instrs.size)
      return false;

   find_pairs(s, pre);
   bool any_load = false;
   util_dynarray_foreach(&s->pairs, struct pair, pair) {
      const uint32_t i = pair - (struct pair *)util_dynarray_begin(&s->pairs);
      nir_def *t = nir_instr_def(pair->t), *e = nir_instr_def(pair->e);
      pair->halves = def_halves(t);
      pair->last = last_pair_to_read(s, e, last_pair_to_read(s, t, i));
      any_load |= is_load(pair->t);
   }
   if (!any_load)
      return false;

   /* Match try_hoist(): keep full-occupancy shaders in their tier, and cap
    * shared headroom at AGX_AGX3B_RT_REGISTER_BUDGET so medium-GPR shaders do
    * not drop occupancy tiers and spilling shaders do not hoist loads across
    * hot loops under a higher peak elsewhere in the shader. */
   const unsigned postdom_shared =
      MAX2(MIN2(s->peak, AGX_AGX3B_RT_REGISTER_BUDGET),
           agx_occupancy_for_register_count(0).max_registers);
   const unsigned arm_limit = MAX2(arm_peak(s, arm_list), postdom_shared);
   const unsigned other_limit = MAX2(arm_peak(s, other_list), postdom_shared);
   const unsigned merge_limit = MAX2(block_peak(s, merge), postdom_shared);
   const unsigned pre_limit = MAX2(MAX2(arm_limit, other_limit), merge_limit);

   find_prefixes(s);
   if (!s->prefixes.size)
      return false;

   const uint32_t total_pairs =
      util_dynarray_num_elements(&s->pairs, struct pair);
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   uint32_t *merge_last = rzalloc_array(s->mem_ctx, uint32_t, total_pairs);
   bool *needed_in_merge = rzalloc_array(s->mem_ctx, bool, total_pairs);
   if (!merge_last || !needed_in_merge) {
      ralloc_free(merge_last);
      ralloc_free(needed_in_merge);
      return false;
   }
   for (uint32_t i = 0; i < total_pairs; ++i)
      merge_last[i] = last_pair_to_read(s, nir_instr_def(pairs[i].e), i);

   uint32_t count = 0;
   unsigned live = 0, most = 0, extra_other = 0, tries = 0;
   util_dynarray_foreach_reverse(&s->prefixes, struct prefix, prefix) {
      if (s->out[pre->index] + prefix->most > pre_limit)
         continue;

      unsigned merge_extra = 0;
      for (uint32_t i = 0; i < prefix->count; ++i) {
         const bool need =
            pairs[i].last >= prefix->count && merge_last[i] >= prefix->count;
         needed_in_merge[i] = need;
         if (need)
            merge_extra += pairs[i].halves;
      }

      if (check_arm_postdom(s, arm_list, prefix->count, needed_in_merge,
                            arm_limit, false) &&
          check_other_arm_postdom(s, other_list, merge_extra, other_limit,
                                  false) &&
          check_merge_postdom(s, merge, prefix->count, needed_in_merge,
                              merge_limit, false)) {
         count = prefix->count;
         live = prefix->live;
         most = prefix->most;
         extra_other = merge_extra;
         break;
      }
      if (++tries == MAX_TRIES)
         break;
   }

   if (!count) {
      ralloc_free(merge_last);
      ralloc_free(needed_in_merge);
      return false;
   }

   check_arm_postdom(s, arm_list, count, needed_in_merge, arm_limit, true);
   check_other_arm_postdom(s, other_list, extra_other, other_limit, true);
   check_merge_postdom(s, merge, count, needed_in_merge, merge_limit, true);

   for (uint32_t i = 0; i < count; ++i) {
      const unsigned hoisted_at = s->out[pre->index] + most;
      s->at[pairs[i].t->index] = hoisted_at;
      s->peak = MAX2(s->peak, hoisted_at);
      nir_instr_remove(pairs[i].t);
      nir_instr_insert_after_block(pre, pairs[i].t);
      nir_def_rewrite_uses(nir_instr_def(pairs[i].e),
                           nir_instr_def(pairs[i].t));
      nir_instr_remove(pairs[i].e);
   }
   s->out[pre->index] += live;
   s->peak = MAX2(s->peak, s->out[pre->index]);

   ralloc_free(merge_last);
   ralloc_free(needed_in_merge);
   return true;
}

static bool
try_hoist_postdom(struct hoist_state *s, nir_if *nif)
{
   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *merge = nir_cf_node_as_block(next);
   if (nir_block_is_unreachable(pre) || nir_block_is_unreachable(merge))
      return false;

   /* Every active lane entering `nif` must reach `merge` without stopping or
    * crossing a barrier so hoisting `(arm, merge) -> pre` is non-speculative. */
   if (cf_list_may_stop_lanes_ex(&nif->then_list, true) ||
       cf_list_may_stop_lanes_ex(&nif->else_list, true))
      return false;

   const bool arms_write_mem = cf_list_may_write_memory(&nif->then_list) ||
                               cf_list_may_write_memory(&nif->else_list);

   bool progress = false;
   progress |= try_hoist_postdom_arm(s, pre, &nif->then_list, &nif->else_list,
                                     merge, arms_write_mem);
   progress |= try_hoist_postdom_arm(s, pre, &nif->else_list, &nif->then_list,
                                     merge, arms_write_mem);
   return progress;
}

static bool
hoist_in_cf_list(struct hoist_state *s, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_in_cf_list(s, &nif->then_list);
         progress |= hoist_in_cf_list(s, &nif->else_list);
         progress |= try_hoist(s, nif);
         progress |= try_hoist_postdom(s, nif);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_in_cf_list(s, &loop->body);
         progress |= hoist_in_cf_list(s, &loop->continue_list);
      }
   }
   return progress;
}

struct live_walk {
   BITSET_WORD *live;
   unsigned halves;
};

static bool
walk_src(nir_src *src, void *data)
{
   struct live_walk *walk = data;
   if (!BITSET_TEST(walk->live, src->ssa->index)) {
      BITSET_SET(walk->live, src->ssa->index);
      walk->halves += def_halves(src->ssa);
   }
   return true;
}

static void
estimate_pressure(struct hoist_state *s)
{
   nir_def **defs = rzalloc_array(s->mem_ctx, nir_def *, s->impl->ssa_alloc);
   nir_foreach_block(block, s->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   const unsigned words = BITSET_WORDS(s->impl->ssa_alloc);
   struct live_walk walk = {
      .live = ralloc_array(s->mem_ctx, BITSET_WORD, words),
   };
   nir_foreach_block(block, s->impl) {
      memset(walk.live, 0, words * sizeof(BITSET_WORD));
      walk.halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (defs[i]) {
            BITSET_SET(walk.live, i);
            walk.halves += def_halves(defs[i]);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         walk_src(&nif->condition, &walk);
      s->out[block->index] = walk.halves;
      s->peak = MAX2(s->peak, walk.halves);

      nir_foreach_instr_reverse(instr, block) {
         /* The blocks before this one hold the inputs of the phis. */
         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, walk_src, &walk);
         s->at[instr->index] = walk.halves;
         s->peak = MAX2(s->peak, walk.halves);

         nir_def *def = nir_instr_def(instr);
         if (def && BITSET_TEST(walk.live, def->index)) {
            BITSET_CLEAR(walk.live, def->index);
            walk.halves -= def_halves(def);
         }
      }
   }
}

static bool
block_has_load(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (is_load(instr))
         return true;
   }
   return false;
}

/* Whether some divergent if has a load in both arms, or some if has a load in
 * an arm and in its immediately following post-dominating merge block. */
static bool
has_candidate(struct exec_list *list, bool *has_load)
{
   bool load = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            load |= is_load(instr);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_load = false, else_load = false;
         if (has_candidate(&nif->then_list, &then_load) ||
             has_candidate(&nif->else_list, &else_load) ||
             (then_load && else_load && nir_src_is_divergent(&nif->condition)))
            return true;
         if (then_load || else_load) {
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block &&
                block_has_load(nir_cf_node_as_block(next)))
               return true;
         }
         load |= then_load || else_load;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (has_candidate(&loop->body, &load) ||
             has_candidate(&loop->continue_list, &load))
            return true;
         break;
      }
      default:
         break;
      }
   }
   *has_load |= load;
   return false;
}

static bool
hoist_impl(nir_function_impl *impl)
{
   if (impl->function->shader->options)
      nir_metadata_require(impl, nir_metadata_divergence);
   else
      nir_divergence_analysis_impl(impl, 0);

   bool load = false;
   if (!has_candidate(&impl->body, &load))
      return false;

   nir_metadata_require(impl,
                        nir_metadata_control_flow | nir_metadata_live_defs);

   void *mem_ctx = ralloc_context(NULL);
   struct hoist_state s = {
      .mem_ctx = mem_ctx,
      .impl = impl,
      .values = rzalloc_array(mem_ctx, struct value, impl->ssa_alloc),
      .at = rzalloc_array(mem_ctx, unsigned, nir_index_instrs(impl)),
      .out = rzalloc_array(mem_ctx, unsigned, impl->num_blocks),
      .by_hash = _mesa_hash_table_u64_create(mem_ctx),
   };
   util_dynarray_init(&s.then_instrs, mem_ctx);
   util_dynarray_init(&s.else_instrs, mem_ctx);
   util_dynarray_init(&s.pairs, mem_ctx);
   util_dynarray_init(&s.freed, mem_ctx);
   util_dynarray_init(&s.prefixes, mem_ctx);

   estimate_pressure(&s);
   const bool progress = hoist_in_cf_list(&s, &impl->body);

   ralloc_free(mem_ctx);
   return progress;
}

bool
agx_nir_opt_hoist_if_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      const bool hoisted = !impl->function->is_preamble && hoist_impl(impl);
      progress |= nir_progress(hoisted, impl, nir_metadata_control_flow);
   }

   return progress;
}
