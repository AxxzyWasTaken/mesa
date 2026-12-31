/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/*
 * Texture streaming feedback picks one of the textures a pixel samples at
 * random and reports it with the size of its footprint. Written for every
 * optional layer of a material, it becomes a chain through the shader:
 *
 *    if (material.has_layer) {
 *       seed = next(seed);
 *       take = read_first_invocation(random(seed) < 1.0 / ++count);
 *       footprint = take ? min(|ddx(uv)|, |ddy(uv)|) : footprint;
 *       id = random(seed) < 1.0 / count ? layer_id : id;
 *       ...
 *    }
 *    ...
 *    report(read_first_invocation(id), footprint);
 *
 * Each layer pays for a ballot, a search for the first lane, a broadcast and
 * four derivatives, although only one layer is reported. The two passes here
 * use that the layers are enabled for the whole draw, so that all lanes run
 * them together.
 *
 * agx_nir_opt_first_lane_webs() reads the inputs of the chain from the first
 * lane, instead of each result: read_first(f(x)) = f(read_first(x)) for
 * anything that a lane computes on its own. Here a single read of the first
 * seed is left.
 *
 * agx_nir_opt_sink_derivative_webs() selects the coordinate instead of its
 * derivatives, and takes the derivatives of the selected one.
 */

struct lanes {
   /* By block index: every lane that started the program runs the block, all
    * of them together. */
   bool *together;

   /* By block index: the block is in a loop that also demotes lanes */
   bool *unstable;

   /* By instruction index: how many times lanes may have been demoted before
    * the instruction, in program order. Two instructions with the same number
    * have no demotion between them on any path, except in unstable blocks. */
   uint32_t *epoch;

   /* By block index: the same for the end of the block */
   uint32_t *end_epoch;

   uint32_t demotes;
   void *mem_ctx;
};

static bool
instr_demotes(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_sample_mask_agx:
      return true;
   default:
      return false;
   }
}

/* Whether lanes can stop running before the end of the program */
static bool
impl_retires_lanes(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call) {
            return true;
         } else if (instr->type == nir_instr_type_jump) {
            const nir_jump_type type = nir_instr_as_jump(instr)->type;
            if (type != nir_jump_break && type != nir_jump_continue)
               return true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_terminate ||
                op == nir_intrinsic_terminate_if)
               return true;
         }
      }
   }

   return false;
}

static bool
loop_is_together(nir_loop *loop)
{
   return !nir_loop_is_divergent(loop) &&
          !nir_loop_has_continue_construct(loop);
}

static void
gather_cf_list(struct lanes *lanes, struct exec_list *list, bool together,
               bool unstable)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         lanes->together[block->index] = together;
         lanes->unstable[block->index] = unstable;

         nir_foreach_instr(instr, block) {
            lanes->epoch[instr->index] = lanes->demotes;
            if (instr_demotes(instr))
               lanes->demotes++;
         }

         lanes->end_epoch[block->index] = lanes->demotes;
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         const bool inner = together && !nir_src_is_divergent(&nif->condition);
         gather_cf_list(lanes, &nif->then_list, inner, unstable);
         gather_cf_list(lanes, &nif->else_list, inner, unstable);
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool demotes = false;
         nir_foreach_block_in_cf_node(block, node) {
            nir_foreach_instr(instr, block)
               demotes |= instr_demotes(instr);
         }

         gather_cf_list(lanes, &loop->body, together && loop_is_together(loop),
                        unstable || demotes);
         if (nir_loop_has_continue_construct(loop))
            gather_cf_list(lanes, &loop->continue_list, false, true);
         break;
      }

      default:
         UNREACHABLE("unexpected control flow");
      }
   }
}

static void
gather_lanes(struct lanes *lanes, nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_control_flow |
                                 nir_metadata_instr_index |
                                 nir_metadata_divergence);

   uint32_t num_instrs = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         num_instrs = MAX2(num_instrs, instr->index + 1);
   }

   lanes->mem_ctx = ralloc_context(NULL);
   lanes->together = rzalloc_array(lanes->mem_ctx, bool, impl->num_blocks);
   lanes->unstable = rzalloc_array(lanes->mem_ctx, bool, impl->num_blocks);
   lanes->epoch = rzalloc_array(lanes->mem_ctx, uint32_t, num_instrs);
   lanes->end_epoch = rzalloc_array(lanes->mem_ctx, uint32_t, impl->num_blocks);
   lanes->demotes = 0;

   gather_cf_list(lanes, &impl->body, true, false);
}

/* All lanes come to the phis of a block over the same edge */
static bool
phis_merge_together(const struct lanes *lanes, nir_block *block)
{
   if (!lanes->together[block->index])
      return false;

   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   if (!prev) {
      /* The header of a loop that all lanes run together */
      return block->cf_node.parent->type == nir_cf_node_loop;
   }

   if (prev->type == nir_cf_node_if)
      return !nir_src_is_divergent(&nir_cf_node_as_if(prev)->condition);

   return prev->type == nir_cf_node_loop &&
          loop_is_together(nir_cf_node_as_loop(prev));
}

/* The block a use needs its value in: at the end of it for phis and ifs */
static nir_block *
use_block(nir_src *use)
{
   return nir_src_get_block(use);
}

static bool
contains_block(const nir_cf_node *node, const nir_block *block)
{
   for (const nir_cf_node *n = &block->cf_node; n; n = n->parent) {
      if (n == node)
         return true;
   }

   return false;
}

/* The innermost loop around a block, NULL if there is none */
static nir_cf_node *
loop_around(nir_block *block)
{
   nir_cf_node *node = block->cf_node.parent;
   while (node && node->type != nir_cf_node_loop)
      node = node->parent;

   return node;
}

/* The defs that are keys of a set or a table, in program order. Going over
 * those directly would make the result depend on addresses. */
static struct util_dynarray
defs_in_order(struct set *set, struct hash_table *table,
              nir_function_impl *impl)
{
   struct util_dynarray defs = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && (set ? _mesa_set_search(set, def) != NULL
                         : _mesa_hash_table_search(table, def) != NULL))
            util_dynarray_append(&defs, def);
      }
   }

   return defs;
}

/*
 * First lane webs
 */

#define MAX_READS   64
#define MAX_MEMBERS 4096

struct first_lane {
   nir_shader *shader;
   const struct lanes *lanes;
   uint32_t epoch;

   /* The reads to replace, all in this epoch */
   nir_intrinsic_instr *reads[MAX_READS];
   unsigned num_reads;

   /* Instructions to compute again for the first lane, and the values to read
    * from it. Both by nir_def. */
   struct set *members;
   struct set *leaves;
};

static bool
in_epoch(const struct first_lane *w, const nir_instr *instr)
{
   return w->lanes->together[instr->block->index] &&
          !w->lanes->unstable[instr->block->index] &&
          w->lanes->epoch[instr->index] == w->epoch;
}

static bool
can_follow(const struct first_lane *w, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (!in_epoch(w, instr))
      return false;

   if (instr->type == nir_instr_type_phi)
      return phis_merge_together(w->lanes, instr->block);

   return instr->type == nir_instr_type_alu;
}

struct src_visit {
   struct first_lane *w;
   struct util_dynarray *worklist;
};

static bool
visit_first_lane_src(nir_src *src, void *data)
{
   struct src_visit *v = data;
   struct first_lane *w = v->w;

   if (!nir_src_is_divergent(src) || _mesa_set_search(w->members, src->ssa) ||
       _mesa_set_search(w->leaves, src->ssa))
      return true;

   if (can_follow(w, src->ssa)) {
      _mesa_set_add(w->members, src->ssa);
      util_dynarray_append(v->worklist, src->ssa);
   } else {
      _mesa_set_add(w->leaves, src->ssa);
   }

   return w->members->entries <= MAX_MEMBERS;
}

static bool
is_read(const struct first_lane *w, const nir_instr *instr)
{
   for (unsigned i = 0; i < w->num_reads; ++i) {
      if (&w->reads[i]->instr == instr)
         return true;
   }

   return false;
}

static bool
used_by_web(const struct first_lane *w, nir_src *use)
{
   if (nir_src_is_if(use))
      return false;

   nir_instr *user = nir_src_use_instr(use);
   nir_def *def = nir_instr_def(user);
   return (def && _mesa_set_search(w->members, def)) || is_read(w, user);
}

struct leaf_visit {
   const struct first_lane *w;
   nir_def *user;
   unsigned leaves;
};

static bool
visit_sole_leaf(nir_src *src, void *data)
{
   struct leaf_visit *v = data;
   if (!nir_src_is_divergent(src))
      return true;

   if (!_mesa_set_search(v->w->leaves, src->ssa))
      return false;

   /* Do not repeat the read in a loop */
   nir_cf_node *loop = loop_around(nir_def_block(v->user));
   if (loop && !contains_block(loop, nir_def_block(src->ssa)))
      return false;

   nir_foreach_use_including_if(use, src->ssa) {
      if (used_by_web(v->w, use) &&
          nir_instr_def(nir_src_use_instr(use)) != v->user)
         return false;
   }

   v->leaves++;
   return true;
}

static bool
remove_leaf(nir_src *src, void *data)
{
   _mesa_set_remove_key(data, src->ssa);
   return true;
}

/* If the leaves an instruction uses have no other use in the web, read its
 * result instead of them. That needs no more reads and one instruction less. */
static void
raise_leaves(struct first_lane *w, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_def *def = &nir_instr_as_alu(instr)->def;
         if (!_mesa_set_search(w->members, def) || def->bit_size == 1 ||
             def->num_components != 1)
            continue;

         struct leaf_visit v = {.w = w, .user = def};
         if (!nir_foreach_src(instr, visit_sole_leaf, &v) || !v.leaves)
            continue;

         nir_foreach_src(instr, remove_leaf, w->leaves);
         _mesa_set_remove_key(w->members, def);
         _mesa_set_add(w->leaves, def);
      }
   }
}

static bool
gather_first_lane_web(struct first_lane *w, nir_function_impl *impl)
{
   _mesa_set_clear(w->members, NULL);
   _mesa_set_clear(w->leaves, NULL);

   struct util_dynarray worklist = UTIL_DYNARRAY_INIT;
   struct src_visit v = {w, &worklist};
   bool ok = true;

   for (unsigned i = 0; i < w->num_reads && ok; ++i)
      ok = visit_first_lane_src(&w->reads[i]->src[0], &v);

   while (ok && util_dynarray_num_elements(&worklist, nir_def *)) {
      nir_def *def = util_dynarray_pop(&worklist, nir_def *);
      ok = nir_foreach_src(nir_def_instr(def), visit_first_lane_src, &v);
   }

   util_dynarray_fini(&worklist);
   if (ok)
      raise_leaves(w, impl);
   return ok;
}

/* Members that something outside of the web still needs from every lane */
static struct set *
find_kept_members(const struct first_lane *w)
{
   struct set *kept = _mesa_pointer_set_create(NULL);
   bool progress;

   do {
      progress = false;
      set_foreach(w->members, entry) {
         nir_def *def = (nir_def *)entry->key;
         if (_mesa_set_search(kept, def))
            continue;

         nir_foreach_use_including_if(use, def) {
            if (!used_by_web(w, use) ||
                (!is_read(w, nir_src_use_instr(use)) &&
                 _mesa_set_search(kept,
                                  nir_instr_def(nir_src_use_instr(use))))) {
               _mesa_set_add(kept, def);
               progress = true;
               break;
            }
         }
      }
   } while (progress);

   return kept;
}

/* Where to read a leaf from the first lane: after its definition, in the
 * epoch of the web, and before everything in the web that uses it. */
static bool
place_leaf_read(const struct first_lane *w, nir_def *leaf, nir_cursor *cursor)
{
   nir_block *def_block = nir_def_block(leaf), *block = NULL;

   nir_foreach_use_including_if(use, leaf) {
      if (used_by_web(w, use))
         block =
            block ? nir_dominance_lca(block, use_block(use)) : use_block(use);
   }

   if (!block)
      return false;

   /* Read it once, in front of the loops that the definition is not in */
   nir_cf_node *loop;
   while ((loop = loop_around(block)) && !contains_block(loop, def_block))
      block = nir_cf_node_as_block(nir_cf_node_prev(loop));

   if (!w->lanes->together[block->index] || w->lanes->unstable[block->index])
      return false;

   /* The first point of the block that is behind the definition and in the
    * epoch. The end of the block has to be in it as well: a user in another
    * block, or on an edge to a phi, comes after that. */
   if (w->lanes->end_epoch[block->index] != w->epoch)
      return false;

   if (block == def_block && in_epoch(w, nir_def_instr(leaf))) {
      *cursor = nir_after_instr_and_phis(nir_def_instr(leaf));
      return true;
   }

   *cursor = nir_after_phis(block);
   nir_foreach_instr(instr, block) {
      if (instr_demotes(instr))
         *cursor = nir_after_instr(instr);
   }

   return true;
}

static nir_def *
map_def(struct hash_table *map, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, def);
   return entry ? entry->data : def;
}

static void
rewrite_first_lane_web(struct first_lane *w, nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);

   struct set *kept = find_kept_members(w);
   struct util_dynarray leaves, phis = UTIL_DYNARRAY_INIT;
   leaves = defs_in_order(w->leaves, NULL, impl);

   util_dynarray_foreach(&leaves, nir_def *, it) {
      nir_def *leaf = *it;
      if (!place_leaf_read(w, leaf, &b.cursor))
         UNREACHABLE("checked before");

      nir_def *value = leaf->bit_size == 1 ? nir_b2i32(&b, leaf) : leaf;
      nir_def *first = nir_read_first_invocation(&b, value);
      if (leaf->bit_size == 1)
         first = nir_ine_imm(&b, first, 0);
      _mesa_hash_table_insert(map, leaf, first);
   }

   /* Program order visits definitions first, except around loops. The phis are
    * completed and inserted at the end for that. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !_mesa_set_search(w->members, def))
            continue;

         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_phi_instr_create(w->shader);
            nir_def_init(&phi->instr, &phi->def, def->num_components,
                         def->bit_size);
            util_dynarray_append(&phis, nir_instr_as_phi(instr));
            _mesa_hash_table_insert(map, def, &phi->def);
         } else {
            /* Programs can compare a value with the one of the first lane.
             * Computed twice, it must not depend on how each is optimized. */
            nir_alu_instr *old = nir_instr_as_alu(instr);
            if (_mesa_set_search(kept, def))
               old->fp_math_ctrl |=
                  nir_op_valid_fp_math_ctrl(old->op, nir_fp_exact);

            nir_alu_instr *alu = nir_alu_instr_clone(w->shader, old);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
               alu->src[i].src =
                  nir_src_for_ssa(map_def(map, alu->src[i].src.ssa));
            nir_instr_insert_after(instr, &alu->instr);
            _mesa_hash_table_insert(map, def, &alu->def);
         }
      }
   }

   util_dynarray_foreach(&phis, nir_phi_instr *, it) {
      nir_phi_instr *phi = nir_def_as_phi(map_def(map, &(*it)->def));
      nir_foreach_phi_src(src, *it)
         nir_phi_instr_add_src(phi, src->pred, map_def(map, src->src.ssa));
      nir_instr_insert_before(&(*it)->instr, &phi->instr);
   }

   for (unsigned i = 0; i < w->num_reads; ++i)
      nir_def_replace(&w->reads[i]->def, map_def(map, w->reads[i]->src[0].ssa));

   util_dynarray_fini(&leaves);
   util_dynarray_fini(&phis);
   _mesa_set_destroy(kept, NULL);
   _mesa_hash_table_destroy(map, NULL);
}

/* The backend spends about seven instructions on each read: a ballot, three or
 * four operations to find its lowest bit, a broadcast and what the program does
 * with a value that is the same in all lanes. Keep a margin for the registers
 * that hold a value for both the first lane and every lane. */
#define KEPT_MEMBERS_PER_READ 4

static bool
first_lane_web_pays(const struct first_lane *w)
{
   unsigned before = 0, after = 0;
   for (unsigned i = 0; i < w->num_reads; ++i)
      before += w->reads[i]->def.num_components;

   set_foreach(w->leaves, entry) {
      nir_def *leaf = (nir_def *)entry->key;
      nir_cursor cursor;

      /* 8-bit and 64-bit reads take other paths in the lowering */
      if ((leaf->bit_size != 1 && leaf->bit_size != 16 &&
           leaf->bit_size != 32) ||
          !place_leaf_read(w, leaf, &cursor))
         return false;

      after += leaf->num_components;
   }

   if (after >= before)
      return false;

   struct set *kept = find_kept_members(w);
   const unsigned num_kept = kept->entries;
   _mesa_set_destroy(kept, NULL);
   return num_kept <= KEPT_MEMBERS_PER_READ * (before - after);
}

/* The read with the most inputs of its own, if it needs more reads than it
 * saves */
static int
worst_read(struct first_lane *w, nir_function_impl *impl)
{
   if (w->num_reads < 2)
      return -1;

   struct hash_table *readers = _mesa_pointer_hash_table_create(NULL);
   struct first_lane one = *w;
   one.members = _mesa_pointer_set_create(NULL);
   one.leaves = _mesa_pointer_set_create(NULL);
   one.num_reads = 1;

   unsigned own[MAX_READS] = {0};
   for (unsigned i = 0; i < w->num_reads; ++i) {
      one.reads[0] = w->reads[i];
      if (!gather_first_lane_web(&one, impl)) {
         own[i] = UINT32_MAX;
         continue;
      }

      set_foreach(one.leaves, entry) {
         struct hash_entry *e = _mesa_hash_table_search(readers, entry->key);
         const uintptr_t shared = e ? MAX_READS : i;
         _mesa_hash_table_insert(readers, entry->key, (void *)shared);
      }
   }

   hash_table_foreach(readers, e) {
      const uintptr_t reader = (uintptr_t)e->data;
      if (reader < MAX_READS && own[reader] != UINT32_MAX)
         own[reader] += ((nir_def *)e->key)->num_components;
   }

   int worst = -1;
   for (unsigned i = 0; i < w->num_reads; ++i) {
      if (own[i] >= w->reads[i]->def.num_components &&
          (worst < 0 || own[i] > own[worst]))
         worst = i;
   }

   _mesa_hash_table_destroy(readers, NULL);
   _mesa_set_destroy(one.members, NULL);
   _mesa_set_destroy(one.leaves, NULL);
   return worst;
}

static bool
opt_first_lane_epoch(nir_function_impl *impl, const struct lanes *lanes,
                     uint32_t epoch)
{
   struct first_lane w = {
      .shader = impl->function->shader,
      .lanes = lanes,
      .epoch = epoch,
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic || !in_epoch(&w, instr))
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_read_first_invocation &&
             w.num_reads < MAX_READS)
            w.reads[w.num_reads++] = intr;
      }
   }

   if (w.num_reads < 2)
      return false;

   w.members = _mesa_pointer_set_create(NULL);
   w.leaves = _mesa_pointer_set_create(NULL);

   bool progress = false;
   while (w.num_reads >= 2 && gather_first_lane_web(&w, impl)) {
      if (first_lane_web_pays(&w)) {
         rewrite_first_lane_web(&w, impl);
         progress = true;
         break;
      }

      const int worst = worst_read(&w, impl);
      if (worst < 0)
         break;
      w.reads[worst] = w.reads[--w.num_reads];
   }

   _mesa_set_destroy(w.members, NULL);
   _mesa_set_destroy(w.leaves, NULL);
   return progress;
}

static bool
fold_uniform_read(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_read_first_invocation ||
       nir_src_is_divergent(&intr->src[0]))
      return false;

   nir_def_replace(&intr->def, intr->src[0].ssa);
   return true;
}

static unsigned
count_reads(nir_shader *shader)
{
   unsigned reads = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            reads += instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic ==
                        nir_intrinsic_read_first_invocation;
         }
      }
   }

   return reads;
}

/* Programs are not optimized yet where this pass runs. Many of their reads are
 * of values that all lanes share, which cost nothing in the end, and ifs that
 * only choose a constant hide what the other reads depend on. */
static bool
simplify_reads(nir_shader *shader)
{
   static const nir_opt_peephole_select_options select = {.limit = 1};
   bool progress = false, changed;

   /* Called directly: this runs inside of a NIR_PASS() */
   do {
      nir_divergence_analysis(shader);
      changed = nir_shader_intrinsics_pass(shader, fold_uniform_read,
                                           nir_metadata_control_flow, NULL);
      if (count_reads(shader) < 2)
         return progress | changed;

      changed |= nir_opt_copy_prop(shader);
      changed |= nir_opt_dce(shader);
      changed |= nir_opt_remove_phis(shader);
      changed |= nir_opt_peephole_select(shader, &select);
      progress |= changed;
   } while (changed);

   return progress;
}

bool
agx_nir_opt_first_lane_webs(nir_shader *shader)
{
   bool progress = false;

   /* Other lanes can join and leave between the stages of a ray */
   if (mesa_shader_stage_is_rt(shader->info.stage))
      return false;

   if (count_reads(shader) < 2)
      return false;

   progress |= simplify_reads(shader);

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      if (count_reads(shader) >= 2 && !impl_retires_lanes(impl)) {
         struct lanes lanes;
         gather_lanes(&lanes, impl);
         const uint32_t epochs = lanes.demotes + 1;
         ralloc_free(lanes.mem_ctx);

         for (uint32_t epoch = 0; epoch < epochs; ++epoch) {
            gather_lanes(&lanes, impl);
            const bool changed = opt_first_lane_epoch(impl, &lanes, epoch);
            ralloc_free(lanes.mem_ctx);

            if (changed) {
               nir_progress(true, impl, nir_metadata_control_flow);
               impl_progress = true;
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * Derivative webs
 */

#define MAX_TREE_DEPTH 4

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

/* Whether two values are the same function of the derivatives of one scalar
 * each. With a == b, whether a value is such a function at all. */
static bool
match_derivative_tree(const struct lanes *lanes, nir_scalar a, nir_scalar b,
                      nir_scalar *a_of, nir_scalar *b_of, unsigned depth)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);

   if (a.def->bit_size != b.def->bit_size)
      return false;

   if (nir_scalar_is_const(a) || nir_scalar_is_const(b)) {
      return nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
             nir_scalar_as_uint(a) == nir_scalar_as_uint(b);
   }

   if (nir_scalar_is_intrinsic(a) && nir_scalar_is_intrinsic(b)) {
      nir_intrinsic_instr *ia = nir_def_as_intrinsic(a.def);
      nir_intrinsic_instr *ib = nir_def_as_intrinsic(b.def);

      /* The quads have to be as complete as they are where the web ends */
      if (!is_derivative(ia->intrinsic) || ia->intrinsic != ib->intrinsic ||
          nir_intrinsic_fp_math_ctrl(ia) != nir_intrinsic_fp_math_ctrl(ib) ||
          !lanes->together[ia->instr.block->index] ||
          !lanes->together[ib->instr.block->index])
         return false;

      const nir_scalar sa =
         nir_scalar_chase_movs(nir_get_scalar(ia->src[0].ssa, a.comp));
      const nir_scalar sb =
         nir_scalar_chase_movs(nir_get_scalar(ib->src[0].ssa, b.comp));

      if (!a_of->def) {
         *a_of = sa;
         *b_of = sb;
      }

      return nir_scalar_equal(*a_of, sa) && nir_scalar_equal(*b_of, sb);
   }

   if (!depth || !nir_scalar_is_alu(a) || !nir_scalar_is_alu(b))
      return false;

   nir_alu_instr *alu_a = nir_def_as_alu(a.def);
   nir_alu_instr *alu_b = nir_def_as_alu(b.def);
   const nir_op_info *info = &nir_op_infos[alu_a->op];

   if (alu_a->op != alu_b->op || alu_a->fp_math_ctrl != alu_b->fp_math_ctrl ||
       info->output_size)
      return false;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i] ||
          !match_derivative_tree(lanes, nir_scalar_chase_alu_src(a, i),
                                 nir_scalar_chase_alu_src(b, i), a_of, b_of,
                                 depth - 1))
         return false;
   }

   return true;
}

/* The value of a tree for a scalar that is the same in the whole quad */
static nir_const_value
eval_flat_tree(nir_shader *shader, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_const_value(s);
   if (nir_scalar_is_intrinsic(s))
      return nir_const_value_for_raw_uint(0, s.def->bit_size);

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   const nir_op_info *info = &nir_op_infos[alu->op];
   nir_const_value values[NIR_ALU_MAX_INPUTS], *srcs[NIR_ALU_MAX_INPUTS];
   unsigned bit_size =
      nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      values[i] = eval_flat_tree(shader, nir_scalar_chase_alu_src(s, i));
      srcs[i] = &values[i];
      if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = nir_src_bit_size(alu->src[i].src);
   }

   nir_const_value result = {0};
   nir_eval_const_opcode(alu->op, &result, NULL, 1, bit_size ? bit_size : 32,
                         srcs, shader->info.float_controls_execution_mode);
   return result;
}

static nir_def *
build_tree(nir_builder *b, nir_scalar s, nir_def *of)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_imm_intN_t(b, nir_scalar_as_uint(s), s.def->bit_size);

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *old = nir_def_as_intrinsic(s.def);
      nir_intrinsic_instr *intr =
         nir_intrinsic_instr_create(b->shader, old->intrinsic);
      intr->num_components = 1;
      intr->src[0] = nir_src_for_ssa(of);
      nir_intrinsic_copy_const_indices(intr, old);
      nir_def_init(&intr->instr, &intr->def, 1, s.def->bit_size);
      nir_builder_instr_insert(b, &intr->instr);
      return &intr->def;
   }

   nir_alu_instr *old = nir_def_as_alu(s.def);
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, old->op);
   for (unsigned i = 0; i < nir_op_infos[old->op].num_inputs; ++i)
      alu->src[i].src =
         nir_src_for_ssa(build_tree(b, nir_scalar_chase_alu_src(s, i), of));

   alu->fp_math_ctrl = old->fp_math_ctrl;
   nir_def_init(&alu->instr, &alu->def, 1, s.def->bit_size);
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

struct derivative_web {
   const struct lanes *lanes;

   /* Phis and selects that take the same source in all lanes */
   struct set *nodes;

   /* Their other sources, to the scalar whose derivatives they are. NULL for
    * constants. */
   struct hash_table *leaves;

   nir_scalar tree;
   unsigned bit_size;
};

static bool
is_web_node(const struct lanes *lanes, nir_def *def)
{
   if (def->num_components != 1 || def->bit_size == 1)
      return false;

   if (nir_def_is_phi(def))
      return phis_merge_together(lanes, nir_def_block(def));

   if (!nir_def_is_alu(def) || !lanes->together[nir_def_block(def)->index])
      return false;

   nir_alu_instr *alu = nir_def_as_alu(def);
   return alu->op == nir_op_bcsel && !nir_src_is_divergent(&alu->src[0].src);
}

static bool
add_web_src(struct derivative_web *web, struct util_dynarray *worklist,
            nir_scalar s)
{
   if (is_web_node(web->lanes, s.def)) {
      if (!_mesa_set_search(web->nodes, s.def)) {
         _mesa_set_add(web->nodes, s.def);
         util_dynarray_append(worklist, s.def);
      }
      return true;
   }

   /* Only one component, so that the value identifies the scalar */
   if (s.def->num_components != 1)
      return false;

   if (nir_def_is_undef(s.def) || nir_scalar_is_const(s)) {
      _mesa_hash_table_insert(web->leaves, s.def, NULL);
      return true;
   }

   if (_mesa_hash_table_search(web->leaves, s.def))
      return true;

   const nir_scalar tree = web->tree.def ? web->tree : s;
   nir_scalar tree_of = {0}, *of = rzalloc(web->leaves, nir_scalar);
   if (!match_derivative_tree(web->lanes, tree, s, &tree_of, of,
                              MAX_TREE_DEPTH) ||
       !of->def)
      return false;

   web->tree = tree;
   _mesa_hash_table_insert(web->leaves, s.def, of);
   return true;
}

static bool
gather_derivative_web(struct derivative_web *web, nir_def *root)
{
   struct util_dynarray worklist = UTIL_DYNARRAY_INIT;
   bool ok = add_web_src(web, &worklist, nir_get_scalar(root, 0));

   while (ok && util_dynarray_num_elements(&worklist, nir_def *)) {
      nir_def *def = util_dynarray_pop(&worklist, nir_def *);

      if (nir_def_is_phi(def)) {
         nir_foreach_phi_src(src, nir_def_as_phi(def))
            ok = ok &&
                 add_web_src(web, &worklist, nir_get_scalar(src->src.ssa, 0));
      } else {
         nir_alu_instr *alu = nir_def_as_alu(def);
         for (unsigned i = 1; i < 3; ++i)
            ok = ok && add_web_src(web, &worklist,
                                   nir_get_scalar(alu->src[i].src.ssa,
                                                  alu->src[i].swizzle[0]));
      }
   }

   util_dynarray_fini(&worklist);
   return ok && web->tree.def;
}

static bool
used_by_nodes(const struct derivative_web *web, nir_src *use)
{
   nir_def *def =
      nir_src_is_if(use) ? NULL : nir_instr_def(nir_src_use_instr(use));
   return def && _mesa_set_search(web->nodes, def);
}

static bool
derivative_web_pays(struct derivative_web *web, nir_shader *shader)
{
   unsigned roots = 0, dead = 0;

   set_foreach(web->nodes, entry) {
      nir_foreach_use_including_if(use, (nir_def *)entry->key) {
         if (!used_by_nodes(web, use)) {
            roots++;
            break;
         }
      }
   }

   const nir_const_value flat = eval_flat_tree(shader, web->tree);
   const uint64_t zero = nir_const_value_as_uint(flat, web->tree.def->bit_size);

   hash_table_foreach(web->leaves, entry) {
      nir_def *leaf = (nir_def *)entry->key;

      if (nir_def_is_const(leaf)) {
         /* Replaced by a constant coordinate, which has these derivatives */
         if (nir_src_as_uint(nir_src_for_ssa(leaf)) != zero)
            return false;
      } else if (!nir_def_is_undef(leaf)) {
         bool dies = true;
         nir_foreach_use_including_if(use, leaf)
            dies &= used_by_nodes(web, use);
         dead += dies;
      }
   }

   return dead > roots;
}

static nir_def *
coordinate_for(struct derivative_web *web, struct hash_table *map, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(map, def);
   assert(entry && "all sources are nodes or leaves");
   return entry->data;
}

static void
rewrite_derivative_web(struct derivative_web *web, nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray leaves, nodes, phis = UTIL_DYNARRAY_INIT;
   leaves = defs_in_order(NULL, web->leaves, impl);
   nodes = defs_in_order(web->nodes, NULL, impl);

   nir_scalar of = {0}, same = {0};
   match_derivative_tree(web->lanes, web->tree, web->tree, &of, &same,
                         MAX_TREE_DEPTH);
   const unsigned bit_size = of.def->bit_size;

   util_dynarray_foreach(&leaves, nir_def *, it) {
      nir_def *leaf = *it;
      const nir_scalar *leaf_of =
         _mesa_hash_table_search(web->leaves, leaf)->data;

      nir_def *coord;
      if (leaf_of) {
         b.cursor = nir_before_instr(nir_def_instr(leaf));
         coord = nir_mov_scalar(&b, *leaf_of);
      } else {
         b.cursor = nir_before_impl(impl);
         coord = nir_def_is_undef(leaf) ? nir_undef(&b, 1, bit_size)
                                        : nir_imm_zero(&b, 1, bit_size);
      }
      _mesa_hash_table_insert(map, leaf, coord);
   }

   util_dynarray_foreach(&nodes, nir_def *, it) {
      nir_instr *instr = nir_def_instr(*it);
      nir_def *coord;

      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_phi_instr_create(b.shader);
         nir_def_init(&phi->instr, &phi->def, 1, bit_size);
         util_dynarray_append(&phis, nir_instr_as_phi(instr));
         coord = &phi->def;
      } else {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         b.cursor = nir_before_instr(instr);
         coord = nir_bcsel(&b, nir_ssa_for_alu_src(&b, alu, 0),
                           coordinate_for(web, map, alu->src[1].src.ssa),
                           coordinate_for(web, map, alu->src[2].src.ssa));
      }
      _mesa_hash_table_insert(map, *it, coord);
   }

   util_dynarray_foreach(&phis, nir_phi_instr *, it) {
      nir_phi_instr *phi =
         nir_def_as_phi(coordinate_for(web, map, &(*it)->def));
      nir_foreach_phi_src(src, *it)
         nir_phi_instr_add_src(phi, src->pred,
                               coordinate_for(web, map, src->src.ssa));
      nir_instr_insert_before(&(*it)->instr, &phi->instr);
   }

   util_dynarray_foreach(&nodes, nir_def *, it) {
      nir_def *def = *it, *value = NULL;

      nir_foreach_use_including_if_safe(use, def) {
         if (used_by_nodes(web, use))
            continue;

         if (!value) {
            b.cursor = nir_after_instr_and_phis(nir_def_instr(def));
            value = build_tree(&b, web->tree, coordinate_for(web, map, def));
         }
         nir_src_rewrite(use, value);
      }
   }

   util_dynarray_fini(&leaves);
   util_dynarray_fini(&nodes);
   util_dynarray_fini(&phis);
   _mesa_hash_table_destroy(map, NULL);
}

static bool
opt_derivative_web(nir_function_impl *impl, const struct lanes *lanes,
                   struct set *visited)
{
   /* Start at the ends: they are after everything they merge */
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !is_web_node(lanes, def) || _mesa_set_search(visited, def))
            continue;

         struct derivative_web web = {
            .lanes = lanes,
            .nodes = _mesa_pointer_set_create(NULL),
            .leaves = _mesa_pointer_hash_table_create(NULL),
         };

         const bool pays = gather_derivative_web(&web, def) &&
                           derivative_web_pays(&web, impl->function->shader);
         if (pays)
            rewrite_derivative_web(&web, impl);

         _mesa_set_add(visited, def);
         set_foreach(web.nodes, entry) {
            if (pays)
               _mesa_set_add(visited, entry->key);
         }

         _mesa_set_destroy(web.nodes, NULL);
         _mesa_hash_table_destroy(web.leaves, NULL);

         if (pays)
            return true;
      }
   }

   return false;
}

bool
agx_nir_opt_sink_derivative_webs(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      unsigned derivatives = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            derivatives +=
               instr->type == nir_instr_type_intrinsic &&
               is_derivative(nir_instr_as_intrinsic(instr)->intrinsic);
         }
      }

      bool impl_progress = false;
      if (derivatives >= 2 && !impl_retires_lanes(impl)) {
         struct set *visited = _mesa_pointer_set_create(NULL);
         bool changed;

         do {
            struct lanes lanes;
            gather_lanes(&lanes, impl);
            changed = opt_derivative_web(impl, &lanes, visited);
            ralloc_free(lanes.mem_ctx);

            if (changed) {
               nir_progress(true, impl, nir_metadata_control_flow);
               impl_progress = true;
            }
         } while (changed);

         _mesa_set_destroy(visited, NULL);
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
