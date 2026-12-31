/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * Implementation of "Simple and Efficient
 * Construction of Static Single Assignment Form", also by Braun et al.
 * https://link.springer.com/content/pdf/10.1007/978-3-642-37051-9_6.pdf
 *
 * Uses an explicit heap worklist (O(1) C-stack depth) and, on large CFGs,
 * Cooper-Harvey-Kennedy dominators + lazy per-variable Iterated Dominance
 * Frontiers (IDF) so non-IDF joins jump straight to idom instead of
 * materializing chains of trivial phis.
 */

#include <stdlib.h>
#include <string.h>
#include "util/u_dynarray.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

/* Below this block count, iterative Braun avoids dominance/IDF setup cost
 * entirely while still keeping O(1) C-stack depth. */
#define AGX_REPAIR_SSA_IDF_THRESHOLD 64u

struct def_entry {
   uint32_t key; /* UINT32_MAX for empty */
   agx_index val;
};

struct def_map {
   struct def_entry *entries;
   uint32_t mask;
   uint32_t count;
};

static inline uint32_t
def_map_hash(uint32_t key)
{
   uint32_t h = key * 2654435761u;
   return h ^ (h >> 16);
}

static inline agx_index *
def_map_search(const struct def_map *map, uint32_t key)
{
   if (!map->entries)
      return NULL;

   uint32_t idx = def_map_hash(key) & map->mask;
   for (;;) {
      struct def_entry *e = &map->entries[idx];
      if (e->key == key)
         return &e->val;
      if (e->key == UINT32_MAX)
         return NULL;
      idx = (idx + 1) & map->mask;
   }
}

static void
def_map_grow(struct def_map *map)
{
   uint32_t old_cap = map->entries ? map->mask + 1 : 0;
   uint32_t new_cap = old_cap ? old_cap * 2 : 16;
   uint32_t new_mask = new_cap - 1;
   struct def_entry *new_entries = malloc(new_cap * sizeof(*new_entries));
   memset(new_entries, 0xff, new_cap * sizeof(*new_entries));

   for (uint32_t i = 0; i < old_cap; ++i) {
      if (map->entries[i].key != UINT32_MAX) {
         uint32_t idx = def_map_hash(map->entries[i].key) & new_mask;
         while (new_entries[idx].key != UINT32_MAX)
            idx = (idx + 1) & new_mask;
         new_entries[idx] = map->entries[i];
      }
   }

   free(map->entries);
   map->entries = new_entries;
   map->mask = new_mask;
}

static inline void
def_map_insert(struct def_map *map, uint32_t key, agx_index val)
{
   assert(key != UINT32_MAX);
   if (!map->entries || map->count + 1 > ((map->mask + 1) >> 2) * 3)
      def_map_grow(map);

   uint32_t idx = def_map_hash(key) & map->mask;
   for (;;) {
      struct def_entry *e = &map->entries[idx];
      if (e->key == key) {
         e->val = val;
         return;
      }
      if (e->key == UINT32_MAX) {
         e->key = key;
         e->val = val;
         map->count++;
         return;
      }
      idx = (idx + 1) & map->mask;
   }
}

struct idf_set {
   uint64_t *keys; /* UINT64_MAX for empty */
   uint32_t mask;
   uint32_t count;
};

static inline uint32_t
idf_set_hash(uint64_t key)
{
   key ^= key >> 33;
   key *= 0xff51afd7ed558ccdULL;
   key ^= key >> 33;
   return (uint32_t)key;
}

static inline uint64_t
idf_set_key(uint32_t var_id, uint32_t block_idx)
{
   return ((uint64_t)var_id << 32) | block_idx;
}

static bool
idf_set_grow(struct idf_set *set)
{
   uint32_t old_cap = set->keys ? set->mask + 1 : 0;
   uint32_t new_cap = old_cap ? old_cap * 2 : 64;
   if (new_cap < old_cap)
      return false;
   uint32_t new_mask = new_cap - 1;
   uint64_t *new_keys = malloc(new_cap * sizeof(*new_keys));
   if (!new_keys)
      return false;
   memset(new_keys, 0xff, new_cap * sizeof(*new_keys));

   for (uint32_t i = 0; i < old_cap; ++i) {
      if (set->keys[i] != UINT64_MAX) {
         uint32_t idx = idf_set_hash(set->keys[i]) & new_mask;
         while (new_keys[idx] != UINT64_MAX)
            idx = (idx + 1) & new_mask;
         new_keys[idx] = set->keys[i];
      }
   }

   free(set->keys);
   set->keys = new_keys;
   set->mask = new_mask;
   return true;
}

static inline bool
idf_set_insert(struct idf_set *set, uint32_t var_id, uint32_t block_idx)
{
   uint64_t key = idf_set_key(var_id, block_idx);
   assert(key != UINT64_MAX);
   if (!set->keys || set->count + 1 > ((set->mask + 1) >> 2) * 3) {
      if (!idf_set_grow(set))
         return false;
   }

   uint32_t idx = idf_set_hash(key) & set->mask;
   for (;;) {
      if (set->keys[idx] == key)
         return true;
      if (set->keys[idx] == UINT64_MAX) {
         set->keys[idx] = key;
         set->count++;
         return true;
      }
      idx = (idx + 1) & set->mask;
   }
}

static inline bool
idf_set_contains(const struct idf_set *set, uint32_t var_id, uint32_t block_idx)
{
   if (!set->keys)
      return false;

   uint64_t key = idf_set_key(var_id, block_idx);
   uint32_t idx = idf_set_hash(key) & set->mask;
   for (;;) {
      if (set->keys[idx] == key)
         return true;
      if (set->keys[idx] == UINT64_MAX)
         return false;
      idx = (idx + 1) & set->mask;
   }
}

struct repair_block {
   /* For a loop header, whether phis operands have been added */
   bool sealed;

   /* Sparse map: variable name -> agx_index.
    *
    * Definition of a variable at the end of the block.
    */
   struct def_map defs;
};

struct pending_phi {
   agx_block *block;
   agx_instr *phi;
};

struct def_block_node {
   uint32_t block;
   uint32_t next;
};

struct df_edge {
   uint32_t target;
   uint32_t next;
};

enum idf_state {
   IDF_UNCOMPUTED = 0,
   IDF_EMPTY = 1,
   IDF_SINGLE = 2,
   IDF_MANY = 3,
   IDF_FALLBACK = 4,
};

struct repair_ctx {
   agx_context *shader;

   /* Number of variables */
   unsigned n;

   /* Information on blocks indexed in source order */
   struct repair_block *blocks;

   /* Explicit worklist for iterative phi operand resolution. Shallow queues
    * stay inline to avoid per-shader heap traffic on small CFGs. */
   struct pending_phi pending_stack[16];
   unsigned pending_stack_count;
   struct util_dynarray pending_phis;

   /* Optional dominance + lazy IDF metadata for large CFGs */
   bool use_idf;
   bool in_phi_fixup;
   bool created_phi_in_fixup;
   uint32_t num_blocks;
   uint32_t entry_idx;
   agx_block **by_idx;
   uint32_t *rpo_pos;
   uint32_t *idom;
   uint32_t *df_head;
   struct util_dynarray df_edges;

   uint32_t *var_id;
   uint32_t *def_head;
   struct util_dynarray def_nodes;

   uint8_t *idf_state;
   uint32_t *idf_single;
   uint32_t *idf_mark;
   uint32_t idf_stamp;
   size_t idf_work_used;
   size_t idf_work_budget;
   struct util_dynarray idf_worklist;
   struct idf_set idf_set;
};

static inline struct repair_block *
repair_block(struct repair_ctx *ctx, agx_block *block)
{
   return &ctx->blocks[block->index];
}

static void
record_write(struct repair_ctx *ctx, agx_block *block, unsigned node,
             agx_index val)
{
   assert(node < ctx->n);
   def_map_insert(&repair_block(ctx, block)->defs, node, val);
}

static inline uint32_t
dom_intersect(const uint32_t *idom, const uint32_t *rpo_pos, uint32_t a,
              uint32_t b)
{
   while (a != b) {
      while (rpo_pos[a] > rpo_pos[b])
         a = idom[a];
      while (rpo_pos[b] > rpo_pos[a])
         b = idom[b];
   }
   return a;
}

static void
repair_ctx_free_idf(struct repair_ctx *ctx)
{
   free(ctx->by_idx);
   free(ctx->rpo_pos);
   free(ctx->idom);
   free(ctx->df_head);
   util_dynarray_fini(&ctx->df_edges);
   free(ctx->var_id);
   free(ctx->def_head);
   util_dynarray_fini(&ctx->def_nodes);
   free(ctx->idf_state);
   free(ctx->idf_single);
   free(ctx->idf_mark);
   util_dynarray_fini(&ctx->idf_worklist);
   free(ctx->idf_set.keys);

   ctx->by_idx = NULL;
   ctx->rpo_pos = NULL;
   ctx->idom = NULL;
   ctx->df_head = NULL;
   ctx->var_id = NULL;
   ctx->def_head = NULL;
   ctx->idf_state = NULL;
   ctx->idf_single = NULL;
   ctx->idf_mark = NULL;
   ctx->idf_set = (struct idf_set){0};
   ctx->use_idf = false;
}

struct dfs_frame {
   uint32_t blk;
   uint8_t next_succ;
};

static bool
repair_ctx_init_idf(struct repair_ctx *ctx, const uint8_t *def_count,
                    unsigned idf_threshold)
{
   agx_context *shader = ctx->shader;
   uint32_t nb = shader->num_blocks;
   if (nb <= idf_threshold)
      return false;

   /* Verify block->index matches source order [0..nb) so idom[b] < b guarantees
    * every strict dominator was already processed before block b. */
   uint32_t count = 0;
   agx_foreach_block(shader, blk) {
      if (blk->index != count)
         return false;
      count++;
   }
   if (count != nb)
      return false;

   ctx->num_blocks = nb;
   ctx->entry_idx = agx_start_block(shader)->index;
   ctx->by_idx = malloc(nb * sizeof(*ctx->by_idx));
   ctx->rpo_pos = malloc(nb * sizeof(*ctx->rpo_pos));
   ctx->idom = malloc(nb * sizeof(*ctx->idom));
   ctx->df_head = malloc(nb * sizeof(*ctx->df_head));
   ctx->idf_mark = calloc(nb, sizeof(*ctx->idf_mark));

   uint32_t *postorder = malloc(nb * sizeof(*postorder));
   uint32_t *rpo_order = malloc(nb * sizeof(*rpo_order));
   uint8_t *visited = calloc(nb, sizeof(*visited));
   uint32_t *last_df = malloc(nb * sizeof(*last_df));
   struct util_dynarray dfs_stack = UTIL_DYNARRAY_INIT;

   if (!ctx->by_idx || !ctx->rpo_pos || !ctx->idom || !ctx->df_head ||
       !ctx->idf_mark || !postorder || !rpo_order || !visited || !last_df)
      goto fail;

   agx_foreach_block(shader, blk)
      ctx->by_idx[blk->index] = blk;

   memset(ctx->rpo_pos, 0xff, nb * sizeof(*ctx->rpo_pos));
   memset(ctx->idom, 0xff, nb * sizeof(*ctx->idom));
   memset(ctx->df_head, 0xff, nb * sizeof(*ctx->df_head));
   memset(last_df, 0xff, nb * sizeof(*last_df));

   /* Iterative DFS postorder -> RPO. */
   visited[ctx->entry_idx] = 1;
   struct dfs_frame root = {.blk = ctx->entry_idx, .next_succ = 0};
   util_dynarray_append(&dfs_stack, root);

   uint32_t nr_rpo = 0;
   while (util_dynarray_num_elements(&dfs_stack, struct dfs_frame) > 0) {
      struct dfs_frame *top =
         util_dynarray_top_ptr(&dfs_stack, struct dfs_frame);
      if (top->next_succ < 2) {
         agx_block *succ = ctx->by_idx[top->blk]->successors[top->next_succ++];
         if (succ && !visited[succ->index]) {
            visited[succ->index] = 1;
            struct dfs_frame child = {.blk = succ->index, .next_succ = 0};
            util_dynarray_append(&dfs_stack, child);
         }
      } else {
         postorder[nr_rpo++] = top->blk;
         (void)util_dynarray_pop(&dfs_stack, struct dfs_frame);
      }
   }

   for (uint32_t i = 0; i < nr_rpo; ++i) {
      uint32_t b = postorder[nr_rpo - 1 - i];
      rpo_order[i] = b;
      ctx->rpo_pos[b] = i;
   }

   /* Cooper-Harvey-Kennedy immediate dominators. */
   ctx->idom[ctx->entry_idx] = ctx->entry_idx;
   bool changed = true;
   while (changed) {
      changed = false;
      for (uint32_t i = 1; i < nr_rpo; ++i) {
         uint32_t b = rpo_order[i];
         uint32_t new_idom = UINT32_MAX;
         agx_foreach_predecessor(ctx->by_idx[b], P) {
            uint32_t p = (*P)->index;
            if (ctx->idom[p] == UINT32_MAX)
               continue;
            if (new_idom == UINT32_MAX)
               new_idom = p;
            else
               new_idom = dom_intersect(ctx->idom, ctx->rpo_pos, p, new_idom);
         }
         if (new_idom != UINT32_MAX && ctx->idom[b] != new_idom) {
            ctx->idom[b] = new_idom;
            changed = true;
         }
      }
   }

   /* Ensure every strict dominator precedes the dominated block in source
    * order so idom skips never step forward into an unprocessed block. */
   for (uint32_t i = 1; i < nr_rpo; ++i) {
      uint32_t b = rpo_order[i];
      if (ctx->idom[b] == UINT32_MAX || ctx->idom[b] >= b)
         goto fail;
   }

   /* Compute dominance frontiers with an upper bound scaling with nb so
    * pathological deeply nested graphs fall back cleanly to iterative Braun. */
   const uint32_t max_df_edges = MAX2(nb * 16u, 4096u);
   for (uint32_t i = 0; i < nr_rpo; ++i) {
      uint32_t b = rpo_order[i];
      if (agx_num_predecessors(ctx->by_idx[b]) < 2)
         continue;

      agx_foreach_predecessor(ctx->by_idx[b], P) {
         uint32_t runner = (*P)->index;
         if (ctx->rpo_pos[runner] == UINT32_MAX)
            continue;

         while (runner != ctx->idom[b]) {
            if (last_df[runner] == b)
               break;
            last_df[runner] = b;

            uint32_t edge_idx =
               util_dynarray_num_elements(&ctx->df_edges, struct df_edge);
            if (edge_idx >= max_df_edges)
               goto fail;

            struct df_edge e = {.target = b, .next = ctx->df_head[runner]};
            util_dynarray_append(&ctx->df_edges, e);
            ctx->df_head[runner] = edge_idx;
            runner = ctx->idom[runner];
         }
      }
   }

   /* Assign compact IDs to multi-def variables and record their defining
    * blocks (deduplicated per block). */
   ctx->var_id = malloc(ctx->n * sizeof(*ctx->var_id));
   if (!ctx->var_id)
      goto fail;

   uint32_t nr_multi = 0;
   for (unsigned v = 0; v < ctx->n; ++v) {
      if (def_count[v] > 1)
         ctx->var_id[v] = nr_multi++;
      else
         ctx->var_id[v] = UINT32_MAX;
   }

   ctx->idf_work_used = 0;
   ctx->idf_work_budget = MAX2((size_t)nb * 64u, (size_t)65536u);
   ctx->def_head = malloc(nr_multi * sizeof(*ctx->def_head));
   ctx->idf_state = calloc(nr_multi, sizeof(*ctx->idf_state));
   ctx->idf_single = malloc(nr_multi * sizeof(*ctx->idf_single));
   uint32_t *last_def_blk = malloc(nr_multi * sizeof(*last_def_blk));
   if (!ctx->def_head || !ctx->idf_state || !ctx->idf_single || !last_def_blk) {
      free(last_def_blk);
      goto fail;
   }
   memset(ctx->def_head, 0xff, nr_multi * sizeof(*ctx->def_head));
   memset(last_def_blk, 0xff, nr_multi * sizeof(*last_def_blk));

   agx_foreach_block(shader, blk) {
      uint32_t bidx = blk->index;
      agx_foreach_instr_in_block(blk, I) {
         agx_foreach_ssa_dest(I, d) {
            uint32_t vid = ctx->var_id[I->dest[d].value];
            if (vid == UINT32_MAX || last_def_blk[vid] == bidx)
               continue;
            last_def_blk[vid] = bidx;
            uint32_t node_idx = util_dynarray_num_elements(
               &ctx->def_nodes, struct def_block_node);
            struct def_block_node dn = {.block = bidx,
                                        .next = ctx->def_head[vid]};
            util_dynarray_append(&ctx->def_nodes, dn);
            ctx->def_head[vid] = node_idx;
         }
      }
   }

   free(last_def_blk);
   free(postorder);
   free(rpo_order);
   free(visited);
   free(last_df);
   util_dynarray_fini(&dfs_stack);

   ctx->use_idf = true;
   return true;

fail:
   free(postorder);
   free(rpo_order);
   free(visited);
   free(last_df);
   util_dynarray_fini(&dfs_stack);
   repair_ctx_free_idf(ctx);
   return false;
}

static void
ensure_idf_computed(struct repair_ctx *ctx, uint32_t vid)
{
   if (ctx->idf_state[vid] != IDF_UNCOMPUTED)
      return;

   if (ctx->idf_work_used >= ctx->idf_work_budget) {
      ctx->idf_state[vid] = IDF_FALLBACK;
      return;
   }

   if (++ctx->idf_stamp == 0) {
      memset(ctx->idf_mark, 0, ctx->num_blocks * sizeof(*ctx->idf_mark));
      ctx->idf_stamp = 1;
   }
   uint32_t stamp = ctx->idf_stamp;

   util_dynarray_clear(&ctx->idf_worklist);
   const struct def_block_node *def_nodes =
      util_dynarray_begin(&ctx->def_nodes);
   for (uint32_t e = ctx->def_head[vid]; e != UINT32_MAX; e = def_nodes[e].next) {
      uint32_t b = def_nodes[e].block;
      if (ctx->rpo_pos[b] != UINT32_MAX)
         util_dynarray_append(&ctx->idf_worklist, b);
   }

   uint32_t count = 0;
   uint32_t first = UINT32_MAX;
   const struct df_edge *df_edges = util_dynarray_begin(&ctx->df_edges);

   while (util_dynarray_num_elements(&ctx->idf_worklist, uint32_t) > 0) {
      uint32_t x = util_dynarray_pop(&ctx->idf_worklist, uint32_t);
      for (uint32_t e = ctx->df_head[x]; e != UINT32_MAX; e = df_edges[e].next) {
         if (++ctx->idf_work_used > ctx->idf_work_budget) {
            ctx->idf_state[vid] = IDF_FALLBACK;
            return;
         }
         uint32_t y = df_edges[e].target;
         if (ctx->idf_mark[y] != stamp) {
            ctx->idf_mark[y] = stamp;
            if (count == 0) {
               first = y;
            } else {
               if (count == 1 && !idf_set_insert(&ctx->idf_set, vid, first)) {
                  ctx->idf_state[vid] = IDF_FALLBACK;
                  return;
               }
               if (!idf_set_insert(&ctx->idf_set, vid, y)) {
                  ctx->idf_state[vid] = IDF_FALLBACK;
                  return;
               }
            }
            count++;
            util_dynarray_append(&ctx->idf_worklist, y);
         }
      }
   }

   if (count == 0) {
      ctx->idf_state[vid] = IDF_EMPTY;
   } else if (count == 1) {
      ctx->idf_state[vid] = IDF_SINGLE;
      ctx->idf_single[vid] = first;
   } else {
      ctx->idf_state[vid] = IDF_MANY;
   }
}

static inline bool
in_idf(const struct repair_ctx *ctx, uint32_t vid, uint32_t block_idx)
{
   switch ((enum idf_state)ctx->idf_state[vid]) {
   case IDF_EMPTY:
      return false;
   case IDF_SINGLE:
      return block_idx == ctx->idf_single[vid];
   case IDF_MANY:
      return idf_set_contains(&ctx->idf_set, vid, block_idx);
   default:
      UNREACHABLE("IDF not computed");
   }
}

static void
cache_idom_walk(struct repair_ctx *ctx, agx_block *start_block,
                agx_block *stop_block, unsigned var, agx_index val,
                uint32_t steps)
{
   record_write(ctx, start_block, var, val);
   if (steps <= 1)
      return;

   /* Cache at idom[start_block] so sibling arms/joins immediately hit, and at
    * sparse 32-step waypoints so repeated deep lookups stay O(32) without
    * allocating def_map entries in thousands of untouched blocks. */
   uint32_t cur = ctx->idom[start_block->index];
   uint32_t stop_idx = stop_block->index;
   uint32_t i = 1;
   while (cur != stop_idx) {
      if (i == 1 || (i & 31) == 0)
         record_write(ctx, ctx->by_idx[cur], var, val);
      cur = ctx->idom[cur];
      i++;
   }
}

static void
cache_pred_walk(struct repair_ctx *ctx, agx_block *start_block,
                agx_block *stop_block, unsigned var, agx_index val,
                uint32_t steps)
{
   record_write(ctx, start_block, var, val);
   if (steps <= 1)
      return;

   agx_block *cur =
      *util_dynarray_element(&start_block->predecessors, agx_block *, 0);
   uint32_t i = 1;
   while (cur != stop_block && i < steps) {
      if (i == 1 || (i & 31) == 0)
         record_write(ctx, cur, var, val);
      cur = *util_dynarray_element(&cur->predecessors, agx_block *, 0);
      i++;
   }
}

static inline void
pending_phi_push(struct repair_ctx *ctx, agx_block *block, agx_instr *phi)
{
   struct pending_phi pp = {.block = block, .phi = phi};
   if (ctx->pending_stack_count < ARRAY_SIZE(ctx->pending_stack) &&
       ctx->pending_phis.size == 0) {
      ctx->pending_stack[ctx->pending_stack_count++] = pp;
   } else {
      util_dynarray_append(&ctx->pending_phis, pp);
   }
}

static inline bool
pending_phi_pop(struct repair_ctx *ctx, struct pending_phi *out)
{
   if (ctx->pending_phis.size > 0) {
      *out = util_dynarray_pop(&ctx->pending_phis, struct pending_phi);
      return true;
   }
   if (ctx->pending_stack_count > 0) {
      *out = ctx->pending_stack[--ctx->pending_stack_count];
      return true;
   }
   return false;
}

static agx_index
resolve_block_value(struct repair_ctx *ctx, agx_block *start_block,
                    agx_index node)
{
   struct repair_block *rb = repair_block(ctx, start_block);

   /* Local value numbering */
   assert(node.type == AGX_INDEX_NORMAL);
   agx_index *local = def_map_search(&rb->defs, node.value);
   if (local) {
      assert(!agx_is_null(*local));
      return *local;
   }

   agx_block *block = start_block;
   uint32_t steps = 0;
   bool used_idom_walk = false;

   if (ctx->use_idf && ctx->rpo_pos[block->index] != UINT32_MAX) {
      uint32_t vid = ctx->var_id[node.value];
      assert(vid != UINT32_MAX);
      ensure_idf_computed(ctx, vid);

      if (ctx->idf_state[vid] != IDF_FALLBACK) {
         used_idom_walk = true;
         /* By dominance frontier closure, any block not in IDF(v) receives the
          * exact same reaching definition as the end of its immediate
          * dominator. */
         while (!in_idf(ctx, vid, block->index)) {
            uint32_t bidx = block->index;
            if (bidx == ctx->entry_idx)
               return agx_undef(node.size);
            uint32_t dom = ctx->idom[bidx];
            if (dom == UINT32_MAX || dom == bidx)
               return agx_undef(node.size);
            block = ctx->by_idx[dom];
            rb = repair_block(ctx, block);
            steps++;
            local = def_map_search(&rb->defs, node.value);
            if (local) {
               assert(!agx_is_null(*local));
               agx_index val = *local;
               cache_idom_walk(ctx, start_block, block, node.value, val, steps);
               return val;
            }
         }
      }
   }

   if (!used_idom_walk) {
      /* Iterative single-predecessor walk (small CFGs or fallback) */
      uint32_t max_steps = ctx->shader->num_blocks;
      while (!(block->loop_header && !rb->sealed) &&
             agx_num_predecessors(block) == 1) {
         if (steps >= max_steps) {
            assert(!"cycle in unreachable sealed single-predecessor blocks");
            return agx_undef(node.size);
         }
         block = *util_dynarray_element(&block->predecessors, agx_block *, 0);
         rb = repair_block(ctx, block);
         steps++;
         local = def_map_search(&rb->defs, node.value);
         if (local) {
            assert(!agx_is_null(*local));
            agx_index val = *local;
            cache_pred_walk(ctx, start_block, block, node.value, val, steps);
            return val;
         }
      }
   }

   /* Global value numbering: place a phi at block. An unreachable or
    * predecessor-less block has no incoming value (matches legacy 0-src phi). */
   unsigned nr_preds = agx_num_predecessors(block);
   if (nr_preds == 0)
      return agx_undef(node.size);

   agx_index val = agx_temp_like(ctx->shader, node);
   agx_builder b = agx_init_builder(ctx->shader, agx_before_block(block));
   agx_instr *phi = agx_phi_to(&b, val, nr_preds);
   phi->shadow = true;
   if (ctx->in_phi_fixup)
      ctx->created_phi_in_fixup = true;

   /* Loop headers are not in the "sealedBlock" set in the paper. To
    * handle, we insert an incomplete phi to be filled in after the rest of
    * the loop is processed.
    */
   if (block->loop_header && !rb->sealed) {
      /* Stash the variable in for an intrusive incompletePhis map */
      phi->imm = node.value + 1;
      record_write(ctx, block, node.value, val);
   } else {
      /* Insert phi first to break cycles, then queue operand resolution */
      record_write(ctx, block, node.value, val);
      pending_phi_push(ctx, block, phi);
   }

   if (block != start_block) {
      if (used_idom_walk)
         cache_idom_walk(ctx, start_block, block, node.value, val, steps);
      else
         cache_pred_walk(ctx, start_block, block, node.value, val, steps);
   }

   assert(!agx_is_null(val));
   return val;
}

static void
drain_pending_phis(struct repair_ctx *ctx, agx_index node)
{
   struct pending_phi pp;
   while (pending_phi_pop(ctx, &pp)) {
      unsigned nr_preds = agx_num_predecessors(pp.block);
      for (unsigned s = 0; s < nr_preds; ++s) {
         agx_block *pred =
            *util_dynarray_element(&pp.block->predecessors, agx_block *, s);
         pp.phi->src[s] = resolve_block_value(ctx, pred, node);
      }
   }
}

static agx_index
resolve_read(struct repair_ctx *ctx, agx_block *block, agx_index node)
{
   /* A use's modifiers are not part of the variable being reconstructed.
    * agx_replace_src() preserves them on that use. Carrying them into a new
    * phi would modify its destination and every incoming value, corrupting
    * unrelated uses (including integer loop counters after spilling). */
   node.abs = false;
   node.neg = false;

   agx_index val = resolve_block_value(ctx, block, node);
   drain_pending_phis(ctx, node);
   return val;
}

static void
add_phi_operands(struct repair_ctx *ctx, agx_block *block, agx_instr *phi,
                 agx_index node)
{
   node.abs = false;
   node.neg = false;

   pending_phi_push(ctx, block, phi);
   drain_pending_phis(ctx, node);
}

static void
seal_block(struct repair_ctx *ctx, agx_block *block)
{
   agx_foreach_phi_in_block(block, phi) {
      /* We use phi->imm as a sideband to pass the variable name. */
      if (phi->imm) {
         agx_index var = agx_get_vec_index(phi->imm - 1, phi->dest[0].size,
                                           agx_channels(phi->dest[0]));
         var.memory = phi->dest[0].memory;
         add_phi_operands(ctx, block, phi, var);
         phi->imm = 0;
      }
   }

   repair_block(ctx, block)->sealed = true;
}

static void
seal_loop_headers(struct repair_ctx *ctx, struct agx_block *exit)
{
   agx_foreach_successor(exit, succ) {
      /* Only loop headers need to be sealed late */
      if (!succ->loop_header)
         continue;

      /* Check if all predecessors have been processed */
      bool any_unprocessed = false;

      agx_foreach_predecessor(succ, P) {
         if ((*P)->index > exit->index) {
            any_unprocessed = true;
            break;
         }
      }

      /* Seal once all predecessors are processed */
      if (!any_unprocessed)
         seal_block(ctx, succ);
   }
}

/* What a value stands for once the trivial phis removed so far are gone. */
static agx_index
resolve_trivial_phis(const agx_index *remap, agx_index x)
{
   while (!agx_is_null(remap[x.value]))
      x = remap[x.value];
   return x;
}

static void
agx_opt_trivial_phi(agx_context *ctx)
{
   if (!ctx->alloc || list_is_singular(&ctx->blocks))
      return;

   bool has_phi = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, phi) {
         has_phi = true;
         break;
      }
      if (has_phi)
         break;
   }
   if (!has_phi)
      return;

   agx_index stack_remap[256];
   agx_index *remap = ctx->alloc <= ARRAY_SIZE(stack_remap)
                         ? stack_remap
                         : calloc(ctx->alloc, sizeof(*remap));
   if (!remap)
      return;
   if (remap == stack_remap)
      memset(stack_remap, 0, ctx->alloc * sizeof(*remap));
   bool removed = false;

   /* Removing a trivial phi never makes another phi non-trivial, so resolve
    * the removed ones as they go and sweep the phis until none is removed,
    * then rewrite the program's sources once. Rewriting them after every
    * sweep made a chain of trivial phis cost a pass over the whole program
    * per phi in it. */
   for (;;) {
      bool progress = false;

      agx_foreach_block(ctx, block) {
         agx_foreach_phi_in_block_safe(block, phi) {
            agx_index same = agx_null();
            bool all_same = true;

            agx_foreach_src(phi, s) {
               /* Only optimize trivial phis with normal sources. It is possible
                * to optimize something like `phi #0, #0` but...
                *
                * 1. It would inadvently propagate constants which may be
                * invalid. Copyprop knows the rules for this, but we don't here.
                *
                * 2. These trivial phis should be optimized at the NIR level.
                * This pass is just to clean up spilling.
                *
                * So skip them for correctness in case NIR misses something
                * (which can happen depending on pass order).
                *
                * ---
                *
                * TODO: Handle cycles faster.
                */
               if (phi->src[s].type != AGX_INDEX_NORMAL ||
                   phi->src[s].memory != phi->dest[0].memory) {
                  all_same = false;
                  break;
               }

               agx_index src = resolve_trivial_phis(remap, phi->src[s]);

               /* Same value or self-reference */
               if (agx_is_equiv(src, same) || agx_is_equiv(src, phi->dest[0]))
                  continue;

               if (!agx_is_null(same)) {
                  all_same = false;
                  break;
               }

               same = src;
            }

            if (all_same) {
               remap[phi->dest[0].value] = same;
               agx_remove_instruction(phi);
               progress = true;
               removed = true;
            }
         }
      }

      if (!progress)
         break;
   }

   if (removed) {
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_src(I, s) {
            if (!agx_is_null(remap[I->src[s].value])) {
               agx_replace_src(I, s,
                               resolve_trivial_phis(remap, I->src[s]));
            }
         }
      }
   }

   if (remap != stack_remap)
      free(remap);
}

void
agx_repair_ssa_with_idf_threshold(agx_context *ctx, unsigned idf_threshold)
{
   unsigned n = ctx->alloc;
   if (!n)
      return;

   uint8_t stack_def_count[1024];
   uint8_t *def_count = n <= ARRAY_SIZE(stack_def_count)
                           ? stack_def_count
                           : calloc(n, sizeof(*def_count));
   if (def_count == stack_def_count)
      memset(stack_def_count, 0, n * sizeof(*def_count));
   bool any_multi_def = false;

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            unsigned handle = I->dest[d].value;
            assert(handle < n);
            if (def_count[handle] < 2 && ++def_count[handle] == 2)
               any_multi_def = true;
         }
      }
   }

   if (!any_multi_def) {
      if (def_count != stack_def_count)
         free(def_count);
      if (!list_is_singular(&ctx->blocks)) {
         agx_foreach_block(ctx, block) {
            agx_foreach_phi_in_block(block, phi) {
               phi->dest[0].kill = false;
               agx_foreach_src(phi, s) {
                  phi->src[s].kill = false;
               }
            }
         }
         agx_opt_trivial_phi(ctx);
      }
      agx_reindex_ssa(ctx);
      return;
   }

   struct repair_block stack_blocks[64];
   struct repair_block *blocks =
      ctx->num_blocks <= ARRAY_SIZE(stack_blocks)
         ? stack_blocks
         : calloc(ctx->num_blocks, sizeof(*blocks));
   if (blocks == stack_blocks)
      memset(stack_blocks, 0, ctx->num_blocks * sizeof(*blocks));

   struct repair_ctx rctx = {
      .shader = ctx,
      .n = n,
      .blocks = blocks,
      .pending_phis = UTIL_DYNARRAY_INIT,
      .df_edges = UTIL_DYNARRAY_INIT,
      .def_nodes = UTIL_DYNARRAY_INIT,
      .idf_worklist = UTIL_DYNARRAY_INIT,
   };

   repair_ctx_init_idf(&rctx, def_count, idf_threshold);

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         /* Repair SSA for the instruction */
         if (I->op != AGX_OPCODE_PHI) {
            agx_foreach_ssa_src(I, s) {
               assert(I->src[s].value < n);
               if (def_count[I->src[s].value] > 1)
                  agx_replace_src(I, s, resolve_read(&rctx, block, I->src[s]));
            }
         }

         agx_foreach_ssa_dest(I, d) {
            unsigned handle = I->dest[d].value;

            /* Skip phis that we just created when processing loops */
            if (handle >= n) {
               assert(I->op == AGX_OPCODE_PHI);
               continue;
            }

            if (def_count[handle] <= 1)
               continue;

            I->dest[d] =
               agx_replace_index(I->dest[d], agx_temp_like(ctx, I->dest[d]));

            record_write(&rctx, block, handle, I->dest[d]);
         }
      }

      seal_loop_headers(&rctx, block);
   }

   rctx.in_phi_fixup = true;
   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, phi) {
         /* The kill bit is invalid (and meaningless) for phis. Liveness
          * analysis does not produce it. However, we're ingesting broken SSA
          * where we can have random kill bits set on phis. Strip them as part
          * of the SSA repair.
          *
          * The register allocator depends on this for correctness.
          */
         phi->dest[0].kill = false;

         agx_foreach_src(phi, s) {
            phi->src[s].kill = false;
         }

         /* Skip the phis that we just created */
         if (phi->shadow) {
            phi->shadow = false;
            continue;
         }

         agx_foreach_ssa_src(phi, s) {
            /* Phis (uniquely) read their sources in their corresponding
             * predecessors, so chain through for that.
             */
            assert(phi->src[s].value < n);
            if (def_count[phi->src[s].value] <= 1)
               continue;

            agx_block *read_block =
               *util_dynarray_element(&block->predecessors, agx_block *, s);

            agx_replace_src(phi, s,
                            resolve_read(&rctx, read_block, phi->src[s]));
         }
      }
   }

   if (rctx.created_phi_in_fixup) {
      agx_foreach_block(ctx, block) {
         agx_foreach_phi_in_block(block, phi) {
            phi->shadow = false;
            phi->dest[0].kill = false;
            agx_foreach_src(phi, s)
               phi->src[s].kill = false;
         }
      }
   }

   repair_ctx_free_idf(&rctx);
   util_dynarray_fini(&rctx.pending_phis);

   for (unsigned i = 0; i < ctx->num_blocks; ++i)
      free(blocks[i].defs.entries);
   if (blocks != stack_blocks)
      free(blocks);
   if (def_count != stack_def_count)
      free(def_count);

   agx_opt_trivial_phi(ctx);
   agx_reindex_ssa(ctx);
}

void
agx_repair_ssa(agx_context *ctx)
{
   agx_repair_ssa_with_idf_threshold(ctx, AGX_REPAIR_SSA_IDF_THRESHOLD);
}
