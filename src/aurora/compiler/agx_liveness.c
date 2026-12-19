/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2019-2020 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "c11/threads.h"
#include "util/sparse_bitset.h"
#include "util/u_endian.h"
#include "agx_compiler.h"

/* Liveness analysis is a backwards-may dataflow analysis pass. Within a block,
 * we compute live_out from live_in. The intrablock pass is linear-time. It
 * returns whether progress was made. */

/* live_in[s] = GEN[s] + (live_out[s] - KILL[s]) */

void
agx_liveness_ins_update(struct u_sparse_bitset *live, agx_instr *I)
{
   agx_foreach_ssa_dest(I, d)
      u_sparse_bitset_clear(live, I->dest[d].value);

   agx_foreach_ssa_src(I, s) {
      /* If the source is not live after this instruction, but becomes live
       * at this instruction, this is the use that kills the source
       */
      I->src[s].kill = !u_sparse_bitset_test(live, I->src[s].value);
      u_sparse_bitset_set(live, I->src[s].value);
   }
}

static inline void
liveness_ins_update_dense(BITSET_WORD *live, agx_instr *I)
{
   agx_foreach_ssa_dest(I, d)
      BITSET_CLEAR(live, I->dest[d].value);

   agx_foreach_ssa_src(I, s) {
      /* If the source is not live after this instruction, but becomes live
       * at this instruction, this is the use that kills the source
       */
      const unsigned v = I->src[s].value;
      I->src[s].kill = !BITSET_TEST(live, v);
      BITSET_SET(live, v);
   }
}

/* Operand lists per SSA value, built by counting sort. */
struct value_lists {
   uint32_t *off; /* [alloc + 1] */
   uint32_t *blk;
};

static bool
value_lists_build(struct value_lists *l, const struct util_dynarray *pairs,
                  unsigned alloc)
{
   const unsigned n = util_dynarray_num_elements(pairs, uint32_t) / 2;
   const uint32_t *p = pairs->data;
   l->off = calloc(alloc + 1, sizeof(uint32_t));
   l->blk = malloc(MAX2(n, 1) * sizeof(uint32_t));
   uint32_t *fill = malloc((alloc + 1) * sizeof(uint32_t));
   if (!l->off || !l->blk || !fill) {
      free(fill);
      return false;
   }
   for (unsigned i = 0; i < n; ++i)
      l->off[p[2 * i] + 1]++;
   for (unsigned v = 0; v < alloc; ++v)
      l->off[v + 1] += l->off[v];
   memcpy(fill, l->off, (alloc + 1) * sizeof(uint32_t));
   for (unsigned i = 0; i < n; ++i)
      l->blk[fill[p[2 * i]]++] = p[2 * i + 1];
   free(fill);
   return true;
}

/* The nodes of the live sets being replaced, kept for the same block's new
 * sets: block b's are nodes[next[b]] up to nodes[end[b]]. Each stays a ralloc
 * child of its block. */
struct node_pool {
   struct util_dynarray nodes;
   uint32_t *next, *end;
};

static bool
node_pool_take(struct node_pool *pool, unsigned b, struct u_sparse_bitset *s,
               agx_block *block, unsigned capacity)
{
   if (!_u_sparse_bitset_is_small(s) && s->mem_ctx == block) {
      /* Don't publish a partial range. Until the whole tree is detached,
       * its nodes still belong to the live set and the fallback frees them. */
      rb_tree_foreach(struct u_sparse_bitset_node, node, &s->tree, node) {
         struct u_sparse_bitset_node **slot =
            util_dynarray_grow(&pool->nodes, struct u_sparse_bitset_node *, 1);
         if (unlikely(!slot))
            return false;
         *slot = node;
      }
   } else {
      u_sparse_bitset_free(s);
   }
   u_sparse_bitset_init(s, capacity, block);
   pool->end[b] =
      util_dynarray_num_elements(&pool->nodes, struct u_sparse_bitset_node *);
   return true;
}

/* Sets bit v of block b's sparse set s, which only ever receives increasing
 * bits: the last node takes it unless v starts a new one, which is then the
 * largest and cannot exist yet. */
static inline bool
set_increasing(struct u_sparse_bitset *s, struct u_sparse_bitset_node **last,
               unsigned v, struct node_pool *pool, unsigned b)
{
   const unsigned offset = v & U_SPARSE_BITSET_OFFSET_MASK;
   if (unlikely(!*last || (*last)->offset != offset)) {
      struct u_sparse_bitset_node *node;
      if (pool->next[b] < pool->end[b]) {
         node = *util_dynarray_element(&pool->nodes,
                                       struct u_sparse_bitset_node *,
                                       pool->next[b]++);
         memset(node->vals, 0, sizeof(node->vals));
      } else {
         node = rzalloc(s->mem_ctx, struct u_sparse_bitset_node);
         if (unlikely(!node))
            return false;
      }
      node->offset = offset;
      rb_tree_insert(&s->tree, &node->node, _u_sparse_bitset_node_compare);
      *last = node;
   }
   BITSET_SET((*last)->vals, v & U_SPARSE_BITSET_BIT_INDEX_MASK);
   return true;
}

static inline bool
push_u32(struct util_dynarray *array, uint32_t value)
{
   uint32_t *slot = util_dynarray_grow(array, uint32_t, 1);
   if (unlikely(!slot))
      return false;
   *slot = value;
   return true;
}

static inline bool
push_pair(struct util_dynarray *array, uint32_t value, uint32_t block)
{
   uint32_t *pair = util_dynarray_grow(array, uint32_t, 2);
   if (unlikely(!pair))
      return false;
   pair[0] = value;
   pair[1] = block;
   return true;
}

/* Large CFGs (blocks x SSA words past the dense slab cap): solve the same
 * equations as the dense path, live_in = gen + (live_out - kill) and
 * live_out(P) += live_in(B) - phi defs(B) + phi sources(B, P), one value at
 * a time by walking backwards from its uses until its kills (path
 * exploration). Taking the values in increasing order makes membership a
 * per-block stamp and lets each live set grow at its last node, so the cost
 * follows the size of the live sets instead of blocks x SSA values per
 * worklist visit (the sparse loop below rebuilds a dense copy of the whole
 * SSA space each time it visits a block, and larp's big compute shaders run
 * ~15k blocks of a few instructions each).
 */
static bool
agx_compute_liveness_paths(agx_context *ctx)
{
   const unsigned nb = ctx->num_blocks, alloc = ctx->alloc;
   enum { NONE, GEN, KILL } *state = calloc(alloc, sizeof(*state));
   agx_block **by_index = calloc(nb, sizeof(agx_block *));
   struct u_sparse_bitset_node **last_in = calloc(nb, sizeof(void *));
   struct u_sparse_bitset_node **last_out = calloc(nb, sizeof(void *));
   /* Per block, v + 1 when the value being solved is in its live-in or
    * live-out set, killed by it, or one of its phis. */
   struct {
      uint32_t in, out, kill, phi;
   } *stamp_of = calloc(nb, sizeof(*stamp_of));
   /* Predecessor indices, flat: those of block b at pred_blk[pred_off[b]]. */
   uint32_t *pred_off = calloc(nb + 1, sizeof(uint32_t));
   uint32_t *pred_blk = NULL;
   /* (value, block) pairs: gen, kill, phi def, and phi source edges (the
    * predecessor whose live_out gets the value). */
   struct util_dynarray pairs[4] = {UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT,
                                    UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT};
   struct value_lists lists[4] = {{0}};
   struct util_dynarray touched = UTIL_DYNARRAY_INIT;
   struct util_dynarray stack = UTIL_DYNARRAY_INIT;
   struct node_pool pool = {
      .nodes = UTIL_DYNARRAY_INIT,
      .next = calloc(nb, sizeof(uint32_t)),
      .end = calloc(nb, sizeof(uint32_t)),
   };
   bool ok = false;
   if (!state || !by_index || !last_in || !last_out || !stamp_of ||
       !pred_off || !pool.next || !pool.end)
      goto out;

   agx_foreach_block(ctx, block) {
      pred_off[block->index + 1] =
         util_dynarray_num_elements(&block->predecessors, agx_block *);
   }
   for (unsigned b = 0; b < nb; ++b)
      pred_off[b + 1] += pred_off[b];
   pred_blk = malloc(MAX2(pred_off[nb], 1) * sizeof(uint32_t));
   if (!pred_blk)
      goto out;
   agx_foreach_block(ctx, block) {
      uint32_t *p = pred_blk + pred_off[block->index];
      agx_foreach_predecessor(block, pred)
         *(p++) = (*pred)->index;
   }

   /* Per block: gen and kill from the same backwards walk as the dense path's
    * gen/kill, phi defs, and phi sources per incoming edge. */
   agx_foreach_block(ctx, block) {
      const unsigned b = block->index;
      by_index[b] = block;
      pool.next[b] = util_dynarray_num_elements(&pool.nodes,
                                                struct u_sparse_bitset_node *);
      if (!node_pool_take(&pool, b, &block->live_in, block, alloc) ||
          !node_pool_take(&pool, b, &block->live_out, block, alloc))
         goto out;

      agx_foreach_instr_in_block_rev(block, I) {
         if (I->op == AGX_OPCODE_PHI)
            continue;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (state[v] == NONE && !push_u32(&touched, v))
               goto out;
            state[v] = KILL;
         }
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (state[v] == NONE && !push_u32(&touched, v))
               goto out;
            state[v] = GEN;
         }
      }
      util_dynarray_foreach(&touched, uint32_t, v) {
         if (!push_pair(&pairs[state[*v] == GEN ? 0 : 1], *v, b))
            goto out;
         state[*v] = NONE;
      }
      util_dynarray_clear(&touched);

      agx_foreach_phi_in_block(block, phi) {
         assert(phi->dest[0].type == AGX_INDEX_NORMAL);
         if (!push_pair(&pairs[2], phi->dest[0].value, b))
            goto out;
      }

      unsigned pred_idx = 0;
      agx_foreach_predecessor(block, pred) {
         agx_foreach_phi_in_block(block, phi) {
            agx_index operand = phi->src[pred_idx];
            if (operand.type == AGX_INDEX_NORMAL) {
               if (!push_pair(&pairs[3], operand.value, (*pred)->index))
                  goto out;
               phi->src[pred_idx].kill = false;
            }
         }
         pred_idx++;
      }
   }

   for (unsigned l = 0; l < 4; ++l) {
      if (!value_lists_build(&lists[l], &pairs[l], alloc))
         goto out;
   }

   /* Stack entries: block index * 2 + (1 for a live_out request, 0 for a
    * live_in request). */
   for (unsigned v = 0; v < alloc; ++v) {
      const uint32_t stamp = v + 1;
      for (uint32_t e = lists[1].off[v]; e < lists[1].off[v + 1]; ++e)
         stamp_of[lists[1].blk[e]].kill = stamp;
      for (uint32_t e = lists[2].off[v]; e < lists[2].off[v + 1]; ++e)
         stamp_of[lists[2].blk[e]].phi = stamp;
      for (uint32_t e = lists[0].off[v]; e < lists[0].off[v + 1]; ++e) {
         if (!push_u32(&stack, lists[0].blk[e] * 2))
            goto out;
      }
      for (uint32_t e = lists[3].off[v]; e < lists[3].off[v + 1]; ++e) {
         if (!push_u32(&stack, lists[3].blk[e] * 2 + 1))
            goto out;
      }

      while (util_dynarray_num_elements(&stack, uint32_t)) {
         const uint32_t ent = util_dynarray_pop(&stack, uint32_t);
         const unsigned b = ent >> 1;

         if (ent & 1) {
            if (stamp_of[b].out == stamp)
               continue;
            stamp_of[b].out = stamp;
            if (!set_increasing(&by_index[b]->live_out, &last_out[b], v,
                                &pool, b))
               goto out;
            if (stamp_of[b].kill == stamp)
               continue;
         }

         if (stamp_of[b].in == stamp)
            continue;
         stamp_of[b].in = stamp;
         if (!set_increasing(&by_index[b]->live_in, &last_in[b], v, &pool, b))
            goto out;
         if (stamp_of[b].phi == stamp)
            continue;
         for (uint32_t e = pred_off[b]; e < pred_off[b + 1]; ++e) {
            if (!push_u32(&stack, pred_blk[e] * 2 + 1))
               goto out;
         }
      }
   }

   /* Mark the last uses: the dense path's backwards walk from live_out, with
    * the values this block touched tracked locally. */
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block_rev(block, I) {
         if (I->op == AGX_OPCODE_PHI)
            continue;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (state[v] == NONE && !push_u32(&touched, v))
               goto out;
            state[v] = KILL;
         }
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            const bool live = state[v] == NONE
                                 ? u_sparse_bitset_test(&block->live_out, v)
                                 : state[v] == GEN;
            I->src[s].kill = !live;
            if (state[v] == NONE && !push_u32(&touched, v))
               goto out;
            state[v] = GEN;
         }
      }
      util_dynarray_foreach(&touched, uint32_t, v)
         state[*v] = NONE;
      util_dynarray_clear(&touched);
   }

   ok = true;

out:
   /* Nodes the new sets did not need. Taking stops at a block on failure,
    * so only blocks with a range hold any. */
   if (pool.next && pool.end) {
      for (unsigned b = 0; b < nb; ++b) {
         for (uint32_t i = pool.next[b]; i < pool.end[b]; ++i)
            ralloc_free(*util_dynarray_element(
               &pool.nodes, struct u_sparse_bitset_node *, i));
      }
   }
   util_dynarray_fini(&pool.nodes);
   free(pool.end);
   free(pool.next);
   for (unsigned l = 0; l < 4; ++l) {
      free(lists[l].off);
      free(lists[l].blk);
      util_dynarray_fini(&pairs[l]);
   }
   util_dynarray_fini(&stack);
   util_dynarray_fini(&touched);
   free(pred_blk);
   free(pred_off);
   free(stamp_of);
   free(last_out);
   free(last_in);
   free(by_index);
   free(state);
   return ok;
}

struct agx_liveness_tls {
   uint64_t *slab;
   size_t slab_cap;
};

static tss_t agx_liveness_tls_key;
static once_flag agx_liveness_tls_once = ONCE_FLAG_INIT;
static bool agx_liveness_tls_key_valid;
static _Thread_local struct agx_liveness_tls *agx_liveness_tls_ptr;

static void
agx_liveness_tls_dtor(void *ptr)
{
   struct agx_liveness_tls *tls = ptr;
   agx_liveness_tls_ptr = NULL;
   if (tls) {
      free(tls->slab);
      free(tls);
   }
}

static void
agx_liveness_tls_key_init(void)
{
   agx_liveness_tls_key_valid =
      tss_create(&agx_liveness_tls_key, agx_liveness_tls_dtor) == thrd_success;
}

/* Cap the reusable per-thread dense-liveness slab at 256 KiB (32768 x 64-bit
 * words). Typical and medium-large shaders (e.g. up to ~128 blocks x 4096 SSAs)
 * stay zero-alloc in TLS, while rare uber-shaders needing up to 16 MiB fall
 * back to an ephemeral calloc()/free() slab so physical pages are returned to
 * the OS immediately instead of pinning 16-32 MiB on every compile thread for
 * the process lifetime. */
#define AGX_LIVENESS_TLS_MAX_WORDS64 (32u * 1024u)

size_t
agx_liveness_tls_slab_bytes(void)
{
   const struct agx_liveness_tls *tls = agx_liveness_tls_ptr;
   return tls ? tls->slab_cap * sizeof(uint64_t) : 0;
}

static uint64_t *
agx_liveness_tls_acquire_slab(size_t need_words64)
{
   if (need_words64 > AGX_LIVENESS_TLS_MAX_WORDS64)
      return NULL;

   struct agx_liveness_tls *tls = agx_liveness_tls_ptr;
   if (!tls) {
      call_once(&agx_liveness_tls_once, agx_liveness_tls_key_init);
      if (!agx_liveness_tls_key_valid)
         return NULL;
      tls = tss_get(agx_liveness_tls_key);
      if (!tls) {
         tls = calloc(1, sizeof(*tls));
         if (!tls)
            return NULL;
         if (tss_set(agx_liveness_tls_key, tls) != thrd_success) {
            free(tls);
            return NULL;
         }
      }
      agx_liveness_tls_ptr = tls;
   }

   if (need_words64 > tls->slab_cap) {
      size_t new_cap = MIN2(MAX2(need_words64, tls->slab_cap * 2),
                            (size_t)AGX_LIVENESS_TLS_MAX_WORDS64);
      uint64_t *new_slab = calloc(new_cap, sizeof(uint64_t));
      if (!new_slab)
         return NULL;
      free(tls->slab);
      tls->slab = new_slab;
      tls->slab_cap = new_cap;
   }

   return tls->slab;
}

static inline void
liveness_bit_set64(uint64_t *bits, unsigned v)
{
   bits[v >> 6] |= UINT64_C(1) << (v & 63u);
}

static inline void
liveness_bit_clear64(uint64_t *bits, unsigned v)
{
   bits[v >> 6] &= ~(UINT64_C(1) << (v & 63u));
}

static inline bool
liveness_bit_test64(const uint64_t *bits, unsigned v)
{
   return (bits[v >> 6] & (UINT64_C(1) << (v & 63u))) != 0;
}

static void
liveness_recycle_nodes(struct u_sparse_bitset *s, agx_block *block,
                       struct u_sparse_bitset_node **pool, unsigned *pool_count,
                       unsigned pool_cap)
{
   if (!_u_sparse_bitset_is_small(s) && s->mem_ctx == block) {
      rb_tree_foreach_safe(struct u_sparse_bitset_node, node, &s->tree, node) {
         if (*pool_count < pool_cap) {
            pool[(*pool_count)++] = node;
         } else {
            rb_tree_remove(&s->tree, &node->node);
            ralloc_free(node);
         }
      }
      rb_tree_init(&s->tree);
   } else {
      u_sparse_bitset_free(s);
   }
   u_sparse_bitset_init(s, 0, block);
}

static void
liveness_from_dense64_range(struct u_sparse_bitset *s, const uint64_t *src,
                            unsigned wlo, unsigned whi, unsigned words64,
                            struct u_sparse_bitset_node **pool,
                            unsigned *pool_count)
{
   if (wlo >= whi)
      return;

   static_assert(U_SPARSE_BITSET_BITS_PER_NODE == 1024, "16 uint64_t per node");
   static_assert(sizeof(BITSET_WORD) == 4, "32-bit BITSET_WORD");

   const unsigned first_chunk = wlo >> 4;
   const unsigned last_chunk = (whi - 1) >> 4;
   for (unsigned c = first_chunk; c <= last_chunk; ++c) {
      const unsigned base = c << 4;
      const unsigned count = MIN2(16u, words64 - base);
      uint64_t any = 0;
      for (unsigned i = 0; i < count; ++i)
         any |= src[base + i];
      if (!any)
         continue;

      struct u_sparse_bitset_node *node;
      if (*pool_count > 0)
         node = pool[--(*pool_count)];
      else
         node = ralloc(s->mem_ctx, struct u_sparse_bitset_node);

      node->offset = c << U_SPARSE_BITSET_LOG2_BITS_PER_NODE;
#if UTIL_ARCH_LITTLE_ENDIAN
      memcpy(node->vals, &src[base], count * sizeof(uint64_t));
      if (count < 16u)
         memset((uint8_t *)node->vals + count * sizeof(uint64_t), 0,
                (16u - count) * sizeof(uint64_t));
#else
      memset(node->vals, 0, sizeof(node->vals));
      for (unsigned i = 0; i < count; ++i) {
         node->vals[2 * i] = (uint32_t)src[base + i];
         node->vals[2 * i + 1] = (uint32_t)(src[base + i] >> 32);
      }
#endif
      rb_tree_insert(&s->tree, &node->node, _u_sparse_bitset_node_compare);
   }
}

/* Globally, liveness analysis uses a fixed-point algorithm based on a
 * worklist. We initialize a work list with the exit block. We iterate the work
 * list to compute live_in from live_out for each block on the work list,
 * adding the predecessors of the block to the work list if we made progress.
 */

void
agx_compute_liveness(agx_context *ctx)
{
   /* Fast path for single-block shaders without self-loops: one dense
    * backwards pass with no worklist or sparse bitset churn.
    */
   if (list_is_singular(&ctx->blocks)) {
      agx_block *blk = list_first_entry(&ctx->blocks, agx_block, link);
      if (util_dynarray_num_elements(&blk->predecessors, agx_block *) == 0) {
         BITSET_DECLARE(stack_live, 4096);
         BITSET_WORD *dense_live =
            ctx->alloc <= 4096 ? stack_live : BITSET_CALLOC(ctx->alloc);

         u_sparse_bitset_free(&blk->live_in);
         u_sparse_bitset_free(&blk->live_out);
         u_sparse_bitset_init(&blk->live_in, ctx->alloc, blk);
         u_sparse_bitset_init(&blk->live_out, ctx->alloc, blk);

         if (dense_live == stack_live)
            memset(stack_live, 0, BITSET_BYTES(ctx->alloc));

         agx_foreach_instr_in_block_rev(blk, I) {
            if (I->op != AGX_OPCODE_PHI)
               liveness_ins_update_dense(dense_live, I);
         }

         u_sparse_bitset_from_dense(&blk->live_in, dense_live, ctx->alloc);

         if (dense_live != stack_live)
            free(dense_live);
         return;
      }
   }

   /* Fast path when the dense block x SSA bitset slab stays bounded (~16 MiB
    * at the 1048576 32-bit-word cap): precompute per-block gen/kill once, solve
    * the fixed-point with branchless 64-bit word ops over a reusable TLS slab,
    * then run a single final backwards pass per block to mark src.kill and
    * populate sparse live sets in 1024-bit chunks with node reuse.
    */
   const unsigned words = BITSET_WORDS(ctx->alloc);
   const unsigned words64 = DIV_ROUND_UP(ctx->alloc, 64u);
   if (ctx->num_blocks > 0 && ctx->alloc > 0) {
      bool valid_indices = true;
      bool stack_seen[64];
      bool *seen = ctx->num_blocks <= ARRAY_SIZE(stack_seen)
                      ? stack_seen
                      : calloc(ctx->num_blocks, sizeof(bool));
      if (seen == stack_seen)
         memset(stack_seen, 0, ctx->num_blocks * sizeof(bool));
      if (seen) {
         agx_foreach_block(ctx, block) {
            if (block->index >= ctx->num_blocks || seen[block->index]) {
               valid_indices = false;
               break;
            }
            seen[block->index] = true;
         }
         if (seen != stack_seen)
            free(seen);
      } else {
         valid_indices = false;
      }

      if (valid_indices &&
          (uint64_t)ctx->num_blocks * words > 1048576) {
         if (agx_compute_liveness_paths(ctx))
            return;
         valid_indices = false;
      }

      if (valid_indices) {
         const size_t total64 = (size_t)ctx->num_blocks * words64;
         const size_t slab_words64 = 4 * total64 + words64;
         enum {
            BLOCK_HAS_PHI = 1 << 0,
            BLOCK_VISITED = 1 << 1,
         };
         uint64_t stack_slab[2048];
         uint8_t stack_flags[64];
         bool slab_is_tls = false;
         bool slab_is_heap = false;
         uint64_t *slab = NULL;
         if (slab_words64 <= ARRAY_SIZE(stack_slab)) {
            slab = stack_slab;
            memset(stack_slab, 0, slab_words64 * sizeof(uint64_t));
         } else {
            slab = agx_liveness_tls_acquire_slab(slab_words64);
            if (slab) {
               slab_is_tls = true;
            } else {
               slab = calloc(slab_words64, sizeof(uint64_t));
               slab_is_heap = slab != NULL;
            }
         }
         uint8_t *block_flags = ctx->num_blocks <= ARRAY_SIZE(stack_flags)
                                   ? stack_flags
                                   : calloc(ctx->num_blocks, sizeof(uint8_t));
         if (block_flags == stack_flags)
            memset(stack_flags, 0, ctx->num_blocks * sizeof(uint8_t));
         if (slab && block_flags) {
            uint64_t *gen = slab;
            uint64_t *kill = gen + total64;
            uint64_t *live_in = kill + total64;
            uint64_t *live_out = live_in + total64;
            uint64_t *tmp = live_out + total64;

            const unsigned wl_cap = ctx->num_blocks;
            agx_block *stack_wl_entries[128];
            BITSET_DECLARE(stack_wl_present, 128);
            uint32_t stack_bounds[128 * 8];
            agx_block **wl_entries =
               wl_cap <= ARRAY_SIZE(stack_wl_entries)
                  ? stack_wl_entries
                  : malloc(wl_cap * sizeof(agx_block *));
            BITSET_WORD *wl_present =
               wl_cap <= 128 ? stack_wl_present : BITSET_CALLOC(wl_cap);
            uint32_t *bounds =
               wl_cap <= 128 ? stack_bounds
                             : malloc((size_t)wl_cap * 8 * sizeof(uint32_t));
            if (!wl_entries || !wl_present || !bounds) {
               if (bounds != stack_bounds)
                  free(bounds);
               if (wl_entries != stack_wl_entries)
                  free(wl_entries);
               if (wl_present != stack_wl_present)
                  free(wl_present);
               if (slab_is_heap)
                  free(slab);
               if (block_flags != stack_flags)
                  free(block_flags);
               goto slow_path;
            }
            if (wl_present == stack_wl_present)
               memset(stack_wl_present, 0, BITSET_BYTES(wl_cap));
            uint32_t *gen_min = bounds;
            uint32_t *gen_max = gen_min + wl_cap;
            uint32_t *kill_min = gen_max + wl_cap;
            uint32_t *kill_max = kill_min + wl_cap;
            uint32_t *out_min = kill_max + wl_cap;
            uint32_t *out_max = out_min + wl_cap;
            uint32_t *in_min = out_max + wl_cap;
            uint32_t *in_max = in_min + wl_cap;
            unsigned wl_count = 0, wl_start = 0;

            agx_foreach_block(ctx, block) {
               const unsigned b = block->index;
               uint64_t *gb = gen + (size_t)b * words64;
               uint64_t *kb = kill + (size_t)b * words64;
               unsigned gmin = words64, gmax = 0;
               unsigned kmin = words64, kmax = 0;

               agx_foreach_instr_in_block_rev(block, I) {
                  if (I->op == AGX_OPCODE_PHI) {
                     block_flags[b] |= BLOCK_HAS_PHI;
                     continue;
                  }
                  agx_foreach_ssa_dest(I, d) {
                     const unsigned v = I->dest[d].value;
                     const unsigned vw = v >> 6;
                     liveness_bit_clear64(gb, v);
                     liveness_bit_set64(kb, v);
                     if (vw < kmin)
                        kmin = vw;
                     if (vw + 1 > kmax)
                        kmax = vw + 1;
                  }
                  agx_foreach_ssa_src(I, s) {
                     const unsigned v = I->src[s].value;
                     const unsigned vw = v >> 6;
                     liveness_bit_set64(gb, v);
                     liveness_bit_clear64(kb, v);
                     if (vw < gmin)
                        gmin = vw;
                     if (vw + 1 > gmax)
                        gmax = vw + 1;
                  }
               }
               gen_min[b] = gmin;
               gen_max[b] = gmax;
               kill_min[b] = kmin;
               kill_max[b] = kmax;
               out_min[b] = words64;
               out_max[b] = 0;
               in_min[b] = words64;
               in_max[b] = 0;

               if (!BITSET_TEST(wl_present, b)) {
                  wl_start = (wl_start + wl_cap - 1) % wl_cap;
                  wl_entries[wl_start] = block;
                  wl_count++;
                  BITSET_SET(wl_present, b);
               }
            }

            while (wl_count > 0) {
               agx_block *blk = wl_entries[wl_start];
               wl_start = (wl_start + 1) % wl_cap;
               wl_count--;
               const unsigned b = blk->index;
               BITSET_CLEAR(wl_present, b);
               const uint64_t *gb = gen + (size_t)b * words64;
               const uint64_t *kb = kill + (size_t)b * words64;
               uint64_t *in_b = live_in + (size_t)b * words64;
               const uint64_t *out_b = live_out + (size_t)b * words64;

               bool in_changed = !(block_flags[b] & BLOCK_VISITED);
               block_flags[b] |= BLOCK_VISITED;
               const unsigned lo = MIN2(gen_min[b], out_min[b]);
               const unsigned hi = MAX2(gen_max[b], out_max[b]);

               if (lo < hi) {
                  uint64_t diff = 0;
                  for (unsigned w = lo; w < hi; ++w) {
                     const uint64_t nw = (out_b[w] & ~kb[w]) | gb[w];
                     diff |= nw ^ in_b[w];
                     in_b[w] = nw;
                  }
                  if (diff)
                     in_changed = true;
               }

               unsigned min_w = lo, max_w = hi;
               while (min_w < max_w && !in_b[min_w])
                  min_w++;
               while (max_w > min_w && !in_b[max_w - 1])
                  max_w--;
               if (min_w < max_w) {
                  in_min[b] = min_w;
                  in_max[b] = max_w;
               } else {
                  in_min[b] = words64;
                  in_max[b] = 0;
               }

               if (!in_changed)
                  continue;

               const bool has_phi = block_flags[b] & BLOCK_HAS_PHI;
               if (has_phi && min_w < max_w) {
                  memcpy(tmp + min_w, in_b + min_w,
                         (max_w - min_w) * sizeof(uint64_t));
                  agx_foreach_phi_in_block(blk, phi) {
                     assert(phi->dest[0].type == AGX_INDEX_NORMAL);
                     const unsigned v = phi->dest[0].value;
                     const unsigned vw = v >> 6;
                     if (vw >= min_w && vw < max_w)
                        liveness_bit_clear64(tmp, v);
                  }
               }

               const uint64_t *prop = has_phi ? tmp : in_b;
               agx_foreach_predecessor(blk, pred) {
                  const unsigned p = (*pred)->index;
                  uint64_t *out_p = live_out + (size_t)p * words64;
                  bool changed = false;

                  if (min_w < max_w) {
                     uint64_t diff = 0;
                     for (unsigned w = min_w; w < max_w; ++w) {
                        const uint64_t old = out_p[w];
                        const uint64_t nw = old | prop[w];
                        diff |= nw ^ old;
                        out_p[w] = nw;
                     }
                     if (diff) {
                        changed = true;
                        if (min_w < out_min[p])
                           out_min[p] = min_w;
                        if (max_w > out_max[p])
                           out_max[p] = max_w;
                     }
                  }

                  if (has_phi) {
                     unsigned pred_idx = agx_predecessor_index(blk, *pred);
                     agx_foreach_phi_in_block(blk, phi) {
                        agx_index operand = phi->src[pred_idx];
                        if (operand.type == AGX_INDEX_NORMAL) {
                           if (!liveness_bit_test64(out_p, operand.value)) {
                              liveness_bit_set64(out_p, operand.value);
                              const unsigned vw = operand.value >> 6;
                              if (vw < out_min[p])
                                 out_min[p] = vw;
                              if (vw + 1 > out_max[p])
                                 out_max[p] = vw + 1;
                              changed = true;
                           }
                           phi->src[pred_idx].kill = false;
                        }
                     }
                  }

                  if (changed && !BITSET_TEST(wl_present, p)) {
                     wl_entries[(wl_start + wl_count) % wl_cap] = *pred;
                     wl_count++;
                     BITSET_SET(wl_present, p);
                  }
               }
            }

            memset(tmp, 0, words64 * sizeof(uint64_t));
            struct u_sparse_bitset_node *node_pool[64];
            agx_foreach_block(ctx, block) {
               const unsigned b = block->index;
               const uint64_t *in_b = live_in + (size_t)b * words64;
               const uint64_t *out_b = live_out + (size_t)b * words64;
               const unsigned olo = out_min[b], ohi = out_max[b];
               const unsigned ilo = in_min[b], ihi = in_max[b];

               unsigned pool_count = 0;
               liveness_recycle_nodes(&block->live_in, block, node_pool,
                                      &pool_count, ARRAY_SIZE(node_pool));
               liveness_recycle_nodes(&block->live_out, block, node_pool,
                                      &pool_count, ARRAY_SIZE(node_pool));

               unsigned tlo = olo, thi = ohi;
               if (olo < ohi)
                  memcpy(tmp + olo, out_b + olo,
                         (ohi - olo) * sizeof(uint64_t));
               agx_foreach_instr_in_block_rev(block, I) {
                  if (I->op == AGX_OPCODE_PHI)
                     continue;
                  agx_foreach_ssa_dest(I, d) {
                     const unsigned v = I->dest[d].value;
                     liveness_bit_clear64(tmp, v);
                  }
                  agx_foreach_ssa_src(I, s) {
                     const unsigned v = I->src[s].value;
                     const unsigned vw = v >> 6;
                     I->src[s].kill = !liveness_bit_test64(tmp, v);
                     liveness_bit_set64(tmp, v);
                     if (vw < tlo)
                        tlo = vw;
                     if (vw + 1 > thi)
                        thi = vw + 1;
                  }
               }
               assert(memcmp(tmp, in_b, words64 * sizeof(uint64_t)) == 0);
               if (tlo < thi)
                  memset(tmp + tlo, 0, (thi - tlo) * sizeof(uint64_t));

               liveness_from_dense64_range(&block->live_in, in_b, ilo, ihi,
                                           words64, node_pool, &pool_count);
               liveness_from_dense64_range(&block->live_out, out_b, olo, ohi,
                                           words64, node_pool, &pool_count);
               for (unsigned i = 0; i < pool_count; ++i)
                  ralloc_free(node_pool[i]);
            }

            /* Restore the TLS slab's all-zero invariant by clearing only the
             * touched [min, max) slices per block (tmp is already zeroed). */
            if (slab_is_tls) {
               for (unsigned b = 0; b < wl_cap; ++b) {
                  if (gen_min[b] < gen_max[b])
                     memset(gen + (size_t)b * words64 + gen_min[b], 0,
                            (gen_max[b] - gen_min[b]) * sizeof(uint64_t));
                  if (kill_min[b] < kill_max[b])
                     memset(kill + (size_t)b * words64 + kill_min[b], 0,
                            (kill_max[b] - kill_min[b]) * sizeof(uint64_t));
                  if (in_min[b] < in_max[b])
                     memset(live_in + (size_t)b * words64 + in_min[b], 0,
                            (in_max[b] - in_min[b]) * sizeof(uint64_t));
                  if (out_min[b] < out_max[b])
                     memset(live_out + (size_t)b * words64 + out_min[b], 0,
                            (out_max[b] - out_min[b]) * sizeof(uint64_t));
               }
            }

            if (bounds != stack_bounds)
               free(bounds);
            if (wl_entries != stack_wl_entries)
               free(wl_entries);
            if (wl_present != stack_wl_present)
               free(wl_present);
            if (slab_is_heap)
               free(slab);
            if (block_flags != stack_flags)
               free(block_flags);
            return;
         }
         if (slab_is_heap)
            free(slab);
         if (block_flags != stack_flags)
            free(block_flags);
      }
   }

slow_path:;

   BITSET_DECLARE(stack_live, 4096);
   BITSET_WORD *dense_live =
      ctx->alloc <= 4096 ? stack_live : BITSET_CALLOC(ctx->alloc);

   u_worklist worklist;
   u_worklist_init(&worklist, ctx->num_blocks, NULL);

   /* Free any previous liveness, and allocate */
   agx_foreach_block(ctx, block) {
      u_sparse_bitset_free(&block->live_in);
      u_sparse_bitset_free(&block->live_out);

      u_sparse_bitset_init(&block->live_in, ctx->alloc, block);
      u_sparse_bitset_init(&block->live_out, ctx->alloc, block);

      agx_worklist_push_head(&worklist, block);
   }

   /* Iterate the work list */
   while (!u_worklist_is_empty(&worklist)) {
      /* Pop in reverse order since liveness is a backwards pass */
      agx_block *blk = agx_worklist_pop_head(&worklist);

      /* Update its liveness information using a dense bitset inside the block */
      memset(dense_live, 0, BITSET_BYTES(ctx->alloc));
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v)
         BITSET_SET(dense_live, v);

      agx_foreach_instr_in_block_rev(blk, I) {
         if (I->op != AGX_OPCODE_PHI)
            liveness_ins_update_dense(dense_live, I);
      }

      u_sparse_bitset_free(&blk->live_in);
      u_sparse_bitset_init(&blk->live_in, ctx->alloc, blk);
      u_sparse_bitset_from_dense(&blk->live_in, dense_live, ctx->alloc);

      bool has_phi = false;
      agx_foreach_phi_in_block(blk, phi) {
         has_phi = true;
         break;
      }

      /* Propagate the live in of the successor (blk) to the live out of
       * predecessors.
       *
       * Phi nodes are logically on the control flow edge and act in parallel.
       * To handle when propagating, we kill writes from phis and make live the
       * corresponding sources.
       */
      agx_foreach_predecessor(blk, pred) {
         if (!has_phi) {
            if (u_sparse_bitset_merge(&(*pred)->live_out, &blk->live_in))
               agx_worklist_push_tail(&worklist, *pred);
            continue;
         }

         struct u_sparse_bitset live;
         u_sparse_bitset_dup(&live, &blk->live_in);

         /* Kill write */
         agx_foreach_phi_in_block(blk, phi) {
            assert(phi->dest[0].type == AGX_INDEX_NORMAL);
            u_sparse_bitset_clear(&live, phi->dest[0].value);
         }

         /* Make live the corresponding source */
         unsigned pred_idx = agx_predecessor_index(blk, *pred);
         agx_foreach_phi_in_block(blk, phi) {
            agx_index operand = phi->src[pred_idx];
            if (operand.type == AGX_INDEX_NORMAL) {
               u_sparse_bitset_set(&live, operand.value);
               phi->src[pred_idx].kill = false;
            }
         }

         if (u_sparse_bitset_merge(&(*pred)->live_out, &live))
            agx_worklist_push_tail(&worklist, *pred);

         u_sparse_bitset_free(&live);
      }
   }

   u_worklist_fini(&worklist);
   if (dense_live != stack_live)
      free(dense_live);
}
