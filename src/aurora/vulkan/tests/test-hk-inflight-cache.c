/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Standalone unit tests for:
 *  1. agx_inflight_cache_core.h (reader-writer concurrency, parallel distinct
 *     misses, identical-key in-flight deduplication, compile failure wakeups,
 *     negative-cache sentinel deduplication, dual-lock BG/EOT DAG stress,
 *     and FS2CS writer-unlinked unlocked teardown stress).
 *  2. hk_fs2cs_key_core.h (canonical pre-fusion key packing, padding & blend
 *     canonicalization, field-by-field sensitivity, and uses_txd flag framing).
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_inflight_cache_core.h"
#include "hk_fs2cs_key_core.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_entry {
   uint32_t key;
   uint32_t value;
   bool failed;
   struct test_entry *evict_next;
};

#define TABLE_BUCKETS 64u

struct test_bucket_node {
   struct test_entry *entry;
   struct test_bucket_node *next;
};

struct test_table {
   struct test_bucket_node *buckets[TABLE_BUCKETS];
};

static uint32_t
u32_hash(uint32_t k)
{
   k ^= k >> 16;
   k *= 0x7feb352du;
   k ^= k >> 15;
   k *= 0x846ca68bu;
   k ^= k >> 16;
   return k;
}

static bool
u32_key_equal(const void *a, const void *b)
{
   return *(const uint32_t *)a == *(const uint32_t *)b;
}

static void *
test_table_lookup(void *ctx, uint32_t hash, const void *key)
{
   const struct test_table *tbl = (const struct test_table *)ctx;
   const uint32_t k = *(const uint32_t *)key;
   const struct test_bucket_node *n = tbl->buckets[hash % TABLE_BUCKETS];
   while (n) {
      if (n->entry->key == k)
         return n->entry;
      n = n->next;
   }
   return NULL;
}

static bool
test_table_insert(struct test_table *tbl, uint32_t hash,
                  struct test_entry *entry)
{
   struct test_bucket_node *n =
      (struct test_bucket_node *)malloc(sizeof(*n));
   if (!n)
      return false;
   const uint32_t b = hash % TABLE_BUCKETS;
   n->entry = entry;
   n->next = tbl->buckets[b];
   tbl->buckets[b] = n;
   return true;
}

static struct test_entry *
test_table_unlink_matching(struct test_table *tbl, uint32_t key)
{
   const uint32_t b = u32_hash(key) % TABLE_BUCKETS;
   struct test_entry *evicted = NULL;
   struct test_bucket_node **pp = &tbl->buckets[b];
   while (*pp) {
      struct test_bucket_node *n = *pp;
      if (n->entry->key == key) {
         *pp = n->next;
         n->entry->evict_next = evicted;
         evicted = n->entry;
         free(n);
      } else {
         pp = &n->next;
      }
   }
   return evicted;
}

static void
test_table_destroy(struct test_table *tbl)
{
   for (unsigned b = 0; b < TABLE_BUCKETS; ++b) {
      struct test_bucket_node *n = tbl->buckets[b];
      while (n) {
         struct test_bucket_node *next = n->next;
         free(n->entry);
         free(n);
         n = next;
      }
      tbl->buckets[b] = NULL;
   }
}

/* Simple reusable C11 barrier for deterministic concurrency tests. */
struct test_barrier {
   mtx_t lock;
   cnd_t cond;
   unsigned target;
   unsigned arrived;
};

static void
test_barrier_init(struct test_barrier *bar, unsigned target)
{
   CHECK(mtx_init(&bar->lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&bar->cond) == thrd_success);
   bar->target = target;
   bar->arrived = 0;
}

static void
test_barrier_wait(struct test_barrier *bar)
{
   mtx_lock(&bar->lock);
   bar->arrived++;
   if (bar->arrived >= bar->target) {
      cnd_broadcast(&bar->cond);
   } else {
      while (bar->arrived < bar->target)
         cnd_wait(&bar->cond, &bar->lock);
   }
   mtx_unlock(&bar->lock);
}

static void
test_barrier_fini(struct test_barrier *bar)
{
   cnd_destroy(&bar->cond);
   mtx_destroy(&bar->lock);
}

/* Test 1: Hot readers never block while another thread is compiling a miss. */
struct reader_blocks_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   mtx_t gate_lock;
   cnd_t gate_cond;
   bool in_compile;
   bool release_compile;
   struct test_entry *compiled_res;
};

static int
reader_blocks_compiler_thread(void *arg)
{
   struct reader_blocks_ctx *ctx = (struct reader_blocks_ctx *)arg;
   const uint32_t key = 2;
   const uint32_t hash = u32_hash(key);
   struct agx_inflight_claim claim = {0};

   struct test_entry *hit =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx->sync, hash, &key, u32_key_equal, test_table_lookup, &ctx->tbl,
         &claim);
   CHECK(hit == NULL);
   CHECK(claim.active);

   /* Signal that we are parked inside unlocked compile, then wait for main. */
   mtx_lock(&ctx->gate_lock);
   ctx->in_compile = true;
   cnd_broadcast(&ctx->gate_cond);
   while (!ctx->release_compile)
      cnd_wait(&ctx->gate_cond, &ctx->gate_lock);
   mtx_unlock(&ctx->gate_lock);

   struct test_entry *e = (struct test_entry *)calloc(1, sizeof(*e));
   CHECK(e != NULL);
   e->key = key;
   e->value = 222u;

   agx_inflight_cache_wrlock(&ctx->sync);
   CHECK(test_table_insert(&ctx->tbl, hash, e));
   agx_inflight_cache_wrunlock(&ctx->sync);
   agx_inflight_cache_release_claim(&ctx->sync, &claim);
   ctx->compiled_res = e;
   return 0;
}

static void
test_reader_does_not_block_during_compile(void)
{
   struct reader_blocks_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   CHECK(mtx_init(&ctx.gate_lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&ctx.gate_cond) == thrd_success);

   /* Pre-populate key=1. */
   struct test_entry *e1 = (struct test_entry *)calloc(1, sizeof(*e1));
   CHECK(e1 != NULL);
   e1->key = 1;
   e1->value = 111u;
   CHECK(test_table_insert(&ctx.tbl, u32_hash(1), e1));

   thrd_t thr;
   CHECK(thrd_create(&thr, reader_blocks_compiler_thread, &ctx) == thrd_success);

   /* Wait until worker is parked inside unlocked compile of key=2. */
   mtx_lock(&ctx.gate_lock);
   while (!ctx.in_compile)
      cnd_wait(&ctx.gate_cond, &ctx.gate_lock);
   mtx_unlock(&ctx.gate_lock);

   /* Hot-path lookups for key=1 must succeed immediately without blocking. */
   const uint32_t k1 = 1;
   const uint32_t h1 = u32_hash(k1);
   for (unsigned i = 0; i < 2000; ++i) {
      struct agx_inflight_claim claim = {0};
      struct test_entry *hit =
         (struct test_entry *)agx_inflight_cache_lookup_or_claim(
            &ctx.sync, h1, &k1, u32_key_equal, test_table_lookup, &ctx.tbl,
            &claim);
      CHECK(hit == e1);
      CHECK(hit->value == 111u);
      CHECK(!claim.active);
   }

   /* Unblock worker and verify key=2 becomes visible. */
   mtx_lock(&ctx.gate_lock);
   ctx.release_compile = true;
   cnd_broadcast(&ctx.gate_cond);
   mtx_unlock(&ctx.gate_lock);

   int res = -1;
   CHECK(thrd_join(thr, &res) == thrd_success && res == 0);

   const uint32_t k2 = 2;
   struct agx_inflight_claim claim2 = {0};
   struct test_entry *hit2 =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx.sync, u32_hash(k2), &k2, u32_key_equal, test_table_lookup,
         &ctx.tbl, &claim2);
   CHECK(hit2 == ctx.compiled_res);
   CHECK(hit2->value == 222u);
   CHECK(!claim2.active);

   test_table_destroy(&ctx.tbl);
   cnd_destroy(&ctx.gate_cond);
   mtx_destroy(&ctx.gate_lock);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 2: Distinct missing keys compile concurrently in parallel. */
struct parallel_miss_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   struct test_barrier compile_rendezvous;
};

struct parallel_miss_arg {
   struct parallel_miss_ctx *ctx;
   uint32_t key;
   struct test_entry *out;
};

static int
parallel_miss_worker(void *arg_)
{
   struct parallel_miss_arg *arg = (struct parallel_miss_arg *)arg_;
   struct parallel_miss_ctx *ctx = arg->ctx;
   const uint32_t hash = u32_hash(arg->key);
   struct agx_inflight_claim claim = {0};

   struct test_entry *hit =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx->sync, hash, &arg->key, u32_key_equal, test_table_lookup,
         &ctx->tbl, &claim);
   CHECK(hit == NULL);
   CHECK(claim.active);

   /* Both threads MUST enter this barrier simultaneously inside compile. If a
    * global lock serialized distinct misses, this would deadlock. */
   test_barrier_wait(&ctx->compile_rendezvous);

   struct test_entry *e = (struct test_entry *)calloc(1, sizeof(*e));
   CHECK(e != NULL);
   e->key = arg->key;
   e->value = arg->key * 10u;

   agx_inflight_cache_wrlock(&ctx->sync);
   CHECK(test_table_insert(&ctx->tbl, hash, e));
   agx_inflight_cache_wrunlock(&ctx->sync);
   agx_inflight_cache_release_claim(&ctx->sync, &claim);
   arg->out = e;
   return 0;
}

static void
test_distinct_misses_compile_in_parallel(void)
{
   struct parallel_miss_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   test_barrier_init(&ctx.compile_rendezvous, 2);

   struct parallel_miss_arg a1 = {.ctx = &ctx, .key = 10};
   struct parallel_miss_arg a2 = {.ctx = &ctx, .key = 20};
   thrd_t t1, t2;
   CHECK(thrd_create(&t1, parallel_miss_worker, &a1) == thrd_success);
   CHECK(thrd_create(&t2, parallel_miss_worker, &a2) == thrd_success);

   int r1 = -1, r2 = -1;
   CHECK(thrd_join(t1, &r1) == thrd_success && r1 == 0);
   CHECK(thrd_join(t2, &r2) == thrd_success && r2 == 0);
   CHECK(a1.out && a1.out->value == 100u);
   CHECK(a2.out && a2.out->value == 200u);

   test_table_destroy(&ctx.tbl);
   test_barrier_fini(&ctx.compile_rendezvous);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 3: Identical-key concurrent misses deduplicate to exactly 1 compile. */
#define DEDUP_THREADS 4u

struct dedup_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   struct test_barrier start_bar;
   uint32_t compile_count;
   struct test_entry *results[DEDUP_THREADS];
};

struct dedup_arg {
   struct dedup_ctx *ctx;
   unsigned idx;
};

static int
dedup_worker(void *arg_)
{
   struct dedup_arg *arg = (struct dedup_arg *)arg_;
   struct dedup_ctx *ctx = arg->ctx;
   const uint32_t key = 42u;
   const uint32_t hash = u32_hash(key);

   test_barrier_wait(&ctx->start_bar);

   struct agx_inflight_claim claim = {0};
   struct test_entry *e =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx->sync, hash, &key, u32_key_equal, test_table_lookup, &ctx->tbl,
         &claim);
   if (!e) {
      CHECK(claim.active);
      p_atomic_inc(&ctx->compile_count);

      /* Yield a few times while holding the claim so peers enter cnd_wait. */
      for (unsigned i = 0; i < 64; ++i)
         thrd_yield();

      e = (struct test_entry *)calloc(1, sizeof(*e));
      CHECK(e != NULL);
      e->key = key;
      e->value = 4242u;

      agx_inflight_cache_wrlock(&ctx->sync);
      CHECK(test_table_insert(&ctx->tbl, hash, e));
      agx_inflight_cache_wrunlock(&ctx->sync);
      agx_inflight_cache_release_claim(&ctx->sync, &claim);
   } else {
      CHECK(!claim.active);
   }

   ctx->results[arg->idx] = e;
   return 0;
}

static void
test_same_key_miss_deduplicates(void)
{
   struct dedup_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   test_barrier_init(&ctx.start_bar, DEDUP_THREADS);

   thrd_t threads[DEDUP_THREADS];
   struct dedup_arg args[DEDUP_THREADS];
   for (unsigned i = 0; i < DEDUP_THREADS; ++i) {
      args[i].ctx = &ctx;
      args[i].idx = i;
      CHECK(thrd_create(&threads[i], dedup_worker, &args[i]) == thrd_success);
   }

   for (unsigned i = 0; i < DEDUP_THREADS; ++i) {
      int r = -1;
      CHECK(thrd_join(threads[i], &r) == thrd_success && r == 0);
   }

   CHECK(p_atomic_read(&ctx.compile_count) == 1u);
   CHECK(ctx.results[0] != NULL);
   CHECK(ctx.results[0]->value == 4242u);
   for (unsigned i = 1; i < DEDUP_THREADS; ++i)
      CHECK(ctx.results[i] == ctx.results[0]);

   test_table_destroy(&ctx.tbl);
   test_barrier_fini(&ctx.start_bar);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 4: Compile failure wakes waiters cleanly and permits retry to succeed. */
struct failure_retry_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   mtx_t gate_lock;
   cnd_t gate_cond;
   bool waiter_started;
   bool waiter_done;
   uint32_t attempts;
   struct test_entry *waiter_res;
};

static int
failure_waiter_thread(void *arg)
{
   struct failure_retry_ctx *ctx = (struct failure_retry_ctx *)arg;
   const uint32_t key = 77u;
   const uint32_t hash = u32_hash(key);

   mtx_lock(&ctx->gate_lock);
   ctx->waiter_started = true;
   cnd_broadcast(&ctx->gate_cond);
   mtx_unlock(&ctx->gate_lock);

   struct agx_inflight_claim claim = {0};
   struct test_entry *e =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx->sync, hash, &key, u32_key_equal, test_table_lookup, &ctx->tbl,
         &claim);
   /* First thread failed without inserting, so waiter MUST wake and claim. */
   CHECK(e == NULL);
   CHECK(claim.active);
   p_atomic_inc(&ctx->attempts);

   e = (struct test_entry *)calloc(1, sizeof(*e));
   CHECK(e != NULL);
   e->key = key;
   e->value = 777u;

   agx_inflight_cache_wrlock(&ctx->sync);
   CHECK(test_table_insert(&ctx->tbl, hash, e));
   agx_inflight_cache_wrunlock(&ctx->sync);
   agx_inflight_cache_release_claim(&ctx->sync, &claim);

   ctx->waiter_res = e;
   mtx_lock(&ctx->gate_lock);
   ctx->waiter_done = true;
   cnd_broadcast(&ctx->gate_cond);
   mtx_unlock(&ctx->gate_lock);
   return 0;
}

static void
test_compile_failure_wakes_waiters_and_allows_retry(void)
{
   struct failure_retry_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   CHECK(mtx_init(&ctx.gate_lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&ctx.gate_cond) == thrd_success);

   const uint32_t key = 77u;
   const uint32_t hash = u32_hash(key);
   struct agx_inflight_claim claim = {0};
   void *hit = agx_inflight_cache_lookup_or_claim(
      &ctx.sync, hash, &key, u32_key_equal, test_table_lookup, &ctx.tbl,
      &claim);
   CHECK(hit == NULL && claim.active);
   p_atomic_inc(&ctx.attempts);

   thrd_t thr;
   CHECK(thrd_create(&thr, failure_waiter_thread, &ctx) == thrd_success);

   mtx_lock(&ctx.gate_lock);
   while (!ctx.waiter_started)
      cnd_wait(&ctx.gate_cond, &ctx.gate_lock);
   mtx_unlock(&ctx.gate_lock);

   for (unsigned i = 0; i < 64; ++i)
      thrd_yield();

   /* Simulate compile failure: do NOT insert into tbl, just release claim. */
   agx_inflight_cache_release_claim(&ctx.sync, &claim);
   CHECK(!claim.active);

   int res = -1;
   CHECK(thrd_join(thr, &res) == thrd_success && res == 0);
   CHECK(p_atomic_read(&ctx.attempts) == 2u);
   CHECK(ctx.waiter_res && ctx.waiter_res->value == 777u);

   test_table_destroy(&ctx.tbl);
   cnd_destroy(&ctx.gate_cond);
   mtx_destroy(&ctx.gate_lock);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 5: Negative-cache sentinel dedup (FS2CS entry->failed semantics). */
struct neg_cache_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   mtx_t gate_lock;
   cnd_t gate_cond;
   bool waiter_started;
   uint32_t attempts;
   struct test_entry *waiter_res;
};

static int
neg_cache_waiter_thread(void *arg)
{
   struct neg_cache_ctx *ctx = (struct neg_cache_ctx *)arg;
   const uint32_t key = 88u;
   const uint32_t hash = u32_hash(key);

   mtx_lock(&ctx->gate_lock);
   ctx->waiter_started = true;
   cnd_broadcast(&ctx->gate_cond);
   mtx_unlock(&ctx->gate_lock);

   struct agx_inflight_claim claim = {0};
   struct test_entry *e =
      (struct test_entry *)agx_inflight_cache_lookup_or_claim(
         &ctx->sync, hash, &key, u32_key_equal, test_table_lookup, &ctx->tbl,
         &claim);
   CHECK(e != NULL);
   CHECK(e->failed);
   CHECK(!claim.active);
   ctx->waiter_res = e;
   return 0;
}

static void
test_negative_cache_sentinel_deduplicates(void)
{
   struct neg_cache_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   CHECK(mtx_init(&ctx.gate_lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&ctx.gate_cond) == thrd_success);

   const uint32_t key = 88u;
   const uint32_t hash = u32_hash(key);
   struct agx_inflight_claim claim = {0};
   CHECK(agx_inflight_cache_lookup_or_claim(
            &ctx.sync, hash, &key, u32_key_equal, test_table_lookup, &ctx.tbl,
            &claim) == NULL);
   p_atomic_inc(&ctx.attempts);

   thrd_t thr;
   CHECK(thrd_create(&thr, neg_cache_waiter_thread, &ctx) == thrd_success);

   mtx_lock(&ctx.gate_lock);
   while (!ctx.waiter_started)
      cnd_wait(&ctx.gate_cond, &ctx.gate_lock);
   mtx_unlock(&ctx.gate_lock);

   for (unsigned i = 0; i < 64; ++i)
      thrd_yield();

   /* Publish negative-cache sentinel. */
   struct test_entry *sentinel = (struct test_entry *)calloc(1, sizeof(*sentinel));
   CHECK(sentinel != NULL);
   sentinel->key = key;
   sentinel->failed = true;
   agx_inflight_cache_wrlock(&ctx.sync);
   CHECK(test_table_insert(&ctx.tbl, hash, sentinel));
   agx_inflight_cache_wrunlock(&ctx.sync);
   agx_inflight_cache_release_claim(&ctx.sync, &claim);

   int res = -1;
   CHECK(thrd_join(thr, &res) == thrd_success && res == 0);
   CHECK(p_atomic_read(&ctx.attempts) == 1u);
   CHECK(ctx.waiter_res == sentinel && ctx.waiter_res->failed);

   test_table_destroy(&ctx.tbl);
   cnd_destroy(&ctx.gate_cond);
   mtx_destroy(&ctx.gate_lock);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 6: Dual-lock BG/EOT DAG stress test (cache->lock + sync.ht_lock +
 * sync.inflight_lock) with concurrent precompiled-lock traffic and transient
 * failures. */
#define STRESS_THREADS 8u
#define STRESS_KEYS    32u
#define STRESS_ITERS   400u

struct dag_stress_ctx {
   struct agx_inflight_cache_sync sync;
   simple_mtx_t pool_lock;
   struct test_table tbl;
   struct test_barrier start_bar;
   uint32_t pool_cursor;
   uint32_t success_compiles[STRESS_KEYS];
   uint32_t transient_fail_once[STRESS_KEYS];
};

struct dag_stress_arg {
   struct dag_stress_ctx *ctx;
   unsigned tid;
};

static int
dag_stress_worker(void *arg_)
{
   struct dag_stress_arg *arg = (struct dag_stress_arg *)arg_;
   struct dag_stress_ctx *ctx = arg->ctx;
   uint32_t rng = 0x9e3779b9u * (arg->tid + 1u);

   test_barrier_wait(&ctx->start_bar);

   for (unsigned iter = 0; iter < STRESS_ITERS; ++iter) {
      rng = rng * 1664525u + 1013904223u;

      if ((rng & 7u) == 0u) {
         /* Simulate agx_get_precompiled(): pool_lock only. */
         simple_mtx_lock(&ctx->pool_lock);
         ctx->pool_cursor += 16u;
         simple_mtx_unlock(&ctx->pool_lock);
         continue;
      }

      const uint32_t key = (rng >> 8) % STRESS_KEYS;
      const uint32_t hash = u32_hash(key);
      struct agx_inflight_claim claim = {0};
      struct test_entry *e =
         (struct test_entry *)agx_inflight_cache_lookup_or_claim(
            &ctx->sync, hash, &key, u32_key_equal, test_table_lookup, &ctx->tbl,
            &claim);
      if (e) {
         CHECK(!claim.active);
         CHECK(e->key == key && e->value == (key ^ 0x5a5a5a5au));
         continue;
      }

      CHECK(claim.active);
      /* Force one transient compile failure per odd key to stress retries. */
      if ((key & 1u) &&
          p_atomic_cmpxchg(&ctx->transient_fail_once[key], 0u, 1u) == 0u) {
         agx_inflight_cache_release_claim(&ctx->sync, &claim);
         continue;
      }

      /* Unlocked compile phase. */
      const uint32_t val = key ^ 0x5a5a5a5au;

      /* Locked upload + publish phase: pool_lock -> ht_lock (writer). */
      simple_mtx_lock(&ctx->pool_lock);
      ctx->pool_cursor += 64u;
      struct test_entry *ne = (struct test_entry *)calloc(1, sizeof(*ne));
      CHECK(ne != NULL);
      ne->key = key;
      ne->value = val;

      agx_inflight_cache_wrlock(&ctx->sync);
      struct test_entry *existing =
         (struct test_entry *)test_table_lookup(&ctx->tbl, hash, &key);
      if (existing) {
         agx_inflight_cache_wrunlock(&ctx->sync);
         free(ne);
      } else {
         CHECK(test_table_insert(&ctx->tbl, hash, ne));
         p_atomic_inc(&ctx->success_compiles[key]);
         agx_inflight_cache_wrunlock(&ctx->sync);
      }
      simple_mtx_unlock(&ctx->pool_lock);

      agx_inflight_cache_release_claim(&ctx->sync, &claim);
   }

   return 0;
}

static void
test_bg_eot_dual_lock_dag_stress(void)
{
   struct dag_stress_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   simple_mtx_init(&ctx.pool_lock, mtx_plain);
   test_barrier_init(&ctx.start_bar, STRESS_THREADS);

   thrd_t threads[STRESS_THREADS];
   struct dag_stress_arg args[STRESS_THREADS];
   for (unsigned i = 0; i < STRESS_THREADS; ++i) {
      args[i].ctx = &ctx;
      args[i].tid = i;
      CHECK(thrd_create(&threads[i], dag_stress_worker, &args[i]) ==
            thrd_success);
   }

   for (unsigned i = 0; i < STRESS_THREADS; ++i) {
      int r = -1;
      CHECK(thrd_join(threads[i], &r) == thrd_success && r == 0);
   }

   /* Every populated key must have been published at most once. */
   for (uint32_t k = 0; k < STRESS_KEYS; ++k) {
      const uint32_t c = p_atomic_read(&ctx.success_compiles[k]);
      CHECK(c <= 1u);
      struct test_entry *e =
         (struct test_entry *)test_table_lookup(&ctx.tbl, u32_hash(k), &k);
      CHECK((e != NULL) == (c == 1u));
      if (e)
         CHECK(e->key == k && e->value == (k ^ 0x5a5a5a5au));
   }

   test_table_destroy(&ctx.tbl);
   test_barrier_fini(&ctx.start_bar);
   simple_mtx_destroy(&ctx.pool_lock);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 7: Concurrent readers + disjoint-key writer-unlinked eviction with
 * unlocked teardown (FS2CS eviction pattern). */
struct evict_stress_ctx {
   struct agx_inflight_cache_sync sync;
   struct test_table tbl;
   struct test_barrier start_bar;
   uint32_t stop_readers;
   uint32_t readers_running;
   uint32_t reader_hits;
   uint32_t evicted_count;
};

static int
evict_reader_thread(void *arg)
{
   struct evict_stress_ctx *ctx = (struct evict_stress_ctx *)arg;
   test_barrier_wait(&ctx->start_bar);

   /* Live keys are 0..15; evictor only touches disjoint keys 100..163. */
   uint32_t hits = 0;
   bool announced = false;
   while (!p_atomic_read(&ctx->stop_readers)) {
      for (uint32_t k = 0; k < 16u; ++k) {
         struct agx_inflight_claim claim = {0};
         struct test_entry *e =
            (struct test_entry *)agx_inflight_cache_lookup_or_claim(
               &ctx->sync, u32_hash(k), &k, u32_key_equal, test_table_lookup,
               &ctx->tbl, &claim);
         CHECK(e != NULL && !claim.active);
         CHECK(e->key == k && e->value == k + 1000u);
         hits++;
      }

      if (!announced) {
         p_atomic_inc(&ctx->readers_running);
         announced = true;
      }
   }
   p_atomic_add(&ctx->reader_hits, hits);
   return 0;
}

static void
test_fs2cs_evict_unlocked_teardown_stress(void)
{
   struct evict_stress_ctx ctx = {0};
   CHECK(agx_inflight_cache_sync_init(&ctx.sync));
   test_barrier_init(&ctx.start_bar, 3);

   for (uint32_t k = 0; k < 16u; ++k) {
      struct test_entry *e = (struct test_entry *)calloc(1, sizeof(*e));
      CHECK(e != NULL);
      e->key = k;
      e->value = k + 1000u;
      CHECK(test_table_insert(&ctx.tbl, u32_hash(k), e));
   }

   thrd_t r1, r2;
   CHECK(thrd_create(&r1, evict_reader_thread, &ctx) == thrd_success);
   CHECK(thrd_create(&r2, evict_reader_thread, &ctx) == thrd_success);
   test_barrier_wait(&ctx.start_bar);

   /* On a busy machine the evictions below can be over before a reader gets its
    * first turn. Wait until both readers have done a full pass.
    */
   while (p_atomic_read(&ctx.readers_running) < 2u)
      thrd_yield();

   /* Repeatedly insert and evict disjoint keys [100..163] with unlocked free. */
   for (unsigned round = 0; round < 20; ++round) {
      for (uint32_t k = 100u; k < 164u; ++k) {
         const uint32_t h = u32_hash(k);
         struct agx_inflight_claim claim = {0};
         void *hit = agx_inflight_cache_lookup_or_claim(
            &ctx.sync, h, &k, u32_key_equal, test_table_lookup, &ctx.tbl,
            &claim);
         CHECK(hit == NULL && claim.active);

         struct test_entry *e = (struct test_entry *)calloc(1, sizeof(*e));
         CHECK(e != NULL);
         e->key = k;
         e->value = k + round;

         agx_inflight_cache_wrlock(&ctx.sync);
         CHECK(test_table_insert(&ctx.tbl, h, e));
         agx_inflight_cache_wrunlock(&ctx.sync);
         agx_inflight_cache_release_claim(&ctx.sync, &claim);
      }

      for (uint32_t k = 100u; k < 164u; ++k) {
         agx_inflight_cache_wrlock(&ctx.sync);
         struct test_entry *evicted = test_table_unlink_matching(&ctx.tbl, k);
         agx_inflight_cache_wrunlock(&ctx.sync);

         /* Destroy completely unlocked. */
         while (evicted) {
            struct test_entry *next = evicted->evict_next;
            CHECK(evicted->key == k && evicted->value == k + round);
            free(evicted);
            ctx.evicted_count++;
            evicted = next;
         }
      }
   }

   p_atomic_set(&ctx.stop_readers, 1u);
   int s1 = -1, s2 = -1;
   CHECK(thrd_join(r1, &s1) == thrd_success && s1 == 0);
   CHECK(thrd_join(r2, &s2) == thrd_success && s2 == 0);
   CHECK(ctx.evicted_count == 20u * 64u);
   CHECK(p_atomic_read(&ctx.reader_hits) > 0u);

   test_table_destroy(&ctx.tbl);
   test_barrier_fini(&ctx.start_bar);
   agx_inflight_cache_sync_fini(&ctx.sync);
}

/* Test 8: Idempotent init/fini and inactive claim release. */
static void
test_sync_init_fini_idempotent(void)
{
   struct agx_inflight_cache_sync sync = {0};
   /* Fini on zero-initialized sync must be a safe no-op. */
   agx_inflight_cache_sync_fini(&sync);
   CHECK(!sync.initialized);

   CHECK(agx_inflight_cache_sync_init(&sync));
   CHECK(sync.initialized);

   struct agx_inflight_claim inactive = {0};
   agx_inflight_cache_release_claim(&sync, &inactive);
   CHECK(!inactive.active);

   agx_inflight_cache_sync_fini(&sync);
   CHECK(!sync.initialized);
   agx_inflight_cache_sync_fini(&sync);

   /* Re-init after fini works cleanly. */
   CHECK(agx_inflight_cache_sync_init(&sync));
   CHECK(sync.initialized);
   agx_inflight_cache_sync_fini(&sync);
}

/* Test 9: FS2CS pre-fusion canonical key packing and flag framing. */
static void
test_fs2cs_prefusion_key_and_flags(void)
{
   /* 9a. Header packing determinism, little-endian order, and sensitivity. */
   uint8_t h0[HK_FS2CS_PREFUSION_HEADER_BYTES];
   uint8_t h1[HK_FS2CS_PREFUSION_HEADER_BYTES];
   memset(h0, 0xaa, sizeof(h0));
   hk_fs2cs_pack_key_header(h0, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(h0[0] == 0x78u && h0[1] == 0x56u && h0[2] == 0x34u && h0[3] == 0x12u);
   CHECK(h0[4] == 3u && h0[5] == 1u);
   CHECK(h0[7] == 1u && h0[8] == 3u && h0[9] == 4u && h0[10] == 1u &&
         h0[11] == 7u);

   /* Every single header parameter must change the packed bytes. */
   hk_fs2cs_pack_key_header(h1, 0x12345679u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 6u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 2u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, false, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, true, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, false, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, true,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            false, false, 2u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, true, 2u, 1u, 3u, 4u, 7u, true, false, false,
                            false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 3u, 1u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 2u, 3u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 4u, 4u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 5u, 7u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 8u, true, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, false, false,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 0u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, true, false,
                            false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 3u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, false, true,
                            false, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 2u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, false, false,
                            true, false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 4u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, false, true,
                            false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 5u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, true, true,
                            false, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 7u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, false, false,
                            false, true, false);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 8u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, false, false,
                            false, false, true);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 16u);
   hk_fs2cs_pack_key_header(h1, 0x12345678u, 3u, 1u, true, false, true, false,
                            true, false, 2u, 1u, 3u, 4u, 7u, true, true, true,
                            true, true);
   CHECK(memcmp(h0, h1, sizeof(h0)) != 0);
   CHECK(h1[10] == 31u);

   /* 9b. Vertex element packing determinism & full field sensitivity. */
   uint8_t v0[HK_FS2CS_PREFUSION_VELEM_BYTES];
   uint8_t v1[HK_FS2CS_PREFUSION_VELEM_BYTES];
   memset(v0, 0x55, sizeof(v0));
   hk_fs2cs_pack_velem_fields(v0, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              false, true, 17u, false, true);
   CHECK(v0[0] == 0x04u && v0[1] == 0x03u && v0[2] == 0x02u && v0[3] == 0x01u);
   CHECK(v0[4] == 0x06u && v0[5] == 0x05u);
   CHECK(v0[6] == 0x08u && v0[7] == 0x07u);
   CHECK(v0[8] == 0x09u);

   hk_fs2cs_pack_velem_fields(v1, 0x01020305u, 0x0506u, 0x0708u, 0x09u, true,
                              false, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0507u, 0x0708u, 0x09u, true,
                              false, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0709u, 0x09u, true,
                              false, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x0au, true,
                              false, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, false,
                              false, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              true, true, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              false, false, 17u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              false, true, 18u, false, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              false, true, 17u, true, true);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);
   hk_fs2cs_pack_velem_fields(v1, 0x01020304u, 0x0506u, 0x0708u, 0x09u, true,
                              false, true, 17u, false, false);
   CHECK(memcmp(v0, v1, sizeof(v0)) != 0);

   /* 9c. RT key packing: unused blend fields canonicalized to zero when
    * blend_enable == false; full sensitivity when blend_enable == true. */
   uint8_t r0[HK_FS2CS_PREFUSION_RT_BYTES];
   uint8_t r1[HK_FS2CS_PREFUSION_RT_BYTES];
   memset(r0, 0xff, sizeof(r0));
   memset(r1, 0xee, sizeof(r1));
   hk_fs2cs_pack_rt_fields(r0, 1u, 2u, 0xfu, 3u, false, 1u, false, 0u, 0u, 0u,
                           0u, 0u, 0u);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, false, 1u, false, 4u, 3u, 14u,
                           13u, 12u, 11u);
   CHECK(memcmp(r0, r1, sizeof(r0)) == 0);
   CHECK(r0[2] == 0u && r0[3] == 0u && r0[4] == 0u && r0[5] == 0u &&
         r0[6] == 0u);

   hk_fs2cs_pack_rt_fields(r0, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, false, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, true, 2u, 3u, 4u, 5u,
                           6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 1u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 1u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 8u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           8u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 8u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 8u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 2u, 2u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 1u, 0xfu, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0x7u, 3u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 2u, true, 1u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);
   hk_fs2cs_pack_rt_fields(r1, 1u, 2u, 0xfu, 3u, true, 2u, false, 2u, 3u, 4u,
                           5u, 6u, 7u);
   CHECK(memcmp(r0, r1, sizeof(r0)) != 0);

   /* 9d. Pre-fusion record flags encode/decode & corruption rejection. */
   bool uses_txd = true;
   const uint8_t f_false = hk_fs2cs_prefusion_flags_encode(false);
   const uint8_t f_true = hk_fs2cs_prefusion_flags_encode(true);
   CHECK(f_false == 0u);
   CHECK(f_true == HK_FS2CS_PREFUSION_FLAG_USES_TXD);

   CHECK(hk_fs2cs_prefusion_flags_decode(f_false, &uses_txd) && !uses_txd);
   CHECK(hk_fs2cs_prefusion_flags_decode(f_true, &uses_txd) && uses_txd);
   CHECK(hk_fs2cs_prefusion_flags_decode(f_true, NULL));

   for (unsigned bad = 2u; bad <= 255u; ++bad) {
      bool sentinel = true;
      CHECK(!hk_fs2cs_prefusion_flags_decode((uint8_t)bad, &sentinel));
      CHECK(sentinel == true);
   }
}

int
main(void)
{
   test_sync_init_fini_idempotent();
   test_reader_does_not_block_during_compile();
   test_distinct_misses_compile_in_parallel();
   test_same_key_miss_deduplicates();
   test_compile_failure_wakes_waiters_and_allows_retry();
   test_negative_cache_sentinel_deduplicates();
   test_bg_eot_dual_lock_dag_stress();
   test_fs2cs_evict_unlocked_teardown_stress();
   test_fs2cs_prefusion_key_and_flags();
   printf("test-hk-inflight-cache: PASS\n");
   return 0;
}
