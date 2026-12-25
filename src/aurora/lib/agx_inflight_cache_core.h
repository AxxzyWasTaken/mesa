/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Shared reader-writer + in-flight deduplication synchronization core for
 * internal shader caches (prolog/epilog, passthrough GS kernels, BG/EOT
 * shaders, and FS2CS compute kernels).
 *
 * Lock hierarchy (depth-1 DAG; strictly deadlock-free):
 *   - Hot-path lookups:     ht_lock (shared reader)
 *   - Miss dedup / claim:   inflight_lock -> ht_lock (shared reader)
 *   - Compile / disk I/O:   NO locks held
 *   - Publish:              [optional caller upload lock ->] ht_lock (writer),
 *                           then inflight_lock (unclaim + broadcast)
 *
 * Hot cache hits never contend with background compiles or disk I/O, distinct
 * missing keys compile concurrently across threads, and identical missing keys
 * deduplicate through stack-allocated claim nodes (zero heap allocations).
 */

#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "c11/threads.h"
#include "util/list.h"
#include "util/rwlock.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef bool (*agx_inflight_key_equal_fn)(const void *a, const void *b);
typedef void *(*agx_inflight_lookup_fn)(void *ctx, uint32_t hash,
                                        const void *key);

struct agx_inflight_cache_sync {
   struct u_rwlock ht_lock;
   mtx_t inflight_lock;
   cnd_t inflight_cond;
   struct list_head inflight;
   bool initialized;
};

struct agx_inflight_claim {
   struct list_head link;
   uint32_t hash;
   const void *key;
   bool active;
};

static inline bool
agx_inflight_cache_sync_init(struct agx_inflight_cache_sync *sync)
{
   sync->initialized = false;
   if (u_rwlock_init(&sync->ht_lock) != 0)
      return false;
   if (mtx_init(&sync->inflight_lock, mtx_plain) != thrd_success) {
      u_rwlock_destroy(&sync->ht_lock);
      return false;
   }
   if (cnd_init(&sync->inflight_cond) != thrd_success) {
      mtx_destroy(&sync->inflight_lock);
      u_rwlock_destroy(&sync->ht_lock);
      return false;
   }
   list_inithead(&sync->inflight);
   sync->initialized = true;
   return true;
}

static inline void
agx_inflight_cache_sync_fini(struct agx_inflight_cache_sync *sync)
{
   if (!sync->initialized)
      return;
   assert(list_is_empty(&sync->inflight));
   cnd_destroy(&sync->inflight_cond);
   mtx_destroy(&sync->inflight_lock);
   u_rwlock_destroy(&sync->ht_lock);
   sync->initialized = false;
}

static inline void
agx_inflight_cache_rdlock(struct agx_inflight_cache_sync *sync)
{
   u_rwlock_rdlock(&sync->ht_lock);
}

static inline void
agx_inflight_cache_rdunlock(struct agx_inflight_cache_sync *sync)
{
   u_rwlock_rdunlock(&sync->ht_lock);
}

static inline void
agx_inflight_cache_wrlock(struct agx_inflight_cache_sync *sync)
{
   u_rwlock_wrlock(&sync->ht_lock);
}

static inline void
agx_inflight_cache_wrunlock(struct agx_inflight_cache_sync *sync)
{
   u_rwlock_wrunlock(&sync->ht_lock);
}

static inline bool
agx_inflight_cache_key_active_locked(const struct agx_inflight_cache_sync *sync,
                                     uint32_t hash, const void *key,
                                     agx_inflight_key_equal_fn key_equal)
{
   list_for_each_entry(struct agx_inflight_claim, item, &sync->inflight, link) {
      if (item->hash == hash && key_equal(item->key, key))
         return true;
   }
   return false;
}

/*
 * Lookup @key in the cache under a shared reader lock. On hit, returns the
 * cached value immediately with claim->active == false. On miss, waits while
 * another thread is compiling an equal key; if that thread publishes a value,
 * returns it (claim->active == false). Otherwise links the caller-owned stack
 * @claim into sync->inflight, sets claim->active = true, and returns NULL so
 * the caller can compile unlocked. Every NULL return MUST be paired with
 * agx_inflight_cache_release_claim() after publishing (or on failure).
 */
static inline void *
agx_inflight_cache_lookup_or_claim(struct agx_inflight_cache_sync *sync,
                                   uint32_t hash, const void *key,
                                   agx_inflight_key_equal_fn key_equal,
                                   agx_inflight_lookup_fn lookup_fn,
                                   void *lookup_ctx,
                                   struct agx_inflight_claim *claim)
{
   claim->active = false;

   u_rwlock_rdlock(&sync->ht_lock);
   void *hit = lookup_fn(lookup_ctx, hash, key);
   u_rwlock_rdunlock(&sync->ht_lock);
   if (hit)
      return hit;

   mtx_lock(&sync->inflight_lock);
   for (;;) {
      while (agx_inflight_cache_key_active_locked(sync, hash, key, key_equal))
         cnd_wait(&sync->inflight_cond, &sync->inflight_lock);

      u_rwlock_rdlock(&sync->ht_lock);
      hit = lookup_fn(lookup_ctx, hash, key);
      u_rwlock_rdunlock(&sync->ht_lock);
      if (hit) {
         mtx_unlock(&sync->inflight_lock);
         return hit;
      }

      claim->hash = hash;
      claim->key = key;
      claim->active = true;
      list_addtail(&claim->link, &sync->inflight);
      mtx_unlock(&sync->inflight_lock);
      return NULL;
   }
}

/*
 * Release an active compilation claim and wake any threads waiting on an equal
 * key. Must be called AFTER any hash-table publication completes and AFTER
 * releasing ht_lock (and any outer upload lock).
 */
static inline void
agx_inflight_cache_release_claim(struct agx_inflight_cache_sync *sync,
                                 struct agx_inflight_claim *claim)
{
   if (!claim->active)
      return;

   mtx_lock(&sync->inflight_lock);
   list_del(&claim->link);
   claim->active = false;
   cnd_broadcast(&sync->inflight_cond);
   mtx_unlock(&sync->inflight_lock);
}

#ifdef __cplusplus
}
#endif
