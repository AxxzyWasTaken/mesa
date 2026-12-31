/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_sparse_alias.h"

#include "agx_bo.h"
#include "agx_device_aurora.h"
#include "agx_va_runtime_hole.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HK_SPARSE_ALIAS_CHUNK_SHIFT 8u
#define HK_SPARSE_ALIAS_CHUNK_PAGES (1u << HK_SPARSE_ALIAS_CHUNK_SHIFT) /* 256 x 16 KiB = 4 MiB */
#define HK_SPARSE_ALIAS_CHUNK_MASK  (HK_SPARSE_ALIAS_CHUNK_PAGES - 1u)
#define HK_SPARSE_BO_TOMBSTONE      ((struct hk_sparse_bo_entry *)(uintptr_t)1)

struct hk_sparse_va_slot {
   uint32_t bo_key;
   uint32_t bo_page;
   uint64_t bo_epoch : 62;
   uint64_t ro_only : 1;
   uint64_t opt_img : 1;
};

struct hk_sparse_va_chunk {
   uint16_t bound_count;
   uint32_t pin_count;
   struct hk_sparse_va_slot slots[HK_SPARSE_ALIAS_CHUNK_PAGES];
};

struct hk_sparse_bo_entry {
   uint32_t bo_key;
   uint32_t num_pages;
   uint64_t epoch;
   uint64_t total_bound;
   uint64_t aliased_pages;
   uint64_t opt_img_aliased_pages;
   uint64_t ro_aliased_pages;
   uint64_t direct_aliased_pages;
   uint32_t whole_bo_direct_binds;
   uint32_t direct_range_binds;
   uint32_t mem_owner_count;
   uint32_t pin_count;
   bool direct_alias_on;
   uint32_t *page_refs;
   uint32_t *rw_page_refs;
   uint32_t *non_opt_img_page_refs;
   uint32_t *direct_page_refs;
   struct agx_bo *bo;
   uint32_t uapi_handle;
   uint32_t ro_bind_flags;
};

static inline void
hk_sparse_set_overflow_locked(struct hk_sparse_alias *sa)
{
   sa->sparse_overflow = true;
   p_atomic_set(&sa->overflowed, 1);
}

static inline uint32_t
hk_sparse_bo_key(const struct agx_bo *bo)
{
   if (!bo)
      return 0;
   return bo->handle ? bo->handle : bo->uapi_handle;
}

static inline uint32_t
hk_sparse_hash_u32(uint32_t x)
{
   x ^= x >> 16;
   x *= 0x7feb352du;
   x ^= x >> 15;
   x *= 0x846ca68bu;
   x ^= x >> 16;
   return x;
}

void
hk_sparse_alias_init(struct hk_sparse_alias *sa)
{
   memset(sa, 0, sizeof(*sa));
   simple_mtx_init(&sa->lock, mtx_plain);
   sa->initialized = true;
}

void
hk_sparse_alias_fini(struct hk_sparse_alias *sa)
{
   if (!sa || !sa->initialized)
      return;

   for (uint32_t i = 0; i < sa->bo_capacity; ++i) {
      struct hk_sparse_bo_entry *e = sa->bo_table[i];
      if (e && e != HK_SPARSE_BO_TOMBSTONE) {
         free(e->page_refs);
         free(e->rw_page_refs);
         free(e->non_opt_img_page_refs);
         free(e->direct_page_refs);
         free(e);
      }
   }
   free(sa->bo_table);
   sa->bo_table = NULL;
   sa->bo_capacity = 0;
   sa->bo_count = 0;
   sa->bo_used = 0;
   p_atomic_set(&sa->bo_entries_live, 0);
   p_atomic_set(&sa->overflowed, 0);
   simple_mtx_destroy(&sa->lock);
   sa->initialized = false;
}

static bool
hk_sparse_bo_rehash_locked(struct hk_sparse_alias *sa, uint32_t new_cap)
{
   struct hk_sparse_bo_entry **new_tbl = calloc(new_cap, sizeof(*new_tbl));
   if (!new_tbl)
      return false;

   const uint32_t mask = new_cap - 1u;
   for (uint32_t i = 0; i < sa->bo_capacity; ++i) {
      struct hk_sparse_bo_entry *e = sa->bo_table[i];
      if (!e || e == HK_SPARSE_BO_TOMBSTONE)
         continue;
      uint32_t slot = hk_sparse_hash_u32(e->bo_key) & mask;
      while (new_tbl[slot])
         slot = (slot + 1u) & mask;
      new_tbl[slot] = e;
   }

   free(sa->bo_table);
   sa->bo_table = new_tbl;
   sa->bo_capacity = new_cap;
   sa->bo_used = sa->bo_count;
   return true;
}

static struct hk_sparse_bo_entry *
hk_sparse_bo_find_locked(struct hk_sparse_alias *sa, uint32_t bo_key)
{
   if (!sa->bo_capacity || !bo_key)
      return NULL;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(bo_key) & mask;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *e = sa->bo_table[slot];
      if (!e)
         return NULL;
      if (e != HK_SPARSE_BO_TOMBSTONE && e->bo_key == bo_key)
         return e;
      slot = (slot + 1u) & mask;
   }
   return NULL;
}

static struct hk_sparse_bo_entry *
hk_sparse_bo_get_or_create_locked(struct hk_sparse_alias *sa, uint32_t bo_key,
                                  uint64_t bo_size_B)
{
   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, bo_key);
   if (e)
      return e;

   if (sa->bo_capacity == 0 || (sa->bo_used + 1u) * 3u >= sa->bo_capacity * 2u) {
      uint32_t new_cap = sa->bo_capacity ? sa->bo_capacity : 32u;
      if (sa->bo_count * 2u >= new_cap)
         new_cap *= 2u;
      if (!hk_sparse_bo_rehash_locked(sa, new_cap))
         return NULL;
   }

   uint64_t pages64 = DIV_ROUND_UP(bo_size_B, AIL_PAGESIZE);
   if (pages64 > UINT32_MAX)
      return NULL;

   e = calloc(1, sizeof(*e));
   if (!e)
      return NULL;
   e->bo_key = bo_key;
   e->num_pages = (uint32_t)pages64;
   e->epoch = ++sa->next_bo_epoch;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(bo_key) & mask;
   int first_tomb = -1;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *cur = sa->bo_table[slot];
      if (!cur) {
         uint32_t dst = first_tomb >= 0 ? (uint32_t)first_tomb : slot;
         sa->bo_table[dst] = e;
         sa->bo_count++;
         p_atomic_inc(&sa->bo_entries_live);
         if (first_tomb < 0)
            sa->bo_used++;
         return e;
      }
      if (cur == HK_SPARSE_BO_TOMBSTONE && first_tomb < 0)
         first_tomb = (int)slot;
      slot = (slot + 1u) & mask;
   }

   free(e);
   return NULL;
}

static inline void
hk_sparse_page_account(struct hk_sparse_alias *sa,
                       struct hk_sparse_bo_entry *e,
                       uint32_t old_tot, uint32_t old_rw,
                       uint32_t old_non_opt, uint32_t old_dir,
                       uint32_t new_tot, uint32_t new_rw,
                       uint32_t new_non_opt, uint32_t new_dir)
{
   const bool old_rw_al = old_tot >= 2u && old_rw >= 1u && old_non_opt >= 1u;
   const bool new_rw_al = new_tot >= 2u && new_rw >= 1u && new_non_opt >= 1u;
   if (new_rw_al != old_rw_al) {
      if (new_rw_al) {
         e->aliased_pages++;
         sa->alias_events++;
      } else {
         e->aliased_pages--;
         sa->alias_events--;
      }
   }

   const bool old_opt_al = old_tot >= 2u && old_rw >= 1u && old_non_opt == 0u;
   const bool new_opt_al = new_tot >= 2u && new_rw >= 1u && new_non_opt == 0u;
   if (new_opt_al != old_opt_al) {
      if (new_opt_al) {
         e->opt_img_aliased_pages++;
         sa->opt_img_alias_events++;
      } else {
         e->opt_img_aliased_pages--;
         sa->opt_img_alias_events--;
      }
   }

   const bool old_dir_al = old_tot >= 1u && old_dir >= 1u;
   const bool new_dir_al = new_tot >= 1u && new_dir >= 1u;
   if (new_dir_al != old_dir_al) {
      if (new_dir_al) {
         e->direct_aliased_pages++;
         sa->alias_events++;
      } else {
         e->direct_aliased_pages--;
         sa->alias_events--;
      }
   }

   const bool old_ro_al = old_tot >= 2u && old_rw == 0u;
   const bool new_ro_al = new_tot >= 2u && new_rw == 0u;
   if (new_ro_al != old_ro_al) {
      if (new_ro_al) {
         e->ro_aliased_pages++;
         sa->ro_alias_events++;
      } else {
         e->ro_aliased_pages--;
         sa->ro_alias_events--;
      }
   }
}

static void
hk_sparse_bo_maybe_remove_locked(struct hk_sparse_alias *sa,
                                 struct hk_sparse_bo_entry *e)
{
   if (!e)
      return;

   if (e->total_bound == 0 && e->pin_count == 0) {
      if (e->page_refs) {
         free(e->page_refs);
         e->page_refs = NULL;
      }
      if (e->rw_page_refs) {
         free(e->rw_page_refs);
         e->rw_page_refs = NULL;
      }
      if (e->non_opt_img_page_refs) {
         free(e->non_opt_img_page_refs);
         e->non_opt_img_page_refs = NULL;
      }
   }

   if (e->direct_range_binds == 0 && e->direct_page_refs) {
      free(e->direct_page_refs);
      e->direct_page_refs = NULL;
   }

   if (e->total_bound != 0 || e->whole_bo_direct_binds != 0 ||
       e->direct_range_binds != 0 || e->pin_count != 0)
      return;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(e->bo_key) & mask;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *cur = sa->bo_table[slot];
      if (!cur)
         break;
      if (cur == e) {
         sa->bo_table[slot] = HK_SPARSE_BO_TOMBSTONE;
         sa->bo_count--;
         p_atomic_dec(&sa->bo_entries_live);
         free(e);
         return;
      }
      slot = (slot + 1u) & mask;
   }
}

static bool
hk_sparse_raise_sparse_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (sa->sparse_alias_raised)
      return false;

   sa->sparse_alias_raised = true;
   p_atomic_inc(&dev->va_alias_resources);
   bool first = hk_device_alias_add(dev, 1);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS sparse_began events=%" PRIu64 " overflow=%u live=%u\n",
              sa->alias_events, sa->sparse_overflow,
              p_atomic_read(&dev->alias_live));
   }
   return first;
}

static void
hk_sparse_raise_ro_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (sa->sparse_ro_alias_raised)
      return;

   sa->sparse_ro_alias_raised = true;
   hk_device_sparse_ro_img_alias_add(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS ro_began events=%" PRIu64 " ro_img_live=%u\n",
              sa->ro_alias_events,
              p_atomic_read(&dev->sparse_ro_img_alias_live));
   }
}

static bool
hk_sparse_raise_opt_img_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (sa->sparse_opt_img_alias_raised)
      return false;

   sa->sparse_opt_img_alias_raised = true;
   bool first = hk_device_opt_img_alias_add(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr,
              "M5_SPARSE_ALIAS opt_img_began events=%" PRIu64 " opt_img_live=%u\n",
              sa->opt_img_alias_events,
              p_atomic_read(&dev->opt_img_alias_live));
   }
   return first;
}

/* Drop HK_ALIAS_CAUSE_SPARSE once no tracked alias remains and every
 * in-flight VM_BIND unbind transaction has completed in the kernel.
 *
 * Why dropping alias_live at CPU bind-commit time is safe on G17P:
 * - Commands recorded *before* the unbind ran while alias_live > 0 (or were
 *   patched in place by hk_device_alias_began() when the alias began), so
 *   their barriers already carry memory scope.
 * - Any command recorded *after* the unbind completes that is submitted on a
 *   queue synchronized after the bind observes only the unaliased PTEs; any
 *   command that accesses the unbound/aliased range concurrently with the
 *   unbind is a Vulkan data race.
 * - While pending_unbind_txns > 0, another thread's kernel VM_BIND may still
 *   hold aliased PTEs in the page tables, so alias_live stays raised until
 *   every unbind transaction has finished agx_bo_bind(). */
static void
hk_sparse_drop_sparse_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->sparse_alias_raised || sa->alias_events > 0 ||
       sa->sparse_overflow || sa->pending_unbind_txns > 0)
      return;

   sa->sparse_alias_raised = false;
   hk_device_va_alias_put(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS sparse_ended live=%u\n",
              p_atomic_read(&dev->alias_live));
   }
}

static void
hk_sparse_drop_ro_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->sparse_ro_alias_raised || sa->ro_alias_events > 0 ||
       sa->pending_unbind_txns > 0)
      return;

   sa->sparse_ro_alias_raised = false;
   hk_device_sparse_ro_img_alias_put(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS ro_ended ro_img_live=%u\n",
              p_atomic_read(&dev->sparse_ro_img_alias_live));
   }
}

static void
hk_sparse_drop_opt_img_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->sparse_opt_img_alias_raised || sa->opt_img_alias_events > 0 ||
       sa->pending_unbind_txns > 0)
      return;

   sa->sparse_opt_img_alias_raised = false;
   hk_device_opt_img_alias_put(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS opt_img_ended opt_img_live=%u\n",
              p_atomic_read(&dev->opt_img_alias_live));
   }
}

static void
hk_sparse_register_mem_owner_locked(struct hk_device_memory *mem,
                                    struct hk_sparse_bo_entry *e)
{
   if (mem->sparse_bo_owner_epoch == e->epoch)
      return;
   mem->sparse_bo_owner_epoch = e->epoch;
   e->mem_owner_count++;
}

static void
hk_sparse_mark_direct_locked(struct hk_device *dev, struct hk_device_memory *mem,
                             struct hk_sparse_bo_entry *e)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (mem->sparse_direct_bind_counted)
      return;
   mem->sparse_direct_bind_counted = true;
   e->whole_bo_direct_binds++;
   if (e->total_bound > 0 && !e->direct_alias_on) {
      e->direct_alias_on = true;
      sa->alias_events++;
   }
}

static bool
hk_sparse_apply_direct_range_locked(struct hk_sparse_alias *sa,
                                    struct hk_sparse_bo_entry *e,
                                    struct hk_sparse_direct_bind *b)
{
   if (b->counted_in_bo && b->bo_epoch == e->epoch)
      return true;
   if (!e->direct_page_refs) {
      e->direct_page_refs =
         calloc(e->num_pages, sizeof(*e->direct_page_refs));
      if (!e->direct_page_refs)
         return false;
   }
   const uint32_t end = MIN2(b->first_page + b->page_count, e->num_pages);
   for (uint32_t p = b->first_page; p < end; ++p) {
      const uint32_t tot = e->page_refs ? e->page_refs[p] : 0;
      const uint32_t rw = e->rw_page_refs ? e->rw_page_refs[p] : 0;
      const uint32_t non_opt =
         e->non_opt_img_page_refs ? e->non_opt_img_page_refs[p] : 0;
      const uint32_t old_dir = e->direct_page_refs[p];
      const uint32_t new_dir =
         old_dir < UINT32_MAX ? old_dir + 1u : old_dir;
      e->direct_page_refs[p] = new_dir;
      hk_sparse_page_account(sa, e, tot, rw, non_opt, old_dir,
                             tot, rw, non_opt, new_dir);
   }
   e->direct_range_binds++;
   b->bo_epoch = e->epoch;
   b->counted_in_bo = true;
   return true;
}

static void
hk_sparse_unapply_direct_range_locked(struct hk_sparse_alias *sa,
                                      struct hk_sparse_bo_entry *e,
                                      struct hk_sparse_direct_bind *b)
{
   if (!b->counted_in_bo)
      return;
   b->counted_in_bo = false;
   if (e && e->epoch == b->bo_epoch) {
      if (e->direct_page_refs) {
         const uint32_t end =
            MIN2(b->first_page + b->page_count, e->num_pages);
         for (uint32_t p = b->first_page; p < end; ++p) {
            if (e->direct_page_refs[p] > 0) {
               const uint32_t tot = e->page_refs ? e->page_refs[p] : 0;
               const uint32_t rw = e->rw_page_refs ? e->rw_page_refs[p] : 0;
               const uint32_t non_opt =
                  e->non_opt_img_page_refs ? e->non_opt_img_page_refs[p] : 0;
               const uint32_t old_dir = e->direct_page_refs[p];
               const uint32_t new_dir = old_dir - 1u;
               e->direct_page_refs[p] = new_dir;
               hk_sparse_page_account(sa, e, tot, rw, non_opt, old_dir,
                                      tot, rw, non_opt, new_dir);
            }
         }
      }
      if (e->direct_range_binds > 0)
         e->direct_range_binds--;
   }
   b->bo_epoch = 0;
}

static bool
hk_sparse_materialize_mem_direct_locked(struct hk_device *dev,
                                        struct hk_device_memory *mem,
                                        struct hk_sparse_bo_entry *e)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (mem->sparse_direct_binds.next &&
       !list_is_empty(&mem->sparse_direct_binds)) {
      list_for_each_entry(struct hk_sparse_direct_bind, b,
                          &mem->sparse_direct_binds, link) {
         if (!hk_sparse_apply_direct_range_locked(sa, e, b))
            return false;
      }
   }

   /* Fail-closed whole-BO fallback only when a memory received a direct
    * buffer/image binding without going through hk_sparse_alias_bind_direct(). */
   if (!p_atomic_read(&mem->sparse_direct_ever_tracked) &&
       (p_atomic_read(&mem->has_buffer_binding) ||
        p_atomic_read(&mem->has_direct_image_binding))) {
      hk_sparse_mark_direct_locked(dev, mem, e);
   }
   return true;
}

static inline void
hk_sparse_bind_page_locked(struct hk_sparse_alias *sa,
                           struct hk_sparse_bo_entry *e,
                           uint32_t bp, bool ro_only, bool opt_img)
{
   const uint32_t old_tot = e->page_refs[bp];
   const uint32_t old_rw = e->rw_page_refs ? e->rw_page_refs[bp] : 0;
   const uint32_t old_non_opt =
      e->non_opt_img_page_refs ? e->non_opt_img_page_refs[bp] : 0;
   const uint32_t old_dir = e->direct_page_refs ? e->direct_page_refs[bp] : 0;
   const uint32_t new_tot = old_tot < UINT32_MAX ? old_tot + 1u : old_tot;
   const uint32_t new_rw =
      (!ro_only && old_rw < UINT32_MAX) ? old_rw + 1u : old_rw;
   const uint32_t new_non_opt =
      (!opt_img && old_non_opt < UINT32_MAX) ? old_non_opt + 1u : old_non_opt;
   e->page_refs[bp] = new_tot;
   if (!ro_only && e->rw_page_refs)
      e->rw_page_refs[bp] = new_rw;
   if (!opt_img && e->non_opt_img_page_refs)
      e->non_opt_img_page_refs[bp] = new_non_opt;
   hk_sparse_page_account(sa, e, old_tot, old_rw, old_non_opt, old_dir,
                          new_tot, new_rw, new_non_opt, old_dir);
   if (e->total_bound == 0 && e->whole_bo_direct_binds > 0 &&
       !e->direct_alias_on) {
      e->direct_alias_on = true;
      sa->alias_events++;
   }
   e->total_bound++;
}

static inline void
hk_sparse_unbind_page_locked(struct hk_sparse_alias *sa,
                             struct hk_sparse_bo_entry *e,
                             uint32_t bp, bool was_ro, bool was_opt_img)
{
   const uint32_t old_tot = e->page_refs[bp];
   const uint32_t old_rw = e->rw_page_refs ? e->rw_page_refs[bp] : 0;
   const uint32_t old_non_opt =
      e->non_opt_img_page_refs ? e->non_opt_img_page_refs[bp] : 0;
   const uint32_t old_dir =
      e->direct_page_refs ? e->direct_page_refs[bp] : 0;
   const uint32_t new_tot = old_tot > 0 ? old_tot - 1u : 0;
   const uint32_t new_rw =
      (!was_ro && old_rw > 0) ? old_rw - 1u : old_rw;
   const uint32_t new_non_opt =
      (!was_opt_img && old_non_opt > 0) ? old_non_opt - 1u : old_non_opt;
   e->page_refs[bp] = new_tot;
   if (!was_ro && e->rw_page_refs)
      e->rw_page_refs[bp] = new_rw;
   if (!was_opt_img && e->non_opt_img_page_refs)
      e->non_opt_img_page_refs[bp] = new_non_opt;
   hk_sparse_page_account(sa, e, old_tot, old_rw, old_non_opt, old_dir,
                          new_tot, new_rw, new_non_opt, old_dir);
   if (e->total_bound > 0) {
      e->total_bound--;
      if (e->total_bound == 0 && e->direct_alias_on) {
         e->direct_alias_on = false;
         sa->alias_events--;
      }
   }
}

static void
hk_sparse_unbind_slot_locked(struct hk_sparse_alias *sa,
                             struct hk_sparse_va_slot *slot,
                             const struct hk_sparse_bo_entry *keep_entry)
{
   if (!slot->bo_key)
      return;

   const bool was_ro = slot->ro_only != 0;
   const bool was_opt_img = slot->opt_img != 0;
   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, slot->bo_key);
   if (e && e->epoch == slot->bo_epoch && e->page_refs &&
       slot->bo_page < e->num_pages) {
      hk_sparse_unbind_page_locked(sa, e, slot->bo_page, was_ro, was_opt_img);
      if (e != keep_entry)
         hk_sparse_bo_maybe_remove_locked(sa, e);
   }
   slot->bo_key = 0;
   slot->bo_page = 0;
   slot->bo_epoch = 0;
   slot->ro_only = 0;
   slot->opt_img = 0;
}

void
hk_sparse_va_table_fini(struct hk_device *dev, struct hk_sparse_va_table *tbl)
{
   if (!tbl || !tbl->chunks)
      return;

   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized) {
      for (uint32_t c = 0; c < tbl->num_chunks; ++c)
         free(tbl->chunks[c]);
      free(tbl->chunks);
      tbl->chunks = NULL;
      tbl->num_chunks = 0;
      return;
   }

   bool opt_img_first = false;
   simple_mtx_lock(&sa->lock);
   for (uint32_t c = 0; c < tbl->num_chunks; ++c) {
      struct hk_sparse_va_chunk *ch = tbl->chunks[c];
      if (!ch)
         continue;
      for (uint32_t i = 0; i < HK_SPARSE_ALIAS_CHUNK_PAGES; ++i)
         hk_sparse_unbind_slot_locked(sa, &ch->slots[i], NULL);
      free(ch);
   }
   free(tbl->chunks);
   tbl->chunks = NULL;
   tbl->num_chunks = 0;
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   if (sa->ro_alias_events > 0)
      hk_sparse_raise_ro_locked(dev);
   hk_sparse_drop_sparse_locked(dev);
   hk_sparse_drop_opt_img_locked(dev);
   hk_sparse_drop_ro_locked(dev);
   simple_mtx_unlock(&sa->lock);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
}

bool
hk_sparse_alias_bind_buffer(struct hk_device *dev, struct hk_buffer *buffer,
                            const VkSparseBufferMemoryBindInfo *bind,
                            bool *deferred_drop)
{
   *deferred_drop = false;
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !buffer->va || bind->bindCount == 0)
      return true;

   bool first = false;
   bool opt_img_first = false;
   bool had_unbind = false;
   simple_mtx_lock(&sa->lock);

   if (sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return false;
   }

   const uint64_t buf_pages = DIV_ROUND_UP(buffer->va->size_B, AIL_PAGESIZE);
   const uint64_t req_chunks =
      DIV_ROUND_UP(buf_pages, HK_SPARSE_ALIAS_CHUNK_PAGES);
   struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;

   if (!tbl->chunks) {
      if (req_chunks > UINT32_MAX ||
          !(tbl->chunks = calloc((size_t)req_chunks, sizeof(*tbl->chunks)))) {
         hk_sparse_set_overflow_locked(sa);
         first = hk_sparse_raise_sparse_locked(dev);
         simple_mtx_unlock(&sa->lock);
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
         return false;
      }
      tbl->num_chunks = (uint32_t)req_chunks;
   }

   /* For unpromoted lazy-RO-shadow residency buffers, validate and pre-allocate
    * all chunks and BO entries before mutating any VA slot so an allocation
    * failure leaves sparse_va_table intact for immediate RO-shadow promotion. */
   if (buffer->ro_shadow_lock_init &&
       !__atomic_load_n(&buffer->ro_shadow_active, __ATOMIC_RELAXED)) {
      for (uint32_t i = 0; i < bind->bindCount && !sa->sparse_overflow; ++i) {
         const VkSparseMemoryBind *op = &bind->pBinds[i];
         if (op->size == 0)
            continue;

         const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
         const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
         if (va_first > buf_pages || pages > buf_pages - va_first) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }

         if (op->memory == VK_NULL_HANDLE)
            continue;

         struct hk_device_memory *mem =
            hk_device_memory_from_handle(op->memory);
         const uint32_t new_key = hk_sparse_bo_key(mem->bo);
         const uint64_t bo_first = op->memoryOffset / AIL_PAGESIZE;
         if (!new_key) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         struct hk_sparse_bo_entry *new_e =
            hk_sparse_bo_get_or_create_locked(sa, new_key, mem->bo->size);
         if (!new_e || bo_first > new_e->num_pages ||
             pages > new_e->num_pages - bo_first) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         if (!new_e->page_refs) {
            new_e->page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->page_refs));
            if (!new_e->page_refs) {
               hk_sparse_bo_maybe_remove_locked(sa, new_e);
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!new_e->rw_page_refs) {
            new_e->rw_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->rw_page_refs));
            if (!new_e->rw_page_refs) {
               hk_sparse_bo_maybe_remove_locked(sa, new_e);
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!new_e->non_opt_img_page_refs) {
            new_e->non_opt_img_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->non_opt_img_page_refs));
            if (!new_e->non_opt_img_page_refs) {
               hk_sparse_bo_maybe_remove_locked(sa, new_e);
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (mem->sparse_direct_binds.next &&
             !list_is_empty(&mem->sparse_direct_binds) &&
             !new_e->direct_page_refs) {
            new_e->direct_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->direct_page_refs));
            if (!new_e->direct_page_refs) {
               hk_sparse_bo_maybe_remove_locked(sa, new_e);
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         const uint32_t c_first =
            (uint32_t)(va_first >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         const uint32_t c_last =
            (uint32_t)((va_first + pages - 1) >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         for (uint32_t ci = c_first; ci <= c_last; ++ci) {
            if (!tbl->chunks[ci]) {
               tbl->chunks[ci] = calloc(1, sizeof(*tbl->chunks[ci]));
               if (!tbl->chunks[ci]) {
                  hk_sparse_bo_maybe_remove_locked(sa, new_e);
                  hk_sparse_set_overflow_locked(sa);
                  break;
               }
            }
         }
      }
      if (sa->sparse_overflow) {
         for (uint32_t j = 0; j < bind->bindCount; ++j) {
            if (bind->pBinds[j].memory == VK_NULL_HANDLE)
               continue;
            struct hk_device_memory *m =
               hk_device_memory_from_handle(bind->pBinds[j].memory);
            const uint32_t k = hk_sparse_bo_key(m->bo);
            struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, k);
            if (e)
               hk_sparse_bo_maybe_remove_locked(sa, e);
         }
         first = hk_sparse_raise_sparse_locked(dev);
         simple_mtx_unlock(&sa->lock);
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
         return false;
      }
   }

   for (uint32_t i = 0; i < bind->bindCount && !sa->sparse_overflow; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0)
         continue;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > buf_pages || pages > buf_pages - va_first) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }

      struct hk_device_memory *mem =
         op->memory != VK_NULL_HANDLE
            ? hk_device_memory_from_handle(op->memory)
            : NULL;
      struct hk_sparse_bo_entry *new_e = NULL;
      uint64_t bo_first = 0;
      uint32_t new_key = 0;

      if (mem) {
         new_key = hk_sparse_bo_key(mem->bo);
         bo_first = op->memoryOffset / AIL_PAGESIZE;
         if (!new_key) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         new_e = hk_sparse_bo_get_or_create_locked(sa, new_key, mem->bo->size);
         if (!new_e || bo_first > new_e->num_pages ||
             pages > new_e->num_pages - bo_first) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         if (!new_e->page_refs) {
            new_e->page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->page_refs));
            if (!new_e->page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!new_e->rw_page_refs) {
            new_e->rw_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->rw_page_refs));
            if (!new_e->rw_page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!new_e->non_opt_img_page_refs) {
            new_e->non_opt_img_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->non_opt_img_page_refs));
            if (!new_e->non_opt_img_page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         new_e->bo = mem->bo;
         new_e->uapi_handle = mem->bo->uapi_handle;
         new_e->ro_bind_flags = agx_aurora_bind_cache_flags(&dev->dev, mem->bo);
         hk_sparse_register_mem_owner_locked(mem, new_e);
         if (!hk_sparse_materialize_mem_direct_locked(dev, mem, new_e)) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t ci = (uint32_t)(vp >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         const uint32_t si = (uint32_t)(vp & HK_SPARSE_ALIAS_CHUNK_MASK);
         struct hk_sparse_va_chunk *ch = tbl->chunks[ci];

         if (!mem) {
            if (!ch)
               continue;
            struct hk_sparse_va_slot *sl = &ch->slots[si];
            if (!sl->bo_key)
               continue;
            had_unbind = true;
            hk_sparse_unbind_slot_locked(sa, sl, NULL);
            if (--ch->bound_count == 0 && ch->pin_count == 0) {
               free(ch);
               tbl->chunks[ci] = NULL;
            }
            continue;
         }

         const uint32_t bp = (uint32_t)(bo_first + p);
         if (!ch) {
            ch = calloc(1, sizeof(*ch));
            if (!ch) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
            tbl->chunks[ci] = ch;
         }

         struct hk_sparse_va_slot *sl = &ch->slots[si];
         if (sl->bo_key == new_key && sl->bo_epoch == new_e->epoch &&
             sl->bo_page == bp && !sl->ro_only && !sl->opt_img)
            continue;

         if (sl->bo_key) {
            had_unbind = true;
            hk_sparse_unbind_slot_locked(sa, sl, new_e);
            ch->bound_count--;
         }

         sl->bo_key = new_key;
         sl->bo_page = bp;
         sl->bo_epoch = new_e->epoch;
         sl->ro_only = 0;
         sl->opt_img = 0;
         ch->bound_count++;

         hk_sparse_bind_page_locked(sa, new_e, bp, false, false);
      }
      if (new_e)
         hk_sparse_bo_maybe_remove_locked(sa, new_e);
   }

   if (had_unbind) {
      /* Defer any alias_live drop across concurrent VM_BINDs until this
       * call's kernel agx_bo_bind() has updated the page tables. */
      sa->pending_unbind_txns++;
      *deferred_drop = true;
   }

   const bool ok = !sa->sparse_overflow;
   if (sa->alias_events > 0 || sa->sparse_overflow)
      first = hk_sparse_raise_sparse_locked(dev);
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   if (sa->ro_alias_events > 0)
      hk_sparse_raise_ro_locked(dev);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
   return ok;
}

static inline bool
hk_sparse_slot_matches(const struct hk_sparse_va_table *tbl, uint64_t vp,
                       uint32_t bo_key, uint64_t bo_epoch, uint32_t bo_page)
{
   if (!tbl->chunks)
      return false;
   const uint32_t ci = (uint32_t)(vp >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
   if (ci >= tbl->num_chunks || !tbl->chunks[ci])
      return false;
   const uint32_t si = (uint32_t)(vp & HK_SPARSE_ALIAS_CHUNK_MASK);
   const struct hk_sparse_va_slot *sl = &tbl->chunks[ci]->slots[si];
   return sl->bo_key == bo_key && sl->bo_epoch == bo_epoch &&
          sl->bo_page == bo_page && !sl->ro_only && !sl->opt_img;
}

static void
hk_sparse_free_empty_chunks_for_bind(struct hk_sparse_va_table *tbl,
                                     uint64_t buf_pages,
                                     const VkSparseBufferMemoryBindInfo *bind)
{
   if (!tbl->chunks)
      return;
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0)
         continue;
      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > buf_pages || pages > buf_pages - va_first)
         continue;
      const uint32_t c_first =
         (uint32_t)(va_first >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      const uint32_t c_last =
         (uint32_t)((va_first + pages - 1) >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      for (uint32_t ci = c_first; ci <= c_last && ci < tbl->num_chunks; ++ci) {
         if (tbl->chunks[ci] && tbl->chunks[ci]->bound_count == 0 &&
             tbl->chunks[ci]->pin_count == 0) {
            free(tbl->chunks[ci]);
            tbl->chunks[ci] = NULL;
         }
      }
   }
}

static void
hk_sparse_unpin_chunks_for_bind(struct hk_sparse_va_table *tbl,
                                uint64_t buf_pages,
                                const VkSparseBufferMemoryBindInfo *bind)
{
   if (!tbl->chunks)
      return;
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0 || op->memory == VK_NULL_HANDLE)
         continue;
      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > buf_pages || pages > buf_pages - va_first)
         continue;
      const uint32_t c_first =
         (uint32_t)(va_first >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      const uint32_t c_last =
         (uint32_t)((va_first + pages - 1) >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      for (uint32_t ci = c_first; ci <= c_last && ci < tbl->num_chunks; ++ci) {
         assert(tbl->chunks[ci] && tbl->chunks[ci]->pin_count > 0);
         tbl->chunks[ci]->pin_count--;
      }
   }
}

static void
hk_sparse_release_tentative_locked(struct hk_sparse_alias *sa,
                                   const struct hk_sparse_va_table *tbl,
                                   const VkSparseBufferMemoryBindInfo *bind)
{
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0 || op->memory == VK_NULL_HANDLE)
         continue;

      struct hk_device_memory *mem =
         hk_device_memory_from_handle(op->memory);
      const uint32_t new_key = hk_sparse_bo_key(mem->bo);
      struct hk_sparse_bo_entry *new_e = hk_sparse_bo_find_locked(sa, new_key);
      if (!new_e || !new_e->page_refs)
         continue;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t bo_first = op->memoryOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t bp = (uint32_t)(bo_first + p);
         if (bp >= new_e->num_pages)
            break;
         if (hk_sparse_slot_matches(tbl, vp, new_key, new_e->epoch, bp))
            continue;

         hk_sparse_unbind_page_locked(sa, new_e, bp, false, false);
      }
   }
}

bool
hk_sparse_alias_prepare_buffer(struct hk_device *dev, struct hk_buffer *buffer,
                               const VkSparseBufferMemoryBindInfo *bind)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !buffer->va || bind->bindCount == 0)
      return true;

   bool first = false;
   simple_mtx_lock(&sa->lock);

   if (sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return false;
   }

   const uint64_t buf_pages = DIV_ROUND_UP(buffer->va->size_B, AIL_PAGESIZE);
   const uint64_t req_chunks =
      DIV_ROUND_UP(buf_pages, HK_SPARSE_ALIAS_CHUNK_PAGES);
   struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;

   if (!tbl->chunks) {
      if (req_chunks > UINT32_MAX ||
          !(tbl->chunks = calloc((size_t)req_chunks, sizeof(*tbl->chunks)))) {
         hk_sparse_set_overflow_locked(sa);
         first = hk_sparse_raise_sparse_locked(dev);
         simple_mtx_unlock(&sa->lock);
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
         return false;
      }
      tbl->num_chunks = (uint32_t)req_chunks;
   }

   /* Validate every bind and pre-allocate all chunks and BO entries before
    * taking tentative refs so an OOM leaves sparse_va_table untouched and
    * commit_buffer() cannot fail after bo_bind() succeeds. */
   for (uint32_t i = 0; i < bind->bindCount && !sa->sparse_overflow; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0)
         continue;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > buf_pages || pages > buf_pages - va_first) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }

      if (op->memory == VK_NULL_HANDLE)
         continue;

      struct hk_device_memory *mem =
         hk_device_memory_from_handle(op->memory);
      const uint32_t new_key = hk_sparse_bo_key(mem->bo);
      const uint64_t bo_first = op->memoryOffset / AIL_PAGESIZE;
      if (!new_key) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }
      struct hk_sparse_bo_entry *new_e =
         hk_sparse_bo_get_or_create_locked(sa, new_key, mem->bo->size);
      if (!new_e || bo_first > new_e->num_pages ||
          pages > new_e->num_pages - bo_first) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }
      if (!new_e->page_refs) {
         new_e->page_refs =
            calloc(new_e->num_pages, sizeof(*new_e->page_refs));
         if (!new_e->page_refs) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }
      if (!new_e->rw_page_refs) {
         new_e->rw_page_refs =
            calloc(new_e->num_pages, sizeof(*new_e->rw_page_refs));
         if (!new_e->rw_page_refs) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }
      if (!new_e->non_opt_img_page_refs) {
         new_e->non_opt_img_page_refs =
            calloc(new_e->num_pages, sizeof(*new_e->non_opt_img_page_refs));
         if (!new_e->non_opt_img_page_refs) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }
      if (mem->sparse_direct_binds.next &&
          !list_is_empty(&mem->sparse_direct_binds) &&
          !new_e->direct_page_refs) {
         new_e->direct_page_refs =
            calloc(new_e->num_pages, sizeof(*new_e->direct_page_refs));
         if (!new_e->direct_page_refs) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }
      const uint32_t c_first =
         (uint32_t)(va_first >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      const uint32_t c_last =
         (uint32_t)((va_first + pages - 1) >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      for (uint32_t ci = c_first; ci <= c_last; ++ci) {
         if (!tbl->chunks[ci]) {
            tbl->chunks[ci] = calloc(1, sizeof(*tbl->chunks[ci]));
            if (!tbl->chunks[ci]) {
               hk_sparse_bo_maybe_remove_locked(sa, new_e);
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
      }
   }

   if (sa->sparse_overflow) {
      hk_sparse_free_empty_chunks_for_bind(tbl, buf_pages, bind);
      for (uint32_t j = 0; j < bind->bindCount; ++j) {
         if (bind->pBinds[j].size == 0 ||
             bind->pBinds[j].memory == VK_NULL_HANDLE)
            continue;
         struct hk_device_memory *m =
            hk_device_memory_from_handle(bind->pBinds[j].memory);
         const uint32_t k = hk_sparse_bo_key(m->bo);
         struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, k);
         if (e)
            hk_sparse_bo_maybe_remove_locked(sa, e);
      }
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return false;
   }

   /* Take tentative refs on every newly mapped BO page before bo_bind() so
    * alias_live rises (and recorded command buffers are patched) before any
    * aliased PTE enters the kernel, while leaving tbl and old slots intact
    * until commit_buffer() runs after bo_bind() succeeds. */
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0 || op->memory == VK_NULL_HANDLE)
         continue;

      struct hk_device_memory *mem =
         hk_device_memory_from_handle(op->memory);
      const uint32_t new_key = hk_sparse_bo_key(mem->bo);
      struct hk_sparse_bo_entry *new_e = hk_sparse_bo_find_locked(sa, new_key);
      assert(new_e && new_e->page_refs && new_e->rw_page_refs &&
             new_e->non_opt_img_page_refs);
      new_e->bo = mem->bo;
      new_e->uapi_handle = mem->bo->uapi_handle;
      new_e->ro_bind_flags = agx_aurora_bind_cache_flags(&dev->dev, mem->bo);
      hk_sparse_register_mem_owner_locked(mem, new_e);
      bool direct_ok = hk_sparse_materialize_mem_direct_locked(dev, mem, new_e);
      assert(direct_ok);
      (void)direct_ok;
      new_e->pin_count++;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t bo_first = op->memoryOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      const uint32_t c_first =
         (uint32_t)(va_first >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      const uint32_t c_last =
         (uint32_t)((va_first + pages - 1) >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
      for (uint32_t ci = c_first; ci <= c_last; ++ci) {
         assert(tbl->chunks[ci] != NULL);
         tbl->chunks[ci]->pin_count++;
      }

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t bp = (uint32_t)(bo_first + p);
         if (hk_sparse_slot_matches(tbl, vp, new_key, new_e->epoch, bp))
            continue;

         hk_sparse_bind_page_locked(sa, new_e, bp, false, false);
      }
   }

   if (sa->alias_events > 0)
      first = hk_sparse_raise_sparse_locked(dev);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   return true;
}

void
hk_sparse_alias_commit_buffer(struct hk_device *dev, struct hk_buffer *buffer,
                              const VkSparseBufferMemoryBindInfo *bind)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !buffer->va || bind->bindCount == 0)
      return;

   const uint64_t buf_pages = DIV_ROUND_UP(buffer->va->size_B, AIL_PAGESIZE);
   struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;
   bool first = false;
   bool opt_img_first = false;

   simple_mtx_lock(&sa->lock);

   /* 1. Release tentative refs against the still-unmodified tbl while every
    *    BO entry referenced by bind remains pinned. */
   hk_sparse_release_tentative_locked(sa, tbl, bind);

   /* 2. Apply the committed kernel bind to tbl. All chunks and BO entries
    *    were pre-allocated in prepare_buffer(), so this succeeds even if
    *    another resource triggered sparse_overflow concurrently. */
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0)
         continue;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      struct hk_device_memory *mem =
         op->memory != VK_NULL_HANDLE
            ? hk_device_memory_from_handle(op->memory)
            : NULL;
      struct hk_sparse_bo_entry *new_e = NULL;
      uint64_t bo_first = 0;
      uint32_t new_key = 0;

      if (mem) {
         new_key = hk_sparse_bo_key(mem->bo);
         bo_first = op->memoryOffset / AIL_PAGESIZE;
         new_e = hk_sparse_bo_find_locked(sa, new_key);
         assert(new_e && new_e->page_refs && new_e->rw_page_refs &&
             new_e->non_opt_img_page_refs);
      }

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t ci = (uint32_t)(vp >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         const uint32_t si = (uint32_t)(vp & HK_SPARSE_ALIAS_CHUNK_MASK);
         struct hk_sparse_va_chunk *ch = tbl->chunks[ci];

         if (!mem) {
            if (!ch)
               continue;
            struct hk_sparse_va_slot *sl = &ch->slots[si];
            if (!sl->bo_key)
               continue;
            hk_sparse_unbind_slot_locked(sa, sl, NULL);
            ch->bound_count--;
            continue;
         }

         assert(ch != NULL);
         const uint32_t bp = (uint32_t)(bo_first + p);
         struct hk_sparse_va_slot *sl = &ch->slots[si];
         if (sl->bo_key == new_key && sl->bo_epoch == new_e->epoch &&
             sl->bo_page == bp && !sl->ro_only && !sl->opt_img)
            continue;

         if (sl->bo_key) {
            hk_sparse_unbind_slot_locked(sa, sl, new_e);
            ch->bound_count--;
         }

         sl->bo_key = new_key;
         sl->bo_page = bp;
         sl->bo_epoch = new_e->epoch;
         sl->ro_only = 0;
         sl->opt_img = 0;
         ch->bound_count++;

         hk_sparse_bind_page_locked(sa, new_e, bp, false, false);
      }
   }

   /* 3. Unpin chunks/BOs and free any chunks emptied by unbinds. */
   hk_sparse_unpin_chunks_for_bind(tbl, buf_pages, bind);
   hk_sparse_free_empty_chunks_for_bind(tbl, buf_pages, bind);
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0 || op->memory == VK_NULL_HANDLE)
         continue;
      struct hk_device_memory *mem =
         hk_device_memory_from_handle(op->memory);
      struct hk_sparse_bo_entry *e =
         hk_sparse_bo_find_locked(sa, hk_sparse_bo_key(mem->bo));
      if (e) {
         assert(e->pin_count > 0);
         e->pin_count--;
         hk_sparse_bo_maybe_remove_locked(sa, e);
      }
   }

   if (sa->alias_events > 0 || sa->sparse_overflow)
      first = hk_sparse_raise_sparse_locked(dev);
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   if (sa->ro_alias_events > 0)
      hk_sparse_raise_ro_locked(dev);
   hk_sparse_drop_sparse_locked(dev);
   hk_sparse_drop_opt_img_locked(dev);
   hk_sparse_drop_ro_locked(dev);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
}

void
hk_sparse_alias_abort_buffer(struct hk_device *dev, struct hk_buffer *buffer,
                             const VkSparseBufferMemoryBindInfo *bind)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !buffer->va || bind->bindCount == 0)
      return;

   const uint64_t buf_pages = DIV_ROUND_UP(buffer->va->size_B, AIL_PAGESIZE);
   struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;
   bool first = false;
   bool opt_img_first = false;

   simple_mtx_lock(&sa->lock);

   /* Leave tbl untouched so a subsequent lazy RO-shadow promotion replays
    * only mappings that actually committed to the kernel. Release tentative
    * refs, clean up any empty chunks/BO entries created during prepare, and
    * fail safe via sparse_overflow. */
   hk_sparse_release_tentative_locked(sa, tbl, bind);
   hk_sparse_unpin_chunks_for_bind(tbl, buf_pages, bind);
   hk_sparse_free_empty_chunks_for_bind(tbl, buf_pages, bind);
   for (uint32_t i = 0; i < bind->bindCount; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0 || op->memory == VK_NULL_HANDLE)
         continue;
      struct hk_device_memory *mem =
         hk_device_memory_from_handle(op->memory);
      struct hk_sparse_bo_entry *e =
         hk_sparse_bo_find_locked(sa, hk_sparse_bo_key(mem->bo));
      if (e) {
         assert(e->pin_count > 0);
         e->pin_count--;
         hk_sparse_bo_maybe_remove_locked(sa, e);
      }
   }

   hk_sparse_set_overflow_locked(sa);
   first = hk_sparse_raise_sparse_locked(dev);
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   if (sa->ro_alias_events > 0)
      hk_sparse_raise_ro_locked(dev);
   hk_sparse_drop_opt_img_locked(dev);
   hk_sparse_drop_ro_locked(dev);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
}

void
hk_sparse_alias_bind_ops(struct hk_device *dev,
                         struct hk_sparse_va_table *tbl,
                         uint64_t va_size_B,
                         const struct hk_sparse_alias_bind_op *ops,
                         uint32_t op_count,
                         const struct hk_image *image,
                         bool *deferred_drop)
{
   *deferred_drop = false;
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !tbl || va_size_B == 0 || op_count == 0)
      return;

   const bool opt_img =
      image != NULL && image->vk.tiling == VK_IMAGE_TILING_OPTIMAL;
   bool first = false;
   bool opt_img_first = false;
   bool had_unbind = false;
   simple_mtx_lock(&sa->lock);
   const bool ro_only =
      image != NULL &&
      __atomic_load_n(&image->sparse_ro_only, __ATOMIC_ACQUIRE) != 0;

   if (sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return;
   }

   const uint64_t va_pages = DIV_ROUND_UP(va_size_B, AIL_PAGESIZE);
   const uint64_t req_chunks =
      DIV_ROUND_UP(va_pages, HK_SPARSE_ALIAS_CHUNK_PAGES);

   if (!tbl->chunks) {
      if (req_chunks > UINT32_MAX ||
          !(tbl->chunks = calloc((size_t)req_chunks, sizeof(*tbl->chunks)))) {
         hk_sparse_set_overflow_locked(sa);
         first = hk_sparse_raise_sparse_locked(dev);
         simple_mtx_unlock(&sa->lock);
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
         return;
      }
      tbl->num_chunks = (uint32_t)req_chunks;
   }

   for (uint32_t i = 0; i < op_count && !sa->sparse_overflow; ++i) {
      const struct hk_sparse_alias_bind_op *op = &ops[i];
      if (op->size == 0)
         continue;

      if ((op->resource_offset % AIL_PAGESIZE) != 0 ||
          (op->mem && (op->memory_offset % AIL_PAGESIZE) != 0)) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }

      const uint64_t va_first = op->resource_offset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > va_pages || pages > va_pages - va_first) {
         hk_sparse_set_overflow_locked(sa);
         break;
      }

      struct hk_device_memory *mem = op->mem;
      struct hk_sparse_bo_entry *new_e = NULL;
      uint64_t bo_first = 0;
      uint32_t new_key = 0;

      if (mem) {
         if (!mem->bo) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         new_key = hk_sparse_bo_key(mem->bo);
         bo_first = op->memory_offset / AIL_PAGESIZE;
         if (!new_key) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         new_e = hk_sparse_bo_get_or_create_locked(sa, new_key, mem->bo->size);
         if (!new_e || bo_first > new_e->num_pages ||
             pages > new_e->num_pages - bo_first) {
            hk_sparse_set_overflow_locked(sa);
            break;
         }
         if (!new_e->page_refs) {
            new_e->page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->page_refs));
            if (!new_e->page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!ro_only && !new_e->rw_page_refs) {
            new_e->rw_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->rw_page_refs));
            if (!new_e->rw_page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         if (!opt_img && !new_e->non_opt_img_page_refs) {
            new_e->non_opt_img_page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->non_opt_img_page_refs));
            if (!new_e->non_opt_img_page_refs) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
         }
         new_e->bo = mem->bo;
         new_e->uapi_handle = mem->bo->uapi_handle;
         new_e->ro_bind_flags = agx_aurora_bind_cache_flags(&dev->dev, mem->bo);
         hk_sparse_register_mem_owner_locked(mem, new_e);
         if (!hk_sparse_materialize_mem_direct_locked(dev, mem, new_e)) {
            hk_sparse_bo_maybe_remove_locked(sa, new_e);
            hk_sparse_set_overflow_locked(sa);
            break;
         }
      }

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t ci = (uint32_t)(vp >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         const uint32_t si = (uint32_t)(vp & HK_SPARSE_ALIAS_CHUNK_MASK);
         struct hk_sparse_va_chunk *ch = tbl->chunks[ci];

         if (!mem) {
            if (!ch)
               continue;
            struct hk_sparse_va_slot *sl = &ch->slots[si];
            if (!sl->bo_key)
               continue;
            had_unbind = true;
            hk_sparse_unbind_slot_locked(sa, sl, NULL);
            if (--ch->bound_count == 0 && ch->pin_count == 0) {
               free(ch);
               tbl->chunks[ci] = NULL;
            }
            continue;
         }

         const uint32_t bp = (uint32_t)(bo_first + p);
         if (!ch) {
            ch = calloc(1, sizeof(*ch));
            if (!ch) {
               hk_sparse_set_overflow_locked(sa);
               break;
            }
            tbl->chunks[ci] = ch;
         }

         struct hk_sparse_va_slot *sl = &ch->slots[si];
         if (sl->bo_key == new_key && sl->bo_epoch == new_e->epoch &&
             sl->bo_page == bp && sl->ro_only == (ro_only ? 1u : 0u) &&
             sl->opt_img == (opt_img ? 1u : 0u))
            continue;

         if (sl->bo_key) {
            had_unbind = true;
            hk_sparse_unbind_slot_locked(sa, sl, new_e);
            ch->bound_count--;
         }

         sl->bo_key = new_key;
         sl->bo_page = bp;
         sl->bo_epoch = new_e->epoch;
         sl->ro_only = ro_only ? 1u : 0u;
         sl->opt_img = opt_img ? 1u : 0u;
         ch->bound_count++;

         hk_sparse_bind_page_locked(sa, new_e, bp, ro_only, opt_img);
      }
      if (new_e)
         hk_sparse_bo_maybe_remove_locked(sa, new_e);
   }

   if (had_unbind) {
      /* Defer any alias_live drop across concurrent VM_BINDs until this
       * call's kernel agx_bo_bind() has updated the page tables. */
      sa->pending_unbind_txns++;
      *deferred_drop = true;
   }

   if (sa->alias_events > 0 || sa->sparse_overflow)
      first = hk_sparse_raise_sparse_locked(dev);
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   if (sa->ro_alias_events > 0)
      hk_sparse_raise_ro_locked(dev);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
}

void
hk_sparse_alias_promote_image_rw(struct hk_device *dev, struct hk_image *image)
{
   if (!image || !image->sparse_lazy_storage_ro ||
       __atomic_load_n(&image->sparse_ro_only, __ATOMIC_ACQUIRE) == 0)
      return;

   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized) {
      __atomic_store_n(&image->sparse_ro_only, 0u, __ATOMIC_RELEASE);
      return;
   }

   bool first = false;
   bool opt_img_first = false;
   simple_mtx_lock(&sa->lock);
   if (__atomic_load_n(&image->sparse_ro_only, __ATOMIC_RELAXED) == 0) {
      simple_mtx_unlock(&sa->lock);
      return;
   }

   if (!sa->sparse_overflow) {
      for (uint8_t p = 0; p < image->plane_count && !sa->sparse_overflow; ++p) {
         struct hk_image_plane *plane = &image->planes[p];
         struct hk_sparse_va_table *tbl = &plane->sparse_va_table;
         if (!plane->sparse_alias_tracked || !tbl->chunks)
            continue;
         for (uint32_t c = 0; c < tbl->num_chunks && !sa->sparse_overflow; ++c) {
            struct hk_sparse_va_chunk *ch = tbl->chunks[c];
            if (!ch || !ch->bound_count)
               continue;
            for (uint32_t i = 0; i < HK_SPARSE_ALIAS_CHUNK_PAGES; ++i) {
               struct hk_sparse_va_slot *sl = &ch->slots[i];
               if (!sl->bo_key || !sl->ro_only)
                  continue;
               struct hk_sparse_bo_entry *e =
                  hk_sparse_bo_find_locked(sa, sl->bo_key);
               if (e && e->epoch == sl->bo_epoch && e->page_refs &&
                   sl->bo_page < e->num_pages) {
                  if (!e->rw_page_refs) {
                     e->rw_page_refs =
                        calloc(e->num_pages, sizeof(*e->rw_page_refs));
                     if (!e->rw_page_refs) {
                        hk_sparse_set_overflow_locked(sa);
                        break;
                     }
                  }
                  const uint32_t bp = sl->bo_page;
                  const uint32_t tot = e->page_refs[bp];
                  const uint32_t old_rw = e->rw_page_refs[bp];
                  const uint32_t new_rw =
                     old_rw < UINT32_MAX ? old_rw + 1u : old_rw;
                  const uint32_t non_opt =
                     e->non_opt_img_page_refs ? e->non_opt_img_page_refs[bp] : 0;
                  const uint32_t dir =
                     e->direct_page_refs ? e->direct_page_refs[bp] : 0;
                  e->rw_page_refs[bp] = new_rw;
                  hk_sparse_page_account(sa, e, tot, old_rw, non_opt, dir,
                                         tot, new_rw, non_opt, dir);
               }
               sl->ro_only = 0;
            }
         }
      }
   }

   /* Raise alias_live / opt_img_alias_live before clearing sparse_ro_only so
    * any thread that observes sparse_ro_only == 0 (ACQUIRE) already observes
    * the elevated live alias counter. */
   if (sa->alias_events > 0 || sa->sparse_overflow)
      first = hk_sparse_raise_sparse_locked(dev);
   if (sa->opt_img_alias_events > 0)
      opt_img_first = hk_sparse_raise_opt_img_locked(dev);
   hk_sparse_drop_ro_locked(dev);
   __atomic_store_n(&image->sparse_ro_only, 0u, __ATOMIC_RELEASE);

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
   if (opt_img_first)
      hk_device_opt_img_alias_began(dev);
}

void
hk_sparse_alias_commit_drop(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized)
      return;
   simple_mtx_lock(&sa->lock);
   if (sa->pending_unbind_txns > 0)
      sa->pending_unbind_txns--;
   hk_sparse_drop_sparse_locked(dev);
   hk_sparse_drop_opt_img_locked(dev);
   hk_sparse_drop_ro_locked(dev);
   simple_mtx_unlock(&sa->lock);
}

void
hk_sparse_alias_mark_overflow(struct hk_device *dev, bool had_pending_txn)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized)
      return;
   simple_mtx_lock(&sa->lock);
   if (had_pending_txn && sa->pending_unbind_txns > 0)
      sa->pending_unbind_txns--;
   hk_sparse_set_overflow_locked(sa);
   bool first = hk_sparse_raise_sparse_locked(dev);
   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

static bool
hk_sparse_append_ro_run(struct hk_device *dev, uint64_t ro_addr,
                        const struct hk_sparse_bo_entry *e,
                        uint64_t run_va_page, uint32_t run_bo_page,
                        uint64_t run_pages, struct agx_bo **last_ref_bo,
                        struct util_dynarray *ops, struct util_dynarray *refs)
{
   if (!e || !run_pages)
      return true;

   const uint64_t addr = ro_addr + run_va_page * AIL_PAGESIZE;
   const uint64_t range = run_pages * AIL_PAGESIZE;
   if (agx_va_overlaps_runtime_graph_hole(dev->dev.chip, addr, range))
      return false;

   struct drm_asahi_gem_bind_op *op =
      util_dynarray_grow_bytes(ops, 1, sizeof(*op));
   if (!op)
      return false;
   *op = (struct drm_asahi_gem_bind_op){
      .handle = e->uapi_handle,
      .flags = DRM_ASAHI_BIND_READ | e->ro_bind_flags,
      .addr = addr,
      .offset = (uint64_t)run_bo_page * AIL_PAGESIZE,
      .range = range,
   };

   if (e->bo != *last_ref_bo && p_atomic_read(&e->bo->refcnt) > 0) {
      struct agx_bo **slot = util_dynarray_grow_bytes(refs, 1, sizeof(*slot));
      if (!slot)
         return false;
      agx_bo_reference(e->bo);
      *slot = e->bo;
      *last_ref_bo = e->bo;
   }
   return true;
}

bool
hk_sparse_alias_collect_ro_binds(struct hk_device *dev,
                                 const struct hk_buffer *buffer,
                                 uint64_t ro_addr, uint64_t vma_size_B,
                                 struct util_dynarray *ops,
                                 struct util_dynarray *refs)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   const struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;
   if (!sa->initialized || !tbl->chunks)
      return true;

   const uint64_t max_pages = DIV_ROUND_UP(vma_size_B, AIL_PAGESIZE);
   const struct hk_sparse_bo_entry *run_e = NULL;
   uint64_t run_va_page = 0;
   uint32_t run_bo_page = 0;
   uint64_t run_pages = 0;
   struct agx_bo *last_ref_bo = NULL;
   bool ok = true;

   simple_mtx_lock(&sa->lock);
   for (uint32_t c = 0; c < tbl->num_chunks && ok; ++c) {
      const struct hk_sparse_va_chunk *ch = tbl->chunks[c];
      if (!ch || !ch->bound_count) {
         if (run_pages) {
            ok = hk_sparse_append_ro_run(dev, ro_addr, run_e, run_va_page,
                                         run_bo_page, run_pages, &last_ref_bo,
                                         ops, refs);
            run_e = NULL;
            run_pages = 0;
         }
         continue;
      }

      const uint64_t base_vp = (uint64_t)c << HK_SPARSE_ALIAS_CHUNK_SHIFT;
      for (uint32_t i = 0; i < HK_SPARSE_ALIAS_CHUNK_PAGES && ok; ++i) {
         const uint64_t vp = base_vp + i;
         if (vp >= max_pages) {
            c = tbl->num_chunks;
            break;
         }

         const struct hk_sparse_va_slot *sl = &ch->slots[i];
         const struct hk_sparse_bo_entry *e = NULL;
         if (sl->bo_key) {
            e = hk_sparse_bo_find_locked(sa, sl->bo_key);
            if (!e || e->epoch != sl->bo_epoch || !e->bo || !e->uapi_handle)
               e = NULL;
         }

         if (!e) {
            if (run_pages) {
               ok = hk_sparse_append_ro_run(dev, ro_addr, run_e, run_va_page,
                                            run_bo_page, run_pages,
                                            &last_ref_bo, ops, refs);
               run_e = NULL;
               run_pages = 0;
            }
            continue;
         }

         if (run_e == e && vp == run_va_page + run_pages &&
             sl->bo_page == run_bo_page + run_pages) {
            run_pages++;
            continue;
         }

         if (run_pages) {
            ok = hk_sparse_append_ro_run(dev, ro_addr, run_e, run_va_page,
                                         run_bo_page, run_pages, &last_ref_bo,
                                         ops, refs);
            if (!ok)
               break;
         }
         run_e = e;
         run_va_page = vp;
         run_bo_page = sl->bo_page;
         run_pages = 1;
      }
   }

   if (ok && run_pages) {
      ok = hk_sparse_append_ro_run(dev, ro_addr, run_e, run_va_page,
                                   run_bo_page, run_pages, &last_ref_bo, ops,
                                   refs);
   }
   simple_mtx_unlock(&sa->lock);
   return ok;
}

static void
hk_sparse_unbind_direct_locked(struct hk_sparse_alias *sa,
                               struct hk_sparse_direct_bind *bind)
{
   struct hk_device_memory *mem = bind->mem;
   if (!mem)
      return;

   list_del(&bind->link);
   p_atomic_set(&bind->mem, NULL);
   p_atomic_dec(&mem->sparse_direct_bind_live);

   if (bind->counted_in_bo && mem->bo) {
      const uint32_t key = hk_sparse_bo_key(mem->bo);
      struct hk_sparse_bo_entry *e =
         key ? hk_sparse_bo_find_locked(sa, key) : NULL;
      hk_sparse_unapply_direct_range_locked(sa, e, bind);
      if (e)
         hk_sparse_bo_maybe_remove_locked(sa, e);
   } else {
      bind->counted_in_bo = false;
      bind->bo_epoch = 0;
   }
}

void
hk_sparse_alias_bind_direct(struct hk_device *dev,
                            struct hk_sparse_direct_bind *bind,
                            struct hk_device_memory *mem,
                            uint64_t offset_B, uint64_t size_B)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !bind || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);
   if (!key)
      return;

   if (size_B == 0)
      return;

   const uint64_t bo_pages64 = DIV_ROUND_UP(mem->bo->size, AIL_PAGESIZE);
   if (bo_pages64 == 0 || bo_pages64 > UINT32_MAX ||
       offset_B >= mem->bo->size || size_B > UINT64_MAX - offset_B) {
      bool first = false;
      simple_mtx_lock(&sa->lock);
      p_atomic_set(&mem->sparse_direct_ever_tracked, true);
      hk_sparse_set_overflow_locked(sa);
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return;
   }

   const uint64_t first_page64 = offset_B / AIL_PAGESIZE;
   const uint64_t end_B = MIN2(offset_B + size_B, mem->bo->size);
   const uint64_t last_page64 = (end_B - 1u) / AIL_PAGESIZE;
   const uint32_t first_page = (uint32_t)first_page64;
   const uint32_t page_count = (uint32_t)(last_page64 - first_page64 + 1u);
   const bool shared_bo =
      (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) != 0;

   bool first = false;
   simple_mtx_lock(&sa->lock);
   p_atomic_set(&mem->sparse_direct_ever_tracked, true);

   if (bind->mem)
      hk_sparse_unbind_direct_locked(sa, bind);

   if (sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return;
   }

   if (!mem->sparse_direct_binds.next)
      list_inithead(&mem->sparse_direct_binds);

   bind->first_page = first_page;
   bind->page_count = page_count;
   bind->bo_epoch = 0;
   bind->counted_in_bo = false;
   list_addtail(&bind->link, &mem->sparse_direct_binds);
   p_atomic_set(&bind->mem, mem);
   p_atomic_inc(&mem->sparse_direct_bind_live);

   struct hk_sparse_bo_entry *e = NULL;
   if (sa->bo_count > 0)
      e = hk_sparse_bo_find_locked(sa, key);
   if (!e && shared_bo) {
      e = hk_sparse_bo_get_or_create_locked(sa, key, mem->bo->size);
      if (!e)
         hk_sparse_set_overflow_locked(sa);
   }

   if (e) {
      if (hk_sparse_apply_direct_range_locked(sa, e, bind)) {
         e->bo = mem->bo;
         e->uapi_handle = mem->bo->uapi_handle;
         e->ro_bind_flags = agx_aurora_bind_cache_flags(&dev->dev, mem->bo);
         hk_sparse_register_mem_owner_locked(mem, e);
      } else {
         hk_sparse_bo_maybe_remove_locked(sa, e);
         hk_sparse_set_overflow_locked(sa);
      }
   }

   if (sa->alias_events > 0 || sa->sparse_overflow)
      first = hk_sparse_raise_sparse_locked(dev);
   simple_mtx_unlock(&sa->lock);

   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

void
hk_sparse_alias_unbind_direct(struct hk_device *dev,
                              struct hk_sparse_direct_bind *bind)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !bind || !p_atomic_read(&bind->mem))
      return;

   simple_mtx_lock(&sa->lock);
   if (bind->mem) {
      hk_sparse_unbind_direct_locked(sa, bind);
      hk_sparse_drop_sparse_locked(dev);
   }
   simple_mtx_unlock(&sa->lock);
}

void
hk_sparse_alias_note_direct_bind(struct hk_device *dev,
                                 struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);
   if (!key)
      return;

   bool first = false;
   simple_mtx_lock(&sa->lock);
   if (!mem->sparse_direct_bind_counted) {
      struct hk_sparse_bo_entry *e =
         hk_sparse_bo_get_or_create_locked(sa, key, mem->bo->size);
      if (!e) {
         hk_sparse_set_overflow_locked(sa);
         first = hk_sparse_raise_sparse_locked(dev);
      } else {
         e->bo = mem->bo;
         e->uapi_handle = mem->bo->uapi_handle;
         e->ro_bind_flags = agx_aurora_bind_cache_flags(&dev->dev, mem->bo);
         hk_sparse_register_mem_owner_locked(mem, e);
         hk_sparse_mark_direct_locked(dev, mem, e);
         if (sa->alias_events > 0)
            first = hk_sparse_raise_sparse_locked(dev);
      }
   }
   simple_mtx_unlock(&sa->lock);

   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

void
hk_sparse_alias_memory_free(struct hk_device *dev, struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);
   if (!key)
      return;

   simple_mtx_lock(&sa->lock);
   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, key);
   if (mem->sparse_direct_binds.next) {
      list_for_each_entry_safe(struct hk_sparse_direct_bind, b,
                               &mem->sparse_direct_binds, link) {
         list_del(&b->link);
         p_atomic_set(&b->mem, NULL);
         p_atomic_dec(&mem->sparse_direct_bind_live);
         hk_sparse_unapply_direct_range_locked(sa, e, b);
      }
   }
   if (e) {
      if (mem->sparse_direct_bind_counted) {
         mem->sparse_direct_bind_counted = false;
         if (e->whole_bo_direct_binds > 0)
            e->whole_bo_direct_binds--;
         if (e->whole_bo_direct_binds == 0 && e->direct_alias_on) {
            e->direct_alias_on = false;
            sa->alias_events--;
         }
      }
      /* Retire the BO entry when the final registered VkDeviceMemory owner is
       * freed even if sparse VA slots still refer to it or transient BO
       * references (such as hk_sparse_alias_collect_ro_binds()) are in flight:
       * the BO cache or kernel may reuse this GEM handle as soon as all
       * references drop, and per-entry epochs prevent stale slots from
       * touching a future BO on later unbind or buffer destruction. */
      bool was_owner = false;
      if (mem->sparse_bo_owner_epoch == e->epoch) {
         was_owner = true;
         if (e->mem_owner_count > 0)
            e->mem_owner_count--;
      }
      mem->sparse_bo_owner_epoch = 0;
      const bool last_bo_owner = was_owner && e->mem_owner_count == 0;
      if (last_bo_owner) {
         e->bo = NULL;
         e->uapi_handle = 0;
      }
      if (last_bo_owner && e->whole_bo_direct_binds == 0 &&
          e->direct_range_binds == 0 && e->pin_count == 0 &&
          e->total_bound > 0) {
         const uint64_t drop_al = e->aliased_pages + e->direct_aliased_pages;
         if (drop_al <= sa->alias_events)
            sa->alias_events -= drop_al;
         else
            sa->alias_events = 0;
         if (e->opt_img_aliased_pages <= sa->opt_img_alias_events)
            sa->opt_img_alias_events -= e->opt_img_aliased_pages;
         else
            sa->opt_img_alias_events = 0;
         if (e->ro_aliased_pages <= sa->ro_alias_events)
            sa->ro_alias_events -= e->ro_aliased_pages;
         else
            sa->ro_alias_events = 0;
         e->aliased_pages = 0;
         e->opt_img_aliased_pages = 0;
         e->direct_aliased_pages = 0;
         e->ro_aliased_pages = 0;
         e->total_bound = 0;
      }
      hk_sparse_bo_maybe_remove_locked(sa, e);
      hk_sparse_drop_sparse_locked(dev);
      hk_sparse_drop_opt_img_locked(dev);
      hk_sparse_drop_ro_locked(dev);
   } else {
      mem->sparse_direct_bind_counted = false;
      mem->sparse_bo_owner_epoch = 0;
   }
   simple_mtx_unlock(&sa->lock);
}
