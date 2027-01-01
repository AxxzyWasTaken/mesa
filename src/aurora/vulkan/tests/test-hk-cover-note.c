/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Noting writes for the coverage proofs (hk_cover_note_range(),
 * hk_cover_address_write()): once the device has physical writes, notes for
 * memory with a device address take no lock, and no proof may change by that.
 *
 * Also the index of the upload shadows of an allocation: every query has to
 * give the answer of a walk of all of them.
 *
 * With the argument "bench", prints the cost of the notes behind storage
 * descriptors instead, and with "bench-shadows" that of recording a copy into
 * memory with many shadows. No Vulkan device is created.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hk_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_draw_coverage.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define VA_BASE  UINT64_C(0x1000000000)
#define VA_STEP  UINT64_C(0x10000000)
#define MEM_SIZE UINT64_C(0x8000000)

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   unsigned count;
   struct hk_device_memory *mem;
   struct agx_bo *bo;
   struct agx_va *va;
};

static struct fixture *
fixture_create(unsigned count, uint64_t mem_size)
{
   struct fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   f->count = count;
   f->mem = calloc(count, sizeof(*f->mem));
   f->bo = calloc(count, sizeof(*f->bo));
   f->va = calloc(count, sizeof(*f->va));
   CHECK(f->mem && f->bo && f->va);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.dev.chip = f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.physical = &f->pdev.vk;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.dev.ops.bo_mmap_independent = true;
   simple_mtx_init(&f->dev.image_va_binds_lock, mtx_plain);
   rb_tree_init(&f->dev.cover_inputs);

   for (unsigned i = 0; i < count; ++i) {
      struct hk_device_memory *mem = &f->mem[i];
      f->va[i].addr = VA_BASE + i * VA_STEP;
      f->va[i].size_B = f->bo[i].size = mem_size;
      f->bo[i].va = &f->va[i];
      mem->vk.base.device = &f->dev.vk;
      mem->vk.size = mem->cover_size = mem_size;
      mem->bo = &f->bo[i];
      mem->cover_bda = true;
      simple_mtx_init(&mem->shader_reach.lock, mtx_plain);
      rb_tree_insert(&f->dev.cover_inputs, &mem->cover_node,
                     hk_cover_input_order);
   }
   return f;
}

static void
fixture_destroy(struct fixture *f)
{
   for (unsigned i = 0; i < f->count; ++i) {
      util_dynarray_fini(&f->mem[i].cover_retired_ranges);
      util_dynarray_fini(&f->mem[i].cover_writes);
      simple_mtx_destroy(&f->mem[i].shader_reach.lock);
   }
   simple_mtx_destroy(&f->dev.image_va_binds_lock);
   free(f->mem);
   free(f->bo);
   free(f->va);
   free(f);
}

static uint32_t
rnd(uint32_t *state)
{
   *state ^= *state << 13;
   *state ^= *state >> 17;
   *state ^= *state << 5;
   return *state;
}

/* The same notes for each byte, without locks or short ways: an interval takes
 * the cause of the last write to it, except that a buffer usage stays. */
#define MODEL_SIZE 1024
struct model {
   uint8_t cause[MODEL_SIZE];
};

static void
model_note(struct model *m, unsigned lo, unsigned hi, uint8_t cause)
{
   while (lo > 0 && m->cause[lo - 1])
      lo--;
   while (hi < MODEL_SIZE && m->cause[hi])
      hi++;
   for (unsigned i = lo; i < hi; ++i) {
      if (m->cause[i] == HK_COVER_WRITE_USAGE)
         cause = HK_COVER_WRITE_USAGE;
   }
   memset(&m->cause[lo], cause, hi - lo);
}

static bool
rejected(struct hk_device_memory *mem, unsigned offset, unsigned size)
{
   const struct hk_cover_input input = {mem, offset, size};
   return hk_cover_input_miss(input) != NULL;
}

/* A proof must be rejected for the same bytes as in the model, and for all
 * bytes with a device address after a physical write, whenever that comes. */
static void
test_same_proofs(void)
{
   static const enum hk_cover_write_cause causes[] = {
      HK_COVER_WRITE_STORAGE, HK_COVER_WRITE_BDA,   HK_COVER_WRITE_COPY,
      HK_COVER_WRITE_FILL,    HK_COVER_WRITE_IMAGE, HK_COVER_WRITE_USAGE,
   };
   uint32_t seed = 0x9e3779b9;

   for (unsigned round = 0; round < 1500; ++round) {
      struct fixture *f = fixture_create(2, MODEL_SIZE);
      struct model m[2] = {0};
      const unsigned physical_at = rnd(&seed) % 48;
      /* The usage of a buffer can come after notes in the same memory. */
      const unsigned bda_at = rnd(&seed) % 48;
      f->mem[0].cover_bda = f->mem[1].cover_bda = false;

      for (unsigned step = 0; step < 32; ++step) {
         f->dev.cover_physical_writes |= step == physical_at;
         f->mem[1].cover_bda |= step == bda_at;

         const unsigned i = rnd(&seed) % 2;
         struct hk_device_memory *mem = &f->mem[i];
         const unsigned lo = rnd(&seed) % MODEL_SIZE;
         const unsigned hi = lo + 1 + rnd(&seed) % MIN2(MODEL_SIZE - lo, 96);
         const enum hk_cover_write_cause cause =
            causes[rnd(&seed) % ARRAY_SIZE(causes)];
         /* Only memory with the usage has an address to write a descriptor of. */
         if (cause == HK_COVER_WRITE_BDA && mem->cover_bda)
            hk_cover_address_write(&f->dev, f->va[i].addr + lo, hi - lo);
         else
            hk_cover_note_range(mem, lo, hi - lo, cause);
         model_note(&m[i], lo, hi, cause);

         for (unsigned k = 0; k < 2; ++k) {
            const bool all =
               f->mem[k].cover_bda && f->dev.cover_physical_writes;
            for (unsigned b = 0; b < MODEL_SIZE; ++b)
               CHECK(rejected(&f->mem[k], b, 1) == (all || m[k].cause[b]));
         }
      }
      CHECK(!f->mem[0].cover_gpu_written && !f->mem[1].cover_gpu_written);
      fixture_destroy(f);
   }
}

/* Holds the locks of the notes: one that still takes them hangs. */
static void
test_no_lock(void)
{
   struct fixture *f = fixture_create(2, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[1];

   hk_cover_address_write(&f->dev, f->va[1].addr + 256, 64);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(rejected(mem, 256, 64) && !rejected(mem, 0, 256));

   /* An address of no allocation is a physical write. */
   hk_cover_address_write(&f->dev, VA_BASE + 5 * VA_STEP, 64);
   CHECK(f->dev.cover_physical_writes);
   CHECK(rejected(mem, 0, 256));

   simple_mtx_lock(&f->dev.image_va_binds_lock);
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_address_write(&f->dev, f->va[1].addr + 4096, 64);
   hk_cover_note_range(mem, 4096, 64, HK_COVER_WRITE_STORAGE);
   simple_mtx_unlock(&mem->shader_reach.lock);
   simple_mtx_unlock(&f->dev.image_va_binds_lock);
   CHECK(rejected(mem, 4096, 64));

   /* The frame anatomy still gets every range and its cause. */
   f->dev.cover_notes = mem->cover_notes = true;
   hk_cover_address_write(&f->dev, f->va[1].addr + 8192, 64);
   hk_cover_note_range(mem, 16384, 64, HK_COVER_WRITE_STORAGE);
   const char *miss = hk_cover_range_miss(mem, 8192, 64);
   CHECK(miss && !strcmp(miss, "gpu_written(bda)"));
   miss = hk_cover_range_miss(mem, 16384, 64);
   CHECK(miss && !strcmp(miss, "gpu_written(storage)"));
   fixture_destroy(f);
}

static void
test_narrow_address_write(void)
{
   struct fixture *f = fixture_create(2, MEM_SIZE);
   struct hk_device_memory *other = &f->mem[0];
   struct hk_device_memory *target = &f->mem[1];

   /* Tail write (AS scratch / serialized dst) marks [off, cover_size) only
    * without poisoning device-wide cover_physical_writes. */
   hk_cover_address_write_tail(&f->dev, f->va[1].addr + 4096, HK_COVER_PHYS_AS);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);
   CHECK(!rejected(target, 0, 4096));
   CHECK(rejected(target, 4096, MEM_SIZE - 4096));
   CHECK(!rejected(other, 0, MEM_SIZE));

   /* A write covered by a live sparse buffer does not escalate to device-wide
    * physical writes (backing memories are already marked HK_COVER_WRITE_SPARSE
    * on sparse bind). */
   u_rwlock_init(&f->dev.sparse_buffers.lock);
   rb_tree_init(&f->dev.sparse_buffers.with_map);
   rb_tree_init(&f->dev.sparse_buffers.without_map);
   struct agx_va sparse_va = {.addr = VA_BASE + 9 * VA_STEP, .size_B = 65536};
   struct hk_buffer sparse_buf = {
      .vk = {.size = 65536,
             .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
             .device_address = sparse_va.addr},
      .va = &sparse_va,
   };
   hk_sparse_buffer_register(&f->dev, &sparse_buf);

   hk_cover_address_write(&f->dev, sparse_va.addr + 128, 4096);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);

   hk_cover_address_write_tail(&f->dev, sparse_va.addr + 128, HK_COVER_PHYS_AS);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);

   /* Out-of-bounds write past the sparse buffer escalates and records cause. */
   hk_cover_address_write_ex(&f->dev, sparse_va.addr + 65000, 1024, false,
                             false, HK_COVER_PHYS_COPY_MEM);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_COPY_MEM);
   CHECK(rejected(other, 0, 64));

   hk_sparse_buffer_unregister(&f->dev, &sparse_buf);
   u_rwlock_destroy(&f->dev.sparse_buffers.lock);

   /* Overflow past a cover_inputs allocation marks its tail and escalates. */
   f->dev.cover_physical_writes = false;
   f->dev.cover_physical_writes_causes = 0;
   hk_cover_address_write_ex(&f->dev, f->va[0].addr + MEM_SIZE - 64, 128, false,
                             false, HK_COVER_PHYS_XFB);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_XFB);
   CHECK(rejected(other, MEM_SIZE - 64, 64));

   /* Without bo_mmap_independent, require_mmap_independent=true is a no-op
    * while require_mmap_independent=false escalates conservatively. */
   f->dev.dev.ops.bo_mmap_independent = false;
   f->dev.cover_physical_writes = false;
   f->dev.cover_physical_writes_causes = 0;
   hk_cover_address_write(&f->dev, f->va[0].addr, 64);
   CHECK(!f->dev.cover_physical_writes);
   hk_cover_address_write_ex(&f->dev, f->va[0].addr, 64, false, false,
                             HK_COVER_PHYS_AS);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_AS);

   fixture_destroy(f);
}

/* What reclaiming remembers about a shadow must not change its answer, however
 * notes and queries interleave. */
static void
test_overwritten_shadows(void)
{
   enum { SHADOWS = 24 };
   uint32_t seed = 0x2545f491;

   for (unsigned round = 0; round < 400; ++round) {
      struct fixture *f = fixture_create(1, MODEL_SIZE);
      struct hk_device_memory *mem = &f->mem[0];
      struct hk_cover_shadow shadows[SHADOWS] = {0};
      bool written[MODEL_SIZE] = {0};
      mem->cover_bda = false;
      mem->cover_notes = round & 1;
      for (unsigned i = 0; i < SHADOWS; ++i) {
         shadows[i].offset = rnd(&seed) % MODEL_SIZE;
         shadows[i].size =
            1 + rnd(&seed) % MIN2(MODEL_SIZE - shadows[i].offset, 64);
      }

      for (unsigned step = 0; step < 96; ++step) {
         const unsigned lo = rnd(&seed) % MODEL_SIZE;
         const unsigned hi = lo + 1 + rnd(&seed) % MIN2(MODEL_SIZE - lo, 48);
         const uint32_t gen = mem->cover_writes_gen;
         bool grows = false;
         for (unsigned b = lo; b < hi; ++b) {
            grows |= !written[b];
            written[b] = true;
         }
         hk_cover_note_range(mem, lo, hi - lo, HK_COVER_WRITE_COPY);
         CHECK((mem->cover_writes_gen != gen) == grows);

         simple_mtx_lock(&mem->shader_reach.lock);
         for (unsigned i = 0; i < SHADOWS; ++i) {
            /* Leave some for later, with an older answer. */
            if (rnd(&seed) % 3 == 0)
               continue;
            bool all = true;
            for (unsigned b = 0; b < shadows[i].size; ++b)
               all &= written[shadows[i].offset + b];
            CHECK(hk_cover_shadow_overwritten_locked(mem, &shadows[i]) == all);
         }
         simple_mtx_unlock(&mem->shader_reach.lock);
      }

   /* A write to all of the memory changes no range. */
      hk_cover_note_write(mem, HK_COVER_WRITE_SPARSE);
      simple_mtx_lock(&mem->shader_reach.lock);
      for (unsigned i = 0; i < SHADOWS; ++i)
         CHECK(hk_cover_shadow_overwritten_locked(mem, &shadows[i]));
      simple_mtx_unlock(&mem->shader_reach.lock);
      fixture_destroy(f);
   }
}

static void
check_shadow_invariants(struct hk_device_memory *mem)
{
   simple_mtx_lock(&mem->shader_reach.lock);
   rb_tree_validate(&mem->cover_shadow_tree);

   unsigned cnt[2] = {0, 0}, bytes[2] = {0, 0};
   unsigned quad_cnt = 0, quad_bytes = 0;
   uint64_t seq = UINT64_MAX;
   unsigned unclaimed_expected = 0, invalid_expected = 0;
   struct hk_cover_shadow **prev_next = &mem->cover_shadows;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      CHECK(s->index.prev_next == prev_next);
      prev_next = &s->next;
      const unsigned tier = hk_cover_shadow_tier(s);
      cnt[tier]++;
      bytes[tier] += s->marker ? 0 : s->size;
      if (tier && (s->quad_candidate || s->used_by_cover)) {
         quad_cnt++;
         quad_bytes += s->marker ? 0 : s->size;
      }
      CHECK(s->index.seq < seq);
      seq = s->index.seq;

      if (!s->claimed) {
         CHECK(s->index.reclaim_prev_next != NULL);
         unclaimed_expected++;
      } else if (s->invalid || s->transient) {
         CHECK(s->index.reclaim_prev_next != NULL);
         invalid_expected++;
      } else {
         CHECK(s->index.reclaim_prev_next == NULL);
      }

      /* Must be findable in cover_shadow_tree. */
      bool found = false;
      uinterval_tree_foreach(struct hk_cover_shadow, it,
                             hk_va_bind_units(s->offset, s->offset + s->size),
                             &mem->cover_shadow_tree, index.node) {
         if (it == s) {
            found = true;
            break;
         }
      }
      CHECK(found);
   }
   CHECK(cnt[0] == mem->cover_tier_count[0] && cnt[1] == mem->cover_tier_count[1]);
   CHECK(bytes[0] == mem->cover_tier_bytes[0] && bytes[1] == mem->cover_tier_bytes[1]);
   CHECK(quad_cnt == mem->cover_quad_count && quad_bytes == mem->cover_quad_bytes);
   CHECK(mem->cover_has_shadows == (mem->cover_shadows != NULL));
   CHECK(rb_tree_is_empty(&mem->cover_shadow_tree) == !mem->cover_shadows);

   unsigned unclaimed_actual = 0;
   struct hk_cover_shadow **uprev = &mem->cover_unclaimed_shadows;
   for (struct hk_cover_shadow *s = mem->cover_unclaimed_shadows; s;
        s = s->index.reclaim_next) {
      CHECK(s->index.reclaim_prev_next == uprev);
      uprev = &s->index.reclaim_next;
      CHECK(!s->claimed);
      unclaimed_actual++;
   }
   CHECK(unclaimed_actual == unclaimed_expected);

   unsigned invalid_actual = 0;
   struct hk_cover_shadow **iprev = &mem->cover_invalid_shadows;
   for (struct hk_cover_shadow *s = mem->cover_invalid_shadows; s;
        s = s->index.reclaim_next) {
      CHECK(s->index.reclaim_prev_next == iprev);
      iprev = &s->index.reclaim_next;
      CHECK(s->claimed && (s->invalid || s->transient));
      invalid_actual++;
   }
   CHECK(invalid_actual == invalid_expected);
   simple_mtx_unlock(&mem->shader_reach.lock);
}

/* Verify that interval-tree indexing, reclaim-subset tracking, and O(1) tier
 * and quad accounting match brute-force linear scans across
 * interleaved copies, claims, resolves, range invalidations, abandonments,
 * and multi-queue timeline retirements. */
static void
test_shadow_index_equivalence(void)
{
   enum { POOL_SIZE = 64 * 1024, CMDS = 6 };
   uint32_t seed = 0x7135a9c3;

   for (unsigned round = 0; round < 20; ++round) {
      struct fixture *f = fixture_create(2, POOL_SIZE);
      struct hk_device_memory *src_mem = &f->mem[0];
      struct hk_device_memory *dst_mem = &f->mem[1];
      uint8_t *src_bytes = calloc(1, POOL_SIZE);
      CHECK(src_bytes);
      for (unsigned i = 0; i < POOL_SIZE; ++i)
         src_bytes[i] = (uint8_t)((round * 37 + i * 13) & 0xff);
      /* Uploads that keep their slot longer, and large ones to salvage from. */
      static const float quad[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
      for (unsigned i = 0; i < POOL_SIZE; i += 256)
         memcpy(src_bytes + i, quad, sizeof(quad));
      src_mem->copy_map = src_bytes;
      src_mem->cover_size = POOL_SIZE;
      src_mem->cover_mapped = true;
      src_mem->cover_bda = false;
      dst_mem->cover_size = POOL_SIZE;
      dst_mem->cover_private = (round % 3) != 0;
      dst_mem->cover_bda = false;
      dst_mem->cover_notes = (round & 1) != 0;

      struct hk_buffer src = {
         .vk.base.device = &f->dev.vk,
         .vk.size = POOL_SIZE,
         .va_bind_mem = src_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.base.device = &f->dev.vk,
         .vk.size = POOL_SIZE,
         .va_bind_mem = dst_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     ((round % 2) ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0),
      };

      struct hk_queue queues[2] = {0};
      for (unsigned q = 0; q < 2; ++q)
         queues[q].drm.id = UINT32_MAX;
      uint64_t next_pt[2] = {1, 1};

      struct hk_cmd_pool pool = {0};
      pool.vk.base.device = &f->dev.vk;
      struct hk_cmd_buffer *cmds[CMDS];
      for (unsigned c = 0; c < CMDS; ++c) {
         cmds[c] = calloc(1, sizeof(*cmds[c]));
         CHECK(cmds[c]);
         cmds[c]->vk.base.device = &f->dev.vk;
         cmds[c]->vk.pool = &pool.vk;
         cmds[c]->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         cmds[c]->cover_copies = UTIL_DYNARRAY_INIT;
      }

      for (unsigned step = 0; step < 300; ++step) {
         const unsigned op = rnd(&seed) % 100;
         if (op < 55) {
            /* Reserve copy or marker. */
            const unsigned c = rnd(&seed) % CMDS;
            const bool large = dst_mem->cover_private && (rnd(&seed) % 5 == 0);
            const bool is_quad = !large && rnd(&seed) % 4 == 0;
            const uint64_t sz = large     ? (512 + (rnd(&seed) % 8) * 512)
                                : is_quad ? sizeof(quad)
                                          : (16 + (rnd(&seed) % 15) * 16);
            const unsigned align = is_quad ? 256 : 16;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / align)) * align;
            const VkBufferCopy2 r = {.srcOffset = off, .dstOffset = off, .size = sz};
            const bool marker = (dst.vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
                                (rnd(&seed) % 6 == 0);
            (void)hk_cover_reserve_copy(cmds[c], marker ? NULL : &src, &dst, &r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN);
         } else if (op < 72) {
            /* Submit a CB on queue 0 or 1. */
            const unsigned c = rnd(&seed) % CMDS;
            const unsigned q = rnd(&seed) % 2;
            struct hk_cover_shadow *pending = NULL, *claimed = NULL;
            hk_cover_prepare_copies(cmds[c], 0, rnd(&seed) % 8 != 0, &pending,
                                    &claimed, &queues[q]);
            check_shadow_invariants(dst_mem);
            hk_cover_finish_copies(pending, claimed, rnd(&seed) % 8 != 0,
                                   next_pt[q]++);
         } else if (op < 82) {
            /* Abandon / reset a CB. */
            const unsigned c = rnd(&seed) % CMDS;
            hk_cover_clear_cmd_copies(cmds[c]);
         } else if (op < 90) {
            /* Advance a queue timeline. */
            const unsigned q = rnd(&seed) % 2;
            const uint64_t cur = p_atomic_read_u64(&queues[q].drm.signalled_value);
            if (cur + 1 < next_pt[q]) {
               const uint64_t adv = cur + 1 + (rnd(&seed) % (next_pt[q] - cur - 1));
               p_atomic_set(&queues[q].drm.signalled_value, adv);
            }
         } else if (op < 96) {
            /* Resolve a random range and compare indexed vs linear walk. */
            const uint64_t sz = 16 + (rnd(&seed) % 8) * 16;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / 16)) * 16;
            struct hk_cover_input in = {dst_mem, off, sz};
            struct hk_cover_order order = {.queue = &queues[0]};
            uint32_t avail = 0;
            struct hk_cover_shadow *sh = NULL;
            const char *miss = NULL;
            const uint8_t *ptr = hk_cover_resolve_ref(in, &avail, order, &miss,
                                                      false, &sh);

            /* Reference linear scan under the same lock. */
            const uint8_t *ref_ptr = NULL;
            uint32_t ref_avail = sz;
            simple_mtx_lock(&dst_mem->shader_reach.lock);
            for (struct hk_cover_shadow *s = dst_mem->cover_shadows; s; s = s->next) {
               if (off >= s->offset + s->size || s->offset >= off + sz)
                  continue;
               uint64_t d = off - s->offset;
               if (d < s->size && !s->invalid && hk_cover_visible(s, order)) {
                  ref_avail = MIN2(sz, s->size - d);
                  ref_ptr = s->data + d;
                  break;
               }
            }
            simple_mtx_unlock(&dst_mem->shader_reach.lock);
            if (dst_mem->cover_private) {
               CHECK(ptr == ref_ptr);
               if (ptr)
                  CHECK(avail == ref_avail);
            }
            if (sh)
               hk_cover_shadow_unref(sh);
         } else {
            /* Range invalidation via hk_cover_note_range. */
            const uint64_t sz = 32 + (rnd(&seed) % 16) * 32;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / 16)) * 16;
            hk_cover_note_range(dst_mem, off, sz, HK_COVER_WRITE_COPY);
         }
         check_shadow_invariants(dst_mem);
      }

      for (unsigned c = 0; c < CMDS; ++c) {
         hk_cover_clear_cmd_copies(cmds[c]);
         util_dynarray_fini(&cmds[c]->cover_copies);
         free(cmds[c]);
      }
      while (dst_mem->cover_shadows) {
         struct hk_cover_shadow *s = dst_mem->cover_shadows;
         dst_mem->cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      CHECK(!f->dev.cover_shadow_bytes);
      free(src_bytes);
      fixture_destroy(f);
   }
}

static void
bench_shadows(void)
{
   static const unsigned counts[] = {64, 256, 960, 3840};
   enum { POOL_SIZE = 4 * 1024 * 1024, ITERS = 4000 };

   for (unsigned mode = 0; mode < 2; ++mode) {
      const bool all_invalid = mode == 1;
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
         const unsigned n = counts[ci];
         struct fixture *f = fixture_create(2, POOL_SIZE);
         struct hk_device_memory *src_mem = &f->mem[0];
         struct hk_device_memory *dst_mem = &f->mem[1];
         uint8_t *src_bytes = calloc(1, POOL_SIZE);
         CHECK(src_bytes);
         src_mem->copy_map = src_bytes;
         src_mem->cover_size = POOL_SIZE;
         src_mem->cover_mapped = true;
         src_mem->cover_bda = false;
         dst_mem->cover_size = POOL_SIZE;
         dst_mem->cover_private = true;
         dst_mem->cover_bda = false;

         struct hk_buffer src = {
            .vk.base.device = &f->dev.vk,
            .vk.size = POOL_SIZE,
            .va_bind_mem = src_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
         struct hk_buffer dst = {
            .vk.base.device = &f->dev.vk,
            .vk.size = POOL_SIZE,
            .va_bind_mem = dst_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
         struct hk_queue q = {0};
         q.drm.id = UINT32_MAX;
         struct hk_cmd_pool pool = {0};
         pool.vk.base.device = &f->dev.vk;
         struct hk_cmd_buffer *setup = calloc(1, sizeof(*setup));
         struct hk_cmd_buffer *probe = calloc(1, sizeof(*probe));
         CHECK(setup && probe);
         setup->vk.base.device = probe->vk.base.device = &f->dev.vk;
         setup->vk.pool = probe->vk.pool = &pool.vk;
         setup->vk.level = probe->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         setup->cover_copies = UTIL_DYNARRAY_INIT;
         probe->cover_copies = UTIL_DYNARRAY_INIT;

         for (unsigned i = 0; i < n; ++i) {
            const VkBufferCopy2 r = {
               .srcOffset = (uint64_t)i * 256,
               .dstOffset = (uint64_t)i * 256,
               .size = 64,
            };
            CHECK(!hk_cover_reserve_copy(setup, &src, &dst, &r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
         }
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(setup, 0, true, &pending, &claimed, &q);
         hk_cover_finish_copies(pending, claimed, true, 10);
         if (all_invalid) {
            for (unsigned i = 0; i < n; ++i)
               hk_cover_note_range(dst_mem, (uint64_t)i * 256, 32,
                                   HK_COVER_WRITE_COPY);
         }

         /* Measure hk_cover_reserve_copy() at a disjoint offset (overlap miss
          * vs clean reserve + immediate abandon). */
         const VkBufferCopy2 probe_r = {
            .srcOffset = (uint64_t)n * 256 + 1024,
            .dstOffset = (uint64_t)n * 256 + 1024,
            .size = 64,
         };
         /* Warm one call so fast-skip is primed in invalid mode. */
         CHECK(!hk_cover_reserve_copy(probe, &src, &dst, &probe_r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
         hk_cover_clear_cmd_copies(probe);

         struct timespec t0, t1;
         clock_gettime(CLOCK_MONOTONIC, &t0);
         for (unsigned it = 0; it < ITERS; ++it) {
            CHECK(!hk_cover_reserve_copy(probe, &src, &dst, &probe_r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
            hk_cover_clear_cmd_copies(probe);
         }
         clock_gettime(CLOCK_MONOTONIC, &t1);
         const double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 +
                            (t1.tv_nsec - t0.tv_nsec)) / ITERS;
         printf("cover_reserve_copy (%s, n=%u): %.3f us/copy\n",
                all_invalid ? "all-invalid" : "all-valid", n, ns / 1000.0);

         hk_cover_clear_cmd_copies(setup);
         util_dynarray_fini(&setup->cover_copies);
         util_dynarray_fini(&probe->cover_copies);
         free(setup);
         free(probe);
         while (dst_mem->cover_shadows) {
            struct hk_cover_shadow *s = dst_mem->cover_shadows;
            dst_mem->cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         free(src_bytes);
         fixture_destroy(f);
      }
   }
}

struct worker {
   struct fixture *f;
   unsigned index, count, rounds;
   void (*op)(struct worker *w, unsigned i);
   pthread_barrier_t *start;
   VkDescriptorSet set;
   const VkBuffer *buffers;
   double cpu_ns, begin_ns, end_ns;
};

static double
now_ns(clockid_t clock)
{
   struct timespec ts;
   clock_gettime(clock, &ts);
   return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void *
worker_main(void *data)
{
   struct worker *w = data;
   pthread_barrier_wait(w->start);
   w->begin_ns = now_ns(CLOCK_MONOTONIC);
   const double t0 = now_ns(CLOCK_THREAD_CPUTIME_ID);
   for (unsigned i = 0; i < w->rounds; ++i)
      w->op(w, i);
   w->cpu_ns = now_ns(CLOCK_THREAD_CPUTIME_ID) - t0;
   w->end_ns = now_ns(CLOCK_MONOTONIC);
   return NULL;
}

/* Returns the time from the first start of a worker to the last end. */
static double
run_workers(struct worker *workers, unsigned count)
{
   pthread_t threads[16];
   pthread_barrier_t start;
   CHECK(count <= ARRAY_SIZE(threads));
   pthread_barrier_init(&start, NULL, count + 1);
   for (unsigned t = 0; t < count; ++t) {
      workers[t].index = t;
      workers[t].count = count;
      workers[t].start = &start;
      CHECK(!pthread_create(&threads[t], NULL, worker_main, &workers[t]));
   }
   pthread_barrier_wait(&start);
   double begin = INFINITY, end = 0;
   for (unsigned t = 0; t < count; ++t) {
      pthread_join(threads[t], NULL);
      begin = MIN2(begin, workers[t].begin_ns);
      end = MAX2(end, workers[t].end_ns);
   }
   pthread_barrier_destroy(&start);
   return end - begin;
}

/* vkGetDescriptorEXT() for storage buffers all over the heap. */
static void
op_get_descriptor(struct worker *w, unsigned i)
{
   uint8_t out[64];
   const unsigned n = i * 37 + w->index * 101;
   const VkDescriptorAddressInfoEXT address = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = VA_BASE + (n % w->f->count) * VA_STEP + (n % 61) * 65536,
      .range = 4096,
   };
   const VkDescriptorGetInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .data.pStorageBuffer = &address,
   };
   hk_GetDescriptorEXT(hk_device_to_handle(&w->f->dev), &info, 32, out);
   __asm__ volatile("" : : "r"(out) : "memory");
}

/* vkUpdateDescriptorSets() for whole storage buffers in one allocation. */
#define BENCH_BUFFERS     16
#define BENCH_BUFFER_SIZE 65536
static void
op_update_set(struct worker *w, unsigned i)
{
   const VkDescriptorBufferInfo buffer = {
      .buffer = w->buffers[(i + w->index) % BENCH_BUFFERS],
      .range = VK_WHOLE_SIZE,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = w->set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(&w->f->dev), 1, &write, 0, NULL);
}

static int
compare_double(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return (x > y) - (x < y);
}

static void
bench_op(const char *name, struct fixture *f,
         void (*op)(struct worker *w, unsigned i), const VkDescriptorSet *sets,
         const VkBuffer *buffers, unsigned threads)
{
   enum { SAMPLES = 15 };
   double cpu[SAMPLES], wall[SAMPLES];
   const unsigned rounds = 40000;
   for (unsigned s = 0; s < SAMPLES; ++s) {
      struct worker workers[16] = {0};
      for (unsigned t = 0; t < threads; ++t) {
         workers[t] = (struct worker){
            .f = f,
            .rounds = rounds,
            .op = op,
            .buffers = buffers,
            .set = sets ? sets[t] : VK_NULL_HANDLE,
         };
      }
      wall[s] = run_workers(workers, threads) / rounds;
      cpu[s] = 0;
      for (unsigned t = 0; t < threads; ++t)
         cpu[s] += workers[t].cpu_ns / rounds / threads;
   }
   qsort(cpu, SAMPLES, sizeof(*cpu), compare_double);
   qsort(wall, SAMPLES, sizeof(*wall), compare_double);
   printf(
      "%-38s threads=%u cpu_ns=%.1f cpu_min=%.1f wall_ns=%.1f wall_min=%.1f\n",
      name, threads, cpu[SAMPLES / 2], cpu[0], wall[SAMPLES / 2], wall[0]);
}

static void
bench(void)
{
   struct fixture *f = fixture_create(512, MEM_SIZE);
   static const unsigned threads[] = {1, 4, 8};

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   struct hk_descriptor_set *sets = calloc(16, sizeof(*sets));
   uint64_t (*records)[16] = aligned_alloc(128, 16 * sizeof(*records));
   VkDescriptorSet handles[16];
   struct hk_buffer *buffers = calloc(BENCH_BUFFERS, sizeof(*buffers));
   VkBuffer buffer_handles[BENCH_BUFFERS];
   CHECK(layout && sets && records && buffers);
   layout->binding_count = 1;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   layout->binding[0].array_size = 1;
   layout->binding[0].stride = sizeof(struct hk_storage_buffer_address);
   for (unsigned t = 0; t < 16; ++t) {
      sets[t].base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
      sets[t].layout = layout;
      sets[t].mapped_ptr = (void *)records[t];
      sets[t].size = sizeof(records[t]);
      handles[t] = hk_descriptor_set_to_handle(&sets[t]);
   }
   for (unsigned b = 0; b < BENCH_BUFFERS; ++b) {
      const uint64_t offset = b * 2 * BENCH_BUFFER_SIZE;
      buffers[b].vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buffers[b].vk.base.device = &f->dev.vk;
      buffers[b].vk.size = BENCH_BUFFER_SIZE;
      buffers[b].vk.device_address = f->va[0].addr + offset;
      buffers[b].va_bind_mem = &f->mem[0];
      buffers[b].va_bind_lo = offset;
      buffer_handles[b] = hk_buffer_to_handle(&buffers[b]);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i) {
      for (unsigned physical = 0; physical < 2; ++physical) {
         f->dev.cover_physical_writes = physical;
         bench_op(
            physical ? "GetDescriptorEXT, physical writes" : "GetDescriptorEXT",
            f, op_get_descriptor, NULL, NULL, threads[i]);
         bench_op(physical ? "UpdateDescriptorSets, physical writes"
                           : "UpdateDescriptorSets",
                  f, op_update_set, handles, buffer_handles, threads[i]);
      }
   }

   free(buffers);
   free(records);
   free(sets);
   free(layout);
   fixture_destroy(f);
}

/* Verify hk_cover_range_fast_skip() seqlock snapshot:
 *  - skips without taking shader_reach.lock when range is covered, no shadows
 *    are linked, cover_notes is off, and cause is not USAGE/IMAGE;
 *  - never skips when cover_has_shadows is set (so shadow eviction still runs),
 *    when cover_notes is set, for USAGE/IMAGE causes, or outside the snapshot. */
static void
test_fast_skip_seqlock(void)
{
   struct fixture *f = fixture_create(1, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   mem->cover_bda = false;
   mem->cover_notes = false;

   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   hk_cover_note_range(mem, 1024, 512, HK_COVER_WRITE_STORAGE);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   CHECK(hk_cover_range_fast_skip(mem, 1280, 256, HK_COVER_WRITE_COPY));
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 600, HK_COVER_WRITE_STORAGE));
   CHECK(!hk_cover_range_fast_skip(mem, 512, 256, HK_COVER_WRITE_STORAGE));

   /* Hold shader_reach.lock to prove fast-skip does not lock. */
   simple_mtx_lock(&mem->shader_reach.lock);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   simple_mtx_unlock(&mem->shader_reach.lock);

   /* USAGE and IMAGE causes must bypass fast-skip. */
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_USAGE));
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_IMAGE));

   /* cover_notes enabled must bypass fast-skip so per-cause notes are recorded. */
   mem->cover_notes = true;
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   mem->cover_notes = false;
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));

   /* Linked shadow must disable fast-skip so overlapping shadows get evicted. */
   struct hk_cover_shadow sh = {.offset = 1024, .size = 256, .refs = 2};
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, &sh);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_unlink_locked(mem, &sh);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));

   /* Coalescing an adjacent range expands the fast-skip snapshot. */
   hk_cover_note_range(mem, 1536, 512, HK_COVER_WRITE_STORAGE);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 1024, HK_COVER_WRITE_STORAGE));

   fixture_destroy(f);
}

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "bench")) {
      bench();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "bench-shadows")) {
      bench_shadows();
      return 0;
   }
   test_same_proofs();
   test_no_lock();
   test_narrow_address_write();
   test_overwritten_shadows();
   test_shadow_index_equivalence();
   test_fast_skip_seqlock();
   puts("PASS");
   return 0;
}
