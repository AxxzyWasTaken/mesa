/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the Gen1 acceleration structure copy kernels on the CPU.
 *
 * Their launches do not grow with the acceleration structure object, so every
 * thread goes over a share of the live data. Check that the shares of all
 * threads together copy and rebase all of a structure and write nothing else,
 * for launches from a single thread to one with nothing to do for most.
 */
#include "util/macros.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* What as_properties.cl needs of OpenCL C. Threads run one at a time. */
#define global
#define KERNEL(wg_size) static UNUSED void
#define min(a, b) MIN2(a, b)
#define max(a, b) MAX2(a, b)
static struct {
   uint32_t x;
} cl_global_id;
#include "aurora/libagx/as_properties.cl"

#undef NDEBUG
#include <assert.h>

#define SLOT        LIBAGX_GEN1_AS_SLOT_BYTES
#define OBJECT_MAX  (512u * 1024u)
#define UNTOUCHED   0xa5
#define DEST_ID     0x1234u
#define INSTANCES   2u
#define RECORD_MARK 0x1au

/* An object of size bytes at data that holds a structure. */
struct object {
   uint8_t *data;
   uint64_t size;
   struct libagx_gen1_as_metadata live;
   uint32_t entry[4];
};

static uint32_t rng = 1;

static uint32_t
rnd(uint32_t bound)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng % bound;
}

static void
fill_random(uint8_t *data, uint64_t bytes)
{
   for (uint64_t i = 0; i < bytes; ++i)
      data[i] = rnd(256);
}

/* A structure of random nodes and, for instances, records whose second slot
 * often looks like a node, in an object with room to spare after it. */
static void
make_source(struct object *o, bool instances, uint32_t slots, bool retained,
            bool table)
{
   const uint64_t tail = (uint64_t)slots * SLOT;
   uint64_t *words = (uint64_t *)o->data;
   uint32_t records = 0;

   fill_random(o->data, o->size);
   for (uint32_t s = 3; s < slots; ++s) {
      uint8_t *slot = o->data + (uint64_t)s * SLOT;
      if (instances && s + 1 < slots && rnd(3) == 0) {
         uint64_t *pointer = (uint64_t *)(o->data + tail) + 2 * records++;
         pointer[0] = (uint64_t)s * SLOT + 4;
         pointer[1] = rnd(8) ? 1 : 0;
         slot[0] = RECORD_MARK;
         slot[SLOT] = rnd(2) ? 0xa0 : rnd(256);
         /* Only a record that a pointer names is restored. */
         if (!pointer[1])
            slot[SLOT] = 0;
         ++s;
      } else {
         slot[0] = rnd(2) ? 0xa0 + 2 * rnd(5) : 0x48;
      }
   }
   o->data[0] = 0xa0;
   words[LIBAGX_GEN1_AS_SIZE_WORD] = tail;
   words[LIBAGX_GEN1_AS_TAIL_WORD] = tail;
   words[LIBAGX_GEN1_AS_POINTER_WORD] = tail;

   o->live = (struct libagx_gen1_as_metadata){
      .native_base = (uint64_t)(uintptr_t)o->data,
      .image_bytes = tail + 16 * records,
      .leaf_bound = records,
      .geometry_type = instances ? INSTANCES : 0,
      .resource_id = 7,
      .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
   o->live.storage_bytes = o->live.image_bytes;
   if (retained) {
      o->live.retained_offset = ALIGN_POT(o->live.image_bytes, 256) + 256;
      o->live.retained_bytes = 108 + 4 * rnd(5000);
      o->live.storage_bytes = o->live.retained_offset + o->live.retained_bytes;
   }

   memset(o->entry, 0, sizeof(o->entry));
   if (table) {
      const uint32_t geometries = 1 + rnd(6), primitives = 1 + rnd(300);
      const uint64_t offset = ALIGN_POT(o->live.storage_bytes, 16) + 16 * rnd(9);
      const uint64_t address = (uint64_t)(uintptr_t)o->data + offset;
      uint32_t *header = (uint32_t *)(o->data + offset);
      header[0] = LIBAGX_GEN1_VERTEX_TABLE_MAGIC;
      header[1] = geometries;
      header[2] = ALIGN_POT(16 + 4 * geometries, 16);
      header[3] = primitives;
      o->entry[0] = (uint32_t)address;
      o->entry[1] = address >> 32;
      o->entry[2] = geometries;
      o->entry[3] = primitives;
      assert(offset + header[2] + 36 * primitives <= o->size);
   }
}

/* What a copy with a rebase by delta must leave in the destination. */
static void
expect_copy(struct object *e, const struct object *src, uint8_t *address,
            bool compact, uint32_t delta)
{
   const struct libagx_gen1_as_metadata *live = &src->live;
   uint64_t *words = (uint64_t *)e->data;

   memset(e->data, UNTOUCHED, e->size);
   memcpy(e->data, src->data, live->image_bytes);
   words[LIBAGX_GEN1_AS_BASE_WORD] = (uint64_t)(uintptr_t)address;
   ((uint32_t *)&words[LIBAGX_GEN1_AS_ID_WORD])[0] = DEST_ID;

   const uint64_t slots = words[LIBAGX_GEN1_AS_TAIL_WORD] / SLOT;
   for (uint64_t s = 0; delta && s < slots; ++s) {
      uint32_t *node = (uint32_t *)(e->data + s * SLOT);
      if (s == 1 || s == 2)
         continue;
      if ((node[0] & 0xff) == RECORD_MARK) {
         ++s; /* its second slot is no node, whatever it looks like */
      } else if (libagx_gen1_as_is_node(node[0])) {
         const uint32_t child =
            ((node[10] << 16) | (node[12] & 0xffff)) + delta;
         node[10] = (node[10] & 0xffff0000u) | (child >> 16);
         node[12] = (node[12] & 0xffff0000u) | (child & 0xffff);
      }
   }

   e->live = *live;
   e->live.native_base = (uint64_t)(uintptr_t)address;
   e->live.resource_id = DEST_ID;
   uint64_t end = live->storage_bytes;
   if (compact) {
      end = live->image_bytes;
      if (live->retained_bytes) {
         e->live.retained_offset = ALIGN_POT(live->image_bytes, 8);
         end = e->live.retained_offset + live->retained_bytes;
      }
      e->live.storage_bytes = end;
   }
   if (live->retained_bytes)
      memcpy(e->data + e->live.retained_offset,
             src->data + live->retained_offset, live->retained_bytes);

   memset(e->entry, 0, sizeof(e->entry));
   if (src->entry[2]) {
      const uint64_t from = (src->entry[0] | (uint64_t)src->entry[1] << 32) -
                            (uint64_t)(uintptr_t)src->data;
      const uint64_t to = compact ? ALIGN_POT(end, 16) : from;
      const uint64_t table = (uint64_t)(uintptr_t)address + to;
      memcpy(e->data + to, src->data + from,
             ALIGN_POT(16 + 4 * src->entry[2], 16) + 36 * src->entry[3]);
      e->entry[0] = (uint32_t)table;
      e->entry[1] = table >> 32;
      e->entry[2] = src->entry[2];
      e->entry[3] = src->entry[3];
   }
}

/* Run every thread of a launch, starting with a random one. */
#define LAUNCH(threads, kernel, ...)                                           \
   do {                                                                        \
      const uint32_t first_ = rnd(threads);                                    \
      for (uint32_t t_ = 0; t_ < (threads); ++t_) {                            \
         cl_global_id.x = (first_ + t_) % (threads);                           \
         kernel(__VA_ARGS__, threads);                                         \
      }                                                                        \
   } while (0)

#define LAUNCH_FIXED(threads, kernel, ...)                                     \
   do {                                                                        \
      const uint32_t first_ = rnd(threads);                                    \
      for (uint32_t t_ = 0; t_ < (threads); ++t_) {                            \
         cl_global_id.x = (first_ + t_) % (threads);                           \
         kernel(__VA_ARGS__);                                                  \
      }                                                                        \
   } while (0)

static void
check(struct object *src, struct object *dst, struct object *expected,
      bool compact, uint32_t delta, uint32_t max_threads)
{
   uint64_t *image = (uint64_t *)dst->data, *source = (uint64_t *)src->data;
   uint64_t *metadata = (uint64_t *)&src->live;
   const uint32_t pieces = DIV_ROUND_UP(src->size, 16);
   const uint32_t slots = DIV_ROUND_UP(src->size, SLOT);
   const uint32_t records = src->size / 128;

   memset(dst->data, UNTOUCHED, dst->size);
   memset(dst->entry, UNTOUCHED, sizeof(dst->entry));
   memset(&dst->live, UNTOUCHED, sizeof(dst->live));

   LAUNCH(MIN2(pieces, max_threads), libagx_gen1_as_copy, image, source,
          (uint64_t *)&dst->live, metadata, DEST_ID, compact, dst->entry,
          src->entry, dst->size, src->size);
   if (delta) {
      LAUNCH(MIN2(slots, max_threads), libagx_gen1_as_rebase, image, 0, delta,
             slots);
      LAUNCH(MIN2(records, max_threads), libagx_gen1_as_restore_records, image,
             0, source, 0, metadata, records);
   }

   expect_copy(expected, src, dst->data, compact, delta);
   assert(!memcmp(dst->data, expected->data, dst->size));
   assert(!memcmp(&dst->live, &expected->live, sizeof(dst->live)));
   assert(!memcmp(dst->entry, expected->entry, sizeof(dst->entry)));
}

/* Serialize a TLAS, relocate every BLAS address in the serialized handle
 * table, then deserialize into aligned (dst_delta == 0) and non-16 KiB-aligned
 * (dst_delta != 0) destinations in driver order:
 *   deserialize -> [rebase -> restore_records] -> deserialize_references.
 * Verify that instance-record slot 1 keeps the relocated BLAS VA at record + 88
 * while still having false-positive rebase edits in slot 1 restored. */
static unsigned
check_tlas_deserialize_relocated(struct object *src, struct object *dst,
                                 struct object *expected)
{
   static const uint64_t uuid[4] = {
      0x1122334455667788ull,
      0x99aabbccddeeff00ull,
      0xfedcba9876543210ull,
      0x0123456789abcdefull,
   };
   static const uint32_t src_deltas[] = {0, 17, 133};
   static const uint32_t dst_deltas[] = {0, 5, 73};
   static const uint32_t max_threads[] = {1, 32, LIBAGX_GEN1_AS_COPY_MAX_THREADS};
   uint64_t *serialized = aligned_alloc(16384, OBJECT_MAX + 64u * 1024u);
   assert(serialized);
   unsigned checks = 0;

   for (unsigned sd = 0; sd < ARRAY_SIZE(src_deltas); ++sd) {
      for (unsigned dd = 0; dd < ARRAY_SIZE(dst_deltas); ++dd) {
         for (unsigned retained = 0; retained < 2; ++retained) {
            for (unsigned t = 0; t < ARRAY_SIZE(max_threads); ++t) {
               const uint32_t src_delta = src_deltas[sd];
               const uint32_t dst_delta = dst_deltas[dd];
               const uint32_t mt = max_threads[t];

               src->size = dst->size = expected->size = 64u * 1024u;
               make_source(src, true, 64, retained != 0, false);

               uint64_t *src_words = (uint64_t *)src->data;
               const uint64_t tail = src_words[LIBAGX_GEN1_AS_TAIL_WORD];
               uint64_t *pointers =
                  (uint64_t *)(src->data + src_words[LIBAGX_GEN1_AS_POINTER_WORD]);
               uint32_t active = 0;
               for (uint32_t i = 0; i < src->live.leaf_bound; ++i) {
                  if (pointers[2 * i + 1] != 1)
                     continue;
                  uint8_t *rec = src->data + (pointers[2 * i] - 4);
                  /* Force every active instance's slot 1 to match a node marker
                   * so libagx_gen1_as_rebase() definitely mutates it and
                   * libagx_gen1_as_restore_records() is required. */
                  rec[SLOT] = (active & 1) ? 0xe1u : 0xa0u;
                  ((uint32_t *)rec)[1] = 0x10u + active;
                  *(uint64_t *)(rec + 88) =
                     0x4000000000ull + (uint64_t)(active + 1) * 0x10000ull;
                  ++active;
               }
               assert(active > 0);

               const uint64_t handles_off =
                  tail + 16u * (uint64_t)src->live.leaf_bound;
               *(uint32_t *)(src->data + handles_off) = active;
               *(uint32_t *)(src->data + handles_off + 4) = 0;
               src_words[14] = handles_off;
               src->live.image_bytes = handles_off + 8;
               if (retained) {
                  assert(src->live.image_bytes <= src->live.retained_offset);
               } else {
                  src->live.storage_bytes = src->live.image_bytes;
               }
               assert(src->live.storage_bytes <= src->size);

               memset(serialized, UNTOUCHED, OBJECT_MAX + 64u * 1024u);
               LAUNCH_FIXED(DIV_ROUND_UP(src->size, 16),
                            libagx_gen1_as_serialize, serialized,
                            (uint64_t *)src->data, (uint64_t *)&src->live,
                            (uint64_t *)uuid, src->size);
               if (src_delta) {
                  const uint32_t ser_slots = DIV_ROUND_UP(src->size, SLOT);
                  const uint32_t ser_records = MAX2(src->size / 128, 1);
                  LAUNCH(MIN2(ser_slots, mt), libagx_gen1_as_rebase, serialized,
                         1, (uint32_t)-src_delta, ser_slots);
                  LAUNCH(MIN2(ser_records, mt), libagx_gen1_as_restore_records,
                         serialized, 1, (uint64_t *)src->data, 0,
                         (uint64_t *)&src->live, ser_records);
               }
               assert(serialized[6] == active);

               /* Patch serialized BLAS handles to relocated VAs & new IDs. */
               const uint32_t id_base = 100u;
               const uint32_t id_bound = id_base + active + 4u;
               struct libagx_gen1_as_address *map =
                  calloc(active, sizeof(*map));
               uint64_t *addresses = calloc(id_bound, sizeof(*addresses));
               assert(map && addresses);
               for (uint32_t h = 0; h < active; ++h) {
                  const uint64_t old_va =
                     0x4000000000ull + (uint64_t)(h + 1) * 0x10000ull;
                  const uint64_t new_va =
                     0x8000000000ull + (uint64_t)(h + 1) * 0x20000ull;
                  const uint32_t new_id = id_base + h;
                  assert(serialized[7 + h] == old_va);
                  serialized[7 + h] = new_va;
                  map[h] = (struct libagx_gen1_as_address){
                     .address = new_va,
                     .resource_id = new_id,
                  };
                  addresses[new_id] = new_va;
               }

               memset(dst->data, UNTOUCHED, dst->size);
               memset(&dst->live, UNTOUCHED, sizeof(dst->live));

               /* Driver order in hk_CmdCopyMemoryToAccelerationStructureKHR:
                * deserialize -> [rebase -> restore_records] -> refs. */
               LAUNCH_FIXED(DIV_ROUND_UP(dst->size, 16),
                            libagx_gen1_as_deserialize, (uint64_t *)dst->data,
                            serialized, (uint64_t *)&dst->live,
                            (uint64_t *)uuid, dst->size, DEST_ID);
               if (dst_delta) {
                  const uint32_t dst_slots = DIV_ROUND_UP(dst->size, SLOT);
                  const uint32_t dst_records = MAX2(dst->size / 128, 1);
                  LAUNCH(MIN2(dst_slots, mt), libagx_gen1_as_rebase,
                         (uint64_t *)dst->data, 0, dst_delta, dst_slots);
                  LAUNCH(MIN2(dst_records, mt), libagx_gen1_as_restore_records,
                         (uint64_t *)dst->data, 0, serialized, 1,
                         (uint64_t *)&dst->live, dst_records);
               }
               LAUNCH_FIXED(dst->size / 128,
                            libagx_gen1_as_deserialize_references,
                            (uint64_t *)dst->data, serialized, map, active,
                            addresses, id_bound, (uint64_t *)uuid, dst->size);

               expect_copy(expected, src, dst->data, true,
                           (uint32_t)(dst_delta - src_delta));
               uint32_t h = 0;
               for (uint32_t i = 0; i < src->live.leaf_bound; ++i) {
                  if (pointers[2 * i + 1] != 1)
                     continue;
                  const uint64_t off = pointers[2 * i] - 4;
                  const uint64_t new_va =
                     0x8000000000ull + (uint64_t)(h + 1) * 0x20000ull;
                  const uint32_t new_id = id_base + h;
                  uint8_t *exp_rec = expected->data + off;
                  uint8_t *dst_rec = dst->data + off;
                  ((uint32_t *)exp_rec)[1] = new_id;
                  *(uint64_t *)(exp_rec + 88) = new_va;
                  assert(((uint32_t *)dst_rec)[1] == new_id);
                  assert(*(uint64_t *)(dst_rec + 88) == new_va);
                  ++h;
               }
               assert(h == active);
               assert(!memcmp(dst->data, expected->data, dst->size));
               assert(!memcmp(&dst->live, &expected->live, sizeof(dst->live)));

               free(map);
               free(addresses);
               checks++;
            }
         }
      }
   }

   free(serialized);
   return checks;
}

/* A G15 mixed inner+leaf node (w0 = 0xa2, w7 = 0x48c0 | control) sits beside
 * pure inner nodes (0xa0) and 64-byte triangle records (0x48). Verify copy +
 * rebase relocates child_slot on the mixed and inner nodes while leaving w0,
 * w7, quantized child bounds, and the inline triangle records bit-exact. */
static void
check_mixed_node_copy_rebase(struct object *src, struct object *dst,
                             struct object *expected)
{
   const uint32_t slots = 10; /* 0: root(mixed 2+3), 1..2: hdr, 3..4: inner, 5..7: tris, 8..9: tris */
   const uint64_t tail = (uint64_t)slots * SLOT;
   src->size = dst->size = expected->size = 4096;
   memset(src->data, 0, src->size);

   /* Root mixed node at slot 0: I=2, L=3 (control=0x1a), child_slot=3. */
   uint32_t *root = (uint32_t *)src->data;
   root[0] = 0xa2u | (0x78u << 8);
   root[10] = 0x12340000u | (3u >> 16);
   root[12] = 0x56780000u | (3u & 0xffffu);
   root[14] = 0x48c0u | (3u << 3) | 2u;
   assert(libagx_gen1_as_is_node(root[0]));

   /* Two pure leaf child nodes at slots 3 and 4 pointing to slots 8 and 9. */
   for (uint32_t i = 0; i < 2; ++i) {
      uint32_t *child = (uint32_t *)(src->data + (uint64_t)(3 + i) * SLOT);
      child[0] = 0xa2u | (0x74u << 8);
      child[10] = 0u;
      child[12] = 8u + i;
      child[14] = 0x48c8u;
      assert(libagx_gen1_as_is_node(child[0]));
   }
   /* Inline leaf records at slots 5..7 and child leaf records at slots 8..9. */
   for (uint32_t s = 5; s < 10; ++s) {
      uint32_t *rec = (uint32_t *)(src->data + (uint64_t)s * SLOT);
      rec[0] = 0x48u;
      rec[10] = 0xdead0000u + s;
      rec[12] = 0xbeef0000u + s;
      assert(!libagx_gen1_as_is_node(rec[0]));
   }

   uint64_t *words = (uint64_t *)src->data;
   words[LIBAGX_GEN1_AS_SIZE_WORD] = tail;
   words[LIBAGX_GEN1_AS_TAIL_WORD] = tail;
   words[LIBAGX_GEN1_AS_POINTER_WORD] = tail;
   src->live = (struct libagx_gen1_as_metadata){
      .native_base = (uint64_t)(uintptr_t)src->data,
      .image_bytes = tail,
      .storage_bytes = tail,
      .leaf_bound = 5,
      .geometry_type = 0,
      .resource_id = 7,
      .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
   memset(src->entry, 0, sizeof(src->entry));

   const uint32_t delta = 73;
   check(src, dst, expected, false, delta, 32);
   const uint32_t *dst_root = (const uint32_t *)dst->data;
   assert(dst_root[0] == root[0]);
   assert(dst_root[14] == root[14]);
   assert((((dst_root[10] & 0xffffu) << 16) | (dst_root[12] & 0xffffu)) ==
          3u + delta);
   for (uint32_t s = 5; s < 10; ++s) {
      const uint32_t *rec = (const uint32_t *)(dst->data + (uint64_t)s * SLOT);
      assert(rec[0] == 0x48u);
      assert(rec[10] == 0xdead0000u + s);
      assert(rec[12] == 0xbeef0000u + s);
   }
}

static bool
alloc_object(struct object *o)
{
   *o = (struct object){.data = aligned_alloc(16384, OBJECT_MAX)};
   return o->data != NULL;
}

int
main(void)
{
   static const uint32_t max_threads[] = {
      1, 3, 32, 1000, LIBAGX_GEN1_AS_COPY_MAX_THREADS,
   };
   struct object src, dst, expected;
   unsigned checks = 0;

   if (!alloc_object(&src) || !alloc_object(&dst) || !alloc_object(&expected))
      return 1;

   for (unsigned i = 0; i < 64; ++i) {
      /* Up to 2048 slots, and often so few that the retained data or the
       * vertex table is longer than the image. */
      const uint32_t slots = 3 + rnd(rnd(3) ? 2046 : 8);
      src.size = OBJECT_MAX - 16 * rnd(1024);
      dst.size = expected.size = OBJECT_MAX - 16 * rnd(1024);
      make_source(&src, i & 1, slots, i & 2, i & 4);

      for (unsigned t = 0; t < ARRAY_SIZE(max_threads); ++t) {
         for (unsigned compact = 0; compact < 2; ++compact) {
            const uint32_t delta = rnd(3) ? rnd(256) : 0;
            check(&src, &dst, &expected, compact, delta, max_threads[t]);
            checks++;
         }
      }
   }

   const unsigned deser_checks =
      check_tlas_deserialize_relocated(&src, &dst, &expected);
   check_mixed_node_copy_rebase(&src, &dst, &expected);

   free(src.data);
   free(dst.data);
   free(expected.data);
   printf("hk_gen1_as_copy: ok (%u copies, %u relocated TLAS deserializes)\n",
          checks, deser_checks);
   return 0;
}
