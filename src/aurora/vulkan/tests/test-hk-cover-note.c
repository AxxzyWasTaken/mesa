/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Noting writes for the coverage proofs (hk_cover_note_range(),
 * hk_cover_address_write()): once the device has physical writes, notes for
 * memory with a device address take no lock, and no proof may change by that.
 *
 * With the argument "bench", prints the cost of the notes behind storage
 * descriptors instead. No Vulkan device is created.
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

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "bench")) {
      bench();
      return 0;
   }
   test_same_proofs();
   test_no_lock();
   test_narrow_address_write();
   puts("PASS");
   return 0;
}
