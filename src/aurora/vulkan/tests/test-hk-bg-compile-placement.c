/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify background shader compile worker efficiency-CPU mask selection and
 * thread placement.
 */

#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hk_device.h"
#include "util/u_cpu_detect.h"
#include "util/u_thread.h"

#if defined(__linux__)
#include <sched.h>
#endif

static void
test_homogeneous_no_pin(void)
{
   const uint64_t caps[8] = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
   const uint32_t init_mask[1] = {0xffu};
   uint32_t out_mask[1] = {0xdeadbeefu};

   assert(!hk_bg_compile_build_small_cpu_mask(caps, 8, init_mask, 32, out_mask));
   assert(out_mask[0] == 0);
}

static void
test_heterogeneous_full_mask(void)
{
   /* 14-core layout: CPU 0 and 5..13 are big (1024), CPUs 1..4 are small (383). */
   const uint64_t caps[14] = {
      1024, 383, 383, 383, 383, 1024, 1024,
      1024, 1024, 1024, 1024, 1024, 1024, 1024,
   };
   const uint32_t init_mask[1] = {(1u << 14) - 1u};
   uint32_t out_mask[1] = {0};

   assert(hk_bg_compile_build_small_cpu_mask(caps, 14, init_mask, 32, out_mask));
   assert(out_mask[0] == ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 4)));
}

static void
test_respects_initial_affinity_subset(void)
{
   const uint64_t caps[14] = {
      1024, 383, 383, 383, 383, 1024, 1024,
      1024, 1024, 1024, 1024, 1024, 1024, 1024,
   };
   /* User pinned process to CPUs 2 and 5..8: intersect to CPU 2 only. */
   const uint32_t partial_mask[1] = {(1u << 2) | (1u << 5) | (1u << 6)};
   uint32_t out_mask[1] = {0};
   assert(hk_bg_compile_build_small_cpu_mask(caps, 14, partial_mask, 32,
                                             out_mask));
   assert(out_mask[0] == (1u << 2));

   /* User pinned process to big CPUs only: must not override taskset. */
   const uint32_t big_only[1] = {(1u << 0) | (1u << 5) | (1u << 6)};
   assert(!hk_bg_compile_build_small_cpu_mask(caps, 14, big_only, 32, out_mask));
   assert(out_mask[0] == 0);
}

#if defined(__linux__)
static int
worker_thread_fn(void *data)
{
   unsigned *cpu_out = data;
   hk_device_bg_compile_apply_thread_placement();
   volatile uint64_t acc = 0;
   for (unsigned i = 0; i < 200000; ++i)
      acc ^= i * 2654435761u;
   (void)acc;
   int c = sched_getcpu();
   *cpu_out = c >= 0 ? (unsigned)c : UINT32_MAX;
   return 0;
}

static void
test_live_worker_placement(void)
{
   const struct util_cpu_caps_t *caps = util_get_cpu_caps();
   if (!caps->min_cpu_capacity)
      return;

   thrd_t thr;
   unsigned ran_cpu = UINT32_MAX;
   assert(u_thread_create(&thr, worker_thread_fn, &ran_cpu) == thrd_success);
   thrd_join(thr, NULL);
   assert(ran_cpu < (unsigned)caps->max_cpus);

   /* Verify the CPU we actually ran on has capacity < max_cap whenever the
    * process's initial affinity allowed at least one small CPU. */
   const unsigned max_cpus = MIN2((unsigned)caps->max_cpus, UTIL_MAX_CPUS);
   uint64_t sys_caps[UTIL_MAX_CPUS] = {0};
   uint64_t max_cap = 0;
   bool sys_ok = max_cpus > 0;
   for (unsigned i = 0; sys_ok && i < max_cpus; ++i) {
      char path[128];
      snprintf(path, sizeof(path),
               "/sys/devices/system/cpu/cpu%u/cpu_capacity", i);
      FILE *f = fopen(path, "r");
      if (!f) {
         sys_ok = false;
         break;
      }
      unsigned long long cap = 0;
      if (fscanf(f, "%llu", &cap) != 1 || !cap)
         sys_ok = false;
      else {
         sys_caps[i] = cap;
         if (cap > max_cap)
            max_cap = cap;
      }
      fclose(f);
   }
   uint32_t expected_mask[UTIL_MAX_CPUS / 32u] = {0};
   if (sys_ok &&
       hk_bg_compile_build_small_cpu_mask(sys_caps, max_cpus,
                                          caps->initial_affinity_mask,
                                          caps->num_cpu_mask_bits,
                                          expected_mask)) {
      assert(sys_caps[ran_cpu] < max_cap);
   }
}
#endif

int
main(void)
{
   test_homogeneous_no_pin();
   test_heterogeneous_full_mask();
   test_respects_initial_affinity_subset();
#if defined(__linux__)
   test_live_worker_placement();
#endif
   printf("PASS: test-hk-bg-compile-placement\n");
   return 0;
}
