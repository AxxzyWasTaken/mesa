/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <stdint.h>

#include "util/u_cpu_detect.h"

namespace {

void
verify_partition_invariant(const uint64_t *caps, unsigned num_cpus,
                           uint16_t clamp)
{
   uint64_t big_cap = 0;
   for (unsigned i = 0; i < num_cpus; i++)
      big_cap = MAX2(big_cap, caps[i]);

   for (unsigned i = 0; i < num_cpus; i++) {
      if (caps[i] < big_cap / 2)
         EXPECT_GT(clamp, caps[i]);
      else
         EXPECT_LE(clamp, caps[i]);
   }
}

} /* namespace */

TEST(u_cpu_detect, empty_and_null)
{
   int16_t nr_big = -1;
   uint16_t big_cap = 123;
   uint16_t clamp = 123;

   util_cpu_detect_big_cpus(NULL, 4, &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 0);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);

   const uint64_t caps[] = { 1024 };
   nr_big = -1;
   big_cap = 123;
   clamp = 123;
   util_cpu_detect_big_cpus(caps, 0, &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 0);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);
}

TEST(u_cpu_detect, homogeneous)
{
   int16_t nr_big = 0;
   uint16_t big_cap = 0;
   uint16_t clamp = 0;

   const uint64_t uniform[] = { 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 };
   util_cpu_detect_big_cpus(uniform, ARRAY_SIZE(uniform), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 8);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);

   const uint64_t single[] = { 1024 };
   util_cpu_detect_big_cpus(single, ARRAY_SIZE(single), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 1);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);

   const uint64_t all_zero[] = { 0, 0, 0, 0 };
   util_cpu_detect_big_cpus(all_zero, ARRAY_SIZE(all_zero), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 4);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);
}

TEST(u_cpu_detect, two_tier_small_below_half)
{
   int16_t nr_big = 0;
   uint16_t big_cap = 0;
   uint16_t clamp = 0;

   /* 4x E (383) + 12x P (1024), as on Apple T6041 (M4 Pro/Max). */
   const uint64_t t6041[] = {
      383, 383, 383, 383,
      1024, 1024, 1024, 1024, 1024, 1024,
      1024, 1024, 1024, 1024, 1024, 1024,
   };
   util_cpu_detect_big_cpus(t6041, ARRAY_SIZE(t6041), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 12);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 384);
   verify_partition_invariant(t6041, ARRAY_SIZE(t6041), clamp);
   verify_partition_invariant(t6041, ARRAY_SIZE(t6041), big_cap);

   /* Order-independent across unsorted CPU capacities. */
   const uint64_t unsorted[] = { 1024, 383, 1024, 383 };
   util_cpu_detect_big_cpus(unsorted, ARRAY_SIZE(unsorted), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 2);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 384);
   verify_partition_invariant(unsorted, ARRAY_SIZE(unsorted), clamp);

   /* 4x E (459) + 4x P (1024), as on Apple M1. */
   const uint64_t m1[] = { 459, 459, 459, 459, 1024, 1024, 1024, 1024 };
   util_cpu_detect_big_cpus(m1, ARRAY_SIZE(m1), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 4);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 460);
   verify_partition_invariant(m1, ARRAY_SIZE(m1), clamp);
}

TEST(u_cpu_detect, two_tier_boundary_and_above_half)
{
   int16_t nr_big = 0;
   uint16_t big_cap = 0;
   uint16_t clamp = 0;

   /* Small capacity one below half of big: clamp reaches big_cap / 2. */
   const uint64_t just_below[] = { 511, 511, 1024, 1024 };
   util_cpu_detect_big_cpus(just_below, ARRAY_SIZE(just_below), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 2);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 512);
   verify_partition_invariant(just_below, ARRAY_SIZE(just_below), clamp);

   /* Small capacity at half of big: every CPU counts as big. */
   const uint64_t at_half[] = { 512, 512, 1024, 1024 };
   util_cpu_detect_big_cpus(at_half, ARRAY_SIZE(at_half), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 4);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);

   /* Small capacity above half of big (e.g. M2/M3/M5 Max): every CPU counts as big. */
   const uint64_t above_half[] = { 520, 520, 520, 520, 1024, 1024, 1024, 1024 };
   util_cpu_detect_big_cpus(above_half, ARRAY_SIZE(above_half), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 8);
   EXPECT_EQ(big_cap, 0);
   EXPECT_EQ(clamp, 0);
}

TEST(u_cpu_detect, three_tier_big_mid_little)
{
   int16_t nr_big = 0;
   uint16_t big_cap = 0;
   uint16_t clamp = 0;

   /* 4x little (256) + 3x mid (600) + 1x prime (1024):
    * mid >= 512 counts as big, so clamp = 256 + 1 = 257 keeps the exact
    * same {mid, prime} placement set while avoiding an unnecessary 512 floor,
    * while big_cap stays 512 for high-floor pipelines.
    */
   const uint64_t mid_is_big[] = { 256, 256, 256, 256, 600, 600, 600, 1024 };
   util_cpu_detect_big_cpus(mid_is_big, ARRAY_SIZE(mid_is_big), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 4);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 257);
   verify_partition_invariant(mid_is_big, ARRAY_SIZE(mid_is_big), clamp);

   /* 2x little (200) + 4x mid (450) + 2x big (1024):
    * both 200 and 450 are < 512, so clamp = 450 + 1 = 451 excludes both tiers.
    */
   const uint64_t mid_is_small[] = { 200, 200, 450, 450, 450, 450, 1024, 1024 };
   util_cpu_detect_big_cpus(mid_is_small, ARRAY_SIZE(mid_is_small), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 2);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 451);
   verify_partition_invariant(mid_is_small, ARRAY_SIZE(mid_is_small), clamp);
}

TEST(u_cpu_detect, edge_cases_zero_and_large_caps)
{
   int16_t nr_big = 0;
   uint16_t big_cap = 0;
   uint16_t clamp = 0;

   const uint64_t zero_small[] = { 0, 1024 };
   util_cpu_detect_big_cpus(zero_small, ARRAY_SIZE(zero_small), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 1);
   EXPECT_EQ(big_cap, 512);
   EXPECT_EQ(clamp, 1);
   verify_partition_invariant(zero_small, ARRAY_SIZE(zero_small), clamp);

   const uint64_t huge_caps[] = { 100000, 300000 };
   util_cpu_detect_big_cpus(huge_caps, ARRAY_SIZE(huge_caps), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 1);
   EXPECT_EQ(big_cap, UINT16_MAX);
   EXPECT_EQ(clamp, UINT16_MAX);

   const uint64_t u64_max[] = { UINT64_MAX / 2 - 1, UINT64_MAX };
   util_cpu_detect_big_cpus(u64_max, ARRAY_SIZE(u64_max), &nr_big, &big_cap, &clamp);
   EXPECT_EQ(nr_big, 1);
   EXPECT_EQ(big_cap, UINT16_MAX);
   EXPECT_EQ(clamp, UINT16_MAX);
}

TEST(u_cpu_detect, min_capacity)
{
   /* No capacities, or all the same: nothing to clamp to. */
   const uint64_t uniform[] = { 1024, 1024, 1024, 1024 };
   EXPECT_EQ(util_cpu_detect_min_capacity(NULL, 4), 0);
   EXPECT_EQ(util_cpu_detect_min_capacity(uniform, 0), 0);
   EXPECT_EQ(util_cpu_detect_min_capacity(uniform, 1), 0);
   EXPECT_EQ(util_cpu_detect_min_capacity(uniform, ARRAY_SIZE(uniform)), 0);

   /* Small CPUs below and above half the largest capacity, in any order. */
   const uint64_t below_half[] = { 1024, 426, 426, 426, 426, 1024 };
   EXPECT_EQ(util_cpu_detect_min_capacity(below_half, ARRAY_SIZE(below_half)), 426);
   const uint64_t above_half[] = { 1024, 576, 576, 1024 };
   EXPECT_EQ(util_cpu_detect_min_capacity(above_half, ARRAY_SIZE(above_half)), 576);
   const uint64_t near_largest[] = { 754, 754, 1024, 1024 };
   EXPECT_EQ(util_cpu_detect_min_capacity(near_largest, ARRAY_SIZE(near_largest)), 754);

   /* Three tiers: the smallest one. */
   const uint64_t tiers[] = { 250, 250, 700, 700, 1024 };
   EXPECT_EQ(util_cpu_detect_min_capacity(tiers, ARRAY_SIZE(tiers)), 250);

   const uint64_t huge_caps[] = { 100000, 300000 };
   EXPECT_EQ(util_cpu_detect_min_capacity(huge_caps, ARRAY_SIZE(huge_caps)), UINT16_MAX);
}
