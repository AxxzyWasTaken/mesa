/*
 * Copyright 2026 Jan Meisel
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include "util/ralloc.h"

static bool fail_trim_realloc;
static unsigned trim_realloc_calls;

static void *
test_trim_realloc(void *ptr, size_t size)
{
   trim_realloc_calls++;
   return fail_trim_realloc ? nullptr : realloc(ptr, size);
}

static void *
test_trim_reralloc(const void *ctx, void *ptr, size_t size)
{
   trim_realloc_calls++;
   return fail_trim_realloc ? nullptr : reralloc_size(ctx, ptr, size);
}

/* Only this test translation unit substitutes the inline allocators. */
#define realloc test_trim_realloc
#define reralloc_size test_trim_reralloc
#include "util/u_dynarray.h"
#undef reralloc_size
#undef realloc

TEST(util_dynarray, grow_within_capacity)
{
   uint8_t storage[16];
   struct util_dynarray array;
   util_dynarray_init_from_stack(&array, storage, sizeof(storage));

   void *first = util_dynarray_grow_bytes(&array, 1, 4);
   ASSERT_EQ(first, storage);
   ASSERT_EQ(array.size, 4);

   void *second = util_dynarray_grow_bytes(&array, 1, 4);
   EXPECT_EQ(second, storage + 4);
   EXPECT_EQ(array.data, storage);
   EXPECT_EQ(array.size, 8);
   EXPECT_EQ(array.capacity, sizeof(storage));
   EXPECT_EQ(array.mem_ctx, &util_dynarray_is_data_stack_allocated);

   util_dynarray_fini(&array);
}

TEST(util_dynarray, grow_past_stack_capacity)
{
   uint32_t storage[] = {0x12345678};
   struct util_dynarray array;
   util_dynarray_init_from_stack(&array, storage, sizeof(storage));
   array.size = sizeof(storage);

   uint32_t *next = static_cast<uint32_t *>(
      util_dynarray_grow_bytes(&array, 1, sizeof(uint32_t)));
   ASSERT_NE(next, nullptr);
   EXPECT_NE(array.data, storage);
   EXPECT_EQ(array.mem_ctx, nullptr);
   EXPECT_EQ(array.size, 2 * sizeof(uint32_t));
   EXPECT_GE(array.capacity, array.size);
   EXPECT_EQ(*static_cast<uint32_t *>(array.data), storage[0]);
   EXPECT_EQ(next, static_cast<uint32_t *>(array.data) + 1);

   util_dynarray_fini(&array);
}

TEST(util_dynarray, grow_overflow)
{
   struct util_dynarray array;
   util_dynarray_init(&array, nullptr);

   EXPECT_EQ(util_dynarray_grow_bytes(&array, UINT_MAX, 2), nullptr);
   EXPECT_EQ(array.data, nullptr);
   EXPECT_EQ(array.size, 0);
   EXPECT_EQ(array.capacity, 0);
}

TEST(util_dynarray, grow_zero_after_clear)
{
   struct util_dynarray array;
   util_dynarray_init(&array, nullptr);

   uint8_t *first = static_cast<uint8_t *>(
      util_dynarray_grow_zero(&array, uint8_t, 16));
   ASSERT_NE(first, nullptr);
   for (unsigned i = 0; i < 16; i++)
      EXPECT_EQ(first[i], 0);

   memset(first, 0xff, 16);
   util_dynarray_clear(&array);

   uint8_t *second = static_cast<uint8_t *>(
      util_dynarray_grow_zero(&array, uint8_t, 16));
   ASSERT_EQ(second, first);
   for (unsigned i = 0; i < 16; i++)
      EXPECT_EQ(second[i], 0);

   util_dynarray_fini(&array);
}

static void
test_trim_failure(void *mem_ctx)
{
   struct util_dynarray array;
   util_dynarray_init(&array, mem_ctx);
   ASSERT_NE(util_dynarray_resize_bytes(&array, 64, 1), nullptr);
   ASSERT_NE(util_dynarray_resize_bytes(&array, 16, 1), nullptr);
   memset(array.data, 0xab, array.size);
   void *data = array.data;
   unsigned capacity = array.capacity;
   ASSERT_GT(capacity, array.size);

   unsigned calls = trim_realloc_calls;
   fail_trim_realloc = true;
   util_dynarray_trim(&array);
   fail_trim_realloc = false;

   EXPECT_EQ(trim_realloc_calls, calls + 1);
   EXPECT_EQ(array.data, data);
   EXPECT_EQ(array.capacity, capacity);
   EXPECT_EQ(array.size, 16);

   /* Recover the old allocation if this test is run on the broken code. */
   if (!array.data) {
      array.data = data;
      array.capacity = capacity;
   }

   util_dynarray_trim(&array);
   ASSERT_NE(array.data, nullptr);
   EXPECT_EQ(array.capacity, array.size);
   for (unsigned i = 0; i < array.size; ++i)
      EXPECT_EQ(static_cast<uint8_t *>(array.data)[i], 0xab);

   util_dynarray_fini(&array);
}

TEST(util_dynarray, trim_heap_failure)
{
   test_trim_failure(nullptr);
}

TEST(util_dynarray, trim_ralloc_failure)
{
   void *ctx = ralloc_context(nullptr);
   ASSERT_NE(ctx, nullptr);
   test_trim_failure(ctx);
   ralloc_free(ctx);
}
