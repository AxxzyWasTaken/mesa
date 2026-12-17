/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdio.h>
#include <stdlib.h>

/*
 * A test check that runs whatever NDEBUG is set to. A test that checks with
 * assert() compiles to nothing under -Db_ndebug=true, together with every
 * call made inside the assert(), and then passes without testing anything.
 *
 * On failure, report the condition and where it is, and exit nonzero. The
 * exit is in a function so that a local named exit cannot hide it.
 */
#ifdef __GNUC__
__attribute__((noreturn))
#endif
static inline void
agx_test_check_failed(const char *file, int line, const char *func,
                      const char *condition)
{
   fprintf(stderr, "%s:%d: %s: check failed: %s\n", file, line, func,
           condition);
   exit(1);
}

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x))                                                                \
         agx_test_check_failed(__FILE__, __LINE__, __func__, #x);              \
   } while (0)
