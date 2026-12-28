/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Counts the shaders the driver compiles, for tests that check what creating a
 * pipeline or recording a draw costs. A count does not depend on how fast the
 * machine happens to be.
 *
 * With AGX_MESA_DEBUG=shaderdb, agx_compile_shader_nir() prints one
 * "<STAGE> shader: ..." statistics line to stderr for every shader it
 * compiles, except internal ones. Prologs, epilogs and meta shaders are built
 * with nir_builder_init_simple_shader(), which marks them internal, so they
 * print nothing. A build from the application's shader does print: the shader
 * itself, a multisample variant, a border-emulating twin, or the inline-blend
 * program. Loading any of those from the disk cache compiles nothing, so it
 * prints nothing. The flag also turns Tier 0 off, so no shader is compiled a
 * second time to optimize it.
 *
 * A draw may queue its inline-blend program on a driver thread, which prints
 * its line whenever it is done, perhaps while the test still records. Each
 * line is therefore counted for the thread that printed it:
 * compile_count_own() is what the calling thread waited for, and
 * compile_count_background() is everything else.
 *
 * For that, stderr becomes an unbuffered stream whose write function runs on
 * the printing thread; glibc documents stderr as an assignable variable. The
 * stream stays for the life of the process, so no line is lost between two
 * counts, and passes everything on to the original stderr.
 *
 * The flag is part of the driver's cache identity (hk_codegen_env_hash()), so
 * call compile_count_enable() before the first Vulkan instance and keep it set
 * for every instance that shares the cache.
 */
#ifndef VULKAN_COMPILE_COUNT_H
#define VULKAN_COMPILE_COUNT_H

#ifndef _GNU_SOURCE
#error "fopencookie() needs _GNU_SOURCE"
#endif

#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Every complete line printed so far. Guarded by the lock of stderr, which
 * each print holds while the write function runs. */
static struct compile_count_line {
  pthread_t thread;
  char *text;
} *compile_count_log;
static size_t compile_count_log_size;

static inline ssize_t compile_count_write(void *cookie, const char *buf,
                                          size_t size) {
  /* A thread may print a line in several pieces. */
  static _Thread_local char line[1024];
  static _Thread_local size_t length;

  for (size_t done = 0; done < size;) {
    const ssize_t n = write(STDERR_FILENO, buf + done, size - done);
    if (n <= 0)
      break;
    done += n;
  }

  for (size_t i = 0; i < size; i++) {
    if (buf[i] != '\n') {
      if (length < sizeof(line) - 1)
        line[length++] = buf[i];
      continue;
    }
    line[length] = '\0';
    length = 0;
    compile_count_log = realloc(
        compile_count_log,
        (compile_count_log_size + 1) * sizeof(*compile_count_log));
    char *text = strdup(line);
    if (!compile_count_log || !text)
      abort();
    compile_count_log[compile_count_log_size++] =
        (struct compile_count_line){pthread_self(), text};
  }
  return size;
}

static inline void compile_count_enable(void) {
  const char *old = getenv("AGX_MESA_DEBUG");
  char flags[256];
  snprintf(flags, sizeof(flags), "%s%sshaderdb", old ? old : "",
           old && *old ? "," : "");
  setenv("AGX_MESA_DEBUG", flags, 1);

  FILE *file = fopencookie(NULL, "w", (cookie_io_functions_t){
      .write = compile_count_write});
  if (!file || setvbuf(file, NULL, _IONBF, 0) != 0) {
    perror("capturing stderr");
    exit(2);
  }
  stderr = file;
}

struct compile_count {
  size_t first;
  pthread_t thread;
};

/* Counts from here on; the calling thread is the one compile_count_own() is
 * about. A count needs no end and may be read any number of times. */
static inline void compile_count_begin(struct compile_count *c) {
  flockfile(stderr);
  *c = (struct compile_count){compile_count_log_size, pthread_self()};
  funlockfile(stderr);
}

static inline bool compile_count_is_stats_line(const char *line) {
  const char *p = line;
  while (*p >= 'A' && *p <= 'Z')
    p++;
  return p != line && !strncmp(p, " shader: ", 9);
}

static inline unsigned compile_count_shaders(const struct compile_count *c,
                                             bool own) {
  unsigned count = 0;
  flockfile(stderr);
  for (size_t i = c->first; i < compile_count_log_size; i++)
    count += compile_count_is_stats_line(compile_count_log[i].text) &&
             !pthread_equal(compile_count_log[i].thread, c->thread) == !own;
  funlockfile(stderr);
  return count;
}

/* Shaders compiled by the thread that began the count. */
static inline unsigned compile_count_own(const struct compile_count *c) {
  return compile_count_shaders(c, true);
}

/* Shaders compiled by any other thread. */
static inline unsigned compile_count_background(const struct compile_count *c) {
  return compile_count_shaders(c, false);
}

/* Lines printed by any thread that contain needle. */
static inline unsigned compile_count_lines(const struct compile_count *c,
                                           const char *needle) {
  unsigned count = 0;
  flockfile(stderr);
  for (size_t i = c->first; i < compile_count_log_size; i++)
    count += strstr(compile_count_log[i].text, needle) != NULL;
  funlockfile(stderr);
  return count;
}

/* What AURORA_MESA_DEBUG=perf reports of inline-blend programs. */
static inline unsigned
compile_count_inline_blend(const struct compile_count *c) {
  return compile_count_lines(c, "inline-blend program compiled");
}

static inline unsigned
compile_count_inline_blend_refused(const struct compile_count *c) {
  return compile_count_lines(c, "inline-blend program refused") +
         compile_count_lines(c, "inline-blend program failed");
}

/* Whether the device is an AGX2 one, from its name: "Apple M1 (G13G B0)". AGX2
 * links no fragment program when a pipeline is created, and builds
 * inline-blend programs only for a colour that is the same for every pixel. */
static inline bool compile_count_agx2(const char *device_name) {
  return strstr(device_name, "(G13") || strstr(device_name, "(G14");
}

/* Waits until an inline-blend program was compiled or refused, or for the
 * given time. Returns how long it took. */
static inline double
compile_count_wait_inline_blend(const struct compile_count *c, double seconds) {
  struct timespec t0, t1;
  double waited = 0;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  while (!compile_count_inline_blend(c) &&
         !compile_count_inline_blend_refused(c) && waited < seconds) {
    usleep(5000);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    waited = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
  }
  return waited;
}

/* Creating a pipeline from a vertex and a fragment shader compiles each of
 * them once. A third compile would be the inline-blend program, which only a
 * draw may ask for (hk_prelink_fast_linked()). */
#define COMPILE_COUNT_VS_FS 2

/* vkCmdDraw() of this many vertices with a vertex shader whose first three
 * cover the target and whose others fall outside of it. As the only draw of
 * its pass, a small draw up to HK_FS2CS_MAX_TRIS triangles may become a compute
 * dispatch (hk_fs2cs_try_defer_draw()), which links no fragment program at all. */
#define COMPILE_COUNT_DRAW_VERTICES 27

#endif
