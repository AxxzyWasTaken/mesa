/*
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include "util/os_file_notify.h"

struct state {
   pthread_mutex_t mutex;
   pthread_cond_t cond;
   unsigned count, created, deleted, dir_deleted;
};

static void
notify(void *data, const char *path, bool created, bool deleted, bool dir_deleted)
{
   struct state *s = data;
   (void)path;
   pthread_mutex_lock(&s->mutex);
   s->count++;
   s->created += created;
   s->deleted += deleted;
   s->dir_deleted += dir_deleted;
   pthread_cond_signal(&s->cond);
   pthread_mutex_unlock(&s->mutex);
}

static bool
wait_at_least(struct state *s, unsigned *value, unsigned expected)
{
   struct timespec until;
   clock_gettime(CLOCK_REALTIME, &until);
   until.tv_sec += 2;
   pthread_mutex_lock(&s->mutex);
   while (*value < expected) {
      if (pthread_cond_timedwait(&s->cond, &s->mutex, &until) != 0)
         break;
   }
   bool ok = *value >= expected;
   pthread_mutex_unlock(&s->mutex);
   return ok;
}

static unsigned
read_count(struct state *s)
{
   pthread_mutex_lock(&s->mutex);
   unsigned count = s->count;
   pthread_mutex_unlock(&s->mutex);
   return count;
}

static void
write_file(const char *path)
{
   FILE *f = fopen(path, "a");
   assert(f);
   assert(fputs("test\n", f) >= 0);
   assert(fclose(f) == 0);
}

int
main(void)
{
   char dir[] = "/tmp/mesa-file-notify-XXXXXX";
   assert(mkdtemp(dir));
   char target[128], other[128];
   assert(snprintf(target, sizeof(target), "%s/target", dir) > 0);
   assert(snprintf(other, sizeof(other), "%s/other", dir) > 0);
   struct state s = {
      .mutex = PTHREAD_MUTEX_INITIALIZER,
      .cond = PTHREAD_COND_INITIALIZER,
   };
   const char *error = NULL;
   write_file(target);
   os_file_notifier_t notifier =
      os_file_notifier_create(target, notify, &s, &error);
   if (!notifier) {
      fprintf(stderr, "%s\n", error ? error : "notifier creation failed");
      abort();
   }

   unsigned failures = 0;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL: %s\n", #x); failures++; } } while (0)
   CHECK(wait_at_least(&s, &s.count, 1));

   /* Ignore unrelated events, but continue reporting writes to the target. */
   unsigned count = read_count(&s);
   write_file(other);
   CHECK(!wait_at_least(&s, &s.count, count + 1));
   count = read_count(&s);
   write_file(target);
   CHECK(wait_at_least(&s, &s.count, count + 1));

   /* Atomic replacement moves a different inode into the watched name. */
   assert(rename(other, target) == 0);
   CHECK(wait_at_least(&s, &s.created, 1));
   count = read_count(&s);
   write_file(target);
   CHECK(wait_at_least(&s, &s.count, count + 1));

   /* Moving the watched name away is a deletion, moving it back is creation. */
   assert(rename(target, other) == 0);
   CHECK(wait_at_least(&s, &s.deleted, 1));
   assert(rename(other, target) == 0);
   CHECK(wait_at_least(&s, &s.created, 2));
   count = read_count(&s);
   write_file(target);
   CHECK(wait_at_least(&s, &s.count, count + 1));

   /* Ordinary deletion and recreation still work. */
   assert(unlink(target) == 0);
   CHECK(wait_at_least(&s, &s.deleted, 2));
   write_file(target);
   CHECK(wait_at_least(&s, &s.created, 3));
   count = read_count(&s);
   write_file(target);
   CHECK(wait_at_least(&s, &s.count, count + 1));

   os_file_notifier_destroy(notifier);
   assert(unlink(target) == 0);
   assert(rmdir(dir) == 0);
   pthread_cond_destroy(&s.cond);
   pthread_mutex_destroy(&s.mutex);
   return failures != 0;
}
