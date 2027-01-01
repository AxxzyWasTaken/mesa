/*
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "util/os_file.h"

int
main(void)
{
   char dir[] = "/tmp/mesa-os-read-file-XXXXXX";
   assert(mkdtemp(dir));
   char path[128];
   assert(snprintf(path, sizeof(path), "%s/data", dir) > 0);

   size_t size = 123;
   errno = 0;
   char *data = os_read_file(path, &size);
   assert(!data && errno == ENOENT && size == 123);

   FILE *f = fopen(path, "wb");
   assert(f);
   assert(fclose(f) == 0);

   size = 123;
   data = os_read_file(path, &size);
   assert(data && size == 0 && data[0] == '\0');
   free(data);

   unsigned char expected[257];
   for (size_t i = 0; i < sizeof(expected); ++i)
      expected[i] = (unsigned char)i;
   f = fopen(path, "wb");
   assert(f);
   assert(fwrite(expected, 1, sizeof(expected), f) == sizeof(expected));
   assert(fclose(f) == 0);
   data = os_read_file(path, &size);
   assert(data && size == sizeof(expected) &&
          memcmp(data, expected, size) == 0 && data[size] == '\0');
   free(data);

   /* Linux proc files may report st_size == 0 but contain several KiB. */
   data = os_read_file("/proc/self/status", &size);
   assert(data && size > 64 && data[size] == '\0');
   free(data);

   /* open() can succeed on directories, but read() fails with EISDIR. */
   size = 123;
   errno = 0;
   data = os_read_file(dir, &size);
   int saved_errno = errno;
   bool ok = !data && saved_errno == EISDIR && size == 123;
   free(data);

   assert(unlink(path) == 0);
   assert(rmdir(dir) == 0);
   if (!ok) {
      fprintf(stderr, "directory read must fail with EISDIR, preserving size\n");
      return 1;
   }
   return 0;
}
