/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_memory_budget.h"
#include "util/macros.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/socket.h>
#include <sys/sysinfo.h>
#include <sys/un.h>
#endif

/* mountinfo escapes whitespace and backslashes with octal sequences. */
static bool
unescape(char *s)
{
   if (!s)
      return false;

   char *out = s;
   while (*s) {
      if (s[0] == '\\' && s[1] >= '0' && s[1] <= '7' &&
          s[2] >= '0' && s[2] <= '7' && s[3] >= '0' && s[3] <= '7') {
         const unsigned val = (unsigned)(s[1] - '0') * 64u +
                              (unsigned)(s[2] - '0') * 8u +
                              (unsigned)(s[3] - '0');
         if (val == 0 || val > 255u)
            return false;
         *out++ = (char)(unsigned char)val;
         s += 4;
      } else {
         *out++ = *s++;
      }
   }
   *out = 0;
   return true;
}

static bool
path_is_safe_absolute(const char *path)
{
   if (!path || path[0] != '/')
      return false;

   const size_t len = strlen(path);
   if (strstr(path, "/../") || !strcmp(path, "/..") ||
       (len >= 3 && !strcmp(path + len - 3, "/..")))
      return false;

   return true;
}

static bool
read_counter(const char *directory, const char *name, uint64_t *value)
{
   if (!directory || !name || !value)
      return false;

   char path[PATH_MAX];
   const int n = !strcmp(directory, "/")
                    ? snprintf(path, sizeof(path), "/%s", name)
                    : snprintf(path, sizeof(path), "%s/%s", directory, name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return false;

   FILE *file = fopen(path, "re");
   if (!file)
      return false;

   char text[64];
   const size_t got = fread(text, 1, sizeof(text) - 1, file);
   const bool io_err = ferror(file) != 0;
   const bool overflow =
      got == sizeof(text) - 1 && fgetc(file) != EOF;
   fclose(file);
   if (io_err || overflow || got == 0 || memchr(text, '\0', got) != NULL)
      return false;
   text[got] = 0;

   if (text[0] < '0' || text[0] > '9')
      return false;

   errno = 0;
   char *end = NULL;
   unsigned long long result = strtoull(text, &end, 10);
   if (errno || end == text)
      return false;
   if (end != text + got && !(*end == '\n' && end + 1 == text + got))
      return false;
   *value = (uint64_t)result;
   return true;
}

static bool
build_hierarchy_path(const char *mount, const char *relative,
                     char path[PATH_MAX], size_t *root_len_out,
                     size_t *path_len_out)
{
   if (!mount || !relative || mount[0] != '/')
      return false;

   size_t root_len = strlen(mount);
   while (root_len > 1 && mount[root_len - 1] == '/')
      root_len--;
   if (root_len >= PATH_MAX)
      return false;

   const int n =
      (root_len == 1 && relative[0] == '/')
         ? snprintf(path, PATH_MAX, "%s", relative)
         : snprintf(path, PATH_MAX, "%.*s%s", (int)root_len, mount,
                    relative);
   if (n < 0 || (size_t)n >= PATH_MAX)
      return false;

   size_t path_len = (size_t)n;
   while (path_len > root_len && path[path_len - 1] == '/')
      path[--path_len] = 0;

   *root_len_out = root_len;
   *path_len_out = path_len;
   return true;
}

static bool
leaf_dir_exists(const char *mount, const char *relative)
{
   char path[PATH_MAX];
   size_t root_len, path_len;
   if (!build_hierarchy_path(mount, relative, path, &root_len, &path_len))
      return false;
   return access(path, F_OK) == 0;
}

static bool
available_in_hierarchy(const char *mount, const char *relative,
                       uint64_t *available)
{
   if (!available)
      return false;

   char path[PATH_MAX];
   size_t root_len, path_len;
   if (!build_hierarchy_path(mount, relative, path, &root_len, &path_len))
      return false;

   bool limited = false;
   uint64_t remaining = UINT64_MAX;
   for (;;) {
      uint64_t max, current;
      /* An unlimited node, or the hierarchy root without memory.max, can
       * still have a limited descendant or ancestor. */
      if (read_counter(path, "memory.max", &max) &&
          read_counter(path, "memory.current", &current)) {
         uint64_t free_bytes = current < max ? max - current : 0;
         if (free_bytes < remaining)
            remaining = free_bytes;
         limited = true;
      }

      if (path_len <= root_len)
         break;
      char *slash = strrchr(path, '/');
      if (!slash || (size_t)(slash - path) < root_len) {
         path[root_len] = 0;
         path_len = root_len;
      } else {
         *slash = 0;
         path_len = (size_t)(slash - path);
      }
   }

   if (limited)
      *available = remaining;
   return limited;
}

static int64_t
monotonic_time_ns(void)
{
   struct timespec ts;
   if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
      return 0;
   return (int64_t)ts.tv_sec * INT64_C(1000000000) + (int64_t)ts.tv_nsec;
}

bool
hk_get_cgroup_memory_available_cached(struct hk_cgroup_memory_cache *cache,
                                      const char *proc_cgroup,
                                      const char *proc_mountinfo,
                                      int64_t now_ns,
                                      uint64_t *available)
{
   if (!proc_cgroup || !proc_mountinfo || !available)
      return false;

   /* Fast path: reuse resolved cgroup v2 mount/relative pairs within the
    * hierarchy TTL so callers skip re-parsing /proc/self/cgroup and
    * /proc/self/mountinfo while still reading live memory counters. If any
    * cached leaf directory has vanished, invalidate and re-resolve now. */
   if (cache && cache->valid && !cache->overflow &&
       now_ns >= cache->resolved_ns &&
       now_ns - cache->resolved_ns < HK_CGROUP_HIERARCHY_CACHE_TTL_NS) {
      bool stale = false;
      bool limited = false;
      uint64_t remaining = UINT64_MAX;
      for (unsigned i = 0; i < cache->count; i++) {
         if (!leaf_dir_exists(cache->entries[i].mount,
                              cache->entries[i].relative)) {
            stale = true;
            break;
         }
         uint64_t free_bytes;
         if (available_in_hierarchy(cache->entries[i].mount,
                                    cache->entries[i].relative,
                                    &free_bytes)) {
            if (free_bytes < remaining)
               remaining = free_bytes;
            limited = true;
         }
      }
      if (!stale) {
         if (limited)
            *available = remaining;
         return limited;
      }
      cache->valid = false;
   }

   if (cache) {
      cache->valid = false;
      cache->overflow = false;
      cache->count = 0;
   }

   FILE *file = fopen(proc_cgroup, "re");
   if (!file)
      return false;

   char group[PATH_MAX] = {0};
   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;
      if (!strncmp(line, "0::/", 4)) {
         size_t length = strcspn(line + 3, "\n");
         if (length < sizeof(group)) {
            memcpy(group, line + 3, length);
            group[length] = 0;
         }
         break;
      }
   }
   fclose(file);

   /* A cgroup namespace outside the mounted hierarchy may expose ../ paths.
    * Do not follow those out of the cgroup mount. */
   if (!path_is_safe_absolute(group)) {
      free(line);
      return false;
   }

   file = fopen(proc_mountinfo, "re");
   if (!file) {
      free(line);
      return false;
   }

   bool limited = false;
   uint64_t remaining = UINT64_MAX;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;

      char *save = NULL;
      char *root = NULL, *mount = NULL, *fstype = NULL;
      unsigned field = 0;
      bool saw_sep = false;
      for (char *token = strtok_r(line, " \n", &save); token;
           token = strtok_r(NULL, " \n", &save)) {
         ++field;
         if (field == 4) {
            root = token;
         } else if (field == 5) {
            mount = token;
         } else if (field >= 7) {
            if (!saw_sep) {
               if (!strcmp(token, "-"))
                  saw_sep = true;
            } else {
               fstype = token;
               break;
            }
         }
      }
      if (!root || !mount || !fstype || strcmp(fstype, "cgroup2") != 0)
         continue;
      if (!unescape(root) || !unescape(mount) ||
          !path_is_safe_absolute(root) || !path_is_safe_absolute(mount))
         continue;

      size_t root_len = strlen(root);
      while (root_len > 1 && root[root_len - 1] == '/')
         root[--root_len] = 0;

      const char *relative;
      if (!strcmp(root, "/")) {
         relative = group;
      } else if (!strncmp(group, root, root_len) &&
                 (group[root_len] == '/' || group[root_len] == 0)) {
         relative = group + root_len;
      } else {
         continue;
      }

      if (cache && !cache->overflow) {
         const size_t mount_len = strlen(mount);
         const size_t rel_len = strlen(relative);
         if (cache->count < HK_CGROUP_CACHE_MAX_MOUNTS &&
             mount_len < PATH_MAX && rel_len < PATH_MAX) {
            struct hk_cgroup_mount_entry *entry =
               &cache->entries[cache->count++];
            memcpy(entry->mount, mount, mount_len + 1);
            memcpy(entry->relative, relative, rel_len + 1);
         } else {
            cache->overflow = true;
         }
      }

      uint64_t free_bytes;
      if (available_in_hierarchy(mount, relative, &free_bytes)) {
         if (free_bytes < remaining)
            remaining = free_bytes;
         limited = true;
      }
   }
   free(line);
   fclose(file);

   if (cache && !cache->overflow) {
      cache->resolved_ns = now_ns;
      cache->valid = true;
   }

   if (limited)
      *available = remaining;
   return limited;
}

bool
hk_get_cgroup_memory_available(const char *proc_cgroup,
                               const char *proc_mountinfo,
                               uint64_t *available)
{
   if (!proc_cgroup || !proc_mountinfo || !available)
      return false;

   /* Only engage the process-wide hierarchy cache for the real procfs paths;
    * synthetic paths used by unit tests overwrite files in place and expect
    * stateless reads unless they opt into hk_get_cgroup_memory_available_cached. */
   if (!strcmp(proc_cgroup, "/proc/self/cgroup") &&
       !strcmp(proc_mountinfo, "/proc/self/mountinfo")) {
      static pthread_mutex_t cgroup_cache_lock = PTHREAD_MUTEX_INITIALIZER;
      static struct hk_cgroup_memory_cache cgroup_cache;
      const int64_t now_ns = monotonic_time_ns();
      pthread_mutex_lock(&cgroup_cache_lock);
      const bool ok = hk_get_cgroup_memory_available_cached(
         &cgroup_cache, proc_cgroup, proc_mountinfo, now_ns, available);
      pthread_mutex_unlock(&cgroup_cache_lock);
      return ok;
   }

   return hk_get_cgroup_memory_available_cached(NULL, proc_cgroup,
                                                proc_mountinfo, 0, available);
}

#ifdef __linux__
static uint64_t
sysinfo_bytes(uint64_t count, unsigned int mem_unit)
{
   const uint64_t unit = mem_unit ? mem_unit : 1;
   return count > UINT64_MAX / unit ? UINT64_MAX : count * unit;
}
#endif

bool
hk_get_total_swap_memory(uint64_t *swap_total)
{
   if (!swap_total)
      return false;

#ifdef __linux__
   struct sysinfo info;
   if (sysinfo(&info) != 0)
      return false;

   *swap_total = sysinfo_bytes(info.totalswap, info.mem_unit);
   return true;
#else
   return false;
#endif
}

bool
hk_get_free_memory(uint64_t *free_ram, uint64_t *swap_free)
{
   if (!free_ram || !swap_free)
      return false;

#ifdef __linux__
   struct sysinfo info;
   if (sysinfo(&info) != 0)
      return false;

   /* Linux exports these same counters as MemFree and SwapFree in meminfo. */
   *free_ram = sysinfo_bytes(info.freeram, info.mem_unit);
   *swap_free = sysinfo_bytes(info.freeswap, info.mem_unit);
   return true;
#else
   return false;
#endif
}

#ifdef __linux__
static bool
proc_net_unix_has_listener(const char *proc_net_unix, const char *socket_path)
{
   if (!proc_net_unix || !path_is_safe_absolute(socket_path))
      return false;

   FILE *file = fopen(proc_net_unix, "re");
   if (!file)
      return false;

   const size_t want_len = strlen(socket_path);
   bool found = false;
   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;

      /* Linux net/unix/af_unix.c unix_seq_show():
       *   Num: RefCount Protocol Flags Type St Inode [Path]
       * Listening SOCK_STREAM sockets carry __SO_ACCEPTCON (0x00010000) in
       * Flags, Protocol == 00000000, Type == 0001 (SOCK_STREAM), and
       * St == 01 (SS_UNCONNECTED). */
      char *p = line;
      while (*p == ' ' || *p == '\t')
         p++;
      char *colon = strchr(p, ':');
      if (!colon || colon == p)
         continue;
      bool valid_num = true;
      for (const char *h = p; h < colon; h++) {
         const char c = *h;
         if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
               (c >= 'A' && c <= 'F'))) {
            valid_num = false;
            break;
         }
      }
      if (!valid_num)
         continue;
      p = colon + 1;

      unsigned long refcount, protocol, flags, type, state;
      unsigned long long inode;
      int consumed = 0;
      if (sscanf(p, " %lx %lx %lx %lx %lx %llu%n",
                 &refcount, &protocol, &flags, &type, &state,
                 &inode, &consumed) != 6)
         continue;

      if (consumed <= 0 || protocol != 0ul ||
          !(flags & 0x00010000ul) || type != 1ul || state != 1ul)
         continue;

      p += consumed;
      if (*p != ' ')
         continue;
      p++;

      size_t path_len = (size_t)nread - (size_t)(p - line);
      if (path_len > 0 && p[path_len - 1] == '\n')
         path_len--;
      if (path_len == want_len && memcmp(p, socket_path, want_len) == 0) {
         found = true;
         break;
      }
   }

   free(line);
   fclose(file);
   return found;
}
#endif

bool
hk_dynamic_swap_daemon_active(const char *socket_path,
                              const char *proc_net_unix)
{
#ifdef __linux__
   if (!path_is_safe_absolute(socket_path))
      return false;

   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   const size_t len = strlen(socket_path);
   if (len == 0 || len >= sizeof(addr.sun_path))
      return false;
   memcpy(addr.sun_path, socket_path, len + 1);

   const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
   if (fd >= 0) {
      int ret;
      do {
         ret = connect(fd, (const struct sockaddr *)&addr, sizeof(addr));
      } while (ret < 0 && errno == EINTR);
      const int err = ret == 0 ? 0 : errno;
      close(fd);

      if (ret == 0 || err == EINPROGRESS || err == EAGAIN)
         return true;

      /* The socket path is reachable in this mount namespace and the kernel
       * confirmed nobody is listening on it (stale socket or non-socket). */
      if (err == ECONNREFUSED || err == ENOTSOCK || err == EPROTOTYPE)
         return false;

      /* Fall back to /proc/net/unix only when the runtime path is hidden or
       * blocked by a mount/MAC sandbox. */
      if (err != ENOENT && err != ENOTDIR && err != EACCES && err != EPERM)
         return false;
   }

   return proc_net_unix_has_listener(proc_net_unix, socket_path);
#else
   (void)socket_path;
   (void)proc_net_unix;
   return false;
#endif
}

uint64_t
hk_memory_reserve_for_total(uint64_t total_ram)
{
   const uint64_t pct = total_ram / 50;
   return pct > HK_MEMORY_RESERVE_MIN ? pct : HK_MEMORY_RESERVE_MIN;
}

static uint64_t
two_thirds_u64(uint64_t x)
{
   return (x / 3) * 2 + ((x % 3) * 2) / 3;
}

/* Compute floor(a * b / d) without 64-bit overflow for 0 <= b <= d, d > 0. */
static uint64_t
mul_div_u64(uint64_t a, uint64_t b, uint64_t d)
{
#ifdef __SIZEOF_INT128__
   return (uint64_t)(((__uint128_t)a * b) / d);
#else
   const uint64_t q = a / d;
   const uint64_t r = a % d;
   uint64_t res = q * b;

   uint64_t rem = 0;
   uint64_t frac = 0;
   for (int bit = 63; bit >= 0; bit--) {
      frac <<= 1;
      if (rem >= d - rem) {
         rem -= (d - rem);
         frac += 1;
      } else {
         rem <<= 1;
      }
      if ((b >> bit) & 1u) {
         if (rem >= d - r) {
            rem -= (d - r);
            frac += 1;
         } else {
            rem += r;
         }
      }
   }
   return res + frac;
#endif
}

uint64_t
hk_effective_available_memory(uint64_t avail_ram, uint64_t free_ram,
                              uint64_t swap_free, uint64_t total_ram)
{
   const uint64_t reserve = hk_memory_reserve_for_total(total_ram);
   const uint64_t full_floor = reserve / HK_MEMORY_PHYSICAL_FLOOR_DIV;
   const uint64_t hard_floor = reserve / HK_MEMORY_PHYSICAL_HARD_FLOOR_DIV;

   /* When pinned shmem BOs leave little reclaimable memory, subtracting
    * kernel reserves can drive MemAvailable to zero despite free pages.
    * Use MemFree only for the taper so we never budget those reserves. */
   const uint64_t phys_floor_ram = MAX2(avail_ram, free_ram);
   if (swap_free == 0 || phys_floor_ram <= hard_floor)
      return avail_ram;

   uint64_t swap_credit = two_thirds_u64(swap_free);
   if (total_ram > 0) {
      const uint64_t occupied =
         total_ram > avail_ram ? total_ram - avail_ram : 0;
      const uint64_t max_credit = two_thirds_u64(occupied);
      if (swap_credit > max_credit)
         swap_credit = max_credit;
   }

   if (phys_floor_ram < full_floor) {
      /* Withhold (rem / span)^2 of the credit. Two mul_div_u64() steps
       * keep the taper monotonic without overflowing. */
      const uint64_t span = full_floor - hard_floor;
      const uint64_t rem = full_floor - phys_floor_ram;
      const uint64_t withheld =
         mul_div_u64(mul_div_u64(swap_credit, rem, span), rem, span);
      swap_credit -= withheld;
   }

   return avail_ram > UINT64_MAX - swap_credit ? UINT64_MAX
                                               : avail_ram + swap_credit;
}

bool
hk_system_memory_budget_allows(uint64_t alloc_size, uint64_t avail_ram,
                               uint64_t free_ram, uint64_t swap_free,
                               uint64_t total_ram)
{
   if (alloc_size < HK_MEMORY_CHECK_MIN)
      return true;

   const uint64_t reserve = hk_memory_reserve_for_total(total_ram);
   const uint64_t effective =
      hk_effective_available_memory(avail_ram, free_ram, swap_free, total_ram);
   return effective >= reserve && alloc_size <= effective - reserve;
}
