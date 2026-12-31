/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * One run of a program, for test-hk-hints-cache.py: open the disk caches as
 * creating a physical device does, print the emulation that earlier runs turned
 * on, turn on some more and close the caches.
 *
 *    hk_hints_cache_test <build> <gpu> [--no-name] [--old-long-texel]
 *                        [<hint>=<bits>]...
 *
 * --old-long-texel also stores the hint of the drivers that had a single bit for
 * long texel buffers of any type.
 */
#undef NDEBUG
#include "../hk_physical_device.c"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

uint8_t hk_compiler_id[32];

static bool no_name;
static unsigned open_caches;
static uint64_t cache_size;

__typeof__(util_get_process_name) __real_util_get_process_name,
                                  __wrap_util_get_process_name;
const char *
__wrap_util_get_process_name(void)
{
   return no_name ? NULL : __real_util_get_process_name();
}

__typeof__(disk_cache_create_with_default_size)
   __real_disk_cache_create_with_default_size,
   __wrap_disk_cache_create_with_default_size;
struct disk_cache *
__wrap_disk_cache_create_with_default_size(const char *gpu_name,
                                           const char *driver_id,
                                           uint64_t driver_flags,
                                           uint64_t default_size)
{
   /* The caches can share a directory, where the smallest limit applies. */
   CHECK(!cache_size || cache_size == default_size);
   cache_size = default_size;

   struct disk_cache *cache = __real_disk_cache_create_with_default_size(
      gpu_name, driver_id, driver_flags, default_size);
   CHECK(cache);
   ++open_caches;
   return cache;
}

__typeof__(disk_cache_destroy) __real_disk_cache_destroy,
                               __wrap_disk_cache_destroy;
void
__wrap_disk_cache_destroy(struct disk_cache *cache)
{
   CHECK(cache && open_caches);
   --open_caches;
   __real_disk_cache_destroy(cache);
}

static const struct {
   const char *name;
   size_t state;
   void (*remember)(struct hk_physical_device *pdev);
} hints[] = {
   {"min_lod", offsetof(struct hk_physical_device, min_lod_emulation_mask),
    hk_min_lod_emulation_remember},
   {"sparse_bda", offsetof(struct hk_physical_device, sparse_bda_residency),
    hk_sparse_bda_residency_remember},
   {"lod_bias", offsetof(struct hk_physical_device, lod_bias_emulation),
    hk_lod_bias_emulation_remember},
   {"long_texel", offsetof(struct hk_physical_device, long_texel_buffer),
    hk_long_texel_buffer_remember},
   {"store_window", offsetof(struct hk_physical_device, store_window),
    hk_store_window_remember},
};

static uint32_t *
hint_state(struct hk_physical_device *pdev, unsigned i)
{
   return (uint32_t *)((char *)pdev + hints[i].state);
}

static unsigned
count_fds(void)
{
   DIR *dir = opendir("/proc/self/fd");
   CHECK(dir);
   unsigned count = 0;
   while (readdir(dir))
      ++count;
   closedir(dir);
   return count;
}

int
main(int argc, char **argv)
{
   CHECK(argc >= 3);
   memset(hk_compiler_id, atoi(argv[1]), sizeof(hk_compiler_id));

   static struct hk_instance instance;
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   CHECK(pdev);
   pdev->vk.instance = &instance.vk;

   unsigned generation;
   char variant;
   CHECK(sscanf(argv[2], "%u%c", &generation, &variant) == 2);
   pdev->dev.params.gpu_generation = generation;
   pdev->dev.params.gpu_variant = variant;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.chip = agx_chip_from_identity(&pdev->dev.params);

   int arg = 3;
   if (arg < argc && !strcmp(argv[arg], "--no-name")) {
      no_name = true;
      ++arg;
   }

   const unsigned fds = count_fds();
   hk_physical_device_init_pipeline_cache(pdev);

   char build[2 * VK_UUID_SIZE + 1];
   mesa_bytes_to_hex(build, pdev->vk.properties.pipelineCacheUUID,
                     VK_UUID_SIZE);
   printf("build %s\n", build);
   for (unsigned i = 0; i < ARRAY_SIZE(hints); ++i)
      printf("%s %u\n", hints[i].name, *hint_state(pdev, i));

   if (arg < argc && !strcmp(argv[arg], "--old-long-texel")) {
      hk_hint_remember(pdev, "long_texel", 1);
      ++arg;
   }
   if (arg < argc && !strcmp(argv[arg], "--old-border")) {
      hk_hint_remember(pdev, "border", 1);
      ++arg;
   }
   CHECK(p_atomic_read(&pdev->border_emulation) == 0);

   /* As the first object that needs the emulation does. */
   for (; arg < argc; ++arg) {
      const char *bits = strchr(argv[arg], '=');
      CHECK(bits);
      unsigned i = 0;
      while (strncmp(argv[arg], hints[i].name, bits - argv[arg]) ||
             hints[i].name[bits - argv[arg]])
         CHECK(++i < ARRAY_SIZE(hints));
      *hint_state(pdev, i) |= strtoul(bits + 1, NULL, 0);
      hints[i].remember(pdev);
   }

   hk_physical_device_free_disk_cache(pdev);
   CHECK(!pdev->vk.disk_cache);
   CHECK(!open_caches);
   CHECK(count_fds() == fds);
   free(pdev);
   return 0;
}
