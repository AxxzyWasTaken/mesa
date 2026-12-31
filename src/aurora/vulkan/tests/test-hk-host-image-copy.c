/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host image copies through memory the application maps, unmaps and maps at
 * a placed address, and from two threads at once. The BO is a memfd, so what
 * a copy wrote can be read back from the file whichever mapping it went
 * through.
 */
#undef NDEBUG
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"

#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>

#define W    64
#define H    64
#define SIZE (4 * AIL_PAGESIZE)

static int backing = -1;
static unsigned mmaps, munmaps;
/* The agx_bo each mapping was made into, for the last two mappings. */
static struct agx_bo *mapped_bo[2];

/* While set, each mapping waits here until two threads are mapping. */
static pthread_barrier_t *mmap_rendezvous;
/* While set, each mapping takes 100 ms. */
static bool slow_mmap;

static void
mock_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
          size_t length)
{
   assert(!bo->_map);
   if (mmap_rendezvous)
      pthread_barrier_wait(mmap_rendezvous);
   if (slow_mmap)
      usleep(100 * 1000);

   bo->_map_size = length ?: bo->size;
   void *map = mmap(fixed_addr, bo->_map_size, PROT_READ | PROT_WRITE,
                    MAP_SHARED | (fixed_addr ? MAP_FIXED : 0), backing, 0);
   assert(map != MAP_FAILED);
   bo->_map = map;
   mapped_bo[p_atomic_inc_return(&mmaps) & 1] = bo;
}

static void
mock_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   assert(!munmap(bo->_map, agx_bo_map_size(bo)));
   p_atomic_inc(&munmaps);
}

__typeof__(__vk_errorf) __wrap___vk_errorf;
VkResult
__wrap___vk_errorf(const void *object, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   return result;
}

static void
init_image(struct hk_image *image)
{
   *image = (struct hk_image){0};
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   image->vk.extent = (VkExtent3D){W, H, 1};
   image->vk.mip_levels = 1;
   image->vk.array_layers = 1;
   image->plane_count = 1;
   image->planes[0].layout = (struct ail_layout){
      .width_px = W,
      .height_px = H,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&image->planes[0].layout);
   assert(image->planes[0].layout.size_B <= SIZE / 2);
}

static void
fill(uint32_t *texels, uint32_t seed)
{
   for (unsigned i = 0; i < W * H; ++i)
      texels[i] = seed * 0x9e3779b9u + i;
}

/* The image's texels as the BO holds them, read from the file. */
static void
backing_texels(const struct hk_image *image, uint64_t offset_B,
               uint32_t *texels)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   const uint32_t stride_B = ail_get_linear_stride_B(layout, 0);
   for (unsigned y = 0; y < H; ++y) {
      assert(pread(backing, texels + y * W, W * 4, offset_B + y * stride_B) ==
             W * 4);
   }
}

static void
to_image(VkDevice device, struct hk_image *image, const uint32_t *texels)
{
   const VkMemoryToImageCopyEXT region = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
      .pHostPointer = texels,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   const VkCopyMemoryToImageInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
      .dstImage = hk_image_to_handle(image),
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyMemoryToImageEXT(device, &info) == VK_SUCCESS);
}

static void
from_image(VkDevice device, struct hk_image *image, uint32_t *texels)
{
   const VkImageToMemoryCopyEXT region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
      .pHostPointer = texels,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   const VkCopyImageToMemoryInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
      .srcImage = hk_image_to_handle(image),
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyImageToMemoryEXT(device, &info) == VK_SUCCESS);
}

static void
image_to_image(VkDevice device, struct hk_image *src, struct hk_image *dst)
{
   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {W, H, 1},
   };
   const VkCopyImageToImageInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO_EXT,
      .srcImage = hk_image_to_handle(src),
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstImage = hk_image_to_handle(dst),
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyImageToImageEXT(device, &info) == VK_SUCCESS);
}

static void *
map(VkDevice device, VkDeviceMemory memory, void *placed)
{
   const VkMemoryMapPlacedInfoEXT placed_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
      .pPlacedAddress = placed,
   };
   const VkMemoryMapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .pNext = placed ? &placed_info : NULL,
      .flags = placed ? VK_MEMORY_MAP_PLACED_BIT_EXT : 0,
      .memory = memory,
      .size = VK_WHOLE_SIZE,
   };
   void *data = NULL;
   assert(hk_MapMemory2KHR(device, &info, &data) == VK_SUCCESS);
   assert(data && (!placed || data == placed));
   return data;
}

static void
unmap(VkDevice device, VkDeviceMemory memory, bool reserve)
{
   const VkMemoryUnmapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR,
      .flags = reserve ? VK_MEMORY_UNMAP_RESERVE_BIT_EXT : 0,
      .memory = memory,
   };
   assert(hk_UnmapMemory2KHR(device, &info) == VK_SUCCESS);
}

/* Whether [addr, addr + size) is one inaccessible mapping, per
 * /proc/self/maps: what an application's reservation must stay. */
static bool
reserved(const void *addr, size_t size)
{
   FILE *maps = fopen("/proc/self/maps", "r");
   assert(maps);
   char line[512];
   bool found = false;
   while (fgets(line, sizeof(line), maps)) {
      uintptr_t lo, hi;
      char perms[5];
      if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s", &lo, &hi, perms) != 3)
         continue;
      if (lo <= (uintptr_t)addr && (uintptr_t)addr + size <= hi) {
         found = !strcmp(perms, "---p");
         break;
      }
   }
   fclose(maps);
   return found;
}

/* Whether [addr, addr + size) is mapped readable and writable, per
 * /proc/self/maps. */
static bool
mapped_rw(const void *addr, size_t size)
{
   FILE *maps = fopen("/proc/self/maps", "r");
   assert(maps);
   char line[512];
   bool found = false;
   while (fgets(line, sizeof(line), maps)) {
      uintptr_t lo, hi;
      char perms[5];
      if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s", &lo, &hi, perms) != 3)
         continue;
      if (lo <= (uintptr_t)addr && (uintptr_t)addr + size <= hi) {
         found = !strncmp(perms, "rw", 2);
         break;
      }
   }
   fclose(maps);
   return found;
}

struct copy_job {
   VkDevice device;
   struct hk_image *image;
   uint32_t texels[W * H];
};

static void *
copy_thread(void *data)
{
   struct copy_job *job = data;
   to_image(job->device, job->image, job->texels);
   return NULL;
}

struct map_job {
   pthread_barrier_t *start;
   struct agx_bo *bo;
   void *map;
};

static void *
map_thread(void *data)
{
   struct map_job *job = data;
   pthread_barrier_wait(job->start);
   job->map = agx_bo_map(job->bo);
   return NULL;
}

struct test_img {
   struct hk_image img;
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   void *raw_alloc;
   size_t raw_size;
   bool guarded;
};

static void
create_test_img(struct hk_device *dev, struct test_img *t,
                VkImageType image_type, VkFormat vk_format,
                enum pipe_format pipe_format, enum ail_tiling tiling,
                uint32_t width, uint32_t height, uint32_t depth_or_layers,
                uint32_t levels, bool guarded)
{
   memset(t, 0, sizeof(*t));
   t->img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   t->img.vk.image_type = image_type;
   t->img.vk.format = vk_format;
   t->img.vk.extent = (VkExtent3D){
      .width = width,
      .height = height,
      .depth = image_type == VK_IMAGE_TYPE_3D ? depth_or_layers : 1,
   };
   t->img.vk.mip_levels = levels;
   t->img.vk.array_layers = image_type == VK_IMAGE_TYPE_3D ? 1 : depth_or_layers;
   t->img.plane_count = 1;
   t->img.planes[0].layout = (struct ail_layout){
      .width_px = width,
      .height_px = height,
      .depth_px = depth_or_layers,
      .sample_count_sa = 1,
      .levels = levels,
      .mipmapped_z = image_type == VK_IMAGE_TYPE_3D,
      .tiling = tiling,
      .format = pipe_format,
   };
   ail_make_miptree(&t->img.planes[0].layout);

   const size_t sz = (size_t)t->img.planes[0].layout.size_B;
   const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
   void *map_ptr = NULL;
   if (guarded) {
      /* Place the image BO immediately before an inaccessible PROT_NONE guard
       * page so any single byte written past layout.size_B traps with SIGSEGV. */
      const size_t rw_pages = align64(sz, pg);
      t->raw_size = rw_pages + pg;
      t->raw_alloc = mmap(NULL, t->raw_size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      assert(t->raw_alloc != MAP_FAILED);
      assert(mprotect((char *)t->raw_alloc + rw_pages, pg, PROT_NONE) == 0);
      map_ptr = (char *)t->raw_alloc + (rw_pages - sz);
      t->guarded = true;
   } else {
      t->raw_size = sz;
      t->raw_alloc = calloc(1, sz);
      assert(t->raw_alloc != NULL);
      map_ptr = t->raw_alloc;
   }

   t->va = (struct agx_va){.addr = 0x200000000, .size_B = sz};
   t->bo = (struct agx_bo){
      .dev = &dev->dev,
      .size = sz,
      .va = &t->va,
      ._map = map_ptr,
      ._map_size = sz,
   };
   t->mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   t->mem.vk.size = sz;
   t->mem.bo = &t->bo;
   t->mem.copy_map = map_ptr;
   t->img.planes[0].mem = &t->mem;
   t->img.planes[0].bo_offset_B = 0;
}

static void
destroy_test_img(struct test_img *t)
{
   if (t->guarded)
      assert(munmap(t->raw_alloc, t->raw_size) == 0);
   else
      free(t->raw_alloc);
}

static void
fill_pattern_bytes(uint8_t *buf, size_t n, uint32_t seed)
{
   for (size_t i = 0; i < n; ++i)
      buf[i] = (uint8_t)((seed * 131u + i * 37u + (i >> 8) * 17u) ^ 0x5au);
}

static void
upload_subresource_bytes(VkDevice device, struct hk_image *img, uint32_t level,
                         uint32_t base_layer, uint32_t layer_count,
                         const uint8_t *src_bytes)
{
   const struct ail_layout *layout = &img->planes[0].layout;
   const uint32_t mip_w = u_minify(layout->width_px, level);
   const uint32_t mip_h = u_minify(layout->height_px, level);
   const uint32_t bw = util_format_get_blockwidth(layout->format);
   const uint32_t bh = util_format_get_blockheight(layout->format);
   const uint32_t bsz = util_format_get_blocksize(layout->format);

   if (layout->tiling == AIL_TILING_LINEAR) {
      /* Populate linear image directly in block units so subsampled 2x1 linear
       * images work identically to uncompressed ones. */
      const uint32_t w_el = DIV_ROUND_UP(mip_w, bw);
      const uint32_t h_el = DIV_ROUND_UP(mip_h, bh);
      const uint64_t stride = ail_get_linear_stride_B(layout, level);
      const size_t row_B = (size_t)w_el * bsz;
      const size_t layer_B = row_B * h_el;
      uint8_t *base = (uint8_t *)img->planes[0].mem->copy_map +
                      ail_get_layer_level_B(layout, base_layer, level);
      for (uint32_t l = 0; l < layer_count; ++l) {
         uint8_t *dst_l = base + l * layout->layer_stride_B;
         const uint8_t *src_l = src_bytes + l * layer_B;
         for (uint32_t y = 0; y < h_el; ++y)
            memcpy(dst_l + y * stride, src_l + y * row_B, row_B);
      }
      return;
   }

   const VkMemoryToImageCopyEXT region = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
      .pHostPointer = src_bytes,
      .imageSubresource =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = level,
            .baseArrayLayer = img->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : base_layer,
            .layerCount = img->vk.image_type == VK_IMAGE_TYPE_3D ? 1 : layer_count,
         },
      .imageOffset = {0, 0, img->vk.image_type == VK_IMAGE_TYPE_3D ? (int32_t)base_layer : 0},
      .imageExtent = {mip_w, mip_h, img->vk.image_type == VK_IMAGE_TYPE_3D ? layer_count : 1},
   };
   const VkCopyMemoryToImageInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
      .dstImage = hk_image_to_handle(img),
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyMemoryToImageEXT(device, &info) == VK_SUCCESS);
}

static void
download_subresource_bytes(VkDevice device, struct hk_image *img, uint32_t level,
                           uint32_t base_layer, uint32_t layer_count,
                           uint8_t *dst_bytes)
{
   const struct ail_layout *layout = &img->planes[0].layout;
   const uint32_t mip_w = u_minify(layout->width_px, level);
   const uint32_t mip_h = u_minify(layout->height_px, level);
   const uint32_t bw = util_format_get_blockwidth(layout->format);
   const uint32_t bh = util_format_get_blockheight(layout->format);
   const uint32_t bsz = util_format_get_blocksize(layout->format);

   if (layout->tiling == AIL_TILING_LINEAR) {
      const uint32_t w_el = DIV_ROUND_UP(mip_w, bw);
      const uint32_t h_el = DIV_ROUND_UP(mip_h, bh);
      const uint64_t stride = ail_get_linear_stride_B(layout, level);
      const size_t row_B = (size_t)w_el * bsz;
      const size_t layer_B = row_B * h_el;
      const uint8_t *base = (const uint8_t *)img->planes[0].mem->copy_map +
                            ail_get_layer_level_B(layout, base_layer, level);
      for (uint32_t l = 0; l < layer_count; ++l) {
         const uint8_t *src_l = base + l * layout->layer_stride_B;
         uint8_t *dst_l = dst_bytes + l * layer_B;
         for (uint32_t y = 0; y < h_el; ++y)
            memcpy(dst_l + y * row_B, src_l + y * stride, row_B);
      }
      return;
   }

   const VkImageToMemoryCopyEXT region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
      .pHostPointer = dst_bytes,
      .imageSubresource =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = level,
            .baseArrayLayer = img->vk.image_type == VK_IMAGE_TYPE_3D ? 0 : base_layer,
            .layerCount = img->vk.image_type == VK_IMAGE_TYPE_3D ? 1 : layer_count,
         },
      .imageOffset = {0, 0, img->vk.image_type == VK_IMAGE_TYPE_3D ? (int32_t)base_layer : 0},
      .imageExtent = {mip_w, mip_h, img->vk.image_type == VK_IMAGE_TYPE_3D ? layer_count : 1},
   };
   const VkCopyImageToMemoryInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
      .srcImage = hk_image_to_handle(img),
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyImageToMemoryEXT(device, &info) == VK_SUCCESS);
}

static void
verify_i2i_case(struct hk_device *dev, VkImageType src_type, VkFormat src_vk,
                enum pipe_format src_pf, enum ail_tiling src_tiling,
                uint32_t src_w, uint32_t src_h, uint32_t src_d,
                uint32_t src_levels, uint32_t src_level, uint32_t src_x_el,
                uint32_t src_y_el, uint32_t src_z, VkImageType dst_type,
                VkFormat dst_vk, enum pipe_format dst_pf,
                enum ail_tiling dst_tiling, uint32_t dst_w, uint32_t dst_h,
                uint32_t dst_d, uint32_t dst_levels, uint32_t dst_level,
                uint32_t dst_x_el, uint32_t dst_y_el, uint32_t dst_z,
                uint32_t copy_w_el, uint32_t copy_h_el, uint32_t copy_layers,
                bool guard_dst, uint32_t seed)
{
   VkDevice device = hk_device_to_handle(dev);
   struct test_img src_t, dst_t;
   create_test_img(dev, &src_t, src_type, src_vk, src_pf, src_tiling, src_w,
                   src_h, src_d, src_levels, false);
   create_test_img(dev, &dst_t, dst_type, dst_vk, dst_pf, dst_tiling, dst_w,
                   dst_h, dst_d, dst_levels, guard_dst);

   const uint32_t src_bw = util_format_get_blockwidth(src_pf);
   const uint32_t src_bh = util_format_get_blockheight(src_pf);
   const uint32_t dst_bw = util_format_get_blockwidth(dst_pf);
   const uint32_t dst_bh = util_format_get_blockheight(dst_pf);
   const uint32_t bsz = util_format_get_blocksize(src_pf);
   assert(bsz == util_format_get_blocksize(dst_pf));

   const uint32_t src_mip_w = u_minify(src_w, src_level);
   const uint32_t src_mip_h = u_minify(src_h, src_level);
   const uint32_t dst_mip_w = u_minify(dst_w, dst_level);
   const uint32_t dst_mip_h = u_minify(dst_h, dst_level);
   const uint32_t src_w_el = DIV_ROUND_UP(src_mip_w, src_bw);
   const uint32_t src_h_el = DIV_ROUND_UP(src_mip_h, src_bh);
   const uint32_t dst_w_el = DIV_ROUND_UP(dst_mip_w, dst_bw);
   const uint32_t dst_h_el = DIV_ROUND_UP(dst_mip_h, dst_bh);

   const uint32_t src_slices =
      src_type == VK_IMAGE_TYPE_3D ? u_minify(src_d, src_level) : src_d;
   const uint32_t dst_slices =
      dst_type == VK_IMAGE_TYPE_3D ? u_minify(dst_d, dst_level) : dst_d;

   const size_t src_layer_B = (size_t)src_w_el * src_h_el * bsz;
   const size_t dst_layer_B = (size_t)dst_w_el * dst_h_el * bsz;
   uint8_t *src_ref = malloc(src_layer_B * src_slices);
   uint8_t *dst_expected = malloc(dst_layer_B * dst_slices);
   uint8_t *dst_actual = malloc(dst_layer_B * dst_slices);
   assert(src_ref && dst_expected && dst_actual);

   fill_pattern_bytes(src_ref, src_layer_B * src_slices, seed);
   fill_pattern_bytes(dst_expected, dst_layer_B * dst_slices, seed + 0x101u);

   upload_subresource_bytes(device, &src_t.img, src_level, 0, src_slices,
                            src_ref);
   upload_subresource_bytes(device, &dst_t.img, dst_level, 0, dst_slices,
                            dst_expected);

   /* Build VkImageCopy2 with extent in SOURCE texels (clamped to src mip
    * bounds, as Vulkan requires for non-block-aligned mips). */
   const uint32_t sx_px = src_x_el * src_bw;
   const uint32_t sy_px = src_y_el * src_bh;
   const uint32_t ext_w_px = MIN2(copy_w_el * src_bw, src_mip_w - sx_px);
   const uint32_t ext_h_px = MIN2(copy_h_el * src_bh, src_mip_h - sy_px);
   const uint32_t dx_px = dst_x_el * dst_bw;
   const uint32_t dy_px = dst_y_el * dst_bh;

   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = src_level,
            .baseArrayLayer = src_type == VK_IMAGE_TYPE_3D ? 0 : src_z,
            .layerCount = src_type == VK_IMAGE_TYPE_3D ? 1 : copy_layers,
         },
      .srcOffset = {(int32_t)sx_px, (int32_t)sy_px,
                    src_type == VK_IMAGE_TYPE_3D ? (int32_t)src_z : 0},
      .dstSubresource =
         {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = dst_level,
            .baseArrayLayer = dst_type == VK_IMAGE_TYPE_3D ? 0 : dst_z,
            .layerCount = dst_type == VK_IMAGE_TYPE_3D ? 1 : copy_layers,
         },
      .dstOffset = {(int32_t)dx_px, (int32_t)dy_px,
                    dst_type == VK_IMAGE_TYPE_3D ? (int32_t)dst_z : 0},
      .extent = {ext_w_px, ext_h_px,
                 src_type == VK_IMAGE_TYPE_3D ? copy_layers : 1},
   };
   const VkCopyImageToImageInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO_EXT,
      .srcImage = hk_image_to_handle(&src_t.img),
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstImage = hk_image_to_handle(&dst_t.img),
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   assert(hk_CopyImageToImageEXT(device, &info) == VK_SUCCESS);

   /* Compute expected destination element grid (including untouched border
    * elements and untouched layers/slices). */
   for (uint32_t l = 0; l < copy_layers; ++l) {
      const uint8_t *s_l = src_ref + (src_z + l) * src_layer_B;
      uint8_t *d_l = dst_expected + (dst_z + l) * dst_layer_B;
      for (uint32_t y = 0; y < copy_h_el; ++y) {
         memcpy(d_l + ((size_t)(dst_y_el + y) * dst_w_el + dst_x_el) * bsz,
                s_l + ((size_t)(src_y_el + y) * src_w_el + src_x_el) * bsz,
                (size_t)copy_w_el * bsz);
      }
   }

   memset(dst_actual, 0xaa, dst_layer_B * dst_slices);
   download_subresource_bytes(device, &dst_t.img, dst_level, 0, dst_slices,
                              dst_actual);
   assert(memcmp(dst_actual, dst_expected, dst_layer_B * dst_slices) == 0);

   free(src_ref);
   free(dst_expected);
   free(dst_actual);
   destroy_test_img(&src_t);
   destroy_test_img(&dst_t);
}

static void
test_mixed_tiling_and_compressed_image_to_image(struct hk_device *dev)
{
   /* 1. Mixed Linear <-> Optimal (H20): full & sub-rect copies, mip > 0,
    *    AIL_TILING_GPU and AIL_TILING_TWIDDLED. */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_LINEAR, 96, 80, 1, 1, 0, 13, 7, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_GPU, 130, 110, 1, 2, 0, 19, 23, 0, 57, 49, 1, true, 10);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_GPU, 130, 110, 1, 3, 1, 5, 9, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_LINEAR, 80, 70, 1, 1, 0, 11, 6, 0, 41, 33, 1, true, 11);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_LINEAR, 64, 64, 1, 1, 0, 4, 8, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_TWIDDLED, 80, 72, 1, 1, 0, 6, 10, 0, 48, 40, 1, true, 12);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_TWIDDLED, 80, 72, 1, 1, 0, 6, 10, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_LINEAR, 64, 64, 1, 1, 0, 4, 8, 0, 48, 40, 1, true, 13);

   /* 2. Tiled <-> Tiled block-compressed <-> uncompressed format
    *    reinterpretation (H21), including guard-paged dst BOs to catch any
    *    OOB write (e.g. 512x512 BC1 -> 128x128 R32G32 16x over-write bug). */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 512, 512, 1, 1, 0, 0, 0, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 128, 128, 1, 1, 0, 0, 0, 0, 128, 128, 1, true, 20);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 128, 128, 1, 1, 0, 0, 0, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 512, 512, 1, 1, 0, 0, 0, 0, 128, 128, 1, true, 21);

   /* Non-block-aligned BC1 mips (149x73 -> mip0 38x19, mip1 74x36 -> 19x9,
    * mip2 37x18 -> 10x5, mip3 18x9 -> 5x3, mip4 9x4 -> 3x1, mip5 4x2 -> 1x1,
    * mip6 2x1 -> 1x1, mip7 1x1 -> 1x1) <-> R32G32 both directions. */
   for (uint32_t lvl = 0; lvl < 8; ++lvl) {
      const uint32_t mw = u_minify(149, lvl);
      const uint32_t mh = u_minify(73, lvl);
      const uint32_t bw_el = DIV_ROUND_UP(mw, 4);
      const uint32_t bh_el = DIV_ROUND_UP(mh, 4);
      verify_i2i_case(dev,
         VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
         AIL_TILING_GPU, 149, 73, 1, 8, lvl, 0, 0, 0,
         VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
         AIL_TILING_GPU, bw_el, bh_el, 1, 1, 0, 0, 0, 0, bw_el, bh_el, 1, true,
         30 + lvl);
      verify_i2i_case(dev,
         VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
         AIL_TILING_GPU, bw_el, bh_el, 1, 1, 0, 0, 0, 0,
         VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
         AIL_TILING_GPU, 149, 73, 1, 8, lvl, 0, 0, 0, bw_el, bh_el, 1, true,
         40 + lvl);
   }

   /* Sub-rect targeting the partial edge/corner block of a 5x5 BC1 mip (2x2
    * blocks; block (1,1) covers only 1x1 pixel at (4,4))! */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 4, 4, 1, 1, 0, 2, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 5, 5, 1, 1, 0, 1, 1, 0, 1, 1, 1, true, 50);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 5, 5, 1, 1, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 4, 4, 1, 1, 0, 2, 1, 0, 1, 1, 1, true, 51);

   /* BC7 (4x4, 16B) <-> R32G32B32A32_UINT (1x1, 16B) non-aligned sub-rect +
    * multi-tile crossing (tile size 32x32 blocks = 128x128 px). */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC7_UNORM_BLOCK, PIPE_FORMAT_BPTC_RGBA_UNORM,
      AIL_TILING_GPU, 195, 141, 1, 2, 0, 5, 3, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_GPU, 50, 40, 1, 1, 0, 2, 4, 0,
      44, 33, 1, true, 60);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_GPU, 50, 40, 1, 1, 0, 2, 4, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC7_UNORM_BLOCK, PIPE_FORMAT_BPTC_RGBA_UNORM,
      AIL_TILING_GPU, 195, 141, 1, 2, 0, 5, 3, 0, 44, 33, 1, true, 61);

   /* ETC2_R8G8B8 (4x4, 8B) <-> R32G32_UINT (1x1, 8B), both tiled and mixed. */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, PIPE_FORMAT_ETC2_RGB8,
      AIL_TILING_GPU, 37, 29, 1, 3, 1, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 10, 8, 1, 1, 0, 2, 1, 0, 4, 3, 1, true, 70);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, PIPE_FORMAT_ETC2_RGB8,
      AIL_TILING_GPU, 37, 29, 1, 3, 1, 0, 0, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_LINEAR, 8, 6, 1, 1, 0, 1, 1, 0, 5, 4, 1, true, 71);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_LINEAR, 8, 6, 1, 1, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, PIPE_FORMAT_ETC2_RGB8,
      AIL_TILING_GPU, 37, 29, 1, 3, 1, 0, 0, 0, 5, 4, 1, true, 72);

   /* ASTC_5x4 (5x4, 16B) and ASTC_12x10 (12x10, 16B) <-> R32G32B32A32_UINT:
    * non-power-of-two block dimensions across multiple tiles and partial mips,
    * both tiled<->tiled and linear<->tiled! */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_GPU, 183, 137, 1, 2, 0, 2, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_GPU, 40, 36, 1, 1, 0, 1, 1, 0,
      35, 34, 1, true, 80);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_GPU, 40, 36, 1, 1, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_GPU, 183, 137, 1, 2, 0, 2, 1, 0, 35, 34, 1, true, 81);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_LINEAR, 6, 5, 1, 1, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_GPU, 13, 9, 1, 1, 0, 0, 0, 0, 3, 3, 1, true, 82);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_GPU, 13, 9, 1, 1, 0, 0, 0, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_LINEAR, 6, 5, 1, 1, 0, 2, 1, 0,
      3, 3, 1, true, 83);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, PIPE_FORMAT_ASTC_12x10,
      AIL_TILING_GPU, 25, 21, 1, 3, 0, 0, 0, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_GPU, 3, 3, 1, 1, 0, 0, 0, 0,
      3, 3, 1, true, 84);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT, AIL_TILING_LINEAR, 3, 3, 1, 1, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, PIPE_FORMAT_ASTC_12x10,
      AIL_TILING_GPU, 25, 21, 1, 3, 2, 0, 0, 0, 1, 1, 1, true, 85);

   /* Compressed <-> compressed with non-aligned mips & sub-rect offsets. */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_GPU, 37, 29, 1, 2, 0, 1, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, PIPE_FORMAT_ASTC_5x4,
      AIL_TILING_TWIDDLED, 43, 35, 1, 1, 0, 2, 2, 0, 7, 7, 1, true, 86);

   /* 3. Linear <-> Linear with subsampled 2x1 format (4B/2px) to verify
    *    element-unit addressing prevents 2x row over-copy! */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_G8B8G8R8_422_UNORM,
      PIPE_FORMAT_G8B8_G8R8_UNORM, AIL_TILING_LINEAR, 32, 16, 1, 1, 0, 3, 2, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_G8B8G8R8_422_UNORM,
      PIPE_FORMAT_G8B8_G8R8_UNORM, AIL_TILING_LINEAR, 24, 14, 1, 1, 0, 2, 1, 0,
      10, 9, 1, true, 90);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_G8B8G8R8_422_UNORM,
      PIPE_FORMAT_G8B8_G8R8_UNORM, AIL_TILING_LINEAR, 32, 16, 1, 1, 0, 2, 1, 0,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      AIL_TILING_LINEAR, 16, 16, 1, 1, 0, 1, 2, 0, 11, 10, 1, true, 91);

   /* 4. Multi-layer 2D arrays and 3D slices across mixed & tiled layouts
    *    (3D <-> 3D, 3D <-> 2D array, 2D array <-> 3D, 2D linear array <-> 3D). */
   verify_i2i_case(dev,
      VK_IMAGE_TYPE_3D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 21, 13, 4, 2, 0, 1, 1, 1,
      VK_IMAGE_TYPE_3D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 8, 6, 4, 1, 0, 2, 1, 1, 5, 3, 2, true, 100);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_3D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 10, 8, 4, 1, 0, 1, 1, 1,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 21, 17, 5, 1, 0, 1, 1, 2, 5, 4, 3, true, 101);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 21, 17, 5, 1, 0, 1, 1, 1,
      VK_IMAGE_TYPE_3D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_GPU, 10, 8, 4, 1, 0, 2, 1, 1, 5, 4, 3, true, 102);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_LINEAR, 10, 8, 4, 1, 0, 1, 1, 1,
      VK_IMAGE_TYPE_3D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 21, 17, 4, 1, 0, 1, 1, 1, 5, 4, 2, true, 103);

   verify_i2i_case(dev,
      VK_IMAGE_TYPE_3D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, PIPE_FORMAT_DXT1_RGBA,
      AIL_TILING_GPU, 21, 17, 4, 1, 0, 1, 1, 1,
      VK_IMAGE_TYPE_2D, VK_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32_UINT,
      AIL_TILING_LINEAR, 10, 8, 4, 1, 0, 1, 1, 1, 5, 4, 2, true, 104);
}

int
main(void)
{
   backing = memfd_create("hk-host-image-copy", MFD_CLOEXEC);
   assert(backing >= 0 && !ftruncate(backing, SIZE));

   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev);
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->dev.ops.bo_mmap = mock_mmap;
   dev->dev.ops.bo_munmap = mock_munmap;
   dev->dev.ops.bo_mmap_independent = true;
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   VkDevice device = hk_device_to_handle(dev);

   struct agx_va va = {.addr = 0x100000000, .size_B = SIZE};
   struct agx_bo bo = {.dev = &dev->dev, .size = SIZE, .va = &va};
   struct hk_device_memory mem = {0};
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem.vk.size = SIZE;
   mem.bo = &bo;
   VkDeviceMemory memory = hk_device_memory_to_handle(&mem);

   /* Two images in the memory, bound while it is mapped. */
   struct hk_image a, b;
   init_image(&a);
   init_image(&b);
   void *data = map(device, memory, NULL);
   memset(data, 0, SIZE);
   const VkBindImageMemoryInfo binds[2] = {
      {.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
       .image = hk_image_to_handle(&a),
       .memory = memory},
      {.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
       .image = hk_image_to_handle(&b),
       .memory = memory,
       .memoryOffset = SIZE / 2},
   };
   assert(hk_BindImageMemory2(device, 2, binds) == VK_SUCCESS);
   /* The 48-byte slot immediately preceding the second plane is free.
    * One byte of overlap with either plane must disqualify the input. */
   assert(mem.cover_image_ranges);
   assert(a.planes[0].layout.size_B <= SIZE / 2 - 48);
   assert(!hk_cover_range_miss(&mem, SIZE / 2 - 48, 48));
   assert(!strcmp(hk_cover_range_miss(&mem, SIZE / 2 - 47, 48), "image_alias"));
   assert(!strcmp(hk_cover_range_miss(&mem, a.planes[0].layout.size_B - 1, 48),
                  "image_alias"));
   /* Binding maps nothing. */
   assert(!mem.copy_map);

   static uint32_t in[W * H], out[W * H];

   /* Unmapped: private non-placed BO keeps its cached bo._map across unmap
    * while mem.map is cleared; the first host image copy allocates its own
    * independent mem.copy_map without disturbing bo._map. */
   void *cached_bo_map = data;
   unmap(device, memory, false);
   assert(!mem.map && bo._map == cached_bo_map);
   const unsigned before_copies = mmaps;
   fill(in, 1);
   to_image(device, &a, in);
   assert(mem.copy_map && mem.copy_map != cached_bo_map &&
          bo._map == cached_bo_map && mmaps == before_copies + 1);
   void *copy_map = mem.copy_map;
   backing_texels(&a, 0, out);
   assert(!memcmp(in, out, sizeof(in)));
   memset(out, 0, sizeof(out));
   from_image(device, &a, out);
   assert(!memcmp(in, out, sizeof(in)));
   image_to_image(device, &a, &b);
   backing_texels(&b, SIZE / 2, out);
   assert(!memcmp(in, out, sizeof(in)));
   /* One mapping serves every copy that follows. */
   from_image(device, &b, out);
   assert(mmaps == before_copies + 1 && mem.copy_map == copy_map);

   /* Mapped at a placed address: the copies keep their mapping, and what
    * they write shows through the application's. Placed mapping releases any
    * stale cached non-placed bo._map before creating the independent map. */
   void *placed =
      mmap(NULL, SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   assert(placed != MAP_FAILED);
   data = map(device, memory, placed);
   assert(mem.map == placed && mem.map_owned && !bo._map);
   const unsigned placed_mmaps = mmaps;
   fill(in, 2);
   to_image(device, &a, in);
   assert(!bo._map && mem.map == placed && mem.map_owned &&
          mmaps == placed_mmaps);
   assert(mem.copy_map == copy_map && mapped_rw(copy_map, SIZE));
   const uint32_t stride_B = ail_get_linear_stride_B(&a.planes[0].layout, 0);
   for (unsigned y = 0; y < H; ++y)
      assert(!memcmp((char *)placed + y * stride_B, in + y * W, W * 4));
   image_to_image(device, &a, &b);
   backing_texels(&b, SIZE / 2, out);
   assert(!memcmp(in, out, sizeof(in)));

   /* Unmapped with the range kept reserved: the copies leave the reservation
    * inaccessible and the application's mapping unmapped. */
   unmap(device, memory, true);
   assert(!mem.map && !mem.map_owned && !bo._map && reserved(placed, SIZE));
   fill(in, 3);
   to_image(device, &a, in);
   assert(!mem.map && !bo._map && reserved(placed, SIZE) &&
          mem.copy_map == copy_map);
   backing_texels(&a, 0, out);
   assert(!memcmp(in, out, sizeof(in)));

   /* Placed again, then unmapped: neither moves nor removes the copies'
    * mapping, which a copy on another thread could be using meanwhile. */
   data = map(device, memory, placed);
   assert(mem.map == placed && mem.map_owned && !bo._map &&
          mapped_rw(copy_map, SIZE));
   unmap(device, memory, false);
   assert(!mem.map && !mem.map_owned && !bo._map && mapped_rw(copy_map, SIZE));
   fill(in, 4);
   to_image(device, &a, in);
   backing_texels(&a, 0, out);
   assert(!memcmp(in, out, sizeof(in)));

   assert(munmap(copy_map, SIZE) == 0);

   /* Two threads copy into the two images of memory no copy has mapped yet,
    * and both map it at once: one mapping is kept, the other unmapped, and
    * both copies land in the memory, leaving bo._map untouched (NULL). */
   struct hk_device_memory mem2 = {0};
   mem2.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem2.vk.size = SIZE;
   mem2.bo = &bo;
   a.planes[0].mem = &mem2;
   b.planes[0].mem = &mem2;
   pthread_barrier_t rendezvous;
   assert(!pthread_barrier_init(&rendezvous, NULL, 2));
   mmap_rendezvous = &rendezvous;
   static struct copy_job jobs[2];
   pthread_t threads[2];
   const unsigned race_mmaps = mmaps, race_munmaps = munmaps;
   for (unsigned i = 0; i < 2; ++i) {
      jobs[i] = (struct copy_job){.device = device, .image = i ? &b : &a};
      fill(jobs[i].texels, 5 + i);
      assert(!pthread_create(&threads[i], NULL, copy_thread, &jobs[i]));
   }
   for (unsigned i = 0; i < 2; ++i)
      assert(!pthread_join(threads[i], NULL));
   mmap_rendezvous = NULL;
   pthread_barrier_destroy(&rendezvous);
   assert(mmaps == race_mmaps + 2 && munmaps == race_munmaps + 1);
   assert(mem2.copy_map && !bo._map && mapped_rw(mem2.copy_map, SIZE));
   backing_texels(&a, 0, out);
   assert(!memcmp(jobs[0].texels, out, sizeof(out)));
   backing_texels(&b, SIZE / 2, out);
   assert(!memcmp(jobs[1].texels, out, sizeof(out)));
   assert(munmap(mem2.copy_map, SIZE) == 0);

   /* Two threads map a BO's shared mapping for the first time at once, the
    * first while the second starts: it is mapped once, and both get that
    * mapping. */
   struct agx_bo bo2 = {.dev = &dev->dev, .size = SIZE, .va = &va};
   pthread_barrier_t start;
   assert(!pthread_barrier_init(&start, NULL, 2));
   static struct map_job map_jobs[2];
   slow_mmap = true;
   const unsigned shared_mmaps = mmaps;
   for (unsigned i = 0; i < 2; ++i) {
      map_jobs[i] = (struct map_job){.start = &start, .bo = &bo2};
      assert(!pthread_create(&threads[i], NULL, map_thread, &map_jobs[i]));
   }
   for (unsigned i = 0; i < 2; ++i)
      assert(!pthread_join(threads[i], NULL));
   slow_mmap = false;
   assert(mmaps == shared_mmaps + 1);
   assert(map_jobs[0].map && map_jobs[0].map == map_jobs[1].map &&
          map_jobs[0].map == bo2._map);
   assert(munmap(bo2._map, SIZE) == 0);

   /* The same on a backend that can only map a BO itself: it is mapped
    * once, in place, and both threads get that mapping. */
   dev->dev.ops.bo_mmap_independent = false;
   struct agx_bo bo3 = {.dev = &dev->dev, .size = SIZE, .va = &va};
   mapped_bo[0] = mapped_bo[1] = NULL;
   slow_mmap = true;
   const unsigned inplace_mmaps = mmaps;
   for (unsigned i = 0; i < 2; ++i) {
      map_jobs[i] = (struct map_job){.start = &start, .bo = &bo3};
      assert(!pthread_create(&threads[i], NULL, map_thread, &map_jobs[i]));
   }
   for (unsigned i = 0; i < 2; ++i)
      assert(!pthread_join(threads[i], NULL));
   slow_mmap = false;
   assert(mmaps == inplace_mmaps + 1);
   assert(mapped_bo[mmaps & 1] == &bo3);
   assert(map_jobs[0].map && map_jobs[0].map == map_jobs[1].map &&
          map_jobs[0].map == bo3._map);
   assert(munmap(bo3._map, SIZE) == 0);
   dev->dev.ops.bo_mmap_independent = true;
   pthread_barrier_destroy(&start);

   test_mixed_tiling_and_compressed_image_to_image(dev);

   util_dynarray_fini(&mem.cover_writes);
   simple_mtx_destroy(&mem.shader_reach.lock);
   close(backing);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   vk_object_base_finish(&dev->vk.base);
   free(dev);
   puts("PASS: host image copies keep their own mapping, handle all linear/optimal "
        "combinations, and scale block-compressed/format-reinterpreting regions");
   return 0;
}
