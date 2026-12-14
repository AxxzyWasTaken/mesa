/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/isa/disasm.h"
#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_pbe_agx3_core.h"
#include "agx_pack.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_g17p_compression.h"
#include "hk_g17p_decompress.h"
#include "hk_g17p_storage_decomp.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"

struct mock_device {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device *dev;
   uint8_t sampled_heap[64 * 32];
};

static void
mock_device_init(struct mock_device *m, enum agx_chip chip)
{
   memset(m, 0, sizeof(*m));
   m->dev = calloc(1, sizeof(*m->dev));
   assert(m->dev);

   vk_object_base_init(NULL, &m->instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   m->instance.vk.base.client_visible = true;
   list_inithead(&m->instance.vk.debug_utils.callbacks);
   list_inithead(&m->instance.vk.debug_report.callbacks);

   m->pdev.vk.instance = &m->instance.vk;
   m->pdev.dev.chip = chip;

   m->dev->vk.physical = &m->pdev.vk;
   m->dev->vk.alloc = *vk_default_allocator();
   m->dev->dev.chip = chip;
   vk_object_base_init(&m->dev->vk, &m->dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   hk_g17p_storage_decomp_device_init(m->dev, chip);

   /* Minimal in-memory sampled_images descriptor table for hk_CreateImageView. */
   const uint32_t heap_entries = 64;
   simple_mtx_init(&m->dev->sampled_images.mutex, mtx_plain);
   m->dev->sampled_images.desc_size = 32;
   m->dev->sampled_images.alloc = heap_entries;
   m->dev->sampled_images.max_alloc = heap_entries;
   m->dev->sampled_images.next_desc = 1;
   m->dev->sampled_images.map = m->sampled_heap;
   m->dev->sampled_images.free_table =
      calloc(heap_entries, sizeof(uint32_t));
   m->dev->sampled_images.replay_free_table =
      calloc(heap_entries, sizeof(uint32_t));
   assert(m->dev->sampled_images.free_table &&
          m->dev->sampled_images.replay_free_table);
}

static void
mock_device_finish(struct mock_device *m)
{
   free(m->dev->sampled_images.free_table);
   free(m->dev->sampled_images.replay_free_table);
   simple_mtx_destroy(&m->dev->sampled_images.mutex);

   hk_g17p_storage_decomp_device_finish(m->dev);
   vk_object_base_finish(&m->dev->vk.base);
   vk_object_base_finish(&m->instance.vk.base);
   free(m->dev);
}

static VkImageCreateInfo
base_storage_rt_info(VkFormat format)
{
   return (VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { 256, 256, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
}

static void
test_parse_opt(void)
{
   assert(hk_g17p_storage_rt_compress_parse_opt(NULL));
   assert(hk_g17p_storage_rt_compress_parse_opt(""));
   assert(hk_g17p_storage_rt_compress_parse_opt("1"));
   assert(hk_g17p_storage_rt_compress_parse_opt("true"));
   assert(hk_g17p_storage_rt_compress_parse_opt("yes"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("0"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("false"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("FALSE"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("no"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("off"));
   assert(!hk_g17p_storage_rt_compress_parse_opt("OFF"));
}

static void
test_admission_rules(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   /* Core 1-8 BPP colour formats admitted with COLOR_ATTACHMENT | STORAGE. */
   const VkFormat admitted_fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16G16B16A16_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R16G16_SFLOAT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R32_UINT,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(admitted_fmts); ++i) {
      VkImageCreateInfo ci = base_storage_rt_info(admitted_fmts[i]);
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G16G, 0, &ci));
      /* Pure non-storage policy remains untouched. */
      assert(!hk_hal200_compression_eligible(AGX_CHIP_G17P, 0, 0, &ci));
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17S, 0, &ci));
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G14G, 0, &ci));

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);
      assert(!img->planes[0].layout.writeable_image);
      hk_DestroyImage(device, img_h, NULL);
   }
   assert(m.dev->g17p_storage_decomp.stats.admitted ==
          ARRAY_SIZE(admitted_fmts));

   /* 2D array + mip chain + ALIAS_BIT + cube-compatible admitted. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      ci.mipLevels = 4;
      ci.arrayLayers = 6;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);
      assert(img->planes[0].layout.page_aligned_layers);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Compatible mutable format list admitted; incompatible list rejected. */
   {
      const VkFormat compat_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_SRGB,
      };
      VkImageFormatListCreateInfo fl = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(compat_views),
         .pViewFormats = compat_views,
      };
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
      ci.pNext = &fl;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      const VkFormat incompat_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R32_UINT,
      };
      fl.viewFormatCount = ARRAY_SIZE(incompat_views);
      fl.pViewFormats = incompat_views;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Rejected cases: R11G11B10F, RGBA32F, storage-only (even with TRANSFER_DST),
    * sparse, external, MSAA, 3D, feedback loop, host transfer, disjoint, small. */
   const VkImageCreateInfo rejected[] = {
      /* R11G11B10F excluded (NaN loss in Gen9 compression). */
      base_storage_rt_info(VK_FORMAT_B10G11R11_UFLOAT_PACK32),
      /* 16-byte format excluded. */
      base_storage_rt_info(VK_FORMAT_R32G32B32A32_SFLOAT),
      /* Depth format excluded. */
      base_storage_rt_info(VK_FORMAT_D32_SFLOAT),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rejected); ++i) {
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0,
                                                      &rejected[i]));
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &rejected[i], NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Storage-only with TRANSFER_DST must NOT be falsely admitted even though
    * hk_image_init internally adds COLOR_ATTACHMENT_BIT for transfer dst. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Flags / usage / shape exclusions. */
   for (unsigned k = 0; k < 9; ++k) {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      VkExternalMemoryImageCreateInfo ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      switch (k) {
      case 0: ci.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT; break;
      case 1: ci.flags |= VK_IMAGE_CREATE_DISJOINT_BIT; break;
      case 2: ci.pNext = &ext; break;
      case 3: ci.samples = VK_SAMPLE_COUNT_4_BIT; break;
      case 4: ci.imageType = VK_IMAGE_TYPE_3D; ci.extent.depth = 4; break;
      case 5: ci.usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT; break;
      case 6: ci.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT; break;
      case 7: ci.extent.width = 8; ci.extent.height = 8; break;
      case 8: ci.tiling = VK_IMAGE_TILING_LINEAR; break;
      }
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      if (k != 0) { /* skip sparse VMA alloc on mock device */
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }
   }

   /* AGX_DBG_NOCOMPRESS disables admission. */
   m.dev->dev.debug |= AGX_DBG_NOCOMPRESS;
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }
   m.dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;

   mock_device_finish(&m);
}

static void
test_env_disable_in_child(void)
{
   /* Run before any hk_CreateImage in the parent initializes the once_flag so
    * the child genuinely exercises getenv("HK_G17P_STORAGE_RT_COMPRESS")=0. */
   pid_t pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      setenv("HK_G17P_STORAGE_RT_COMPRESS", "0", 1);
      struct mock_device child;
      mock_device_init(&child, AGX_CHIP_G17P);
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(hk_device_to_handle(child.dev), &ci, NULL, &img_h) ==
             VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(hk_device_to_handle(child.dev), img_h, NULL);
      mock_device_finish(&child);
      _exit(0);
   }
   int status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void
test_descriptor_packing(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   const VkFormat fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R32_UINT,
   };

   for (unsigned f = 0; f < ARRAY_SIZE(fmts); ++f) {
      VkImageCreateInfo ci = base_storage_rt_info(fmts[f]);
      ci.usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);

      const uint64_t base_addr = UINT64_C(0x4000100000);
      img->planes[0].addr = base_addr;
      const uint64_t meta_addr =
         base_addr + img->planes[0].layout.metadata_offset_B;

      /* Application view: storage descriptors MUST be uncompressed (with valid
       * atomic_sw sideband), while SAMPLED / INPUT / BG / EOT stay compressed. */
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmts[f],
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
      };
      VkImageView view_h = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
      struct hk_image_view *view = hk_image_view_from_handle(view_h);

      agx_unpack(NULL, &view->planes[0].sampled, TEXTURE_GEN9, sampled_tex);
      assert(sampled_tex.compressed);
      assert(sampled_tex.extended);
      assert(sampled_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].background, TEXTURE_GEN9, bg_tex);
      assert(bg_tex.compressed);
      assert(bg_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].ia, TEXTURE_GEN9, ia_tex);
      assert(ia_tex.compressed);
      assert(ia_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].ro_storage, TEXTURE_GEN9, ro_tex);
      assert(!ro_tex.compressed);
      assert(!ro_tex.extended);

      assert(view->planes[0].eot_pbe_valid);
      struct agx_pbe_agx3_2d_fields pbe_fields;
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].eot.opaque,
                                    sizeof(view->planes[0].eot.opaque),
                                    &pbe_fields));
      assert(pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == meta_addr);

      assert(view->planes[0].storage_pbe_valid);
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].storage.opaque,
                                    sizeof(view->planes[0].storage.opaque),
                                    &pbe_fields));
      assert(!pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == 0);
      assert(view->planes[0].storage_atomic_sw != 0);

      hk_DestroyImageView(device, view_h, NULL);

      /* Driver-internal storage view (block upload / block mip blit) MUST keep
       * compressed PBE so internal compressed tile writes remain valid. */
      VkImageViewUsageCreateInfo internal_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      };
      vi.flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA;
      vi.pNext = &internal_usage;
      assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
      view = hk_image_view_from_handle(view_h);
      assert(view->planes[0].storage_pbe_valid);
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].storage.opaque,
                                    sizeof(view->planes[0].storage.opaque),
                                    &pbe_fields));
      assert(pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == meta_addr);
      hk_DestroyImageView(device, view_h, NULL);

      hk_DestroyImage(device, img_h, NULL);
   }

   mock_device_finish(&m);
}

static VkImageMemoryBarrier2
make_img_barrier(VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                 VkAccessFlags2 dst_access)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = dst_access,
      .oldLayout = old_l,
      .newLayout = new_l,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
}

static void
test_barriers_dirty_alias_and_cross_cb(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   struct hk_device_memory mem_tex = {0};
   struct hk_device_memory mem_mixed = {0};
   p_atomic_set(&mem_mixed.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
   ci.mipLevels = 4;
   ci.arrayLayers = 2;

   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x5000000000);
   imgA->planes[0].mem = &mem_tex;
   imgB->planes[0].addr = UINT64_C(0x5000000000); /* aliases imgA */
   imgB->planes[0].mem = &mem_tex;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1. Dirty/clean tracking + partial mip trim. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 3, 0, 2);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));

   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 1, 0, 2);
   assert(hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 1, 2, 0, 2));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *rem = cmd.g17p_storage.dirty.data;
      assert(rem->base_mip == 1 && rem->mip_count == 2);
   }

   /* Re-dirtying mip 0 invalidates clean status and coalesces back to [0..3). */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 2);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *merged = cmd.g17p_storage.dirty.data;
      assert(merged->base_mip == 0 && merged->mip_count == 3);
   }

   /* 2. Barrier classification: RTV->SRV = NONE, unified RTV->SRV = NONE,
    *    RTV->UAV = DECOMPRESS, UAV->UAV (clean) = NONE, UNDEFINED/ZERO = RESET. */
   bool acquire = false;
   VkImageMemoryBarrier2 b_srv = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_srv, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   VkImageMemoryBarrier2 b_unified_srv = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_unified_srv, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   VkDependencyInfo srv_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_unified_srv,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &srv_dep);
   assert(m.dev->g17p_storage_decomp.stats.skipped_srv == 1);

   VkImageMemoryBarrier2 b_uav_explicit = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_explicit, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   VkImageMemoryBarrier2 b_uav_unified = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_unified, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_undef, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_RESET);

   VkImageMemoryBarrier2 b_zero = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_zero, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_RESET);

   /* Queue-family ownership transfer: release = NONE, acquire = DECOMPRESS. */
   VkImageMemoryBarrier2 b_qf = b_uav_unified;
   b_qf.srcQueueFamilyIndex = 0;
   b_qf.dstQueueFamilyIndex = 1;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_qf, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_qf, 1,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(acquire);

   /* Once clean, repeated UAV->UAV barrier needs 0 decompresses. */
   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 4, 0, 2);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_unified, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   /* 3. ALIAS_BIT VA eviction & buffer-alias flush checks. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 4, 0, 2);

   VkMemoryBarrier2 gmem_write = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo gmem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem_write,
   };
   /* Pure-texture memory heap: no eager buffer-alias flush! */
   assert(!hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));
   /* Mixed buffer+image heap: must flush before buffer write! */
   imgA->planes[0].mem = &mem_mixed;
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));
   imgA->planes[0].mem = &mem_tex;

   /* Transitioning overlapping ALIAS_BIT imgB from UNDEFINED evicts imgA. */
   VkImageMemoryBarrier2 b_alias_undef = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo alias_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_alias_undef,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &alias_dep);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(m.dev->g17p_storage_decomp.stats.alias_evicts == 1);
   assert(cmd.g17p_storage.evict_vas_before_storage.size != 0);

   /* 4. Cross-CB device-level state machine + vkDestroyImage / memory cleanup. */
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* CB1: renders to imgA -> leaves imgA dirty on device. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);

   /* CB2: samples imgA via SRV (no storage shader) -> 0 prep, still dirty. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   /* CB3: storage shader with no explicit image barrier -> prep pops imgA! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   /* CB4 renders to imgA, CB5 has ImageMemoryBarrier2 before storage -> 0 prep. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 1, 0, 1);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   /* Mixed buffer+image heap: CB6 renders imgA, CB7 writes buffer -> prep pops. */
   imgA->planes[0].mem = &mem_mixed;
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Cross-CB ALIAS VA eviction: CB8 renders imgA, CB9 transitions imgB from
    * UNDEFINED before storage -> imgA evicted, 0 prep! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_note_barrier(&cmd, &alias_dep);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   /* hk_FreeMemory cleanup removes bound dirty images immediately. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_forget_memory(m.dev, &mem_mixed);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   /* vkDestroyImage cleanup removes dirty entries immediately (zero dangling). */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_DestroyImage(device, imgA_h, NULL);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

/* Regression test for the bare-metal J616C r32f hang: every AGX3B precompiled
 * libagx_agx3_decompress variant must guard its conditional packed_r11
 * rendezvous barrier (f29=1) block with a bn (jmp_exec_none) after cndef so
 * non-R11 formats (e.g. r32f, rgba16f) never execute rendezvous barriers with
 * EXEC == 0. */
static void
test_decompress_kernel_skips_empty_exec_rendezvous_barriers(void)
{
   for (unsigned s = 0; s < 3; ++s) {
      for (unsigned l = 0; l < 2; ++l) {
         const struct agx_precompiled_kernel_info *info =
            (const void *)libagx_g17p[LIBAGX_AGX3_DECOMPRESS(s, l)];
         assert(info && info->main_size > 0);
         const uint8_t *base = (const uint8_t *)(info + 1);
         const uint8_t *code = base + info->main_offset;
         const size_t len = info->main_size;
         size_t off = 0;
         bool prev_was_cndef = false;
         unsigned guarded_bn = 0;
         unsigned unskipped_f29_bar = 0;

         while (off < len) {
            const char *disp = NULL;
            const signed ilen = agx3b_instr_length(code + off, len - off, &disp);
            assert(ilen > 0);
            const bool is_cndef =
               ilen == 4 && code[off] == 0x0f && code[off + 1] == 0x04;
            const bool is_bn =
               ilen == 10 && code[off] == 0x0f && code[off + 1] == 0x01;

            if (prev_was_cndef) {
               if (is_bn) {
                  guarded_bn++;
               } else {
                  size_t p = off;
                  while (p < len) {
                     const char *d2 = NULL;
                     const signed l2 = agx3b_instr_length(code + p, len - p, &d2);
                     assert(l2 > 0);
                     if (l2 == 6 && code[p] == 0x0f && code[p + 1] == 0x06)
                        break; /* cndend */
                     if (l2 == 6 && code[p] == 0x07 && (code[p + 3] & 0x20)) {
                        unskipped_f29_bar++;
                        break;
                     }
                     p += (size_t)l2;
                  }
               }
            }
            prev_was_cndef = is_cndef;
            off += (size_t)ilen;
         }

         assert(guarded_bn > 0);
         assert(unskipped_f29_bar == 0);
      }
   }
}

static void
test_cross_queue_isolation_post_prep_and_failed_submit_restore(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q1 = {0}, q2 = {0}, q_kick = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   assert(p_atomic_read(&dev_st->active_queue_count) == 1);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->active_queue_count) == 2);
   hk_g17p_storage_queue_init(m.dev, &q_kick, true);
   assert(p_atomic_read(&dev_st->active_queue_count) == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x6000000000);
   imgB->planes[0].addr = UINT64_C(0x6010000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Q1 produces imgA -> tagged with producer_queue == &q1. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->producer_queue ==
          &q1);

   /* Foreign queue Q2 running a storage shader must NEVER head-prep Q1's entry. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q2, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);

   /* Same queue Q1 (e.g. intra-submit CB1) DOES head-prep Q1's own entry. */
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Post-prep drain on Q1 drains only Q1's entries and leaves Q2's intact. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgB, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q2, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);

   hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q1, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(p_atomic_read(&imgB->g17p_storage_dev_dirty) == 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   /* Failed submit restores popped dirty entry into dev_st->dirty. */
   struct hk_g17p_storage_dirty_entry popped_A =
      *(struct hk_g17p_storage_dirty_entry *)prep.data;
   util_dynarray_clear(&prep);

   struct hk_g17p_storage_submit_ctx ctx = {0};
   ctx.used_slots = UTIL_DYNARRAY_INIT;
   ctx.inflight_slots = UTIL_DYNARRAY_INIT;
   ctx.prepped_dirty = UTIL_DYNARRAY_INIT;
   const struct hk_g17p_storage_inflight inf1 = {
      .id = ++dev_st->next_inflight_id,
      .image = imgA,
      .mem = NULL,
      .queue = &q1,
      .point = UINT64_MAX,
      .forgotten = false,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf1);
   p_atomic_set(&dev_st->inflight_count, 1);
   util_dynarray_append_typed(&ctx.inflight_slots,
                              struct hk_g17p_storage_inflight, inf1);
   util_dynarray_append_typed(&ctx.prepped_dirty,
                              struct hk_g17p_storage_dirty_entry, popped_A);
   ctx.active = true;

   hk_g17p_storage_submit_retire(m.dev, &q1, &ctx, VK_ERROR_OUT_OF_HOST_MEMORY, 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* Failed submit must NOT restore an entry already marked forgotten. */
   hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q1, &prep);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   memset(&ctx, 0, sizeof(ctx));
   ctx.used_slots = UTIL_DYNARRAY_INIT;
   ctx.inflight_slots = UTIL_DYNARRAY_INIT;
   ctx.prepped_dirty = UTIL_DYNARRAY_INIT;
   const struct hk_g17p_storage_inflight inf2 = {
      .id = ++dev_st->next_inflight_id,
      .image = imgA,
      .mem = NULL,
      .queue = &q1,
      .point = UINT64_MAX,
      .forgotten = true,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf2);
   p_atomic_set(&dev_st->inflight_count, 1);
   util_dynarray_append_typed(&ctx.inflight_slots,
                              struct hk_g17p_storage_inflight, inf2);
   util_dynarray_append_typed(&ctx.prepped_dirty,
                              struct hk_g17p_storage_dirty_entry, popped_A);
   ctx.active = true;

   hk_g17p_storage_submit_retire(m.dev, &q1, &ctx, VK_ERROR_OUT_OF_HOST_MEMORY, 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1); /* only imgB */
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* Lost device: wait_and_prune_inflight prunes immediately without hanging. */
   const struct hk_g17p_storage_inflight inf_lost = {
      .id = ++dev_st->next_inflight_id,
      .image = imgB,
      .mem = NULL,
      .queue = &q2,
      .point = 999,
      .forgotten = false,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf_lost);
   p_atomic_set(&dev_st->inflight_count, 1);
   p_atomic_set(&m.dev->vk._lost.lost, 1);
   hk_g17p_storage_dev_forget_image(m.dev, imgB);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   p_atomic_set(&m.dev->vk._lost.lost, 0);

   hk_g17p_storage_queue_finish(m.dev, &q_kick);
   assert(p_atomic_read(&dev_st->active_queue_count) == 2);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   assert(p_atomic_read(&dev_st->active_queue_count) == 1);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   assert(p_atomic_read(&dev_st->active_queue_count) == 0);

   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_pass_merge_and_render_pack_refusal(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);

   struct hk_image_view iview = {0};
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   struct hk_cs cs = {0};
   cs.stats.cmds = 1;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.sync.pass_vdm = &cs;
   cmd.state.gfx.render.layer_count = 1;
   cmd.state.gfx.render.tilebuffer.nr_samples = 1;
   cmd.state.gfx.render.color_att_count = 1;
   cmd.state.gfx.render.color_att[0].iview = &iview;
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* Both intra-CB pass_merge and cross-CB render_pack must refuse. */
   const char *why_merge = hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false);
   assert(why_merge && strcmp(why_merge, "g17p storage decomp") == 0);
   const char *why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);

   /* Suspending pass with DONT_CARE still marks dirty -> refused for render_pack. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);

   /* Non-suspending DONT_CARE does not mark dirty -> pass_merge allowed. */
   cmd.state.gfx.render.flags = 0;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);

   /* Non-storage compressed RT with STORE -> pass_merge allowed. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   img->g17p_storage_decomp = false;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   img->g17p_storage_decomp = true;

   hk_DestroyImage(device, img_h, NULL);
   mock_device_finish(&m);
}

static void
test_non_alias_va_eviction_and_buffer_alias(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_device_memory mem_mixed = {0};
   p_atomic_set(&mem_mixed.has_buffer_binding, 1);

   /* Create two overlapping images WITHOUT VK_IMAGE_CREATE_ALIAS_BIT. */
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.flags = 0;
   ci.mipLevels = 3;
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x7000000000);
   imgA->planes[0].mem = &mem_mixed;
   imgB->planes[0].addr = UINT64_C(0x7000000000);
   imgB->planes[0].mem = &mem_mixed;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Buffer-alias detection works without ALIAS_BIT. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   VkMemoryBarrier2 gmem_write = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo gmem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem_write,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));

   /* Transitioning overlapping non-ALIAS_BIT imgB from UNDEFINED evicts imgA. */
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(m.dev->g17p_storage_decomp.stats.alias_evicts == 1);

   /* Same-image partial-mip preservation: transitioning imgA mip 1 from
    * UNDEFINED must NOT evict imgA mip 0 from device dirty state! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_A_mip1 = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_A_mip1.subresourceRange.baseMipLevel = 1;
   b_undef_A_mip1.subresourceRange.levelCount = 1;
   VkDependencyInfo dep_A_mip1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_A_mip1,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_A_mip1);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->base_mip == 0);
   util_dynarray_clear(&prep);

   /* Cross-CB non-ALIAS_BIT buffer write flushes imgA on mixed heap. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   util_dynarray_clear(&prep);

   /* Cross-CB non-ALIAS_BIT imgB UNDEFINED transition evicts imgA. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_failed_decompress_preserves_dirty_and_sets_error(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   /* samplers.table.bo is NULL -> hk_agx3_decompress_layout_level returns false. */
   assert(m.dev->samplers.table.bo == NULL);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x8000000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);

   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   assert(!hk_g17p_storage_emit_image_range(&cmd, img, &range, false,
                                            AGX_BARRIER_ALL));
   assert(vk_command_buffer_has_error(&cmd.vk));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img, 0, 1, 0, 1));
   assert(cmd.g17p_storage.dirty.size != 0);

   /* Lazy gfx flush failure also preserves dirty state and records CB error. */
   cmd.vk.record_result = VK_SUCCESS;
   hk_g17p_storage_flush_dirty_gfx(&cmd);
   assert(vk_command_buffer_has_error(&cmd.vk));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img, 0, 1, 0, 1));
   assert(cmd.g17p_storage.dirty.size != 0);

   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_strict_g17p_isolation_and_deferred_clear_guard(void)
{
   /* 1. Non-G17P chips (M5, AGX2): enabled == false, zero tracking/submit work. */
   static const enum agx_chip non_g17p_chips[] = { AGX_CHIP_G17S, AGX_CHIP_G14G };
   for (unsigned i = 0; i < ARRAY_SIZE(non_g17p_chips); ++i) {
      struct mock_device m;
      mock_device_init(&m, non_g17p_chips[i]);
      assert(!m.dev->g17p_storage_decomp.enabled);

      VkDevice device = hk_device_to_handle(m.dev);
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(!img->g17p_storage_decomp);
      img->planes[0].addr = UINT64_C(0x9000000000);

      struct hk_cmd_buffer cmd = {0};
      cmd.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cmd.g17p_storage);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_note_barrier(&cmd, &dep);
      assert(cmd.g17p_storage.evict_vas_after.size == 0);

      hk_g17p_storage_flush_dirty_compute(&cmd);
      hk_g17p_storage_flush_dirty_gfx(&cmd);
      assert(!cmd.g17p_storage.uses_storage_shader);

      struct vk_command_buffer *cbs[1] = { &cmd.vk };
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };
      struct hk_queue q = {0};
      struct hk_g17p_storage_submit_ctx ctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q, &submit, &ctx, &eff) ==
             VK_SUCCESS);
      assert(eff == &submit);
      assert(!ctx.active);
      assert(m.dev->g17p_storage_decomp.stats.submits == 0);

      hk_DestroyImage(device, img_h, NULL);
      hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
      mock_device_finish(&m);
   }

   /* 2. G17P with empty dirty set must NOT flush unrelated deferred clears. */
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   assert(m.dev->g17p_storage_decomp.enabled);

   struct hk_image unrelated = {0};
   unrelated.g17p_storage_decomp = false;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = &unrelated;
   cmd.state.deferred_clear_count = 1;

   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.g17p_storage.uses_storage_shader);
   assert(cmd.state.deferred_clear_count == 1);

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_mid_pass_end_graphics_marks_dirty(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);

   struct hk_image_view iview = {0};
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   cmd.state.gfx.render.layer_count = 1;
   cmd.state.gfx.render.color_att_count = 1;
   cmd.state.gfx.render.color_att[0].iview = &iview;
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;

   /* Final render end with DONT_CARE does not mark dirty. */
   hk_g17p_storage_mark_render_dirty(&cmd, &cmd.state.gfx.render, false);
   assert(cmd.g17p_storage.dirty.size == 0);

   /* Mid-pass physical render split (e.g. intra-pass BY_REGION barrier) stores
    * via partial EOT regardless of store_op -> must mark dirty immediately! */
   hk_g17p_storage_mark_render_dirty(&cmd, &cmd.state.gfx.render, true);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)cmd.g17p_storage.dirty.data)->image ==
          img);

   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_gen9_decompress_channel_matched_swizzles(void)
{
   /* Regression test for Gen9 compressed 1-/2-/3-channel decompression
    * (e.g. R32_SFLOAT): hk_agx3_decompress_texture_format(9, ...) must emit
    * channel-matched swizzles rather than swizzling absent G/B/A channels. */
   static const struct {
      enum agx_channels channels;
      enum agx_texture_type type;
      enum agx_channel swizzle[4];
   } cases[] = {
      {AGX_CHANNELS_R8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R8G8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R16G16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R32G32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R5G6B5, AGX_TEXTURE_TYPE_UNORM,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R8G8B8A8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
      {AGX_CHANNELS_R16G16B16A16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
      {AGX_CHANNELS_R32G32B32A32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct AGX_TEXTURE cfg = {
         AGX_TEXTURE_header,
         .dimension = AGX_TEXTURE_DIMENSION_2D,
         .layout = AGX_LAYOUT_GPU,
         .channels = cases[i].channels,
         .address = 0x5ffda60000ull,
         .compressed = true,
         .extended = true,
         .acceleration_buffer = 0x5ffdab0000ull,
      };
      cfg.width = 300;
      cfg.height = 200;
      cfg.depth = 1;
      hk_agx3_decompress_texture_format(9, cases[i].channels, &cfg);
      assert(cfg.type == cases[i].type);
      assert(cfg.swizzle_r == cases[i].swizzle[0]);
      assert(cfg.swizzle_g == cases[i].swizzle[1]);
      assert(cfg.swizzle_b == cases[i].swizzle[2]);
      assert(cfg.swizzle_a == cases[i].swizzle[3]);

      struct hk_native_texture_descriptor packed;
      assert(hk_pack_native_texture(9, &packed, &cfg));
      struct AGX_TEXTURE_GEN9 hw;
      assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)&packed, &hw));
      assert(hw.swizzle_r == cases[i].swizzle[0]);
      assert(hw.swizzle_g == cases[i].swizzle[1]);
      assert(hw.swizzle_b == cases[i].swizzle[2]);
      assert(hw.swizzle_a == cases[i].swizzle[3]);
      if (cases[i].channels == AGX_CHANNELS_R32) {
         uint32_t w0 = 0;
         memcpy(&w0, packed.opaque, sizeof(w0));
         assert(w0 == 0xb9684862u);
      }
   }
}

int
main(void)
{
   test_parse_opt();
   test_env_disable_in_child();
   test_admission_rules();
   test_descriptor_packing();
   test_barriers_dirty_alias_and_cross_cb();
   test_decompress_kernel_skips_empty_exec_rendezvous_barriers();
   test_cross_queue_isolation_post_prep_and_failed_submit_restore();
   test_pass_merge_and_render_pack_refusal();
   test_non_alias_va_eviction_and_buffer_alias();
   test_failed_decompress_preserves_dirty_and_sets_error();
   test_strict_g17p_isolation_and_deferred_clear_guard();
   test_mid_pass_end_graphics_marks_dirty();
   test_gen9_decompress_channel_matched_swizzles();
   return 0;
}
