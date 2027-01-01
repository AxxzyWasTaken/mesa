/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_pbe_agx3_core.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"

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
   simple_mtx_init(&m->dev->image_va_binds_lock, mtx_plain);

   /* Minimal in-memory sampled_images descriptor table for hk_CreateImageView. */
   const uint32_t heap_entries = 64;
   simple_mtx_init(&m->dev->sampled_images.mutex, mtx_plain);
   m->dev->sampled_images.desc_size = 32;
   m->dev->sampled_images.alloc = heap_entries;
   m->dev->sampled_images.max_alloc = heap_entries;
   m->dev->sampled_images.next_desc = 1;
   m->dev->sampled_images.map = m->sampled_heap;
   m->dev->sampled_images.available.word_count =
      DIV_ROUND_UP(heap_entries, 64u);
   m->dev->sampled_images.available.words =
      calloc(m->dev->sampled_images.available.word_count,
             sizeof(*m->dev->sampled_images.available.words));
   assert(m->dev->sampled_images.available.words);
}

static void
mock_device_finish(struct mock_device *m)
{
   free(m->dev->sampled_images.available.words);
   free(m->dev->sampled_images.replay.words);
   simple_mtx_destroy(&m->dev->sampled_images.mutex);

   simple_mtx_destroy(&m->dev->image_va_binds_lock);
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
test_admission_rules(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   /* Core 1-8 BPP colour formats admitted with COLOR_ATTACHMENT | STORAGE
    * (excluding raw image-atomic formats R32_UINT and R32_SINT). */
   const VkFormat admitted_fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16G16B16A16_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R16G16_SFLOAT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_UINT,
      VK_FORMAT_R8_SRGB,
      VK_FORMAT_B8G8R8A8_UINT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(admitted_fmts); ++i) {
      VkImageCreateInfo ci = base_storage_rt_info(admitted_fmts[i]);
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G16G, 0, &ci));
      /* Pure non-storage policy remains untouched. */
      assert(!hk_hal200_compression_eligible(AGX_CHIP_G17P, 0, 0, &ci, 0));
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

   /* 2D array + mip chain + EXTENDED_USAGE_BIT + cube-compatible admitted. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags =
         VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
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
      ci.flags =
         VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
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

   /* Rejected cases: raw image-atomic formats (R32_UINT, R32_SINT), RGB9E5
    * (store class mismatch), depth, storage-only (even with TRANSFER_DST),
    * sparse, external, MSAA, 3D, feedback loop, host transfer, disjoint,
    * small. */
   const VkImageCreateInfo rejected[] = {
      /* Raw image-atomic integer formats excluded. */
      base_storage_rt_info(VK_FORMAT_R32_UINT),
      base_storage_rt_info(VK_FORMAT_R32_SINT),
      /* RGB9E5 excluded (EOT stores through R32_UINT class). */
      base_storage_rt_info(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32),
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

   /* ALIAS_BIT storage+RT targets are admitted on native Gen9/AGX3B (disjoint
    * placed targets stay compressed; overlapping binds pin-demote or
    * uncompress at bind time). Storage-only with ALIAS_BIT remains rejected. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G15G, 0, &ci));
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G16G, 0, &ci));
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      ci.mipLevels = 4;
      ci.arrayLayers = 6;
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      const VkFormat compat_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UINT,
         VK_FORMAT_R8G8B8A8_SINT,
         VK_FORMAT_R8G8B8A8_SRGB,
      };
      VkImageFormatListCreateInfo fl = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(compat_views),
         .pViewFormats = compat_views,
      };
      VkImageCreateInfo mut_ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      mut_ci.flags =
         VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      mut_ci.pNext = &fl;
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &mut_ci));
      assert(hk_CreateImage(device, &mut_ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      /* Storage-only with ALIAS_BIT remains rejected. */
      VkImageCreateInfo st_only = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      st_only.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      st_only.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &st_only));
      assert(hk_CreateImage(device, &st_only, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* R32_SFLOAT stays plain whenever MUTABLE_FORMAT_BIT or any float32 image
    * atomic feature is enabled. */
   {
      VkImageCreateInfo r32f = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
      assert(hk_g17p_storage_rt_compression_eligible_ex(AGX_CHIP_G17P, 0,
                                                        &r32f, false));
      assert(!hk_g17p_storage_rt_compression_eligible_ex(AGX_CHIP_G17P, 0,
                                                         &r32f, true));
      VkImageCreateInfo r32f_mut = r32f;
      const VkFormat r32_views[] = {
         VK_FORMAT_R32_SFLOAT,
         VK_FORMAT_R32_UINT,
      };
      VkImageFormatListCreateInfo r32_fl = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(r32_views),
         .pViewFormats = r32_views,
      };
      r32f_mut.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      r32f_mut.pNext = &r32_fl;
      assert(!hk_g17p_storage_rt_compression_eligible_ex(AGX_CHIP_G17P, 0,
                                                         &r32f_mut, false));
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &r32f_mut, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      bool *const float_atomic_flags[] = {
         &m.dev->vk.enabled_features.shaderImageFloat32Atomics,
         &m.dev->vk.enabled_features.shaderImageFloat32AtomicAdd,
         &m.dev->vk.enabled_features.shaderImageFloat32AtomicMinMax,
         &m.dev->vk.enabled_features.sparseImageFloat32Atomics,
         &m.dev->vk.enabled_features.sparseImageFloat32AtomicAdd,
         &m.dev->vk.enabled_features.sparseImageFloat32AtomicMinMax,
      };
      for (unsigned k = 0; k < ARRAY_SIZE(float_atomic_flags); ++k) {
         *float_atomic_flags[k] = true;
         assert(hk_CreateImage(device, &r32f, NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
         *float_atomic_flags[k] = false;
      }
   }

   /* Flags / usage / shape exclusions. */
   for (unsigned k = 0; k < 10; ++k) {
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
      case 9:
         ci.flags |= VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_DISJOINT_BIT;
         break;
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
test_descriptor_packing(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   const VkFormat fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R32_SFLOAT,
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
      /* 2D storage loads read layer 0 of an array (load_2d_image_as_array()) */
      assert(ro_tex.dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY);
      assert(ro_tex.depth == 1);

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
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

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
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_init(m.dev, &q_kick, true);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x6000000000);
   imgB->planes[0].addr = UINT64_C(0x6010000000);
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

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
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   assert(p_atomic_read(&dev_st->created_queue_count) == 0);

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

   /* Non-suspending, non-resuming compressed g17p_storage_decomp renders
    * (both dormant and active) are eligible for intra-CB pass_merge and
    * cross-CB render_pack; soundness is enforced by STORE-preservation,
    * draw-time storage-shader splitting, and render_pack boundary guards. */
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);

   /* Dormant suspending/resuming passes still refuse suspend-resume. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   const char *why_dorm_rpack =
      hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_dorm_rpack && strcmp(why_dorm_rpack, "g17p storage decomp") == 0);
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cmd.state.gfx.render.flags = VK_RENDERING_RESUMING_BIT;
   why_dorm_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_dorm_rpack && strcmp(why_dorm_rpack, "g17p storage decomp") == 0);
   cmd.state.gfx.render.flags = 0;

   /* Once an app STORAGE_BIT view is created, non-suspending/non-resuming
    * intra-CB pass_merge and cross-CB render_pack remain eligible. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);

   /* Demoted attachment using uncompressed EOT -> pass_merge, render_pack,
    * and suspend-resume are all allowed. */
   cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = true;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);
   cmd.state.gfx.render.flags = 0;
   cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = false;

   /* Suspending/resuming active pass still marks dirty -> refused for
    * render_pack and intra-CB pass_merge. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   const char *why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);
   const char *why_merge = hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false);
   assert(why_merge && strcmp(why_merge, "rendering flags") == 0);

   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cmd.state.gfx.render.flags = VK_RENDERING_RESUMING_BIT;
   why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);

   /* Non-suspending DONT_CARE does not mark dirty -> pass_merge allowed. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = 0;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);

   /* Non-storage compressed RT with STORE -> pass_merge allowed. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   img->g17p_storage_decomp = false;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);

   /* Leading TOP_OF_PIPE start timestamp on the first pass stays eligible for
    * intra-CB pass merging while still refused for cross-CB render packing. */
   cs.timestamp.start.handle = 1;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   const char *why_ts_rpack =
      hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_ts_rpack && strcmp(why_ts_rpack, "start timestamp") == 0);
   cs.timestamp.start.handle = 0;

   img->g17p_storage_decomp = true;

   hk_DestroyImage(device, img_h, NULL);
   mock_device_finish(&m);
}

static void
setup_g17p_merge_candidate(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           struct hk_image_view *iview, bool uncompressed_eot,
                           bool ordered)
{
   cmd->current_cs.gfx = NULL;
   cmd->sync.in_pass = false;
   cmd->state.m5_g17p_storage_merged = false;
   cmd->state.m5_ordered_split = false;
   cs->m5_continued_pass = false;
   cs->m5_ordered = false;
   cs->m5_non_local_src = false;
   cs->m5_att_available = false;
   cs->m5_ordered_needs_att_split = false;
   cs->stats.cmds = 1;
   cs->cr.width = 256;
   cs->cr.height = 256;
   cs->tib.nr_samples = 1;
   cmd->pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cs,
      .resume_current = cs->current,
      .after_current = cs->current,
      .end = cs->end,
      .next_seq = cmd->sync.next_seq,
      .sync_epoch = cmd->sync.epoch,
      .ordered = ordered,
      .render = {
         .area = {.offset = {0, 0}, .extent = {256, 256}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 256, .height = 256, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = iview,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .g17p_uncompressed_eot = uncompressed_eot,
         },
      },
   };
}

static void
test_pass_merge_and_render_pack_g17p_storage_guards(void)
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
   vk_object_base_init(&m.dev->vk, &iview.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.level_count = 1;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   uint8_t cs_buf[256] = {0};
   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.current = cs_buf;
   cs.end = cs_buf + sizeof(cs_buf);
   cs.uploaded_scissor = 1;
   cs.uploaded_zbias = 1;
   cs.sync.seq = 2;
   cs.sync.kind = HK_SYNC_GFX;

   struct hk_cmd_buffer cmd = {0};
   vk_object_base_init(&m.dev->vk, &cmd.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd.used_gfx = true;
   cmd.sync.next_seq = 3;
   list_inithead(&cmd.control_streams);
   list_addtail(&cs.node, &cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&iview),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };

   /* (i) Dormant compressed RT: intra-CB pass_merge ALLOWED when Pass 2 keeps
    * STORE (or STORE_OP_NONE), and sets m5_g17p_storage_merged. */
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == &cs);
   assert(cs.m5_continued_pass);
   assert(cmd.state.m5_g17p_storage_merged);

   /* Non-storage draw does NOT split the merged stream. */
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(!hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == &cs);
   assert(cmd.state.m5_g17p_storage_merged);

   /* (ii-a) Draw 0 with a storage shader splits cleanly BEFORE pre_gfx and
    * orders subsequent streams strictly after Pass 1's VDM stream. */
   cmd.state.gfx.shaders_use_storage_images = true;
   assert(hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dormant_dirty.size != 0);

   /* Verify hk_sync_pre_gfx_wait_all() waits on the split stream `cs`. */
   struct hk_cs pre_gfx = {0};
   pre_gfx.type = HK_CS_CDM;
   pre_gfx.sync.seq = 4;
   pre_gfx.sync.kind = HK_SYNC_GFX;
   list_addtail(&pre_gfx.node, &cmd.control_streams);
   hk_sync_pre_gfx_wait_all(&cmd, &pre_gfx);
   assert(pre_gfx.sync.dep[HK_SYNC_VDM].cut == &cs);
   list_del(&pre_gfx.node);

   /* (i-b) Active compressed RT (STORAGE_BIT view created): intra-CB merge
    * ALLOWED for STORE and STORE_OP_NONE; Draw 1 after a non-storage draw
    * still splits cleanly before storage shader pre_gfx. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   memset(cmd.sync.req, 0, sizeof(cmd.sync.req));
   cs.current = cs_buf;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == &cs);
   assert(cmd.state.m5_g17p_storage_merged);
   assert(cmd.state.gfx.render.color_att[0].store_op ==
          VK_ATTACHMENT_STORE_OP_STORE);
   /* Simulate a non-storage draw (Draw 0) in Pass 2 before switching to a
    * storage shader on Draw 1. */
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(!hk_m5_g17p_storage_split_before_draw(&cmd));
   cs.stats.cmds++;
   cmd.state.gfx.shaders_use_storage_images = true;
   assert(hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dirty.size != 0);

   /* (ii-b) Ordered continuation: hk_m5_ordered_draw_hazard() flags read-only
    * storage shaders (writes_external_memory == false) and
    * hk_m5_pass_merge_end_ordered() splits and orders after `cs`. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   memset(cmd.sync.req, 0, sizeof(cmd.sync.req));
   cs.current = cs_buf;
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, true);
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cs.m5_ordered);
   assert(cmd.state.m5_g17p_storage_merged);
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(hk_m5_ordered_draw_hazard(&cmd) == NULL);
   cmd.state.gfx.shaders_use_storage_images = true;
   const char *ord_why = hk_m5_ordered_draw_hazard(&cmd);
   assert(ord_why && strcmp(ord_why, "g17p storage shader") == 0);
   hk_m5_pass_merge_end_ordered(&cmd, ord_why);
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dirty.size != 0);

   /* (iii) Guard (a): STORE -> DONT_CARE refuses intra-CB pass_merge on
    * compressed g17p_storage_decomp RT, leaving pass_merge closed. */
   cs.current = cs_buf;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   assert(!hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);

   /* (iv) Cross-CB render_pack guards: allowed when CB2 has no storage shader
    * and no pre_gfx; refused on uses_storage_shader, head_has_pregfx,
    * STORE -> DONT_CARE, uncompressed-EOT mismatch, and SUSPENDING/RESUMING. */
   struct hk_cmd_buffer cb1 = {0}, cb2 = {0}, cb3 = {0};
   struct hk_cs cs1 = {0}, cs2 = {0}, cs3 = {0};
   uint8_t link_buf1[64] = {0}, link_buf2[64] = {0};
   cs1.type = cs2.type = cs3.type = HK_CS_VDM;
   cs1.stats.cmds = cs2.stats.cmds = cs3.stats.cmds = 1;
   cs1.cr.width = cs2.cr.width = cs3.cr.width = 256;
   cs1.cr.height = cs2.cr.height = cs3.cr.height = 256;
   cs1.cr.whole_attachments = cs2.cr.whole_attachments =
      cs3.cr.whole_attachments = true;
   cs1.tib.nr_samples = cs2.tib.nr_samples = cs3.tib.nr_samples = 1;

   struct hk_render_pack_pass base_pass = {
      .area = {.offset = {0, 0}, .extent = {256, 256}},
      .layer_count = 1,
      .color_count = 1,
      .layout_proof = true,
      .att[0] = {
         .iview = &iview,
         .image = &img->vk,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .samples = 1,
         .whole_attachment = true,
         .g17p_storage_decomp = true,
         .g17p_uncompressed_eot = false,
      },
   };

   cb1.vk.base.device = cb2.vk.base.device = cb3.vk.base.device = &m.dev->vk;
   cb1.render_pack.tail = true;
   cb1.render_pack.tail_has_g17p_storage_dirty = true;
   cb1.render_pack.terminate = link_buf1;
   cb1.render_pack.tail_pass = base_pass;

   cb2.render_pack.head = true;
   cb2.render_pack.tail = true;
   cb2.render_pack.tail_has_g17p_storage_dirty = true;
   cb2.render_pack.terminate = link_buf2;
   cb2.render_pack.head_pass = base_pass;
   cb2.render_pack.tail_pass = base_pass;

   cb3.render_pack.head = true;
   cb3.render_pack.head_pass = base_pass;

   struct hk_render_pack_run_state run;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_dirty);

   /* Clean CB2 (no storage shader, no pre_gfx, keeps compressed STORE): ALLOWED. */
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);

   /* CB2 uses a storage shader: REFUSED. */
   cb2.g17p_storage.uses_storage_shader = true;
   const char *rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage shader") == 0);
   cb2.g17p_storage.uses_storage_shader = false;

   /* CB2 has pre_gfx / leading compute: REFUSED at boundary AND pre_cs check. */
   cb2.render_pack.head_has_pregfx = true;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage pre-graphics") == 0);
   cb2.render_pack.head_has_pregfx = false;
   struct hk_cs bs_pre = { .type = HK_CS_CDM };
   uint16_t dummy_req[HK_SYNC_NUM_KINDS] = {0};
   rp_why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                          HK_SYNC_GFX, dummy_req, NULL);
   assert(rp_why && strcmp(rp_why, "g17p storage pre-graphics") == 0);

   /* CB2 drops STORE -> DONT_CARE on compressed g17p_storage_decomp RT: REFUSED. */
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage store drop") == 0);
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* CB2 switches to uncompressed EOT while CB1 wrote compressed: REFUSED. */
   cb2.render_pack.head_pass.att[0].g17p_uncompressed_eot = true;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage uncompressed eot") == 0);

   /* Demoted CB1 + demoted CB2 allows STORE -> DONT_CARE. */
   cb1.render_pack.tail_has_g17p_storage_dirty = false;
   cb1.render_pack.tail_pass.att[0].g17p_uncompressed_eot = true;
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   struct hk_render_pack_run_state demoted_run;
   hk_render_pack_run_start(&demoted_run, &cb1, &cs1);
   assert(!demoted_run.has_g17p_storage_dirty);
   assert(hk_render_pack_boundary(&demoted_run, &cb1, &cb2, &cs2, &cs1) == NULL);

   /* Demoted CB1 + compressed CB2: REFUSED (EOT compression mismatch). */
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cb2.render_pack.head_pass.att[0].g17p_uncompressed_eot = false;
   rp_why = hk_render_pack_boundary(&demoted_run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage eot mismatch") == 0);

   /* Restore compressed CB1 + CB2, join into 3-CB chain, verify CB3 guards. */
   cb1.render_pack.tail_has_g17p_storage_dirty = true;
   cb1.render_pack.tail_pass.att[0].g17p_uncompressed_eot = false;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);
   hk_render_pack_run_join(&run, &cb1, &cb2, &cs2);
   assert(run.has_g17p_storage_dirty);
   assert(hk_render_pack_boundary(&run, &cb2, &cb3, &cs3, &cs1) == NULL);
   cb3.g17p_storage.uses_storage_shader = true;
   rp_why = hk_render_pack_boundary(&run, &cb2, &cb3, &cs3, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage shader") == 0);
   cb3.g17p_storage.uses_storage_shader = false;

   /* (v) SUSPENDING/RESUMING stays refused in hk_render_pack_continues(). */
   struct hk_render_pack_pass susp_a = base_pass, res_b = base_pass;
   susp_a.flags = VK_RENDERING_SUSPENDING_BIT;
   res_b.flags = VK_RENDERING_RESUMING_BIT;
   rp_why = hk_render_pack_continues(&susp_a, &res_b, false, false, false);
   assert(rp_why && strcmp(rp_why, "g17p storage suspend/resume") == 0);
   struct hk_render_pack_pass norm_a = base_pass, susp_b = base_pass;
   susp_b.flags = VK_RENDERING_SUSPENDING_BIT;
   rp_why = hk_render_pack_continues(&norm_a, &susp_b, false, false, false);
   assert(rp_why && strcmp(rp_why, "g17p storage suspend/resume") == 0);

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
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
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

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
   hk_g17p_storage_note_storage_view(m.dev, img);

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
   struct hk_storage_batch batch = {0};
   assert(!hk_g17p_storage_emit_image_range(&cmd, &batch, img, &range, false));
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
   hk_g17p_storage_note_storage_view(m.dev, img);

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
   cmd.state.gfx.render.active_color_mask = BITFIELD_BIT(0);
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

static void
test_storage_view_gating_and_late_promotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE,
           imgC_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgC_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   struct hk_image *imgC = hk_image_from_handle(imgC_h);
   imgA->planes[0].addr = UINT64_C(0x9100000000);
   imgB->planes[0].addr = UINT64_C(0x9100000000); /* overlaps imgA */
   imgC->planes[0].addr = UINT64_C(0x9200000000);

   /* 1. Creating RTV-only, SRV-only, and driver-internal storage views must
    * NOT latch storage_view_created! */
   const VkImageUsageFlags non_storage_usages[] = {
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_storage_usages); ++i) {
      VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = non_storage_usages[i],
      };
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &usage,
         .image = imgA_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ci.format,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      assert(p_atomic_read(&imgA->g17p_storage_view_created) == 0);
      assert(p_atomic_read(&dev_st->stats.storage_views) == 0);
      hk_DestroyImageView(device, vh, NULL);
   }
   {
      VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      };
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .pNext = &usage,
         .image = imgA_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ci.format,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      assert(p_atomic_read(&imgA->g17p_storage_view_created) == 0);
      assert(p_atomic_read(&dev_st->stats.storage_views) == 0);
      hk_DestroyImageView(device, vh, NULL);
   }

   /* 2. Dormant barriers: UNDEFINED->COLOR_ATTACHMENT and COLOR_ATTACHMENT->
    * GENERAL emit 0 resets and 0 decompresses; ZERO_INITIALIZED still resets. */
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   bool acq = false;
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_gen = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_gen, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_zero = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_zero, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);

   /* 3. Dormant render stays out of cmd.dirty / dev_st->dirty and increments
    * zero_overhead_renders; VA eviction from imgB clears imgA's dormant record
    * so late STORAGE view creation on imgA does NOT corrupt live imgB. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(cmd.g17p_storage.dormant_dirty.size != 0);
   assert(!hk_g17p_storage_cmd_has_pending_dirty(&cmd));
   assert(p_atomic_read(&dev_st->stats.zero_overhead_renders) == 1);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(dev_st->dormant.size != 0);

   /* Overlapping imgB UNDEFINED transition evicts imgA from dev_st->dormant! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&imgA->g17p_storage_ever_compressed) == 0);

   /* 4. Re-render imgA dormant, submit, then call hk_CreateImageView with
    * STORAGE_BIT -> immediately promoted to dev_st->dirty before return! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   VkImageViewUsageCreateInfo uav_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImageViewCreateInfo uav_vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &uav_usage,
      .image = imgA_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView uav_vh = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &uav_vi, NULL, &uav_vh) == VK_SUCCESS);
   assert(p_atomic_read(&imgA->g17p_storage_view_created) == 2);
   assert(p_atomic_read(&dev_st->stats.storage_views) == 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);
   assert(!((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->reset_only);

   /* Subsequent storage shader pops promoted imgA cleanly. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 5. Dormant UNDEFINED->GENERAL (no render) + late default VkImageView (no
    * VkImageViewUsageCreateInfo -> inherits image->vk.usage STORAGE_BIT) ->
    * promoted with reset_only == true AND mid-CB storage_view_gen promotion! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_C = make_img_barrier(
      imgC_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_C = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_C,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_C);
   assert(!hk_g17p_storage_cmd_has_pending_dirty(&cmd));

   VkImageViewCreateInfo def_vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = imgC_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView def_vh = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &def_vi, NULL, &def_vh) == VK_SUCCESS);
   assert(p_atomic_read(&imgC->g17p_storage_view_created) == 2);
   /* Mid-CB promotion sees storage_view_gen change and promotes reset_only! */
   assert(hk_g17p_storage_cmd_has_pending_dirty(&cmd));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)cmd.g17p_storage.dirty.data)
             ->reset_only);

   hk_DestroyImageView(device, uav_vh, NULL);
   hk_DestroyImageView(device, def_vh, NULL);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_DestroyImage(device, imgC_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

struct dekker_ctx {
   struct mock_device *m;
   struct hk_image *img;
   struct hk_queue *queue;
   struct hk_cmd_buffer *cmd;
   pthread_barrier_t start;
   pthread_barrier_t end;
   unsigned iters;
};

static void *
dekker_view_thread(void *arg)
{
   struct dekker_ctx *c = arg;
   for (unsigned i = 0; i < c->iters; ++i) {
      pthread_barrier_wait(&c->start);
      hk_g17p_storage_note_storage_view(c->m->dev, c->img);
      pthread_barrier_wait(&c->end);
   }
   return NULL;
}

static void
test_dekker_concurrent_submit_and_view_create(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9300000000);

   struct hk_queue q = {0};
   hk_g17p_storage_queue_init(m.dev, &q, false);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct dekker_ctx ctx = {
      .m = &m,
      .img = img,
      .queue = &q,
      .cmd = &cmd,
      .iters = 2000,
   };
   assert(pthread_barrier_init(&ctx.start, NULL, 2) == 0);
   assert(pthread_barrier_init(&ctx.end, NULL, 2) == 0);

   pthread_t tid;
   assert(pthread_create(&tid, NULL, dekker_view_thread, &ctx) == 0);

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < ctx.iters; ++i) {
      /* Reset image + dev_st + cmd to clean dormant state before racing. */
      simple_mtx_lock(&dev_st->lock);
      util_dynarray_clear(&dev_st->dirty);
      util_dynarray_clear(&dev_st->dormant);
      p_atomic_set(&dev_st->dirty_count, 0);
      p_atomic_set(&img->g17p_storage_dev_dirty, 0);
      __atomic_store_n(&img->g17p_storage_view_created, 0u, __ATOMIC_SEQ_CST);
      __atomic_store_n(&img->g17p_storage_ever_compressed, 0u, __ATOMIC_SEQ_CST);
      simple_mtx_unlock(&dev_st->lock);

      hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);
      assert(cmd.g17p_storage.dormant_dirty.size != 0);

      pthread_barrier_wait(&ctx.start);
      /* Thread A: submit dormant render while Thread B creates STORAGE view! */
      simple_mtx_lock(&dev_st->lock);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q, i + 1, NULL,
                                               &cmd.g17p_storage, &prep, NULL);
      simple_mtx_unlock(&dev_st->lock);
      pthread_barrier_wait(&ctx.end);

      /* Invariant: regardless of thread interleaving, img MUST be dirty! */
      assert(p_atomic_read(&img->g17p_storage_view_created) == 2);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(p_atomic_read(&img->g17p_storage_dev_dirty) == 1);
      assert(dev_st->dormant.size == 0);
   }

   assert(pthread_join(tid, NULL) == 0);
   pthread_barrier_destroy(&ctx.start);
   pthread_barrier_destroy(&ctx.end);

   hk_g17p_storage_queue_finish(m.dev, &q);
   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_adaptive_uav_hot_demotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   assert(dev_st->demote_threshold == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE, img_alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *img_alias = hk_image_from_handle(img_alias_h);
   img->planes[0].addr = UINT64_C(0x9400000000);
   img_alias->planes[0].addr = UINT64_C(0x9410000000);

   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView view_h = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
   struct hk_image_view *view = hk_image_view_from_handle(view_h);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1st decompress: count=1 < threshold=2 -> NOT demoted yet. */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 0);
   assert(!hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

   /* 2nd decompress: count=2 >= threshold=2 -> DEMOTED! */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 2);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(p_atomic_read(&dev_st->stats.demoted) == 1);
   assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

   /* Uncompressed EOT PBE packs cleanly with compressed=false, accel=0! */
   struct hk_native_pbe_descriptor uncomp_eot;
   assert(hk_image_view_pack_uncompressed_eot_pbe(m.dev, view, 0, false,
                                                  &uncomp_eot));
   struct agx_pbe_agx3_2d_fields pbe_fields;
   assert(agx_pbe_agx3_2d_unpack(9, uncomp_eot.opaque, sizeof(uncomp_eot.opaque),
                                 &pbe_fields));
   assert(!pbe_fields.compressed);
   assert(pbe_fields.acceleration_buffer == 0);

   /* Demoted non-aliased image: UNDEFINED->COLOR_ATTACHMENT emits 0 resets,
    * COLOR_ATTACHMENT->GENERAL emits 0 decompresses! */
   bool acq = false;
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_uav = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);

   /* Demoted image with VA alias overlap: UNDEFINED still emits BAR_RESET
    * to guard against compressed metadata from overlapping alias, and overlap
    * permanently pin-demotes both images! */
   struct hk_device_memory mem_shared = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img_alias, 0, 4096);
   assert(p_atomic_read(&img->g17p_storage_has_va_alias) == 1);
   assert(p_atomic_read(&img_alias->g17p_storage_demote_pinned) == 1);
   assert(p_atomic_read(&img_alias->g17p_storage_demoted) == 1);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);

   /* Threshold == 0 disables demotion completely on a fresh image. */
   VkImage img_nodemote_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_nodemote_h) == VK_SUCCESS);
   struct hk_image *img_nodemote = hk_image_from_handle(img_nodemote_h);
   dev_st->demote_threshold = 0;
   hk_g17p_storage_note_storage_view(m.dev, img_nodemote);
   for (unsigned k = 0; k < 5; ++k)
      hk_g17p_storage_note_decompress(m.dev, img_nodemote, 0, 1, 0, 1);
   assert(p_atomic_read(&img_nodemote->g17p_storage_demoted) == 0);
   hk_DestroyImage(device, img_nodemote_h, NULL);

   hk_g17p_storage_dev_forget_memory(m.dev, &mem_shared);
   hk_DestroyImageView(device, view_h, NULL);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, img_alias_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_buf_alias_flush_and_single_queue_signal_fast_path(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_device_memory mem_tex = {0};
   struct hk_device_memory mem_buf = {0};
   p_atomic_set(&mem_buf.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_tex_h = VK_NULL_HANDLE, img_buf_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_tex_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_buf_h) == VK_SUCCESS);
   struct hk_image *img_tex = hk_image_from_handle(img_tex_h);
   struct hk_image *img_buf = hk_image_from_handle(img_buf_h);
   img_tex->planes[0].addr = UINT64_C(0x9500000000);
   img_tex->planes[0].mem = &mem_tex;
   img_buf->planes[0].addr = UINT64_C(0x9510000000);
   img_buf->planes[0].mem = &mem_buf;
   hk_g17p_storage_note_storage_view(m.dev, img_tex);
   hk_g17p_storage_note_storage_view(m.dev, img_buf);

   /* 1. AS write, XFB write, XFB counter write all flush buf-alias. */
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);

   const VkAccessFlags2 r1_bits[] = {
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(r1_bits); ++i) {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = r1_bits[i],
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep));
   }

   /* 2. Single-queue timeline signal fast path + selective buffer-alias drain. */
   struct hk_queue q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);

   /* Single-queue submit on q1: renders img_tex and signals a non-external
    * timeline semaphore -> created_queue_count==1 -> ZERO trailing drain! */
   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   const struct vk_sync_type mock_external_type = {0};
   struct vk_sync internal_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync unrelated_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync internal_bin = {
      .type = &mock_syncobj_type,
      .flags = 0,
   };
   struct vk_sync shareable_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE,
   };
   struct vk_sync shared_bin = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_SHARED,
   };
   struct vk_sync non_syncobj = {
      .type = &mock_external_type,
      .flags = 0,
   };
   struct vk_sync_signal sig_tl = {
      .sync = &internal_tl,
      .signal_value = 7,
   };
   {
      struct vk_sync_signal s_bin = { .sync = &internal_bin };
      struct vk_sync_signal s_shareable = { .sync = &shareable_tl, .signal_value = 1 };
      struct vk_sync_signal s_shared = { .sync = &shared_bin };
      struct vk_sync_signal s_non = { .sync = &non_syncobj };
      struct vk_queue_submit q_tl = { .signal_count = 1, .signals = &sig_tl };
      struct vk_queue_submit q_bin = { .signal_count = 1, .signals = &s_bin };
      struct vk_queue_submit q_shareable = { .signal_count = 1, .signals = &s_shareable };
      struct vk_queue_submit q_shared = { .signal_count = 1, .signals = &s_shared };
      struct vk_queue_submit q_non = { .signal_count = 1, .signals = &s_non };
      assert(!hk_g17p_storage_submit_has_external_signal(&q_tl));
      assert(!hk_g17p_storage_submit_has_external_signal(&q_bin));
      assert(hk_g17p_storage_submit_has_external_signal(&q_shareable));
      assert(hk_g17p_storage_submit_has_external_signal(&q_shared));
      assert(hk_g17p_storage_submit_has_external_signal(&q_non));
   }
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_tex, 0, 1, 0, 1);
   struct vk_command_buffer *cbs[1] = { &cmd.vk };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig_tl,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   assert(eff == &sub1);
   assert(!sctx.active);
   assert(sctx.stamp_submit_id != 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&dev_st->stats.submit_prepends) == 0);
   /* Retire q1 at timeline 10 (GPU not yet signalled: signalled_value == 5). */
   p_atomic_set(&q1.drm.signalled_value, 5);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 10);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)
             ->producer_point == 10);

   /* buf_alias_only drain pops ONLY img_buf, leaving img_tex dirty. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 99, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);
   hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q1, true, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_buf);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&img_tex->g17p_storage_dev_dirty) == 1);
   util_dynarray_clear(&prep);

   /* 3. Queue 1 -> Queue 2 handoff soundness:
    * Create q2 -> created_queue_count becomes 2 immediately.
    * img_tex is dirty on q1 at producer_point=10 (signalled=5, still in-flight),
    * and q1 recorded internal_tl@7 at queue_point=10.
    * - Unsynchronized q2 (no waits) MUST NOT pop img_tex.
    * - q2 waiting on an UNRELATED semaphore MUST NOT pop img_tex.
    * - q2 waiting on internal_tl@6 (< 7) MUST NOT pop img_tex.
    * - q2 waiting on internal_tl@7 (>= 7) provably covers q1@10 -> DOES pop!
    * - Retired q1 (signalled >= 10) lets host-synced q2 (no waits) pop! */
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 100, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_unrelated = {
      .sync = &unrelated_tl,
      .wait_value = 99,
   };
   struct vk_queue_submit sub_unrelated = {
      .wait_count = 1,
      .waits = &w_unrelated,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 101,
                                            &sub_unrelated, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_too_low = {
      .sync = &internal_tl,
      .wait_value = 6,
   };
   struct vk_queue_submit sub_too_low = {
      .wait_count = 1,
      .waits = &w_too_low,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 102,
                                            &sub_too_low, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_matching = {
      .sync = &internal_tl,
      .wait_value = 7,
   };
   struct vk_queue_submit sub_matching = {
      .wait_count = 1,
      .waits = &w_matching,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 103,
                                            &sub_matching, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_tex);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Restore img_tex on q1 at point 10, then retire q1 (signalled=10) ->
    * host-synced q2 (no waits) safely head-preps img_tex! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_tex, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 104, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   ((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->producer_point =
      10;
   p_atomic_set(&q1.drm.signalled_value, 10);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 105, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_tex);
   util_dynarray_clear(&prep);

   /* 4. Multi-queue dormant render + late STORAGE view + matching wait:
    * With created_queue_count==2, dormant render on q1 with signal_count==1
    * incurs ZERO trailing drain, records the signal, and after late
    * STORAGE_BIT view promotion only a matching wait (not unrelated wait) on q2
    * preps it! */
   VkImage img_dorm_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   img_dorm->planes[0].addr = UINT64_C(0x9520000000);
   img_dorm->planes[0].mem = &mem_tex;

   struct vk_sync_signal sig_dorm = {
      .sync = &internal_tl,
      .signal_value = 20,
   };
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_dorm, 0, 1, 0, 1);
   struct vk_queue_submit sub_dorm = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig_dorm,
   };
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_dorm, &sctx, &eff) ==
          VK_SUCCESS);
   assert(eff == &sub_dorm);
   assert(!sctx.active);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);
   assert(p_atomic_read(&dev_st->stats.submit_prepends) == 0);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);
   p_atomic_set(&q1.drm.signalled_value, 15); /* still in-flight */

   hk_g17p_storage_note_storage_view(m.dev, img_dorm);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 106,
                                            &sub_unrelated, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_dorm = {
      .sync = &internal_tl,
      .wait_value = 20,
   };
   struct vk_queue_submit sub_wait_dorm = {
      .wait_count = 1,
      .waits = &w_dorm,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 107,
                                            &sub_wait_dorm, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_dorm);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_DestroyImage(device, img_tex_h, NULL);
   hk_DestroyImage(device, img_buf_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_intra_cb_dormant_uab_promotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgX_h = VK_NULL_HANDLE, imgY_h = VK_NULL_HANDLE,
           imgZ_h = VK_NULL_HANDLE, imgW_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgX_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgY_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgZ_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgW_h) == VK_SUCCESS);
   struct hk_image *imgX = hk_image_from_handle(imgX_h);
   struct hk_image *imgY = hk_image_from_handle(imgY_h);
   struct hk_image *imgZ = hk_image_from_handle(imgZ_h);
   struct hk_image *imgW = hk_image_from_handle(imgW_h);
   imgX->planes[0].addr = UINT64_C(0x9600000000);
   imgY->planes[0].addr = UINT64_C(0x9610000000);
   imgZ->planes[0].addr = UINT64_C(0x9620000000);
   imgW->planes[0].addr = UINT64_C(0x9630000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_cs cs_render = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_storage = { .type = HK_CS_CDM, .cmd = &cmd };
   list_addtail(&cs_render.node, &cmd.control_streams);

   /* 1. Record dormant render to imgX in cs_render, then storage compute
    * shader before cs_storage while imgX has NO STORAGE_BIT view yet. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgX, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dormant_untracked);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.g17p_storage.dormant_untracked);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_intra_cb,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic =
         cmd.g17p_storage.dormant_intra_cb.data;
      assert(ic->entry.image == imgX);
      assert(ic->after_cs == &cs_render);
      assert(!ic->entry.reset_only);
   }
   list_addtail(&cs_storage.node, &cmd.control_streams);

   /* While still dormant at submit: ZERO pre-CB prep, ZERO intra-CB splice! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(intra.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   /* Clear device state, create STORAGE_BIT view on imgX AFTER recording and
    * BEFORE submitting the exact same CB (update-after-bind / descriptor
    * buffer pattern). */
   util_dynarray_clear(&dev_st->dormant);
   p_atomic_set(&dev_st->dormant_count, 0);
   __atomic_store_n(&imgX->g17p_storage_ever_compressed, 0u, __ATOMIC_SEQ_CST);
   hk_g17p_storage_note_storage_view(m.dev, imgX);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 2, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic = intra.data;
      assert(ic->entry.image == imgX);
      assert(ic->after_cs == &cs_render);
   }
   /* imgX was decompressed intra-CB and not re-dirtied after cs_storage. */
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&intra);

   /* 2. Dormant render -> storage shader -> SECOND dormant render in same CB:
    * late STORAGE view must emit BOTH the intra-CB splice after cs_render AND
    * leave imgY dirty at end-of-CB for subsequent CBs! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   struct hk_cs cs_r1 = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_s1 = { .type = HK_CS_CDM, .cmd = &cmd };
   struct hk_cs cs_r2 = { .type = HK_CS_VDM, .cmd = &cmd };
   list_addtail(&cs_r1.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgY, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   list_addtail(&cs_s1.node, &cmd.control_streams);
   list_addtail(&cs_r2.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgY, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dormant_untracked);

   hk_g17p_storage_note_storage_view(m.dev, imgY);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 3, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &cs_r1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->image ==
          imgY);
   util_dynarray_clear(&intra);
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);

   /* 3. Dormant UNDEFINED barrier before any stream (after_cs == NULL) +
    * storage shader -> late STORAGE view emits pre-CB reset_only in prep! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   VkImageMemoryBarrier2 b_undef_Z = make_img_barrier(
      imgZ_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_Z = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_Z,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_Z);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   hk_g17p_storage_note_storage_view(m.dev, imgZ);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 4, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(intra.size == 0);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgZ);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->reset_only);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 4. Graphics storage shader in a subsequent render pass records after_cs
    * pointing strictly before the storage-using render pass VDM stream. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   struct hk_cs cs_w0 = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_w1 = { .type = HK_CS_VDM, .cmd = &cmd };
   list_addtail(&cs_w0.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgW, 0, 1, 0, 1);
   list_addtail(&cs_w1.node, &cmd.control_streams);
   cmd.current_cs.gfx = &cs_w1;
   hk_g17p_storage_flush_dirty_gfx(&cmd);
   cmd.current_cs.gfx = NULL;
   hk_g17p_storage_note_storage_view(m.dev, imgW);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 5, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &cs_w0);
   util_dynarray_clear(&intra);

   hk_DestroyImage(device, imgX_h, NULL);
   hk_DestroyImage(device, imgY_h, NULL);
   hk_DestroyImage(device, imgZ_h, NULL);
   hk_DestroyImage(device, imgW_h, NULL);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_demoted_uncomp_write_vs_stale_compressed_cb(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9700000000);
   hk_g17p_storage_note_storage_view(m.dev, img);

   struct hk_cmd_buffer cbA = {0}, cbB = {0}, cbC = {0}, cbD = {0};
   cbA.vk.base.device = &m.dev->vk;
   cbB.vk.base.device = &m.dev->vk;
   cbC.vk.base.device = &m.dev->vk;
   cbD.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cbA.g17p_storage);
   hk_g17p_storage_cmd_init(&cbB.g17p_storage);
   hk_g17p_storage_cmd_init(&cbC.g17p_storage);
   hk_g17p_storage_cmd_init(&cbD.g17p_storage);

   /* CB A recorded BEFORE demotion: writes compressed and leaves img dirty. */
   assert(!hk_g17p_storage_should_write_uncompressed(&cbA, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_mark_dirty(&cbA, img, 0, 1, 0, 1);

   /* Demote img via 2 real decompresses. */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);

   /* CB B recorded AFTER demotion: chooses uncompressed EOT and records an
    * uncomp_writes guard (no storage shader in CB B). */
   assert(hk_g17p_storage_should_write_uncompressed(&cbB, img, 0, 1, 0, 1));
   assert(!cbB.g17p_storage.uses_storage_shader);
   assert(util_dynarray_num_elements(&cbB.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   /* 1. Submit pre-demotion CB A, then demoted CB B -> prep MUST decompress
    * img before CB B runs so uncompressed tiles never overwrite compressed
    * metadata, and dev_st->dirty is cleared! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&img->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   /* 2. Steady-state re-submit of CB B -> ZERO prep! */
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   /* 3. SIMULTANEOUS_USE re-submit of CB A -> CB B -> prep decompresses again! */
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 4. Intra-CB safety: if CB C already wrote compressed to img, switching to
    * uncompressed mid-CB MUST be refused even if uncomp_mips was concurrently
    * set on another thread. */
   hk_g17p_storage_cmd_mark_dirty(&cbC, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(!hk_g17p_storage_should_write_uncompressed(&cbC, img, 0, 1, 0, 1));

   /* 5. A barrier cleaning img AFTER an uncompressed write in CB D must NOT go
    * into clean_before_storage and suppress CB D's pre-CB flush of CB A. */
   assert(hk_g17p_storage_should_write_uncompressed(&cbD, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_mark_clean(&cbD, img, 0, 1, 0, 1);
   assert(cbD.g17p_storage.clean_before_storage.size == 0);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbD.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cbA.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbC.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbD.g17p_storage);
   mock_device_finish(&m);
}

static void
test_intra_cb_dormant_cdm_no_merge_and_forget_cs(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9700000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Dormant clear on CDM S1 -> storage dispatch on CDM S2 ->
    * hk_cmd_buffer_merge_control_streams() -> vkCreateImageView(STORAGE_BIT) ->
    * submit -> S1 and S2 MUST NOT merge and decompress runs strictly between
    * S1 and S2! */
   struct hk_cs s1 = { .type = HK_CS_CDM, .cmd = &cmd };
   struct hk_cs s2 = { .type = HK_CS_CDM, .cmd = &cmd };
   list_addtail(&s1.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   list_addtail(&s2.node, &cmd.control_streams);

   assert(s1.g17p_storage_no_merge);
   hk_cmd_buffer_merge_control_streams(&cmd);

   /* Verify S1 and S2 were NOT merged. */
   unsigned cs_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd.control_streams, node)
      ++cs_count;
   assert(cs_count == 2);
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == &s1);
   assert(list_last_entry(&cmd.control_streams, struct hk_cs, node) == &s2);

   hk_g17p_storage_note_storage_view(m.dev, img);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &s1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&intra);

   /* Forgetting S1 drops the dormant_intra_cb checkpoint so Step 6 cleanly
    * promotes the entry to dev_st->dirty instead of dangling or pre-CB prep. */
   hk_g17p_storage_cmd_forget_cs(&cmd.g17p_storage, &s1);
   assert(cmd.g17p_storage.dormant_intra_cb.size == 0);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 2, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(intra.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);

   /* Internal host-AS queue excluded from created_queue_count. */
   struct hk_queue q_app = {0}, q_host_as = {0};
   hk_g17p_storage_queue_init(m.dev, &q_app, false);
   hk_g17p_storage_queue_init(m.dev, &q_host_as, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);
   hk_g17p_storage_queue_mark_internal(m.dev, &q_host_as);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_finish(m.dev, &q_host_as);
   hk_g17p_storage_queue_finish(m.dev, &q_app);
   assert(p_atomic_read(&dev_st->created_queue_count) == 0);

   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_disjoint_multiplanar_mem_binds_refcount(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* Create a 2-plane DISJOINT image Y (not admitted to g17p_storage_decomp). */
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_DISJOINT_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .extent = { 256, 256, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage imgY_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgY_h) == VK_SUCCESS);
   struct hk_image *imgY = hk_image_from_handle(imgY_h);
   assert(!imgY->g17p_storage_decomp);
   assert(imgY->plane_count == 2);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 0);

   struct hk_device_memory mem0 = {0}, mem1 = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem0, imgY, 0, 4096);
   /* Repeating an identical bind must not consume another inline slot. */
   hk_g17p_storage_note_image_bind(m.dev, &mem0, imgY, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem1, imgY, 0, 4096);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 2);
   assert(p_atomic_read(&mem0.g17p_storage_mem_bind_count) == 1);
   assert(p_atomic_read(&mem1.g17p_storage_mem_bind_count) == 1);
   assert(!rb_tree_is_empty(&mem0.g17p_storage_mem_binds));
   assert(!rb_tree_is_empty(&mem1.g17p_storage_mem_binds));

   /* Free mem0 before destroying Y: count decrements to 1 (NOT 0), and
    * {mem1, Y} stays tracked so hk_DestroyImage(Y) still calls forget_image! */
   hk_g17p_storage_dev_forget_memory(m.dev, &mem0);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 1);
   assert(p_atomic_read(&mem0.g17p_storage_mem_bind_count) == 0);
   assert(rb_tree_is_empty(&mem0.g17p_storage_mem_binds));
   assert(!rb_tree_is_empty(&mem1.g17p_storage_mem_binds));

   /* Destroy Y: must unlink {mem1, Y} leaving zero dangling pointers. */
   hk_DestroyImage(device, imgY_h, NULL);
   assert(p_atomic_read(&mem1.g17p_storage_mem_bind_count) == 0);
   assert(rb_tree_is_empty(&mem1.g17p_storage_mem_binds));

   /* Freeing mem1 afterwards must not touch freed Y. */
   hk_g17p_storage_dev_forget_memory(m.dev, &mem1);
   assert(rb_tree_is_empty(&mem1.g17p_storage_mem_binds));

   /* Verify exact interval-tree overlap detection on a dense slab: adjacent
    * sub-256B ranges in the same unit bucket must not falsely alias, while a
    * true byte overlap marks both images aliased. */
   struct hk_device_memory slab = {0};
   struct hk_image imgs[128];
   memset(imgs, 0, sizeof(imgs));
   for (unsigned i = 0; i < ARRAY_SIZE(imgs); ++i) {
      hk_g17p_storage_note_image_bind(m.dev, &slab, &imgs[i],
                                      (uint64_t)i * 128u,
                                      (uint64_t)(i + 1u) * 128u);
      assert(!__atomic_load_n(&imgs[i].g17p_storage_has_va_alias,
                              __ATOMIC_ACQUIRE));
   }
   assert(p_atomic_read(&slab.g17p_storage_mem_bind_count) == ARRAY_SIZE(imgs));

   struct hk_image alias_img = {0};
   hk_g17p_storage_note_image_bind(m.dev, &slab, &alias_img, 64u * 128u + 64u,
                                   65u * 128u + 64u);
   assert(__atomic_load_n(&alias_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(__atomic_load_n(&imgs[64].g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(__atomic_load_n(&imgs[65].g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(!__atomic_load_n(&imgs[63].g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(!__atomic_load_n(&imgs[66].g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   hk_g17p_storage_dev_forget_memory(m.dev, &slab);
   assert(rb_tree_is_empty(&slab.g17p_storage_mem_binds));
   assert(p_atomic_read(&slab.g17p_storage_mem_bind_count) == 0);
   assert(p_atomic_read(&alias_img.g17p_storage_mem_bind_count) == 0);

   /* Verify > 512 GiB separation up to 1 TiB does not wrap uinterval_node_cmp(),
    * and > 1 TiB triggers the fail-closed all-aliased fallback cleanly. */
   struct hk_device_memory wide_mem = {0};
   struct hk_image low_img = {0}, high_img = {0}, high_alias = {0},
      over_1t_img = {0};
   const uint64_t high_off = UINT64_C(700) << 30;
   hk_g17p_storage_note_image_bind(m.dev, &wide_mem, &low_img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &wide_mem, &high_img, high_off,
                                   high_off + 4096);
   assert(!__atomic_load_n(&low_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(
      !__atomic_load_n(&high_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   hk_g17p_storage_note_image_bind(m.dev, &wide_mem, &high_alias,
                                   high_off + 2048, high_off + 6144);
   assert(
      __atomic_load_n(&high_alias.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(
      __atomic_load_n(&high_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(!__atomic_load_n(&low_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   /* Above 1 TiB: fail-closed marks existing and new binds aliased. */
   const uint64_t over_1t = (UINT64_C(1) << 40) + 4096;
   hk_g17p_storage_note_image_bind(m.dev, &wide_mem, &over_1t_img, over_1t,
                                   over_1t + 4096);
   assert(wide_mem.g17p_storage_mem_binds_all_aliased);
   assert(
      __atomic_load_n(&over_1t_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   assert(__atomic_load_n(&low_img.g17p_storage_has_va_alias, __ATOMIC_ACQUIRE));
   hk_g17p_storage_dev_forget_memory(m.dev, &wide_mem);
   assert(rb_tree_is_empty(&wide_mem.g17p_storage_mem_binds));
   assert(!wide_mem.g17p_storage_mem_binds_all_aliased);

   (void)dev_st;

   mock_device_finish(&m);
}

struct concurrent_forget_mem_args {
   struct hk_device *dev;
   struct hk_device_memory *mem;
   uint32_t *ready;
};

static void *
concurrent_forget_mem_thread(void *arg)
{
   struct concurrent_forget_mem_args *a = arg;
   while (!__atomic_load_n(a->ready, __ATOMIC_ACQUIRE))
      ;
   hk_g17p_storage_dev_forget_memory(a->dev, a->mem);
   return NULL;
}

static void
test_concurrent_forget_memory_and_destroy_image(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G16S);

   /* Regression test for concurrent vkFreeMemory() + vkDestroyImage() on
    * ordinary sampled images (g17p_storage_decomp == NULL): once
    * hk_g17p_storage_dev_forget_memory() drops g17p_storage_mem_bind_count to
    * 0, hk_image_finish() skips forget_image() and frees the hk_image without
    * taking st->lock, so forget_memory() must clear inline bind slots BEFORE
    * decrementing g17p_storage_mem_bind_count. */
   for (unsigned round = 0; round < 32; ++round) {
      struct hk_device_memory mem = {0};
      const unsigned n = 256;
      struct hk_image **imgs = calloc(n, sizeof(*imgs));
      assert(imgs != NULL);
      for (unsigned i = 0; i < n; ++i) {
         imgs[i] = calloc(1, sizeof(*imgs[i]));
         assert(imgs[i] != NULL);
         hk_g17p_storage_note_image_bind(m.dev, &mem, imgs[i],
                                         (uint64_t)i * 4096u,
                                         (uint64_t)(i + 1u) * 4096u);
      }

      uint32_t ready = 0;
      struct concurrent_forget_mem_args args = {
         .dev = m.dev,
         .mem = &mem,
         .ready = &ready,
      };
      pthread_t thr;
      assert(pthread_create(&thr, NULL, concurrent_forget_mem_thread, &args) ==
             0);
      __atomic_store_n(&ready, 1u, __ATOMIC_RELEASE);

      for (unsigned i = 0; i < n; ++i) {
         /* Mirror hk_image_finish() lock-free fast path + immediate free. */
         if (p_atomic_read(&imgs[i]->g17p_storage_mem_bind_count) != 0) {
            hk_g17p_storage_dev_forget_image(m.dev, imgs[i]);
         } else {
            assert(imgs[i]->g17p_storage_mem_binds[0].mem == NULL);
            assert(imgs[i]->g17p_storage_mem_binds[0].image == NULL);
         }
         memset(imgs[i], 0xdd, sizeof(*imgs[i]));
         free(imgs[i]);
      }

      assert(pthread_join(thr, NULL) == 0);
      assert(rb_tree_is_empty(&mem.g17p_storage_mem_binds));
      assert(p_atomic_read(&mem.g17p_storage_mem_bind_count) == 0);
      free(imgs);
   }

   mock_device_finish(&m);
}

static void
test_deferred_clear_dormant_and_demoted_unclean(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_dorm_h = VK_NULL_HANDLE, img_dem_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_dem_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   struct hk_image *img_dem = hk_image_from_handle(img_dem_h);
   img_dorm->planes[0].addr = UINT64_C(0x9800000000);
   img_dem->planes[0].addr = UINT64_C(0x9810000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1. Dormant image (view_created == 0) with pending deferred clear:
    * hk_g17p_storage_flush_dirty_compute() MUST invoke hk_flush_deferred_clears
    * (observable via deferred_clear_hold being cleared on entry even when
    * deferred_clear_flushing short-circuits GPU emission in this mock). */
   cmd.state.deferred_clear[0].image = img_dorm;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   /* 2. Demoted image with uncomp_mips == 0 (unclean metadata):
    * hk_g17p_storage_flush_dirty_compute() MUST also flush deferred clears! */
   hk_g17p_storage_note_storage_view(m.dev, img_dem);
   hk_g17p_storage_note_decompress(m.dev, img_dem, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img_dem, 0, 1, 0, 1);
   assert(p_atomic_read(&img_dem->g17p_storage_demoted) == 1);
   __atomic_store_n(&img_dem->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = img_dem;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   /* 3. Demoted image with uncomp_mips != 0 still flushes deferred clears
    * unconditionally to close any concurrent uncomp_mips clear TOCTOU, while
    * a non-g17p_storage_decomp image still skips the early flush. */
   __atomic_store_n(&img_dem->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = img_dem;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   struct hk_image img_plain = {0};
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = &img_plain;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_count = 0;
   cmd.state.deferred_clear_flushing = false;
   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_DestroyImage(device, img_dem_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_aborted_cb_no_record_time_mutation_and_submit_uncomp_verify(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE, img_alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *img_alias = hk_image_from_handle(img_alias_h);
   img->planes[0].addr = UINT64_C(0x9900000000);
   img_alias->planes[0].addr = UINT64_C(0x9910000000);
   hk_g17p_storage_note_storage_view(m.dev, img);

   /* 1. Record CB_abort with UNDEFINED clean + 2 recorded decompresses, then
    * reset/destroy it WITHOUT submitting. Neither uncomp_mips nor
    * decompress_count/demoted may be mutated at record time! */
   struct hk_cmd_buffer cb_abort = {0}, cb_real = {0};
   cb_abort.vk.base.device = &m.dev->vk;
   cb_real.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_abort.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_real.g17p_storage);

   hk_g17p_storage_cmd_mark_clean(&cb_abort, img, 0, 1, 0, 1);
   struct hk_g17p_storage_dirty_entry dec_rec = {
      .image = img,
      .base_mip = 0,
      .mip_count = 1,
      .base_layer = 0,
      .layer_count = 1,
   };
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);

   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 0);

   /* Abort CB_abort without submitting. */
   hk_g17p_storage_cmd_reset(&cb_abort.g17p_storage);

   /* CB_real's UNDEFINED -> GENERAL MUST still require BAR_RESET (aborted CB
    * did not mutate uncomp_mips), while UNDEFINED -> COLOR_ATTACHMENT defers
    * lazily without setting skipped_guard! */
   bool acq = false, guard = false, reset_only = false;
   VkImageMemoryBarrier2 b_undef_gen = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cb_real.g17p_storage, img,
                                           &b_undef_gen, 0, &acq) ==
          HK_G17P_STORAGE_BAR_RESET);
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier_ex(
             &cb_real.g17p_storage, img, &b_undef, 0, false, &acq, &guard,
             &reset_only) == HK_G17P_STORAGE_BAR_NONE);
   assert(!guard);

   /* 2. Now actually SUBMIT a CB with 2 recorded decompresses: submit-time
    * updates uncomp_mips AND latches demoted == 1! */
   hk_g17p_storage_cmd_mark_clean(&cb_abort, img, 0, 1, 0, 1);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_abort.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 2);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);

   /* 3. Record CB_real while demoted & uncomp_mips == 1 (uncompressed write),
    * then invalidate uncomp_mips before submit via an overlapping alias bind
    * while dev_st->dirty and dev_st->dormant are empty. Submit-time MUST emit
    * reset_only prep before CB_real executes! */
   assert(hk_g17p_storage_should_write_uncompressed(&cb_real, img, 0, 1, 0, 1));
   assert(util_dynarray_num_elements(&cb_real.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   struct hk_device_memory mem_shared = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img_alias, 0, 4096);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   /* Because cb_real recorded an uncompressed render pass (from_undef=false,
    * potentially LOAD_OP_LOAD) and a VA alias bound before submit, submit-time
    * conservatively emits a full decompress (!reset_only) rather than a
    * metadata-only reset so valid compressed tiles written by an alias are
    * preserved rather than corrupted. */
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_real.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == img);
      assert(!pe->reset_only);
   }
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   util_dynarray_clear(&prep);

   hk_g17p_storage_dev_forget_memory(m.dev, &mem_shared);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, img_alias_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cb_abort.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_real.g17p_storage);
   mock_device_finish(&m);
}

static void
test_multiqueue_earlier_wait_transitive_and_many_signals(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0}, q1 = {0}, q2 = {0}, q_unsync = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   hk_g17p_storage_queue_init(m.dev, &q_unsync, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 4);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync s1 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s2 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s_tl = { .type = &mock_syncobj_type,
                           .flags = VK_SYNC_IS_TIMELINE };
   struct vk_sync s_extra[24];
   for (unsigned i = 0; i < ARRAY_SIZE(s_extra); ++i)
      s_extra[i] = (struct vk_sync){ .type = &mock_syncobj_type, .flags = 0 };

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct hk_cmd_buffer cb_render = {0}, cb_noop = {0}, cb_storage = {0};
   cb_render.vk.base.device = &m.dev->vk;
   cb_noop.vk.base.device = &m.dev->vk;
   cb_storage.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_render.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_noop.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_storage.g17p_storage);
   cb_storage.g17p_storage.uses_storage_shader = true;

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Case A: Earlier wait on same queue (Q0:CB1(S1) -> view -> Q1:CB2(wait S1,
    * non-storage) -> Q1:CB3(no waits, storage)). */
   {
      VkImage imgA_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
      struct hk_image *imgA = hk_image_from_handle(imgA_h);
      imgA->planes[0].addr = UINT64_C(0x9a00000000);

      hk_g17p_storage_cmd_reset(&cb_render.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb_render, imgA, 0, 1, 0, 1);
      struct vk_command_buffer *cbs_r[1] = { &cb_render.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_r,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      assert(eff == &sub1);
      p_atomic_set(&q0.drm.signalled_value, 5);
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 10);

      /* Q1 submits non-storage CB2 waiting on S1 BEFORE storage view creation
       * (verifies submit_prepare fast-path still tracks waits on dormant!). */
      struct vk_command_buffer *cbs_n[1] = { &cb_noop.vk };
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_queue_submit sub2 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_n,
         .wait_count = 1,
         .waits = &wait1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub2, &sctx, &eff) ==
             VK_SUCCESS);
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 1);

      /* Promote imgA to dev_st->dirty (Q0 still in-flight at 5 < 10). */
      hk_g17p_storage_note_storage_view(m.dev, imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Unsynchronized q_unsync MUST NOT pop imgA. */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q_unsync, 500, NULL, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Q1 submits CB3 with wait_count == 0 and storage shader: MUST pop imgA
       * because Q1 already observed Q0 >= 10 in CB2! */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q1, 501, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgA_h, NULL);
   }

   /* Case B: Transitive 3-queue chain (Q0:CB1(S1) -> Q1:CB2(wait S1, sig S2)
    * -> Q2:CB3(wait S2, storage)) AND >16 intervening signals on Q0! */
   {
      VkImage imgB_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
      struct hk_image *imgB = hk_image_from_handle(imgB_h);
      imgB->planes[0].addr = UINT64_C(0x9a10000000);

      hk_g17p_storage_cmd_reset(&cb_render.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb_render, imgB, 0, 1, 0, 1);
      struct vk_command_buffer *cbs_r[1] = { &cb_render.vk };
      struct vk_sync_signal sig_tl = { .sync = &s_tl, .signal_value = 30 };
      struct vk_queue_submit sub_q0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_r,
         .signal_count = 1,
         .signals = &sig_tl,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub_q0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 15); /* still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 30);

      /* 24 intervening signalling submits on Q0 (exceeds old 16-entry ring!). */
      for (unsigned k = 0; k < ARRAY_SIZE(s_extra); ++k) {
         struct vk_sync_signal se = { .sync = &s_extra[k] };
         struct vk_queue_submit sub_e = {
            .signal_count = 1,
            .signals = &se,
         };
         assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub_e, &sctx,
                                               &eff) == VK_SUCCESS);
         hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 31 + k);
      }

      /* Q1 relays s_tl@30 -> s2 with a 0-CB submit! */
      struct vk_sync_wait wait_tl = { .sync = &s_tl, .wait_value = 30 };
      struct vk_sync_signal sig2 = { .sync = &s2 };
      struct vk_queue_submit sub_q1 = {
         .wait_count = 1,
         .waits = &wait_tl,
         .signal_count = 1,
         .signals = &sig2,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_q1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 1); /* Q1 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);

      /* Promote imgB to dirty while Q0 and Q1 are both still in-flight. */
      hk_g17p_storage_note_storage_view(m.dev, imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Q2 waiting on S2 transitively observes Q0 >= 30 and MUST pop imgB! */
      struct vk_sync_wait wait2 = { .sync = &s2 };
      struct vk_queue_submit sub_q2 = {
         .wait_count = 1,
         .waits = &wait2,
      };
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q2, 600, &sub_q2, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgB_h, NULL);
   }

   hk_g17p_storage_queue_finish(m.dev, &q_unsync);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_g17p_storage_queue_finish(m.dev, &q0);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cb_render.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_noop.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_storage.g17p_storage);
   mock_device_finish(&m);
}

static void
test_dormant_reset_subset_split_and_buf_alias_eviction(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* 1. 2-mip dormant image: UNDEFINED on mips 0..1 + render mip 0 MUST split
    * reset_only to mip 1 only (zero overlap with mip 0 full decompress!). */
   VkImageCreateInfo ci2 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci2.mipLevels = 2;
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci2, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci2, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x9b00000000);
   imgB->planes[0].addr = UINT64_C(0x9b10000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   VkImageMemoryBarrier2 b_undef_A = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_A.subresourceRange.levelCount = 2;
   VkDependencyInfo dep_A = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_A,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_A);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);

   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_dirty,
                                     struct hk_g17p_storage_dirty_entry) == 2);
   bool saw_mip0_full = false, saw_mip1_reset = false;
   util_dynarray_foreach(&cmd.g17p_storage.dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->base_mip == 0 && e->mip_count == 1 && !e->reset_only)
         saw_mip0_full = true;
      if (e->base_mip == 1 && e->mip_count == 1 && e->reset_only)
         saw_mip1_reset = true;
   }
   assert(saw_mip0_full && saw_mip1_reset);

   /* 2. Companion bug: UNDEFINED on mips 0..1 while dormant, then mid-CB
    * STORAGE_BIT view creation, then render mip 0 MUST preserve mip 1's
    * reset_only instead of dropping the whole superset! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_B.subresourceRange.levelCount = 2;
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   hk_g17p_storage_note_storage_view(m.dev, imgB);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgB, 0, 1, 0, 1);

   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 2);
   saw_mip0_full = false;
   saw_mip1_reset = false;
   util_dynarray_foreach(&cmd.g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->base_mip == 0 && e->mip_count == 1 && !e->reset_only)
         saw_mip0_full = true;
      if (e->base_mip == 1 && e->mip_count == 1 && e->reset_only)
         saw_mip1_reset = true;
   }
   assert(saw_mip0_full && saw_mip1_reset);

   /* 3. Dormant buffer-aliased image: writes_buffer_mem CB flushes dormant
    * buffer-aliased image BEFORE buffer write so late STORAGE view + unrelated
    * storage shader never decompresses over live buffer data! */
   struct hk_device_memory mem_buf = {0};
   p_atomic_set(&mem_buf.has_buffer_binding, 1);
   VkImageCreateInfo ci1 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_buf_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci1, NULL, &img_buf_h) == VK_SUCCESS);
   struct hk_image *img_buf = hk_image_from_handle(img_buf_h);
   img_buf->planes[0].addr = UINT64_C(0x9b20000000);
   img_buf->planes[0].mem = &mem_buf;

   /* Intra-CB check: dep_needs_buf_alias_flush returns true even while dormant. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);
   {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      VkDependencyInfo dep_buf = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_buf));
   }

   /* Cross-CB check: CB1 renders dormant img_buf -> CB2 writes buffer memory ->
    * img_buf is flushed BEFORE CB2 and removed from dev_st->dormant. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_buf);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);
   assert(p_atomic_read(&img_buf->g17p_storage_ever_compressed) == 0);
   util_dynarray_clear(&prep);

   /* Late STORAGE_BIT view + unrelated storage shader: ZERO decompress over B! */
   hk_g17p_storage_note_storage_view(m.dev, img_buf);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);

   hk_DestroyImage(device, img_buf_h, NULL);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_barrier_classify_cache_prevents_toctou(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_dorm_h = VK_NULL_HANDLE, img_act_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_act_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   struct hk_image *img_act = hk_image_from_handle(img_act_h);
   img_dorm->planes[0].addr = UINT64_C(0x9c00000000);
   /* img_act addr left 0 so emit_image_range fails without touching GPU CS,
    * while img_dorm has non-zero addr. */
   hk_g17p_storage_note_storage_view(m.dev, img_act);

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_dorm, 0, 1, 0, 1);

   VkImageMemoryBarrier2 bars[2] = {
      make_img_barrier(img_dorm_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
      make_img_barrier(img_act_h, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = bars,
   };

   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep, 0, &dst_kinds));
   assert(cmd.g17p_storage.barrier_ops.size == 2);
   assert(((uint8_t *)cmd.g17p_storage.barrier_ops.data)[0] ==
          HK_G17P_STORAGE_BAR_NONE);
   assert(((uint8_t *)cmd.g17p_storage.barrier_ops.data)[1] ==
          HK_G17P_STORAGE_BAR_RESET);

   /* Concurrent STORAGE_BIT view creation between prepare() and record():
    * re-classifying now would return BAR_DECOMPRESS, but record() MUST use
    * the cached BAR_NONE for img_dorm so no unsynchronized decompress runs! */
   hk_g17p_storage_note_storage_view(m.dev, img_dorm);
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img_dorm,
                                           &bars[0], 0, &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   brl_discard_init_record(&cmd, &dep, dst_kinds);
   assert(cmd.g17p_storage.barrier_ops.size == 0);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img_dorm, 0, 1, 0, 1));
   assert(cmd.g17p_storage.decompresses.size == 0);
   /* img_dorm remains tracked and promotes cleanly on next storage-shader check. */
   assert(hk_g17p_storage_cmd_has_pending_dirty(&cmd));

   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_DestroyImage(device, img_act_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_cross_queue_stale_producer_supersede_and_live_foreign_guard(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0}, q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync s1 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s2 = { .type = &mock_syncobj_type, .flags = 0 };

   VkImageCreateInfo ci2 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci2.mipLevels = 2;

   struct hk_cmd_buffer cb0 = {0}, cb1 = {0}, cb_storage = {0};
   cb0.vk.base.device = &m.dev->vk;
   cb1.vk.base.device = &m.dev->vk;
   cb_storage.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb0.g17p_storage);
   hk_g17p_storage_cmd_init(&cb1.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_storage.g17p_storage);
   cb_storage.g17p_storage.uses_storage_shader = true;

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray post_prep = UTIL_DYNARRAY_INIT;

   /* Case A: Q0 submits E0 = {A, mips 0..1, reset_only=true, Q0, P0} (sig S1);
    * Q1 waits on S1 and submits compressed render E1 = {A, mip 0, Q1, P1}.
    * Step 6 MUST supersede mip 0 of E0 via 2D subtraction (keeping mip 1).
    * After STORAGE_BIT view promotion, Q0 running an unrelated storage shader
    * while Q1 is still executing E1 MUST only reset mip 1 and NEVER touch mip 0! */
   {
      VkImage imgA_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgA_h) == VK_SUCCESS);
      struct hk_image *imgA = hk_image_from_handle(imgA_h);
      imgA->planes[0].addr = UINT64_C(0x9d00000000);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      b_undef.subresourceRange.levelCount = 2;
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb0, &dep);

      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 5); /* Q0 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 10);

      hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb1, imgA, 0, 1, 0, 1);
      struct vk_command_buffer *cbs1[1] = { &cb1.vk };
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs1,
         .wait_count = 1,
         .waits = &wait1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 1); /* Q1 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);

      /* E0 must have been split to {mip 1, reset_only=true, Q0} alongside
       * E1 = {mip 0, reset_only=false, Q1}. */
      assert(p_atomic_read(&dev_st->dormant_count) == 2);
      bool saw_q0_mip1 = false, saw_q1_mip0 = false;
      util_dynarray_foreach(&dev_st->dormant,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->producer_queue == &q0 && e->base_mip == 1 &&
             e->mip_count == 1 && e->reset_only)
            saw_q0_mip1 = true;
         if (e->producer_queue == &q1 && e->base_mip == 0 &&
             e->mip_count == 1 && !e->reset_only)
            saw_q1_mip0 = true;
      }
      assert(saw_q0_mip1 && saw_q1_mip0);

      /* Promote both to dev_st->dirty, then run unrelated storage shader on Q0
       * while Q1 is still executing E1. */
      hk_g17p_storage_note_storage_view(m.dev, imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 700, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == imgA);
         assert(pe->base_mip == 1 && pe->mip_count == 1 && pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      util_dynarray_clear(&prep);

      /* Once Q1 retires, Q0 can flush E1 (mip 0 full decompress). */
      p_atomic_set(&q1.drm.signalled_value, 20);
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 701, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == imgA);
         assert(pe->base_mip == 0 && pe->mip_count == 1 && !pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgA_h, NULL);
   }

   /* Case B: Unsynchronized overlapping foreign live entry in dev_st->dirty:
    * Step 3 AND trailing drain on Q0 MUST NOT pop E0 while live foreign E1 on
    * Q1 overlaps E0. */
   {
      VkImage imgB_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgB_h) == VK_SUCCESS);
      struct hk_image *imgB = hk_image_from_handle(imgB_h);
      imgB->planes[0].addr = UINT64_C(0x9d10000000);

      /* Reset Q1 observed clock so Q1 does not observe Q0. */
      util_dynarray_clear(&q1.g17p_storage.observed);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      b_undef.subresourceRange.levelCount = 2;
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb0, &dep);

      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 10); /* in-flight < 15 */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 15);

      hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb1, imgB, 0, 1, 0, 1);
      struct vk_command_buffer *cbs1[1] = { &cb1.vk };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 20); /* in-flight < 30 */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 30);

      hk_g17p_storage_note_storage_view(m.dev, imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* Unrelated storage shader on Q0 MUST NOT flush E0 over live Q1! */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 710, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* Trailing drain on Q0 MUST ALSO refuse to flush E0 over live Q1! */
      hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q0, false, &post_prep);
      assert(post_prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* After Q1 retires, Q0 can safely flush both. */
      p_atomic_set(&q1.drm.signalled_value, 30);
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 711, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             2);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgB_h, NULL);
   }

   /* Case C: Failed submit with untouched=true drops failed sync_signals entry
    * (including copied transitive clocks) AND rolls back queue->observed! */
   {
      VkImage imgC_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgC_h) == VK_SUCCESS);
      struct hk_image *imgC = hk_image_from_handle(imgC_h);
      imgC->planes[0].addr = UINT64_C(0x9d20000000);

      util_dynarray_clear(&q1.g17p_storage.observed);
      util_dynarray_clear(&q2.g17p_storage.observed);

      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb0, imgC, 0, 1, 0, 1);
      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 15); /* in-flight < 25 */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 25);

      /* Q1 attempts relay wait(S1) -> signal(S2), then queue_submit FAILS! */
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_sync_signal sig2 = { .sync = &s2 };
      struct vk_queue_submit sub_fail = {
         .wait_count = 1,
         .waits = &wait1,
         .signal_count = 1,
         .signals = &sig2,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_fail, &sctx,
                                            &eff) == VK_SUCCESS);
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx,
                                    VK_ERROR_OUT_OF_HOST_MEMORY, 0);

      /* Q1's observed vector clock MUST be rolled back, and S2 MUST NOT exist
       * in sync_signals with Q0's copied transitive clock! */
      assert(q1.g17p_storage.observed.size == 0);
      bool found_s2 = false;
      util_dynarray_foreach(&dev_st->sync_signals,
                            struct hk_g17p_storage_sync_signal, sig) {
         if (sig->sync == &s2)
            found_s2 = true;
      }
      assert(!found_s2);

      /* Promote imgC: Q2 waiting on failed S2 MUST NOT falsely observe Q0! */
      hk_g17p_storage_note_storage_view(m.dev, imgC);
      struct vk_sync_wait wait2 = { .sync = &s2 };
      struct vk_queue_submit sub_q2 = {
         .wait_count = 1,
         .waits = &wait2,
      };
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q2, 720, &sub_q2, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      hk_DestroyImage(device, imgC_h, NULL);
   }

   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_g17p_storage_queue_finish(m.dev, &q0);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&post_prep);
   hk_g17p_storage_cmd_fini(&cb0.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_storage.g17p_storage);
   mock_device_finish(&m);
}

static void
test_buf_alias_deferred_clear_flushes_at_barrier(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   struct hk_device_memory mem_shared = {0};
   p_atomic_set(&mem_shared.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   /* No VK_IMAGE_CREATE_ALIAS_BIT: single-queue disjoint-lifetime buffer alias. */
   assert(!(ci.flags & VK_IMAGE_CREATE_ALIAS_BIT));
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9e00000000);
   img->planes[0].mem = &mem_shared;

   struct hk_buffer buf_alias = {0}, buf_disjoint = {0};
   vk_object_base_init(&m.dev->vk, &buf_alias.vk.base, VK_OBJECT_TYPE_BUFFER);
   vk_object_base_init(&m.dev->vk, &buf_disjoint.vk.base,
                       VK_OBJECT_TYPE_BUFFER);
   buf_alias.vk.device_address = UINT64_C(0x9e00000000);
   buf_alias.vk.size = 4096;
   buf_disjoint.vk.device_address = UINT64_C(0x9f00000000);
   buf_disjoint.vk.size = 4096;

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Pending deferred clear on buffer-aliased image A; dirty and dormant_dirty
    * are BOTH empty! */
   cmd.state.deferred_clear[0].image = img;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(cmd.g17p_storage.dormant_dirty.size == 0);

   VkBufferMemoryBarrier2 bb_alias = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .buffer = hk_buffer_to_handle(&buf_alias),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   VkDependencyInfo dep_buf = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb_alias,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_buf));

   VkBufferMemoryBarrier2 bb_disjoint = bb_alias;
   bb_disjoint.buffer = hk_buffer_to_handle(&buf_disjoint);
   VkDependencyInfo dep_disjoint = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb_disjoint,
   };
   assert(!hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_disjoint));

   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   VkDependencyInfo dep_mem = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_mem));

   /* brl_discard_init_prepare() MUST return true, set barrier_buf_alias_flush,
    * request HK_SYNC_ALL, and invoke hk_flush_deferred_clears() (clearing
    * deferred_clear_hold) BEFORE brl_discard_init_record() decompresses A! */
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep_buf, 0, &dst_kinds));
   assert(cmd.g17p_storage.barrier_buf_alias_flush);
   assert(dst_kinds == HK_SYNC_ALL);
   assert(!cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_count = 0;
   cmd.state.deferred_clear_flushing = false;
   vk_object_base_finish(&buf_disjoint.vk.base);
   vk_object_base_finish(&buf_alias.vk.base);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_reusable_cb_demoted_late_buffer_bind_meta_uncomp_safe(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);

   struct hk_device_memory mem = {0};
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9f10000000);
   img->planes[0].mem = &mem;

   /* Demote img with proven tile_uncompressed metadata (uncomp_mips == 1) and
    * no buffer binding yet. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   /* Record reusable CB with skipped UNDEFINED -> COLOR_ATTACHMENT barrier
    * (stored in uncomp_writes; all other cmd arrays empty). */
   struct hk_cmd_buffer cb = {0};
   cb.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb.g17p_storage);
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   hk_g17p_storage_cmd_note_skipped_undef(&cb, img, &b_undef.subresourceRange);
   assert(util_dynarray_num_elements(&cb.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   /* Before any buffer binds to mem: submit_prepare takes the zero-overhead
    * fast path (does NOT increment stats.submits) and Step 3a emits 0 prep. */
   struct vk_command_buffer *cbs[1] = { &cb.vk };
   struct vk_queue_submit sub = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub, &sctx, &eff) ==
          VK_SUCCESS);
   assert(eff == &sub);
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 1);

   /* Late VkBuffer B binds to mem (setting has_buffer_binding = 1 WITHOUT
    * clearing img->g17p_storage_uncomp_mips, matching hk_BindBufferMemory2). */
   p_atomic_set(&mem.has_buffer_binding, 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);

   /* 1. Step 3a MUST use image_range_meta_uncomp_safe() and emit reset_only
    * prep before re-submitting reusable CB! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == img);
      assert(pe->reset_only);
   }
   util_dynarray_fini(&prep);

   /* 2. cmd_has_g17p_storage_state() in submit_prepare MUST ALSO use
    * image_range_meta_uncomp_safe() and enter the submit path (not early-out)
    * even when dev_st->dirty and dev_st->dormant are empty! */
   img->planes[0].addr = 0; /* skip GPU CS emission in mock submit_prepare */
   assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->stats.submits) == 1);
   hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 2);

   hk_g17p_storage_queue_finish(m.dev, &q0);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   mock_device_finish(&m);
}

static struct hk_image *mock_pool_check_img;
static uint32_t mock_pool_observed_uncomp_mips;
static uint32_t mock_pool_calls;

static VKAPI_ATTR VkResult VKAPI_CALL
mock_fail_create_command_pool(VkDevice _device,
                              const VkCommandPoolCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkCommandPool *pCommandPool)
{
   (void)_device;
   (void)pCreateInfo;
   (void)pAllocator;
   (void)pCommandPool;
   mock_pool_calls++;
   if (mock_pool_check_img) {
      mock_pool_observed_uncomp_mips = __atomic_load_n(
         &mock_pool_check_img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
   }
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void
test_dormant_undef_barrier_records_open_cs(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9f20000000);
   assert(p_atomic_read(&img->g17p_storage_view_created) == 0);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Earlier compute dispatch left CDM stream cs1 open. */
   struct hk_cs cs1 = { .type = HK_CS_CDM, .cmd = &cmd };
   cs1.stats.cmds = 1;
   list_addtail(&cs1.node, &cmd.control_streams);
   cmd.current_cs.cs = &cs1;

   /* Dormant UNDEFINED -> GENERAL barrier must record dormant_open_cs = cs1. */
   VkImageMemoryBarrier2 bar = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &bar, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(cmd.g17p_storage.dormant_open_cs == &cs1);

   /* Subsequent storage dispatch in the same CB must close cs1 and place the
    * reset_only checkpoint strictly AFTER cs1 (never prepended before cs1). */
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.current_cs.cs == NULL);
   assert(cmd.g17p_storage.dormant_open_cs == NULL);
   assert(cs1.g17p_storage_no_merge);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_intra_cb,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic =
         cmd.g17p_storage.dormant_intra_cb.data;
      assert(ic->entry.image == img);
      assert(ic->entry.reset_only);
      assert(ic->after_cs == &cs1);
   }

   /* After late STORAGE_BIT view creation, Step 3b emits intra-CB reset after
    * cs1 (prep_out stays empty, so nothing runs before cs1). */
   hk_g17p_storage_note_storage_view(m.dev, img);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic = intra.data;
      assert(ic->entry.image == img);
      assert(ic->entry.reset_only);
      assert(ic->after_cs == &cs1);
   }

   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_failed_submit_drain_uncomp_mips_and_cb_intra_cleanup(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   m.dev->vk.dispatch_table.CreateCommandPool = mock_fail_create_command_pool;

   struct hk_queue q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE,
           imgC_h = VK_NULL_HANDLE, imgD_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgC_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgD_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   struct hk_image *imgC = hk_image_from_handle(imgC_h);
   struct hk_image *imgD = hk_image_from_handle(imgD_h);
   imgA->planes[0].addr = UINT64_C(0x9f30000000);
   imgB->planes[0].addr = UINT64_C(0x9f31000000);
   imgC->planes[0].addr = UINT64_C(0x9f32000000);
   imgD->planes[0].addr = UINT64_C(0x9f33000000);
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

   /* 1. Failed submit with trailing post-prep drain (multi-queue signal empties
    * dev_st->dirty and dev_st->dormant): must track stamp_submit_id, stamp
    * restored entries after restoration, and leave ZERO producer_point ==
    * UINT64_MAX entries in dev_st->dirty so other queues are never blocked. */
   struct hk_cmd_buffer cb1 = {0};
   cb1.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb1.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb1, imgA, 0, 1, 0, 1);

   struct vk_sync fake_sync = {0};
   struct vk_sync_signal sig = { .sync = &fake_sync };
   struct vk_command_buffer *cbs1[1] = { &cb1.vk };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = cbs1,
      .signal_count = 1,
      .signals = &sig,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   mock_pool_check_img = NULL;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   {
      const struct hk_g17p_storage_dirty_entry *de = dev_st->dirty.data;
      assert(de->image == imgA);
      assert(de->producer_point != UINT64_MAX);
      assert(de->producer_point == 0);
   }
   assert(__atomic_load_n(&imgA->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&imgA->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_demoted) == 0);

   /* Foreign queue q2 is NOT blocked by a stranded UINT64_MAX entry. */
   struct hk_cmd_buffer cb_q2 = {0};
   cb_q2.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_q2.g17p_storage);
   cb_q2.g17p_storage.uses_storage_shader = true;
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 99, NULL,
                                            &cb_q2.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 2. append_prep_items() must NOT clobber g17p_storage_uncomp_mips back to
    * 1 after Steps 5/6 already cleared it for a trailing compressed render. */
   struct hk_cmd_buffer cb_seed = {0};
   cb_seed.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_seed.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb_seed, imgB, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 100, NULL,
                                            &cb_seed.g17p_storage, &prep, NULL);
   hk_g17p_storage_stamp_submit_points(dev_st, &q1, 100, 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(__atomic_load_n(&imgB->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   /* cb2 runs a storage shader (Step 3 pops imgB -> sets uncomp_mips=1) and
    * then renders compressed to imgB (Step 5 clears uncomp_mips=0). Inside
    * CreateCommandPool (after append_prep_items, before submit_retire),
    * imgB->g17p_storage_uncomp_mips MUST remain 0! */
   struct hk_cmd_buffer cb2 = {0};
   cb2.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb2.g17p_storage);
   cb2.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_cmd_mark_dirty(&cb2, imgB, 0, 1, 0, 1);
   struct vk_command_buffer *cbs2[1] = { &cb2.vk };
   struct vk_queue_submit sub2 = {
      .command_buffer_count = 1,
      .command_buffers = cbs2,
   };
   mock_pool_check_img = imgB;
   mock_pool_observed_uncomp_mips = 0xdeadbeefu;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub2, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(mock_pool_observed_uncomp_mips == 0);
   assert(__atomic_load_n(&imgB->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         de) {
      assert(de->producer_point != UINT64_MAX);
   }
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);
   p_atomic_set(&imgB->g17p_storage_dev_dirty, 0);

   /* 3. Failed cb_intra submit (restore_on_fail == false) MUST still clear
    * g17p_storage_uncomp_mips back to 0 and must NOT demote or leak dirty. */
   struct hk_cmd_buffer cb3 = {0};
   cb3.vk.base.device = &m.dev->vk;
   list_inithead(&cb3.control_streams);
   hk_g17p_storage_cmd_init(&cb3.g17p_storage);
   struct hk_cs s1 = { .type = HK_CS_CDM, .cmd = &cb3 };
   struct hk_cs s2 = { .type = HK_CS_CDM, .cmd = &cb3 };
   s1.stats.cmds = 1;
   s2.stats.cmds = 1;
   list_addtail(&s1.node, &cb3.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cb3, imgC, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cb3);
   list_addtail(&s2.node, &cb3.control_streams);
   hk_g17p_storage_note_storage_view(m.dev, imgC);

   struct vk_command_buffer *cbs3[1] = { &cb3.vk };
   struct vk_queue_submit sub3 = {
      .command_buffer_count = 1,
      .command_buffers = cbs3,
   };
   mock_pool_check_img = imgC;
   mock_pool_observed_uncomp_mips = 0;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub3, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(mock_pool_observed_uncomp_mips == 1);
   assert(__atomic_load_n(&imgC->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&imgC->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&imgC->g17p_storage_demoted) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* 4. promoted_unmatched path syncs dev_st->dormant_count alongside
    * dev_st->dirty_count after dev_supersede_overlapping(..., true). */
   struct hk_cmd_buffer cb_dorm = {0};
   cb_dorm.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_dorm.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb_dorm, imgD, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 101, NULL,
                                            &cb_dorm.g17p_storage, &prep, NULL);
   hk_g17p_storage_stamp_submit_points(dev_st, &q1, 101, 2);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   struct hk_cmd_buffer cb4 = {0};
   cb4.vk.base.device = &m.dev->vk;
   list_inithead(&cb4.control_streams);
   hk_g17p_storage_cmd_init(&cb4.g17p_storage);
   struct hk_cs orphan_cs = { .type = HK_CS_CDM, .cmd = &cb4 };
   struct hk_g17p_storage_dirty_entry de_d = {
      .image = imgD,
      .base_mip = 0,
      .mip_count = 1,
      .base_layer = 0,
      .layer_count = 1,
   };
   util_dynarray_append_typed(&cb4.g17p_storage.dormant_intra_cb,
                              struct hk_g17p_storage_intra_cb_entry,
                              ((struct hk_g17p_storage_intra_cb_entry){
                                 .entry = de_d,
                                 .after_cs = &orphan_cs,
                              }));
   __atomic_store_n(&imgD->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);
   struct vk_command_buffer *cbs4[1] = { &cb4.vk };
   struct vk_queue_submit sub4 = {
      .command_buffer_count = 1,
      .command_buffers = cbs4,
   };
   mock_pool_check_img = NULL;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub4, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 3);

   util_dynarray_fini(&prep);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_DestroyImage(device, imgC_h, NULL);
   hk_DestroyImage(device, imgD_h, NULL);
   hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_q2.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_seed.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb3.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_dorm.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb4.g17p_storage);
   mock_device_finish(&m);
}

static void
test_multipass_hdr_retention_and_non_storage_general_barriers(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G15S);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage hdr_h = VK_NULL_HANDLE, uav_h = VK_NULL_HANDLE, dormant_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &hdr_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &uav_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &dormant_h) == VK_SUCCESS);
   struct hk_image *hdr = hk_image_from_handle(hdr_h);
   struct hk_image *uav = hk_image_from_handle(uav_h);
   struct hk_image *dormant = hk_image_from_handle(dormant_h);
   hdr->planes[0].addr = UINT64_C(0x9500000000);
   uav->planes[0].addr = UINT64_C(0x9510000000);
   dormant->planes[0].addr = UINT64_C(0x9520000000);
   assert(hdr->g17p_storage_decomp && uav->g17p_storage_decomp &&
          dormant->g17p_storage_decomp);

   hk_g17p_storage_note_storage_view(m.dev, hdr);
   hk_g17p_storage_note_storage_view(m.dev, uav);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_image_view hdr_view = {0};
   hdr_view.vk.image = &hdr->vk;
   hdr_view.vk.base_mip_level = 0;
   hdr_view.vk.level_count = 1;
   hdr_view.vk.base_array_layer = 0;
   hdr_view.vk.layer_count = 1;

   struct hk_rendering_state render = {0};
   render.layer_count = 1;
   render.color_att_count = 1;
   render.active_color_mask = BITFIELD_BIT(0);
   render.color_att[0].iview = &hdr_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* 1. Multi-pass HDR scene color target (5 LS:LS passes + 1 decompress per
    *    frame across 5 frames -> 50 sweeps vs 5 decompresses = 10 sweeps/decomp):
    *    must NOT demote to uncompressed EOT! */
   for (unsigned frame = 0; frame < 5; ++frame) {
      for (unsigned pass = 0; pass < 5; ++pass)
         hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
      hk_g17p_storage_note_decompress(m.dev, hdr, 0, 1, 0, 1);
      assert(p_atomic_read(&hdr->g17p_storage_demoted) == 0);
      assert(!hk_g17p_storage_should_write_uncompressed(&cmd, hdr, 0, 1, 0, 1));
   }
   assert(__atomic_load_n(&hdr->g17p_storage_render_sweeps, __ATOMIC_RELAXED) == 50);
   assert(p_atomic_read(&hdr->g17p_storage_decompress_count) == 5);

   /* 2. Single-pass UAV-hot ping-pong target (1 CLEAR->STORE pass + 1 decompress
    *    per frame -> 1 sweep/decomp < 4): still demotes at threshold=2. */
   struct hk_image_view uav_view = hdr_view;
   uav_view.vk.image = &uav->vk;
   render.color_att[0].iview = &uav_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, uav, 0, 1, 0, 1);
   assert(p_atomic_read(&uav->g17p_storage_demoted) == 0);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, uav, 0, 1, 0, 1);
   assert(p_atomic_read(&uav->g17p_storage_demoted) == 1);

   /* 3. Pre-storage-view dormant renders must not inflate render_sweeps so a
    *    later UAV-hot image still demotes cleanly on its 2nd decompress. */
   struct hk_image_view dorm_view = hdr_view;
   dorm_view.vk.image = &dormant->vk;
   render.color_att[0].iview = &dorm_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   for (unsigned k = 0; k < 10; ++k)
      hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   assert(__atomic_load_n(&dormant->g17p_storage_render_sweeps, __ATOMIC_RELAXED) == 0);
   hk_g17p_storage_note_storage_view(m.dev, dormant);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, dormant, 0, 1, 0, 1);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, dormant, 0, 1, 0, 1);
   assert(p_atomic_read(&dormant->g17p_storage_demoted) == 1);

   /* 4. Explicit COLOR_ATTACHMENT_OPTIMAL -> GENERAL barriers with pure
    *    non-storage access masks stay compressed (BAR_NONE), while empty mask,
    *    legacy SHADER_READ_BIT, HOST_READ_BIT, and STORAGE_WRITE_BIT still
    *    decompress (BAR_DECOMPRESS). */
   bool acq = false;
   const VkAccessFlags2 stay_comp_masks[] = {
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      VK_ACCESS_2_TRANSFER_READ_BIT,
      VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stay_comp_masks); ++i) {
      VkImageMemoryBarrier2 bar = make_img_barrier(
         hdr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, stay_comp_masks[i]);
      assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, hdr, &bar, 0,
                                              &acq) ==
             HK_G17P_STORAGE_BAR_NONE);
   }

   const VkAccessFlags2 must_decomp_masks[] = {
      0,
      VK_ACCESS_2_SHADER_READ_BIT,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      VK_ACCESS_2_HOST_READ_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(must_decomp_masks); ++i) {
      VkImageMemoryBarrier2 bar = make_img_barrier(
         hdr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, must_decomp_masks[i]);
      assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, hdr, &bar, 0,
                                              &acq) ==
             HK_G17P_STORAGE_BAR_DECOMPRESS);
   }

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   hk_DestroyImage(device, hdr_h, NULL);
   hk_DestroyImage(device, uav_h, NULL);
   hk_DestroyImage(device, dormant_h, NULL);
   mock_device_finish(&m);
}

/* Demoted storage+RT images whose backing memory is aliased (buffer binding,
 * external/imported memory, or overlapping VA image alias) must NOT bypass
 * GENERAL barrier decompression or choose uncompressed writes from stale
 * uncomp_mips alone: record-time helpers must use image_range_meta_uncomp_safe. */
static void
test_demoted_alias_general_barrier_and_uncomp_write_safety(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   dev_st->demote_threshold = 2;

   struct hk_device_memory mem = {0};
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE, alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *alias_img = hk_image_from_handle(alias_h);
   img->planes[0].addr = UINT64_C(0x9b00000000);
   img->planes[0].mem = &mem;
   alias_img->planes[0].addr = UINT64_C(0x9b00000000);
   alias_img->planes[0].mem = &mem;

   hk_g17p_storage_note_storage_view(m.dev, img);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) == 1);
   assert(p_atomic_read(&img->g17p_storage_dev_dirty) == 0);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   VkImageMemoryBarrier2 b_uav = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   bool acq = false;

   /* Baseline: non-aliased demoted image skips GENERAL decompress and writes
    * uncompressed. */
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);

   /* 1. Late VkBuffer bound to same VkDeviceMemory (uncomp_mips stays 1). */
   p_atomic_set(&mem.has_buffer_binding, 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) == 1);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(!hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));
   /* Once cleaned within this CB, uncompressed writes and GENERAL skip remain
    * allowed for subsequent commands in the same CB. */
   hk_g17p_storage_cmd_mark_clean(&cmd, img, 0, 1, 0, 1);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   p_atomic_set(&mem.has_buffer_binding, 0);

   /* 2. Imported / aliased memory handle (uncomp_mips stays 1). */
   mem.alias_import = true;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(!hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));
   mem.alias_import = false;

   /* 3. Overlapping same-device VA image alias: once decompressed/clean,
    * same-device tracking keeps GENERAL barriers and uncompressed writes fast
    * (BAR_NONE + uncomp write allowed), while UNDEFINED resets ALWAYS emit
    * in-place BAR_RESET (never deferred to CB-head prep where an overlapping
    * alias may still be live). External/overflow VA aliasing remains
    * fail-closed everywhere. */
   hk_g17p_storage_note_image_bind(m.dev, &mem, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem, alias_img, 0, 4096);
   assert(p_atomic_read(&img->g17p_storage_has_va_alias) == 1);
   assert(p_atomic_read(&img->g17p_storage_has_external_alias) == 0);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) == 1);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);

   __atomic_store_n(&img->g17p_storage_has_external_alias, 1u, __ATOMIC_RELEASE);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(!hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

   hk_g17p_storage_dev_forget_memory(m.dev, &mem);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, alias_h, NULL);
   mock_device_finish(&m);
}

struct layout_fixture {
   struct mock_device m;
   VkDevice device;
   struct hk_g17p_storage_dev_state *dev_st;
   VkImage img_h;
   struct hk_image *img;
   struct hk_image_view view;
   struct hk_rendering_state render;
   struct util_dynarray prep;
};

static void
layout_fixture_init(struct layout_fixture *f, const VkImageCreateInfo *ci)
{
   memset(f, 0, sizeof(*f));
   mock_device_init(&f->m, AGX_CHIP_G16G);
   f->device = hk_device_to_handle(f->m.dev);
   f->dev_st = &f->m.dev->g17p_storage_decomp;
   assert(hk_CreateImage(f->device, ci, NULL, &f->img_h) == VK_SUCCESS);
   f->img = hk_image_from_handle(f->img_h);
   f->img->planes[0].addr = UINT64_C(0x9e00000000);
   assert(f->img->g17p_storage_decomp);
   hk_g17p_storage_note_storage_view(f->m.dev, f->img);

   f->view.vk.image = &f->img->vk;
   f->view.vk.level_count = 1;
   f->view.vk.layer_count = 1;
   f->render.layer_count = 1;
   f->render.color_att_count = 1;
   f->render.active_color_mask = BITFIELD_BIT(0);
   f->render.color_att[0].iview = &f->view;
   f->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   f->render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   f->prep = UTIL_DYNARRAY_INIT;
}

static void
layout_fixture_finish(struct layout_fixture *f)
{
   util_dynarray_fini(&f->prep);
   hk_DestroyImage(f->device, f->img_h, NULL);
   mock_device_finish(&f->m);
}

static void
layout_cb_init(struct layout_fixture *f, struct hk_cmd_buffer *cb)
{
   memset(cb, 0, sizeof(*cb));
   cb->vk.base.device = &f->m.dev->vk;
   hk_g17p_storage_cmd_init(&cb->g17p_storage);
}

/* One render pass, which picks compressed or uncompressed as
 * hk_CmdBeginRendering() does. Returns whether it wrote uncompressed. */
static bool
layout_render(struct layout_fixture *f, struct hk_cmd_buffer *cb,
              VkImageLayout layout)
{
   struct hk_attachment *att = &f->render.color_att[0];
   att->layout = layout;
   att->g17p_uncompressed_eot = hk_g17p_storage_should_write_uncompressed(
      cb, f->img, f->view.vk.base_mip_level, 1, f->view.vk.base_array_layer, 1);
   hk_g17p_storage_mark_render_dirty(cb, &f->render, false);
   return att->g17p_uncompressed_eot;
}

/* vkCmdPipelineBarrier2() with one image barrier. A decompress there is only
 * tracked, because the mock device cannot record one. */
static enum hk_g17p_storage_barrier_op
layout_barrier(struct layout_fixture *f, struct hk_cmd_buffer *cb,
               VkImageLayout old_layout, VkImageLayout new_layout,
               VkAccessFlags2 dst_access)
{
   const VkImageMemoryBarrier2 bar =
      make_img_barrier(f->img_h, old_layout, new_layout, dst_access);
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };
   bool acquire;
   hk_g17p_storage_cmd_note_barrier(cb, &dep);
   const enum hk_g17p_storage_barrier_op op = hk_g17p_storage_classify_barrier(
      &cb->g17p_storage, f->img, &bar, 0, &acquire);
   if (op == HK_G17P_STORAGE_BAR_NONE) {
      if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED)
         hk_g17p_storage_cmd_note_skipped_undef(cb, f->img,
                                                &bar.subresourceRange);
      return op;
   }

   if (op == HK_G17P_STORAGE_BAR_DECOMPRESS) {
      const struct hk_g17p_storage_dirty_entry dec = {
         .image = f->img,
         .mip_count = f->img->vk.mip_levels,
         .layer_count = f->img->vk.array_layers,
      };
      util_dynarray_append_typed(&cb->g17p_storage.decompresses,
                                 struct hk_g17p_storage_dirty_entry, dec);
   }
   hk_g17p_storage_cmd_mark_clean(cb, f->img, 0, f->img->vk.mip_levels, 0,
                                  f->img->vk.array_layers);
   return op;
}

/* Submit, and return how many decompresses go in front of the CB. */
static unsigned
layout_submit(struct layout_fixture *f, struct hk_cmd_buffer *cb)
{
   util_dynarray_clear(&f->prep);
   hk_g17p_storage_dev_apply_cmd_state(f->dev_st, &cb->g17p_storage, &f->prep);
   unsigned count = 0;
   util_dynarray_foreach(&f->prep, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->reset_only) {
         hk_g17p_storage_note_decompress(f->m.dev, e->image, e->base_mip,
                                         e->mip_count, e->base_layer,
                                         e->layer_count);
         count++;
      }
   }
   hk_g17p_storage_cmd_fini(&cb->g17p_storage);
   return count;
}

#define LAYOUT_COLOR   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
#define LAYOUT_SRV     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
#define LAYOUT_GENERAL VK_IMAGE_LAYOUT_GENERAL
#define ACCESS_SAMPLED VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
#define ACCESS_STORAGE VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT

/* A storage shader that uses other images must not decompress a render target
 * whose layout no storage descriptor can name, in its own CB or a later one.
 * Every way for a storage shader to reach the target must. */
static void
test_storage_shader_keeps_layout_hidden_targets(void)
{
   const VkImageCreateInfo ci =
      base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct layout_fixture f;
   layout_fixture_init(&f, &ci);
   struct hk_cmd_buffer cb;

   /* Passes with unrelated storage dispatches between them, and sampled reads
    * of the target: nothing is decompressed, and the fast dispatch path stays
    * open. */
   for (unsigned frame = 0; frame < 3; ++frame) {
      layout_cb_init(&f, &cb);
      for (unsigned pass = 0; pass < 5; ++pass) {
         assert(!layout_render(&f, &cb, LAYOUT_COLOR));
         assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
         assert(!hk_g17p_storage_cmd_has_pending_dirty(&cb));
         assert(layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_SRV,
                               ACCESS_SAMPLED) == HK_G17P_STORAGE_BAR_NONE);
         hk_g17p_storage_flush_dirty_compute(&cb);
         hk_g17p_storage_flush_dirty_gfx(&cb);
         assert(!vk_command_buffer_has_error(&cb.vk));
         assert(cb.g17p_storage.decompresses.size == 0);
         assert(layout_barrier(&f, &cb, LAYOUT_SRV, LAYOUT_COLOR,
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) ==
                HK_G17P_STORAGE_BAR_NONE);
      }
      assert(util_dynarray_num_elements(&cb.g17p_storage.dirty,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      assert(layout_submit(&f, &cb) == 0);
      assert(p_atomic_read(&f.dev_st->dirty_count) == 1);
   }
   assert(p_atomic_read(&f.img->g17p_storage_demoted) == 0);

   /* An explicit transition for storage use in a later CB decompresses there,
    * and only there: the storage shader before it does not add one in front of
    * the CB. */
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL,
                         ACCESS_STORAGE) == HK_G17P_STORAGE_BAR_DECOMPRESS);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 0);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 0);

   /* A transition to GENERAL for sampling stays compressed, but a storage
    * shader after it in the same CB may use the image. */
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   assert(layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL,
                         ACCESS_SAMPLED) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   /* An explicit decompress after that shader comes too late for it. */
   assert(layout_barrier(&f, &cb, LAYOUT_GENERAL, LAYOUT_GENERAL,
                         ACCESS_STORAGE) == HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(layout_submit(&f, &cb) == 1);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 0);

   /* The same with the storage shader in the next CB. */
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 1);

   /* A new render in an attachment layout hides it again. */
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_GENERAL);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 0);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 1);

   /* Also in the CB that sampled it in GENERAL in between. */
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
   assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   layout_barrier(&f, &cb, LAYOUT_GENERAL, LAYOUT_COLOR,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   layout_render(&f, &cb, LAYOUT_COLOR);
   assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 0);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 1);

   /* Layouts that storage descriptors can name, layouts nobody vouches for and
    * the driver's own passes decompress for the next storage shader. */
   const VkImageLayout exposed[] = {
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_UNDEFINED,
      LAYOUT_COLOR,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(exposed); ++i) {
      layout_cb_init(&f, &cb);
      cb.in_meta = exposed[i] == LAYOUT_COLOR;
      layout_render(&f, &cb, exposed[i]);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      assert(layout_submit(&f, &cb) == 0);
      layout_cb_init(&f, &cb);
      hk_g17p_storage_flush_dirty_compute(&cb);
      assert(layout_submit(&f, &cb) == 1);
      /* Not what this test is about. */
      p_atomic_set(&f.img->g17p_storage_demoted, 0);
      p_atomic_set(&f.img->g17p_storage_decompress_count, 0);
   }

   /* So does memory that something else shares, even if it only came to share
    * it after the render. */
   struct hk_device_memory mem = {0};
   f.img->planes[0].mem = &mem;
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   p_atomic_set(&mem.has_buffer_binding, 1);
   assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   p_atomic_set(&mem.has_buffer_binding, 0);
   p_atomic_set(&f.img->g17p_storage_has_va_alias, 1);
   assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 1);
   f.img->planes[0].mem = NULL;
   /* vkTransitionImageLayout() exposes nothing, so an image that allows it must
    * not be compressed. */
   VkImageCreateInfo ci_host = ci;
   ci_host.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
   VkImage host_h;
   assert(hk_CreateImage(f.device, &ci_host, NULL, &host_h) == VK_SUCCESS);
   assert(!hk_image_from_handle(host_h)->g17p_storage_decomp);
   hk_DestroyImage(f.device, host_h, NULL);
   layout_fixture_finish(&f);

   /* Per layer: a storage shader after layer 1 moved to GENERAL decompresses
    * layer 1 alone. */
   VkImageCreateInfo ci_layers = ci;
   ci_layers.arrayLayers = 3;
   layout_fixture_init(&f, &ci_layers);
   layout_cb_init(&f, &cb);
   for (unsigned layer = 0; layer < 3; ++layer) {
      f.view.vk.base_array_layer = layer;
      layout_render(&f, &cb, LAYOUT_COLOR);
   }
   assert(util_dynarray_num_elements(&cb.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(layout_submit(&f, &cb) == 0);
   layout_cb_init(&f, &cb);
   VkImageMemoryBarrier2 bar =
      make_img_barrier(f.img_h, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
   bar.subresourceRange.baseArrayLayer = 1;
   bar.subresourceRange.layerCount = 1;
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };
   hk_g17p_storage_cmd_note_barrier(&cb, &dep);
   hk_g17p_storage_flush_dirty_compute(&cb);
   assert(layout_submit(&f, &cb) == 1);
   const struct hk_g17p_storage_dirty_entry *e = f.prep.data;
   assert(e->base_layer == 1 && e->layer_count == 1);
   uint32_t left = 0;
   util_dynarray_foreach(&f.dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         d) {
      assert(d->layout_hidden && d->layer_count == 1);
      left |= BITFIELD_BIT(d->base_layer);
   }
   assert(left == 0x5);
   layout_fixture_finish(&f);
}

/* With more than one queue, a submit that signals decompresses what it leaves
 * dirty for the others. A hidden target does not need that, because the other
 * queue has to expose it first, and the exposure works across queues. */
static void
test_cross_queue_layout_hidden_targets(void)
{
   const VkImageCreateInfo ci =
      base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct layout_fixture f;
   layout_fixture_init(&f, &ci);
   struct hk_queue q0 = {0}, q1 = {0};
   hk_g17p_storage_queue_init(f.m.dev, &q0, false);
   hk_g17p_storage_queue_init(f.m.dev, &q1, false);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync sem = {.type = &mock_syncobj_type};
   struct vk_sync_signal signal = {.sync = &sem};
   struct vk_sync_wait wait = {.sync = &sem};

   struct hk_cmd_buffer cb;
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   struct vk_command_buffer *cbs[1] = {&cb.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &signal,
   };
   struct hk_g17p_storage_submit_ctx ctx;
   struct vk_queue_submit *effective = NULL;
   assert(hk_g17p_storage_submit_prepare(f.m.dev, &q0, &submit, &ctx,
                                         &effective) == VK_SUCCESS);
   assert(effective == &submit);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 1);
   hk_g17p_storage_submit_retire(f.m.dev, &q0, &ctx, VK_SUCCESS, 10);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* The other queue, after a wait: unrelated storage work leaves it alone. */
   struct vk_queue_submit after = {.wait_count = 1, .waits = &wait};
   layout_cb_init(&f, &cb);
   hk_g17p_storage_flush_dirty_compute(&cb);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q1, 50, &after,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(f.prep.size == 0);

   /* A storage shader behind a barrier that exposes it does not. */
   layout_barrier(&f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
   hk_g17p_storage_flush_dirty_compute(&cb);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q1, 51, &after,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(util_dynarray_num_elements(&f.prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 0);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* The drain for an external signal takes hidden targets too. */
   util_dynarray_clear(&f.prep);
   layout_cb_init(&f, &cb);
   layout_render(&f, &cb, LAYOUT_COLOR);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q0, 52, NULL,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(f.prep.size == 0);
   hk_g17p_storage_dev_drain_queue_dirty(f.dev_st, &q0, &f.prep);
   assert(util_dynarray_num_elements(&f.prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   hk_g17p_storage_queue_finish(f.m.dev, &q1);
   hk_g17p_storage_queue_finish(f.m.dev, &q0);
   layout_fixture_finish(&f);
}

/* A frame of a menu: cleared once, then used as a storage image. */
static void
layout_menu_frame(struct layout_fixture *f)
{
   struct hk_cmd_buffer cb;
   layout_cb_init(f, &cb);
   f->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   layout_render(f, &cb, LAYOUT_COLOR);
   f->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   layout_barrier(f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_STORAGE);
   hk_g17p_storage_flush_dirty_compute(&cb);
   layout_barrier(f, &cb, LAYOUT_GENERAL, LAYOUT_COLOR,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   layout_submit(f, &cb);
}

/* A frame of a game: five passes over HDR colour in CBs of their own, storage
 * work on other images between them, and `storage_uses` of the target itself.
 * Returns how many of the passes wrote uncompressed. */
static unsigned
layout_game_frame(struct layout_fixture *f, unsigned storage_uses)
{
   struct hk_cmd_buffer cb;
   unsigned uncompressed = 0;
   for (unsigned pass = 0; pass < 5; ++pass) {
      layout_cb_init(f, &cb);
      uncompressed += layout_render(f, &cb, LAYOUT_COLOR);
      layout_submit(f, &cb);

      layout_cb_init(f, &cb);
      hk_g17p_storage_flush_dirty_compute(&cb);
      if (pass < storage_uses) {
         layout_barrier(f, &cb, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_STORAGE);
         hk_g17p_storage_flush_dirty_compute(&cb);
         layout_barrier(f, &cb, LAYOUT_GENERAL, LAYOUT_COLOR,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      }
      assert(layout_submit(f, &cb) == 0);
   }
   return uncompressed;
}

/* Demotion follows how the image is used now, not how it was used once. */
static void
test_demotion_follows_recent_use(void)
{
   const VkImageCreateInfo ci =
      base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct layout_fixture f;
   struct hk_cmd_buffer cb;

   /* A long menu demotes HDR colour. The game's passes get it compressed again
    * within a few frames, whether or not it is also a storage image once per
    * frame, and it stays so. */
   for (unsigned storage_uses = 0; storage_uses < 2; ++storage_uses) {
      layout_fixture_init(&f, &ci);
      for (unsigned i = 0; i < 200; ++i)
         layout_menu_frame(&f);
      assert(p_atomic_read(&f.img->g17p_storage_demoted) == 1);
      assert(f.dev_st->stats.demoted == 1 && f.dev_st->stats.promoted == 0);
      assert(layout_game_frame(&f, storage_uses) == 5);

      for (unsigned i = 0; i < 20; ++i)
         layout_game_frame(&f, storage_uses);
      for (unsigned i = 0; i < 200; ++i)
         assert(layout_game_frame(&f, storage_uses) == 0);
      assert(f.dev_st->stats.demoted == 1 && f.dev_st->stats.promoted == 1);

      /* Back in the menu it is demoted again, soon rather than after as many
       * frames as the game had. */
      for (unsigned i = 0; i < 50; ++i)
         layout_menu_frame(&f);
      assert(p_atomic_read(&f.img->g17p_storage_demoted) == 1);
      assert(f.dev_st->stats.demoted == 2 && f.dev_st->stats.promoted == 1);
      layout_fixture_finish(&f);
   }

   /* Targets that go back and forth between one pass and storage use are
    * demoted once and never alternate, however the application orders it:
    * 0: a transition for storage use in the same CB
    * 1: the same in a later CB
    * 2: GENERAL throughout, with a storage barrier
    * 3: GENERAL throughout, storage shader in a later CB, no image barrier
    * 4: a transition to GENERAL that names only sampled reads */
   for (unsigned kind = 0; kind < 5; ++kind) {
      layout_fixture_init(&f, &ci);
      const VkImageLayout layout =
         kind == 2 || kind == 3 ? LAYOUT_GENERAL : LAYOUT_COLOR;
      for (unsigned i = 0; i < 300; ++i) {
         layout_cb_init(&f, &cb);
         layout_render(&f, &cb, layout);
         if (kind == 1 || kind == 3) {
            layout_submit(&f, &cb);
            layout_cb_init(&f, &cb);
         }
         if (kind != 3) {
            layout_barrier(&f, &cb, layout, LAYOUT_GENERAL,
                           kind == 4 ? ACCESS_SAMPLED : ACCESS_STORAGE);
         }
         if (kind == 4) {
            layout_submit(&f, &cb);
            layout_cb_init(&f, &cb);
         }
         hk_g17p_storage_flush_dirty_compute(&cb);
         layout_submit(&f, &cb);
      }
      assert(p_atomic_read(&f.img->g17p_storage_demoted) == 1);
      assert(f.dev_st->stats.demoted == 1 && f.dev_st->stats.promoted == 0);
      layout_fixture_finish(&f);
   }

   /* A CB that already wrote the image uncompressed keeps doing so when a
    * submit promotes the image meanwhile; the next CB does not. */
   layout_fixture_init(&f, &ci);
   for (unsigned i = 0; i < 20; ++i)
      layout_menu_frame(&f);
   layout_cb_init(&f, &cb);
   assert(layout_render(&f, &cb, LAYOUT_COLOR));
   p_atomic_set(&f.img->g17p_storage_demoted, 0);
   assert(layout_render(&f, &cb, LAYOUT_COLOR));
   assert(cb.g17p_storage.dirty.size == 0);
   layout_submit(&f, &cb);
   layout_cb_init(&f, &cb);
   assert(!layout_render(&f, &cb, LAYOUT_COLOR));
   layout_submit(&f, &cb);

   /* What a CB recorded before the promotion skipped is still made good when a
    * compressed render is submitted in front of it. */
   layout_fixture_finish(&f);
   layout_fixture_init(&f, &ci);
   for (unsigned i = 0; i < 20; ++i)
      layout_menu_frame(&f);
   struct hk_cmd_buffer stale;
   layout_cb_init(&f, &stale);
   assert(layout_barrier(&f, &stale, LAYOUT_COLOR, LAYOUT_GENERAL,
                         ACCESS_STORAGE) == HK_G17P_STORAGE_BAR_NONE);
   hk_g17p_storage_flush_dirty_compute(&stale);
   p_atomic_set(&f.img->g17p_storage_demoted, 0);
   layout_cb_init(&f, &cb);
   assert(!layout_render(&f, &cb, LAYOUT_COLOR));
   assert(layout_submit(&f, &cb) == 0);
   assert(layout_submit(&f, &stale) == 1);
   layout_fixture_finish(&f);
}

/* Regression tests for aurora-silicon/mesa#3940:
 *  1a. Merged pass where an active colour attachment moves to GENERAL across a
 *      colour-attachment-only barrier must adopt the new imageLayout and expose
 *      the attachment for subsequent storage shaders.
 *  1b. Subset-merged pass where an inactive resident attachment from Pass 1 was
 *      moved to GENERAL by a barrier must not re-hide that attachment on Pass 2
 *      end (including after a mid-pass split or on a demoted image).
 *  2.  Legacy render pass loadOp=CLEAR + storeOp=DONT_CARE moving an attachment
 *      into GENERAL via VkRenderingAttachmentInitialLayoutInfoMESA (no image
 *      barrier) must clear the hidden mark in the current and later CBs.
 *  3.  Contrasting #3928 fast-path controls: images staying in (or returning to)
 *      COLOR_ATTACHMENT_OPTIMAL across merged passes or initial_transition must
 *      stay hidden with zero decompresses on unrelated storage shaders. */
static void
test_merged_pass_and_initial_transition_general_decomp(void)
{
   const VkImageCreateInfo ci =
      base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G16G);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImage img_x_h = VK_NULL_HANDLE, img_y_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_x_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_y_h) == VK_SUCCESS);
   struct hk_image *img_x = hk_image_from_handle(img_x_h);
   struct hk_image *img_y = hk_image_from_handle(img_y_h);
   img_x->planes[0].addr = UINT64_C(0x9e00000000);
   img_y->planes[0].addr = UINT64_C(0x9e01000000);
   assert(img_x->g17p_storage_decomp && img_y->g17p_storage_decomp);
   hk_g17p_storage_note_storage_view(m.dev, img_x);
   hk_g17p_storage_note_storage_view(m.dev, img_y);

   struct hk_image_view view_x = {0}, view_y = {0};
   vk_object_base_init(&m.dev->vk, &view_x.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   vk_object_base_init(&m.dev->vk, &view_y.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_x.vk.image = &img_x->vk;
   view_x.vk.format = ci.format;
   view_x.vk.level_count = 1;
   view_x.vk.layer_count = 1;
   view_y.vk.image = &img_y->vk;
   view_y.vk.format = ci.format;
   view_y.vk.level_count = 1;
   view_y.vk.layer_count = 1;

   struct hk_cmd_pool pool = {0};
   pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   pool.vk.base.device = &m.dev->vk;

   uint8_t cs_buf[256] = {0};
   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.current = cs_buf;
   cs.end = cs_buf + sizeof(cs_buf);
   cs.uploaded_scissor = 1;
   cs.uploaded_zbias = 1;
   cs.sync.seq = 2;
   cs.sync.kind = HK_SYNC_GFX;
   cs.stats.cmds = 1;
   cs.cr.width = 256;
   cs.cr.height = 256;
   cs.tib.nr_samples = 1;

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* --- Case 1a: X rendered in COLOR_ATTACHMENT_OPTIMAL, barrier with only
    * colour attachment access moves X -> GENERAL, Pass 2 loads & renders X in
    * GENERAL and merges. Next storage shader must decompress X. --- */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0);
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      const VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = LAYOUT_COLOR,
         .newLayout = LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = img_x_h,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_m5_pass_merge_barrier(&cb, &dep);
      assert(cb.pass_merge.valid);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep);
      bool acq = false;
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img_x, &bar, 0,
                                              &acq) == HK_G17P_STORAGE_BAR_NONE);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      assert(cb.state.gfx.render.color_att[0].layout == LAYOUT_GENERAL);
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);

      /* Next CB: global barrier + storage dispatch must decompress X. */
      struct hk_cmd_buffer cb2 = {0};
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb2);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_x);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
   }

   /* --- Case 1b: X + Y rendered in COLOR_ATTACHMENT_OPTIMAL, barrier moves Y
    * -> GENERAL for sampled compute read, Pass 2 renders only X and merges.
    * Next storage shader must decompress Y while keeping X hidden. --- */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.color_att_count = 2;
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      cb.pass_merge.render.color_att[1] = cb.pass_merge.render.color_att[0];
      cb.pass_merge.render.color_att[1].iview = &view_y;
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      const VkImageMemoryBarrier2 bar_y = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = ACCESS_SAMPLED,
         .oldLayout = LAYOUT_COLOR,
         .newLayout = LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = img_y_h,
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      const VkDependencyInfo dep_y = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_y,
      };
      hk_m5_pass_merge_barrier(&cb, &dep_y);
      assert(cb.pass_merge.valid);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_y);
      bool acq = false;
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img_y, &bar_y,
                                              0, &acq) ==
             HK_G17P_STORAGE_BAR_NONE);

      /* Pass 2 renders only X in COLOR_ATTACHMENT_OPTIMAL (Y inactive). */
      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      assert(cb.state.gfx.render.active_color_mask == BITFIELD_BIT(0));
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);

      /* Next CB storage shader must decompress Y alone; X stays hidden. */
      struct hk_cmd_buffer cb2 = {0};
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb2);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_y);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      const struct hk_g17p_storage_dirty_entry *left = dev_st->dirty.data;
      assert(left->image == img_x && left->layout_hidden);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
      /* Drain X so later subcases start clean. */
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
   }

   /* --- Case 1b-split: Same subset merge, PLUS a mid-pass split + storage
    * shader flush inside Pass 2; Pass 2 final end re-compresses inactive Y via
    * EOT and must keep Y exposed (not re-hidden). --- */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.color_att_count = 2;
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      cb.pass_merge.render.color_att[1] = cb.pass_merge.render.color_att[0];
      cb.pass_merge.render.color_att[1].iview = &view_y;
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);

      const VkImageMemoryBarrier2 bar_y =
         make_img_barrier(img_y_h, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
      const VkDependencyInfo dep_y = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_y,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_y);

      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      /* Mid-pass split marks resident attachments dirty; Y must stay exposed. */
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, true);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      /* Simulate in-pass storage flush clearing Y from dirty & moving
       * exposing -> exposed, then final EOT re-marking Y dirty. */
      hk_g17p_storage_cmd_mark_clean(&cb, img_y, 0, 1, 0, 1);
      struct hk_g17p_storage_dirty_entry exp_y = {
         .image = img_y,
         .mip_count = 1,
         .layer_count = 1,
      };
      util_dynarray_append_typed(&cb.g17p_storage.exposed,
                                 struct hk_g17p_storage_dirty_entry, exp_y);
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   }

   /* --- Case 1b-demoted: Demoted inactive Y exposed to GENERAL before subset
    * merge must keep u->exposed set after Pass 2 ends. --- */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.color_att_count = 2;
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      cb.pass_merge.render.color_att[1] = cb.pass_merge.render.color_att[0];
      cb.pass_merge.render.color_att[1].iview = &view_y;
      cb.pass_merge.render.color_att[1].g17p_uncompressed_eot = true;
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);
      assert(!cb.g17p_storage.any_use_exposed);

      const VkImageMemoryBarrier2 bar_y =
         make_img_barrier(img_y_h, LAYOUT_COLOR, LAYOUT_GENERAL, ACCESS_SAMPLED);
      const VkDependencyInfo dep_y = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_y,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_y);
      assert(cb.g17p_storage.any_use_exposed);

      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(cb.g17p_storage.any_use_exposed);
      assert(util_dynarray_num_elements(&cb.g17p_storage.uses,
                                        struct hk_g17p_storage_use) == 1);
      const struct hk_g17p_storage_use *u = cb.g17p_storage.uses.data;
      assert(u->image == img_y && u->exposed);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   }

   /* --- Case 2: Legacy render pass CLEAR + DONT_CARE moving X from
    * COLOR_ATTACHMENT_OPTIMAL -> GENERAL via initial_transition (no image
    * barrier). Both same-CB and cross-CB storage shaders must decompress X. --- */
   for (unsigned cross_cb = 0; cross_cb < 2; ++cross_cb) {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      list_inithead(&cb.control_streams);
      util_dynarray_init(&cb.sync_pass_records, NULL);
      util_dynarray_init(&cb.sparse_sites, NULL);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      /* Prior pass rendered X in COLOR_ATTACHMENT_OPTIMAL (STORE) -> hidden. */
      struct hk_rendering_state prev_r = {
         .layer_count = 1,
         .color_att_count = 1,
         .active_color_mask = BITFIELD_BIT(0),
         .color_att[0] = {
            .iview = &view_x,
            .layout = LAYOUT_COLOR,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      hk_g17p_storage_mark_render_dirty(&cb, &prev_r, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      if (cross_cb) {
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      }

      /* Legacy CLEAR + DONT_CARE pass with initialLayout transition -> GENERAL. */
      const VkRenderingAttachmentInitialLayoutInfoMESA init_layout = {
         .sType =
            VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INITIAL_LAYOUT_INFO_MESA,
         .initialLayout = LAYOUT_COLOR,
      };
      const VkRenderingAttachmentInfo clear_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &init_layout,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      const VkRenderingInfo clear_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_RESUMING_BIT,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &clear_att,
      };
      /* Seed synthetic BG/EOT cache entry so real hk_CmdBeginRendering() runs
       * hk_attachment_init() + hk_note_initial_transition() without shader
       * compilation or BO allocation. */
      const enum pipe_format fmts[1] = {PIPE_FORMAT_R16G16B16A16_FLOAT};
      cb.state.gfx.render.flags = clear_rp.flags;
      cb.state.gfx.render.tilebuffer =
         agx_build_tilebuffer_layout_with_limits_resident(
            fmts, 1, 1, false, AGX_G17P_MAX_BYTES_PER_SAMPLE,
            AGX_NATIVE_TILE_BUFFER_BYTES, 2048, BITFIELD_BIT(0));
      cb.state.gfx.render.cr.layers = 1;
      cb.state.gfx.render.cr.whole_attachments = true;
      struct hk_g17p_bg_eot_cache_entry *cached =
         hk_g17p_bg_eot_cache_get(&cb, &clear_rp, false);
      assert(cached);
      cached->valid_variants = 0xf;

      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cb), &clear_rp);
      assert(cb.state.gfx.render.color_att[0].initial_transition);
      /* storeOp=DONT_CARE -> mark_render_dirty is a no-op; initial_transition
       * alone must have cleared the hidden mark / added to exposing. */
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&cb.sparse_sites);
      util_dynarray_fini(&cb.sync_pass_records);

      /* Next CB storage shader must decompress X. */
      struct hk_cmd_buffer cb2 = {0};
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb2);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_x);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
   }

   /* --- Contrasting #3928 fast-path controls --- */
   /* Control A: Subset-merged pass where Y stays in COLOR_ATTACHMENT_OPTIMAL
    * (or moves to SHADER_READ_ONLY_OPTIMAL) must keep BOTH X and Y hidden with
    * zero decompresses on unrelated storage shaders. */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.color_att_count = 2;
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      cb.pass_merge.render.color_att[1] = cb.pass_merge.render.color_att[0];
      cb.pass_merge.render.color_att[1].iview = &view_y;
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);

      /* Barrier moves Y -> SHADER_READ_ONLY_OPTIMAL (still hides storage). */
      const VkImageMemoryBarrier2 bar_srv =
         make_img_barrier(img_y_h, LAYOUT_COLOR, LAYOUT_SRV, ACCESS_SAMPLED);
      const VkDependencyInfo dep_srv = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_srv,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_srv);

      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      assert(cb.state.gfx.render.active_color_mask == BITFIELD_BIT(0));
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);

      /* Unrelated storage shader in next CB must incur ZERO decompresses. */
      struct hk_cmd_buffer cb2 = {0};
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb2);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
   }

   /* Control B: Reverse merge (GENERAL -> barrier -> COLOR_ATTACHMENT_OPTIMAL
    * merged pass) adopts COLOR_ATTACHMENT_OPTIMAL and re-hides X (0 decomps). */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      cb.sync.next_seq = 3;
      list_inithead(&cb.control_streams);
      list_addtail(&cs.node, &cb.control_streams);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      cs.current = cs_buf;
      setup_g17p_merge_candidate(&cb, &cs, &view_x, false, false);
      cb.pass_merge.render.active_color_mask = BITFIELD_BIT(0);
      cb.pass_merge.render.color_att[0].layout = LAYOUT_GENERAL;
      hk_g17p_storage_mark_render_dirty(&cb, &cb.pass_merge.render, false);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      const VkImageMemoryBarrier2 bar_back = make_img_barrier(
         img_x_h, LAYOUT_GENERAL, LAYOUT_COLOR,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      const VkDependencyInfo dep_back = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_back,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_back);

      const VkRenderingAttachmentInfo att2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo rp2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att2,
      };
      assert(hk_m5_pass_merge_begin_ex(&cb, &rp2, false));
      assert(cb.state.gfx.render.color_att[0].layout == LAYOUT_COLOR);
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   }

   /* Control C: initial_transition into COLOR_ATTACHMENT_OPTIMAL (hidden
    * layout) keeps X hidden with zero decompresses. */
   {
      struct hk_cmd_buffer cb = {0};
      vk_object_base_init(&m.dev->vk, &cb.vk.base,
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      cb.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cb.vk.pool = &pool.vk;
      cb.used_gfx = true;
      list_inithead(&cb.control_streams);
      util_dynarray_init(&cb.sync_pass_records, NULL);
      util_dynarray_init(&cb.sparse_sites, NULL);
      hk_g17p_storage_cmd_init(&cb.g17p_storage);

      struct hk_rendering_state prev_r = {
         .layer_count = 1,
         .color_att_count = 1,
         .active_color_mask = BITFIELD_BIT(0),
         .color_att[0] = {
            .iview = &view_x,
            .layout = LAYOUT_COLOR,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      hk_g17p_storage_mark_render_dirty(&cb, &prev_r, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

      const VkRenderingAttachmentInitialLayoutInfoMESA init_layout = {
         .sType =
            VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INITIAL_LAYOUT_INFO_MESA,
         .initialLayout = LAYOUT_SRV,
      };
      const VkRenderingAttachmentInfo clear_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &init_layout,
         .imageView = hk_image_view_to_handle(&view_x),
         .imageLayout = LAYOUT_COLOR,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      const VkRenderingInfo clear_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_RESUMING_BIT,
         .renderArea = {{0, 0}, {256, 256}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &clear_att,
      };
      const enum pipe_format fmts[1] = {PIPE_FORMAT_R16G16B16A16_FLOAT};
      cb.state.gfx.render.flags = clear_rp.flags;
      cb.state.gfx.render.tilebuffer =
         agx_build_tilebuffer_layout_with_limits_resident(
            fmts, 1, 1, false, AGX_G17P_MAX_BYTES_PER_SAMPLE,
            AGX_NATIVE_TILE_BUFFER_BYTES, 2048, BITFIELD_BIT(0));
      cb.state.gfx.render.cr.layers = 1;
      cb.state.gfx.render.cr.whole_attachments = true;
      struct hk_g17p_bg_eot_cache_entry *cached =
         hk_g17p_bg_eot_cache_get(&cb, &clear_rp, false);
      assert(cached);
      cached->valid_variants = 0xf;

      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cb), &clear_rp);
      assert(cb.state.gfx.render.color_att[0].initial_transition);
      hk_g17p_storage_mark_render_dirty(&cb, &cb.state.gfx.render, false);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&cb.sparse_sites);
      util_dynarray_fini(&cb.sync_pass_records);
   }

   util_dynarray_fini(&prep);
   hk_DestroyImage(device, img_y_h, NULL);
   hk_DestroyImage(device, img_x_h, NULL);
   mock_device_finish(&m);
}

/* Clearing a compressed storage-capable RT in a storage-hidden layout
 * (COLOR_ATTACHMENT_OPTIMAL / TRANSFER_DST_OPTIMAL) preserves layout_hidden
 * across deferred clear recording and flush, while GENERAL clears, barriers
 * to GENERAL (including combined VkMemoryBarrier2 + VkImageMemoryBarrier2),
 * in_meta clears, already-exposed ranges, and external signals still expose
 * and decompress cleanly. */
static void
test_clear_preserve_layout_hidden(void)
{
   const VkImageCreateInfo ci =
      base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct layout_fixture f;
   layout_fixture_init(&f, &ci);
   struct hk_queue q0 = {0}, q1 = {0};
   hk_g17p_storage_queue_init(f.m.dev, &q0, false);
   hk_g17p_storage_queue_init(f.m.dev, &q1, false);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync sem = {.type = &mock_syncobj_type};
   struct vk_sync_signal signal = {.sync = &sem};
   struct vk_sync_wait wait = {.sync = &sem};
   struct vk_sync ext_sem = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_SHAREABLE,
   };
   struct vk_sync_signal ext_signal = {.sync = &ext_sem};

   /* 1. Intended win: mark_dirty_ex(layout_hidden=true) on a hidden-layout
    * clear keeps layout_hidden=true across multi-queue internal signal with
    * zero trailing decompresses. */
   struct hk_cmd_buffer cb;
   layout_cb_init(&f, &cb);
   assert(hk_g17p_storage_layout_hides_storage(
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL));
   assert(hk_g17p_storage_layout_hides_storage(
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
   assert(!hk_g17p_storage_layout_hides_storage(VK_IMAGE_LAYOUT_GENERAL));
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, f.img, 0, 1, 0, 1, true);
   assert(util_dynarray_num_elements(&cb.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   const struct hk_g17p_storage_dirty_entry *d = cb.g17p_storage.dirty.data;
   assert(d->image == f.img && d->layout_hidden);

   struct vk_command_buffer *cbs[1] = {&cb.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &signal,
   };
   struct hk_g17p_storage_submit_ctx ctx;
   struct vk_queue_submit *effective = NULL;
   assert(hk_g17p_storage_submit_prepare(f.m.dev, &q0, &submit, &ctx,
                                         &effective) == VK_SUCCESS);
   assert(effective == &submit);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 1);
   hk_g17p_storage_submit_retire(f.m.dev, &q0, &ctx, VK_SUCCESS, 10);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* Another queue waiting on `sem` that exposes the cleared image to GENERAL
    * before running a storage shader still gets a prep decompress. */
   struct vk_queue_submit after = {.wait_count = 1, .waits = &wait};
   layout_cb_init(&f, &cb);
   layout_barrier(&f, &cb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, LAYOUT_GENERAL,
                  ACCESS_SAMPLED);
   hk_g17p_storage_flush_dirty_compute(&cb);
   util_dynarray_clear(&f.prep);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q1, 20, &after,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(util_dynarray_num_elements(&f.prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(p_atomic_read(&f.dev_st->dirty_count) == 0);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* 2. Contrasting workload 1: GENERAL clear (layout_hidden=false) stays
    * exposed and is drained on multi-queue signal / same-queue storage read. */
   layout_cb_init(&f, &cb);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, f.img, 0, 1, 0, 1, false);
   d = cb.g17p_storage.dirty.data;
   assert(!d->layout_hidden);
   util_dynarray_clear(&f.prep);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q0, 21, NULL,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(f.prep.size == 0);
   hk_g17p_storage_dev_drain_queue_dirty(f.dev_st, &q0, &f.prep);
   assert(util_dynarray_num_elements(&f.prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* 3. Contrasting workload 2: in_meta=true or already-exposed range forces
    * layout_hidden=false even when caller requests layout_hidden=true. */
   layout_cb_init(&f, &cb);
   cb.in_meta = true;
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, f.img, 0, 1, 0, 1, true);
   d = cb.g17p_storage.dirty.data;
   assert(!d->layout_hidden);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   layout_cb_init(&f, &cb);
   layout_barrier(&f, &cb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, LAYOUT_GENERAL,
                  ACCESS_SAMPLED);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, f.img, 0, 1, 0, 1, true);
   d = cb.g17p_storage.dirty.data;
   assert(!d->layout_hidden);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* 4. Contrasting workload 3: deferred clear barrier tracking preserves
    * layout_hidden across non-exposing barriers (SHADER_READ_ONLY_OPTIMAL,
    * unrelated VkMemoryBarrier2) and clears it on GENERAL transitions even
    * when combined with a VkMemoryBarrier2 in the same VkDependencyInfo. */
   f.m.pdev.queue_family_count = 1;
   f.m.pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;
   layout_cb_init(&f, &cb);
   cb.vk.pool = &(struct vk_command_pool){.queue_family_index = 0};
   const VkClearValue zero_clear = {.color.uint32 = {0, 0, 0, 0}};
   const VkImageSubresourceRange full_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   assert(hk_defer_clear_ex(&cb, f.img, VK_IMAGE_ASPECT_COLOR_BIT, &zero_clear,
                            1, &full_range, true));
   assert(cb.state.deferred_clear_count == 1);
   assert(cb.state.deferred_clear[0].layout_hidden);

   /* Unrelated VkMemoryBarrier2 + SRV transition keep layout_hidden=true. */
   const VkMemoryBarrier2 mem_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkImageMemoryBarrier2 srv_bar = make_img_barrier(
      f.img_h, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ACCESS_SAMPLED);
   const VkDependencyInfo srv_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_bar,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &srv_bar,
   };
   assert(hk_deferred_clear_note_barrier(&cb, &srv_dep));
   assert(cb.state.deferred_clear[0].non_att_visible);
   assert(cb.state.deferred_clear[0].layout_hidden);

   /* Combined VkMemoryBarrier2 + GENERAL image transition clears
    * layout_hidden=false (no early return skipping the image barrier loop). */
   const VkImageMemoryBarrier2 gen_bar =
      make_img_barrier(f.img_h, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       LAYOUT_GENERAL, ACCESS_SAMPLED);
   const VkDependencyInfo gen_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_bar,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &gen_bar,
   };
   assert(hk_deferred_clear_note_barrier(&cb, &gen_dep));
   assert(!cb.state.deferred_clear[0].layout_hidden);

   /* Replacement clear in both directions updates layout_hidden cleanly:
    * GENERAL (false) -> TRANSFER_DST (true) -> GENERAL (false). */
   assert(hk_defer_clear_ex(&cb, f.img, VK_IMAGE_ASPECT_COLOR_BIT, &zero_clear,
                            1, &full_range, true));
   assert(cb.state.deferred_clear_count == 1);
   assert(cb.state.deferred_clear[0].layout_hidden);
   assert(hk_defer_clear_ex(&cb, f.img, VK_IMAGE_ASPECT_COLOR_BIT, &zero_clear,
                            1, &full_range, false));
   assert(cb.state.deferred_clear_count == 1);
   assert(!cb.state.deferred_clear[0].layout_hidden);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   /* 4b. Multi-mip image: barrier transitioning mip 1 to GENERAL must NOT
    * un-hide a deferred clear on mip 0; barrier on mip 0 MUST un-hide it. */
   VkImageCreateInfo mip_ci = ci;
   mip_ci.mipLevels = 2;
   VkImage mip_img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(f.device, &mip_ci, NULL, &mip_img_h) == VK_SUCCESS);
   struct hk_image *mip_img = hk_image_from_handle(mip_img_h);
   mip_img->planes[0].addr = UINT64_C(0x9f00000000);
   hk_g17p_storage_note_storage_view(f.m.dev, mip_img);
   layout_cb_init(&f, &cb);
   cb.vk.pool = &(struct vk_command_pool){.queue_family_index = 0};
   cb.state.deferred_clear_count = 1;
   cb.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = mip_img,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .base_mip_level = 0,
      .base_array_layer = 0,
      .layout_hidden = true,
   };
   VkImageMemoryBarrier2 mip1_bar =
      make_img_barrier(mip_img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       LAYOUT_GENERAL, ACCESS_SAMPLED);
   mip1_bar.subresourceRange.baseMipLevel = 1;
   mip1_bar.subresourceRange.levelCount = 1;
   const VkDependencyInfo mip1_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &mip1_bar,
   };
   assert(hk_deferred_clear_note_barrier(&cb, &mip1_dep));
   assert(cb.state.deferred_clear[0].layout_hidden);

   VkImageMemoryBarrier2 mip0_bar = mip1_bar;
   mip0_bar.subresourceRange.baseMipLevel = 0;
   const VkDependencyInfo mip0_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &mip0_bar,
   };
   assert(hk_deferred_clear_note_barrier(&cb, &mip0_dep));
   assert(!cb.state.deferred_clear[0].layout_hidden);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   hk_DestroyImage(f.device, mip_img_h, NULL);

   /* 5. External signal still drains layout_hidden=true entries. */
   layout_cb_init(&f, &cb);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, f.img, 0, 1, 0, 1, true);
   util_dynarray_clear(&f.prep);
   hk_g17p_storage_dev_apply_cmd_state_full(f.m.dev, f.dev_st, &q0, 22, NULL,
                                            &cb.g17p_storage, &f.prep, NULL);
   assert(hk_g17p_storage_submit_has_external_signal(&(struct vk_queue_submit){
      .signal_count = 1,
      .signals = &ext_signal,
   }));
   hk_g17p_storage_dev_drain_queue_dirty(f.dev_st, &q0, &f.prep);
   assert(util_dynarray_num_elements(&f.prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);

   hk_g17p_storage_queue_finish(f.m.dev, &q1);
   hk_g17p_storage_queue_finish(f.m.dev, &q0);
   layout_fixture_finish(&f);
}

static void
test_render_pack_pure_buffer_pregfx_and_contrasting(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);

   struct hk_device_memory mem = {0};
   img->planes[0].mem = &mem;
   img->planes[0].addr = 0x10000000ULL;

   struct hk_image_view iview = {0};
   vk_object_base_init(&m.dev->vk, &iview.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.level_count = 1;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   struct hk_render_pack_pass base_pass = {
      .area = {.offset = {0, 0}, .extent = {256, 256}},
      .layer_count = 1,
      .color_count = 1,
      .layout_proof = true,
      .att[0] = {
         .iview = &iview,
         .image = &img->vk,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .samples = 1,
         .whole_attachment = true,
         .g17p_storage_decomp = true,
         .g17p_uncompressed_eot = false,
      },
   };

   struct hk_cmd_buffer cb1 = {0}, cb2 = {0}, cb3 = {0};
   struct hk_cs cs1 = {0}, cs2 = {0}, cs3 = {0};
   uint8_t link_buf1[64] = {0}, link_buf2[64] = {0};
   cs1.type = cs2.type = cs3.type = HK_CS_VDM;
   cs1.stats.cmds = cs2.stats.cmds = cs3.stats.cmds = 1;
   cs1.cr.width = cs2.cr.width = cs3.cr.width = 256;
   cs1.cr.height = cs2.cr.height = cs3.cr.height = 256;
   cs1.cr.whole_attachments = cs2.cr.whole_attachments =
      cs3.cr.whole_attachments = true;
   cs1.tib.nr_samples = cs2.tib.nr_samples = cs3.tib.nr_samples = 1;
   cs1.sync.kind = cs2.sync.kind = cs3.sync.kind = HK_SYNC_GFX;

   cb1.vk.base.device = cb2.vk.base.device = cb3.vk.base.device = &m.dev->vk;
   cb1.vk.level = cb2.vk.level = cb3.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cb1.render_pack.tail = true;
   cb1.render_pack.tail_has_g17p_storage_dirty = true;
   cb1.render_pack.terminate = link_buf1;
   cb1.render_pack.tail_pass = base_pass;

   cb2.render_pack.head = true;
   cb2.render_pack.head_ended = true;
   cb2.render_pack.head_stream = &cs2;
   cb2.render_pack.tail = true;
   cb2.render_pack.tail_has_g17p_storage_dirty = true;
   cb2.render_pack.terminate = link_buf2;
   cb2.render_pack.head_pass = base_pass;
   cb2.render_pack.tail_pass = base_pass;

   cb3.render_pack.head = true;
   cb3.render_pack.head_pass = base_pass;

   /* Pure robust-index pre-graphics stream (pre=89, LIBAGX_DRAW_ROBUST_INDEX_JOBS_*):
    * zero API dispatches, pure buffer-only draw prep. */
   struct hk_cs bs_pre = {
      .type = HK_CS_CDM,
      .robust_index_only = true,
      .stats.cmds = 1,
      .stats.calls = 0,
      .sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM,
      .sync.robust_index_pre_gfx = true,
   };
   assert(hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));

   /* Verify hk_render_pack_end_cmd() classifies pure robust-index head_pre as safe. */
   list_inithead(&cb2.control_streams);
   list_addtail(&bs_pre.node, &cb2.control_streams);
   list_addtail(&cs2.node, &cb2.control_streams);
   hk_render_pack_end_cmd(&cb2);
   assert(cb2.render_pack.head);
   assert(cb2.render_pack.head_has_pregfx);
   assert(cb2.render_pack.head_pregfx_g17p_storage_safe);
   /* Restore tail flag cleared by hk_render_pack_end_cmd() (no terminate bytes). */
   cb2.render_pack.tail = true;
   cb2.render_pack.tail_has_g17p_storage_dirty = true;
   cb2.render_pack.terminate = link_buf2;

   uint16_t tail_req[HK_SYNC_NUM_KINDS] = {0};
   struct hk_render_pack_run_state run;

   /* 1. Intended win (no FS memory writes): CB1 (compressed STORAGE_BIT RT) +
    * CB2 (pure robust-index pre_gfx) PACK into one combined render pass. */
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_dirty && !run.has_g17p_storage_buf_alias);
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);
   assert(hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                        cs1.sync.kind, tail_req, NULL) == NULL);

   /* Same for pure indirect-VDM draw-prep pre_gfx. */
   struct hk_cs bs_ind = {
      .type = HK_CS_CDM,
      .stats.cmds = 1,
      .stats.calls = 0,
      .sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM,
      .sync.indirect_vdm_pre_gfx = true,
   };
   assert(hk_render_pack_pre_is_g17p_storage_safe(&bs_ind));
   assert(hk_render_pack_pre_cs_refusal(&run, &bs_ind, 0, 0, true,
                                        cs1.sync.kind, tail_req, NULL) == NULL);

   /* 2. Intended win (unordered FS SSBO / VT-feedback buffer write + optional
    * framebuffer-local attachment barrier): CB1 writes memory without ordering
    * against CB2's INDEX_INPUT/DRAW_INDIRECT -> STILL PACKS. */
   cs1.m5_shader_writes_memory = true;
   cs1.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   tail_req[util_logbase2(HK_SYNC_GFX_FRAG)] = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.writes_memory && !run.ordered);
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);
   assert(hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                        cs1.sync.kind, tail_req, NULL) == NULL);
   assert(hk_render_pack_pre_cs_refusal(&run, &bs_ind, 0, 0, true,
                                        cs1.sync.kind, tail_req, NULL) == NULL);
   tail_req[util_logbase2(HK_SYNC_GFX_FRAG)] = 0;

   /* 3. Contrasting workload 1: API compute dispatch or non-buffer / image /
    * decomp pre-graphics -> STAYS REFUSED at both boundary and pre_cs check. */
   struct hk_cs api_pre = bs_pre;
   api_pre.stats.calls = 1;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&api_pre));
   assert(hk_render_pack_pre_cs_refusal(&run, &api_pre, 0, 0, true,
                                        cs1.sync.kind, tail_req, NULL) != NULL);

   struct hk_cs img_pre = {
      .type = HK_CS_CDM,
      .stats.cmds = 1,
      .stats.calls = 0,
      .sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM,
   };
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&img_pre));
   const char *why = hk_render_pack_pre_cs_refusal(&run, &img_pre, 0, 0, true,
                                                   cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);

   /* hk_render_pack_end_cmd() on promoted/non-buffer pre_gfx clears safe bit. */
   bs_pre.sync.robust_index_pre_gfx = false;
   cb2.render_pack.head = true;
   cb2.render_pack.head_ended = true;
   cb2.render_pack.head_stream = &cs2;
   hk_render_pack_end_cmd(&cb2);
   assert(cb2.render_pack.head_has_pregfx &&
          !cb2.render_pack.head_pregfx_g17p_storage_safe);
   why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);

   /* g17p_storage_no_merge / brl_transition / as_build / calls_stream /
    * gen1_native_* also disqualify pre_gfx. */
   bs_pre.sync.robust_index_pre_gfx = true;
   bs_pre.g17p_storage_no_merge = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.g17p_storage_no_merge = false;
   bs_pre.sync.brl_transition = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.sync.brl_transition = false;
   bs_pre.as_build = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.as_build = false;
   bs_pre.calls_stream = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.calls_stream = false;
   bs_pre.gen1_native_rq = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.gen1_native_rq = false;
   bs_pre.gen1_native_fragment_rq = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.gen1_native_fragment_rq = false;
   bs_pre.gen1_native_vertex_rq = true;
   assert(!hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));
   bs_pre.gen1_native_vertex_rq = false;
   assert(hk_render_pack_pre_is_g17p_storage_safe(&bs_pre));

   /* Merging a non-pure side CDM stream clears robust_index/indirect_vdm flags. */
   {
      struct hk_cs dst_cdm = {
         .cmd = &cb2,
         .type = HK_CS_CDM,
         .robust_index_only = true,
         .sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM,
         .sync.robust_index_pre_gfx = true,
         .sync.indirect_vdm_pre_gfx = true,
      };
      struct hk_cs side_cdm = {
         .cmd = &cb2,
         .type = HK_CS_CDM,
      };
      uint8_t dst_buf[64] = {0}, side_buf[64] = {0};
      dst_cdm.start = dst_cdm.current = dst_buf;
      dst_cdm.end = dst_buf + sizeof(dst_buf);
      side_cdm.start = side_cdm.current = side_buf;
      side_cdm.end = side_buf + sizeof(side_buf);
      assert(hk_cs_merge_cdm(&dst_cdm, &side_cdm));
      assert(!dst_cdm.robust_index_only && !dst_cdm.sync.robust_index_pre_gfx &&
             !dst_cdm.sync.indirect_vdm_pre_gfx);
      assert(!hk_render_pack_pre_is_g17p_storage_safe(&dst_cdm));
   }

   /* Re-classify CB2 via hk_render_pack_end_cmd() after restoring safe flag. */
   cb2.render_pack.head = true;
   cb2.render_pack.head_ended = true;
   cb2.render_pack.head_stream = &cs2;
   hk_render_pack_end_cmd(&cb2);
   assert(cb2.render_pack.head_has_pregfx &&
          cb2.render_pack.head_pregfx_g17p_storage_safe);
   cb2.render_pack.tail = true;
   cb2.render_pack.tail_has_g17p_storage_dirty = true;
   cb2.render_pack.terminate = link_buf2;

   /* 4. Contrasting workload 2: compressed STORAGE_BIT RT aliases buffer memory
    * (including late vkBindBufferMemory after CB1 recording) -> STAYS REFUSED. */
   p_atomic_set(&mem.has_buffer_binding, 1);
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_dirty && run.has_g17p_storage_buf_alias);
   why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);

   /* Also refused on alias_import, alias_fd, export_handle_types, and sparse. */
   p_atomic_set(&mem.has_buffer_binding, 0);
   mem.alias_import = true;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_buf_alias);
   why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);
   mem.alias_import = false;

   mem.alias_fd = true;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_buf_alias);
   mem.alias_fd = false;

   mem.vk.export_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_buf_alias);
   mem.vk.export_handle_types = 0;

   img->planes[0].mem = NULL;
   img->vk.create_flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   assert(hk_g17p_storage_image_may_alias_buffer(img));
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_buf_alias);
   img->vk.create_flags &= ~VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   img->planes[0].mem = &mem;

   /* Also refused when a buffer-aliased image sits only in cmd->g17p_storage.dirty
    * or dormant_dirty (not in tail_pass). */
   {
      struct hk_device_memory alias_mem = {0};
      p_atomic_set(&alias_mem.has_buffer_binding, 1);
      struct hk_image other_img = {0};
      other_img.planes[0].mem = &alias_mem;
      struct hk_g17p_storage_dirty_entry de = {.image = &other_img};

      hk_g17p_storage_cmd_init(&cb1.g17p_storage);
      util_dynarray_append_typed(&cb1.g17p_storage.dirty,
                                 struct hk_g17p_storage_dirty_entry, de);
      hk_render_pack_run_start(&run, &cb1, &cs1);
      assert(run.has_g17p_storage_buf_alias);
      util_dynarray_clear(&cb1.g17p_storage.dirty);

      util_dynarray_append_typed(&cb1.g17p_storage.dormant_dirty,
                                 struct hk_g17p_storage_dirty_entry, de);
      hk_render_pack_run_start(&run, &cb1, &cs1);
      assert(run.has_g17p_storage_buf_alias);
      hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   }

   /* Clean CB1 -> CB2 join propagates buf_alias live check into CB3
    * (with CB3 classified via hk_render_pack_end_cmd(), not hand-set). */
   struct hk_cs bs_pre3 = bs_pre;
   list_inithead(&cb3.control_streams);
   list_addtail(&bs_pre3.node, &cb3.control_streams);
   list_addtail(&cs3.node, &cb3.control_streams);
   cb3.render_pack.head = true;
   cb3.render_pack.head_ended = true;
   cb3.render_pack.head_stream = &cs3;
   hk_render_pack_end_cmd(&cb3);
   assert(cb3.render_pack.head && cb3.render_pack.head_has_pregfx &&
          cb3.render_pack.head_pregfx_g17p_storage_safe);

   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(!run.has_g17p_storage_buf_alias);
   p_atomic_set(&mem.has_buffer_binding, 1);
   hk_render_pack_run_join(&run, &cb1, &cb2, &cs2);
   assert(run.has_g17p_storage_buf_alias);
   why = hk_render_pack_boundary(&run, &cb2, &cb3, &cs3, &cs1);
   assert(why && strcmp(why, "g17p storage pre-graphics") == 0);
   p_atomic_set(&mem.has_buffer_binding, 0);

   /* 5. Contrasting workload 3: GPU-generated index / indirect buffer with
    * barrier FRAGMENT_SHADER/SHADER_WRITE -> INDEX_INPUT | DRAW_INDIRECT. */
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.writes_memory && !run.has_g17p_storage_buf_alias);

   /* (a) Narrowed INDEX_INPUT/INDEX_READ tail barrier (HK_SYNC_GFX_VTX_VB). */
   tail_req[util_logbase2(HK_SYNC_GFX_VTX_VB)] = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "pre-graphics ordered after render") == 0);
   tail_req[util_logbase2(HK_SYNC_GFX_VTX_VB)] = 0;

   /* (b) DRAW_INDIRECT tail barrier (HK_SYNC_GFX). */
   tail_req[util_logbase2(HK_SYNC_GFX)] = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "pre-graphics ordered after render") == 0);
   tail_req[util_logbase2(HK_SYNC_GFX)] = 0;

   /* (c) Head barrier on CB2 recording VDM prior dep (SHADER_WRITE -> INDEX_INPUT
    * and execution-only FRAGMENT_SHADER -> INDEX_INPUT). */
   bs_pre.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX_MEM;
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "pre-graphics depends on render") == 0);
   bs_pre.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "pre-graphics depends on render") == 0);
   bs_pre.sync.dep[HK_SYNC_VDM].prior = 0;

   /* (d) Ordered boundary (tail_dep / head_dep = HK_M5_MERGE_DEP_ORDERED) with
    * writes_memory refuses both boundary and pre_cs check. */
   cb1.render_pack.tail_dep = HK_M5_MERGE_DEP_ORDERED;
   why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(why && strcmp(why, "ordered, writes memory") == 0);
   cb1.render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   run.ordered = true;
   why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                       cs1.sync.kind, tail_req, NULL);
   assert(why && strcmp(why, "pre-graphics after memory write") == 0);

   img->planes[0].mem = NULL;
   hk_DestroyImage(device, img_h, NULL);
   mock_device_finish(&m);
}

static void
test_deferred_clear_retain_g17p_storage_and_barrier_init(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_a_h = VK_NULL_HANDLE, img_b_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_a_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_b_h) == VK_SUCCESS);
   struct hk_image *img_a = hk_image_from_handle(img_a_h);
   struct hk_image *img_b = hk_image_from_handle(img_b_h);

   struct hk_device_memory local_mem = {0};
   img_a->planes[0].mem = &local_mem;
   img_a->planes[0].addr = UINT64_C(0x9a00000000);
   img_a->va_bind_tracked = true;
   img_a->has_va_alias = 0;
   img_b->planes[0].mem = &local_mem;
   img_b->planes[0].addr = UINT64_C(0x9b00000000);
   img_b->va_bind_tracked = true;
   img_b->has_va_alias = 0;

   hk_g17p_storage_note_storage_view(m.dev, img_a);
   hk_g17p_storage_note_storage_view(m.dev, img_b);

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_cs fake_vdm = { .type = HK_CS_VDM };

   /* 1. Kept-VDM deferred clear in strict attachment-only + layout_hidden state
    * on a non-aliased g17p_storage_decomp image MUST NOT trigger a flush inside
    * hk_g17p_storage_flush_dirty_compute() (observable via deferred_clear_hold
    * remaining true and deferred_clear_count staying 1). */
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = &fake_vdm,
      .from_gfx = true,
      .layout_hidden = true,
      .att_layout_only = true,
   };
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.state.deferred_clear_hold);
   assert(cmd.state.deferred_clear_count == 1);

   /* Exposed (!layout_hidden), aliased (has_va_alias=1), or non-VDM entry MUST
    * still trigger the flush path (clearing deferred_clear_hold). */
   cmd.state.deferred_clear[0].layout_hidden = false;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   cmd.state.deferred_clear[0].layout_hidden = true;

   img_a->has_va_alias = 1;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   img_a->has_va_alias = 0;

   cmd.state.deferred_clear[0].vdm_cs = NULL;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   cmd.state.deferred_clear[0].vdm_cs = &fake_vdm;

   /* 2. brl_discard_init_prepare() retains disjoint kept-VDM att_layout_only
    * deferred clear on img_a when img_b needs a metadata reset, while flushing
    * when img_a itself is transitioned or barrier_buf_alias_flush triggers! */
   cmd.state.deferred_clear_flushing = false;
   cmd.state.deferred_clear[0].carried_across_draw = true;
   VkImageMemoryBarrier2 bar_b = make_img_barrier(
      img_b_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_b,
   };
   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep_b, 0, &dst_kinds));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == img_a);
   util_dynarray_clear(&cmd.g17p_storage.barrier_ops);

   /* Transitioning img_a itself flushes img_a's deferred clear (leaving its
    * carried_across_draw kept VDM in place and dropping it from deferred_clear). */
   VkImageMemoryBarrier2 bar_a = make_img_barrier(
      img_a_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_a = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_a,
   };
   assert(brl_discard_init_prepare(&cmd, &dep_a, 0, &dst_kinds));
   assert(cmd.state.deferred_clear_count == 0);
   util_dynarray_clear(&cmd.g17p_storage.barrier_ops);

   img_a->planes[0].mem = NULL;
   img_b->planes[0].mem = NULL;
   hk_DestroyImage(device, img_a_h, NULL);
   hk_DestroyImage(device, img_b_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_deferred_clear_retain_non_att_visible_g17p_storage(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_a_h = VK_NULL_HANDLE, img_b_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_a_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_b_h) == VK_SUCCESS);
   struct hk_image *img_a = hk_image_from_handle(img_a_h);
   struct hk_image *img_b = hk_image_from_handle(img_b_h);

   struct hk_device_memory local_mem = {0};
   img_a->planes[0].mem = &local_mem;
   img_a->planes[0].addr = UINT64_C(0x9a00000000);
   img_a->va_bind_tracked = true;
   img_a->has_va_alias = 0;
   img_b->planes[0].mem = &local_mem;
   img_b->planes[0].addr = UINT64_C(0x9b00000000);
   img_b->va_bind_tracked = true;
   img_b->has_va_alias = 0;

   hk_g17p_storage_note_storage_view(m.dev, img_a);
   hk_g17p_storage_note_storage_view(m.dev, img_b);
   /* Mirror adaptive uncompressed demotion, where a premature flush skips
    * fast-clear and falls back to LIBAGX_FILL_UINT4. */
   __atomic_store_n(&img_a->g17p_storage_demoted, 1u, __ATOMIC_RELEASE);

   const uint64_t bloom_a = hk_image_att_bloom(&img_a->vk);
   const uint64_t bloom_c = hk_sync_image_bloom(UINT64_C(0x9c00000000));
   assert(bloom_a && bloom_a != UINT64_MAX);
   assert(bloom_c && (bloom_a & bloom_c) == 0);

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_cs fake_vdm = { .type = HK_CS_VDM };

   /* 1. Demoted g17p_storage_decomp RT transitioned to SHADER_READ_ONLY_OPTIMAL
    * (att_layout_only=false, non_att_visible=true, layout_hidden=true) stays
    * retained across hk_g17p_storage_flush_dirty_compute() when the active
    * compute dispatch bloom is provably disjoint. */
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = img_a,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = &fake_vdm,
      .from_gfx = true,
      .layout_hidden = true,
      .att_layout_only = false,
      .non_att_visible = true,
   };
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;

   cmd.state.deferred_clear_compute_bloom = bloom_c;
   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.state.deferred_clear_hold);
   assert(cmd.state.deferred_clear_count == 1);

   /* Fail-closed controls: invalid bloom, bloom hit, UINT64_MAX bloom,
    * exposed GENERAL layout, buffer VA alias, and ALIAS_BIT MUST all trigger
    * the flush path. */
   cmd.state.deferred_clear_compute_bloom_valid = false;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_compute_bloom_valid = true;
   cmd.state.deferred_clear_compute_bloom = bloom_a;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_compute_bloom = UINT64_MAX;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_compute_bloom = bloom_c;
   cmd.state.deferred_clear[0].layout_hidden = false;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   cmd.state.deferred_clear[0].layout_hidden = true;

   img_a->has_buf_va_alias = 1;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   img_a->has_buf_va_alias = 0;

   img_a->vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);
   img_a->vk.create_flags &= ~VK_IMAGE_CREATE_ALIAS_BIT;

   cmd.state.deferred_clear_compute_bloom_valid = false;

   /* 2. brl_discard_init_prepare() retains non_att_visible + layout_hidden
    * kept-VDM clear on img_a across an unrelated img_b transition, while
    * flushing when img_a itself is transitioned. */
   cmd.state.deferred_clear_flushing = false;
   cmd.state.deferred_clear[0].carried_across_draw = true;
   VkImageMemoryBarrier2 bar_b = make_img_barrier(
      img_b_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_b,
   };
   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep_b, 0, &dst_kinds));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == img_a);
   util_dynarray_clear(&cmd.g17p_storage.barrier_ops);

   VkImageMemoryBarrier2 bar_a = make_img_barrier(
      img_a_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_a = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_a,
   };
   assert(brl_discard_init_prepare(&cmd, &dep_a, 0, &dst_kinds));
   assert(cmd.state.deferred_clear_count == 0);
   util_dynarray_clear(&cmd.g17p_storage.barrier_ops);

   img_a->planes[0].mem = NULL;
   img_b->planes[0].mem = NULL;
   hk_DestroyImage(device, img_a_h, NULL);
   hk_DestroyImage(device, img_b_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_va_alias_safety(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);

   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   VkImage imgC_h = VK_NULL_HANDLE, imgD_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgC_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgD_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   struct hk_image *imgC = hk_image_from_handle(imgC_h);
   struct hk_image *imgD = hk_image_from_handle(imgD_h);
   assert(imgA->g17p_storage_decomp && imgA->planes[0].layout.compressed);
   assert(imgB->g17p_storage_decomp && imgB->planes[0].layout.compressed);

   /* Give overlapping VA ranges to (imgA, imgB) and (imgC, imgD). */
   struct hk_device_memory mem_ab = {0};
   imgA->planes[0].addr = UINT64_C(0x5000000000);
   imgA->planes[0].mem = &mem_ab;
   imgB->planes[0].addr = UINT64_C(0x5000000000);
   imgB->planes[0].mem = &mem_ab;

   struct hk_device_memory mem_cd = {0};
   imgC->planes[0].addr = UINT64_C(0x6000000000);
   imgC->planes[0].mem = &mem_cd;
   imgD->planes[0].addr = UINT64_C(0x6000000000);
   imgD->planes[0].mem = &mem_cd;

   /* 1. Non-aliased ALIAS_BIT bind stays zero-overhead dormant. */
   const uint32_t views_before = p_atomic_read(&dev_st->stats.storage_views);
   hk_g17p_storage_note_image_bind(m.dev, &mem_ab, imgA, 0,
                                   imgA->planes[0].layout.size_B);
   assert(__atomic_load_n(&imgA->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) ==
          0);
   assert(__atomic_load_n(&imgA->g17p_storage_view_created, __ATOMIC_ACQUIRE) ==
          0);

   /* Render imgA compressed while dormant -> lands in dev_st->dormant. */
   struct hk_cmd_buffer cb1 = {0};
   cb1.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb1.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb1, imgA, 0, 1, 0, 1, true);
   assert(util_dynarray_num_elements(&cb1.g17p_storage.dormant_dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(util_dynarray_num_elements(&cb1.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 0);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(prep.size == 0);

   /* 2. Late overlapping alias bind of imgB on mem_ab promotes BOTH imgA and
    * imgB out of dormant without inflating stats.storage_views, and moves
    * imgA from dev_st->dormant to dev_st->dirty. */
   hk_g17p_storage_note_image_bind(m.dev, &mem_ab, imgB, 0,
                                   imgB->planes[0].layout.size_B);
   assert(__atomic_load_n(&imgA->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) ==
          1);
   assert(__atomic_load_n(&imgB->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) ==
          1);
   assert(__atomic_load_n(&imgA->g17p_storage_view_created, __ATOMIC_ACQUIRE) ==
          2);
   assert(__atomic_load_n(&imgB->g17p_storage_view_created, __ATOMIC_ACQUIRE) ==
          2);
   assert(p_atomic_read(&dev_st->stats.storage_views) == views_before);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   /* Cross-CB storage shader after no-init VkMemoryBarrier2 (no UNDEFINED, no
    * image barrier) MUST decompress imgA in prep even though imgA was rendered
    * with layout_hidden=true and never had its own STORAGE_BIT VkImageView. */
   struct hk_cmd_buffer cb_storage = {0};
   cb_storage.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_storage.g17p_storage);
   cb_storage.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_storage.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == imgA);
      assert(!pe->reset_only);
   }
   util_dynarray_clear(&prep);

   /* 3. Same-CB: render imgA compressed (layout_hidden=true) -> needs_flush is
    * immediately true because has_va_alias overrides layout_hidden. While imgB
    * is cmd_clean and demoted with same-device tracking, uncompressed write is
    * allowed; once imgA renders compressed, imgB is evicted from cmd->clean
    * and rejects should_write_uncompressed() + requires BAR_DECOMPRESS. */
   hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
   p_atomic_set(&imgB->g17p_storage_demoted, 1);
   hk_g17p_storage_cmd_mark_clean(&cb1, imgB, 0, 1, 0, 1);
   assert(hk_g17p_storage_cmd_is_clean(&cb1.g17p_storage, imgB, 0, 1, 0, 1));
   assert(hk_g17p_storage_should_write_uncompressed(&cb1, imgB, 0, 1, 0, 1));
   hk_g17p_storage_cmd_mark_dirty_ex(&cb1, imgA, 0, 1, 0, 1, true);
   assert(hk_g17p_storage_cmd_needs_flush(&cb1.g17p_storage));
   assert(!hk_g17p_storage_cmd_is_clean(&cb1.g17p_storage, imgB, 0, 1, 0, 1));
   assert(!hk_g17p_storage_should_write_uncompressed(&cb1, imgB, 0, 1, 0, 1));
   VkImageMemoryBarrier2 b_uav_b = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, imgB, &b_uav_b, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   /* 4. Mid-CB and pre-submit dormant promotion when alias imgD binds AFTER
    * imgC was rendered compressed while dormant. */
   hk_g17p_storage_note_image_bind(m.dev, &mem_cd, imgC, 0,
                                   imgC->planes[0].layout.size_B);
   struct hk_cmd_buffer cb_mid = {0};
   cb_mid.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_mid.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb_mid, imgC, 0, 1, 0, 1, true);
   assert(!hk_g17p_storage_cmd_has_pending_dirty(&cb_mid));

   /* Record a second CB with a pre-submit dormant_intra_cb entry on imgC. */
   struct hk_cmd_buffer cb_intra = {0};
   cb_intra.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_intra.g17p_storage);
   struct hk_cs fake_cs = {0};
   list_inithead(&cb_intra.control_streams);
   list_addtail(&fake_cs.node, &cb_intra.control_streams);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb_intra, imgC, 0, 1, 0, 1, true);
   /* Trigger dormant_intra_cb recording before imgD binds. */
   hk_g17p_storage_flush_dirty_compute(&cb_intra);
   assert(util_dynarray_num_elements(
             &cb_intra.g17p_storage.dormant_intra_cb,
             struct hk_g17p_storage_intra_cb_entry) == 1);

   /* Now bind VA-alias imgD on mem_cd! */
   hk_g17p_storage_note_image_bind(m.dev, &mem_cd, imgD, 0,
                                   imgD->planes[0].layout.size_B);
   assert(hk_g17p_storage_cmd_has_pending_dirty(&cb_mid));

   struct util_dynarray intra_out = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 0, NULL,
                                            &cb_intra.g17p_storage, &prep,
                                            &intra_out);
   assert(util_dynarray_num_elements(
             &intra_out, struct hk_g17p_storage_intra_cb_entry) == 1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic = intra_out.data;
      assert(ic->entry.image == imgC);
      assert(ic->after_cs == &fake_cs);
      assert(!ic->entry.reset_only);
   }
   util_dynarray_clear(&prep);
   util_dynarray_fini(&intra_out);

   /* 5. Pre-recorded uncomp_writes on imgE (recorded while demoted & unaliased)
    * followed by VA-alias imgF binding and rendering compressed -> submitting
    * cb_uncomp MUST pop full decompress of imgF into prep! */
   VkImage imgE_h = VK_NULL_HANDLE, imgF_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgE_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgF_h) == VK_SUCCESS);
   struct hk_image *imgE = hk_image_from_handle(imgE_h);
   struct hk_image *imgF = hk_image_from_handle(imgF_h);
   struct hk_device_memory mem_ef = {0};
   imgE->planes[0].addr = UINT64_C(0x7000000000);
   imgE->planes[0].mem = &mem_ef;
   imgF->planes[0].addr = UINT64_C(0x7000000000);
   imgF->planes[0].mem = &mem_ef;
   hk_g17p_storage_note_image_bind(m.dev, &mem_ef, imgE, 0,
                                   imgE->planes[0].layout.size_B);
   hk_g17p_storage_note_storage_view(m.dev, imgE);
   p_atomic_set(&imgE->g17p_storage_demoted, 1);
   __atomic_store_n(&imgE->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);

   struct hk_cmd_buffer cb_uncomp = {0};
   cb_uncomp.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_uncomp.g17p_storage);
   assert(hk_g17p_storage_should_write_uncompressed(&cb_uncomp, imgE, 0, 1, 0,
                                                    1));

   /* Bind imgF to same VA and render imgF compressed in a prior CB. */
   hk_g17p_storage_note_image_bind(m.dev, &mem_ef, imgF, 0,
                                   imgF->planes[0].layout.size_B);
   struct hk_cmd_buffer cb_alias_render = {0};
   cb_alias_render.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_alias_render.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb_alias_render, imgF, 0, 1, 0, 1, true);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_alias_render.g17p_storage,
                                       &prep);
   assert(prep.size == 0);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_uncomp.g17p_storage, &prep);
   bool found_imgF_full = false;
   util_dynarray_foreach(&prep, struct hk_g17p_storage_dirty_entry, pe) {
      if (pe->image == imgF && !pe->reset_only)
         found_imgF_full = true;
   }
   assert(found_imgF_full);
   util_dynarray_clear(&prep);

   /* 6. Imported / exported memory promotes ALIAS_BIT image out of dormant. */
   VkImage imgG_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgG_h) == VK_SUCCESS);
   struct hk_image *imgG = hk_image_from_handle(imgG_h);
   struct hk_device_memory mem_g = {.alias_import = true};
   imgG->planes[0].addr = UINT64_C(0x8000000000);
   imgG->planes[0].mem = &mem_g;
   hk_g17p_storage_note_image_bind(m.dev, &mem_g, imgG, 0,
                                   imgG->planes[0].layout.size_B);
   assert(__atomic_load_n(&imgG->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) ==
          1);
   assert(__atomic_load_n(&imgG->g17p_storage_view_created, __ATOMIC_ACQUIRE) ==
          2);

   hk_g17p_storage_dev_forget_memory(m.dev, &mem_ab);
   hk_g17p_storage_dev_forget_memory(m.dev, &mem_cd);
   hk_g17p_storage_dev_forget_memory(m.dev, &mem_ef);
   hk_g17p_storage_dev_forget_memory(m.dev, &mem_g);
   imgA->planes[0].mem = NULL;
   imgB->planes[0].mem = NULL;
   imgC->planes[0].mem = NULL;
   imgD->planes[0].mem = NULL;
   imgE->planes[0].mem = NULL;
   imgF->planes[0].mem = NULL;
   imgG->planes[0].mem = NULL;
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_DestroyImage(device, imgC_h, NULL);
   hk_DestroyImage(device, imgD_h, NULL);
   hk_DestroyImage(device, imgE_h, NULL);
   hk_DestroyImage(device, imgF_h, NULL);
   hk_DestroyImage(device, imgG_h, NULL);
   hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_storage.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_mid.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_intra.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_uncomp.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_alias_render.g17p_storage);
   util_dynarray_fini(&prep);
   mock_device_finish(&m);
}

static void
test_non_demoted_clean_barrier_elision_and_submit_guard(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   struct hk_queue q0 = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);

   struct hk_device_memory mem_a = {0};
   struct hk_device_memory mem_b = {0};
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x9100000000);
   imgA->planes[0].mem = &mem_a;
   imgB->planes[0].addr = UINT64_C(0x9200000000);
   imgB->planes[0].mem = &mem_b;

   /* Register storage views and decompress imgA ONCE -> uncomp_mips == 1,
    * demoted == 0 (below threshold=2), dev_dirty == 0. */
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);
   hk_g17p_storage_note_decompress(m.dev, imgA, 0, 1, 0, 1);
   assert(p_atomic_read(&imgA->g17p_storage_demoted) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(__atomic_load_n(&imgA->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);

   struct hk_cmd_buffer cb = {0};
   cb.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb.g17p_storage);

   VkImageMemoryBarrier2 b_gen = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

   /* 1. While view_created == 1 (mid-promotion), classify stays conservative. */
   bool acq = false;
   __atomic_store_n(&imgA->g17p_storage_view_created, 1u, __ATOMIC_RELEASE);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgA, &b_gen, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgA, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);
   __atomic_store_n(&imgA->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);

   /* 2. Once view_created == 2, non-demoted clean uncompressed imgA elides
    * BOTH redundant GENERAL decompresses and redundant UNDEFINED resets! */
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgA, &b_gen, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgA, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);

   /* Non-GENERAL transitions (e.g. RTV->SRV with MEMORY_READ_BIT) must NEVER
    * record into uncomp_writes even when skipped by classify_barrier(). */
   VkImageMemoryBarrier2 b_srv = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_2_MEMORY_READ_BIT);
   hk_g17p_storage_cmd_note_skipped_barrier(&cb, imgA, &b_srv, 0);
   assert(cb.g17p_storage.uncomp_writes.size == 0);

   /* Record skipped GENERAL decompress guard -> reset_only MUST be false! */
   hk_g17p_storage_cmd_note_skipped_barrier(&cb, imgA, &b_gen, 0);
   assert(util_dynarray_num_elements(&cb.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *uw = cb.g17p_storage.uncomp_writes.data;
      assert(uw->image == imgA);
      assert(!uw->reset_only);
   }

   /* Clean unrelated imgB AFTER imgA's skipped barrier MUST still join
    * clean_before_storage, while cleaning imgA itself must NOT hoist. */
   hk_g17p_storage_cmd_mark_clean(&cb, imgB, 0, 1, 0, 1);
   assert(util_dynarray_num_elements(&cb.g17p_storage.clean_before_storage,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   hk_g17p_storage_cmd_mark_clean(&cb, imgA, 0, 1, 0, 1);
   assert(util_dynarray_num_elements(&cb.g17p_storage.clean_before_storage,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   /* 3. Zero-overhead fast path at submit when imgA stays clean & uncomp_safe. */
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   hk_g17p_storage_cmd_note_skipped_barrier(&cb, imgA, &b_gen, 0);
   struct vk_command_buffer *cbs[1] = { &cb.vk };
   struct vk_queue_submit sub = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub, &sctx, &eff) ==
          VK_SUCCESS);
   assert(eff == &sub);
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 1);

   /* 4. If a parallel/prior CB dirties imgA compressed before submit, Step 3
    * MUST pop a FULL decompress (!reset_only) ahead of cb! */
   struct hk_cmd_buffer cb_dirty = {0};
   cb_dirty.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_dirty.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb_dirty, imgA, 0, 1, 0, 1, true);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_dirty.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);
   assert(__atomic_load_n(&imgA->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == imgA);
      assert(!pe->reset_only);
   }
   util_dynarray_clear(&prep);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(__atomic_load_n(&imgA->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);

   /* 5. Late buffer bind invalidates uncomp_safe while dev_st->dirty is empty:
    * Step 3a MUST emit a FULL decompress (!reset_only) for skipped GENERAL
    * (never a destructive reset_only), and MUST NOT be fooled by a pre-existing
    * reset_only entry in prep_out! */
   p_atomic_set(&mem_a.has_buffer_binding, 1);
   {
      struct hk_g17p_storage_dirty_entry bogus_reset = {
         .image = imgA,
         .mip_count = 1,
         .layer_count = 1,
         .reset_only = true,
      };
      util_dynarray_append_typed(&prep, struct hk_g17p_storage_dirty_entry,
                                 bogus_reset);
   }
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == imgA);
      assert(!pe->reset_only);
   }
   util_dynarray_clear(&prep);

   /* Meanwhile a skipped UNDEFINED barrier alone still emits reset_only in
    * Step 3a when dev_st->dirty is empty and uncomp_safe was lost. */
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   hk_g17p_storage_cmd_note_skipped_barrier(&cb, imgA, &b_undef, 0);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == imgA);
      assert(pe->reset_only);
   }
   util_dynarray_clear(&prep);
   p_atomic_set(&mem_a.has_buffer_binding, 0);

   /* 6. Mid-CB compressed render in the same CB still requires BAR_DECOMPRESS
    * on a following GENERAL barrier even though uncomp_mips == 1 on device. */
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb, imgA, 0, 1, 0, 1);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgA, &b_gen, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   imgA->planes[0].mem = NULL;
   imgB->planes[0].mem = NULL;
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_dirty.g17p_storage);
   util_dynarray_fini(&prep);
   mock_device_finish(&m);
}

static void
test_layered_array_per_layer_uncomp_tracking(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   ci.arrayLayers = 6;
   ci.mipLevels = 1;
   VkImage img_h = VK_NULL_HANDLE, alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *alias_img = hk_image_from_handle(alias_h);
   assert(img->g17p_storage_decomp && img->planes[0].layout.compressed);

   hk_g17p_storage_note_storage_view(m.dev, img);
   struct hk_cmd_buffer cb = {0};
   cb.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb.g17p_storage);

   /* 1. Decompress layer 2 alone: per-layer mask marks bit 2 without requiring
    * all 6 layers at once. Layer 2 skips GENERAL decompress; layer 3 and the
    * whole 6-layer range still require BAR_DECOMPRESS. */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 2, 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_layers_m0,
                          __ATOMIC_ACQUIRE) == BITFIELD64_BIT(2));
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   VkImageMemoryBarrier2 b_l2 = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_l2.subresourceRange.baseArrayLayer = 2;
   b_l2.subresourceRange.layerCount = 1;
   VkImageMemoryBarrier2 b_l3 = b_l2;
   b_l3.subresourceRange.baseArrayLayer = 3;
   VkImageMemoryBarrier2 b_all = b_l2;
   b_all.subresourceRange.baseArrayLayer = 0;
   b_all.subresourceRange.layerCount = 6;

   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_l2, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_l3, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_all, 0,
                                           &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   /* 2. Once demoted, layer 2 writes uncompressed while layer 3 stays
    * compressed until layer 3 itself is decompressed! */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 2, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 2, 1));
   assert(!hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 3, 1));
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);

   /* 3. Decompress remaining layers 0, 1, 3, 4, 5 one by one -> full bitmask
    * 0x3f ALSO sets bit 0 of uncomp_mips, and whole-array barrier is NONE. */
   for (uint32_t l = 0; l < 6; ++l) {
      if (l != 2)
         hk_g17p_storage_note_decompress(m.dev, img, 0, 1, l, 1);
   }
   assert(__atomic_load_n(&img->g17p_storage_uncomp_layers_m0,
                          __ATOMIC_ACQUIRE) == 0x3full);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1u);
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_all, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);

   /* 4. Dirtying layer 1 compressed clears ONLY layer 1 in uncomp_layers_m0
    * (plus uncomp_mips bit 0), preserving sibling layers 0, 2, 3, 4, 5! */
   struct hk_cmd_buffer cb_dirty = {0};
   cb_dirty.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_dirty.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb_dirty, img, 0, 1, 1, 1);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_dirty.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_layers_m0,
                          __ATOMIC_ACQUIRE) == (0x3full & ~BITFIELD64_BIT(1)));
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0u);
   assert(!hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 1, 1));
   assert(hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 2, 1));
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);

   /* 5. Overlapping VA-alias bind clears BOTH uncomp_mips and
    * uncomp_layers_m0 to 0. */
   struct hk_device_memory mem = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem, alias_img, 0, 4096);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0u);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_layers_m0,
                          __ATOMIC_ACQUIRE) == 0ull);
   assert(!hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 2, 1));

   hk_g17p_storage_dev_forget_memory(m.dev, &mem);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, alias_h, NULL);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_dirty.g17p_storage);
   util_dynarray_fini(&prep);
   mock_device_finish(&m);
}

static void
test_exact_buffer_va_alias_narrowing(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);

   /* 1. Disjoint VkBuffer + g17p_storage_decomp VkImage on the same
    * VkDeviceMemory slab (both bind orders: image-first and buffer-first). */
   for (unsigned order = 0; order < 2; ++order) {
      struct hk_device_memory mem = {0};
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      const uint64_t img_sz = img->planes[0].layout.size_B;
      assert(img_sz > 0);
      img->planes[0].mem = &mem;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xa100000000);

      struct hk_buffer buf = {0};
      buf.vk.size = 65536;
      buf.vk.usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_2_TRANSFER_DST_BIT;
      const uint64_t buf_off = align64(img_sz, 65536);

      if (order == 0) {
         hk_sync_note_image_bind(m.dev, img, &mem);
         hk_sync_note_buffer_bind(m.dev, &mem, buf.vk.usage);
         hk_sync_note_buffer_va_bind(m.dev, &buf, &mem, buf_off);
      } else {
         hk_sync_note_buffer_bind(m.dev, &mem, buf.vk.usage);
         hk_sync_note_buffer_va_bind(m.dev, &buf, &mem, buf_off);
         hk_sync_note_image_bind(m.dev, img, &mem);
      }

      assert(p_atomic_read(&mem.has_buffer_binding) == 1);
      assert(img->va_bind_tracked);
      assert(__atomic_load_n(&img->has_va_alias, __ATOMIC_ACQUIRE) == 0);
      assert(__atomic_load_n(&img->has_buf_va_alias, __ATOMIC_ACQUIRE) == 0);
      assert(!hk_g17p_storage_image_may_alias_buffer(img));

      /* Prong 2 demotion, layout-hiding, and VkMemoryBarrier2 all stay on the
       * fast path despite mem.has_buffer_binding == 1. */
      hk_g17p_storage_note_storage_view(m.dev, img);
      hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
      hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
      assert(p_atomic_read(&img->g17p_storage_demoted) == 1);

      struct hk_cmd_buffer cmd = {0};
      cmd.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cmd.g17p_storage);
      assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

      bool acq = false;
      VkImageMemoryBarrier2 b_uav = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                              &acq) == HK_G17P_STORAGE_BAR_NONE);

      hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cmd, img, 0, 1, 0, 1, true);
      assert(!hk_g17p_storage_cmd_needs_flush(&cmd.g17p_storage));
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      assert(!hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep));

      /* External/imported flags still override va_bind_tracked. */
      mem.alias_import = true;
      assert(hk_g17p_storage_image_may_alias_buffer(img));
      mem.alias_import = false;
      mem.alias_fd = true;
      assert(hk_g17p_storage_image_may_alias_buffer(img));
      mem.alias_fd = false;
      mem.vk.export_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      assert(hk_g17p_storage_image_may_alias_buffer(img));
      mem.vk.export_handle_types = 0;
      assert(!hk_g17p_storage_image_may_alias_buffer(img));

      hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
      hk_sync_note_buffer_destroy(m.dev, &buf);
      hk_DestroyImage(device, img_h, NULL);
      hk_sync_note_memory_free(m.dev, &mem);
   }

   /* 2. Image-image overlap with a disjoint buffer: has_va_alias == 1,
    * has_buf_va_alias == 0; then an overlapping buffer STILL sets
    * has_buf_va_alias == 1 and clears uncomp_mips & uncomp_layers_m0 even
    * though has_va_alias was already 1! Also test overlapping buffer bound
    * BEFORE overlapping images. */
   for (unsigned order = 0; order < 2; ++order) {
      struct hk_device_memory mem = {0};
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      VkImage img1_h = VK_NULL_HANDLE, img2_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img1_h) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &img2_h) == VK_SUCCESS);
      struct hk_image *img1 = hk_image_from_handle(img1_h);
      struct hk_image *img2 = hk_image_from_handle(img2_h);
      const uint64_t img_sz = img1->planes[0].layout.size_B;
      img1->planes[0].mem = &mem;
      img1->planes[0].bo_offset_B = 0;
      img1->planes[0].addr = UINT64_C(0xa200000000);
      img2->planes[0].mem = &mem;
      img2->planes[0].bo_offset_B = 0;
      img2->planes[0].addr = UINT64_C(0xa200000000);

      struct hk_buffer buf_disj = {0}, buf_ov = {0};
      buf_disj.vk.size = 4096;
      buf_ov.vk.size = 4096;
      const uint64_t disj_off = align64(img_sz, 65536);

      if (order == 0) {
         hk_sync_note_image_bind(m.dev, img1, &mem);
         hk_sync_note_image_bind(m.dev, img2, &mem);
         hk_sync_note_buffer_va_bind(m.dev, &buf_disj, &mem, disj_off);
         assert(img1->has_va_alias == 1 && img2->has_va_alias == 1);
         assert(img1->has_buf_va_alias == 0 && img2->has_buf_va_alias == 0);
         assert(!hk_g17p_storage_image_may_alias_buffer(img1));

         __atomic_store_n(&img1->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);
         __atomic_store_n(&img1->g17p_storage_uncomp_layers_m0, 3ull,
                          __ATOMIC_RELEASE);
         hk_sync_note_buffer_va_bind(m.dev, &buf_ov, &mem, 0);
         assert(img1->has_buf_va_alias == 1 && img2->has_buf_va_alias == 1);
         assert(__atomic_load_n(&img1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0);
         assert(__atomic_load_n(&img1->g17p_storage_uncomp_layers_m0,
                                __ATOMIC_ACQUIRE) == 0ull);
         assert(hk_g17p_storage_image_may_alias_buffer(img1));
         assert(hk_g17p_storage_image_may_alias_buffer(img2));
      } else {
         hk_sync_note_buffer_va_bind(m.dev, &buf_ov, &mem, 0);
         hk_sync_note_image_bind(m.dev, img1, &mem);
         hk_sync_note_image_bind(m.dev, img2, &mem);
         assert(img1->has_buf_va_alias == 1 && img2->has_buf_va_alias == 1);
         assert(hk_g17p_storage_image_may_alias_buffer(img1));
         assert(hk_g17p_storage_image_may_alias_buffer(img2));
      }

      hk_sync_note_buffer_destroy(m.dev, &buf_disj);
      hk_sync_note_buffer_destroy(m.dev, &buf_ov);
      hk_DestroyImage(device, img1_h, NULL);
      hk_DestroyImage(device, img2_h, NULL);
      hk_sync_note_memory_free(m.dev, &mem);
   }

   /* 3. Fail-closed poison cases:
    * (a) ineligible buffer (va != NULL),
    * (b) ineligible linear image setting image_va_binds_all_aliased followed by
    *     normal buffer bind,
    * (c) hk_sync_note_memory_va_alias_all (sparse bind) even after
    *     image_va_binds_all_aliased was already set. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct hk_device_memory mem = {0};
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].mem = &mem;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xa300000000);
      hk_sync_note_image_bind(m.dev, img, &mem);
      __atomic_store_n(&img->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);
      __atomic_store_n(&img->g17p_storage_uncomp_layers_m0, 3ull,
                       __ATOMIC_RELEASE);
      assert(!hk_g17p_storage_image_may_alias_buffer(img));

      if (mode == 0) {
         struct hk_buffer bad_buf = {0};
         struct agx_va dummy_va = {0};
         bad_buf.vk.size = 4096;
         bad_buf.va = &dummy_va;
         hk_sync_note_buffer_va_bind(m.dev, &bad_buf, &mem, 0x100000);
      } else if (mode == 1) {
         struct hk_image lin_img = {0};
         lin_img.vk.tiling = VK_IMAGE_TILING_LINEAR;
         hk_sync_note_image_bind(m.dev, &lin_img, &mem);
         assert(mem.image_va_binds_all_aliased);
         assert(!mem.buf_va_binds_all_aliased);
         assert(!hk_g17p_storage_image_may_alias_buffer(img));

         struct hk_buffer norm_buf = {0};
         norm_buf.vk.size = 4096;
         hk_sync_note_buffer_va_bind(m.dev, &norm_buf, &mem, 0x200000);
      } else {
         /* Sparse image bind (poison_buf=false) poisons image_va_binds only,
          * NOT buf_va_binds_all_aliased; a subsequent sparse buffer bind
          * (poison_buf=true) DOES poison buf_va_binds_all_aliased. */
         hk_sync_note_memory_va_alias_all_ex(m.dev, &mem, false);
         assert(mem.image_va_binds_all_aliased);
         assert(!mem.buf_va_binds_all_aliased);
         assert(img->has_va_alias == 1);
         assert(img->has_buf_va_alias == 0);
         assert(!hk_g17p_storage_image_may_alias_buffer(img));
         assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         hk_sync_note_memory_va_alias_all_ex(m.dev, &mem, true);
      }

      assert(mem.buf_va_binds_all_aliased);
      assert(img->has_buf_va_alias == 1);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_layers_m0,
                             __ATOMIC_ACQUIRE) == 0ull);
      assert(hk_g17p_storage_image_may_alias_buffer(img));

      hk_DestroyImage(device, img_h, NULL);
      hk_sync_note_memory_free(m.dev, &mem);
   }

   /* 4. Host-visible safety (B1 regression): on HOST_VISIBLE memory with a
    * disjoint buffer, hk_g17p_storage_image_may_alias_buffer() falls back to
    * mem.has_buffer_binding so Submit 1 drains A immediately; binding an
    * overlapping buffer B and writing it via CPU map before Submit 2 (which
    * has writes_buffer_mem=false) then emits 0 preps (never overwrites B).
    * On non-HOST_VISIBLE memory, Submit 1 keeps A pending, and Submit 2 with
    * writes_buffer_mem=true flushes A ahead of the GPU write to B. */
   for (unsigned hv = 0; hv < 2; ++hv) {
      struct hk_device_memory mem = {0};
      mem.host_visible = (hv == 1);
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      const uint64_t img_sz = img->planes[0].layout.size_B;
      img->planes[0].mem = &mem;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xa380000000);
      hk_sync_note_image_bind(m.dev, img, &mem);

      struct hk_buffer disj_buf = {0}, ov_buf = {0};
      disj_buf.vk.size = 4096;
      ov_buf.vk.size = 4096;
      hk_sync_note_buffer_bind(m.dev, &mem, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT);
      hk_sync_note_buffer_va_bind(m.dev, &disj_buf, &mem,
                                  align64(img_sz, 65536));
      assert(hk_g17p_storage_image_may_alias_buffer(img) == (hv == 1));
      hk_g17p_storage_note_storage_view(m.dev, img);

      struct hk_queue q = {0};
      hk_g17p_storage_queue_init(m.dev, &q, false);
      struct hk_cmd_buffer cb1 = {0}, cb2 = {0};
      cb1.vk.base.device = &m.dev->vk;
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb1.g17p_storage);
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;
      struct util_dynarray post = UTIL_DYNARRAY_INIT;

      /* Submit 1: render img compressed (hidden) + trailing buf_alias drain. */
      hk_g17p_storage_cmd_mark_dirty_ex(&cb1, img, 0, 1, 0, 1, true);
      hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q, &cb1.g17p_storage,
                                             &prep);
      assert(prep.size == 0);
      hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q, true, &post);
      if (hv == 1) {
         assert(util_dynarray_num_elements(
                   &post, struct hk_g17p_storage_dirty_entry) == 1);
         assert(dev_st->dirty.size == 0);
      } else {
         assert(post.size == 0);
         assert(util_dynarray_num_elements(
                   &dev_st->dirty, struct hk_g17p_storage_dirty_entry) == 1);
      }

      /* Bind overlapping buffer B over img's range. */
      hk_sync_note_buffer_va_bind(m.dev, &ov_buf, &mem, 0);
      assert(hk_g17p_storage_image_may_alias_buffer(img));

      /* Submit 2: on hv==1, read-only submit (host wrote B) emits 0 preps!
       * On hv==0, GPU buffer write (writes_buffer_mem=true) flushes A BEFORE
       * Submit 2 executes. */
      util_dynarray_clear(&prep);
      util_dynarray_clear(&post);
      cb2.g17p_storage.uses_storage_shader = (hv == 1);
      cb2.g17p_storage.writes_buffer_mem = (hv == 0);
      hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q, &cb2.g17p_storage,
                                             &prep);
      hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q, true, &post);
      if (hv == 1) {
         assert(prep.size == 0);
         assert(post.size == 0);
      } else {
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         assert(post.size == 0);
      }

      hk_g17p_storage_queue_finish(m.dev, &q);
      hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
      util_dynarray_fini(&prep);
      util_dynarray_fini(&post);
      hk_sync_note_buffer_destroy(m.dev, &disj_buf);
      hk_sync_note_buffer_destroy(m.dev, &ov_buf);
      hk_DestroyImage(device, img_h, NULL);
      hk_sync_note_memory_free(m.dev, &mem);
   }

   mock_device_finish(&m);
}

static void
test_per_mip_uncomp_barrier_elision_and_races(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* Multi-mip 1728x1117 mips=11 HDR pyramid on shared slab with disjoint buf:
    * mip 0 is rendered compressed 6x/frame (stays non-demoted & dev_dirty=1),
    * while mips 1..6 are compute-only storage targets. */
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.extent = (VkExtent3D){ 1728, 1117, 1 };
   ci.mipLevels = 11;

   struct hk_device_memory mem = {0};
   rb_tree_init(&mem.image_va_binds);
   rb_tree_init(&mem.buffer_va_binds);

   VkImage pyr_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &pyr_h) == VK_SUCCESS);
   struct hk_image *pyr = hk_image_from_handle(pyr_h);
   const uint64_t pyr_sz = pyr->planes[0].layout.size_B;
   pyr->planes[0].mem = &mem;
   pyr->planes[0].bo_offset_B = 0;
   pyr->planes[0].addr = UINT64_C(0xa400000000);
   hk_sync_note_image_bind(m.dev, pyr, &mem);

   struct hk_buffer disj_buf = {0};
   disj_buf.vk.size = 131072;
   hk_sync_note_buffer_bind(m.dev, &mem, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT);
   hk_sync_note_buffer_va_bind(m.dev, &disj_buf, &mem, align64(pyr_sz, 65536));
   assert(!hk_g17p_storage_image_may_alias_buffer(pyr));

   hk_g17p_storage_note_storage_view(m.dev, pyr);

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cb = {0};
   cb.vk.base.device = &m.dev->vk;
   cb.vk.pool = &pool;
   list_inithead(&cb.control_streams);
   hk_g17p_storage_cmd_init(&cb.g17p_storage);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Frame 1: render mip 0 compressed (layout_hidden=true), then transition
    * mips 1..6 SHADER_READ_ONLY -> GENERAL: emits BAR_DECOMPRESS once. */
   hk_g17p_storage_cmd_mark_dirty_ex(&cb, pyr, 0, 1, 0, 1, true);
   for (uint32_t mip = 1; mip <= 6; ++mip) {
      VkImageMemoryBarrier2 bar = make_img_barrier(
         pyr_h, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      bar.subresourceRange.baseMipLevel = mip;
      bar.subresourceRange.levelCount = 1;
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      uint16_t dst_kinds = 0;
      const bool needs_init = brl_discard_init_prepare(&cb, &dep, 0, &dst_kinds);
      if (ail_is_level_logically_compressed(&pyr->planes[0].layout, mip)) {
         assert(needs_init);
         assert(((uint8_t *)cb.g17p_storage.barrier_ops.data)[0] ==
                HK_G17P_STORAGE_BAR_DECOMPRESS);
         hk_g17p_storage_cmd_mark_clean(&cb, pyr, mip, 1, 0, 1);
      } else {
         assert(!needs_init);
      }
      util_dynarray_clear(&cb.g17p_storage.barrier_ops);
   }
   cb.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&pyr->g17p_storage_demoted) == 0);
   assert(p_atomic_read(&pyr->g17p_storage_dev_dirty) == 1);
   const uint32_t uncomp1 =
      __atomic_load_n(&pyr->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
   assert((uncomp1 & 1u) == 0); /* mip 0 stays compressed */
   assert((uncomp1 & 0x7eu) == 0x7eu); /* mips 1..6 tile_uncompressed */

   /* Frames 2..10: mip 0 stays compressed & dirty, mips 1..6 skip ALL
    * SHADER_READ_ONLY -> GENERAL and UNDEFINED -> GENERAL barriers with ZERO
    * brl_discard_init_prepare hits and ZERO submit prep! */
   for (unsigned frame = 2; frame <= 10; ++frame) {
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, pyr, 0, 1, 0, 1, true);
      for (uint32_t mip = 1; mip <= 6; ++mip) {
         VkImageMemoryBarrier2 bar = make_img_barrier(
            pyr_h,
            (frame & 1) ? VK_IMAGE_LAYOUT_UNDEFINED
                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         bar.subresourceRange.baseMipLevel = mip;
         bar.subresourceRange.levelCount = 1;
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         uint16_t dst_kinds = 0;
         assert(!brl_discard_init_prepare(&cb, &dep, 0, &dst_kinds));
      }
      cb.g17p_storage.uses_storage_shader = true;
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&pyr->g17p_storage_demoted) == 0);
      assert(p_atomic_read(&pyr->g17p_storage_dev_dirty) == 1);
   }

   /* Verify clean_before_storage refinement: skipping mip 1 first, then
    * cleaning mip 0 before a storage shader still puts mip 0 in
    * clean_before_storage (avoiding spurious prep for mip 0), while cleaning
    * mip 1 after skipping mip 1 does NOT put mip 1 in clean_before_storage. */
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   {
      VkImageMemoryBarrier2 bar1 = make_img_barrier(
         pyr_h, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      bar1.subresourceRange.baseMipLevel = 1;
      bar1.subresourceRange.levelCount = 1;
      VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar1,
      };
      uint16_t dst_kinds = 0;
      assert(!brl_discard_init_prepare(&cb, &dep1, 0, &dst_kinds));
      assert(cb.g17p_storage.uncomp_writes.size != 0);

      hk_g17p_storage_cmd_mark_clean(&cb, pyr, 0, 1, 0, 1);
      hk_g17p_storage_cmd_mark_clean(&cb, pyr, 1, 1, 0, 1);
      assert(util_dynarray_num_elements(&cb.g17p_storage.clean_before_storage,
                                        struct hk_g17p_storage_dirty_entry) == 1);
      const struct hk_g17p_storage_dirty_entry *cl =
         cb.g17p_storage.clean_before_storage.data;
      assert(cl->image == pyr && cl->base_mip == 0 && cl->mip_count == 1);
   }

   /* Race 1: Pending deferred clear on mip 0 does NOT block skipping mip 2,
    * while pending deferred clear on mip 2 DOES block skipping mip 2. */
   VkImageMemoryBarrier2 bar_m2 = make_img_barrier(
      pyr_h, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   bar_m2.subresourceRange.baseMipLevel = 2;
   bar_m2.subresourceRange.levelCount = 1;
   VkDependencyInfo dep_m2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_m2,
   };
   uint16_t dst_kinds = 0;
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   struct hk_cs fake_vdm = { .type = HK_CS_VDM };
   cb.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = pyr,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .base_mip_level = 0,
      .vdm_cs = &fake_vdm,
      .from_gfx = true,
      .layout_hidden = true,
      .att_layout_only = true,
      .carried_across_draw = true,
   };
   cb.state.deferred_clear_count = 1;
   assert(!brl_discard_init_prepare(&cb, &dep_m2, 0, &dst_kinds));
   assert(cb.state.deferred_clear_count == 1);
   cb.state.deferred_clear[0].base_mip_level = 2;
   assert(brl_discard_init_prepare(&cb, &dep_m2, 0, &dst_kinds));
   assert(((uint8_t *)cb.g17p_storage.barrier_ops.data)[0] ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(cb.state.deferred_clear_count == 0);
   util_dynarray_clear(&cb.g17p_storage.barrier_ops);

   /* Race 2: CB_B skips GENERAL decompress on mip 2 (reset_only=false), then
    * CB_A renders mip 2 compressed (hidden) and submits first -> CB_B submit
    * MUST pop full decompress (!reset_only) of mip 2 alone, leaving mip 0
    * untouched in dev_st->dirty! Furthermore, that guard miss marks bit 2 in
    * g17p_storage_skip_miss_decomp_mips so future CBs emit mip 2 inline (no
    * repeated submit-time prep CBs) while mip 3 still skips cleanly! */
   struct hk_cmd_buffer cb_a = {0}, cb_b = {0};
   cb_a.vk.base.device = &m.dev->vk;
   cb_a.vk.pool = &pool;
   cb_b.vk.base.device = &m.dev->vk;
   cb_b.vk.pool = &pool;
   hk_g17p_storage_cmd_init(&cb_a.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_b.g17p_storage);

   assert(!brl_discard_init_prepare(&cb_b, &dep_m2, 0, &dst_kinds));
   assert(util_dynarray_num_elements(&cb_b.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(!((struct hk_g17p_storage_dirty_entry *)cb_b.g17p_storage.uncomp_writes.data)
             ->reset_only);

   hk_g17p_storage_cmd_mark_dirty_ex(&cb_a, pyr, 2, 1, 0, 1, true);
   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_a.g17p_storage, &prep);
   assert(prep.size == 0);
   assert((__atomic_load_n(&pyr->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) &
           BITFIELD_BIT(2)) == 0);

   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_b.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      const struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == pyr && pe->base_mip == 2 && pe->mip_count == 1);
      assert(!pe->reset_only);
   }
   /* Mip 0 stays compressed in dev_st->dirty; mip 2 recorded a decomp miss
    * (NOT a reset miss, so UNDEFINED elision on mip 2 stays intact!). */
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert((__atomic_load_n(&pyr->g17p_storage_skip_miss_decomp_mips,
                           __ATOMIC_ACQUIRE) &
           BITFIELD_BIT(2)) != 0);
   assert((__atomic_load_n(&pyr->g17p_storage_skip_miss_reset_mips,
                           __ATOMIC_ACQUIRE) &
           BITFIELD_BIT(2)) == 0);
   /* Fresh CB on mip 2 now emits inline BAR_DECOMPRESS (M1 fix), while mip 3
    * (never missed) still skips cleanly! */
   hk_g17p_storage_cmd_reset(&cb.g17p_storage);
   assert(brl_discard_init_prepare(&cb, &dep_m2, 0, &dst_kinds));
   assert(((uint8_t *)cb.g17p_storage.barrier_ops.data)[0] ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   util_dynarray_clear(&cb.g17p_storage.barrier_ops);
   {
      VkImageMemoryBarrier2 bar_m3 = bar_m2;
      bar_m3.subresourceRange.baseMipLevel = 3;
      VkDependencyInfo dep_m3 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_m3,
      };
      assert(!brl_discard_init_prepare(&cb, &dep_m3, 0, &dst_kinds));
   }

   /* Race 3: Multi-queue live foreign dirty entry on mip 2 prevents Step 3a on
    * unsynchronized q2 for mip 2, AND partial-overlap guard (mips 2..4) MUST
    * subtract only mip 2 while STILL emitting full decompress for mips 3..4
    * (m1 fix); once q1 retires, mip 2 flushes full decompress too. */
   struct hk_queue q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   hk_g17p_storage_cmd_reset(&cb_a.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty_ex(&cb_a, pyr, 2, 1, 0, 1, true);
   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 77, NULL,
                                            &cb_a.g17p_storage, &prep, NULL);
   hk_g17p_storage_stamp_submit_points(dev_st, &q1, 77, 10);
   p_atomic_set(&q1.drm.signalled_value, 5); /* still in-flight on q1 */

   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 78, NULL,
                                            &cb_b.g17p_storage, &prep, NULL);
   assert(prep.size == 0); /* live foreign guard holds in Step 3 AND Step 3a */

   /* Partial foreign overlap in Step 3a: guard covers mips 2..4 while q1 holds
    * live foreign dirty on mip 2 only and mips 3..4 lost uncomp_mips -> Step 3a
    * MUST prep mips 3..4 while leaving mip 2 untouched for q1! */
   {
      struct hk_cmd_buffer cb_wide = {0};
      cb_wide.vk.base.device = &m.dev->vk;
      cb_wide.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb_wide.g17p_storage);
      VkImageSubresourceRange r_2_4 = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 2,
         .levelCount = 3,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      hk_g17p_storage_cmd_note_skipped_range(&cb_wide, pyr, &r_2_4, false);
      __atomic_fetch_and(&pyr->g17p_storage_uncomp_mips,
                         ~(BITFIELD_BIT(3) | BITFIELD_BIT(4)),
                         __ATOMIC_RELEASE);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 785, NULL,
                                               &cb_wide.g17p_storage, &prep,
                                               NULL);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      const struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == pyr && pe->base_mip == 3 && pe->mip_count == 2);
      assert(!pe->reset_only);
      hk_g17p_storage_cmd_fini(&cb_wide.g17p_storage);
   }

   p_atomic_set(&q1.drm.signalled_value, 10); /* q1 retired */
   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 79, NULL,
                                            &cb_b.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(!((struct hk_g17p_storage_dirty_entry *)prep.data)->reset_only);

   /* Race 4: Step 3a upgrades weaker reset_only=true prep (e.g. from dormant
    * reset on q1) to full decompress (!reset_only) when cb_b has reset_only=false
    * uncomp_writes and uncomp_mips was invalidated by an overlapping buffer! */
   struct hk_buffer ov_buf = {0};
   ov_buf.vk.size = 4096;
   hk_sync_note_buffer_va_bind(m.dev, &ov_buf, &mem, 0);
   assert(hk_g17p_storage_image_may_alias_buffer(pyr));
   /* Seed a dormant reset_only=true entry on q1 (retired) so Step 3 emits a
    * reset_only=true entry into prep_out, and Step 3a MUST replace it with a
    * single reset_only=false full decompress! */
   struct hk_g17p_storage_dirty_entry dorm_reset = {
      .image = pyr,
      .base_mip = 2,
      .mip_count = 1,
      .base_layer = 0,
      .layer_count = 1,
      .va_lo = pyr->planes[0].addr,
      .va_hi = pyr->planes[0].addr + pyr_sz,
      .producer_queue = &q1,
      .producer_point = 10,
      .reset_only = true,
   };
   util_dynarray_append_typed(&dev_st->dormant,
                              struct hk_g17p_storage_dirty_entry, dorm_reset);
   util_dynarray_clear(&prep);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 80, NULL,
                                            &cb_b.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      const struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == pyr && pe->base_mip == 2 && pe->mip_count == 1);
      assert(!pe->reset_only);
   }

   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_sync_note_buffer_destroy(m.dev, &disj_buf);
   hk_sync_note_buffer_destroy(m.dev, &ov_buf);
   hk_DestroyImage(device, pyr_h, NULL);
   hk_sync_note_memory_free(m.dev, &mem);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_a.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_b.g17p_storage);
   util_dynarray_fini(&prep);
   mock_device_finish(&m);
}

static void
test_exact_buf_alias_and_per_mip_contrasting_workloads(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* Contrasting 1: 1,000 disjoint buffers + 64 images on one shared slab:
    * zero false positives, then 1 targeted overlapping buffer hits ONLY img[32]. */
   {
      struct hk_device_memory mem = {0};
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      const unsigned n_imgs = 64;
      const unsigned n_bufs = 1000;
      VkImage img_h[64];
      struct hk_image *imgs[64];
      struct hk_buffer *bufs = calloc(n_bufs, sizeof(*bufs));
      assert(bufs);

      uint64_t off = 0;
      for (unsigned i = 0; i < n_imgs; ++i) {
         assert(hk_CreateImage(device, &ci, NULL, &img_h[i]) == VK_SUCCESS);
         imgs[i] = hk_image_from_handle(img_h[i]);
         imgs[i]->planes[0].mem = &mem;
         imgs[i]->planes[0].bo_offset_B = off;
         imgs[i]->planes[0].addr = UINT64_C(0xa500000000) + off;
         hk_sync_note_image_bind(m.dev, imgs[i], &mem);
         off = align64(off + imgs[i]->planes[0].layout.size_B, 65536);
      }
      for (unsigned b = 0; b < n_bufs; ++b) {
         bufs[b].vk.size = 4096;
         hk_sync_note_buffer_bind(m.dev, &mem,
                                  VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT);
         hk_sync_note_buffer_va_bind(m.dev, &bufs[b], &mem, off + (uint64_t)b * 4096);
      }
      for (unsigned i = 0; i < n_imgs; ++i)
         assert(!hk_g17p_storage_image_may_alias_buffer(imgs[i]));

      struct hk_buffer hit_buf = {0};
      hit_buf.vk.size = 4096;
      hk_sync_note_buffer_va_bind(m.dev, &hit_buf, &mem,
                                  imgs[32]->planes[0].bo_offset_B);
      for (unsigned i = 0; i < n_imgs; ++i) {
         assert(hk_g17p_storage_image_may_alias_buffer(imgs[i]) == (i == 32));
      }

      hk_sync_note_buffer_destroy(m.dev, &hit_buf);
      for (unsigned b = 0; b < n_bufs; ++b)
         hk_sync_note_buffer_destroy(m.dev, &bufs[b]);
      for (unsigned i = 0; i < n_imgs; ++i)
         hk_DestroyImage(device, img_h[i], NULL);
      hk_sync_note_memory_free(m.dev, &mem);
      free(bufs);
   }

   /* Contrasting 2: All mips rendered compressed every frame (0 skip hits,
    * pays barrier check without benefit) -> 0 spurious uncomp_writes, 0 prep. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.extent = (VkExtent3D){ 512, 512, 1 };
      ci.mipLevels = 6;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = UINT64_C(0xa600000000);
      hk_g17p_storage_note_storage_view(m.dev, img);

      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      cb.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      for (unsigned iter = 0; iter < 10; ++iter) {
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty(&cb, img, 0, 6, 0, 1);
         for (uint32_t mip = 0; mip < 6; ++mip) {
            VkImageMemoryBarrier2 bar = make_img_barrier(
               img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            bar.subresourceRange.baseMipLevel = mip;
            bar.subresourceRange.levelCount = 1;
            VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &bar,
            };
            uint16_t dst_kinds = 0;
            const bool init = brl_discard_init_prepare(&cb, &dep, 0, &dst_kinds);
            if (ail_is_level_logically_compressed(&img->planes[0].layout, mip)) {
               assert(init);
               assert(((uint8_t *)cb.g17p_storage.barrier_ops.data)[0] ==
                      HK_G17P_STORAGE_BAR_DECOMPRESS);
               hk_g17p_storage_cmd_mark_clean(&cb, img, mip, 1, 0, 1);
            }
            util_dynarray_clear(&cb.g17p_storage.barrier_ops);
         }
         assert(cb.g17p_storage.uncomp_writes.size == 0);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
      }

      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Contrasting 3 (0 -> 1 -> 0 oscillation on reusable CB) + Contrasting 4
    * (100 consecutive GENERAL barriers on the same mip deduplicate to 1). */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.extent = (VkExtent3D){ 512, 512, 1 };
      ci.mipLevels = 4;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = UINT64_C(0xa700000000);
      hk_g17p_storage_note_storage_view(m.dev, img);
      __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                       __ATOMIC_RELEASE);

      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct hk_cmd_buffer cb_reuse = {0}, cb_render = {0};
      cb_reuse.vk.base.device = &m.dev->vk;
      cb_reuse.vk.pool = &pool;
      cb_render.vk.base.device = &m.dev->vk;
      cb_render.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb_reuse.g17p_storage);
      hk_g17p_storage_cmd_init(&cb_render.g17p_storage);

      VkImageMemoryBarrier2 bar_m1 = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      bar_m1.subresourceRange.baseMipLevel = 1;
      bar_m1.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_m1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_m1,
      };
      for (unsigned k = 0; k < 100; ++k) {
         uint16_t dst_kinds = 0;
         assert(!brl_discard_init_prepare(&cb_reuse, &dep_m1, 0, &dst_kinds));
      }
      assert(util_dynarray_num_elements(&cb_reuse.g17p_storage.uncomp_writes,
                                        struct hk_g17p_storage_dirty_entry) == 1);

      hk_g17p_storage_cmd_mark_dirty_ex(&cb_render, img, 1, 1, 0, 1, true);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;
      for (unsigned iter = 0; iter < 50; ++iter) {
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_reuse.g17p_storage,
                                             &prep);
         assert(prep.size == 0);

         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_render.g17p_storage,
                                             &prep);
         assert(prep.size == 0);

         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_reuse.g17p_storage,
                                             &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         assert(!((struct hk_g17p_storage_dirty_entry *)prep.data)->reset_only);
      }

      hk_g17p_storage_cmd_fini(&cb_reuse.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb_render.g17p_storage);
      util_dynarray_fini(&prep);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Contrasting 5 (M1 + M2 regression): cross-CB [A (UNDEFINED ->
    * COLOR_ATTACHMENT + compressed render), B (COLOR_ATTACHMENT -> GENERAL)]
    * on a non-demoted multi-pass HDR target pays at most 1 submit-time prep on
    * Frame 1, then converges on Frames 2..5 to:
    *   - CB A: UNDEFINED reset STILL ELIDED (0 resets!)
    *   - CB B: inline BAR_DECOMPRESS (0 submit-time preps!)
    *   - clean sibling mip 1: STILL ELIDED (0 inline decompresses, 0 preps!) */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.extent = (VkExtent3D){ 512, 512, 1 };
      ci.mipLevels = 4;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = UINT64_C(0xa800000000);
      hk_g17p_storage_note_storage_view(m.dev, img);
      __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                       __ATOMIC_RELEASE);

      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct hk_cmd_buffer cbA = {0}, cbB = {0};
      cbA.vk.base.device = &m.dev->vk;
      cbA.vk.pool = &pool;
      cbB.vk.base.device = &m.dev->vk;
      cbB.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cbA.g17p_storage);
      hk_g17p_storage_cmd_init(&cbB.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      VkImageMemoryBarrier2 bar_undef_m0 = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      bar_undef_m0.subresourceRange.baseMipLevel = 0;
      bar_undef_m0.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_undef_m0 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_undef_m0,
      };
      VkImageMemoryBarrier2 bar_m0 = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      bar_m0.subresourceRange.baseMipLevel = 0;
      bar_m0.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_m0 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_m0,
      };
      VkImageMemoryBarrier2 bar_m1 = bar_m0;
      bar_m1.subresourceRange.baseMipLevel = 1;
      VkDependencyInfo dep_m1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_m1,
      };

      for (unsigned frame = 0; frame < 6; ++frame) {
         hk_g17p_storage_cmd_reset(&cbA.g17p_storage);
         hk_g17p_storage_cmd_reset(&cbB.g17p_storage);
         /* Record A (UNDEFINED -> COLOR_ATTACHMENT + compressed render on mip 0)
          * and B (transition mip 0 & 1) before submitting [A, B]. */
         uint16_t dst_kinds = 0;
         const bool inline_undef =
            brl_discard_init_prepare(&cbA, &dep_undef_m0, 0, &dst_kinds);
         if (inline_undef) {
            assert(((uint8_t *)cbA.g17p_storage.barrier_ops.data)[0] ==
                   HK_G17P_STORAGE_BAR_RESET);
            hk_g17p_storage_cmd_mark_clean(&cbA, img, 0, 1, 0, 1);
         }
         util_dynarray_clear(&cbA.g17p_storage.barrier_ops);
         hk_g17p_storage_cmd_mark_dirty_ex(&cbA, img, 0, 1, 0, 1, true);

         const bool inline_m0 =
            brl_discard_init_prepare(&cbB, &dep_m0, 0, &dst_kinds);
         if (inline_m0) {
            assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                   HK_G17P_STORAGE_BAR_DECOMPRESS);
            hk_g17p_storage_cmd_mark_clean(&cbB, img, 0, 1, 0, 1);
         }
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);
         /* Mip 1 stays elided on EVERY frame. */
         assert(!brl_discard_init_prepare(&cbB, &dep_m1, 0, &dst_kinds));

         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
         assert(prep.size == 0);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
         if (frame == 0) {
            /* Frame 0: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL defers lazily
             * (0 inline resets before the compressed render pass); CB B still
             * emits inline decompress because mip 0 is not yet in uncomp_mips. */
            assert(!inline_undef);
            assert(inline_m0);
            assert(prep.size == 0);
         } else if (frame == 1) {
            assert(!inline_undef);
            assert(!inline_m0);
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                                    __ATOMIC_ACQUIRE) &
                    1u) != 0);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                    __ATOMIC_ACQUIRE) &
                    1u) == 0);
         } else {
            /* Frames 2..5: CB A UNDEFINED stays ELIDED (0 resets), CB B emits
             * inline decompress, ZERO submit-time prep CBs! */
            assert(!inline_undef);
            assert(inline_m0);
            assert(prep.size == 0);
         }
      }

      /* Contrasting 6 (M2 reset mask convergence + m3 one-off miss recovery):
       * [CB A: render compressed, CB B: UNDEFINED -> GENERAL] converges on the
       * reset mask (Frames 2..3 inline BAR_RESET, 0 preps); then once CB A
       * stops rendering compressed (compute-only), a single clean inline
       * transition clears the reset miss bit and Frames 5..7 elide again! */
      VkImageMemoryBarrier2 bar_undef_gen = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      bar_undef_gen.subresourceRange.baseMipLevel = 2;
      bar_undef_gen.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_undef_gen = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_undef_gen,
      };
      __atomic_fetch_or(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(2),
                        __ATOMIC_RELEASE);
      for (unsigned frame = 0; frame < 8; ++frame) {
         hk_g17p_storage_cmd_reset(&cbA.g17p_storage);
         hk_g17p_storage_cmd_reset(&cbB.g17p_storage);
         if (frame < 4)
            hk_g17p_storage_cmd_mark_dirty_ex(&cbA, img, 2, 1, 0, 1, true);
         uint16_t dst_kinds = 0;
         const bool inline_reset =
            brl_discard_init_prepare(&cbB, &dep_undef_gen, 0, &dst_kinds);
         if (inline_reset) {
            assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                   HK_G17P_STORAGE_BAR_RESET);
            hk_g17p_storage_cmd_mark_clean(&cbB, img, 2, 1, 0, 1);
         }
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);

         util_dynarray_clear(&prep);
         if (frame < 4) {
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage,
                                                &prep);
            assert(prep.size == 0);
         }
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
         if (frame == 0) {
            /* Frame 0: mip 2 was clean at record time -> skipped -> A dirtied ->
             * 1 submit prep sets skip_miss_reset_mips bit 2 (not decomp!). */
            assert(!inline_reset);
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(2)) != 0);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(2)) == 0);
         } else if (frame < 4) {
            /* Frames 1..3: inline BAR_RESET, 0 submit preps, stays set. */
            assert(inline_reset);
            assert(prep.size == 0);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(2)) != 0);
         } else if (frame == 4) {
            /* Frame 4: no longer rendered compressed -> clean inline reset
             * clears skip_miss_reset_mips bit 2 (m3 recovery)! */
            assert(inline_reset);
            assert(prep.size == 0);
            assert((__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(2)) == 0);
         } else {
            /* Frames 5..7: elided again with 0 resets and 0 preps! */
            assert(!inline_reset);
            assert(prep.size == 0);
         }
      }

      hk_g17p_storage_cmd_fini(&cbA.g17p_storage);
      hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
      util_dynarray_fini(&prep);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Contrasting 7 (M3 oscillation cap P0/P1/P2/P3 + m5 exact mip intersection):
    * Verify one-shot recovery caps submit-time preps at <= 2 (zero oscillation)
    * across:
    *   P0: [render] [COLOR->GENERAL] [SHADER_READ->GENERAL]
    *   P1: [UNDEF->GENERAL] [render] [UNDEF->GENERAL]
    *   P2: array mip 0 [render L0] [L0 COLOR->GENERAL, L2 SHADER_READ->GENERAL]
    *   P3: P0 on mip 1 while mip 0 stays compressed
    * And m5: a guard on mip 1 overlapping a merged dirty entry (mips 0..3)
    * marks ONLY bit 1 in skip_miss_decomp_mips. */
   {
      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* P0 + P3: 3-CB chain on mip 0 (P0) and mip 1 while mip 0 stays dirty (P3). */
      for (unsigned p3 = 0; p3 < 2; ++p3) {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.extent = (VkExtent3D){ 512, 512, 1 };
         ci.mipLevels = 4;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xa900000000) + (uint64_t)p3 * 0x10000000;
         hk_g17p_storage_note_storage_view(m.dev, img);
         const uint32_t mip = p3 ? 1 : 0;
         __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(mip),
                          __ATOMIC_RELEASE);

         struct hk_cmd_buffer cb0 = {0}, cb1 = {0}, cb2 = {0};
         cb0.vk.base.device = cb1.vk.base.device = cb2.vk.base.device = &m.dev->vk;
         cb0.vk.pool = cb1.vk.pool = cb2.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cb0.g17p_storage);
         hk_g17p_storage_cmd_init(&cb1.g17p_storage);
         hk_g17p_storage_cmd_init(&cb2.g17p_storage);

         VkImageMemoryBarrier2 b_col = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_col.subresourceRange.baseMipLevel = mip;
         b_col.subresourceRange.levelCount = 1;
         VkDependencyInfo dep_col = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_col,
         };
         VkImageMemoryBarrier2 b_srv = b_col;
         b_srv.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
         VkDependencyInfo dep_srv = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_srv,
         };

         unsigned total_preps = 0;
         for (unsigned frame = 0; frame < 10; ++frame) {
            hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
            hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
            hk_g17p_storage_cmd_reset(&cb2.g17p_storage);
            if (p3)
               hk_g17p_storage_cmd_mark_dirty_ex(&cb0, img, 0, 1, 0, 1, true);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb0, img, mip, 1, 0, 1, true);
            uint16_t dst_kinds = 0;
            if (brl_discard_init_prepare(&cb1, &dep_col, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb1, img, mip, 1, 0, 1);
            util_dynarray_clear(&cb1.g17p_storage.barrier_ops);
            if (brl_discard_init_prepare(&cb2, &dep_srv, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb2, img, mip, 1, 0, 1);
            util_dynarray_clear(&cb2.g17p_storage.barrier_ops);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb0.g17p_storage, &prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
            const unsigned n_prep = util_dynarray_num_elements(
               &prep, struct hk_g17p_storage_dirty_entry);
            total_preps += n_prep;
            if (frame >= 3)
               assert(n_prep == 0);
         }
         assert(total_preps <= 2);

         hk_g17p_storage_cmd_fini(&cb0.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* P1: [UNDEF->GENERAL] [render] [UNDEF->GENERAL] caps at <= 2 preps. */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xab00000000);
         hk_g17p_storage_note_storage_view(m.dev, img);
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);

         struct hk_cmd_buffer cb0 = {0}, cb1 = {0}, cb2 = {0};
         cb0.vk.base.device = cb1.vk.base.device = cb2.vk.base.device = &m.dev->vk;
         cb0.vk.pool = cb1.vk.pool = cb2.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cb0.g17p_storage);
         hk_g17p_storage_cmd_init(&cb1.g17p_storage);
         hk_g17p_storage_cmd_init(&cb2.g17p_storage);

         VkImageMemoryBarrier2 b_undef = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         VkDependencyInfo dep_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef,
         };

         unsigned total_preps = 0;
         for (unsigned frame = 0; frame < 10; ++frame) {
            hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
            hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
            hk_g17p_storage_cmd_reset(&cb2.g17p_storage);
            uint16_t dst_kinds = 0;
            if (brl_discard_init_prepare(&cb0, &dep_undef, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb0, img, 0, 1, 0, 1);
            util_dynarray_clear(&cb0.g17p_storage.barrier_ops);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb1, img, 0, 1, 0, 1, true);
            if (brl_discard_init_prepare(&cb2, &dep_undef, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb2, img, 0, 1, 0, 1);
            util_dynarray_clear(&cb2.g17p_storage.barrier_ops);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb0.g17p_storage, &prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
            const unsigned n_prep = util_dynarray_num_elements(
               &prep, struct hk_g17p_storage_dirty_entry);
            total_preps += n_prep;
            if (frame >= 3)
               assert(n_prep == 0);
         }
         assert(total_preps <= 2);

         hk_g17p_storage_cmd_fini(&cb0.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* P2: array mip 0 [render L0] [L0 COLOR->GENERAL, L2 SHADER_READ->GENERAL]
       * caps at <= 2 preps with zero oscillation. */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.arrayLayers = 4;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xac00000000);
         hk_g17p_storage_note_storage_view(m.dev, img);
         __atomic_store_n(&img->g17p_storage_uncomp_layers_m0, 0xfull,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);

         struct hk_cmd_buffer cb0 = {0}, cb1 = {0};
         cb0.vk.base.device = cb1.vk.base.device = &m.dev->vk;
         cb0.vk.pool = cb1.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cb0.g17p_storage);
         hk_g17p_storage_cmd_init(&cb1.g17p_storage);

         VkImageMemoryBarrier2 b_l0 = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_l0.subresourceRange.baseArrayLayer = 0;
         b_l0.subresourceRange.layerCount = 1;
         VkDependencyInfo dep_l0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_l0,
         };
         VkImageMemoryBarrier2 b_l2 = b_l0;
         b_l2.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
         b_l2.subresourceRange.baseArrayLayer = 2;
         VkDependencyInfo dep_l2 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_l2,
         };

         unsigned total_preps = 0;
         for (unsigned frame = 0; frame < 10; ++frame) {
            hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
            hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb0, img, 0, 1, 0, 1, true);
            uint16_t dst_kinds = 0;
            if (brl_discard_init_prepare(&cb1, &dep_l0, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb1, img, 0, 1, 0, 1);
            util_dynarray_clear(&cb1.g17p_storage.barrier_ops);
            if (brl_discard_init_prepare(&cb1, &dep_l2, 0, &dst_kinds))
               hk_g17p_storage_cmd_mark_clean(&cb1, img, 0, 1, 2, 1);
            util_dynarray_clear(&cb1.g17p_storage.barrier_ops);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb0.g17p_storage, &prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
            const unsigned n_prep = util_dynarray_num_elements(
               &prep, struct hk_g17p_storage_dirty_entry);
            total_preps += n_prep;
            if (frame >= 3)
               assert(n_prep == 0);
         }
         assert(total_preps <= 2);

         hk_g17p_storage_cmd_fini(&cb0.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* m5: merged dirty entry for mips 0..3 overlapped by a guard on mip 1
       * marks ONLY bit 1 in skip_miss_decomp_mips (bits 0, 2, 3 remain 0). */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.extent = (VkExtent3D){ 512, 512, 1 };
         ci.mipLevels = 4;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xad00000000);
         hk_g17p_storage_note_storage_view(m.dev, img);

         struct hk_cmd_buffer cb_dirty = {0}, cb_guard = {0};
         cb_dirty.vk.base.device = cb_guard.vk.base.device = &m.dev->vk;
         cb_dirty.vk.pool = cb_guard.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cb_dirty.g17p_storage);
         hk_g17p_storage_cmd_init(&cb_guard.g17p_storage);

         hk_g17p_storage_cmd_mark_dirty_ex(&cb_dirty, img, 0, 4, 0, 1, true);
         VkImageSubresourceRange r_m1 = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 1,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         };
         hk_g17p_storage_cmd_note_skipped_range(&cb_guard, img, &r_m1, false);

         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_dirty.g17p_storage,
                                             &prep);
         assert(prep.size == 0);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_guard.g17p_storage,
                                             &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         assert(__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                                __ATOMIC_ACQUIRE) == BITFIELD_BIT(1));
         assert(__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         hk_g17p_storage_cmd_fini(&cb_dirty.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb_guard.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* M4 regression: on an array image (mip >= 1) whose decomp miss bit is
       * set while its reset miss bit is clear, CB B runs inline COLOR->GENERAL
       * on layer 0 (entering clean_before_storage, cannot mark whole mip 1
       * uncompressed), then UNDEFINED->GENERAL on layers 0..1. The UNDEFINED
       * barrier MUST NOT elide into a pre-CB reset_only prep (which would wipe
       * layer 0's compressed metadata ahead of CB B's inline decompress!). */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.extent = (VkExtent3D){ 512, 512, 1 };
         ci.mipLevels = 2;
         ci.arrayLayers = 2;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xae00000000);
         hk_g17p_storage_note_storage_view(m.dev, img);
         __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips,
                          BITFIELD_BIT(1), __ATOMIC_RELEASE);
         assert(__atomic_load_n(&img->g17p_storage_skip_miss_reset_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         struct hk_cmd_buffer cbA = {0}, cbB = {0};
         cbA.vk.base.device = cbB.vk.base.device = &m.dev->vk;
         cbA.vk.pool = cbB.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cbA.g17p_storage);
         hk_g17p_storage_cmd_init(&cbB.g17p_storage);

         /* CB A renders mip 1, layers 0..1 compressed. */
         hk_g17p_storage_cmd_mark_dirty_ex(&cbA, img, 1, 1, 0, 2, true);

         /* CB B: inline COLOR->GENERAL on mip 1 layer 0 (decomp miss bit set),
          * followed by UNDEFINED->GENERAL on mip 1 layers 0..1. */
         VkImageMemoryBarrier2 b_l0 = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_l0.subresourceRange.baseMipLevel = 1;
         b_l0.subresourceRange.levelCount = 1;
         b_l0.subresourceRange.baseArrayLayer = 0;
         b_l0.subresourceRange.layerCount = 1;
         VkDependencyInfo dep_l0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_l0,
         };
         uint16_t dst_kinds = 0;
         assert(brl_discard_init_prepare(&cbB, &dep_l0, 0, &dst_kinds));
         assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                HK_G17P_STORAGE_BAR_DECOMPRESS);
         hk_g17p_storage_cmd_mark_clean(&cbB, img, 1, 1, 0, 1);
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);

         VkImageMemoryBarrier2 b_undef_all = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_undef_all.subresourceRange.baseMipLevel = 1;
         b_undef_all.subresourceRange.levelCount = 1;
         b_undef_all.subresourceRange.baseArrayLayer = 0;
         b_undef_all.subresourceRange.layerCount = 2;
         VkDependencyInfo dep_undef_all = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef_all,
         };
         /* MUST emit inline BAR_RESET rather than eliding into a pre-CB guard! */
         assert(brl_discard_init_prepare(&cbB, &dep_undef_all, 0, &dst_kinds));
         assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cbB, img, 1, 1, 0, 2);
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);
         assert(cbB.g17p_storage.uncomp_writes.size == 0);

         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
         assert(prep.size == 0);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
         /* Zero pre-CB reset_only preps that could wipe live layer 0 data! */
         assert(prep.size == 0);

         hk_g17p_storage_cmd_fini(&cbA.g17p_storage);
         hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* m6 regression: when the UNDEFINED->GENERAL barrier covers ONLY a range
       * already made clean by an earlier inline decompress in the same CB
       * (hk_g17p_storage_cmd_is_clean == true), note_skipped_range records NO
       * uncomp_writes guard, so eliding is safe and avoids a redundant
       * BAR_RESET + ALL_COMMANDS barrier. */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.extent = (VkExtent3D){ 512, 512, 1 };
         ci.mipLevels = 2;
         ci.arrayLayers = 2;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xae10000000);
         hk_g17p_storage_note_storage_view(m.dev, img);
         __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips,
                          BITFIELD_BIT(1), __ATOMIC_RELEASE);

         struct hk_cmd_buffer cbB = {0};
         cbB.vk.base.device = &m.dev->vk;
         cbB.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cbB.g17p_storage);

         VkImageMemoryBarrier2 b_l0 = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_l0.subresourceRange.baseMipLevel = 1;
         b_l0.subresourceRange.levelCount = 1;
         b_l0.subresourceRange.baseArrayLayer = 0;
         b_l0.subresourceRange.layerCount = 1;
         VkDependencyInfo dep_l0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_l0,
         };
         uint16_t dst_kinds = 0;
         assert(brl_discard_init_prepare(&cbB, &dep_l0, 0, &dst_kinds));
         assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                HK_G17P_STORAGE_BAR_DECOMPRESS);
         hk_g17p_storage_cmd_mark_clean(&cbB, img, 1, 1, 0, 1);
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);

         /* Same-layer UNDEFINED->GENERAL is already cmd_is_clean -> elide! */
         VkImageMemoryBarrier2 b_undef_l0 = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_undef_l0.subresourceRange.baseMipLevel = 1;
         b_undef_l0.subresourceRange.levelCount = 1;
         b_undef_l0.subresourceRange.baseArrayLayer = 0;
         b_undef_l0.subresourceRange.layerCount = 1;
         VkDependencyInfo dep_undef_l0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef_l0,
         };
         assert(!brl_discard_init_prepare(&cbB, &dep_undef_l0, 0, &dst_kinds));
         assert(cbB.g17p_storage.uncomp_writes.size == 0);

         hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      /* M5 regression: hk_g17p_storage_should_write_uncompressed() must also
       * refuse when !cmd_clean and clean_before_storage overlaps the range;
       * otherwise mid-recording demotion + wider render records a reset_only
       * guard whose Step 3a pre-CB prep wipes layer 0 ahead of CB B's inline
       * decompress. */
      {
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.extent = (VkExtent3D){ 512, 512, 1 };
         ci.mipLevels = 2;
         ci.arrayLayers = 2;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].addr = UINT64_C(0xae20000000);
         hk_g17p_storage_note_storage_view(m.dev, img);
         __atomic_store_n(&img->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips,
                          BITFIELD_BIT(1), __ATOMIC_RELEASE);

         struct hk_cmd_buffer cbA = {0}, cbB = {0};
         cbA.vk.base.device = cbB.vk.base.device = &m.dev->vk;
         cbA.vk.pool = cbB.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cbA.g17p_storage);
         hk_g17p_storage_cmd_init(&cbB.g17p_storage);

         /* CB A renders mip 1, layers 0..1 compressed (not yet submitted). */
         hk_g17p_storage_cmd_mark_dirty_ex(&cbA, img, 1, 1, 0, 2, true);

         /* CB B records inline COLOR->GENERAL on mip 1 layer 0. */
         VkImageMemoryBarrier2 b_l0 = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_l0.subresourceRange.baseMipLevel = 1;
         b_l0.subresourceRange.levelCount = 1;
         b_l0.subresourceRange.baseArrayLayer = 0;
         b_l0.subresourceRange.layerCount = 1;
         VkDependencyInfo dep_l0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_l0,
         };
         uint16_t dst_kinds = 0;
         assert(brl_discard_init_prepare(&cbB, &dep_l0, 0, &dst_kinds));
         assert(((uint8_t *)cbB.g17p_storage.barrier_ops.data)[0] ==
                HK_G17P_STORAGE_BAR_DECOMPRESS);
         hk_g17p_storage_cmd_mark_clean(&cbB, img, 1, 1, 0, 1);
         util_dynarray_clear(&cbB.g17p_storage.barrier_ops);

         /* Another submit demotes the image while CB B is still recording. */
         __atomic_store_n(&img->g17p_storage_demoted, 1u, __ATOMIC_RELEASE);

         /* Wider render across layers 0..1 must NOT emit a reset_only guard
          * over layer 0's pending inline decompress. */
         assert(!hk_g17p_storage_should_write_uncompressed(&cbB, img, 1, 1, 0,
                                                           2));
         assert(cbB.g17p_storage.uncomp_writes.size == 0);

         /* Same-layer render (already cmd_clean) may still write uncompressed
          * cleanly without recording any uncomp_writes guard. */
         assert(hk_g17p_storage_should_write_uncompressed(&cbB, img, 1, 1, 0,
                                                          1));
         assert(cbB.g17p_storage.uncomp_writes.size == 0);

         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
         assert(prep.size == 0);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
         assert(prep.size == 0);

         hk_g17p_storage_cmd_fini(&cbA.g17p_storage);
         hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
         hk_DestroyImage(device, img_h, NULL);
      }

      util_dynarray_fini(&prep);
   }

   mock_device_finish(&m);
}

static void
test_alias_placed_heap_no_reset_or_decompress_thrash(void)
{
   /* Regression test for the G15S Cyberpunk 2077 / D3D12 placed-heap thrash:
    * placed COLOR_ATTACHMENT | STORAGE targets created with
    * VK_IMAGE_CREATE_ALIAS_BIT overlap in VkDeviceMemory heaps. Disjoint
    * placed targets compress on Gen9; when incompatible shapes overlap in the
    * same heap, the first image pins permanently demoted and subsequent
    * incompatible binds uncompress in place at vkBindImageMemory2 time,
    * keeping steady-state decompresses at zero across all native Gen9 chips
    * while non-ALIAS_BIT committed storage+RT and ALIAS_BIT pure-RT targets
    * remain compressed. */
   const enum agx_chip gen9_chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(gen9_chips); ++c) {
      struct mock_device m;
      mock_device_init(&m, gen9_chips[c]);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      /* Single-layer RGBA16F, B10G11R11, and layered 2D-array RGBA16F placed
       * RT+UAV resources (the shapes that drove pre=7/8/17/20 thrashing). */
      VkImageCreateInfo ci_single =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci_single.flags = VK_IMAGE_CREATE_ALIAS_BIT;

      VkImageCreateInfo ci_r11 =
         base_storage_rt_info(VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      ci_r11.flags = VK_IMAGE_CREATE_ALIAS_BIT;

      VkImageCreateInfo ci_layered =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci_layered.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ci_layered.arrayLayers = 6;
      ci_layered.mipLevels = 4;

      VkImageCreateInfo ci_committed =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);

      VkImageCreateInfo ci_alias_rt_only =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci_alias_rt_only.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ci_alias_rt_only.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT;

      VkImage h_single = VK_NULL_HANDLE, h_r11 = VK_NULL_HANDLE,
              h_layered = VK_NULL_HANDLE, h_committed = VK_NULL_HANDLE,
              h_rt_only = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci_single, NULL, &h_single) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci_r11, NULL, &h_r11) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci_layered, NULL, &h_layered) ==
             VK_SUCCESS);
      assert(hk_CreateImage(device, &ci_committed, NULL, &h_committed) ==
             VK_SUCCESS);
      assert(hk_CreateImage(device, &ci_alias_rt_only, NULL, &h_rt_only) ==
             VK_SUCCESS);

      struct hk_image *placed[3] = {
         hk_image_from_handle(h_single),
         hk_image_from_handle(h_r11),
         hk_image_from_handle(h_layered),
      };
      VkImage placed_h[3] = {h_single, h_r11, h_layered};
      struct hk_image *committed = hk_image_from_handle(h_committed);
      struct hk_image *rt_only = hk_image_from_handle(h_rt_only);

      /* Committed non-ALIAS_BIT storage+RT stays compressed; ALIAS_BIT pure-RT
       * (no STORAGE_BIT) stays compressed. */
      assert(committed->g17p_storage_decomp);
      assert(committed->planes[0].layout.compressed);
      assert(!rt_only->g17p_storage_decomp);
      assert(rt_only->planes[0].layout.compressed);

      /* ALIAS_BIT storage+RT placed targets initially compress so disjoint
       * placed resources get full Gen9 AGX3B bandwidth savings. When multiple
       * incompatible shapes bind overlapping on the same heap, the first image
       * stays compressed + permanently pin-demoted and incompatible subsequent
       * binds uncompress in place at bind time. */
      struct hk_device_memory shared_heap = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(placed); ++i) {
         assert(placed[i]->g17p_storage_decomp);
         assert(placed[i]->planes[0].layout.compressed);
         placed[i]->planes[0].addr = UINT64_C(0xA000000000);
         placed[i]->planes[0].mem = &shared_heap;
         placed[i]->planes[0].bo_offset_B = 0;
         hk_g17p_storage_note_image_bind_ex(m.dev, &shared_heap, placed[i], 0,
                                            placed[i]->planes[0].layout.size_B,
                                            true);
         hk_g17p_storage_note_storage_view(m.dev, placed[i]);
      }

      /* placed[0] is permanently pin-demoted; placed[1] & placed[2] have
       * incompatible layouts so they uncompressed at bind time. */
      assert(placed[0]->g17p_storage_decomp);
      assert(placed[0]->planes[0].layout.compressed);
      assert(p_atomic_read(&placed[0]->g17p_storage_has_va_alias) == 1);
      assert(p_atomic_read(&placed[0]->g17p_storage_demote_pinned) == 1);
      assert(p_atomic_read(&placed[0]->g17p_storage_demoted) == 1);
      for (unsigned i = 1; i < ARRAY_SIZE(placed); ++i) {
         assert(!placed[i]->g17p_storage_decomp);
         assert(!placed[i]->planes[0].layout.compressed);
      }

      /* Simulate multi-CB placed-heap reuse across frames: incompatible
       * placed[1..2] emit BAR_NONE everywhere; placed[0] takes a single
       * metadata-only BAR_RESET on first UNDEFINED activation (zero
       * decompresses!), then stays uncompressed in steady state with zero
       * decompresses and zero submit-time preps. */
      struct hk_cmd_buffer cb1 = {0}, cb2 = {0};
      cb1.vk.base.device = &m.dev->vk;
      cb2.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb1.g17p_storage);
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* First UNDEFINED activation of placed[0]: single metadata reset. */
      {
         bool acq = false;
         VkImageMemoryBarrier2 b_undef_rt = make_img_barrier(
            placed_h[0], VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, placed[0],
                                                 &b_undef_rt, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cb1, placed[0], 0, 1, 0, 1);
         assert(hk_g17p_storage_should_write_uncompressed(&cb1, placed[0], 0, 1,
                                                          0, 1));
         VkImageMemoryBarrier2 b_rt_gen = make_img_barrier(
            placed_h[0], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, placed[0],
                                                 &b_rt_gen, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
      }

      for (unsigned i = 1; i < ARRAY_SIZE(placed); ++i) {
         bool acq = false;
         VkImageMemoryBarrier2 b_undef_rt = make_img_barrier(
            placed_h[i], VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkImageMemoryBarrier2 b_undef_gen = make_img_barrier(
            placed_h[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         VkImageMemoryBarrier2 b_rt_gen = make_img_barrier(
            placed_h[i], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         VkImageMemoryBarrier2 b_gen_gen = make_img_barrier(
            placed_h[i], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
               VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

         assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, placed[i],
                                                 &b_undef_rt, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, placed[i],
                                                 &b_undef_gen, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         assert(hk_g17p_storage_classify_barrier(&cb1.g17p_storage, placed[i],
                                                 &b_rt_gen, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         assert(hk_g17p_storage_classify_barrier(&cb2.g17p_storage, placed[i],
                                                 &b_gen_gen, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         assert(!hk_g17p_storage_should_write_uncompressed(
            &cb1, placed[i], 0, placed[i]->vk.mip_levels, 0,
            placed[i]->vk.array_layers));
      }

      assert(!hk_g17p_storage_cmd_needs_flush(&cb1.g17p_storage));
      cb2.g17p_storage.uses_storage_shader = true;
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
      assert(prep.size == 0);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->stats.decompresses) == 0);

      hk_g17p_storage_dev_forget_memory(m.dev, &shared_heap);
      for (unsigned i = 0; i < ARRAY_SIZE(placed); ++i)
         placed[i]->planes[0].mem = NULL;
      hk_DestroyImage(device, h_single, NULL);
      hk_DestroyImage(device, h_r11, NULL);
      hk_DestroyImage(device, h_layered, NULL);
      hk_DestroyImage(device, h_committed, NULL);
      hk_DestroyImage(device, h_rt_only, NULL);
      hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }
}

static void
test_alias_storage_rt_compression_and_contrasting_workloads(void)
{
   /* (a) Disjoint placed ALIAS_BIT COLOR_ATTACHMENT | STORAGE targets in one
    * VkDeviceMemory (Subnautica-2-like 5-MRT 1296x840 GBuffer + 1296x840
    * SceneColor + 2x 4096x4096 MRTs): all stay compressed with zero aliasing,
    * full layout-hidden/dormant fast path, and zero submit-time overhead. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      const struct {
         VkFormat fmt;
         uint32_t w, h;
      } targets[8] = {
         {VK_FORMAT_R8G8B8A8_UNORM, 1296, 840},
         {VK_FORMAT_R8G8B8A8_UNORM, 1296, 840},
         {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1296, 840},
         {VK_FORMAT_R16G16B16A16_SFLOAT, 1296, 840},
         {VK_FORMAT_R8G8_UNORM, 1296, 840},
         {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1296, 840},
         {VK_FORMAT_R16G16B16A16_SFLOAT, 4096, 4096},
         {VK_FORMAT_R8G8B8A8_UNORM, 4096, 4096},
      };

      VkImage hs[8] = {0};
      struct hk_image *imgs[8] = {0};
      uint64_t off = 0;
      for (unsigned i = 0; i < 8; ++i) {
         VkImageCreateInfo ci = base_storage_rt_info(targets[i].fmt);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         ci.extent.width = targets[i].w;
         ci.extent.height = targets[i].h;
         assert(hk_CreateImage(device, &ci, NULL, &hs[i]) == VK_SUCCESS);
         imgs[i] = hk_image_from_handle(hs[i]);
         assert(imgs[i]->g17p_storage_decomp);
         assert(imgs[i]->planes[0].layout.compressed);
         const uint64_t sz = imgs[i]->planes[0].layout.size_B;
         imgs[i]->planes[0].mem = &heap;
         imgs[i]->planes[0].bo_offset_B = off;
         imgs[i]->planes[0].addr = UINT64_C(0xB000000000) + off;
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, imgs[i], off,
                                            off + sz, true);
         off = align64(off + sz, 65536);
      }

      for (unsigned i = 0; i < 8; ++i) {
         assert(imgs[i]->g17p_storage_decomp);
         assert(imgs[i]->planes[0].layout.compressed);
         assert(p_atomic_read(&imgs[i]->g17p_storage_has_va_alias) == 0);
         assert(p_atomic_read(&imgs[i]->g17p_storage_has_buf_alias) == 0);
         assert(p_atomic_read(&imgs[i]->g17p_storage_demote_pinned) == 0);
         assert(p_atomic_read(&imgs[i]->g17p_storage_demoted) == 0);
      }

      /* Render all 8 with layout_hidden=true -> all stay dormant/compressed;
       * cross-CB storage shader does not flush layout-hidden dormant RTs. */
      struct hk_cmd_buffer cb_rt = {0}, cb_uav = {0};
      cb_rt.vk.base.device = &m.dev->vk;
      cb_uav.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb_rt.g17p_storage);
      hk_g17p_storage_cmd_init(&cb_uav.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      for (unsigned i = 0; i < 8; ++i) {
         hk_g17p_storage_cmd_mark_dirty_ex(&cb_rt, imgs[i], 0, 1, 0, 1, true);
         hk_g17p_storage_cmd_note_alias_write(&cb_rt, imgs[i]);
      }
      assert(!hk_g17p_storage_cmd_needs_flush(&cb_rt.g17p_storage));
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_rt.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dormant_count) == 8);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);

      cb_uav.g17p_storage.uses_storage_shader = true;
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_uav.g17p_storage, &prep);
      assert(prep.size == 0);

      /* An isolated alias-write-only CB on a disjoint image must have zero
       * active g17p_storage submit state. */
      hk_g17p_storage_cmd_reset(&cb_rt.g17p_storage);
      hk_g17p_storage_cmd_note_alias_write(&cb_rt, imgs[0]);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_rt.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dormant_count) == 8);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      for (unsigned i = 0; i < 8; ++i) {
         imgs[i]->planes[0].mem = NULL;
         hk_DestroyImage(device, hs[i], NULL);
      }
      hk_g17p_storage_cmd_fini(&cb_rt.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb_uav.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (b1) Overlapping identical-shape ALIAS_BIT RT+UAV ping-pong (100 iters)
    * including content-preserving Render(I1) -> StorageRead(I3) across
    * identical-layout siblings: zero decompresses, zero resets after init,
    * zero 1->0->1 oscillation even with heavy render sweeps. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      VkImage h1 = VK_NULL_HANDLE, h3 = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &h1) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &h3) == VK_SUCCESS);
      struct hk_image *i1 = hk_image_from_handle(h1);
      struct hk_image *i3 = hk_image_from_handle(h3);
      const uint64_t sz = i1->planes[0].layout.size_B;

      i1->planes[0].mem = &heap;
      i1->planes[0].bo_offset_B = 0;
      i1->planes[0].addr = UINT64_C(0xB100000000);
      i3->planes[0].mem = &heap;
      i3->planes[0].bo_offset_B = 0;
      i3->planes[0].addr = UINT64_C(0xB100000000);

      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i1, 0, sz, true);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i3, 0, sz, true);

      /* Identical-layout siblings BOTH keep compressed layout and pin demoted
       * so Render(I1) <-> StorageRead(I3) shares identical ail geometry. */
      assert(i1->g17p_storage_decomp && i1->planes[0].layout.compressed);
      assert(i3->g17p_storage_decomp && i3->planes[0].layout.compressed);
      assert(p_atomic_read(&i1->g17p_storage_has_va_alias) == 1);
      assert(p_atomic_read(&i3->g17p_storage_has_va_alias) == 1);
      assert(p_atomic_read(&i1->g17p_storage_demote_pinned) == 1);
      assert(p_atomic_read(&i3->g17p_storage_demote_pinned) == 1);
      assert(p_atomic_read(&i1->g17p_storage_demoted) == 1);
      assert(p_atomic_read(&i3->g17p_storage_demoted) == 1);

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* Single initial UNDEFINED reset on I1 propagates clean metadata to
       * identical-layout sibling I3 at submit time! */
      bool acq = false;
      VkImageMemoryBarrier2 b_undef_1 = make_img_barrier(
         h1, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, i1, &b_undef_1,
                                              0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      hk_g17p_storage_cmd_mark_clean(&cb, i1, 0, 1, 0, 1);
      assert(hk_g17p_storage_should_write_uncompressed(&cb, i1, 0, 1, 0, 1));
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
             1u);
      assert(__atomic_load_n(&i3->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
             1u);

      /* 100 iterations of ping-pong Render(src) -> StorageRead(dst) + heavy
       * sweep counts: ZERO decompresses, ZERO resets, ZERO promotion. */
      for (unsigned iter = 0; iter < 100; ++iter) {
         struct hk_image *src = (iter & 1) ? i3 : i1;
         struct hk_image *dst = (iter & 1) ? i1 : i3;
         VkImage dst_h = (iter & 1) ? h1 : h3;

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         assert(hk_g17p_storage_should_write_uncompressed(&cb, src, 0, 1, 0, 1));
         hk_g17p_storage_cmd_note_alias_write_ex(&cb, src, true, true);
         VkImageMemoryBarrier2 b_uav = make_img_barrier(
            dst_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, dst, &b_uav,
                                                 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         cb.g17p_storage.uses_storage_shader = true;
         {
            const struct hk_g17p_storage_use use = {
               .image = src,
               .sweeps = 20,
               .rendered = true,
            };
            util_dynarray_append_typed(&cb.g17p_storage.uses,
                                       struct hk_g17p_storage_use, use);
         }
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&src->g17p_storage_demoted) == 1);
         assert(p_atomic_read(&dst->g17p_storage_demoted) == 1);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&i3->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
      }
      assert(p_atomic_read(&dev_st->stats.decompresses) == 0);
      assert(p_atomic_read(&dev_st->stats.promoted) == 0);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      i1->planes[0].mem = NULL;
      i3->planes[0].mem = NULL;
      hk_DestroyImage(device, h1, NULL);
      hk_DestroyImage(device, h3, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (b2) CP2077-like 10-image multi-shape transient heap (100 iterations):
    * R0 keeps compressed layout + permanent pin-demotion, R1..R9 uncompress at
    * bind time -> ZERO decompresses across 100 full-heap rotations. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      const struct {
         VkFormat fmt;
         uint32_t w, h, mips, layers;
      } shapes[10] = {
         {VK_FORMAT_R16G16B16A16_SFLOAT, 1280, 720, 1, 1},
         {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1280, 720, 1, 1},
         {VK_FORMAT_R8G8B8A8_UNORM, 1280, 720, 1, 1},
         {VK_FORMAT_R16G16_SFLOAT, 640, 360, 1, 1},
         {VK_FORMAT_R32_SFLOAT, 640, 360, 2, 1},
         {VK_FORMAT_R16G16B16A16_SFLOAT, 640, 360, 1, 2},
         {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1280, 720, 1, 1},
         {VK_FORMAT_R8G8_UNORM, 1280, 720, 2, 1},
         {VK_FORMAT_R8_UNORM, 1280, 720, 1, 4},
         {VK_FORMAT_R32G32B32A32_SFLOAT, 320, 180, 1, 1},
      };

      VkImage hs[10] = {0};
      struct hk_image *imgs[10] = {0};
      for (unsigned i = 0; i < 10; ++i) {
         VkImageCreateInfo ci = base_storage_rt_info(shapes[i].fmt);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         ci.extent.width = shapes[i].w;
         ci.extent.height = shapes[i].h;
         ci.mipLevels = shapes[i].mips;
         ci.arrayLayers = shapes[i].layers;
         assert(hk_CreateImage(device, &ci, NULL, &hs[i]) == VK_SUCCESS);
         imgs[i] = hk_image_from_handle(hs[i]);
         imgs[i]->planes[0].mem = &heap;
         imgs[i]->planes[0].bo_offset_B = 0;
         imgs[i]->planes[0].addr = UINT64_C(0xB200000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, imgs[i], 0,
                                            imgs[i]->planes[0].layout.size_B,
                                            true);
      }

      assert(imgs[0]->g17p_storage_decomp);
      assert(imgs[0]->planes[0].layout.compressed);
      assert(p_atomic_read(&imgs[0]->g17p_storage_demote_pinned) == 1);
      assert(p_atomic_read(&imgs[0]->g17p_storage_demoted) == 1);
      for (unsigned i = 1; i < 10; ++i) {
         assert(!imgs[i]->g17p_storage_decomp);
         assert(!imgs[i]->planes[0].layout.compressed);
      }

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      for (unsigned iter = 0; iter < 100; ++iter) {
         /* Cycle R0: UNDEFINED -> BAR_RESET (metadata-only, never decompress),
          * uncompressed EOT, then GENERAL UAV -> BAR_NONE. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         bool acq = false;
         VkImageMemoryBarrier2 b_undef_0 = make_img_barrier(
            hs[0], VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgs[0],
                                                 &b_undef_0, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cb, imgs[0], 0, 1, 0, 1);
         assert(hk_g17p_storage_should_write_uncompressed(&cb, imgs[0], 0, 1, 0,
                                                          1));
         VkImageMemoryBarrier2 b_gen_0 = make_img_barrier(
            hs[0], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgs[0],
                                                 &b_gen_0, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);

         /* Next, an incompatible alias R[1..9] overwrites the heap: zero
          * barriers/preps on R[k], and invalidates R0's uncomp_mips cleanly. */
         unsigned k = 1 + (iter % 9);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_undef_k = make_img_barrier(
            hs[k], VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, imgs[k],
                                                 &b_undef_k, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         hk_g17p_storage_cmd_note_alias_write(&cb, imgs[k]);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&imgs[0]->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         assert(p_atomic_read(&imgs[0]->g17p_storage_demoted) == 1);
      }
      assert(p_atomic_read(&dev_st->stats.decompresses) == 0);
      assert(p_atomic_read(&dev_st->stats.promoted) == 0);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      for (unsigned i = 0; i < 10; ++i) {
         imgs[i]->planes[0].mem = NULL;
         hk_DestroyImage(device, hs[i], NULL);
      }
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (c) VkBuffer overlapping ALIAS_BIT storage RT (both bind orders, active +
    * dormant dirty promotion + read-only buffer submit flush, disjoint buffer
    * non-aliasing, and HOST_VISIBLE ALIAS_BIT drain safety). */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      /* c1: Buffer binds first -> overlapping ALIAS_BIT image uncompresses at
       * bind time. */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         const uint64_t sz = img->planes[0].layout.size_B;

         struct hk_buffer buf = {0};
         buf.vk.size = sz;
         hk_g17p_storage_note_buffer_bind(m.dev, &heap, &buf, 0, sz);

         img->planes[0].mem = &heap;
         img->planes[0].bo_offset_B = 0;
         img->planes[0].addr = UINT64_C(0xB300000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0, sz, true);

         assert(!img->g17p_storage_decomp);
         assert(!img->planes[0].layout.compressed);
         assert(p_atomic_read(&img->g17p_storage_has_buf_alias) == 1);
         assert(p_atomic_read(&dev_st->stats.uncomp_bind_buf_alias) >= 1);

         hk_g17p_storage_dev_forget_buffer(m.dev, &buf);
         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img->planes[0].mem = NULL;
         hk_DestroyImage(device, img_h, NULL);
      }

      /* c2: Image binds & renders compressed (one active dirty, one dormant
       * layout-hidden), then late overlapping VkBuffer binds on non-HOST_VISIBLE
       * heap -> both pin-demote, dormant promotes to dirty with force_flush,
       * and a read-only buffer submit (uses_storage_shader=false,
       * writes_buffer_mem=false) flushes 1 safety decompress for each! */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage h_act = VK_NULL_HANDLE, h_dorm = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h_act) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h_dorm) == VK_SUCCESS);
         struct hk_image *i_act = hk_image_from_handle(h_act);
         struct hk_image *i_dorm = hk_image_from_handle(h_dorm);
         const uint64_t sz = i_act->planes[0].layout.size_B;
         const uint64_t off2 = align64(sz, 65536);

         i_act->planes[0].mem = &heap;
         i_act->planes[0].bo_offset_B = 0;
         i_act->planes[0].addr = UINT64_C(0xB400000000);
         i_dorm->planes[0].mem = &heap;
         i_dorm->planes[0].bo_offset_B = off2;
         i_dorm->planes[0].addr = UINT64_C(0xB400000000) + off2;
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i_act, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i_dorm, off2,
                                            off2 + sz, true);
         hk_g17p_storage_note_storage_view(m.dev, i_act);

         struct hk_cmd_buffer cb_rt = {0}, cb_ro_buf = {0};
         cb_rt.vk.base.device = &m.dev->vk;
         cb_ro_buf.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb_rt.g17p_storage);
         hk_g17p_storage_cmd_init(&cb_ro_buf.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         hk_g17p_storage_cmd_mark_dirty_ex(&cb_rt, i_act, 0, 1, 0, 1, false);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb_rt, i_dorm, 0, 1, 0, 1, true);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_rt.g17p_storage,
                                             &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         assert(p_atomic_read(&dev_st->dormant_count) == 1);

         /* Late overlapping VkBuffer bind covering both images. */
         struct hk_buffer buf_ov = {0};
         buf_ov.vk.size = off2 + sz;
         hk_g17p_storage_note_buffer_bind(m.dev, &heap, &buf_ov, 0, off2 + sz);

         assert(p_atomic_read(&i_act->g17p_storage_has_buf_alias) == 1);
         assert(p_atomic_read(&i_dorm->g17p_storage_has_buf_alias) == 1);
         assert(p_atomic_read(&i_act->g17p_storage_demote_pinned) == 1);
         assert(p_atomic_read(&i_dorm->g17p_storage_demote_pinned) == 1);
         assert(p_atomic_read(&i_act->g17p_storage_demoted) == 1);
         assert(p_atomic_read(&i_dorm->g17p_storage_demoted) == 1);
         assert(p_atomic_read(&dev_st->dormant_count) == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);

         /* Read-only buffer submit (uses_storage_shader=false,
          * writes_buffer_mem=false) MUST flush both force_flush entries! */
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_ro_buf.g17p_storage,
                                             &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 2);
         bool seen_act = false, seen_dorm = false;
         util_dynarray_foreach(&prep, struct hk_g17p_storage_dirty_entry, pe) {
            assert(!pe->reset_only);
            if (pe->image == i_act)
               seen_act = true;
            if (pe->image == i_dorm)
               seen_dorm = true;
         }
         assert(seen_act && seen_dorm);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);
         util_dynarray_clear(&prep);

         /* Subsequent submit has 0 preps. */
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_ro_buf.g17p_storage,
                                             &prep);
         assert(prep.size == 0);

         /* Teardown with dev_forget_memory BEFORE dev_forget_buffer must be
          * safe (no dangling pointers). */
         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         hk_g17p_storage_dev_forget_buffer(m.dev, &buf_ov);
         i_act->planes[0].mem = NULL;
         i_dorm->planes[0].mem = NULL;
         hk_DestroyImage(device, h_act, NULL);
         hk_DestroyImage(device, h_dorm, NULL);
         hk_g17p_storage_cmd_fini(&cb_rt.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb_ro_buf.g17p_storage);
         util_dynarray_fini(&prep);
      }

      /* c3: Disjoint VkBuffer on same non-HOST_VISIBLE heap in BOTH bind
       * orders -> zero false aliasing, image stays compressed. */
      for (unsigned order = 0; order < 2; ++order) {
         struct hk_device_memory heap = {0};
         rb_tree_init(&heap.image_va_binds);
         rb_tree_init(&heap.buffer_va_binds);
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         const uint64_t sz = img->planes[0].layout.size_B;
         const uint64_t boff = align64(sz, 65536);

         img->planes[0].mem = &heap;
         img->planes[0].bo_offset_B = 0;
         img->planes[0].addr = UINT64_C(0xB500000000);
         struct hk_buffer buf = {0};
         buf.vk.size = 65536;

         if (order == 0) {
            hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0, sz, true);
            hk_g17p_storage_note_buffer_bind(m.dev, &heap, &buf, boff,
                                             boff + 65536);
         } else {
            hk_g17p_storage_note_buffer_bind(m.dev, &heap, &buf, boff,
                                             boff + 65536);
            hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0, sz, true);
         }

         assert(img->g17p_storage_decomp);
         assert(img->planes[0].layout.compressed);
         assert(p_atomic_read(&img->g17p_storage_has_buf_alias) == 0);
         assert(p_atomic_read(&img->g17p_storage_demote_pinned) == 0);
         assert(!hk_g17p_storage_image_may_alias_buffer(img));

         hk_g17p_storage_dev_forget_buffer(m.dev, &buf);
         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img->planes[0].mem = NULL;
         hk_DestroyImage(device, img_h, NULL);
      }

      /* c4: Disjoint ALIAS_BIT storage+RT on HOST_VISIBLE memory uncompresses
       * at bind time so repeated LOAD_OP_LOAD passes never pay per-submit
       * trailing decompresses with zero benefit. */
      {
         struct hk_device_memory hv_heap = {0};
         hv_heap.host_visible = true;
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         struct hk_image *img = hk_image_from_handle(img_h);
         img->planes[0].mem = &hv_heap;
         img->planes[0].bo_offset_B = 0;
         img->planes[0].addr = UINT64_C(0xB600000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &hv_heap, img, 0,
                                            img->planes[0].layout.size_B, true);
         assert(!img->g17p_storage_decomp);
         assert(!img->planes[0].layout.compressed);
         assert(p_atomic_read(&dev_st->stats.uncomp_bind_host_vis) >= 1);

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;
         uint32_t decomps_before = p_atomic_read(&dev_st->stats.decompresses);
         for (unsigned iter = 0; iter < 10; ++iter) {
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, false);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage,
                                                &prep);
            assert(prep.size == 0);
         }
         assert(p_atomic_read(&dev_st->stats.decompresses) == decomps_before);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);

         hk_g17p_storage_dev_forget_memory(m.dev, &hv_heap);
         img->planes[0].mem = NULL;
         hk_DestroyImage(device, img_h, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
      }

      mock_device_finish(&m);
   }

   /* (d) Disjoint ALIAS_BIT image alternating single-pass RT-write /
    * imageStore: demotes rapidly at demote_threshold and stays demoted with 0
    * decompresses and 0 oscillation across 50 subsequent iterations. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].mem = &heap;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xB700000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0,
                                         img->planes[0].layout.size_B, true);
      hk_g17p_storage_note_storage_view(m.dev, img);

      /* Two single-sweep RT -> UAV cycles hit demote_threshold=2. */
      for (unsigned k = 0; k < 2; ++k) {
         hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
      }
      assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
      assert(p_atomic_read(&img->g17p_storage_demote_pinned) == 0);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
             1u);

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;
      uint32_t decomps_before = p_atomic_read(&dev_st->stats.decompresses);

      for (unsigned iter = 0; iter < 50; ++iter) {
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         assert(hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 0, 1));
         bool acq = false;
         VkImageMemoryBarrier2 b_uav = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_uav,
                                                 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         {
            const struct hk_g17p_storage_use use = {
               .image = img,
               .sweeps = 1,
               .exposures = 1,
               .rendered = true,
            };
            util_dynarray_append_typed(&cb.g17p_storage.uses,
                                       struct hk_g17p_storage_use, use);
         }
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
      }
      assert(p_atomic_read(&dev_st->stats.decompresses) == decomps_before);
      assert(p_atomic_read(&dev_st->stats.promoted) == 0);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img->planes[0].mem = NULL;
      hk_DestroyImage(device, img_h, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (e) Soundness edge cases:
    *   e1: Non-storage compressed RT P1 writing between CB record and submit
    *       of LOAD_OP_LOAD on I1 -> Step 3a upgrades to full decompress; AND
    *       intra-CB P1 write before I1 barrier/uncomp EOT blocks elision.
    *   e2: vkDestroyImage(I1) while I1 is dirty & identical sibling I3 is live
    *       -> transfers dirty entry to I3 so cross-CB storage shader flushes.
    *   e3: note_host_image_write & note_memory_sparse_alias invalidation. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      /* e1: Non-storage pure-RT compressed P1 vs storage+RT I1. */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci_i1 =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci_i1.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImageCreateInfo ci_p1 = ci_i1;
         ci_p1.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;

         VkImage h_i1 = VK_NULL_HANDLE, h_p1 = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_i1, NULL, &h_i1) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci_p1, NULL, &h_p1) == VK_SUCCESS);
         struct hk_image *i1 = hk_image_from_handle(h_i1);
         struct hk_image *p1 = hk_image_from_handle(h_p1);
         assert(i1->g17p_storage_decomp && i1->planes[0].layout.compressed);
         assert(!p1->g17p_storage_decomp && p1->planes[0].layout.compressed);

         const uint64_t sz = i1->planes[0].layout.size_B;
         i1->planes[0].mem = &heap;
         i1->planes[0].bo_offset_B = 0;
         i1->planes[0].addr = UINT64_C(0xB800000000);
         p1->planes[0].mem = &heap;
         p1->planes[0].bo_offset_B = 0;
         p1->planes[0].addr = UINT64_C(0xB800000000);
         /* Bind I1 first, then P1 so I1 stays compressed & pin-demoted. */
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i1, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, p1, 0, sz, true);
         hk_g17p_storage_note_decompress(m.dev, i1, 0, 1, 0, 1);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* Record cb_load with uncomp write (from_undef=false) while I1 is
          * clean, then submit cb_p1 writing P1 BEFORE cb_load submits! */
         struct hk_cmd_buffer cb_load = {0}, cb_p1 = {0}, cb_intra = {0};
         cb_load.vk.base.device = &m.dev->vk;
         cb_p1.vk.base.device = &m.dev->vk;
         cb_intra.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb_load.g17p_storage);
         hk_g17p_storage_cmd_init(&cb_p1.g17p_storage);
         hk_g17p_storage_cmd_init(&cb_intra.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         assert(hk_g17p_storage_should_write_uncompressed(&cb_load, i1, 0, 1, 0,
                                                          1));
         hk_g17p_storage_cmd_note_alias_write(&cb_p1, p1);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_p1.g17p_storage,
                                             &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         /* Submitting cb_load MUST emit full decompress (!reset_only). */
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_load.g17p_storage,
                                             &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == i1);
            assert(!pe->reset_only);
         }
         util_dynarray_clear(&prep);

         /* Intra-CB: I1 is clean (uncomp_mips == 1), then P1 writes inside the
          * same CB -> blocks uncomp write & forces BAR_RESET / BAR_DECOMPRESS. */
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         hk_g17p_storage_cmd_note_alias_write(&cb_intra, p1);
         assert(!hk_g17p_storage_should_write_uncompressed(&cb_intra, i1, 0, 1,
                                                           0, 1));
         bool acq = false;
         VkImageMemoryBarrier2 b_undef = make_img_barrier(
            h_i1, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkImageMemoryBarrier2 b_uav = make_img_barrier(
            h_i1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb_intra.g17p_storage, i1,
                                                 &b_undef, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         assert(hk_g17p_storage_classify_barrier(&cb_intra.g17p_storage, i1,
                                                 &b_uav, 0, &acq) ==
                HK_G17P_STORAGE_BAR_DECOMPRESS);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         i1->planes[0].mem = NULL;
         p1->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i1, NULL);
         hk_DestroyImage(device, h_p1, NULL);
         hk_g17p_storage_cmd_fini(&cb_load.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb_p1.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb_intra.g17p_storage);
         util_dynarray_fini(&prep);
      }

      /* e2: vkDestroyImage(I1) while I1 has dirty compressed tiles and
       * identical-layout sibling I3 is live transfers dirty entry to I3! */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage h1 = VK_NULL_HANDLE, h3 = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h1) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h3) == VK_SUCCESS);
         struct hk_image *i1 = hk_image_from_handle(h1);
         struct hk_image *i3 = hk_image_from_handle(h3);
         const uint64_t sz = i1->planes[0].layout.size_B;

         i1->planes[0].mem = &heap;
         i1->planes[0].bo_offset_B = 0;
         i1->planes[0].addr = UINT64_C(0xB900000000);
         i3->planes[0].mem = &heap;
         i3->planes[0].bo_offset_B = 0;
         i3->planes[0].addr = UINT64_C(0xB900000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i1, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i3, 0, sz, true);

         struct hk_cmd_buffer cb_rt = {0}, cb_uav = {0};
         cb_rt.vk.base.device = &m.dev->vk;
         cb_uav.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb_rt.g17p_storage);
         hk_g17p_storage_cmd_init(&cb_uav.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         /* Seed I3 with a reset_only dirty entry, then render I1 compressed so
          * dev_st->dirty has I3(reset_only) + I1(full). Destroying I1 MUST
          * transfer I1's full entry onto I3 and coalesce via dynarray_add_entry
          * into a single non-overlapping full entry on I3! */
         {
            const struct hk_g17p_storage_dirty_entry r_i3 = {
               .image = i3,
               .va_lo = i3->planes[0].addr,
               .va_hi = i3->planes[0].addr + sz,
               .base_mip = 0,
               .mip_count = 1,
               .base_layer = 0,
               .layer_count = 1,
               .reset_only = true,
            };
            util_dynarray_append_typed(&cb_rt.g17p_storage.dirty,
                                       struct hk_g17p_storage_dirty_entry,
                                       r_i3);
         }
         hk_g17p_storage_cmd_mark_dirty_ex(&cb_rt, i1, 0, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_rt.g17p_storage,
                                             &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);

         /* Destroy I1 while I3 is still alive: dirty entry transfers & merges
          * with I3's reset_only entry -> 1 full entry on I3! */
         hk_DestroyImage(device, h1, NULL);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);

         /* Next storage shader decompresses I3 cleanly! */
         cb_uav.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_uav.g17p_storage,
                                             &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == i3);
            assert(!pe->reset_only);
         }
         util_dynarray_clear(&prep);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         i3->planes[0].mem = NULL;
         hk_DestroyImage(device, h3, NULL);
         hk_g17p_storage_cmd_fini(&cb_rt.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb_uav.g17p_storage);
         util_dynarray_fini(&prep);
      }

      /* e3: Host image write & sparse memory alias invalidation. */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage h1 = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h1) == VK_SUCCESS);
         struct hk_image *i1 = hk_image_from_handle(h1);
         const uint64_t sz = i1->planes[0].layout.size_B;
         i1->planes[0].mem = &heap;
         i1->planes[0].bo_offset_B = 0;
         i1->planes[0].addr = UINT64_C(0xBA00000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i1, 0, sz, true);
         hk_g17p_storage_note_decompress(m.dev, i1, 0, 1, 0, 1);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* Host image write clears i1's own uncomp_mips. */
         hk_g17p_storage_note_host_image_write(m.dev, i1);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         /* Sparse image bind sets external alias + pins demoted; binding an
          * identical sibling afterwards MUST keep the same compressed layout
          * rather than diverging. */
         hk_g17p_storage_note_memory_sparse_alias(m.dev, &heap, false);
         assert(p_atomic_read(&i1->g17p_storage_has_external_alias) == 1);
         assert(p_atomic_read(&i1->g17p_storage_demote_pinned) == 1);
         assert(p_atomic_read(&i1->g17p_storage_has_buf_alias) == 0);

         VkImage h2 = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h2) == VK_SUCCESS);
         struct hk_image *i2 = hk_image_from_handle(h2);
         i2->planes[0].mem = &heap;
         i2->planes[0].bo_offset_B = 0;
         i2->planes[0].addr = UINT64_C(0xBA00000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i2, 0, sz, true);
         assert(i2->planes[0].layout.compressed ==
                i1->planes[0].layout.compressed);
         assert(i2->g17p_storage_decomp == i1->g17p_storage_decomp);
         assert(p_atomic_read(&i2->g17p_storage_demote_pinned) == 1);

         hk_g17p_storage_note_memory_sparse_alias(m.dev, &heap, true);
         assert(p_atomic_read(&i1->g17p_storage_has_buf_alias) == 1);
         assert(p_atomic_read(&i2->g17p_storage_has_buf_alias) == 1);
         assert(heap.g17p_storage_buf_binds_all_aliased);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         i1->planes[0].mem = NULL;
         i2->planes[0].mem = NULL;
         hk_DestroyImage(device, h1, NULL);
         hk_DestroyImage(device, h2, NULL);
      }

      /* e4: Same-CB real decompress on I1 followed by write to overlapping
       * incompatible alias J: decompresses replay MUST NOT restore I1's
       * evicted uncomp_mips, and next frame UNDEFINED emits BAR_RESET. */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci_i1 =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci_i1.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImageCreateInfo ci_j = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_j.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         ci_j.extent.width = 512;
         ci_j.extent.height = 512;

         VkImage h_i1 = VK_NULL_HANDLE, h_j = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_i1, NULL, &h_i1) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci_j, NULL, &h_j) == VK_SUCCESS);
         struct hk_image *i1 = hk_image_from_handle(h_i1);
         struct hk_image *j = hk_image_from_handle(h_j);
         i1->planes[0].mem = &heap;
         i1->planes[0].bo_offset_B = 0;
         i1->planes[0].addr = UINT64_C(0xBB00000000);
         j->planes[0].mem = &heap;
         j->planes[0].bo_offset_B = 0;
         j->planes[0].addr = UINT64_C(0xBB00000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, i1, 0,
                                            i1->planes[0].layout.size_B, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, j, 0,
                                            j->planes[0].layout.size_B, true);
         assert(i1->planes[0].layout.compressed &&
                !j->planes[0].layout.compressed);

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         /* Record decompress on I1 (populates decompresses + clean_after),
          * then write to overlapping alias J in the same CB. */
         struct hk_g17p_storage_dirty_entry dec_e = {
            .image = i1,
            .base_mip = 0,
            .mip_count = 1,
            .base_layer = 0,
            .layer_count = 1,
         };
         util_dynarray_append_typed(&cb.g17p_storage.decompresses,
                                    struct hk_g17p_storage_dirty_entry, dec_e);
         hk_g17p_storage_cmd_mark_clean(&cb, i1, 0, 1, 0, 1);
         hk_g17p_storage_cmd_note_alias_write(&cb, j);

         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         bool acq = false;
         VkImageMemoryBarrier2 b_undef = make_img_barrier(
            h_i1, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, i1, &b_undef,
                                                 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);

         /* e5: Record CB1 (writes J) and CB2 (samples J, then transitions I1
          * from UNDEFINED and renders I1) BEFORE submitting either. CB2 MUST
          * emit BAR_RESET in-place (after sampling J) and ZERO head prep when
          * submitted after CB1, so live J is never corrupted at CB2 head! */
         hk_g17p_storage_note_decompress(m.dev, i1, 0, 1, 0, 1);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         struct hk_cmd_buffer cb1 = {0}, cb2 = {0};
         cb1.vk.base.device = &m.dev->vk;
         cb2.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb1.g17p_storage);
         hk_g17p_storage_cmd_init(&cb2.g17p_storage);

         hk_g17p_storage_cmd_note_alias_write(&cb1, j);

         /* CB2 only reads J (no alias write in CB2), then transitions I1 from
          * UNDEFINED -> must emit BAR_RESET in-place and mark cmd_clean so
          * should_write_uncompressed adds ZERO head prep. */
         assert(hk_g17p_storage_classify_barrier(&cb2.g17p_storage, i1,
                                                 &b_undef, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cb2, i1, 0, 1, 0, 1);
         assert(hk_g17p_storage_should_write_uncompressed(&cb2, i1, 0, 1, 0, 1));
         assert(cb2.g17p_storage.uncomp_writes.size == 0);

         /* Submit CB1, then CB2: ZERO head preps on CB2! */
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb1.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&i1->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         i1->planes[0].mem = NULL;
         j->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i1, NULL);
         hk_DestroyImage(device, h_j, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
         hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
         util_dynarray_fini(&prep);
      }

      /* e6: Contrasting upload benchmark — 4,096 distinct disjoint bound upload
       * destinations with real UNDEFINED -> TRANSFER_DST barriers AND
       * note_alias_write calls recorded into one CB: O(1) hash dedup on BOTH
       * evict_vas_before_storage and evict_vas_after + O(1) submit
       * va_alias_gen check skips both 4,096-entry scans when no new alias
       * binds, and detects & evicts if an overlapping alias binds before
       * submit! */
      {
         const unsigned N = 4096;
         struct hk_device_memory heap = {0};
         struct hk_image *uploads = calloc(N, sizeof(*uploads));
         assert(uploads);

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         for (unsigned i = 0; i < N; ++i) {
            uploads[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
            uploads[i].plane_count = 1;
            uploads[i].vk.mip_levels = 1;
            uploads[i].vk.array_layers = 1;
            uploads[i].planes[0].mem = &heap;
            uploads[i].planes[0].bo_offset_B = (uint64_t)i * 4096;
            uploads[i].planes[0].layout.size_B = 4096;
            uploads[i].planes[0].addr = UINT64_C(0xBC00000000) + (uint64_t)i * 4096;
            hk_g17p_storage_note_image_bind_ex(m.dev, &heap, &uploads[i],
                                               (uint64_t)i * 4096,
                                               (uint64_t)(i + 1) * 4096, false);
         }
         for (unsigned i = 0; i < N; ++i) {
            VkImageMemoryBarrier2 bar = make_img_barrier(
               hk_image_to_handle(&uploads[i]), VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &bar,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep);
            hk_g17p_storage_cmd_note_alias_write(&cb, &uploads[i]);
            /* Repeated write to same destination hits O(1) dedup. */
            hk_g17p_storage_cmd_note_alias_write(&cb, &uploads[i]);
         }
         assert(util_dynarray_num_elements(&cb.g17p_storage.evict_vas_after,
                                           struct hk_g17p_storage_va_range) ==
                N);
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.evict_vas_before_storage,
                   struct hk_g17p_storage_va_range) == N);
         assert(cb.g17p_storage.evict_va_hash != NULL);
         assert(cb.g17p_storage.evict_va_before_hash != NULL);
         assert(!cb.g17p_storage.has_active_alias_write);
         assert(!cb.g17p_storage.has_active_before_alias_write);
         assert(cb.g17p_storage.alias_write_gen_valid);
         assert(cb.g17p_storage.alias_write_gen ==
                __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE));

         /* Submit while no alias exists: O(1) skip on both lists. */
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);

         /* Now bind an overlapping storage+RT image at upload #2048's offset
          * AFTER cb was recorded -> bumps va_alias_gen so submitting cb
          * catches the late alias and clears its uncomp_mips! */
         VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci.extent.width = 32;
         ci.extent.height = 32;
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage late_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &late_h) == VK_SUCCESS);
         struct hk_image *late = hk_image_from_handle(late_h);
         const uint64_t off = uploads[2048].planes[0].bo_offset_B;
         late->planes[0].mem = &heap;
         late->planes[0].bo_offset_B = off;
         late->planes[0].addr = uploads[2048].planes[0].addr;
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, late, off,
                                            off + late->planes[0].layout.size_B,
                                            false);
         assert(p_atomic_read(&uploads[2048].g17p_storage_has_va_alias) == 1);
         assert(cb.g17p_storage.alias_write_gen !=
                __atomic_load_n(&dev_st->va_alias_gen, __ATOMIC_ACQUIRE));
         hk_g17p_storage_note_decompress(m.dev, late, 0, 1, 0, 1);
         assert(__atomic_load_n(&late->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&late->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         late->planes[0].mem = NULL;
         hk_DestroyImage(device, late_h, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
         free(uploads);
      }

      /* e7: Two-queue identical-sibling foreign-queue protection — Q0 renders
       * I compressed (P1), binds identical sibling S, then renders S
       * compressed (P2). Once P1 retires while P2 is still live on Q0, Q1's
       * storage shader AND uncomp_write on I MUST both be blocked from
       * decompressing I while Q0 is still rendering S! Also verify plain Q1
       * CB skips dirty loop without touching live foreign entries. */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage h_i = VK_NULL_HANDLE, h_s = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h_s) == VK_SUCCESS);
         struct hk_image *img_i = hk_image_from_handle(h_i);
         struct hk_image *img_s = hk_image_from_handle(h_s);
         const uint64_t sz = img_i->planes[0].layout.size_B;

         img_i->planes[0].mem = &heap;
         img_i->planes[0].bo_offset_B = 0;
         img_i->planes[0].addr = UINT64_C(0xBD00000000);
         img_s->planes[0].mem = &heap;
         img_s->planes[0].bo_offset_B = 0;
         img_s->planes[0].addr = UINT64_C(0xBD00000000);

         struct hk_queue q0 = {0}, q1 = {0};
         q0.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q1.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q0.g17p_storage.queue_id = 1;
         q1.g17p_storage.queue_id = 2;

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         /* Step 1: Q0 binds I and renders I compressed at P1 (submit_id=1). */
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
         hk_g17p_storage_note_storage_view(m.dev, img_i);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 1, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         ((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)
            ->producer_point = 1;

         /* Step 2: Identical sibling S binds at offset 0 -> both pin demoted. */
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_s, 0, sz, true);
         assert(p_atomic_read(&dev_st->stats.pinned_alias) >= 2);

         /* Step 3: Q0 renders S compressed (LOAD) at P2 (submit_id=2). */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_s, 0, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 2, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);
         {
            struct hk_g17p_storage_dirty_entry *es = dev_st->dirty.data;
            for (unsigned k = 0; k < 2; ++k) {
               if (es[k].image == img_s)
                  es[k].producer_point = 2;
            }
         }

         /* Step 4: P1 retires while P2 is still in-flight on Q0. */
         p_atomic_set(&q0.drm.signalled_value, 1);

         /* Plain Q1 CB (no storage, no buf write, no uncomp write, no
          * force_flush): zero preps, leaves both entries intact. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 3, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);

         /* Step 5: Q1 submits storage-shader CB -> I@P1 MUST be blocked by
          * live foreign identical sibling S@P2 (0 preps!). */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         cb.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 4, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);

         /* Q1 submitting an uncomp_write on I while S@P2 is live MUST also be
          * blocked by subtract_live_foreign_slice (0 preps!). */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         {
            const struct hk_g17p_storage_dirty_entry uw = {
               .image = img_i,
               .va_lo = img_i->planes[0].addr,
               .va_hi = img_i->planes[0].addr + sz,
               .base_mip = 0,
               .mip_count = 1,
               .base_layer = 0,
               .layer_count = 1,
               .reset_only = false,
            };
            util_dynarray_append_typed(&cb.g17p_storage.uncomp_writes,
                                       struct hk_g17p_storage_dirty_entry, uw);
         }
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 5, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);

         /* Step 6: Once P2 retires on Q0, Q1 safely flushes with 1 deduplicated
          * decompress for both identical siblings! */
         p_atomic_set(&q0.drm.signalled_value, 2);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         cb.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 6, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);
         assert(p_atomic_read(&img_i->g17p_storage_dev_dirty) == 0);
         assert(p_atomic_read(&img_s->g17p_storage_dev_dirty) == 0);
         util_dynarray_clear(&prep);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img_i->planes[0].mem = NULL;
         img_s->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i, NULL);
         hk_DestroyImage(device, h_s, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
         util_dynarray_fini(&q0.g17p_storage.observed);
         util_dynarray_fini(&q1.g17p_storage.observed);
      }

      /* e7b: Disjoint mips of identical siblings MUST NOT block each other
       * across queues — Q0 renders I mip 0 (P1) and S mip 1 (P2); once P1
       * retires while P2 is still live on Q0, Q1 flushes ONLY I mip 0 and
       * keeps S mip 1 dirty! */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         ci.mipLevels = 2;
         VkImage h_i = VK_NULL_HANDLE, h_s = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h_s) == VK_SUCCESS);
         struct hk_image *img_i = hk_image_from_handle(h_i);
         struct hk_image *img_s = hk_image_from_handle(h_s);
         const uint64_t sz = img_i->planes[0].layout.size_B;

         img_i->planes[0].mem = &heap;
         img_i->planes[0].bo_offset_B = 0;
         img_i->planes[0].addr = UINT64_C(0xBE00000000);
         img_s->planes[0].mem = &heap;
         img_s->planes[0].bo_offset_B = 0;
         img_s->planes[0].addr = UINT64_C(0xBE00000000);

         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_s, 0, sz, true);

         struct hk_queue q0 = {0}, q1 = {0};
         q0.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q1.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q0.g17p_storage.queue_id = 10;
         q1.g17p_storage.queue_id = 11;

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         /* P1 on Q0: render I mip 0 compressed. */
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 1, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         ((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)
            ->producer_point = 1;

         /* P2 on Q0: render S mip 1 compressed. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_s, 1, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 2, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 2);
         {
            struct hk_g17p_storage_dirty_entry *es = dev_st->dirty.data;
            for (unsigned k = 0; k < 2; ++k) {
               if (es[k].image == img_s)
                  es[k].producer_point = 2;
            }
         }

         /* P1 retires while P2 is still live on Q0. */
         p_atomic_set(&q0.drm.signalled_value, 1);

         /* Q1 storage shader flushes I mip 0 cleanly without being blocked by
          * S mip 1, and leaves S mip 1 dirty! */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         cb.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 3, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == img_i && pe->base_mip == 0 &&
                   pe->mip_count == 1);
         }
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem = dev_st->dirty.data;
            assert(rem->image == img_s && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }
         util_dynarray_clear(&prep);

         /* Cleanup P2. */
         p_atomic_set(&q0.drm.signalled_value, 2);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         cb.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 4, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);
         util_dynarray_clear(&prep);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img_i->planes[0].mem = NULL;
         img_s->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i, NULL);
         hk_DestroyImage(device, h_s, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
         util_dynarray_fini(&q0.g17p_storage.observed);
         util_dynarray_fini(&q1.g17p_storage.observed);
      }

      /* e8a: UNDEFINED on identical sibling S drops I's stale dirty entry:
       *   1. Q0 renders I compressed at P1 (unsignalled -> I in dev_st->dirty).
       *   2. S binds as identical sibling (both pinned demoted).
       *   3. Q0 submits P2: S UNDEFINED -> COLOR_ATTACHMENT (BAR_RESET +
       *      mark_clean(S)) + uncompressed render of S (no dirty/uncomp_writes).
       *   4. P1 retires while P2 is still running.
       *   5. Q1 submits storage-shader CB -> 0 preps (I is already gone!). */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage h_i = VK_NULL_HANDLE, h_s = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h_s) == VK_SUCCESS);
         struct hk_image *img_i = hk_image_from_handle(h_i);
         struct hk_image *img_s = hk_image_from_handle(h_s);
         const uint64_t sz = img_i->planes[0].layout.size_B;

         img_i->planes[0].mem = &heap;
         img_i->planes[0].bo_offset_B = 0;
         img_i->planes[0].addr = UINT64_C(0xBF00000000);
         img_s->planes[0].mem = &heap;
         img_s->planes[0].bo_offset_B = 0;
         img_s->planes[0].addr = UINT64_C(0xBF00000000);

         struct hk_queue q0 = {0}, q1 = {0};
         q0.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q1.g17p_storage.observed = UTIL_DYNARRAY_INIT;
         q0.g17p_storage.queue_id = 20;
         q1.g17p_storage.queue_id = 21;

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         /* 1. Q0 renders I compressed at P1. */
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
         hk_g17p_storage_note_storage_view(m.dev, img_i);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 1, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 1, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         ((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)
            ->producer_point = 1;

         /* 2. S binds as identical sibling -> both pinned demoted. */
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_s, 0, sz, true);
         assert(p_atomic_read(&img_i->g17p_storage_demoted) == 1);
         assert(p_atomic_read(&img_s->g17p_storage_demoted) == 1);

         /* 3. Q0 submits P2: S UNDEFINED -> COLOR_ATTACHMENT + BAR_RESET +
          *    mark_clean(S) + uncompressed render of S. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_undef_s = make_img_barrier(
            h_s, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkDependencyInfo dep_s = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef_s,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_s);
         bool acq = false;
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img_s,
                                                 &b_undef_s, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cb, img_s, 0, 1, 0, 1);
         assert(hk_g17p_storage_should_write_uncompressed(&cb, img_s, 0, 1, 0,
                                                          1));
         assert(cb.g17p_storage.uncomp_writes.size == 0);
         hk_g17p_storage_cmd_note_alias_write_ex(&cb, img_s, true, true);

         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 2, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);
         assert(p_atomic_read(&img_i->g17p_storage_dev_dirty) == 0);
         assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&img_s->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* 4 & 5. P1 retires while P2 runs -> Q1 storage shader gets 0 preps. */
         p_atomic_set(&q0.drm.signalled_value, 1);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         cb.g17p_storage.uses_storage_shader = true;
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 3, NULL,
                                                  &cb.g17p_storage, &prep,
                                                  NULL);
         assert(prep.size == 0);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img_i->planes[0].mem = NULL;
         img_s->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i, NULL);
         hk_DestroyImage(device, h_s, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
         util_dynarray_fini(&q0.g17p_storage.observed);
         util_dynarray_fini(&q1.g17p_storage.observed);
      }

      /* e8b: Two-mip identical siblings I & S — UNDEFINED on S mip 0 drops
       * ONLY I mip 0 (both cross-CB and intra-CB) while preserving I mip 1's
       * dirty entry and setting uncomp_mips bit 0 only! */
      {
         struct hk_device_memory heap = {0};
         VkImageCreateInfo ci =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
         ci.mipLevels = 2;
         VkImage h_i = VK_NULL_HANDLE, h_s = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
         assert(hk_CreateImage(device, &ci, NULL, &h_s) == VK_SUCCESS);
         struct hk_image *img_i = hk_image_from_handle(h_i);
         struct hk_image *img_s = hk_image_from_handle(h_s);
         const uint64_t sz = img_i->planes[0].layout.size_B;

         img_i->planes[0].mem = &heap;
         img_i->planes[0].bo_offset_B = 0;
         img_i->planes[0].addr = UINT64_C(0xC000000000);
         img_s->planes[0].mem = &heap;
         img_s->planes[0].bo_offset_B = 0;
         img_s->planes[0].addr = UINT64_C(0xC000000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_s, 0, sz, true);

         struct hk_cmd_buffer cb = {0};
         cb.vk.base.device = &m.dev->vk;
         hk_g17p_storage_cmd_init(&cb.g17p_storage);
         struct util_dynarray prep = UTIL_DYNARRAY_INIT;

         VkImageMemoryBarrier2 b_undef_s_m0 = make_img_barrier(
            h_s, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         b_undef_s_m0.subresourceRange.baseMipLevel = 0;
         b_undef_s_m0.subresourceRange.levelCount = 1;
         VkDependencyInfo dep_s_m0 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef_s_m0,
         };

         /* Part 1 (intra-CB): I mips 0..1 dirty, then S UNDEFINED on mip 0
          * keeps I mip 1 in cb.dirty! */
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 2, 0, 1, false);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_s_m0);
         hk_g17p_storage_cmd_mark_clean(&cb, img_s, 0, 1, 0, 1);
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem =
            cb.g17p_storage.dirty.data;
            assert(rem->image == img_i && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }

         /* Part 2 (cross-CB): I mips 0..1 dirty in dev_st->dirty, then next CB
          * runs S UNDEFINED on mip 0 -> I mip 0 dropped, I mip 1 kept, and
          * uncomp_mips == BIT(0)! */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 2, 0, 1, false);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_s_m0);
         bool acq = false;
         assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img_s,
                                                 &b_undef_s_m0, 0, &acq) ==
                HK_G17P_STORAGE_BAR_RESET);
         hk_g17p_storage_cmd_mark_clean(&cb, img_s, 0, 1, 0, 1);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED struct hk_g17p_storage_dirty_entry *rem = dev_st->dirty.data;
            assert(rem->image == img_i && rem->base_mip == 1 &&
                   rem->mip_count == 1);
         }
         assert(p_atomic_read(&img_i->g17p_storage_dev_dirty) == 1);
         assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&img_s->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* Also verify GENERAL decompress (mark_clean without UNDEFINED) on S
          * mip 1 cleans I mip 1 cleanly! */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_clean(&cb, img_s, 1, 1, 0, 1);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);
         assert(p_atomic_read(&img_i->g17p_storage_dev_dirty) == 0);
         assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 3u);

         hk_g17p_storage_dev_forget_memory(m.dev, &heap);
         img_i->planes[0].mem = NULL;
         img_s->planes[0].mem = NULL;
         hk_DestroyImage(device, h_i, NULL);
         hk_DestroyImage(device, h_s, NULL);
         hk_g17p_storage_cmd_fini(&cb.g17p_storage);
         util_dynarray_fini(&prep);
      }

      mock_device_finish(&m);
   }
}

static void
test_alias_review_blocker_fixes_and_fastpaths(void)
{
   /* (a) Spilled tilebuffer eMRT render on identical sibling J mip 0 must
    * clean I's dirty mip 0 and set uncomp_mips bit 0 on both I and J without
    * disturbing I's disjoint dirty mip 1, while still evicting non-identical
    * overlapping alias K. Test both cross-CB and intra-CB paths. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ci.mipLevels = 2;
      VkImage h_i = VK_NULL_HANDLE, h_j = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &h_j) == VK_SUCCESS);
      struct hk_image *img_i = hk_image_from_handle(h_i);
      struct hk_image *img_j = hk_image_from_handle(h_j);
      const uint64_t sz = img_i->planes[0].layout.size_B;

      img_i->planes[0].mem = &heap;
      img_i->planes[0].bo_offset_B = 0;
      img_i->planes[0].addr = UINT64_C(0xD000000000);
      img_j->planes[0].mem = &heap;
      img_j->planes[0].bo_offset_B = 0;
      img_j->planes[0].addr = UINT64_C(0xD000000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_j, 0, sz, true);

      struct hk_image_view iv_j0 = {0};
      iv_j0.vk.image = &img_j->vk;
      iv_j0.vk.base_mip_level = 0;
      iv_j0.vk.level_count = 1;
      iv_j0.vk.base_array_layer = 0;
      iv_j0.vk.layer_count = 1;

      struct hk_rendering_state render = {0};
      render.color_att_count = 1;
      render.active_color_mask = 1u;
      render.layer_count = 1;
      render.color_att[0].iview = &iv_j0;
      render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
      render.color_att[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render.tilebuffer.spilled[0] = true;

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* Cross-CB: I dirty on mips 0..1 -> J spilled eMRT on mip 0. */
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 2, 0, 1, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_mark_render_dirty(&cb, &render, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *rem = dev_st->dirty.data;
         assert(rem->image == img_i && rem->base_mip == 1 &&
                rem->mip_count == 1);
      }
      assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* Intra-CB: I dirty on mips 0..1, then J spilled eMRT on mip 0 in the
       * same CB leaves only I mip 1 dirty! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 2, 0, 1, false);
      hk_g17p_storage_mark_render_dirty(&cb, &render, false);
      assert(util_dynarray_num_elements(&cb.g17p_storage.dirty,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *rem =
            cb.g17p_storage.dirty.data;
         assert(rem->image == img_i && rem->base_mip == 1 &&
                rem->mip_count == 1);
      }

      /* Non-identical overlapping alias K is evicted by J's spilled render. */
      VkImageCreateInfo ci_k = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      ci_k.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      VkImage h_k = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci_k, NULL, &h_k) == VK_SUCCESS);
      struct hk_image *img_k = hk_image_from_handle(h_k);
      img_k->planes[0].mem = &heap;
      img_k->planes[0].bo_offset_B = 0;
      img_k->planes[0].addr = UINT64_C(0xD000000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_k, 0,
                                         img_k->planes[0].layout.size_B, false);
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_k, 0, 1, 0, 1, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&img_k->g17p_storage_dev_dirty) == 1);

      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_mark_render_dirty(&cb, &render, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&img_k->g17p_storage_dev_dirty) == 0);
      assert(__atomic_load_n(&img_k->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img_i->planes[0].mem = NULL;
      img_j->planes[0].mem = NULL;
      img_k->planes[0].mem = NULL;
      hk_DestroyImage(device, h_i, NULL);
      hk_DestroyImage(device, h_j, NULL);
      hk_DestroyImage(device, h_k, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (b) Uncompressed clear (libagx_fill_uint4 path) on pinned-demoted
    * identical sibling J preserves sibling I's uncomp_mips, cleans mip 0, and
    * preserves disjoint dirty mip 1 on I. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ci.mipLevels = 2;
      VkImage h_i = VK_NULL_HANDLE, h_j = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &h_j) == VK_SUCCESS);
      struct hk_image *img_i = hk_image_from_handle(h_i);
      struct hk_image *img_j = hk_image_from_handle(h_j);
      const uint64_t sz = img_i->planes[0].layout.size_B;

      img_i->planes[0].mem = &heap;
      img_i->planes[0].bo_offset_B = 0;
      img_i->planes[0].addr = UINT64_C(0xD100000000);
      img_j->planes[0].mem = &heap;
      img_j->planes[0].bo_offset_B = 0;
      img_j->planes[0].addr = UINT64_C(0xD100000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_j, 0, sz, true);

      /* Both mip 0 and mip 1 start uncompressed; then I renders mip 1
       * compressed -> mip 0 stays uncompressed, mip 1 is dirty. */
      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      hk_g17p_storage_cmd_mark_clean(&cb, img_i, 0, 2, 0, 1);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 3u);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 3u);

      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 1, 1, 0, 1, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* Pinned-demoted J clearing mip 0 selects libagx_fill_uint4 (fast_clear
       * == false) -> must keep uncomp_mips bit 0 on BOTH I and J and keep I
       * mip 1 dirty! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      assert(!hk_whole_layer_uses_fast_clear(&cb, img_j, 0, 0, 0, 1, true));
      hk_g17p_storage_cmd_note_alias_write_ex(&cb, img_j, true, true);
      hk_g17p_storage_cmd_mark_clean(&cb, img_j, 0, 1, 0, 1);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *rem = dev_st->dirty.data;
         assert(rem->image == img_i && rem->base_mip == 1 &&
                rem->mip_count == 1);
      }
      assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img_i->planes[0].mem = NULL;
      img_j->planes[0].mem = NULL;
      hk_DestroyImage(device, h_i, NULL);
      hk_DestroyImage(device, h_j, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (c) Bit-exact B10G11R11_UFLOAT_PACK32 ALIAS_BIT full-mip vs partial-rect
    * upload tracking across identical siblings I and J. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci =
         base_storage_rt_info(VK_FORMAT_B10G11R11_UFLOAT_PACK32);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ci.mipLevels = 2;
      VkImage h_i = VK_NULL_HANDLE, h_j = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &h_j) == VK_SUCCESS);
      struct hk_image *img_i = hk_image_from_handle(h_i);
      struct hk_image *img_j = hk_image_from_handle(h_j);
      assert(img_i->g17p_storage_decomp && img_i->planes[0].layout.compressed);
      assert(img_j->g17p_storage_decomp && img_j->planes[0].layout.compressed);
      const uint64_t sz = img_i->planes[0].layout.size_B;

      img_i->planes[0].mem = &heap;
      img_i->planes[0].bo_offset_B = 0;
      img_i->planes[0].addr = UINT64_C(0xD200000000);
      img_j->planes[0].mem = &heap;
      img_j->planes[0].bo_offset_B = 0;
      img_j->planes[0].addr = UINT64_C(0xD200000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_i, 0, sz, true);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_j, 0, sz, true);

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* I dirty on mips 0..1; J partial-rect R11 upload on mip 0 keeps I
       * dirty on mips 0..1 (untouched tiles remain compressed). */
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img_i, 0, 2, 0, 1, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_alias_write_ex(&cb, img_j, true, true);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Full-mip R11 upload on J mip 0 marks mip 0 clean, subtracting I mip 0
       * while preserving I mip 1 dirty and setting uncomp_mips bit 0 on both. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_alias_write_ex(&cb, img_j, true, true);
      hk_g17p_storage_cmd_mark_clean(&cb, img_j, 0, 1, 0, 1);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *rem = dev_st->dirty.data;
         assert(rem->image == img_i && rem->base_mip == 1 &&
                rem->mip_count == 1);
      }
      assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* Subsequent partial-rect R11 upload on clean mip 0 preserves uncomp_mips
       * bit 0 on both I and J. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_alias_write_ex(&cb, img_j, true, true);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(__atomic_load_n(&img_i->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      assert(__atomic_load_n(&img_j->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img_i->planes[0].mem = NULL;
      img_j->planes[0].mem = NULL;
      hk_DestroyImage(device, h_i, NULL);
      hk_DestroyImage(device, h_j, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (d) Disjoint ALIAS_BIT image with has_va_alias == 0 keeps UNDEFINED-reset
    * elision (zero extra resets/stream splits on placed RTs), and when an
    * identical sibling binds between record and submit (flipping has_va_alias
    * to 1), emit_uncomp_write_prep() upgrades reset_only to pixel-preserving
    * decompress (!prep.reset_only), after which subsequent barriers emit an
    * in-place reset instead of eliding. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci_alias =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci_alias.flags = VK_IMAGE_CREATE_ALIAS_BIT;

      VkImage h_alias = VK_NULL_HANDLE, h_late = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci_alias, NULL, &h_alias) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci_alias, NULL, &h_late) == VK_SUCCESS);
      struct hk_image *img_alias = hk_image_from_handle(h_alias);
      struct hk_image *img_late = hk_image_from_handle(h_late);
      const uint64_t sz = img_alias->planes[0].layout.size_B;

      img_alias->planes[0].mem = &heap;
      img_alias->planes[0].bo_offset_B = 0;
      img_alias->planes[0].addr = UINT64_C(0xD300000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_alias, 0, sz, true);
      hk_g17p_storage_note_storage_view(m.dev, img_alias);
      hk_g17p_storage_note_decompress(m.dev, img_alias, 0, 1, 0, 1);

      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* Part 1: Disjoint ALIAS_BIT image (has_va_alias == 0) elides UNDEFINED
       * -> GENERAL reset when proven uncompressed (no regression on placed
       * D3D12 targets). */
      bool acq = false, guard = false, reset_only = false;
      VkImageMemoryBarrier2 b_undef_alias = make_img_barrier(
         h_alias, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      assert(hk_g17p_storage_classify_barrier_ex(
                &cb.g17p_storage, img_alias, &b_undef_alias, 0, false, &acq,
                &guard, &reset_only) == HK_G17P_STORAGE_BAR_NONE);
      assert(guard && reset_only);
      hk_g17p_storage_cmd_note_skipped_range(
         &cb, img_alias, &b_undef_alias.subresourceRange, true);

      /* Part 2: Late-bind overlapping identical sibling onto img_alias's range
       * between record and submit -> has_va_alias flips to 1, uncomp_mips
       * clears to 0, and CB-head fallback MUST upgrade reset_only to
       * pixel-preserving decompress (!prep.reset_only)! */
      img_late->planes[0].mem = &heap;
      img_late->planes[0].bo_offset_B = 0;
      img_late->planes[0].addr = UINT64_C(0xD300000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img_late, 0, sz, true);
      assert(p_atomic_read(&img_alias->g17p_storage_has_va_alias) == 1);
      assert(__atomic_load_n(&img_alias->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);

      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         ASSERTED struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img_alias);
         assert(!pe->reset_only);
      }

      /* Part 3: Once VA-aliased (has_va_alias == 1), subsequent UNDEFINED
       * barriers emit an in-place reset rather than eliding. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      assert(hk_g17p_storage_classify_barrier_ex(
                &cb.g17p_storage, img_alias, &b_undef_alias, 0, false, &acq,
                &guard, &reset_only) == HK_G17P_STORAGE_BAR_RESET);
      assert(!guard);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img_alias->planes[0].mem = NULL;
      img_late->planes[0].mem = NULL;
      hk_DestroyImage(device, h_alias, NULL);
      hk_DestroyImage(device, h_late, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (e) Dedicated-buffer fast path and sound prerecorded-CB alias eviction
    *     across admitted == 0 -> admitted > 0 transitions:
    *   e1: Dedicated buffer allocation skips dev->g17p_storage_decomp.lock on
    *       bind and destroy (VUID-VkBindImageMemoryInfo-memory-01509).
    *   e2: Prerecorded CB writing unrelated image X (separate VkDeviceMemory)
    *       recorded while admitted == 0 MUST NOT drop live dirty entries for
    *       later-created identical aliases I/J when submitted.
    *   e3: Prerecorded CB writing overlapping plain image Y on the same heap
    *       while admitted == 0 MUST clear stale uncomp_mips on later-created
    *       clean compressed storage RT K when submitted. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      /* e1: Dedicated buffer skips tracking & lock on bind and destroy. */
      struct hk_buffer ded_buf = {0};
      ded_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      ded_buf.vk.size = 65536;
      struct hk_device_memory ded_mem = {0};
      ded_mem.dedicated_buffer = hk_buffer_to_handle(&ded_buf);
      hk_g17p_storage_note_buffer_bind(m.dev, &ded_mem, &ded_buf, 0,
                                       ded_buf.vk.size);
      assert(__atomic_load_n(&ded_buf.g17p_storage_buf_bind_tracked,
                             __ATOMIC_ACQUIRE) == 0u);
      assert(p_atomic_read(&ded_mem.g17p_storage_buf_bind_count) == 0);
      assert(!__atomic_load_n(&ded_mem.g17p_storage_buf_binds_all_aliased,
                              __ATOMIC_ACQUIRE));
      hk_g17p_storage_dev_forget_buffer(m.dev, &ded_buf);

      /* Record both prerecorded CBs while stats.admitted == 0. */
      assert(p_atomic_read(&dev_st->stats.admitted) == 0);
      struct hk_device_memory unrelated_mem = {0};
      struct hk_image img_x = {0};
      img_x.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_x.plane_count = 1;
      img_x.vk.mip_levels = 1;
      img_x.vk.array_layers = 1;
      img_x.planes[0].mem = &unrelated_mem;
      img_x.planes[0].bo_offset_B = 0;
      img_x.planes[0].layout.size_B = 65536;
      img_x.planes[0].addr = UINT64_C(0xD400000000);

      struct hk_device_memory overlap_mem = {0};
      struct hk_image img_y = {0};
      img_y.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_y.plane_count = 1;
      img_y.vk.mip_levels = 1;
      img_y.vk.array_layers = 1;
      img_y.planes[0].mem = &overlap_mem;
      img_y.planes[0].bo_offset_B = 0;
      img_y.planes[0].layout.size_B = 262144;
      img_y.planes[0].addr = UINT64_C(0xD600000000);

      struct hk_cmd_buffer cb_unrel = {0}, cb_overlap = {0}, cb_work = {0};
      cb_unrel.vk.base.device = &m.dev->vk;
      cb_overlap.vk.base.device = &m.dev->vk;
      cb_work.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cb_unrel.g17p_storage);
      hk_g17p_storage_cmd_init(&cb_overlap.g17p_storage);
      hk_g17p_storage_cmd_init(&cb_work.g17p_storage);
      hk_g17p_storage_cmd_note_alias_write(&cb_unrel, &img_x);
      hk_g17p_storage_cmd_note_alias_write(&cb_overlap, &img_y);

      /* Submitting cb_unrel while admitted == 0 and va_alias_gen == 0 is O(1)
       * no-op (no evictions). */
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_unrel.g17p_storage,
                                          &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->stats.alias_evicts) == 0);

      /* Now create identical ALIAS_BIT siblings I and J on ij_mem, render I
       * compressed, and submit the prerecorded cb_unrel (writing unrelated X):
       * I MUST remain dirty and the subsequent storage shader MUST decompress
       * I (prep count == 1). */
      struct hk_device_memory ij_mem = {0};
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      ci.flags = VK_IMAGE_CREATE_ALIAS_BIT;
      VkImage h_i = VK_NULL_HANDLE, h_j = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &h_i) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &h_j) == VK_SUCCESS);
      struct hk_image *img_i = hk_image_from_handle(h_i);
      struct hk_image *img_j = hk_image_from_handle(h_j);
      const uint64_t ij_sz = img_i->planes[0].layout.size_B;
      img_i->planes[0].mem = &ij_mem;
      img_i->planes[0].bo_offset_B = 0;
      img_i->planes[0].addr = UINT64_C(0xD500000000);
      img_j->planes[0].mem = &ij_mem;
      img_j->planes[0].bo_offset_B = 0;
      img_j->planes[0].addr = UINT64_C(0xD500000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &ij_mem, img_i, 0, ij_sz, true);
      hk_g17p_storage_note_image_bind_ex(m.dev, &ij_mem, img_j, 0, ij_sz, true);
      hk_g17p_storage_note_storage_view(m.dev, img_i);

      hk_g17p_storage_cmd_mark_dirty_ex(&cb_work, img_i, 0, 1, 0, 1, false);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_work.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Submit prerecorded unrelated CB -> I MUST NOT be evicted! */
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_unrel.g17p_storage,
                                          &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(p_atomic_read(&img_i->g17p_storage_dev_dirty) == 1);

      hk_g17p_storage_cmd_reset(&cb_work.g17p_storage);
      cb_work.g17p_storage.uses_storage_shader = true;
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_work.g17p_storage, &prep);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);

      /* e3: Create clean compressed storage RT K overlapping img_y on
       * overlap_mem (allow_uncompress = false), prove K clean (uncomp_mips ==
       * 1), then submit prerecorded cb_overlap writing Y -> K->uncomp_mips
       * MUST be cleared to 0! */
      VkImageCreateInfo ci_k = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      VkImage h_k = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci_k, NULL, &h_k) == VK_SUCCESS);
      struct hk_image *img_k = hk_image_from_handle(h_k);
      const uint64_t k_sz = img_k->planes[0].layout.size_B;
      img_k->planes[0].mem = &overlap_mem;
      img_k->planes[0].bo_offset_B = 0;
      img_k->planes[0].addr = UINT64_C(0xD600000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &overlap_mem, &img_y, 0,
                                         img_y.planes[0].layout.size_B, false);
      hk_g17p_storage_note_image_bind_ex(m.dev, &overlap_mem, img_k, 0, k_sz,
                                         false);
      hk_g17p_storage_note_storage_view(m.dev, img_k);
      hk_g17p_storage_note_decompress(m.dev, img_k, 0, 1, 0, 1);
      assert(__atomic_load_n(&img_k->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_overlap.g17p_storage,
                                          &prep);
      assert(__atomic_load_n(&img_k->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);

      hk_g17p_storage_dev_forget_memory(m.dev, &ij_mem);
      hk_g17p_storage_dev_forget_memory(m.dev, &overlap_mem);
      img_i->planes[0].mem = NULL;
      img_j->planes[0].mem = NULL;
      img_k->planes[0].mem = NULL;
      hk_DestroyImage(device, h_i, NULL);
      hk_DestroyImage(device, h_j, NULL);
      hk_DestroyImage(device, h_k, NULL);
      hk_g17p_storage_cmd_fini(&cb_unrel.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb_overlap.g17p_storage);
      hk_g17p_storage_cmd_fini(&cb_work.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }
}

static void
test_deferred_undef_rt_reset_and_adversarial_edges(void)
{
   /* (a) Zero-reset UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL / ATTACHMENT_OPTIMAL
    *     RT loop on non-demoted, non-aliased images (regular and disjoint
    *     ALIAS_BIT with has_va_alias == 0), including reusable CBs. */
   for (unsigned use_alias_bit = 0; use_alias_bit < 2; ++use_alias_bit) {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      if (use_alias_bit)
         ci.flags |= VK_IMAGE_CREATE_ALIAS_BIT;

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      const uint64_t sz = img->planes[0].layout.size_B;
      img->planes[0].mem = &heap;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xD400000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0, sz, true);
      hk_g17p_storage_note_storage_view(m.dev, img);
      assert(p_atomic_read(&img->g17p_storage_demoted) == 0);
      assert(p_atomic_read(&img->g17p_storage_has_va_alias) == 0);

      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      cb.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      const VkImageLayout att_layouts[2] = {
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      };
      for (unsigned frame = 0; frame < 4; ++frame) {
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         const VkImageLayout dst_layout = att_layouts[frame & 1];
         VkImageMemoryBarrier2 b_undef = make_img_barrier(
            img_h, VK_IMAGE_LAYOUT_UNDEFINED, dst_layout,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkDependencyInfo dep_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
         bool acq = false, guard = false, reset_only = false;
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, img, &b_undef, 0, false, &acq, &guard,
                   &reset_only) == HK_G17P_STORAGE_BAR_NONE);
         assert(!guard);
         assert(cb.g17p_storage.uncomp_writes.size == 0);
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *e =
               cb.g17p_storage.dirty.data;
            assert(e->image == img && e->reset_only && e->layout_hidden);
         }
         /* Unrelated storage shader sees layout_hidden == true -> zero flush! */
         assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
         hk_g17p_storage_flush_dirty_compute(&cb);
         assert(cb.g17p_storage.decompresses.size == 0);

         /* Compressed render overwrites tile metadata -> replaces reset_only=true
          * with reset_only=false, layout_hidden=true. */
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *e =
               cb.g17p_storage.dirty.data;
            assert(e->image == img && !e->reset_only && e->layout_hidden);
         }

         /* Transition to SHADER_READ_ONLY_OPTIMAL stays hidden, zero resets. */
         VkImageMemoryBarrier2 b_srv = make_img_barrier(
            img_h, dst_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
         VkDependencyInfo dep_srv = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_srv,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_srv);
         assert(hk_g17p_storage_classify_barrier(
                   &cb.g17p_storage, img, &b_srv, 0, &acq) ==
                HK_G17P_STORAGE_BAR_NONE);
         assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));

         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
      }

      /* Resubmitting the same recorded CB (SIMULTANEOUS_USE pattern) produces
       * zero prep resets or decompresses. */
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&img->g17p_storage_demoted) == 0);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img->planes[0].mem = NULL;
      hk_DestroyImage(device, img_h, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (b) No-render UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL -> GENERAL lazy reset
    *     flush (same-CB and cross-CB, both STORAGE_WRITE and SAMPLED_READ +
    *     storage shader, plus COLOR_ATTACHMENT -> SHADER_READ_ONLY_OPTIMAL and
    *     Step 5 skip_reset when already tile_uncompressed). */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      VkImageCreateInfo ci =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      img->planes[0].addr = UINT64_C(0xD410000000);
      hk_g17p_storage_note_storage_view(m.dev, img);

      struct vk_command_pool pool = { .queue_family_index = 0 };
      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      cb.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkDependencyInfo dep_undef = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      VkImageMemoryBarrier2 b_gen_storage = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      VkDependencyInfo dep_gen_storage = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_gen_storage,
      };
      VkImageMemoryBarrier2 b_gen_sampled = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      VkDependencyInfo dep_gen_sampled = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_gen_sampled,
      };
      bool acq = false, guard = false, reset_only = false;

      /* b1: Same-CB no-render UNDEFINED -> COLOR_ATTACHMENT -> GENERAL(STORAGE)
       *     must emit BAR_RESET (metadata-only reset without reading garbage
       *     contents or incrementing decompresses). */
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(hk_g17p_storage_classify_barrier_ex(
                &cb.g17p_storage, img, &b_undef, 0, false, &acq, &guard,
                &reset_only) == HK_G17P_STORAGE_BAR_NONE);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_storage);
      assert(hk_g17p_storage_classify_barrier_ex(
                &cb.g17p_storage, img, &b_gen_storage, 0, false, &acq, &guard,
                &reset_only) == HK_G17P_STORAGE_BAR_RESET);

      /* b2: Same-CB no-render UNDEFINED -> COLOR_ATTACHMENT -> GENERAL(SAMPLED)
       *     exposes the reset_only entry so storage shader flushes it! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(!hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_sampled);
      assert(hk_g17p_storage_classify_barrier(
                &cb.g17p_storage, img, &b_gen_sampled, 0, &acq) ==
             HK_G17P_STORAGE_BAR_NONE);
      assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *e =
            cb.g17p_storage.dirty.data;
         assert(e->image == img && e->reset_only && !e->layout_hidden);
      }

      /* b3: Cross-CB no-render UNDEFINED -> COLOR_ATTACHMENT leaves a hidden
       *     reset_only entry in dev_st->dirty; unrelated storage shader skips
       *     it, while CB2 exposing GENERAL(SAMPLED) + storage shader emits a
       *     reset_only prep before CB2! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Unrelated storage shader in CB2: stays hidden, zero prep. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* CB3 exposes GENERAL(SAMPLED) + storage shader -> prep emits reset_only! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_sampled);
      hk_g17p_storage_flush_dirty_compute(&cb);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* b4: Already tile_uncompressed (uncomp_mips == 1) contrasting workload:
       *     same-CB no-render UNDEFINED -> COLOR_ATTACHMENT -> GENERAL(STORAGE)
       *     and GENERAL(SAMPLED) + storage shader must stay at 0 resets, 0
       *     stalls, 0 st->dirty entries, and 0 preps (production order:
       *     note_barrier then brl_discard_init_prepare). */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      uint16_t dst_k = 0;
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
      assert(cb.g17p_storage.dirty.size == 0);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_storage);
      assert(!brl_discard_init_prepare(&cb, &dep_gen_storage, 0, &dst_k));
      assert(cb.g17p_storage.uncomp_writes.size != 0);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* Same-CB uncomp_mips == 1 UNDEFINED -> COLOR_ATT -> GENERAL(SAMPLED) +
       * storage shader: 0 st->dirty, 0 inline reset/flush, 0 preps. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_sampled);
      assert(!brl_discard_init_prepare(&cb, &dep_gen_sampled, 0, &dst_k));
      assert(cb.g17p_storage.dirty.size == 0);
      hk_g17p_storage_flush_dirty_compute(&cb);
      assert(cb.g17p_storage.clean.size == 0);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);

      /* b4b: Same-CB compressed render THEN UNDEFINED -> COLOR_ATTACHMENT
       *      (no 2nd render) while uncomp_mips was already 1 pre-CB
       *      (production order: note_barrier then brl_discard_init_prepare):
       *      dirty_in_cb must prevent Step 5 skip_reset from dropping the
       *      dirty reset_only entry and must clear uncomp_mips! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);
      assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* b4c: Cross-CB no-render UNDEFINED -> COLOR_ATT -> GENERAL(STORAGE):
       *      CB2 sees reset_only_mips == 1, elides inline BAR_DECOMPRESS with
       *      an uncomp_writes guard, and submit emits a metadata-only
       *      reset_only prep with 0 decompresses, 0 demotion, and 0 skip miss! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_storage);
      assert(!brl_discard_init_prepare(&cb, &dep_gen_storage, 0, &dst_k));
      assert(cb.g17p_storage.uncomp_writes.size != 0);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      assert(img->g17p_storage_decompress_count == 0);
      assert(__atomic_load_n(&img->g17p_storage_demoted, __ATOMIC_ACQUIRE) == 0u);
      assert(__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);
      assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                             __ATOMIC_ACQUIRE) == 0u);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      /* b4d: Race safety for cross-CB reset_only_mips: CB1 sets reset_only_mips,
       *      CB2 records COLOR_ATT -> GENERAL(STORAGE) eliding inline barrier,
       *      then CB_render renders compressed and submits BEFORE CB2 submits
       *      -> CB2's submit prep MUST emit a full decompress (!reset_only)! */
      __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                             __ATOMIC_ACQUIRE) == 1u);

      struct hk_cmd_buffer cb2 = {0};
      cb2.vk.base.device = &m.dev->vk;
      cb2.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb2.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb2, &dep_gen_storage);
      assert(!brl_discard_init_prepare(&cb2, &dep_gen_storage, 0, &dst_k));

      /* Intervening compressed render CB submits before CB2. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                             __ATOMIC_ACQUIRE) == 0u);

      /* Now CB2 submits -> full decompress (!reset_only) + skip_miss_decomp! */
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb2.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && !pe->reset_only);
      }
      assert(__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      hk_g17p_storage_cmd_fini(&cb2.g17p_storage);

      /* b4d2: Same-CB UNDEFINED -> COLOR_ATT -> GENERAL(STORAGE) while
       *       uncomp_mips == 1 AND skip_miss_decomp_mips == 1 (both before
       *       and after the single recovery): MUST emit BAR_RESET (never
       *       fall through to BAR_DECOMPRESS + demotion)! */
      for (unsigned pass = 0; pass < 2; ++pass) {
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips, 1u,
                          __ATOMIC_RELEASE);
         if (pass == 1)
            __atomic_store_n(&img->g17p_storage_skip_recovered_decomp_mips, 1u,
                             __ATOMIC_RELEASE);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_storage);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, img, &b_gen_storage, 0, false, &acq,
                   &guard, &reset_only) == HK_G17P_STORAGE_BAR_RESET);
      }
      __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips, 0u,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&img->g17p_storage_skip_recovered_decomp_mips, 0u,
                       __ATOMIC_RELEASE);

      /* b4e: has_deferred_clear == true on uncomp_mips == 1 must defeat
       *      already_uncomp and set dirty_in_cb so Step 5 keeps it dirty. */
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 1u);
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img, &b_undef, true,
                                                    false);
      assert(util_dynarray_num_elements(
                &cb.g17p_storage.dirty, struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *e =
            cb.g17p_storage.dirty.data;
         assert(e->reset_only && e->dirty_in_cb);
      }
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(__atomic_load_n(&img->g17p_storage_uncomp_mips,
                             __ATOMIC_ACQUIRE) == 0u);
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);

      /* b5: External signal drain also drains hidden reset_only entries. */
      __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
      struct hk_queue q0 = {0};
      hk_g17p_storage_queue_init(m.dev, &q0, false);
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q0, 1, NULL,
                                               &cb.g17p_storage, &prep, NULL);
      assert(prep.size == 0);
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q0, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && pe->reset_only);
      }
      hk_g17p_storage_queue_finish(m.dev, &q0);

      /* b6: Deferred BAR_RESET on
       *     COLOR_ATTACHMENT -> GENERAL(STORAGE) MUST widen srcStageMask to
       *     ALL_COMMANDS in brl_discard_init_prepare() when srcStageMask is
       *     NONE OR a narrow non-chaining stage (e.g. COMPUTE_SHADER_BIT),
       *     so prior render/sampled work on the queue is ordered before the
       *     metadata reset. */
      {
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
         const VkPipelineStageFlags2 src_cases[2] = {
            VK_PIPELINE_STAGE_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         };
         for (unsigned sc = 0; sc < 2; ++sc) {
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            memset(&cb.sync, 0, sizeof(cb.sync));
            /* B1: UNDEFINED -> COLOR_ATTACHMENT deferred (no transition). */
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
            assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
            /* B2: COLOR_ATTACHMENT -> GENERAL(STORAGE) materialises BAR_RESET. */
            VkImageMemoryBarrier2 b_mat = b_gen_storage;
            b_mat.srcStageMask = src_cases[sc];
            b_mat.srcAccessMask = VK_ACCESS_2_NONE;
            b_mat.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            VkDependencyInfo dep_mat = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_mat,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_mat);
            dst_k = 0;
            assert(brl_discard_init_prepare(&cb, &dep_mat, 0, &dst_k));
            assert(cb.g17p_storage.barrier_ops.size >= 1);
            assert(((const uint8_t *)cb.g17p_storage.barrier_ops.data)[0] ==
                   HK_G17P_STORAGE_BAR_RESET);
            assert((dst_k & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) ==
                   (HK_SYNC_COMPUTE | HK_SYNC_XFER));
            assert((dst_k & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG)) != 0);
            assert((cb.sync.brl_transition_carry & HK_SYNC_ALL) == HK_SYNC_ALL);
            assert((cb.sync.brl_transition_dep[HK_SYNC_VDM].prior &
                    HK_SYNC_GFX) != 0);
            cb.sync.brl_transition_active = false;
         }
      }

      /* b7: Cross-CB no-render after an earlier
       *     same-queue compressed render submit MUST subtract the dead
       *     same-queue full entry, set reset_only_mips, and route the next
       *     CB's COLOR_ATTACHMENT -> GENERAL(STORAGE) to a reset_only prep
       *     (no BAR_DECOMPRESS, no demotion, no skip_miss_decomp_mips).
       *     A live foreign-queue full entry MUST NOT be superseded. */
      {
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_reset_only_mips, 0u,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_skip_miss_decomp_mips, 0u,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&img->g17p_storage_demoted, 0u, __ATOMIC_RELEASE);
         struct hk_queue q_a = {0};
         struct hk_queue q_b = {0};
         hk_g17p_storage_queue_init(m.dev, &q_a, false);
         hk_g17p_storage_queue_init(m.dev, &q_b, false);

         /* Submit 1 on q_a: compressed render (!reset_only). */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q_a, 10, NULL,
                                                  &cb.g17p_storage, &prep, NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                                __ATOMIC_ACQUIRE) == 0u);

         /* Submit 2 on q_a: UNDEFINED -> COLOR_ATTACHMENT (no render). */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_undef, 0, &dst_k));
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q_a, 11, NULL,
                                                  &cb.g17p_storage, &prep, NULL);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* Submit 3 on q_a: COLOR_ATTACHMENT -> GENERAL(STORAGE) elides
          * BAR_DECOMPRESS at record time and emits a reset_only prep at submit. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_storage);
         guard = false;
         reset_only = false;
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, img, &b_gen_storage, 0, false, &acq,
                   &guard, &reset_only) == HK_G17P_STORAGE_BAR_NONE);
         assert(guard && !reset_only);
         hk_g17p_storage_cmd_note_skipped_range(
            &cb, img, &b_gen_storage.subresourceRange, reset_only);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q_a, 12, NULL,
                                                  &cb.g17p_storage, &prep, NULL);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == img && pe->reset_only);
         }
         assert(__atomic_load_n(&img->g17p_storage_skip_miss_decomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         assert(__atomic_load_n(&img->g17p_storage_demoted,
                                __ATOMIC_ACQUIRE) == 0u);

         /* Live foreign-queue full entry on q_b MUST NOT be superseded by
          * q_a's reset_only discard! */
         __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q_b, 20, NULL,
                                                  &cb.g17p_storage, &prep, NULL);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q_a, 21, NULL,
                                                  &cb.g17p_storage, &prep, NULL);
         assert(__atomic_load_n(&img->g17p_storage_reset_only_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         /* Both q_a and q_b have unretired overlapping entries on img, so clear
          * dev_st->dirty directly before b8 starts. */
         util_dynarray_clear(&dev_st->dirty);
         p_atomic_set(&dev_st->dirty_count, 0);
         p_atomic_set(&img->g17p_storage_dev_dirty, 0);

         /* b8: Forward+ MSAA resolve / exposed
          *     prior-frame dirty entry + deferred UNDEFINED + unrelated
          *     storage shader):
          *     - Submit an exposed full entry (layout_hidden=false, e.g. from
          *       MSAA direct resolve / block copy / GENERAL sampled-only).
          *     - Repeat >= 6 frames: UNDEFINED -> COLOR_ATTACHMENT (deferred)
          *       -> unrelated storage shader (uses_storage_shader=true) ->
          *       compressed render/resolve (mark_dirty, layout_hidden=false).
          *     - Assert ZERO CB-head decompress preps, decompresses == 0,
          *       demoted == 0 (never triggers spurious CB-head decompress or
          *       adaptive demotion of discarded contents!).
          *     - Also verify partial-mip overlap splits cleanly (uncovered mip
          *       still decompresses, covered mip does not) and a live
          *       foreign-queue exposed entry on q_b stays untouched. */
         {
            const uint64_t decomps_before =
               p_atomic_read(&dev_st->stats.decompresses);
            const uint64_t demoted_before =
               p_atomic_read(&dev_st->stats.demoted);
            __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);

            /* Frame 0: exposed full entry on q_a (layout_hidden = false). */
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty(&cb, img, 0, 1, 0, 1);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 30, NULL, &cb.g17p_storage, &prep, NULL);
            assert(prep.size == 0);
            assert(p_atomic_read(&dev_st->dirty_count) == 1);

            /* Frames 1..6: UNDEFINED->COLOR_ATT -> unrelated storage flush ->
             * compressed render/resolve (exposed) -> SHADER_READ_ONLY. */
            VkImageMemoryBarrier2 b_to_srv = make_img_barrier(
               img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            VkDependencyInfo dep_to_srv = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_to_srv,
            };
            for (uint64_t f = 0; f < 6; ++f) {
               hk_g17p_storage_cmd_reset(&cb.g17p_storage);
               hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
               assert(cb.g17p_storage.discard_before_storage.size != 0);
               /* Unrelated storage shader runs BEFORE render/resolve! */
               hk_g17p_storage_flush_dirty_compute(&cb);
               /* MSAA direct resolve marks dirty with layout_hidden=false. */
               hk_g17p_storage_cmd_mark_dirty(&cb, img, 0, 1, 0, 1);
               hk_g17p_storage_cmd_note_barrier(&cb, &dep_to_srv);
               util_dynarray_clear(&prep);
               hk_g17p_storage_dev_apply_cmd_state_full(
                  m.dev, dev_st, &q_a, 31 + f, NULL, &cb.g17p_storage, &prep,
                  NULL);
               assert(prep.size == 0);
               assert(p_atomic_read(&img->g17p_storage_demoted) == 0);
               assert(p_atomic_read(&dev_st->stats.decompresses) ==
                      decomps_before);
               assert(p_atomic_read(&dev_st->stats.demoted) == demoted_before);
            }
            hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q_a, &prep);

            /* Partial-mip overlap split: exposed mips 0..1 on q_a; next CB
             * defers UNDEFINED on mip 0 only, then runs unrelated storage
             * shader -> mip 1 MUST decompress, mip 0 MUST NOT! */
            VkImageCreateInfo ci_pm =
               base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
            ci_pm.mipLevels = 2;
            VkImage pm_h = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_pm, NULL, &pm_h) == VK_SUCCESS);
            struct hk_image *pm = hk_image_from_handle(pm_h);
            pm->planes[0].addr = UINT64_C(0xD418000000);
            hk_g17p_storage_note_storage_view(m.dev, pm);

            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty(&cb, pm, 0, 2, 0, 1);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 40, NULL, &cb.g17p_storage, &prep, NULL);
            assert(prep.size == 0);

            VkImageMemoryBarrier2 b_pm0_undef = make_img_barrier(
               pm_h, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            b_pm0_undef.subresourceRange.baseMipLevel = 0;
            b_pm0_undef.subresourceRange.levelCount = 1;
            VkDependencyInfo dep_pm0 = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_pm0_undef,
            };
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_pm0);
            hk_g17p_storage_flush_dirty_compute(&cb);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 41, NULL, &cb.g17p_storage, &prep, NULL);
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            {
               ASSERTED const struct hk_g17p_storage_dirty_entry *pe =
                  prep.data;
               assert(pe->image == pm && pe->base_mip == 1 &&
                      pe->mip_count == 1 && !pe->reset_only);
            }
            hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q_a, &prep);
            hk_DestroyImage(device, pm_h, NULL);

            /* Live foreign-queue exposed entry on q_b MUST stay untouched
             * (neither converted to reset_only nor hidden) by q_a's
             * discard_before_storage! */
            __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty(&cb, img, 0, 1, 0, 1);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_b, 50, NULL, &cb.g17p_storage, &prep, NULL);
            assert(prep.size == 0);

            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
            hk_g17p_storage_flush_dirty_compute(&cb);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 51, NULL, &cb.g17p_storage, &prep, NULL);
            /* q_b's live entry is not retired/observed by q_a, so it stays
             * intact (reset_only=false, layout_hidden=false) in dev_st->dirty. */
            bool saw_qb_exposed_full = false;
            util_dynarray_foreach(&dev_st->dirty,
                                  struct hk_g17p_storage_dirty_entry, e) {
               if (e->image == img && e->producer_queue == &q_b &&
                   !e->reset_only && !e->layout_hidden)
                  saw_qb_exposed_full = true;
            }
            assert(saw_qb_exposed_full);
            util_dynarray_clear(&dev_st->dirty);
            p_atomic_set(&dev_st->dirty_count, 0);
            p_atomic_set(&img->g17p_storage_dev_dirty, 0);

            /* Same-CB read-before-discard with exposed resolve: CB A renders img compressed
             * (SHADER_READ_ONLY); CB B samples img, discards via UNDEFINED ->
             * COLOR_ATTACHMENT, renders img, exposes COLOR_ATTACHMENT ->
             * GENERAL(SAMPLED), and dispatches a storage shader (moving img
             * into cmd_st->exposed). Step 2a runs before Step 2b so CB A's
             * entry stays hidden -> ZERO CB-head prep on img (no reset_only
             * prep that would clobber CB B's early compressed read, and no
             * wasted CB-head decompress!). */
            __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 60, NULL, &cb.g17p_storage, &prep, NULL);
            assert(prep.size == 0);
            assert(p_atomic_read(&dev_st->dirty_count) == 1);

            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_sampled);
            /* Simulate in-CB storage shader flushing st->dirty[img] in place
             * and moving img from st->exposing to st->exposed. */
            hk_g17p_storage_cmd_mark_clean(&cb, img, 0, 1, 0, 1);
            struct hk_g17p_storage_dirty_entry exp_img = {
               .image = img,
               .mip_count = 1,
               .layer_count = 1,
            };
            util_dynarray_append_typed(&cb.g17p_storage.exposed,
                                       struct hk_g17p_storage_dirty_entry,
                                       exp_img);
            cb.g17p_storage.uses_storage_shader = true;
            /* Clear clean_before_storage because in real execution the lazy
             * flush runs AFTER uses_storage_shader is set. */
            util_dynarray_clear(&cb.g17p_storage.clean_before_storage);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 61, NULL, &cb.g17p_storage, &prep, NULL);
            assert(prep.size == 0);
            assert(p_atomic_read(&dev_st->dirty_count) == 0);

            /* Trimmed mip + uncomp_writes guard and trimmed mip + exposed:
             * Record CB B while mip 1 is proven uncompressed; CB A submitted
             * first renders mip 1 compressed into dev_st->dirty. CB B samples
             * mip 1, discards the whole image (mip 1 trimmed into
             * discard_trimmed_before_storage), and then either:
             *  - B1: moves mip 1 COLOR_ATT -> GENERAL(STORAGE) (elided guard
             *    in uncomp_writes)
             *  - B2: moves mip 1 COLOR_ATT -> GENERAL(SAMPLED) + storage
             *    shader (mip 1 in exposed, no in-CB dirty entry).
             * In BOTH cases, Step 2b MUST leave dev_st->dirty[mip 1]
             * unconverted so Step 3 emits a FULL decompress prep
             * (reset_only == false), NEVER a reset_only prep! */
            VkImageCreateInfo ci_tb =
               base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
            ci_tb.extent = (VkExtent3D){ 1024, 1024, 1 };
            ci_tb.mipLevels = 4;
            VkImage tb_h = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_tb, NULL, &tb_h) == VK_SUCCESS);
            struct hk_image *tb = hk_image_from_handle(tb_h);
            tb->planes[0].addr = UINT64_C(0xD41C000000);
            hk_g17p_storage_note_storage_view(m.dev, tb);

            VkImageMemoryBarrier2 b_tb_undef = make_img_barrier(
               tb_h, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            b_tb_undef.subresourceRange.levelCount = 4;
            VkDependencyInfo dep_tb_undef = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_tb_undef,
            };

            /* B1: trimmed mip 1 + uncomp_writes guard */
            __atomic_store_n(&tb->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                             __ATOMIC_RELEASE);
            __atomic_store_n(&tb->g17p_storage_skip_miss_decomp_mips, 0u,
                             __ATOMIC_RELEASE);
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_tb_undef);
            assert(cb.g17p_storage.discard_trimmed_before_storage.size != 0);
            VkImageMemoryBarrier2 b_tb_m1_stor = make_img_barrier(
               tb_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            b_tb_m1_stor.subresourceRange.baseMipLevel = 1;
            b_tb_m1_stor.subresourceRange.levelCount = 1;
            VkDependencyInfo dep_tb_m1_stor = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_tb_m1_stor,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_tb_m1_stor);
            guard = false;
            reset_only = false;
            assert(hk_g17p_storage_classify_barrier_ex(
                      &cb.g17p_storage, tb, &b_tb_m1_stor, 0, false, &acq,
                      &guard, &reset_only) == HK_G17P_STORAGE_BAR_NONE);
            assert(guard && !reset_only);
            hk_g17p_storage_cmd_note_skipped_range(
               &cb, tb, &b_tb_m1_stor.subresourceRange, reset_only);

            /* Intervening CB A renders mip 1 compressed before CB B submits. */
            struct hk_cmd_buffer cb_a = {0};
            cb_a.vk.base.device = &m.dev->vk;
            cb_a.vk.pool = &pool;
            hk_g17p_storage_cmd_init(&cb_a.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb_a, tb, 1, 1, 0, 1, true);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 70, NULL, &cb_a.g17p_storage, &prep, NULL);
            assert(prep.size == 0);
            assert((__atomic_load_n(&tb->g17p_storage_uncomp_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(1)) == 0);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 71, NULL, &cb.g17p_storage, &prep, NULL);
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            {
               ASSERTED const struct hk_g17p_storage_dirty_entry *pe =
                  prep.data;
               assert(pe->image == tb && pe->base_mip == 1 &&
                      pe->mip_count == 1 && !pe->reset_only);
            }
            assert((__atomic_load_n(&tb->g17p_storage_skip_miss_decomp_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(1)) != 0);
            util_dynarray_clear(&dev_st->dirty);
            p_atomic_set(&dev_st->dirty_count, 0);

            /* B2: trimmed mip 1 + exposed (no in-CB dirty entry) */
            __atomic_store_n(&tb->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                             __ATOMIC_RELEASE);
            __atomic_store_n(&tb->g17p_storage_skip_miss_decomp_mips, 0u,
                             __ATOMIC_RELEASE);
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_tb_undef);
            VkImageMemoryBarrier2 b_tb_m1_samp = make_img_barrier(
               tb_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            b_tb_m1_samp.subresourceRange.baseMipLevel = 1;
            b_tb_m1_samp.subresourceRange.levelCount = 1;
            VkDependencyInfo dep_tb_m1_samp = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_tb_m1_samp,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_tb_m1_samp);
            hk_g17p_storage_flush_dirty_compute(&cb);

            /* Intervening CB A renders mip 1 compressed before CB B submits. */
            hk_g17p_storage_cmd_reset(&cb_a.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb_a, tb, 1, 1, 0, 1, true);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 72, NULL, &cb_a.g17p_storage, &prep, NULL);
            assert(prep.size == 0);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_a, 73, NULL, &cb.g17p_storage, &prep, NULL);
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            {
               ASSERTED const struct hk_g17p_storage_dirty_entry *pe =
                  prep.data;
               assert(pe->image == tb && pe->base_mip == 1 &&
                      pe->mip_count == 1 && !pe->reset_only);
            }
            hk_g17p_storage_cmd_fini(&cb_a.g17p_storage);
            util_dynarray_clear(&dev_st->dirty);
            p_atomic_set(&dev_st->dirty_count, 0);
            hk_DestroyImage(device, tb_h, NULL);
         }

         hk_g17p_storage_queue_finish(m.dev, &q_b);
         hk_g17p_storage_queue_finish(m.dev, &q_a);
      }

      hk_DestroyImage(device, img_h, NULL);
      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }

   /* (c) Partial subresource ranges, concurrent demotion/promotion races,
    *     QFOT release, and non-eligible images (demoted, u->sweeps > 0,
    *     VA-aliased, buffer-aliased, external-aliased) keeping BAR_RESET. */
   {
      struct mock_device m;
      mock_device_init(&m, AGX_CHIP_G17P);
      VkDevice device = hk_device_to_handle(m.dev);
      struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

      struct hk_device_memory heap = {0};
      VkImageCreateInfo ci =
         base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.mipLevels = 2;
      ci.flags |= VK_IMAGE_CREATE_ALIAS_BIT;

      VkImage img_h = VK_NULL_HANDLE, alias_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_CreateImage(device, &ci, NULL, &alias_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      struct hk_image *alias_img = hk_image_from_handle(alias_h);
      const uint64_t sz = img->planes[0].layout.size_B;
      img->planes[0].mem = &heap;
      img->planes[0].bo_offset_B = 0;
      img->planes[0].addr = UINT64_C(0xD420000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, img, 0, sz, true);
      hk_g17p_storage_note_storage_view(m.dev, img);

      struct vk_command_pool pool = {.queue_family_index = 0};
      struct hk_cmd_buffer cb = {0};
      cb.vk.base.device = &m.dev->vk;
      cb.vk.pool = &pool;
      hk_g17p_storage_cmd_init(&cb.g17p_storage);
      struct util_dynarray prep = UTIL_DYNARRAY_INIT;

      /* c1: Partial subresource — defer mips 0..1, render mip 0 only:
       *     mip 0 becomes reset_only=false, mip 1 stays reset_only=true!
       *     Exposing mip 1 alone resets mip 1 while keeping mip 0 hidden. */
      VkImageMemoryBarrier2 b_undef_all = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      b_undef_all.subresourceRange.levelCount = 2;
      VkDependencyInfo dep_all = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef_all,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_all);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
      assert(util_dynarray_num_elements(
                &cb.g17p_storage.dirty, struct hk_g17p_storage_dirty_entry) ==
             2);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);

      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      VkImageMemoryBarrier2 b_m1_gen = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      b_m1_gen.subresourceRange.baseMipLevel = 1;
      b_m1_gen.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_m1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_m1_gen,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_m1);
      hk_g17p_storage_flush_dirty_compute(&cb);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && pe->base_mip == 1 && pe->mip_count == 1 &&
                pe->reset_only);
      }
      /* mip 0 remains hidden & compressed (!reset_only) in dev_st->dirty. */
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *rem =
            dev_st->dirty.data;
         assert(rem->image == img && rem->base_mip == 0 && rem->mip_count == 1 &&
                !rem->reset_only && rem->layout_hidden);
      }
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);
      __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);

      /* c2: Concurrent demotion race between deferred UNDEFINED and render:
       *     should_write_uncompressed() sees cmd_dirty_overlaps() == true and
       *     stays compressed! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_all);
      __atomic_store_n(&img->g17p_storage_demoted, 1u, __ATOMIC_RELEASE);
      assert(!hk_g17p_storage_should_write_uncompressed(&cb, img, 0, 1, 0, 1));
      __atomic_store_n(&img->g17p_storage_demoted, 0u, __ATOMIC_RELEASE);

      /* c3: Concurrent promotion race between note_barrier (demoted==1) and
       *     brl_discard_init_prepare (demoted==0), PLUS multi-barrier
       *     VkDependencyInfo (pImageMemoryBarriers[0] UNDEFINED->COLOR_ATT
       *     mips 0..1, [1] COLOR_ATT->GENERAL(SAMPLED) mip 0):
       *     brl_discard_init_prepare() must NEVER clobber mip 0's
       *     layout_hidden=false back to true! */
      VkImageMemoryBarrier2 b_m0_gen = b_m1_gen;
      b_m0_gen.subresourceRange.baseMipLevel = 0;
      b_m0_gen.subresourceRange.levelCount = 1;
      VkImageMemoryBarrier2 multi_bars[2] = {b_undef_all, b_m0_gen};
      VkDependencyInfo dep_multi = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = multi_bars,
      };
      uint16_t dst_k = 0;

      /* c3a: Normal single-threaded multi-barrier VkDependencyInfo
       *      (same-CB flush AND cross-CB submit). */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_multi);
      assert(!brl_discard_init_prepare(&cb, &dep_multi, 0, &dst_k));
      {
         bool saw_m0_exposed = false, saw_m1_hidden = false;
         util_dynarray_foreach(&cb.g17p_storage.dirty,
                               struct hk_g17p_storage_dirty_entry, e) {
            assert(e->image == img && e->reset_only);
            if (e->base_mip == 0 && e->mip_count == 1 && !e->layout_hidden)
               saw_m0_exposed = true;
            if (e->base_mip == 1 && e->mip_count == 1 && e->layout_hidden)
               saw_m1_hidden = true;
         }
         assert(saw_m0_exposed && saw_m1_hidden);
      }
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(prep.size == 0);
      /* Next CB storage shader MUST flush exposed mip 0 (reset_only) while
       * leaving mip 1 hidden! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_flush_dirty_compute(&cb);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
      assert(util_dynarray_num_elements(
                &prep, struct hk_g17p_storage_dirty_entry) == 1);
      {
         ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == img && pe->base_mip == 0 && pe->mip_count == 1 &&
                pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);
      __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);

      /* c3b: Concurrent demoted 1 -> 0 race on multi-barrier VkDependencyInfo:
       *      note_barrier skips [0] and records [1] in st->exposing; then
       *      demoted flips 1 -> 0 before brl_discard_init_prepare -> replay of
       *      st->exposing keeps mip 0 exposed and mip 1 hidden! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      __atomic_store_n(&img->g17p_storage_demoted, 1u, __ATOMIC_RELEASE);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_multi);
      assert(cb.g17p_storage.dirty.size == 0);
      __atomic_store_n(&img->g17p_storage_demoted, 0u, __ATOMIC_RELEASE);
      assert(!brl_discard_init_prepare(&cb, &dep_multi, 0, &dst_k));
      assert(util_dynarray_num_elements(
                &cb.g17p_storage.dirty, struct hk_g17p_storage_dirty_entry) ==
             2);
      {
         bool saw_m0_exposed = false, saw_m1_hidden = false;
         util_dynarray_foreach(&cb.g17p_storage.dirty,
                               struct hk_g17p_storage_dirty_entry, e) {
            assert(e->image == img && e->reset_only);
            if (e->base_mip == 0 && e->mip_count == 1 && !e->layout_hidden)
               saw_m0_exposed = true;
            if (e->base_mip == 1 && e->mip_count == 1 && e->layout_hidden)
               saw_m1_hidden = true;
         }
         assert(saw_m0_exposed && saw_m1_hidden);
      }

      /* c3c: Split adjacent reset_only entries with differing dirty_in_cb
       *      (mip 0 dirty_in_cb=true, mip 1 dirty_in_cb=false) covered by a
       *      single mips 0..1 GENERAL(STORAGE) barrier MUST emit BAR_RESET! */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty_ex(&cb, img, 0, 1, 0, 1, true);
      VkImageMemoryBarrier2 b_u0 = b_undef_all;
      b_u0.subresourceRange.baseMipLevel = 0;
      b_u0.subresourceRange.levelCount = 1;
      VkImageMemoryBarrier2 b_u1 = b_undef_all;
      b_u1.subresourceRange.baseMipLevel = 1;
      b_u1.subresourceRange.levelCount = 1;
      VkDependencyInfo dep_u0 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_u0,
      };
      VkDependencyInfo dep_u1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_u1,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_u0);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_u1);
      assert(util_dynarray_num_elements(
                &cb.g17p_storage.dirty, struct hk_g17p_storage_dirty_entry) ==
             2);
      VkImageMemoryBarrier2 b_all_gen_storage = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      b_all_gen_storage.subresourceRange.levelCount = 2;
      bool acq = false, guard = false, reset_only = false;
      assert(hk_g17p_storage_classify_barrier_ex(
                &cb.g17p_storage, img, &b_all_gen_storage, 0, false, &acq,
                &guard, &reset_only) == HK_G17P_STORAGE_BAR_RESET);

      /* c3d: view_state == 1 (mid-registration storage view) defers and
       *      records in st->dirty (not dormant_dirty). */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      __atomic_store_n(&img->g17p_storage_view_created, 1u, __ATOMIC_RELEASE);
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_all);
      assert(!brl_discard_init_prepare(&cb, &dep_all, 0, &dst_k));
      assert(cb.g17p_storage.dormant_dirty.size == 0);
      assert(util_dynarray_num_elements(
                &cb.g17p_storage.dirty, struct hk_g17p_storage_dirty_entry) ==
             1);
      __atomic_store_n(&img->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);

      /* c4: QFOT release does NOT record a deferred dirty entry. */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      VkImageMemoryBarrier2 b_qfot = b_undef_all;
      b_qfot.srcQueueFamilyIndex = 0;
      b_qfot.dstQueueFamilyIndex = 1;
      VkDependencyInfo dep_qfot = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_qfot,
      };
      hk_g17p_storage_cmd_note_barrier(&cb, &dep_qfot);
      assert(hk_g17p_storage_classify_barrier(
                &cb.g17p_storage, img, &b_qfot, 0, &acq) ==
             HK_G17P_STORAGE_BAR_NONE);
      hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img, &b_qfot, false,
                                                    true);
      assert(cb.g17p_storage.dirty.size == 0);

      /* c5: Non-eligible cases MUST keep in-place BAR_RESET:
       *     - non-attachment newLayout (TRANSFER_DST_OPTIMAL, GENERAL)
       *     - demoted image (uncomp_mips == 0)
       *     - u->sweeps > 0 after mid-CB promotion (demoted 1 -> 0)
       *     - buffer-aliased image
       *     - external-aliased / exportable memory image
       *     - VA-aliased image (has_va_alias == 1) */
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);
      VkImageMemoryBarrier2 b_xfer = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_2_TRANSFER_WRITE_BIT);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_xfer, 0,
                                              &acq) ==
             HK_G17P_STORAGE_BAR_RESET);

      __atomic_store_n(&img->g17p_storage_demoted, 1u, __ATOMIC_RELEASE);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      /* Render uncompressed while demoted (sets u->sweeps > 0), then promote
       * demoted -> 0 mid-CB: u->sweeps > 0 MUST still keep BAR_RESET! */
      util_dynarray_append_typed(
         &cb.g17p_storage.uses, struct hk_g17p_storage_use,
         ((struct hk_g17p_storage_use){ .image = img, .sweeps = 1 }));
      __atomic_store_n(&img->g17p_storage_demoted, 0u, __ATOMIC_RELEASE);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      hk_g17p_storage_cmd_reset(&cb.g17p_storage);

      p_atomic_set(&heap.has_buffer_binding, 1);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      p_atomic_set(&heap.has_buffer_binding, 0);

      __atomic_store_n(&img->g17p_storage_has_external_alias, 1u,
                       __ATOMIC_RELEASE);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      __atomic_store_n(&img->g17p_storage_has_external_alias, 0u,
                       __ATOMIC_RELEASE);

      heap.vk.export_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);
      heap.vk.export_handle_types = 0;

      alias_img->planes[0].mem = &heap;
      alias_img->planes[0].bo_offset_B = 0;
      alias_img->planes[0].addr = UINT64_C(0xD420000000);
      hk_g17p_storage_note_image_bind_ex(m.dev, &heap, alias_img, 0, sz, true);
      assert(p_atomic_read(&img->g17p_storage_has_va_alias) == 1);
      assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img,
                                              &b_undef_all, 0, &acq) ==
             HK_G17P_STORAGE_BAR_RESET);

      hk_g17p_storage_dev_forget_memory(m.dev, &heap);
      img->planes[0].mem = NULL;
      alias_img->planes[0].mem = NULL;
      hk_DestroyImage(device, img_h, NULL);
      hk_DestroyImage(device, alias_h, NULL);

      /* c6: Mip pyramid & 2D array contrasting
       *     workloads): whole-image UNDEFINED -> COLOR_ATTACHMENT when mip 0
       *     is compressed and mips 1..N are already tile_uncompressed (or
       *     mip 0 layer 0 is compressed and layers 1..3 are uncompressed)
       *     MUST trim the already-uncompressed mips/layers in BOTH
       *     note_barrier and brl_discard_init_prepare so per-mip / per-layer
       *     COLOR_ATTACHMENT -> GENERAL(STORAGE) transitions stay at ZERO
       *     resets and ZERO stalls instead of N BAR_RESETs. */
      {
         VkImageCreateInfo ci_pyr =
            base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_pyr.extent = (VkExtent3D){ 1024, 1024, 1 };
         ci_pyr.mipLevels = 4;
         VkImage pyr_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_pyr, NULL, &pyr_h) == VK_SUCCESS);
         struct hk_image *pyr = hk_image_from_handle(pyr_h);
         pyr->planes[0].addr = UINT64_C(0xD440000000);
         assert(pyr->g17p_storage_decomp);
         for (uint32_t lvl = 0; lvl < 4; ++lvl)
            assert(ail_is_level_logically_compressed(&pyr->planes[0].layout,
                                                     lvl));
         hk_g17p_storage_note_storage_view(m.dev, pyr);
         /* Steady-state mip pyramid: mip 0 compressed, mips 1..3 uncomp. */
         __atomic_store_n(&pyr->g17p_storage_uncomp_mips, 0xeu,
                          __ATOMIC_RELEASE);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_pyr_undef = make_img_barrier(
            pyr_h, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         b_pyr_undef.subresourceRange.levelCount = 4;
         VkDependencyInfo dep_pyr_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_pyr_undef,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_pyr_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_pyr_undef, 0, &dst_k));
         /* Only mip 0 recorded; mips 1..3 trimmed in both passes! */
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *e =
               cb.g17p_storage.dirty.data;
            assert(e->image == pyr && e->base_mip == 0 && e->mip_count == 1 &&
                   e->reset_only && e->layout_hidden);
         }
         /* Render mip 0 compressed, then transition mips 1..3 to GENERAL for
          * storage downsample: ALL 3 MUST elide (0 resets, 0 stalls)! */
         hk_g17p_storage_cmd_mark_dirty_ex(&cb, pyr, 0, 1, 0, 1, true);
         for (uint32_t lvl = 1; lvl < 4; ++lvl) {
            VkImageMemoryBarrier2 b_mip = make_img_barrier(
               pyr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            b_mip.subresourceRange.baseMipLevel = lvl;
            b_mip.subresourceRange.levelCount = 1;
            VkDependencyInfo dep_mip = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_mip,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_mip);
            bool guard = false, reset_only = false;
            assert(hk_g17p_storage_classify_barrier_ex(
                      &cb.g17p_storage, pyr, &b_mip, 0, false, &acq, &guard,
                      &reset_only) == HK_G17P_STORAGE_BAR_NONE);
            assert(guard && !reset_only);
            assert(!brl_discard_init_prepare(&cb, &dep_mip, 0, &dst_k));
         }
         /* Even a second whole-image UNDEFINED -> COLOR_ATT in the SAME CB
          * (while mip 0 is dirty in-CB!) MUST still keep mips 1..3 trimmed! */
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_pyr_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_pyr_undef, 0, &dst_k));
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *e =
               cb.g17p_storage.dirty.data;
            assert(e->image == pyr && e->base_mip == 0 && e->mip_count == 1 &&
                   e->reset_only && e->dirty_in_cb);
         }
         hk_DestroyImage(device, pyr_h, NULL);

         /* 2D array per-layer trimming on mip 0 (layer 0 compressed,
          * layers 1..3 uncompressed) + mip 1 uncompressed. */
         VkImageCreateInfo ci_arr =
            base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_arr.extent = (VkExtent3D){ 512, 512, 1 };
         ci_arr.mipLevels = 2;
         ci_arr.arrayLayers = 4;
         VkImage arr_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_arr, NULL, &arr_h) == VK_SUCCESS);
         struct hk_image *arr = hk_image_from_handle(arr_h);
         arr->planes[0].addr = UINT64_C(0xD460000000);
         assert(arr->g17p_storage_decomp);
         hk_g17p_storage_note_storage_view(m.dev, arr);
         __atomic_store_n(&arr->g17p_storage_uncomp_layers_m0, 0xeull,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&arr->g17p_storage_uncomp_mips, BITFIELD_BIT(1),
                          __ATOMIC_RELEASE);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_arr_undef = make_img_barrier(
            arr_h, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         b_arr_undef.subresourceRange.levelCount = 2;
         b_arr_undef.subresourceRange.layerCount = 4;
         VkDependencyInfo dep_arr_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_arr_undef,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_arr_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_arr_undef, 0, &dst_k));
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *e =
               cb.g17p_storage.dirty.data;
            assert(e->image == arr && e->base_mip == 0 && e->mip_count == 1 &&
                   e->base_layer == 0 && e->layer_count == 1 && e->reset_only);
         }
         for (uint32_t l = 1; l < 4; ++l) {
            VkImageMemoryBarrier2 b_lay = make_img_barrier(
               arr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            b_lay.subresourceRange.baseMipLevel = 0;
            b_lay.subresourceRange.levelCount = 1;
            b_lay.subresourceRange.baseArrayLayer = l;
            b_lay.subresourceRange.layerCount = 1;
            VkDependencyInfo dep_lay = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_lay,
            };
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_lay);
            bool guard = false, reset_only = false;
            assert(hk_g17p_storage_classify_barrier_ex(
                      &cb.g17p_storage, arr, &b_lay, 0, false, &acq, &guard,
                      &reset_only) == HK_G17P_STORAGE_BAR_NONE);
            assert(guard && !reset_only);
            assert(!brl_discard_init_prepare(&cb, &dep_lay, 0, &dst_k));
         }
         hk_DestroyImage(device, arr_h, NULL);
      }

      /* c7: Lazy compute & gfx flushes MUST clear
       *     dirty_in_cb on clean_e so adjacent flushed entries coalesce in
       *     st->clean / st->clean_after and hk_g17p_storage_cmd_is_clean()
       *     recognizes the combined range. */
      {
         VkImageCreateInfo ci_c7 =
            base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_c7.extent = (VkExtent3D){ 128, 128, 1 };
         ci_c7.mipLevels = 8;
         VkImage c7_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_c7, NULL, &c7_h) == VK_SUCCESS);
         struct hk_image *c7 = hk_image_from_handle(c7_h);
         c7->planes[0].addr = UINT64_C(0xD480000000);
         assert(c7->g17p_storage_decomp);
         /* Mips 6 and 7 (2x2 and 1x1) are tail uncompressed mips so
          * emit_layout_entry() succeeds on mock_device without samplers.bo. */
         assert(!ail_is_level_logically_compressed(&c7->planes[0].layout, 6));
         assert(!ail_is_level_logically_compressed(&c7->planes[0].layout, 7));
         hk_g17p_storage_note_storage_view(m.dev, c7);

         for (unsigned mode = 0; mode < 2; ++mode) {
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            struct hk_g17p_storage_dirty_entry e6 = {
               .image = c7,
               .va_lo = c7->planes[0].addr,
               .va_hi = c7->planes[0].addr + c7->planes[0].layout.size_B,
               .base_mip = 6,
               .mip_count = 1,
               .base_layer = 0,
               .layer_count = 1,
               .reset_only = true,
               .layout_hidden = false,
               .dirty_in_cb = true,
            };
            struct hk_g17p_storage_dirty_entry e7 = e6;
            e7.base_mip = 7;
            e7.dirty_in_cb = false;
            util_dynarray_append_typed(&cb.g17p_storage.dirty,
                                       struct hk_g17p_storage_dirty_entry, e6);
            util_dynarray_append_typed(&cb.g17p_storage.dirty,
                                       struct hk_g17p_storage_dirty_entry, e7);
            if (mode == 0)
               hk_g17p_storage_flush_dirty_compute(&cb);
            else
               hk_g17p_storage_flush_dirty_gfx(&cb);
            assert(cb.g17p_storage.dirty.size == 0);
            assert(util_dynarray_num_elements(
                      &cb.g17p_storage.clean,
                      struct hk_g17p_storage_dirty_entry) == 1);
            assert(hk_g17p_storage_cmd_is_clean(&cb.g17p_storage, c7, 6, 2, 0,
                                                1));
            {
               ASSERTED const struct hk_g17p_storage_dirty_entry *ce =
                  cb.g17p_storage.clean.data;
               assert(!ce->dirty_in_cb && !ce->reset_only && ce->base_mip == 6 &&
                      ce->mip_count == 2);
            }
         }
         hk_DestroyImage(device, c7_h, NULL);
      }

      /* c8: Trimmed mixed ranges in
       *     cmd_range_is_reset_only and image_range_is_dev_reset_only):
       *     - Mip 0 compressed, mips 1..3 uncompressed (uncomp_mips == 0xe).
       *     - Same-CB whole-image UNDEFINED -> COLOR_ATTACHMENT ->
       *       GENERAL(STORAGE) (no render) MUST classify as BAR_RESET (0
       *       decompresses, 0 demotion), NOT BAR_DECOMPRESS!
       *     - Cross-CB: CB1 does whole-image UNDEFINED -> COLOR_ATTACHMENT
       *       (no render), submits -> reset_only_mips has bit 0; CB2 does
       *       whole-image COLOR_ATTACHMENT -> GENERAL(STORAGE) -> classifies
       *       as BAR_NONE (skipped_guard=true, reset_only=false) and submits
       *       with a reset_only prep on mip 0 only (0 decompresses, 0
       *       demotion)!
       *     - Safety control: partial discard on mip 0 ONLY (mips 1..3 NOT
       *       discarded!) followed by whole-image COLOR_ATTACHMENT ->
       *       GENERAL(STORAGE) MUST NOT return BAR_RESET! And if mips 1..3
       *       were exposed + touched by a storage shader after whole-image
       *       discard, deferred_undef_trimmed is cleared so whole-image
       *       COLOR_ATTACHMENT -> GENERAL(STORAGE) also refuses BAR_RESET! */
      {
         VkImageCreateInfo ci_c8 =
            base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_c8.extent = (VkExtent3D){ 1024, 1024, 1 };
         ci_c8.mipLevels = 4;
         VkImage c8_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_c8, NULL, &c8_h) == VK_SUCCESS);
         struct hk_image *c8 = hk_image_from_handle(c8_h);
         c8->planes[0].addr = UINT64_C(0xD4A0000000);
         assert(c8->g17p_storage_decomp);
         hk_g17p_storage_note_storage_view(m.dev, c8);
         __atomic_store_n(&c8->g17p_storage_uncomp_mips, 0xeu,
                          __ATOMIC_RELEASE);

         VkImageMemoryBarrier2 b_c8_undef = make_img_barrier(
            c8_h, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         b_c8_undef.subresourceRange.levelCount = 4;
         VkDependencyInfo dep_c8_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_c8_undef,
         };
         VkImageMemoryBarrier2 b_c8_gen_stor = make_img_barrier(
            c8_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_c8_gen_stor.subresourceRange.levelCount = 4;

         /* c8a: Same-CB mixed range -> BAR_RESET. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_c8_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_c8_undef, 0, &dst_k));
         assert(cb.g17p_storage.deferred_undef_trimmed.size != 0);
         bool guard = false, reset_only = false;
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, c8, &b_c8_gen_stor, 0, false, &acq, &guard,
                   &reset_only) == HK_G17P_STORAGE_BAR_RESET);

         /* c8b: Cross-CB mixed range -> BAR_NONE(skipped_guard=true) ->
          *      submit prep resets mip 0 ONLY (reset_only=true). */
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(__atomic_load_n(&c8->g17p_storage_reset_only_mips,
                                __ATOMIC_ACQUIRE) == 1u);
         assert(__atomic_load_n(&c8->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0xeu);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         guard = false;
         reset_only = false;
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, c8, &b_c8_gen_stor, 0, false, &acq, &guard,
                   &reset_only) == HK_G17P_STORAGE_BAR_NONE);
         assert(guard && !reset_only);
         hk_g17p_storage_cmd_note_skipped_range(
            &cb, c8, &b_c8_gen_stor.subresourceRange, reset_only);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == c8 && pe->base_mip == 0 && pe->mip_count == 1 &&
                   pe->reset_only);
         }
         assert(p_atomic_read(&c8->g17p_storage_demoted) == 0);

         /* c8c: Partial discard (mip 0 ONLY) with live uncompressed mips 1..3:
          *      whole-image COLOR_ATT -> GENERAL(STORAGE) MUST NOT return
          *      BAR_RESET! */
         __atomic_store_n(&c8->g17p_storage_uncomp_mips, 0xeu,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&c8->g17p_storage_reset_only_mips, 0u,
                          __ATOMIC_RELEASE);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_c8_m0_undef = b_c8_undef;
         b_c8_m0_undef.subresourceRange.levelCount = 1;
         VkDependencyInfo dep_c8_m0_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_c8_m0_undef,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_c8_m0_undef);
         assert(cb.g17p_storage.deferred_undef_trimmed.size == 0);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, c8, &b_c8_gen_stor, 0, false, &acq, &guard,
                   &reset_only) == HK_G17P_STORAGE_BAR_DECOMPRESS);

         /* c8d: Whole-image discard, then mips 1..3 exposed to GENERAL and a
          *      storage shader runs -> deferred_undef_trimmed cleared for mips
          *      1..3 -> whole-image COLOR_ATT -> GENERAL(STORAGE) refuses
          *      BAR_RESET! */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_c8_undef);
         assert(cb.g17p_storage.deferred_undef_trimmed.size != 0);
         VkImageMemoryBarrier2 b_c8_m13_gen = make_img_barrier(
            c8_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
         b_c8_m13_gen.subresourceRange.baseMipLevel = 1;
         b_c8_m13_gen.subresourceRange.levelCount = 3;
         VkDependencyInfo dep_c8_m13_gen = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_c8_m13_gen,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_c8_m13_gen);
         hk_g17p_storage_flush_dirty_compute(&cb);
         assert(cb.g17p_storage.deferred_undef_trimmed.size == 0);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, c8, &b_c8_gen_stor, 0, false, &acq, &guard,
                   &reset_only) == HK_G17P_STORAGE_BAR_DECOMPRESS);

         hk_DestroyImage(device, c8_h, NULL);

         /* c8e: Non-compressed tail mips:
          *      Full mip chain (128x128, 8 mips: 0..first_tail-1 compressed,
          *      first_tail..7 tail). When uncomp_mips has ONLY tail bits set,
          *      whole-image UNDEFINED -> COLOR_ATTACHMENT enters the trimming
          *      loop, puts 0..first_tail-1 into st->dirty and skips the tail
          *      without recording a trimmed entry. Whole-image COLOR_ATT ->
          *      GENERAL(STORAGE) MUST still return BAR_RESET, while discarding
          *      only 0..first_tail-2 (leaving the last compressed mip
          *      uncovered) MUST still return BAR_DECOMPRESS. */
         VkImageCreateInfo ci_tail =
            base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
         ci_tail.extent = (VkExtent3D){ 128, 128, 1 };
         ci_tail.mipLevels = 8;
         VkImage tail_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_tail, NULL, &tail_h) == VK_SUCCESS);
         struct hk_image *tail = hk_image_from_handle(tail_h);
         tail->planes[0].addr = UINT64_C(0xD4C0000000);
         assert(tail->g17p_storage_decomp);
         uint32_t first_tail = 0;
         while (first_tail < 8 &&
                ail_is_level_logically_compressed(&tail->planes[0].layout,
                                                  first_tail))
            first_tail++;
         assert(first_tail >= 2 && first_tail < 8);
         uint32_t tail_mask = 0u;
         for (uint32_t m = first_tail; m < 8; ++m) {
            assert(!ail_is_level_logically_compressed(&tail->planes[0].layout,
                                                      m));
            tail_mask |= BITFIELD_BIT(m);
         }
         hk_g17p_storage_note_storage_view(m.dev, tail);
         __atomic_store_n(&tail->g17p_storage_uncomp_mips, tail_mask,
                          __ATOMIC_RELEASE);

         VkImageMemoryBarrier2 b_tail_undef = make_img_barrier(
            tail_h, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         b_tail_undef.subresourceRange.levelCount = 8;
         VkDependencyInfo dep_tail_undef = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_tail_undef,
         };
         VkImageMemoryBarrier2 b_tail_gen_stor = make_img_barrier(
            tail_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         b_tail_gen_stor.subresourceRange.levelCount = 8;

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_tail_undef);
         assert(!brl_discard_init_prepare(&cb, &dep_tail_undef, 0, &dst_k));
         assert(cb.g17p_storage.deferred_undef_trimmed.size == 0);
         assert(util_dynarray_num_elements(
                   &cb.g17p_storage.dirty,
                   struct hk_g17p_storage_dirty_entry) == 1);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, tail, &b_tail_gen_stor, 0, false, &acq,
                   &guard, &reset_only) == HK_G17P_STORAGE_BAR_RESET);

         /* Negative control: discarding only mips 0..first_tail-2 leaves the
          * last compressed mip uncovered -> MUST return BAR_DECOMPRESS. */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         VkImageMemoryBarrier2 b_tail_partial = b_tail_undef;
         b_tail_partial.subresourceRange.levelCount = first_tail - 1;
         VkDependencyInfo dep_tail_partial = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_tail_partial,
         };
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_tail_partial);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, tail, &b_tail_gen_stor, 0, false, &acq,
                   &guard, &reset_only) == HK_G17P_STORAGE_BAR_DECOMPRESS);

         hk_DestroyImage(device, tail_h, NULL);
      }

      /* (g) Trimmed deferred UNDEFINED -> attachment submit-time guard:
       *     steady state stays zero-prep, while record-to-submit invalidation
       *     (e.g. vkCopyMemoryToImageEXT or late-bound alias) re-arms a
       *     reset_only prep on both same-CB storage dispatch (via
       *     !barrier_needs_decompress -> exposing -> exposed) and cross-CB
       *     (exposed at CB end or still layout_hidden at CB end). */
      {
         struct hk_device_memory heap_g = {0};
         VkImageCreateInfo ci_g =
            base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
         ci_g.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
         VkImage img_gh = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci_g, NULL, &img_gh) == VK_SUCCESS);
         struct hk_image *img_g = hk_image_from_handle(img_gh);
         const uint64_t sz_g = img_g->planes[0].layout.size_B;
         img_g->planes[0].mem = &heap_g;
         img_g->planes[0].bo_offset_B = 0;
         img_g->planes[0].addr = UINT64_C(0xD460000000);
         hk_g17p_storage_note_image_bind_ex(m.dev, &heap_g, img_g, 0, sz_g,
                                            true);
         hk_g17p_storage_note_storage_view(m.dev, img_g);
         assert(
            __atomic_load_n(&img_g->g17p_storage_view_created, __ATOMIC_ACQUIRE) ==
            2u);

         VkImageMemoryBarrier2 b_undef_g = make_img_barrier(
            img_gh, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         VkDependencyInfo dep_undef_g = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_undef_g,
         };
         VkImageMemoryBarrier2 b_gen_ro_g = make_img_barrier(
            img_gh, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
         VkDependencyInfo dep_gen_ro_g = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &b_gen_ro_g,
         };

         /* g1: Same-CB storage dispatch after trimmed UNDEFINED -> COLOR_ATT
          *     -> GENERAL(!barrier_needs_decompress) -> dispatch.
          *     First verify steady state emits 0 preps; then invalidate via
          *     hk_g17p_storage_note_host_image_write() between record and
          *     submit and verify Step 3a emits a reset_only prep! */
         hk_g17p_storage_note_decompress(m.dev, img_g, 0, 1, 0, 1);
         assert(__atomic_load_n(&img_g->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         bool acq = false, guard = false, ro = false;
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, img_g, &b_undef_g, 0, false, &acq, &guard,
                   &ro) == HK_G17P_STORAGE_BAR_NONE);
         assert(!guard);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef_g);
         hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_g, &b_undef_g,
                                                       false, true);
         assert(cb.g17p_storage.dirty.size == 0);
         assert(cb.g17p_storage.deferred_undef_trimmed.size != 0);
         assert(hk_g17p_storage_classify_barrier_ex(
                   &cb.g17p_storage, img_g, &b_gen_ro_g, 0, false, &acq, &guard,
                   &ro) == HK_G17P_STORAGE_BAR_NONE);
         assert(!guard);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_ro_g);
         hk_g17p_storage_flush_dirty_compute(&cb);
         assert(cb.g17p_storage.deferred_undef_trimmed.size == 0);
         assert(cb.g17p_storage.uncomp_writes.size != 0);

         /* Steady state: uncomp_mips still 1 -> zero preps. */
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);

         /* Record-to-submit host image write invalidates uncomp_mips ->
          * Step 3a emits 1 reset_only prep and restores uncomp_mips! */
         hk_g17p_storage_note_host_image_write(m.dev, img_g);
         assert(__atomic_load_n(&img_g->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == img_g && pe->base_mip == 0 &&
                   pe->mip_count == 1 && pe->reset_only);
         }
         assert(__atomic_load_n(&img_g->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 1u);

         /* g2: Cross-CB exposed: CB2 ends in GENERAL(!barrier_needs_decompress)
          *     with no dispatch; host image write clears uncomp_mips between
          *     CB2 record and submit -> Step 5a materializes exposed reset_only
          *     in dev_st->dirty so CB3's storage dispatch emits a reset prep. */
         __atomic_store_n(&img_g->g17p_storage_skip_miss_reset_mips, 0u,
                          __ATOMIC_RELEASE);
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef_g);
         hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_g, &b_undef_g,
                                                       false, true);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_gen_ro_g);
         assert(cb.g17p_storage.dirty.size == 0);
         assert(cb.g17p_storage.deferred_undef_trimmed.size != 0);

         /* Steady state: zero dirty entries materialized. */
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 0);

         /* Invalidated between record and submit -> Step 5a materializes
          * layout_hidden=false reset_only entry; CB3 flushes it! */
         hk_g17p_storage_note_host_image_write(m.dev, img_g);
         assert(__atomic_load_n(&img_g->g17p_storage_uncomp_mips,
                                __ATOMIC_ACQUIRE) == 0u);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *de =
               dev_st->dirty.data;
            assert(de->image == img_g && de->reset_only && !de->layout_hidden);
         }

         struct hk_cmd_buffer cb3 = {0};
         cb3.vk.base.device = &m.dev->vk;
         cb3.vk.pool = &pool;
         hk_g17p_storage_cmd_init(&cb3.g17p_storage);
         hk_g17p_storage_flush_dirty_compute(&cb3);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb3.g17p_storage, &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == img_g && pe->reset_only);
         }
         assert(p_atomic_read(&dev_st->dirty_count) == 0);

         /* g3: Cross-CB hidden: CB2 only records UNDEFINED -> COLOR_ATT
          *     (trimmed), invalidated before submit -> Step 5a materializes
          *     layout_hidden=true reset_only entry; CB3 transitions to
          *     GENERAL(!barrier_needs_decompress) + dispatch -> reset prep! */
         hk_g17p_storage_cmd_reset(&cb.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef_g);
         hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_g, &b_undef_g,
                                                       false, true);
         hk_g17p_storage_note_host_image_write(m.dev, img_g);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
         assert(prep.size == 0);
         assert(p_atomic_read(&dev_st->dirty_count) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *de =
               dev_st->dirty.data;
            assert(de->image == img_g && de->reset_only && de->layout_hidden);
         }
         hk_g17p_storage_cmd_reset(&cb3.g17p_storage);
         hk_g17p_storage_cmd_note_barrier(&cb3, &dep_gen_ro_g);
         hk_g17p_storage_flush_dirty_compute(&cb3);
         util_dynarray_clear(&prep);
         hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb3.g17p_storage, &prep);
         assert(util_dynarray_num_elements(
                   &prep, struct hk_g17p_storage_dirty_entry) == 1);
         {
            ASSERTED const struct hk_g17p_storage_dirty_entry *pe = prep.data;
            assert(pe->image == img_g && pe->reset_only);
         }
         hk_g17p_storage_cmd_fini(&cb3.g17p_storage);
         hk_DestroyImage(device, img_gh, NULL);

         /* g4: Multi-frame P1 contrasting test (pre-recorded CB1 compressed
          *     render + CB2 trimmed UNDEFINED -> COLOR_ATT -> GENERAL(sampled)
          *     -> dispatch): frame 1 misses and latches skip_miss_reset_mips,
          *     so frame 2 refuses to trim and uses in-CB reset_only without
          *     repeated CB-head decompresses or spurious demotion! */
         {
            struct hk_device_memory heap_p1 = {0};
            VkImageCreateInfo ci_p1 =
               base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
            VkImage img_p1h = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_p1, NULL, &img_p1h) ==
                   VK_SUCCESS);
            struct hk_image *img_p1 = hk_image_from_handle(img_p1h);
            const uint64_t sz_p1 = img_p1->planes[0].layout.size_B;
            img_p1->planes[0].mem = &heap_p1;
            img_p1->planes[0].bo_offset_B = 0;
            img_p1->planes[0].addr = UINT64_C(0xD468000000);
            hk_g17p_storage_note_image_bind_ex(m.dev, &heap_p1, img_p1, 0,
                                               sz_p1, true);
            hk_g17p_storage_note_storage_view(m.dev, img_p1);

            struct hk_cmd_buffer cb_r = {0};
            cb_r.vk.base.device = &m.dev->vk;
            cb_r.vk.pool = &pool;
            hk_g17p_storage_cmd_init(&cb_r.g17p_storage);

            VkImageMemoryBarrier2 b_u = make_img_barrier(
               img_p1h, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkDependencyInfo dep_u = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_u,
            };
            VkImageMemoryBarrier2 b_g = make_img_barrier(
               img_p1h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            VkDependencyInfo dep_g = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_g,
            };

            /* Frame 1: start uncompressed, pre-record CB1 (render) + CB2
             * (trimmed UNDEFINED -> COLOR -> GENERAL(sampled) -> dispatch). */
            hk_g17p_storage_note_decompress(m.dev, img_p1, 0, 1, 0, 1);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb_r, img_p1, 0, 1, 0, 1, true);
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_u);
            hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_p1, &b_u,
                                                          false, true);
            assert(cb.g17p_storage.deferred_undef_trimmed.size != 0);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_g);
            hk_g17p_storage_flush_dirty_compute(&cb);

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_r.g17p_storage,
                                                &prep);
            assert(prep.size == 0);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage,
                                                &prep);
            /* Frame 1 pays 1 decompress prep and latches skip_miss_reset_mips. */
            assert(util_dynarray_num_elements(
                      &prep, struct hk_g17p_storage_dirty_entry) == 1);
            assert((__atomic_load_n(&img_p1->g17p_storage_skip_miss_reset_mips,
                                    __ATOMIC_ACQUIRE) &
                    1u) != 0);

            /* Frame 2..5: re-recording CB2 now refuses to trim (since
             * skip_miss_reset_mips is latched), keeping an untrimmed
             * reset_only entry in cb.dirty -> Step 2b converts CB1's dirty
             * render to hidden reset_only, emitting 0 CB-head decompress preps
             * and never demoting img_p1! */
            for (unsigned f = 0; f < 4; ++f) {
               hk_g17p_storage_cmd_reset(&cb.g17p_storage);
               hk_g17p_storage_cmd_note_barrier(&cb, &dep_u);
               hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_p1, &b_u,
                                                             false, true);
               assert(cb.g17p_storage.deferred_undef_trimmed.size == 0);
               assert(cb.g17p_storage.dirty.size != 0);
               hk_g17p_storage_cmd_note_barrier(&cb, &dep_g);
               /* Verify CB2 now flushes its own untrimmed reset_only entry
                * in-CB (simulate the in-CB reset dispatch on the mock CB via
                * cmd_mark_clean before noting the storage shader). */
               assert(hk_g17p_storage_cmd_needs_flush(&cb.g17p_storage));
               {
                  ASSERTED const struct hk_g17p_storage_dirty_entry *de =
                     cb.g17p_storage.dirty.data;
                  assert(de->image == img_p1 && de->reset_only &&
                         !de->layout_hidden);
               }
               hk_g17p_storage_cmd_mark_clean(&cb, img_p1, 0, 1, 0, 1);
               hk_g17p_storage_flush_dirty_compute(&cb);

               util_dynarray_clear(&prep);
               hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_r.g17p_storage,
                                                   &prep);
               assert(prep.size == 0);
               util_dynarray_clear(&prep);
               hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage,
                                                   &prep);
               assert(prep.size == 0);
            }
            assert(__atomic_load_n(&img_p1->g17p_storage_demoted,
                                   __ATOMIC_ACQUIRE) == 0u);
            hk_g17p_storage_cmd_fini(&cb_r.g17p_storage);
            hk_DestroyImage(device, img_p1h, NULL);
         }

         /* g5: Partial mip overlap in Step 5a + initial_transition unhiding
          *     + late buffer bind invalidation on trimmed deferred UNDEFINED. */
         {
            struct hk_device_memory heap_g5 = {0};
            VkImageCreateInfo ci_g5 =
               base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
            ci_g5.mipLevels = 2;
            ci_g5.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
            VkImage img_g5h = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_g5, NULL, &img_g5h) ==
                   VK_SUCCESS);
            struct hk_image *img_g5 = hk_image_from_handle(img_g5h);
            const uint64_t sz_g5 = img_g5->planes[0].layout.size_B;
            img_g5->planes[0].mem = &heap_g5;
            img_g5->planes[0].bo_offset_B = 0;
            img_g5->planes[0].addr = UINT64_C(0xD46C000000);
            hk_g17p_storage_note_image_bind_ex(m.dev, &heap_g5, img_g5, 0,
                                               sz_g5, true);
            hk_g17p_storage_note_storage_view(m.dev, img_g5);
            hk_g17p_storage_note_decompress(m.dev, img_g5, 0, 2, 0, 1);

            /* Record CB2 trimming mips 0..1, unhiding mip 1 via
             * note_initial_transition(). */
            VkImageMemoryBarrier2 b_u2 = make_img_barrier(
               img_g5h, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            b_u2.subresourceRange.levelCount = 2;
            VkDependencyInfo dep_u2 = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_u2,
            };
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_u2);
            hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_g5, &b_u2,
                                                          false, true);
            hk_g17p_storage_cmd_note_initial_transition(
               &cb, img_g5, 1, 0, 1, VK_IMAGE_LAYOUT_GENERAL);

            /* Pre-populate dev_st->dirty on mip 0 (!reset_only) via CB1 on a
             * foreign live queue, and invalidate mip 1 via late buffer bind. */
            struct hk_queue q_f = {0}, q_c = {0};
            hk_g17p_storage_queue_init(m.dev, &q_f, false);
            hk_g17p_storage_queue_init(m.dev, &q_c, false);
            struct hk_cmd_buffer cb_f = {0};
            cb_f.vk.base.device = &m.dev->vk;
            cb_f.vk.pool = &pool;
            hk_g17p_storage_cmd_init(&cb_f.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty_ex(&cb_f, img_g5, 0, 1, 0, 1, true);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_f, 81, NULL, &cb_f.g17p_storage, &prep, NULL);
            assert(prep.size == 0);

            /* Late overlapping buffer bind invalidates image_can_trust_cross_cb_uncomp. */
            struct hk_buffer late_buf = {0};
            hk_g17p_storage_note_buffer_bind(m.dev, &heap_g5, &late_buf, 0,
                                             sz_g5);

            /* Submit CB2 on unobserved queue q_c: mip 0 stays !reset_only from
             * q_f, while Step 5a materializes mip 1 as exposed reset_only and
             * sets reset_only_mips bit 1! */
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state_full(
               m.dev, dev_st, &q_c, 82, NULL, &cb.g17p_storage, &prep, NULL);
            bool saw_m0_full = false, saw_m1_ro_exposed = false;
            util_dynarray_foreach(&dev_st->dirty,
                                  struct hk_g17p_storage_dirty_entry, de) {
               if (de->image == img_g5 && de->base_mip == 0 && !de->reset_only)
                  saw_m0_full = true;
               if (de->image == img_g5 && de->base_mip == 1 && de->reset_only &&
                   !de->layout_hidden)
                  saw_m1_ro_exposed = true;
            }
            assert(saw_m0_full && saw_m1_ro_exposed);
            assert((__atomic_load_n(&img_g5->g17p_storage_reset_only_mips,
                                    __ATOMIC_ACQUIRE) &
                    BITFIELD_BIT(1)) != 0);

            hk_g17p_storage_dev_forget_buffer(m.dev, &late_buf);
            hk_g17p_storage_cmd_fini(&cb_f.g17p_storage);
            util_dynarray_clear(&dev_st->dirty);
            p_atomic_set(&dev_st->dirty_count, 0);
            hk_g17p_storage_queue_finish(m.dev, &q_c);
            hk_g17p_storage_queue_finish(m.dev, &q_f);
            hk_DestroyImage(device, img_g5h, NULL);
         }
      }

      /* (h) Blocker #2 guards:
       *     h1: from_prepare=true view_state 0 -> 2 race on ineligible image
       *         (has_external_alias, alias_import, export_handle_types,
       *         demoted) must NOT remove dormant_dirty or insert into
       *         st->dirty / st->discard_before_storage.
       *     h2: dynarray_mark_discarded_superseded() must NOT downgrade a
       *         compressed dev_st->dirty entry when image_can_trust_cross_cb_uncomp()
       *         is false (has_external_alias / alias_import / export_handle_types). */
      {
         for (unsigned mode = 0; mode < 4; ++mode) {
            struct hk_device_memory heap_h = {0};
            if (mode == 1)
               heap_h.alias_import = true;
            else if (mode == 2)
               heap_h.vk.export_handle_types =
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            VkImageCreateInfo ci_h =
               base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
            VkImage img_hh = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_h, NULL, &img_hh) == VK_SUCCESS);
            struct hk_image *img_h2 = hk_image_from_handle(img_hh);
            img_h2->planes[0].mem = &heap_h;
            img_h2->planes[0].bo_offset_B = 0;
            img_h2->planes[0].addr =
               UINT64_C(0xD470000000) + ((uint64_t)mode << 24);
            if (mode == 0)
               __atomic_store_n(&img_h2->g17p_storage_has_external_alias, 1u,
                                __ATOMIC_RELEASE);
            else if (mode == 3)
               __atomic_store_n(&img_h2->g17p_storage_demoted, 1u,
                                __ATOMIC_RELEASE);

            /* h1: dormant barrier recorded while view_state == 0, then
             *     concurrent STORAGE_BIT view flips view_state 0 -> 2 before
             *     brl_discard_init_prepare() calls from_prepare=true. */
            assert(__atomic_load_n(&img_h2->g17p_storage_view_created,
                                   __ATOMIC_ACQUIRE) == 0u);
            VkImageMemoryBarrier2 b_undef_h = make_img_barrier(
               img_hh, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkDependencyInfo dep_undef_h = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_undef_h,
            };
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef_h);
            assert(cb.g17p_storage.dormant_dirty.size != 0);
            assert(cb.g17p_storage.dirty.size == 0);

            hk_g17p_storage_note_storage_view(m.dev, img_h2);
            assert(__atomic_load_n(&img_h2->g17p_storage_view_created,
                                   __ATOMIC_ACQUIRE) == 2u);
            hk_g17p_storage_cmd_note_deferred_undef_reset(&cb, img_h2,
                                                          &b_undef_h, false,
                                                          true);
            assert(cb.g17p_storage.dormant_dirty.size != 0);
            assert(cb.g17p_storage.dirty.size == 0);
            assert(cb.g17p_storage.discard_before_storage.size == 0);
            hk_DestroyImage(device, img_hh, NULL);
         }

         /* h2: dynarray_mark_discarded_superseded() refuses external/import/export. */
         for (unsigned mode = 0; mode < 3; ++mode) {
            struct hk_device_memory heap_h2 = {0};
            VkImageCreateInfo ci_h2 =
               base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
            VkImage img_hh2 = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &ci_h2, NULL, &img_hh2) ==
                   VK_SUCCESS);
            struct hk_image *img_h3 = hk_image_from_handle(img_hh2);
            img_h3->planes[0].mem = &heap_h2;
            img_h3->planes[0].bo_offset_B = 0;
            img_h3->planes[0].addr =
               UINT64_C(0xD480000000) + ((uint64_t)mode << 24);
            hk_g17p_storage_note_storage_view(m.dev, img_h3);

            /* Record CB1 compressed render -> dev_st->dirty (!reset_only). */
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_mark_dirty(&cb, img_h3, 0, 1, 0, 1);
            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage,
                                                &prep);
            assert(p_atomic_read(&dev_st->dirty_count) == 1);

            /* Record CB2 deferred UNDEFINED discard while still trusted. */
            VkImageMemoryBarrier2 b_undef_h2 = make_img_barrier(
               img_hh2, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkDependencyInfo dep_undef_h2 = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &b_undef_h2,
            };
            hk_g17p_storage_cmd_reset(&cb.g17p_storage);
            hk_g17p_storage_cmd_note_barrier(&cb, &dep_undef_h2);
            assert(cb.g17p_storage.discard_before_storage.size != 0);
            /* Remove CB2's own dirty entry so we directly test Step 2b
             * dynarray_mark_discarded_superseded() on dev_st->dirty. */
            util_dynarray_clear(&cb.g17p_storage.dirty);

            /* Mark external/import/export before CB2 submits. */
            if (mode == 0)
               __atomic_store_n(&img_h3->g17p_storage_has_external_alias, 1u,
                                __ATOMIC_RELEASE);
            else if (mode == 1)
               heap_h2.alias_import = true;
            else
               heap_h2.vk.export_handle_types =
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

            util_dynarray_clear(&prep);
            hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage,
                                                &prep);
            assert(p_atomic_read(&dev_st->dirty_count) == 1);
            {
               ASSERTED const struct hk_g17p_storage_dirty_entry *de =
                  dev_st->dirty.data;
               assert(de->image == img_h3 && !de->reset_only &&
                      !de->layout_hidden);
            }
            hk_g17p_storage_dev_drain_queue_dirty(dev_st, NULL, &prep);
            hk_DestroyImage(device, img_hh2, NULL);
         }
      }

      hk_g17p_storage_cmd_fini(&cb.g17p_storage);
      util_dynarray_fini(&prep);
      mock_device_finish(&m);
   }
}

int
main(void)
{
   test_admission_rules();
   test_alias_placed_heap_no_reset_or_decompress_thrash();
   test_alias_storage_rt_compression_and_contrasting_workloads();
   test_alias_review_blocker_fixes_and_fastpaths();
   test_deferred_undef_rt_reset_and_adversarial_edges();
   test_descriptor_packing();
   test_barriers_dirty_alias_and_cross_cb();
   test_decompress_kernel_skips_empty_exec_rendezvous_barriers();
   test_cross_queue_isolation_post_prep_and_failed_submit_restore();
   test_pass_merge_and_render_pack_refusal();
   test_pass_merge_and_render_pack_g17p_storage_guards();
   test_non_alias_va_eviction_and_buffer_alias();
   test_failed_decompress_preserves_dirty_and_sets_error();
   test_strict_g17p_isolation_and_deferred_clear_guard();
   test_mid_pass_end_graphics_marks_dirty();
   test_gen9_decompress_channel_matched_swizzles();
   test_storage_view_gating_and_late_promotion();
   test_dekker_concurrent_submit_and_view_create();
   test_adaptive_uav_hot_demotion();
   test_buf_alias_flush_and_single_queue_signal_fast_path();
   test_intra_cb_dormant_uab_promotion();
   test_demoted_uncomp_write_vs_stale_compressed_cb();
   test_intra_cb_dormant_cdm_no_merge_and_forget_cs();
   test_disjoint_multiplanar_mem_binds_refcount();
   test_concurrent_forget_memory_and_destroy_image();
   test_deferred_clear_dormant_and_demoted_unclean();
   test_aborted_cb_no_record_time_mutation_and_submit_uncomp_verify();
   test_multiqueue_earlier_wait_transitive_and_many_signals();
   test_dormant_reset_subset_split_and_buf_alias_eviction();
   test_barrier_classify_cache_prevents_toctou();
   test_cross_queue_stale_producer_supersede_and_live_foreign_guard();
   test_buf_alias_deferred_clear_flushes_at_barrier();
   test_reusable_cb_demoted_late_buffer_bind_meta_uncomp_safe();
   test_dormant_undef_barrier_records_open_cs();
   test_failed_submit_drain_uncomp_mips_and_cb_intra_cleanup();
   test_multipass_hdr_retention_and_non_storage_general_barriers();
   test_demoted_alias_general_barrier_and_uncomp_write_safety();
   test_storage_shader_keeps_layout_hidden_targets();
   test_cross_queue_layout_hidden_targets();
   test_demotion_follows_recent_use();
   test_merged_pass_and_initial_transition_general_decomp();
   test_clear_preserve_layout_hidden();
   test_render_pack_pure_buffer_pregfx_and_contrasting();
   test_deferred_clear_retain_g17p_storage_and_barrier_init();
   test_deferred_clear_retain_non_att_visible_g17p_storage();
   test_va_alias_safety();
   test_non_demoted_clean_barrier_elision_and_submit_guard();
   test_layered_array_per_layer_uncomp_tracking();
   test_exact_buffer_va_alias_narrowing();
   test_per_mip_uncomp_barrier_elision_and_races();
   test_exact_buf_alias_and_per_mip_contrasting_workloads();
   return 0;
}
