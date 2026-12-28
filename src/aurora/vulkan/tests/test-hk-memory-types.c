/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

/* Keep one reference so the real unreference path needs no DRM device. */
static struct agx_bo shared_bo = {
   .flags = AGX_BO_SHARED | AGX_BO_SHAREABLE,
   .refcnt = 1,
};

__typeof__(agx_bo_import) __wrap_agx_bo_import;

struct agx_bo *
__wrap_agx_bo_import(struct agx_device *dev, int fd)
{
   agx_bo_reference(&shared_bo);
   return &shared_bo;
}

/* Vulkan, VkPhysicalDeviceMemoryProperties: a type whose flags are a strict
 * subset of another type's flags must have the lower index. */
static void
check_memory_type_order(const struct hk_physical_device *pdev)
{
   for (unsigned x = 0; x < pdev->mem_type_count; x++) {
      for (unsigned y = 0; y < x; y++) {
         const VkMemoryPropertyFlags fx = pdev->mem_types[x].propertyFlags;
         const VkMemoryPropertyFlags fy = pdev->mem_types[y].propertyFlags;
         assert(fx == fy || (fx & fy) != fx);
      }
   }
}

/* The first type with all of `flags`, as vkd3d-proton picks one. */
static VkMemoryPropertyFlags
first_match(const struct hk_physical_device *pdev, VkMemoryPropertyFlags flags)
{
   for (unsigned i = 0; i < pdev->mem_type_count; i++) {
      if ((pdev->mem_types[i].propertyFlags & flags) == flags)
         return pdev->mem_types[i].propertyFlags;
   }
   assert(!"no matching memory type");
   return 0;
}

static VkHostImageCopyDevicePerformanceQueryEXT
query_hic_perf(struct hk_physical_device *pdev, VkFormat format,
               VkImageTiling tiling, VkImageUsageFlags usage,
               VkExternalMemoryHandleTypeFlagBits ext_handle_type)
{
   VkHostImageCopyDevicePerformanceQueryEXT hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &hic,
   };
   VkPhysicalDeviceExternalImageFormatInfo ext_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .handleType = ext_handle_type,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = ext_handle_type ? &ext_info : NULL,
      .format = format,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = tiling,
      .usage = usage | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &info, &props) == VK_SUCCESS);
   return hic;
}

/* expect_force_vendor is 0 when no force_vk_vendor override applies. */
static void
test_memory_types(const char *app, const char *engine, bool expect_dev_local,
                  uint32_t expect_force_vendor, uint32_t expect_vendor_id)
{
   struct hk_instance instance = {0};
   struct hk_physical_device pdev = {0};
   struct hk_device dev = {0};
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &instance.vk;
   pdev.dev.chip = AGX_CHIP_G13G;
   strcpy(pdev.dev.name, "test");
   dev.vk.physical = &pdev.vk;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const driConfigFileParseParams params = {
      .driverName = "hk",
      .applicationName = app,
      .engineName = engine,
   };
   hk_parse_dri_options(&instance.drirc, &params);
   assert(instance.drirc.debug.force_vk_vendor == expect_force_vendor);

   hk_init_memory_types(&pdev, 0);
   assert(pdev.mem_type_count == (expect_dev_local ? 3 : 2));
   const VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   const unsigned first_uma = expect_dev_local ? 1 : 0;
   if (expect_dev_local)
      assert(pdev.mem_types[0].propertyFlags ==
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   assert(pdev.mem_types[first_uma].propertyFlags == uma);
   assert(pdev.mem_types[first_uma + 1].propertyFlags ==
          (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
   check_memory_type_order(&pdev);

   /* Uploads are write-combined; readbacks that ask for it stay cached. */
   const VkMemoryPropertyFlags upload = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   assert(first_match(&pdev, upload) == uma);
   assert(first_match(&pdev, upload | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ==
          (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
   for (unsigned i = 0; i < pdev.mem_type_count; i++)
      assert(pdev.mem_types[i].heapIndex == 0);

   struct vk_features features = {0};
   hk_get_device_properties(&pdev.dev, &instance, &features,
                            &pdev.vk.properties);
   assert(pdev.vk.properties.vendorID == expect_vendor_id);
   assert(pdev.vk.properties.identicalMemoryTypeRequirements ==
          !expect_dev_local);

   /* Without GPU-cached private binds, HOST_TRANSFER_BIT incurs no cache
    * demotion, so plain images still report optimalDeviceAccess = VK_TRUE
    * even when the RDR2 synthetic DEVICE_LOCAL type is exposed. */
   {
      VkHostImageCopyDevicePerformanceQueryEXT hic = query_hic_perf(
         &pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
         0);
      assert(hic.identicalMemoryLayout == VK_TRUE);
      assert(hic.optimalDeviceAccess == VK_TRUE);

      hic = query_hic_perf(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_TILING_LINEAR,
                           VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           0);
      assert(hic.identicalMemoryLayout == VK_TRUE);
      assert(hic.optimalDeviceAccess == VK_TRUE);
   }

   if (expect_dev_local) {
      VkImageStencilUsageCreateInfo stencil_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
      };
      VkImageCreateInfo ds_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &stencil_usage,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkDeviceImageMemoryRequirements req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ds_ici,
      };
      VkMemoryRequirements2 req = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);
   }

   VkMemoryFdPropertiesKHR props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };
   assert(hk_GetMemoryFdPropertiesKHR(
             hk_device_to_handle(&dev),
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 42,
             &props) == VK_SUCCESS);
   assert(props.memoryTypeBits == BITFIELD_MASK(pdev.mem_type_count));
   assert(shared_bo.refcnt == 1);

   driDestroyOptionCache(&instance.drirc.options);
   driDestroyOptionInfo(&instance.drirc.available_options);
   vk_object_base_finish(&dev.vk.base);
}

int
main(void)
{
   /* Verify an RDR2.exe executable override selects no per-app rule;
    * Apple's PCI vendor ID (0x106b) is the default. Run in a fresh process
    * before xmlconfig caches execname for the parent test binary. */
   pid_t pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("MESA_DRICONF_EXECUTABLE_OVERRIDE", "RDR2.exe", 1) == 0);
      test_memory_types(NULL, NULL, false, 0, 0x106b);
      test_memory_types("RDR2.exe", "vkd3d", false, 0, 0x106b);
      test_memory_types("Red Dead Redemption 2", "SGA", true, 0, 0x106b);
      _exit(0);
   }
   int status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   /* Verify force_vk_vendor still overrides the default Apple PCI vendor ID,
    * including restoring VK_VENDOR_ID_MESA (0x10005 = 65541). */
   pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("force_vk_vendor", "4098", 1) == 0);
      test_memory_types("Other game", "vkd3d-proton", false, 0x1002, 0x1002);
      _exit(0);
   }
   status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("force_vk_vendor", "65541", 1) == 0);
      test_memory_types("Other game", "vkd3d-proton", false,
                        VK_VENDOR_ID_MESA, VK_VENDOR_ID_MESA);
      _exit(0);
   }
   status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   /* Verify ggml-vulkan keeps hk_report_honeykrisp_driver_id while inheriting
    * the default Apple PCI vendor ID. */
   {
      struct hk_instance instance = {0};
      struct hk_physical_device pdev = {0};
      pdev.vk.instance = &instance.vk;
      pdev.dev.chip = AGX_CHIP_G13G;
      strcpy(pdev.dev.name, "test");

      const driConfigFileParseParams params = {
         .driverName = "hk",
         .applicationName = "ggml-vulkan",
      };
      hk_parse_dri_options(&instance.drirc, &params);
      assert(instance.drirc.debug.force_vk_vendor == 0);
      assert(instance.drirc.misc.report_honeykrisp_driver_id);

      struct vk_features features = {0};
      struct vk_properties dev_props = {0};
      hk_get_device_properties(&pdev.dev, &instance, &features, &dev_props);
      assert(dev_props.vendorID == 0x106b);
      assert(dev_props.driverID == VK_DRIVER_ID_MESA_HONEYKRISP);

      driDestroyOptionCache(&instance.drirc.options);
      driDestroyOptionInfo(&instance.drirc.available_options);
   }

   test_memory_types("Other game", "vkd3d-proton", false, 0, 0x106b);
   test_memory_types("Test Red Dead Redemption 2", "SGA", false, 0, 0x106b);
   test_memory_types("Red Dead Redemption 2 Demo", "SGA", false, 0, 0x106b);
   test_memory_types("Red Dead Redemption 2", "SGA", true, 0, 0x106b);

   /* On drm/aurora (aurora_v2 != NULL), and on drm/asahi where the kernel takes
    * cached binds, pure DEVICE_LOCAL is always exposed at index 0 in
    * strict-subset order, and external dma-buf/HOST_TRANSFER queries exclude
    * index 0 so GPU-cached private memory is never shared or CPU-mapped. */
   for (unsigned asahi = 0; asahi < 2; asahi++) {
      struct hk_instance instance = {0};
      struct hk_physical_device pdev = {0};
      struct hk_device dev = {0};
      struct agx_aurora_v2_state v2 = {0};
      pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
      pdev.vk.instance = &instance.vk;
      pdev.dev.chip = AGX_CHIP_G17G;
      strcpy(pdev.dev.name, "test");
      pdev.dev.aurora_v2 = asahi ? NULL : &v2;
      pdev.dev.asahi_cached_binds = asahi;
      dev.vk.physical = &pdev.vk;
      dev.dev.aurora_v2 = pdev.dev.aurora_v2;
      dev.dev.asahi_cached_binds = asahi;
      vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

      const driConfigFileParseParams params = {
         .driverName = "hk",
         .applicationName = "Other game",
         .engineName = "vkd3d-proton",
      };
      hk_parse_dri_options(&instance.drirc, &params);

      hk_init_memory_types(&pdev, 0);
      assert(pdev.mem_type_count == 3);
      const VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      assert(pdev.mem_types[0].propertyFlags ==
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      assert(pdev.mem_types[1].propertyFlags == uma);
      assert(pdev.mem_types[2].propertyFlags ==
             (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
      check_memory_type_order(&pdev);

      struct vk_features features = {0};
      hk_get_device_properties(&pdev.dev, &instance, &features,
                               &pdev.vk.properties);
      assert(pdev.vk.properties.vendorID == 0x106b);
      assert(!pdev.vk.properties.identicalMemoryTypeRequirements);

      /* With GPU-cached private binds, HOST_TRANSFER_BIT excludes mem_types[0]
       * (AGX_BO_GPU_CACHED) and demotes non-external images to uncached
       * mappings. Non-block-compressed plain images keep identicalMemoryLayout
       * = VK_TRUE (preserving Zink's feedback-loop compression probe) but must
       * report optimalDeviceAccess = VK_FALSE so clients do not forfeit GPU L2
       * + SLC caching. Block-compressed formats must keep optimalDeviceAccess =
       * VK_TRUE per the Vulkan spec, and external images already exclude
       * GPU-cached memory so HOST_TRANSFER_BIT adds no cache penalty. */
      static const enum agx_chip hic_chips[] = { AGX_CHIP_G17P, AGX_CHIP_G17G };
      for (unsigned ci = 0; ci < ARRAY_SIZE(hic_chips); ci++) {
         pdev.dev.chip = hic_chips[ci];
         hk_get_device_properties(&pdev.dev, &instance, &features,
                                  &pdev.vk.properties);
         const VkImageUsageFlags color_usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

         VkHostImageCopyDevicePerformanceQueryEXT hic = query_hic_perf(
            &pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
            color_usage, 0);
         assert(hic.identicalMemoryLayout == VK_FALSE);
         assert(hic.optimalDeviceAccess == VK_FALSE);

         hic = query_hic_perf(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_TILING_OPTIMAL,
                              color_usage |
                                 VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
                              0);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_FALSE);

         hic = query_hic_perf(&pdev, VK_FORMAT_R32_UINT,
                              VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_STORAGE_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              0);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_FALSE);

         hic = query_hic_perf(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_TILING_LINEAR,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              0);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_FALSE);

         hic = query_hic_perf(&pdev, VK_FORMAT_BC7_UNORM_BLOCK,
                              VK_IMAGE_TILING_OPTIMAL,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              0);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_TRUE);

         hic = query_hic_perf(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_TILING_LINEAR,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_TRUE);

         hic = query_hic_perf(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_TILING_OPTIMAL, color_usage,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
         assert(hic.identicalMemoryLayout == VK_TRUE);
         assert(hic.optimalDeviceAccess == VK_TRUE);
      }

      VkMemoryFdPropertiesKHR props = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
      };
      assert(hk_GetMemoryFdPropertiesKHR(
                hk_device_to_handle(&dev),
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 42,
                &props) == VK_SUCCESS);
      assert(props.memoryTypeBits == 0x6u);
      assert(shared_bo.refcnt == 1);

      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkDeviceImageMemoryRequirements req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ici,
      };
      VkMemoryRequirements2 req = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x7u);

      ici.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      /* Separate stencil HOST_TRANSFER_BIT must also exclude non-HOST_VISIBLE
       * memory types even when depth usage lacks HOST_TRANSFER_BIT. */
      VkImageStencilUsageCreateInfo stencil_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkImageCreateInfo ds_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &stencil_usage,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkDeviceImageMemoryRequirements ds_req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ds_ici,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &ds_req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x7u);

      stencil_usage.stencilUsage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &ds_req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      /* Small SAMPLED | TRANSFER_DST textures must NOT prefer dedicated
       * allocations even though hk_image_init() adds COLOR_ATTACHMENT_BIT
       * internally for meta clears/blits. Genuine attachments and >= 4 MiB
       * images still prefer dedicated allocations. */
      {
         VkMemoryDedicatedRequirements ded = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
         };
         VkMemoryRequirements2 ded_req = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &ded,
         };
         VkImageCreateInfo tex_ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {256, 256, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         };
         VkDeviceImageMemoryRequirements tex_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
            .pCreateInfo = &tex_ici,
         };
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded_req.memoryRequirements.size < (4ull << 20));
         assert(!ded.prefersDedicatedAllocation);
         assert(!ded.requiresDedicatedAllocation);

         /* Large (>= 4 MiB) sampled texture still prefers dedicated. */
         tex_ici.extent.width = 2048;
         tex_ici.extent.height = 2048;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded_req.memoryRequirements.size >= (4ull << 20));
         assert(ded.prefersDedicatedAllocation);
         assert(!ded.requiresDedicatedAllocation);

         /* Small genuine color attachment still prefers dedicated. */
         tex_ici.extent.width = 256;
         tex_ici.extent.height = 256;
         tex_ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);

         /* Small genuine depth/stencil attachment still prefers dedicated. */
         tex_ici.format = VK_FORMAT_D32_SFLOAT;
         tex_ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);

         /* Separate stencil-only attachment usage also prefers dedicated. */
         VkImageStencilUsageCreateInfo st_att = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
            .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         };
         tex_ici.pNext = &st_att;
         tex_ici.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
         tex_ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);
      }

      ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      VkExternalMemoryImageCreateInfo ext_ici = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      ici.pNext = &ext_ici;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      /* Non-sparse, non-disjoint DMA-BUF external images must report
       * VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT and both
       * prefersDedicatedAllocation and requiresDedicatedAllocation = VK_TRUE
       * (for both LINEAR and DRM_FORMAT_MODIFIER_EXT), while disjoint
       * multi-planar DMA-BUF images and OPAQUE_FD-only images keep
       * requiresDedicatedAllocation = VK_FALSE. */
      {
         const VkExternalMemoryFeatureFlags dedicated_bit =
            VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT;
         VkExternalImageFormatProperties ext_fmt_props = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
         };
         VkImageFormatProperties2 fmt_props = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            .pNext = &ext_fmt_props,
         };
         VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
            .sType =
               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         };
         VkPhysicalDeviceExternalImageFormatInfo ext_fmt_info = {
            .sType =
               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         };
         VkPhysicalDeviceImageFormatInfo2 fmt_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .pNext = &ext_fmt_info,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         };

         /* DMA-BUF + LINEAR -> DEDICATED_ONLY_BIT set. */
         assert(hk_GetPhysicalDeviceImageFormatProperties2(
                   hk_physical_device_to_handle(&pdev), &fmt_info,
                   &fmt_props) == VK_SUCCESS);
         assert(ext_fmt_props.externalMemoryProperties.externalMemoryFeatures &
                dedicated_bit);

         /* DMA-BUF + DRM_FORMAT_MODIFIER_EXT -> DEDICATED_ONLY_BIT set. */
         fmt_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
         ext_fmt_info.pNext = &mod_info;
         memset(&ext_fmt_props.externalMemoryProperties, 0,
                sizeof(ext_fmt_props.externalMemoryProperties));
         assert(hk_GetPhysicalDeviceImageFormatProperties2(
                   hk_physical_device_to_handle(&pdev), &fmt_info,
                   &fmt_props) == VK_SUCCESS);
         assert(ext_fmt_props.externalMemoryProperties.externalMemoryFeatures &
                dedicated_bit);

         /* DMA-BUF + DISJOINT -> DEDICATED_ONLY_BIT clear. */
         fmt_info.tiling = VK_IMAGE_TILING_LINEAR;
         fmt_info.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
         fmt_info.flags = VK_IMAGE_CREATE_DISJOINT_BIT;
         ext_fmt_info.pNext = NULL;
         memset(&ext_fmt_props.externalMemoryProperties, 0,
                sizeof(ext_fmt_props.externalMemoryProperties));
         assert(hk_GetPhysicalDeviceImageFormatProperties2(
                   hk_physical_device_to_handle(&pdev), &fmt_info,
                   &fmt_props) == VK_SUCCESS);
         assert(!(ext_fmt_props.externalMemoryProperties.externalMemoryFeatures &
                  dedicated_bit));

         /* OPAQUE_FD alone (LINEAR and OPTIMAL) -> DEDICATED_ONLY_BIT clear. */
         fmt_info.format = VK_FORMAT_R8G8B8A8_UNORM;
         fmt_info.flags = 0;
         ext_fmt_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
         memset(&ext_fmt_props.externalMemoryProperties, 0,
                sizeof(ext_fmt_props.externalMemoryProperties));
         assert(hk_GetPhysicalDeviceImageFormatProperties2(
                   hk_physical_device_to_handle(&pdev), &fmt_info,
                   &fmt_props) == VK_SUCCESS);
         assert(!(ext_fmt_props.externalMemoryProperties.externalMemoryFeatures &
                  dedicated_bit));

         fmt_info.tiling = VK_IMAGE_TILING_OPTIMAL;
         memset(&ext_fmt_props.externalMemoryProperties, 0,
                sizeof(ext_fmt_props.externalMemoryProperties));
         assert(hk_GetPhysicalDeviceImageFormatProperties2(
                   hk_physical_device_to_handle(&pdev), &fmt_info,
                   &fmt_props) == VK_SUCCESS);
         assert(!(ext_fmt_props.externalMemoryProperties.externalMemoryFeatures &
                  dedicated_bit));

         /* Memory requirements checks matching the format properties above. */
         VkMemoryDedicatedRequirements ded = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
         };
         VkMemoryRequirements2 ded_req = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &ded,
         };
         VkExternalMemoryImageCreateInfo dmabuf_ext = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         };
         VkImageCreateInfo ext_img = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &dmabuf_ext,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {256, 256, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         };
         VkDeviceImageMemoryRequirements ext_req_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
            .pCreateInfo = &ext_img,
         };
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &ext_req_info, &ded_req);
         assert(ded.prefersDedicatedAllocation == VK_TRUE);
         assert(ded.requiresDedicatedAllocation == VK_TRUE);

         /* DMA-BUF + DRM_FORMAT_MODIFIER_EXT -> prefers & requires true. */
         const uint64_t linear_mod = DRM_FORMAT_MOD_LINEAR;
         VkImageDrmFormatModifierListCreateInfoEXT mod_list = {
            .sType =
               VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
            .drmFormatModifierCount = 1,
            .pDrmFormatModifiers = &linear_mod,
         };
         dmabuf_ext.pNext = &mod_list;
         ext_img.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &ext_req_info, &ded_req);
         assert(ded.prefersDedicatedAllocation == VK_TRUE);
         assert(ded.requiresDedicatedAllocation == VK_TRUE);

         /* DMA-BUF | OPAQUE_FD -> prefers & requires true. */
         dmabuf_ext.pNext = NULL;
         dmabuf_ext.handleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
         ext_img.tiling = VK_IMAGE_TILING_LINEAR;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &ext_req_info, &ded_req);
         assert(ded.prefersDedicatedAllocation == VK_TRUE);
         assert(ded.requiresDedicatedAllocation == VK_TRUE);

         /* Disjoint multi-planar DMA-BUF -> prefers & requires false. */
         dmabuf_ext.handleTypes =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
         ext_img.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
         ext_img.flags = VK_IMAGE_CREATE_DISJOINT_BIT;
         ext_req_info.planeAspect = VK_IMAGE_ASPECT_PLANE_0_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &ext_req_info, &ded_req);
         assert(ded.prefersDedicatedAllocation == VK_FALSE);
         assert(ded.requiresDedicatedAllocation == VK_FALSE);

         /* OPAQUE_FD alone -> prefers & requires false (suballocation OK). */
         dmabuf_ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
         ext_img.format = VK_FORMAT_R8G8B8A8_UNORM;
         ext_img.flags = 0;
         ext_req_info.planeAspect = 0;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &ext_req_info, &ded_req);
         assert(ded.prefersDedicatedAllocation == VK_FALSE);
         assert(ded.requiresDedicatedAllocation == VK_FALSE);
      }

      driDestroyOptionCache(&instance.drirc.options);
      driDestroyOptionInfo(&instance.drirc.available_options);
      vk_object_base_finish(&dev.vk.base);
   }

   /* M6 & M7: verify maxEmbeddedImmutableSamplers matches usable sampler heap
    * capacity per generation, and extendedDynamicState3SampleLocationsEnable
    * stays gated on EXT_sample_locations (e.g. G18G without kernel support). */
   {
      struct hk_instance instance = {0};
      const driConfigFileParseParams params = {
         .driverName = "hk",
         .applicationName = "test",
      };
      hk_parse_dri_options(&instance.drirc, &params);

      const struct {
         enum agx_chip chip;
         uint64_t kernel_features;
         uint32_t expect_embedded_samplers;
         bool expect_sample_locations;
      } cases[] = {
         {AGX_CHIP_G13G, 0, 2032u, true},
         {AGX_CHIP_G14G, 0, 2032u, true},
         {AGX_CHIP_G15G, 0, 4095u, true},
         {AGX_CHIP_G16G, 0, 4095u, true},
         {AGX_CHIP_G17P, 0, 4095u, true},
         {AGX_CHIP_G17G, 0, 2047u, true},
         {AGX_CHIP_G17S, 0, 2047u, true},
         {AGX_CHIP_G17D, 0, 2047u, true},
         {AGX_CHIP_G18G, 0, 2047u, false},
         {AGX_CHIP_G18G, DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS, 2047u, true},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct hk_physical_device pdev = {0};
         pdev.vk.instance = &instance.vk;
         pdev.dev.chip = cases[i].chip;
         pdev.dev.params.features = cases[i].kernel_features;
         strcpy(pdev.dev.name, "test");

         struct vk_device_extension_table ext = {0};
         struct vk_features feats = {0};
         struct vk_properties props = {0};
         hk_get_device_extensions(&pdev.dev, &instance, &ext);
         hk_get_device_features(&pdev.dev, &instance, &ext, &feats);
         hk_get_device_properties(&pdev.dev, &instance, &feats, &props);

         assert(props.maxEmbeddedImmutableSamplers ==
                cases[i].expect_embedded_samplers);
         assert(props.maxEmbeddedImmutableSamplers >= 2032u);
         assert(props.maxEmbeddedImmutableSamplers ==
                MAX2(2032u, hk_sampler_heap_capacity(cases[i].chip) -
                               hk_sampler_heap_reserved_slots(cases[i].chip)));
         assert(ext.EXT_sample_locations == cases[i].expect_sample_locations);
         assert(feats.extendedDynamicState3SampleLocationsEnable ==
                ext.EXT_sample_locations);
      }

      driDestroyOptionCache(&instance.drirc.options);
      driDestroyOptionInfo(&instance.drirc.available_options);
   }
   return 0;
}
