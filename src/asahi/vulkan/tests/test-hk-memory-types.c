/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>

#include "asahi/lib/agx_bo.h"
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

static void
test_memory_types(const char *app, const char *engine, bool rdr2)
{
   struct hk_instance instance = {0};
   struct hk_physical_device pdev = {0};
   struct hk_device dev = {0};
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const driConfigFileParseParams params = {
      .driverName = "hk",
      .applicationName = app,
      .engineName = engine,
   };
   hk_parse_dri_options(&instance.drirc, &params);
   assert(instance.drirc.debug.force_vk_vendor == (rdr2 ? 0x106b : 0));

   hk_init_memory_types(&pdev, 0);
   assert(pdev.mem_type_count == (rdr2 ? 3 : 2));
   const VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   assert(pdev.mem_types[0].propertyFlags ==
          (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
   assert(pdev.mem_types[1].propertyFlags == uma);
   if (rdr2)
      assert(pdev.mem_types[2].propertyFlags ==
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   for (unsigned i = 0; i < pdev.mem_type_count; i++)
      assert(pdev.mem_types[i].heapIndex == 0);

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
   test_memory_types("Other game", "vkd3d-proton", false);
   test_memory_types("Test Red Dead Redemption 2", "SGA", false);
   test_memory_types("Red Dead Redemption 2 Demo", "SGA", false);
   test_memory_types("Red Dead Redemption 2", "SGA", true);
   return 0;
}
