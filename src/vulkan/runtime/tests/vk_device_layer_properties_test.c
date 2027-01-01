/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include "vk_common_entrypoints.h"
#include "vk_physical_device.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Drivers provide no device layers. Both forms of the legacy enumeration
 * must report success with zero results, and must not write any properties.
 */
int
main(void)
{
   struct vk_physical_device physical = {0};
   vk_object_base_instance_init(NULL, &physical.base,
                                VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   VkPhysicalDevice handle = vk_physical_device_to_handle(&physical);

   static const uint32_t capacities[] = {0, 1, 2, 3};
   unsigned failures = 0;
   for (unsigned i = 0; i < sizeof(capacities) / sizeof(capacities[0]); i++) {
      uint32_t count = capacities[i];
      if (vk_common_EnumerateDeviceLayerProperties(handle, &count, NULL) !=
             VK_SUCCESS || count != 0)
         failures++;

      VkLayerProperties props[3], before[3];
      memset(props, 0xa5, sizeof(props));
      memcpy(before, props, sizeof(props));
      count = capacities[i];
      if (vk_common_EnumerateDeviceLayerProperties(handle, &count, props) !=
             VK_SUCCESS || count != 0)
         failures++;
      if (memcmp(props, before, sizeof(props)) != 0)
         failures++;
   }

   /* A count query must ignore the caller's initial count value. */
   uint32_t count = UINT32_MAX;
   if (vk_common_EnumerateDeviceLayerProperties(handle, &count, NULL) !=
          VK_SUCCESS || count != 0)
      failures++;

   vk_object_base_finish(&physical.base);
   if (failures)
      fprintf(stderr, "%u device layer enumeration checks failed\n", failures);
   return failures != 0;
}
