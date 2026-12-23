/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 * vkGetEventStatus() must report a lost device instead of an event that a
 * failed submission will never set. No GPU used.
 */
#include <stdio.h>
#include <stdlib.h>
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_event.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned check_calls;

/* Stands in for hk_check_status() noticing a failed VM after GPU recovery. */
static VkResult
report_vm_fault(struct vk_device *dev)
{
   ++check_calls;
   p_atomic_inc(&dev->_lost.lost);
   return VK_ERROR_DEVICE_LOST;
}

static VkResult
healthy(struct vk_device *dev)
{
   ++check_calls;
   return VK_SUCCESS;
}

int
main(void)
{
   struct hk_device *hdev = calloc(1, sizeof(*hdev));
   struct hk_event *event = calloc(1, sizeof(*event));
   /* The status of the event, and the count of its resets. */
   uint64_t slot[2] = {0};
   CHECK(hdev && event);
   struct vk_device *dev = &hdev->vk;
   vk_object_base_init(dev, &dev->base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(dev, &event->base, VK_OBJECT_TYPE_EVENT);
   dev->_lost.reported = true;
   event->status = slot;
   VkDevice d = hk_device_to_handle(hdev);
   VkEvent e = hk_event_to_handle(event);

   dev->check_status = healthy;
   CHECK(hk_GetEventStatus(d, e) == VK_EVENT_RESET);
   slot[0] = 1;
   CHECK(hk_GetEventStatus(d, e) == VK_EVENT_SET);
   CHECK(check_calls == 2);

   /* The submission that would set the event was failed by recovery. */
   slot[0] = 0;
   dev->check_status = report_vm_fault;
   CHECK(hk_GetEventStatus(d, e) == VK_ERROR_DEVICE_LOST);
   CHECK(check_calls == 3 && vk_device_is_lost_no_report(dev));

   /* Once lost, stays lost without asking the kernel again, even if set. */
   slot[0] = 1;
   CHECK(hk_GetEventStatus(d, e) == VK_ERROR_DEVICE_LOST);
   CHECK(check_calls == 3);

   vk_object_base_finish(&event->base);
   vk_object_base_finish(&dev->base);
   free(event);
   free(hdev);
   printf("hk_event_status_lost: PASS\n");
   return 0;
}
