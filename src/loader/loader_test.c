/* SPDX-License-Identifier: MIT */

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <xf86drm.h>

#include "loader.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static int mock_node_type = -1;
static int mock_get_device2_rc = -EACCES;
static int mock_available_nodes = 0;
static int get_device2_calls = 0;
static drmDevice mock_device;

int
drmGetNodeTypeFromFd(int fd)
{
   (void)fd;
   return mock_node_type;
}

int
drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
   (void)fd;
   (void)flags;
   get_device2_calls++;
   if (mock_get_device2_rc != 0)
      return mock_get_device2_rc;

   mock_device.available_nodes = mock_available_nodes;
   *device = &mock_device;
   return 0;
}

void
drmFreeDevice(drmDevicePtr *device)
{
   *device = NULL;
}

int
main(void)
{
   /* A render node is render-capable even when drmGetDevice2() is blocked
    * (e.g. inside a sandbox without /sys or /dev/dri access).
    */
   mock_node_type = DRM_NODE_RENDER;
   mock_get_device2_rc = -EACCES;
   get_device2_calls = 0;
   CHECK(loader_is_device_render_capable(3));
   CHECK(get_device2_calls == 0);

   /* A display-only primary node (no render node) must report false. */
   mock_node_type = DRM_NODE_PRIMARY;
   mock_get_device2_rc = 0;
   mock_available_nodes = 1 << DRM_NODE_PRIMARY;
   get_device2_calls = 0;
   CHECK(!loader_is_device_render_capable(3));
   CHECK(get_device2_calls == 1);

   /* A primary node backed by a render-capable GPU must report true. */
   mock_node_type = DRM_NODE_PRIMARY;
   mock_get_device2_rc = 0;
   mock_available_nodes = (1 << DRM_NODE_PRIMARY) | (1 << DRM_NODE_RENDER);
   get_device2_calls = 0;
   CHECK(loader_is_device_render_capable(3));
   CHECK(get_device2_calls == 1);

   /* Non-DRM / invalid fd where drmGetDevice2() fails must report false. */
   mock_node_type = -1;
   mock_get_device2_rc = -EBADF;
   get_device2_calls = 0;
   CHECK(!loader_is_device_render_capable(-1));
   CHECK(get_device2_calls == 1);

   return 0;
}
