/* SPDX-License-Identifier: MIT */

/*
 * Creates explicit sync swapchains on a mock device and a small Wayland server
 * that runs in a thread. Each import of a sync timeline fails in turn, as if
 * libwayland-client could not allocate the new object. The swapchain must then
 * report the error and release everything it created exactly once.
 */

#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <wayland-client.h>
#include <wayland-server.h>

#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_sync_provider.h"
#include "linux-drm-syncobj-v1-client-protocol.h"

#define IMAGE_COUNT 2
#define MAX_OBJECTS 16

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      abort();
   }
}

/* Counts how often each object is destroyed. Handles are the index plus 1. */
struct objects {
   const char *name;
   unsigned count;
   unsigned destroys[MAX_OBJECTS];
};

static struct objects images = {"image"};
static struct objects memories = {"memory"};
static struct objects semaphores = {"semaphore"};
static struct objects syncobjs = {"syncobj"};
static struct objects timelines = {"timeline"};
static struct objects *const all_objects[] = {
   &images, &memories, &semaphores, &syncobjs, &timelines,
};

static uintptr_t
create_object(struct objects *objects)
{
   require(objects->count < MAX_OBJECTS, "too many objects");
   objects->destroys[objects->count] = 0;
   return ++objects->count;
}

/* Returns whether this is the first time. */
static bool
destroy_object(struct objects *objects, uintptr_t handle)
{
   if (!handle)
      return false;

   require(handle <= objects->count, "destroyed an unknown object");
   return ++objects->destroys[handle - 1] == 1;
}

/* Sync timelines, without a second destroy of the freed proxy. */
static struct wp_linux_drm_syncobj_timeline_v1 *timeline_proxies[MAX_OBJECTS];
static unsigned num_imports, fail_import;

static struct wp_linux_drm_syncobj_timeline_v1 *
import_timeline(struct wp_linux_drm_syncobj_manager_v1 *manager, int32_t fd)
{
   if (++num_imports == fail_import)
      return NULL;

   struct wp_linux_drm_syncobj_timeline_v1 *timeline =
      wp_linux_drm_syncobj_manager_v1_import_timeline(manager, fd);
   require(timeline != NULL, "cannot import a timeline");
   timeline_proxies[create_object(&timelines) - 1] = timeline;
   return timeline;
}

static void
destroy_timeline(struct wp_linux_drm_syncobj_timeline_v1 *timeline)
{
   for (unsigned i = 0; i < timelines.count; i++) {
      if (timeline_proxies[i] == timeline) {
         if (destroy_object(&timelines, i + 1))
            wp_linux_drm_syncobj_timeline_v1_destroy(timeline);
         return;
      }
   }
   require(false, "destroyed an unknown timeline");
}

#define wp_linux_drm_syncobj_manager_v1_import_timeline import_timeline
#define wp_linux_drm_syncobj_timeline_v1_destroy destroy_timeline
#include "../wsi_common_wayland.c"

/* Mock device */

static int
open_fd(void)
{
   int fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   require(fd >= 0, "cannot open /dev/null");
   return fd;
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_CreateImage(VkDevice device, const VkImageCreateInfo *info,
                 const VkAllocationCallbacks *alloc, VkImage *image)
{
   *image = (VkImage)create_object(&images);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyImage(VkDevice device, VkImage image,
                  const VkAllocationCallbacks *alloc)
{
   destroy_object(&images, (uintptr_t)image);
}

static VKAPI_ATTR void VKAPI_CALL
mock_GetImageMemoryRequirements(VkDevice device, VkImage image,
                                VkMemoryRequirements *reqs)
{
   *reqs = (VkMemoryRequirements) {
      .size = 64 * 64 * 4,
      .alignment = 4096,
      .memoryTypeBits = 1,
   };
}

static VKAPI_ATTR void VKAPI_CALL
mock_GetImageSubresourceLayout(VkDevice device, VkImage image,
                               const VkImageSubresource *subresource,
                               VkSubresourceLayout *layout)
{
   *layout = (VkSubresourceLayout) {
      .size = 64 * 64 * 4,
      .rowPitch = 64 * 4,
   };
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info,
                    const VkAllocationCallbacks *alloc, VkDeviceMemory *memory)
{
   *memory = (VkDeviceMemory)create_object(&memories);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_FreeMemory(VkDevice device, VkDeviceMemory memory,
                const VkAllocationCallbacks *alloc)
{
   destroy_object(&memories, (uintptr_t)memory);
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_BindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                     VkDeviceSize offset)
{
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_GetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *info, int *fd)
{
   *fd = open_fd();
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_CreateSemaphore(VkDevice device, const VkSemaphoreCreateInfo *info,
                     const VkAllocationCallbacks *alloc, VkSemaphore *semaphore)
{
   *semaphore = (VkSemaphore)create_object(&semaphores);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroySemaphore(VkDevice device, VkSemaphore semaphore,
                      const VkAllocationCallbacks *alloc)
{
   destroy_object(&semaphores, (uintptr_t)semaphore);
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_GetSemaphoreFdKHR(VkDevice device, const VkSemaphoreGetFdInfoKHR *info,
                       int *fd)
{
   *fd = open_fd();
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyBuffer(VkDevice device, VkBuffer buffer,
                   const VkAllocationCallbacks *alloc)
{
   require(buffer == VK_NULL_HANDLE, "there is no blit buffer");
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyQueryPool(VkDevice device, VkQueryPool pool,
                      const VkAllocationCallbacks *alloc)
{
   require(pool == VK_NULL_HANDLE, "there is no query pool");
}

static int
mock_fd_to_handle(struct util_sync_provider *provider, int fd, uint32_t *handle)
{
   *handle = create_object(&syncobjs);
   return 0;
}

static int
mock_destroy_syncobj(struct util_sync_provider *provider, uint32_t handle)
{
   destroy_object(&syncobjs, handle);
   return 0;
}

/* Wayland server: accepts every request, and creates and destroys objects. */

static int num_resources;

static int
server_dispatch(const void *implementation, void *target, uint32_t opcode,
                const struct wl_message *message, union wl_argument *args);

static void
server_resource_destroyed(struct wl_resource *resource)
{
   p_atomic_dec(&num_resources);
}

static void
server_create_resource(struct wl_client *client,
                       const struct wl_interface *interface, uint32_t version,
                       uint32_t id)
{
   struct wl_resource *resource =
      wl_resource_create(client, interface,
                         MIN2(version, (uint32_t)interface->version), id);
   require(resource != NULL, "cannot create a Wayland resource");
   wl_resource_set_dispatcher(resource, server_dispatch, NULL, NULL,
                              server_resource_destroyed);
   p_atomic_inc(&num_resources);
}

static int
server_dispatch(const void *implementation, void *target, uint32_t opcode,
                const struct wl_message *message, union wl_argument *args)
{
   struct wl_resource *resource = target;
   unsigned arg = 0;

   for (const char *type = message->signature; *type; type++) {
      if (*type == '?' || (*type >= '0' && *type <= '9'))
         continue;

      if (*type == 'h')
         close(args[arg].h);
      else if (*type == 'n')
         server_create_resource(wl_resource_get_client(resource),
                                message->types[arg],
                                wl_resource_get_version(resource), args[arg].n);
      arg++;
   }

   if (!strcmp(message->name, "destroy"))
      wl_resource_destroy(resource);
   return 0;
}

static void
server_bind(struct wl_client *client, void *interface, uint32_t version,
            uint32_t id)
{
   server_create_resource(client, interface, version, id);
}

static void *
server_run(void *display)
{
   wl_display_run(display);
   return NULL;
}

/* Test */

static void
client_global(void *data, struct wl_registry *registry, uint32_t name,
              const char *interface, uint32_t version)
{
   struct wl_compositor **compositor = data;
   if (!strcmp(interface, wl_compositor_interface.name))
      *compositor = wl_registry_bind(registry, name, &wl_compositor_interface, 1);
}

static void
client_global_remove(void *data, struct wl_registry *registry, uint32_t name)
{
}

static const struct wl_registry_listener client_registry_listener = {
   .global = client_global,
   .global_remove = client_global_remove,
};

static int
count_resources(struct wl_display *display)
{
   require(wl_display_roundtrip(display) >= 0, "Wayland connection lost");
   return p_atomic_read(&num_resources);
}

static bool
run(struct wsi_device *wsi, struct vk_device *device,
    struct vk_instance *instance, struct wl_display *display,
    struct wl_surface *wl_surface, unsigned fail)
{
   const unsigned total_imports = IMAGE_COUNT * WSI_ES_COUNT;
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   const int resources = count_resources(display);

   for (unsigned i = 0; i < ARRAY_SIZE(all_objects); i++)
      all_objects[i]->count = 0;
   num_imports = 0;
   fail_import = fail;

   const VkWaylandSurfaceCreateInfoKHR surface_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = display,
      .surface = wl_surface,
   };
   VkSurfaceKHR surface;
   VkResult result = wsi_CreateWaylandSurfaceKHR(vk_instance_to_handle(instance),
                                                 &surface_info, NULL, &surface);
   require(result == VK_SUCCESS, "cannot create the surface");

   const VkSwapchainCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = IMAGE_COUNT,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = {64, 64},
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
   };
   struct wsi_swapchain *chain = NULL;
   result = wsi->wsi[VK_ICD_WSI_PLATFORM_WAYLAND]->create_swapchain(
      VkIcdSurfaceBase_from_handle(surface), vk_device_to_handle(device), wsi,
      &info, alloc, &chain);
   if (result == VK_SUCCESS)
      chain->destroy(chain, alloc);
   wsi_DestroySurfaceKHR(vk_instance_to_handle(instance), surface, NULL);

   bool ok = true;
   if (result != (fail ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS)) {
      fprintf(stderr, "import %u fails: wrong result %d\n", fail, result);
      ok = false;
   }
   if (num_imports != (fail ? fail : total_imports)) {
      fprintf(stderr, "import %u fails: %u imports\n", fail, num_imports);
      ok = false;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(all_objects); i++) {
      const struct objects *objects = all_objects[i];
      for (unsigned j = 0; j < objects->count; j++) {
         if (objects->destroys[j] != 1) {
            fprintf(stderr, "import %u fails: %s %u destroyed %u times\n", fail,
                    objects->name, j, objects->destroys[j]);
            ok = false;
         }
      }
   }
   const int leaked = count_resources(display) - resources;
   if (leaked) {
      fprintf(stderr, "import %u fails: %d Wayland objects left\n", fail, leaked);
      ok = false;
   }
   return ok;
}

int
main(void)
{
   static const struct {
      const struct wl_interface *interface;
      int version;
   } globals[] = {
      {&wl_compositor_interface, 1},
      {&zwp_linux_dmabuf_v1_interface, 3},
      {&wp_linux_drm_syncobj_manager_v1_interface, 1},
   };
   struct wl_display *server = wl_display_create();
   require(server != NULL, "cannot create the Wayland server");
   for (unsigned i = 0; i < ARRAY_SIZE(globals); i++) {
      require(wl_global_create(server, globals[i].interface, globals[i].version,
                               (void *)globals[i].interface, server_bind) != NULL,
              "cannot create a Wayland global");
   }
   int sockets[2];
   require(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) &&
           wl_client_create(server, sockets[0]) != NULL,
           "cannot create the Wayland client");
   pthread_t thread;
   require(!pthread_create(&thread, NULL, server_run, server),
           "cannot start the Wayland server");

   struct wl_display *display = wl_display_connect_to_fd(sockets[1]);
   require(display != NULL, "cannot connect to the Wayland server");
   struct wl_compositor *compositor = NULL;
   struct wl_registry *registry = wl_display_get_registry(display);
   wl_registry_add_listener(registry, &client_registry_listener, &compositor);
   wl_display_roundtrip(display);
   require(compositor != NULL, "no wl_compositor");
   struct wl_surface *surface = wl_compositor_create_surface(compositor);

   struct vk_instance instance = {.alloc = *vk_default_allocator()};
   vk_object_base_init(NULL, &instance.base, VK_OBJECT_TYPE_INSTANCE);

   struct util_sync_provider sync = {
      .fd_to_handle = mock_fd_to_handle,
      .destroy = mock_destroy_syncobj,
   };
   struct vk_device device = {
      .alloc = *vk_default_allocator(),
      .sync = &sync,
   };
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);

   struct wsi_device wsi = {
      .memory_props = {
         .memoryTypeCount = 1,
         .memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      },
      .timeline_semaphore_export_handle_types =
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
      .has_timeline_semaphore = true,
      .supports_scanout = true,
      .override_present_mode = VK_PRESENT_MODE_MAX_ENUM_KHR,
      .CreateImage = mock_CreateImage,
      .DestroyImage = mock_DestroyImage,
      .GetImageMemoryRequirements = mock_GetImageMemoryRequirements,
      .GetImageSubresourceLayout = mock_GetImageSubresourceLayout,
      .AllocateMemory = mock_AllocateMemory,
      .FreeMemory = mock_FreeMemory,
      .BindImageMemory = mock_BindImageMemory,
      .GetMemoryFdKHR = mock_GetMemoryFdKHR,
      .CreateSemaphore = mock_CreateSemaphore,
      .DestroySemaphore = mock_DestroySemaphore,
      .GetSemaphoreFdKHR = mock_GetSemaphoreFdKHR,
      .DestroyBuffer = mock_DestroyBuffer,
      .DestroyQueryPool = mock_DestroyQueryPool,
   };
   require(wsi_wl_init_wsi(&wsi, vk_default_allocator(), VK_NULL_HANDLE) ==
              VK_SUCCESS,
           "cannot initialize the Wayland WSI");

   /* 0 lets every import succeed. */
   bool ok = true;
   for (unsigned fail = 0; fail <= IMAGE_COUNT * WSI_ES_COUNT; fail++)
      ok &= run(&wsi, &device, &instance, display, surface, fail);

   wsi_wl_finish_wsi(&wsi, vk_default_allocator());
   vk_object_base_finish(&device.base);
   vk_object_base_finish(&instance.base);
   wl_surface_destroy(surface);
   wl_compositor_destroy(compositor);
   wl_registry_destroy(registry);
   wl_display_disconnect(display);
   wl_display_terminate(server);
   pthread_join(thread, NULL);
   wl_display_destroy_clients(server);
   wl_display_destroy(server);

   return ok ? 0 : 1;
}
