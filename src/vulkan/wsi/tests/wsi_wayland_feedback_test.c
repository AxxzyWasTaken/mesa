/* SPDX-License-Identifier: MIT */

/*
 * Tests Wayland WSI linux-dmabuf feedback handling for split display/render
 * (KMSRO) devices and uncapped swapchain image counts with
 * VK_KHR_swapchain_maintenance1 present-mode groups.
 */

#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <wayland-client.h>
#include <wayland-server.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/anon_file.h"
#include "util/macros.h"
#include "util/u_atomic.h"

#include "../wsi_common_wayland.c"

#define GPU_RENDER_DEV      makedev(226, 128)
#define PLATFORM_DISPLAY_DEV makedev(226, 0)
#define FOREIGN_PCI_DEV     makedev(226, 200)
#define TEST_COMPRESSED_MOD 0x0c00000000000003ULL

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      abort();
   }
}

struct mock_tranche {
   dev_t target_device;
   uint32_t flags;
};

struct mock_server_config {
   int dmabuf_version;
   dev_t main_device;
   unsigned num_tranches;
   struct mock_tranche tranches[4];
   bool advertise_fifo;
   bool advertise_tearing;
};

struct mock_server {
   struct wl_display *display;
   pthread_t thread;
   const struct mock_server_config *cfg;
   int num_resources;
};

struct mock_format_table_entry {
   uint32_t format;
   uint32_t pad;
   uint64_t modifier;
};

static int
server_dispatch(const void *implementation, void *target, uint32_t opcode,
                const struct wl_message *message, union wl_argument *args);

static void
server_resource_destroyed(struct wl_resource *resource)
{
   struct mock_server *srv = wl_resource_get_user_data(resource);
   p_atomic_dec(&srv->num_resources);
}

static struct wl_resource *
server_create_resource(struct mock_server *srv, struct wl_client *client,
                       const struct wl_interface *interface, uint32_t version,
                       uint32_t id)
{
   struct wl_resource *resource =
      wl_resource_create(client, interface,
                         MIN2(version, (uint32_t)interface->version), id);
   require(resource != NULL, "cannot create Wayland resource");
   wl_resource_set_dispatcher(resource, server_dispatch, NULL, srv,
                              server_resource_destroyed);
   p_atomic_inc(&srv->num_resources);
   return resource;
}

static void
server_send_dmabuf_feedback(struct mock_server *srv, struct wl_resource *fb_res)
{
   const struct mock_server_config *cfg = srv->cfg;
   const struct mock_format_table_entry entries[] = {
      { DRM_FORMAT_XRGB8888, 0, TEST_COMPRESSED_MOD },
      { DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR },
   };

   int fd = os_create_anonymous_file(sizeof(entries), "wsi-wl-feedback-test");
   require(fd >= 0, "cannot create anonymous format table file");
   require(write(fd, entries, sizeof(entries)) == (ssize_t)sizeof(entries),
           "cannot write format table");

   /* zwp_linux_dmabuf_feedback_v1 event 1: format_table(fd, size) */
   wl_resource_post_event(fb_res, 1, fd, (uint32_t)sizeof(entries));
   close(fd);

   if (cfg->dmabuf_version < 6) {
      struct wl_array dev_arr;
      wl_array_init(&dev_arr);
      void *dst = wl_array_add(&dev_arr, sizeof(dev_t));
      require(dst != NULL, "wl_array_add main_device failed");
      memcpy(dst, &cfg->main_device, sizeof(dev_t));
      /* event 2: main_device(array) */
      wl_resource_post_event(fb_res, 2, &dev_arr);
      wl_array_release(&dev_arr);
   }

   for (unsigned i = 0; i < cfg->num_tranches; i++) {
      struct wl_array tdev_arr;
      wl_array_init(&tdev_arr);
      void *dst = wl_array_add(&tdev_arr, sizeof(dev_t));
      require(dst != NULL, "wl_array_add target_device failed");
      memcpy(dst, &cfg->tranches[i].target_device, sizeof(dev_t));
      /* event 4: tranche_target_device(array) */
      wl_resource_post_event(fb_res, 4, &tdev_arr);
      wl_array_release(&tdev_arr);

      /* event 6: tranche_flags(uint) */
      wl_resource_post_event(fb_res, 6, cfg->tranches[i].flags);

      const uint16_t indices[] = { 0, 1 };
      struct wl_array idx_arr;
      wl_array_init(&idx_arr);
      dst = wl_array_add(&idx_arr, sizeof(indices));
      require(dst != NULL, "wl_array_add tranche_formats failed");
      memcpy(dst, indices, sizeof(indices));
      /* event 5: tranche_formats(array) */
      wl_resource_post_event(fb_res, 5, &idx_arr);
      wl_array_release(&idx_arr);

      /* event 3: tranche_done() */
      wl_resource_post_event(fb_res, 3);
   }

   /* event 0: done() */
   wl_resource_post_event(fb_res, 0);
}

static int
server_dispatch(const void *implementation, void *target, uint32_t opcode,
                const struct wl_message *message, union wl_argument *args)
{
   struct wl_resource *resource = target;
   struct mock_server *srv = wl_resource_get_user_data(resource);
   struct wl_resource *created = NULL;
   unsigned arg = 0;

   for (const char *type = message->signature; *type; type++) {
      if (*type == '?' || (*type >= '0' && *type <= '9'))
         continue;

      if (*type == 'h') {
         close(args[arg].h);
      } else if (*type == 'n') {
         created = server_create_resource(srv,
                                          wl_resource_get_client(resource),
                                          message->types[arg],
                                          wl_resource_get_version(resource),
                                          args[arg].n);
      }
      arg++;
   }

   if (created &&
       (!strcmp(message->name, "get_default_feedback") ||
        !strcmp(message->name, "get_surface_feedback"))) {
      server_send_dmabuf_feedback(srv, created);
   }

   if (!strcmp(message->name, "destroy"))
      wl_resource_destroy(resource);
   return 0;
}

struct mock_global_ctx {
   struct mock_server *srv;
   const struct wl_interface *interface;
};

static void
server_bind_ctx(struct wl_client *client, void *data, uint32_t version,
                uint32_t id)
{
   struct mock_global_ctx *ctx = data;
   server_create_resource(ctx->srv, client, ctx->interface, version, id);
}

static void *
server_run(void *data)
{
   struct mock_server *srv = data;
   wl_display_run(srv->display);
   return NULL;
}

/* Mock Vulkan device callbacks */

static uintptr_t next_handle = 1;
static uint64_t last_created_image_modifier = DRM_FORMAT_MOD_INVALID;
static unsigned buffer_create_count = 0;

static VKAPI_ATTR void VKAPI_CALL
mock_GetPhysicalDeviceFormatProperties(VkPhysicalDevice physicalDevice,
                                       VkFormat format,
                                       VkFormatProperties *pFormatProperties)
{
   *pFormatProperties = (VkFormatProperties) {
      .linearTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
      .optimalTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
   };
}

static VKAPI_ATTR void VKAPI_CALL
mock_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                        VkFormat format,
                                        VkFormatProperties2 *pFormatProperties)
{
   mock_GetPhysicalDeviceFormatProperties(physicalDevice, format,
                                          &pFormatProperties->formatProperties);

   VkDrmFormatModifierPropertiesListEXT *mod_list =
      vk_find_struct(pFormatProperties->pNext,
                     DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT);
   if (mod_list) {
      static const VkDrmFormatModifierPropertiesEXT props[] = {
         {
            .drmFormatModifier = TEST_COMPRESSED_MOD,
            .drmFormatModifierPlaneCount = 1,
            .drmFormatModifierTilingFeatures =
               VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
         },
         {
            .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
            .drmFormatModifierPlaneCount = 1,
            .drmFormatModifierTilingFeatures =
               VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
         },
      };
      if (!mod_list->pDrmFormatModifierProperties) {
         mod_list->drmFormatModifierCount = ARRAY_SIZE(props);
      } else {
         uint32_t n = MIN2(mod_list->drmFormatModifierCount, ARRAY_SIZE(props));
         memcpy(mod_list->pDrmFormatModifierProperties, props,
                n * sizeof(props[0]));
         mod_list->drmFormatModifierCount = n;
      }
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties) {
      .maxExtent = { 4096, 4096, 1 },
      .maxMipLevels = 1,
      .maxArrayLayers = 1,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = 1ULL << 30,
   };
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_CreateImage(VkDevice device, const VkImageCreateInfo *info,
                 const VkAllocationCallbacks *alloc, VkImage *image)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
      vk_find_struct_const(info->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
   if (mod_list && mod_list->drmFormatModifierCount > 0) {
      last_created_image_modifier = mod_list->pDrmFormatModifiers[0];
      for (uint32_t i = 0; i < mod_list->drmFormatModifierCount; i++) {
         if (mod_list->pDrmFormatModifiers[i] == TEST_COMPRESSED_MOD) {
            last_created_image_modifier = TEST_COMPRESSED_MOD;
            break;
         }
      }
   } else {
      last_created_image_modifier = DRM_FORMAT_MOD_LINEAR;
   }

   *image = (VkImage)(next_handle++);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyImage(VkDevice device, VkImage image,
                  const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_GetImageDrmFormatModifierPropertiesEXT(
   VkDevice device, VkImage image,
   VkImageDrmFormatModifierPropertiesEXT *pProperties)
{
   pProperties->drmFormatModifier = last_created_image_modifier;
   return VK_SUCCESS;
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
      .offset = 0,
      .size = 64 * 64 * 4,
      .rowPitch = 64 * 4,
   };
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info,
                    const VkAllocationCallbacks *alloc, VkDeviceMemory *memory)
{
   *memory = (VkDeviceMemory)(next_handle++);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_FreeMemory(VkDevice device, VkDeviceMemory memory,
                const VkAllocationCallbacks *alloc)
{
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
   *fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   require(*fd >= 0, "cannot open /dev/null");
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_CreateBuffer(VkDevice device, const VkBufferCreateInfo *info,
                  const VkAllocationCallbacks *alloc, VkBuffer *buffer)
{
   buffer_create_count++;
   *buffer = (VkBuffer)(next_handle++);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyBuffer(VkDevice device, VkBuffer buffer,
                   const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyQueryPool(VkDevice device, VkQueryPool pool,
                      const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroySemaphore(VkDevice device, VkSemaphore sem,
                      const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyFence(VkDevice device, VkFence fence,
                  const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
mock_DestroyCommandPool(VkDevice device, VkCommandPool pool,
                        const VkAllocationCallbacks *alloc)
{
}

static bool
mock_can_present_on_device_id(VkPhysicalDevice pdevice, uint64_t dev)
{
   return (dev_t)dev == PLATFORM_DISPLAY_DEV;
}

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

struct test_env {
   struct mock_server srv;
   struct mock_global_ctx gctx[4];
   struct wl_display *client_display;
   struct wl_registry *registry;
   struct wl_compositor *compositor;
   struct wl_surface *wl_surface;
   struct vk_instance instance;
   struct vk_physical_device pdevice;
   struct vk_device device;
   struct wsi_device wsi;
};

static void
test_env_init(struct test_env *env, const struct mock_server_config *cfg)
{
   memset(env, 0, sizeof(*env));
   env->srv.cfg = cfg;
   env->srv.display = wl_display_create();
   require(env->srv.display != NULL, "cannot create Wayland server");

   unsigned g = 0;
   env->gctx[g] = (struct mock_global_ctx){ &env->srv, &wl_compositor_interface };
   require(wl_global_create(env->srv.display, &wl_compositor_interface, 1,
                            &env->gctx[g], server_bind_ctx) != NULL,
           "cannot create wl_compositor global");
   g++;

   env->gctx[g] = (struct mock_global_ctx){ &env->srv, &zwp_linux_dmabuf_v1_interface };
   require(wl_global_create(env->srv.display, &zwp_linux_dmabuf_v1_interface,
                            cfg->dmabuf_version, &env->gctx[g],
                            server_bind_ctx) != NULL,
           "cannot create zwp_linux_dmabuf_v1 global");
   g++;

   if (cfg->advertise_fifo) {
      env->gctx[g] = (struct mock_global_ctx){ &env->srv, &wp_fifo_manager_v1_interface };
      require(wl_global_create(env->srv.display, &wp_fifo_manager_v1_interface,
                               1, &env->gctx[g], server_bind_ctx) != NULL,
              "cannot create wp_fifo_manager_v1 global");
      g++;
   }

   if (cfg->advertise_tearing) {
      env->gctx[g] = (struct mock_global_ctx){ &env->srv, &wp_tearing_control_manager_v1_interface };
      require(wl_global_create(env->srv.display,
                               &wp_tearing_control_manager_v1_interface,
                               1, &env->gctx[g], server_bind_ctx) != NULL,
              "cannot create wp_tearing_control_manager_v1 global");
      g++;
   }

   int sockets[2];
   require(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) &&
           wl_client_create(env->srv.display, sockets[0]) != NULL,
           "cannot create Wayland client socketpair");
   require(!pthread_create(&env->srv.thread, NULL, server_run, &env->srv),
           "cannot start Wayland server thread");

   env->client_display = wl_display_connect_to_fd(sockets[1]);
   require(env->client_display != NULL, "cannot connect to Wayland server");
   env->registry = wl_display_get_registry(env->client_display);
   wl_registry_add_listener(env->registry, &client_registry_listener,
                            &env->compositor);
   wl_display_roundtrip(env->client_display);
   require(env->compositor != NULL, "no wl_compositor");
   env->wl_surface = wl_compositor_create_surface(env->compositor);

   env->instance.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &env->instance.base, VK_OBJECT_TYPE_INSTANCE);

   vk_object_base_init(NULL, &env->pdevice.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   env->pdevice.instance = &env->instance;
   env->pdevice.wsi_device = &env->wsi;
   env->pdevice.properties.apiVersion = VK_MAKE_VERSION(1, 3, 0);

   env->device.alloc = *vk_default_allocator();
   env->device.physical = &env->pdevice;
   vk_object_base_init(&env->device, &env->device.base, VK_OBJECT_TYPE_DEVICE);

   env->wsi = (struct wsi_device) {
      .pdevice = vk_physical_device_to_handle(&env->pdevice),
      .memory_props = {
         .memoryTypeCount = 1,
         .memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      },
      .drm_info = {
         .hasRender = VK_TRUE,
         .renderMajor = major(GPU_RENDER_DEV),
         .renderMinor = minor(GPU_RENDER_DEV),
      },
      .maxImageDimension2D = 4096,
      .supports_scanout = false,
      .supports_modifiers = true,
      .override_present_mode = VK_PRESENT_MODE_MAX_ENUM_KHR,
      .can_present_on_device_id = mock_can_present_on_device_id,
      .GetPhysicalDeviceFormatProperties = mock_GetPhysicalDeviceFormatProperties,
      .GetPhysicalDeviceFormatProperties2 = mock_GetPhysicalDeviceFormatProperties2,
      .GetPhysicalDeviceImageFormatProperties2 = mock_GetPhysicalDeviceImageFormatProperties2,
      .GetImageDrmFormatModifierPropertiesEXT = mock_GetImageDrmFormatModifierPropertiesEXT,
      .CreateImage = mock_CreateImage,
      .DestroyImage = mock_DestroyImage,
      .GetImageMemoryRequirements = mock_GetImageMemoryRequirements,
      .GetImageSubresourceLayout = mock_GetImageSubresourceLayout,
      .AllocateMemory = mock_AllocateMemory,
      .FreeMemory = mock_FreeMemory,
      .BindImageMemory = mock_BindImageMemory,
      .GetMemoryFdKHR = mock_GetMemoryFdKHR,
      .CreateBuffer = mock_CreateBuffer,
      .DestroyBuffer = mock_DestroyBuffer,
      .DestroyQueryPool = mock_DestroyQueryPool,
      .DestroySemaphore = mock_DestroySemaphore,
      .DestroyFence = mock_DestroyFence,
      .DestroyCommandPool = mock_DestroyCommandPool,
   };
   require(wsi_wl_init_wsi(&env->wsi, vk_default_allocator(),
                           vk_physical_device_to_handle(&env->pdevice)) ==
              VK_SUCCESS,
           "cannot initialize Wayland WSI");
}

static void
test_env_fini(struct test_env *env)
{
   wsi_wl_finish_wsi(&env->wsi, vk_default_allocator());
   vk_object_base_finish(&env->device.base);
   vk_object_base_finish(&env->pdevice.base);
   vk_object_base_finish(&env->instance.base);
   wl_surface_destroy(env->wl_surface);
   wl_compositor_destroy(env->compositor);
   wl_registry_destroy(env->registry);
   wl_display_disconnect(env->client_display);
   wl_display_terminate(env->srv.display);
   pthread_join(env->srv.thread, NULL);
   wl_display_destroy_clients(env->srv.display);
   wl_display_destroy(env->srv.display);
}

static void
test_v4_kmsro_same_gpu_and_uncapped_group(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = 4,
      .main_device = PLATFORM_DISPLAY_DEV,
      .num_tranches = 1,
      .tranches = {
         { .target_device = PLATFORM_DISPLAY_DEV, .flags = 0 },
      },
      .advertise_fifo = true,
      .advertise_tearing = true,
   };
   struct test_env env;
   test_env_init(&env, &cfg);

   struct wsi_wayland *wsi_wl =
      (struct wsi_wayland *)env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   struct wsi_wl_display dpy;
   require(wsi_wl_display_init(wsi_wl, &dpy, env.client_display, true, false,
                               "test v4 kmsro") == VK_SUCCESS,
           "wsi_wl_display_init failed for v4 kmsro");
   require(dpy.same_gpu, "v4 kmsro platform main_device must set same_gpu=true");
   require(dpy.display_device_dev == PLATFORM_DISPLAY_DEV,
           "v4 kmsro must record platform main_device");
   wsi_wl_display_finish(&dpy);

   /* Create an IMMEDIATE swapchain with VK_KHR_swapchain_maintenance1 present-mode group
    * and verify both zero PRIME blit (compressed modifier preserved) and 5 uncapped images. */
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   const VkWaylandSurfaceCreateInfoKHR surf_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = env.client_display,
      .surface = env.wl_surface,
   };
   VkSurfaceKHR surface;
   require(wsi_CreateWaylandSurfaceKHR(vk_instance_to_handle(&env.instance),
                                       &surf_info, NULL, &surface) == VK_SUCCESS,
           "wsi_CreateWaylandSurfaceKHR failed");

   const VkPresentModeKHR group_modes[] = {
      VK_PRESENT_MODE_IMMEDIATE_KHR,
      VK_PRESENT_MODE_MAILBOX_KHR,
      VK_PRESENT_MODE_FIFO_KHR,
   };
   const VkSwapchainPresentModesCreateInfoKHR modes_info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR,
      .presentModeCount = ARRAY_SIZE(group_modes),
      .pPresentModes = group_modes,
   };
   const VkSwapchainCreateInfoKHR sc_info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .pNext = &modes_info,
      .surface = surface,
      .minImageCount = 4,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = { 64, 64 },
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR,
   };

   buffer_create_count = 0;
   last_created_image_modifier = DRM_FORMAT_MOD_INVALID;
   struct wsi_swapchain *chain = NULL;
   require(env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND]->create_swapchain(
              VkIcdSurfaceBase_from_handle(surface),
              vk_device_to_handle(&env.device), &env.wsi, &sc_info, alloc,
              &chain) == VK_SUCCESS,
           "IMMEDIATE swapchain creation failed");
   require(chain->blit.type == WSI_SWAPCHAIN_NO_BLIT,
           "kmsro v4 swapchain must not fall back to PRIME buffer blit");
   require(buffer_create_count == 0,
           "kmsro v4 swapchain must not allocate PRIME staging buffers");
   require(last_created_image_modifier == TEST_COMPRESSED_MOD,
           "kmsro v4 swapchain must preserve compressed scanout modifier");
   require(WSI_WL_UNCAPPED_NUM_IMAGES == 5,
           "uncapped Wayland swapchain floor must stay at 5 images");
   require(chain->image_count == 5,
           "IMMEDIATE swapchain with present-mode group must get 5 uncapped images");
   chain->destroy(chain, alloc);

   /* MAILBOX swapchain also gets 5 uncapped images, staying within 5-frame
    * app reservations such as Blender's GHOST_ContextVK. */
   VkSwapchainCreateInfoKHR mailbox_info = sc_info;
   mailbox_info.minImageCount = 4;
   mailbox_info.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
   chain = NULL;
   require(env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND]->create_swapchain(
              VkIcdSurfaceBase_from_handle(surface),
              vk_device_to_handle(&env.device), &env.wsi, &mailbox_info, alloc,
              &chain) == VK_SUCCESS,
           "MAILBOX swapchain creation failed");
   require(chain->image_count == 5,
           "MAILBOX swapchain with present-mode group must get 5 uncapped images");
   chain->destroy(chain, alloc);

   /* Explicit minImageCount above WSI_WL_UNCAPPED_NUM_IMAGES is preserved. */
   VkSwapchainCreateInfoKHR explicit6_info = sc_info;
   explicit6_info.minImageCount = 6;
   explicit6_info.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
   chain = NULL;
   require(env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND]->create_swapchain(
              VkIcdSurfaceBase_from_handle(surface),
              vk_device_to_handle(&env.device), &env.wsi, &explicit6_info, alloc,
              &chain) == VK_SUCCESS,
           "IMMEDIATE 6-image swapchain creation failed");
   require(chain->image_count == 6,
           "explicit minImageCount > 5 must be preserved");
   chain->destroy(chain, alloc);

   /* FIFO swapchain with present-mode group must NOT inflate image count. */
   VkSwapchainCreateInfoKHR fifo_info = sc_info;
   fifo_info.minImageCount = 3;
   fifo_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
   chain = NULL;
   require(env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND]->create_swapchain(
              VkIcdSurfaceBase_from_handle(surface),
              vk_device_to_handle(&env.device), &env.wsi, &fifo_info, alloc,
              &chain) == VK_SUCCESS,
           "FIFO swapchain creation failed");
   require(chain->image_count == 3,
           "FIFO swapchain with present-mode group must keep requested image count");
   chain->destroy(chain, alloc);

   wsi_DestroySurfaceKHR(vk_instance_to_handle(&env.instance), surface, NULL);
   test_env_fini(&env);
}

static void
test_v4_foreign_pci_uses_prime(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = 4,
      .main_device = FOREIGN_PCI_DEV,
      .num_tranches = 1,
      .tranches = {
         { .target_device = FOREIGN_PCI_DEV, .flags = 0 },
      },
   };
   struct test_env env;
   test_env_init(&env, &cfg);

   struct wsi_wayland *wsi_wl =
      (struct wsi_wayland *)env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   struct wsi_wl_display dpy;
   require(wsi_wl_display_init(wsi_wl, &dpy, env.client_display, true, false,
                               "test v4 foreign") == VK_SUCCESS,
           "wsi_wl_display_init failed for v4 foreign");
   require(!dpy.same_gpu, "foreign PCI main_device must keep same_gpu=false");
   wsi_wl_display_finish(&dpy);

   test_env_fini(&env);
}

#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
static void
test_v6_exact_match_preferred_over_fallback(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION,
      .num_tranches = 2,
      .tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
         },
         {
            .target_device = GPU_RENDER_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
         },
      },
   };
   struct test_env env;
   test_env_init(&env, &cfg);

   struct wsi_wayland *wsi_wl =
      (struct wsi_wayland *)env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   struct wsi_wl_display dpy;
   require(wsi_wl_display_init(wsi_wl, &dpy, env.client_display, true, false,
                               "test v6 exact") == VK_SUCCESS,
           "wsi_wl_display_init failed for v6 exact");
   require(dpy.same_gpu, "v6 exact match must set same_gpu=true");
   require(dpy.display_device_dev == GPU_RENDER_DEV,
           "v6 must prefer exact drm_info match over platform fallback");
   wsi_wl_display_finish(&dpy);

   test_env_fini(&env);
}

static void
test_v6_platform_fallback_when_no_exact_match(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION,
      .num_tranches = 2,
      .tranches = {
         {
            .target_device = FOREIGN_PCI_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
         },
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
         },
      },
   };
   struct test_env env;
   test_env_init(&env, &cfg);

   struct wsi_wayland *wsi_wl =
      (struct wsi_wayland *)env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   struct wsi_wl_display dpy;
   require(wsi_wl_display_init(wsi_wl, &dpy, env.client_display, true, false,
                               "test v6 fallback") == VK_SUCCESS,
           "wsi_wl_display_init failed for v6 fallback");
   require(dpy.same_gpu, "v6 compatible platform sampling tranche must set same_gpu=true");
   require(dpy.display_device_dev == PLATFORM_DISPLAY_DEV,
           "v6 must pick compatible platform tranche over foreign device");
   wsi_wl_display_finish(&dpy);

   test_env_fini(&env);
}
#endif

int
main(void)
{
   test_v4_kmsro_same_gpu_and_uncapped_group();
   test_v4_foreign_pci_uses_prime();
#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
   test_v6_exact_match_preferred_over_fallback();
   test_v6_platform_fallback_when_no_exact_match();
#endif
   return 0;
}
