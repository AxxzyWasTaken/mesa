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
#define TEST_SAMPLING_MOD   0x0c00000000000002ULL

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      abort();
   }
}

struct mock_format_table_entry {
   uint32_t format;
   uint32_t pad;
   uint64_t modifier;
};

struct mock_tranche {
   dev_t target_device;
   uint32_t flags;
   unsigned num_indices;
   const uint16_t *indices;
};

struct mock_server_config {
   int dmabuf_version;
   dev_t main_device;
   unsigned num_format_entries;
   const struct mock_format_table_entry *format_entries;
   unsigned num_tranches;
   struct mock_tranche tranches[4];
   unsigned num_surface_tranches;
   struct mock_tranche surface_tranches[4];
   bool advertise_fifo;
   bool advertise_tearing;
};

struct mock_server {
   struct wl_display *display;
   pthread_t thread;
   pthread_mutex_t lock;
   struct mock_server_config cfg;
   struct wl_resource *surface_feedback_res;
   int wakeup_pipe[2];
   struct wl_event_source *wakeup_source;
   int num_resources;
};

static int
server_dispatch(const void *implementation, void *target, uint32_t opcode,
                const struct wl_message *message, union wl_argument *args);

static void
server_resource_destroyed(struct wl_resource *resource)
{
   struct mock_server *srv = wl_resource_get_user_data(resource);
   pthread_mutex_lock(&srv->lock);
   if (srv->surface_feedback_res == resource)
      srv->surface_feedback_res = NULL;
   pthread_mutex_unlock(&srv->lock);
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
server_send_dmabuf_feedback(struct mock_server *srv, struct wl_resource *fb_res,
                            bool is_surface)
{
   pthread_mutex_lock(&srv->lock);
   struct mock_server_config cfg = srv->cfg;
   pthread_mutex_unlock(&srv->lock);

   static const struct mock_format_table_entry default_entries[] = {
      { DRM_FORMAT_XRGB8888, 0, TEST_COMPRESSED_MOD },
      { DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR },
   };
   const struct mock_format_table_entry *entries =
      cfg.num_format_entries ? cfg.format_entries : default_entries;
   const size_t entries_size =
      (cfg.num_format_entries ? cfg.num_format_entries : ARRAY_SIZE(default_entries)) *
      sizeof(*entries);

   int fd = os_create_anonymous_file(entries_size, "wsi-wl-feedback-test");
   require(fd >= 0, "cannot create anonymous format table file");
   require(write(fd, entries, entries_size) == (ssize_t)entries_size,
           "cannot write format table");

   /* zwp_linux_dmabuf_feedback_v1 event 1: format_table(fd, size) */
   wl_resource_post_event(fb_res, 1, fd, (uint32_t)entries_size);
   close(fd);

   if (cfg.dmabuf_version < 6) {
      struct wl_array dev_arr;
      wl_array_init(&dev_arr);
      void *dst = wl_array_add(&dev_arr, sizeof(dev_t));
      require(dst != NULL, "wl_array_add main_device failed");
      memcpy(dst, &cfg.main_device, sizeof(dev_t));
      /* event 2: main_device(array) */
      wl_resource_post_event(fb_res, 2, &dev_arr);
      wl_array_release(&dev_arr);
   }

   const struct mock_tranche *tranches =
      (is_surface && cfg.num_surface_tranches > 0) ? cfg.surface_tranches : cfg.tranches;
   const unsigned num_tranches =
      (is_surface && cfg.num_surface_tranches > 0) ? cfg.num_surface_tranches : cfg.num_tranches;

   for (unsigned i = 0; i < num_tranches; i++) {
      struct wl_array tdev_arr;
      wl_array_init(&tdev_arr);
      void *dst = wl_array_add(&tdev_arr, sizeof(dev_t));
      require(dst != NULL, "wl_array_add target_device failed");
      memcpy(dst, &tranches[i].target_device, sizeof(dev_t));
      /* event 4: tranche_target_device(array) */
      wl_resource_post_event(fb_res, 4, &tdev_arr);
      wl_array_release(&tdev_arr);

      /* event 6: tranche_flags(uint) */
      wl_resource_post_event(fb_res, 6, tranches[i].flags);

      static const uint16_t default_indices[] = { 0, 1 };
      const uint16_t *indices =
         tranches[i].num_indices ? tranches[i].indices : default_indices;
      const size_t indices_size =
         (tranches[i].num_indices ? tranches[i].num_indices : ARRAY_SIZE(default_indices)) *
         sizeof(uint16_t);
      struct wl_array idx_arr;
      wl_array_init(&idx_arr);
      dst = wl_array_add(&idx_arr, indices_size);
      require(dst != NULL, "wl_array_add tranche_formats failed");
      memcpy(dst, indices, indices_size);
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
server_wakeup_cb(int fd, uint32_t mask, void *data)
{
   struct mock_server *srv = data;
   char byte;
   while (read(fd, &byte, 1) == 1) {
      pthread_mutex_lock(&srv->lock);
      struct wl_resource *fb_res = srv->surface_feedback_res;
      pthread_mutex_unlock(&srv->lock);
      if (fb_res) {
         server_send_dmabuf_feedback(srv, fb_res, true);
         wl_display_flush_clients(srv->display);
      }
   }
   return 0;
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

   if (created && !strcmp(message->name, "get_default_feedback")) {
      server_send_dmabuf_feedback(srv, created, false);
   } else if (created && !strcmp(message->name, "get_surface_feedback")) {
      pthread_mutex_lock(&srv->lock);
      srv->surface_feedback_res = created;
      pthread_mutex_unlock(&srv->lock);
      server_send_dmabuf_feedback(srv, created, true);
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
            .drmFormatModifier = TEST_SAMPLING_MOD,
            .drmFormatModifierPlaneCount = 1,
            .drmFormatModifierTilingFeatures =
               VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
         },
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
   pthread_mutex_init(&env->srv.lock, NULL);
   env->srv.cfg = *cfg;
   env->srv.display = wl_display_create();
   require(env->srv.display != NULL, "cannot create Wayland server");

   require(!pipe2(env->srv.wakeup_pipe, O_CLOEXEC | O_NONBLOCK),
           "cannot create server wakeup pipe");
   env->srv.wakeup_source =
      wl_event_loop_add_fd(wl_display_get_event_loop(env->srv.display),
                           env->srv.wakeup_pipe[0], WL_EVENT_READABLE,
                           server_wakeup_cb, &env->srv);
   require(env->srv.wakeup_source != NULL, "cannot add wakeup source");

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
   wl_event_source_remove(env->srv.wakeup_source);
   close(env->srv.wakeup_pipe[0]);
   close(env->srv.wakeup_pipe[1]);
   pthread_mutex_destroy(&env->srv.lock);
   wl_display_destroy_clients(env->srv.display);
   wl_display_destroy(env->srv.display);
}

static void
server_push_surface_feedback(struct test_env *env,
                             const struct mock_tranche *tranches,
                             unsigned num_tranches)
{
   pthread_mutex_lock(&env->srv.lock);
   env->srv.cfg.num_surface_tranches = num_tranches;
   if (num_tranches > 0)
      memcpy(env->srv.cfg.surface_tranches, tranches,
             num_tranches * sizeof(*tranches));
   pthread_mutex_unlock(&env->srv.lock);

   char byte = 1;
   require(write(env->srv.wakeup_pipe[1], &byte, 1) == 1,
           "failed to signal mock server wakeup");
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

static int
find_vk_format_index(const VkSurfaceFormatKHR *fmts, uint32_t count,
                     VkFormat format)
{
   for (uint32_t i = 0; i < count; i++) {
      if (fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
          fmts[i].format == format)
         return (int)i;
   }
   return -1;
}

static int
find_vk_format2_index(const VkSurfaceFormat2KHR *fmts, uint32_t count,
                      VkFormat format)
{
   for (uint32_t i = 0; i < count; i++) {
      if (fmts[i].surfaceFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
          fmts[i].surfaceFormat.format == format)
         return (int)i;
   }
   return -1;
}

static const struct mock_format_table_entry scanout_test_table[] = {
   /* Intentionally advertise XBGR2101010/ABGR2101010 (XB30/AB30) before
    * XRGB2101010/ARGB2101010 (XR30/AR30) in default sampling order. */
   [0]  = { DRM_FORMAT_XBGR2101010, 0, TEST_SAMPLING_MOD },
   [1]  = { DRM_FORMAT_ABGR2101010, 0, TEST_SAMPLING_MOD },
   [2]  = { DRM_FORMAT_XRGB2101010, 0, TEST_SAMPLING_MOD },
   [3]  = { DRM_FORMAT_ARGB2101010, 0, TEST_SAMPLING_MOD },
   [4]  = { DRM_FORMAT_XBGR8888,    0, TEST_SAMPLING_MOD },
   [5]  = { DRM_FORMAT_ABGR8888,    0, TEST_SAMPLING_MOD },
   [6]  = { DRM_FORMAT_XRGB8888,    0, TEST_SAMPLING_MOD },
   [7]  = { DRM_FORMAT_ARGB8888,    0, TEST_SAMPLING_MOD },
   /* Scanout-capable Interchange entries (DCP primary: XR24, XB24, XR30, AR30; NO XB30) */
   [8]  = { DRM_FORMAT_XRGB2101010, 0, TEST_COMPRESSED_MOD },
   [9]  = { DRM_FORMAT_ARGB2101010, 0, TEST_COMPRESSED_MOD },
   [10] = { DRM_FORMAT_XBGR8888,    0, TEST_COMPRESSED_MOD },
   [11] = { DRM_FORMAT_XRGB8888,    0, TEST_COMPRESSED_MOD },
   /* Also allow GPU sampling of Interchange modifiers for v6 cross-device filtering */
   [12] = { DRM_FORMAT_XBGR2101010, 0, DRM_FORMAT_MOD_LINEAR },
   [13] = { DRM_FORMAT_XRGB2101010, 0, DRM_FORMAT_MOD_LINEAR },
};

static const uint16_t all_sampling_indices[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
static const uint16_t dcp_primary_scanout_indices[] = { 8, 9, 10, 11, 13 };
static const uint16_t dcp_opaque_x_scanout_indices[] = { 9, 10, 11 };

static void
test_scanout_tranche_prioritizes_surface_formats_before_swapchain(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = 4,
      .main_device = PLATFORM_DISPLAY_DEV,
      .num_format_entries = ARRAY_SIZE(scanout_test_table),
      .format_entries = scanout_test_table,
      .num_tranches = 1,
      .tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = 0,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
      .num_surface_tranches = 2,
      .surface_tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT,
            .num_indices = ARRAY_SIZE(dcp_primary_scanout_indices),
            .indices = dcp_primary_scanout_indices,
         },
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = 0,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
   };
   struct test_env env;
   test_env_init(&env, &cfg);
   env.wsi.force_bgra8_unorm_first = true;

   const VkWaylandSurfaceCreateInfoKHR surf_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = env.client_display,
      .surface = env.wl_surface,
   };
   VkSurfaceKHR surface;
   require(wsi_CreateWaylandSurfaceKHR(vk_instance_to_handle(&env.instance),
                                       &surf_info, NULL, &surface) == VK_SUCCESS,
           "wsi_CreateWaylandSurfaceKHR failed");

   struct wsi_interface *iface = env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   VkSurfaceFormatKHR fmts[32];
   uint32_t count = ARRAY_SIZE(fmts);
   require(iface->get_formats(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                              &count, fmts) == VK_SUCCESS,
           "get_formats failed");

   int idx_bgra = find_vk_format_index(fmts, count, VK_FORMAT_B8G8R8A8_UNORM);
   int idx_rgba = find_vk_format_index(fmts, count, VK_FORMAT_R8G8B8A8_UNORM);
   int idx_xr30 = find_vk_format_index(fmts, count, VK_FORMAT_A2R10G10B10_UNORM_PACK32);
   int idx_xb30 = find_vk_format_index(fmts, count, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
   require(idx_bgra == 0, "force_bgra8_unorm_first must stay at index 0 when scanout-capable");
   require(idx_rgba >= 0 && idx_xr30 >= 0 && idx_xb30 >= 0,
           "all surface formats must remain advertised");
   require(idx_xr30 < idx_xb30,
           "SCANOUT-tranche A2R10G10B10 must precede sampling-only A2B10G10R10 in get_formats");

   VkSurfaceFormat2KHR fmts2[32];
   uint32_t count2 = ARRAY_SIZE(fmts2);
   for (uint32_t i = 0; i < count2; i++)
      fmts2[i] = (VkSurfaceFormat2KHR){ .sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR };
   require(iface->get_formats2(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                               NULL, &count2, fmts2) == VK_SUCCESS,
           "get_formats2 failed");
   require(find_vk_format2_index(fmts2, count2, VK_FORMAT_B8G8R8A8_UNORM) == 0,
           "get_formats2 must preserve BGRA8 first");
   require(find_vk_format2_index(fmts2, count2, VK_FORMAT_A2R10G10B10_UNORM_PACK32) <
           find_vk_format2_index(fmts2, count2, VK_FORMAT_A2B10G10R10_UNORM_PACK32),
           "SCANOUT-tranche A2R10G10B10 must precede A2B10G10R10 in get_formats2");

   wsi_DestroySurfaceKHR(vk_instance_to_handle(&env.instance), surface, NULL);
   test_env_fini(&env);
}

static void
test_scanout_tranche_sibling_marks_suboptimal_once_and_recovers(void)
{
   /* Start windowed (no SCANOUT tranche). */
   const struct mock_server_config cfg = {
      .dmabuf_version = 4,
      .main_device = PLATFORM_DISPLAY_DEV,
      .num_format_entries = ARRAY_SIZE(scanout_test_table),
      .format_entries = scanout_test_table,
      .num_tranches = 1,
      .tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = 0,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
      .advertise_fifo = true,
   };
   struct test_env env;
   test_env_init(&env, &cfg);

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

   struct wsi_interface *iface = env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   VkSurfaceFormatKHR fmts[32];
   uint32_t count = ARRAY_SIZE(fmts);
   require(iface->get_formats(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                              &count, fmts) == VK_SUCCESS,
           "initial get_formats failed");
   require(find_vk_format_index(fmts, count, VK_FORMAT_A2B10G10R10_UNORM_PACK32) <
           find_vk_format_index(fmts, count, VK_FORMAT_A2R10G10B10_UNORM_PACK32),
           "without SCANOUT tranche default format order must be preserved");

   VkSwapchainCreateInfoKHR sc_info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = 3,
      .imageFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = { 64, 64 },
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
   };

   struct wsi_swapchain *chain = NULL;
   require(iface->create_swapchain(VkIcdSurfaceBase_from_handle(surface),
                                   vk_device_to_handle(&env.device), &env.wsi,
                                   &sc_info, alloc, &chain) == VK_SUCCESS,
           "initial XB30 swapchain creation failed");
   struct wsi_wl_swapchain *wl_chain = (struct wsi_wl_swapchain *)chain;
   struct wsi_wl_surface *wl_surf = wl_chain->wsi_wl_surface;
   require(!wl_chain->suboptimal, "new XB30 swapchain must not start suboptimal");

   /* Surface enters fullscreen: compositor sends SCANOUT tranche with XR30 (no XB30). */
   const struct mock_tranche fullscreen_tranches[2] = {
      {
         .target_device = PLATFORM_DISPLAY_DEV,
         .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT,
         .num_indices = ARRAY_SIZE(dcp_primary_scanout_indices),
         .indices = dcp_primary_scanout_indices,
      },
      {
         .target_device = PLATFORM_DISPLAY_DEV,
         .flags = 0,
         .num_indices = ARRAY_SIZE(all_sampling_indices),
         .indices = all_sampling_indices,
      },
   };
   server_push_surface_feedback(&env, fullscreen_tranches, 2);
   wl_display_roundtrip_queue(wl_surf->display->wl_display,
                              wl_surf->display->queue);
   require(wl_chain->suboptimal,
           "SCANOUT tranche with XR30 sibling must mark XB30 swapchain suboptimal");

   /* Re-querying surface formats must now put XR30 ahead of XB30 via cached surface feedback. */
   count = ARRAY_SIZE(fmts);
   require(iface->get_formats(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                              &count, fmts) == VK_SUCCESS,
           "post-scanout get_formats failed");
   require(find_vk_format_index(fmts, count, VK_FORMAT_A2R10G10B10_UNORM_PACK32) <
           find_vk_format_index(fmts, count, VK_FORMAT_A2B10G10R10_UNORM_PACK32),
           "cached surface SCANOUT tranche must prioritize A2R10G10B10 over A2B10G10R10");

   /* Stubborn client recreates with XB30 again: repeated identical SCANOUT feedback
    * must NOT trigger a second SUBOPTIMAL recreation loop. */
   chain->destroy(chain, alloc);
   chain = NULL;
   require(iface->create_swapchain(VkIcdSurfaceBase_from_handle(surface),
                                   vk_device_to_handle(&env.device), &env.wsi,
                                   &sc_info, alloc, &chain) == VK_SUCCESS,
           "recreated XB30 swapchain failed");
   wl_chain = (struct wsi_wl_swapchain *)chain;
   server_push_surface_feedback(&env, fullscreen_tranches, 2);
   wl_display_roundtrip_queue(wl_surf->display->wl_display,
                              wl_surf->display->queue);
   require(!wl_chain->suboptimal,
           "stubborn client recreating with XB30 must not loop on SUBOPTIMAL");

   /* Well-behaved client switches to XR30: must allocate with Interchange modifier
    * from SCANOUT tranche and stay optimal. */
   chain->destroy(chain, alloc);
   chain = NULL;
   sc_info.imageFormat = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
   last_created_image_modifier = DRM_FORMAT_MOD_INVALID;
   require(iface->create_swapchain(VkIcdSurfaceBase_from_handle(surface),
                                   vk_device_to_handle(&env.device), &env.wsi,
                                   &sc_info, alloc, &chain) == VK_SUCCESS,
           "XR30 swapchain creation failed");
   wl_chain = (struct wsi_wl_swapchain *)chain;
   require(last_created_image_modifier == TEST_COMPRESSED_MOD,
           "XR30 swapchain must pick Interchange modifier from SCANOUT tranche");
   server_push_surface_feedback(&env, fullscreen_tranches, 2);
   wl_display_roundtrip_queue(wl_surf->display->wl_display,
                              wl_surf->display->queue);
   require(!wl_chain->suboptimal,
           "XR30 swapchain matching SCANOUT tranche must remain optimal");

   chain->destroy(chain, alloc);
   wsi_DestroySurfaceKHR(vk_instance_to_handle(&env.instance), surface, NULL);
   test_env_fini(&env);
}

static void
test_scanout_tranche_alpha_only_does_not_trigger_opaque_suboptimal(void)
{
   /* Models DCP opaque_x primary planes where AR30 (alpha) is offered without XR30 (opaque). */
   const struct mock_server_config cfg = {
      .dmabuf_version = 4,
      .main_device = PLATFORM_DISPLAY_DEV,
      .num_format_entries = ARRAY_SIZE(scanout_test_table),
      .format_entries = scanout_test_table,
      .num_tranches = 1,
      .tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = 0,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
      .advertise_fifo = true,
   };
   struct test_env env;
   test_env_init(&env, &cfg);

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

   struct wsi_interface *iface = env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   const VkSwapchainCreateInfoKHR sc_info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = 3,
      .imageFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = { 64, 64 },
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
   };

   struct wsi_swapchain *chain = NULL;
   require(iface->create_swapchain(VkIcdSurfaceBase_from_handle(surface),
                                   vk_device_to_handle(&env.device), &env.wsi,
                                   &sc_info, alloc, &chain) == VK_SUCCESS,
           "XB30 swapchain creation failed");
   struct wsi_wl_swapchain *wl_chain = (struct wsi_wl_swapchain *)chain;
   struct wsi_wl_surface *wl_surf = wl_chain->wsi_wl_surface;

   const struct mock_tranche alpha_only_tranches[2] = {
      {
         .target_device = PLATFORM_DISPLAY_DEV,
         .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT,
         .num_indices = ARRAY_SIZE(dcp_opaque_x_scanout_indices),
         .indices = dcp_opaque_x_scanout_indices,
      },
      {
         .target_device = PLATFORM_DISPLAY_DEV,
         .flags = 0,
         .num_indices = ARRAY_SIZE(all_sampling_indices),
         .indices = all_sampling_indices,
      },
   };
   server_push_surface_feedback(&env, alpha_only_tranches, 2);
   wl_display_roundtrip_queue(wl_surf->display->wl_display,
                              wl_surf->display->queue);
   require(!wl_chain->suboptimal,
           "alpha-only AR30 in SCANOUT tranche must not flag opaque XB30 swapchain suboptimal");

   /* Tier 0 (opaque XR24/XB24) < Tier 1 (alpha-only AR30) < Tier 2 (sampling-only XB30). */
   VkSurfaceFormatKHR fmts[32];
   uint32_t count = ARRAY_SIZE(fmts);
   require(iface->get_formats(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                              &count, fmts) == VK_SUCCESS,
           "get_formats failed");
   int idx_xr24 = find_vk_format_index(fmts, count, VK_FORMAT_B8G8R8A8_UNORM);
   int idx_ar30 = find_vk_format_index(fmts, count, VK_FORMAT_A2R10G10B10_UNORM_PACK32);
   int idx_xb30 = find_vk_format_index(fmts, count, VK_FORMAT_A2B10G10R10_UNORM_PACK32);
   require(idx_xr24 >= 0 && idx_ar30 >= 0 && idx_xb30 >= 0,
           "all formats must remain listed");
   require(idx_xr24 < idx_ar30 && idx_ar30 < idx_xb30,
           "tier order must be opaque-scanout < alpha-scanout < sampling-only");

   chain->destroy(chain, alloc);
   wsi_DestroySurfaceKHR(vk_instance_to_handle(&env.instance), surface, NULL);
   test_env_fini(&env);
}

#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
static void
test_v6_cross_device_scanout_tranche_prioritizes_formats(void)
{
   const struct mock_server_config cfg = {
      .dmabuf_version = ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION,
      .num_format_entries = ARRAY_SIZE(scanout_test_table),
      .format_entries = scanout_test_table,
      .num_tranches = 1,
      .tranches = {
         {
            .target_device = GPU_RENDER_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
      .num_surface_tranches = 2,
      .surface_tranches = {
         {
            .target_device = PLATFORM_DISPLAY_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT,
            .num_indices = ARRAY_SIZE(dcp_primary_scanout_indices),
            .indices = dcp_primary_scanout_indices,
         },
         {
            .target_device = GPU_RENDER_DEV,
            .flags = ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
            .num_indices = ARRAY_SIZE(all_sampling_indices),
            .indices = all_sampling_indices,
         },
      },
   };
   struct test_env env;
   test_env_init(&env, &cfg);

   const VkWaylandSurfaceCreateInfoKHR surf_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = env.client_display,
      .surface = env.wl_surface,
   };
   VkSurfaceKHR surface;
   require(wsi_CreateWaylandSurfaceKHR(vk_instance_to_handle(&env.instance),
                                       &surf_info, NULL, &surface) == VK_SUCCESS,
           "wsi_CreateWaylandSurfaceKHR failed");

   struct wsi_interface *iface = env.wsi.wsi[VK_ICD_WSI_PLATFORM_WAYLAND];
   VkSurfaceFormatKHR fmts[32];
   uint32_t count = ARRAY_SIZE(fmts);
   require(iface->get_formats(VkIcdSurfaceBase_from_handle(surface), &env.wsi,
                              &count, fmts) == VK_SUCCESS,
           "v6 get_formats failed");
   require(find_vk_format_index(fmts, count, VK_FORMAT_A2R10G10B10_UNORM_PACK32) <
           find_vk_format_index(fmts, count, VK_FORMAT_A2B10G10R10_UNORM_PACK32),
           "v6 split-device SCANOUT tranche must prioritize A2R10G10B10 over A2B10G10R10");

   wsi_DestroySurfaceKHR(vk_instance_to_handle(&env.instance), surface, NULL);
   test_env_fini(&env);
}
#endif

int
main(void)
{
   test_v4_kmsro_same_gpu_and_uncapped_group();
   test_v4_foreign_pci_uses_prime();
   test_scanout_tranche_prioritizes_surface_formats_before_swapchain();
   test_scanout_tranche_sibling_marks_suboptimal_once_and_recovers();
   test_scanout_tranche_alpha_only_does_not_trigger_opaque_suboptimal();
#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
   test_v6_exact_match_preferred_over_fallback();
   test_v6_platform_fallback_when_no_exact_match();
   test_v6_cross_device_scanout_tranche_prioritizes_formats();
#endif
   return 0;
}
