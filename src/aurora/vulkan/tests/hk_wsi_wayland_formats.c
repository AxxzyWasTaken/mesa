/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Wayland presentation support against compositors that offer no format the
 * device can present.
 *
 * A hardware Vulkan device presents to Wayland through zwp_linux_dmabuf_v1
 * only. KWin compositing in software, after its EGL setup failed, still has
 * a linux-dmabuf global, but none of its formats left anything for
 * vkGetPhysicalDeviceSurfaceFormatsKHR() to list. The WSI kept reporting
 * the surface as supported and returned zero formats. vkcube trusts the
 * spec's promise of at least one format, so it created its swapchain with
 * the garbage past the end of the empty list. The driver refused views of
 * images in that format, and vkcube crashed in vkCmdBeginRenderPass on the
 * null attachment.
 *
 * The test serves Wayland from a thread of its own, over a socket pair, in
 * four setups: no linux-dmabuf global, a format table with no format the WSI
 * maps to a Vulkan format, XRGB8888 alone (opaque, with no alpha variant to
 * pair with), and ARGB8888 + XRGB8888. The feedback's main device is not the
 * GPU, as with KWin's software compositing. In every setup the surface must
 * be supported exactly when vkGetPhysicalDeviceSurfaceFormatsKHR() lists a
 * format, and vkGetPhysicalDeviceWaylandPresentationSupportKHR() must agree.
 * Only the last setup is supported, and it lists B8G8R8A8_UNORM.
 *
 * Usage: hk-wsi-wayland-formats   Exit status 0 = pass.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>

#include <wayland-client.h>
#include <wayland-server.h>

#define VK_USE_PLATFORM_WAYLAND_KHR
#include <vulkan/vulkan.h>

#include "drm-uapi/drm_fourcc.h"
/* The stable and unstable linux-dmabuf XML define the same zwp_linux_dmabuf_v1
 * interfaces; only the generated header's name follows the XML file. */
#if __has_include("linux-dmabuf-v1-server-protocol.h")
#include "linux-dmabuf-v1-server-protocol.h"
#else
#include "linux-dmabuf-unstable-v1-server-protocol.h"
#endif

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

struct format_entry {
   uint32_t format;
   uint32_t padding;
   uint64_t modifier;
};

struct setup {
   const char *name;
   bool dmabuf;
   const struct format_entry *formats;
   unsigned num_formats;
   bool expect_supported;
};

struct server {
   const struct setup *setup;
   struct wl_display *display;
   pthread_t thread;
};

/* ------------------------------------------------------------------------ */
/* Server                                                                   */
/* ------------------------------------------------------------------------ */

/* wl_surface, wl_region and zwp_linux_buffer_params_v1 are created but never
 * used: destroy them on request 0 (destroy for all three), ignore the rest.
 */
static int
destroy_only_dispatcher(const void *data, void *target, uint32_t opcode,
                        const struct wl_message *msg, union wl_argument *args)
{
   if (opcode == 0)
      wl_resource_destroy(target);
   return 0;
}

static void
create_destroy_only(struct wl_client *client, const struct wl_interface *iface,
                    uint32_t version, uint32_t id)
{
   struct wl_resource *res = wl_resource_create(client, iface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_dispatcher(res, destroy_only_dispatcher, NULL, NULL, NULL);
}

static void
compositor_create_surface(struct wl_client *client, struct wl_resource *res,
                          uint32_t id)
{
   create_destroy_only(client, &wl_surface_interface,
                       wl_resource_get_version(res), id);
}

static void
compositor_create_region(struct wl_client *client, struct wl_resource *res,
                         uint32_t id)
{
   create_destroy_only(client, &wl_region_interface, 1, id);
}

static const struct wl_compositor_interface compositor_impl = {
   .create_surface = compositor_create_surface,
   .create_region = compositor_create_region,
};

static void
bind_compositor(struct wl_client *client, void *data, uint32_t version,
                uint32_t id)
{
   struct wl_resource *res =
      wl_resource_create(client, &wl_compositor_interface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(res, &compositor_impl, data, NULL);
}

static void
resource_destroy(struct wl_client *client, struct wl_resource *res)
{
   wl_resource_destroy(res);
}

static const struct zwp_linux_dmabuf_feedback_v1_interface feedback_impl = {
   .destroy = resource_destroy,
};

static void
send_device(struct wl_resource *fb, bool tranche, dev_t dev)
{
   struct wl_array array;
   wl_array_init(&array);
   dev_t *d = wl_array_add(&array, sizeof(*d));
   if (d) {
      *d = dev;
      if (tranche)
         zwp_linux_dmabuf_feedback_v1_send_tranche_target_device(fb, &array);
      else
         zwp_linux_dmabuf_feedback_v1_send_main_device(fb, &array);
   }
   wl_array_release(&array);
}

/* One tranche with every entry of the setup's format table. The device is
 * not a GPU (10:257, a misc device), as in the KWin software-compositing
 * feedback that tripped this.
 */
static void
send_feedback(struct server *s, struct wl_client *client, uint32_t version,
              uint32_t id)
{
   const struct setup *setup = s->setup;
   struct wl_resource *fb = wl_resource_create(
      client, &zwp_linux_dmabuf_feedback_v1_interface, version, id);
   if (!fb) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(fb, &feedback_impl, s, NULL);

   size_t size = setup->num_formats * sizeof(struct format_entry);
   int fd = memfd_create("hk-wsi-wayland-format-table", MFD_CLOEXEC);
   if (fd < 0 || write(fd, setup->formats, size) != (ssize_t)size) {
      perror("format table");
      exit(2);
   }
   zwp_linux_dmabuf_feedback_v1_send_format_table(fb, fd, size);
   close(fd);

   const dev_t dev = makedev(10, 257);
   send_device(fb, false, dev);
   send_device(fb, true, dev);

   struct wl_array indices;
   wl_array_init(&indices);
   for (unsigned i = 0; i < setup->num_formats; i++) {
      uint16_t *index = wl_array_add(&indices, sizeof(*index));
      if (index)
         *index = i;
   }
   zwp_linux_dmabuf_feedback_v1_send_tranche_formats(fb, &indices);
   wl_array_release(&indices);

   zwp_linux_dmabuf_feedback_v1_send_tranche_flags(fb, 0);
   zwp_linux_dmabuf_feedback_v1_send_tranche_done(fb);
   zwp_linux_dmabuf_feedback_v1_send_done(fb);
}

static void
dmabuf_create_params(struct wl_client *client, struct wl_resource *res,
                     uint32_t id)
{
   create_destroy_only(client, &zwp_linux_buffer_params_v1_interface,
                       wl_resource_get_version(res), id);
}

static void
dmabuf_get_default_feedback(struct wl_client *client, struct wl_resource *res,
                            uint32_t id)
{
   send_feedback(wl_resource_get_user_data(res), client,
                 wl_resource_get_version(res), id);
}

static void
dmabuf_get_surface_feedback(struct wl_client *client, struct wl_resource *res,
                            uint32_t id, struct wl_resource *surface)
{
   send_feedback(wl_resource_get_user_data(res), client,
                 wl_resource_get_version(res), id);
}

static const struct zwp_linux_dmabuf_v1_interface dmabuf_impl = {
   .destroy = resource_destroy,
   .create_params = dmabuf_create_params,
   .get_default_feedback = dmabuf_get_default_feedback,
   .get_surface_feedback = dmabuf_get_surface_feedback,
};

static void
bind_dmabuf(struct wl_client *client, void *data, uint32_t version, uint32_t id)
{
   struct wl_resource *res =
      wl_resource_create(client, &zwp_linux_dmabuf_v1_interface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(res, &dmabuf_impl, data, NULL);
}

static void *
server_run(void *data)
{
   struct server *s = data;
   wl_display_run(s->display);
   return NULL;
}

/* Returns the client end of the connection. */
static int
server_start(struct server *s, const struct setup *setup)
{
   int sv[2];
   if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) < 0) {
      perror("socketpair");
      exit(2);
   }

   s->setup = setup;
   s->display = wl_display_create();
   if (!s->display || wl_display_init_shm(s->display) < 0 ||
       !wl_global_create(s->display, &wl_compositor_interface, 4, s,
                         bind_compositor) ||
       (setup->dmabuf &&
        !wl_global_create(s->display, &zwp_linux_dmabuf_v1_interface, 4, s,
                          bind_dmabuf)) ||
       !wl_client_create(s->display, sv[0])) {
      fprintf(stderr, "cannot set up the Wayland server\n");
      exit(2);
   }

   if (pthread_create(&s->thread, NULL, server_run, s)) {
      fprintf(stderr, "pthread_create failed\n");
      exit(2);
   }

   return sv[1];
}

static void
server_stop(struct server *s)
{
   wl_display_terminate(s->display);
   pthread_join(s->thread, NULL);
   wl_display_destroy(s->display);
}

/* ------------------------------------------------------------------------ */
/* Client                                                                   */
/* ------------------------------------------------------------------------ */

static void
registry_global(void *data, struct wl_registry *registry, uint32_t name,
                const char *interface, uint32_t version)
{
   struct wl_compositor **compositor = data;
   if (!strcmp(interface, wl_compositor_interface.name))
      *compositor = wl_registry_bind(registry, name, &wl_compositor_interface, 4);
}

static void
registry_global_remove(void *data, struct wl_registry *registry, uint32_t name)
{
}

static const struct wl_registry_listener registry_listener = {
   .global = registry_global,
   .global_remove = registry_global_remove,
};

static bool
run_setup(VkInstance instance, VkPhysicalDevice pdev, const struct setup *setup)
{
   struct server server;
   int fd = server_start(&server, setup);

   struct wl_display *wl = wl_display_connect_to_fd(fd);
   if (!wl) {
      fprintf(stderr, "wl_display_connect_to_fd failed\n");
      exit(2);
   }
   struct wl_compositor *compositor = NULL;
   struct wl_registry *registry = wl_display_get_registry(wl);
   wl_registry_add_listener(registry, &registry_listener, &compositor);
   wl_display_roundtrip(wl);
   if (!compositor) {
      fprintf(stderr, "no wl_compositor\n");
      exit(2);
   }
   struct wl_surface *wl_surface = wl_compositor_create_surface(compositor);

   const VkWaylandSurfaceCreateInfoKHR surface_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = wl,
      .surface = wl_surface,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateWaylandSurfaceKHR(instance, &surface_info, NULL, &surface));

   uint32_t num_families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &num_families, NULL);

   bool supported = false, display_supported = false;
   for (uint32_t i = 0; i < num_families; i++) {
      VkBool32 s = VK_FALSE;
      CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, i, surface, &s));
      supported |= s;
      display_supported |=
         vkGetPhysicalDeviceWaylandPresentationSupportKHR(pdev, i, wl);
   }

   uint32_t num_formats = 0;
   VkResult fr =
      vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &num_formats, NULL);
   VkSurfaceFormatKHR *formats =
      calloc(num_formats ? num_formats : 1, sizeof(*formats));
   if (fr == VK_SUCCESS && num_formats)
      fr = vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &num_formats,
                                                formats);
   if (fr != VK_SUCCESS)
      num_formats = 0;

   bool has_bgra8 = false, has_undefined = false;
   for (uint32_t i = 0; i < num_formats; i++) {
      has_bgra8 |= formats[i].format == VK_FORMAT_B8G8R8A8_UNORM;
      has_undefined |= formats[i].format == VK_FORMAT_UNDEFINED;
   }
   free(formats);

   bool ok = true;
   const char *why = "";
   if (supported != (num_formats > 0)) {
      ok = false;
      why = supported ? "supported with an empty format list"
                      : "formats listed for an unsupported surface";
   } else if (supported != setup->expect_supported) {
      ok = false;
      why = "wrong support answer";
   } else if (display_supported != supported) {
      ok = false;
      why = "vkGetPhysicalDeviceWaylandPresentationSupportKHR disagrees";
   } else if (setup->expect_supported && !has_bgra8) {
      ok = false;
      why = "B8G8R8A8_UNORM not listed";
   } else if (has_undefined) {
      ok = false;
      why = "VK_FORMAT_UNDEFINED listed";
   }

   printf("%-36s surface %s, display %s, %u formats (result %d): %s%s%s\n",
          setup->name, supported ? "supported" : "unsupported",
          display_supported ? "supported" : "unsupported", num_formats, fr,
          ok ? "ok" : "FAIL", ok ? "" : ": ", why);

   vkDestroySurfaceKHR(instance, surface, NULL);
   wl_proxy_destroy((struct wl_proxy *)wl_surface);
   wl_proxy_destroy((struct wl_proxy *)compositor);
   wl_registry_destroy(registry);
   wl_display_roundtrip(wl);
   wl_display_disconnect(wl);
   server_stop(&server);

   return ok;
}

static const struct format_entry no_vulkan_format[] = {
   {DRM_FORMAT_NV12, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_R8, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_YUYV, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct format_entry opaque_only[] = {
   {DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct format_entry argb_xrgb[] = {
   {DRM_FORMAT_ARGB8888, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct setup setups[] = {
   {"no linux-dmabuf global", false, argb_xrgb, 2, false},
   {"no format with a Vulkan equivalent", true, no_vulkan_format, 3, false},
   {"XRGB8888 only", true, opaque_only, 1, false},
   {"ARGB8888 + XRGB8888", true, argb_xrgb, 2, true},
};


#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
struct v6_server {
   struct wl_display *display;
   pthread_t thread;
   dev_t gpu_dev;
   uint64_t tiled_mod;
   bool has_tiled;
   uint64_t seen_modifier;
   bool saw_add;
   dev_t seen_sampling_dev;
   bool saw_sampling_dev;
};

static const uint64_t v6_bogus_foreign_sampling_mod = 0x0c000000000000ffULL;
static const uint64_t v6_bogus_foreign_scanout_mod = 0x0c000000000000feULL;

static void
v6_send_tranche(struct wl_resource *fb, dev_t dev, uint32_t flags,
                const uint16_t *indices, unsigned count)
{
   send_device(fb, true, dev);

   struct wl_array arr;
   wl_array_init(&arr);
   for (unsigned i = 0; i < count; i++) {
      uint16_t *idx = wl_array_add(&arr, sizeof(*idx));
      if (idx)
         *idx = indices[i];
   }
   zwp_linux_dmabuf_feedback_v1_send_tranche_formats(fb, &arr);
   wl_array_release(&arr);

   zwp_linux_dmabuf_feedback_v1_send_tranche_flags(fb, flags);
   zwp_linux_dmabuf_feedback_v1_send_tranche_done(fb);
}

static void
v6_send_feedback(struct v6_server *s, struct wl_client *client,
                 uint32_t version, uint32_t id, bool surface_fb)
{
   struct wl_resource *fb = wl_resource_create(
      client, &zwp_linux_dmabuf_feedback_v1_interface, version, id);
   if (!fb) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(fb, &feedback_impl, s, NULL);

   /* Format table:
    *   0,1: ARGB/XRGB + bogus foreign sampling modifier
    *   2,3: ARGB/XRGB + bogus foreign scanout modifier
    *   4,5: ARGB/XRGB + LINEAR
    *   6,7: ARGB/XRGB + tiled_mod (if driver supports a non-linear modifier)
    */
   struct format_entry table[8] = {
      {DRM_FORMAT_ARGB8888, 0, v6_bogus_foreign_sampling_mod},
      {DRM_FORMAT_XRGB8888, 0, v6_bogus_foreign_sampling_mod},
      {DRM_FORMAT_ARGB8888, 0, v6_bogus_foreign_scanout_mod},
      {DRM_FORMAT_XRGB8888, 0, v6_bogus_foreign_scanout_mod},
      {DRM_FORMAT_ARGB8888, 0, DRM_FORMAT_MOD_LINEAR},
      {DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR},
      {DRM_FORMAT_ARGB8888, 0, s->tiled_mod},
      {DRM_FORMAT_XRGB8888, 0, s->tiled_mod},
   };
   unsigned nentries = s->has_tiled ? 8 : 6;
   size_t size = nentries * sizeof(table[0]);
   int fd = memfd_create("hk-wsi-v6-format-table", MFD_CLOEXEC);
   if (fd < 0 || write(fd, table, size) != (ssize_t)size) {
      perror("v6 format table");
      exit(2);
   }
   zwp_linux_dmabuf_feedback_v1_send_format_table(fb, fd, size);
   close(fd);

   /* Intentionally omit main_device: deprecated and not sent by v6 compositors
    * such as KWin. List a foreign SAMPLING tranche first so device filtering
    * is exercised. */
   const dev_t foreign_sampling_dev = makedev(10, 258);
   const dev_t foreign_scanout_dev = makedev(10, 259);
   const uint16_t foreign_sampling_idx[] = {0, 1, 6, 7};
   const uint16_t foreign_scanout_idx[] = {2, 3, 4, 5};
   const uint16_t gpu_sampling_idx[] = {4, 5, 6, 7};

   v6_send_tranche(fb, foreign_sampling_dev,
                   ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
                   foreign_sampling_idx, s->has_tiled ? 4 : 2);

   if (surface_fb) {
      /* Split-display / KMS scanout tranche on another device: bogus modifier
       * must be filtered out while LINEAR (also in our GPU sampling tranche)
       * must remain eligible and preferred over tiled_mod. */
      v6_send_tranche(fb, foreign_scanout_dev,
                      ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT,
                      foreign_scanout_idx, 4);
   }

   v6_send_tranche(fb, s->gpu_dev,
                   ZWP_LINUX_DMABUF_FEEDBACK_V1_TRANCHE_FLAGS_SAMPLING,
                   gpu_sampling_idx, s->has_tiled ? 4 : 2);

   zwp_linux_dmabuf_feedback_v1_send_done(fb);
}

static void
v6_params_add(struct wl_client *client, struct wl_resource *res, int32_t fd,
              uint32_t plane_idx, uint32_t offset, uint32_t stride,
              uint32_t modifier_hi, uint32_t modifier_lo)
{
   struct v6_server *s = wl_resource_get_user_data(res);
   close(fd);
   if (plane_idx == 0) {
      s->seen_modifier = ((uint64_t)modifier_hi << 32) | modifier_lo;
      s->saw_add = true;
   }
}

static void
v6_params_create(struct wl_client *client, struct wl_resource *res,
                 int32_t width, int32_t height, uint32_t format,
                 uint32_t flags)
{
   zwp_linux_buffer_params_v1_send_failed(res);
}

static void
v6_params_create_immed(struct wl_client *client, struct wl_resource *res,
                       uint32_t buffer_id, int32_t width, int32_t height,
                       uint32_t format, uint32_t flags)
{
   create_destroy_only(client, &wl_buffer_interface, 1, buffer_id);
}

static void
v6_params_set_sampling_device(struct wl_client *client,
                              struct wl_resource *res,
                              struct wl_array *device)
{
   struct v6_server *s = wl_resource_get_user_data(res);
   if (device->size == sizeof(dev_t)) {
      memcpy(&s->seen_sampling_dev, device->data, sizeof(dev_t));
      s->saw_sampling_dev = true;
   }
}

static const struct zwp_linux_buffer_params_v1_interface v6_params_impl = {
   .destroy = resource_destroy,
   .add = v6_params_add,
   .create = v6_params_create,
   .create_immed = v6_params_create_immed,
   .set_sampling_device = v6_params_set_sampling_device,
};

static void
v6_dmabuf_create_params(struct wl_client *client, struct wl_resource *res,
                        uint32_t id)
{
   struct wl_resource *params = wl_resource_create(
      client, &zwp_linux_buffer_params_v1_interface,
      wl_resource_get_version(res), id);
   if (!params) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(params, &v6_params_impl,
                                  wl_resource_get_user_data(res), NULL);
}

static void
v6_dmabuf_get_default_feedback(struct wl_client *client,
                               struct wl_resource *res, uint32_t id)
{
   v6_send_feedback(wl_resource_get_user_data(res), client,
                    wl_resource_get_version(res), id, false);
}

static void
v6_dmabuf_get_surface_feedback(struct wl_client *client,
                               struct wl_resource *res, uint32_t id,
                               struct wl_resource *surface)
{
   v6_send_feedback(wl_resource_get_user_data(res), client,
                    wl_resource_get_version(res), id, true);
}

static const struct zwp_linux_dmabuf_v1_interface v6_dmabuf_impl = {
   .destroy = resource_destroy,
   .create_params = v6_dmabuf_create_params,
   .get_default_feedback = v6_dmabuf_get_default_feedback,
   .get_surface_feedback = v6_dmabuf_get_surface_feedback,
};

static void
v6_bind_dmabuf(struct wl_client *client, void *data, uint32_t version,
               uint32_t id)
{
   struct wl_resource *res =
      wl_resource_create(client, &zwp_linux_dmabuf_v1_interface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(res, &v6_dmabuf_impl, data, NULL);
}

static void *
v6_server_run(void *data)
{
   struct v6_server *s = data;
   wl_display_run(s->display);
   return NULL;
}

static bool
test_dmabuf_v6_surface_feedback(VkInstance instance, VkPhysicalDevice pdev)
{
   VkPhysicalDeviceDrmPropertiesEXT drm_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &drm_props,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props2);
   if (!drm_props.hasRender && !drm_props.hasPrimary) {
      printf("%-36s skipped (no VK_EXT_physical_device_drm node)\n",
             "dmabuf v6 surface feedback");
      return true;
   }

   dev_t gpu_dev = drm_props.hasRender
      ? makedev(drm_props.renderMajor, drm_props.renderMinor)
      : makedev(drm_props.primaryMajor, drm_props.primaryMinor);

   /* Find a supported non-linear color-attachment modifier if the driver has
    * one, so we prove v6 surface scanout feedback steers allocation to LINEAR
    * instead of ignoring surface feedback and picking the tiled modifier. */
   VkDrmFormatModifierPropertiesEXT mod_props[32];
   VkDrmFormatModifierPropertiesListEXT mod_list = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
      .drmFormatModifierCount = 32,
      .pDrmFormatModifierProperties = mod_props,
   };
   VkFormatProperties2 fmt_props2 = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &mod_list,
   };
   vkGetPhysicalDeviceFormatProperties2(pdev, VK_FORMAT_B8G8R8A8_UNORM,
                                        &fmt_props2);

   uint64_t tiled_mod = DRM_FORMAT_MOD_INVALID;
   bool has_tiled = false;
   bool has_linear = false;
   for (uint32_t i = 0; i < mod_list.drmFormatModifierCount && i < 32; i++) {
      if (!(mod_props[i].drmFormatModifierTilingFeatures &
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
         continue;
      if (mod_props[i].drmFormatModifier == DRM_FORMAT_MOD_LINEAR)
         has_linear = true;
      else if (!has_tiled) {
         tiled_mod = mod_props[i].drmFormatModifier;
         has_tiled = true;
      }
   }
   if (!has_linear) {
      printf("%-36s skipped (no LINEAR modifier)\n",
             "dmabuf v6 surface feedback");
      return true;
   }

   int sv[2];
   if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) < 0) {
      perror("socketpair");
      exit(2);
   }

   struct v6_server server = {
      .gpu_dev = gpu_dev,
      .tiled_mod = tiled_mod,
      .has_tiled = has_tiled,
      .seen_modifier = DRM_FORMAT_MOD_INVALID,
   };
   server.display = wl_display_create();
   if (!server.display || wl_display_init_shm(server.display) < 0 ||
       !wl_global_create(server.display, &wl_compositor_interface, 4, &server,
                         bind_compositor) ||
       !wl_global_create(
          server.display, &zwp_linux_dmabuf_v1_interface,
          ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION,
          &server, v6_bind_dmabuf) ||
       !wl_client_create(server.display, sv[0])) {
      fprintf(stderr, "cannot set up v6 Wayland server\n");
      exit(2);
   }
   if (pthread_create(&server.thread, NULL, v6_server_run, &server)) {
      fprintf(stderr, "pthread_create failed\n");
      exit(2);
   }

   struct wl_display *wl = wl_display_connect_to_fd(sv[1]);
   struct wl_compositor *compositor = NULL;
   struct wl_registry *registry = wl_display_get_registry(wl);
   wl_registry_add_listener(registry, &registry_listener, &compositor);
   wl_display_roundtrip(wl);

   struct wl_surface *wl_surface = wl_compositor_create_surface(compositor);
   const VkWaylandSurfaceCreateInfoKHR surf_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = wl,
      .surface = wl_surface,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateWaylandSurfaceKHR(instance, &surf_info, NULL, &surface));

   VkBool32 supported = VK_FALSE;
   CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, 0, surface, &supported));

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const char *dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = dev_exts,
   };
   VkDevice dev = VK_NULL_HANDLE;
   VkResult dr = vkCreateDevice(pdev, &dinfo, NULL, &dev);
   VkSwapchainKHR sc = VK_NULL_HANDLE;
   VkResult sr = VK_ERROR_INITIALIZATION_FAILED;
   if (dr == VK_SUCCESS) {
      const VkSwapchainCreateInfoKHR sc_info = {
         .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
         .surface = surface,
         .minImageCount = 2,
         .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
         .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
         .imageExtent = {64, 64},
         .imageArrayLayers = 1,
         .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
         .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
         .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
         .presentMode = VK_PRESENT_MODE_FIFO_KHR,
         .clipped = VK_TRUE,
      };
      sr = vkCreateSwapchainKHR(dev, &sc_info, NULL, &sc);
      wl_display_roundtrip(wl);
   }

   bool ok = supported && dr == VK_SUCCESS && sr == VK_SUCCESS &&
             server.saw_add && server.seen_modifier == DRM_FORMAT_MOD_LINEAR &&
             server.saw_sampling_dev && server.seen_sampling_dev == gpu_dev;
   printf("%-36s supported=%d sc=%d mod=0x%llx dev_match=%d: %s\n",
          "dmabuf v6 surface feedback", (int)supported, (int)sr,
          (unsigned long long)server.seen_modifier,
          (int)(server.saw_sampling_dev && server.seen_sampling_dev == gpu_dev),
          ok ? "ok" : "FAIL");

   if (sc)
      vkDestroySwapchainKHR(dev, sc, NULL);
   if (dev)
      vkDestroyDevice(dev, NULL);
   vkDestroySurfaceKHR(instance, surface, NULL);
   wl_proxy_destroy((struct wl_proxy *)wl_surface);
   wl_proxy_destroy((struct wl_proxy *)compositor);
   wl_registry_destroy(registry);
   wl_display_roundtrip(wl);
   wl_display_disconnect(wl);
   wl_display_terminate(server.display);
   pthread_join(server.thread, NULL);
   wl_display_destroy(server.display);
   return ok;
}
#endif

int
main(void)
{
   const char *extensions[] = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
   };
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-wsi-wayland-formats",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = extensions,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));

   uint32_t num_pdevs = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &num_pdevs, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || num_pdevs == 0) {
      fprintf(stderr, "no physical device (%d)\n", r);
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("device: %s\n", props.deviceName);

   bool ok = true;
   for (unsigned i = 0; i < sizeof(setups) / sizeof(setups[0]); i++)
      ok &= run_setup(instance, pdev, &setups[i]);
#ifdef ZWP_LINUX_BUFFER_PARAMS_V1_SET_SAMPLING_DEVICE_SINCE_VERSION
   ok &= test_dmabuf_v6_surface_feedback(instance, pdev);
#endif

   vkDestroyInstance(instance, NULL);
   printf("%s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
