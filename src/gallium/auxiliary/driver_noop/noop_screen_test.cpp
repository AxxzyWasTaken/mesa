/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <gtest/gtest.h>

#include "pipe/p_screen.h"
#include "util/os_misc.h"
#include "noop_public.h"

/* Callbacks that a driver may leave NULL and that the wrapper forwards. */
#define OPTIONAL_CALLBACKS(X)                                                  \
   X(resource_get_param)                                                       \
   X(resource_create_with_modifiers)                                           \
   X(query_memory_info)                                                        \
   X(get_disk_shader_cache)                                                    \
   X(finalize_nir)                                                             \
   X(is_dmabuf_modifier_supported)                                             \
   X(get_dmabuf_modifier_planes)                                               \
   X(query_dmabuf_modifiers)                                                   \
   X(get_driver_uuid)                                                          \
   X(get_device_uuid)                                                          \
   X(get_device_luid)                                                          \
   X(get_device_node_mask)                                                     \
   X(get_sparse_texture_virtual_page_size)                                     \
   X(semaphore_create)

static struct pipe_screen *called_with;

class noop_screen : public ::testing::Test {
protected:
   void SetUp() override
   {
      os_set_option("GALLIUM_NOOP", "true", true);
      called_with = NULL;

      /* pipe_screen has const members, so it has no default constructor. */
      driver = (struct pipe_screen *)calloc(1, sizeof(*driver));
      ASSERT_NE(driver, nullptr);
      driver->destroy = [](struct pipe_screen *screen) { free(screen); };
   }

   void TearDown() override
   {
      if (noop)
         noop->destroy(noop);
      else
         free(driver);
   }

   void wrap()
   {
      noop = noop_screen_create(driver);
      ASSERT_NE(noop, nullptr);
      ASSERT_NE(noop, driver);
   }

   struct pipe_screen *driver = NULL;
   struct pipe_screen *noop = NULL;
};

/* Callers check the wrapper's pointer, so it has to be NULL as well. */
TEST_F(noop_screen, missing_callbacks_stay_null)
{
   wrap();

#define CHECK_NULL(cb) EXPECT_EQ(noop->cb, nullptr) << #cb;
   OPTIONAL_CALLBACKS(CHECK_NULL)
#undef CHECK_NULL
}

TEST_F(noop_screen, callbacks_get_the_driver_screen)
{
   driver->finalize_nir = [](struct pipe_screen *screen, struct nir_shader *,
                             bool) { called_with = screen; };
   driver->get_dmabuf_modifier_planes =
      [](struct pipe_screen *screen, uint64_t, enum pipe_format) {
         called_with = screen;
         return 3u;
      };
   driver->get_device_luid = [](struct pipe_screen *screen, char *) {
      called_with = screen;
   };
   driver->get_device_node_mask = [](struct pipe_screen *screen) {
      called_with = screen;
      return (uint32_t)5;
   };
   driver->get_sparse_texture_virtual_page_size =
      [](struct pipe_screen *screen, enum pipe_texture_target, bool,
         enum pipe_format, unsigned, unsigned, int *, int *, int *) {
         called_with = screen;
         return 7;
      };
   wrap();

#define CHECK_CALL(cb, call)                                                   \
   ASSERT_NE(noop->cb, nullptr);                                               \
   called_with = NULL;                                                         \
   call;                                                                       \
   EXPECT_EQ(called_with, driver) << #cb

   CHECK_CALL(finalize_nir, noop->finalize_nir(noop, NULL, true));
   CHECK_CALL(get_dmabuf_modifier_planes,
              EXPECT_EQ(noop->get_dmabuf_modifier_planes(
                           noop, 0, PIPE_FORMAT_R8G8B8A8_UNORM), 3u));
   CHECK_CALL(get_device_luid, noop->get_device_luid(noop, NULL));
   CHECK_CALL(get_device_node_mask,
              EXPECT_EQ(noop->get_device_node_mask(noop), 5u));
   CHECK_CALL(get_sparse_texture_virtual_page_size,
              EXPECT_EQ(noop->get_sparse_texture_virtual_page_size(
                           noop, PIPE_TEXTURE_2D, false,
                           PIPE_FORMAT_R8G8B8A8_UNORM, 0, 0, NULL, NULL, NULL),
                        7));
#undef CHECK_CALL
}

/* The wrapper cannot import or export fence file descriptors. */
TEST_F(noop_screen, native_fence_fd_is_not_offered)
{
   ((struct pipe_caps *)&driver->caps)->native_fence_fd = true;
   ((struct pipe_caps *)&driver->caps)->npot_textures = true;
   wrap();

   EXPECT_FALSE(noop->caps.native_fence_fd);
   EXPECT_TRUE(noop->caps.npot_textures);
   EXPECT_TRUE(driver->caps.native_fence_fd);
}

TEST_F(noop_screen, rejected_import_returns_null)
{
   driver->resource_from_handle =
      [](struct pipe_screen *screen, const struct pipe_resource *,
         struct winsys_handle *, unsigned) -> struct pipe_resource * {
      called_with = screen;
      return NULL;
   };
   wrap();

   EXPECT_EQ(noop->resource_from_handle(noop, NULL, NULL, 0), nullptr);
   EXPECT_EQ(called_with, driver);
}

TEST_F(noop_screen, rejected_modifiers_return_null)
{
   driver->resource_create_with_modifiers =
      [](struct pipe_screen *screen, const struct pipe_resource *,
         const uint64_t *, int) -> struct pipe_resource * {
      called_with = screen;
      return NULL;
   };
   wrap();

   EXPECT_EQ(noop->resource_create_with_modifiers(noop, NULL, NULL, 0), nullptr);
   EXPECT_EQ(called_with, driver);
}
