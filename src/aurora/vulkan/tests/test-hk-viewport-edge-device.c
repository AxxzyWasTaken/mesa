/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The scissor of a draw in a viewport that has an edge between two pixels (run
 * under the no-op DRM shim, one run per chip).
 *
 * The hardware does not cut primitives at the viewport, only the scissor does.
 * It must not show a pixel that has no sample in the viewport to filled
 * triangles, or those that go past the viewport fill it. Points, lines and
 * conservative rasterization need all pixels that the viewport touches.
 *
 * So the scissor depends on more than the viewport. It has to follow each
 * change of the primitive, and only then: draws in ordinary viewports must not
 * emit it again.
 *
 * It cannot hide a part of a pixel. If the viewport ends between the samples of
 * one, the fragment prolog or epilog has to kill the samples outside, for
 * filled triangles only. All other draws keep the shaders that they had.
 */
#include "aurora/lib/agx_ppp_hal300_depth_bias_scissor_core.h"
#include "agx3b_vulkan_gpl_fast_link_shaders.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static enum agx_chip chip;
static VkInstance instance;
static VkPhysicalDevice pdev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
static bool failed;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))
#define IPROC(name)                                                            \
   ((PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name))

#define SIZE   128
#define FORMAT VK_FORMAT_R8G8B8A8_UNORM

enum primitive {
   TRIANGLES,
   LINES,
   POINTS,
   WIREFRAME,
   CONSERVATIVE,
   NUM_PRIMITIVES,
};

static const struct {
   const char *name;
   VkPrimitiveTopology topology;
   VkPolygonMode polygon_mode;
} primitives[] = {
   [TRIANGLES] = {"triangles", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                  VK_POLYGON_MODE_FILL},
   [LINES] = {"lines", VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_POLYGON_MODE_FILL},
   [POINTS] = {"points", VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
               VK_POLYGON_MODE_FILL},
   [WIREFRAME] = {"wireframe", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                  VK_POLYGON_MODE_LINE},
   [CONSERVATIVE] = {"conservative triangles",
                     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL},
};

/* What the pipelines of a render have in common. */
struct config {
   unsigned samples;
   /* All samples are in the upper left part of the pixel. */
   bool custom_locations;
   /* One pipeline with a dynamic topology and polygon mode, instead of one for
    * each primitive. */
   bool dynamic;
};

/* In 1/16 pixel. */
struct sample {
   uint8_t x, y;
};

/* The standard locations of the hardware, and custom ones. */
static const struct sample standard_1x[] = {{8, 8}};
static const struct sample standard_2x[] = {{12, 12}, {4, 4}};
static const struct sample standard_4x[] = {{6, 2}, {14, 6}, {2, 10}, {10, 14}};
static const struct sample standard_8x[] = {
   {9, 5}, {7, 11}, {13, 9}, {5, 3}, {3, 13}, {1, 7}, {11, 15}, {15, 1}};
static const struct sample custom[] = {{1, 4}, {4, 1}, {5, 5}, {2, 8},
                                       {3, 3}, {6, 2}, {7, 7}, {4, 6}};

static const struct sample *
sample_locations(const struct config *c)
{
   if (c->custom_locations)
      return custom;
   switch (c->samples) {
   case 1:
      return standard_1x;
   case 2:
      return standard_2x;
   case 4:
      return standard_4x;
   default:
      assert(c->samples == 8);
      return standard_8x;
   }
}

#define FULL                                                                   \
   {                                                                           \
      {0, 0},                                                                  \
      {                                                                        \
         SIZE, SIZE                                                            \
      }                                                                        \
   }

static const struct view {
   const char *name;
   unsigned count;
   VkViewport viewports[2];
   VkRect2D scissors[2];
} views[] = {
   {"10.7 to 100.2", 1, {{10.7f, 10.7f, 89.5f, 89.5f, 0, 1}}, {FULL}},
   {"10.3 to 100.5", 1, {{10.3f, 10.3f, 90.2f, 90.2f, 0, 1}}, {FULL}},
   {"whole", 1, {{16, 8, 64, 100, 0, 1}}, {FULL}},
   {"10.9 to 100.1", 1, {{10.9f, 10.9f, 89.2f, 89.2f, 0, 1}}, {FULL}},
   {"10.45 to 100.45", 1, {{10.45f, 10.45f, 90, 90, 0, 1}}, {FULL}},
   {"flipped", 1, {{10.7f, 100.2f, 89.9f, -89.9f, 0, 1}}, {FULL}},
   {"past the target", 1, {{-5.3f, 20.6f, 300, 107.8f, 0, 1}}, {FULL}},
   {"in a scissor",
    1,
    {{10.7f, 10.7f, 89.5f, 89.5f, 0, 1}},
    {{{10, 4}, {80, 96}}}},
   {"two viewports",
    2,
    {{10.7f, 10.7f, 89.5f, 89.5f, 0, 1}, {20.2f, 90.6f, 60.4f, -70.3f, 0, 1}},
    {FULL, {{0, 0}, {50, 60}}}},
   {"two viewports, one whole",
    2,
    {{16, 8, 64, 100, 0, 1}, {20.6f, 20.6f, 60, 60, 0, 1}},
    {FULL, FULL}},
};

struct range {
   unsigned min, max;
};

/* What a viewport and a scissor show in one direction. With no samples, each
 * pixel that the viewport touches. The hardware rounds to 1/256 pixel. */
static struct range
expected_range(float start, float size, int scissor, int scissor_size,
               const struct sample *samples, unsigned count, bool y)
{
   const int a = floorf(start * 256.0f + 0.5f);
   const int b = floorf((start + size) * 256.0f + 0.5f);
   struct range r = {0};
   for (int p = 0; p < SIZE; ++p) {
      bool shown = !count && p * 256 < MAX2(a, b) && (p + 1) * 256 > MIN2(a, b);
      for (unsigned i = 0; i < count; ++i) {
         const int at = p * 256 + (y ? samples[i].y : samples[i].x) * 16;
         shown |= at >= MIN2(a, b) && at < MAX2(a, b);
      }
      if (shown && p >= scissor && p < scissor + scissor_size) {
         r.min = r.max ? r.min : p;
         r.max = p + 1;
      }
   }
   return r;
}

static void
check_scissors(const struct hk_cs *cs, const struct config *c,
               const struct view *v, enum primitive prim, unsigned draw)
{
   CHECK(cs->scissor.size >= v->count * AGX_SCISSOR_LENGTH);
   const uint8_t *records = (const uint8_t *)cs->scissor.data +
                            cs->scissor.size - v->count * AGX_SCISSOR_LENGTH;

   for (unsigned i = 0; i < v->count; ++i) {
      const uint8_t *record = records + i * AGX_SCISSOR_LENGTH;
      struct agx_ppp_hal300_scissor_record_fields fields;
      struct range x, y;
      if (agx_ppp_hal300_scissor_record_unpack(chip, record, AGX_SCISSOR_LENGTH,
                                               &fields)) {
         x = (struct range){fields.min_x, fields.max_x};
         y = (struct range){fields.min_y, fields.max_y};
      } else {
         agx_unpack(stderr, record, SCISSOR, cfg);
         x = (struct range){cfg.min_x, cfg.max_x};
         y = (struct range){cfg.min_y, cfg.max_y};
      }

      const VkViewport *vp = &v->viewports[i];
      const VkRect2D *sc = &v->scissors[i];
      const struct sample *samples = sample_locations(c);
      const unsigned count = prim == TRIANGLES ? c->samples : 0;
      const struct range want_x =
         expected_range(vp->x, vp->width, sc->offset.x, sc->extent.width,
                        samples, count, false);
      const struct range want_y =
         expected_range(vp->y, vp->height, sc->offset.y, sc->extent.height,
                        samples, count, true);
      if (x.min == want_x.min && x.max == want_x.max && y.min == want_y.min &&
          y.max == want_y.max)
         continue;

      printf("FAIL %ux%s%s, %s, viewport %u, draw %u, %s: [%u, %u) x [%u, %u), "
             "expected [%u, %u) x [%u, %u)\n",
             c->samples, c->custom_locations ? " custom locations" : "",
             c->dynamic ? " dynamic" : "", v->name, i, draw,
             primitives[prim].name, x.min, x.max, y.min, y.max, want_x.min,
             want_x.max, want_y.min, want_y.max);
      failed = true;
   }
}

/* The samples of the pixels at @p that are in the viewport in one direction. */
static unsigned
samples_inside(float start, float size, const struct sample *samples,
               unsigned count, bool y, unsigned p)
{
   const int a = floorf(start * 256.0f + 0.5f);
   const int b = floorf((start + size) * 256.0f + 0.5f);
   unsigned mask = 0;
   for (unsigned i = 0; i < count; ++i) {
      const int at = p * 256 + (y ? samples[i].y : samples[i].x) * 16;
      mask |= at >= MIN2(a, b) && at < MAX2(a, b) ? 1u << i : 0;
   }
   return mask;
}

/* What the shader reads at a GPU address. */
static const void *
uploaded(const struct hk_cmd_buffer *cmd, uint64_t address, size_t size)
{
   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
      if (address >= bo->addr && address - bo->addr <= bo->size &&
          size <= bo->size - (address - bo->addr))
         return (const uint8_t *)bo->map + (address - bo->addr);
   }
   CHECK(!"the command buffer owns the table");
   return NULL;
}

/* Whether the fragment program of the last draw kills the samples outside of
 * the viewports, and gets the right ones. */
static bool
check_cuts(const struct hk_cmd_buffer *cmd, const struct config *c,
           const struct view *v, enum primitive prim, unsigned draw)
{
   const struct sample *samples = sample_locations(c);
   const unsigned count = c->samples, all = BITFIELD_MASK(count);
   struct range shown[2][2] = {0};
   bool want = false;

   for (unsigned i = 0; i < v->count; ++i) {
      const VkViewport *vp = &v->viewports[i];
      shown[i][0] = expected_range(vp->x, vp->width, 0, SIZE, samples, count,
                                   false);
      shown[i][1] = expected_range(vp->y, vp->height, 0, SIZE, samples, count,
                                   true);
      for (unsigned p = shown[i][0].min; p < shown[i][0].max; ++p)
         want |= samples_inside(vp->x, vp->width, samples, count, false, p) !=
                 all;
      for (unsigned p = shown[i][1].min; p < shown[i][1].max; ++p)
         want |= samples_inside(vp->y, vp->height, samples, count, true, p) !=
                 all;
   }
   want &= prim == TRIANGLES;

   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct hk_fast_link_key_fs *key = &gfx->fast_link_fs.key;
   const struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_FRAGMENT];
   const bool epilog = agx_chip_native_agx3(chip);
   const unsigned cuts = want ? v->count : 0;
   const unsigned root_B =
      want ? hk_root_descriptor_offset(draw.viewport_cut) : 0;
   const unsigned got = key->prolog.viewport_cuts + key->epilog.viewport_cuts;

   CHECK(linked);
   if (key->prolog.viewport_cuts != (epilog ? 0 : cuts) ||
       key->epilog.viewport_cuts != (epilog ? cuts : 0) ||
       key->prolog.viewport_cut_root_B + key->epilog.viewport_cut_root_B !=
          root_B) {
      printf("FAIL %ux%s%s, %s, draw %u, %s: %u viewports cut by the %s, "
             "expected %u by the %s\n",
             c->samples, c->custom_locations ? " custom locations" : "",
             c->dynamic ? " dynamic" : "", v->name, draw, primitives[prim].name,
             got, key->epilog.viewport_cuts ? "epilog" : "prolog", cuts,
             epilog ? "epilog" : "prolog");
      failed = true;
      return want;
   }
   if (!want)
      return false;

   /* The program gets the address of the root, and that has the table. */
   CHECK(linked->g17p_prolog_uses_root);
   const struct hk_root_descriptor_table *root = desc->uploaded_root.cpu;
   CHECK(root && desc->uploaded_root_size >=
                    offsetof(struct hk_root_descriptor_table,
                             draw.viewport_cut) +
                       sizeof(root->draw.viewport_cut));
   CHECK(root->draw.viewport_cut);
   CHECK(root->draw.viewport_cut == desc->root.draw.viewport_cut);
   const struct agx_viewport_cut *table = uploaded(
      cmd, root->draw.viewport_cut, v->count * sizeof(struct agx_viewport_cut));

   for (unsigned i = 0; i < v->count; ++i) {
      const VkViewport *vp = &v->viewports[i];
      for (unsigned axis = 0; axis < 2; ++axis) {
         for (unsigned p = shown[i][axis].min; p < shown[i][axis].max; ++p) {
            const unsigned inside = samples_inside(
               axis ? vp->y : vp->x, axis ? vp->height : vp->width, samples,
               count, axis, p);
            unsigned hidden = 0;
            for (unsigned e = axis; e < 4; e += 2)
               hidden |=
                  table[i].edge[e].pixel == p ? table[i].edge[e].hidden : 0;
            if ((all & ~hidden) != inside) {
               printf("FAIL %ux%s%s, %s, viewport %u, draw %u: %s %u keeps the "
                      "samples %#x, expected %#x\n",
                      c->samples,
                      c->custom_locations ? " custom locations" : "",
                      c->dynamic ? " dynamic" : "", v->name, i, draw,
                      axis ? "row" : "column", p, all & ~hidden, inside);
               failed = true;
            }
         }
      }
   }
   return true;
}

static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                const struct config *c, enum primitive prim)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = primitives[prim].topology,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
   };
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = prim == CONSERVATIVE ? &conservative : NULL,
      .polygonMode = primitives[prim].polygon_mode,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   VkSampleLocationEXT locations[8];
   for (unsigned i = 0; i < c->samples; ++i) {
      locations[i] =
         (VkSampleLocationEXT){custom[i].x / 16.0f, custom[i].y / 16.0f};
   }
   const VkPipelineSampleLocationsStateCreateInfoEXT sample_locations_info = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT,
      .sampleLocationsEnable = VK_TRUE,
      .sampleLocationsInfo =
         {
            .sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
            .sampleLocationsPerPixel = c->samples,
            .sampleLocationGridSize = {1, 1},
            .sampleLocationsCount = c->samples,
            .pSampleLocations = locations,
         },
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .pNext = c->custom_locations ? &sample_locations_info : NULL,
      .rasterizationSamples = c->samples,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   static const VkDynamicState states[] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
      VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
   };
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = c->dynamic ? 4 : 2,
      .pDynamicStates = states,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static void
set_primitive(VkCommandBuffer cb, const struct config *c,
              const VkPipeline pipelines[NUM_PRIMITIVES], enum primitive prim)
{
   if (c->dynamic) {
      PROC(CmdSetPrimitiveTopology)(cb, primitives[prim].topology);
      PROC(CmdSetPolygonModeEXT)(cb, primitives[prim].polygon_mode);
   } else {
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelines[prim]);
   }
}

static void
set_view(VkCommandBuffer cb, const struct view *v)
{
   PROC(CmdSetViewportWithCount)(cb, v->count, v->viewports);
   PROC(CmdSetScissorWithCount)(cb, v->count, v->scissors);
}

/* All views in one render, and in each of them all changes from and to filled
 * triangles. */
static void
check_config(VkCommandPool pool, VkShaderModule vs, VkShaderModule fs,
             VkPipelineLayout layout, const struct config *c)
{
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = c->samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, image, memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView image_view;
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &image_view) ==
         VK_SUCCESS);

   VkPipeline pipelines[NUM_PRIMITIVES] = {0};
   for (enum primitive i = 0; i < NUM_PRIMITIVES; ++i) {
      if (i == TRIANGLES || !c->dynamic)
         pipelines[i] = create_pipeline(vs, fs, layout, c, i);
   }

   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = image_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &rendering);

   /* A render can start with a line, but a compute pass cannot replace it. */
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                         pipelines[TRIANGLES]);
   set_view(cb, &views[2]);
   set_primitive(cb, c, pipelines, LINES);
   PROC(CmdDraw)(cb, 6, 1, 0, 0);
   CHECK(cmd->current_cs.gfx);

   unsigned cuts = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(views); ++i) {
      /* The first draw changes only the viewport, all others only the
       * primitive. */
      static const enum primitive order[] = {
         TRIANGLES, LINES, TRIANGLES,    WIREFRAME, TRIANGLES,
         POINTS,    LINES, CONSERVATIVE, TRIANGLES,
      };
      const struct view *v = &views[i];
      bool whole = true;
      for (unsigned j = 0; j < v->count; ++j) {
         const VkViewport *vp = &v->viewports[j];
         whole &= vp->x == floorf(vp->x) && vp->y == floorf(vp->y) &&
                  vp->width == floorf(vp->width) &&
                  vp->height == floorf(vp->height);
      }

      set_view(cb, v);
      for (unsigned d = 0; d < ARRAY_SIZE(order); ++d) {
         if (c->dynamic && order[d] == CONSERVATIVE)
            continue;
         const struct hk_cs *cs = cmd->current_cs.gfx;
         const size_t before = cs->scissor.size;
         if (d || !i)
            set_primitive(cb, c, pipelines, order[d]);
         PROC(CmdDraw)(cb, 6, 1, 0, 0);
         CHECK(cmd->current_cs.gfx == cs);
         check_scissors(cs, c, v, order[d], d);
         cuts += check_cuts(cmd, c, v, order[d], d);

         /* M3 and M4 have the scissor in the same record as the primitive. */
         if (d && whole && c->dynamic && !agx_chip_native_agx3(chip) &&
             cs->scissor.size != before) {
            printf("FAIL %ux, %s, draw %u, %s: the scissor did not change\n",
                   c->samples, v->name, d, primitives[order[d]].name);
            failed = true;
         }

         /* The same draw again keeps the scissor on all chips. (Conservative
          * rasterization can change shaders for each draw.) */
         const size_t after = cs->scissor.size;
         const uint64_t table =
            cmd->state.gfx.descriptors.root.draw.viewport_cut;
         PROC(CmdDraw)(cb, 6, 1, 0, 0);
         check_scissors(cs, c, v, order[d], d);
         check_cuts(cmd, c, v, order[d], d);
         CHECK(cmd->state.gfx.descriptors.root.draw.viewport_cut == table);
         if (cs->scissor.size != after && order[d] != CONSERVATIVE) {
            printf("FAIL %ux, %s, draw %u, %s: nothing changed\n", c->samples,
                   v->name, d, primitives[order[d]].name);
            failed = true;
         }
      }
   }
   /* One sample is always in the center, where the scissor is enough. */
   CHECK((cuts > 0) == (c->samples > 1));
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (enum primitive i = 0; i < NUM_PRIMITIVES; ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
   PROC(DestroyImageView)(device, image_view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   printf("%ux%s%s done\n", c->samples,
          c->custom_locations ? " custom locations" : "",
          c->dynamic ? " dynamic" : "");
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}

static bool
has_extension(const char *name)
{
   uint32_t count = 0;
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &count, NULL) ==
         VK_SUCCESS);
   VkExtensionProperties *props = calloc(count, sizeof(*props));
   CHECK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &count, props) ==
         VK_SUCCESS);
   bool found = false;
   for (uint32_t i = 0; i < count; ++i)
      found |= !strcmp(props[i].extensionName, name);
   free(props);
   return found;
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   CHECK(((PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(
            VK_NULL_HANDLE, "vkCreateInstance"))(&instance_info, NULL,
                                                 &instance) == VK_SUCCESS);
   uint32_t count = 1;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const bool has_locations =
      has_extension(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME);
   VkPhysicalDeviceSampleLocationsPropertiesEXT locations_props = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT,
   };
   VkPhysicalDeviceExtendedDynamicState3PropertiesEXT eds3_props = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
      .pNext = has_locations ? &locations_props : NULL,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &eds3_props,
   };
   IPROC(GetPhysicalDeviceProperties2)(pdev, &props);
   CHECK(eds3_props.dynamicPrimitiveTopologyUnrestricted);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .extendedDynamicState3PolygonMode = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &eds3,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features = {.fillModeNonSolid = VK_TRUE, .multiViewport = VK_TRUE},
   };
   const char *extensions[] = {
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
      VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = has_locations ? 3 : 2,
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   chip = hk_device_from_handle(device)->dev.chip;

   VkShaderModule vs =
      shader_module(gpl_fast_link_vert, sizeof(gpl_fast_link_vert));
   VkShaderModule fs =
      shader_module(gpl_fast_link_frag, sizeof(gpl_fast_link_frag));
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout;
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(chip));
   for (unsigned samples = 1; samples <= 8; samples *= 2) {
      if (!(props.properties.limits.framebufferColorSampleCounts & samples))
         continue;
      for (unsigned i = 0; i < 3; ++i) {
         const struct config c = {
            .samples = samples,
            .dynamic = i == 1,
            .custom_locations = i == 2,
         };
         if (c.custom_locations &&
             !(has_locations &&
               (locations_props.sampleLocationSampleCounts & samples)))
            continue;
         check_config(pool, vs, fs, layout, &c);
      }
   }

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
