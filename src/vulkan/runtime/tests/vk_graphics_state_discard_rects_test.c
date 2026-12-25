/* SPDX-License-Identifier: MIT */

/* How many discard rectangles the test uses belongs to the pipeline, also if
 * the rectangles are dynamic. vkCmdSetDiscardRectangleEXT replaces rectangles
 * and changes neither that number nor the other rectangles. A pipeline that
 * leaves out VkPipelineDiscardRectangleStateCreateInfoEXT, and shader objects,
 * use all of them.
 */
#undef NDEBUG

#include "vk_command_buffer.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_graphics_state.h"
#include "vk_shader.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#define MAX MESA_VK_MAX_DISCARD_RECTANGLES

static struct vk_device device;
static struct vk_command_buffer cmd;
static unsigned failures;

/* Rectangle number n is n + 1 pixels wide. */
static VkRect2D
rect(unsigned n)
{
   return (VkRect2D) { .extent = { n + 1, 1 } };
}

static void
check(const char *what, unsigned count, const unsigned *rects)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd.dynamic_graphics_state;

   if (dyn->dr.rectangle_count != count) {
      fprintf(stderr, "%s: %u rectangles instead of %u\n", what,
              dyn->dr.rectangle_count, count);
      failures++;
   }
   for (unsigned i = 0; i < count; i++) {
      if (dyn->dr.rectangles[i].extent.width != rects[i] + 1) {
         fprintf(stderr, "%s: rectangle %u is number %d instead of %u\n", what,
                 i, (int)dyn->dr.rectangles[i].extent.width - 1, rects[i]);
         failures++;
      }
   }
}

/* Set count rectangles from index first on to the numbers from number on. */
static void
set_rects(unsigned first, unsigned count, unsigned number)
{
   VkRect2D rects[MAX];
   for (unsigned i = 0; i < count; i++)
      rects[i] = rect(number + i);
   vk_common_CmdSetDiscardRectangleEXT(vk_command_buffer_to_handle(&cmd),
                                       first, count, rects);
}

/* count < 0 leaves out the structure. */
static void
bind_pipeline(int count, bool dynamic_rects, bool dynamic_enable)
{
   VkRect2D rects[MAX];
   for (unsigned i = 0; i < MAX; i++)
      rects[i] = rect(100 + i);

   const VkPipelineDiscardRectangleStateCreateInfoEXT dr_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT,
      .discardRectangleCount = count < 0 ? 0 : count,
      .pDiscardRectangles = dynamic_rects ? NULL : rects,
   };
   /* The state belongs to the pre-rasterization shaders. */
   const VkGraphicsPipelineLibraryCreateInfoEXT library_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .pNext = count < 0 ? NULL : &dr_info,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   VkDynamicState states[2];
   unsigned num_states = 0;
   if (dynamic_rects)
      states[num_states++] = VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT;
   if (dynamic_enable)
      states[num_states++] = VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dynamic_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = num_states,
      .pDynamicStates = states,
   };
   const VkViewport viewport = { .width = 1, .height = 1, .maxDepth = 1 };
   const VkRect2D scissor = { .extent = { 1, 1 } };
   const VkPipelineViewportStateCreateInfo vp_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1.0f,
   };
   const VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &library_info,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1,
      .pStages = &stage,
      .pViewportState = &vp_info,
      .pRasterizationState = &rs_info,
      .pDynamicState = &dynamic_info,
   };

   struct vk_graphics_pipeline_all_state all;
   struct vk_graphics_pipeline_state state = { 0 };
   const VkResult result =
      vk_graphics_pipeline_state_fill(&device, &state, &info, NULL, NULL, 0,
                                      &all, NULL, 0, NULL);
   assert(result == VK_SUCCESS);

   struct vk_dynamic_graphics_state dynamic;
   vk_dynamic_graphics_state_init(&dynamic);
   vk_dynamic_graphics_state_fill(&dynamic, &state);
   vk_cmd_set_dynamic_graphics_state(&cmd, &dynamic);
}

static void
bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
             const mesa_shader_stage *stages, struct vk_shader ** const shaders)
{
}

static void
bind_shader_object(void)
{
   const VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
   vk_common_CmdBindShadersEXT(vk_command_buffer_to_handle(&cmd), 1, &stage,
                               NULL);
}

static void
begin(void)
{
   vk_dynamic_graphics_state_init(&cmd.dynamic_graphics_state);
}

int
main(void)
{
   static const struct vk_device_shader_ops ops = {
      .cmd_bind_shaders = bind_shaders,
   };
   device.shader_ops = &ops;
   vk_object_base_init(&device, &cmd.base, VK_OBJECT_TYPE_COMMAND_BUFFER);

   begin();
   bind_pipeline(3, false, false);
   check("static", 3, (unsigned[]) { 100, 101, 102 });

   /* The rectangles above the pipeline's number are ignored, whichever of the
    * two commands comes first.
    */
   begin();
   set_rects(0, MAX, 10);
   bind_pipeline(2, true, false);
   check("8 set, then a pipeline with 2", 2, (unsigned[]) { 10, 11 });
   set_rects(0, MAX, 20);
   check("8 set after a pipeline with 2", 2, (unsigned[]) { 20, 21 });

   /* Changing some rectangles keeps the others. */
   begin();
   bind_pipeline(4, true, false);
   set_rects(0, 4, 10);
   set_rects(0, 1, 20);
   check("the first of 4 changed", 4, (unsigned[]) { 20, 11, 12, 13 });
   set_rects(2, 1, 30);
   check("the third of 4 changed", 4, (unsigned[]) { 20, 11, 30, 13 });
   begin();
   bind_pipeline(4, true, false);
   set_rects(2, 2, 12);
   set_rects(0, 2, 10);
   check("4 set in two parts", 4, (unsigned[]) { 10, 11, 12, 13 });

   /* A larger number uses what was set before. */
   begin();
   set_rects(0, MAX, 10);
   bind_pipeline(1, true, false);
   bind_pipeline(3, true, false);
   check("a pipeline with 1, then one with 3", 3, (unsigned[]) { 10, 11, 12 });

   const unsigned all[MAX] = { 10, 11, 12, 13, 14, 15, 16, 17 };
   begin();
   set_rects(0, MAX, 10);
   bind_pipeline(1, true, false);
   bind_pipeline(-1, true, true);
   check("a pipeline without the structure", MAX, all);

   begin();
   set_rects(0, 2, 10);
   bind_pipeline(2, true, true);
   check("all dynamic, a pipeline with 2", 2, (unsigned[]) { 10, 11 });

   begin();
   bind_pipeline(-1, false, false);
   check("no discard rectangles", 0, NULL);

   begin();
   bind_pipeline(1, true, false);
   bind_shader_object();
   set_rects(0, MAX, 10);
   check("shader objects after a pipeline with 1", MAX, all);

   vk_object_base_finish(&cmd.base);

   if (failures == 0)
      puts("discard rectangle state: PASS");
   return failures != 0;
}
