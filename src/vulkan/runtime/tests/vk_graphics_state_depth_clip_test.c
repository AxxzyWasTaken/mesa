/* SPDX-License-Identifier: MIT */

/* Only VK_EXT_depth_clip_enable lets an app choose whether depth is clipped.
 * Without it, depth is clipped unless it is clamped. Check this for shader
 * objects, which take their state from the command buffer, both in a new
 * command buffer and after a pipeline. Also check that the extension still
 * overrides it.
 */
#undef NDEBUG

#include "vk_command_buffer.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_graphics_state.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static struct vk_device device;
static struct vk_command_buffer cmd;
static unsigned failures;

#define CHECK_CLIP(expected, ...) do {                                        \
   const bool clip = vk_rasterization_state_depth_clip_enable(                \
      &cmd.dynamic_graphics_state.rs);                                        \
   if (clip != (expected)) {                                                  \
      fprintf(stderr, __VA_ARGS__);                                           \
      fprintf(stderr, ": depth is %s\n", clip ? "clipped" : "not clipped");   \
      failures++;                                                             \
   }                                                                          \
} while (0)

static void
set_clamp(bool clamp)
{
   vk_common_CmdSetDepthClampEnableEXT(vk_command_buffer_to_handle(&cmd),
                                       clamp);
}

static void
set_clip(bool clip)
{
   vk_common_CmdSetDepthClipEnableEXT(vk_command_buffer_to_handle(&cmd), clip);
}

static void
begin(void)
{
   vk_dynamic_graphics_state_init(&cmd.dynamic_graphics_state);
}

/* clip is VkPipelineRasterizationDepthClipStateCreateInfoEXT::depthClipEnable,
 * or NULL for a pipeline without that structure.
 */
static void
bind_pipeline(bool clamp, bool dynamic_clamp, const bool *clip)
{
   const VkPipelineRasterizationDepthClipStateCreateInfoEXT clip_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
      .depthClipEnable = clip != NULL && *clip,
   };
   const VkPipelineRasterizationStateCreateInfo rs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = clip != NULL ? &clip_info : NULL,
      .depthClampEnable = clamp,
      .lineWidth = 1.0f,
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
   const VkDynamicState dynamic_state = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dynamic_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = dynamic_clamp ? 1 : 0,
      .pDynamicStates = &dynamic_state,
   };
   const VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
   };
   /* The rasterization state belongs to the pre-rasterization shaders. */
   const VkGraphicsPipelineLibraryCreateInfoEXT library_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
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
test_shader_objects(void)
{
   /* Without the depthClamp feature the app sets neither state. */
   begin();
   CHECK_CLIP(true, "new command buffer");

   for (unsigned clamp = 0; clamp < 2; clamp++) {
      begin();
      set_clamp(clamp);
      CHECK_CLIP(!clamp, "depthClampEnable=%u", clamp);
      set_clamp(!clamp);
      CHECK_CLIP(clamp, "depthClampEnable=%u, then %u", clamp, !clamp);
   }

   for (unsigned clip = 0; clip < 2; clip++) {
      for (unsigned clamp = 0; clamp < 2; clamp++) {
         begin();
         set_clip(clip);
         set_clamp(clamp);
         CHECK_CLIP(clip, "depthClipEnable=%u depthClampEnable=%u", clip,
                    clamp);
      }

      vk_dynamic_graphics_state_clear(&cmd.dynamic_graphics_state);
      CHECK_CLIP(true, "reset after depthClipEnable=%u", clip);
   }
}

static void
test_pipelines(void)
{
   for (unsigned clamp = 0; clamp < 2; clamp++) {
      for (unsigned dynamic = 0; dynamic < 2; dynamic++) {
         begin();
         /* The static value of a dynamic state is ignored. */
         bind_pipeline(dynamic ? !clamp : clamp, dynamic, NULL);
         if (dynamic)
            set_clamp(clamp);
         CHECK_CLIP(!clamp, "pipeline with %s depthClampEnable=%u",
                    dynamic ? "dynamic" : "static", clamp);

         for (unsigned clip = 0; clip < 2; clip++) {
            const bool clip_enable = clip;
            begin();
            bind_pipeline(dynamic ? !clamp : clamp, dynamic, &clip_enable);
            if (dynamic)
               set_clamp(clamp);
            CHECK_CLIP(clip,
                       "pipeline with %s depthClampEnable=%u "
                       "depthClipEnable=%u",
                       dynamic ? "dynamic" : "static", clamp, clip);

            bind_pipeline(clamp, false, NULL);
            CHECK_CLIP(!clamp,
                       "pipeline with depthClampEnable=%u after one with "
                       "depthClipEnable=%u",
                       clamp, clip);
         }
      }
   }
}

/* Shader objects start from the state that the last pipeline left behind. */
static void
test_shader_objects_after_pipeline(void)
{
   for (unsigned pipeline_clamp = 0; pipeline_clamp < 2; pipeline_clamp++) {
      for (unsigned clamp = 0; clamp < 2; clamp++) {
         begin();
         bind_pipeline(pipeline_clamp, false, NULL);
         set_clamp(clamp);
         CHECK_CLIP(!clamp,
                    "depthClampEnable=%u after a pipeline with "
                    "depthClampEnable=%u",
                    clamp, pipeline_clamp);

         for (unsigned clip = 0; clip < 2; clip++) {
            set_clip(clip);
            CHECK_CLIP(clip,
                       "depthClampEnable=%u depthClipEnable=%u after a "
                       "pipeline with depthClampEnable=%u",
                       clamp, clip, pipeline_clamp);
         }
      }
   }
}

int
main(void)
{
   vk_object_base_init(&device, &cmd.base, VK_OBJECT_TYPE_COMMAND_BUFFER);

   test_shader_objects();
   test_pipelines();
   test_shader_objects_after_pipeline();

   vk_object_base_finish(&cmd.base);

   if (failures != 0) {
      fprintf(stderr, "vk_graphics_state_depth_clip: %u checks failed\n",
              failures);
      return 1;
   }

   printf("vk_graphics_state_depth_clip: ok\n");
   return 0;
}
