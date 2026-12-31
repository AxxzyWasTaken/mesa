/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 * Exercises the production classifier without a Vulkan device or GPU.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hk_barrier.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define BIT(r) (1u << HK_BARRIER_SPLIT_##r)
#define FRAG   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define COLOR  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define EARLY  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
#define LATE   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
#define VERT   VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
#define CW     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
#define CR     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
#define ZW     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
#define ZR     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
#define SR     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
#define SW     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT

static unsigned tests, failures;

static void
check(const char *name, uint32_t actual, uint32_t expected)
{
   tests++;
   if (actual != expected) {
      fprintf(stderr, "%s: got 0x%x, expected 0x%x\n", name, actual, expected);
      failures++;
   }
}

static VkMemoryBarrier2
memory(VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
       VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   return (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
}

static void
test_scopes(void)
{
   const struct {
      const char *name;
      VkPipelineStageFlags2 src, dst;
      VkAccessFlags2 src_access, dst_access;
      VkDependencyFlags flags;
      uint32_t reasons;
   } cases[] = {
      {"color WAW", COLOR, COLOR, CW, CW, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"blending RAW", COLOR, COLOR, CW, CR, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"late depth to early test", LATE, EARLY, ZW, ZR,
       VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"late depth WAW", LATE, LATE, ZW, ZW, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"input reads need stored color", COLOR, FRAG, CW,
       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT,
       BIT(TEXTURE)},
      {"depth input also uses texture", LATE, FRAG, ZW,
       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT,
       BIT(TEXTURE)},
      {"feedback flag does not enable tile reads", COLOR, FRAG, CW, SR,
       VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_FEEDBACK_LOOP_BIT_EXT,
       BIT(TEXTURE)},
      {"generic shader read also uses memory", COLOR, FRAG, CW,
       VK_ACCESS_2_SHADER_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"global attachment dependency", COLOR, COLOR, CW, CR, 0,
       BIT(GLOBAL) | BIT(TEXTURE)},
      {"region execution", FRAG, FRAG, 0, 0, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"global execution", FRAG, FRAG, 0, 0, 0, BIT(GLOBAL)},
      {"native vertex execution needs fence", VERT, VERT, 0, 0, 0, BIT(VERTEX)},
      {"vertex to fragment execution", VERT, FRAG, 0, 0, 0, 0},
      {"fragment to vertex cannot share render", FRAG, VERT, 0, 0,
       VK_DEPENDENCY_BY_REGION_BIT, BIT(GLOBAL) | BIT(VERTEX)},
      {"unwritten uniform memory", VERT, FRAG, VK_ACCESS_2_UNIFORM_READ_BIT,
       VK_ACCESS_2_UNIFORM_READ_BIT, 0, 0},
      {"visibility can expose earlier attachment availability", FRAG, FRAG, SW,
       SR, VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"read-only source can relay local attachment availability", COLOR, FRAG,
       CR, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT,
       BIT(TEXTURE)},
      {"empty access source can expose available attachments", COLOR, FRAG, 0,
       SR, VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"generic write without shader stores only attachments", COLOR, COLOR,
       VK_ACCESS_2_MEMORY_WRITE_BIT, CR, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"availability-only attachment barrier", COLOR, FRAG, CW, 0,
       VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"transfer write", VK_PIPELINE_STAGE_2_COPY_BIT, FRAG,
       VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_UNIFORM_READ_BIT, 0,
       BIT(COMPUTE_TRANSFER)},
      {"compute storage write", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VERT,
       SW, VK_ACCESS_2_UNIFORM_READ_BIT, 0,
       BIT(COMPUTE_TRANSFER) | BIT(VERTEX)},
      {"top source is empty", VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, FRAG, 0,
       VK_ACCESS_2_UNIFORM_READ_BIT, 0, 0},
      {"bottom destination is empty", FRAG,
       VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0, 0, 0, 0},
      {"none scopes", 0, 0, 0, 0, 0, 0},
      {"device group flag is known", COLOR, COLOR, CW, CR,
       VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT, 0},
      {"acceleration structure read is known", VERT, FRAG, 0,
       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR, 0, 0},
      {"descriptor buffer read is known", VERT, FRAG, 0,
       VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT, 0, 0},
      {"conditional rendering stage and read are known", VERT,
       VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT, 0,
       VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT, 0, BIT(VERTEX)},
      {"fragment shading rate attachment read needs store", COLOR,
       VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, CW,
       VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR,
       VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"fragment density map read needs store", COLOR,
       VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT, CW,
       VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT,
       VK_DEPENDENCY_BY_REGION_BIT, BIT(TEXTURE)},
      {"fragment shading rate read-only scope does not split",
       VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, FRAG,
       VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR,
       VK_ACCESS_2_UNIFORM_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"fragment density map read-only scope does not split",
       VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT, FRAG,
       VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT,
       VK_ACCESS_2_UNIFORM_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT, 0},
      {"unknown stage", UINT64_C(1) << 63, VERT, 0, 0, 0,
       BIT(UNKNOWN) | BIT(VERTEX)},
      {"unknown access", VERT, FRAG, UINT64_C(1) << 63,
       VK_ACCESS_2_UNIFORM_READ_BIT, 0, BIT(UNKNOWN)},
      {"unknown destination access", VERT, FRAG, 0, UINT64_C(1) << 63, 0,
       BIT(UNKNOWN)},
   };

   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      VkMemoryBarrier2 b = memory(cases[i].src, cases[i].src_access,
                                  cases[i].dst, cases[i].dst_access);
      VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = cases[i].flags,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b,
      };
      VkImage attachment = (VkImage)(uintptr_t)1;
      struct hk_barrier_state state = {
         .attachment_count = 1,
         .attachments = &attachment,
      };
      check(cases[i].name, hk_barrier_classify(&info, &state),
            cases[i].reasons);
   }
}

static void
test_sides_and_writes(void)
{
   /* Merely opening a query/GS stream must not turn a framebuffer-local
    * barrier into a store/reload. Vertex destinations must still split. */
   for (unsigned sides = 0; sides < 4; ++sides) {
      VkImage attachment = (VkImage)(uintptr_t)1;
      struct hk_barrier_state state = {
         .attachment_count = 1,
         .attachments = &attachment,
         .pre_graphics = (sides & 1) != 0,
         .post_graphics = (sides & 2) != 0,
      };
      VkMemoryBarrier2 b = memory(COLOR, CW, COLOR, CR);
      VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b,
      };
      check("local attachment with side streams",
            hk_barrier_classify(&info, &state), 0);
      b = memory(FRAG, 0, FRAG, 0);
      check("local execution with side streams",
            hk_barrier_classify(&info, &state), 0);
      b = memory(VERT, 0, FRAG, 0);
      check("software vertex already precedes fragments",
            hk_barrier_classify(&info, &state), 0);
      b = memory(VERT, 0, VERT, 0);
      check("software vertex destination", hk_barrier_classify(&info, &state),
            BIT(VERTEX) | (sides ? BIT(SIDE_STREAM) : 0));
      state.attachment_count = 0;
      b = memory(FRAG, SW, FRAG, SR);
      check("side streams may write storage",
            hk_barrier_classify(&info, &state), sides ? BIT(SHADER) : 0);
      state.shader_writes = true;
      check("storage memory is not ordered by region",
            hk_barrier_classify(&info, &state), BIT(SHADER));
   }

   VkImage attachment = (VkImage)(uintptr_t)1;
   struct hk_barrier_state state = {
      .tilebuffer_spilled = true,
      .attachment_count = 1,
      .attachments = &attachment,
   };
   VkMemoryBarrier2 b = memory(COLOR, CW, COLOR, CR);
   VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   check("spilled attachment cannot use tile proof",
         hk_barrier_classify(&info, &state), BIT(TEXTURE));
   state = (struct hk_barrier_state){.attachments_alias = true};
   check("aliased attachment cannot use tile proof",
         hk_barrier_classify(&info, &state), BIT(TEXTURE));
   state = (struct hk_barrier_state){.shader_writes = true};
   b = memory(VERT, SW, FRAG, SR);
   check("earlier physical stream's shader stores remain relevant",
         hk_barrier_classify(&info, &state), BIT(SHADER));
   b = memory(FRAG, VK_ACCESS_2_SHADER_READ_BIT, FRAG, SR);
   check("visibility-only operation after earlier shader availability",
         hk_barrier_classify(&info, &state), BIT(SHADER));
   b.srcAccessMask = 0;
   check("empty access source still needs shader visibility",
         hk_barrier_classify(&info, &state), BIT(SHADER));
   state.shader_writes = false;
   check("no attachments or shader writes to publish",
         hk_barrier_classify(&info, &state), 0);

   state = (struct hk_barrier_state){
      .attachment_count = 1,
      .attachments = &attachment,
   };
   b = memory(COLOR, CW, COLOR, CR);
   check("availability chain begins in tile memory",
         hk_barrier_classify(&info, &state), 0);
   b = memory(COLOR, CR, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("availability chain ends with a texture-visible store",
         hk_barrier_classify(&info, &state), BIT(TEXTURE));
}

static void
test_read_only_attachments(void)
{
   const struct {
      const char *name;
      VkImageLayout layout;
      bool depth_writes, stencil_writes;
   } layouts[] = {
      {"generic read-only", VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, false, false},
      {"depth/stencil read-only",
       VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, false, false},
      {"depth read-only", VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, false, true},
      {"stencil read-only", VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL, true,
       false},
      {"depth RO stencil RW",
       VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, false, true},
      {"depth RW stencil RO",
       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, true, false},
      {"general", VK_IMAGE_LAYOUT_GENERAL, true, true},
      {"attachment", VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, true, true},
      {"feedback", VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, true,
       true},
      {"unknown", VK_IMAGE_LAYOUT_MAX_ENUM, true, true},
   };
   for (unsigned i = 0; i < sizeof(layouts) / sizeof(layouts[0]); ++i) {
      char label[128];
      snprintf(label, sizeof(label), "%s depth", layouts[i].name);
      check(label,
            hk_barrier_attachment_may_write(
               layouts[i].layout, VK_IMAGE_ASPECT_DEPTH_BIT,
               VK_ATTACHMENT_LOAD_OP_LOAD, VK_RESOLVE_MODE_NONE),
            layouts[i].depth_writes);
      snprintf(label, sizeof(label), "%s stencil", layouts[i].name);
      check(label,
            hk_barrier_attachment_may_write(
               layouts[i].layout, VK_IMAGE_ASPECT_STENCIL_BIT,
               VK_ATTACHMENT_LOAD_OP_LOAD, VK_RESOLVE_MODE_NONE),
            layouts[i].stencil_writes);
      snprintf(label, sizeof(label), "%s depth load_op_none", layouts[i].name);
      check(label,
            hk_barrier_attachment_may_write(
               layouts[i].layout, VK_IMAGE_ASPECT_DEPTH_BIT,
               VK_ATTACHMENT_LOAD_OP_NONE, VK_RESOLVE_MODE_NONE),
            layouts[i].depth_writes);
      snprintf(label, sizeof(label), "%s stencil load_op_none",
               layouts[i].name);
      check(label,
            hk_barrier_attachment_may_write(
               layouts[i].layout, VK_IMAGE_ASPECT_STENCIL_BIT,
               VK_ATTACHMENT_LOAD_OP_NONE, VK_RESOLVE_MODE_NONE),
            layouts[i].stencil_writes);
      check("clear is not an unwritten attachment",
            hk_barrier_attachment_may_write(
               layouts[i].layout, VK_IMAGE_ASPECT_DEPTH_BIT,
               VK_ATTACHMENT_LOAD_OP_CLEAR, VK_RESOLVE_MODE_NONE),
            1);
   }
   check("non-load remains conservative",
         hk_barrier_attachment_may_write(
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_IMAGE_ASPECT_DEPTH_BIT, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            VK_RESOLVE_MODE_NONE),
         1);
   check("color is not inferred read-only",
         hk_barrier_attachment_may_write(
            VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_ATTACHMENT_LOAD_OP_LOAD, VK_RESOLVE_MODE_NONE),
         1);
   check("color with load_op_none is not inferred read-only",
         hk_barrier_attachment_may_write(
            VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_ATTACHMENT_LOAD_OP_NONE, VK_RESOLVE_MODE_NONE),
         1);

   check("read-only resolve remains conservative",
         hk_barrier_attachment_may_write(
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_IMAGE_ASPECT_DEPTH_BIT, VK_ATTACHMENT_LOAD_OP_LOAD,
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT),
         1);
   check("read-only resolve with load_op_none remains conservative",
         hk_barrier_attachment_may_write(
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_IMAGE_ASPECT_DEPTH_BIT, VK_ATTACHMENT_LOAD_OP_NONE,
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT),
         1);

   VkImage image = (VkImage)(uintptr_t)1;
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = EARLY,
      .srcAccessMask = ZR,
      .dstStageMask = FRAG,
      .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
      .image = image,
      .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
   };
   VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   struct hk_barrier_state state = {.attachments = &image};
   state.attachment_count = hk_barrier_attachment_may_write(
      b.oldLayout, VK_IMAGE_ASPECT_DEPTH_BIT, VK_ATTACHMENT_LOAD_OP_LOAD,
      VK_RESOLVE_MODE_NONE);
   check("loaded read-only depth can stay texture-backed without a store",
         hk_barrier_classify(&info, &state), 0);
   state.shader_writes = true;
   check("read-only attachment does not hide shader writes",
         hk_barrier_classify(&info, &state), BIT(SHADER));
   state.shader_writes = false;
   b.oldLayout = b.newLayout =
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
   state.attachment_count = hk_barrier_attachment_may_write(
      b.oldLayout, VK_IMAGE_ASPECT_STENCIL_BIT, VK_ATTACHMENT_LOAD_OP_LOAD,
      VK_RESOLVE_MODE_NONE);
   check("writable stencil keeps whole-image dependency conservative",
         hk_barrier_classify(&info, &state), BIT(TEXTURE));
}

static void
test_resources_and_fallbacks(void)
{
   check("ordinary optimal attachment admits disjoint proof",
         hk_barrier_image_may_alias(0, VK_IMAGE_TILING_OPTIMAL, 0), 0);
   check("explicit alias flag",
         hk_barrier_image_may_alias(VK_IMAGE_CREATE_ALIAS_BIT,
                                    VK_IMAGE_TILING_OPTIMAL, 0),
         1);
   check("sparse alias possibility",
         hk_barrier_image_may_alias(VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
                                    VK_IMAGE_TILING_OPTIMAL, 0),
         1);
   check("linear alias does not need ALIAS flag",
         hk_barrier_image_may_alias(0, VK_IMAGE_TILING_LINEAR, 0), 1);
   check(
      "modifier may be linear",
      hk_barrier_image_may_alias(0, VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, 0),
      1);
   check(
      "external memory implies alias",
      hk_barrier_image_may_alias(0, VK_IMAGE_TILING_OPTIMAL,
                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT),
      1);

   VkImage attachment = (VkImage)(uintptr_t)1;
   struct hk_barrier_state state = {
      .attachment_count = 1,
      .attachments = &attachment,
   };
   VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = COLOR,
      .srcAccessMask = CW,
      .dstStageMask = FRAG,
      .dstAccessMask = SR,
      .image = attachment,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image,
   };
   check("same image texture feedback", hk_barrier_classify(&info, &state),
         BIT(TEXTURE));
   image.image = (VkImage)(uintptr_t)2;
   check("unrelated image is unwritten", hk_barrier_classify(&info, &state), 0);
   state.attachments_alias = true;
   check("alias/sparse attachment disables disjoint proof",
         hk_barrier_classify(&info, &state), BIT(TEXTURE));
   state.attachments_alias = false;
   image.srcStageMask = FRAG;
   image.srcAccessMask = SW;
   state.shader_writes = true;
   check("arbitrary image may have storage writes",
         hk_barrier_classify(&info, &state), BIT(SHADER));
   state.shader_writes = false;
   image.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("layout transition needs boundary", hk_barrier_classify(&info, &state),
         BIT(LAYOUT));
   image.oldLayout = image.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("equal UNDEFINED is not a transition",
         hk_barrier_classify(&info, &state), 0);
   image.dstQueueFamilyIndex = 0;
   check("ownership transfer", hk_barrier_classify(&info, &state),
         BIT(OWNERSHIP));
   image.pNext = &info;
   check("unknown image extension retains ownership cause",
         hk_barrier_classify(&info, &state), BIT(OWNERSHIP) | BIT(UNKNOWN));

   VkBufferMemoryBarrier2 buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VERT,
      .srcAccessMask = SW,
      .dstStageMask = FRAG,
      .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   info.imageMemoryBarrierCount = 0;
   info.bufferMemoryBarrierCount = 1;
   info.pBufferMemoryBarriers = &buffer;
   check("buffer unwritten by read-only shaders",
         hk_barrier_classify(&info, &state), 0);
   state.shader_writes = true;
   check("buffer shader writes", hk_barrier_classify(&info, &state),
         BIT(SHADER));
   state.shader_writes = false;
   buffer.dstQueueFamilyIndex = 0;
   check("buffer ownership", hk_barrier_classify(&info, &state),
         BIT(OWNERSHIP));
   buffer.pNext = &info;
   check("buffer unknown extension", hk_barrier_classify(&info, &state),
         BIT(OWNERSHIP) | BIT(UNKNOWN));

   info = (VkDependencyInfo){.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
   check("empty dependency", hk_barrier_classify(&info, &state), 0);
   info.dependencyFlags = 1u << 31;
   check("unknown dependency flag", hk_barrier_classify(&info, &state),
         BIT(UNKNOWN));
   info.dependencyFlags = 0;
   info.pNext = &image;
   check("unknown dependency extension", hk_barrier_classify(&info, &state),
         BIT(UNKNOWN));

   VkMemoryBarrier2 barriers[] = {
      memory(COLOR, CW, COLOR, CR),
      memory(COLOR, CW, FRAG, SR),
      memory(FRAG, SW, FRAG, SR),
   };
   info = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 3,
      .pMemoryBarriers = barriers,
   };
   state.shader_writes = true;
   check("mixed barriers retain every cause",
         hk_barrier_classify(&info, &state), BIT(TEXTURE) | BIT(SHADER));
   barriers[0] = memory(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, 0,
                        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, 0);
   info.memoryBarrierCount = 1;
   check("ALL_GRAPHICS includes fragment-to-vertex",
         hk_barrier_classify(&info, &state), BIT(GLOBAL) | BIT(VERTEX));
   barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   check("ALL_COMMANDS conservatively expands",
         hk_barrier_classify(&info, &state),
         BIT(GLOBAL) | BIT(COMPUTE_TRANSFER) | BIT(VERTEX));
   barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   check("bottom source is ALL_COMMANDS", hk_barrier_classify(&info, &state),
         BIT(GLOBAL) | BIT(COMPUTE_TRANSFER) | BIT(VERTEX));
   barriers[0] = memory(VERT, 0, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
   check("top destination is ALL_COMMANDS", hk_barrier_classify(&info, &state),
         BIT(COMPUTE_TRANSFER) | BIT(VERTEX));
   barriers[0] = memory(VERT, 0, FRAG, 0);
   barriers[0].pNext = &image;
   check("memory access extension is not silently ignored",
         hk_barrier_classify(&info, &state), BIT(UNKNOWN));

   for (unsigned r = 0; r < HK_BARRIER_SPLIT_COUNT; ++r)
      check("every split reason has a name",
            hk_barrier_split_reason_name(r) != NULL, 1);
}

static void
test_local_read(void)
{
   VkImage color_img = (VkImage)(uintptr_t)10;
   VkImage depth_img = (VkImage)(uintptr_t)11;
   VkImage atts[2] = {color_img, depth_img};

   struct hk_barrier_state color_only = {
      .color_input_local_read = true,
      .depth_stencil_writes = false,
      .color_attachment_count = 1,
      .attachment_count = 1,
      .attachments = atts,
   };
   struct hk_barrier_state color_and_ds = {
      .color_input_local_read = true,
      .depth_stencil_writes = true,
      .color_attachment_count = 1,
      .attachment_count = 2,
      .attachments = atts,
   };

   VkMemoryBarrier2 b =
      memory(COLOR, CW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };

   check("local_read color CW -> input read kept",
         hk_barrier_classify(&info, &color_only), 0);
   check("local_read color CW -> input read kept even with writable D/S",
         hk_barrier_classify(&info, &color_and_ds), 0);

   b = memory(COLOR, CW, FRAG,
              VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | CR);
   check("local_read color CW -> input read + CR kept",
         hk_barrier_classify(&info, &color_and_ds), 0);

   /* Non-BY_REGION still splits globally + texture. */
   info.dependencyFlags = 0;
   b = memory(COLOR, CW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read without BY_REGION splits",
         hk_barrier_classify(&info, &color_only), BIT(GLOBAL) | BIT(TEXTURE));
   info.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

   /* Depth/stencil write -> input read must split. */
   b = memory(LATE, ZW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read depth ZW -> input read splits",
         hk_barrier_classify(&info, &color_and_ds), BIT(TEXTURE));
   b = memory(LATE, 0, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read depth stage -> input read splits when D/S writable",
         hk_barrier_classify(&info, &color_and_ds), BIT(TEXTURE));
   b = memory(COLOR, VK_ACCESS_2_MEMORY_WRITE_BIT, FRAG,
              VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read MEMORY_WRITE splits when D/S writable",
         hk_barrier_classify(&info, &color_and_ds), BIT(TEXTURE));
   check("local_read MEMORY_WRITE kept when color-only",
         hk_barrier_classify(&info, &color_only), 0);

   /* Availability chain: CW -> CR then CR -> input read stays in tile. */
   b = memory(COLOR, CR, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read availability chain CR -> input read kept",
         hk_barrier_classify(&info, &color_and_ds), 0);

   /* Sampled / generic shader reads still split. */
   b = memory(COLOR, CW, FRAG, SR);
   check("local_read sampled read still splits",
         hk_barrier_classify(&info, &color_only), BIT(TEXTURE));
   b = memory(COLOR, CW, FRAG, VK_ACCESS_2_SHADER_READ_BIT);
   check("local_read generic shader read still splits",
         hk_barrier_classify(&info, &color_only), BIT(TEXTURE));

   /* Tilebuffer spill and aliasing disable local_read. */
   struct hk_barrier_state spilled = color_only;
   spilled.tilebuffer_spilled = true;
   b = memory(COLOR, CW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   check("local_read spilled splits",
         hk_barrier_classify(&info, &spilled), BIT(TEXTURE));
   struct hk_barrier_state aliased = color_only;
   aliased.attachments_alias = true;
   check("local_read aliased splits",
         hk_barrier_classify(&info, &aliased), BIT(TEXTURE));

   /* Image barriers: color attachment kept, D/S attachment splits. */
   VkImageMemoryBarrier2 img = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = COLOR,
      .srcAccessMask = CW,
      .dstStageMask = FRAG,
      .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
      .image = color_img,
      .oldLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      .newLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      .subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   info.memoryBarrierCount = 0;
   info.imageMemoryBarrierCount = 1;
   info.pImageMemoryBarriers = &img;
   check("local_read color image barrier kept",
         hk_barrier_classify(&info, &color_and_ds), 0);
   img.image = depth_img;
   img.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   check("local_read depth image barrier splits",
         hk_barrier_classify(&info, &color_and_ds), BIT(TEXTURE));

   /* used_local_read is set ONLY when the local-read rule actually kept the
    * barrier (reasons == 0 and a written color attachment was admitted via
    * color_input_local_read). */
   bool used_lr = false;
   info.imageMemoryBarrierCount = 0;
   info.memoryBarrierCount = 1;
   b = memory(COLOR, CW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   info.pMemoryBarriers = &b;
   check("used_local_read: kept color CW -> input read returns 0",
         hk_barrier_classify_ex(&info, &color_only, &used_lr), 0);
   check("used_local_read: kept color CW -> input read sets flag", used_lr, 1);

   /* Kept barrier without INPUT_ATTACHMENT_READ must NOT set used_local_read. */
   b = memory(COLOR, CW, COLOR, CR);
   used_lr = true;
   check("used_local_read: color CW -> CR returns 0",
         hk_barrier_classify_ex(&info, &color_only, &used_lr), 0);
   check("used_local_read: color CW -> CR clears flag", used_lr, 0);

   /* Split barrier with INPUT_ATTACHMENT_READ must NOT set used_local_read. */
   b = memory(LATE, ZW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   used_lr = true;
   check("used_local_read: depth ZW -> input read splits",
         hk_barrier_classify_ex(&info, &color_and_ds, &used_lr), BIT(TEXTURE));
   check("used_local_read: split barrier clears flag", used_lr, 0);

   /* Kept barrier with INPUT_ATTACHMENT_READ when color_input_local_read is
    * false and no attachment writes exist must NOT set used_local_read. */
   struct hk_barrier_state no_writes = {
      .color_input_local_read = false,
      .attachment_count = 0,
   };
   b = memory(COLOR, 0, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   used_lr = true;
   check("used_local_read: no writable attachments keeps barrier",
         hk_barrier_classify_ex(&info, &no_writes, &used_lr), 0);
   check("used_local_read: no writable attachments clears flag", used_lr, 0);

   /* Image barrier on an unrelated image with INPUT_ATTACHMENT_READ must NOT
    * set used_local_read even when color_input_local_read is true. */
   img.image = (VkImage)(uintptr_t)99;
   img.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
   info.memoryBarrierCount = 0;
   info.imageMemoryBarrierCount = 1;
   info.pImageMemoryBarriers = &img;
   used_lr = true;
   check("used_local_read: unrelated image barrier returns 0",
         hk_barrier_classify_ex(&info, &color_only, &used_lr), 0);
   check("used_local_read: unrelated image barrier clears flag", used_lr, 0);

   /* Deferred draw-time fallback split transition:
    * - A kept local-read barrier arms kept_local_read_barrier.
    * - Non-input-attachment draws, meta draws, and on-chip local-read draws
    *   keep the pass open.
    * - The first texture-path input-attachment draw (e.g. depth input after a
    *   memory barrier, different view of the same image, or constant-sample
    *   MSAA read) triggers the deferred split and clears the armed flag.
    * - An unrelated kept barrier never arms the flag, so a subsequent
    *   texture-path input-attachment draw does not split needlessly. */
   info.imageMemoryBarrierCount = 0;
   info.memoryBarrierCount = 1;
   b = memory(COLOR, CW, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   info.pMemoryBarriers = &b;
   bool kept_local_read_barrier = false;
   used_lr = false;
   if (hk_barrier_classify_ex(&info, &color_only, &used_lr) == 0 && used_lr)
      kept_local_read_barrier = true;
   check("deferred split: barrier arms kept_local_read_barrier",
         kept_local_read_barrier, 1);
   check("deferred split: draw without input attachments keeps pass",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                false, false, false),
         0);
   check("deferred split: on-chip local_read draw keeps pass",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                false, true, true),
         0);
   check("deferred split: meta draw keeps pass",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                true, true, false),
         0);
   check("deferred split: texture-path input-attachment draw splits",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                false, true, false),
         1);
   /* Ending graphics clears kept_local_read_barrier. */
   kept_local_read_barrier = false;
   check("deferred split: after split, subsequent fallback draw does not split",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                false, true, false),
         0);

   /* Unrelated kept barrier with INPUT_ATTACHMENT_READ does not arm a split. */
   b = memory(COLOR, 0, FRAG, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
   used_lr = false;
   if (hk_barrier_classify_ex(&info, &no_writes, &used_lr) == 0 && used_lr)
      kept_local_read_barrier = true;
   check("deferred split: unrelated barrier does not arm split",
         hk_barrier_local_read_draw_needs_split(kept_local_read_barrier, false,
                                                false, true, false),
         0);

   /* What the pass cleared at its start needs no barrier. */
   check("tile clear: texture-path input-attachment draw splits",
         hk_barrier_local_read_draw_needs_split(false, true, false, true,
                                                false),
         1);
   check("tile clear: on-chip local_read draw keeps pass",
         hk_barrier_local_read_draw_needs_split(false, true, false, true, true),
         0);
   check("tile clear: meta draw keeps pass",
         hk_barrier_local_read_draw_needs_split(false, true, true, true, false),
         0);
}

/* Which attachments of the pass a fragment shader may read. */
static void
test_input_attachment_may_read(void)
{
   check("input read: mapped index the shader reads",
         hk_input_attachment_may_read(true, 1, 0x2), 1);
   check("input read: mapped index the shader does not read",
         hk_input_attachment_may_read(true, 0, 0x2), 0);
   check("input read: index beyond the mask",
         hk_input_attachment_may_read(true, 0xfe, 0x2), 0);
   check("input read: reads not known",
         hk_input_attachment_may_read(true, 3, 0), 1);
   check("input read: not mapped",
         hk_input_attachment_may_read(false, 0xff, 0), 0);

   check("input reads: all of them in the map",
         hk_input_attachment_known_reads(0x3, 0x7), 0x3);
   /* An attachment that is listed as 1 and 2 is only in the map as 2. */
   check("input reads: one that isn't in the map",
         hk_input_attachment_known_reads(0x2, 0x5), 0);
   check("input reads: not known",
         hk_input_attachment_known_reads(0, 0x7), 0);
}

/* Which draws read their own depth/stencil attachment through the
 * input-attachment map (hk_select_fbl_fs() then draws the zs_self_dep twin). */
static void
test_local_read_zs_loop(void)
{
   /* The emulate_msrtss read pass: colours 0..2 and depth/stencil at index 3,
    * read by a shader whose local read was prepared for indices 0..3. */
   check("zs loop: mapped depth index the shader reads",
         hk_local_read_zs_aspect_read(true, true, 3, 0xf), 1);
   /* Its _no_ds_read variant maps depth to 3 but reads only colours. */
   check("zs loop: mapped depth index the shader does not read",
         hk_local_read_zs_aspect_read(true, true, 3, 0x7), 0);
   check("zs loop: highest index of the mask",
         hk_local_read_zs_aspect_read(true, true, 7, 0x80), 1);
   /* A prepared shader reads no input attachment without an index, so the
    * default depth/stencil mapping (an index beyond the mask) is not read. */
   check("zs loop: unindexed mapping, prepared shader",
         hk_local_read_zs_aspect_read(true, true, 0xfe, 0xff), 0);
   /* Without a prepared mask the shader may read any input attachment. */
   check("zs loop: unindexed mapping, unknown reads",
         hk_local_read_zs_aspect_read(true, true, 0xfe, 0), 1);
   check("zs loop: indexed mapping, unknown reads",
         hk_local_read_zs_aspect_read(true, true, 3, 0), 1);
   /* A render pass maps depth/stencil only when the subpass also reads it. */
   check("zs loop: aspect not mapped",
         hk_local_read_zs_aspect_read(true, false, 3, 0), 0);
   check("zs loop: aspect not in the pass",
         hk_local_read_zs_aspect_read(false, true, 3, 0xf), 0);

   /* Duplicate subpass input attachments: depth/stencil listed at 0 and 1
    * (mask 0x3) must still trigger when the shader reads index 0, while a
    * shader reading only an unrelated earlier-subpass input (index 0 when
    * depth is at 1 and 2, mask 0x6) keeps early depth/stencil. */
   check("zs loop mask: duplicate indices 0 and 1, shader reads 0",
         hk_local_read_zs_aspect_read_mask(true, true, 0x3, 0x1), 1);
   check("zs loop mask: duplicate indices 0 and 1, shader reads 1",
         hk_local_read_zs_aspect_read_mask(true, true, 0x3, 0x2), 1);
   check("zs loop mask: depth at 1 and 2, shader reads unrelated input 0",
         hk_local_read_zs_aspect_read_mask(true, true, 0x6, 0x1), 0);
   /* Depth listed at 0 and 8 (ial->depth_att == 8, mapped == true, mask 0x1):
    * reading 0 or unknown reads must trigger; reading unrelated 2 must not. */
   check("zs loop mask: duplicate at 0 and >=8, shader reads 0",
         hk_local_read_zs_aspect_read_mask(true, true, 0x1, 0x1), 1);
   check("zs loop mask: duplicate at 0 and >=8, unknown reads",
         hk_local_read_zs_aspect_read_mask(true, true, 0x1, 0), 1);
   check("zs loop mask: duplicate at 0 and >=8, shader reads unrelated 2",
         hk_local_read_zs_aspect_read_mask(true, true, 0x1, 0x4), 0);
   /* Separate depth/stencil input aspects (e.g. input 0 depth-only, input 1
    * stencil-only): writable stencil does not trigger on a depth-only read. */
   check("zs loop mask: stencil at 1 only, shader reads depth-only input 0",
         hk_local_read_zs_aspect_read_mask(true, true, 0x2, 0x1), 0);
   check("zs loop mask: mapped false or inactive never triggers",
         hk_local_read_zs_aspect_read_mask(true, false, 0x3, 0x1), 0);
   check("zs loop mask: inactive aspect never triggers",
         hk_local_read_zs_aspect_read_mask(false, true, 0x3, 0x1), 0);
}


static void
test_pure_compute_ssbo(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 srw =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = sw,
      .dstStageMask = cs,
      .dstAccessMask = srw,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   check("pure_ssbo: compute memory barrier admitted",
         hk_dependency_is_pure_compute_ssbo(&dep), 1);

   mb.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
   check("pure_ssbo: memory barrier with NONE srcStage rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
   mb.srcStageMask = cs;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
   check("pure_ssbo: memory barrier with NONE dstStage rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
   mb.dstStageMask = cs;
   mb.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
   check("pure_ssbo: uniform read access rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
   mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   check("pure_ssbo: sampled read access rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
   mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("pure_ssbo: broad MEMORY_READ rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   VkBufferMemoryBarrier2 bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   dep = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb,
   };
   check("pure_ssbo: local buffer barrier (IGNORED) admitted",
         hk_dependency_is_pure_compute_ssbo(&dep), 1);

   bb.srcQueueFamilyIndex = 0;
   bb.dstQueueFamilyIndex = 0;
   check("pure_ssbo: local buffer barrier (same queue) admitted",
         hk_dependency_is_pure_compute_ssbo(&dep), 1);

   /* Ownership release to VK_QUEUE_FAMILY_EXTERNAL (dstScope NONE). */
   bb.srcQueueFamilyIndex = 0;
   bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   bb.srcStageMask = cs;
   bb.srcAccessMask = sw;
   bb.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
   bb.dstAccessMask = VK_ACCESS_2_NONE;
   check("pure_ssbo: ownership release to EXTERNAL rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   /* Ownership acquire from VK_QUEUE_FAMILY_EXTERNAL (srcScope NONE). */
   bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   bb.dstQueueFamilyIndex = 0;
   bb.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
   bb.srcAccessMask = VK_ACCESS_2_NONE;
   bb.dstStageMask = cs;
   bb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   check("pure_ssbo: ownership acquire from EXTERNAL rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   /* Cross-queue transfer even with COMPUTE on both scopes. */
   bb.srcQueueFamilyIndex = 0;
   bb.dstQueueFamilyIndex = 1;
   bb.srcStageMask = cs;
   bb.srcAccessMask = sw;
   bb.dstStageMask = cs;
   bb.dstAccessMask = srw;
   check("pure_ssbo: cross-queue buffer transfer rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   /* EXTERNAL == EXTERNAL or FOREIGN == FOREIGN rejected. */
   bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   check("pure_ssbo: EXTERNAL queue family rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
   bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
   check("pure_ssbo: FOREIGN queue family rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   /* Image barrier alongside pure buffer barrier rejected. */
   bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
   bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = sw,
      .dstStageMask = cs,
      .dstAccessMask = srw,
   };
   dep.imageMemoryBarrierCount = 1;
   dep.pImageMemoryBarriers = &ib;
   check("pure_ssbo: image barrier present rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
}

static void
check_reason_name_oob(void)
{
   const char *at_count = hk_barrier_split_reason_name(HK_BARRIER_SPLIT_COUNT);
   check("reason_name: HK_BARRIER_SPLIT_COUNT returns unknown",
         at_count && strcmp(at_count, "unknown") == 0, 1);

   const char *neg1 =
      hk_barrier_split_reason_name((enum hk_barrier_split_reason)-1);
   check("reason_name: -1 returns unknown",
         neg1 && strcmp(neg1, "unknown") == 0, 1);

   const char *neg_far =
      hk_barrier_split_reason_name((enum hk_barrier_split_reason)-100000000);
   check("reason_name: far negative returns unknown",
         neg_far && strcmp(neg_far, "unknown") == 0, 1);
}

static void
check_external_access(void)
{
   struct hk_barrier_state ro = {0};
   const VkAccessFlags2 external_bits[] = {
      VK_ACCESS_2_TRANSFER_READ_BIT,
      VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_ACCESS_2_HOST_READ_BIT,
      VK_ACCESS_2_HOST_WRITE_BIT,
   };

   for (unsigned i = 0; i < sizeof(external_bits) / sizeof(external_bits[0]); ++i) {
      VkMemoryBarrier2 mb =
         memory(FRAG, 0, VK_PIPELINE_STAGE_2_NONE, external_bits[i]);
      VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      check("external dst_access forces COMPUTE_TRANSFER split",
            hk_barrier_classify(&info, &ro), BIT(COMPUTE_TRANSFER));

      mb = memory(VK_PIPELINE_STAGE_2_NONE, external_bits[i], FRAG, 0);
      check("external src_access forces COMPUTE_TRANSFER split",
            hk_barrier_classify(&info, &ro), BIT(COMPUTE_TRANSFER));
   }
}

static void
check_external_queue_family(void)
{
   struct hk_barrier_state ro = {0};
   const uint32_t qfs[] = {
      VK_QUEUE_FAMILY_EXTERNAL,
      VK_QUEUE_FAMILY_FOREIGN_EXT,
   };

   for (unsigned i = 0; i < sizeof(qfs) / sizeof(qfs[0]); ++i) {
      VkBufferMemoryBarrier2 bb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = FRAG,
         .dstStageMask = FRAG,
         .srcQueueFamilyIndex = qfs[i],
         .dstQueueFamilyIndex = qfs[i],
      };
      VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb,
      };
      check("external/foreign same-qf buffer barrier sets OWNERSHIP",
            hk_barrier_classify(&info, &ro), BIT(OWNERSHIP));

      VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = FRAG,
         .dstStageMask = FRAG,
         .image = (VkImage)(uintptr_t)42,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = qfs[i],
         .dstQueueFamilyIndex = qfs[i],
      };
      info.bufferMemoryBarrierCount = 0;
      info.pBufferMemoryBarriers = NULL;
      info.imageMemoryBarrierCount = 1;
      info.pImageMemoryBarriers = &ib;
      check("external/foreign same-qf image barrier sets OWNERSHIP",
            hk_barrier_classify(&info, &ro), BIT(OWNERSHIP));
   }
}

static void
check_classify_null_args(void)
{
   struct hk_barrier_state ro = {0};
   VkDependencyInfo empty = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   bool used_lr = true;
   check("classify(NULL, state) fails closed with UNKNOWN",
         hk_barrier_classify_ex(NULL, &ro, &used_lr), BIT(UNKNOWN));
   check("classify(NULL, state) clears used_local_read", used_lr, 0);

   used_lr = true;
   check("classify(info, NULL) fails closed with UNKNOWN",
         hk_barrier_classify_ex(&empty, NULL, &used_lr), BIT(UNKNOWN));
   check("classify(info, NULL) clears used_local_read", used_lr, 0);
}

static void
check_classify_null_arrays(void)
{
   struct hk_barrier_state ro = {0};
   VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = NULL,
   };
   check("classify NULL pMemoryBarriers fails closed with UNKNOWN",
         hk_barrier_classify(&info, &ro), BIT(UNKNOWN));

   info = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = NULL,
   };
   check("classify NULL pBufferMemoryBarriers fails closed with UNKNOWN",
         hk_barrier_classify(&info, &ro), BIT(UNKNOWN));

   info = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = NULL,
   };
   check("classify NULL pImageMemoryBarriers fails closed with UNKNOWN",
         hk_barrier_classify(&info, &ro), BIT(UNKNOWN));

   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = FRAG,
      .dstStageMask = FRAG,
      .image = (VkImage)(uintptr_t)42,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   struct hk_barrier_state missing_atts = {
      .attachment_count = 1,
      .attachments = NULL,
   };
   info = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };
   check("classify NULL state->attachments fails closed with UNKNOWN",
         (hk_barrier_classify(&info, &missing_atts) & BIT(UNKNOWN)) != 0, 1);

   ib.image = VK_NULL_HANDLE;
   VkImage att = VK_NULL_HANDLE;
   struct hk_barrier_state null_slot = {
      .attachment_count = 1,
      .attachments = &att,
   };
   check("classify VK_NULL_HANDLE image barrier fails closed with UNKNOWN",
         (hk_barrier_classify(&info, &null_slot) & BIT(UNKNOWN)) != 0, 1);
}

static void
check_pure_ssbo_flags(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   VkDependencyInfo by_region_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   check("pure_ssbo: BY_REGION_BIT accepted",
         hk_dependency_is_pure_compute_ssbo(&by_region_dep), 1);

   const VkDependencyFlags bad_flags[] = {
      VK_DEPENDENCY_DEVICE_GROUP_BIT,
      VK_DEPENDENCY_FEEDBACK_LOOP_BIT_EXT,
      VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT,
      1u << 31,
   };

   for (unsigned i = 0; i < sizeof(bad_flags) / sizeof(bad_flags[0]); ++i) {
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = bad_flags[i],
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      check("pure_ssbo: non-region dependencyFlags rejected",
            hk_dependency_is_pure_compute_ssbo(&dep), 0);
   }
}

static void
check_pure_ssbo_null_arrays(void)
{
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = NULL,
   };
   check("pure_ssbo: NULL pMemoryBarriers rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);

   dep = (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = NULL,
   };
   check("pure_ssbo: NULL pBufferMemoryBarriers rejected",
         hk_dependency_is_pure_compute_ssbo(&dep), 0);
}

static void
test_compute_stream_ssbo(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 cs_gfx =
      cs | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   check("compute_stream_ssbo: compute-only SSBO barrier admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.srcStageMask = cs_gfx;
   mb.dstStageMask = cs_gfx;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   mb.dstAccessMask =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   check("compute_stream_ssbo: compute + graphics shader stages admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   check("compute_stream_ssbo: broad SHADER_READ admitted (deferred image flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   check("compute_stream_ssbo: broad SHADER_WRITE admitted (deferred image flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);
   mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

   mb.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
   check("compute_stream_ssbo: UNIFORM_READ admitted (G17P CProg+UBO coherent)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   check("compute_stream_ssbo: SHADER_SAMPLED_READ admitted (deferred image flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.srcStageMask = cs | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                     VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                     VK_PIPELINE_STAGE_2_COPY_BIT |
                     VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                     VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
   mb.dstStageMask = mb.srcStageMask;
   mb.srcAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_2_TRANSFER_READ_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
   mb.dstAccessMask = mb.srcAccessMask | VK_ACCESS_2_INDEX_READ_BIT |
                      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                      VK_ACCESS_2_UNIFORM_READ_BIT;
   check("compute_stream_ssbo: D3D12-style compute+indirect+copy+gfx+RT+AS barrier admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.srcStageMask = cs_gfx;
   mb.dstStageMask = cs_gfx;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   check("compute_stream_ssbo: INDIRECT_COMMAND_READ admitted (deferred flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   check("compute_stream_ssbo: TRANSFER_READ admitted (deferred flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   mb.dstStageMask = cs | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   check("compute_stream_ssbo: DRAW_INDIRECT stage admitted (deferred flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstStageMask = cs | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   check("compute_stream_ssbo: TRANSFER stage admitted (deferred flush)",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);

   mb.dstStageMask = cs_gfx;
   mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("compute_stream_ssbo: MEMORY_READ rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   check("compute_stream_ssbo: HOST_READ rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   mb.dstStageMask = cs | VK_PIPELINE_STAGE_2_HOST_BIT;
   check("compute_stream_ssbo: HOST stage rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   check("compute_stream_ssbo: ALL_COMMANDS stage rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   mb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   check("compute_stream_ssbo: missing COMPUTE_SHADER rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   /* Ray-tracing pipelines run in the compute stream as well. */
   const VkPipelineStageFlags2 rt =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   mb.srcStageMask = rt;
   mb.dstStageMask = cs;
   check("compute_stream_ssbo: RAY_TRACING -> COMPUTE admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);
   mb.srcStageMask = cs;
   mb.dstStageMask = rt;
   check("compute_stream_ssbo: COMPUTE -> RAY_TRACING admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);
   mb.srcStageMask = rt;
   check("compute_stream_ssbo: RAY_TRACING -> RAY_TRACING admitted",
         hk_dependency_is_compute_stream_ssbo(&dep), 1);
   mb.dstAccessMask |= VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
   check("compute_stream_ssbo: SHADER_BINDING_TABLE_READ rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);
   mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   check("compute_stream_ssbo: RAY_TRACING -> FRAGMENT rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);
   mb.srcStageMask = cs_gfx;

   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   mb.dstStageMask = cs;
   dep.imageMemoryBarrierCount = 1;
   dep.pImageMemoryBarriers = &ib;
   check("compute_stream_ssbo: image barrier present rejected",
         hk_dependency_is_compute_stream_ssbo(&dep), 0);

   /* Extended compute-stream SSBO barrier classification: same-layout image
    * barriers, ALL_COMMANDS + MEMORY_WRITE, and multi-entry batched barriers. */
   const uint32_t allow_img = HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES;
   const uint32_t allow_all = HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS;
   const uint32_t allow_both = allow_img | allow_all;

   mb.srcStageMask = cs;
   mb.dstStageMask = cs;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   check("compute_stream_ssbo_ex: batched same-layout GENERAL->GENERAL image barrier admitted",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_img), 1);

   ib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   check("compute_stream_ssbo_ex: same-layout SHADER_READ_ONLY_OPTIMAL admitted",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_img), 1);

   /* Standalone same-layout compute image barrier without memory barrier. */
   VkDependencyInfo img_only = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };
   check("compute_stream_ssbo_ex: standalone same-layout compute image barrier admitted",
         hk_dependency_is_compute_stream_ssbo_ex(&img_only, allow_img), 1);

   /* Negative guards on image barriers. */
   ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("compute_stream_ssbo_ex: layout change rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);

   ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("compute_stream_ssbo_ex: UNDEFINED layout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);

   ib.oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   ib.newLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   check("compute_stream_ssbo_ex: ZERO_INITIALIZED_EXT layout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);

   ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   ib.srcQueueFamilyIndex = 0;
   ib.dstQueueFamilyIndex = 1;
   check("compute_stream_ssbo_ex: image QFOT rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
   check("compute_stream_ssbo_ex: EXTERNAL queue family image rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   ib.srcQueueFamilyIndex = 0;
   ib.dstQueueFamilyIndex = 0;

   const uint32_t allow_att_img =
      allow_both | HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES;

   ib.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   ib.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   ib.dstStageMask = cs;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   check("compute_stream_ssbo_ex: image COLOR_ATTACHMENT_WRITE rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   check("compute_stream_ssbo_ex: batched image COLOR_ATTACHMENT_WRITE admitted when flagged",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_att_img), 1);
   check("compute_stream_ssbo_ex: standalone image COLOR_ATTACHMENT_WRITE rejected even when flagged",
         hk_dependency_is_compute_stream_ssbo_ex(&img_only, allow_att_img), 0);
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("compute_stream_ssbo_ex: layout change with COLOR_ATTACHMENT_WRITE rejected even when flagged",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_att_img), 0);
   ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;

   ib.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   ib.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   check("compute_stream_ssbo_ex: image DEPTH_STENCIL_ATTACHMENT_WRITE rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   check("compute_stream_ssbo_ex: batched image DEPTH_STENCIL_ATTACHMENT_WRITE admitted when flagged",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_att_img), 1);

   ib.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("compute_stream_ssbo_ex: image TRANSFER_WRITE rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   check("compute_stream_ssbo_ex: image TRANSFER_WRITE still rejected with allow_att_img",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_att_img), 0);

   ib.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   check("compute_stream_ssbo_ex: fragment-only image SHADER_WRITE rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_both), 0);
   check("compute_stream_ssbo_ex: fragment-only image SHADER_WRITE still rejected with allow_att_img",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, allow_att_img), 0);

   /* ALL_COMMANDS + MEMORY_WRITE (without MEMORY_READ) admitted when flagged. */
   VkMemoryBarrier2 all_mw = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   ib.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   VkDependencyInfo all_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &all_mw,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };
   check("compute_stream_ssbo_ex: ALL_COMMANDS + MEMORY_WRITE + same-layout image admitted",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_both), 1);
   check("compute_stream_ssbo_ex: ALL_COMMANDS rejected when allow_all unset",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_img), 0);

   /* Multi-entry batched VkMemoryBarrier2 (graphics + compute) admitted with allow_all. */
   VkMemoryBarrier2 batched[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = cs,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = cs,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
   };
   VkDependencyInfo batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = batched,
   };
   check("compute_stream_ssbo_ex: multi-entry gfx+compute memory barrier admitted with allow_all",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep, allow_all), 1);
   check("compute_stream_ssbo_ex: multi-entry gfx+compute rejected without allow_all",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep, 0), 0);

   /* Non-compute TRANSFER_WRITE / MEMORY_WRITE on an entry lacking compute_stage
    * MUST still be rejected. */
   batched[0].srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   batched[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("compute_stream_ssbo_ex: non-compute TRANSFER_WRITE memory barrier rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep, allow_all), 0);
   batched[0].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   check("compute_stream_ssbo_ex: non-compute MEMORY_WRITE memory barrier rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep, allow_all), 0);

   /* MEMORY_READ requires HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ; explicit
    * DESCRIPTOR_BUFFER_READ_BIT_EXT, COMMAND_PREPROCESS_READ_BIT_EXT,
    * SHADER_BINDING_TABLE_READ_BIT_KHR, and HOST accesses remain rejected
    * unconditionally. */
   const uint32_t allow_all_mem =
      allow_both | HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ;
   all_mw.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("compute_stream_ssbo_ex: MEMORY_READ rejected without ALLOW_MEMORY_READ",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_both), 0);
   check("compute_stream_ssbo_ex: MEMORY_READ admitted with ALLOW_MEMORY_READ",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 1);

   VkMemoryBarrier2 catchall_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo catchall_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &catchall_mb,
   };
   check("compute_stream_ssbo_ex: catch-all MEMORY_RW rejected without ALLOW_MEMORY_READ",
         hk_dependency_is_compute_stream_ssbo_ex(&catchall_dep, allow_both), 0);
   check("compute_stream_ssbo_ex: catch-all MEMORY_RW admitted with ALLOW_MEMORY_READ",
         hk_dependency_is_compute_stream_ssbo_ex(&catchall_dep, allow_all_mem), 1);

   all_mw.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   check("compute_stream_ssbo_ex: DESCRIPTOR_BUFFER_READ_BIT_EXT always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   all_mw.dstAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   check("compute_stream_ssbo_ex: COMMAND_PREPROCESS_READ_BIT_EXT always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   all_mw.dstAccessMask = VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
   check("compute_stream_ssbo_ex: SHADER_BINDING_TABLE_READ_BIT_KHR always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   all_mw.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   check("compute_stream_ssbo_ex: HOST_READ always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   all_mw.dstAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
   check("compute_stream_ssbo_ex: HOST_WRITE always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   all_mw.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   all_mw.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
   check("compute_stream_ssbo_ex: HOST stage always rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&all_dep, allow_all_mem), 0);

   /* HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE admits batched TRANSFER_WRITE and
    * transfer-stage-only MEMORY_WRITE entries when the open stream holds no
    * unflushed transfer writes, while still rejecting non-transfer
    * MEMORY_WRITE, non-compute SHADER_WRITE, and transfer writes when the flag
    * is clear. */
   const uint32_t allow_xfer =
      allow_both | HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE;
   VkMemoryBarrier2 batched_xfer_mb[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      },
   };
   VkDependencyInfo batched_xfer_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = batched_xfer_mb,
   };
   check("compute_stream_ssbo_ex: batched COPY/TRANSFER_WRITE mb rejected without ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_dep, allow_both), 0);
   check("compute_stream_ssbo_ex: batched COPY/TRANSFER_WRITE mb admitted with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_dep, allow_xfer), 1);

   batched_xfer_mb[0].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   check("compute_stream_ssbo_ex: batched COPY/MEMORY_WRITE mb admitted with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_dep, allow_xfer), 1);

   batched_xfer_mb[0].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   check("compute_stream_ssbo_ex: non-transfer MEMORY_WRITE mb still rejected with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_dep, allow_xfer), 0);

   VkImageMemoryBarrier2 xfer_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo batched_xfer_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &batched_xfer_mb[1],
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_ib,
   };
   check("compute_stream_ssbo_ex: batched COPY/TRANSFER_WRITE img rejected without ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_img_dep, allow_both), 0);
   check("compute_stream_ssbo_ex: batched COPY/TRANSFER_WRITE img admitted with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_img_dep, allow_xfer), 1);

   xfer_ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   check("compute_stream_ssbo_ex: batched COPY/MEMORY_WRITE img admitted with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_img_dep, allow_xfer), 1);

   xfer_ib.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   xfer_ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   check("compute_stream_ssbo_ex: FRAGMENT SHADER_WRITE img still rejected with ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_xfer_img_dep, allow_xfer), 0);

   xfer_ib.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   xfer_ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   VkDependencyInfo standalone_xfer_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_ib,
   };
   check("compute_stream_ssbo_ex: standalone COPY/TRANSFER_WRITE without compute producer rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&standalone_xfer_img_dep, allow_xfer), 0);
}

static void
test_deferrable_xfer_visibility(void)
{
   VkImageMemoryBarrier2 xfer_to_frag = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_frag,
   };
   check("COPY/TRANSFER_WRITE -> ALL_GRAPHICS|COMPUTE/SHADER_READ must defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 1);

   /* Batched with an empty-source UNDEFINED -> TRANSFER_DST transition. */
   VkImageMemoryBarrier2 batch[2] = {
      xfer_to_frag,
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      },
   };
   VkDependencyInfo batch_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = batch,
   };
   check("batched TRANSFER->SHADER_READ + empty-src UNDEFINED->TRANSFER_DST must defer", hk_dependency_is_deferrable_xfer_visibility(&batch_dep), 1);

   /* Buffer barrier TRANSFER_WRITE -> VERTEX_INPUT defers. */
   VkBufferMemoryBarrier2 buf_bar = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_INDEX_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo buf_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &buf_bar,
   };
   check("buffer TRANSFER_WRITE -> VERTEX_INPUT must defer", hk_dependency_is_deferrable_xfer_visibility(&buf_dep), 1);

   /* Negative cases: TRANSFER->TRANSFER RAW/WAW, ALL_COMMANDS, MEMORY_READ,
    * HOST, QFOT, COMPUTE src, ZERO_INITIALIZED_EXT, empty-src-only. */
   VkImageMemoryBarrier2 bad = xfer_to_frag;
   bad.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   bad.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   dep.pImageMemoryBarriers = &bad;
   check("TRANSFER -> TRANSFER_READ must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   bad.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("TRANSFER -> TRANSFER_WRITE (WAW) must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   check("dstStage ALL_COMMANDS must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("dstAccess MEMORY_READ must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   bad.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   check("HOST read must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.srcQueueFamilyIndex = 2;
   bad.dstQueueFamilyIndex = 0;
   check("QFOT must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   bad.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   check("COMPUTE source must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   bad = xfer_to_frag;
   bad.oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   check("ZERO_INITIALIZED_EXT must NOT defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   /* Empty-source-only barrier without a transfer visibility entry returns false. */
   dep.pImageMemoryBarriers = &batch[1];
   check("empty-source-only barrier has no transfer visibility to defer", hk_dependency_is_deferrable_xfer_visibility(&dep), 0);

   /* Coherent global-store transfer barrier predicate checks. */
   VkMemoryBarrier2 xfer_all_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT,
   };
   VkImageMemoryBarrier2 undef_ib = batch[1];
   undef_ib.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   undef_ib.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   VkDependencyInfo coh_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_all_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   check("coherent_xfer: ALL_COMMANDS/MEMORY_RW + UNDEFINED->TRANSFER_DST admitted",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 1);

   undef_ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   check("coherent_xfer: transition into TRANSFER_SRC_OPTIMAL rejected",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   undef_ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

   xfer_all_mb.srcStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
   check("coherent_xfer: HOST src stage rejected",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   xfer_all_mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   xfer_all_mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   xfer_all_mb.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT;
   check("coherent_xfer: generic reads include descriptor reads",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   check("coherent_xfer_ex: generic reads admitted when ALLOW_MEMORY_READ set",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         1);
   xfer_all_mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("coherent_xfer: mixed copy and indirect reads rejected",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   check("coherent_xfer_ex: mixed copy and indirect reads admitted when ALLOW_MEMORY_READ set",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         1);
   xfer_all_mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   check("coherent_xfer: generic reads at COPY stay transfer-only",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 1);
   xfer_all_mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   check("coherent_xfer: DESCRIPTOR_BUFFER_READ rejected",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   check("coherent_xfer_ex: DESCRIPTOR_BUFFER_READ rejected even with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   check("coherent_xfer_ex: COMMAND_PREPROCESS_READ rejected even with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
   check("coherent_xfer: SHADER_BINDING_TABLE_READ rejected",
         hk_dependency_is_coherent_xfer_barrier(&coh_dep), 0);
   check("coherent_xfer_ex: SHADER_BINDING_TABLE_READ rejected even with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   check("coherent_xfer_ex: HOST_READ rejected even with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
   xfer_all_mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   xfer_all_mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("coherent_xfer_ex: HOST dst stage rejected even with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &coh_dep, HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);

   /* Explicit non-host read-only and coherent shader-write srcAccessMask bits
    * (as emitted by D3D12->Vulkan translation layers alongside TRANSFER_WRITE)
    * are subsets of MEMORY_READ | MEMORY_WRITE and stay admitted, while
    * attachment and host writes remain rejected. */
   VkMemoryBarrier2 batched_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_INDEX_READ_BIT |
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   VkDependencyInfo batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &batched_mb,
   };
   check("coherent_xfer: batched read + shader/xfer write srcAccess admitted",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 1);

   batched_mb.srcAccessMask |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   check("coherent_xfer: COLOR_ATTACHMENT_WRITE srcAccess rejected",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 0);
   check("coherent_xfer_ex: COLOR_ATTACHMENT_WRITE admitted when flagged",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &batched_dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE),
         1);
   batched_mb.srcAccessMask &= ~VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

   batched_mb.srcAccessMask |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   check("coherent_xfer: DEPTH_STENCIL_ATTACHMENT_WRITE srcAccess rejected",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 0);
   check("coherent_xfer_ex: DEPTH_STENCIL_ATTACHMENT_WRITE admitted when flagged",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &batched_dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE),
         1);
   batched_mb.srcAccessMask &= ~VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

   batched_mb.srcAccessMask |= VK_ACCESS_2_HOST_WRITE_BIT;
   check("coherent_xfer: HOST_WRITE srcAccess rejected",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 0);
   check("coherent_xfer_ex: HOST_WRITE still rejected when flagged",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &batched_dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                             HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC),
         0);

   /* Batched COPY|COMPUTE|attachment barrier without TRANSFER_WRITE in
    * srcAccessMask requires HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC, while
    * empty srcAccessMask or non-transfer srcStageMask remain rejected. */
   VkMemoryBarrier2 xfer_stage_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   VkDependencyInfo xfer_stage_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_stage_mb,
   };
   const uint32_t allow_coh_all =
      HK_COHERENT_XFER_ALLOW_ATT_WRITE | HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC;
   check("coherent_xfer: COPY stage without TRANSFER_WRITE rejected by default",
         hk_dependency_is_coherent_xfer_barrier(&xfer_stage_dep), 0);
   check("coherent_xfer_ex: COPY stage with coherent srcAccess admitted when flagged",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_stage_dep,
                                                   allow_coh_all),
         1);
   xfer_stage_mb.srcAccessMask = 0;
   check("coherent_xfer_ex: empty srcAccess rejected even with XFER_STAGE_SRC",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_stage_dep,
                                                   allow_coh_all),
         0);
   xfer_stage_mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   xfer_stage_mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   check("coherent_xfer_ex: compute-only srcStage without transfer stage rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_stage_dep,
                                                   allow_coh_all),
         0);

   /* VK_DEPENDENCY_BY_REGION_BIT is admitted for coherent transfer barriers;
    * unsupported dependency flags remain rejected. */
   batched_mb.srcAccessMask =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
   batched_dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
   check("coherent_xfer: BY_REGION_BIT admitted",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 1);
   check("coherent_xfer_ex: BY_REGION_BIT admitted",
         hk_dependency_is_coherent_xfer_barrier_ex(&batched_dep, allow_coh_all),
         1);
   batched_dep.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
   check("coherent_xfer: VIEW_LOCAL_BIT rejected",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 0);
   batched_dep.dependencyFlags = VK_DEPENDENCY_DEVICE_GROUP_BIT;
   check("coherent_xfer: DEVICE_GROUP_BIT rejected",
         hk_dependency_is_coherent_xfer_barrier(&batched_dep), 0);
   batched_dep.dependencyFlags = 0;

   /* Batched attachment-to-SRV image transitions paired with a coherent buffer
    * transfer barrier require HK_COHERENT_XFER_ALLOW_ATT_WRITE. */
   static const VkImageLayout att_old_layouts[] = {
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
   };
   VkMemoryBarrier2 xfer_buf_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkImageMemoryBarrier2 opt_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo xfer_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_buf_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &opt_ib,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(att_old_layouts); ++i) {
      opt_ib.oldLayout = att_old_layouts[i];
      check("coherent_xfer: attachment oldLayout rejected without ALLOW_ATT_WRITE",
            hk_dependency_is_coherent_xfer_barrier(&xfer_img_dep), 0);
      check("coherent_xfer_ex: attachment oldLayout admitted with ALLOW_ATT_WRITE",
            hk_dependency_is_coherent_xfer_barrier_ex(
               &xfer_img_dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE),
            1);
      check("coherent_xfer_ex: attachment oldLayout admitted with OPTIMAL_IMG_STREAM",
            hk_dependency_is_coherent_xfer_barrier_ex(
               &xfer_img_dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                                 HK_COHERENT_XFER_OPTIMAL_IMG_STREAM),
            1);
   }

   /* HK_COHERENT_XFER_OPTIMAL_IMG_STREAM admits GENERAL -> SRV compute image
    * barriers while rejecting UNDEFINED/PREINITIALIZED/TRANSFER_DST_OPTIMAL
    * and transfer-write image barriers. */
   const uint32_t opt_flags = HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                              HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                              HK_COHERENT_XFER_OPTIMAL_IMG_STREAM;
   opt_ib.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   opt_ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   opt_ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   opt_ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("coherent_xfer_ex: GENERAL -> SRV compute barrier admitted with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         1);

   opt_ib.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   opt_ib.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   check("coherent_xfer_ex: GENERAL -> SRV TRANSFER_READ admitted with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         1);

   opt_ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("coherent_xfer_ex: COPY/TRANSFER_WRITE image barrier rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   check("coherent_xfer_ex: COPY/MEMORY_WRITE image barrier rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   opt_ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   opt_ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   check("coherent_xfer_ex: TRANSFER_DST_OPTIMAL rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("coherent_xfer_ex: UNDEFINED oldLayout rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
   check("coherent_xfer_ex: PREINITIALIZED oldLayout rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   opt_ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("coherent_xfer_ex: UNDEFINED newLayout rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   opt_ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("coherent_xfer_ex: ZERO_INITIALIZED_EXT still rejected with OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   opt_ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   check("coherent_xfer_ex: TRANSFER_SRC_OPTIMAL newLayout still rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);

   opt_ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   opt_ib.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   check("coherent_xfer_ex: DESCRIPTOR_BUFFER_READ still rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(&xfer_img_dep, opt_flags),
         0);
}

/* Dependencies that order only transfers (hk_dependency_is_xfer_only()), which
 * queued copies and uploads stay open across. */
static void
test_xfer_only(void)
{
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 clear = VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 blit = VK_PIPELINE_STAGE_2_BLIT_BIT;
   const VkPipelineStageFlags2 resolve = VK_PIPELINE_STAGE_2_RESOLVE_BIT;
   const VkPipelineStageFlags2 xfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 host = VK_PIPELINE_STAGE_2_HOST_BIT;
   const VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const uint32_t ignored = VK_QUEUE_FAMILY_IGNORED;
#define L(x) VK_IMAGE_LAYOUT_##x

   /* Memory, buffer and image barriers follow the same rule for stages. */
   const struct {
      const char *name;
      VkPipelineStageFlags2 src, dst;
      bool xfer_only;
   } stages[] = {
      {"copy to copy", copy, copy, true},
      {"any transfer to any transfer", xfer, clear | blit | resolve, true},
      {"no source", 0, copy, true},
      {"no destination", copy, 0, true},
      {"copy to all commands", copy, all, false},
      {"all commands to copy", all, copy, false},
      {"copy to host", copy, host, false},
      {"host to copy", host, copy, false},
      {"copy to copy and compute", copy, copy | compute, false},
      {"compute and copy to copy", compute | copy, copy, false},
      {"fragment shader to copy", FRAG, copy, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = stages[i].src,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = stages[i].dst,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      const VkBufferMemoryBarrier2 bb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = stages[i].src,
         .dstStageMask = stages[i].dst,
         .srcQueueFamilyIndex = ignored,
         .dstQueueFamilyIndex = ignored,
      };
      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = stages[i].src,
         .dstStageMask = stages[i].dst,
         .oldLayout = L(SHADER_READ_ONLY_OPTIMAL),
         .newLayout = L(TRANSFER_DST_OPTIMAL),
         .srcQueueFamilyIndex = ignored,
         .dstQueueFamilyIndex = ignored,
      };
      const VkDependencyInfo deps[] = {
         {.memoryBarrierCount = 1, .pMemoryBarriers = &mb},
         {.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &bb},
         {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib},
      };
      for (unsigned d = 0; d < ARRAY_SIZE(deps); ++d)
         check(stages[i].name, hk_dependency_is_xfer_only(&deps[d]),
               stages[i].xfer_only);
   }

   /* The transitions of an upload do no work and transfer no ownership. */
   const struct {
      const char *name;
      VkImageLayout old, new;
      uint32_t src_family, dst_family;
      bool xfer_only;
   } transitions[] = {
      {"discard", L(UNDEFINED), L(TRANSFER_DST_OPTIMAL), ignored, ignored,
       true},
      {"discard to GENERAL", L(UNDEFINED), L(GENERAL), ignored, ignored, true},
      {"to the copy layout", L(SHADER_READ_ONLY_OPTIMAL),
       L(TRANSFER_DST_OPTIMAL), ignored, ignored, true},
      {"from the copy layout", L(TRANSFER_DST_OPTIMAL),
       L(SHADER_READ_ONLY_OPTIMAL), ignored, ignored, true},
      {"no transition", L(GENERAL), L(GENERAL), 0, 0, true},
      {"zero-initialized memory", L(ZERO_INITIALIZED_EXT), L(GENERAL), ignored,
       ignored, false},
      {"to be a copy source", L(TRANSFER_DST_OPTIMAL), L(TRANSFER_SRC_OPTIMAL),
       ignored, ignored, false},
      {"ownership transfer", L(TRANSFER_DST_OPTIMAL),
       L(SHADER_READ_ONLY_OPTIMAL), 0, 1, false},
      {"ownership from outside", L(GENERAL), L(GENERAL),
       VK_QUEUE_FAMILY_EXTERNAL, 0, false},
   };
   VkImageMemoryBarrier2 batch[2];
   for (unsigned i = 0; i < ARRAY_SIZE(transitions); ++i) {
      batch[1] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = copy,
         .dstStageMask = copy,
         .oldLayout = transitions[i].old,
         .newLayout = transitions[i].new,
         .srcQueueFamilyIndex = transitions[i].src_family,
         .dstQueueFamilyIndex = transitions[i].dst_family,
      };
      if (i == 0)
         batch[0] = batch[1];
      const VkDependencyInfo alone = {
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &batch[1],
      };
      const VkDependencyInfo both = {
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = batch,
      };
      check(transitions[i].name, hk_dependency_is_xfer_only(&alone),
            transitions[i].xfer_only);
      check(transitions[i].name, hk_dependency_is_xfer_only(&both),
            transitions[i].xfer_only);
   }

   const VkBufferMemoryBarrier2 acquire = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = copy,
      .dstStageMask = copy,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 1,
   };
   check("ownership transfer of a buffer",
         hk_dependency_is_xfer_only(
            &(VkDependencyInfo){.bufferMemoryBarrierCount = 1,
                                .pBufferMemoryBarriers = &acquire}),
         false);

   /* A chained structure may add anything. */
   const VkBaseInStructure chained = {0};
   batch[0].pNext = &chained;
   check("extended barrier",
         hk_dependency_is_xfer_only(
            &(VkDependencyInfo){.imageMemoryBarrierCount = 1,
                                .pImageMemoryBarriers = batch}),
         false);
   check("extended dependency",
         hk_dependency_is_xfer_only(&(VkDependencyInfo){.pNext = &chained}),
         false);
#undef L
}

/* When a dependency lets later work use what the shaders of a render stored
 * (hk_dependency_exposes_render_stores()), one or two dependencies long. */
static void
test_render_stores(void)
{
   const VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 host = VK_PIPELINE_STAGE_2_HOST_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 host_read = VK_ACCESS_2_HOST_READ_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const uint8_t pending = HK_RENDER_STORES_PENDING;
   const uint8_t available = pending | HK_RENDER_STORES_AVAILABLE;

   const struct {
      const char *name;
      uint8_t before;
      VkPipelineStageFlags2 src, dst;
      VkAccessFlags2 src_access, dst_access;
      bool exposes;
      uint8_t after;
   } cases[] = {
      {"nothing stored", 0, FRAG, compute, SW, SW, false, 0},
      {"fragment stores", pending, FRAG, compute, SW, SW, true, available},
      {"vertex stores", pending, VERT, compute, SW, SW, true, available},
      {"a later read", pending, FRAG, FRAG, SW, SR, true, available},
      {"SHADER_WRITE", pending, FRAG, compute, VK_ACCESS_2_SHADER_WRITE_BIT, SW,
       true, available},
      {"MEMORY_WRITE of all commands", pending, all, all, write, write, true,
       available},
      {"all graphics", pending, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, compute,
       SW, SW, true, available},
      {"mesh stores", pending, VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, compute,
       SW, SW, true, available},
      {"transform feedback", pending,
       VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT, compute,
       VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT, SR, true, available},

      /* The second scope names no device access: the next one may. */
      {"aliasing barrier", pending, FRAG, all, SW, 0, false, available},
      {"host only", pending, FRAG, host, SW, host_read, false, available},
      {"MEMORY_READ of the host", pending, FRAG, host, SW,
       VK_ACCESS_2_MEMORY_READ_BIT, false, available},
      {"host and compute", pending, FRAG, host | compute, SW, host_read | SW,
       true, available},
      {"access after an aliasing barrier", available, all, compute, 0, SW, true,
       available},
      {"other work after an aliasing barrier", available, compute, compute, SW,
       SW, true, available},
      {"no access after an aliasing barrier", available, all, all, 0, 0, false,
       available},

      /* The first scope does not hold the stores. */
      {"compute stores", pending, compute, compute, SW, SW, false, pending},
      {"attachment writes", pending, COLOR, compute, CW, SR, false, pending},
      {"no writes", pending, FRAG, compute, SR, SW, false, pending},
      {"execution only", pending, FRAG, compute, 0, 0, false, pending},
   };

   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      const VkMemoryBarrier2 m = memory(cases[i].src, cases[i].src_access,
                                        cases[i].dst, cases[i].dst_access);
      const VkBufferMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = m.srcStageMask,
         .srcAccessMask = m.srcAccessMask,
         .dstStageMask = m.dstStageMask,
         .dstAccessMask = m.dstAccessMask,
      };
      VkImageMemoryBarrier2 t = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = m.srcStageMask,
         .srcAccessMask = m.srcAccessMask,
         .dstStageMask = m.dstStageMask,
         .dstAccessMask = m.dstAccessMask,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &m,
      };
      uint8_t stores = cases[i].before;
      check(cases[i].name, hk_dependency_exposes_render_stores(&info, &stores),
            cases[i].exposes);
      check(cases[i].name, stores, cases[i].after);

      info.memoryBarrierCount = 0;
      info.bufferMemoryBarrierCount = 1;
      info.pBufferMemoryBarriers = &b;
      stores = cases[i].before;
      check(cases[i].name, hk_dependency_exposes_render_stores(&info, &stores),
            cases[i].exposes);
      check(cases[i].name, stores, cases[i].after);

      info.bufferMemoryBarrierCount = 0;
      info.imageMemoryBarrierCount = 1;
      info.pImageMemoryBarriers = &t;
      stores = cases[i].before;
      check(cases[i].name, hk_dependency_exposes_render_stores(&info, &stores),
            cases[i].exposes);
      check(cases[i].name, stores, cases[i].after);

      /* A layout transition uses the memory whatever comes after it. */
      t.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      stores = cases[i].before;
      check(cases[i].name, hk_dependency_exposes_render_stores(&info, &stores),
            cases[i].after == available);
      check(cases[i].name, stores, cases[i].after);
   }

   /* Barriers of one dependency do not chain, whatever their order. */
   for (unsigned first = 0; first < 2; first++) {
      VkMemoryBarrier2 m[2];
      m[first] = memory(FRAG, SW, all, 0);
      m[!first] = memory(compute, SW, compute, SW);
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 2,
         .pMemoryBarriers = m,
      };
      uint8_t stores = pending;
      check("two barriers, first time",
            hk_dependency_exposes_render_stores(&info, &stores), false);
      check("two barriers, state", stores, available);
      check("two barriers, second time",
            hk_dependency_exposes_render_stores(&info, &stores), true);
   }
}

static void
test_deferrable_xfer_visibility_flags(void)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const struct {
      const char *name;
      VkDependencyFlags flags;
      bool expected;
   } cases[] = {
      {"xfer visibility: BY_REGION_BIT defers",
       VK_DEPENDENCY_BY_REGION_BIT, true},
      {"xfer visibility: DEVICE_GROUP_BIT defers",
       VK_DEPENDENCY_DEVICE_GROUP_BIT, true},
      {"xfer visibility: BY_REGION_BIT | DEVICE_GROUP_BIT defers",
       VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_DEVICE_GROUP_BIT, true},
      {"xfer visibility: VIEW_LOCAL_BIT rejects",
       VK_DEPENDENCY_VIEW_LOCAL_BIT, false},
      {"xfer visibility: FEEDBACK_LOOP_BIT_EXT rejects",
       VK_DEPENDENCY_FEEDBACK_LOOP_BIT_EXT, false},
   };
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = cases[i].flags,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      check(cases[i].name, hk_dependency_is_deferrable_xfer_visibility(&info),
            cases[i].expected);
   }
}

static void
test_preprocess_lowering(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 ind = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkPipelineStageFlags2 pre =
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 ind_r = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   const VkAccessFlags2 pre_r = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   const VkAccessFlags2 pre_w = VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT;
   const VkAccessFlags2 mw = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;

   /* Batched source scope naming another stage alongside COMMAND_PREPROCESS
    * lowers COMMAND_PREPROCESS -> DRAW_INDIRECT and COMMAND_PREPROCESS_READ ->
    * INDIRECT_COMMAND_READ while preserving MEMORY_WRITE and other stages. */
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = all | ind | pre,
      .srcAccessMask = mw | ind_r | pre_r,
      .dstStageMask = comp,
      .dstAccessMask = sr,
   };
   VkDependencyInfo in = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   VkDependencyInfo out = {0};
   VkMemoryBarrier2 out_mb = {0};
   check("preprocess: batched src with MEMORY_WRITE lowers",
         hk_dependency_reads_preprocess(&in), 1);
   hk_dependency_lower_preprocess(&in, &out, &out_mb, NULL, NULL);
   check("preprocess: lowered srcStageMask clears COMMAND_PREPROCESS",
         (out_mb.srcStageMask & pre) == 0 &&
            out_mb.srcStageMask == (all | ind),
         1);
   check("preprocess: lowered srcAccessMask preserves MEMORY_WRITE",
         (out_mb.srcAccessMask & pre_r) == 0 &&
            out_mb.srcAccessMask == (mw | ind_r),
         1);

   /* Same for buffer barriers. */
   VkBufferMemoryBarrier2 bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = comp | pre,
      .srcAccessMask = mw | pre_r,
      .dstStageMask = comp,
      .dstAccessMask = sr,
   };
   VkDependencyInfo bin = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb,
   };
   VkBufferMemoryBarrier2 out_bb = {0};
   check("preprocess: batched buffer src with MEMORY_WRITE lowers",
         hk_dependency_reads_preprocess(&bin), 1);
   hk_dependency_lower_preprocess(&bin, &out, NULL, &out_bb, NULL);
   check("preprocess: lowered buffer src replaces pre with DRAW_INDIRECT",
         out_bb.srcStageMask == (comp | ind) &&
            out_bb.srcAccessMask == (mw | ind_r),
         1);

   /* Standalone srcStage == COMMAND_PREPROCESS with MEMORY_WRITE stays unlowered. */
   mb.srcStageMask = pre;
   mb.srcAccessMask = mw | pre_r;
   check("preprocess: standalone src COMMAND_PREPROCESS + MEMORY_WRITE unlowered",
         hk_dependency_reads_preprocess(&in), 0);

   /* Explicit COMMAND_PREPROCESS_WRITE stays unlowered even in batched src. */
   mb.srcStageMask = all | pre;
   mb.srcAccessMask = pre_w | pre_r;
   check("preprocess: src COMMAND_PREPROCESS_WRITE unlowered",
         hk_dependency_reads_preprocess(&in), 0);

   /* Destination scope with MEMORY_WRITE stays unlowered even when batched. */
   mb.srcStageMask = comp;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   mb.dstStageMask = all | ind | pre;
   mb.dstAccessMask = mw | ind_r | pre_r;
   check("preprocess: dst batched COMMAND_PREPROCESS + MEMORY_WRITE unlowered",
         hk_dependency_reads_preprocess(&in), 0);

   /* Destination scope with COMMAND_PREPROCESS_WRITE stays unlowered. */
   mb.dstAccessMask = pre_w;
   check("preprocess: dst COMMAND_PREPROCESS_WRITE unlowered",
         hk_dependency_reads_preprocess(&in), 0);

   /* Mixed: batched src with MEMORY_WRITE lowers while dst with MEMORY_WRITE
    * remains untouched. */
   mb.srcStageMask = all | pre;
   mb.srcAccessMask = mw | pre_r;
   mb.dstStageMask = all | pre;
   mb.dstAccessMask = mw | pre_r;
   check("preprocess: mixed batched src lowers even when dst has MEMORY_WRITE",
         hk_dependency_reads_preprocess(&in), 1);
   hk_dependency_lower_preprocess(&in, &out, &out_mb, NULL, NULL);
   check("preprocess: mixed lowers src only and preserves dst unlowered",
         out_mb.srcStageMask == (all | ind) &&
            out_mb.srcAccessMask == (mw | ind_r) &&
            out_mb.dstStageMask == (all | pre) &&
            out_mb.dstAccessMask == (mw | pre_r),
         1);
}

static void
test_compute_stream_ssbo_layout_and_xfer_dst(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 clear = VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 all_xfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const uint32_t base =
      HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS |
      HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES;
   const uint32_t allow_att = HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES;
   const uint32_t allow_xfer_w = HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE;
   const uint32_t allow_img_layout = HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT;
   const uint32_t allow_non_cs_layout =
      HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT;
   const uint32_t allow_xfer_dst = HK_CDM_SSBO_BARRIER_ALLOW_XFER_DST;

   VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = COLOR,
      .srcAccessMask = CW,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   /* Batched RTV -> SRV transition requires ALLOW_ATT_WRITE_IMAGES plus either
    * ALLOW_IMAGE_LAYOUT or ALLOW_NON_COMPUTE_IMAGE_LAYOUT. */
   check("layout_ex: RTV->SRV rejected without layout flag",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, base | allow_att), 0);
   check("layout_ex: RTV->SRV rejected without ALLOW_ATT_WRITE_IMAGES",
         hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                 base | allow_img_layout),
         0);
   check("layout_ex: RTV->SRV admitted with ALLOW_IMAGE_LAYOUT | ALLOW_ATT",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_img_layout),
         1);
   check("layout_ex: RTV->SRV admitted with ALLOW_NON_COMPUTE_IMAGE_LAYOUT | ALLOW_ATT",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_non_cs_layout),
         1);

   /* Batched DSV -> SRV transition. */
   ib.srcStageMask = LATE;
   ib.srcAccessMask = ZW;
   ib.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   check("layout_ex: DSV->SRV admitted with ALLOW_NON_COMPUTE_IMAGE_LAYOUT | ALLOW_ATT",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_non_cs_layout),
         1);
   check("layout_ex: DSV->SRV rejected without ALLOW_ATT_WRITE_IMAGES",
         hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                 base | allow_non_cs_layout),
         0);

   /* Batched COPY_DEST -> SRV transition (TRANSFER_WRITE and transfer-only
    * MEMORY_WRITE). */
   ib.srcStageMask = copy;
   ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("layout_ex: COPY_DEST->SRV rejected without layout flag",
         hk_dependency_is_compute_stream_ssbo_ex(&dep, base | allow_xfer_w), 0);
   check("layout_ex: COPY_DEST->SRV rejected without ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                 base | allow_non_cs_layout),
         0);
   check("layout_ex: COPY_DEST->SRV admitted with ALLOW_IMAGE_LAYOUT | ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_xfer_w | allow_img_layout),
         1);
   check("layout_ex: COPY_DEST->SRV admitted with ALLOW_NON_COMPUTE_IMAGE_LAYOUT | ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_xfer_w | allow_non_cs_layout),
         1);
   ib.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
   check("layout_ex: COPY_DEST->SRV transfer-only MEMORY_WRITE admitted",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_xfer_w | allow_non_cs_layout),
         1);

   /* Batched SRV -> UAV read-only transition admitted with
    * ALLOW_NON_COMPUTE_IMAGE_LAYOUT. */
   ib.srcStageMask = cs;
   ib.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   ib.dstStageMask = cs;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   ib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   check("layout_ex: SRV->UAV WAR admitted with ALLOW_NON_COMPUTE_IMAGE_LAYOUT",
         hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                 base | allow_non_cs_layout),
         1);

   /* Negative guards for ALLOW_NON_COMPUTE_IMAGE_LAYOUT: compute write layout
    * changes, visibility-only halves (srcAccess==0 && dstAccess!=0),
    * UNDEFINED / PREINITIALIZED / ZERO_INITIALIZED_EXT, newLayout==UNDEFINED,
    * QFOTs, and standalone non-compute transitions all reject. */
   const VkAccessFlags2 compute_writes[] = {
      VK_ACCESS_2_SHADER_WRITE_BIT,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compute_writes); ++i) {
      ib.srcStageMask = cs;
      ib.srcAccessMask = compute_writes[i];
      ib.dstStageMask = cs;
      ib.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
      ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      check("layout_ex: compute write layout change rejected without ALLOW_IMAGE_LAYOUT",
            hk_dependency_is_compute_stream_ssbo_ex(
               &dep, base | allow_att | allow_xfer_w | allow_non_cs_layout),
            0);
      check("layout_ex: compute write layout change admitted with ALLOW_IMAGE_LAYOUT",
            hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                    base | allow_img_layout),
            1);
   }

   ib.srcStageMask = cs;
   ib.srcAccessMask = 0;
   ib.dstStageMask = cs;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   ib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   check("layout_ex: visibility-only layout change rejected with ALLOW_NON_COMPUTE_IMAGE_LAYOUT",
         hk_dependency_is_compute_stream_ssbo_ex(&dep,
                                                 base | allow_non_cs_layout),
         0);

   ib.srcStageMask = COLOR;
   ib.srcAccessMask = CW;
   ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("layout_ex: UNDEFINED oldLayout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_img_layout | allow_non_cs_layout),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
   check("layout_ex: PREINITIALIZED oldLayout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_img_layout | allow_non_cs_layout),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   check("layout_ex: ZERO_INITIALIZED_EXT oldLayout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_img_layout | allow_non_cs_layout),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("layout_ex: UNDEFINED newLayout rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &dep, base | allow_att | allow_img_layout | allow_non_cs_layout),
         0);

   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   VkDependencyInfo standalone_att = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };
   check("layout_ex: standalone RTV->SRV without compute producer rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &standalone_att,
            base | allow_att | allow_img_layout | allow_non_cs_layout),
         0);

   /* HK_CDM_SSBO_BARRIER_ALLOW_XFER_DST: admits COMPUTE -> COPY/CLEAR/ALL_TRANSFER
    * while rejecting BLIT, RESOLVE, HOST, and COPY -> COPY (no compute src). */
   VkMemoryBarrier2 xfer_dst_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = copy,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   VkDependencyInfo xfer_dst_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_dst_mb,
   };
   check("xfer_dst: COMPUTE->COPY rejected without ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep, base), 0);
   check("xfer_dst: COMPUTE->COPY admitted with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         1);
   xfer_dst_mb.dstStageMask = clear;
   xfer_dst_mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("xfer_dst: COMPUTE->CLEAR admitted with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         1);
   xfer_dst_mb.dstStageMask = all_xfer;
   xfer_dst_mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   check("xfer_dst: COMPUTE->ALL_TRANSFER admitted with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         1);

   xfer_dst_mb.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
   check("xfer_dst: COMPUTE->BLIT rejected even with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         0);
   xfer_dst_mb.dstStageMask = VK_PIPELINE_STAGE_2_RESOLVE_BIT;
   check("xfer_dst: COMPUTE->RESOLVE rejected even with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         0);
   xfer_dst_mb.dstStageMask = copy | VK_PIPELINE_STAGE_2_HOST_BIT;
   check("xfer_dst: COMPUTE->COPY|HOST rejected even with ALLOW_XFER_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&xfer_dst_dep,
                                                 base | allow_xfer_dst),
         0);
   xfer_dst_mb.srcStageMask = copy;
   xfer_dst_mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   xfer_dst_mb.dstStageMask = copy;
   check("xfer_dst: COPY->COPY (no compute producer) rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &xfer_dst_dep, base | allow_xfer_w | allow_xfer_dst),
         0);
}

static void
test_buffer_barrier_all_gfx_and_conditional_indirect(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const uint32_t allow_ind = HK_CDM_SSBO_BARRIER_ALLOW_DRAW_INDIRECT_DST;
   const uint32_t base = HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS | allow_ind;

   /* hk_dependency_covers_indirect_read() covers CONDITIONAL_RENDERING. */
   VkBufferMemoryBarrier2 cond_bmb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
      .dstAccessMask = VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo cond_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &cond_bmb,
   };
   check("covers_indirect_read: CONDITIONAL_RENDERING_READ covered",
         hk_dependency_covers_indirect_read(&cond_dep), 1);
   check("compute_stream_ssbo_ex: CONDITIONAL_RENDERING buffer barrier admitted with ALLOW_DRAW_INDIRECT_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&cond_dep, base), 1);
   check("compute_stream_ssbo_ex: CONDITIONAL_RENDERING buffer barrier rejected without ALLOW_DRAW_INDIRECT_DST",
         hk_dependency_is_compute_stream_ssbo_ex(
            &cond_dep, HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS),
         0);

   /* Buffer-only barrier with dstStageMask = ALL_GRAPHICS admitted when
    * ALLOW_DRAW_INDIRECT_DST is set, while global VkMemoryBarrier2 with
    * dstStageMask = ALL_GRAPHICS (no COMPUTE/ALL_COMMANDS) is rejected. */
   VkBufferMemoryBarrier2 agfx_bmb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo agfx_buf_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &agfx_bmb,
   };
   check("compute_stream_ssbo_ex: buffer COMPUTE->ALL_GRAPHICS admitted with ALLOW_DRAW_INDIRECT_DST",
         hk_dependency_is_compute_stream_ssbo_ex(&agfx_buf_dep, base), 1);
   check("compute_stream_ssbo_ex: buffer COMPUTE->ALL_GRAPHICS rejected without ALLOW_DRAW_INDIRECT_DST",
         hk_dependency_is_compute_stream_ssbo_ex(
            &agfx_buf_dep, HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS),
         0);

   VkMemoryBarrier2 agfx_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   VkDependencyInfo agfx_mem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &agfx_mb,
   };
   check("compute_stream_ssbo_ex: global memory COMPUTE->ALL_GRAPHICS rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&agfx_mem_dep, base), 0);

   /* FSR / FDM / ACCELERATION_STRUCTURE_COPY stages admitted with allow_all. */
   VkBufferMemoryBarrier2 ext_bmb = agfx_bmb;
   ext_bmb.dstStageMask =
      cs | VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   ext_bmb.dstAccessMask =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
      VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT;
   VkDependencyInfo ext_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &ext_bmb,
   };
   check("compute_stream_ssbo_ex: FSR/FDM/AS_COPY stages admitted",
         hk_dependency_is_compute_stream_ssbo_ex(&ext_dep, base), 1);

   /* Negative: HOST stage on buffer barrier still rejected. */
   ext_bmb.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
   check("compute_stream_ssbo_ex: buffer barrier with HOST stage rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&ext_dep, base), 0);
}

static void
test_conditional_rendering_and_clean_image_flags(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 cond =
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   const VkPipelineStageFlags2 early_z =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 cond_r =
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
   const VkAccessFlags2 ds_rw =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const uint32_t base = HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS |
                         HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES;
   const uint32_t allow_vis =
      HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_VIS_IMAGE_LAYOUT;
   const uint32_t allow_undef = HK_CDM_SSBO_BARRIER_ALLOW_CLEAN_UNDEF_IMAGES;
   const uint32_t allow_non_cs =
      HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT;
   const uint32_t allow_img = HK_CDM_SSBO_BARRIER_ALLOW_IMAGE_LAYOUT;

   VkMemoryBarrier2 cond_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs | cond,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | cond_r,
      .dstStageMask = cs | cond,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | cond_r,
   };
   VkDependencyInfo cond_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cond_mb,
   };
   check("cond_render: pure SSBO admits CONDITIONAL_RENDERING stage+read",
         hk_dependency_is_compute_stream_ssbo_ex(&cond_dep, base), 1);

   VkMemoryBarrier2 xfer_cond_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = copy | cond,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | cond_r,
      .dstStageMask = cs | cond,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | cond_r,
   };
   VkDependencyInfo xfer_cond_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_cond_mb,
   };
   check("cond_render: coherent_xfer admits CONDITIONAL_RENDERING stage+read",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &xfer_cond_dep, HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC),
         1);

   VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkImageMemoryBarrier2 vis_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = cs,
      .srcAccessMask = 0,
      .dstStageMask = early_z,
      .dstAccessMask = ds_rw,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo vis_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &vis_ib,
   };
   check("clean_vis: rejected without ALLOW_CLEAN_VIS_IMAGE_LAYOUT",
         hk_dependency_is_compute_stream_ssbo_ex(&vis_dep, base | allow_non_cs),
         0);
   check("clean_vis: admitted with ALLOW_CLEAN_VIS_IMAGE_LAYOUT",
         hk_dependency_is_compute_stream_ssbo_ex(&vis_dep, base | allow_vis),
         1);
   vis_ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   check("clean_vis: compute write layout change still rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&vis_dep, base | allow_vis),
         0);
   vis_ib.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   vis_ib.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   check("clean_vis: non-vis layout change rejected without ALLOW_NON_COMPUTE",
         hk_dependency_is_compute_stream_ssbo_ex(
            &vis_dep,
            base | allow_vis | HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES),
         0);

   VkImageMemoryBarrier2 undef_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = 0,
      .dstStageMask = cs,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   check("clean_undef: rejected without ALLOW_CLEAN_UNDEF_IMAGES",
         hk_dependency_is_compute_stream_ssbo_ex(
            &undef_dep, base | allow_img | allow_non_cs | allow_vis),
         0);
   check("clean_undef: admitted with ALLOW_CLEAN_UNDEF_IMAGES",
         hk_dependency_is_compute_stream_ssbo_ex(&undef_dep,
                                                 base | allow_undef),
         1);
   undef_ib.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   check("clean_undef: compute write with UNDEFINED rejected without ALLOW_IMAGE_LAYOUT",
         hk_dependency_is_compute_stream_ssbo_ex(&undef_dep,
                                                 base | allow_undef),
         0);
   undef_ib.srcAccessMask = 0;
   undef_ib.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
   check("clean_undef: PREINITIALIZED still rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&undef_dep,
                                                 base | allow_undef),
         0);
   undef_ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   undef_ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("clean_undef: newLayout=UNDEFINED still rejected",
         hk_dependency_is_compute_stream_ssbo_ex(&undef_dep,
                                                 base | allow_undef),
         0);
}

static void
test_non_cdm_src_only_and_att_mem_write_barriers(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 att_xfer =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkPipelineStageFlags2 att_xfer_vi =
      att_xfer | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
   const VkPipelineStageFlags2 dst_mix =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 att_xfer_mw =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 dst_mix_acc =
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   const uint32_t base = HK_CDM_SSBO_BARRIER_ALLOW_ALL_COMMANDS |
                         HK_CDM_SSBO_BARRIER_ALLOW_NOOP_IMAGES |
                         HK_CDM_SSBO_BARRIER_ALLOW_MEMORY_READ;
   const uint32_t allow_att = HK_CDM_SSBO_BARRIER_ALLOW_ATT_WRITE_IMAGES;
   const uint32_t allow_xfer = HK_CDM_SSBO_BARRIER_ALLOW_XFER_WRITE;
   const uint32_t allow_non_cs =
      HK_CDM_SSBO_BARRIER_ALLOW_NON_COMPUTE_IMAGE_LAYOUT;

   /* Batched EARLY_Z|LATE_Z|COLOR_ATT|TRANSFER + MEMORY_WRITE alongside a
    * compute barrier is admitted with ALLOW_ATT_WRITE_IMAGES|ALLOW_XFER_WRITE,
    * while FRAGMENT_SHADER + MEMORY_WRITE stays rejected. */
   VkMemoryBarrier2 mbs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = att_xfer,
         .srcAccessMask = att_xfer_mw,
         .dstStageMask = dst_mix,
         .dstAccessMask = dst_mix_acc,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = cs,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = cs,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      },
   };
   VkDependencyInfo batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = mbs,
   };
   check("att_xfer_mw: admitted with ALLOW_ATT_WRITE_IMAGES | ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(
            &batched_dep, base | allow_att | allow_xfer),
         1);
   check("att_xfer_mw: rejected without ALLOW_ATT_WRITE_IMAGES",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep,
                                                 base | allow_xfer),
         0);
   check("att_xfer_mw: rejected without ALLOW_XFER_WRITE",
         hk_dependency_is_compute_stream_ssbo_ex(&batched_dep,
                                                 base | allow_att),
         0);

   mbs[0].srcStageMask = att_xfer_vi;
   check("att_xfer_mw: VERTEX_INPUT|att|xfer + MEMORY_WRITE admitted",
         hk_dependency_is_compute_stream_ssbo_ex(
            &batched_dep, base | allow_att | allow_xfer),
         1);

   mbs[0].srcStageMask = att_xfer | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   check("att_xfer_mw: FRAGMENT_SHADER + MEMORY_WRITE still rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &batched_dep, base | allow_att | allow_xfer),
         0);

   /* Image barrier variant with layout transition + att|xfer + MEMORY_WRITE. */
   VkImageMemoryBarrier2 att_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = att_xfer,
      .srcAccessMask = att_xfer_mw,
      .dstStageMask = dst_mix,
      .dstAccessMask = dst_mix_acc,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo img_batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mbs[1],
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_ib,
   };
   check("att_xfer_mw: image layout transition admitted with ALLOW_ATT|XFER|NON_CS",
         hk_dependency_is_compute_stream_ssbo_ex(
            &img_batched_dep, base | allow_att | allow_xfer | allow_non_cs),
         1);
   att_ib.srcStageMask = att_xfer | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   check("att_xfer_mw: image FRAGMENT_SHADER + MEMORY_WRITE rejected",
         hk_dependency_is_compute_stream_ssbo_ex(
            &img_batched_dep, base | allow_att | allow_xfer | allow_non_cs),
         0);

   /* Standalone non-CDM source classifier (hk_dependency_is_non_cdm_src_only). */
   VkMemoryBarrier2 non_cdm_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = att_xfer,
      .srcAccessMask = att_xfer_mw,
      .dstStageMask = dst_mix,
      .dstAccessMask = dst_mix_acc,
   };
   VkImageMemoryBarrier2 non_cdm_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = att_xfer,
      .srcAccessMask = att_xfer_mw,
      .dstStageMask = dst_mix,
      .dstAccessMask = dst_mix_acc,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   VkDependencyInfo non_cdm_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &non_cdm_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &non_cdm_ib,
   };
   check("non_cdm_src_only: att|xfer memory+same-layout image admitted",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, false, false),
         1);

   non_cdm_mb.srcStageMask = att_xfer_vi;
   check("non_cdm_src_only: VERTEX_INPUT|att|xfer admitted",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, false, false),
         1);
   non_cdm_mb.srcStageMask = att_xfer;

   /* Layout transitions require their corresponding cleanliness flag. */
   non_cdm_ib.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   non_cdm_ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   check("non_cdm_src_only: layout change rejected when allow_non_undef_layout=false",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, false, false),
         0);
   check("non_cdm_src_only: layout change admitted when allow_non_undef_layout=true",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, false, true),
         1);

   non_cdm_ib.srcAccessMask = 0;
   check("non_cdm_src_only: vis-only image rejected when allow_vis_image_layout=false",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, false, true),
         0);
   check("non_cdm_src_only: vis-only image admitted when allow_vis_image_layout=true",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, true, false),
         1);

   non_cdm_ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("non_cdm_src_only: UNDEFINED rejected when allow_undef_images=false",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, false, true, true), 0);
   check("non_cdm_src_only: UNDEFINED admitted when allow_undef_images=true",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, false, false),
         1);

   non_cdm_ib.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
   check("non_cdm_src_only: PREINITIALIZED rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
   non_cdm_ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   non_cdm_ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("non_cdm_src_only: newLayout=UNDEFINED rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
   non_cdm_ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   non_cdm_ib.srcAccessMask = att_xfer_mw;

   /* Forbidden producer stages, vis-only memory barriers, and host/fetch
    * accesses all reject. */
   const VkPipelineStageFlags2 bad_src_stages[] = {
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_2_HOST_BIT,
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_src_stages); ++i) {
      non_cdm_mb.srcStageMask = att_xfer | bad_src_stages[i];
      check("non_cdm_src_only: forbidden srcStage rejected",
            hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true),
            0);
   }
   non_cdm_mb.srcStageMask = att_xfer;

   non_cdm_mb.srcAccessMask = 0;
   check("non_cdm_src_only: vis-only memory barrier rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
   non_cdm_mb.srcAccessMask = att_xfer_mw;

   non_cdm_mb.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   check("non_cdm_src_only: DESCRIPTOR_BUFFER_READ rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
   non_cdm_mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   check("non_cdm_src_only: HOST_READ rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
   non_cdm_mb.dstAccessMask = dst_mix_acc;
   non_cdm_mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   check("non_cdm_src_only: HOST dstStage rejected",
         hk_dependency_is_non_cdm_src_only(&non_cdm_dep, true, true, true), 0);
}

static void
test_coherent_xfer_allow_clean_images(void)
{
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   check("coherent_xfer: TRANSFER_SRC_OPTIMAL rejected without ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                     HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC),
         0);
   check("coherent_xfer: TRANSFER_SRC_OPTIMAL admitted with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         1);

   ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   check("coherent_xfer: TRANSFER_SRC_OPTIMAL oldLayout admitted with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                     HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         1);

   ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   ib.srcAccessMask = 0;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   ib.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   check("coherent_xfer: UNDEFINED rejected under OPTIMAL_IMG_STREAM without ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_OPTIMAL_IMG_STREAM),
         0);
   check("coherent_xfer: UNDEFINED admitted under OPTIMAL_IMG_STREAM with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_OPTIMAL_IMG_STREAM |
                     HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         1);

   ib.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
   check("coherent_xfer: PREINITIALIZED rejected even with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
   check("coherent_xfer: ZERO_INITIALIZED_EXT rejected even with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   check("coherent_xfer: newLayout UNDEFINED rejected even with ALLOW_CLEAN_IMAGES",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         0);

   ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   check("coherent_xfer: TRANSFER_DST write still rejected under OPTIMAL_IMG_STREAM",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_OPTIMAL_IMG_STREAM |
                     HK_COHERENT_XFER_ALLOW_CLEAN_IMAGES),
         0);
}

static void
test_coherent_xfer_allow_vis_only(void)
{
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkBufferMemoryBarrier2 bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = mb.srcStageMask,
      .srcAccessMask = 0,
      .dstStageMask = mb.dstStageMask,
      .dstAccessMask = mb.dstAccessMask,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb,
   };

   check("coherent_xfer: vis-only compute barrier rejected without ALLOW_VIS_ONLY",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                     HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                     HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
   check("coherent_xfer: vis-only compute barrier admitted with ALLOW_VIS_ONLY",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_ATT_WRITE |
                     HK_COHERENT_XFER_ALLOW_XFER_STAGE_SRC |
                     HK_COHERENT_XFER_ALLOW_MEMORY_READ |
                     HK_COHERENT_XFER_ALLOW_VIS_ONLY),
         1);

   /* Negative: pure graphics / TOP_OF_PIPE srcStage does not qualify. */
   mb.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   bb.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   check("coherent_xfer: vis-only without CDM/xfer srcStage rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY),
         0);
   mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   bb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

   /* Negative: exec-only (dstAccess == 0) rejected. */
   mb.dstAccessMask = 0;
   bb.dstAccessMask = 0;
   check("coherent_xfer: exec-only rejected under ALLOW_VIS_ONLY",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY),
         0);

   /* Negative: disallowed dst accesses and HOST stage stay rejected. */
   mb.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   bb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   check("coherent_xfer: vis-only DESCRIPTOR_BUFFER_READ rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY |
                     HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);

   mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
   check("coherent_xfer: vis-only MEMORY_READ requires ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY),
         0);
   check("coherent_xfer: vis-only MEMORY_READ admitted with ALLOW_MEMORY_READ",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY |
                     HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         1);

   mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   check("coherent_xfer: vis-only HOST srcStage rejected",
         hk_dependency_is_coherent_xfer_barrier_ex(
            &dep, HK_COHERENT_XFER_ALLOW_VIS_ONLY |
                     HK_COHERENT_XFER_ALLOW_MEMORY_READ),
         0);
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-reason-name-oob") == 0)
         check_reason_name_oob();
      else if (strcmp(argv[1], "--check-external-access") == 0)
         check_external_access();
      else if (strcmp(argv[1], "--check-external-queue-family") == 0)
         check_external_queue_family();
      else if (strcmp(argv[1], "--check-classify-null-args") == 0)
         check_classify_null_args();
      else if (strcmp(argv[1], "--check-classify-null-arrays") == 0)
         check_classify_null_arrays();
      else if (strcmp(argv[1], "--check-pure-ssbo-flags") == 0)
         check_pure_ssbo_flags();
      else if (strcmp(argv[1], "--check-pure-ssbo-null-arrays") == 0)
         check_pure_ssbo_null_arrays();
      else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         return 2;
      }
      printf("hk_barrier %s: %u checks, %u failures\n", argv[1], tests,
             failures);
      return failures ? EXIT_FAILURE : EXIT_SUCCESS;
   }

   test_scopes();
   test_sides_and_writes();
   test_read_only_attachments();
   test_resources_and_fallbacks();
   test_local_read();
   test_input_attachment_may_read();
   test_local_read_zs_loop();
   test_pure_compute_ssbo();
   test_compute_stream_ssbo();
   test_deferrable_xfer_visibility();
   test_xfer_only();
   test_render_stores();
   test_deferrable_xfer_visibility_flags();
   test_preprocess_lowering();
   test_compute_stream_ssbo_layout_and_xfer_dst();
   test_buffer_barrier_all_gfx_and_conditional_indirect();
   test_conditional_rendering_and_clean_image_flags();
   test_non_cdm_src_only_and_att_mem_write_barriers();
   test_coherent_xfer_allow_clean_images();
   test_coherent_xfer_allow_vis_only();
   check_reason_name_oob();
   check_external_access();
   check_external_queue_family();
   check_classify_null_args();
   check_classify_null_arrays();
   check_pure_ssbo_flags();
   check_pure_ssbo_null_arrays();
   printf("hk_barrier: %u checks, %u failures\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
