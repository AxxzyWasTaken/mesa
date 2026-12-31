/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Task and mesh shaders whose descriptors may be written after a draw was
 * recorded, on every chip with mesh shaders. Until a sampler, an image view or
 * a texel buffer needs it, the emulation that such a descriptor could ask for
 * must stay out of them:
 *
 *  1. They sample as often as the same shaders with descriptors that are fixed
 *     at recording, and their indirect draws record the same streams.
 *  2. When something needs an emulation after recording, submission exchanges
 *     the program of every launch and nothing else in its record.
 *  3. The new mesh program loads what the recorded one did: on G17P and its
 *     siblings also which launch of the draw it is, in the word ahead of the
 *     root (HK_MESH_LAUNCHES_MAX).
 *  4. Task and mesh shaders that run as kernels ahead of the render are
 *     exchanged as well, wherever batching moved their launches. The mesh
 *     kernels of G17P and its siblings are not: they have every emulation.
 *  5. The twin for sampler LOD biases adds one to every sample, also to those
 *     that emulate a border colour.
 *
 * Nothing runs on the GPU, so this wants the no-op DRM shim.
 *
 * Exit status 0 = pass, 77 = no task shaders on this device.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_nir_lower_image_view_min_lod.h"
#include "hk_nir_lower_mesh.h"
#include "hk_nir_sampler_bias.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"
#include "util/simple_mtx.h"

#include "hk_late_desc_lazy_mesh_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

/* A failure that leaves the remaining cases worth running. */
static unsigned failed;
#define EXPECT(x, ...)                                                         \
   do {                                                                        \
      if (!(x)) {                                                              \
         printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #x);                 \
         printf(__VA_ARGS__);                                                  \
         printf("\n");                                                         \
         failed++;                                                             \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumerateDeviceExtensionProperties)    \
   X(EnumeratePhysicalDevices) X(GetDeviceProcAddr)                            \
   X(GetPhysicalDeviceMemoryProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateDescriptorSets) X(AllocateMemory)       \
   X(BeginCommandBuffer) X(BindBufferMemory) X(BindImageMemory)                \
   X(CmdBeginRendering) X(CmdBindDescriptorSets) X(CmdBindPipeline)            \
   X(CmdDrawMeshTasksEXT) X(CmdDrawMeshTasksIndirectEXT) X(CmdEndRendering)    \
   X(CmdPushConstants) X(CreateBuffer) X(CreateBufferView)                     \
   X(CreateCommandPool) X(CreateDescriptorPool) X(CreateDescriptorSetLayout)   \
   X(CreateGraphicsPipelines) X(CreateImage) X(CreateImageView)                \
   X(CreatePipelineLayout) X(CreateSampler) X(CreateShaderModule)              \
   X(DestroyBuffer) X(DestroyBufferView) X(DestroyCommandPool)                 \
   X(DestroyDescriptorPool) X(DestroyDescriptorSetLayout) X(DestroyDevice)     \
   X(DestroyImage) X(DestroyImageView) X(DestroyPipeline)                      \
   X(DestroyPipelineLayout) X(DestroySampler) X(DestroyShaderModule)           \
   X(EndCommandBuffer) X(FreeCommandBuffers) X(FreeMemory)                     \
   X(GetBufferMemoryRequirements) X(GetImageMemoryRequirements)                \
   X(UpdateDescriptorSets)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;

/* How often each compiled program samples, by its statistics. */
static struct compiled {
   struct agx2_stats stats;
   unsigned texture_ops;
} compiled[4096];
static unsigned compiled_count;
static simple_mtx_t compiled_lock = SIMPLE_MTX_INITIALIZER;

static bool
count_texture_op(nir_builder *b, nir_tex_instr *tex, void *count)
{
   ++*(unsigned *)count;
   return false;
}

static unsigned
count_texture_ops(nir_shader *nir)
{
   unsigned count = 0;
   nir_shader_tex_pass(nir, count_texture_op, nir_metadata_all, &count);
   return count;
}

static bool
note_compiled(bool ok, unsigned texture_ops, const struct agx_shader_part *part)
{
   if (ok) {
      simple_mtx_lock(&compiled_lock);
      CHECK(compiled_count < ARRAY_SIZE(compiled));
      compiled[compiled_count++] = (struct compiled){
         .stats = part->info.stats,
         .texture_ops = texture_ops,
      };
      simple_mtx_unlock(&compiled_lock);
   }
   return ok;
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   const unsigned count = count_texture_ops(nir);
   return note_compiled(__real_agx_compile_shader_nir(nir, key, out), count,
                        out);
}

__typeof__(agx_compile_shader_nir_capture) __real_agx_compile_shader_nir_capture,
                                           __wrap_agx_compile_shader_nir_capture;
bool
__wrap_agx_compile_shader_nir_capture(nir_shader *nir, struct agx_shader_key *key,
                                      struct agx_shader_part *out,
                                      struct blob *blob)
{
   const unsigned count = count_texture_ops(nir);
   return note_compiled(
      __real_agx_compile_shader_nir_capture(nir, key, out, blob), count, out);
}

__typeof__(agx_compile_shader_nir_capture_ex)
   __real_agx_compile_shader_nir_capture_ex,
   __wrap_agx_compile_shader_nir_capture_ex;
bool
__wrap_agx_compile_shader_nir_capture_ex(nir_shader *nir,
                                         struct agx_shader_key *key,
                                         struct agx_shader_part *out,
                                         struct blob *blob, nir_shader **post_opt)
{
   const unsigned count = count_texture_ops(nir);
   return note_compiled(__real_agx_compile_shader_nir_capture_ex(
                           nir, key, out, blob, post_opt),
                        count, out);
}

static unsigned
texture_ops(const struct hk_shader *s)
{
   int found = -1;
   simple_mtx_lock(&compiled_lock);
   for (unsigned i = 0; i < compiled_count; ++i) {
      if (!memcmp(&compiled[i].stats, &s->b.info.stats,
                  sizeof(s->b.info.stats)))
         found = compiled[i].texture_ops;
   }
   simple_mtx_unlock(&compiled_lock);
   CHECK(found >= 0);
   return found;
}

/* Samples that the emulation of LOD biases was run on, and those of them that
 * it left without one. */
static unsigned bias_samples, unbiased_samples;

static bool
count_bias_sample(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if ((tex->op == nir_texop_txb || tex->op == nir_texop_txl) &&
       !tex->is_shadow) {
      p_atomic_inc(&bias_samples);
      if (!(tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS))
         p_atomic_inc(&unbiased_samples);
   }
   return false;
}

__typeof__(hk_nir_lower_g17p_sampler_bias_post_desc)
   __real_hk_nir_lower_g17p_sampler_bias_post_desc,
   __wrap_hk_nir_lower_g17p_sampler_bias_post_desc;
bool
__wrap_hk_nir_lower_g17p_sampler_bias_post_desc(nir_shader *nir,
                                                unsigned descriptor_generation,
                                                bool gen10_alt_border)
{
   const bool progress = __real_hk_nir_lower_g17p_sampler_bias_post_desc(
      nir, descriptor_generation, gen10_alt_border);
   nir_shader_tex_pass(nir, count_bias_sample, nir_metadata_all, NULL);
   return progress;
}

/* What the mesh and task programs generated by a submission load. */
static struct program {
   bool object;
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count;
} programs[256];
static unsigned program_count;
static bool capturing;

static void
capture(bool object, const struct agx3_ioto_uniform_range *ranges, size_t count)
{
   if (!capturing)
      return;
   CHECK(program_count < ARRAY_SIZE(programs));
   struct program *p = &programs[program_count++];
   CHECK(count <= ARRAY_SIZE(p->ranges));
   p->object = object;
   p->count = count;
   memcpy(p->ranges, ranges, count * sizeof(*ranges));
}

__typeof__(hk_agx3_g17p_graphics_program_template_generate)
   __real_hk_agx3_g17p_graphics_program_template_generate,
   __wrap_hk_agx3_g17p_graphics_program_template_generate;
bool
__wrap_hk_agx3_g17p_graphics_program_template_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program)
{
   if (!desc->fragment)
      capture(false, desc->uniform_ranges, desc->uniform_range_count);
   return __real_hk_agx3_g17p_graphics_program_template_generate(chip, desc,
                                                                 program);
}

__typeof__(agx3_g17g_mesh_program_upload) __real_agx3_g17g_mesh_program_upload,
                                          __wrap_agx3_g17g_mesh_program_upload;
bool
__wrap_agx3_g17g_mesh_program_upload(
   enum agx_chip chip, const struct agx3_g17p_graphics_program_desc *desc,
   bool object, struct agx3_g17g_mesh_body_cache *cache, void *dst,
   size_t capacity, size_t *written)
{
   capture(object, desc->uniform_ranges, desc->uniform_range_count);
   return __real_agx3_g17g_mesh_program_upload(chip, desc, object, cache, dst,
                                               capacity, written);
}

/* The driver's own kernels that a recording launches. */
static unsigned helper_kernels;

__typeof__(hk_dispatch_precomp) __real_hk_dispatch_precomp,
                                __wrap_hk_dispatch_precomp;
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   helper_kernels++;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

enum task { NO_TASK, TASK, TASK_WRITES };

static const struct test_case {
   const char *name;
   enum task task;
   bool query;
   bool conservative;
} cases[] = {
   {"mesh"},
   {"mesh with a ray query", .query = true},
   {"task and mesh", TASK},
   {"task that writes and mesh", TASK_WRITES},
   {"conservative mesh", .conservative = true},
   {"conservative task and mesh", TASK, .conservative = true},
};

/* Whether the mesh shader runs as a kernel: under conservative rasterization,
 * and with ray queries on G17P and its siblings. */
static bool
mesh_in_compute(const struct hk_device *hk, const struct test_case *t)
{
   return t->conservative || (t->query && agx_chip_gen1_mesh(hk->dev.chip));
}

enum need {
   BORDER,
   MINMAX,
   MIN_LOD,
   LOD_BIAS,
   LONG_TEXEL,
   EVERYTHING,
   NEEDS,
};
static const char *const need_name[NEEDS] = {
   "border", "minmax", "min_lod", "lod_bias", "long_texel", "everything",
};

#define SIZE 64
/* The samples and the texel fetch of the shaders. */
#define TEXTURE_OPS 9
#define DRAWS       4
#define TEXELS_AT   0
#define TARGET_AT   4096
#define GRIDS_AT    8192
#define GRID_STRIDE 16
#define BUFFER_B    12288

/* Descriptors that are fixed at recording, and that are not. */
enum { FIXED, LATE, LAYOUTS };
static VkPipelineLayout layouts[LAYOUTS];
static VkDescriptorSet sets[LAYOUTS];
static VkBuffer buffer;

enum { COLOR, TEXTURE, IMAGES };
static struct {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
} images[IMAGES];

static VkDeviceMemory
allocate(VkMemoryRequirements reqs)
{
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          !(reqs.memoryTypeBits & (1u << type)))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

static void
create_images(void)
{
   for (unsigned i = 0; i < IMAGES; ++i) {
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = i == COLOR ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                             : VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VK(vk.CreateImage(dev, &ici, NULL, &images[i].image));
      VkMemoryRequirements reqs;
      vk.GetImageMemoryRequirements(dev, images[i].image, &reqs);
      images[i].memory = allocate(reqs);
      VK(vk.BindImageMemory(dev, images[i].image, images[i].memory, 0));
      const VkImageViewCreateInfo vci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = images[i].image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ici.format,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VK(vk.CreateImageView(dev, &vci, NULL, &images[i].view));
   }
}

static void
create_sets(VkSampler sampler, VkBufferView texels,
            VkDescriptorSetLayout set_layouts[LAYOUTS], VkDescriptorPool *pool)
{
   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   VkDescriptorPoolSize sizes[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i)
      sizes[i] = (VkDescriptorPoolSize){types[i], LAYOUTS};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = LAYOUTS,
      .poolSizeCount = ARRAY_SIZE(sizes),
      .pPoolSizes = sizes,
   };
   VK(vk.CreateDescriptorPool(dev, &dpci, NULL, pool));

   for (unsigned l = 0; l < LAYOUTS; ++l) {
      const VkDescriptorBindingFlags late =
         l == LATE ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
      const VkDescriptorBindingFlags flags[ARRAY_SIZE(types)] = {late, late};
      const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(flags),
         .pBindingFlags = flags,
      };
      VkDescriptorSetLayoutBinding bindings[ARRAY_SIZE(types)];
      for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
         bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = types[i],
            .descriptorCount = 1,
            .stageFlags =
               VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
         };
      }
      const VkDescriptorSetLayoutCreateInfo slci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags_info,
         .flags =
            l == LATE
               ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0,
         .bindingCount = ARRAY_SIZE(bindings),
         .pBindings = bindings,
      };
      VK(vk.CreateDescriptorSetLayout(dev, &slci, NULL, &set_layouts[l]));
      const VkPushConstantRange push = {VK_SHADER_STAGE_MESH_BIT_EXT, 0, 8};
      const VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layouts[l],
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &push,
      };
      VK(vk.CreatePipelineLayout(dev, &plci, NULL, &layouts[l]));
      const VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = *pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layouts[l],
      };
      VK(vk.AllocateDescriptorSets(dev, &dsai, &sets[l]));

      const VkDescriptorImageInfo image_info = {
         sampler, images[TEXTURE].view, VK_IMAGE_LAYOUT_GENERAL};
      const VkDescriptorBufferInfo buffer_info = {buffer, TARGET_AT, 4096};
      VkWriteDescriptorSet writes[ARRAY_SIZE(types)];
      for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
         writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[l],
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = types[i],
            .pImageInfo = &image_info,
            .pBufferInfo = &buffer_info,
            .pTexelBufferView = &texels,
         };
      }
      vk.UpdateDescriptorSets(dev, ARRAY_SIZE(writes), writes, 0, NULL);
   }
}

static VkPipeline
create_pipeline(const struct test_case *t, VkPipelineLayout layout)
{
   const uint32_t writes = t->task == TASK_WRITES;
   const VkSpecializationMapEntry entry = {0, 0, 4};
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1,
      .pMapEntries = &entry,
      .dataSize = sizeof(writes),
      .pData = &writes,
   };
   struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } code[3] = {
      {VK_SHADER_STAGE_FRAGMENT_BIT, lazy_mesh_frag, sizeof(lazy_mesh_frag)},
      {VK_SHADER_STAGE_MESH_BIT_EXT, lazy_mesh_mesh, sizeof(lazy_mesh_mesh)},
      {VK_SHADER_STAGE_TASK_BIT_EXT, lazy_mesh_task, sizeof(lazy_mesh_task)},
   };
   if (t->task) {
      code[1].code = lazy_mesh_payload_mesh;
      code[1].size = sizeof(lazy_mesh_payload_mesh);
   } else if (t->query) {
      code[1].code = lazy_mesh_query_mesh;
      code[1].size = sizeof(lazy_mesh_query_mesh);
   }

   const unsigned stage_count = t->task ? 3 : 2;
   VkShaderModule modules[3];
   VkPipelineShaderStageCreateInfo stages[3];
   for (unsigned i = 0; i < stage_count; ++i) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = code[i].size,
         .pCode = code[i].code,
      };
      VK(vk.CreateShaderModule(dev, &info, NULL, &modules[i]));
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = code[i].stage,
         .module = modules[i],
         .pName = "main",
         .pSpecializationInfo =
            code[i].stage == VK_SHADER_STAGE_TASK_BIT_EXT ? &spec : NULL,
      };
   }

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = t->conservative ? &conservative : NULL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blending = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = stage_count,
      .pStages = stages,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline));
   for (unsigned i = 0; i < stage_count; ++i)
      vk.DestroyShaderModule(dev, modules[i], NULL);
   return pipeline;
}

/* What recording the draws of a case came to. */
struct recording {
   VkCommandBuffer cmd;
   struct hk_api_shader *task, *mesh;
   struct {
      uint32_t cmds, calls, stream_B, helper_kernels, skips, batched;
   } cost;
};

/* One direct draw, then DRAWS indirect ones by one command. */
static struct recording
record(VkCommandPool pool, VkPipeline pipeline, unsigned layout)
{
   struct recording r = {0};
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .commandBufferCount = 1,
   };
   VK(vk.AllocateCommandBuffers(dev, &cbai, &r.cmd));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK(vk.BeginCommandBuffer(r.cmd, &begin));
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = images[COLOR].view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   vk.CmdBeginRendering(r.cmd, &rendering);
   vk.CmdBindPipeline(r.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdBindDescriptorSets(r.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            layouts[layout], 0, 1, &sets[layout], 0, NULL);
   const uint32_t scene[2] = {0};
   vk.CmdPushConstants(r.cmd, layouts[layout], VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                       sizeof(scene), scene);
   vk.CmdDrawMeshTasksEXT(r.cmd, 4, 1, 1);

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, r.cmd);
   const struct hk_cs *cs = cmd->current_cs.gfx;
   CHECK(cs && !vk_command_buffer_has_error(&cmd->vk));
   const uint32_t cmds = cs->stats.cmds, calls = cs->stats.calls;
   const uint8_t *start = cs->current;
   helper_kernels = 0;
   vk.CmdDrawMeshTasksIndirectEXT(r.cmd, buffer, GRIDS_AT, DRAWS, GRID_STRIDE);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   if (cs == cmd->current_cs.gfx) {
      r.cost.cmds = cs->stats.cmds - cmds;
      r.cost.calls = cs->stats.calls - calls;
      r.cost.stream_B = (const uint8_t *)cs->current - start;
   }
   r.cost.helper_kernels = helper_kernels;
   if (cmd->current_cs.pre_gfx)
      r.cost.skips = cmd->current_cs.pre_gfx->g17p_mesh_skip_pending.count;
   r.cost.batched = cmd->mesh_cons_batch.draws;
   r.task = cmd->state.gfx.shaders[MESA_SHADER_TASK];
   r.mesh = cmd->state.gfx.shaders[MESA_SHADER_MESH];
   vk.CmdEndRendering(r.cmd);
   VK(vk.EndCommandBuffer(r.cmd));
   return r;
}

/* The program with the application's code: the one that draws, or the kernel
 * of a task shader, whose record a program of the driver replays on M5. */
static const struct hk_shader *
app_variant(const struct hk_api_shader *api)
{
   const struct hk_shader *s = &api->variants[0];
   return api->vk.stage == MESA_SHADER_TASK && s->info.mesh.m5_task_replay
             ? &api->variants[HK_TASK_VARIANT_SW] : s;
}

static bool
is_kernel(const struct hk_lazy_twin_site *site)
{
   return site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT ||
          site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT;
}

/* The object and mesh programs in the state record of a mesh launch. */
#define OBJECT_PROGRAM_AT 20
#define MESH_PROGRAM_AT   28
#define PROGRAM_B         8

#define RECORD_MAX_B MAX2(AGX_VDM_MESH_STATE_LENGTH, AGX3_CDM_DIRECT_LAUNCH_SIZE)

static size_t
record_size(const struct hk_lazy_twin_site *site)
{
   return site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT
             ? AGX3_CDM_DIRECT_LAUNCH_SIZE
          : site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT
             ? 16 : AGX_VDM_MESH_STATE_LENGTH;
}

static void
set_need(enum need need, bool on)
{
   VK_FROM_HANDLE(hk_device, hk, dev);
   VK_FROM_HANDLE(hk_descriptor_set, set, sets[LATE]);
   struct hk_physical_device *pdev =
      container_of(hk->vk.physical, struct hk_physical_device, vk);
   if (need == BORDER) {
      p_atomic_set(&pdev->border_emulation, on);
      __atomic_store_n(&set->border_sampler_flags,
                       on ? HK_BORDER_SAMPLER_CUSTOM : 0, __ATOMIC_RELEASE);
   }
   if (need == MINMAX) {
      p_atomic_set(&pdev->minmax_emulation, on);
      __atomic_store_n(&set->has_minmax_sampler, on, __ATOMIC_RELEASE);
   }
   if (need == MIN_LOD)
      p_atomic_set(&pdev->min_lod_emulation_mask, on ? HK_MIN_LOD_ALL_MASK : 0);
   if (need == LOD_BIAS)
      p_atomic_set(&pdev->lod_bias_emulation, on ? HK_LOD_BIAS_EMU_MASK : 0);
   if (need == LONG_TEXEL)
      p_atomic_set(&pdev->long_texel_buffer, on);
}

static bool
site_needs(const struct hk_lazy_twin_site *site, enum need need)
{
   switch (need) {
   case BORDER: return site->needs_border;
   case MINMAX: return site->needs_minmax;
   case MIN_LOD: return site->min_lod_unemulated_mask != 0;
   case LOD_BIAS: return site->lod_bias_trigger_mask != 0;
   case LONG_TEXEL: return site->long_texel_trigger_mask != 0;
   default: return true;
   }
}

static const struct agx3_ioto_uniform_range *
find_range(const struct program *p, uint64_t address)
{
   for (unsigned i = 0; i < p->count; ++i) {
      if (p->ranges[i].address == address)
         return &p->ranges[i];
   }
   return NULL;
}

/* The mesh program that submission generated for launch `launch` of a draw. */
static void
check_mesh_program(const struct hk_device *hk, const struct program *p,
                   const struct hk_shader *twin, unsigned site, unsigned launch)
{
   for (unsigned i = 0; i < p->count; ++i) {
      for (unsigned j = 0; j < i; ++j) {
         const struct agx3_ioto_uniform_range *a = &p->ranges[i];
         const struct agx3_ioto_uniform_range *b = &p->ranges[j];
         EXPECT(a->start_halfs + a->size_halfs <= b->start_halfs ||
                   b->start_halfs + b->size_halfs <= a->start_halfs,
                "site %u: ranges %u and %u overlap", site, i, j);
      }
   }
   EXPECT(find_range(p, hk->rodata.indexed_heap_pointers),
          "site %u: no heap pointers", site);
   if (!agx_chip_gen1_mesh(hk->dev.chip))
      return;

   const struct agx3_ioto_uniform_range *r =
      find_range(p, hk->rodata.mesh_launch_indices + 4ull * launch);
   EXPECT(r, "site %u: does not load that it is launch %u", site, launch);
   if (r)
      EXPECT(r->start_halfs == twin->info.agx3_root_uniform - 4 &&
                r->size_halfs == 2,
             "site %u: the launch is in halves %u+%u, the root in %u", site,
             r->start_halfs, r->size_halfs, twin->info.agx3_root_uniform);
}

/* A launch that submission is to patch must be in a stream that executes, not
 * in the side stream that a batch recorded it into. */
static bool
in_live_stream(struct hk_cmd_buffer *cmd, const struct hk_lazy_twin_site *site)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      const uint8_t *record = site->record;
      if (cs == site->cs)
         return cs->stream_linked || (record >= (const uint8_t *)cs->start &&
                                      record < (const uint8_t *)cs->current);
   }
   return false;
}

/* The emulation that `need` stands for is wanted after the draws of `r` were
 * recorded. */
static void
check_patch(const struct test_case *t, const struct recording *r,
            enum need need)
{
   VK_FROM_HANDLE(hk_device, hk, dev);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, r->cmd);
   const bool gen1 = agx_chip_gen1_mesh(hk->dev.chip);
   const unsigned count = hk_lazy_twin_site_count(&cmd->lazy_twin_sites);

   /* Which launches there are to patch. */
   unsigned mesh_sites = 0, mesh_kernels = 0, objects = 0, task_kernels = 0;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, i);
      const bool mesh = site->ref == r->mesh->lazy_twin_ref;
      CHECK(mesh || (r->task && site->ref == r->task->lazy_twin_ref));
      if (is_kernel(site)) {
         ++*(mesh ? &mesh_kernels : &task_kernels);
         EXPECT(in_live_stream(cmd, site), "site %u", i);
      } else
         ++*(mesh ? &mesh_sites : &objects);
   }
   /* A grid in GPU memory, and that of any task shader on Gen1, takes as many
    * launches as there can be. */
   const unsigned direct_launches = gen1 && t->task ? HK_MESH_LAUNCHES_MAX : 1;
   const unsigned indirect_launches = gen1 ? HK_MESH_LAUNCHES_MAX : 1;
   const bool task_kernel = gen1 ? t->task != NO_TASK : t->task == TASK_WRITES;
   if (!mesh_in_compute(hk, t)) {
      EXPECT(mesh_sites == direct_launches + DRAWS * indirect_launches,
             "%u mesh launches", mesh_sites);
      EXPECT(mesh_kernels == 0, "%u mesh kernels", mesh_kernels);
      EXPECT(objects == (t->task && !task_kernel ? 1 + DRAWS : 0),
             "%u task programs", objects);
      EXPECT(task_kernels == (task_kernel ? 1 + DRAWS : 0), "%u task kernels",
             task_kernels);
   } else {
      /* The mesh kernel of Gen1 has the emulation, and the driver's geometry
       * shader draws. */
      EXPECT(mesh_sites == 0, "%u mesh launches", mesh_sites);
      EXPECT(mesh_kernels == (gen1 ? 0 : 1 + DRAWS), "%u mesh kernels",
             mesh_kernels);
      EXPECT(task_kernels + objects == (t->task ? 1 + DRAWS : 0),
             "%u task kernels", task_kernels);
   }

   uint8_t(*before)[RECORD_MAX_B] = calloc(MAX2(count, 1), sizeof(*before));
   uint8_t(*after)[RECORD_MAX_B] = calloc(MAX2(count, 1), sizeof(*after));
   CHECK(before && after);
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, i);
      memcpy(before[i], site->record, record_size(site));
   }

   /* Nothing needs an emulation yet. */
   struct vk_command_buffer *cmd_vk = &cmd->vk;
   VK(hk_submit_patch_lazy_twin_sites(hk, &cmd_vk, 1, false));
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, i);
      EXPECT(!memcmp(before[i], site->record, record_size(site)),
             "site %u changed for nothing", i);
   }

   const bool force = need == EVERYTHING;
   set_need(need, true);
   /* Compile the twins first: that builds programs as well. */
   struct hk_api_shader *twins[2] = {r->mesh, r->task};
   for (unsigned i = 0; i < 2; ++i) {
      if (!twins[i])
         continue;
      twins[i] = hk_resolve_emulation_twin_ex(hk, twins[i], force,
                                              need == BORDER || force,
                                              need == MINMAX || force);
      CHECK(twins[i]);
   }
   if (need == LOD_BIAS) {
      /* A mesh shader that traces rays has no twins before M5. */
      if (t->task || !t->query || !gen1)
         EXPECT(p_atomic_read(&bias_samples), "no sample was looked at");
      /* The twins still leave out all other emulation. */
      for (unsigned i = 0; i < 2; ++i) {
         if (!twins[i])
            continue;
         const unsigned ops = texture_ops(app_variant(twins[i]));
         EXPECT(ops == TEXTURE_OPS, "%u texture ops with LOD biases", ops);
      }
   }
   EXPECT(!p_atomic_read(&unbiased_samples), "%u of %u samples lack the bias",
          p_atomic_read(&unbiased_samples), p_atomic_read(&bias_samples));
   program_count = 0;
   capturing = true;
   const VkResult result =
      hk_submit_patch_lazy_twin_sites(hk, &cmd_vk, 1, force);
   capturing = false;
   EXPECT(result == VK_SUCCESS, "submission fails: %d", result);
   if (result != VK_SUCCESS)
      goto out;

   unsigned next_program = 0, next_launch = 0, launch_count = 0;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, i);
      const bool mesh = site->ref == r->mesh->lazy_twin_ref;
      const size_t size = record_size(site);
      memcpy(after[i], site->record, size);
      if (!site_needs(site, need)) {
         EXPECT(!memcmp(before[i], after[i], size), "site %u changed", i);
         continue;
      }

      const struct hk_api_shader *twin = twins[!mesh];
      EXPECT(twin != (mesh ? r->mesh : r->task), "site %u: no twin", i);

      /* The program, from where to where in the record. */
      size_t first = 0, end = 16;
      if (!is_kernel(site)) {
         first = mesh ? MESH_PROGRAM_AT : OBJECT_PROGRAM_AT;
         end = first + PROGRAM_B;
      }
      EXPECT(memcmp(before[i] + first, after[i] + first, end - first),
             "site %u keeps its program", i);
      /* The two programs of one record have a site each. */
      for (size_t b = 0; b < size; ++b) {
         const bool other = !is_kernel(site) && objects &&
                            b >= OBJECT_PROGRAM_AT &&
                            b < MESH_PROGRAM_AT + PROGRAM_B;
         EXPECT((b >= first && b < end) || other || before[i][b] == after[i][b],
                "site %u changed at byte %zu", i, b);
      }
      if (is_kernel(site))
         continue;

      const struct hk_shader *s = &twin->variants[0];
      if (next_program >= program_count) {
         EXPECT(false, "site %u: no program was generated", i);
         continue;
      }
      const struct program *p = &programs[next_program++];
      if (mesh) {
         EXPECT(!p->object, "site %u: not a mesh program", i);
         check_mesh_program(hk, p, s, i, next_launch);
         /* The launches of a draw follow each other. */
         next_launch = (next_launch + 1) % (launch_count++ < direct_launches
                                               ? direct_launches
                                               : indirect_launches);
         /* A constant program that names its own address is generated again
          * once that is known. */
         while (next_program < program_count && gen1 &&
                programs[next_program].count == p->count &&
                !memcmp(programs[next_program].ranges, p->ranges,
                        p->count * sizeof(p->ranges[0])))
            next_program++;
      } else {
         EXPECT(p->object, "site %u: not a task program", i);
         EXPECT(find_range(p, hk->rodata.indexed_heap_pointers),
                "site %u: no heap pointers", i);
      }
      for (unsigned j = 0; mesh && j < i; ++j) {
         const struct hk_lazy_twin_site *other_site =
            hk_lazy_twin_site_at(&cmd->lazy_twin_sites, j);
         EXPECT(is_kernel(other_site) || site->ref != other_site->ref ||
                   !site_needs(other_site, need) || !gen1 ||
                   memcmp(after[i] + first, after[j] + first, end - first),
                "sites %u and %u share a program", i, j);
      }
   }
   EXPECT(next_program == program_count, "%u programs for %u launches",
          program_count, next_program);

   /* The same command buffer again. */
   VK(hk_submit_patch_lazy_twin_sites(hk, &cmd_vk, 1, force));
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, i);
      EXPECT(!memcmp(after[i], site->record, record_size(site)),
             "site %u was patched again", i);
   }

out:
   set_need(need, false);
   free(before);
   free(after);
}

/* The shader with late descriptors next to the one without. */
static bool
check_cost(const char *stage, const struct hk_shader *l,
           const struct hk_shader *f)
{
   const unsigned late_ops = texture_ops(l), fixed_ops = texture_ops(f);
   const unsigned late_instrs = l->b.info.stats.instrs;
   const unsigned fixed_instrs = f->b.info.stats.instrs;
   printf("  %s: %u texture ops and %u instructions, %u and %u with fixed "
          "descriptors\n", stage, late_ops, late_instrs, fixed_ops,
          fixed_instrs);
   EXPECT(fixed_ops == TEXTURE_OPS, "%u texture ops", fixed_ops);
   EXPECT(late_ops == fixed_ops, "%u texture ops", late_ops);
   EXPECT(late_instrs <= fixed_instrs + fixed_instrs / 4, "%u instructions",
          late_instrs);
   return late_ops == fixed_ops;
}

static bool
has_extension(const VkExtensionProperties *props, uint32_t count,
              const char *name)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (!strcmp(props[i].extensionName, name))
         return true;
   }
   return false;
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(create_instance(&ici, NULL, &instance));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name);    \
   CHECK(vk.name);
   INSTANCE_FUNCTIONS(X)
#undef X
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);

   uint32_t prop_count = 0;
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &prop_count, NULL));
   VkExtensionProperties *props = calloc(prop_count, sizeof(*props));
   CHECK(props);
   VK(vk.EnumerateDeviceExtensionProperties(pdev, NULL, &prop_count, props));
   const char *extensions[] = {
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
   };
   if (!has_extension(props, prop_count, extensions[0])) {
      printf("no mesh shaders, skipping\n");
      free(props);
      vk.DestroyInstance(instance, NULL);
      return 77;
   }
   const bool query =
      has_extension(props, prop_count, VK_KHR_RAY_QUERY_EXTENSION_NAME);
   free(props);

   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR structures = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &ray_query,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
      .pNext = query ? &structures : NULL,
      .minLod = VK_TRUE,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = &min_lod,
      .taskShader = VK_TRUE,
      .meshShader = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &mesh,
      .descriptorIndexing = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .dynamicRendering = VK_TRUE,
      .maintenance4 = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk13,
      .features = {.multiDrawIndirect = VK_TRUE,
                   .vertexPipelineStoresAndAtomics = VK_TRUE},
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = query ? ARRAY_SIZE(extensions) : 3,
      .ppEnabledExtensionNames = extensions,
   };
   const VkResult created = vk.CreateDevice(pdev, &dci, NULL, &dev);
   if (created == VK_ERROR_FEATURE_NOT_PRESENT) {
      printf("no task shaders, skipping\n");
      vk.DestroyInstance(instance, NULL);
      return 77;
   }
   VK(created);
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
#undef X
   VK_FROM_HANDLE(hk_device, hk, dev);

   create_images();
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BUFFER_B,
      .usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK(vk.CreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   VkDeviceMemory memory = allocate(reqs);
   VK(vk.BindBufferMemory(dev, buffer, memory, 0));
   const VkBufferViewCreateInfo bvci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = buffer,
      .format = VK_FORMAT_R32G32B32A32_UINT,
      .offset = TEXELS_AT,
      .range = TARGET_AT - TEXELS_AT,
   };
   VkBufferView texels;
   VK(vk.CreateBufferView(dev, &bvci, NULL, &texels));
   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler;
   VK(vk.CreateSampler(dev, &sci, NULL, &sampler));
   VkDescriptorSetLayout set_layouts[LAYOUTS];
   VkDescriptorPool dpool;
   create_sets(sampler, texels, set_layouts, &dpool);
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cpool;
   VK(vk.CreateCommandPool(dev, &cpci, NULL, &cpool));

   for (enum need need = 0; need < EVERYTHING; ++need)
      set_need(need, false);

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      const struct test_case *t = &cases[c];
      if (t->query && !query) {
         printf("skip %s\n", t->name);
         continue;
      }
      p_atomic_set(&bias_samples, 0);
      p_atomic_set(&unbiased_samples, 0);
      VkPipeline pipelines[LAYOUTS];
      for (unsigned l = 0; l < LAYOUTS; ++l)
         pipelines[l] = create_pipeline(t, layouts[l]);
      for (enum need need = 0; need < NEEDS; ++need) {
         /* M5 samplers have MIN and MAX. */
         if (need == MINMAX && !agx_chip_gen1_mesh(hk->dev.chip))
            continue;
         const unsigned failed_before = failed;
         printf("%s, %s\n", t->name, need_name[need]);
         struct recording r[LAYOUTS];
         for (unsigned l = 0; l < LAYOUTS; ++l)
            r[l] = record(cpool, pipelines[l], l);

         const bool gen1 = agx_chip_gen1_mesh(hk->dev.chip);
         const bool in_compute = mesh_in_compute(hk, t);
         bool lazy = check_cost("mesh", app_variant(r[LATE].mesh),
                                app_variant(r[FIXED].mesh));
         if (t->task)
            lazy &= check_cost("task", app_variant(r[LATE].task),
                               app_variant(r[FIXED].task));
         if (!gen1 && in_compute)
            lazy &= check_cost("mesh kernel", hk_sw_mesh_variant(r[LATE].mesh),
                               hk_sw_mesh_variant(r[FIXED].mesh));
         EXPECT(!memcmp(&r[LATE].cost, &r[FIXED].cost, sizeof(r[0].cost)),
                "indirect draws take %u commands, %u calls, %u bytes, %u "
                "kernels, %u queued skips and %u batched draws, %u, %u, %u, "
                "%u, %u and %u with fixed descriptors",
                r[LATE].cost.cmds, r[LATE].cost.calls, r[LATE].cost.stream_B,
                r[LATE].cost.helper_kernels, r[LATE].cost.skips,
                r[LATE].cost.batched, r[FIXED].cost.cmds, r[FIXED].cost.calls,
                r[FIXED].cost.stream_B, r[FIXED].cost.helper_kernels,
                r[FIXED].cost.skips, r[FIXED].cost.batched);
         /* G17P and its siblings skip the launches that a grid does not need,
          * with one kernel for all draws. */
         if (gen1 && !t->task && !in_compute)
            EXPECT(r[LATE].cost.skips == DRAWS, "%u queued skips",
                   r[LATE].cost.skips);
         /* Conservative draws without a task shader share their setup. */
         if (t->conservative && !t->task)
            EXPECT(r[LATE].cost.batched, "no batch");
         /* A kernel that submission leaves alone has the emulation. */
         if (gen1 && in_compute) {
            const unsigned ops = texture_ops(hk_sw_mesh_variant(r[LATE].mesh));
            EXPECT(ops > TEXTURE_OPS, "%u texture ops in the mesh kernel", ops);
         }
         /* Without twins there is nothing to patch. */
         if (lazy)
            check_patch(t, &r[LATE], need);

         for (unsigned l = 0; l < LAYOUTS; ++l)
            vk.FreeCommandBuffers(dev, cpool, 1, &r[l].cmd);
         printf("%s %s, %s\n", failed == failed_before ? "ok  " : "FAIL",
                t->name, need_name[need]);
      }
      for (unsigned l = 0; l < LAYOUTS; ++l)
         vk.DestroyPipeline(dev, pipelines[l], NULL);
   }

   vk.DestroyCommandPool(dev, cpool, NULL);
   vk.DestroyDescriptorPool(dev, dpool, NULL);
   for (unsigned l = 0; l < LAYOUTS; ++l) {
      vk.DestroyPipelineLayout(dev, layouts[l], NULL);
      vk.DestroyDescriptorSetLayout(dev, set_layouts[l], NULL);
   }
   vk.DestroySampler(dev, sampler, NULL);
   vk.DestroyBufferView(dev, texels, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, memory, NULL);
   for (unsigned i = 0; i < IMAGES; ++i) {
      vk.DestroyImageView(dev, images[i].view, NULL);
      vk.DestroyImage(dev, images[i].image, NULL);
      vk.FreeMemory(dev, images[i].memory, NULL);
   }
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s: test-hk-late-desc-lazy-mesh-twins\n", failed ? "FAIL" : "PASS");
   return failed ? 1 : 0;
}
