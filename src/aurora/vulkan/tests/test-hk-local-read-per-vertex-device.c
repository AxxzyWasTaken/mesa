/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A fragment shader that has PerVertexKHR inputs and reads the color attachment
 * it writes (run under the no-op DRM shim, one run per chip).
 *
 * Such a shader has two programs. The normal one reads the attachment as a
 * texture, the other one from tile memory (hk_prepare_local_read_nir()). The
 * draw prepares one source of the per-vertex values: the vertex output buffer,
 * and the indices of the primitive's vertices in POLY_VERTEX_INDEX_SLOT
 * (hk_handle_passthrough_gs()). It does not write the values as varyings, so
 * both programs have to read them from that buffer.
 *
 * Record such draws through the API, for each way to create the shaders and for
 * each geometry shader that the driver can put in front of the rasterizer.
 * Check that the draw is accepted, that it uses the tile-memory program, that
 * this program reads no varying that the draw does not write, and that it takes
 * the per-vertex values from where the normal program takes them. Nothing is
 * submitted.
 */
#include "poly/nir/poly_nir.h"
#include "agx_compile.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_local_read_per_vertex_shaders.h"
#include "hk_shader.h"
#include "nir.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static char context[128] = "setup";
static bool failed;

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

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

#define SIZE    64
#define FORMAT  VK_FORMAT_R32G32B32A32_SFLOAT
#define SAMPLES VK_SAMPLE_COUNT_4_BIT

/* How the shaders are created, and so which code makes the tile-memory
 * program: for a pipeline, for a subpass that reads its own attachment, for a
 * pipeline linked from libraries, and for shader objects. */
enum route { PIPELINE, SUBPASS, LIBRARIES, OBJECTS, NUM_ROUTES };
static const char *const route_names[] = {"pipeline", "subpass", "libraries",
                                          "shader objects"};

/* What is in front of the rasterizer: the plain passthrough geometry shader,
 * one that captures transform feedback, the application's, one that dilates for
 * conservative rasterization, and that one behind a capture. */
enum geometry {
   PLAIN,
   CAPTURE,
   APPLICATION,
   DILATE,
   CAPTURE_DILATE,
   NUM_GEOMETRIES
};
static const char *const geometry_names[] = {"plain", "transform feedback",
                                             "geometry shader", "conservative",
                                             "conservative transform feedback"};

/* DISCARDS is compiled once for each sample count on the chips with AGX3
 * shaders, from a copy of the tile-memory program that its shader keeps.
 * The FLAT ones declare the input Flat as well, which must not matter. A
 * pipeline links its shaders only if none reads an attachment, so there is one
 * of each.
 * In the SHARED ones, the other half of the location is an input that is not
 * PerVertexKHR, which the draw still has to write. Only `other` is Flat in the
 * MIXED one. The SAMPLED ones are drawn with SAMPLES samples. Chips with AGX3
 * shaders compile them once for each sample count if they do not know the count,
 * and the program for one sample does not read `other` or gl_PrimitiveID. */
enum fragment {
   TEXTURELESS,
   FLAT_TEXTURELESS,
   ONE_VERTEX,
   FLAT_ONE_VERTEX,
   WEIGHTS,
   DISCARDS,
   SAMPLED_PRIMITIVE_ID,
   FLAT_SHARED_TEXTURELESS,
   FLAT_SHARED,
   MIXED_SHARED,
   SMOOTH_SHARED,
   SAMPLED_SHARED,
   NUM_FRAGMENTS
};
static const char *const fragment_names[] = {
   "no attachment read",
   "flat, no attachment read",
   "one vertex",
   "flat, one vertex",
   "barycentric weights",
   "discard",
   "primitive ID, four samples",
   "flat, shared location, no attachment read",
   "flat, shared location",
   "one flat, shared location",
   "shared location",
   "flat, shared location, four samples",
};

struct code {
   const uint32_t *words;
   size_t size;
};
#define CODE(name) {name, sizeof(name)}
/* The second of each writes both inputs of a shared location. */
static const struct code vertex_code[][2] = {
   {CODE(hk_local_read_per_vertex_vert), CODE(hk_local_read_per_vertex_xfb)},
   {CODE(hk_local_read_per_vertex_vert_shared),
    CODE(hk_local_read_per_vertex_xfb_shared)},
};
static const struct code geometry_code[] = {
   CODE(hk_local_read_per_vertex_geom),
   CODE(hk_local_read_per_vertex_geom_shared),
};
static const struct code fragment_code[NUM_FRAGMENTS] = {
   CODE(hk_local_read_per_vertex_frag),
   CODE(hk_local_read_per_vertex_frag_flat),
   CODE(hk_local_read_per_vertex_frag_read),
   CODE(hk_local_read_per_vertex_frag_flat_read),
   CODE(hk_local_read_per_vertex_frag_weights),
   CODE(hk_local_read_per_vertex_frag_discard),
   CODE(hk_local_read_per_vertex_frag_sampled),
   CODE(hk_local_read_per_vertex_frag_flat_shared),
   CODE(hk_local_read_per_vertex_frag_flat_shared_read),
   CODE(hk_local_read_per_vertex_frag_mixed_shared_read),
   CODE(hk_local_read_per_vertex_frag_shared_read),
   CODE(hk_local_read_per_vertex_frag_flat_shared_sampled),
};

static VkImageView target_view, sampled_view;
static VkBuffer capture_buffer;
static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkRenderPass render_pass;
static VkFramebuffer framebuffer;

static bool
captures(enum geometry g)
{
   return g == CAPTURE || g == CAPTURE_DILATE;
}

static bool
dilates(enum geometry g)
{
   return g == DILATE || g == CAPTURE_DILATE;
}

static bool
reads_attachment(enum fragment f)
{
   return f != TEXTURELESS && f != FLAT_TEXTURELESS &&
          f != FLAT_SHARED_TEXTURELESS && f != SAMPLED_PRIMITIVE_ID &&
          f != SAMPLED_SHARED;
}

static bool
shares_location(enum fragment f)
{
   return f >= FLAT_SHARED_TEXTURELESS;
}

static VkSampleCountFlagBits
sample_count(enum fragment f)
{
   return f == SAMPLED_PRIMITIVE_ID || f == SAMPLED_SHARED
             ? SAMPLES
             : VK_SAMPLE_COUNT_1_BIT;
}

static void
report(bool ok, const char *what)
{
   printf("%s %s: %s\n", ok ? "ok  " : "FAIL", context, what);
   failed |= !ok;
}

static VkPipelineShaderStageCreateInfo
pipeline_stage(VkShaderStageFlagBits stage, struct code code)
{
   const VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code.size,
      .pCode = code.words,
   };
   VkPipelineShaderStageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .pName = "main",
   };
   CHECK(PROC(CreateShaderModule)(device, &module, NULL, &info.module) ==
         VK_SUCCESS);
   return info;
}

static VkPipeline
create_pipeline(enum route route, enum geometry geometry,
                enum fragment fragment)
{
   const bool shared = shares_location(fragment);
   VkPipelineShaderStageCreateInfo stages[3];
   unsigned count = 0;
   stages[count++] = pipeline_stage(VK_SHADER_STAGE_VERTEX_BIT,
                                    vertex_code[shared][captures(geometry)]);
   if (geometry == APPLICATION)
      stages[count++] =
         pipeline_stage(VK_SHADER_STAGE_GEOMETRY_BIT, geometry_code[shared]);
   stages[count++] =
      pipeline_stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment_code[fragment]);

   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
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
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = dilates(geometry) ? &conservative : NULL,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = sample_count(fragment),
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = route == SUBPASS ? NULL : &rendering,
      .stageCount = count,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
      .renderPass = route == SUBPASS ? render_pass : VK_NULL_HANDLE,
   };

   VkPipeline pipeline, libraries[2];
   if (route == LIBRARIES) {
      /* The fragment shader alone, and everything else. */
      for (unsigned i = 0; i < ARRAY_SIZE(libraries); ++i) {
         const VkGraphicsPipelineLibraryCreateInfoEXT part = {
            .sType =
               VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = &rendering,
            .flags =
               i ? VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT
                 : VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT |
                      VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
                      VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
         };
         VkGraphicsPipelineCreateInfo library = info;
         library.pNext = &part;
         library.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
         library.stageCount = i ? 1 : count - 1;
         library.pStages = i ? &stages[count - 1] : stages;
         CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1,
                                             &library, NULL,
                                             &libraries[i]) == VK_SUCCESS);
      }
      const VkPipelineLibraryCreateInfoKHR link = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
         .libraryCount = ARRAY_SIZE(libraries),
         .pLibraries = libraries,
      };
      const VkGraphicsPipelineCreateInfo linked = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &link,
         .layout = layout,
      };
      CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &linked,
                                          NULL, &pipeline) == VK_SUCCESS);
      for (unsigned i = 0; i < ARRAY_SIZE(libraries); ++i)
         PROC(DestroyPipeline)(device, libraries[i], NULL);
   } else {
      CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info,
                                          NULL, &pipeline) == VK_SUCCESS);
   }
   for (unsigned i = 0; i < count; ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return pipeline;
}

/* Unlinked shader objects, so none is compiled with the others at hand. */
static void
create_objects(enum geometry geometry, enum fragment fragment,
               VkShaderEXT objects[3])
{
   const bool shared = shares_location(fragment);
   const struct {
      VkShaderStageFlagBits stage, next;
      struct code code;
   } stages[3] = {
      {VK_SHADER_STAGE_VERTEX_BIT,
       geometry == APPLICATION ? VK_SHADER_STAGE_GEOMETRY_BIT
                               : VK_SHADER_STAGE_FRAGMENT_BIT,
       vertex_code[shared][captures(geometry)]},
      {VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
       geometry_code[shared]},
      {VK_SHADER_STAGE_FRAGMENT_BIT, 0, fragment_code[fragment]},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      objects[i] = VK_NULL_HANDLE;
      if (stages[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT &&
          geometry != APPLICATION)
         continue;
      const VkShaderCreateInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
         .stage = stages[i].stage,
         .nextStage = stages[i].next,
         .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
         .codeSize = stages[i].code.size,
         .pCode = stages[i].code.words,
         .pName = "main",
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
      };
      CHECK(PROC(CreateShadersEXT)(device, 1, &info, NULL, &objects[i]) ==
            VK_SUCCESS);
   }
}

static void
bind_objects(VkCommandBuffer cb, enum geometry geometry, enum fragment fragment,
             const VkShaderEXT objects[3])
{
   const VkShaderStageFlagBits stages[] = {VK_SHADER_STAGE_VERTEX_BIT,
                                           VK_SHADER_STAGE_GEOMETRY_BIT,
                                           VK_SHADER_STAGE_FRAGMENT_BIT};
   PROC(CmdBindShadersEXT)(cb, ARRAY_SIZE(stages), stages, objects);

   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkSampleCountFlagBits samples = sample_count(fragment);
   const VkSampleMask sample_mask = BITFIELD_MASK(samples);
   const VkBool32 blend = VK_FALSE;
   const VkColorComponentFlags mask = 0xf;
   PROC(CmdSetViewportWithCount)(cb, 1, &viewport);
   PROC(CmdSetScissorWithCount)(cb, 1, &scissor);
   PROC(CmdSetVertexInputEXT)(cb, 0, NULL, 0, NULL);
   PROC(CmdSetPrimitiveTopology)(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   PROC(CmdSetPrimitiveRestartEnable)(cb, VK_FALSE);
   PROC(CmdSetRasterizerDiscardEnable)(cb, VK_FALSE);
   PROC(CmdSetPolygonModeEXT)(cb, VK_POLYGON_MODE_FILL);
   PROC(CmdSetCullMode)(cb, VK_CULL_MODE_NONE);
   PROC(CmdSetFrontFace)(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   PROC(CmdSetDepthBiasEnable)(cb, VK_FALSE);
   PROC(CmdSetRasterizationSamplesEXT)(cb, samples);
   PROC(CmdSetSampleMaskEXT)(cb, samples, &sample_mask);
   PROC(CmdSetAlphaToCoverageEnableEXT)(cb, VK_FALSE);
   PROC(CmdSetDepthTestEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthWriteEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthBoundsTestEnable)(cb, VK_FALSE);
   PROC(CmdSetStencilTestEnable)(cb, VK_FALSE);
   PROC(CmdSetColorBlendEnableEXT)(cb, 0, 1, &blend);
   PROC(CmdSetColorWriteMaskEXT)(cb, 0, 1, &mask);
   PROC(CmdSetRasterizationStreamEXT)(cb, 0);
   PROC(CmdSetConservativeRasterizationModeEXT)(
      cb, dilates(geometry)
             ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
   PROC(CmdSetExtraPrimitiveOverestimationSizeEXT)(cb, 0);
}

static bool
reads_binding(const struct agx_varyings_fs *cf, const struct agx_cf_binding *b)
{
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *o = &cf->bindings[i];
      if (o->slot == b->slot && o->offset == b->offset &&
          o->count == b->count && o->smooth == b->smooth &&
          o->perspective == b->perspective && o->barycentric == b->barycentric)
         return true;
   }
   return false;
}

/* The NIR that a draw compiles the tile-memory program from. */
static void
check_nir(const struct hk_shader *fs, bool shared)
{
   nir_shader *nir = hk_deserialize_nested_nir(
      NULL, fs->local_read_nir, fs->local_read_nir_size, MESA_SHADER_FRAGMENT);
   CHECK(nir);
   unsigned per_vertex = 0, values = 0, indices = 0, memory = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_input_vertex) {
               per_vertex++;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               memory++;
            } else if (intr->intrinsic == nir_intrinsic_load_coefficients_agx) {
               const unsigned slot = nir_intrinsic_io_semantics(intr).location;
               values += slot == VARYING_SLOT_VAR0;
               indices += slot == POLY_VERTEX_INDEX_SLOT;
            }
         }
      }
   }
   ralloc_free(nir);
   /* The other input of a shared location is a varying. */
   report(!per_vertex && (shared || !values),
          "its NIR reads no per-vertex varying");
   report(indices && memory, "its NIR reads the vertex output buffer");
}

static void
check_draw(VkCommandBuffer cb, enum fragment fragment)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_shader *fs = hk_bound_fs(cmd);
   const struct hk_linked_shader *linked = gfx->linked[MESA_SHADER_FRAGMENT];
   CHECK(fs && linked);

   /* The draw goes by these to prepare the per-vertex values. Linking can move
    * an input that shared its location. */
   report(
      fs->info.fs.per_vertex_inputs & BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32),
      "the shader has a per-vertex input");
   report(linked->uses_local_read_tile == reads_attachment(fragment),
          reads_attachment(fragment) ? "the draw uses the tile-memory program"
                                     : "the draw uses the normal program");

   bool written = true, indexed = false, same = true;
   const struct agx_varyings_fs *cf = &linked->b.cf;
   const struct agx_varyings_fs *normal = &fs->b.info.varyings.fs;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *b = &cf->bindings[i];
      same &= reads_binding(normal, b);
      if (b->slot == VARYING_SLOT_POS || b->barycentric)
         continue;
      indexed |= b->slot == POLY_VERTEX_INDEX_SLOT && !b->smooth;
      if (!gfx->linked_varyings.slots[b->slot]) {
         printf("     slot %u is read but not written\n", b->slot);
         written = false;
      }
   }
   /* The normal program can need the layer: to it the attachment is a texture. */
   for (unsigned i = 0; i < normal->nr_bindings; ++i) {
      same &= normal->bindings[i].slot == VARYING_SLOT_LAYER ||
              reads_binding(cf, &normal->bindings[i]);
   }
   report(written, "every varying it reads is written");
   report(indexed, "it reads the vertex indices");
   const struct hk_api_shader *api = gfx->shaders[MESA_SHADER_FRAGMENT];
   if (sample_count(fragment) > 1 && api->g17p_sample_variants) {
      /* Else this case shows nothing that the others do not. */
      const unsigned slot = fragment == SAMPLED_SHARED
                               ? VARYING_SLOT_VAR0
                               : VARYING_SLOT_PRIMITIVE_ID;
      const struct agx_varyings_fs *one = &api->variants[0].b.info.varyings.fs;
      bool read = false;
      for (unsigned i = 0; i < one->nr_bindings; ++i)
         read |= one->bindings[i].slot == slot;
      report(fs != &api->variants[0] && !read,
             "the program for one sample reads less");
   }
   report(same, "it reads the varyings of the normal program");

   if (reads_attachment(fragment)) {
      const struct hk_shader *program = linked->g17p_layout;
      CHECK(program && fs->local_read_nir);
      /* The addresses of the buffer come from the root. Only the chips with
       * AGX3 shaders look at this. */
      if (agx_chip_agx3_path(hk_cmd_buffer_device(cmd)->dev.chip))
         report(program->info.agx3_uses_root, "it gets the draw's root");
      check_nir(fs, shares_location(fragment));
   }
}

static void
begin_render(VkCommandBuffer cb, enum route route, enum fragment fragment)
{
   if (route == SUBPASS) {
      const VkRenderPassBeginInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = render_pass,
         .framebuffer = framebuffer,
         .renderArea.extent = {SIZE, SIZE},
      };
      PROC(CmdBeginRenderPass)(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
      return;
   }
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = sample_count(fragment) > 1 ? sampled_view : target_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &info);
}

static void
check_case(enum route route, enum geometry geometry, enum fragment fragment)
{
   snprintf(context, sizeof(context), "%s, %s, %s", route_names[route],
            geometry_names[geometry], fragment_names[fragment]);

   VkPipeline pipeline = VK_NULL_HANDLE;
   VkShaderEXT objects[3] = {VK_NULL_HANDLE};
   if (route == OBJECTS)
      create_objects(geometry, fragment, objects);
   else
      pipeline = create_pipeline(route, geometry, fragment);

   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   begin_render(cb, route, fragment);
   if (route == OBJECTS)
      bind_objects(cb, geometry, fragment, objects);
   else
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   if (captures(geometry)) {
      const VkDeviceSize offset = 0;
      PROC(CmdBindTransformFeedbackBuffersEXT)(cb, 0, 1, &capture_buffer,
                                               &offset, NULL);
      PROC(CmdBeginTransformFeedbackEXT)(cb, 0, 0, NULL, NULL);
   }
   PROC(CmdDraw)(cb, 3, 2, 0, 0);
   check_draw(cb, fragment);
   if (captures(geometry))
      PROC(CmdEndTransformFeedbackEXT)(cb, 0, 0, NULL, NULL);
   if (route == SUBPASS)
      PROC(CmdEndRenderPass)(cb);
   else
      PROC(CmdEndRendering)(cb);
   report(PROC(EndCommandBuffer)(cb) == VK_SUCCESS, "the draw is accepted");
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);

   for (unsigned i = 0; i < ARRAY_SIZE(objects); ++i)
      PROC(DestroyShaderEXT)(device, objects[i], NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static void
create_target(VkSampleCountFlagBits samples, VkImage *image,
              VkDeviceMemory *memory, VkImageView *view)
{
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
   };
   VkMemoryRequirements req;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, image) == VK_SUCCESS);
   PROC(GetImageMemoryRequirements)(device, *image, &req);
   *memory = allocate(&req);
   CHECK(PROC(BindImageMemory)(device, *image, *memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, view) == VK_SUCCESS);
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = VK_TRUE,
   };
   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT library = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .pNext = &object,
      .graphicsPipelineLibrary = VK_TRUE,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .pNext = &library,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = &feedback,
      .fragmentShaderBarycentric = VK_TRUE,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .pNext = &barycentric,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &local_read,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extensions[] = {
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
      VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){.geometryShader = VK_TRUE,
                                     .sampleRateShading = VK_TRUE},
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   VkImage image, sampled_image;
   VkDeviceMemory image_memory, sampled_memory;
   create_target(VK_SAMPLE_COUNT_1_BIT, &image, &image_memory, &target_view);
   create_target(SAMPLES, &sampled_image, &sampled_memory, &sampled_view);

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT,
   };
   VkMemoryRequirements req;
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &capture_buffer) ==
         VK_SUCCESS);
   PROC(GetBufferMemoryRequirements)(device, capture_buffer, &req);
   const VkDeviceMemory buffer_memory = allocate(&req);
   CHECK(PROC(BindBufferMemory)(device, capture_buffer, buffer_memory, 0) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                                           1};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool set_pool;
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &set_info, &set) == VK_SUCCESS);
   const VkDescriptorImageInfo input = {
      .imageView = target_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .pImageInfo = &input,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   /* A subpass whose color attachment is its input attachment too. */
   const VkAttachmentDescription attachment = {
      .format = FORMAT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkAttachmentReference reference = {0, VK_IMAGE_LAYOUT_GENERAL};
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = 1,
      .pInputAttachments = &reference,
      .colorAttachmentCount = 1,
      .pColorAttachments = &reference,
   };
   const VkSubpassDependency dependency = {
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
   };
   const VkRenderPassCreateInfo pass_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &attachment,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &dependency,
   };
   CHECK(PROC(CreateRenderPass)(device, &pass_info, NULL, &render_pass) ==
         VK_SUCCESS);
   const VkFramebufferCreateInfo framebuffer_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass,
      .attachmentCount = 1,
      .pAttachments = &target_view,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   CHECK(PROC(CreateFramebuffer)(device, &framebuffer_info, NULL,
                                 &framebuffer) == VK_SUCCESS);

   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));
   for (unsigned route = 0; route < NUM_ROUTES; ++route) {
      for (unsigned fragment = 0; fragment < NUM_FRAGMENTS; ++fragment) {
         /* The render pass has one sample. */
         if (route != SUBPASS || sample_count(fragment) == 1)
            check_case(route, PLAIN, fragment);
      }
      for (unsigned geometry = PLAIN + 1; geometry < NUM_GEOMETRIES;
           ++geometry) {
         check_case(route, geometry, ONE_VERTEX);
         check_case(route, geometry, FLAT_SHARED);
      }
   }

   PROC(DestroyFramebuffer)(device, framebuffer, NULL);
   PROC(DestroyRenderPass)(device, render_pass, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyBuffer)(device, capture_buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyImageView)(device, target_view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, image_memory, NULL);
   PROC(DestroyImageView)(device, sampled_view, NULL);
   PROC(DestroyImage)(device, sampled_image, NULL);
   PROC(FreeMemory)(device, sampled_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
