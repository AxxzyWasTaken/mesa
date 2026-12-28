/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdExecuteGeneratedCommandsEXT() (run under the no-op DRM shim, one run per
 * chip).
 *
 * The commands are recorded twice: as sequences, and as the draws and
 * dispatches with the same state bound that they stand for. The shim runs
 * nothing, so the test does what libagx_dgc_patch_roots() does on the GPU, with
 * the same code. The root descriptor tables must then be the same.
 *
 * What the application had bound where tokens write is known while recording,
 * and wrong. Nothing but the tables may hold it.
 */
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_ioto_load_core.h"
#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_decode_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx/generated_commands.h"
#include "hk_generated_commands_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, name,     \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static const char *name = "setup";
static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *command)
{
   PFN_vkVoidFunction p = gdpa(device, command);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", command);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

#define SIZE        64
#define SEQUENCES   5
#define PUSH_B      64
#define STAGES      (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)
#define MAX_VIEWS   8
#define MAX_UPLOADS 256

/* What the tokens of the tests are read from. */
struct sequence {
   float scale[4];
   uint32_t index;
   VkBindIndexBufferIndirectCommandEXT ib;
   VkBindVertexBufferIndirectCommandEXT vb[2];
   float tint[4];
   union {
      VkDrawIndirectCommand draw;
      VkDrawIndexedIndirectCommand draw_indexed;
      VkDrawMeshTasksIndirectCommandEXT mesh;
      VkDispatchIndirectCommand dispatch;
   };
};

static bool mesh_shaders;
static VkBuffer buffer;
static VkDeviceAddress address;
static VkDeviceMemory memory;
static uint8_t *map;
static struct sequence *sequences;
static VkImageView color_view;
static VkPipelineLayout layout;
/* The pipeline of the current test. */
static VkPipeline pipeline;
static VkCommandPool pool;

/* Places in the buffer. */
#define SEQUENCES_B 0
#define COUNT_B     4096
#define INDEX_B     8192
#define VERTEX_B    16384
#define BUFFER_B    65536

/* The root tables a command buffer uploads, in order. */
struct upload {
   uint64_t gpu;
   const void *cpu;
   uint32_t size;
   uint32_t sequence;
   bool generated;
   /* What the fragment program of the draw before reads. */
   uint64_t prior_root, prior_fs_root;
};
static struct upload uploads[MAX_UPLOADS];
static unsigned upload_count;
static bool keep_uploads = true;
static uint64_t desc_address;
static unsigned prologs_checked;

/* A prolog has to take the strides that tokens set from the bases. */
static void
check_prolog(struct hk_cmd_buffer *cmd)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_vertex_input_state *vi = cmd->vk.dynamic_graphics_state.vi;
   const struct hk_shader *vs = hk_bound_sw_vs(&cmd->state.gfx);

   if (!vs->info.vs.use_prolog)
      return;

   CHECK(gfx->fast_link_vs.valid);
   unsigned slot = 0;
   u_foreach_bit64(a, vs->info.vs.attribs_read) {
      const struct agx_velem_key *key =
         &gfx->fast_link_vs.key.prolog.attribs[slot++];
      const unsigned binding = vi->attributes[a].binding;
      const bool token =
         cmd->state.generated.vertex_bindings & BITFIELD_BIT(binding);
      CHECK(key->stride_in_base == token);
      CHECK(!token || (!key->stride && !key->has_offset));
   }
   prologs_checked++;
}

static void
note_upload(struct hk_cmd_buffer *cmd, VkPipelineBindPoint bind_point,
            uint64_t gpu, uint64_t prior_root, uint64_t prior_fs_root)
{
   const struct hk_generated_commands_state *gen = &cmd->state.generated;
   const bool graphics = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS;
   const struct hk_descriptor_state *desc =
      graphics ? &cmd->state.gfx.descriptors : &cmd->state.cs.descriptors;

   if (cmd->in_meta)
      return;

   CHECK(gpu && gpu == desc->uploaded_root.gpu);
   if (keep_uploads) {
      CHECK(upload_count < MAX_UPLOADS);
      uploads[upload_count] = (struct upload){
         .gpu = gpu,
         .cpu = desc->uploaded_root.cpu,
         .size = desc->uploaded_root_size,
         .sequence = gen->sequence,
         .generated = gen->active,
         .prior_root = prior_root,
         .prior_fs_root = prior_fs_root,
      };
   }
   upload_count++;

   if (gen->active && graphics && cmd->state.gfx.shaders[MESA_SHADER_VERTEX])
      check_prolog(cmd);

   /* The kernel is told of the table (CPU-expanded path only; GPU-built DGC
    * leaves base_root immutable and copies/patches per-sequence roots on GPU). */
   if (gen->active && !gen->gpu_build) {
      CHECK(gen->bind_point == bind_point);
      CHECK(gen->root_count > 0 && gen->root_count <= gen->root_capacity);
      const struct libagx_dgc_root *root = &gen->roots[gen->root_count - 1];
      CHECK(root->address == gpu);
      CHECK(root->size_B == desc->uploaded_root_size);
      CHECK(root->sequence == gen->sequence);
      desc_address = gen->desc;
   }
}

uint64_t __real_hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                          VkPipelineBindPoint bind_point);
uint64_t __wrap_hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                          VkPipelineBindPoint bind_point);
uint64_t
__wrap_hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                 VkPipelineBindPoint bind_point)
{
   const uint64_t root = cmd->state.gfx.root, fs_root = cmd->state.gfx.fs_root;
   const uint64_t gpu = __real_hk_cmd_buffer_upload_root(cmd, bind_point);
   note_upload(cmd, bind_point, gpu, root, fs_root);
   return gpu;
}

uint64_t __real_hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                                  const struct hk_shader *s);
uint64_t __wrap_hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                                  const struct hk_shader *s);
uint64_t
__wrap_hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                         const struct hk_shader *s)
{
   const uint64_t gpu = __real_hk_cmd_buffer_upload_compute_root(cmd, s);
   note_upload(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gpu, 0, 0);
   return gpu;
}

/* The CPU's view of command buffer memory. */
static const void *
cpu_address(struct hk_cmd_buffer *cmd, uint64_t gpu, uint32_t size)
{
   list_for_each_entry(struct hk_cmd_bo, bo, &cmd->uploader.main.bos, link) {
      if (gpu >= bo->addr && gpu + size <= bo->addr + bo->size)
         return (const uint8_t *)bo->map + (gpu - bo->addr);
   }
   CHECK(!"address is in no upload buffer");
   return NULL;
}

#define TOKEN(t, field, ...)                                                   \
   (VkIndirectCommandsLayoutTokenEXT){                                         \
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,           \
      .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_##t##_EXT,                       \
      .offset = offsetof(struct sequence, field),                              \
      __VA_ARGS__}

static const VkIndirectCommandsPushConstantTokenEXT scale_token = {
   .updateRange = {STAGES, 0, 16},
};
static const VkIndirectCommandsPushConstantTokenEXT index_token = {
   .updateRange = {STAGES, 16, 4},
};
static const VkIndirectCommandsPushConstantTokenEXT tint_token = {
   .updateRange = {STAGES, 32, 16},
};
static const VkIndirectCommandsIndexBufferTokenEXT vulkan_ib_token = {
   .mode = VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT,
};
static const VkIndirectCommandsIndexBufferTokenEXT dxgi_ib_token = {
   .mode = VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
};
static const VkIndirectCommandsVertexBufferTokenEXT vb_tokens[2] = {
   {.vertexBindingUnit = 1},
   {.vertexBindingUnit = 4},
};

enum kind { DRAW, DRAW_INDEXED, MESH, DISPATCH };

struct test {
   const char *name;
   enum kind kind;
   bool push, index, tint, vb, ib, dxgi;
   bool counted;
   /* The fragment shader reads no push constants. */
   bool plain;
   /* The fragment shader computes from push constants alone, which the driver
    * does on the CPU where the hardware has no program for it. */
   bool math;
   /* The vertex shader reads gl_DrawID. */
   bool draw_id;
   /* The vertex shader reads three push constant dwords and nothing else:
    * AGX3 makes such constants immediates of the uniform program. */
   bool push_only;
   /* The vertex input is dynamic: a prolog fetches the attributes. */
   bool dynamic_vi;
   bool restart;
   uint32_t view_mask;
   /* No root tables belong to the sequences: the action is the only token. */
   bool only;
};

static const struct test tests[] = {
   /* BeamNG.drive: five root constants, then an indexed draw. */
   {"constants, indexed draw", DRAW_INDEXED, .push = true, .index = true},
   {"constants, draw", DRAW, .push = true, .index = true, .tint = true},
   {"constants, draw, count", DRAW, .push = true, .index = true, .tint = true,
    .counted = true},
   {"constants, draw, fragment reads none", DRAW, .push = true, .plain = true},
   {"constants, draw, fragment computes", DRAW, .push = true, .tint = true,
    .math = true},
   {"few constants, draw", DRAW, .push = true, .index = true, .plain = true,
    .push_only = true},
   {"few constants, indexed draw, count", DRAW_INDEXED, .push = true,
    .index = true, .plain = true, .push_only = true, .counted = true},
   {"constants, draw, views", DRAW, .push = true, .tint = true,
    .view_mask = 0x5},
   {"sequence index, draw", DRAW, .index = true},
   {"vertex buffers, draw", DRAW, .vb = true},
   {"vertex buffers, indexed draw, count", DRAW_INDEXED, .vb = true,
    .counted = true},
   {"vertex buffers, draw, dynamic vertex input", DRAW, .vb = true,
    .dynamic_vi = true},
   {"constants, vertex buffers, indexed draw, dynamic vertex input",
    DRAW_INDEXED, .push = true, .vb = true, .dynamic_vi = true},
   {"index buffer, indexed draw", DRAW_INDEXED, .ib = true},
   {"DXGI index buffer, indexed draw, restart", DRAW_INDEXED, .ib = true,
    .dxgi = true, .restart = true},
   {"everything, indexed draw", DRAW_INDEXED, .push = true, .index = true,
    .tint = true, .vb = true, .ib = true},
   {"everything, indexed draw, count, views", DRAW_INDEXED, .push = true,
    .index = true, .tint = true, .vb = true, .ib = true, .dxgi = true,
    .counted = true, .view_mask = 0x3},
   {"draw", DRAW, .only = true},
   {"draw, count", DRAW, .counted = true, .only = true},
   {"indexed draw", DRAW_INDEXED, .only = true},
   {"indexed draw, count", DRAW_INDEXED, .counted = true, .only = true},
   {"draw, draw index", DRAW, .draw_id = true, .only = true},
   {"draw, draw index, count", DRAW, .draw_id = true, .counted = true,
    .only = true},
   {"constants, mesh draw", MESH, .push = true, .index = true, .tint = true},
   {"constants, mesh draw, count", MESH, .push = true, .index = true,
    .counted = true},
   {"mesh draw", MESH, .only = true},
   {"mesh draw, count", MESH, .counted = true, .only = true},
   {"constants, dispatch", DISPATCH, .push = true, .index = true},
   {"constants, dispatch, count", DISPATCH, .push = true, .index = true,
    .counted = true},
   {"dispatch", DISPATCH, .only = true},
   {"dispatch, count", DISPATCH, .counted = true, .only = true},
};

static VkPipelineShaderStageCreateInfo
shader_stage(VkShaderStageFlagBits stage, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = module,
      .pName = "main",
   };
}

/* Location 1 is not read, so slots and locations differ. */
static const VkVertexInputBindingDescription bindings[] = {
   {1, 16, VK_VERTEX_INPUT_RATE_VERTEX},
   {4, 16, VK_VERTEX_INPUT_RATE_VERTEX},
};
static const VkVertexInputAttributeDescription attributes[] = {
   {0, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
   {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 4},
   {2, 4, VK_FORMAT_R16G16_SFLOAT, 8},
};

static void
set_vertex_input(VkCommandBuffer cb)
{
   VkVertexInputBindingDescription2EXT b[ARRAY_SIZE(bindings)];
   VkVertexInputAttributeDescription2EXT a[ARRAY_SIZE(attributes)];

   for (unsigned i = 0; i < ARRAY_SIZE(bindings); ++i) {
      b[i] = (VkVertexInputBindingDescription2EXT){
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
         .binding = bindings[i].binding,
         .stride = bindings[i].stride,
         .inputRate = bindings[i].inputRate,
         .divisor = 1,
      };
   }
   for (unsigned i = 0; i < ARRAY_SIZE(attributes); ++i) {
      a[i] = (VkVertexInputAttributeDescription2EXT){
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
         .location = attributes[i].location,
         .binding = attributes[i].binding,
         .format = attributes[i].format,
         .offset = attributes[i].offset,
      };
   }
   PROC(CmdSetVertexInputEXT)(cb, ARRAY_SIZE(b), b, ARRAY_SIZE(a), a);
}

static VkPipeline
create_pipeline(const struct test *t)
{
   const VkPipelineCreateFlags2CreateInfo flags = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT,
   };
   VkPipeline result;

   if (t->kind == DISPATCH) {
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .pNext = &flags,
         .stage = shader_stage(VK_SHADER_STAGE_COMPUTE_BIT, compute_code,
                               sizeof(compute_code)),
         .layout = layout,
      };
      CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                         &result) == VK_SUCCESS);
      PROC(DestroyShaderModule)(device, info.stage.module, NULL);
      return result;
   }

   const VkPipelineShaderStageCreateInfo stages[] = {
      t->kind == MESH ? shader_stage(VK_SHADER_STAGE_MESH_BIT_EXT, mesh_code,
                                     sizeof(mesh_code))
      : t->draw_id   ? shader_stage(VK_SHADER_STAGE_VERTEX_BIT,
                                    draw_id_vertex_code,
                                    sizeof(draw_id_vertex_code))
      : t->push_only ? shader_stage(VK_SHADER_STAGE_VERTEX_BIT,
                                    push_vertex_code, sizeof(push_vertex_code))
                     : shader_stage(VK_SHADER_STAGE_VERTEX_BIT, vertex_code,
                                    sizeof(vertex_code)),
      t->plain ? shader_stage(VK_SHADER_STAGE_FRAGMENT_BIT, plain_fragment_code,
                              sizeof(plain_fragment_code))
      : t->math ? shader_stage(VK_SHADER_STAGE_FRAGMENT_BIT, math_fragment_code,
                               sizeof(math_fragment_code))
                : shader_stage(VK_SHADER_STAGE_FRAGMENT_BIT, fragment_code,
                               sizeof(fragment_code)),
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = ARRAY_SIZE(bindings),
      .pVertexBindingDescriptions = bindings,
      .vertexAttributeDescriptionCount = ARRAY_SIZE(attributes),
      .pVertexAttributeDescriptions = attributes,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = t->restart ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                             : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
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
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState attachment = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &attachment,
   };
   static const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
      VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
      VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
   };
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = t->kind == MESH ? 0
                           : t->dynamic_vi ? ARRAY_SIZE(dynamic_states)
                                           : ARRAY_SIZE(dynamic_states) - 1,
      .pDynamicStates = dynamic_states,
   };
   static const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &flags,
      .viewMask = t->view_mask,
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
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &result) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return result;
}

static VkIndirectCommandsLayoutEXT
create_commands_layout(const struct test *t)
{
   VkIndirectCommandsLayoutTokenEXT tokens[8];
   uint32_t count = 0;

   if (t->push)
      tokens[count++] =
         TOKEN(PUSH_CONSTANT, scale, .data.pPushConstant = &scale_token);
   if (t->index)
      tokens[count++] =
         TOKEN(SEQUENCE_INDEX, index, .data.pPushConstant = &index_token);
   if (t->ib)
      tokens[count++] =
         TOKEN(INDEX_BUFFER, ib,
               .data.pIndexBuffer = t->dxgi ? &dxgi_ib_token : &vulkan_ib_token);
   if (t->vb) {
      tokens[count++] =
         TOKEN(VERTEX_BUFFER, vb[0], .data.pVertexBuffer = &vb_tokens[0]);
      tokens[count++] =
         TOKEN(VERTEX_BUFFER, vb[1], .data.pVertexBuffer = &vb_tokens[1]);
   }
   if (t->tint)
      tokens[count++] =
         TOKEN(PUSH_CONSTANT, tint, .data.pPushConstant = &tint_token);

   switch (t->kind) {
   case DRAW:
      tokens[count++] = TOKEN(DRAW, draw, );
      break;
   case DRAW_INDEXED:
      tokens[count++] = TOKEN(DRAW_INDEXED, draw_indexed, );
      break;
   case MESH:
      tokens[count++] = TOKEN(DRAW_MESH_TASKS, mesh, );
      break;
   case DISPATCH:
      tokens[count++] = TOKEN(DISPATCH, dispatch, );
      break;
   }

   const VkIndirectCommandsLayoutCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .shaderStages = t->kind == DISPATCH ? VK_SHADER_STAGE_COMPUTE_BIT
                      : t->kind == MESH   ? VK_SHADER_STAGE_MESH_BIT_EXT |
                                             VK_SHADER_STAGE_FRAGMENT_BIT
                                          : VK_SHADER_STAGE_VERTEX_BIT |
                                             VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirectStride = sizeof(struct sequence),
      .pipelineLayout = layout,
      .tokenCount = count,
      .pTokens = tokens,
   };
   VkIndirectCommandsLayoutEXT commands;
   CHECK(PROC(CreateIndirectCommandsLayoutEXT)(device, &info, NULL,
                                               &commands) == VK_SUCCESS);
   return commands;
}

static void
fill_sequences(const struct test *t)
{
   memset(sequences, 0, sizeof(*sequences) * SEQUENCES);
   *(uint32_t *)(map + COUNT_B) = SEQUENCES - 1;

   for (unsigned i = 0; i < SEQUENCES; ++i) {
      struct sequence *s = &sequences[i];
      for (unsigned j = 0; j < 4; ++j) {
         s->scale[j] = 1.0f + i + 0.25f * j;
         s->tint[j] = 0.5f / (1 + i + j);
      }
      s->index = 0xdeadbeef;
      s->ib = (VkBindIndexBufferIndirectCommandEXT){
         .bufferAddress = address + INDEX_B + 64 * i,
         .size = 48,
         .indexType = t->dxgi ? 57 /* DXGI_FORMAT_R16_UINT */
                              : (uint32_t)VK_INDEX_TYPE_UINT16,
      };
      for (unsigned j = 0; j < 2; ++j) {
         s->vb[j] = (VkBindVertexBufferIndirectCommandEXT){
            .bufferAddress = address + VERTEX_B + 1024 * (2 * i + j),
            .size = 512 + 16 * i,
            .stride = 32 + 16 * j + 4 * (i & 1),
         };
      }

      switch (t->kind) {
      case DRAW:
         s->draw = (VkDrawIndirectCommand){3 + 3 * i, 1, i, 0};
         break;
      case DRAW_INDEXED:
         s->draw_indexed = (VkDrawIndexedIndirectCommand){3 + 3 * i, 1, 0, i, 0};
         break;
      case MESH:
         s->mesh = (VkDrawMeshTasksIndirectCommandEXT){1 + i, 1, 1};
         break;
      case DISPATCH:
         s->dispatch = (VkDispatchIndirectCommand){1 + i, 1, 1};
         break;
      }
   }
}

/* The push constant dwords that the tokens write. */
static uint32_t
token_dwords(const struct test *t)
{
   return (t->push ? 0xf : 0) | (t->index ? 0x10 : 0) | (t->tint ? 0xf00 : 0);
}

/* What the application pushed where tokens write: found nowhere else, and
 * different for every seed. */
static uint32_t
stale_push(uint32_t seed, unsigned dword)
{
   return 0x9e370000 | (seed << 4) | dword;
}

static void
push_constants(const struct test *t, VkCommandBuffer cb, uint32_t seed)
{
   uint32_t push[PUSH_B / 4];
   for (unsigned i = 0; i < ARRAY_SIZE(push); ++i) {
      push[i] = token_dwords(t) & BITFIELD_BIT(i) ? stale_push(seed, i)
                                                  : 0x11111111 * i;
   }
   PROC(CmdPushConstants)(cb, layout, STAGES, 0, PUSH_B, push);
}

static VkCommandBuffer
begin(const struct test *t, uint32_t seed)
{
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

   /* What the application binds, whether or not tokens replace it. */
   push_constants(t, cb, seed);

   if (t->kind == DISPATCH) {
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
      return cb;
   }

   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .viewMask = t->view_mask,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (t->kind != MESH) {
      PROC(CmdSetPrimitiveRestartEnable)(cb, t->restart);
      if (t->dynamic_vi)
         set_vertex_input(cb);
      const VkBuffer buffers[4] = {buffer, buffer, buffer, buffer};
      const VkDeviceSize offsets[4] = {40000, 41000, 42000, 43000};
      const VkDeviceSize sizes[4] = {100, 200, 300, 400};
      const VkDeviceSize strides[4] = {20, 20, 20, 20};
      PROC(CmdBindVertexBuffers2)(cb, 1, 4, buffers, offsets, sizes, strides);
      PROC(CmdBindIndexBuffer2)
      (cb, buffer, INDEX_B + 2048, 256, VK_INDEX_TYPE_UINT16);
   }
   return cb;
}

static void
end(const struct test *t, VkCommandBuffer cb)
{
   if (t->kind != DISPATCH)
      PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
}

/* The state a sequence sets, bound by the application. */
static void
bind_sequence(const struct test *t, VkCommandBuffer cb, uint32_t i)
{
   const struct sequence *s = &sequences[i];

   if (t->push)
      PROC(CmdPushConstants)(cb, layout, STAGES, 0, 16, s->scale);
   if (t->index)
      PROC(CmdPushConstants)(cb, layout, STAGES, 16, 4, &i);
   if (t->tint)
      PROC(CmdPushConstants)(cb, layout, STAGES, 32, 16, s->tint);
   for (unsigned j = 0; t->vb && j < 2; ++j) {
      const VkDeviceSize offset = s->vb[j].bufferAddress - address;
      const VkDeviceSize size = s->vb[j].size, stride = s->vb[j].stride;
      PROC(CmdBindVertexBuffers2)
      (cb, vb_tokens[j].vertexBindingUnit, 1, &buffer, &offset, &size, &stride);
   }
}

static void
action(const struct test *t, VkCommandBuffer cb, uint32_t i)
{
   const VkDeviceSize base = SEQUENCES_B + sizeof(struct sequence) * i;

   switch (t->kind) {
   case DRAW:
      PROC(CmdDrawIndirect)
      (cb, buffer, base + offsetof(struct sequence, draw), 1, 0);
      break;
   case DRAW_INDEXED:
      PROC(CmdDrawIndexedIndirect)
      (cb, buffer, base + offsetof(struct sequence, draw_indexed), 1, 0);
      break;
   case MESH:
      PROC(CmdDrawMeshTasksIndirectEXT)
      (cb, buffer, base + offsetof(struct sequence, mesh), 1, 0);
      break;
   case DISPATCH:
      PROC(CmdDispatchIndirect)
      (cb, buffer, base + offsetof(struct sequence, dispatch));
      break;
   }
}

static void
execute(const struct test *t, VkCommandBuffer cb,
        VkIndirectCommandsLayoutEXT commands)
{
   const VkGeneratedCommandsPipelineInfoEXT pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT,
      .pipeline = pipeline,
   };
   const VkGeneratedCommandsMemoryRequirementsInfoEXT req_info = {
      .sType =
         VK_STRUCTURE_TYPE_GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT,
      .pNext = &pipeline_info,
      .indirectCommandsLayout = commands,
      .maxSequenceCount = SEQUENCES,
   };
   VkMemoryRequirements2 req = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   PROC(GetGeneratedCommandsMemoryRequirementsEXT)(device, &req_info, &req);
   CHECK(req.memoryRequirements.size == 0 &&
         req.memoryRequirements.memoryTypeBits != 0);

   const VkGeneratedCommandsInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
      .pNext = &pipeline_info,
      .shaderStages = STAGES,
      .indirectCommandsLayout = commands,
      .indirectAddress = address + SEQUENCES_B,
      .indirectAddressSize = sizeof(struct sequence) * SEQUENCES,
      .maxSequenceCount = SEQUENCES,
      .sequenceCountAddress = t->counted ? address + COUNT_B : 0,
   };
   PROC(CmdExecuteGeneratedCommandsEXT)(cb, false, &info);
}

/* Bytes that uploading a table leaves alone: the end of what only draws have,
 * and dynamic buffers, of which there are none. What the CPU computed is
 * checked elsewhere. */
static bool
unwritten(const struct test *t, uint32_t b)
{
   return (t->kind == DISPATCH &&
           b >= hk_root_descriptor_offset(cs) +
                   sizeof(((struct hk_root_descriptor_table *)0)->cs) &&
           b < hk_root_descriptor_offset(push)) ||
          (b >= hk_root_descriptor_offset(dynamic_buffers) &&
           b < hk_root_descriptor_offset(set_dynamic_buffer_start)) ||
          (b >= hk_root_descriptor_offset(dynamic_buffer_sizes) &&
           b < hk_root_descriptor_offset(host_unif)) ||
          (t->math && b >= hk_root_descriptor_offset(host_unif));
}

/* Compare what the shaders may read. Tables name themselves, and a dispatch its
 * arguments, which are a copy if there is a count. */
static void
compare(const struct test *t, const uint8_t *generated, const uint8_t *bound,
        uint32_t size, uint32_t i)
{
   for (uint32_t b = 0; b < size; b += 4) {
      const bool self = b >= hk_root_descriptor_offset(root_desc_addr) &&
                        b < hk_root_descriptor_offset(root_desc_addr) + 8;
      const bool args =
         (t->kind == DISPATCH &&
          b >= hk_root_descriptor_offset(cs.group_count_addr) &&
          b < hk_root_descriptor_offset(cs.group_count_addr) + 8) ||
         (t->kind == MESH && b >= hk_root_descriptor_offset(mesh_grid_addr) &&
          b < hk_root_descriptor_offset(mesh_grid_addr) + 8);
      if (self || args || unwritten(t, b) ||
          !memcmp(generated + b, bound + b, 4))
         continue;
      uint32_t g, a;
      memcpy(&g, generated + b, 4);
      memcpy(&a, bound + b, 4);
      fprintf(stderr,
              "FAIL %s: sequence %u: root byte %u is %#x, bound state has "
              "%#x\n",
              t->name, i, b, g, a);
      exit(1);
   }
}

/* Take the strides out of the bases of the two attributes that are read. The
 * application's draws have them in the prolog. */
static void
take_strides(struct hk_root_descriptor_table *table)
{
   for (unsigned slot = 0; slot < 2; ++slot) {
      const uint64_t base = table->draw.attrib_base[slot];
      const uint32_t stride = base >> AGX_ABI_VBO_BASE_STRIDE_SHIFT;

      CHECK(stride && stride == table->draw.attrib_strides[slot]);
      table->draw.attrib_base[slot] =
         base & BITFIELD64_MASK(AGX_ABI_VBO_BASE_STRIDE_SHIFT);
   }
}

/* Whether a push constant dword is that of a table which the driver's program
 * for the grid of an indirect dispatch reads. It reads no push constants. */
static bool
in_grid_helper_table(const struct hk_cmd_bo *bo, uint32_t b, unsigned dw)
{
   const uint32_t offset_B = hk_root_descriptor_offset(push) + dw * 4;
   if (b < offset_B)
      return false;

   struct hk_root_descriptor_table table;
   memcpy(&table, (const uint8_t *)bo->map + b - offset_B, offset_B);
   return table.root_desc_addr == bo->addr + b - offset_B &&
          table.cs.grid_helper_geometry_addr;
}

/* No stream, program or uniform of the commands may hold a push constant that
 * the application had bound and a token replaces: neither as it is nor as the
 * immediate of a uniform program. */
static void
check_no_stale_push(const struct test *t, struct hk_cmd_buffer *cmd,
                    uint32_t seed)
{
   const uint64_t immediate_bits = agx_ioto_load_ldimm_long_immediate(~0u);
   const struct hk_uploader *uploaders[] = {
      &cmd->uploader.main, &cmd->uploader.usc, &cmd->uploader.root,
      &cmd->uploader.streams};

   u_foreach_bit(dw, token_dwords(t)) {
      const uint32_t value = stale_push(seed, dw);
      const uint64_t immediate = agx_ioto_load_ldimm_long_immediate(value);

      for (unsigned i = 0; i < ARRAY_SIZE(uploaders); ++i) {
         /* AGX2 has no memory for streams. */
         if (!uploaders[i]->bos.next)
            continue;

         list_for_each_entry(struct hk_cmd_bo, bo, &uploaders[i]->bos, link) {
            const uint8_t *bytes = bo->map;
            for (uint32_t b = 0; b + 8 <= bo->size; ++b) {
               uint64_t word;
               memcpy(&word, bytes + b, 8);
               if ((uint32_t)word != value &&
                   (word & immediate_bits) != immediate)
                  continue;

               /* The kernel replaces it in the tables. */
               const uint64_t gpu = bo->addr + b;
               bool table = false;
               for (unsigned u = 0; u < upload_count; ++u) {
                  table |= gpu == uploads[u].gpu +
                                     hk_root_descriptor_offset(push) + dw * 4;
               }
               if (table || in_grid_helper_table(bo, b, dw))
                  continue;

               fprintf(stderr,
                       "FAIL %s: push constant dword %u of the application is "
                       "at %#" PRIx64 "\n",
                       t->name, dw, gpu);
               exit(1);
            }
         }
      }
   }
}

/* What an ordinary draw or dispatch reads: root tables, one per view. */
struct bound {
   struct hk_root_descriptor_table table[MAX_VIEWS];
   uint32_t size[MAX_VIEWS];
};

/* Record sequence i with its state bound, or, for SEQUENCES, sequence 0 with
 * the state of before. */
static void
record_bound(const struct test *t, uint32_t i, uint32_t seed, unsigned views,
             struct bound *out)
{
   upload_count = 0;
   VkCommandBuffer cb = begin(t, seed);
   if (i < SEQUENCES)
      bind_sequence(t, cb, i);
   action(t, cb, i % SEQUENCES);
   end(t, cb);
   CHECK(upload_count == views);
   for (unsigned v = 0; v < views; ++v) {
      CHECK(!uploads[v].generated && uploads[v].size <= sizeof(out->table[v]));
      memcpy(&out->table[v], uploads[v].cpu, uploads[v].size);
      out->size[v] = uploads[v].size;
   }
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static bool
gpu_dgc_expected(const struct test *t)
{
   const enum agx_chip chip = dev->dev.chip;
   const bool admits_inval =
      (dev->dev.params.features & DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE) != 0;
   const bool chip_ok =
      agx_vdm_stream_link_core_supported(chip) &&
      (agx_chip_native_agx3(chip) || agx_chip_hal300_path(chip)) &&
      (agx_vdm_barrier_core_word(chip, admits_inval) &
       AGX_VDM_BARRIER_CORE_USC_INVAL);
   return chip_ok && (t->kind == DRAW || t->kind == DRAW_INDEXED) && !t->only &&
          !t->ib && !t->view_mask;
}

static void *
alloc_aligned_zero(size_t align, size_t size)
{
   void *p = NULL;
   const size_t alloc_size = size ? ALIGN_POT(size, align) : align;
   CHECK(posix_memalign(&p, align, alloc_size) == 0 && p != NULL);
   memset(p, 0, alloc_size);
   return p;
}

static void
verify_gpu_vdm_batch(const struct test *t, struct hk_cmd_buffer *cmd,
                     struct hk_cs *pre, const struct bound *bound,
                     uint32_t count, bool warm)
{
   CHECK(pre != NULL);
   CHECK(pre->dgc_vdm_pending.desc_count == 1);
   CHECK(pre->dgc_vdm_pending.wg_count == 1);
   CHECK(pre->dgc_patch_pending.count == 0);
   CHECK(pre->vdm_truncate_pending.count == 0);

   const uint64_t *descs_arr = pre->dgc_vdm_pending.descs.cpu;
   const struct libagx_dgc_vdm_wg *wgs_arr = pre->dgc_vdm_pending.wgs.cpu;
   CHECK(descs_arr != NULL && wgs_arr != NULL);
   CHECK(descs_arr[0] != 0);
   CHECK(wgs_arr[0].job_idx == 0 && wgs_arr[0].seq_base == 0);

   struct libagx_dgc_vdm_desc orig;
   memcpy(&orig, cpu_address(cmd, descs_arr[0], sizeof(orig)), sizeof(orig));
   CHECK(orig.in_buffer == address + SEQUENCES_B);
   CHECK(orig.count_buffer == (t->counted ? address + COUNT_B : 0));
   CHECK(orig.in_stride_B == sizeof(struct sequence));
   CHECK(orig.max_count == SEQUENCES);
   CHECK(orig.vdm_template != 0 && orig.sub_vdm != 0 &&
         orig.sub_vdm_compact != 0 && orig.chunk_vdm_stride_B > 0 &&
         orig.vdm_record_dwords > 0);
   CHECK(orig.return_link_compact != 0);

   struct libagx_dgc_vdm_desc sim = orig;
   sim.in_buffer = (uintptr_t)(map + SEQUENCES_B);
   sim.count_buffer = t->counted ? (uintptr_t)(map + COUNT_B) : 0;
   sim.vdm_template = (uintptr_t)cpu_address(cmd, orig.vdm_template,
                                             orig.vdm_record_dwords * 4u);

   const size_t vdm_words = (size_t)orig.max_count * orig.vdm_record_dwords + 2u;
   uint32_t *sub_vdm = calloc(vdm_words, sizeof(uint32_t));
   CHECK(sub_vdm != NULL);
   sim.sub_vdm = (uintptr_t)sub_vdm;

   uint8_t *roots_host = NULL;
   struct libagx_dgc_desc dgc_copy = {0};
   if (orig.roots_out) {
      CHECK(orig.base_root == uploads[0].gpu);
      CHECK(orig.base_root_size_B == uploads[0].size);
      CHECK(orig.root_stride_B >= orig.base_root_size_B);
      CHECK(orig.dgc_desc != 0);

      /* The CPU cannot compute from what it does not know. */
      static const uint32_t none[ARRAY_SIZE(bound[0].table[0].host_unif)];
      if (t->math && !warm) {
         const struct hk_root_descriptor_table *base = uploads[0].cpu;
         CHECK(!memcmp(base->host_unif, none, sizeof(none)));
      }

      memcpy(&dgc_copy, cpu_address(cmd, orig.dgc_desc, sizeof(dgc_copy)),
             sizeof(dgc_copy));
      CHECK(dgc_copy.sequences == address + SEQUENCES_B);
      CHECK(dgc_copy.count == (t->counted ? address + COUNT_B : 0));
      dgc_copy.sequences = (uintptr_t)(map + SEQUENCES_B);
      dgc_copy.count = t->counted ? (uintptr_t)(map + COUNT_B) : 0;

      roots_host =
         alloc_aligned_zero(64, (size_t)orig.max_count * orig.root_stride_B);
      sim.base_root = (uintptr_t)uploads[0].cpu;
      sim.roots_out = (uintptr_t)roots_host;
      sim.dgc_desc = (uintptr_t)&dgc_copy;
   }

   uint8_t *vs_ioto_host = NULL;
   if (orig.vs_ioto_out) {
      CHECK(orig.vs_ioto_template != 0 && orig.vs_ioto_copy_dwords > 0 &&
            orig.vs_ioto_stride_B > 0 && (orig.vs_ioto_stride_B & 0x3fu) == 0);
      sim.vs_ioto_template = (uintptr_t)cpu_address(
         cmd, orig.vs_ioto_template, orig.vs_ioto_copy_dwords * 4u);
      vs_ioto_host =
         alloc_aligned_zero(64, (size_t)orig.max_count * orig.vs_ioto_stride_B);
      sim.vs_ioto_out = (uintptr_t)vs_ioto_host;
   }

   struct libagx_dgc_fs_desc fs_orig = {0}, fs_sim = {0};
   uint8_t *fs_ioto_host = NULL;
   uint8_t *fs_ppp_host = NULL;
   if (orig.fs_desc) {
      memcpy(&fs_orig, cpu_address(cmd, orig.fs_desc, sizeof(fs_orig)),
             sizeof(fs_orig));
      fs_sim = fs_orig;
      CHECK(fs_orig.ioto_template != 0 && fs_orig.ioto_out != 0 &&
            orig.fs_ppp_out != 0 && orig.fs_ppp_compact != 0 &&
            orig.fs_ppp_stride_B > 0 && (fs_orig.ioto_stride_B & 0x3fu) == 0);
      fs_sim.ioto_template = (uintptr_t)cpu_address(
         cmd, fs_orig.ioto_template, fs_orig.ioto_copy_dwords * 4u);
      fs_ioto_host =
         alloc_aligned_zero(64, (size_t)orig.max_count * fs_orig.ioto_stride_B);
      fs_ppp_host =
         alloc_aligned_zero(64, (size_t)orig.max_count * orig.fs_ppp_stride_B);
      fs_sim.ioto_out = (uintptr_t)fs_ioto_host;
      sim.fs_ppp_out = (uintptr_t)fs_ppp_host;
      sim.fs_desc = (uintptr_t)&fs_sim;
   }

   const uint64_t descs_host[1] = {(uint64_t)(uintptr_t)&sim};
   const struct libagx_dgc_vdm_wg wg = {.job_idx = 0, .seq_base = 0};
   libagx_build_dgc_vdm_wg_host(descs_host, &wg, 1, 0);

   const uint32_t expected_action_off =
      t->kind == DRAW_INDEXED ? (uint32_t)offsetof(struct sequence, draw_indexed)
                              : (uint32_t)offsetof(struct sequence, draw);
   const enum agx_chip chip = dev->dev.chip;

   for (uint32_t i = 0; i < count; ++i) {
      if (roots_host) {
         struct hk_root_descriptor_table table = {0};
         CHECK(orig.base_root_size_B == bound[i].size[0]);
         memcpy(&table, roots_host + (size_t)i * orig.root_stride_B,
                orig.base_root_size_B);
         if (t->dynamic_vi)
            take_strides(&table);
         compare(t, (const uint8_t *)&table,
                 (const uint8_t *)&bound[i].table[0], orig.base_root_size_B, i);
      } else {
         /* Direct-push fast path: verify every DIRECT_PUSH reloc addresses
          * valid sequence push constant bytes inside struct sequence. */
         for (uint32_t r = 0; r < orig.vs_reloc_count; ++r) {
            if (orig.vs_relocs[r].kind == LIBAGX_DGC_IOTO_RELOC_DIRECT_PUSH) {
               const uint32_t delta = orig.vs_relocs[r].delta;
               CHECK(delta + 4u <= sizeof(struct sequence));
            }
         }
      }

      /* Decode all VDM records emitted for sequence i. */
      const uint8_t *seq_vdm =
         (const uint8_t *)(sub_vdm + (size_t)i * orig.vdm_record_dwords);
      size_t pos = 0;
      const size_t seq_B = (size_t)orig.vdm_record_dwords * 4u;

      if (orig.vdm_vs_pipe_word_off != UINT32_MAX) {
         struct agx_vdm_decoded_record rec;
         CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &rec));
         CHECK(rec.kind == AGX_VDM_RECORD_STATE_UPDATE);
         const uint64_t expected_pipe =
            (uintptr_t)vs_ioto_host + (uint64_t)i * orig.vs_ioto_stride_B;
         CHECK(rec.data.state_update.pipeline == expected_pipe);
         pos += rec.length;
      }

      if (orig.vdm_fs_ppp_word_off != UINT32_MAX) {
         struct agx_vdm_decoded_record rec;
         CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &rec));
         CHECK(rec.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
         CHECK(rec.data.ppp_state_update.pointer ==
               orig.fs_ppp_compact + (uint64_t)i * orig.fs_ppp_stride_B);
         CHECK(rec.data.ppp_state_update.size_words == fs_orig.ppp_dwords);
         pos += rec.length;

         const uint32_t *ppp_w =
            (const uint32_t *)(fs_ppp_host + (size_t)i * orig.fs_ppp_stride_B);
         uint64_t fs_pipe_va = 0;
         uint32_t fs_pipe_tmpl = 0;
         CHECK(agx_vdm_state_vertex_pipeline_pair_unpack(
            chip, &ppp_w[4], 8u, &fs_pipe_va, &fs_pipe_tmpl));
         CHECK(fs_pipe_va ==
               (uintptr_t)fs_ioto_host + (uint64_t)i * fs_orig.ioto_stride_B);
         CHECK(fs_pipe_tmpl == fs_orig.ppp_pipe_raw_tmpl);
      }

      struct agx_vdm_decoded_record draw_rec;
      CHECK(agx_vdm_decode_one(chip, seq_vdm + pos, seq_B - pos, &draw_rec));
      const uint64_t expected_ind =
         sim.in_buffer + (uint64_t)i * sizeof(struct sequence) +
         expected_action_off;
      if (t->kind == DRAW_INDEXED) {
         CHECK(draw_rec.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED);
         CHECK(draw_rec.data.index_list_indirect_indexed.indirect_buffer ==
               expected_ind);
      } else {
         CHECK(draw_rec.kind == AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED);
         CHECK(draw_rec.data.index_list_indirect_nonindexed.indirect_buffer ==
               expected_ind);
      }
      pos += draw_rec.length;
      CHECK(pos == seq_B);
   }

   /* The stream terminates cleanly at sequence == count via VDM_STREAM_LINK. */
   struct agx_vdm_decoded_record link_rec;
   CHECK(agx_vdm_decode_one(
      chip,
      (const uint8_t *)(sub_vdm + (size_t)count * orig.vdm_record_dwords), 8u,
      &link_rec));
   CHECK(link_rec.kind == AGX_VDM_RECORD_STREAM_LINK);
   CHECK(link_rec.data.stream_link.target == orig.return_link_compact);

   free(fs_ppp_host);
   free(fs_ioto_host);
   free(vs_ioto_host);
   free(roots_host);
   free(sub_vdm);
}

/* warm: after a draw or dispatch with the same shaders, whose programs the
 * generated ones could take over. */
static void
check_generated(const struct test *t, VkIndirectCommandsLayoutEXT commands,
                const struct bound *bound, unsigned views, bool warm)
{
   static uint32_t seeds = 1;
   const uint32_t seed = seeds, warm_seed = seeds + 1;
   const uint32_t count = t->counted ? SEQUENCES - 1 : SEQUENCES;
   seeds += 2;

   VkCommandBuffer cb = begin(t, warm ? warm_seed : seed);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   if (warm) {
      action(t, cb, 0);
      push_constants(t, cb, seed);
   }

   upload_count = 0;
   desc_address = 0;
   prologs_checked = 0;
   const uint32_t pre_flushes_before =
      cmd->current_cs.pre_gfx ? cmd->current_cs.pre_gfx->stats.flushes : 0;
   execute(t, cb, commands);
   struct hk_cs *pre = cmd->current_cs.pre_gfx;
   const bool gpu_built = !t->only && pre && pre->dgc_vdm_pending.wg_count > 0;
   CHECK(gpu_built == gpu_dgc_expected(t));
   CHECK(prologs_checked ==
         (t->dynamic_vi ? (gpu_built ? 1u : SEQUENCES * views) : 0u));
   CHECK(!cmd->state.generated.active);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const unsigned generated = upload_count;
   check_no_stale_push(t, cmd, seed);

   if (gpu_built) {
      CHECK(generated == 1);
      verify_gpu_vdm_batch(t, cmd, pre, bound, count, warm);
   }
   if (t->ib) {
      CHECK(cmd->current_cs.gfx != NULL);
      CHECK(cmd->current_cs.gfx->stats.robust_index_draws >= SEQUENCES * views);
      CHECK(pre != NULL);
      /* libagx_dgc_draw_indexed() is pure global memory: it must not mark
       * pending_image_write_flush or emit spurious image-write CDM flushes
       * between sequences on AGX3/M5 (only the per-sequence dgc_prep flush
       * from queued root patching may fire). */
      CHECK(!pre->pending_image_write_flush);
      if (!t->counted && !t->push && !t->index && !t->tint && !t->vb &&
          (agx_chip_native_agx3(dev->dev.chip) ||
           agx_chip_g17_m5(dev->dev.chip)) &&
          agx_chip_elide_app_dispatch_barrier(dev->dev.chip)) {
         CHECK(pre->stats.flushes == pre_flushes_before + SEQUENCES * views);
         CHECK(pre->pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_VDM);
      }
   }

   /* The state is what it was: the root of a draw behind them is. */
   action(t, cb, 0);
   const unsigned all = upload_count;
   if (t->ib)
      CHECK(cmd->state.gfx.index.size == AGX_INDEX_SIZE_U16 &&
            cmd->state.gfx.index.buffer.addr == address + INDEX_B + 2048 &&
            cmd->vk.dynamic_graphics_state.ia.primitive_restart_index == 0xffff);
   end(t, cb);
   if (gpu_built)
      CHECK(pre->dgc_vdm_pending.wg_count == 0);

   if (!t->only && !gpu_built) {
      CHECK(generated == SEQUENCES * views);
      struct libagx_dgc_desc desc;
      memcpy(&desc, cpu_address(cmd, desc_address, sizeof(desc)), sizeof(desc));
      CHECK(desc.sequences == address + SEQUENCES_B);
      CHECK(desc.count == (t->counted ? address + COUNT_B : 0));
      desc.sequences = (uintptr_t)(map + SEQUENCES_B);
      desc.count = t->counted ? (uintptr_t)(map + COUNT_B) : 0;

      const struct hk_shader *fs = hk_bound_fs(cmd);
      const bool fs_reads_tokens =
         t->kind != DISPATCH && fs && t->tint && !t->plain;

      for (unsigned u = 0; u < generated; ++u) {
         const struct upload *up = &uploads[u];
         CHECK(up->generated && up->sequence == u / views);
         const unsigned i = up->sequence, v = u % views;
         CHECK(up->size == bound[i].size[v]);

         struct hk_root_descriptor_table table = {0};
         memcpy(&table, up->cpu, up->size);

         /* The CPU cannot compute from what it does not know. */
         static const uint32_t none[ARRAY_SIZE(table.host_unif)];
         if (t->math && !warm)
            CHECK(!memcmp(table.host_unif, none, sizeof(none)));

         const struct libagx_dgc_root root = {
            .address = (uintptr_t)&table,
            .size_B = up->size,
            .sequence = i,
         };
         libagx_dgc_patch_root(&desc, &root);
         if (t->dynamic_vi && i < count)
            take_strides(&table);
         if (i < count) {
            compare(t, (uint8_t *)&table, (uint8_t *)&bound[i].table[v],
                    up->size, i);
         }

         /* No fragment program keeps the table of another sequence if it reads
          * what differs. */
         if (fs_reads_tokens && u && up->prior_fs_root)
            CHECK(up->prior_fs_root == up->prior_root);
      }
   }

   /* The uploads of the draw behind them. */
   struct upload behind[MAX_VIEWS];
   const unsigned behind_count = all - generated;
   CHECK(behind_count == views || ((t->only || (gpu_built && !t->vb)) && !behind_count));
   memcpy(behind, &uploads[generated], behind_count * sizeof(behind[0]));

   static struct bound before;
   record_bound(t, SEQUENCES, seed, views, &before);
   if (gpu_built && !behind_count) {
      CHECK(uploads[0].size == before.size[0]);
      compare(t, uploads[0].cpu, (uint8_t *)&before.table[0], uploads[0].size,
              SEQUENCES);
   }
   for (unsigned v = 0; v < behind_count; ++v) {
      CHECK(!behind[v].generated && behind[v].size == before.size[v]);
      compare(t, behind[v].cpu, (uint8_t *)&before.table[v], behind[v].size,
              SEQUENCES);
   }

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static void
check(const struct test *t)
{
   name = t->name;
   if (t->kind == MESH && !mesh_shaders) {
      printf("skip %s\n", t->name);
      return;
   }

   fill_sequences(t);
   pipeline = create_pipeline(t);
   const unsigned views = t->view_mask ? util_bitcount(t->view_mask) : 1;

   /* One command buffer per sequence, with its state bound. */
   static struct bound bound[SEQUENCES];
   for (unsigned i = 0; i < SEQUENCES; ++i)
      record_bound(t, i, 0, views, &bound[i]);

   VkIndirectCommandsLayoutEXT commands = create_commands_layout(t);
   check_generated(t, commands, bound, views, false);
   check_generated(t, commands, bound, views, true);

   PROC(DestroyIndirectCommandsLayoutEXT)(device, commands, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   printf("ok   %s\n", t->name);
}

/* The memory that recording a command buffer took. */
static uint64_t
command_memory(struct hk_cmd_buffer *cmd)
{
   const struct hk_uploader *uploaders[] = {
      &cmd->uploader.main, &cmd->uploader.usc, &cmd->uploader.root,
      &cmd->uploader.streams};
   uint64_t size = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(uploaders); ++i) {
      if (!uploaders[i]->bos.next)
         continue;

      list_for_each_entry(struct hk_cmd_bo, bo, &uploaders[i]->bos, link)
         size += bo->size;
   }
   list_for_each_entry(struct hk_vdm_allocation, vdm, &cmd->vdm_allocations,
                       link)
      size += vdm->size;
   return size;
}

/* More sequences than one launch patches, and the largest count there is. */
static void
check_many(void)
{
   name = "many sequences";
   const struct test push = {name, DRAW, .push = true, .index = true};
   const struct test only = {name, DRAW, .only = true};

   keep_uploads = false;
   for (unsigned i = 0; i < 2; ++i) {
      const struct test *t = i ? &only : &push;
      pipeline = create_pipeline(t);
      VkIndirectCommandsLayoutEXT commands = create_commands_layout(t);
      VkCommandBuffer cb = begin(t, 0);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = STAGES,
         .indirectCommandsLayout = commands,
         .indirectAddress = address,
         .indirectAddressSize = BUFFER_B,
         .maxSequenceCount = i ? 1u << 20 : 10000,
         .sequenceCountAddress = address + COUNT_B,
      };
      PROC(CmdExecuteGeneratedCommandsEXT)(cb, false, &info);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      end(t, cb);
      printf("ok   %u sequences, %" PRIu64 " KiB of commands\n",
             info.maxSequenceCount, command_memory(cmd) / 1024);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      PROC(DestroyIndirectCommandsLayoutEXT)(device, commands, NULL);
      PROC(DestroyPipeline)(device, pipeline, NULL);
   }
   keep_uploads = true;
   upload_count = 0;
}

/* Multiple consecutive counted push-only graphics DGC calls in one render pass
 * batch into one pending pre_gfx root-patch launch and one pending VDM-truncate
 * launch, emit zero select_actions dispatches, preserve linked VS on native
 * AGX3, and flush cleanly on render pass end. */
static void
check_batched_gfx(void)
{
   static const struct test cases[] = {
      {"batched counted push-only, fragment reads none", DRAW, .push = true,
       .index = true, .plain = true, .counted = true},
      {"batched counted push-only, fragment reads tint", DRAW, .push = true,
       .index = true, .tint = true, .counted = true},
   };
   enum { CALLS = 3 };

   keep_uploads = true;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      const struct test *t = &cases[c];
      name = t->name;
      fill_sequences(t);
      pipeline = create_pipeline(t);
      VkIndirectCommandsLayoutEXT commands = create_commands_layout(t);

      const uint32_t warm_seed = 41 + 2 * c;
      const uint32_t seed = 42 + 2 * c;
      upload_count = 0;
      VkCommandBuffer cb = begin(t, warm_seed);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      action(t, cb, 0);
      push_constants(t, cb, seed);

      upload_count = 0;
      for (unsigned call = 0; call < CALLS; ++call)
         execute(t, cb, commands);

      CHECK(!cmd->state.generated.active);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      if (agx_chip_native_agx3(dev->dev.chip))
         CHECK(cmd->state.gfx.fast_link_vs.valid);

      struct hk_cs *pre = cmd->current_cs.pre_gfx;
      CHECK(pre != NULL);
      const bool gpu_built = pre->dgc_vdm_pending.wg_count > 0;
      CHECK(gpu_built == gpu_dgc_expected(t));

      if (gpu_built) {
         CHECK(upload_count == 1);
         CHECK(pre->dgc_vdm_pending.desc_count == CALLS);
         CHECK(pre->dgc_vdm_pending.wg_count == CALLS);
         CHECK(pre->dgc_patch_pending.count == 0);
         CHECK(pre->vdm_truncate_pending.count == 0);
         CHECK(pre->stats.cmds == 0);
      } else {
         CHECK(upload_count == CALLS * SEQUENCES);
         CHECK(pre->dgc_patch_pending.count == CALLS * SEQUENCES);
         CHECK(pre->dgc_patch_pending.desc_count == CALLS);

         const uint64_t *batched_descs = pre->dgc_patch_pending.descs.cpu;
         const uint16_t *desc_indices = pre->dgc_patch_pending.desc_indices.cpu;
         const struct libagx_dgc_root *batched_roots =
            pre->dgc_patch_pending.roots.cpu;
         for (unsigned call = 0; call < CALLS; ++call) {
            CHECK(batched_descs[call] != 0);
            for (unsigned s = 0; s < SEQUENCES; ++s) {
               const unsigned u = call * SEQUENCES + s;
               CHECK(desc_indices[u] == call);
               CHECK(batched_roots[u].address == uploads[u].gpu);
               CHECK(batched_roots[u].size_B == uploads[u].size);
               CHECK(batched_roots[u].sequence == s);
            }
         }

         if (agx_chip_vdm_stream_link_supported(dev->dev.chip)) {
            CHECK(pre->vdm_truncate_pending.count == CALLS);
            CHECK(pre->stats.cmds == 0);
         }
      }

      check_no_stale_push(t, cmd, seed);

      end(t, cb);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(pre->dgc_vdm_pending.wg_count == 0);
      CHECK(pre->dgc_patch_pending.count == 0);
      CHECK(pre->vdm_truncate_pending.count == 0);

      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
      PROC(DestroyIndirectCommandsLayoutEXT)(device, commands, NULL);
      PROC(DestroyPipeline)(device, pipeline, NULL);
      printf("ok   %s\n", t->name);
   }
}

/* Counted action-only graphics DGC must respect info->indirectAddressSize when
 * deciding VDM stream-link truncation eligibility: synthetic args_size_B must
 * never bypass hk_vdm_truncate_common_eligible(). */
static void
check_counted_only_bounds(void)
{
   name = "counted action-only bounds";
   const struct test t = {name, DRAW, .only = true, .counted = true};
   fill_sequences(&t);
   pipeline = create_pipeline(&t);
   VkIndirectCommandsLayoutEXT commands = create_commands_layout(&t);

   static const struct {
      uint64_t indirect_size;
      bool fits;
   } cases[] = {
      {sizeof(struct sequence) * SEQUENCES, true},
      {sizeof(struct sequence) * 2, false},
      {4, false},
   };

   keep_uploads = false;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkCommandBuffer cb = begin(&t, 0);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkGeneratedCommandsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
         .shaderStages = STAGES,
         .indirectCommandsLayout = commands,
         .indirectAddress = address + SEQUENCES_B,
         .indirectAddressSize = cases[i].indirect_size,
         .maxSequenceCount = SEQUENCES,
         .sequenceCountAddress = address + COUNT_B,
      };
      PROC(CmdExecuteGeneratedCommandsEXT)(cb, false, &info);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));

      if (!agx_chip_agx3_path(dev->dev.chip) &&
          agx_chip_vdm_stream_link_supported(dev->dev.chip)) {
         struct hk_cs *pre = cmd->current_cs.pre_gfx;
         CHECK(pre != NULL);
         if (cases[i].fits) {
            CHECK(pre->vdm_truncate_pending.count == 1);
            CHECK(pre->stats.cmds == 0);
         } else {
            CHECK(pre->vdm_truncate_pending.count == 0);
            CHECK(pre->stats.cmds > 0);
         }
      }

      end(&t, cb);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   keep_uploads = true;
   upload_count = 0;

   PROC(DestroyIndirectCommandsLayoutEXT)(device, commands, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   printf("ok   %s\n", name);
}

/* What vkd3d-proton asks for before it uses the extension, and the least the
 * specification allows. */
static void
check_properties(VkInstance instance, VkPhysicalDevice pdev)
{
   name = "properties";
   PFN_vkGetPhysicalDeviceFeatures2 get_features =
      (PFN_vkGetPhysicalDeviceFeatures2)vk_icdGetInstanceProcAddr(
         instance, "vkGetPhysicalDeviceFeatures2");
   PFN_vkGetPhysicalDeviceProperties2 get_properties =
      (PFN_vkGetPhysicalDeviceProperties2)vk_icdGetInstanceProcAddr(
         instance, "vkGetPhysicalDeviceProperties2");

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
   };
   VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
      .pNext = &mesh,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &dgc,
   };
   get_features(pdev, &features);
   CHECK(dgc.deviceGeneratedCommands && dgc.dynamicGeneratedPipelineLayout);
   mesh_shaders = mesh.meshShader;

   VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT p = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &p,
   };
   get_properties(pdev, &properties);

   VkShaderStageFlags stages = STAGES;
   if (mesh_shaders)
      stages |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
   CHECK((p.supportedIndirectCommandsShaderStages & stages) == stages);
   const VkIndirectCommandsInputModeFlagsEXT modes =
      VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT |
      VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT;
   CHECK(p.supportedIndirectCommandsInputModes == modes);
   CHECK(p.maxIndirectPipelineCount >= 1 << 12);
   CHECK(!p.maxIndirectShaderObjectCount ||
         p.maxIndirectShaderObjectCount >= 1 << 12);
   CHECK(p.maxIndirectSequenceCount >= 1 << 20);
   CHECK(p.maxIndirectCommandsTokenCount >= 16);
   CHECK(p.maxIndirectCommandsTokenOffset >= 2047);
   CHECK(p.maxIndirectCommandsIndirectStride >= 2048);
}

static void
create_buffer(void)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BUFFER_B,
      .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, memory, 0) == VK_SUCCESS);
   CHECK(PROC(MapMemory)(device, memory, 0, VK_WHOLE_SIZE, 0, (void **)&map) ==
         VK_SUCCESS);
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   address = PROC(GetBufferDeviceAddress)(device, &address_info);
   sequences = (struct sequence *)(map + SEQUENCES_B);
   static_assert(sizeof(struct sequence) * SEQUENCES <= COUNT_B,
                 "the sequences end before the count");
}

static void
create_image(VkImage *image, VkDeviceMemory *mem)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = MAX_VIEWS,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, *image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, mem) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, *image, *mem, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .format = info.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, MAX_VIEWS},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &color_view) == VK_SUCCESS);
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
      .apiVersion = VK_API_VERSION_1_4,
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
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   check_properties(instance, pdev);
   name = "setup";

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .meshShader = VK_TRUE,
   };
   VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
      .pNext = mesh_shaders ? &mesh : NULL,
      .deviceGeneratedCommands = VK_TRUE,
   };
   VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT dynamic_vi = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT,
      .pNext = &dgc,
      .vertexInputDynamicState = VK_TRUE,
   };
   VkPhysicalDeviceVulkan14Features f14 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
      .pNext = &dynamic_vi,
      .maintenance5 = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f14,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .multiview = VK_TRUE,
      .shaderDrawParameters = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f11,
      .features.multiDrawIndirect = VK_TRUE,
   };
   static const char *const extensions[] = {
      VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME,
      VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
      VK_EXT_MESH_SHADER_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = mesh_shaders ? 3 : 2,
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   create_buffer();
   VkImage image;
   VkDeviceMemory image_memory;
   create_image(&image, &image_memory);

   const VkPushConstantRange push = {
      STAGES | (mesh_shaders ? VK_SHADER_STAGE_MESH_BIT_EXT : 0), 0, PUSH_B};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(dev->dev.chip));
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i)
      check(&tests[i]);
   check_many();
   check_batched_gfx();
   check_counted_only_bounds();

   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyImageView)(device, color_view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, image_memory, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
