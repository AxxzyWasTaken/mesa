/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What VK_EXT_device_generated_commands makes of a layout, and the code its
 * kernels run over the sequences (libagx/generated_commands.h).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_abi.h"
#include "agx_helpers.h"
#include "hk_generated_commands_core.h"
#include "libagx/libagx_dgc.h"
#include "vk_alloc.h"
#include "vk_device.h"

#undef NDEBUG
#include <assert.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static struct vk_device device;

static struct vk_indirect_command_layout *
create_layout(const VkIndirectCommandsLayoutTokenEXT *tokens, uint32_t count,
              uint32_t stride)
{
   const VkIndirectCommandsLayoutCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
      .indirectStride = stride,
      .tokenCount = count,
      .pTokens = tokens,
   };
   struct vk_indirect_command_layout *layout =
      vk_indirect_command_layout_create(&device, &info, NULL, sizeof(*layout));
   CHECK(layout);
   return layout;
}

static void
destroy_layout(struct vk_indirect_command_layout *layout)
{
   vk_indirect_command_layout_destroy(&device, NULL, layout);
}

#define TOKEN(t, o, ...)                                                       \
   (VkIndirectCommandsLayoutTokenEXT){                                         \
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT,           \
      .type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_##t##_EXT,                       \
      .offset = o,                                                             \
      __VA_ARGS__}

static const VkIndirectCommandsPushConstantTokenEXT five_dwords = {
   .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 16, 20},
};
static const VkIndirectCommandsPushConstantTokenEXT two_dwords = {
   .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, 8},
};
static const VkIndirectCommandsPushConstantTokenEXT index_dword = {
   .updateRange = {VK_SHADER_STAGE_ALL_GRAPHICS, 252, 4},
};
static const VkIndirectCommandsIndexBufferTokenEXT dxgi_indices = {
   .mode = VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
};
static const VkIndirectCommandsVertexBufferTokenEXT binding_3 = {
   .vertexBindingUnit = 3,
};
static const VkIndirectCommandsVertexBufferTokenEXT binding_5 = {
   .vertexBindingUnit = 5,
};

/* The action of a layout is found whatever comes before it. */
static void
check_actions(void)
{
   static const struct {
      VkIndirectCommandsTokenTypeEXT type;
      enum hk_generated_action action;
      uint32_t words;
   } actions[] = {
      {VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT, HK_GENERATED_DRAW, 4},
      {VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT,
       HK_GENERATED_DRAW_INDEXED, 5},
      {VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT,
       HK_GENERATED_DRAW_MESH, 3},
      {VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT, HK_GENERATED_DISPATCH, 3},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(actions); ++i) {
      for (unsigned only = 0; only < 2; ++only) {
         const VkIndirectCommandsLayoutTokenEXT tokens[] = {
            TOKEN(PUSH_CONSTANT, 0, .data.pPushConstant = &five_dwords),
            {.type = actions[i].type, .offset = 20},
         };
         struct vk_indirect_command_layout *layout =
            create_layout(tokens + only, 2 - only, 40);
         struct hk_generated_action_info info;
         CHECK(hk_generated_action_info(layout, &info));
         CHECK(info.action == actions[i].action);
         CHECK(info.offset_B == 20);
         CHECK(info.words == actions[i].words);
         CHECK(info.only == only);
         destroy_layout(layout);
      }
   }
}

/* What the properties do not offer has no action. */
static void
check_unsupported(void)
{
   static const VkIndirectCommandsTokenTypeEXT types[] = {
      VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_COUNT_EXT,
      VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT,
      VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT,
      VK_INDIRECT_COMMANDS_TOKEN_TYPE_TRACE_RAYS2_EXT,
   };
   struct hk_generated_action_info info;

   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      const VkIndirectCommandsLayoutTokenEXT token = {.type = types[i]};
      struct vk_indirect_command_layout *layout = create_layout(&token, 1, 104);
      CHECK(!hk_generated_action_info(layout, &info));
      destroy_layout(layout);
   }

   const VkIndirectCommandsExecutionSetTokenEXT set = {
      .type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT,
      .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
   };
   const VkIndirectCommandsLayoutTokenEXT ies[] = {
      TOKEN(EXECUTION_SET, 0, .data.pExecutionSet = &set),
      TOKEN(DRAW, 4),
   };
   struct vk_indirect_command_layout *layout = create_layout(ies, 2, 20);
   CHECK(!hk_generated_action_info(layout, &info));
   destroy_layout(layout);

   /* No action at all, and a stride out of range. */
   const VkIndirectCommandsLayoutTokenEXT push =
      TOKEN(PUSH_CONSTANT, 0, .data.pPushConstant = &five_dwords);
   layout = create_layout(&push, 1, 20);
   CHECK(!hk_generated_action_info(layout, &info));
   destroy_layout(layout);

   const VkIndirectCommandsLayoutTokenEXT draw = TOKEN(DRAW, 0);
   layout = create_layout(&draw, 1, HK_DGC_MAX_STRIDE);
   CHECK(hk_generated_action_info(layout, &info));
   destroy_layout(layout);
   layout = create_layout(&draw, 1, HK_DGC_MAX_STRIDE + 4);
   CHECK(!hk_generated_action_info(layout, &info));
   destroy_layout(layout);
}

/* Nothing is written ahead of time, whatever the layout and the count. */
static void
check_memory_requirements(void)
{
   VkMemoryRequirements req;
   memset(&req, 0xff, sizeof(req));
   hk_generated_memory_requirements(0x7, &req);
   CHECK(req.size == 0);
   CHECK(util_is_power_of_two_nonzero(req.alignment));
   CHECK(req.memoryTypeBits == 0x7);
}

struct sequence {
   uint32_t constants[5];
   uint32_t more[2];
   uint32_t index;
   VkBindVertexBufferIndirectCommandEXT vb[2];
   VkDrawIndirectCommand draw;
};

static struct vk_indirect_command_layout *
create_full_layout(void)
{
   const VkIndirectCommandsLayoutTokenEXT tokens[] = {
      TOKEN(PUSH_CONSTANT, offsetof(struct sequence, constants),
            .data.pPushConstant = &five_dwords),
      TOKEN(PUSH_CONSTANT, offsetof(struct sequence, more),
            .data.pPushConstant = &two_dwords),
      TOKEN(SEQUENCE_INDEX, offsetof(struct sequence, index),
            .data.pPushConstant = &index_dword),
      TOKEN(VERTEX_BUFFER, offsetof(struct sequence, vb[0]),
            .data.pVertexBuffer = &binding_5),
      TOKEN(VERTEX_BUFFER, offsetof(struct sequence, vb[1]),
            .data.pVertexBuffer = &binding_3),
      TOKEN(DRAW, offsetof(struct sequence, draw)),
   };
   return create_layout(tokens, ARRAY_SIZE(tokens), sizeof(struct sequence));
}

static void
check_push_tokens(void)
{
   struct vk_indirect_command_layout *layout = create_full_layout();
   struct libagx_dgc_desc desc = {0};

   CHECK(hk_generated_push_tokens(layout, &desc) ==
         (0x3 | (0x1full << 4) | BITFIELD64_BIT(63)));
   CHECK(desc.push_count == 8);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(desc.push[i].dst_dw == i);
      CHECK(desc.push[i].src_dw == 5 + i);
   }
   for (unsigned i = 0; i < 5; ++i) {
      CHECK(desc.push[2 + i].dst_dw == 4 + i);
      CHECK(desc.push[2 + i].src_dw == i);
   }
   CHECK(desc.push[7].dst_dw == 63);
   CHECK(desc.push[7].src_dw == LIBAGX_DGC_SEQUENCE_INDEX);
   destroy_layout(layout);
}

#define FORMAT_A VK_FORMAT_R32G32B32A32_SFLOAT
#define FORMAT_B VK_FORMAT_R8G8B8A8_UNORM
#define FORMAT_C VK_FORMAT_R16G16_SFLOAT

/* Attributes 1, 4 and 6 come from binding 5, 0 and 3. 2 is not read, and 7 is
 * read but not bound. */
static const uint64_t attribs_read =
   BITFIELD_BIT(1) | BITFIELD_BIT(4) | BITFIELD_BIT(6) | BITFIELD_BIT(7);

static struct vk_vertex_input_state
vertex_input(void)
{
   struct vk_vertex_input_state vi = {
      .bindings_valid = BITFIELD_BIT(0) | BITFIELD_BIT(3) | BITFIELD_BIT(5),
      .attributes_valid = BITFIELD_BIT(1) | BITFIELD_BIT(2) | BITFIELD_BIT(4) |
                          BITFIELD_BIT(6),
   };
   vi.attributes[1] = (struct vk_vertex_attribute_state){
      .binding = 5, .format = FORMAT_A, .offset = 32};
   vi.attributes[2] = (struct vk_vertex_attribute_state){
      .binding = 5, .format = FORMAT_A, .offset = 48};
   vi.attributes[4] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = FORMAT_B, .offset = 8};
   vi.attributes[6] = (struct vk_vertex_attribute_state){
      .binding = 3, .format = FORMAT_C, .offset = 6};
   return vi;
}

static void
check_attrib_tokens(void)
{
   struct vk_indirect_command_layout *layout = create_full_layout();
   const struct vk_vertex_input_state vi = vertex_input();
   struct libagx_dgc_desc desc = {0};

   hk_generated_attrib_tokens(layout, &vi, attribs_read, false, &desc);
   CHECK(desc.attrib_count == 2);
   CHECK(desc.attribs[0].slot == 0);
   CHECK(desc.attribs[0].src_dw == offsetof(struct sequence, vb[0]) / 4);
   CHECK(desc.attribs[0].offset_B == 32);
   CHECK(desc.attribs[0].elsize_B == 16);
   CHECK(desc.attribs[0].interchange_shift == 2);
   CHECK(desc.attribs[1].slot == 2);
   CHECK(desc.attribs[1].src_dw == offsetof(struct sequence, vb[1]) / 4);
   CHECK(desc.attribs[1].offset_B == 6);
   CHECK(desc.attribs[1].elsize_B == 4);
   CHECK(desc.attribs[1].interchange_shift == 1);
   destroy_layout(layout);
}

/* The kernels clamp like the CPU does for a buffer the application binds. */
static void
check_vertex_clamp(void)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R16G16_FLOAT,
      PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT};
   static const uint32_t sizes[] = {0, 1, 11, 12, 16, 47, 48, 1000, UINT32_MAX};
   static const uint32_t strides[] = {0, 4, 12, 16, 2048};
   static const uint32_t offsets[] = {0, 4, 12, 2047};
   const uint64_t address = 0x10005000010ull;

   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         for (unsigned t = 0; t < ARRAY_SIZE(strides); ++t) {
            for (unsigned o = 0; o < ARRAY_SIZE(offsets); ++o) {
               uint64_t cpu_base, gpu_base;
               const uint32_t cpu =
                  agx_calculate_vbo_clamp(address, formats[f], sizes[s],
                                          strides[t], offsets[o], &cpu_base);
               const uint32_t gpu = libagx_vbo_clamp(
                  address, util_format_get_blocksize(formats[f]), sizes[s],
                  strides[t], offsets[o], AGX_ZERO_PAGE_ADDRESS, &gpu_base);
               CHECK(cpu == gpu && cpu_base == gpu_base);
            }
         }
      }
   }

   /* A null buffer reads zero even if its size says otherwise. */
   uint64_t base;
   CHECK(libagx_vbo_clamp(0, 4, 64, 4, 0, AGX_ZERO_PAGE_ADDRESS, &base) == 0);
   CHECK(base == AGX_ZERO_PAGE_ADDRESS);
}

struct table {
   uint32_t before[4];
   uint32_t strides[4];
   uint32_t clamps[4];
   uint64_t bases[4];
   uint32_t push[64];
};

/* Tokens end up in the table of their sequence and nowhere else. A prolog also
 * finds the stride in the base, in bytes if it fetches byte by byte. */
static void
check_patch(bool prolog, bool byte_strides)
{
   struct vk_indirect_command_layout *layout = create_full_layout();
   const struct vk_vertex_input_state vi = vertex_input();
   struct sequence sequences[4];
   memset(sequences, 0, sizeof(sequences));
   for (unsigned i = 0; i < ARRAY_SIZE(sequences); ++i) {
      for (unsigned j = 0; j < 5; ++j)
         sequences[i].constants[j] = 100 * i + j;
      sequences[i].more[0] = 0xa000 + i;
      sequences[i].more[1] = 0xb000 + i;
      sequences[i].index = 0xdeadbeef;
      sequences[i].vb[0] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x123400001000ull + 0x100 * i,
         .size = 48 + 24 * i,
         .stride = 24,
      };
      sequences[i].vb[1] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x567800002000ull + 0x100 * i,
         .size = i == 1 ? 0 : 1000,
         .stride = 2 * i,
      };
   }

   uint32_t count = 3;
   struct libagx_dgc_desc desc = {
      .sequences = (uintptr_t)sequences,
      .count = (uintptr_t)&count,
      .zero_page = AGX_ZERO_PAGE_ADDRESS,
      .stride_B = layout->stride,
      .push_offset_B = offsetof(struct table, push),
      .attrib_base_offset_B = offsetof(struct table, bases),
      .attrib_clamp_offset_B = offsetof(struct table, clamps),
      .attrib_stride_offset_B = offsetof(struct table, strides),
   };
   hk_generated_push_tokens(layout, &desc);
   desc.stride_in_base = prolog;
   hk_generated_attrib_tokens(layout, &vi, attribs_read, byte_strides, &desc);

   struct table initial;
   memset(&initial, 0x5a, sizeof(initial));

   for (unsigned i = 0; i < ARRAY_SIZE(sequences); ++i) {
      struct table table = initial, expected = initial;
      const struct libagx_dgc_root root = {
         .address = (uintptr_t)&table,
         .size_B = sizeof(table),
         .sequence = i,
      };
      libagx_dgc_patch_root(&desc, &root);

      if (i < count) {
         expected.push[0] = 0xa000 + i;
         expected.push[1] = 0xb000 + i;
         for (unsigned j = 0; j < 5; ++j)
            expected.push[4 + j] = 100 * i + j;
         expected.push[63] = i;

         expected.clamps[0] = agx_calculate_vbo_clamp(
            sequences[i].vb[0].bufferAddress, PIPE_FORMAT_R32G32B32A32_FLOAT,
            sequences[i].vb[0].size, 24, 32, &expected.bases[0]);
         expected.strides[0] = byte_strides ? 24 : 24 / 4;
         expected.clamps[2] = agx_calculate_vbo_clamp(
            sequences[i].vb[1].bufferAddress, PIPE_FORMAT_R16G16_FLOAT,
            sequences[i].vb[1].size, 2 * i, 6, &expected.bases[2]);
         expected.strides[2] = byte_strides ? 2 * i : 2 * i / 2;
         if (prolog) {
            expected.bases[0] |= (uint64_t)expected.strides[0]
                                 << AGX_ABI_VBO_BASE_STRIDE_SHIFT;
            expected.bases[2] |= (uint64_t)expected.strides[2]
                                 << AGX_ABI_VBO_BASE_STRIDE_SHIFT;
         }
      }
      /* Otherwise the sequence is past the count and stays as it was. */
      CHECK(!memcmp(&table, &expected, sizeof(table)));
   }

   /* A table is uploaded up to what its shaders read. */
   struct {
      struct table table;
      uint32_t guard;
   } cut;
   for (unsigned size = 0; size <= sizeof(struct table); size += 4) {
      cut.table = initial;
      const struct libagx_dgc_root root = {
         .address = (uintptr_t)&cut.table,
         .size_B = size,
         .sequence = 2,
      };
      libagx_dgc_patch_root(&desc, &root);
      CHECK(!memcmp((uint8_t *)&cut.table + size, (uint8_t *)&initial + size,
                    sizeof(initial) - size));
   }

   /* An entry no table was uploaded for. */
   const struct libagx_dgc_root unused = {0};
   libagx_dgc_patch_root(&desc, &unused);

   destroy_layout(layout);
}

/* Batched root patching selects each entry's descriptor via desc_indices[],
 * respects each descriptor's own sequence count, and safely ignores empty or
 * out-of-range entries. */
static void
check_patch_batch(void)
{
   struct vk_indirect_command_layout *layout = create_full_layout();
   const struct vk_vertex_input_state vi = vertex_input();

   struct sequence seq0[3], seq1[2];
   memset(seq0, 0, sizeof(seq0));
   memset(seq1, 0, sizeof(seq1));
   for (unsigned i = 0; i < ARRAY_SIZE(seq0); ++i) {
      for (unsigned j = 0; j < 5; ++j)
         seq0[i].constants[j] = 1000 + 100 * i + j;
      seq0[i].more[0] = 0xa100 + i;
      seq0[i].more[1] = 0xb100 + i;
      seq0[i].vb[0] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x100000001000ull + 0x100 * i,
         .size = 64 + 16 * i,
         .stride = 24,
      };
      seq0[i].vb[1] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x200000002000ull + 0x100 * i,
         .size = 512,
         .stride = 8,
      };
   }
   for (unsigned i = 0; i < ARRAY_SIZE(seq1); ++i) {
      for (unsigned j = 0; j < 5; ++j)
         seq1[i].constants[j] = 2000 + 100 * i + j;
      seq1[i].more[0] = 0xc200 + i;
      seq1[i].more[1] = 0xd200 + i;
      seq1[i].vb[0] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x300000003000ull + 0x100 * i,
         .size = 96 + 32 * i,
         .stride = 32,
      };
      seq1[i].vb[1] = (VkBindVertexBufferIndirectCommandEXT){
         .bufferAddress = 0x400000004000ull + 0x100 * i,
         .size = 1024,
         .stride = 16,
      };
   }

   uint32_t count0 = 2;
   struct libagx_dgc_desc desc0 = {
      .sequences = (uintptr_t)seq0,
      .count = (uintptr_t)&count0,
      .zero_page = AGX_ZERO_PAGE_ADDRESS,
      .stride_B = layout->stride,
      .push_offset_B = offsetof(struct table, push),
      .attrib_base_offset_B = offsetof(struct table, bases),
      .attrib_clamp_offset_B = offsetof(struct table, clamps),
      .attrib_stride_offset_B = offsetof(struct table, strides),
   };
   hk_generated_push_tokens(layout, &desc0);
   hk_generated_attrib_tokens(layout, &vi, attribs_read, false, &desc0);

   struct libagx_dgc_desc desc1 = {
      .sequences = (uintptr_t)seq1,
      .count = 0,
      .zero_page = AGX_ZERO_PAGE_ADDRESS,
      .stride_B = layout->stride,
      .push_offset_B = offsetof(struct table, push),
      .attrib_base_offset_B = offsetof(struct table, bases),
      .attrib_clamp_offset_B = offsetof(struct table, clamps),
      .attrib_stride_offset_B = offsetof(struct table, strides),
      .stride_in_base = true,
   };
   hk_generated_push_tokens(layout, &desc1);
   hk_generated_attrib_tokens(layout, &vi, attribs_read, true, &desc1);

   const uint64_t descs[3] = {(uintptr_t)&desc0, (uintptr_t)&desc1, 0};

   struct table initial;
   memset(&initial, 0x5a, sizeof(initial));
   struct table tables[6], expected[6];
   for (unsigned k = 0; k < ARRAY_SIZE(tables); ++k)
      tables[k] = expected[k] = initial;

   const uint16_t desc_indices[6] = {0, 1, 0, 0, 1, 2};
   const struct libagx_dgc_root roots[6] = {
      {.address = (uintptr_t)&tables[0], .size_B = sizeof(tables[0]), .sequence = 0},
      {.address = (uintptr_t)&tables[1], .size_B = sizeof(tables[1]), .sequence = 1},
      {.address = (uintptr_t)&tables[2], .size_B = sizeof(tables[2]), .sequence = 2},
      {.address = 0, .size_B = sizeof(tables[3]), .sequence = 0},
      {.address = (uintptr_t)&tables[4], .size_B = sizeof(tables[4]), .sequence = 0},
      {.address = (uintptr_t)&tables[5], .size_B = sizeof(tables[5]), .sequence = 0},
   };

   for (uint32_t idx = 0; idx < ARRAY_SIZE(roots) + 2; ++idx)
      libagx_dgc_patch_root_batch_one(descs, desc_indices, roots, idx,
                                      ARRAY_SIZE(roots));

   /* Reference: single-descriptor libagx_dgc_patch_root() for active slots. */
   const struct libagx_dgc_root ref0 = {
      .address = (uintptr_t)&expected[0], .size_B = sizeof(expected[0]), .sequence = 0};
   libagx_dgc_patch_root(&desc0, &ref0);
   const struct libagx_dgc_root ref1 = {
      .address = (uintptr_t)&expected[1], .size_B = sizeof(expected[1]), .sequence = 1};
   libagx_dgc_patch_root(&desc1, &ref1);
   const struct libagx_dgc_root ref4 = {
      .address = (uintptr_t)&expected[4], .size_B = sizeof(expected[4]), .sequence = 0};
   libagx_dgc_patch_root(&desc1, &ref4);

   for (unsigned k = 0; k < ARRAY_SIZE(tables); ++k)
      CHECK(!memcmp(&tables[k], &expected[k], sizeof(tables[k])));

   destroy_layout(layout);
}

static void
check_count(void)
{
   uint32_t count = 7;
   CHECK(libagx_dgc_sequence_count(0, 5) == 5);
   CHECK(libagx_dgc_sequence_count((uintptr_t)&count, 5) == 5);
   CHECK(libagx_dgc_sequence_count((uintptr_t)&count, 9) == 7);
   count = 0;
   CHECK(libagx_dgc_sequence_count((uintptr_t)&count, 9) == 0);
}

static void
check_indices(void)
{
   CHECK(libagx_dgc_index_size(VK_INDEX_TYPE_UINT8, false) == 1);
   CHECK(libagx_dgc_index_size(VK_INDEX_TYPE_UINT16, false) == 2);
   CHECK(libagx_dgc_index_size(VK_INDEX_TYPE_UINT32, false) == 4);
   CHECK(libagx_dgc_index_size(57, false) == 0);
   CHECK(libagx_dgc_index_size(62 /* DXGI_FORMAT_R8_UINT */, true) == 1);
   CHECK(libagx_dgc_index_size(57 /* DXGI_FORMAT_R16_UINT */, true) == 2);
   CHECK(libagx_dgc_index_size(42 /* DXGI_FORMAT_R32_UINT */, true) == 4);
   CHECK(libagx_dgc_index_size(VK_INDEX_TYPE_UINT16, true) == 0);

   const uint8_t i8[] = {1, 0xff, 3};
   const uint16_t i16[] = {1, 0xffff, 0xff};
   const uint32_t i32[] = {1, 0xffffffff, 0xffff};
   const uint64_t a8 = (uintptr_t)i8, a16 = (uintptr_t)i16,
                  a32 = (uintptr_t)i32;

   for (unsigned restart = 0; restart < 2; ++restart) {
      CHECK(libagx_dgc_widen_index(a8, 3, 1, 0, restart) == 1);
      CHECK(libagx_dgc_widen_index(a8, 3, 1, 2, restart) == 3);
      CHECK(libagx_dgc_widen_index(a16, 3, 2, 2, restart) == 0xff);
      CHECK(libagx_dgc_widen_index(a32, 3, 4, 1, restart) == 0xffffffff);
      CHECK(libagx_dgc_widen_index(a32, 3, 4, 2, restart) == 0xffff);

      /* Past the end, also past 32 bits, and without a buffer. */
      CHECK(libagx_dgc_widen_index(a16, 3, 2, 3, restart) == 0);
      CHECK(libagx_dgc_widen_index(a16, 3, 2, 1ull << 32, restart) == 0);
      CHECK(libagx_dgc_widen_index(0, 3, 2, 0, restart) == 0);
      CHECK(libagx_dgc_widen_index(a16, 0, 2, 0, restart) == 0);
   }

   /* The largest index of the type cuts the strip only with restart. */
   CHECK(libagx_dgc_widen_index(a8, 3, 1, 1, false) == 0xff);
   CHECK(libagx_dgc_widen_index(a8, 3, 1, 1, true) == 0xffffffff);
   CHECK(libagx_dgc_widen_index(a16, 3, 2, 1, false) == 0xffff);
   CHECK(libagx_dgc_widen_index(a16, 3, 2, 1, true) == 0xffffffff);
}

static void
check_direct_index_binding(void)
{
   /* 1. Token normalization across Vulkan/DXGI U8/U16/U32, huge >128 MiB
    *    buffers, trailing partial bytes, misalignment, null, invalid type,
    *    and 48-bit VA limit clamping. */
   uint64_t addr = 0;
   uint32_t size_B = 0, index_B = 0;
   bool misaligned = false;

   /* Huge 512 MiB (>128 MiB geometry heap slot) U32 index buffer stays direct. */
   const uint32_t huge_u32[4] = {0x10000000u, 0x1u, 512u << 20,
                                 LIBAGX_DGC_VK_INDEX_UINT32};
   libagx_dgc_index_token_info(huge_u32, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == UINT64_C(0x110000000) && size_B == (512u << 20) &&
         index_B == 4u && !misaligned);

   /* DXGI U16 with 2-byte aligned base and odd trailing byte rounded down. */
   const uint32_t dxgi_u16[4] = {0x20002u, 0u, 15u, LIBAGX_DGC_DXGI_R16_UINT};
   libagx_dgc_index_token_info(dxgi_u16, true, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0x20002u && size_B == 14u && index_B == 2u && !misaligned);

   /* Vulkan U8 accepts arbitrary 1-byte alignment. */
   const uint32_t vk_u8[4] = {0x30001u, 0u, 9u, LIBAGX_DGC_VK_INDEX_UINT8};
   libagx_dgc_index_token_info(vk_u8, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0x30001u && size_B == 9u && index_B == 1u && !misaligned);

   /* Misaligned U16 and U32 flag misaligned=true for shadow copy fallback. */
   const uint32_t bad_u16[4] = {0x20001u, 0u, 16u, LIBAGX_DGC_VK_INDEX_UINT16};
   libagx_dgc_index_token_info(bad_u16, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0x20001u && size_B == 16u && index_B == 2u && misaligned);

   const uint32_t bad_u32[4] = {0x20002u, 0u, 16u, LIBAGX_DGC_DXGI_R32_UINT};
   libagx_dgc_index_token_info(bad_u32, true, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0x20002u && size_B == 16u && index_B == 4u && misaligned);

   /* Null address, >= 48-bit VA, and invalid index type normalize to zero page. */
   const uint32_t null_tok[4] = {0u, 0u, 64u, LIBAGX_DGC_VK_INDEX_UINT32};
   libagx_dgc_index_token_info(null_tok, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0u && size_B == 0u && index_B == 4u && !misaligned);

   const uint32_t hi_tok[4] = {0u, 1u << 16, 64u, LIBAGX_DGC_VK_INDEX_UINT32};
   libagx_dgc_index_token_info(hi_tok, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0u && size_B == 0u && index_B == 4u && !misaligned);

   const uint32_t inv_tok[4] = {0x1000u, 0u, 64u, 99u};
   libagx_dgc_index_token_info(inv_tok, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == 0u && size_B == 0u && index_B == 4u && !misaligned);

   /* VA-top clamping rounds down to whole elements. */
   const uint64_t near_top = (UINT64_C(1) << 48) - 10u;
   const uint32_t top_tok[4] = {(uint32_t)near_top, (uint32_t)(near_top >> 32),
                                64u, LIBAGX_DGC_VK_INDEX_UINT32};
   libagx_dgc_index_token_info(top_tok, false, &addr, &size_B, &index_B,
                               &misaligned);
   CHECK(addr == near_top && size_B == 8u && index_B == 4u && misaligned);

   /* 2. VDM slot sizing and record packing across AGX2, HAL200, and HAL300
    *    for direct huge U32/U16/U8 draws (with and without restart) and empty
    *    draws. */
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool hal200 = agx_chip_native_hal200(chip);
      const bool hal300 = agx_vdm_index_list_direct_is_hal300_inline(chip);
      for (unsigned restart = 0; restart < 2; ++restart) {
         const bool tail = hal200 && restart;
         const unsigned slot_B =
            libagx_dgc_draw_indexed_vdm_size(chip, tail, restart);
         const enum agx_index_size sizes[] = {
            AGX_INDEX_SIZE_U8, AGX_INDEX_SIZE_U16, AGX_INDEX_SIZE_U32,
         };
         for (unsigned si = 0; si < ARRAY_SIZE(sizes); ++si) {
            uint32_t words[16] = {0};
            const uint32_t count =
               sizes[si] == AGX_INDEX_SIZE_U32 ? (100u << 20) : 1024u;
            const uint64_t range_B = (uint64_t)count << sizes[si];
            struct agx_draw draw = agx_draw_indexed(
               count, 1u, 0u, 7, 0u, UINT64_C(0x110000000), range_B, sizes[si],
               restart != 0);
            const uint32_t restart_val = agx_primitive_restart_index(sizes[si]);
            uint32_t *end = agx_vdm_draw_dgc_indexed(
               words, chip, draw, AGX_PRIMITIVE_TRIANGLES, restart_val, 0x1234u,
               tail, UINT64_C(0x200000), restart != 0);
            CHECK((size_t)((uint8_t *)end - (uint8_t *)words) == slot_B);
            if (hal200) {
               unsigned off = tail ? 1u : 0u;
               if (tail)
                  CHECK(words[0] == 0x1234u);
               CHECK(words[off] == 0x40000001u);
               CHECK(words[off + 1] == restart_val);
            } else if (restart) {
               CHECK(words[0] == 0x40000001u);
               CHECK(words[1] == restart_val);
            }
         }

         /* Empty draw: links past slot on HAL200/HAL300, fills slot on AGX2. */
         uint32_t empty_words[16] = {0};
         struct agx_draw empty_draw = agx_draw_indexed(
            0u, 0u, 0u, 0, 0u, AGX_ZERO_PAGE_ADDRESS, 4u, AGX_INDEX_SIZE_U32,
            restart != 0);
         const uint64_t jump = UINT64_C(0x55000040);
         uint32_t *end = agx_vdm_draw_dgc_indexed(
            empty_words, chip, empty_draw, AGX_PRIMITIVE_TRIANGLES, 0xffffffffu,
            0x1234u, tail, jump, restart != 0);
         if (hal200 || hal300) {
            unsigned off = (hal200 && tail) ? 1u : 0u;
            if (hal200 && tail)
               CHECK(empty_words[0] == 0x1234u);
            CHECK(empty_words[off] == (0x80000000u | (uint32_t)(jump >> 32)));
            CHECK(empty_words[off + 1] == (uint32_t)jump);
            CHECK((size_t)((uint8_t *)end - (uint8_t *)empty_words) ==
                  (off + 2u) * 4u);
         } else {
            CHECK((size_t)((uint8_t *)end - (uint8_t *)empty_words) == slot_B);
         }
      }
   }
}

static unsigned layout_allocs, layout_frees, layout_creates, layout_destroys;
static bool fail_outer, fail_pipeline;

static VKAPI_ATTR void *VKAPI_CALL
count_layout_alloc(void *data, size_t size, size_t alignment,
                   VkSystemAllocationScope scope)
{
   if (fail_outer)
      return NULL;
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   void *ptr = alloc->pfnAllocation(alloc->pUserData, size, alignment, scope);
   if (ptr)
      layout_allocs++;
   return ptr;
}

static VKAPI_ATTR void VKAPI_CALL
count_layout_free(void *data, void *ptr)
{
   const VkAllocationCallbacks *alloc = vk_default_allocator();
   if (ptr)
      layout_frees++;
   alloc->pfnFree(alloc->pUserData, ptr);
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_test_pipeline_layout(VkDevice dev,
                            const VkPipelineLayoutCreateInfo *info,
                            const VkAllocationCallbacks *alloc,
                            VkPipelineLayout *out)
{
   layout_creates++;
   CHECK(info->pushConstantRangeCount == 1);
   CHECK(alloc == NULL);
   if (fail_pipeline)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *out = (VkPipelineLayout)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
destroy_test_pipeline_layout(VkDevice dev, VkPipelineLayout layout,
                             const VkAllocationCallbacks *alloc)
{
   CHECK(layout == (VkPipelineLayout)(uintptr_t)1);
   CHECK(alloc == NULL);
   layout_destroys++;
}

static void
check_dynamic_layout_failure(void)
{
   VkAllocationCallbacks alloc = *vk_default_allocator();
   alloc.pfnAllocation = count_layout_alloc;
   alloc.pfnFree = count_layout_free;

   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .size = 4,
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &range,
   };
   const VkIndirectCommandsPushConstantTokenEXT pc = {
      .updateRange = range,
   };
   VkIndirectCommandsLayoutTokenEXT tokens[] = {
      TOKEN(PUSH_CONSTANT, 0, .data.pPushConstant = &pc),
      TOKEN(DRAW, 4),
   };
   VkIndirectCommandsLayoutCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
      .pNext = &plci,
      .shaderStages = VK_SHADER_STAGE_ALL_GRAPHICS,
      .indirectStride = 20,
      .tokenCount = ARRAY_SIZE(tokens),
      .pTokens = tokens,
   };

   device.enabled_features.dynamicGeneratedPipelineLayout = true;
   device.dispatch_table.CreatePipelineLayout = create_test_pipeline_layout;
   device.dispatch_table.DestroyPipelineLayout = destroy_test_pipeline_layout;

   for (unsigned i = 0; i < 2; i++) {
      tokens[0].type = i ? VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT :
                          VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT;
      fail_pipeline = true;
      layout_allocs = layout_frees = layout_creates = layout_destroys = 0;
      struct vk_indirect_command_layout *layout =
         vk_indirect_command_layout_create(&device, &info, &alloc,
                                           sizeof(*layout));
      CHECK(layout == NULL);
      CHECK(layout_allocs == 1 && layout_frees == 1);
      CHECK(layout_creates == 1 && layout_destroys == 0);

      fail_pipeline = false;
      layout = vk_indirect_command_layout_create(&device, &info, &alloc,
                                                  sizeof(*layout));
      CHECK(layout && layout->delete_layout);
      CHECK(layout->layout == (VkPipelineLayout)(uintptr_t)1);
      vk_indirect_command_layout_destroy(&device, &alloc, layout);
      CHECK(layout_allocs == 2 && layout_frees == 2);
      CHECK(layout_creates == 2 && layout_destroys == 1);
   }

   /* Initial allocation failure must not create a nested layout. */
   fail_outer = true;
   CHECK(vk_indirect_command_layout_create(&device, &info, &alloc,
            sizeof(struct vk_indirect_command_layout)) == NULL);
   CHECK(layout_allocs == 2 && layout_frees == 2);
   CHECK(layout_creates == 2 && layout_destroys == 1);
   fail_outer = false;

   /* An explicitly supplied layout is borrowed, not created or destroyed. */
   info.pNext = NULL;
   info.pipelineLayout = (VkPipelineLayout)(uintptr_t)2;
   struct vk_indirect_command_layout *layout =
      vk_indirect_command_layout_create(&device, &info, &alloc,
                                        sizeof(*layout));
   CHECK(layout && !layout->delete_layout);
   CHECK(layout->layout == info.pipelineLayout);
   vk_indirect_command_layout_destroy(&device, &alloc, layout);
   CHECK(layout_allocs == 3 && layout_frees == 3);
   CHECK(layout_creates == 2 && layout_destroys == 1);

   device.dispatch_table.CreatePipelineLayout = NULL;
   device.dispatch_table.DestroyPipelineLayout = NULL;
   device.enabled_features.dynamicGeneratedPipelineLayout = false;
}

int
main(void)
{
   vk_object_base_init(NULL, &device.base, VK_OBJECT_TYPE_DEVICE);
   device.alloc = *vk_default_allocator();

   check_dynamic_layout_failure();
   check_actions();
   check_unsupported();
   check_memory_requirements();
   check_push_tokens();
   check_attrib_tokens();
   check_vertex_clamp();
   check_patch(false, false);
   check_patch(true, false);
   check_patch(true, true);
   check_patch_batch();
   check_count();
   check_indices();
   check_direct_index_binding();

   /* The token that names DXGI indices is told from the other. */
   const VkIndirectCommandsLayoutTokenEXT tokens[] = {
      TOKEN(INDEX_BUFFER, 4, .data.pIndexBuffer = &dxgi_indices),
      TOKEN(DRAW_INDEXED, 20),
   };
   struct vk_indirect_command_layout *layout = create_layout(tokens, 2, 40);
   CHECK(layout->index_mode_is_dx && layout->index_src_offset_B == 4);
   destroy_layout(layout);
   vk_object_base_finish(&device.base);
   return 0;
}
