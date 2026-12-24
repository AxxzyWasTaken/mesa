/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "aurora/lib/agx_nir_lower_vbo.h"
#include "aurora/libagx/generated_commands.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "vk_device_generated_commands.h"
#include "vk_format.h"
#include "vk_graphics_state.h"

/* The limits of VK_EXT_device_generated_commands. A sequence is addressed in
 * dwords by 16-bit fields (struct libagx_dgc_desc), which the largest stride
 * stays far from. */
#define HK_DGC_MAX_SEQUENCES    (1u << 20)
#define HK_DGC_MAX_TOKENS       128
#define HK_DGC_MAX_TOKEN_OFFSET 2047
#define HK_DGC_MAX_STRIDE       2048

static_assert(HK_DGC_MAX_STRIDE / 4 < LIBAGX_DGC_SEQUENCE_INDEX,
              "a token dword must not alias the sequence index marker");

enum hk_generated_action {
   HK_GENERATED_DRAW,
   HK_GENERATED_DRAW_INDEXED,
   HK_GENERATED_DRAW_MESH,
   HK_GENERATED_DISPATCH,
};

struct hk_generated_action_info {
   enum hk_generated_action action;
   /* The arguments within the sequence. */
   uint32_t offset_B;
   uint32_t words;
   /* The action is the only token, so the sequences are the array of arguments
    * of a multi-draw. */
   bool only;
};

/* The action token of a layout. False for what the driver does not advertise:
 * execution sets, ray tracing and draws with a count of their own. */
static inline bool
hk_generated_action_info(const struct vk_indirect_command_layout *layout,
                         struct hk_generated_action_info *out)
{
   const uint32_t actions =
      layout->dgc_info &
      (BITFIELD_BIT(MESA_VK_DGC_DRAW) | BITFIELD_BIT(MESA_VK_DGC_DRAW_INDEXED) |
       BITFIELD_BIT(MESA_VK_DGC_DRAW_MESH) | BITFIELD_BIT(MESA_VK_DGC_DISPATCH));
   const uint32_t unsupported =
      BITFIELD_BIT(MESA_VK_DGC_IES) | BITFIELD_BIT(MESA_VK_DGC_RT);

   if (util_bitcount(actions) != 1 || (layout->dgc_info & unsupported) ||
       layout->draw_count || (layout->stride & 3) ||
       layout->stride > HK_DGC_MAX_STRIDE)
      return false;

   *out = (struct hk_generated_action_info){
      .offset_B = layout->draw_src_offset_B,
      .only = layout->dgc_info == actions,
   };

   switch (ffs(actions) - 1) {
   case MESA_VK_DGC_DRAW:
      out->action = HK_GENERATED_DRAW;
      out->words = sizeof(VkDrawIndirectCommand) / 4;
      break;
   case MESA_VK_DGC_DRAW_INDEXED:
      out->action = HK_GENERATED_DRAW_INDEXED;
      out->words = sizeof(VkDrawIndexedIndirectCommand) / 4;
      break;
   case MESA_VK_DGC_DRAW_MESH:
      out->action = HK_GENERATED_DRAW_MESH;
      out->words = sizeof(VkDrawMeshTasksIndirectCommandEXT) / 4;
      break;
   default:
      out->action = HK_GENERATED_DISPATCH;
      out->offset_B = layout->dispatch_src_offset_B;
      out->words = sizeof(VkDispatchIndirectCommand) / 4;
      break;
   }

   return true;
}

/* Everything is generated while the commands execute, into command buffer
 * memory: applications need no preprocess buffer. */
static inline void
hk_generated_memory_requirements(uint32_t memory_type_bits,
                                 VkMemoryRequirements *out)
{
   *out = (VkMemoryRequirements){
      .size = 0,
      .alignment = 4,
      .memoryTypeBits = memory_type_bits,
   };
}

/* Fill in the push constant dwords that the tokens of a layout write, and
 * return them as a mask. */
static inline uint64_t
hk_generated_push_tokens(const struct vk_indirect_command_layout *layout,
                         struct libagx_dgc_desc *desc)
{
   uint16_t src[LIBAGX_DGC_PUSH_DWORDS];
   uint64_t written = 0;

   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_PC)) {
      for (uint32_t i = 0; i < layout->n_pc_layouts; ++i) {
         const struct vk_indirect_command_push_constant_layout *pc =
            &layout->pc_layouts[i];
         assert(!((pc->dst_offset_B | pc->src_offset_B | pc->size_B) & 3));

         for (uint32_t dw = 0; dw < pc->size_B / 4; ++dw) {
            const uint32_t dst = pc->dst_offset_B / 4 + dw;
            assert(dst < LIBAGX_DGC_PUSH_DWORDS);
            if (dst >= LIBAGX_DGC_PUSH_DWORDS)
               break;
            src[dst] = pc->src_offset_B / 4 + dw;
            written |= BITFIELD64_BIT(dst);
         }
      }
   }

   if (layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_SI)) {
      const uint32_t dst = layout->si_layout.dst_offset_B / 4;
      assert(dst < LIBAGX_DGC_PUSH_DWORDS);
      if (dst < LIBAGX_DGC_PUSH_DWORDS) {
         src[dst] = LIBAGX_DGC_SEQUENCE_INDEX;
         written |= BITFIELD64_BIT(dst);
      }
   }

   desc->push_count = 0;
   u_foreach_bit64(dst, written) {
      desc->push[desc->push_count++] = (struct libagx_dgc_push){
         .dst_dw = dst,
         .src_dw = src[dst],
      };
   }

   return written;
}

/* Fill in the attributes that the vertex buffer tokens of a layout supply to a
 * vertex shader. Slots are numbered as in the root descriptor table: by the
 * attributes the shader reads. byte_strides: a prolog fetches the attributes a
 * byte at a time, as nothing is known of their alignment. */
static inline void
hk_generated_attrib_tokens(const struct vk_indirect_command_layout *layout,
                           const struct vk_vertex_input_state *vi,
                           uint64_t attribs_read, bool byte_strides,
                           struct libagx_dgc_desc *desc)
{
   desc->attrib_count = 0;

   uint32_t slot = 0;
   u_foreach_bit64(a, attribs_read) {
      const uint32_t this_slot = slot++;
      if (a >= MESA_VK_MAX_VERTEX_ATTRIBUTES ||
          !(vi->attributes_valid & BITFIELD_BIT(a)))
         continue;

      const struct vk_vertex_attribute_state *attr = &vi->attributes[a];
      if (!(layout->vertex_bindings & BITFIELD_BIT(attr->binding)))
         continue;

      const enum pipe_format format = vk_format_to_pipe_format(attr->format);
      const enum pipe_format fetch = agx_vbo_internal_format(format);
      if (fetch == PIPE_FORMAT_NONE)
         continue;

      for (uint32_t i = 0; i < layout->n_vb_layouts; ++i) {
         if (layout->vb_layouts[i].binding != attr->binding)
            continue;

         assert(desc->attrib_count < LIBAGX_DGC_MAX_ATTRIBS);
         desc->attribs[desc->attrib_count++] = (struct libagx_dgc_attrib){
            .src_dw = layout->vb_layouts[i].src_offset_B / 4,
            .slot = this_slot,
            .interchange_shift =
               byte_strides ? 0
                            : util_logbase2(util_format_get_blocksize(fetch)),
            .elsize_B = util_format_get_blocksize(format),
            .offset_B = attr->offset,
         };
         break;
      }
   }
}
