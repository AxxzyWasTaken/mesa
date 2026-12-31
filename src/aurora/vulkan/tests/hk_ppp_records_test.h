/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What draws send on M1 and M2, for tests. The stream of a render points to
 * records of state, and a draw leaves out the records that stay the same.
 */
#ifndef HK_PPP_RECORDS_TEST_H
#define HK_PPP_RECORDS_TEST_H

#include "agx_helpers.h"
#include "hk_cmd_buffer.h"

#include <stdio.h>
#include <stdlib.h>

struct ppp_records {
   struct AGX_FRAGMENT_CONTROL control;
   struct AGX_FRAGMENT_FACE front_face, back_face;
   struct AGX_FRAGMENT_FACE_2 front_face_2, back_face_2;
};

/* The memory of the command buffer behind a GPU address */
static inline const uint8_t *
ppp_records_map(struct hk_cmd_buffer *cmd, uint64_t addr, size_t size)
{
   struct hk_uploader *uploaders[] = {
      &cmd->uploader.main,
      &cmd->uploader.vdm,
      &cmd->uploader.streams,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(uploaders); ++i) {
      list_for_each_entry(struct hk_cmd_bo, cbo, &uploaders[i]->bos, link) {
         struct agx_bo *bo = cbo->bo;
         if (addr >= bo->va->addr && addr + size <= bo->va->addr + bo->size)
            return (const uint8_t *)agx_bo_map(bo) + (addr - bo->va->addr);
      }
   }
   fprintf(stderr, "FAIL the command buffer does not own its state\n");
   exit(1);
}

/* Updates the records with what the stream from cur to end sends. */
static inline void
ppp_records_read(struct hk_cmd_buffer *cmd, const uint8_t *cur,
                 const uint8_t *end, struct ppp_records *out)
{
   while (cur < end) {
      const unsigned type = cur[3] >> 5;
      switch (type) {
      case AGX_VDM_BLOCK_TYPE_BARRIER:
         cur += AGX_VDM_BARRIER_LENGTH;
         break;
      case AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE: {
         agx_unpack(stderr, cur, PPP_STATE, state);
         const uint8_t *rec = ppp_records_map(
            cmd, ((uint64_t)state.pointer_hi << 32) | state.pointer_lo,
            state.size_words * 4);
         agx_unpack(stderr, rec, PPP_HEADER, header);
         rec += AGX_PPP_HEADER_LENGTH;
#define READ(T, name)                                                          \
   if (header.fragment_##name) {                                               \
      agx_unpack(stderr, rec, T, value);                                       \
      out->name = value;                                                       \
      rec += AGX_##T##_LENGTH;                                                 \
   }
         READ(FRAGMENT_CONTROL, control)
         if (header.fragment_control_2)
            rec += AGX_FRAGMENT_CONTROL_LENGTH;
         READ(FRAGMENT_FACE, front_face)
         READ(FRAGMENT_FACE_2, front_face_2)
         if (header.fragment_front_stencil)
            rec += AGX_FRAGMENT_STENCIL_LENGTH;
         READ(FRAGMENT_FACE, back_face)
         READ(FRAGMENT_FACE_2, back_face_2)
#undef READ
         cur += AGX_PPP_STATE_LENGTH;
         break;
      }
      case AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE: {
         agx_unpack(stderr, cur, VDM_STATE, state);
         size_t size = AGX_VDM_STATE_LENGTH;
         if (state.restart_index_present)
            size += AGX_VDM_STATE_RESTART_INDEX_LENGTH;
         if (state.vertex_shader_word_0_present)
            size += AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH;
         if (state.vertex_shader_word_1_present)
            size += AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH;
         if (state.vertex_outputs_present)
            size += AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH;
         if (state.tessellation_present)
            size += AGX_VDM_STATE_TESSELLATION_LENGTH;
         if (state.vertex_unknown_present)
            size += AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH;
         if (state.tessellation_scale_present)
            size += AGX_VDM_STATE_TESSELLATION_SCALE_LENGTH;
         cur += state.tessellation_scale_present ? size : ALIGN_POT(size, 8);
         break;
      }
      case AGX_VDM_BLOCK_TYPE_INDEX_LIST: {
         agx_unpack(stderr, cur, INDEX_LIST, list);
         cur += AGX_INDEX_LIST_LENGTH;
         if (list.index_buffer_present)
            cur += AGX_INDEX_LIST_BUFFER_LO_LENGTH;
         if (list.index_count_present)
            cur += AGX_INDEX_LIST_COUNT_LENGTH;
         if (list.instance_count_present)
            cur += AGX_INDEX_LIST_INSTANCES_LENGTH;
         if (list.start_present)
            cur += AGX_INDEX_LIST_START_LENGTH;
         if (list.indirect_buffer_present)
            cur += AGX_INDEX_LIST_INDIRECT_BUFFER_LENGTH;
         if (list.index_buffer_size_present)
            cur += AGX_INDEX_LIST_BUFFER_SIZE_LENGTH;
         break;
      }
      default:
         fprintf(stderr, "FAIL the stream has a block of type %u\n", type);
         exit(1);
      }
   }
   if (cur != end) {
      fprintf(stderr, "FAIL the last block of the stream is too long\n");
      exit(1);
   }
}

#endif
