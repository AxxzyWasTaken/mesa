/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "hk_video_v4l2.h"
#include "hk_video_v4l2_dec.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_video.h"

struct hk_buffer;
struct hk_cmd_buffer;
struct hk_device;
struct hk_image;
struct hk_image_view;
struct hk_physical_device;
struct hk_query_pool;
struct vk_queue;
struct vk_queue_submit;

struct hk_video_session {
   struct vk_video_session vk;

   simple_mtx_t lock;
   bool is_decode;
   struct hk_v4l2_enc_session v4l2;
   struct hk_v4l2_dec_session v4l2_dec;
   const struct hk_v4l2_ops *v4l2_ops;

   uint32_t quality_level;

   VkVideoEncodeRateControlModeFlagBitsKHR rc_mode;
   uint32_t bitrate;
   uint32_t max_bitrate;
   uint32_t fps_num;
   uint32_t fps_den;
   uint32_t gop_frame_count;
   uint32_t idr_period;
   int32_t min_qp;
   int32_t max_qp;
   int32_t const_qp_i;
   int32_t const_qp_p;
   bool use_min_qp;
   bool use_max_qp;
   StdVideoH265LevelIdc level_idc;
   StdVideoH264LevelIdc h264_level_idc;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_video_session, vk.base, VkVideoSessionKHR,
                               VK_OBJECT_TYPE_VIDEO_SESSION_KHR)

struct hk_video_rc_update {
   VkVideoEncodeRateControlModeFlagBitsKHR rc_mode;
   uint32_t bitrate;
   uint32_t max_bitrate;
   uint32_t fps_num;
   uint32_t fps_den;
   bool has_layer;

   bool has_h265_rc;
   uint32_t gop_frame_count;
   uint32_t idr_period;

   bool has_h265_layer;
   bool has_h264_rc;
   bool has_h264_layer;
   bool use_min_qp;
   bool use_max_qp;
   int32_t min_qp;
   int32_t max_qp;
};

enum hk_video_cmd_type {
   HK_VIDEO_CMD_BEGIN_CODING = 0,
   HK_VIDEO_CMD_CONTROL,
   HK_VIDEO_CMD_ENCODE,
   HK_VIDEO_CMD_DECODE,
   HK_VIDEO_CMD_END_CODING,
   HK_VIDEO_CMD_RESET_QUERY_POOL,
   HK_VIDEO_CMD_COPY_QUERY_POOL_RESULTS,
};

struct hk_video_decode_payload {
   VkVideoCodecOperationFlagBitsKHR op;
   StdVideoDecodeH264PictureInfo h264_pic;
   StdVideoDecodeH265PictureInfo h265_pic;
   StdVideoDecodeAV1PictureInfo av1_pic;
   StdVideoAV1TileInfo av1_tile_info;
   StdVideoAV1Quantization av1_quant;
   StdVideoAV1Segmentation av1_seg;
   StdVideoAV1LoopFilter av1_lf;
   StdVideoAV1CDEF av1_cdef;
   StdVideoAV1LoopRestoration av1_lr;
   StdVideoAV1GlobalMotion av1_gm;
   StdVideoAV1FilmGrain av1_fg;
   StdVideoDecodeVP9PictureInfo vp9_pic;
   StdVideoVP9ColorConfig vp9_color;
   StdVideoVP9LoopFilter vp9_lf;
   StdVideoVP9Segmentation vp9_seg;
   uint16_t av1_mi_col_starts[V4L2_AV1_MAX_TILE_COLS + 1u];
   uint16_t av1_mi_row_starts[V4L2_AV1_MAX_TILE_ROWS + 1u];
   uint16_t av1_width_sbs[V4L2_AV1_MAX_TILE_COLS];
   uint16_t av1_height_sbs[V4L2_AV1_MAX_TILE_ROWS];
   int32_t av1_ref_name_slots[STD_VIDEO_AV1_REFS_PER_FRAME];
   uint32_t av1_frame_header_offset;
   int32_t vp9_ref_name_slots[STD_VIDEO_VP9_REFS_PER_FRAME];
   uint32_t vp9_uncompressed_header_offset;
   uint32_t vp9_compressed_header_offset;
   uint32_t vp9_tiles_offset;
   uint32_t *offsets;
   uint32_t *sizes;
   uint32_t offset_count;
   VkVideoReferenceSlotInfoKHR ref_slots[HK_V4L2_DEC_MAX_DPB_SLOTS];
   VkVideoDecodeH264DpbSlotInfoKHR h264_dpb_info[HK_V4L2_DEC_MAX_DPB_SLOTS];
   StdVideoDecodeH264ReferenceInfo h264_ref_info[HK_V4L2_DEC_MAX_DPB_SLOTS];
   VkVideoDecodeH265DpbSlotInfoKHR h265_dpb_info[HK_V4L2_DEC_MAX_DPB_SLOTS];
   StdVideoDecodeH265ReferenceInfo h265_ref_info[HK_V4L2_DEC_MAX_DPB_SLOTS];
   uint32_t ref_slot_count;
};

struct hk_video_cmd {
   enum hk_video_cmd_type type;
   union {
      struct {
         struct hk_video_session *session;
         struct vk_video_session_parameters *params;
         bool has_rc;
         struct hk_video_rc_update rc;
      } begin_coding;
      struct {
         VkVideoCodingControlFlagsKHR flags;
         bool has_rc;
         struct hk_video_rc_update rc;
         bool has_quality;
         uint32_t quality_level;
      } control;
      struct {
         VkVideoCodecOperationFlagBitsKHR op;
         struct hk_buffer *dst_buffer;
         uint64_t dst_offset;
         uint64_t dst_range;
         struct hk_image_view *src_view;
         struct hk_image *src_image;
         VkOffset2D coded_offset;
         VkExtent2D coded_extent;
         uint32_t base_array_layer;
         bool is_keyframe;
         StdVideoH265PictureType pic_type;
         int32_t slice_qp;
         bool has_slice_qp;
         uint8_t sps_id;
         bool has_sps_id;
         struct hk_query_pool *query_pool;
         uint32_t query_index;
         uint32_t query_count;
      } encode;
      struct {
         struct hk_buffer *src_buffer;
         uint64_t src_offset;
         uint64_t src_range;
         struct hk_image_view *dst_view;
         struct hk_image *dst_image;
         VkOffset2D dst_offset;
         VkExtent2D dst_extent;
         uint32_t dst_base_layer;
         struct hk_image_view *setup_view;
         struct hk_image *setup_image;
         VkOffset2D setup_offset;
         VkExtent2D setup_extent;
         uint32_t setup_base_layer;
         int32_t setup_slot;
         struct hk_video_decode_payload *payload;
         struct hk_query_pool *query_pool;
         uint32_t query_index;
         uint32_t query_count;
      } decode;
      struct {
         struct hk_query_pool *pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query;
      struct {
         struct hk_query_pool *pool;
         uint32_t first_query;
         uint32_t query_count;
         struct hk_buffer *dst_buffer;
         uint64_t dst_offset;
         uint64_t stride;
         VkQueryResultFlags flags;
      } copy_query;
   };
};

struct hk_video_cmd_state {
   struct hk_video_session *session;
   struct vk_video_session_parameters *params;
   struct hk_query_pool *active_query_pool;
   uint32_t active_query;
};

static inline bool
hk_is_video_query_type(VkQueryType type)
{
   return type == VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR ||
          type == VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR;
}

bool hk_cmd_buffer_is_video(const struct hk_cmd_buffer *cmd);
void hk_video_free_cmd_payloads(struct hk_cmd_buffer *cmd);

VkResult hk_video_validate_profile(const struct hk_physical_device *pdev,
                                   const VkVideoProfileInfoKHR *profile);

uint32_t hk_video_query_feedback_count(const struct hk_query_pool *pool);
uint32_t hk_video_query_slot_count(const struct hk_query_pool *pool);
void hk_video_query_reset_host(struct hk_query_pool *pool,
                               uint32_t first_query, uint32_t query_count);
void hk_video_query_write_result(struct hk_query_pool *pool, uint32_t query,
                                 uint64_t offset, uint64_t bytes_written,
                                 VkQueryResultStatusKHR status);
bool hk_video_query_read_cpu(const struct hk_query_pool *pool, uint32_t query,
                             void *dst, VkQueryResultFlags flags,
                             bool available);

void hk_video_cmd_reset_query_pool(struct hk_cmd_buffer *cmd,
                                   struct hk_query_pool *pool,
                                   uint32_t first_query, uint32_t query_count);
void hk_video_cmd_begin_query(struct hk_cmd_buffer *cmd,
                              struct hk_query_pool *pool, uint32_t query);
void hk_video_cmd_end_query(struct hk_cmd_buffer *cmd,
                            struct hk_query_pool *pool, uint32_t query);
void hk_video_cmd_copy_query_pool_results(struct hk_cmd_buffer *cmd,
                                          struct hk_query_pool *pool,
                                          uint32_t first_query,
                                          uint32_t query_count,
                                          struct hk_buffer *dst_buffer,
                                          VkDeviceSize dst_offset,
                                          VkDeviceSize stride,
                                          VkQueryResultFlags flags);

VkResult hk_video_execute_cmd_buffer(struct hk_device *dev,
                                     struct hk_cmd_buffer *cmd);
VkResult hk_video_queue_submit(struct vk_queue *vk_queue,
                               struct vk_queue_submit *submit);
