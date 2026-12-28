/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "hk_video_v4l2.h"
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
   struct hk_v4l2_enc_session v4l2;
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
   bool use_min_qp;
   bool use_max_qp;
   int32_t min_qp;
   int32_t max_qp;
};

enum hk_video_cmd_type {
   HK_VIDEO_CMD_BEGIN_CODING = 0,
   HK_VIDEO_CMD_CONTROL,
   HK_VIDEO_CMD_ENCODE,
   HK_VIDEO_CMD_END_CODING,
   HK_VIDEO_CMD_RESET_QUERY_POOL,
   HK_VIDEO_CMD_COPY_QUERY_POOL_RESULTS,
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
         struct hk_buffer *dst_buffer;
         uint64_t dst_offset;
         uint64_t dst_range;
         struct hk_image_view *src_view;
         struct hk_image *src_image;
         VkOffset2D coded_offset;
         VkExtent2D coded_extent;
         uint32_t base_array_layer;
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
