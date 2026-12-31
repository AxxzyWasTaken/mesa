/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * V4L2 Request API (stateless) hardware video decoder backend for Borealis
 * Vulkan Video (H.264, HEVC, AV1, VP9).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <linux/media.h>
#include <linux/v4l2-controls.h>
#include <linux/videodev2.h>

#include <vk_video/vulkan_video_codec_av1std.h>
#include <vk_video/vulkan_video_codec_av1std_decode.h>
#include <vk_video/vulkan_video_codec_h264std.h>
#include <vk_video/vulkan_video_codec_h264std_decode.h>
#include <vk_video/vulkan_video_codec_h265std.h>
#include <vk_video/vulkan_video_codec_h265std_decode.h>
#include <vk_video/vulkan_video_codec_vp9std.h>
#include <vk_video/vulkan_video_codec_vp9std_decode.h>
#include <vulkan/vulkan_core.h>

#include "hk_video_v4l2.h"

#define HK_V4L2_DEC_OUT_BUFS      4u
#define HK_V4L2_DEC_MAX_CAP_BUFS  24u
#define HK_V4L2_DEC_MAX_DPB_SLOTS 32u

struct hk_v4l2_dec_codec_caps {
   bool supported;
   bool has_10bit;
   uint32_t min_width;
   uint32_t min_height;
   uint32_t max_width;
   uint32_t max_height;
   uint32_t step_width;
   uint32_t step_height;
};

struct hk_video_decode_caps {
   bool supported;
   char video_path[HK_V4L2_PATH_MAX];
   char media_path[HK_V4L2_PATH_MAX];
   char driver[32];
   char card[32];
   bool is_mplane;

   bool has_nv12;
   bool has_p010;
   bool has_hevc_entry_point_offsets;
   bool has_vp9_compressed_hdr;
   bool has_av1_film_grain;

   int64_t h264_decode_mode;
   int64_t h264_start_code;
   int64_t hevc_decode_mode;
   int64_t hevc_start_code;
   uint32_t hevc_max_slice_params;
   uint32_t hevc_max_entry_point_offsets;

   struct hk_v4l2_dec_codec_caps h264;
   struct hk_v4l2_dec_codec_caps hevc;
   struct hk_v4l2_dec_codec_caps av1;
   struct hk_v4l2_dec_codec_caps vp9;
};

struct hk_v4l2_dec_output_plane {
   uint8_t *dst;
   uint32_t stride;
   uint32_t row_bytes;
   uint32_t rows;
};

struct hk_v4l2_dec_frame_out {
   const uint8_t *y_data;
   uint32_t y_stride;
   uint32_t y_row_bytes;
   uint32_t y_rows;

   const uint8_t *uv_data;
   uint32_t uv_stride;
   uint32_t uv_row_bytes;
   uint32_t uv_rows;

   uint32_t cap_index;
   uint64_t cap_timestamp;
   bool is_10bit;
   uint32_t width;
   uint32_t height;
};

struct hk_v4l2_dec_cap_slot {
   struct hk_v4l2_mmap_buf buf;
   int dpb_slot;       /* -1 if not currently bound to a DPB slot */
   uint64_t timestamp; /* unique non-zero ns timestamp: (idx + 1) * 1000 */
   bool valid;
};

struct hk_v4l2_dec_session {
   const struct hk_v4l2_ops *ops;
   int video_fd;
   int media_fd;
   bool is_mplane;
   bool configured;
   bool streaming;

   uint32_t coded_pixfmt;
   uint32_t cap_pixfmt;
   uint32_t width;
   uint32_t height;
   bool is_10bit;
   uint32_t cap_stride;
   uint32_t cap_uv_stride;
   uint32_t cap_coded_height;
   uint32_t cap_num_planes;

   uint32_t out_buf_count;
   uint32_t cap_buf_count;
   struct hk_v4l2_mmap_buf out_bufs[HK_V4L2_DEC_OUT_BUFS];
   int request_fds[HK_V4L2_DEC_OUT_BUFS];
   struct hk_v4l2_dec_cap_slot caps[HK_V4L2_DEC_MAX_CAP_BUFS];

   /* Maps Vulkan DPB slotIndex -> CAPTURE buffer index (-1 if unbound). */
   int dpb_to_cap[HK_V4L2_DEC_MAX_DPB_SLOTS];
   uint32_t next_out_idx;

   /* Persistent AV1 8-slot DPB mapping (bitstream slot -> Vulkan slot + ts). */
   int32_t av1_slot_dpb[8];
   uint64_t av1_slot_ts[8];

   /* Persistent VP9 state across frames (loop filter deltas, segmentation). */
   int8_t vp9_lf_ref_deltas[4];
   int8_t vp9_lf_mode_deltas[2];
   bool vp9_seg_abs_delta;
   uint8_t vp9_seg_feature_enabled[8];
   int16_t vp9_seg_feature_data[8][4];
   bool vp9_color_range_full;
   bool vp9_state_init;
};

/* Probe /dev/video* and /dev/media* for a V4L2 Request API stateless decoder.
 * Always initializes *caps; fails closed (caps->supported = false) if absent. */
bool hk_video_v4l2_dec_probe(const struct hk_v4l2_ops *ops,
                             struct hk_video_decode_caps *caps);

void hk_v4l2_dec_init(struct hk_v4l2_dec_session *sess,
                      const struct hk_v4l2_ops *ops);
void hk_v4l2_dec_reset(struct hk_v4l2_dec_session *sess);
void hk_v4l2_dec_finish(struct hk_v4l2_dec_session *sess);

/* Look up the V4L2 CAPTURE timestamp for a bound DPB slot (0 if absent). */
uint64_t hk_v4l2_dec_dpb_timestamp(const struct hk_v4l2_dec_session *sess,
                                   int32_t slot_index);

/* Ensure decoder session is configured and streaming for the given parameters.
 * For 10-bit streams, sps_ctrl (if non-NULL) is set before CAPTURE S_FMT(P010). */
int hk_v4l2_dec_configure(struct hk_v4l2_dec_session *sess,
                          const struct hk_video_decode_caps *caps,
                          uint32_t coded_pixfmt,
                          uint32_t width, uint32_t height,
                          bool is_10bit, uint32_t max_dpb_slots,
                          const struct v4l2_ext_control *presize_ctrl);

/* Submit one stateless decode request and wait for completion.
 * ref_slot_mask bit N indicates Vulkan DPB slot N must be kept alive.
 * setup_slot >= 0 binds the decoded CAPTURE buffer to that DPB slot. */
int hk_v4l2_dec_submit(struct hk_v4l2_dec_session *sess,
                       const uint8_t *bitstream, size_t bitstream_size,
                       struct v4l2_ext_control *controls, unsigned num_controls,
                       uint32_t ref_slot_mask, int32_t setup_slot,
                       struct hk_v4l2_dec_frame_out *out_frame);

/* Codec-specific helpers translating Vulkan Video std structs + bitstream
 * into V4L2 Request API controls and submitting them. */
int hk_v4l2_dec_decode_h264(
   struct hk_v4l2_dec_session *sess,
   const struct hk_video_decode_caps *caps,
   const StdVideoH264SequenceParameterSet *sps,
   const StdVideoH264PictureParameterSet *pps,
   const StdVideoH264ScalingLists *scaling,
   const StdVideoDecodeH264PictureInfo *pic,
   const uint32_t *slice_offsets, uint32_t slice_count,
   const VkVideoReferenceSlotInfoKHR *ref_slots, uint32_t ref_slot_count,
   int32_t setup_slot, uint32_t width, uint32_t height, bool is_10bit,
   uint32_t max_dpb_slots,
   const uint8_t *src_data, size_t src_size,
   struct hk_v4l2_dec_frame_out *out_frame);

int hk_v4l2_dec_decode_hevc(
   struct hk_v4l2_dec_session *sess,
   const struct hk_video_decode_caps *caps,
   const StdVideoH265SequenceParameterSet *sps,
   const StdVideoH265PictureParameterSet *pps,
   const StdVideoH265ScalingLists *scaling,
   const StdVideoDecodeH265PictureInfo *pic,
   const uint32_t *slice_offsets, uint32_t slice_count,
   const VkVideoReferenceSlotInfoKHR *ref_slots, uint32_t ref_slot_count,
   int32_t setup_slot, uint32_t width, uint32_t height, bool is_10bit,
   uint32_t max_dpb_slots,
   const uint8_t *src_data, size_t src_size,
   struct hk_v4l2_dec_frame_out *out_frame);

int hk_v4l2_dec_decode_av1(
   struct hk_v4l2_dec_session *sess,
   const struct hk_video_decode_caps *caps,
   const StdVideoAV1SequenceHeader *seq,
   const StdVideoDecodeAV1PictureInfo *pic,
   const int32_t ref_name_slots[STD_VIDEO_AV1_REFS_PER_FRAME],
   uint32_t frame_header_offset,
   const uint32_t *tile_offsets, const uint32_t *tile_sizes, uint32_t tile_count,
   const VkVideoReferenceSlotInfoKHR *ref_slots, uint32_t ref_slot_count,
   int32_t setup_slot, uint32_t width, uint32_t height, bool is_10bit,
   uint32_t max_dpb_slots,
   const uint8_t *src_data, size_t src_size,
   struct hk_v4l2_dec_frame_out *out_frame);

int hk_v4l2_dec_decode_vp9(
   struct hk_v4l2_dec_session *sess,
   const struct hk_video_decode_caps *caps,
   const StdVideoDecodeVP9PictureInfo *pic,
   const int32_t ref_name_slots[STD_VIDEO_VP9_REFS_PER_FRAME],
   uint32_t uncompressed_header_offset,
   uint32_t compressed_header_offset,
   uint32_t tiles_offset,
   const VkVideoReferenceSlotInfoKHR *ref_slots, uint32_t ref_slot_count,
   int32_t setup_slot, uint32_t width, uint32_t height, bool is_10bit,
   uint32_t max_dpb_slots,
   const uint8_t *src_data, size_t src_size,
   struct hk_v4l2_dec_frame_out *out_frame);
