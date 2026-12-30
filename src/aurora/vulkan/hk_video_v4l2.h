/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <poll.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include <linux/videodev2.h>
#include <vk_video/vulkan_video_codec_h264std.h>
#include <vk_video/vulkan_video_codec_h265std.h>

#ifndef V4L2_PIX_FMT_P010M
#define V4L2_PIX_FMT_P010M v4l2_fourcc('P', 'M', '1', '0')
#endif

#ifndef V4L2_BUF_CAP_SUPPORTS_DMABUF
#define V4L2_BUF_CAP_SUPPORTS_DMABUF (1 << 2)
#endif

/* Optional low-latency speed hint exposed by the Linux apple-ave driver.
 * Probed dynamically via VIDIOC_QUERYCTRL; never assumed present. */
#define HK_V4L2_CID_PRIORITIZE_SPEED (V4L2_CTRL_CLASS_CODEC | 0x1200)

#define HK_V4L2_MAX_DEVICES   64
#define HK_V4L2_PATH_MAX      64
#define HK_V4L2_MAX_BUFS      32
#define HK_V4L2_MAX_PLANES    2
#define HK_V4L2_STRIDE_ALIGN  64u
#define HK_V4L2_CODED_ALIGN   16u

/* Injectable syscall table so unit tests can mock V4L2 M2M devices without
 * touching /dev/video*. NULL uses the real POSIX / Linux V4L2 operations. */
struct hk_v4l2_ops {
   void *ctx;
   int (*open)(void *ctx, const char *path, int flags);
   int (*close)(void *ctx, int fd);
   int (*ioctl)(void *ctx, int fd, unsigned long request, void *arg);
   void *(*mmap)(void *ctx, void *addr, size_t length, int prot, int flags,
                 int fd, off_t offset);
   int (*munmap)(void *ctx, void *addr, size_t length);
   int (*poll)(void *ctx, struct pollfd *fds, nfds_t nfds, int timeout_ms);
   int (*enum_devices)(void *ctx, char paths[][HK_V4L2_PATH_MAX],
                       unsigned max_paths);
};

extern const struct hk_v4l2_ops hk_v4l2_default_ops;

struct hk_video_encode_caps {
   bool supported;
   char device_path[HK_V4L2_PATH_MAX];
   char driver[32];
   char card[32];

   uint32_t min_width;
   uint32_t min_height;
   uint32_t max_width;
   uint32_t max_height;
   uint32_t step_width;
   uint32_t step_height;

   bool has_nv12;
   bool has_nv12m;
   bool has_p010;
   bool has_p010m;

   bool has_main_profile;
   bool has_main10_profile;
   StdVideoH265LevelIdc max_level_idc;

   /* H.264 encode capabilities (when the same encoder exposes V4L2_PIX_FMT_H264). */
   bool has_h264;
   uint32_t h264_min_width;
   uint32_t h264_min_height;
   uint32_t h264_max_width;
   uint32_t h264_max_height;
   uint32_t h264_step_width;
   uint32_t h264_step_height;
   bool has_h264_constrained_baseline;
   bool has_h264_main;
   bool has_h264_high;
   StdVideoH264LevelIdc h264_max_level_idc;
   int32_t h264_min_qp;
   int32_t h264_max_qp;

   bool has_vbr;
   bool has_cbr;
   bool has_cq;
   uint32_t min_bitrate;
   uint32_t max_bitrate;
   uint32_t max_peak_bitrate;
   uint32_t min_gop;
   uint32_t max_gop;
   int32_t min_qp;
   int32_t max_qp;

   bool has_b_frames_ctrl;
   bool has_force_keyframe;
   bool has_header_mode;
   bool has_prioritize_speed;
   bool supports_dmabuf;
};

struct hk_v4l2_enc_config {
   uint32_t width;
   uint32_t height;
   bool is_h264;
   bool is_10bit;
   bool want_dmabuf;
   uint32_t dmabuf_strides[HK_V4L2_MAX_PLANES];

   uint32_t profile;       /* V4L2_MPEG_VIDEO_{HEVC,H264}_PROFILE_* */
   uint32_t level;         /* V4L2_MPEG_VIDEO_{HEVC,H264}_LEVEL_* */
   uint32_t bitrate_mode;  /* V4L2_MPEG_VIDEO_BITRATE_MODE_* */
   uint32_t bitrate;
   uint32_t peak_bitrate;
   uint32_t constant_quality;
   uint32_t gop_size;
   int32_t min_qp;
   int32_t max_qp;
   uint32_t fps_num;
   uint32_t fps_den;
   bool prioritize_speed;
};

struct hk_v4l2_mmap_buf {
   uint8_t *ptrs[HK_V4L2_MAX_PLANES];
   uint32_t lengths[HK_V4L2_MAX_PLANES];
   uint32_t num_planes;
};

struct hk_v4l2_enc_session {
   const struct hk_v4l2_ops *ops;
   int fd;
   bool configured;
   bool streaming;
   bool use_dmabuf;

   uint32_t out_pixfmt;
   uint32_t out_num_planes;
   uint32_t out_strides[HK_V4L2_MAX_PLANES];
   uint32_t out_sizeimage[HK_V4L2_MAX_PLANES];
   uint32_t cap_sizeimage;

   uint32_t out_buf_count;
   uint32_t cap_buf_count;
   struct hk_v4l2_mmap_buf out_bufs[HK_V4L2_MAX_BUFS];
   struct hk_v4l2_mmap_buf cap_bufs[HK_V4L2_MAX_BUFS];

   uint32_t next_out_idx;
   uint32_t next_cap_idx;
   uint64_t frame_seq;

   struct hk_v4l2_enc_config active_cfg;
};

struct hk_v4l2_dmabuf_frame {
   int fds[HK_V4L2_MAX_PLANES];
   uint32_t offsets[HK_V4L2_MAX_PLANES];
   uint32_t lengths[HK_V4L2_MAX_PLANES];
   uint32_t strides[HK_V4L2_MAX_PLANES];
   uint32_t num_planes;
};

struct hk_v4l2_linear_plane {
   const uint8_t *data;
   uint32_t stride;
   uint32_t row_bytes;
   uint32_t rows;
};

struct hk_v4l2_encode_result {
   uint32_t bytes_written;
   bool keyframe;
   bool insufficient_buffer;
};

/* Probe /dev/video* (or mock devices) for a V4L2 M2M HEVC hardware encoder.
 * Always initializes *caps; fails closed (caps->supported = false) if absent. */
bool hk_video_v4l2_probe(const struct hk_v4l2_ops *ops,
                         struct hk_video_encode_caps *caps);

/* Map an HEVC QP [0..51] to V4L2_CID_MPEG_VIDEO_CONSTANT_QUALITY [0..100]
 * matching the apple-ave encoder's quality curve (100 = QP 0, 0 = QP 48). */
uint32_t hk_v4l2_qp_to_constant_quality(int32_t qp);

/* Map between StdVideoH265LevelIdc and V4L2_MPEG_VIDEO_HEVC_LEVEL_*. */
uint32_t hk_v4l2_h265_level_from_std(StdVideoH265LevelIdc std_level);
StdVideoH265LevelIdc hk_v4l2_h265_level_to_std(uint32_t v4l2_level);

/* Map between StdVideoH264LevelIdc and V4L2_MPEG_VIDEO_H264_LEVEL_*. */
uint32_t hk_v4l2_h264_level_from_std(StdVideoH264LevelIdc std_level);
StdVideoH264LevelIdc hk_v4l2_h264_level_to_std(uint32_t v4l2_level);

void hk_v4l2_enc_init(struct hk_v4l2_enc_session *sess,
                      const struct hk_v4l2_ops *ops);
void hk_v4l2_enc_reset(struct hk_v4l2_enc_session *sess);
void hk_v4l2_enc_finish(struct hk_v4l2_enc_session *sess);

/* Configure or dynamically update an active V4L2 M2M encode session.
 * Returns 0 on success or a negative errno (-ENOTSUP if DMABUF rejected). */
int hk_v4l2_enc_configure(struct hk_v4l2_enc_session *sess,
                          const struct hk_video_encode_caps *caps,
                          const struct hk_v4l2_enc_config *cfg);

/* Encode one frame via zero-copy V4L2_MEMORY_DMABUF.
 * Returns 0 on success (check out_res->insufficient_buffer) or negative errno. */
int hk_v4l2_enc_encode_dmabuf(struct hk_v4l2_enc_session *sess,
                              const struct hk_video_encode_caps *caps,
                              const struct hk_v4l2_dmabuf_frame *frame,
                              bool force_keyframe,
                              uint8_t *dst_bitstream,
                              size_t dst_capacity,
                              struct hk_v4l2_encode_result *out_res);

/* Encode one frame via V4L2_MEMORY_MMAP staging copy from CPU-readable planes.
 * Returns 0 on success (check out_res->insufficient_buffer) or negative errno. */
int hk_v4l2_enc_encode_mmap(struct hk_v4l2_enc_session *sess,
                            const struct hk_video_encode_caps *caps,
                            const struct hk_v4l2_linear_plane *y_plane,
                            const struct hk_v4l2_linear_plane *uv_plane,
                            bool force_keyframe,
                            uint8_t *dst_bitstream,
                            size_t dst_capacity,
                            struct hk_v4l2_encode_result *out_res);
