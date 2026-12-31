/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * V4L2 Request API (stateless) hardware video decoder backend for Borealis
 * Vulkan Video (H.264, HEVC, AV1, VP9).
 */

#include "hk_video_v4l2_dec.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/u_math.h"

#define HK_V4L2_DEC_POLL_TIMEOUT_MS 5000
#define HK_V4L2_DEC_BITSTREAM_PAD   64u
#define HK_V4L2_DEC_MAX_SLICE_LIMIT 600u
#define HK_V4L2_DEC_MAX_EP_LIMIT    256u
#define HK_V4L2_DEC_MAX_TILE_LIMIT  512u

#ifndef V4L2_BUF_CAP_SUPPORTS_REQUESTS
#define V4L2_BUF_CAP_SUPPORTS_REQUESTS (1 << 3)
#endif

#ifndef V4L2_BUF_FLAG_REQUEST_FD
#define V4L2_BUF_FLAG_REQUEST_FD 0x00800000
#endif

#ifndef V4L2_CTRL_WHICH_REQUEST_VAL
#define V4L2_CTRL_WHICH_REQUEST_VAL 0x0f010000
#endif

static inline const struct hk_v4l2_ops *
hk_dec_get_ops(const struct hk_v4l2_ops *ops)
{
   return ops ? ops : &hk_v4l2_default_ops;
}

static int
hk_dec_xioctl(const struct hk_v4l2_ops *ops, int fd, unsigned long req,
              void *arg)
{
   int ret;
   do {
      errno = 0;
      ret = ops->ioctl(ops->ctx, fd, req, arg);
   } while (ret < 0 && errno == EINTR);

   if (ret < 0)
      return errno ? -errno : -EIO;
   return 0;
}

static int
hk_dec_set_ext_ctrls(const struct hk_v4l2_ops *ops, int fd, int request_fd,
                     struct v4l2_ext_control *ctrls, unsigned count)
{
   if (!ctrls || !count)
      return 0;
   struct v4l2_ext_controls ext = {
      .controls = ctrls,
      .count = count,
      .request_fd = request_fd >= 0 ? request_fd : 0,
      .which = request_fd >= 0 ? V4L2_CTRL_WHICH_REQUEST_VAL
                               : V4L2_CTRL_WHICH_CUR_VAL,
   };
   return hk_dec_xioctl(ops, fd, VIDIOC_S_EXT_CTRLS, &ext);
}

static int
hk_dec_query_ext_ctrl(const struct hk_v4l2_ops *ops, int fd, uint32_t id,
                      struct v4l2_query_ext_ctrl *out)
{
   memset(out, 0, sizeof(*out));
   out->id = id;
   return hk_dec_xioctl(ops, fd, VIDIOC_QUERY_EXT_CTRL, out);
}

/* --- Small RBSP / raw bitstream reader --- */

struct hk_bits {
   const uint8_t *data;
   size_t size;
   size_t byte;
   uint8_t cur;
   unsigned left;
   size_t pos;
   unsigned zeros;
   bool rbsp;
   bool error;
};

static void
hk_bits_init(struct hk_bits *b, const uint8_t *data, size_t size, bool rbsp)
{
   b->data = data;
   b->size = size;
   b->byte = 0;
   b->cur = 0;
   b->left = 0;
   b->pos = 0;
   b->zeros = 0;
   b->rbsp = rbsp;
   b->error = false;
}

static uint32_t
hk_bits_bit(struct hk_bits *b)
{
   if (!b->left) {
      if (b->byte >= b->size) {
         b->error = true;
         return 0;
      }
      if (b->rbsp && b->zeros >= 2 && b->data[b->byte] == 0x03) {
         b->byte++;
         b->zeros = 0;
         if (b->byte >= b->size) {
            b->error = true;
            return 0;
         }
      }
      b->cur = b->data[b->byte++];
      b->zeros = b->cur ? 0 : b->zeros + 1;
      b->left = 8;
   }
   b->left--;
   b->pos++;
   return (b->cur >> b->left) & 1u;
}

static uint32_t
hk_bits_read(struct hk_bits *b, unsigned count)
{
   uint32_t val = 0;
   if (count > 32) {
      b->error = true;
      return 0;
   }
   while (count-- && !b->error)
      val = (val << 1) | hk_bits_bit(b);
   return val;
}

static void
hk_bits_skip(struct hk_bits *b, size_t count)
{
   while (count-- && !b->error)
      hk_bits_bit(b);
}

static uint32_t
hk_bits_ue(struct hk_bits *b)
{
   unsigned zeros = 0;
   while (!hk_bits_bit(b)) {
      if (b->error || ++zeros >= 32) {
         b->error = true;
         return 0;
      }
   }
   return ((1u << zeros) - 1u) + hk_bits_read(b, zeros);
}

static int32_t
hk_bits_se(struct hk_bits *b)
{
   uint32_t v = hk_bits_ue(b);
   if (v & 1u)
      return (int32_t)((v + 1u) >> 1);
   return -(int32_t)(v >> 1);
}

static unsigned
hk_ceil_log2(unsigned v)
{
   unsigned bits = 0;
   for (v = v ? v - 1u : 0u; v; v >>= 1)
      bits++;
   return bits;
}

static size_t
hk_strip_start_code(const uint8_t *data, size_t size)
{
   if (size >= 4 && data[0] == 0 && data[1] == 0 && data[2] == 0 && data[3] == 1)
      return 4;
   if (size >= 3 && data[0] == 0 && data[1] == 0 && data[2] == 1)
      return 3;
   return 0;
}

static void
hk_dec_set_buf_timestamp(struct v4l2_buffer *buf, uint64_t ts_ns)
{
   buf->timestamp.tv_sec = (time_t)(ts_ns / 1000000000ull);
   buf->timestamp.tv_usec = (suseconds_t)((ts_ns % 1000000000ull) / 1000ull);
}

static uint64_t
hk_dec_cap_index_ts(uint32_t cap_idx)
{
   /* Strictly positive, microsecond-aligned ns timestamp (matches V4L2 timeval). */
   return (uint64_t)(cap_idx + 1u) * 1000ull;
}

/* --- Device probing --- */

static void
hk_dec_fill_framesizes(const struct hk_v4l2_ops *ops, int fd, uint32_t pixfmt,
                       struct hk_v4l2_dec_codec_caps *cc)
{
   cc->min_width = 64;
   cc->min_height = 64;
   cc->max_width = 4096;
   cc->max_height = 4096;
   cc->step_width = 2;
   cc->step_height = 2;

   struct v4l2_frmsizeenum fsize;
   memset(&fsize, 0, sizeof(fsize));
   fsize.index = 0;
   fsize.pixel_format = pixfmt;
   if (hk_dec_xioctl(ops, fd, VIDIOC_ENUM_FRAMESIZES, &fsize) == 0) {
      if (fsize.type == V4L2_FRMSIZE_TYPE_STEPWISE ||
          fsize.type == V4L2_FRMSIZE_TYPE_CONTINUOUS) {
         cc->min_width = MAX2(fsize.stepwise.min_width, 16u);
         cc->min_height = MAX2(fsize.stepwise.min_height, 16u);
         cc->max_width = MAX2(fsize.stepwise.max_width, cc->min_width);
         cc->max_height = MAX2(fsize.stepwise.max_height, cc->min_height);
         cc->step_width = MAX2(fsize.stepwise.step_width, 1u);
         cc->step_height = MAX2(fsize.stepwise.step_height, 1u);
      }
   }
}

static void
hk_dec_set_fmt(struct v4l2_format *fmt, uint32_t type, uint32_t pixfmt,
               uint32_t w, uint32_t h, bool mplane)
{
   memset(fmt, 0, sizeof(*fmt));
   fmt->type = type;
   if (mplane) {
      fmt->fmt.pix_mp.width = w;
      fmt->fmt.pix_mp.height = h;
      fmt->fmt.pix_mp.pixelformat = pixfmt;
      fmt->fmt.pix_mp.field = V4L2_FIELD_NONE;
      fmt->fmt.pix_mp.num_planes = 1;
   } else {
      fmt->fmt.pix.width = w;
      fmt->fmt.pix.height = h;
      fmt->fmt.pix.pixelformat = pixfmt;
      fmt->fmt.pix.field = V4L2_FIELD_NONE;
   }
}

static uint32_t
hk_dec_fmt_pixfmt(const struct v4l2_format *fmt)
{
   return V4L2_TYPE_IS_MULTIPLANAR(fmt->type) ? fmt->fmt.pix_mp.pixelformat
                                              : fmt->fmt.pix.pixelformat;
}

static bool
hk_dec_probe_10bit_ctrl(const struct hk_v4l2_ops *ops, int fd,
                        uint32_t out_type, bool mplane, uint32_t coded_pixfmt)
{
   struct v4l2_format fmt;
   hk_dec_set_fmt(&fmt, out_type, coded_pixfmt, 1920, 1088, mplane);
   if (hk_dec_xioctl(ops, fd, VIDIOC_S_FMT, &fmt) != 0)
      return false;

   uint32_t w = mplane ? fmt.fmt.pix_mp.width : fmt.fmt.pix.width;
   uint32_t h = mplane ? fmt.fmt.pix_mp.height : fmt.fmt.pix.height;
   if (w < 16 || h < 16)
      return false;

   struct v4l2_ext_control ctrl;
   memset(&ctrl, 0, sizeof(ctrl));

   struct v4l2_ctrl_hevc_sps hevc_sps;
   struct v4l2_ctrl_av1_sequence av1_seq;
   struct v4l2_ctrl_vp9_frame vp9_frame;

   switch (coded_pixfmt) {
   case V4L2_PIX_FMT_HEVC_SLICE:
      memset(&hevc_sps, 0, sizeof(hevc_sps));
      hevc_sps.pic_width_in_luma_samples = w;
      hevc_sps.pic_height_in_luma_samples = h;
      hevc_sps.chroma_format_idc = 1;
      hevc_sps.bit_depth_luma_minus8 = 2;
      hevc_sps.bit_depth_chroma_minus8 = 2;
      hevc_sps.log2_max_pic_order_cnt_lsb_minus4 = 4;
      hevc_sps.log2_diff_max_min_luma_coding_block_size = 3;
      hevc_sps.log2_diff_max_min_luma_transform_block_size = 3;
      hevc_sps.sps_max_dec_pic_buffering_minus1 = 4;
      ctrl.id = V4L2_CID_STATELESS_HEVC_SPS;
      ctrl.ptr = &hevc_sps;
      ctrl.size = sizeof(hevc_sps);
      break;
   case V4L2_PIX_FMT_AV1_FRAME:
      memset(&av1_seq, 0, sizeof(av1_seq));
      av1_seq.seq_profile = 0;
      av1_seq.bit_depth = 10;
      av1_seq.flags = V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_X |
                      V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_Y;
      av1_seq.max_frame_width_minus_1 = w - 1;
      av1_seq.max_frame_height_minus_1 = h - 1;
      ctrl.id = V4L2_CID_STATELESS_AV1_SEQUENCE;
      ctrl.ptr = &av1_seq;
      ctrl.size = sizeof(av1_seq);
      break;
   case V4L2_PIX_FMT_VP9_FRAME:
      memset(&vp9_frame, 0, sizeof(vp9_frame));
      vp9_frame.profile = 2;
      vp9_frame.bit_depth = 10;
      vp9_frame.frame_width_minus_1 = w - 1;
      vp9_frame.frame_height_minus_1 = h - 1;
      vp9_frame.flags = V4L2_VP9_FRAME_FLAG_X_SUBSAMPLING |
                        V4L2_VP9_FRAME_FLAG_Y_SUBSAMPLING;
      ctrl.id = V4L2_CID_STATELESS_VP9_FRAME;
      ctrl.ptr = &vp9_frame;
      ctrl.size = sizeof(vp9_frame);
      break;
   default:
      return false;
   }

   if (hk_dec_set_ext_ctrls(ops, fd, -1, &ctrl, 1) != 0)
      return false;

   /* Confirm P010 appears on CAPTURE after setting the 10-bit parameter control. */
   uint32_t cap_type = mplane ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                              : V4L2_BUF_TYPE_VIDEO_CAPTURE;
   for (uint32_t idx = 0; idx < 32; idx++) {
      struct v4l2_fmtdesc fdsc;
      memset(&fdsc, 0, sizeof(fdsc));
      fdsc.index = idx;
      fdsc.type = cap_type;
      if (hk_dec_xioctl(ops, fd, VIDIOC_ENUM_FMT, &fdsc) != 0)
         break;
      if (fdsc.pixelformat == V4L2_PIX_FMT_P010)
         return true;
   }
   return false;
}

static bool
hk_dec_find_media_path(const struct hk_v4l2_ops *ops,
                       const char *bus_info, size_t bus_info_cap,
                       char out_path[HK_V4L2_PATH_MAX])
{
   if (!bus_info || !bus_info_cap)
      return false;
   const size_t bus_len = strnlen(bus_info, bus_info_cap);
   if (bus_len == 0)
      return false;

   for (int i = 0; i < 32; i++) {
      char path[HK_V4L2_PATH_MAX];
      snprintf(path, sizeof(path), "/dev/media%d", i);
      int mfd = ops->open(ops->ctx, path, O_RDWR | O_CLOEXEC);
      if (mfd < 0)
         continue;

      struct media_device_info minfo;
      memset(&minfo, 0, sizeof(minfo));
      bool match =
         hk_dec_xioctl(ops, mfd, MEDIA_IOC_DEVICE_INFO, &minfo) == 0 &&
         bus_len == strnlen((const char *)minfo.bus_info, sizeof(minfo.bus_info)) &&
         memcmp(minfo.bus_info, bus_info, bus_len) == 0;
      ops->close(ops->ctx, mfd);
      if (match) {
         snprintf(out_path, HK_V4L2_PATH_MAX, "%s", path);
         return true;
      }
   }
   return false;
}

static bool
hk_dec_probe_device(const struct hk_v4l2_ops *ops, const char *video_path,
                    struct hk_video_decode_caps *caps)
{
   int fd = ops->open(ops->ctx, video_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
   if (fd < 0)
      return false;

   struct v4l2_capability vcap;
   memset(&vcap, 0, sizeof(vcap));
   if (hk_dec_xioctl(ops, fd, VIDIOC_QUERYCAP, &vcap) != 0) {
      ops->close(ops->ctx, fd);
      return false;
   }

   uint32_t dev_caps = (vcap.capabilities & V4L2_CAP_DEVICE_CAPS)
                          ? vcap.device_caps
                          : vcap.capabilities;
   if (!(dev_caps & V4L2_CAP_STREAMING)) {
      ops->close(ops->ctx, fd);
      return false;
   }

   bool mplane = false;
   if (dev_caps & V4L2_CAP_VIDEO_M2M_MPLANE)
      mplane = true;
   else if (!(dev_caps & V4L2_CAP_VIDEO_M2M)) {
      ops->close(ops->ctx, fd);
      return false;
   }

   uint32_t out_type = mplane ? V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
                              : V4L2_BUF_TYPE_VIDEO_OUTPUT;
   uint32_t cap_type = mplane ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                              : V4L2_BUF_TYPE_VIDEO_CAPTURE;

   struct v4l2_create_buffers cbuf;
   memset(&cbuf, 0, sizeof(cbuf));
   cbuf.memory = V4L2_MEMORY_MMAP;
   cbuf.format.type = out_type;
   if (hk_dec_xioctl(ops, fd, VIDIOC_CREATE_BUFS, &cbuf) != 0 ||
       !(cbuf.capabilities & V4L2_BUF_CAP_SUPPORTS_REQUESTS)) {
      ops->close(ops->ctx, fd);
      return false;
   }

   struct hk_video_decode_caps probed;
   memset(&probed, 0, sizeof(probed));
   probed.is_mplane = mplane;
   snprintf(probed.video_path, sizeof(probed.video_path), "%s", video_path);
   snprintf(probed.driver, sizeof(probed.driver), "%.*s",
            (int)sizeof(vcap.driver), (const char *)vcap.driver);
   snprintf(probed.card, sizeof(probed.card), "%.*s",
            (int)sizeof(vcap.card), (const char *)vcap.card);

   if (!hk_dec_find_media_path(ops, (const char *)vcap.bus_info,
                               sizeof(vcap.bus_info), probed.media_path)) {
      ops->close(ops->ctx, fd);
      return false;
   }

   for (uint32_t idx = 0; idx < 32; idx++) {
      struct v4l2_fmtdesc fdsc;
      memset(&fdsc, 0, sizeof(fdsc));
      fdsc.index = idx;
      fdsc.type = out_type;
      if (hk_dec_xioctl(ops, fd, VIDIOC_ENUM_FMT, &fdsc) != 0)
         break;
      switch (fdsc.pixelformat) {
      case V4L2_PIX_FMT_H264_SLICE:
         probed.h264.supported = true;
         hk_dec_fill_framesizes(ops, fd, fdsc.pixelformat, &probed.h264);
         break;
      case V4L2_PIX_FMT_HEVC_SLICE:
         probed.hevc.supported = true;
         hk_dec_fill_framesizes(ops, fd, fdsc.pixelformat, &probed.hevc);
         break;
      case V4L2_PIX_FMT_AV1_FRAME:
         probed.av1.supported = true;
         hk_dec_fill_framesizes(ops, fd, fdsc.pixelformat, &probed.av1);
         break;
      case V4L2_PIX_FMT_VP9_FRAME:
         probed.vp9.supported = true;
         hk_dec_fill_framesizes(ops, fd, fdsc.pixelformat, &probed.vp9);
         break;
      default:
         break;
      }
   }

   for (uint32_t idx = 0; idx < 32; idx++) {
      struct v4l2_fmtdesc fdsc;
      memset(&fdsc, 0, sizeof(fdsc));
      fdsc.index = idx;
      fdsc.type = cap_type;
      if (hk_dec_xioctl(ops, fd, VIDIOC_ENUM_FMT, &fdsc) != 0)
         break;
      if (fdsc.pixelformat == V4L2_PIX_FMT_NV12)
         probed.has_nv12 = true;
      else if (fdsc.pixelformat == V4L2_PIX_FMT_P010)
         probed.has_p010 = true;
   }

   if (!probed.has_nv12) {
      ops->close(ops->ctx, fd);
      return false;
   }

   struct v4l2_query_ext_ctrl qctrl;
   if (probed.h264.supported) {
      /* Prefer FRAME_BASED + ANNEX_B when advertised by the driver. */
      probed.h264_decode_mode = V4L2_STATELESS_H264_DECODE_MODE_FRAME_BASED;
      probed.h264_start_code = V4L2_STATELESS_H264_START_CODE_ANNEX_B;
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_H264_DECODE_MODE,
                                &qctrl) == 0) {
         if (qctrl.maximum < V4L2_STATELESS_H264_DECODE_MODE_FRAME_BASED)
            probed.h264_decode_mode = qctrl.default_value;
      }
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_H264_START_CODE,
                                &qctrl) == 0) {
         if (qctrl.maximum < V4L2_STATELESS_H264_START_CODE_ANNEX_B)
            probed.h264_start_code = qctrl.default_value;
      }
      if (probed.h264_decode_mode != V4L2_STATELESS_H264_DECODE_MODE_FRAME_BASED)
         probed.h264.supported = false;
   }

   if (probed.hevc.supported) {
      probed.hevc_decode_mode = V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED;
      probed.hevc_start_code = V4L2_STATELESS_HEVC_START_CODE_NONE;
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_HEVC_DECODE_MODE,
                                &qctrl) == 0) {
         if (qctrl.maximum < V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED)
            probed.hevc_decode_mode = qctrl.default_value;
      }
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_HEVC_START_CODE,
                                &qctrl) == 0) {
         probed.hevc_start_code = qctrl.default_value;
      }
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_HEVC_SLICE_PARAMS,
                                &qctrl) == 0) {
         probed.hevc_max_slice_params =
            qctrl.dims[0] ? MIN2(qctrl.dims[0], 4096u)
                          : HK_V4L2_DEC_MAX_SLICE_LIMIT;
      } else {
         probed.hevc_max_slice_params = HK_V4L2_DEC_MAX_SLICE_LIMIT;
      }
      if (hk_dec_query_ext_ctrl(ops, fd,
                                V4L2_CID_STATELESS_HEVC_ENTRY_POINT_OFFSETS,
                                &qctrl) == 0) {
         probed.has_hevc_entry_point_offsets = true;
         probed.hevc_max_entry_point_offsets =
            qctrl.dims[0] ? MIN2(qctrl.dims[0], 65536u)
                          : HK_V4L2_DEC_MAX_EP_LIMIT;
      }
      if (probed.hevc_decode_mode != V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED) {
         probed.hevc.supported = false;
      } else {
         probed.hevc.has_10bit =
            hk_dec_probe_10bit_ctrl(ops, fd, out_type, mplane,
                                    V4L2_PIX_FMT_HEVC_SLICE);
         if (probed.hevc.has_10bit)
            probed.has_p010 = true;
      }
   }

   if (probed.av1.supported) {
      probed.has_av1_film_grain =
         hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_AV1_FILM_GRAIN,
                               &qctrl) == 0;
      probed.av1.has_10bit =
         hk_dec_probe_10bit_ctrl(ops, fd, out_type, mplane,
                                 V4L2_PIX_FMT_AV1_FRAME);
      if (probed.av1.has_10bit)
         probed.has_p010 = true;
   }

   if (probed.vp9.supported) {
      probed.has_vp9_compressed_hdr =
         hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_STATELESS_VP9_COMPRESSED_HDR,
                               &qctrl) == 0;
      if (hk_dec_query_ext_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_VP9_PROFILE,
                                &qctrl) == 0 &&
          qctrl.maximum >= 2) {
         probed.vp9.has_10bit =
            hk_dec_probe_10bit_ctrl(ops, fd, out_type, mplane,
                                    V4L2_PIX_FMT_VP9_FRAME);
         if (probed.vp9.has_10bit)
            probed.has_p010 = true;
      }
   }

   ops->close(ops->ctx, fd);

   probed.supported = probed.h264.supported || probed.hevc.supported ||
                      probed.av1.supported || probed.vp9.supported;
   if (!probed.supported)
      return false;

   *caps = probed;
   return true;
}

bool
hk_video_v4l2_dec_probe(const struct hk_v4l2_ops *ops,
                        struct hk_video_decode_caps *caps)
{
   memset(caps, 0, sizeof(*caps));
   ops = hk_dec_get_ops(ops);

   char paths[HK_V4L2_MAX_DEVICES][HK_V4L2_PATH_MAX];
   int n = ops->enum_devices(ops->ctx, paths, HK_V4L2_MAX_DEVICES);
   if (n <= 0)
      return false;

   for (int i = 0; i < n; i++) {
      if (hk_dec_probe_device(ops, paths[i], caps))
         return true;
   }

   memset(caps, 0, sizeof(*caps));
   return false;
}

/* --- Session lifecycle --- */

static void
hk_dec_unmap_buf(const struct hk_v4l2_ops *ops, struct hk_v4l2_mmap_buf *buf)
{
   for (uint32_t p = 0; p < buf->num_planes; p++) {
      if (buf->ptrs[p] && buf->ptrs[p] != MAP_FAILED) {
         ops->munmap(ops->ctx, buf->ptrs[p], buf->lengths[p]);
         buf->ptrs[p] = NULL;
         buf->lengths[p] = 0;
      }
   }
   buf->num_planes = 0;
}

static void
hk_dec_clear_dpb(struct hk_v4l2_dec_session *sess)
{
   for (uint32_t i = 0; i < HK_V4L2_DEC_MAX_DPB_SLOTS; i++)
      sess->dpb_to_cap[i] = -1;
   for (uint32_t i = 0; i < HK_V4L2_DEC_MAX_CAP_BUFS; i++) {
      sess->caps[i].dpb_slot = -1;
      sess->caps[i].valid = false;
   }
   for (int b = 0; b < 8; b++) {
      sess->av1_slot_dpb[b] = -1;
      sess->av1_slot_ts[b] = 0;
   }
}

void
hk_v4l2_dec_init(struct hk_v4l2_dec_session *sess,
                 const struct hk_v4l2_ops *ops)
{
   memset(sess, 0, sizeof(*sess));
   sess->ops = hk_dec_get_ops(ops);
   sess->video_fd = -1;
   sess->media_fd = -1;
   for (uint32_t i = 0; i < HK_V4L2_DEC_OUT_BUFS; i++)
      sess->request_fds[i] = -1;
   hk_dec_clear_dpb(sess);
}

void
hk_v4l2_dec_reset(struct hk_v4l2_dec_session *sess)
{
   const struct hk_v4l2_ops *ops = hk_dec_get_ops(sess->ops);
   uint32_t out_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_OUTPUT;
   uint32_t cap_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_CAPTURE;

   if (sess->video_fd >= 0) {
      if (sess->streaming) {
         (void)hk_dec_xioctl(ops, sess->video_fd, VIDIOC_STREAMOFF, &out_type);
         (void)hk_dec_xioctl(ops, sess->video_fd, VIDIOC_STREAMOFF, &cap_type);
         sess->streaming = false;
      }

      for (uint32_t i = 0; i < sess->out_buf_count; i++) {
         hk_dec_unmap_buf(ops, &sess->out_bufs[i]);
         if (sess->request_fds[i] >= 0) {
            ops->close(ops->ctx, sess->request_fds[i]);
            sess->request_fds[i] = -1;
         }
      }
      for (uint32_t i = 0; i < sess->cap_buf_count; i++)
         hk_dec_unmap_buf(ops, &sess->caps[i].buf);

      if (sess->out_buf_count > 0) {
         struct v4l2_requestbuffers req;
         memset(&req, 0, sizeof(req));
         req.type = out_type;
         req.memory = V4L2_MEMORY_MMAP;
         (void)hk_dec_xioctl(ops, sess->video_fd, VIDIOC_REQBUFS, &req);
      }
      if (sess->cap_buf_count > 0) {
         struct v4l2_requestbuffers req;
         memset(&req, 0, sizeof(req));
         req.type = cap_type;
         req.memory = V4L2_MEMORY_MMAP;
         (void)hk_dec_xioctl(ops, sess->video_fd, VIDIOC_REQBUFS, &req);
      }

      ops->close(ops->ctx, sess->video_fd);
      sess->video_fd = -1;
   }

   if (sess->media_fd >= 0) {
      ops->close(ops->ctx, sess->media_fd);
      sess->media_fd = -1;
   }

   sess->configured = false;
   sess->streaming = false;
   sess->out_buf_count = 0;
   sess->cap_buf_count = 0;
   sess->next_out_idx = 0;
   sess->vp9_state_init = false;
   hk_dec_clear_dpb(sess);
}

void
hk_v4l2_dec_finish(struct hk_v4l2_dec_session *sess)
{
   hk_v4l2_dec_reset(sess);
}

uint64_t
hk_v4l2_dec_dpb_timestamp(const struct hk_v4l2_dec_session *sess,
                          int32_t slot_index)
{
   if (slot_index < 0 || slot_index >= (int32_t)HK_V4L2_DEC_MAX_DPB_SLOTS)
      return 0;
   int cap_idx = sess->dpb_to_cap[slot_index];
   if (cap_idx < 0 || cap_idx >= (int)sess->cap_buf_count)
      return 0;
   if (!sess->caps[cap_idx].valid)
      return 0;
   return sess->caps[cap_idx].timestamp;
}

static int
hk_dec_mmap_buf(const struct hk_v4l2_ops *ops, int fd, uint32_t type,
                uint32_t index, uint32_t num_planes, bool mplane,
                struct hk_v4l2_mmap_buf *out)
{
   if (num_planes == 0 || num_planes > HK_V4L2_MAX_PLANES)
      return -EINVAL;

   struct v4l2_plane planes[HK_V4L2_MAX_PLANES];
   struct v4l2_buffer vbuf;
   memset(planes, 0, sizeof(planes));
   memset(&vbuf, 0, sizeof(vbuf));
   vbuf.type = type;
   vbuf.memory = V4L2_MEMORY_MMAP;
   vbuf.index = index;
   if (mplane) {
      vbuf.length = num_planes;
      vbuf.m.planes = planes;
   }

   int ret = hk_dec_xioctl(ops, fd, VIDIOC_QUERYBUF, &vbuf);
   if (ret != 0)
      return ret;

   out->num_planes = mplane ? num_planes : 1u;
   for (uint32_t p = 0; p < out->num_planes; p++) {
      uint32_t len = mplane ? planes[p].length : vbuf.length;
      off_t off = mplane ? (off_t)planes[p].m.mem_offset
                         : (off_t)vbuf.m.offset;
      void *ptr = ops->mmap(ops->ctx, NULL, len, PROT_READ | PROT_WRITE,
                            MAP_SHARED, fd, off);
      if (ptr == MAP_FAILED)
         return errno ? -errno : -ENOMEM;
      out->ptrs[p] = (uint8_t *)ptr;
      out->lengths[p] = len;
   }
   return 0;
}

int
hk_v4l2_dec_configure(struct hk_v4l2_dec_session *sess,
                      const struct hk_video_decode_caps *caps,
                      uint32_t coded_pixfmt,
                      uint32_t width, uint32_t height,
                      bool is_10bit, uint32_t max_dpb_slots,
                      const struct v4l2_ext_control *presize_ctrl)
{
   if (!caps || !caps->supported || !width || !height ||
       width > 65536u || height > 65536u)
      return -EINVAL;

   const uint32_t cap_pixfmt = is_10bit ? V4L2_PIX_FMT_P010 : V4L2_PIX_FMT_NV12;
   const bool dims_ok = (coded_pixfmt == V4L2_PIX_FMT_AV1_FRAME ||
                         coded_pixfmt == V4L2_PIX_FMT_VP9_FRAME)
                           ? (width <= sess->width && height <= sess->height)
                           : (sess->width == width && sess->height == height);
   if (sess->configured && sess->streaming && sess->video_fd >= 0 &&
       sess->coded_pixfmt == coded_pixfmt &&
       sess->cap_pixfmt == cap_pixfmt &&
       dims_ok &&
       sess->is_10bit == is_10bit)
      return 0;

   hk_v4l2_dec_reset(sess);

   const struct hk_v4l2_ops *ops = hk_dec_get_ops(sess->ops);
   sess->is_mplane = caps->is_mplane;

   int video_fd = ops->open(ops->ctx, caps->video_path,
                            O_RDWR | O_NONBLOCK | O_CLOEXEC);
   if (video_fd < 0)
      return errno ? -errno : -ENODEV;
   sess->video_fd = video_fd;

   int media_fd = ops->open(ops->ctx, caps->media_path, O_RDWR | O_CLOEXEC);
   if (media_fd < 0) {
      int err = errno ? -errno : -ENODEV;
      hk_v4l2_dec_reset(sess);
      return err;
   }
   sess->media_fd = media_fd;

   uint32_t out_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_OUTPUT;
   uint32_t cap_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_CAPTURE;

   /* 1. OUTPUT coded format. */
   struct v4l2_format out_fmt;
   hk_dec_set_fmt(&out_fmt, out_type, coded_pixfmt, width, height,
                  sess->is_mplane);
   if (sess->is_mplane) {
      uint64_t sz = (uint64_t)align(width, 64u) * (uint64_t)align(height, 64u);
      sz = CLAMP(sz, 2ull * 1024ull * 1024ull, 64ull * 1024ull * 1024ull);
      out_fmt.fmt.pix_mp.plane_fmt[0].sizeimage = (uint32_t)sz;
   }

   int ret = hk_dec_xioctl(ops, video_fd, VIDIOC_S_FMT, &out_fmt);
   if (ret != 0 || hk_dec_fmt_pixfmt(&out_fmt) != coded_pixfmt) {
      if (ret == 0)
         ret = -ENOTSUP;
      goto fail;
   }
   uint32_t out_w = sess->is_mplane ? out_fmt.fmt.pix_mp.width
                                    : out_fmt.fmt.pix.width;
   uint32_t out_h = sess->is_mplane ? out_fmt.fmt.pix_mp.height
                                    : out_fmt.fmt.pix.height;
   if (out_w < width || out_h < height) {
      ret = -EINVAL;
      goto fail;
   }

   /* 2. Static codec mode controls. */
   if (coded_pixfmt == V4L2_PIX_FMT_H264_SLICE) {
      struct v4l2_ext_control mode_ctrls[2] = {
         { .id = V4L2_CID_STATELESS_H264_DECODE_MODE,
           .value = (int32_t)caps->h264_decode_mode },
         { .id = V4L2_CID_STATELESS_H264_START_CODE,
           .value = (int32_t)caps->h264_start_code },
      };
      (void)hk_dec_set_ext_ctrls(ops, video_fd, -1, mode_ctrls, 2);
   } else if (coded_pixfmt == V4L2_PIX_FMT_HEVC_SLICE) {
      struct v4l2_ext_control mode_ctrls[2] = {
         { .id = V4L2_CID_STATELESS_HEVC_DECODE_MODE,
           .value = (int32_t)caps->hevc_decode_mode },
         { .id = V4L2_CID_STATELESS_HEVC_START_CODE,
           .value = (int32_t)caps->hevc_start_code },
      };
      (void)hk_dec_set_ext_ctrls(ops, video_fd, -1, mode_ctrls, 2);
   }

   /* 3. For 10-bit P010, pre-size with the 10-bit SPS/Sequence control BEFORE
    * calling CAPTURE S_FMT(P010) (required by Apple AVD). */
   if (presize_ctrl) {
      struct v4l2_ext_control pre = *presize_ctrl;
      (void)hk_dec_set_ext_ctrls(ops, video_fd, -1, &pre, 1);
   }

   /* 4. CAPTURE raw format (NV12 or P010). */
   struct v4l2_format cap_fmt;
   hk_dec_set_fmt(&cap_fmt, cap_type, cap_pixfmt, width, height,
                  sess->is_mplane);
   ret = hk_dec_xioctl(ops, video_fd, VIDIOC_S_FMT, &cap_fmt);
   if (ret != 0 || hk_dec_fmt_pixfmt(&cap_fmt) != cap_pixfmt) {
      if (ret == 0)
         ret = -ENOTSUP;
      goto fail;
   }

   uint32_t cap_w, cap_h;
   if (sess->is_mplane) {
      cap_w = cap_fmt.fmt.pix_mp.width;
      cap_h = cap_fmt.fmt.pix_mp.height;
      sess->cap_stride = cap_fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
      sess->cap_num_planes = cap_fmt.fmt.pix_mp.num_planes;
      sess->cap_coded_height = cap_h;
   } else {
      cap_w = cap_fmt.fmt.pix.width;
      cap_h = cap_fmt.fmt.pix.height;
      sess->cap_stride = cap_fmt.fmt.pix.bytesperline;
      sess->cap_num_planes = 1u;
      sess->cap_coded_height = cap_h;
   }
   if (cap_w < width || cap_h < height ||
       sess->cap_num_planes == 0 || sess->cap_num_planes > HK_V4L2_MAX_PLANES) {
      ret = -EINVAL;
      goto fail;
   }
   const uint32_t sample_bytes = is_10bit ? 2u : 1u;
   const uint32_t min_y_stride = width * sample_bytes;
   const uint32_t min_uv_stride = align(width, 2u) * sample_bytes;
   const uint32_t min_plane0_stride =
      (sess->is_mplane && sess->cap_num_planes >= 2) ? min_y_stride
                                                     : min_uv_stride;
   if (sess->cap_stride == 0)
      sess->cap_stride = min_plane0_stride;
   if (sess->cap_stride < min_plane0_stride) {
      ret = -EINVAL;
      goto fail;
   }
   if (sess->is_mplane && sess->cap_num_planes >= 2) {
      sess->cap_uv_stride = cap_fmt.fmt.pix_mp.plane_fmt[1].bytesperline;
      if (sess->cap_uv_stride == 0)
         sess->cap_uv_stride = MAX2(sess->cap_stride, min_uv_stride);
      if (sess->cap_uv_stride < min_uv_stride) {
         ret = -EINVAL;
         goto fail;
      }
   } else {
      sess->cap_uv_stride = sess->cap_stride;
   }

   /* 5. Allocate OUTPUT buffers + paired media requests. */
   struct v4l2_requestbuffers out_req;
   memset(&out_req, 0, sizeof(out_req));
   out_req.count = HK_V4L2_DEC_OUT_BUFS;
   out_req.type = out_type;
   out_req.memory = V4L2_MEMORY_MMAP;
   ret = hk_dec_xioctl(ops, video_fd, VIDIOC_REQBUFS, &out_req);
   if (ret != 0 || out_req.count == 0) {
      if (ret == 0)
         ret = -ENOMEM;
      goto fail;
   }
   sess->out_buf_count = MIN2(out_req.count, HK_V4L2_DEC_OUT_BUFS);

   for (uint32_t i = 0; i < sess->out_buf_count; i++) {
      ret = hk_dec_mmap_buf(ops, video_fd, out_type, i, 1u, sess->is_mplane,
                            &sess->out_bufs[i]);
      if (ret != 0)
         goto fail;
      int req_fd = -1;
      ret = hk_dec_xioctl(ops, media_fd, MEDIA_IOC_REQUEST_ALLOC, &req_fd);
      if (ret != 0 || req_fd < 0) {
         if (ret == 0)
            ret = -EIO;
         goto fail;
      }
      sess->request_fds[i] = req_fd;
   }

   /* 6. Allocate CAPTURE buffer pool (sized for DPB + spare output). */
   uint32_t want_caps = CLAMP(max_dpb_slots + 4u, 8u, HK_V4L2_DEC_MAX_CAP_BUFS);
   struct v4l2_requestbuffers cap_req;
   memset(&cap_req, 0, sizeof(cap_req));
   cap_req.count = want_caps;
   cap_req.type = cap_type;
   cap_req.memory = V4L2_MEMORY_MMAP;
   ret = hk_dec_xioctl(ops, video_fd, VIDIOC_REQBUFS, &cap_req);
   if (ret != 0 || cap_req.count == 0) {
      if (ret == 0)
         ret = -ENOMEM;
      goto fail;
   }
   sess->cap_buf_count = MIN2(cap_req.count, HK_V4L2_DEC_MAX_CAP_BUFS);

   const uint32_t uv_rows = DIV_ROUND_UP(height, 2u);
   for (uint32_t i = 0; i < sess->cap_buf_count; i++) {
      ret = hk_dec_mmap_buf(ops, video_fd, cap_type, i, sess->cap_num_planes,
                            sess->is_mplane, &sess->caps[i].buf);
      if (ret != 0)
         goto fail;
      const struct hk_v4l2_mmap_buf *cbuf = &sess->caps[i].buf;
      if (sess->cap_num_planes >= 2) {
         if (!cbuf->ptrs[0] || !cbuf->ptrs[1] ||
             (uint64_t)sess->cap_stride * height > cbuf->lengths[0] ||
             (uint64_t)sess->cap_uv_stride * uv_rows > cbuf->lengths[1]) {
            ret = -EINVAL;
            goto fail;
         }
      } else {
         if (!cbuf->ptrs[0] ||
             (uint64_t)sess->cap_stride *
                ((uint64_t)sess->cap_coded_height + uv_rows) > cbuf->lengths[0]) {
            ret = -EINVAL;
            goto fail;
         }
      }
      sess->caps[i].timestamp = hk_dec_cap_index_ts(i);
      sess->caps[i].dpb_slot = -1;
      sess->caps[i].valid = false;
   }

   /* 7. Start streaming on both queues. */
   ret = hk_dec_xioctl(ops, video_fd, VIDIOC_STREAMON, &out_type);
   if (ret != 0)
      goto fail;
   ret = hk_dec_xioctl(ops, video_fd, VIDIOC_STREAMON, &cap_type);
   if (ret != 0) {
      (void)hk_dec_xioctl(ops, video_fd, VIDIOC_STREAMOFF, &out_type);
      goto fail;
   }

   sess->coded_pixfmt = coded_pixfmt;
   sess->cap_pixfmt = cap_pixfmt;
   sess->width = width;
   sess->height = height;
   sess->is_10bit = is_10bit;
   sess->configured = true;
   sess->streaming = true;
   sess->next_out_idx = 0;
   return 0;

fail:
   hk_v4l2_dec_reset(sess);
   return ret;
}

static int
hk_dec_pick_capture_slot(struct hk_v4l2_dec_session *sess,
                         uint32_t ref_slot_mask, int32_t setup_slot)
{
   /* Mark which CAPTURE indices are pinned by active references. */
   bool pinned[HK_V4L2_DEC_MAX_CAP_BUFS];
   memset(pinned, 0, sizeof(pinned));
   for (uint32_t s = 0; s < HK_V4L2_DEC_MAX_DPB_SLOTS; s++) {
      if ((ref_slot_mask & (1u << s)) && sess->dpb_to_cap[s] >= 0 &&
          sess->dpb_to_cap[s] < (int)sess->cap_buf_count)
         pinned[sess->dpb_to_cap[s]] = true;
   }

   /* Prefer reusing an existing unpinned buffer bound to setup_slot. */
   if (setup_slot >= 0 && setup_slot < (int32_t)HK_V4L2_DEC_MAX_DPB_SLOTS) {
      int cur = sess->dpb_to_cap[setup_slot];
      if (cur >= 0 && cur < (int)sess->cap_buf_count && !pinned[cur])
         return cur;
   }

   /* Otherwise pick any free buffer not bound to any DPB slot. */
   for (uint32_t i = 0; i < sess->cap_buf_count; i++) {
      if (!pinned[i] && sess->caps[i].dpb_slot < 0)
         return (int)i;
   }

   /* Otherwise evict the first unpinned buffer (even if stale DPB slot). */
   for (uint32_t i = 0; i < sess->cap_buf_count; i++) {
      if (!pinned[i]) {
         int old_slot = sess->caps[i].dpb_slot;
         if (old_slot >= 0 && old_slot < (int)HK_V4L2_DEC_MAX_DPB_SLOTS &&
             sess->dpb_to_cap[old_slot] == (int)i)
            sess->dpb_to_cap[old_slot] = -1;
         sess->caps[i].dpb_slot = -1;
         sess->caps[i].valid = false;
         return (int)i;
      }
   }

   return -ENOSPC;
}

static uint32_t
hk_dec_build_ref_mask(const VkVideoReferenceSlotInfoKHR *ref_slots,
                      uint32_t ref_slot_count)
{
   if (!ref_slots)
      return 0;
   uint32_t mask = 0;
   for (uint32_t i = 0; i < ref_slot_count; i++) {
      int32_t slot = ref_slots[i].slotIndex;
      if (slot >= 0 && slot < (int32_t)HK_V4L2_DEC_MAX_DPB_SLOTS)
         mask |= (1u << slot);
   }
   return mask;
}

int
hk_v4l2_dec_submit(struct hk_v4l2_dec_session *sess,
                   const uint8_t *bitstream, size_t bitstream_size,
                   struct v4l2_ext_control *controls, unsigned num_controls,
                   uint32_t ref_slot_mask, int32_t setup_slot,
                   struct hk_v4l2_dec_frame_out *out_frame)
{
   if (!sess->configured || !sess->streaming || !bitstream || !bitstream_size)
      return -EINVAL;

   const struct hk_v4l2_ops *ops = hk_dec_get_ops(sess->ops);
   uint32_t out_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_OUTPUT;
   uint32_t cap_type = sess->is_mplane ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE
                                       : V4L2_BUF_TYPE_VIDEO_CAPTURE;

   uint32_t out_idx = sess->next_out_idx;
   int req_fd = sess->request_fds[out_idx];

   struct hk_v4l2_mmap_buf *obuf = &sess->out_bufs[out_idx];
   if (!obuf->ptrs[0] || bitstream_size > obuf->lengths[0] ||
       obuf->lengths[0] - bitstream_size < HK_V4L2_DEC_BITSTREAM_PAD)
      return -ENOSPC;

   int cap_idx = hk_dec_pick_capture_slot(sess, ref_slot_mask, setup_slot);
   if (cap_idx < 0)
      return cap_idx;

   sess->next_out_idx = (sess->next_out_idx + 1u) % sess->out_buf_count;

   memcpy(obuf->ptrs[0], bitstream, bitstream_size);
   memset(obuf->ptrs[0] + bitstream_size, 0, HK_V4L2_DEC_BITSTREAM_PAD);

   uint64_t ts_ns = sess->caps[cap_idx].timestamp;

   /* 1. Queue target CAPTURE buffer. */
   struct v4l2_plane cap_planes[HK_V4L2_MAX_PLANES];
   struct v4l2_buffer cap_buf;
   memset(cap_planes, 0, sizeof(cap_planes));
   memset(&cap_buf, 0, sizeof(cap_buf));
   cap_buf.type = cap_type;
   cap_buf.memory = V4L2_MEMORY_MMAP;
   cap_buf.index = (uint32_t)cap_idx;
   if (sess->is_mplane) {
      cap_buf.length = sess->cap_num_planes;
      cap_buf.m.planes = cap_planes;
   }
   int ret = hk_dec_xioctl(ops, sess->video_fd, VIDIOC_QBUF, &cap_buf);
   if (ret != 0)
      return ret;

   /* 2. Attach stateless controls to the media request. */
   ret = hk_dec_set_ext_ctrls(ops, sess->video_fd, req_fd, controls,
                              num_controls);
   if (ret != 0) {
      (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
      hk_v4l2_dec_reset(sess);
      return ret;
   }

   /* 3. Queue OUTPUT buffer bound to req_fd with the target CAPTURE timestamp. */
   struct v4l2_plane out_plane;
   struct v4l2_buffer out_buf;
   memset(&out_plane, 0, sizeof(out_plane));
   memset(&out_buf, 0, sizeof(out_buf));
   out_buf.type = out_type;
   out_buf.memory = V4L2_MEMORY_MMAP;
   out_buf.index = out_idx;
   out_buf.flags = V4L2_BUF_FLAG_REQUEST_FD;
   out_buf.request_fd = req_fd;
   hk_dec_set_buf_timestamp(&out_buf, ts_ns);
   if (sess->is_mplane) {
      out_plane.bytesused = (uint32_t)bitstream_size;
      out_plane.length = obuf->lengths[0];
      out_buf.length = 1;
      out_buf.m.planes = &out_plane;
   } else {
      out_buf.bytesused = (uint32_t)bitstream_size;
      out_buf.length = obuf->lengths[0];
   }
   ret = hk_dec_xioctl(ops, sess->video_fd, VIDIOC_QBUF, &out_buf);
   if (ret != 0) {
      (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
      hk_v4l2_dec_reset(sess);
      return ret;
   }

   /* 4. Submit request and wait for completion. */
   ret = hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_QUEUE, NULL);
   if (ret != 0) {
      (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
      hk_v4l2_dec_reset(sess);
      return ret;
   }

   struct pollfd pfd = { .fd = req_fd, .events = POLLPRI };
   int pret;
   do {
      errno = 0;
      pret = ops->poll(ops->ctx, &pfd, 1, HK_V4L2_DEC_POLL_TIMEOUT_MS);
   } while (pret < 0 && errno == EINTR);
   if (pret <= 0) {
      (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
      int err = pret == 0 ? -ETIMEDOUT : (errno ? -errno : -EIO);
      hk_v4l2_dec_reset(sess);
      return err;
   }

   /* 5. Dequeue OUTPUT and CAPTURE buffers, then reinit request. */
   struct v4l2_plane dq_out_plane;
   struct v4l2_buffer dq_out;
   memset(&dq_out_plane, 0, sizeof(dq_out_plane));
   memset(&dq_out, 0, sizeof(dq_out));
   dq_out.type = out_type;
   dq_out.memory = V4L2_MEMORY_MMAP;
   if (sess->is_mplane) {
      dq_out.length = 1;
      dq_out.m.planes = &dq_out_plane;
   }
   ret = hk_dec_xioctl(ops, sess->video_fd, VIDIOC_DQBUF, &dq_out);
   if (ret != 0) {
      (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
      hk_v4l2_dec_reset(sess);
      return ret;
   }

   struct v4l2_plane dq_cap_planes[HK_V4L2_MAX_PLANES];
   struct v4l2_buffer dq_cap;
   memset(dq_cap_planes, 0, sizeof(dq_cap_planes));
   memset(&dq_cap, 0, sizeof(dq_cap));
   dq_cap.type = cap_type;
   dq_cap.memory = V4L2_MEMORY_MMAP;
   if (sess->is_mplane) {
      dq_cap.length = sess->cap_num_planes;
      dq_cap.m.planes = dq_cap_planes;
   }
   ret = hk_dec_xioctl(ops, sess->video_fd, VIDIOC_DQBUF, &dq_cap);
   (void)hk_dec_xioctl(ops, req_fd, MEDIA_REQUEST_IOC_REINIT, NULL);
   if (ret != 0) {
      hk_v4l2_dec_reset(sess);
      return ret;
   }

   if (dq_cap.flags & V4L2_BUF_FLAG_ERROR) {
      hk_v4l2_dec_reset(sess);
      return -EIO;
   }

   uint32_t done_idx = dq_cap.index;
   if (done_idx >= sess->cap_buf_count) {
      hk_v4l2_dec_reset(sess);
      return -EIO;
   }

   /* Update DPB slot binding for reference tracking. */
   if (setup_slot >= 0 && setup_slot < (int32_t)HK_V4L2_DEC_MAX_DPB_SLOTS) {
      int old_cap = sess->dpb_to_cap[setup_slot];
      if (old_cap >= 0 && old_cap < (int)sess->cap_buf_count &&
          old_cap != (int)done_idx && sess->caps[old_cap].dpb_slot == setup_slot)
         sess->caps[old_cap].dpb_slot = -1;
      int old_slot = sess->caps[done_idx].dpb_slot;
      if (old_slot >= 0 && old_slot < (int)HK_V4L2_DEC_MAX_DPB_SLOTS &&
          old_slot != setup_slot && sess->dpb_to_cap[old_slot] == (int)done_idx)
         sess->dpb_to_cap[old_slot] = -1;
      sess->dpb_to_cap[setup_slot] = (int)done_idx;
      sess->caps[done_idx].dpb_slot = setup_slot;
      sess->caps[done_idx].valid = true;
   }

   if (out_frame) {
      const struct hk_v4l2_mmap_buf *cbuf = &sess->caps[done_idx].buf;
      const uint32_t sample_bytes = sess->is_10bit ? 2u : 1u;
      const uint32_t row_bytes = sess->width * sample_bytes;
      const uint32_t uv_row_bytes = align(sess->width, 2u) * sample_bytes;
      const uint32_t uv_rows = DIV_ROUND_UP(sess->height, 2u);

      out_frame->y_data = cbuf->ptrs[0];
      out_frame->y_stride = sess->cap_stride;
      out_frame->y_row_bytes = row_bytes;
      out_frame->y_rows = sess->height;

      if (sess->cap_num_planes >= 2) {
         if (!cbuf->ptrs[0] || !cbuf->ptrs[1] ||
             row_bytes > sess->cap_stride ||
             uv_row_bytes > sess->cap_uv_stride ||
             (uint64_t)sess->cap_stride * sess->height > cbuf->lengths[0] ||
             (uint64_t)sess->cap_uv_stride * uv_rows > cbuf->lengths[1]) {
            hk_v4l2_dec_reset(sess);
            return -EIO;
         }
         out_frame->uv_data = cbuf->ptrs[1];
         out_frame->uv_stride = sess->cap_uv_stride;
      } else {
         if (!cbuf->ptrs[0] ||
             uv_row_bytes > sess->cap_stride ||
             (uint64_t)sess->cap_stride *
                ((uint64_t)sess->cap_coded_height + uv_rows) > cbuf->lengths[0]) {
            hk_v4l2_dec_reset(sess);
            return -EIO;
         }
         out_frame->uv_data =
            cbuf->ptrs[0] + (uint64_t)sess->cap_stride * sess->cap_coded_height;
         out_frame->uv_stride = sess->cap_stride;
      }
      out_frame->uv_row_bytes = uv_row_bytes;
      out_frame->uv_rows = uv_rows;
      out_frame->cap_index = done_idx;
      out_frame->cap_timestamp = sess->caps[done_idx].timestamp;
      out_frame->is_10bit = sess->is_10bit;
      out_frame->width = sess->width;
      out_frame->height = sess->height;
   }

   return 0;
}

/* =========================================================================
 * H.264 stateless decode (FRAME_BASED + ANNEX_B)
 * ========================================================================= */

struct hk_h264_slice_hdr {
   uint32_t nal_ref_idc;
   uint32_t nal_unit_type;
   bool idr;
   uint32_t idr_pic_id;
   uint32_t slice_type;
   uint32_t pic_order_cnt_lsb;
   int32_t delta_poc_bottom;
   int32_t delta_poc0;
   int32_t delta_poc1;
   uint32_t poc_bit_size;
   uint32_t dec_ref_pic_marking_bit_size;
   bool valid;
};

static void
hk_h264_parse_first_slice(const StdVideoH264SequenceParameterSet *sps,
                          const StdVideoH264PictureParameterSet *pps,
                          const StdVideoDecodeH264PictureInfo *pic,
                          const uint8_t *nal, size_t size,
                          struct hk_h264_slice_hdr *out)
{
   memset(out, 0, sizeof(*out));
   if (!nal || !size)
      return;

   struct hk_bits b;
   hk_bits_init(&b, nal, size, true);
   if (hk_bits_bit(&b))
      return;
   out->nal_ref_idc = hk_bits_read(&b, 2);
   out->nal_unit_type = hk_bits_read(&b, 5);
   if (out->nal_unit_type != 1 && out->nal_unit_type != 5)
      return;
   out->idr = (out->nal_unit_type == 5);

   hk_bits_ue(&b); /* first_mb_in_slice */
   uint32_t st = hk_bits_ue(&b);
   if (st > 9)
      return;
   out->slice_type = st % 5;
   hk_bits_ue(&b); /* pps_id */
   hk_bits_read(&b, sps->log2_max_frame_num_minus4 + 4);

   bool field_pic = pic->flags.field_pic_flag != 0;
   if (!sps->flags.frame_mbs_only_flag) {
      if (hk_bits_bit(&b)) {
         field_pic = true;
         hk_bits_bit(&b);
      }
   }
   if (out->idr)
      out->idr_pic_id = hk_bits_ue(&b);

   size_t mark = b.pos;
   if (sps->pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_0) {
      out->pic_order_cnt_lsb =
         hk_bits_read(&b, sps->log2_max_pic_order_cnt_lsb_minus4 + 4);
      if (pps->flags.bottom_field_pic_order_in_frame_present_flag && !field_pic)
         out->delta_poc_bottom = hk_bits_se(&b);
   } else if (sps->pic_order_cnt_type == STD_VIDEO_H264_POC_TYPE_1 &&
              !sps->flags.delta_pic_order_always_zero_flag) {
      out->delta_poc0 = hk_bits_se(&b);
      if (pps->flags.bottom_field_pic_order_in_frame_present_flag && !field_pic)
         out->delta_poc1 = hk_bits_se(&b);
   }
   out->poc_bit_size = (uint32_t)(b.pos - mark);

   if (pps->flags.redundant_pic_cnt_present_flag)
      hk_bits_ue(&b);
   if (out->slice_type == 1 /* B */)
      hk_bits_bit(&b); /* direct_spatial_mv_pred_flag */

   uint32_t num_l0 = pps->num_ref_idx_l0_default_active_minus1 + 1u;
   uint32_t num_l1 = pps->num_ref_idx_l1_default_active_minus1 + 1u;
   if (out->slice_type == 0 /* P */ || out->slice_type == 3 /* SP */ ||
       out->slice_type == 1 /* B */) {
      if (hk_bits_bit(&b)) {
         num_l0 = hk_bits_ue(&b) + 1u;
         if (out->slice_type == 1 /* B */)
            num_l1 = hk_bits_ue(&b) + 1u;
      }
   }

   /* ref_pic_list_modification() */
   if (out->slice_type != 2 /* I */ && out->slice_type != 4 /* SI */) {
      if (hk_bits_bit(&b)) {
         uint32_t idc;
         do {
            idc = hk_bits_ue(&b);
            if (idc == 0 || idc == 1 || idc == 2)
               hk_bits_ue(&b);
         } while (idc != 3 && !b.error);
      }
   }
   if (out->slice_type == 1 /* B */ && hk_bits_bit(&b)) {
      uint32_t idc;
      do {
         idc = hk_bits_ue(&b);
         if (idc == 0 || idc == 1 || idc == 2)
            hk_bits_ue(&b);
      } while (idc != 3 && !b.error);
   }

   /* pred_weight_table() */
   if ((pps->flags.weighted_pred_flag &&
        (out->slice_type == 0 || out->slice_type == 3)) ||
       (pps->weighted_bipred_idc == STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_EXPLICIT &&
        out->slice_type == 1)) {
      uint32_t chroma_array = sps->flags.separate_colour_plane_flag
                                 ? 0
                                 : (uint32_t)sps->chroma_format_idc;
      hk_bits_ue(&b);
      if (chroma_array)
         hk_bits_ue(&b);
      unsigned lists = out->slice_type == 1 ? 2u : 1u;
      for (unsigned l = 0; l < lists; l++) {
         uint32_t cnt = MIN2(l ? num_l1 : num_l0, 32u);
         for (uint32_t i = 0; i < cnt && !b.error; i++) {
            if (hk_bits_bit(&b)) {
               hk_bits_se(&b);
               hk_bits_se(&b);
            }
            if (chroma_array && hk_bits_bit(&b)) {
               for (int j = 0; j < 4; j++)
                  hk_bits_se(&b);
            }
         }
      }
   }

   /* dec_ref_pic_marking() */
   mark = b.pos;
   if (out->nal_ref_idc) {
      if (out->idr) {
         hk_bits_bit(&b); /* no_output_of_prior_pics */
         hk_bits_bit(&b); /* long_term_reference_flag */
      } else if (hk_bits_bit(&b)) {
         uint32_t op;
         do {
            op = hk_bits_ue(&b);
            if (op == 1 || op == 3 || op == 2 || op == 4)
               hk_bits_ue(&b);
            if (op == 3 || op == 6)
               hk_bits_ue(&b);
         } while (op != 0 && !b.error);
      }
   }
   out->dec_ref_pic_marking_bit_size = (uint32_t)(b.pos - mark);
   out->valid = !b.error;
}

int
hk_v4l2_dec_decode_h264(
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
   struct hk_v4l2_dec_frame_out *out_frame)
{
   if (!sps || !pps || !pic || !src_data || !src_size)
      return -EINVAL;

   int ret = hk_v4l2_dec_configure(sess, caps, V4L2_PIX_FMT_H264_SLICE, width,
                                   height, is_10bit, max_dpb_slots, NULL);
   if (ret != 0)
      return ret;

   struct v4l2_ctrl_h264_sps v_sps;
   memset(&v_sps, 0, sizeof(v_sps));
   v_sps.profile_idc = (uint8_t)sps->profile_idc;
   v_sps.constraint_set_flags =
      (sps->flags.constraint_set0_flag ? V4L2_H264_SPS_CONSTRAINT_SET0_FLAG : 0) |
      (sps->flags.constraint_set1_flag ? V4L2_H264_SPS_CONSTRAINT_SET1_FLAG : 0) |
      (sps->flags.constraint_set2_flag ? V4L2_H264_SPS_CONSTRAINT_SET2_FLAG : 0) |
      (sps->flags.constraint_set3_flag ? V4L2_H264_SPS_CONSTRAINT_SET3_FLAG : 0) |
      (sps->flags.constraint_set4_flag ? V4L2_H264_SPS_CONSTRAINT_SET4_FLAG : 0) |
      (sps->flags.constraint_set5_flag ? V4L2_H264_SPS_CONSTRAINT_SET5_FLAG : 0);
   v_sps.level_idc = (uint8_t)sps->level_idc;
   v_sps.seq_parameter_set_id = sps->seq_parameter_set_id;
   v_sps.chroma_format_idc = (uint8_t)sps->chroma_format_idc;
   v_sps.bit_depth_luma_minus8 = sps->bit_depth_luma_minus8;
   v_sps.bit_depth_chroma_minus8 = sps->bit_depth_chroma_minus8;
   v_sps.log2_max_frame_num_minus4 = sps->log2_max_frame_num_minus4;
   v_sps.pic_order_cnt_type = (uint8_t)sps->pic_order_cnt_type;
   v_sps.log2_max_pic_order_cnt_lsb_minus4 =
      sps->log2_max_pic_order_cnt_lsb_minus4;
   v_sps.max_num_ref_frames = sps->max_num_ref_frames;
   v_sps.num_ref_frames_in_pic_order_cnt_cycle =
      sps->num_ref_frames_in_pic_order_cnt_cycle;
   if (sps->pOffsetForRefFrame && sps->num_ref_frames_in_pic_order_cnt_cycle) {
      uint32_t n = MIN2(sps->num_ref_frames_in_pic_order_cnt_cycle, 255u);
      memcpy(v_sps.offset_for_ref_frame, sps->pOffsetForRefFrame,
             n * sizeof(int32_t));
   }
   v_sps.offset_for_non_ref_pic = sps->offset_for_non_ref_pic;
   v_sps.offset_for_top_to_bottom_field = sps->offset_for_top_to_bottom_field;
   v_sps.pic_width_in_mbs_minus1 = sps->pic_width_in_mbs_minus1;
   v_sps.pic_height_in_map_units_minus1 = sps->pic_height_in_map_units_minus1;
   if (sps->flags.separate_colour_plane_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_SEPARATE_COLOUR_PLANE;
   if (sps->flags.qpprime_y_zero_transform_bypass_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_QPPRIME_Y_ZERO_TRANSFORM_BYPASS;
   if (sps->flags.delta_pic_order_always_zero_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_DELTA_PIC_ORDER_ALWAYS_ZERO;
   if (sps->flags.gaps_in_frame_num_value_allowed_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_GAPS_IN_FRAME_NUM_VALUE_ALLOWED;
   if (sps->flags.frame_mbs_only_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_FRAME_MBS_ONLY;
   if (sps->flags.mb_adaptive_frame_field_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_MB_ADAPTIVE_FRAME_FIELD;
   if (sps->flags.direct_8x8_inference_flag)
      v_sps.flags |= V4L2_H264_SPS_FLAG_DIRECT_8X8_INFERENCE;

   struct v4l2_ctrl_h264_pps v_pps;
   memset(&v_pps, 0, sizeof(v_pps));
   v_pps.pic_parameter_set_id = pps->pic_parameter_set_id;
   v_pps.seq_parameter_set_id = pps->seq_parameter_set_id;
   v_pps.num_slice_groups_minus1 = 0;
   v_pps.num_ref_idx_l0_default_active_minus1 =
      pps->num_ref_idx_l0_default_active_minus1;
   v_pps.num_ref_idx_l1_default_active_minus1 =
      pps->num_ref_idx_l1_default_active_minus1;
   v_pps.weighted_bipred_idc = (uint8_t)pps->weighted_bipred_idc;
   v_pps.pic_init_qp_minus26 = pps->pic_init_qp_minus26;
   v_pps.pic_init_qs_minus26 = pps->pic_init_qs_minus26;
   v_pps.chroma_qp_index_offset = pps->chroma_qp_index_offset;
   v_pps.second_chroma_qp_index_offset = pps->second_chroma_qp_index_offset;
   if (pps->flags.entropy_coding_mode_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_ENTROPY_CODING_MODE;
   if (pps->flags.bottom_field_pic_order_in_frame_present_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT;
   if (pps->flags.weighted_pred_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_WEIGHTED_PRED;
   if (pps->flags.deblocking_filter_control_present_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_DEBLOCKING_FILTER_CONTROL_PRESENT;
   if (pps->flags.constrained_intra_pred_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_CONSTRAINED_INTRA_PRED;
   if (pps->flags.redundant_pic_cnt_present_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_REDUNDANT_PIC_CNT_PRESENT;
   if (pps->flags.transform_8x8_mode_flag)
      v_pps.flags |= V4L2_H264_PPS_FLAG_TRANSFORM_8X8_MODE;
   if (scaling)
      v_pps.flags |= V4L2_H264_PPS_FLAG_SCALING_MATRIX_PRESENT;

   /* Convert Vulkan's zig-zag scan order (H.264 Table 8-13 / 8-14) to
    * V4L2's raster scan order. */
   static const uint8_t h264_zz_to_raster_4x4[16] = {
       0,  1,  4,  8,  5,  2,  3,  6,  9, 12, 13, 10,  7, 11, 14, 15,
   };
   static const uint8_t h264_zz_to_raster_8x8[64] = {
       0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
      12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
      35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
      58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
   };
   struct v4l2_ctrl_h264_scaling_matrix v_sm;
   memset(&v_sm, 0, sizeof(v_sm));
   if (scaling) {
      for (int i = 0; i < 6; i++) {
         for (int j = 0; j < 16; j++)
            v_sm.scaling_list_4x4[i][h264_zz_to_raster_4x4[j]] =
               scaling->ScalingList4x4[i][j];
         for (int j = 0; j < 64; j++)
            v_sm.scaling_list_8x8[i][h264_zz_to_raster_8x8[j]] =
               scaling->ScalingList8x8[i][j];
      }
   }

   struct hk_h264_slice_hdr sh;
   size_t first_off = (slice_count > 0 && slice_offsets) ? slice_offsets[0] : 0;
   if (first_off < src_size) {
      size_t sc = hk_strip_start_code(src_data + first_off, src_size - first_off);
      hk_h264_parse_first_slice(sps, pps, pic, src_data + first_off + sc,
                                src_size - first_off - sc, &sh);
   } else {
      memset(&sh, 0, sizeof(sh));
   }

   struct v4l2_ctrl_h264_decode_params v_dp;
   memset(&v_dp, 0, sizeof(v_dp));
   v_dp.nal_ref_idc = (uint16_t)sh.nal_ref_idc;
   v_dp.frame_num = pic->frame_num;
   v_dp.top_field_order_cnt = pic->PicOrderCnt[0];
   v_dp.bottom_field_order_cnt = pic->PicOrderCnt[1];
   v_dp.idr_pic_id = pic->idr_pic_id;
   v_dp.pic_order_cnt_lsb = (uint16_t)sh.pic_order_cnt_lsb;
   v_dp.delta_pic_order_cnt_bottom = sh.delta_poc_bottom;
   v_dp.delta_pic_order_cnt0 = sh.delta_poc0;
   v_dp.delta_pic_order_cnt1 = sh.delta_poc1;
   v_dp.dec_ref_pic_marking_bit_size = sh.dec_ref_pic_marking_bit_size;
   v_dp.pic_order_cnt_bit_size = sh.poc_bit_size;
   if (sh.idr || (!sh.valid && pic->flags.is_intra))
      v_dp.flags |= V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC;
   if (pic->flags.field_pic_flag)
      v_dp.flags |= V4L2_H264_DECODE_PARAM_FLAG_FIELD_PIC;
   if (pic->flags.bottom_field_flag)
      v_dp.flags |= V4L2_H264_DECODE_PARAM_FLAG_BOTTOM_FIELD;
   if (pic->flags.complementary_field_pair)
      v_dp.flags |= V4L2_H264_DECODE_PARAM_FLAG_FIELD_PIC;

   if (!ref_slots)
      ref_slot_count = 0;
   uint32_t dpb_count = 0;
   for (uint32_t i = 0; i < ref_slot_count && dpb_count < 16u; i++) {
      const VkVideoDecodeH264DpbSlotInfoKHR *slot_info =
         (const VkVideoDecodeH264DpbSlotInfoKHR *)ref_slots[i].pNext;
      while (slot_info &&
             slot_info->sType != VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR) {
         slot_info = (const VkVideoDecodeH264DpbSlotInfoKHR *)slot_info->pNext;
      }
      if (!slot_info || !slot_info->pStdReferenceInfo)
         continue;
      const StdVideoDecodeH264ReferenceInfo *ri = slot_info->pStdReferenceInfo;
      uint64_t ts = hk_v4l2_dec_dpb_timestamp(sess, ref_slots[i].slotIndex);
      if (!ts)
         continue;

      struct v4l2_h264_dpb_entry *e = &v_dp.dpb[dpb_count++];
      e->reference_ts = ts;
      e->pic_num = ri->FrameNum;
      e->frame_num = ri->FrameNum;
      e->top_field_order_cnt = ri->PicOrderCnt[0];
      e->bottom_field_order_cnt = ri->PicOrderCnt[1];
      e->flags = V4L2_H264_DPB_ENTRY_FLAG_VALID | V4L2_H264_DPB_ENTRY_FLAG_ACTIVE;
      if (ri->flags.used_for_long_term_reference)
         e->flags |= V4L2_H264_DPB_ENTRY_FLAG_LONG_TERM;
      e->fields = 0;
      if (ri->flags.top_field_flag)
         e->fields |= V4L2_H264_TOP_FIELD_REF;
      if (ri->flags.bottom_field_flag)
         e->fields |= V4L2_H264_BOTTOM_FIELD_REF;
      if (!e->fields)
         e->fields = V4L2_H264_FRAME_REF;
      else
         e->flags |= V4L2_H264_DPB_ENTRY_FLAG_FIELD;
   }

   struct v4l2_ext_control ctrls[4] = {
      { .id = V4L2_CID_STATELESS_H264_SPS, .ptr = &v_sps, .size = sizeof(v_sps) },
      { .id = V4L2_CID_STATELESS_H264_PPS, .ptr = &v_pps, .size = sizeof(v_pps) },
      { .id = V4L2_CID_STATELESS_H264_SCALING_MATRIX,
        .ptr = &v_sm, .size = sizeof(v_sm) },
      { .id = V4L2_CID_STATELESS_H264_DECODE_PARAMS,
        .ptr = &v_dp, .size = sizeof(v_dp) },
   };

   uint32_t ref_mask = hk_dec_build_ref_mask(ref_slots, ref_slot_count);
   return hk_v4l2_dec_submit(sess, src_data, src_size, ctrls, 4,
                             ref_mask, setup_slot, out_frame);
}

/* =========================================================================
 * HEVC stateless decode (FRAME_BASED + START_CODE_NONE)
 * ========================================================================= */

static void
hk_hevc_parse_pred_weights(struct hk_bits *b, uint32_t num_active_minus1,
                           uint32_t chroma_array_type,
                           struct v4l2_hevc_pred_weight_table *tbl, bool is_l1)
{
   if (num_active_minus1 > 14) {
      b->error = true;
      return;
   }
   uint8_t luma_flag[15] = { 0 };
   uint8_t chroma_flag[15] = { 0 };
   for (uint32_t i = 0; i <= num_active_minus1; i++)
      luma_flag[i] = (uint8_t)hk_bits_bit(b);
   if (chroma_array_type) {
      for (uint32_t i = 0; i <= num_active_minus1; i++)
         chroma_flag[i] = (uint8_t)hk_bits_bit(b);
   }
   for (uint32_t i = 0; i <= num_active_minus1; i++) {
      if (luma_flag[i]) {
         int32_t dw = hk_bits_se(b);
         int32_t lo = hk_bits_se(b);
         if (!is_l1) {
            tbl->delta_luma_weight_l0[i] = (int8_t)dw;
            tbl->luma_offset_l0[i] = (int8_t)lo;
         } else {
            tbl->delta_luma_weight_l1[i] = (int8_t)dw;
            tbl->luma_offset_l1[i] = (int8_t)lo;
         }
      }
      if (chroma_array_type && chroma_flag[i]) {
         for (int j = 0; j < 2; j++) {
            int32_t cw = hk_bits_se(b);
            int32_t co = hk_bits_se(b);
            if (!is_l1) {
               tbl->delta_chroma_weight_l0[i][j] = (int8_t)cw;
               tbl->chroma_offset_l0[i][j] = (int8_t)co;
            } else {
               tbl->delta_chroma_weight_l1[i][j] = (int8_t)cw;
               tbl->chroma_offset_l1[i][j] = (int8_t)co;
            }
         }
      }
   }
}

static bool
hk_hevc_parse_slice(const StdVideoH265SequenceParameterSet *sps,
                    const StdVideoH265PictureParameterSet *pps,
                    const StdVideoDecodeH265PictureInfo *pic,
                    uint32_t num_pic_total_curr,
                    const uint8_t *nal, size_t nal_size,
                    const uint8_t dpb_index_of_slot[HK_V4L2_DEC_MAX_DPB_SLOTS],
                    const struct v4l2_ctrl_hevc_slice_params *prev_sp,
                    struct v4l2_ctrl_hevc_slice_params *sp,
                    uint32_t *ep_offsets, uint32_t max_ep,
                    uint32_t *ep_count_io,
                    uint32_t data_byte_offset,
                    bool *no_output_of_prior_out)
{
   memset(sp, 0, sizeof(*sp));
   sp->data_byte_offset = data_byte_offset;
   sp->bit_size = (uint32_t)(nal_size * 8u);
   sp->slice_pic_order_cnt = pic->PicOrderCntVal;

   struct hk_bits b;
   hk_bits_init(&b, nal, nal_size, true);

   if (hk_bits_bit(&b))
      return false;
   uint32_t nal_type = hk_bits_read(&b, 6);
   uint32_t layer_id = hk_bits_read(&b, 6);
   uint32_t temp_id_p1 = hk_bits_read(&b, 3);
   if (layer_id || !temp_id_p1 || nal_type > 31)
      return false;

   sp->nal_unit_type = (uint8_t)nal_type;
   sp->nuh_temporal_id_plus1 = (uint8_t)temp_id_p1;

   bool idr = (nal_type == 19 || nal_type == 20);
   bool irap = (nal_type >= 16 && nal_type <= 23);
   bool first_slice = hk_bits_bit(&b) != 0;
   if (irap) {
      bool no_out = hk_bits_bit(&b) != 0; /* no_output_of_prior_pics */
      if (no_output_of_prior_out)
         *no_output_of_prior_out = no_out;
   }
   if (hk_bits_ue(&b) > 63) /* pps_id */
      return false;

   bool dependent_slice = false;
   if (!first_slice) {
      unsigned ctb_log2 = sps->log2_min_luma_coding_block_size_minus3 + 3u +
                          sps->log2_diff_max_min_luma_coding_block_size;
      if (ctb_log2 < 4 || ctb_log2 > 6)
         return false;
      unsigned ctb = 1u << ctb_log2;
      unsigned pic_ctbs =
         ((sps->pic_width_in_luma_samples + ctb - 1u) >> ctb_log2) *
         ((sps->pic_height_in_luma_samples + ctb - 1u) >> ctb_log2);
      if (pps->flags.dependent_slice_segments_enabled_flag)
         dependent_slice = hk_bits_bit(&b) != 0;
      sp->slice_segment_addr = hk_bits_read(&b, hk_ceil_log2(pic_ctbs));
   }
   if (dependent_slice)
      sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_DEPENDENT_SLICE_SEGMENT;

   uint32_t chroma_array = sps->flags.separate_colour_plane_flag
                              ? 0
                              : (uint32_t)sps->chroma_format_idc;
   bool slice_sao_luma = false, slice_sao_chroma = false;
   bool slice_deblock_disabled =
      pps->flags.pps_deblocking_filter_disabled_flag != 0;
   bool slice_temp_mvp = false;
   bool collocated_from_l0 = true;
   bool rpl_mod_l0 = false, rpl_mod_l1 = false;
   uint32_t list_entry_l0[15] = { 0 }, list_entry_l1[15] = { 0 };

   sp->num_ref_idx_l0_active_minus1 = pps->num_ref_idx_l0_default_active_minus1;
   sp->num_ref_idx_l1_active_minus1 = pps->num_ref_idx_l1_default_active_minus1;

   if (dependent_slice && prev_sp) {
      sp->slice_type = prev_sp->slice_type;
      sp->colour_plane_id = prev_sp->colour_plane_id;
      sp->short_term_ref_pic_set_size = prev_sp->short_term_ref_pic_set_size;
      sp->long_term_ref_pic_set_size = prev_sp->long_term_ref_pic_set_size;
      sp->num_ref_idx_l0_active_minus1 = prev_sp->num_ref_idx_l0_active_minus1;
      sp->num_ref_idx_l1_active_minus1 = prev_sp->num_ref_idx_l1_active_minus1;
      sp->collocated_ref_idx = prev_sp->collocated_ref_idx;
      sp->five_minus_max_num_merge_cand = prev_sp->five_minus_max_num_merge_cand;
      sp->slice_qp_delta = prev_sp->slice_qp_delta;
      sp->slice_cb_qp_offset = prev_sp->slice_cb_qp_offset;
      sp->slice_cr_qp_offset = prev_sp->slice_cr_qp_offset;
      sp->slice_beta_offset_div2 = prev_sp->slice_beta_offset_div2;
      sp->slice_tc_offset_div2 = prev_sp->slice_tc_offset_div2;
      sp->pred_weight_table = prev_sp->pred_weight_table;
      memcpy(sp->ref_idx_l0, prev_sp->ref_idx_l0, sizeof(sp->ref_idx_l0));
      memcpy(sp->ref_idx_l1, prev_sp->ref_idx_l1, sizeof(sp->ref_idx_l1));
      sp->flags = prev_sp->flags |
                  V4L2_HEVC_SLICE_PARAMS_FLAG_DEPENDENT_SLICE_SEGMENT;
   } else if (!dependent_slice) {
      hk_bits_skip(&b, pps->num_extra_slice_header_bits);
      uint32_t slice_type = hk_bits_ue(&b);
      if (slice_type > V4L2_HEVC_SLICE_TYPE_I)
         return false;
      sp->slice_type = (uint8_t)slice_type;
      if (pps->flags.output_flag_present_flag)
         hk_bits_bit(&b);
      if (sps->flags.separate_colour_plane_flag)
         sp->colour_plane_id = (uint8_t)hk_bits_read(&b, 2);

      if (!idr) {
         hk_bits_read(&b, sps->log2_max_pic_order_cnt_lsb_minus4 + 4u);
         /* short_term_ref_pic_set_size is measured AFTER short_term_ref_pic_set_sps_flag
          * (required by Apple AVD). */
         if (!hk_bits_bit(&b)) {
            size_t st_bits = pic->NumBitsForSTRefPicSetInSlice;
            if (st_bits > nal_size * 8u)
               return false;
            hk_bits_skip(&b, st_bits);
            sp->short_term_ref_pic_set_size = (uint16_t)st_bits;
         } else {
            size_t mark = b.pos;
            if (sps->num_short_term_ref_pic_sets > 1)
               hk_bits_read(&b, hk_ceil_log2(sps->num_short_term_ref_pic_sets));
            sp->short_term_ref_pic_set_size = (uint16_t)(b.pos - mark);
         }

         size_t lt_mark = b.pos;
         if (sps->flags.long_term_ref_pics_present_flag) {
            uint32_t num_lt_sps = 0;
            if (sps->num_long_term_ref_pics_sps > 0)
               num_lt_sps = hk_bits_ue(&b);
            uint32_t num_lt_pics = hk_bits_ue(&b);
            if (num_lt_sps > sps->num_long_term_ref_pics_sps ||
                num_lt_sps > 32u || num_lt_pics > 32u - num_lt_sps)
               return false;
            for (uint32_t i = 0; i < num_lt_sps + num_lt_pics && !b.error; i++) {
               if (i < num_lt_sps) {
                  if (sps->num_long_term_ref_pics_sps > 1)
                     hk_bits_read(&b, hk_ceil_log2(sps->num_long_term_ref_pics_sps));
               } else {
                  hk_bits_read(&b, sps->log2_max_pic_order_cnt_lsb_minus4 + 4u);
                  hk_bits_bit(&b);
               }
               if (hk_bits_bit(&b))
                  hk_bits_ue(&b);
            }
         }
         sp->long_term_ref_pic_set_size = (uint16_t)(b.pos - lt_mark);

         if (sps->flags.sps_temporal_mvp_enabled_flag)
            slice_temp_mvp = hk_bits_bit(&b) != 0;
      }
      if (slice_temp_mvp)
         sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_TEMPORAL_MVP_ENABLED;

      if (sps->flags.sample_adaptive_offset_enabled_flag) {
         slice_sao_luma = hk_bits_bit(&b) != 0;
         if (slice_sao_luma)
            sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_SAO_LUMA;
         if (chroma_array) {
            slice_sao_chroma = hk_bits_bit(&b) != 0;
            if (slice_sao_chroma)
               sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_SAO_CHROMA;
         }
      }

      if (slice_type == V4L2_HEVC_SLICE_TYPE_P ||
          slice_type == V4L2_HEVC_SLICE_TYPE_B) {
         if (hk_bits_bit(&b)) {
            uint32_t l0 = hk_bits_ue(&b);
            if (l0 > 14u)
               return false;
            sp->num_ref_idx_l0_active_minus1 = (uint8_t)l0;
            if (slice_type == V4L2_HEVC_SLICE_TYPE_B) {
               uint32_t l1 = hk_bits_ue(&b);
               if (l1 > 14u)
                  return false;
               sp->num_ref_idx_l1_active_minus1 = (uint8_t)l1;
            }
         }
         if (sp->num_ref_idx_l0_active_minus1 > 14 ||
             sp->num_ref_idx_l1_active_minus1 > 14)
            return false;

         if (pps->flags.lists_modification_present_flag &&
             num_pic_total_curr > 1) {
            unsigned ebits = hk_ceil_log2(num_pic_total_curr);
            rpl_mod_l0 = hk_bits_bit(&b) != 0;
            if (rpl_mod_l0) {
               for (uint32_t i = 0; i <= sp->num_ref_idx_l0_active_minus1; i++)
                  list_entry_l0[i] = hk_bits_read(&b, ebits);
            }
            if (slice_type == V4L2_HEVC_SLICE_TYPE_B) {
               rpl_mod_l1 = hk_bits_bit(&b) != 0;
               if (rpl_mod_l1) {
                  for (uint32_t i = 0; i <= sp->num_ref_idx_l1_active_minus1; i++)
                     list_entry_l1[i] = hk_bits_read(&b, ebits);
               }
            }
         }

         if (slice_type == V4L2_HEVC_SLICE_TYPE_B && hk_bits_bit(&b))
            sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_MVD_L1_ZERO;
         if (pps->flags.cabac_init_present_flag && hk_bits_bit(&b))
            sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_CABAC_INIT;
         if (slice_temp_mvp) {
            if (slice_type == V4L2_HEVC_SLICE_TYPE_B)
               collocated_from_l0 = hk_bits_bit(&b) != 0;
            if (collocated_from_l0)
               sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_COLLOCATED_FROM_L0;
            if ((collocated_from_l0 && sp->num_ref_idx_l0_active_minus1 > 0) ||
                (!collocated_from_l0 && sp->num_ref_idx_l1_active_minus1 > 0))
               sp->collocated_ref_idx = (uint8_t)hk_bits_ue(&b);
         } else {
            sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_COLLOCATED_FROM_L0;
         }

         if ((pps->flags.weighted_pred_flag &&
              slice_type == V4L2_HEVC_SLICE_TYPE_P) ||
             (pps->flags.weighted_bipred_flag &&
              slice_type == V4L2_HEVC_SLICE_TYPE_B)) {
            sp->pred_weight_table.luma_log2_weight_denom = (uint8_t)hk_bits_ue(&b);
            if (chroma_array)
               sp->pred_weight_table.delta_chroma_log2_weight_denom =
                  (int8_t)hk_bits_se(&b);
            hk_hevc_parse_pred_weights(&b, sp->num_ref_idx_l0_active_minus1,
                                       chroma_array, &sp->pred_weight_table,
                                       false);
            if (slice_type == V4L2_HEVC_SLICE_TYPE_B)
               hk_hevc_parse_pred_weights(&b, sp->num_ref_idx_l1_active_minus1,
                                          chroma_array, &sp->pred_weight_table,
                                          true);
         }
         sp->five_minus_max_num_merge_cand = (uint8_t)hk_bits_ue(&b);
      }

      sp->slice_qp_delta = (int8_t)hk_bits_se(&b);
      if (pps->flags.pps_slice_chroma_qp_offsets_present_flag) {
         sp->slice_cb_qp_offset = (int8_t)hk_bits_se(&b);
         sp->slice_cr_qp_offset = (int8_t)hk_bits_se(&b);
      }
      if (pps->flags.deblocking_filter_override_enabled_flag && hk_bits_bit(&b)) {
         slice_deblock_disabled = hk_bits_bit(&b) != 0;
         if (!slice_deblock_disabled) {
            sp->slice_beta_offset_div2 = (int8_t)hk_bits_se(&b);
            sp->slice_tc_offset_div2 = (int8_t)hk_bits_se(&b);
         }
      }
      if (slice_deblock_disabled)
         sp->flags |= V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_DEBLOCKING_FILTER_DISABLED;
      if (pps->flags.pps_loop_filter_across_slices_enabled_flag &&
          (slice_sao_luma || slice_sao_chroma || !slice_deblock_disabled)) {
         if (hk_bits_bit(&b))
            sp->flags |=
               V4L2_HEVC_SLICE_PARAMS_FLAG_SLICE_LOOP_FILTER_ACROSS_SLICES_ENABLED;
      }
   }

   /* Build default ref_idx_l0/l1 mapped into V4L2 DPB entries. */
   if (!dependent_slice && sp->slice_type != V4L2_HEVC_SLICE_TYPE_I) {
      uint8_t ref_temp_l0[32];
      uint32_t t0 = 0;
      for (int i = 0; i < 8 && t0 < 32; i++) {
         uint8_t s = pic->RefPicSetStCurrBefore[i];
         if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
            ref_temp_l0[t0++] = dpb_index_of_slot[s];
      }
      for (int i = 0; i < 8 && t0 < 32; i++) {
         uint8_t s = pic->RefPicSetStCurrAfter[i];
         if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
            ref_temp_l0[t0++] = dpb_index_of_slot[s];
      }
      for (int i = 0; i < 8 && t0 < 32; i++) {
         uint8_t s = pic->RefPicSetLtCurr[i];
         if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
            ref_temp_l0[t0++] = dpb_index_of_slot[s];
      }
      if (t0 > 0) {
         for (uint32_t i = 0; i <= sp->num_ref_idx_l0_active_minus1; i++) {
            uint32_t idx = rpl_mod_l0 ? (list_entry_l0[i] % t0) : (i % t0);
            sp->ref_idx_l0[i] = ref_temp_l0[idx];
         }
      }

      if (sp->slice_type == V4L2_HEVC_SLICE_TYPE_B) {
         uint8_t ref_temp_l1[32];
         uint32_t t1 = 0;
         for (int i = 0; i < 8 && t1 < 32; i++) {
            uint8_t s = pic->RefPicSetStCurrAfter[i];
            if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
               ref_temp_l1[t1++] = dpb_index_of_slot[s];
         }
         for (int i = 0; i < 8 && t1 < 32; i++) {
            uint8_t s = pic->RefPicSetStCurrBefore[i];
            if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
               ref_temp_l1[t1++] = dpb_index_of_slot[s];
         }
         for (int i = 0; i < 8 && t1 < 32; i++) {
            uint8_t s = pic->RefPicSetLtCurr[i];
            if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff)
               ref_temp_l1[t1++] = dpb_index_of_slot[s];
         }
         if (t1 > 0) {
            for (uint32_t i = 0; i <= sp->num_ref_idx_l1_active_minus1; i++) {
               uint32_t idx = rpl_mod_l1 ? (list_entry_l1[i] % t1) : (i % t1);
               sp->ref_idx_l1[i] = ref_temp_l1[idx];
            }
         }
      }
   }

   if (pps->flags.tiles_enabled_flag ||
       pps->flags.entropy_coding_sync_enabled_flag) {
      uint32_t num_ep = hk_bits_ue(&b);
      if (ep_offsets && ep_count_io) {
         if (num_ep > max_ep - *ep_count_io)
            return false;
         sp->num_entry_point_offsets = num_ep;
         if (num_ep > 0) {
            uint32_t off_len_m1 = hk_bits_ue(&b);
            if (off_len_m1 > 31)
               return false;
            for (uint32_t i = 0; i < num_ep && !b.error; i++) {
               ep_offsets[*ep_count_io + i] = hk_bits_read(&b, off_len_m1 + 1u) + 1u;
            }
            *ep_count_io += num_ep;
         }
      } else if (num_ep > 0) {
         uint32_t off_len_m1 = hk_bits_ue(&b);
         if (off_len_m1 > 31)
            return false;
         for (uint32_t i = 0; i < num_ep && !b.error; i++)
            hk_bits_read(&b, off_len_m1 + 1u);
      }
   }

   /* Byte alignment (7.3.6.1): trailing '1' bit followed by zero bits. */
   if (hk_bits_bit(&b) != 1)
      return false;
   while (b.left > 0 && !b.error) {
      if (hk_bits_bit(&b) != 0)
         return false;
   }
   sp->data_byte_offset = (uint32_t)b.byte;
   (void)data_byte_offset;

   return !b.error;
}

static void
hk_hevc_fill_sps_pps(const StdVideoH265SequenceParameterSet *sps,
                     const StdVideoH265PictureParameterSet *pps,
                     struct v4l2_ctrl_hevc_sps *v_sps,
                     struct v4l2_ctrl_hevc_pps *v_pps)
{
   memset(v_sps, 0, sizeof(*v_sps));
   v_sps->video_parameter_set_id = sps->sps_video_parameter_set_id;
   v_sps->seq_parameter_set_id = sps->sps_seq_parameter_set_id;
   v_sps->pic_width_in_luma_samples = sps->pic_width_in_luma_samples;
   v_sps->pic_height_in_luma_samples = sps->pic_height_in_luma_samples;
   v_sps->bit_depth_luma_minus8 = sps->bit_depth_luma_minus8;
   v_sps->bit_depth_chroma_minus8 = sps->bit_depth_chroma_minus8;
   v_sps->log2_max_pic_order_cnt_lsb_minus4 =
      sps->log2_max_pic_order_cnt_lsb_minus4;
   v_sps->sps_max_dec_pic_buffering_minus1 =
      sps->pDecPicBufMgr ? sps->pDecPicBufMgr->max_dec_pic_buffering_minus1[0] : 4;
   v_sps->sps_max_num_reorder_pics =
      sps->pDecPicBufMgr ? sps->pDecPicBufMgr->max_num_reorder_pics[0] : 0;
   v_sps->sps_max_latency_increase_plus1 =
      sps->pDecPicBufMgr ? sps->pDecPicBufMgr->max_latency_increase_plus1[0] : 0;
   v_sps->log2_min_luma_coding_block_size_minus3 =
      sps->log2_min_luma_coding_block_size_minus3;
   v_sps->log2_diff_max_min_luma_coding_block_size =
      sps->log2_diff_max_min_luma_coding_block_size;
   v_sps->log2_min_luma_transform_block_size_minus2 =
      sps->log2_min_luma_transform_block_size_minus2;
   v_sps->log2_diff_max_min_luma_transform_block_size =
      sps->log2_diff_max_min_luma_transform_block_size;
   v_sps->max_transform_hierarchy_depth_inter =
      sps->max_transform_hierarchy_depth_inter;
   v_sps->max_transform_hierarchy_depth_intra =
      sps->max_transform_hierarchy_depth_intra;
   v_sps->pcm_sample_bit_depth_luma_minus1 =
      sps->pcm_sample_bit_depth_luma_minus1;
   v_sps->pcm_sample_bit_depth_chroma_minus1 =
      sps->pcm_sample_bit_depth_chroma_minus1;
   v_sps->log2_min_pcm_luma_coding_block_size_minus3 =
      sps->log2_min_pcm_luma_coding_block_size_minus3;
   v_sps->log2_diff_max_min_pcm_luma_coding_block_size =
      sps->log2_diff_max_min_pcm_luma_coding_block_size;
   v_sps->num_short_term_ref_pic_sets = sps->num_short_term_ref_pic_sets;
   v_sps->num_long_term_ref_pics_sps = sps->num_long_term_ref_pics_sps;
   v_sps->chroma_format_idc = (uint8_t)sps->chroma_format_idc;
   v_sps->sps_max_sub_layers_minus1 = sps->sps_max_sub_layers_minus1;
   if (sps->flags.separate_colour_plane_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_SEPARATE_COLOUR_PLANE;
   if (sps->flags.scaling_list_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_SCALING_LIST_ENABLED;
   if (sps->flags.amp_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_AMP_ENABLED;
   if (sps->flags.sample_adaptive_offset_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_SAMPLE_ADAPTIVE_OFFSET;
   if (sps->flags.pcm_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_PCM_ENABLED;
   if (sps->flags.pcm_loop_filter_disabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_PCM_LOOP_FILTER_DISABLED;
   if (sps->flags.long_term_ref_pics_present_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_LONG_TERM_REF_PICS_PRESENT;
   if (sps->flags.sps_temporal_mvp_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_SPS_TEMPORAL_MVP_ENABLED;
   if (sps->flags.strong_intra_smoothing_enabled_flag)
      v_sps->flags |= V4L2_HEVC_SPS_FLAG_STRONG_INTRA_SMOOTHING_ENABLED;

   memset(v_pps, 0, sizeof(*v_pps));
   v_pps->pic_parameter_set_id = pps->pps_pic_parameter_set_id;
   v_pps->num_extra_slice_header_bits = pps->num_extra_slice_header_bits;
   v_pps->num_ref_idx_l0_default_active_minus1 =
      pps->num_ref_idx_l0_default_active_minus1;
   v_pps->num_ref_idx_l1_default_active_minus1 =
      pps->num_ref_idx_l1_default_active_minus1;
   v_pps->init_qp_minus26 = pps->init_qp_minus26;
   v_pps->diff_cu_qp_delta_depth = pps->diff_cu_qp_delta_depth;
   v_pps->pps_cb_qp_offset = pps->pps_cb_qp_offset;
   v_pps->pps_cr_qp_offset = pps->pps_cr_qp_offset;
   v_pps->num_tile_columns_minus1 = pps->num_tile_columns_minus1;
   v_pps->num_tile_rows_minus1 = pps->num_tile_rows_minus1;
   for (unsigned i = 0;
        i < MIN2(ARRAY_SIZE(v_pps->column_width_minus1),
                 ARRAY_SIZE(pps->column_width_minus1));
        i++) {
      v_pps->column_width_minus1[i] =
         (uint8_t)MIN2(pps->column_width_minus1[i], (uint16_t)UINT8_MAX);
   }
   for (unsigned i = 0;
        i < MIN2(ARRAY_SIZE(v_pps->row_height_minus1),
                 ARRAY_SIZE(pps->row_height_minus1));
        i++) {
      v_pps->row_height_minus1[i] =
         (uint8_t)MIN2(pps->row_height_minus1[i], (uint16_t)UINT8_MAX);
   }
   v_pps->pps_beta_offset_div2 = pps->pps_beta_offset_div2;
   v_pps->pps_tc_offset_div2 = pps->pps_tc_offset_div2;
   v_pps->log2_parallel_merge_level_minus2 = pps->log2_parallel_merge_level_minus2;
   if (pps->flags.dependent_slice_segments_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_DEPENDENT_SLICE_SEGMENT_ENABLED;
   if (pps->flags.output_flag_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_OUTPUT_FLAG_PRESENT;
   if (pps->flags.sign_data_hiding_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_SIGN_DATA_HIDING_ENABLED;
   if (pps->flags.cabac_init_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_CABAC_INIT_PRESENT;
   if (pps->flags.constrained_intra_pred_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_CONSTRAINED_INTRA_PRED;
   if (pps->flags.transform_skip_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_TRANSFORM_SKIP_ENABLED;
   if (pps->flags.cu_qp_delta_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_CU_QP_DELTA_ENABLED;
   if (pps->flags.pps_slice_chroma_qp_offsets_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_PPS_SLICE_CHROMA_QP_OFFSETS_PRESENT;
   if (pps->flags.weighted_pred_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_WEIGHTED_PRED;
   if (pps->flags.weighted_bipred_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_WEIGHTED_BIPRED;
   if (pps->flags.transquant_bypass_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_TRANSQUANT_BYPASS_ENABLED;
   if (pps->flags.tiles_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_TILES_ENABLED;
   if (pps->flags.entropy_coding_sync_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_ENTROPY_CODING_SYNC_ENABLED;
   if (pps->flags.loop_filter_across_tiles_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_LOOP_FILTER_ACROSS_TILES_ENABLED;
   if (pps->flags.pps_loop_filter_across_slices_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_PPS_LOOP_FILTER_ACROSS_SLICES_ENABLED;
   if (pps->flags.deblocking_filter_override_enabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_DEBLOCKING_FILTER_OVERRIDE_ENABLED;
   if (pps->flags.pps_deblocking_filter_disabled_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_PPS_DISABLE_DEBLOCKING_FILTER;
   if (pps->flags.lists_modification_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_LISTS_MODIFICATION_PRESENT;
   if (pps->flags.slice_segment_header_extension_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_SLICE_SEGMENT_HEADER_EXTENSION_PRESENT;
   if (pps->flags.deblocking_filter_control_present_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_DEBLOCKING_FILTER_CONTROL_PRESENT;
   if (pps->flags.uniform_spacing_flag)
      v_pps->flags |= V4L2_HEVC_PPS_FLAG_UNIFORM_SPACING;
}

int
hk_v4l2_dec_decode_hevc(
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
   struct hk_v4l2_dec_frame_out *out_frame)
{
   if (!sps || !pps || !pic || !src_data || !src_size || !slice_count ||
       !slice_offsets)
      return -EINVAL;

   struct v4l2_ctrl_hevc_sps v_sps;
   struct v4l2_ctrl_hevc_pps v_pps;
   hk_hevc_fill_sps_pps(sps, pps, &v_sps, &v_pps);

   struct v4l2_ext_control presize = {
      .id = V4L2_CID_STATELESS_HEVC_SPS,
      .ptr = &v_sps,
      .size = sizeof(v_sps),
   };
   int ret = hk_v4l2_dec_configure(sess, caps, V4L2_PIX_FMT_HEVC_SLICE, width,
                                   height, is_10bit, max_dpb_slots,
                                   is_10bit ? &presize : NULL);
   if (ret != 0)
      return ret;

   /* Convert Vulkan's up-right diagonal scan order (H.265 6.5.3) to V4L2's
    * raster scan order. */
   static const uint8_t hevc_diag_to_raster_4x4[16] = {
       0,  4,  1,  8,  5,  2, 12,  9,  6,  3, 13, 10,  7, 14, 11, 15,
   };
   static const uint8_t hevc_diag_to_raster_8x8[64] = {
       0,  8,  1, 16,  9,  2, 24, 17, 10,  3, 32, 25, 18, 11,  4, 40,
      33, 26, 19, 12,  5, 48, 41, 34, 27, 20, 13,  6, 56, 49, 42, 35,
      28, 21, 14,  7, 57, 50, 43, 36, 29, 22, 15, 58, 51, 44, 37, 30,
      23, 59, 52, 45, 38, 31, 60, 53, 46, 39, 61, 54, 47, 62, 55, 63,
   };
   struct v4l2_ctrl_hevc_scaling_matrix v_sm;
   memset(&v_sm, 0, sizeof(v_sm));
   if (scaling) {
      for (int i = 0; i < 6; i++) {
         for (int j = 0; j < 16; j++)
            v_sm.scaling_list_4x4[i][hevc_diag_to_raster_4x4[j]] =
               scaling->ScalingList4x4[i][j];
         for (int j = 0; j < 64; j++) {
            v_sm.scaling_list_8x8[i][hevc_diag_to_raster_8x8[j]] =
               scaling->ScalingList8x8[i][j];
            v_sm.scaling_list_16x16[i][hevc_diag_to_raster_8x8[j]] =
               scaling->ScalingList16x16[i][j];
         }
      }
      for (int i = 0; i < 2; i++) {
         for (int j = 0; j < 64; j++)
            v_sm.scaling_list_32x32[i][hevc_diag_to_raster_8x8[j]] =
               scaling->ScalingList32x32[i][j];
      }
      memcpy(v_sm.scaling_list_dc_coef_16x16, scaling->ScalingListDCCoef16x16,
             sizeof(v_sm.scaling_list_dc_coef_16x16));
      memcpy(v_sm.scaling_list_dc_coef_32x32, scaling->ScalingListDCCoef32x32,
             sizeof(v_sm.scaling_list_dc_coef_32x32));
   }

   struct v4l2_ctrl_hevc_decode_params v_dp;
   memset(&v_dp, 0, sizeof(v_dp));
   v_dp.pic_order_cnt_val = pic->PicOrderCntVal;
   v_dp.short_term_ref_pic_set_size = pic->NumBitsForSTRefPicSetInSlice;
   v_dp.num_delta_pocs_of_ref_rps_idx = pic->NumDeltaPocsOfRefRpsIdx;
   if (pic->flags.IrapPicFlag)
      v_dp.flags |= V4L2_HEVC_DECODE_PARAM_FLAG_IRAP_PIC;
   if (pic->flags.IdrPicFlag)
      v_dp.flags |= V4L2_HEVC_DECODE_PARAM_FLAG_IDR_PIC;

   uint8_t dpb_index_of_slot[HK_V4L2_DEC_MAX_DPB_SLOTS];
   memset(dpb_index_of_slot, 0xff, sizeof(dpb_index_of_slot));

   if (!ref_slots)
      ref_slot_count = 0;
   uint32_t dpb_count = 0;
   for (uint32_t i = 0; i < ref_slot_count && dpb_count < 16u; i++) {
      int32_t slot = ref_slots[i].slotIndex;
      if (slot < 0 || slot >= (int32_t)HK_V4L2_DEC_MAX_DPB_SLOTS)
         continue;
      const VkVideoDecodeH265DpbSlotInfoKHR *slot_info =
         (const VkVideoDecodeH265DpbSlotInfoKHR *)ref_slots[i].pNext;
      while (slot_info &&
             slot_info->sType != VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR) {
         slot_info = (const VkVideoDecodeH265DpbSlotInfoKHR *)slot_info->pNext;
      }
      if (!slot_info || !slot_info->pStdReferenceInfo)
         continue;
      uint64_t ts = hk_v4l2_dec_dpb_timestamp(sess, slot);
      if (!ts)
         continue;

      struct v4l2_hevc_dpb_entry *e = &v_dp.dpb[dpb_count];
      e->timestamp = ts;
      e->pic_order_cnt_val = slot_info->pStdReferenceInfo->PicOrderCntVal;
      if (slot_info->pStdReferenceInfo->flags.used_for_long_term_reference)
         e->flags |= V4L2_HEVC_DPB_ENTRY_LONG_TERM_REFERENCE;
      dpb_index_of_slot[slot] = (uint8_t)dpb_count;
      dpb_count++;
   }
   v_dp.num_active_dpb_entries = (uint8_t)dpb_count;

   uint32_t num_pic_total_curr = 0;
   for (int i = 0; i < 8; i++) {
      uint8_t s = pic->RefPicSetStCurrBefore[i];
      if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff) {
         v_dp.poc_st_curr_before[v_dp.num_poc_st_curr_before++] =
            dpb_index_of_slot[s];
         num_pic_total_curr++;
      }
      s = pic->RefPicSetStCurrAfter[i];
      if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff) {
         v_dp.poc_st_curr_after[v_dp.num_poc_st_curr_after++] =
            dpb_index_of_slot[s];
         num_pic_total_curr++;
      }
      s = pic->RefPicSetLtCurr[i];
      if (s < HK_V4L2_DEC_MAX_DPB_SLOTS && dpb_index_of_slot[s] != 0xff) {
         v_dp.poc_lt_curr[v_dp.num_poc_lt_curr++] = dpb_index_of_slot[s];
         num_pic_total_curr++;
      }
   }

   if (src_size > UINT32_MAX / 8u ||
       (sess->out_buf_count > 0 && src_size > sess->out_bufs[0].lengths[0]))
      return -ENOSPC;

   const uint32_t max_slices =
      caps->hevc_max_slice_params ? caps->hevc_max_slice_params
                                  : HK_V4L2_DEC_MAX_SLICE_LIMIT;
   if (slice_count > max_slices)
      return -EINVAL;

   struct v4l2_ctrl_hevc_slice_params *slice_params =
      calloc(slice_count, sizeof(*slice_params));
   uint8_t *packed_bs = malloc(src_size);
   uint32_t max_ep = caps->hevc_max_entry_point_offsets
                        ? caps->hevc_max_entry_point_offsets
                        : HK_V4L2_DEC_MAX_EP_LIMIT;
   uint32_t *ep_offsets = caps->has_hevc_entry_point_offsets
                             ? calloc(max_ep, sizeof(uint32_t))
                             : NULL;
   if (!slice_params || !packed_bs ||
       (caps->has_hevc_entry_point_offsets && !ep_offsets)) {
      free(slice_params);
      free(packed_bs);
      free(ep_offsets);
      return -ENOMEM;
   }

   size_t packed_size = 0;
   uint32_t ep_count = 0;
   bool no_output_of_prior = false;
   const struct v4l2_ctrl_hevc_slice_params *prev_indep = NULL;
   const bool strip_sc =
      caps->hevc_start_code == V4L2_STATELESS_HEVC_START_CODE_NONE;

   for (uint32_t i = 0; i < slice_count; i++) {
      uint32_t off = slice_offsets[i];
      uint32_t end = (i + 1u < slice_count) ? slice_offsets[i + 1u] : (uint32_t)src_size;
      if (off >= src_size || end > src_size || end <= off) {
         ret = -EINVAL;
         goto out_free;
      }
      const uint8_t *nal = src_data + off;
      size_t nal_size = end - off;
      size_t sc = hk_strip_start_code(nal, nal_size);
      const uint8_t *nal_no_sc = nal + sc;
      size_t nal_no_sc_size = nal_size - sc;
      if (!nal_no_sc_size) {
         ret = -EINVAL;
         goto out_free;
      }

      const uint8_t *copy_src = strip_sc ? nal_no_sc : nal;
      size_t copy_len = strip_sc ? nal_no_sc_size : nal_size;
      if (copy_len > src_size - packed_size ||
          packed_size > UINT32_MAX ||
          copy_len > UINT32_MAX / 8u) {
         ret = -ENOSPC;
         goto out_free;
      }

      uint32_t data_byte_off = (uint32_t)packed_size;
      memcpy(packed_bs + packed_size, copy_src, copy_len);
      packed_size += copy_len;

      if (!hk_hevc_parse_slice(sps, pps, pic, num_pic_total_curr,
                               nal_no_sc, nal_no_sc_size, dpb_index_of_slot,
                               prev_indep, &slice_params[i], ep_offsets, max_ep,
                               &ep_count, data_byte_off,
                               i == 0 ? &no_output_of_prior : NULL)) {
         ret = -EINVAL;
         goto out_free;
      }
      if (!(slice_params[i].flags &
            V4L2_HEVC_SLICE_PARAMS_FLAG_DEPENDENT_SLICE_SEGMENT))
         prev_indep = &slice_params[i];
      if (!strip_sc)
         slice_params[i].data_byte_offset += (uint32_t)sc;
      slice_params[i].bit_size = (uint32_t)(copy_len * 8u);
   }

   if (no_output_of_prior)
      v_dp.flags |= V4L2_HEVC_DECODE_PARAM_FLAG_NO_OUTPUT_OF_PRIOR;

   if (slice_count > 0) {
      v_dp.short_term_ref_pic_set_size =
         slice_params[0].short_term_ref_pic_set_size;
      v_dp.long_term_ref_pic_set_size =
         slice_params[0].long_term_ref_pic_set_size;
   }

   struct v4l2_ext_control ctrls[6];
   unsigned nctrls = 0;
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_HEVC_SPS,
      .ptr = &v_sps,
      .size = sizeof(v_sps),
   };
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_HEVC_PPS,
      .ptr = &v_pps,
      .size = sizeof(v_pps),
   };
   if (scaling) {
      ctrls[nctrls++] = (struct v4l2_ext_control){
         .id = V4L2_CID_STATELESS_HEVC_SCALING_MATRIX,
         .ptr = &v_sm,
         .size = sizeof(v_sm),
      };
   }
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_HEVC_DECODE_PARAMS,
      .ptr = &v_dp,
      .size = sizeof(v_dp),
   };
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_HEVC_SLICE_PARAMS,
      .ptr = slice_params,
      .size = (uint32_t)(slice_count * sizeof(*slice_params)),
   };
   if (ep_offsets && ep_count > 0) {
      ctrls[nctrls++] = (struct v4l2_ext_control){
         .id = V4L2_CID_STATELESS_HEVC_ENTRY_POINT_OFFSETS,
         .ptr = ep_offsets,
         .size = (uint32_t)(ep_count * sizeof(uint32_t)),
      };
   }

   uint32_t ref_mask = hk_dec_build_ref_mask(ref_slots, ref_slot_count);
   ret = hk_v4l2_dec_submit(sess, packed_bs, packed_size, ctrls, nctrls,
                            ref_mask, setup_slot, out_frame);

out_free:
   free(slice_params);
   free(packed_bs);
   free(ep_offsets);
   return ret;
}

/* =========================================================================
 * AV1 stateless decode
 * ========================================================================= */

static int
hk_av1_relative_dist(int a, int b, unsigned order_hint_bits)
{
   if (!order_hint_bits)
      return 0;
   int diff = a - b;
   int m = 1 << (order_hint_bits - 1u);
   return (diff & (m - 1)) - (diff & m);
}

int
hk_v4l2_dec_decode_av1(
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
   struct hk_v4l2_dec_frame_out *out_frame)
{
   (void)frame_header_offset;
   if (!seq || !pic || !src_data || !src_size || !tile_count ||
       !width || !height || !tile_offsets || !tile_sizes ||
       tile_count > HK_V4L2_DEC_MAX_TILE_LIMIT)
      return -EINVAL;
   for (uint32_t i = 0; i < tile_count; i++) {
      if (tile_offsets[i] > src_size ||
          tile_sizes[i] > src_size - tile_offsets[i])
         return -EINVAL;
   }

   struct v4l2_ctrl_av1_sequence v_seq;
   memset(&v_seq, 0, sizeof(v_seq));
   v_seq.seq_profile = (uint8_t)seq->seq_profile;
   v_seq.order_hint_bits =
      seq->flags.enable_order_hint ? (uint8_t)(seq->order_hint_bits_minus_1 + 1u) : 0;
   v_seq.bit_depth = is_10bit ? 10 : 8;
   v_seq.max_frame_width_minus_1 = seq->max_frame_width_minus_1;
   v_seq.max_frame_height_minus_1 = seq->max_frame_height_minus_1;
   if (seq->flags.still_picture)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_STILL_PICTURE;
   if (seq->flags.use_128x128_superblock)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_USE_128X128_SUPERBLOCK;
   if (seq->flags.enable_filter_intra)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_FILTER_INTRA;
   if (seq->flags.enable_intra_edge_filter)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_INTRA_EDGE_FILTER;
   if (seq->flags.enable_interintra_compound)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_INTERINTRA_COMPOUND;
   if (seq->flags.enable_masked_compound)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_MASKED_COMPOUND;
   if (seq->flags.enable_warped_motion)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_WARPED_MOTION;
   if (seq->flags.enable_dual_filter)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_DUAL_FILTER;
   if (seq->flags.enable_order_hint)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_ORDER_HINT;
   if (seq->flags.enable_jnt_comp)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_JNT_COMP;
   if (seq->flags.enable_ref_frame_mvs)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_REF_FRAME_MVS;
   if (seq->flags.enable_superres)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_SUPERRES;
   if (seq->flags.enable_cdef)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_CDEF;
   if (seq->flags.enable_restoration)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_ENABLE_RESTORATION;
   if (seq->flags.film_grain_params_present)
      v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_FILM_GRAIN_PARAMS_PRESENT;
   if (seq->pColorConfig) {
      if (seq->pColorConfig->flags.mono_chrome)
         v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_MONO_CHROME;
      if (seq->pColorConfig->flags.color_range)
         v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_COLOR_RANGE;
      if (seq->pColorConfig->subsampling_x)
         v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_X;
      if (seq->pColorConfig->subsampling_y)
         v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_SUBSAMPLING_Y;
      if (seq->pColorConfig->flags.separate_uv_delta_q)
         v_seq.flags |= V4L2_AV1_SEQUENCE_FLAG_SEPARATE_UV_DELTA_Q;
      if (seq->pColorConfig->BitDepth)
         v_seq.bit_depth = seq->pColorConfig->BitDepth;
   }

   struct v4l2_ext_control presize = {
      .id = V4L2_CID_STATELESS_AV1_SEQUENCE,
      .ptr = &v_seq,
      .size = sizeof(v_seq),
   };
   uint32_t cfg_w = width;
   uint32_t cfg_h = height;
   if (seq) {
      uint32_t max_w = (uint32_t)seq->max_frame_width_minus_1 + 1u;
      uint32_t max_h = (uint32_t)seq->max_frame_height_minus_1 + 1u;
      if (max_w > cfg_w)
         cfg_w = max_w;
      if (max_h > cfg_h)
         cfg_h = max_h;
   }
   if ((caps->av1.max_width && cfg_w > caps->av1.max_width) ||
       (caps->av1.max_height && cfg_h > caps->av1.max_height))
      return -EINVAL;
   int ret = hk_v4l2_dec_configure(sess, caps, V4L2_PIX_FMT_AV1_FRAME, cfg_w,
                                   cfg_h, is_10bit, max_dpb_slots,
                                   is_10bit ? &presize : NULL);
   if (ret != 0)
      return ret;

   struct v4l2_ctrl_av1_frame v_fr;
   memset(&v_fr, 0, sizeof(v_fr));
   uint32_t frame_width = width;
   if (pic->flags.use_superres) {
      uint32_t denom = pic->coded_denom + 9u;
      v_fr.superres_denom = (uint8_t)denom;
      frame_width = (width * 8u + denom / 2u) / denom;
   } else {
      v_fr.superres_denom = 8u;
   }
   if (!frame_width)
      return -EINVAL;
   v_fr.upscaled_width = width;
   v_fr.frame_width_minus_1 = frame_width - 1u;
   v_fr.frame_height_minus_1 = height - 1u;
   v_fr.render_width_minus_1 = width - 1u;
   v_fr.render_height_minus_1 = height - 1u;
   v_fr.primary_ref_frame = pic->primary_ref_frame;
   uint8_t refresh = pic->refresh_frame_flags;
   if (pic->frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && !refresh)
      refresh = 0xff;
   v_fr.refresh_frame_flags = refresh;
   v_fr.order_hint = pic->OrderHint;
   v_fr.frame_type = (uint8_t)pic->frame_type;
   v_fr.interpolation_filter = (uint8_t)pic->interpolation_filter;
   v_fr.tx_mode = (uint8_t)pic->TxMode;
   v_fr.current_frame_id = pic->current_frame_id;
   v_fr.skip_mode_frame[0] = pic->SkipModeFrame[0];
   v_fr.skip_mode_frame[1] = pic->SkipModeFrame[1];

   if (pic->pTileInfo) {
      const StdVideoAV1TileInfo *ti = pic->pTileInfo;
      const unsigned tile_cols = MIN2((unsigned)ti->TileCols, V4L2_AV1_MAX_TILE_COLS);
      const unsigned tile_rows = MIN2((unsigned)ti->TileRows, V4L2_AV1_MAX_TILE_ROWS);
      const uint32_t mi_cols = 2u * ((frame_width + 7u) >> 3);
      const uint32_t mi_rows = 2u * ((height + 7u) >> 3);
      v_fr.tile_info.tile_cols = (uint8_t)tile_cols;
      v_fr.tile_info.tile_rows = (uint8_t)tile_rows;
      v_fr.tile_info.context_update_tile_id = ti->context_update_tile_id;
      v_fr.tile_info.tile_size_bytes =
         (tile_cols * tile_rows > 1) ? (uint8_t)(ti->tile_size_bytes_minus_1 + 1u) : 0;
      if (ti->flags.uniform_tile_spacing_flag)
         v_fr.tile_info.flags |= V4L2_AV1_TILE_INFO_FLAG_UNIFORM_TILE_SPACING;
      if (ti->pMiColStarts) {
         for (unsigned i = 0; i < tile_cols; i++)
            v_fr.tile_info.mi_col_starts[i] = ti->pMiColStarts[i];
         v_fr.tile_info.mi_col_starts[tile_cols] = mi_cols;
      }
      if (ti->pMiRowStarts) {
         for (unsigned i = 0; i < tile_rows; i++)
            v_fr.tile_info.mi_row_starts[i] = ti->pMiRowStarts[i];
         v_fr.tile_info.mi_row_starts[tile_rows] = mi_rows;
      }
      if (ti->pWidthInSbsMinus1) {
         for (unsigned i = 0; i < tile_cols; i++)
            v_fr.tile_info.width_in_sbs_minus_1[i] = ti->pWidthInSbsMinus1[i];
      }
      if (ti->pHeightInSbsMinus1) {
         for (unsigned i = 0; i < tile_rows; i++)
            v_fr.tile_info.height_in_sbs_minus_1[i] = ti->pHeightInSbsMinus1[i];
      }
   }

   if (pic->pQuantization) {
      const StdVideoAV1Quantization *q = pic->pQuantization;
      v_fr.quantization.base_q_idx = q->base_q_idx;
      v_fr.quantization.delta_q_y_dc = q->DeltaQYDc;
      v_fr.quantization.delta_q_u_dc = q->DeltaQUDc;
      v_fr.quantization.delta_q_u_ac = q->DeltaQUAc;
      v_fr.quantization.delta_q_v_dc = q->DeltaQVDc;
      v_fr.quantization.delta_q_v_ac = q->DeltaQVAc;
      v_fr.quantization.qm_y = q->qm_y;
      v_fr.quantization.qm_u = q->qm_u;
      v_fr.quantization.qm_v = q->qm_v;
      v_fr.quantization.delta_q_res = pic->delta_q_res;
      if (q->flags.using_qmatrix)
         v_fr.quantization.flags |= V4L2_AV1_QUANTIZATION_FLAG_USING_QMATRIX;
      if (pic->flags.delta_q_present)
         v_fr.quantization.flags |= V4L2_AV1_QUANTIZATION_FLAG_DELTA_Q_PRESENT;
      if (q->flags.diff_uv_delta)
         v_fr.quantization.flags |= V4L2_AV1_QUANTIZATION_FLAG_DIFF_UV_DELTA;
   }

   if (pic->pSegmentation) {
      const StdVideoAV1Segmentation *seg = pic->pSegmentation;
      if (pic->flags.segmentation_enabled)
         v_fr.segmentation.flags |= V4L2_AV1_SEGMENTATION_FLAG_ENABLED;
      if (pic->flags.segmentation_update_map)
         v_fr.segmentation.flags |= V4L2_AV1_SEGMENTATION_FLAG_UPDATE_MAP;
      if (pic->flags.segmentation_temporal_update)
         v_fr.segmentation.flags |= V4L2_AV1_SEGMENTATION_FLAG_TEMPORAL_UPDATE;
      if (pic->flags.segmentation_update_data)
         v_fr.segmentation.flags |= V4L2_AV1_SEGMENTATION_FLAG_UPDATE_DATA;
      for (int i = 0; i < V4L2_AV1_MAX_SEGMENTS; i++) {
         v_fr.segmentation.feature_enabled[i] = seg->FeatureEnabled[i];
         for (int j = 0; j < V4L2_AV1_SEG_LVL_MAX; j++) {
            v_fr.segmentation.feature_data[i][j] = seg->FeatureData[i][j];
            if (seg->FeatureEnabled[i] & (1u << j)) {
               v_fr.segmentation.last_active_seg_id = (uint8_t)i;
               if (j >= V4L2_AV1_SEG_LVL_REF_FRAME)
                  v_fr.segmentation.flags |=
                     V4L2_AV1_SEGMENTATION_FLAG_SEG_ID_PRE_SKIP;
            }
         }
      }
   }

   if (pic->pLoopFilter) {
      const StdVideoAV1LoopFilter *lf = pic->pLoopFilter;
      memcpy(v_fr.loop_filter.level, lf->loop_filter_level, 4);
      v_fr.loop_filter.sharpness = lf->loop_filter_sharpness;
      memcpy(v_fr.loop_filter.ref_deltas, lf->loop_filter_ref_deltas, 8);
      memcpy(v_fr.loop_filter.mode_deltas, lf->loop_filter_mode_deltas, 2);
      v_fr.loop_filter.delta_lf_res = pic->delta_lf_res;
      if (lf->flags.loop_filter_delta_enabled)
         v_fr.loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_ENABLED;
      if (lf->flags.loop_filter_delta_update)
         v_fr.loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_UPDATE;
      if (pic->flags.delta_lf_present)
         v_fr.loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_LF_PRESENT;
      if (pic->flags.delta_lf_multi)
         v_fr.loop_filter.flags |= V4L2_AV1_LOOP_FILTER_FLAG_DELTA_LF_MULTI;
   }

   if (pic->pCDEF) {
      const StdVideoAV1CDEF *c = pic->pCDEF;
      v_fr.cdef.damping_minus_3 = c->cdef_damping_minus_3;
      v_fr.cdef.bits = c->cdef_bits;
      memcpy(v_fr.cdef.y_pri_strength, c->cdef_y_pri_strength, 8);
      memcpy(v_fr.cdef.y_sec_strength, c->cdef_y_sec_strength, 8);
      memcpy(v_fr.cdef.uv_pri_strength, c->cdef_uv_pri_strength, 8);
      memcpy(v_fr.cdef.uv_sec_strength, c->cdef_uv_sec_strength, 8);
   }

   if (pic->pLoopRestoration) {
      const StdVideoAV1LoopRestoration *lr = pic->pLoopRestoration;
      bool uses_lr = false, uses_chroma_lr = false;
      for (int i = 0; i < 3; i++) {
         v_fr.loop_restoration.frame_restoration_type[i] =
            (uint8_t)lr->FrameRestorationType[i];
         if (lr->FrameRestorationType[i] != STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE) {
            uses_lr = true;
            if (i > 0)
               uses_chroma_lr = true;
            uint32_t sz_log2_m5 = lr->LoopRestorationSize[i];
            if (sz_log2_m5 >= 1u && sz_log2_m5 <= 3u)
               v_fr.loop_restoration.loop_restoration_size[i] = 1u << (5u + sz_log2_m5);
            else if (sz_log2_m5 >= 64u)
               v_fr.loop_restoration.loop_restoration_size[i] = sz_log2_m5;
            else
               v_fr.loop_restoration.loop_restoration_size[i] = 64u;
         }
      }
      if (uses_lr) {
         uint32_t y_l2m5 = lr->LoopRestorationSize[0];
         uint32_t uv_l2m5 = lr->LoopRestorationSize[1];
         if (y_l2m5 >= 1u && y_l2m5 <= 3u)
            v_fr.loop_restoration.lr_unit_shift = (uint8_t)(y_l2m5 - 1u);
         if (uses_chroma_lr && y_l2m5 > uv_l2m5)
            v_fr.loop_restoration.lr_uv_shift = 1;
      }
      if (pic->flags.UsesLr || uses_lr)
         v_fr.loop_restoration.flags |= V4L2_AV1_LOOP_RESTORATION_FLAG_USES_LR;
      if (pic->flags.usesChromaLr || uses_chroma_lr)
         v_fr.loop_restoration.flags |=
            V4L2_AV1_LOOP_RESTORATION_FLAG_USES_CHROMA_LR;
   }

   if (pic->pGlobalMotion) {
      const StdVideoAV1GlobalMotion *gm = pic->pGlobalMotion;
      for (int ref = 0; ref < STD_VIDEO_AV1_NUM_REF_FRAMES; ref++) {
         v_fr.global_motion.type[ref] = gm->GmType[ref];
         for (int j = 0; j < 6; j++)
            v_fr.global_motion.params[ref][j] = gm->gm_params[ref][j];
         if (gm->GmType[ref] != V4L2_AV1_WARP_MODEL_IDENTITY)
            v_fr.global_motion.flags[ref] |= V4L2_AV1_GLOBAL_MOTION_FLAG_IS_GLOBAL;
         if (gm->GmType[ref] == V4L2_AV1_WARP_MODEL_ROTZOOM)
            v_fr.global_motion.flags[ref] |=
               V4L2_AV1_GLOBAL_MOTION_FLAG_IS_ROT_ZOOM;
         if (gm->GmType[ref] == V4L2_AV1_WARP_MODEL_TRANSLATION)
            v_fr.global_motion.flags[ref] |=
               V4L2_AV1_GLOBAL_MOTION_FLAG_IS_TRANSLATION;
      }
   }

   /* Reference frame timestamps and order hints using persistent 8-slot DPB. */
   for (int b = 0; b < 8; b++) {
      uint64_t ts = hk_v4l2_dec_dpb_timestamp(sess, sess->av1_slot_dpb[b]);
      if (ts != 0 && ts == sess->av1_slot_ts[b])
         v_fr.reference_frame_ts[b] = ts;
      else
         v_fr.reference_frame_ts[b] = 0;
   }
   for (int i = 0; i < 7; i++) {
      int32_t slot = ref_name_slots[i];
      uint64_t ts = hk_v4l2_dec_dpb_timestamp(sess, slot);
      int found = -1;
      if (ts != 0) {
         for (int b = 0; b < 8; b++) {
            if (sess->av1_slot_dpb[b] == slot &&
                v_fr.reference_frame_ts[b] == ts) {
               found = b;
               break;
            }
         }
         if (found < 0) {
            for (int b = 0; b < 8; b++) {
               if (v_fr.reference_frame_ts[b] == 0) {
                  v_fr.reference_frame_ts[b] = ts;
                  found = b;
                  break;
               }
            }
         }
      }
      v_fr.ref_frame_idx[i] = (uint8_t)(found >= 0 ? found : 0);
      v_fr.order_hints[i + 1] = pic->OrderHints[i + 1];
   }
   (void)hk_av1_relative_dist;

   if (pic->flags.error_resilient_mode)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_ERROR_RESILIENT_MODE;
   if (pic->flags.disable_cdf_update)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_DISABLE_CDF_UPDATE;
   if (pic->flags.use_superres)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_USE_SUPERRES;
   if (pic->flags.allow_screen_content_tools)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_ALLOW_SCREEN_CONTENT_TOOLS;
   if (pic->flags.force_integer_mv)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_FORCE_INTEGER_MV;
   if (pic->flags.allow_intrabc)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_ALLOW_INTRABC;
   if (pic->flags.allow_high_precision_mv)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_ALLOW_HIGH_PRECISION_MV;
   if (pic->flags.is_motion_mode_switchable)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_IS_MOTION_MODE_SWITCHABLE;
   if (pic->flags.use_ref_frame_mvs)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_USE_REF_FRAME_MVS;
   if (pic->flags.disable_frame_end_update_cdf)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_DISABLE_FRAME_END_UPDATE_CDF;
   if (pic->flags.allow_warped_motion)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_ALLOW_WARPED_MOTION;
   if (pic->flags.reduced_tx_set)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_REDUCED_TX_SET;
   if (pic->flags.reference_select)
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_REFERENCE_SELECT;
   if (pic->flags.skip_mode_present) {
      v_fr.flags |= V4L2_AV1_FRAME_FLAG_SKIP_MODE_ALLOWED |
                    V4L2_AV1_FRAME_FLAG_SKIP_MODE_PRESENT;
   }
   v_fr.flags |= V4L2_AV1_FRAME_FLAG_SHOW_FRAME;

   struct v4l2_ctrl_av1_tile_group_entry *tiles =
      calloc(tile_count, sizeof(*tiles));
   if (!tiles)
      return -ENOMEM;

   uint32_t tcols = v_fr.tile_info.tile_cols ? v_fr.tile_info.tile_cols : 1u;
   for (uint32_t i = 0; i < tile_count; i++) {
      tiles[i].tile_offset = tile_offsets[i];
      tiles[i].tile_size = tile_sizes[i];
      tiles[i].tile_row = i / tcols;
      tiles[i].tile_col = i % tcols;
   }

   struct v4l2_ctrl_av1_film_grain v_fg;
   memset(&v_fg, 0, sizeof(v_fg));
   bool send_fg = false;
   if (caps->has_av1_film_grain && pic->pFilmGrain) {
      const StdVideoAV1FilmGrain *fg = pic->pFilmGrain;
      send_fg = true;
      v_fg.grain_seed = fg->grain_seed;
      v_fg.film_grain_params_ref_idx = fg->film_grain_params_ref_idx;
      v_fg.grain_scaling_minus_8 = fg->grain_scaling_minus_8;
      v_fg.ar_coeff_lag = fg->ar_coeff_lag;
      v_fg.ar_coeff_shift_minus_6 = fg->ar_coeff_shift_minus_6;
      v_fg.grain_scale_shift = fg->grain_scale_shift;
      v_fg.num_y_points = MIN2(fg->num_y_points,
                               MIN2(STD_VIDEO_AV1_MAX_NUM_Y_POINTS,
                                    V4L2_AV1_MAX_NUM_Y_POINTS));
      v_fg.num_cb_points = MIN2(fg->num_cb_points,
                                MIN2(STD_VIDEO_AV1_MAX_NUM_CB_POINTS,
                                     V4L2_AV1_MAX_NUM_CB_POINTS));
      v_fg.num_cr_points = MIN2(fg->num_cr_points,
                                MIN2(STD_VIDEO_AV1_MAX_NUM_CR_POINTS,
                                     V4L2_AV1_MAX_NUM_CR_POINTS));
      v_fg.cb_mult = fg->cb_mult;
      v_fg.cb_luma_mult = fg->cb_luma_mult;
      v_fg.cb_offset = fg->cb_offset;
      v_fg.cr_mult = fg->cr_mult;
      v_fg.cr_luma_mult = fg->cr_luma_mult;
      v_fg.cr_offset = fg->cr_offset;
      if (pic->flags.apply_grain)
         v_fg.flags |= V4L2_AV1_FILM_GRAIN_FLAG_APPLY_GRAIN |
                       V4L2_AV1_FILM_GRAIN_FLAG_UPDATE_GRAIN;
      else if (fg->flags.update_grain)
         v_fg.flags |= V4L2_AV1_FILM_GRAIN_FLAG_UPDATE_GRAIN;
      if (fg->flags.chroma_scaling_from_luma)
         v_fg.flags |= V4L2_AV1_FILM_GRAIN_FLAG_CHROMA_SCALING_FROM_LUMA;
      if (fg->flags.overlap_flag)
         v_fg.flags |= V4L2_AV1_FILM_GRAIN_FLAG_OVERLAP;
      if (fg->flags.clip_to_restricted_range)
         v_fg.flags |= V4L2_AV1_FILM_GRAIN_FLAG_CLIP_TO_RESTRICTED_RANGE;
      memcpy(v_fg.point_y_value, fg->point_y_value,
             MIN2(sizeof(v_fg.point_y_value), sizeof(fg->point_y_value)));
      memcpy(v_fg.point_y_scaling, fg->point_y_scaling,
             MIN2(sizeof(v_fg.point_y_scaling), sizeof(fg->point_y_scaling)));
      memcpy(v_fg.point_cb_value, fg->point_cb_value,
             MIN2(sizeof(v_fg.point_cb_value), sizeof(fg->point_cb_value)));
      memcpy(v_fg.point_cb_scaling, fg->point_cb_scaling,
             MIN2(sizeof(v_fg.point_cb_scaling), sizeof(fg->point_cb_scaling)));
      memcpy(v_fg.point_cr_value, fg->point_cr_value,
             MIN2(sizeof(v_fg.point_cr_value), sizeof(fg->point_cr_value)));
      memcpy(v_fg.point_cr_scaling, fg->point_cr_scaling,
             MIN2(sizeof(v_fg.point_cr_scaling), sizeof(fg->point_cr_scaling)));
      memcpy(v_fg.ar_coeffs_y_plus_128, fg->ar_coeffs_y_plus_128,
             MIN2(sizeof(v_fg.ar_coeffs_y_plus_128),
                  sizeof(fg->ar_coeffs_y_plus_128)));
      memcpy(v_fg.ar_coeffs_cb_plus_128, fg->ar_coeffs_cb_plus_128,
             MIN2(sizeof(v_fg.ar_coeffs_cb_plus_128),
                  sizeof(fg->ar_coeffs_cb_plus_128)));
      memcpy(v_fg.ar_coeffs_cr_plus_128, fg->ar_coeffs_cr_plus_128,
             MIN2(sizeof(v_fg.ar_coeffs_cr_plus_128),
                  sizeof(fg->ar_coeffs_cr_plus_128)));
   }

   struct v4l2_ext_control ctrls[4];
   unsigned nctrls = 0;
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_AV1_SEQUENCE,
      .ptr = &v_seq,
      .size = sizeof(v_seq),
   };
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_AV1_FRAME,
      .ptr = &v_fr,
      .size = sizeof(v_fr),
   };
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_AV1_TILE_GROUP_ENTRY,
      .ptr = tiles,
      .size = (uint32_t)(tile_count * sizeof(*tiles)),
   };
   if (send_fg) {
      ctrls[nctrls++] = (struct v4l2_ext_control){
         .id = V4L2_CID_STATELESS_AV1_FILM_GRAIN,
         .ptr = &v_fg,
         .size = sizeof(v_fg),
      };
   }

   struct hk_v4l2_dec_frame_out tmp_out;
   memset(&tmp_out, 0, sizeof(tmp_out));
   struct hk_v4l2_dec_frame_out *out_ptr = out_frame ? out_frame : &tmp_out;
   uint32_t ref_mask = hk_dec_build_ref_mask(ref_slots, ref_slot_count);
   ret = hk_v4l2_dec_submit(sess, src_data, src_size, ctrls, nctrls,
                            ref_mask, setup_slot, out_ptr);
   if (ret == 0) {
      const uint32_t sample_bytes = is_10bit ? 2u : 1u;
      out_ptr->width = width;
      out_ptr->height = height;
      out_ptr->y_row_bytes = width * sample_bytes;
      out_ptr->y_rows = height;
      out_ptr->uv_row_bytes = DIV_ROUND_UP(width, 2u) * 2u * sample_bytes;
      out_ptr->uv_rows = DIV_ROUND_UP(height, 2u);
      if (out_ptr->y_row_bytes > out_ptr->y_stride ||
          out_ptr->uv_row_bytes > out_ptr->uv_stride) {
         ret = -EIO;
      } else {
         for (int b = 0; b < 8; b++) {
            if (refresh & (1u << b)) {
               sess->av1_slot_dpb[b] = setup_slot;
               sess->av1_slot_ts[b] = out_ptr->cap_timestamp;
            }
         }
      }
   }
   free(tiles);
   return ret;
}

/* =========================================================================
 * VP9 stateless decode (with compressed header probability parser)
 * ========================================================================= */

struct hk_vp9_bool {
   const uint8_t *buf;
   const uint8_t *end;
   uint64_t val;
   int count;
   unsigned range;
   bool error;
};

static void
hk_vp9_bool_fill(struct hk_vp9_bool *b)
{
   int shift = 64 - 8 - (b->count + 8);
   while (shift >= 0 && b->buf < b->end) {
      b->count += 8;
      b->val |= (uint64_t)(*b->buf++) << shift;
      shift -= 8;
   }
   if (b->buf >= b->end && b->count < 0)
      b->error = true;
}

static void
hk_vp9_bool_init(struct hk_vp9_bool *b, const uint8_t *data, size_t size)
{
   memset(b, 0, sizeof(*b));
   b->buf = data;
   b->end = data + size;
   b->range = 255;
   b->count = -8;
   hk_vp9_bool_fill(b);
}

static int
hk_vp9_bool_bit(struct hk_vp9_bool *b, unsigned prob)
{
   unsigned split = 1u + (((b->range - 1u) * prob) >> 8);
   uint64_t bigsplit = (uint64_t)split << 56;
   int bit;
   if (b->count < 0)
      hk_vp9_bool_fill(b);
   if (b->val >= bigsplit) {
      b->range -= split;
      b->val -= bigsplit;
      bit = 1;
   } else {
      b->range = split;
      bit = 0;
   }
   while (b->range < 128u) {
      b->range <<= 1;
      b->val <<= 1;
      b->count--;
   }
   return bit;
}

static unsigned
hk_vp9_bool_lit(struct hk_vp9_bool *b, unsigned bits)
{
   unsigned v = 0;
   while (bits--)
      v = (v << 1) | (unsigned)hk_vp9_bool_bit(b, 128);
   return v;
}

static uint8_t
hk_vp9_read_prob_delta(struct hk_vp9_bool *c)
{
   static const uint8_t inv_map[255] = {
        7,  20,  33,  46,  59,  72,  85,  98, 111, 124, 137, 150, 163, 176,
      189, 202, 215, 228, 241, 254,   1,   2,   3,   4,   5,   6,   8,   9,
       10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  21,  22,  23,  24,
       25,  26,  27,  28,  29,  30,  31,  32,  34,  35,  36,  37,  38,  39,
       40,  41,  42,  43,  44,  45,  47,  48,  49,  50,  51,  52,  53,  54,
       55,  56,  57,  58,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,
       70,  71,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,
       86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  99, 100,
      101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115,
      116, 117, 118, 119, 120, 121, 122, 123, 125, 126, 127, 128, 129, 130,
      131, 132, 133, 134, 135, 136, 138, 139, 140, 141, 142, 143, 144, 145,
      146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160,
      161, 162, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
      177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 190, 191,
      192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203, 204, 205, 206,
      207, 208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219, 220, 221,
      222, 223, 224, 225, 226, 227, 229, 230, 231, 232, 233, 234, 235, 236,
      237, 238, 239, 240, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251,
      252, 253, 253,
   };
   unsigned d;
   if (!hk_vp9_bool_bit(c, 128))
      d = hk_vp9_bool_lit(c, 4);
   else if (!hk_vp9_bool_bit(c, 128))
      d = hk_vp9_bool_lit(c, 4) + 16;
   else if (!hk_vp9_bool_bit(c, 128))
      d = hk_vp9_bool_lit(c, 5) + 32;
   else {
      d = hk_vp9_bool_lit(c, 7);
      if (d >= 65)
         d = (d << 1) - 65 + (unsigned)hk_vp9_bool_bit(c, 128);
      d += 64;
      if (d >= 255)
         d = 254;
   }
   return inv_map[d];
}

#define HK_VP9_UPD(c, t) do { if (hk_vp9_bool_bit(c, 252)) (t) = hk_vp9_read_prob_delta(c); } while (0)
#define HK_VP9_MVU(c, t) do { if (hk_vp9_bool_bit(c, 252)) (t) = (uint8_t)((hk_vp9_bool_lit(c, 7) << 1) | 1); } while (0)

static bool
hk_vp9_parse_compressed_hdr(const StdVideoDecodeVP9PictureInfo *pic,
                            const uint8_t *data, size_t size,
                            struct v4l2_ctrl_vp9_compressed_hdr *ctrl,
                            unsigned *ref_mode_out)
{
   memset(ctrl, 0, sizeof(*ctrl));
   *ref_mode_out = 0;
   if (!data || !size)
      return false;

   bool inter = pic->frame_type != STD_VIDEO_VP9_FRAME_TYPE_KEY &&
                !pic->flags.intra_only;
   bool lossless = pic->base_q_idx == 0 && !pic->delta_q_y_dc &&
                   !pic->delta_q_uv_dc && !pic->delta_q_uv_ac;

   struct hk_vp9_bool c;
   hk_vp9_bool_init(&c, data, size);
   if (hk_vp9_bool_bit(&c, 128))
      return false;

   if (lossless) {
      ctrl->tx_mode = V4L2_VP9_TX_MODE_ONLY_4X4;
   } else {
      ctrl->tx_mode = (uint8_t)hk_vp9_bool_lit(&c, 2);
      if (ctrl->tx_mode == V4L2_VP9_TX_MODE_ALLOW_32X32)
         ctrl->tx_mode += (uint8_t)hk_vp9_bool_bit(&c, 128);
      if (ctrl->tx_mode == V4L2_VP9_TX_MODE_SELECT) {
         for (int i = 0; i < 2; i++)
            HK_VP9_UPD(&c, ctrl->tx8[i][0]);
         for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
               HK_VP9_UPD(&c, ctrl->tx16[i][j]);
         for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
               HK_VP9_UPD(&c, ctrl->tx32[i][j]);
      }
   }

   for (unsigned i = 0; i < 4; i++) {
      if (hk_vp9_bool_bit(&c, 128)) {
         for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++)
               for (int l = 0; l < 6; l++)
                  for (int m = 0; m < 6; m++) {
                     if (m >= 3 && l == 0)
                        break;
                     for (int n = 0; n < 3; n++)
                        HK_VP9_UPD(&c, ctrl->coef[i][j][k][l][m][n]);
                  }
      }
      if (ctrl->tx_mode == i)
         break;
   }

   for (int i = 0; i < 3; i++)
      HK_VP9_UPD(&c, ctrl->skip[i]);

   if (!inter)
      return !c.error;

   for (int i = 0; i < 7; i++)
      for (int j = 0; j < 3; j++)
         HK_VP9_UPD(&c, ctrl->inter_mode[i][j]);

   if (pic->interpolation_filter == STD_VIDEO_VP9_INTERPOLATION_FILTER_SWITCHABLE) {
      for (int i = 0; i < 4; i++)
         for (int j = 0; j < 2; j++)
            HK_VP9_UPD(&c, ctrl->interp_filter[i][j]);
   }

   for (int i = 0; i < 4; i++)
      HK_VP9_UPD(&c, ctrl->is_inter[i]);

   uint8_t sb = pic->ref_frame_sign_bias_mask;
   bool sb_last = (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_LAST_FRAME)) != 0;
   bool sb_gold = (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_GOLDEN_FRAME)) != 0;
   bool sb_alt = (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_ALTREF_FRAME)) != 0;
   unsigned comp_mode = 0;
   if (sb_last != sb_gold || sb_last != sb_alt) {
      comp_mode = (unsigned)hk_vp9_bool_bit(&c, 128);
      if (comp_mode)
         comp_mode += (unsigned)hk_vp9_bool_bit(&c, 128);
      if (comp_mode == 2)
         for (int i = 0; i < 5; i++)
            HK_VP9_UPD(&c, ctrl->comp_mode[i]);
   }
   if (comp_mode != 1) {
      for (int i = 0; i < 5; i++) {
         HK_VP9_UPD(&c, ctrl->single_ref[i][0]);
         HK_VP9_UPD(&c, ctrl->single_ref[i][1]);
      }
   }
   if (comp_mode != 0) {
      for (int i = 0; i < 5; i++)
         HK_VP9_UPD(&c, ctrl->comp_ref[i]);
   }

   for (int i = 0; i < 4; i++)
      for (int j = 0; j < 9; j++)
         HK_VP9_UPD(&c, ctrl->y_mode[i][j]);
   for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
         for (int k = 0; k < 3; k++)
            HK_VP9_UPD(&c, ctrl->partition[(i * 4) + j][k]);
   for (int i = 0; i < 3; i++)
      HK_VP9_MVU(&c, ctrl->mv.joint[i]);
   for (int i = 0; i < 2; i++) {
      HK_VP9_MVU(&c, ctrl->mv.sign[i]);
      for (int j = 0; j < 10; j++)
         HK_VP9_MVU(&c, ctrl->mv.classes[i][j]);
      HK_VP9_MVU(&c, ctrl->mv.class0_bit[i]);
      for (int j = 0; j < 10; j++)
         HK_VP9_MVU(&c, ctrl->mv.bits[i][j]);
   }
   for (int i = 0; i < 2; i++) {
      for (int j = 0; j < 2; j++)
         for (int k = 0; k < 3; k++)
            HK_VP9_MVU(&c, ctrl->mv.class0_fr[i][j][k]);
      for (int j = 0; j < 3; j++)
         HK_VP9_MVU(&c, ctrl->mv.fr[i][j]);
   }
   if (pic->flags.allow_high_precision_mv) {
      for (int i = 0; i < 2; i++) {
         HK_VP9_MVU(&c, ctrl->mv.class0_hp[i]);
         HK_VP9_MVU(&c, ctrl->mv.hp[i]);
      }
   }

   *ref_mode_out = comp_mode;
   return !c.error;
}

int
hk_v4l2_dec_decode_vp9(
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
   struct hk_v4l2_dec_frame_out *out_frame)
{
   if (!pic || !src_data || !src_size ||
       !width || !height || width > 65536u || height > 65536u ||
       compressed_header_offset <= uncompressed_header_offset ||
       tiles_offset <= compressed_header_offset ||
       tiles_offset > src_size)
      return -EINVAL;

   const uint32_t uncomp_hdr_sz =
      compressed_header_offset - uncompressed_header_offset;
   const uint32_t comp_hdr_sz = tiles_offset - compressed_header_offset;
   if (uncomp_hdr_sz > UINT16_MAX || comp_hdr_sz > UINT16_MAX)
      return -EINVAL;

   struct v4l2_ctrl_vp9_frame v_fr;
   memset(&v_fr, 0, sizeof(v_fr));
   v_fr.profile = (uint8_t)pic->profile;
   v_fr.bit_depth = is_10bit ? 10 : 8;
   v_fr.frame_width_minus_1 = width - 1u;
   v_fr.frame_height_minus_1 = height - 1u;
   v_fr.render_width_minus_1 = width - 1u;
   v_fr.render_height_minus_1 = height - 1u;
   v_fr.uncompressed_header_size = (uint16_t)uncomp_hdr_sz;
   v_fr.compressed_header_size = (uint16_t)comp_hdr_sz;
   v_fr.frame_context_idx = pic->frame_context_idx;
   if (pic->reset_frame_context == 2)
      v_fr.reset_frame_context = V4L2_VP9_RESET_FRAME_CTX_SPEC;
   else if (pic->reset_frame_context == 3)
      v_fr.reset_frame_context = V4L2_VP9_RESET_FRAME_CTX_ALL;
   else
      v_fr.reset_frame_context = V4L2_VP9_RESET_FRAME_CTX_NONE;
   v_fr.interpolation_filter = (uint8_t)pic->interpolation_filter;
   v_fr.tile_cols_log2 = pic->tile_cols_log2;
   v_fr.tile_rows_log2 = pic->tile_rows_log2;
   v_fr.quant.base_q_idx = pic->base_q_idx;
   v_fr.quant.delta_q_y_dc = pic->delta_q_y_dc;
   v_fr.quant.delta_q_uv_dc = pic->delta_q_uv_dc;
   v_fr.quant.delta_q_uv_ac = pic->delta_q_uv_ac;

   if (pic->pColorConfig) {
      if (pic->pColorConfig->BitDepth)
         v_fr.bit_depth = pic->pColorConfig->BitDepth;
      if (pic->pColorConfig->subsampling_x)
         v_fr.flags |= V4L2_VP9_FRAME_FLAG_X_SUBSAMPLING;
      if (pic->pColorConfig->subsampling_y)
         v_fr.flags |= V4L2_VP9_FRAME_FLAG_Y_SUBSAMPLING;
      if (pic->pColorConfig->flags.color_range)
         v_fr.flags |= V4L2_VP9_FRAME_FLAG_COLOR_RANGE_FULL_SWING;
   } else {
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_X_SUBSAMPLING |
                    V4L2_VP9_FRAME_FLAG_Y_SUBSAMPLING;
   }

   struct v4l2_ext_control presize = {
      .id = V4L2_CID_STATELESS_VP9_FRAME,
      .ptr = &v_fr,
      .size = sizeof(v_fr),
   };
   int ret = hk_v4l2_dec_configure(sess, caps, V4L2_PIX_FMT_VP9_FRAME, width,
                                   height, is_10bit, max_dpb_slots,
                                   is_10bit ? &presize : NULL);
   if (ret != 0)
      return ret;

   struct v4l2_ctrl_vp9_compressed_hdr v_ch;
   unsigned ref_mode = 0;
   bool have_ch = hk_vp9_parse_compressed_hdr(
      pic, src_data + compressed_header_offset, v_fr.compressed_header_size,
      &v_ch, &ref_mode);
   v_fr.reference_mode = (uint8_t)ref_mode;

   if (pic->pLoopFilter) {
      const StdVideoVP9LoopFilter *lf = pic->pLoopFilter;
      v_fr.lf.level = lf->loop_filter_level;
      v_fr.lf.sharpness = lf->loop_filter_sharpness;
      memcpy(v_fr.lf.ref_deltas, lf->loop_filter_ref_deltas, 4);
      memcpy(v_fr.lf.mode_deltas, lf->loop_filter_mode_deltas, 2);
      if (lf->flags.loop_filter_delta_enabled)
         v_fr.lf.flags |= V4L2_VP9_LOOP_FILTER_FLAG_DELTA_ENABLED;
      if (lf->flags.loop_filter_delta_update)
         v_fr.lf.flags |= V4L2_VP9_LOOP_FILTER_FLAG_DELTA_UPDATE;
   }

   if (pic->pSegmentation) {
      const StdVideoVP9Segmentation *seg = pic->pSegmentation;
      memcpy(v_fr.seg.tree_probs, seg->segmentation_tree_probs, 7);
      memcpy(v_fr.seg.pred_probs, seg->segmentation_pred_prob, 3);
      for (int i = 0; i < 8; i++) {
         v_fr.seg.feature_enabled[i] = seg->FeatureEnabled[i];
         for (int j = 0; j < 4; j++)
            v_fr.seg.feature_data[i][j] = seg->FeatureData[i][j];
      }
      if (pic->flags.segmentation_enabled)
         v_fr.seg.flags |= V4L2_VP9_SEGMENTATION_FLAG_ENABLED;
      if (seg->flags.segmentation_update_map)
         v_fr.seg.flags |= V4L2_VP9_SEGMENTATION_FLAG_UPDATE_MAP;
      if (seg->flags.segmentation_temporal_update)
         v_fr.seg.flags |= V4L2_VP9_SEGMENTATION_FLAG_TEMPORAL_UPDATE;
      if (seg->flags.segmentation_update_data)
         v_fr.seg.flags |= V4L2_VP9_SEGMENTATION_FLAG_UPDATE_DATA;
      if (seg->flags.segmentation_abs_or_delta_update)
         v_fr.seg.flags |= V4L2_VP9_SEGMENTATION_FLAG_ABS_OR_DELTA_UPDATE;
   }

   if (pic->frame_type == STD_VIDEO_VP9_FRAME_TYPE_KEY)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_KEY_FRAME;
   if (pic->flags.show_frame)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_SHOW_FRAME;
   if (pic->flags.error_resilient_mode)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_ERROR_RESILIENT;
   if (pic->flags.intra_only)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_INTRA_ONLY;
   if (pic->flags.allow_high_precision_mv)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_ALLOW_HIGH_PREC_MV;
   if (pic->flags.refresh_frame_context)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_REFRESH_FRAME_CTX;
   if (pic->flags.frame_parallel_decoding_mode)
      v_fr.flags |= V4L2_VP9_FRAME_FLAG_PARALLEL_DEC_MODE;

   v_fr.last_frame_ts = hk_v4l2_dec_dpb_timestamp(sess, ref_name_slots[0]);
   v_fr.golden_frame_ts = hk_v4l2_dec_dpb_timestamp(sess, ref_name_slots[1]);
   v_fr.alt_frame_ts = hk_v4l2_dec_dpb_timestamp(sess, ref_name_slots[2]);

   uint8_t sb = pic->ref_frame_sign_bias_mask;
   if (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_LAST_FRAME))
      v_fr.ref_frame_sign_bias |= V4L2_VP9_SIGN_BIAS_LAST;
   if (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_GOLDEN_FRAME))
      v_fr.ref_frame_sign_bias |= V4L2_VP9_SIGN_BIAS_GOLDEN;
   if (sb & (1u << STD_VIDEO_VP9_REFERENCE_NAME_ALTREF_FRAME))
      v_fr.ref_frame_sign_bias |= V4L2_VP9_SIGN_BIAS_ALT;

   struct v4l2_ext_control ctrls[2];
   unsigned nctrls = 0;
   ctrls[nctrls++] = (struct v4l2_ext_control){
      .id = V4L2_CID_STATELESS_VP9_FRAME,
      .ptr = &v_fr,
      .size = sizeof(v_fr),
   };
   if (caps->has_vp9_compressed_hdr && have_ch) {
      ctrls[nctrls++] = (struct v4l2_ext_control){
         .id = V4L2_CID_STATELESS_VP9_COMPRESSED_HDR,
         .ptr = &v_ch,
         .size = sizeof(v_ch),
      };
   }

   uint32_t ref_mask = hk_dec_build_ref_mask(ref_slots, ref_slot_count);
   ret = hk_v4l2_dec_submit(sess, src_data + uncompressed_header_offset,
                            src_size - uncompressed_header_offset, ctrls,
                            nctrls, ref_mask, setup_slot, out_frame);
   if (ret == 0 && out_frame) {
      const uint32_t sample_bytes = is_10bit ? 2u : 1u;
      out_frame->width = width;
      out_frame->height = height;
      out_frame->y_row_bytes = width * sample_bytes;
      out_frame->y_rows = height;
      out_frame->uv_row_bytes = DIV_ROUND_UP(width, 2u) * 2u * sample_bytes;
      out_frame->uv_rows = DIV_ROUND_UP(height, 2u);
   }
   return ret;
}
