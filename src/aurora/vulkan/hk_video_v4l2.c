/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * V4L2 M2M hardware HEVC encoder backend for Borealis Vulkan Video.
 */

#include "hk_video_v4l2.h"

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

#define HK_V4L2_POLL_TIMEOUT_MS 5000
#define HK_V4L2_DEFAULT_OUT_BUFS 8u
#define HK_V4L2_DEFAULT_CAP_BUFS 4u

/* Matches the Linux apple-ave constant-quality table (quality 0..100 -> QP 48..0). */
static const uint8_t hk_v4l2_cq_qp[101] = {
   48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 47, 47, 47, 46, 46, 46, 45, 45, 44,
   44, 44, 43, 43, 43, 42, 42, 42, 41, 41, 40, 40, 40, 39, 39, 39, 38, 38, 37, 37,
   37, 36, 36, 35, 35, 35, 34, 34, 33, 33, 33, 32, 32, 31, 31, 30, 30, 29, 29, 29,
   28, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23, 22, 22, 21, 21, 20, 20, 19, 18,
   18, 17, 17, 16, 15, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,
    0,
};

uint32_t
hk_v4l2_qp_to_constant_quality(int32_t qp)
{
   if (qp <= 0)
      return 100;
   if (qp >= 48)
      return 0;

   uint32_t best_q = 64;
   int32_t best_err = 100;
   for (uint32_t q = 0; q <= 100; q++) {
      int32_t err = abs((int32_t)hk_v4l2_cq_qp[q] - qp);
      if (err < best_err) {
         best_err = err;
         best_q = q;
      }
   }
   return best_q;
}

uint32_t
hk_v4l2_h265_level_from_std(StdVideoH265LevelIdc std_level)
{
   switch (std_level) {
   case STD_VIDEO_H265_LEVEL_IDC_1_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_1;
   case STD_VIDEO_H265_LEVEL_IDC_2_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_2;
   case STD_VIDEO_H265_LEVEL_IDC_2_1: return V4L2_MPEG_VIDEO_HEVC_LEVEL_2_1;
   case STD_VIDEO_H265_LEVEL_IDC_3_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_3;
   case STD_VIDEO_H265_LEVEL_IDC_3_1: return V4L2_MPEG_VIDEO_HEVC_LEVEL_3_1;
   case STD_VIDEO_H265_LEVEL_IDC_4_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_4;
   case STD_VIDEO_H265_LEVEL_IDC_4_1: return V4L2_MPEG_VIDEO_HEVC_LEVEL_4_1;
   case STD_VIDEO_H265_LEVEL_IDC_5_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_5;
   case STD_VIDEO_H265_LEVEL_IDC_5_1: return V4L2_MPEG_VIDEO_HEVC_LEVEL_5_1;
   case STD_VIDEO_H265_LEVEL_IDC_5_2: return V4L2_MPEG_VIDEO_HEVC_LEVEL_5_2;
   case STD_VIDEO_H265_LEVEL_IDC_6_0: return V4L2_MPEG_VIDEO_HEVC_LEVEL_6;
   case STD_VIDEO_H265_LEVEL_IDC_6_1: return V4L2_MPEG_VIDEO_HEVC_LEVEL_6_1;
   case STD_VIDEO_H265_LEVEL_IDC_6_2: return V4L2_MPEG_VIDEO_HEVC_LEVEL_6_2;
   default:                           return V4L2_MPEG_VIDEO_HEVC_LEVEL_5_1;
   }
}

StdVideoH265LevelIdc
hk_v4l2_h265_level_to_std(uint32_t v4l2_level)
{
   switch (v4l2_level) {
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_1:   return STD_VIDEO_H265_LEVEL_IDC_1_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_2:   return STD_VIDEO_H265_LEVEL_IDC_2_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_2_1: return STD_VIDEO_H265_LEVEL_IDC_2_1;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_3:   return STD_VIDEO_H265_LEVEL_IDC_3_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_3_1: return STD_VIDEO_H265_LEVEL_IDC_3_1;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_4:   return STD_VIDEO_H265_LEVEL_IDC_4_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_4_1: return STD_VIDEO_H265_LEVEL_IDC_4_1;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_5:   return STD_VIDEO_H265_LEVEL_IDC_5_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_5_1: return STD_VIDEO_H265_LEVEL_IDC_5_1;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_5_2: return STD_VIDEO_H265_LEVEL_IDC_5_2;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_6:   return STD_VIDEO_H265_LEVEL_IDC_6_0;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_6_1: return STD_VIDEO_H265_LEVEL_IDC_6_1;
   case V4L2_MPEG_VIDEO_HEVC_LEVEL_6_2: return STD_VIDEO_H265_LEVEL_IDC_6_2;
   default:                             return STD_VIDEO_H265_LEVEL_IDC_5_1;
   }
}

uint32_t
hk_v4l2_h264_level_from_std(StdVideoH264LevelIdc std_level)
{
   switch (std_level) {
   case STD_VIDEO_H264_LEVEL_IDC_1_0: return V4L2_MPEG_VIDEO_H264_LEVEL_1_0;
   case STD_VIDEO_H264_LEVEL_IDC_1_1: return V4L2_MPEG_VIDEO_H264_LEVEL_1_1;
   case STD_VIDEO_H264_LEVEL_IDC_1_2: return V4L2_MPEG_VIDEO_H264_LEVEL_1_2;
   case STD_VIDEO_H264_LEVEL_IDC_1_3: return V4L2_MPEG_VIDEO_H264_LEVEL_1_3;
   case STD_VIDEO_H264_LEVEL_IDC_2_0: return V4L2_MPEG_VIDEO_H264_LEVEL_2_0;
   case STD_VIDEO_H264_LEVEL_IDC_2_1: return V4L2_MPEG_VIDEO_H264_LEVEL_2_1;
   case STD_VIDEO_H264_LEVEL_IDC_2_2: return V4L2_MPEG_VIDEO_H264_LEVEL_2_2;
   case STD_VIDEO_H264_LEVEL_IDC_3_0: return V4L2_MPEG_VIDEO_H264_LEVEL_3_0;
   case STD_VIDEO_H264_LEVEL_IDC_3_1: return V4L2_MPEG_VIDEO_H264_LEVEL_3_1;
   case STD_VIDEO_H264_LEVEL_IDC_3_2: return V4L2_MPEG_VIDEO_H264_LEVEL_3_2;
   case STD_VIDEO_H264_LEVEL_IDC_4_0: return V4L2_MPEG_VIDEO_H264_LEVEL_4_0;
   case STD_VIDEO_H264_LEVEL_IDC_4_1: return V4L2_MPEG_VIDEO_H264_LEVEL_4_1;
   case STD_VIDEO_H264_LEVEL_IDC_4_2: return V4L2_MPEG_VIDEO_H264_LEVEL_4_2;
   case STD_VIDEO_H264_LEVEL_IDC_5_0: return V4L2_MPEG_VIDEO_H264_LEVEL_5_0;
   case STD_VIDEO_H264_LEVEL_IDC_5_1: return V4L2_MPEG_VIDEO_H264_LEVEL_5_1;
   case STD_VIDEO_H264_LEVEL_IDC_5_2: return V4L2_MPEG_VIDEO_H264_LEVEL_5_2;
   case STD_VIDEO_H264_LEVEL_IDC_6_0: return V4L2_MPEG_VIDEO_H264_LEVEL_6_0;
   case STD_VIDEO_H264_LEVEL_IDC_6_1: return V4L2_MPEG_VIDEO_H264_LEVEL_6_1;
   case STD_VIDEO_H264_LEVEL_IDC_6_2: return V4L2_MPEG_VIDEO_H264_LEVEL_6_2;
   default:                           return V4L2_MPEG_VIDEO_H264_LEVEL_5_1;
   }
}

StdVideoH264LevelIdc
hk_v4l2_h264_level_to_std(uint32_t v4l2_level)
{
   switch (v4l2_level) {
   case V4L2_MPEG_VIDEO_H264_LEVEL_1_0: return STD_VIDEO_H264_LEVEL_IDC_1_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_1B:  return STD_VIDEO_H264_LEVEL_IDC_1_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_1_1: return STD_VIDEO_H264_LEVEL_IDC_1_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_1_2: return STD_VIDEO_H264_LEVEL_IDC_1_2;
   case V4L2_MPEG_VIDEO_H264_LEVEL_1_3: return STD_VIDEO_H264_LEVEL_IDC_1_3;
   case V4L2_MPEG_VIDEO_H264_LEVEL_2_0: return STD_VIDEO_H264_LEVEL_IDC_2_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_2_1: return STD_VIDEO_H264_LEVEL_IDC_2_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_2_2: return STD_VIDEO_H264_LEVEL_IDC_2_2;
   case V4L2_MPEG_VIDEO_H264_LEVEL_3_0: return STD_VIDEO_H264_LEVEL_IDC_3_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_3_1: return STD_VIDEO_H264_LEVEL_IDC_3_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_3_2: return STD_VIDEO_H264_LEVEL_IDC_3_2;
   case V4L2_MPEG_VIDEO_H264_LEVEL_4_0: return STD_VIDEO_H264_LEVEL_IDC_4_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_4_1: return STD_VIDEO_H264_LEVEL_IDC_4_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_4_2: return STD_VIDEO_H264_LEVEL_IDC_4_2;
   case V4L2_MPEG_VIDEO_H264_LEVEL_5_0: return STD_VIDEO_H264_LEVEL_IDC_5_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_5_1: return STD_VIDEO_H264_LEVEL_IDC_5_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_5_2: return STD_VIDEO_H264_LEVEL_IDC_5_2;
   case V4L2_MPEG_VIDEO_H264_LEVEL_6_0: return STD_VIDEO_H264_LEVEL_IDC_6_0;
   case V4L2_MPEG_VIDEO_H264_LEVEL_6_1: return STD_VIDEO_H264_LEVEL_IDC_6_1;
   case V4L2_MPEG_VIDEO_H264_LEVEL_6_2: return STD_VIDEO_H264_LEVEL_IDC_6_2;
   default:                             return STD_VIDEO_H264_LEVEL_IDC_5_1;
   }
}

static int
hk_v4l2_sys_open(void *ctx, const char *path, int flags)
{
   (void)ctx;
   return open(path, flags);
}

static int
hk_v4l2_sys_close(void *ctx, int fd)
{
   (void)ctx;
   return close(fd);
}

static int
hk_v4l2_sys_ioctl(void *ctx, int fd, unsigned long request, void *arg)
{
   (void)ctx;
   return ioctl(fd, request, arg);
}

static void *
hk_v4l2_sys_mmap(void *ctx, void *addr, size_t length, int prot, int flags,
                 int fd, off_t offset)
{
   (void)ctx;
   return mmap(addr, length, prot, flags, fd, offset);
}

static int
hk_v4l2_sys_munmap(void *ctx, void *addr, size_t length)
{
   (void)ctx;
   return munmap(addr, length);
}

static int
hk_v4l2_sys_poll(void *ctx, struct pollfd *fds, nfds_t nfds, int timeout_ms)
{
   (void)ctx;
   return poll(fds, nfds, timeout_ms);
}

static int
hk_v4l2_video_node_num(const char *name, unsigned *num_out)
{
   if (strncmp(name, "video", 5) != 0 || !isdigit((unsigned char)name[5]))
      return -1;
   char *end = NULL;
   unsigned long val = strtoul(name + 5, &end, 10);
   if (!end || *end != '\0' || val > 65535)
      return -1;
   *num_out = (unsigned)val;
   return 0;
}

static int
hk_v4l2_cmp_u32(const void *a, const void *b)
{
   uint32_t va = *(const uint32_t *)a;
   uint32_t vb = *(const uint32_t *)b;
   return (va > vb) - (va < vb);
}

static int
hk_v4l2_sys_enum_devices(void *ctx, char paths[][HK_V4L2_PATH_MAX],
                         unsigned max_paths)
{
   (void)ctx;
   DIR *dir = opendir("/dev");
   if (!dir)
      return 0;

   uint32_t nums[HK_V4L2_MAX_DEVICES];
   unsigned count = 0;
   unsigned limit = MIN2(max_paths, (unsigned)ARRAY_SIZE(nums));

   struct dirent *ent;
   while ((ent = readdir(dir)) != NULL && count < limit) {
      unsigned num = 0;
      if (hk_v4l2_video_node_num(ent->d_name, &num) == 0)
         nums[count++] = num;
   }
   closedir(dir);

   if (count > 1)
      qsort(nums, count, sizeof(nums[0]), hk_v4l2_cmp_u32);

   for (unsigned i = 0; i < count; i++)
      snprintf(paths[i], HK_V4L2_PATH_MAX, "/dev/video%u", nums[i]);

   return (int)count;
}

const struct hk_v4l2_ops hk_v4l2_default_ops = {
   .open = hk_v4l2_sys_open,
   .close = hk_v4l2_sys_close,
   .ioctl = hk_v4l2_sys_ioctl,
   .mmap = hk_v4l2_sys_mmap,
   .munmap = hk_v4l2_sys_munmap,
   .poll = hk_v4l2_sys_poll,
   .enum_devices = hk_v4l2_sys_enum_devices,
};

static inline const struct hk_v4l2_ops *
hk_v4l2_get_ops(const struct hk_v4l2_ops *ops)
{
   return ops ? ops : &hk_v4l2_default_ops;
}

static int
hk_v4l2_xioctl(const struct hk_v4l2_ops *ops, int fd, unsigned long req,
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
hk_v4l2_set_ctrl(const struct hk_v4l2_ops *ops, int fd, uint32_t id,
                 int32_t value)
{
   struct v4l2_control ctrl = {
      .id = id,
      .value = value,
   };
   return hk_v4l2_xioctl(ops, fd, VIDIOC_S_CTRL, &ctrl);
}

static bool
hk_v4l2_query_ctrl(const struct hk_v4l2_ops *ops, int fd, uint32_t id,
                   struct v4l2_queryctrl *qctrl)
{
   memset(qctrl, 0, sizeof(*qctrl));
   qctrl->id = id;
   if (hk_v4l2_xioctl(ops, fd, VIDIOC_QUERYCTRL, qctrl) != 0)
      return false;
   if (qctrl->flags & V4L2_CTRL_FLAG_DISABLED)
      return false;
   return true;
}

static bool
hk_v4l2_query_menu(const struct hk_v4l2_ops *ops, int fd, uint32_t id,
                   uint32_t index)
{
   struct v4l2_querymenu qm;
   memset(&qm, 0, sizeof(qm));
   qm.id = id;
   qm.index = index;
   return hk_v4l2_xioctl(ops, fd, VIDIOC_QUERYMENU, &qm) == 0;
}

static bool
hk_v4l2_probe_device(const struct hk_v4l2_ops *ops, const char *path,
                     struct hk_video_encode_caps *caps)
{
   int fd = ops->open(ops->ctx, path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
   if (fd < 0)
      return false;

   struct v4l2_capability vcap;
   memset(&vcap, 0, sizeof(vcap));
   if (hk_v4l2_xioctl(ops, fd, VIDIOC_QUERYCAP, &vcap) != 0) {
      ops->close(ops->ctx, fd);
      return false;
   }

   uint32_t dev_caps = (vcap.capabilities & V4L2_CAP_DEVICE_CAPS)
                          ? vcap.device_caps
                          : vcap.capabilities;
   const uint32_t required_caps =
      V4L2_CAP_VIDEO_M2M_MPLANE | V4L2_CAP_STREAMING;
   if ((dev_caps & required_caps) != required_caps) {
      ops->close(ops->ctx, fd);
      return false;
   }

   /* Verify CAPTURE exposes V4L2_PIX_FMT_HEVC and/or V4L2_PIX_FMT_H264 (rules
    * out decoders, webcams, and auxiliary M2M nodes). */
   bool has_hevc = false;
   bool has_h264 = false;
   for (uint32_t idx = 0; idx < 64; idx++) {
      struct v4l2_fmtdesc fdsc;
      memset(&fdsc, 0, sizeof(fdsc));
      fdsc.index = idx;
      fdsc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      if (hk_v4l2_xioctl(ops, fd, VIDIOC_ENUM_FMT, &fdsc) != 0)
         break;
      if (fdsc.pixelformat == V4L2_PIX_FMT_HEVC)
         has_hevc = true;
      else if (fdsc.pixelformat == V4L2_PIX_FMT_H264)
         has_h264 = true;
   }
   if (!has_hevc) {
      ops->close(ops->ctx, fd);
      return false;
   }

   /* Select HEVC on CAPTURE before enumerating OUTPUT formats because some
    * encoders (including apple-ave) expose 10-bit P010/P010M only while the
    * active capture codec is HEVC. */
   struct v4l2_format cap_fmt;
   memset(&cap_fmt, 0, sizeof(cap_fmt));
   cap_fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   cap_fmt.fmt.pix_mp.width = 1920;
   cap_fmt.fmt.pix_mp.height = 1080;
   cap_fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_HEVC;
   cap_fmt.fmt.pix_mp.num_planes = 1;
   (void)hk_v4l2_xioctl(ops, fd, VIDIOC_S_FMT, &cap_fmt);

   struct hk_video_encode_caps probed;
   memset(&probed, 0, sizeof(probed));
   snprintf(probed.device_path, sizeof(probed.device_path), "%s", path);
   snprintf(probed.driver, sizeof(probed.driver), "%.*s",
            (int)sizeof(vcap.driver), (const char *)vcap.driver);
   snprintf(probed.card, sizeof(probed.card), "%.*s",
            (int)sizeof(vcap.card), (const char *)vcap.card);

   for (uint32_t idx = 0; idx < 64; idx++) {
      struct v4l2_fmtdesc fdsc;
      memset(&fdsc, 0, sizeof(fdsc));
      fdsc.index = idx;
      fdsc.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
      if (hk_v4l2_xioctl(ops, fd, VIDIOC_ENUM_FMT, &fdsc) != 0)
         break;
      switch (fdsc.pixelformat) {
      case V4L2_PIX_FMT_NV12:  probed.has_nv12 = true;  break;
      case V4L2_PIX_FMT_NV12M: probed.has_nv12m = true; break;
      case V4L2_PIX_FMT_P010:  probed.has_p010 = true;  break;
      case V4L2_PIX_FMT_P010M: probed.has_p010m = true; break;
      default: break;
      }
   }

   if (!probed.has_nv12 && !probed.has_nv12m) {
      ops->close(ops->ctx, fd);
      return false;
   }

   /* Frame size bounds */
   probed.min_width = 320;
   probed.min_height = 240;
   probed.max_width = 4096;
   probed.max_height = 4096;
   probed.step_width = 2;
   probed.step_height = 2;

   struct v4l2_frmsizeenum fsize;
   memset(&fsize, 0, sizeof(fsize));
   fsize.index = 0;
   fsize.pixel_format = V4L2_PIX_FMT_HEVC;
   if (hk_v4l2_xioctl(ops, fd, VIDIOC_ENUM_FRAMESIZES, &fsize) == 0) {
      if (fsize.type == V4L2_FRMSIZE_TYPE_STEPWISE ||
          fsize.type == V4L2_FRMSIZE_TYPE_CONTINUOUS) {
         probed.min_width = MAX2(fsize.stepwise.min_width, 16u);
         probed.min_height = MAX2(fsize.stepwise.min_height, 16u);
         probed.max_width = MAX2(fsize.stepwise.max_width, probed.min_width);
         probed.max_height = MAX2(fsize.stepwise.max_height, probed.min_height);
         probed.step_width = MAX2(fsize.stepwise.step_width, 2u);
         probed.step_height = MAX2(fsize.stepwise.step_height, 2u);
      } else if (fsize.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
         uint32_t min_w = fsize.discrete.width, max_w = fsize.discrete.width;
         uint32_t min_h = fsize.discrete.height, max_h = fsize.discrete.height;
         for (uint32_t idx = 1; idx < 64; idx++) {
            memset(&fsize, 0, sizeof(fsize));
            fsize.index = idx;
            fsize.pixel_format = V4L2_PIX_FMT_HEVC;
            if (hk_v4l2_xioctl(ops, fd, VIDIOC_ENUM_FRAMESIZES, &fsize) != 0 ||
                fsize.type != V4L2_FRMSIZE_TYPE_DISCRETE)
               break;
            min_w = MIN2(min_w, fsize.discrete.width);
            max_w = MAX2(max_w, fsize.discrete.width);
            min_h = MIN2(min_h, fsize.discrete.height);
            max_h = MAX2(max_h, fsize.discrete.height);
         }
         probed.min_width = min_w;
         probed.min_height = min_h;
         probed.max_width = max_w;
         probed.max_height = max_h;
      }
   }

   /* Rate-control modes */
   struct v4l2_queryctrl qctrl;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_BITRATE_MODE, &qctrl)) {
      for (int32_t m = qctrl.minimum; m <= qctrl.maximum; m++) {
         if (!hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_BITRATE_MODE,
                                 (uint32_t)m))
            continue;
         if (m == V4L2_MPEG_VIDEO_BITRATE_MODE_VBR)
            probed.has_vbr = true;
         else if (m == V4L2_MPEG_VIDEO_BITRATE_MODE_CBR)
            probed.has_cbr = true;
         else if (m == V4L2_MPEG_VIDEO_BITRATE_MODE_CQ)
            probed.has_cq = true;
      }
   }
   if (!probed.has_vbr && !probed.has_cbr && !probed.has_cq)
      probed.has_cq = true;

   /* Bitrate, GOP, QP, profile, level, and optional controls */
   probed.min_bitrate = 100000;
   probed.max_bitrate = 100000000;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_BITRATE, &qctrl)) {
      if (qctrl.minimum > 0)
         probed.min_bitrate = (uint32_t)qctrl.minimum;
      if (qctrl.maximum > 0)
         probed.max_bitrate = (uint32_t)qctrl.maximum;
   }

   probed.max_peak_bitrate = probed.max_bitrate * 2u;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_BITRATE_PEAK, &qctrl) &&
       qctrl.maximum > 0)
      probed.max_peak_bitrate = (uint32_t)qctrl.maximum;

   probed.min_gop = 1;
   probed.max_gop = 65535;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_GOP_SIZE, &qctrl)) {
      probed.min_gop = (uint32_t)MAX2(qctrl.minimum, 0);
      probed.max_gop = (uint32_t)MAX2(qctrl.maximum, 1);
   }

   probed.min_qp = 0;
   probed.max_qp = 51;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_MIN_QP, &qctrl))
      probed.min_qp = qctrl.minimum;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP, &qctrl))
      probed.max_qp = qctrl.maximum;
   if (probed.max_qp < probed.min_qp) {
      probed.min_qp = 0;
      probed.max_qp = 51;
   }

   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_PROFILE, &qctrl)) {
      if (hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_PROFILE,
                             V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN))
         probed.has_main_profile = true;
      if (hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_PROFILE,
                             V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN_10))
         probed.has_main10_profile = true;
   } else {
      probed.has_main_profile = true;
      probed.has_main10_profile = probed.has_p010 || probed.has_p010m;
   }
   /* Main 10 requires a 10-bit input format as well as the profile control. */
   if (!probed.has_p010 && !probed.has_p010m)
      probed.has_main10_profile = false;
   if (!probed.has_main_profile && !probed.has_main10_profile) {
      ops->close(ops->ctx, fd);
      return false;
   }

   probed.max_level_idc = STD_VIDEO_H265_LEVEL_IDC_5_1;
   if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_LEVEL, &qctrl)) {
      bool found_level = false;
      StdVideoH265LevelIdc highest = STD_VIDEO_H265_LEVEL_IDC_1_0;
      for (int32_t lv = qctrl.minimum; lv <= qctrl.maximum; lv++) {
         if (!hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_LEVEL,
                                 (uint32_t)lv))
            continue;
         StdVideoH265LevelIdc std_lv = hk_v4l2_h265_level_to_std((uint32_t)lv);
         if (!found_level || std_lv > highest) {
            highest = std_lv;
            found_level = true;
         }
      }
      if (found_level)
         probed.max_level_idc = highest;
   }

   probed.has_b_frames_ctrl =
      hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_B_FRAMES, &qctrl);
   probed.has_force_keyframe =
      hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME, &qctrl);
   probed.has_header_mode =
      hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEADER_MODE, &qctrl);
   probed.has_prioritize_speed =
      hk_v4l2_query_ctrl(ops, fd, HK_V4L2_CID_PRIORITIZE_SPEED, &qctrl) &&
      qctrl.type == V4L2_CTRL_TYPE_BOOLEAN;

   /* H.264 encoder capabilities (optional alongside HEVC). */
   if (has_h264) {
      probed.h264_min_width = probed.min_width;
      probed.h264_min_height = probed.min_height;
      probed.h264_max_width = probed.max_width;
      probed.h264_max_height = probed.max_height;
      probed.h264_step_width = probed.step_width;
      probed.h264_step_height = probed.step_height;

      memset(&fsize, 0, sizeof(fsize));
      fsize.index = 0;
      fsize.pixel_format = V4L2_PIX_FMT_H264;
      if (hk_v4l2_xioctl(ops, fd, VIDIOC_ENUM_FRAMESIZES, &fsize) == 0 &&
          (fsize.type == V4L2_FRMSIZE_TYPE_STEPWISE ||
           fsize.type == V4L2_FRMSIZE_TYPE_CONTINUOUS)) {
         probed.h264_min_width = MAX2(fsize.stepwise.min_width, 16u);
         probed.h264_min_height = MAX2(fsize.stepwise.min_height, 16u);
         probed.h264_max_width = MAX2(fsize.stepwise.max_width, probed.h264_min_width);
         probed.h264_max_height = MAX2(fsize.stepwise.max_height, probed.h264_min_height);
         probed.h264_step_width = MAX2(fsize.stepwise.step_width, 2u);
         probed.h264_step_height = MAX2(fsize.stepwise.step_height, 2u);
      }

      if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE, &qctrl)) {
         probed.has_h264_constrained_baseline =
            hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE,
                               V4L2_MPEG_VIDEO_H264_PROFILE_CONSTRAINED_BASELINE);
         probed.has_h264_main =
            hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE,
                               V4L2_MPEG_VIDEO_H264_PROFILE_MAIN);
         probed.has_h264_high =
            hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE,
                               V4L2_MPEG_VIDEO_H264_PROFILE_HIGH);
      } else {
         probed.has_h264_constrained_baseline = true;
         probed.has_h264_main = true;
         probed.has_h264_high = true;
      }

      probed.h264_max_level_idc = STD_VIDEO_H264_LEVEL_IDC_5_1;
      if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_LEVEL, &qctrl)) {
         bool found_level = false;
         StdVideoH264LevelIdc highest = STD_VIDEO_H264_LEVEL_IDC_1_0;
         for (int32_t lv = qctrl.minimum; lv <= qctrl.maximum; lv++) {
            if (!hk_v4l2_query_menu(ops, fd, V4L2_CID_MPEG_VIDEO_H264_LEVEL,
                                    (uint32_t)lv))
               continue;
            StdVideoH264LevelIdc std_lv = hk_v4l2_h264_level_to_std((uint32_t)lv);
            if (!found_level || std_lv > highest) {
               highest = std_lv;
               found_level = true;
            }
         }
         if (found_level)
            probed.h264_max_level_idc = highest;
      }

      probed.h264_min_qp = 0;
      probed.h264_max_qp = 51;
      if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_MIN_QP, &qctrl))
         probed.h264_min_qp = qctrl.minimum;
      if (hk_v4l2_query_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_MAX_QP, &qctrl))
         probed.h264_max_qp = qctrl.maximum;
      if (probed.h264_max_qp < probed.h264_min_qp) {
         probed.h264_min_qp = 0;
         probed.h264_max_qp = 51;
      }

      probed.has_h264 = probed.has_h264_constrained_baseline ||
                        probed.has_h264_main || probed.has_h264_high;
   }

   /* Non-allocating DMABUF capability check via REQBUFS(count = 0). */
   struct v4l2_requestbuffers req;
   memset(&req, 0, sizeof(req));
   req.count = 0;
   req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   req.memory = V4L2_MEMORY_DMABUF;
   if (hk_v4l2_xioctl(ops, fd, VIDIOC_REQBUFS, &req) == 0) {
      probed.supports_dmabuf =
         req.capabilities == 0 ||
         (req.capabilities & V4L2_BUF_CAP_SUPPORTS_DMABUF) != 0;
   }

   ops->close(ops->ctx, fd);

   probed.supported = true;
   *caps = probed;
   return true;
}

bool
hk_video_v4l2_probe(const struct hk_v4l2_ops *ops,
                    struct hk_video_encode_caps *caps)
{
   memset(caps, 0, sizeof(*caps));
   ops = hk_v4l2_get_ops(ops);

   char paths[HK_V4L2_MAX_DEVICES][HK_V4L2_PATH_MAX];
   int n = ops->enum_devices(ops->ctx, paths, HK_V4L2_MAX_DEVICES);
   if (n <= 0)
      return false;

   for (int i = 0; i < n; i++) {
      if (hk_v4l2_probe_device(ops, paths[i], caps))
         return true;
   }

   memset(caps, 0, sizeof(*caps));
   return false;
}

void
hk_v4l2_enc_init(struct hk_v4l2_enc_session *sess,
                 const struct hk_v4l2_ops *ops)
{
   memset(sess, 0, sizeof(*sess));
   sess->ops = hk_v4l2_get_ops(ops);
   sess->fd = -1;
}

static void
hk_v4l2_unmap_bufs(const struct hk_v4l2_ops *ops, struct hk_v4l2_mmap_buf *bufs,
                   uint32_t count)
{
   for (uint32_t i = 0; i < count; i++) {
      for (uint32_t p = 0; p < bufs[i].num_planes; p++) {
         if (bufs[i].ptrs[p] && bufs[i].ptrs[p] != MAP_FAILED) {
            ops->munmap(ops->ctx, bufs[i].ptrs[p], bufs[i].lengths[p]);
            bufs[i].ptrs[p] = NULL;
            bufs[i].lengths[p] = 0;
         }
      }
      bufs[i].num_planes = 0;
   }
}

void
hk_v4l2_enc_reset(struct hk_v4l2_enc_session *sess)
{
   const struct hk_v4l2_ops *ops = hk_v4l2_get_ops(sess->ops);

   if (sess->fd >= 0) {
      if (sess->streaming) {
         enum v4l2_buf_type out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
         enum v4l2_buf_type cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
         (void)hk_v4l2_xioctl(ops, sess->fd, VIDIOC_STREAMOFF, &out_type);
         (void)hk_v4l2_xioctl(ops, sess->fd, VIDIOC_STREAMOFF, &cap_type);
         sess->streaming = false;
      }

      hk_v4l2_unmap_bufs(ops, sess->out_bufs, sess->out_buf_count);
      hk_v4l2_unmap_bufs(ops, sess->cap_bufs, sess->cap_buf_count);

      if (sess->out_buf_count > 0) {
         struct v4l2_requestbuffers req;
         memset(&req, 0, sizeof(req));
         req.count = 0;
         req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
         req.memory = sess->use_dmabuf ? V4L2_MEMORY_DMABUF : V4L2_MEMORY_MMAP;
         (void)hk_v4l2_xioctl(ops, sess->fd, VIDIOC_REQBUFS, &req);
      }
      if (sess->cap_buf_count > 0) {
         struct v4l2_requestbuffers req;
         memset(&req, 0, sizeof(req));
         req.count = 0;
         req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
         req.memory = V4L2_MEMORY_MMAP;
         (void)hk_v4l2_xioctl(ops, sess->fd, VIDIOC_REQBUFS, &req);
      }

      ops->close(ops->ctx, sess->fd);
      sess->fd = -1;
   }

   sess->configured = false;
   sess->streaming = false;
   sess->use_dmabuf = false;
   sess->out_buf_count = 0;
   sess->cap_buf_count = 0;
   sess->next_out_idx = 0;
   sess->next_cap_idx = 0;
   sess->frame_seq = 0;
   memset(&sess->active_cfg, 0, sizeof(sess->active_cfg));
}

void
hk_v4l2_enc_finish(struct hk_v4l2_enc_session *sess)
{
   hk_v4l2_enc_reset(sess);
}

static bool
hk_v4l2_cfg_needs_reinit(const struct hk_v4l2_enc_session *sess,
                         const struct hk_v4l2_enc_config *cfg)
{
   if (!sess->configured || !sess->streaming || sess->fd < 0)
      return true;

   const struct hk_v4l2_enc_config *cur = &sess->active_cfg;
   if (cur->width != cfg->width || cur->height != cfg->height ||
       cur->is_h264 != cfg->is_h264 ||
       cur->is_10bit != cfg->is_10bit ||
       sess->use_dmabuf != cfg->want_dmabuf ||
       cur->profile != cfg->profile || cur->level != cfg->level ||
       cur->bitrate_mode != cfg->bitrate_mode ||
       cur->gop_size != cfg->gop_size || cur->min_qp != cfg->min_qp ||
       cur->max_qp != cfg->max_qp ||
       cur->prioritize_speed != cfg->prioritize_speed)
      return true;

   if (cfg->want_dmabuf) {
      if (cur->dmabuf_strides[0] != cfg->dmabuf_strides[0] ||
          cur->dmabuf_strides[1] != cfg->dmabuf_strides[1])
         return true;
   }

   return false;
}

static void
hk_v4l2_apply_framerate(const struct hk_v4l2_ops *ops, int fd,
                        uint32_t fps_num, uint32_t fps_den)
{
   if (fps_num == 0 || fps_den == 0)
      return;

   struct v4l2_streamparm sp;
   memset(&sp, 0, sizeof(sp));
   sp.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   sp.parm.output.timeperframe.numerator = fps_den;
   sp.parm.output.timeperframe.denominator = fps_num;
   (void)hk_v4l2_xioctl(ops, fd, VIDIOC_S_PARM, &sp);
}

static uint32_t
hk_v4l2_select_bitrate_mode(const struct hk_video_encode_caps *caps,
                            uint32_t requested)
{
   if (requested == V4L2_MPEG_VIDEO_BITRATE_MODE_VBR && caps->has_vbr)
      return V4L2_MPEG_VIDEO_BITRATE_MODE_VBR;
   if (requested == V4L2_MPEG_VIDEO_BITRATE_MODE_CBR && caps->has_cbr)
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CBR;
   if (requested == V4L2_MPEG_VIDEO_BITRATE_MODE_CQ && caps->has_cq)
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CQ;

   if (caps->has_vbr)
      return V4L2_MPEG_VIDEO_BITRATE_MODE_VBR;
   if (caps->has_cbr)
      return V4L2_MPEG_VIDEO_BITRATE_MODE_CBR;
   return V4L2_MPEG_VIDEO_BITRATE_MODE_CQ;
}

static void
hk_v4l2_apply_dynamic_rc(struct hk_v4l2_enc_session *sess,
                         const struct hk_video_encode_caps *caps,
                         const struct hk_v4l2_enc_config *cfg,
                         bool force_all)
{
   const struct hk_v4l2_ops *ops = hk_v4l2_get_ops(sess->ops);
   struct hk_v4l2_enc_config *cur = &sess->active_cfg;

   if (cfg->bitrate_mode == V4L2_MPEG_VIDEO_BITRATE_MODE_CQ) {
      uint32_t cq = MIN2(cfg->constant_quality, 100u);
      if (force_all || cur->constant_quality != cq) {
         (void)hk_v4l2_set_ctrl(ops, sess->fd,
                                V4L2_CID_MPEG_VIDEO_CONSTANT_QUALITY,
                                (int32_t)cq);
         cur->constant_quality = cq;
      }
   } else {
      uint32_t bitrate =
         CLAMP(cfg->bitrate ? cfg->bitrate : 10000000u,
               caps->min_bitrate, caps->max_bitrate);
      if (force_all || cur->bitrate != bitrate) {
         (void)hk_v4l2_set_ctrl(ops, sess->fd, V4L2_CID_MPEG_VIDEO_BITRATE,
                                (int32_t)bitrate);
         cur->bitrate = bitrate;
      }

      if (cfg->bitrate_mode == V4L2_MPEG_VIDEO_BITRATE_MODE_VBR) {
         uint32_t peak = cfg->peak_bitrate;
         if (peak > 0)
            peak = CLAMP(peak, bitrate, caps->max_peak_bitrate);
         if (force_all || cur->peak_bitrate != peak) {
            (void)hk_v4l2_set_ctrl(ops, sess->fd,
                                   V4L2_CID_MPEG_VIDEO_BITRATE_PEAK,
                                   (int32_t)peak);
            cur->peak_bitrate = peak;
         }
      }
   }

   if (force_all || cur->fps_num != cfg->fps_num ||
       cur->fps_den != cfg->fps_den) {
      hk_v4l2_apply_framerate(ops, sess->fd, cfg->fps_num, cfg->fps_den);
      cur->fps_num = cfg->fps_num;
      cur->fps_den = cfg->fps_den;
   }
}

static int
hk_v4l2_mmap_queue(const struct hk_v4l2_ops *ops, int fd,
                   enum v4l2_buf_type type, uint32_t num_planes,
                   uint32_t buf_count, struct hk_v4l2_mmap_buf *bufs)
{
   for (uint32_t i = 0; i < buf_count; i++) {
      struct v4l2_plane planes[HK_V4L2_MAX_PLANES];
      struct v4l2_buffer vbuf;
      memset(planes, 0, sizeof(planes));
      memset(&vbuf, 0, sizeof(vbuf));
      vbuf.type = type;
      vbuf.memory = V4L2_MEMORY_MMAP;
      vbuf.index = i;
      vbuf.length = num_planes;
      vbuf.m.planes = planes;

      int ret = hk_v4l2_xioctl(ops, fd, VIDIOC_QUERYBUF, &vbuf);
      if (ret != 0)
         return ret;

      bufs[i].num_planes = num_planes;
      for (uint32_t p = 0; p < num_planes; p++) {
         void *ptr = ops->mmap(ops->ctx, NULL, planes[p].length,
                               PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                               (off_t)planes[p].m.mem_offset);
         if (ptr == MAP_FAILED)
            return errno ? -errno : -ENOMEM;
         bufs[i].ptrs[p] = (uint8_t *)ptr;
         bufs[i].lengths[p] = planes[p].length;
      }
   }
   return 0;
}

int
hk_v4l2_enc_configure(struct hk_v4l2_enc_session *sess,
                      const struct hk_video_encode_caps *caps,
                      const struct hk_v4l2_enc_config *in_cfg)
{
   if (!caps || !caps->supported || !in_cfg || in_cfg->width == 0 ||
       in_cfg->height == 0)
      return -EINVAL;

   struct hk_v4l2_enc_config cfg = *in_cfg;
   cfg.bitrate_mode = hk_v4l2_select_bitrate_mode(caps, cfg.bitrate_mode);
   if (cfg.is_h264) {
      if (!caps->has_h264 || cfg.is_10bit)
         return -ENOTSUP;
   } else if (cfg.is_10bit && !caps->has_main10_profile) {
      return -ENOTSUP;
   }
   if (cfg.want_dmabuf && !caps->supports_dmabuf)
      return -ENOTSUP;

   const uint32_t max_v4l2_level = cfg.is_h264
      ? hk_v4l2_h264_level_from_std(caps->h264_max_level_idc)
      : hk_v4l2_h265_level_from_std(caps->max_level_idc);
   if (cfg.level > max_v4l2_level)
      cfg.level = max_v4l2_level;

   if (!hk_v4l2_cfg_needs_reinit(sess, &cfg)) {
      hk_v4l2_apply_dynamic_rc(sess, caps, &cfg, false);
      return 0;
   }

   hk_v4l2_enc_reset(sess);

   const struct hk_v4l2_ops *ops = hk_v4l2_get_ops(sess->ops);
   int fd = ops->open(ops->ctx, caps->device_path,
                      O_RDWR | O_NONBLOCK | O_CLOEXEC);
   if (fd < 0)
      return errno ? -errno : -ENODEV;
   sess->fd = fd;

   /* 1. Configure CAPTURE (H.264/HEVC bitstream) first so driver updates codec state. */
   const uint32_t cap_pixfmt =
      cfg.is_h264 ? V4L2_PIX_FMT_H264 : V4L2_PIX_FMT_HEVC;
   struct v4l2_format cap_fmt;
   memset(&cap_fmt, 0, sizeof(cap_fmt));
   cap_fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   cap_fmt.fmt.pix_mp.width = cfg.width;
   cap_fmt.fmt.pix_mp.height = cfg.height;
   cap_fmt.fmt.pix_mp.pixelformat = cap_pixfmt;
   cap_fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
   cap_fmt.fmt.pix_mp.num_planes = 1;

   int ret = hk_v4l2_xioctl(ops, fd, VIDIOC_S_FMT, &cap_fmt);
   if (ret != 0)
      goto fail;
   if (cap_fmt.fmt.pix_mp.pixelformat != cap_pixfmt) {
      ret = -ENOTSUP;
      goto fail;
   }
   sess->cap_sizeimage = cap_fmt.fmt.pix_mp.plane_fmt[0].sizeimage;

   /* 2. Configure OUTPUT (NV12M/NV12 or P010M/P010).
    * Zero-copy DMABUF prefers 2-plane M formats so Y and UV planes can carry
    * independent 64-byte-aligned offsets and strides. */
   uint32_t out_pixfmt = 0;
   uint32_t out_planes = 1;
   if (cfg.is_10bit) {
      if (caps->has_p010m) {
         out_pixfmt = V4L2_PIX_FMT_P010M;
         out_planes = 2;
      } else if (caps->has_p010 && !cfg.want_dmabuf) {
         out_pixfmt = V4L2_PIX_FMT_P010;
         out_planes = 1;
      } else {
         ret = -ENOTSUP;
         goto fail;
      }
   } else {
      if (caps->has_nv12m) {
         out_pixfmt = V4L2_PIX_FMT_NV12M;
         out_planes = 2;
      } else if (caps->has_nv12 && !cfg.want_dmabuf) {
         out_pixfmt = V4L2_PIX_FMT_NV12;
         out_planes = 1;
      } else {
         ret = -ENOTSUP;
         goto fail;
      }
   }

   struct v4l2_format out_fmt;
   memset(&out_fmt, 0, sizeof(out_fmt));
   out_fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   out_fmt.fmt.pix_mp.width = cfg.width;
   out_fmt.fmt.pix_mp.height = cfg.height;
   out_fmt.fmt.pix_mp.pixelformat = out_pixfmt;
   out_fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
   out_fmt.fmt.pix_mp.num_planes = out_planes;
   if (cfg.want_dmabuf) {
      for (uint32_t p = 0; p < out_planes; p++)
         out_fmt.fmt.pix_mp.plane_fmt[p].bytesperline = cfg.dmabuf_strides[p];
   }

   ret = hk_v4l2_xioctl(ops, fd, VIDIOC_S_FMT, &out_fmt);
   if (ret != 0)
      goto fail;
   if (out_fmt.fmt.pix_mp.pixelformat != out_pixfmt ||
       out_fmt.fmt.pix_mp.num_planes != out_planes ||
       out_fmt.fmt.pix_mp.width != cfg.width ||
       out_fmt.fmt.pix_mp.height != cfg.height) {
      ret = -ENOTSUP;
      goto fail;
   }

   sess->out_pixfmt = out_pixfmt;
   sess->out_num_planes = out_planes;
   for (uint32_t p = 0; p < out_planes; p++) {
      sess->out_strides[p] = out_fmt.fmt.pix_mp.plane_fmt[p].bytesperline;
      sess->out_sizeimage[p] = out_fmt.fmt.pix_mp.plane_fmt[p].sizeimage;
      if (cfg.want_dmabuf && cfg.dmabuf_strides[p] != 0 &&
          sess->out_strides[p] != cfg.dmabuf_strides[p]) {
         /* Driver adjusted stride away from the DMABUF layout: fall back to
          * staging copy cleanly. */
         ret = -ENOTSUP;
         goto fail;
      }
   }

   /* 3. Set static codec and rate-control parameters before REQBUFS/STREAMON. */
   if (caps->has_b_frames_ctrl) {
      /* Force 0 B-frames for 1-in-1-out low-delay Vulkan Video Encode
       * (apple-ave defaults to 3 B-frames otherwise). */
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_B_FRAMES, 0);
   }
   if (caps->has_header_mode) {
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEADER_MODE,
                             V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME);
   }
   if (cfg.is_h264) {
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_PROFILE,
                             (int32_t)cfg.profile);
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_LEVEL,
                             (int32_t)cfg.level);
   } else {
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_PROFILE,
                             (int32_t)cfg.profile);
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_LEVEL,
                             (int32_t)cfg.level);
   }
   (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_BITRATE_MODE,
                          (int32_t)cfg.bitrate_mode);

   uint32_t gop = cfg.gop_size;
   if (gop > 0)
      gop = CLAMP(gop, MAX2(caps->min_gop, 1u), caps->max_gop);
   (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_GOP_SIZE, (int32_t)gop);

   const int32_t qp_min_bound = cfg.is_h264 ? caps->h264_min_qp : caps->min_qp;
   const int32_t qp_max_bound = cfg.is_h264 ? caps->h264_max_qp : caps->max_qp;
   int32_t min_qp = CLAMP(cfg.min_qp, qp_min_bound, qp_max_bound);
   int32_t max_qp = CLAMP(cfg.max_qp, min_qp, qp_max_bound);
   if (cfg.is_h264) {
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_MIN_QP, min_qp);
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_H264_MAX_QP, max_qp);
   } else {
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_MIN_QP, min_qp);
      (void)hk_v4l2_set_ctrl(ops, fd, V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP, max_qp);
   }

   if (caps->has_prioritize_speed) {
      (void)hk_v4l2_set_ctrl(ops, fd, HK_V4L2_CID_PRIORITIZE_SPEED,
                             cfg.prioritize_speed ? 1 : 0);
   }

   sess->active_cfg = cfg;
   hk_v4l2_apply_dynamic_rc(sess, caps, &cfg, true);

   /* 4. Allocate OUTPUT and CAPTURE buffer queues (honoring driver minimums). */
   struct v4l2_requestbuffers out_req;
   memset(&out_req, 0, sizeof(out_req));
   out_req.count = HK_V4L2_DEFAULT_OUT_BUFS;
   out_req.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   out_req.memory = cfg.want_dmabuf ? V4L2_MEMORY_DMABUF : V4L2_MEMORY_MMAP;
   ret = hk_v4l2_xioctl(ops, fd, VIDIOC_REQBUFS, &out_req);
   if (ret != 0) {
      if (cfg.want_dmabuf && (ret == -EINVAL || ret == -EOPNOTSUPP))
         ret = -ENOTSUP;
      goto fail;
   }
   if (out_req.count == 0 || out_req.count > HK_V4L2_MAX_BUFS) {
      ret = -ENOMEM;
      goto fail;
   }
   sess->use_dmabuf = cfg.want_dmabuf;
   sess->out_buf_count = out_req.count;

   if (!cfg.want_dmabuf) {
      ret = hk_v4l2_mmap_queue(ops, fd, V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
                               out_planes, sess->out_buf_count, sess->out_bufs);
      if (ret != 0)
         goto fail;
   }

   struct v4l2_requestbuffers cap_req;
   memset(&cap_req, 0, sizeof(cap_req));
   cap_req.count = HK_V4L2_DEFAULT_CAP_BUFS;
   cap_req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   cap_req.memory = V4L2_MEMORY_MMAP;
   ret = hk_v4l2_xioctl(ops, fd, VIDIOC_REQBUFS, &cap_req);
   if (ret != 0)
      goto fail;
   if (cap_req.count == 0 || cap_req.count > HK_V4L2_MAX_BUFS) {
      ret = -ENOMEM;
      goto fail;
   }
   sess->cap_buf_count = cap_req.count;

   ret = hk_v4l2_mmap_queue(ops, fd, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                            1, sess->cap_buf_count, sess->cap_bufs);
   if (ret != 0)
      goto fail;

   /* 5. Start streaming on both queues. */
   enum v4l2_buf_type out_type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   enum v4l2_buf_type cap_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   ret = hk_v4l2_xioctl(ops, fd, VIDIOC_STREAMON, &out_type);
   if (ret != 0)
      goto fail;
   ret = hk_v4l2_xioctl(ops, fd, VIDIOC_STREAMON, &cap_type);
   if (ret != 0) {
      (void)hk_v4l2_xioctl(ops, fd, VIDIOC_STREAMOFF, &out_type);
      goto fail;
   }

   sess->streaming = true;
   sess->configured = true;
   sess->next_out_idx = 0;
   sess->next_cap_idx = 0;
   sess->frame_seq = 0;
   return 0;

fail:
   hk_v4l2_enc_reset(sess);
   return ret;
}

static int
hk_v4l2_enc_run_one_frame(struct hk_v4l2_enc_session *sess,
                          const struct hk_video_encode_caps *caps,
                          struct v4l2_buffer *out_buf,
                          bool force_keyframe,
                          uint8_t *dst_bitstream,
                          size_t dst_capacity,
                          struct hk_v4l2_encode_result *out_res)
{
   const struct hk_v4l2_ops *ops = hk_v4l2_get_ops(sess->ops);
   memset(out_res, 0, sizeof(*out_res));

   /* Frame 0 starts on an IDR automatically; only request FORCE_KEY_FRAME on
    * subsequent frames to avoid unnecessary ioctls on layouts without dyn_rc. */
   if (force_keyframe && sess->frame_seq > 0 && caps->has_force_keyframe) {
      int kret = hk_v4l2_set_ctrl(ops, sess->fd,
                                  V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME, 1);
      if (kret != 0 && kret != -EOPNOTSUPP && kret != -EINVAL) {
         mesa_logw_once("Borealis video: FORCE_KEY_FRAME failed (%d)", kret);
      } else if (kret == -EOPNOTSUPP) {
         mesa_logw_once("Borealis video: encoder firmware does not support "
                        "dynamic FORCE_KEY_FRAME (-EOPNOTSUPP); continuing");
      }
   }

   uint32_t cap_idx = sess->next_cap_idx;
   sess->next_cap_idx = (sess->next_cap_idx + 1) % sess->cap_buf_count;

   struct v4l2_plane cap_plane;
   struct v4l2_buffer cap_buf;
   memset(&cap_plane, 0, sizeof(cap_plane));
   memset(&cap_buf, 0, sizeof(cap_buf));
   cap_buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
   cap_buf.memory = V4L2_MEMORY_MMAP;
   cap_buf.index = cap_idx;
   cap_buf.length = 1;
   cap_buf.m.planes = &cap_plane;

   int ret = hk_v4l2_xioctl(ops, sess->fd, VIDIOC_QBUF, &cap_buf);
   if (ret != 0)
      return ret;

   out_buf->timestamp.tv_sec = (time_t)(sess->frame_seq / 1000000ull);
   out_buf->timestamp.tv_usec = (suseconds_t)(sess->frame_seq % 1000000ull);
   sess->frame_seq++;

   ret = hk_v4l2_xioctl(ops, sess->fd, VIDIOC_QBUF, out_buf);
   if (ret != 0)
      return ret;

   bool got_cap = false;
   bool got_out = false;
   uint32_t dq_cap_idx = cap_idx;
   uint32_t dq_cap_offset = 0;
   uint32_t dq_cap_bytes = 0;
   bool dq_keyframe = false;

   while (!got_cap || !got_out) {
      struct pollfd pfd = {
         .fd = sess->fd,
         .events = (short)((got_cap ? 0 : POLLIN) | (got_out ? 0 : POLLOUT)),
      };
      int pret;
      do {
         errno = 0;
         pret = ops->poll(ops->ctx, &pfd, 1, HK_V4L2_POLL_TIMEOUT_MS);
      } while (pret < 0 && errno == EINTR);

      if (pret < 0)
         return errno ? -errno : -EIO;
      if (pret == 0)
         return -ETIMEDOUT;
      if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))
         return -EIO;

      if (!got_out && (pfd.revents & (POLLOUT | POLLIN))) {
         struct v4l2_plane dq_planes[HK_V4L2_MAX_PLANES];
         struct v4l2_buffer dq;
         memset(dq_planes, 0, sizeof(dq_planes));
         memset(&dq, 0, sizeof(dq));
         dq.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
         dq.memory = out_buf->memory;
         dq.length = sess->out_num_planes;
         dq.m.planes = dq_planes;

         int dret = hk_v4l2_xioctl(ops, sess->fd, VIDIOC_DQBUF, &dq);
         if (dret == 0)
            got_out = true;
         else if (dret != -EAGAIN)
            return dret;
      }

      if (!got_cap && (pfd.revents & POLLIN)) {
         struct v4l2_plane dq_plane;
         struct v4l2_buffer dq;
         memset(&dq_plane, 0, sizeof(dq_plane));
         memset(&dq, 0, sizeof(dq));
         dq.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
         dq.memory = V4L2_MEMORY_MMAP;
         dq.length = 1;
         dq.m.planes = &dq_plane;

         int dret = hk_v4l2_xioctl(ops, sess->fd, VIDIOC_DQBUF, &dq);
         if (dret == 0) {
            if (dq.index >= sess->cap_buf_count)
               return -EIO;
            got_cap = true;
            dq_cap_idx = dq.index;
            dq_cap_offset = dq_plane.data_offset;
            dq_cap_bytes =
               dq_plane.bytesused > dq_plane.data_offset
                  ? dq_plane.bytesused - dq_plane.data_offset
                  : 0;
            dq_keyframe = (dq.flags & V4L2_BUF_FLAG_KEYFRAME) != 0;
         } else if (dret != -EAGAIN) {
            return dret;
         }
      }
   }

   const struct hk_v4l2_mmap_buf *cbuf = &sess->cap_bufs[dq_cap_idx];
   if (!cbuf->ptrs[0] ||
       (uint64_t)dq_cap_offset + dq_cap_bytes > cbuf->lengths[0])
      return -EIO;

   out_res->keyframe = dq_keyframe;
   if (dq_cap_bytes > dst_capacity) {
      out_res->insufficient_buffer = true;
      out_res->bytes_written = 0;
      return 0;
   }

   if (dq_cap_bytes > 0 && dst_bitstream)
      memcpy(dst_bitstream, cbuf->ptrs[0] + dq_cap_offset, dq_cap_bytes);
   out_res->bytes_written = dq_cap_bytes;
   return 0;
}

int
hk_v4l2_enc_encode_dmabuf(struct hk_v4l2_enc_session *sess,
                          const struct hk_video_encode_caps *caps,
                          const struct hk_v4l2_dmabuf_frame *frame,
                          bool force_keyframe,
                          uint8_t *dst_bitstream,
                          size_t dst_capacity,
                          struct hk_v4l2_encode_result *out_res)
{
   if (!sess->configured || !sess->streaming || !sess->use_dmabuf || !frame ||
       frame->num_planes != sess->out_num_planes)
      return -EINVAL;

   uint32_t out_idx = sess->next_out_idx;
   sess->next_out_idx = (sess->next_out_idx + 1) % sess->out_buf_count;

   struct v4l2_plane out_planes[HK_V4L2_MAX_PLANES];
   struct v4l2_buffer out_buf;
   memset(out_planes, 0, sizeof(out_planes));
   memset(&out_buf, 0, sizeof(out_buf));

   const uint32_t ch = align(sess->active_cfg.height, HK_V4L2_CODED_ALIGN);
   for (uint32_t p = 0; p < frame->num_planes; p++) {
      uint32_t plane_rows = p == 0 ? ch : ch / 2u;
      uint64_t required = (uint64_t)sess->out_strides[p] * plane_rows;
      if (sess->out_sizeimage[p] > required)
         required = sess->out_sizeimage[p];
      if (required > UINT32_MAX ||
          (uint64_t)frame->offsets[p] + required > frame->lengths[p] ||
          (uint64_t)frame->offsets[p] + required > UINT32_MAX)
         return -EINVAL;

      out_planes[p].m.fd = frame->fds[p];
      out_planes[p].data_offset = frame->offsets[p];
      out_planes[p].bytesused = (uint32_t)((uint64_t)frame->offsets[p] + required);
      out_planes[p].length = frame->lengths[p];
   }

   out_buf.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   out_buf.memory = V4L2_MEMORY_DMABUF;
   out_buf.index = out_idx;
   out_buf.length = frame->num_planes;
   out_buf.m.planes = out_planes;

   int ret = hk_v4l2_enc_run_one_frame(sess, caps, &out_buf, force_keyframe,
                                       dst_bitstream, dst_capacity, out_res);
   if (ret != 0)
      hk_v4l2_enc_reset(sess);
   return ret;
}

static void
hk_v4l2_copy_rows(uint8_t *dst, uint32_t dst_stride, uint32_t dst_cap,
                  const struct hk_v4l2_linear_plane *src)
{
   uint32_t copy_w = MIN2(src->row_bytes, dst_stride);
   for (uint32_t y = 0; y < src->rows; y++) {
      uint64_t off = (uint64_t)y * dst_stride;
      if (off + copy_w > dst_cap)
         break;
      memcpy(dst + off, src->data + (uint64_t)y * src->stride, copy_w);
   }
}

int
hk_v4l2_enc_encode_mmap(struct hk_v4l2_enc_session *sess,
                        const struct hk_video_encode_caps *caps,
                        const struct hk_v4l2_linear_plane *y_plane,
                        const struct hk_v4l2_linear_plane *uv_plane,
                        bool force_keyframe,
                        uint8_t *dst_bitstream,
                        size_t dst_capacity,
                        struct hk_v4l2_encode_result *out_res)
{
   if (!sess->configured || !sess->streaming || sess->use_dmabuf ||
       !y_plane || !uv_plane || !y_plane->data || !uv_plane->data)
      return -EINVAL;

   uint32_t out_idx = sess->next_out_idx;
   sess->next_out_idx = (sess->next_out_idx + 1) % sess->out_buf_count;
   struct hk_v4l2_mmap_buf *mbuf = &sess->out_bufs[out_idx];

   struct v4l2_plane out_planes[HK_V4L2_MAX_PLANES];
   struct v4l2_buffer out_buf;
   memset(out_planes, 0, sizeof(out_planes));
   memset(&out_buf, 0, sizeof(out_buf));

   if (sess->out_num_planes == 2) {
      if (!mbuf->ptrs[0] || !mbuf->ptrs[1])
         return -EIO;
      hk_v4l2_copy_rows(mbuf->ptrs[0], sess->out_strides[0], mbuf->lengths[0],
                        y_plane);
      hk_v4l2_copy_rows(mbuf->ptrs[1], sess->out_strides[1], mbuf->lengths[1],
                        uv_plane);
      for (uint32_t p = 0; p < 2; p++) {
         out_planes[p].data_offset = 0;
         out_planes[p].bytesused =
            MIN2(sess->out_sizeimage[p], mbuf->lengths[p]);
         out_planes[p].length = mbuf->lengths[p];
      }
   } else {
      if (!mbuf->ptrs[0])
         return -EIO;
      uint32_t y_stride = sess->out_strides[0];
      /* Single-plane NV12/P010 places UV immediately after visible height
       * rows (y_stride * height), matching apple-ave's ave_sess_input(). */
      uint64_t uv_off = (uint64_t)y_stride * sess->active_cfg.height;
      hk_v4l2_copy_rows(mbuf->ptrs[0], y_stride, mbuf->lengths[0], y_plane);
      if (uv_off < mbuf->lengths[0]) {
         hk_v4l2_copy_rows(mbuf->ptrs[0] + uv_off, y_stride,
                           (uint32_t)(mbuf->lengths[0] - uv_off), uv_plane);
      }
      out_planes[0].data_offset = 0;
      out_planes[0].bytesused = MIN2(sess->out_sizeimage[0], mbuf->lengths[0]);
      out_planes[0].length = mbuf->lengths[0];
   }

   out_buf.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
   out_buf.memory = V4L2_MEMORY_MMAP;
   out_buf.index = out_idx;
   out_buf.length = sess->out_num_planes;
   out_buf.m.planes = out_planes;

   int ret = hk_v4l2_enc_run_one_frame(sess, caps, &out_buf, force_keyframe,
                                       dst_bitstream, dst_capacity, out_res);
   if (ret != 0)
      hk_v4l2_enc_reset(sess);
   return ret;
}
