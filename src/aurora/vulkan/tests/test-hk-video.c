/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Borealis Vulkan Video HEVC hardware encoding backed by
 * Linux V4L2 M2M encoders (such as Apple AVE):
 * 1. Dynamic /dev/video* probing, fail-closed behavior, and queue family
 *    properties (VIDEO_ENCODE + OWNERSHIP_TRANSFER + QUERY_RESULT_STATUS).
 * 2. H.265 profile validation, video capabilities, format enumeration, quality
 *    levels, and Annex-B VPS/SPS/PPS session parameter encoding.
 * 3. V4L2 control mapping (B_FRAMES=0, HEADER_MODE, rate-control modes, QP->CQ
 *    curve, dynamic bitrate update without stream restart, graceful
 *    -EOPNOTSUPP on FORCE_KEY_FRAME, and 1-plane NV12 UV stride layout).
 * 4. End-to-end command recording, linear + GPU-tiled detile fallback
 *    execution, VK_KHR_video_maintenance1 inline queries, insufficient buffer
 *    range reporting, and query pool CPU/GPU copy results.
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "aurora/layout/layout.h"
#include "aurora/vulkan/hk_buffer.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_device_memory.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_image.h"
#include "aurora/vulkan/hk_image_view.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_query_pool.h"
#include "aurora/vulkan/hk_video.h"
#include "aurora/vulkan/hk_video_v4l2.h"

#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_video.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* -------------------------------------------------------------------------
 * Mock Linux V4L2 M2M device & session state machine
 * ------------------------------------------------------------------------- */

#define MOCK_MAX_DEVS      8
#define MOCK_MAX_FDS       8
#define MOCK_MAX_BUFS      16
#define MOCK_CAP_BUF_SIZE  4096u
#define MOCK_OUT_BUF_SIZE  (256u * 1024u)

struct mock_v4l2_node {
   char path[HK_V4L2_PATH_MAX];
   char driver[32];
   char card[32];
   uint32_t device_caps;

   uint32_t out_fmts[8];
   uint32_t out_fmt_count;
   uint32_t cap_fmts[8];
   uint32_t cap_fmt_count;

   uint32_t min_w, max_w, step_w;
   uint32_t min_h, max_h, step_h;

   bool has_main_profile;
   bool has_main10_profile;
   uint32_t max_v4l2_level;

   bool has_vbr;
   bool has_cbr;
   bool has_cq;
   bool has_b_frames_ctrl;
   bool has_force_keyframe_ctrl;
   bool force_keyframe_eopnotsupp;
   bool has_header_mode_ctrl;
   bool has_prioritize_speed_ctrl;
   bool supports_dmabuf;
};

struct mock_v4l2_open_fd {
   bool in_use;
   const struct mock_v4l2_node *node;

   uint32_t width, height;
   uint32_t out_pixfmt;
   uint32_t out_num_planes;
   uint32_t out_strides[2];
   uint32_t out_sizeimage[2];
   uint32_t cap_sizeimage;

   uint32_t out_buf_count;
   uint32_t cap_buf_count;
   uint8_t *out_mem[MOCK_MAX_BUFS][2];
   uint8_t *cap_mem[MOCK_MAX_BUFS];

   bool out_streaming;
   bool cap_streaming;
   bool cap_ready;
   uint32_t ready_cap_idx;
   uint32_t ready_out_idx;
   uint32_t ready_bytesused;
   uint32_t ready_flags;
   bool pending_keyframe;
   uint32_t frame_num;
};

struct mock_v4l2_env {
   struct mock_v4l2_node nodes[MOCK_MAX_DEVS];
   unsigned node_count;
   struct mock_v4l2_open_fd fds[MOCK_MAX_FDS];

   /* Telemetry asserted by unit tests */
   uint32_t streamon_count;
   uint32_t streamoff_count;
   uint32_t qbuf_out_count;
   uint32_t force_keyframe_calls;
   uint32_t force_keyframe_eopnotsupp_hits;

   int32_t last_b_frames;
   int32_t last_header_mode;
   int32_t last_bitrate_mode;
   int32_t last_bitrate;
   int32_t last_peak_bitrate;
   int32_t last_cq;
   int32_t last_gop_size;
   int32_t last_min_qp;
   int32_t last_max_qp;
   int32_t last_profile;
   int32_t last_level;
   int32_t last_prioritize_speed;
   bool saw_b_frames_ctrl;
   bool saw_header_mode_ctrl;
   bool saw_prioritize_speed_ctrl;

   /* Checksums of last submitted Y and UV rows */
   uint32_t last_y_sum;
   uint32_t last_uv_sum;
   uint32_t last_out_pixfmt;
};

static struct mock_v4l2_open_fd *
mock_get_fd(struct mock_v4l2_env *env, int fd)
{
   int idx = fd - 100;
   if (idx < 0 || idx >= MOCK_MAX_FDS || !env->fds[idx].in_use)
      return NULL;
   return &env->fds[idx];
}

static void
mock_free_fd_bufs(struct mock_v4l2_open_fd *f)
{
   for (unsigned i = 0; i < MOCK_MAX_BUFS; i++) {
      for (unsigned p = 0; p < 2; p++) {
         free(f->out_mem[i][p]);
         f->out_mem[i][p] = NULL;
      }
      free(f->cap_mem[i]);
      f->cap_mem[i] = NULL;
   }
   f->out_buf_count = 0;
   f->cap_buf_count = 0;
}

static int
mock_enum_devices(void *ctx, char paths[][HK_V4L2_PATH_MAX], unsigned max_paths)
{
   struct mock_v4l2_env *env = ctx;
   unsigned n = MIN2(env->node_count, max_paths);
   for (unsigned i = 0; i < n; i++)
      snprintf(paths[i], HK_V4L2_PATH_MAX, "%s", env->nodes[i].path);
   return (int)n;
}

static int
mock_open(void *ctx, const char *path, int flags)
{
   (void)flags;
   struct mock_v4l2_env *env = ctx;
   const struct mock_v4l2_node *found = NULL;
   for (unsigned i = 0; i < env->node_count; i++) {
      if (strcmp(env->nodes[i].path, path) == 0) {
         found = &env->nodes[i];
         break;
      }
   }
   if (!found) {
      errno = ENOENT;
      return -1;
   }
   for (unsigned i = 0; i < MOCK_MAX_FDS; i++) {
      if (!env->fds[i].in_use) {
         memset(&env->fds[i], 0, sizeof(env->fds[i]));
         env->fds[i].in_use = true;
         env->fds[i].node = found;
         env->fds[i].width = 320;
         env->fds[i].height = 240;
         return 100 + (int)i;
      }
   }
   errno = EMFILE;
   return -1;
}

static int
mock_close(void *ctx, int fd)
{
   struct mock_v4l2_env *env = ctx;
   struct mock_v4l2_open_fd *f = mock_get_fd(env, fd);
   if (!f) {
      errno = EBADF;
      return -1;
   }
   mock_free_fd_bufs(f);
   f->in_use = false;
   return 0;
}

static uint32_t
mock_sum_plane(const uint8_t *base, uint32_t stride, uint32_t row_bytes,
               uint32_t rows)
{
   uint32_t sum = 0;
   for (uint32_t y = 0; y < rows; y++) {
      const uint8_t *row = base + (size_t)y * stride;
      for (uint32_t x = 0; x < row_bytes; x++)
         sum += row[x];
   }
   return sum;
}

/* Emit deterministic Annex-B HEVC NAL payload embedding frame_num + sums. */
static uint32_t
mock_emit_bitstream(uint8_t *dst, uint32_t cap, bool keyframe,
                    uint32_t frame_num, uint32_t y_sum, uint32_t uv_sum)
{
   uint32_t pos = 0;
   if (keyframe) {
      static const uint8_t hdr[] = {
         0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, /* VPS */
         0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01, /* SPS */
         0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xc0, 0xf2, /* PPS */
         0x00, 0x00, 0x00, 0x01, 0x26, 0x01,             /* IDR_W_RADL */
      };
      if (pos + sizeof(hdr) <= cap) {
         memcpy(dst + pos, hdr, sizeof(hdr));
         pos += sizeof(hdr);
      }
   } else {
      static const uint8_t hdr[] = {
         0x00, 0x00, 0x00, 0x01, 0x02, 0x01,             /* TRAIL_R */
      };
      if (pos + sizeof(hdr) <= cap) {
         memcpy(dst + pos, hdr, sizeof(hdr));
         pos += sizeof(hdr);
      }
   }

   uint32_t meta[3] = { frame_num, y_sum, uv_sum };
   if (pos + sizeof(meta) <= cap) {
      memcpy(dst + pos, meta, sizeof(meta));
      pos += sizeof(meta);
   }
   return pos;
}

/* Cookie encoding for mmap offsets: bit 30 = capture, bits 24..27 = buf idx,
 * bit 20 = plane index. */
static uint32_t
mock_mmap_cookie(bool is_cap, uint32_t idx, uint32_t plane)
{
   return ((uint32_t)is_cap << 30) | (idx << 24) | (plane << 20);
}

static int
mock_ioctl(void *ctx, int fd, unsigned long req, void *arg)
{
   struct mock_v4l2_env *env = ctx;
   struct mock_v4l2_open_fd *f = mock_get_fd(env, fd);
   if (!f) {
      errno = EBADF;
      return -1;
   }
   const struct mock_v4l2_node *n = f->node;

   switch (req) {
   case VIDIOC_QUERYCAP: {
      struct v4l2_capability *cap = arg;
      memset(cap, 0, sizeof(*cap));
      snprintf((char *)cap->driver, sizeof(cap->driver), "%s", n->driver);
      snprintf((char *)cap->card, sizeof(cap->card), "%s", n->card);
      cap->capabilities = n->device_caps | V4L2_CAP_DEVICE_CAPS;
      cap->device_caps = n->device_caps;
      return 0;
   }

   case VIDIOC_ENUM_FMT: {
      struct v4l2_fmtdesc *desc = arg;
      if (desc->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         if (desc->index >= n->cap_fmt_count) {
            errno = EINVAL;
            return -1;
         }
         desc->pixelformat = n->cap_fmts[desc->index];
         return 0;
      }
      if (desc->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         if (desc->index >= n->out_fmt_count) {
            errno = EINVAL;
            return -1;
         }
         desc->pixelformat = n->out_fmts[desc->index];
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_ENUM_FRAMESIZES: {
      struct v4l2_frmsizeenum *fs = arg;
      if (fs->index > 0 || fs->pixel_format != V4L2_PIX_FMT_HEVC) {
         errno = EINVAL;
         return -1;
      }
      fs->type = V4L2_FRMSIZE_TYPE_STEPWISE;
      fs->stepwise.min_width = n->min_w;
      fs->stepwise.max_width = n->max_w;
      fs->stepwise.step_width = n->step_w;
      fs->stepwise.min_height = n->min_h;
      fs->stepwise.max_height = n->max_h;
      fs->stepwise.step_height = n->step_h;
      return 0;
   }

   case VIDIOC_QUERYCTRL: {
      struct v4l2_queryctrl *qc = arg;
      uint32_t id = qc->id;
      memset(qc, 0, sizeof(*qc));
      qc->id = id;
      switch (id) {
      case V4L2_CID_MPEG_VIDEO_HEVC_PROFILE:
         qc->type = V4L2_CTRL_TYPE_MENU;
         qc->minimum = V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN;
         qc->maximum = n->has_main10_profile
                          ? V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN_10
                          : V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_LEVEL:
         qc->type = V4L2_CTRL_TYPE_MENU;
         qc->minimum = V4L2_MPEG_VIDEO_HEVC_LEVEL_1;
         qc->maximum = (int32_t)n->max_v4l2_level;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE_MODE:
         qc->type = V4L2_CTRL_TYPE_MENU;
         qc->minimum = V4L2_MPEG_VIDEO_BITRATE_MODE_VBR;
         qc->maximum = V4L2_MPEG_VIDEO_BITRATE_MODE_CQ;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE:
         if (!n->has_vbr && !n->has_cbr) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 100000;
         qc->maximum = 200000000;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE_PEAK:
         if (!n->has_vbr && !n->has_cbr) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 100000;
         qc->maximum = 240000000;
         return 0;
      case V4L2_CID_MPEG_VIDEO_GOP_SIZE:
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 1;
         qc->maximum = 600;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_MIN_QP:
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 1;
         qc->maximum = 51;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP:
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 1;
         qc->maximum = 51;
         return 0;
      case V4L2_CID_MPEG_VIDEO_B_FRAMES:
         if (!n->has_b_frames_ctrl) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_INTEGER;
         qc->minimum = 0;
         qc->maximum = 3;
         return 0;
      case V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME:
         if (!n->has_force_keyframe_ctrl) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_BUTTON;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEADER_MODE:
         if (!n->has_header_mode_ctrl) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_MENU;
         qc->minimum = V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME;
         qc->maximum = V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME;
         return 0;
      case HK_V4L2_CID_PRIORITIZE_SPEED:
         if (!n->has_prioritize_speed_ctrl) {
            errno = EINVAL;
            return -1;
         }
         qc->type = V4L2_CTRL_TYPE_BOOLEAN;
         qc->minimum = 0;
         qc->maximum = 1;
         return 0;
      default:
         errno = EINVAL;
         return -1;
      }
   }

   case VIDIOC_QUERYMENU: {
      struct v4l2_querymenu *qm = arg;
      if (qm->id == V4L2_CID_MPEG_VIDEO_HEVC_PROFILE) {
         if (qm->index == V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN &&
             n->has_main_profile)
            return 0;
         if (qm->index == V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN_10 &&
             n->has_main10_profile)
            return 0;
         errno = EINVAL;
         return -1;
      }
      if (qm->id == V4L2_CID_MPEG_VIDEO_HEVC_LEVEL) {
         if (qm->index <= n->max_v4l2_level)
            return 0;
         errno = EINVAL;
         return -1;
      }
      if (qm->id == V4L2_CID_MPEG_VIDEO_BITRATE_MODE) {
         if (qm->index == V4L2_MPEG_VIDEO_BITRATE_MODE_VBR && n->has_vbr)
            return 0;
         if (qm->index == V4L2_MPEG_VIDEO_BITRATE_MODE_CBR && n->has_cbr)
            return 0;
         if (qm->index == V4L2_MPEG_VIDEO_BITRATE_MODE_CQ && n->has_cq)
            return 0;
         errno = EINVAL;
         return -1;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_S_FMT: {
      struct v4l2_format *fmt = arg;
      if (fmt->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         uint32_t pix = fmt->fmt.pix_mp.pixelformat;
         uint32_t w = fmt->fmt.pix_mp.width;
         uint32_t h = fmt->fmt.pix_mp.height;
         uint32_t ch = align(h, 16);
         bool is10 = (pix == V4L2_PIX_FMT_P010 || pix == V4L2_PIX_FMT_P010M);
         uint32_t min_bpl = align(w * (is10 ? 2u : 1u), 64u);
         uint32_t bpl0 = MAX2(fmt->fmt.pix_mp.plane_fmt[0].bytesperline, min_bpl);
         bpl0 = align(bpl0, 64u);

         f->width = w;
         f->height = h;
         f->out_pixfmt = pix;
         if (pix == V4L2_PIX_FMT_NV12M || pix == V4L2_PIX_FMT_P010M) {
            uint32_t bpl1 = MAX2(fmt->fmt.pix_mp.plane_fmt[1].bytesperline, min_bpl);
            bpl1 = align(bpl1, 64u);
            f->out_num_planes = 2;
            f->out_strides[0] = bpl0;
            f->out_strides[1] = bpl1;
            f->out_sizeimage[0] = bpl0 * ch;
            f->out_sizeimage[1] = bpl1 * (ch / 2u);
            fmt->fmt.pix_mp.num_planes = 2;
            fmt->fmt.pix_mp.plane_fmt[0].bytesperline = bpl0;
            fmt->fmt.pix_mp.plane_fmt[0].sizeimage = f->out_sizeimage[0];
            fmt->fmt.pix_mp.plane_fmt[1].bytesperline = bpl1;
            fmt->fmt.pix_mp.plane_fmt[1].sizeimage = f->out_sizeimage[1];
         } else {
            f->out_num_planes = 1;
            f->out_strides[0] = bpl0;
            f->out_strides[1] = 0;
            /* Matches apple-ave 1-plane NV12/P010 sizeimage calculation. */
            f->out_sizeimage[0] = bpl0 * h + bpl0 * (h / 2u);
            f->out_sizeimage[1] = 0;
            fmt->fmt.pix_mp.num_planes = 1;
            fmt->fmt.pix_mp.plane_fmt[0].bytesperline = bpl0;
            fmt->fmt.pix_mp.plane_fmt[0].sizeimage = f->out_sizeimage[0];
         }
         return 0;
      }
      if (fmt->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         f->cap_sizeimage = MOCK_CAP_BUF_SIZE;
         fmt->fmt.pix_mp.num_planes = 1;
         fmt->fmt.pix_mp.plane_fmt[0].sizeimage = f->cap_sizeimage;
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_S_PARM:
      return 0;

   case VIDIOC_S_CTRL: {
      struct v4l2_control *ctrl = arg;
      switch (ctrl->id) {
      case V4L2_CID_MPEG_VIDEO_B_FRAMES:
         env->saw_b_frames_ctrl = true;
         env->last_b_frames = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEADER_MODE:
         env->saw_header_mode_ctrl = true;
         env->last_header_mode = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE_MODE:
         env->last_bitrate_mode = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE:
         env->last_bitrate = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_BITRATE_PEAK:
         env->last_peak_bitrate = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_CONSTANT_QUALITY:
         env->last_cq = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_GOP_SIZE:
         env->last_gop_size = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_MIN_QP:
         env->last_min_qp = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_MAX_QP:
         env->last_max_qp = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_PROFILE:
         env->last_profile = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_HEVC_LEVEL:
         env->last_level = ctrl->value;
         return 0;
      case HK_V4L2_CID_PRIORITIZE_SPEED:
         if (!n->has_prioritize_speed_ctrl) {
            errno = EINVAL;
            return -1;
         }
         env->saw_prioritize_speed_ctrl = true;
         env->last_prioritize_speed = ctrl->value;
         return 0;
      case V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME:
         env->force_keyframe_calls++;
         if (n->force_keyframe_eopnotsupp) {
            env->force_keyframe_eopnotsupp_hits++;
            errno = EOPNOTSUPP;
            return -1;
         }
         f->pending_keyframe = true;
         return 0;
      default:
         return 0;
      }
   }

   case VIDIOC_REQBUFS: {
      struct v4l2_requestbuffers *rb = arg;
      if (rb->memory == V4L2_MEMORY_DMABUF && !n->supports_dmabuf) {
         errno = EINVAL;
         return -1;
      }
      if (rb->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         if (n->supports_dmabuf)
            rb->capabilities = V4L2_BUF_CAP_SUPPORTS_DMABUF;
         if (rb->count == 0) {
            for (unsigned i = 0; i < MOCK_MAX_BUFS; i++) {
               for (unsigned p = 0; p < 2; p++) {
                  free(f->out_mem[i][p]);
                  f->out_mem[i][p] = NULL;
               }
            }
            f->out_buf_count = 0;
            return 0;
         }
         /* Mirror apple-ave enforcing min 8 OUTPUT buffers. */
         uint32_t cnt = CLAMP(rb->count, 8u, MOCK_MAX_BUFS);
         rb->count = cnt;
         f->out_buf_count = cnt;
         if (rb->memory == V4L2_MEMORY_MMAP) {
            for (uint32_t i = 0; i < cnt; i++) {
               for (uint32_t p = 0; p < f->out_num_planes; p++) {
                  free(f->out_mem[i][p]);
                  uint32_t sz = MAX2(f->out_sizeimage[p], 64u);
                  f->out_mem[i][p] = calloc(1, sz);
                  CHECK(f->out_mem[i][p] != NULL);
               }
            }
         }
         return 0;
      }
      if (rb->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         if (rb->count == 0) {
            for (unsigned i = 0; i < MOCK_MAX_BUFS; i++) {
               free(f->cap_mem[i]);
               f->cap_mem[i] = NULL;
            }
            f->cap_buf_count = 0;
            return 0;
         }
         uint32_t cnt = CLAMP(rb->count, 1u, MOCK_MAX_BUFS);
         rb->count = cnt;
         f->cap_buf_count = cnt;
         for (uint32_t i = 0; i < cnt; i++) {
            free(f->cap_mem[i]);
            f->cap_mem[i] = calloc(1, MAX2(f->cap_sizeimage, MOCK_CAP_BUF_SIZE));
            CHECK(f->cap_mem[i] != NULL);
         }
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_QUERYBUF: {
      struct v4l2_buffer *b = arg;
      if (b->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         CHECK(b->index < f->out_buf_count);
         for (uint32_t p = 0; p < f->out_num_planes; p++) {
            b->m.planes[p].length = f->out_sizeimage[p];
            b->m.planes[p].m.mem_offset = mock_mmap_cookie(false, b->index, p);
         }
         return 0;
      }
      if (b->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         CHECK(b->index < f->cap_buf_count);
         b->m.planes[0].length = f->cap_sizeimage;
         b->m.planes[0].m.mem_offset = mock_mmap_cookie(true, b->index, 0);
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_STREAMON: {
      enum v4l2_buf_type *t = arg;
      if (*t == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         f->out_streaming = true;
         env->streamon_count++;
      } else if (*t == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         f->cap_streaming = true;
      }
      return 0;
   }

   case VIDIOC_STREAMOFF: {
      enum v4l2_buf_type *t = arg;
      if (*t == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         f->out_streaming = false;
         env->streamoff_count++;
      } else if (*t == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         f->cap_streaming = false;
      }
      f->cap_ready = false;
      return 0;
   }

   case VIDIOC_QBUF: {
      struct v4l2_buffer *b = arg;
      if (b->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         f->ready_cap_idx = b->index;
         return 0;
      }
      if (b->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         env->qbuf_out_count++;
         env->last_out_pixfmt = f->out_pixfmt;
         f->ready_out_idx = b->index;
         uint32_t y_sum = 0, uv_sum = 0;
         bool is10 = (f->out_pixfmt == V4L2_PIX_FMT_P010 ||
                      f->out_pixfmt == V4L2_PIX_FMT_P010M);
         uint32_t row_bytes = f->width * (is10 ? 2u : 1u);
         if (b->memory == V4L2_MEMORY_MMAP) {
            if (f->out_num_planes == 2) {
               y_sum = mock_sum_plane(f->out_mem[b->index][0],
                                      f->out_strides[0], row_bytes, f->height);
               uv_sum = mock_sum_plane(f->out_mem[b->index][1],
                                       f->out_strides[1], row_bytes,
                                       f->height / 2u);
            } else {
               const uint8_t *base = f->out_mem[b->index][0];
               y_sum = mock_sum_plane(base, f->out_strides[0], row_bytes,
                                      f->height);
               /* apple-ave 1-plane UV starts at y_stride * visible_height! */
               const uint8_t *uv = base + (size_t)f->out_strides[0] * f->height;
               uv_sum = mock_sum_plane(uv, f->out_strides[0], row_bytes,
                                       f->height / 2u);
            }
         }
         env->last_y_sum = y_sum;
         env->last_uv_sum = uv_sum;

         bool is_key = (f->frame_num == 0) || f->pending_keyframe;
         f->pending_keyframe = false;
         uint8_t *cap_dst = f->cap_mem[f->ready_cap_idx];
         CHECK(cap_dst != NULL);
         f->ready_bytesused =
            mock_emit_bitstream(cap_dst, f->cap_sizeimage, is_key, f->frame_num,
                                y_sum, uv_sum);
         f->ready_flags = is_key ? V4L2_BUF_FLAG_KEYFRAME : 0;
         f->frame_num++;
         f->cap_ready = true;
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   case VIDIOC_DQBUF: {
      struct v4l2_buffer *b = arg;
      if (b->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         if (!f->cap_ready) {
            errno = EAGAIN;
            return -1;
         }
         b->index = f->ready_cap_idx;
         b->flags = f->ready_flags;
         b->m.planes[0].bytesused = f->ready_bytesused;
         b->m.planes[0].data_offset = 0;
         f->cap_ready = false;
         return 0;
      }
      if (b->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         b->index = f->ready_out_idx;
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   default:
      errno = ENOTTY;
      return -1;
   }
}

static void *
mock_mmap(void *ctx, void *addr, size_t length, int prot, int flags, int fd,
          off_t offset)
{
   (void)addr;
   (void)length;
   (void)prot;
   (void)flags;
   struct mock_v4l2_env *env = ctx;
   struct mock_v4l2_open_fd *f = mock_get_fd(env, fd);
   if (!f) {
      errno = EBADF;
      return MAP_FAILED;
   }
   uint32_t cookie = (uint32_t)offset;
   bool is_cap = (cookie >> 30) & 1u;
   uint32_t idx = (cookie >> 24) & 0xfu;
   uint32_t plane = (cookie >> 20) & 0x3u;
   if (is_cap)
      return f->cap_mem[idx] ? f->cap_mem[idx] : MAP_FAILED;
   return f->out_mem[idx][plane] ? f->out_mem[idx][plane] : MAP_FAILED;
}

static int
mock_munmap(void *ctx, void *addr, size_t length)
{
   (void)ctx;
   (void)addr;
   (void)length;
   return 0;
}

static const VkExtensionProperties h265_enc_std_version = {
   .extensionName = VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_EXTENSION_NAME,
   .specVersion = VK_STD_VULKAN_VIDEO_CODEC_H265_ENCODE_SPEC_VERSION,
};

static int
mock_poll(void *ctx, struct pollfd *fds, nfds_t nfds, int timeout_ms)
{
   (void)timeout_ms;
   struct mock_v4l2_env *env = ctx;
   int ready = 0;
   for (nfds_t i = 0; i < nfds; i++) {
      fds[i].revents = 0;
      struct mock_v4l2_open_fd *f = mock_get_fd(env, fds[i].fd);
      if (f && f->cap_ready) {
         if (fds[i].events & POLLIN)
            fds[i].revents |= POLLIN;
         if ((fds[i].events & POLLOUT) && f->out_streaming)
            fds[i].revents |= POLLOUT;
         if (fds[i].revents)
            ready++;
      }
   }
   return ready;
}

static struct hk_v4l2_ops
make_mock_ops(struct mock_v4l2_env *env)
{
   return (struct hk_v4l2_ops){
      .ctx = env,
      .open = mock_open,
      .close = mock_close,
      .ioctl = mock_ioctl,
      .mmap = mock_mmap,
      .munmap = mock_munmap,
      .poll = mock_poll,
      .enum_devices = mock_enum_devices,
   };
}

static struct mock_v4l2_node
make_full_ave_node(const char *path)
{
   struct mock_v4l2_node n = {
      .device_caps = V4L2_CAP_VIDEO_M2M_MPLANE | V4L2_CAP_STREAMING,
      .out_fmts = { V4L2_PIX_FMT_NV12M, V4L2_PIX_FMT_NV12,
                    V4L2_PIX_FMT_P010M, V4L2_PIX_FMT_P010 },
      .out_fmt_count = 4,
      .cap_fmts = { V4L2_PIX_FMT_HEVC },
      .cap_fmt_count = 1,
      .min_w = 320, .max_w = 4096, .step_w = 2,
      .min_h = 240, .max_h = 2304, .step_h = 2,
      .has_main_profile = true,
      .has_main10_profile = true,
      .max_v4l2_level = V4L2_MPEG_VIDEO_HEVC_LEVEL_5_1,
      .has_vbr = true,
      .has_cbr = true,
      .has_cq = true,
      .has_b_frames_ctrl = true,
      .has_force_keyframe_ctrl = true,
      .has_header_mode_ctrl = true,
      .has_prioritize_speed_ctrl = true,
      .supports_dmabuf = true,
   };
   snprintf(n.path, sizeof(n.path), "%s", path);
   snprintf(n.driver, sizeof(n.driver), "apple-ave");
   snprintf(n.card, sizeof(n.card), "Apple AVE HEVC Encoder");
   return n;
}

/* -------------------------------------------------------------------------
 * Test 1: Dynamic V4L2 probing, fail-closed, and queue family properties
 * ------------------------------------------------------------------------- */

static void
test_v4l2_probe_and_queue_families(void)
{
   struct mock_v4l2_env env;
   struct hk_v4l2_ops ops = make_mock_ops(&env);
   struct hk_video_encode_caps caps;

   /* 1a. No /dev/video* nodes -> fail closed */
   memset(&env, 0, sizeof(env));
   CHECK(!hk_video_v4l2_probe(&ops, &caps));
   CHECK(!caps.supported);

   /* 1b. Non-M2M webcam + non-HEVC M2M node (like apple-ave MCTF or decoder) */
   memset(&env, 0, sizeof(env));
   env.node_count = 2;
   snprintf(env.nodes[0].path, sizeof(env.nodes[0].path), "/dev/video0");
   snprintf(env.nodes[0].driver, sizeof(env.nodes[0].driver), "uvcvideo");
   env.nodes[0].device_caps = V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;

   snprintf(env.nodes[1].path, sizeof(env.nodes[1].path), "/dev/video1");
   snprintf(env.nodes[1].driver, sizeof(env.nodes[1].driver), "apple-ave");
   env.nodes[1].device_caps = V4L2_CAP_VIDEO_M2M_MPLANE | V4L2_CAP_STREAMING;
   env.nodes[1].out_fmts[0] = V4L2_PIX_FMT_NV12M;
   env.nodes[1].out_fmt_count = 1;
   env.nodes[1].cap_fmts[0] = V4L2_PIX_FMT_NV12M; /* Not HEVC */
   env.nodes[1].cap_fmt_count = 1;

   CHECK(!hk_video_v4l2_probe(&ops, &caps));
   CHECK(!caps.supported);

   /* 1c. CQ-only 8-bit encoder (mirrors ave-6070 without rate_control / Main10) */
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   env.nodes[0].out_fmts[0] = V4L2_PIX_FMT_NV12;
   env.nodes[0].out_fmt_count = 1;
   env.nodes[0].has_main10_profile = false;
   env.nodes[0].has_vbr = false;
   env.nodes[0].has_cbr = false;
   env.nodes[0].has_cq = true;
   env.nodes[0].has_prioritize_speed_ctrl = false;
   env.nodes[0].supports_dmabuf = false;

   CHECK(hk_video_v4l2_probe(&ops, &caps));
   CHECK(caps.supported);
   CHECK(caps.has_nv12 && !caps.has_nv12m);
   CHECK(!caps.has_p010 && !caps.has_p010m);
   CHECK(caps.has_main_profile && !caps.has_main10_profile);
   CHECK(caps.has_cq && !caps.has_vbr && !caps.has_cbr);
   CHECK(!caps.has_prioritize_speed);
   CHECK(!caps.supports_dmabuf);

   /* 1d. Skips non-HEVC /dev/video0 and probes full apple-ave at /dev/video2 */
   memset(&env, 0, sizeof(env));
   env.node_count = 2;
   snprintf(env.nodes[0].path, sizeof(env.nodes[0].path), "/dev/video0");
   env.nodes[0].device_caps = V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
   env.nodes[1] = make_full_ave_node("/dev/video2");

   CHECK(hk_video_v4l2_probe(&ops, &caps));
   CHECK(caps.supported);
   CHECK(strcmp(caps.device_path, "/dev/video2") == 0);
   CHECK(caps.min_width == 320 && caps.min_height == 240);
   CHECK(caps.max_width == 4096 && caps.max_height == 2304);
   CHECK(caps.has_nv12 && caps.has_nv12m && caps.has_p010 && caps.has_p010m);
   CHECK(caps.has_main_profile && caps.has_main10_profile);
   CHECK(caps.max_level_idc == STD_VIDEO_H265_LEVEL_IDC_5_1);
   CHECK(caps.has_vbr && caps.has_cbr && caps.has_cq);
   CHECK(caps.has_b_frames_ctrl && caps.has_force_keyframe &&
         caps.has_header_mode && caps.has_prioritize_speed);
   CHECK(caps.supports_dmabuf);

   /* 1e. Queue family properties with 3 GPU families + 1 video encode family */
   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.video_encode = caps;
   pdev.queue_family_count = 4;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 8,
   };
   pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
      .queue_count = 8,
   };
   pdev.queue_families[2] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_TRANSFER_BIT,
      .queue_count = 8,
   };
   pdev.queue_families[3] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR,
      .queue_count = 1,
   };

   VkPhysicalDevice pd_h = hk_physical_device_to_handle(&pdev);
   uint32_t qf_count = 0;
   hk_GetPhysicalDeviceQueueFamilyProperties2(pd_h, &qf_count, NULL);
   CHECK(qf_count == 4);

   VkQueueFamilyVideoPropertiesKHR vprops[4];
   VkQueueFamilyQueryResultStatusPropertiesKHR qrs[4];
   VkQueueFamilyOwnershipTransferPropertiesKHR xfer[4];
   VkQueueFamilyProperties2 props[4];
   for (uint32_t i = 0; i < 4; i++) {
      xfer[i] = (VkQueueFamilyOwnershipTransferPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR,
      };
      qrs[i] = (VkQueueFamilyQueryResultStatusPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR,
         .pNext = &xfer[i],
      };
      vprops[i] = (VkQueueFamilyVideoPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
         .pNext = &qrs[i],
      };
      props[i] = (VkQueueFamilyProperties2){
         .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
         .pNext = &vprops[i],
      };
   }
   hk_GetPhysicalDeviceQueueFamilyProperties2(pd_h, &qf_count, props);
   for (uint32_t i = 0; i < 3; i++) {
      CHECK(props[i].queueFamilyProperties.timestampValidBits == 64);
      CHECK(vprops[i].videoCodecOperations == 0);
      CHECK(qrs[i].queryResultStatusSupport == VK_FALSE);
      CHECK(xfer[i].optimalImageTransferToQueueFamilies == 0x7u);
   }
   CHECK(props[3].queueFamilyProperties.queueFlags == VK_QUEUE_VIDEO_ENCODE_BIT_KHR);
   CHECK(props[3].queueFamilyProperties.queueCount == 1);
   CHECK(props[3].queueFamilyProperties.timestampValidBits == 0);
   CHECK(vprops[3].videoCodecOperations ==
         VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR);
   CHECK(qrs[3].queryResultStatusSupport == VK_TRUE);
   CHECK(xfer[3].optimalImageTransferToQueueFamilies == 0);
}

/* -------------------------------------------------------------------------
 * Test 2: H.265 capabilities, formats, quality levels, and parameter sets
 * ------------------------------------------------------------------------- */

static void
test_h265_caps_formats_quality_and_param_sets(void)
{
   struct mock_v4l2_env env;
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   struct hk_v4l2_ops ops = make_mock_ops(&env);

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   CHECK(hk_video_v4l2_probe(&ops, &pdev.video_encode));

   VkPhysicalDevice pd_h = hk_physical_device_to_handle(&pdev);

   /* 2a. Valid H.265 Main 8-bit capabilities */
   VkVideoEncodeH265ProfileInfoKHR h265_main = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
      .stdProfileIdc = STD_VIDEO_H265_PROFILE_IDC_MAIN,
   };
   VkVideoProfileInfoKHR prof_main = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
      .pNext = &h265_main,
      .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
   };

   VkVideoEncodeH265CapabilitiesKHR h265_caps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_CAPABILITIES_KHR,
   };
   VkVideoEncodeCapabilitiesKHR enc_caps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR,
      .pNext = &h265_caps,
   };
   VkVideoCapabilitiesKHR vcaps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR,
      .pNext = &enc_caps,
   };
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_main, &vcaps) ==
         VK_SUCCESS);
   CHECK(vcaps.minCodedExtent.width == 320 && vcaps.minCodedExtent.height == 240);
   CHECK(vcaps.maxCodedExtent.width == 4096 && vcaps.maxCodedExtent.height == 2304);
   CHECK(vcaps.maxDpbSlots >= 2);
   CHECK(vcaps.maxActiveReferencePictures >= 1);
   CHECK(vcaps.minBitstreamBufferOffsetAlignment > 0);
   CHECK(vcaps.minBitstreamBufferSizeAlignment > 0);
   CHECK((enc_caps.rateControlModes &
          (VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR |
           VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR |
           VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR)) ==
         (VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR |
          VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR |
          VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR));
   CHECK(enc_caps.maxQualityLevels == 2);
   CHECK(h265_caps.maxLevelIdc == STD_VIDEO_H265_LEVEL_IDC_5_1);
   CHECK(h265_caps.ctbSizes ==
         (VK_VIDEO_ENCODE_H265_CTB_SIZE_16_BIT_KHR |
          VK_VIDEO_ENCODE_H265_CTB_SIZE_32_BIT_KHR |
          VK_VIDEO_ENCODE_H265_CTB_SIZE_64_BIT_KHR));
   CHECK(h265_caps.maxPPictureL0ReferenceCount >= 1);
   CHECK(h265_caps.maxBPictureL0ReferenceCount == 0);

   /* 2b. Reject unsupported codec/subsampling/Main10-when-absent */
   VkVideoProfileInfoKHR prof_h264 = prof_main;
   prof_h264.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_h264, &vcaps) ==
         VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   /* Main profile with 4:4:4 violates H.265 codec rules -> CODEC_NOT_SUPPORTED */
   VkVideoProfileInfoKHR prof_444 = prof_main;
   prof_444.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_444_BIT_KHR;
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_444, &vcaps) ==
         VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR);

   VkVideoEncodeH265ProfileInfoKHR h265_m10 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
      .stdProfileIdc = STD_VIDEO_H265_PROFILE_IDC_MAIN_10,
   };
   VkVideoProfileInfoKHR prof_m10 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
      .pNext = &h265_m10,
      .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR,
      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR,
   };
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_m10, &vcaps) ==
         VK_SUCCESS);

   /* Mismatched luma/chroma bit depth on Main 10 -> FORMAT_NOT_SUPPORTED */
   VkVideoProfileInfoKHR prof_m10_mismatch = prof_m10;
   prof_m10_mismatch.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_m10_mismatch,
                                                  &vcaps) ==
         VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR);

   pdev.video_encode.has_main10_profile = false;
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(pd_h, &prof_m10, &vcaps) ==
         VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR);
   pdev.video_encode.has_main10_profile = true;

   /* 2c. Video format enumeration for SRC and DPB (8-bit and 10-bit) */
   VkVideoProfileListInfoKHR plist_main = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
      .profileCount = 1,
      .pProfiles = &prof_main,
   };
   VkPhysicalDeviceVideoFormatInfoKHR fmt_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
      .pNext = &plist_main,
      .imageUsage = VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR,
   };
   uint32_t fmt_count = 0;
   CHECK(hk_GetPhysicalDeviceVideoFormatPropertiesKHR(pd_h, &fmt_info,
                                                      &fmt_count, NULL) ==
         VK_SUCCESS);
   CHECK(fmt_count == 3); /* OPTIMAL, LINEAR, DRM_FORMAT_MODIFIER */
   VkVideoFormatPropertiesKHR fmts[4];
   for (uint32_t i = 0; i < 4; i++)
      fmts[i] = (VkVideoFormatPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR,
      };
   CHECK(hk_GetPhysicalDeviceVideoFormatPropertiesKHR(pd_h, &fmt_info,
                                                      &fmt_count, fmts) ==
         VK_SUCCESS);
   CHECK(fmt_count == 3);
   for (uint32_t i = 0; i < 3; i++) {
      CHECK(fmts[i].format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM);
      CHECK(fmts[i].imageType == VK_IMAGE_TYPE_2D);
      CHECK(fmts[i].imageUsageFlags & VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR);
   }
   CHECK(fmts[0].imageTiling == VK_IMAGE_TILING_OPTIMAL);
   CHECK(fmts[1].imageTiling == VK_IMAGE_TILING_LINEAR);
   CHECK(fmts[2].imageTiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT);

   VkVideoProfileListInfoKHR plist_m10 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
      .profileCount = 1,
      .pProfiles = &prof_m10,
   };
   fmt_info.pNext = &plist_m10;
   fmt_info.imageUsage = VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
   fmt_count = 4;
   CHECK(hk_GetPhysicalDeviceVideoFormatPropertiesKHR(pd_h, &fmt_info,
                                                      &fmt_count, fmts) ==
         VK_SUCCESS);
   CHECK(fmt_count >= 1);
   CHECK(fmts[0].format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16);

   /* 2d. Quality levels 0 and 1, reject 2 */
   VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR qinfo = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR,
      .pVideoProfile = &prof_main,
      .qualityLevel = 0,
   };
   VkVideoEncodeH265QualityLevelPropertiesKHR h265_qprops = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUALITY_LEVEL_PROPERTIES_KHR,
   };
   VkVideoEncodeQualityLevelPropertiesKHR qprops = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_PROPERTIES_KHR,
      .pNext = &h265_qprops,
   };
   CHECK(hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
            pd_h, &qinfo, &qprops) == VK_SUCCESS);
   CHECK(qprops.preferredRateControlMode ==
         VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR);
   qinfo.qualityLevel = 1;
   CHECK(hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
            pd_h, &qinfo, &qprops) == VK_SUCCESS);
   qinfo.qualityLevel = 2;
   CHECK(hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
            pd_h, &qinfo, &qprops) ==
         VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR);

   /* 2e. Video session parameters & Annex-B VPS/SPS/PPS header encoding */
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G17P;
   dev.v4l2_ops = &ops;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   VkVideoSessionCreateInfoKHR sess_ci = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
      .pVideoProfile = &prof_main,
      .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .maxCodedExtent = { 1280, 720 },
      .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .maxDpbSlots = 2,
      .maxActiveReferencePictures = 1,
      .pStdHeaderVersion = &h265_enc_std_version,
   };
   VkVideoSessionKHR session_h = VK_NULL_HANDLE;
   CHECK(hk_CreateVideoSessionKHR(hk_device_to_handle(&dev), &sess_ci, NULL,
                                  &session_h) == VK_SUCCESS);

   StdVideoH265ProfileTierLevel ptl = {
      .general_profile_idc = STD_VIDEO_H265_PROFILE_IDC_MAIN,
      .general_level_idc = STD_VIDEO_H265_LEVEL_IDC_4_1,
   };
   StdVideoH265DecPicBufMgr dpbm = {
      .max_dec_pic_buffering_minus1 = { 1 },
      .max_num_reorder_pics = { 0 },
   };
   StdVideoH265VideoParameterSet vps = {
      .flags = { .vps_temporal_id_nesting_flag = 1 },
      .vps_video_parameter_set_id = 0,
      .vps_max_sub_layers_minus1 = 0,
      .pDecPicBufMgr = &dpbm,
      .pProfileTierLevel = &ptl,
   };
   StdVideoH265SequenceParameterSet sps = {
      .flags = { .sps_temporal_id_nesting_flag = 1 },
      .chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
      .pic_width_in_luma_samples = 1280,
      .pic_height_in_luma_samples = 720,
      .sps_video_parameter_set_id = 0,
      .sps_max_sub_layers_minus1 = 0,
      .sps_seq_parameter_set_id = 0,
      .log2_min_luma_coding_block_size_minus3 = 0,
      .log2_diff_max_min_luma_coding_block_size = 2,
      .log2_min_luma_transform_block_size_minus2 = 0,
      .log2_diff_max_min_luma_transform_block_size = 3,
      .max_transform_hierarchy_depth_inter = 0,
      .max_transform_hierarchy_depth_intra = 0,
      .pProfileTierLevel = &ptl,
      .pDecPicBufMgr = &dpbm,
   };
   StdVideoH265PictureParameterSet pps = {
      .pps_pic_parameter_set_id = 0,
      .pps_seq_parameter_set_id = 0,
   };
   VkVideoEncodeH265SessionParametersAddInfoKHR add_info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_ADD_INFO_KHR,
      .stdVPSCount = 1, .pStdVPSs = &vps,
      .stdSPSCount = 1, .pStdSPSs = &sps,
      .stdPPSCount = 1, .pStdPPSs = &pps,
   };
   VkVideoEncodeH265SessionParametersCreateInfoKHR h265_sp_ci = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .maxStdVPSCount = 1,
      .maxStdSPSCount = 1,
      .maxStdPPSCount = 1,
      .pParametersAddInfo = &add_info,
   };
   VkVideoSessionParametersCreateInfoKHR sp_ci = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .pNext = &h265_sp_ci,
      .videoSession = session_h,
   };
   VkVideoSessionParametersKHR sp_h = VK_NULL_HANDLE;
   CHECK(hk_CreateVideoSessionParametersKHR(hk_device_to_handle(&dev), &sp_ci,
                                            NULL, &sp_h) == VK_SUCCESS);

   VkVideoEncodeH265SessionParametersGetInfoKHR h265_get = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR,
      .writeStdVPS = VK_TRUE,
      .writeStdSPS = VK_TRUE,
      .writeStdPPS = VK_TRUE,
      .stdVPSId = 0,
      .stdSPSId = 0,
      .stdPPSId = 0,
   };
   VkVideoEncodeSessionParametersGetInfoKHR get_info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR,
      .pNext = &h265_get,
      .videoSessionParameters = sp_h,
   };
   VkVideoEncodeH265SessionParametersFeedbackInfoKHR h265_fb = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR,
   };
   VkVideoEncodeSessionParametersFeedbackInfoKHR fb_info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR,
      .pNext = &h265_fb,
   };
   size_t param_size = 0;
   CHECK(hk_GetEncodedVideoSessionParametersKHR(hk_device_to_handle(&dev),
                                                &get_info, &fb_info,
                                                &param_size, NULL) == VK_SUCCESS);
   CHECK(param_size >= 18);

   uint8_t tiny[4];
   size_t tiny_sz = sizeof(tiny);
   CHECK(hk_GetEncodedVideoSessionParametersKHR(hk_device_to_handle(&dev),
                                                &get_info, &fb_info, &tiny_sz,
                                                tiny) == VK_INCOMPLETE);

   uint8_t param_buf[1024];
   size_t out_sz = sizeof(param_buf);
   CHECK(hk_GetEncodedVideoSessionParametersKHR(hk_device_to_handle(&dev),
                                                &get_info, &fb_info, &out_sz,
                                                param_buf) == VK_SUCCESS);
   CHECK(out_sz == param_size);
   /* Verify Annex-B start code + VPS (0x40), SPS (0x42), PPS (0x44) present */
   bool saw_vps = false, saw_sps = false, saw_pps = false;
   for (size_t i = 0; i + 4 < out_sz; i++) {
      if (param_buf[i] == 0x00 && param_buf[i + 1] == 0x00 &&
          param_buf[i + 2] == 0x00 && param_buf[i + 3] == 0x01) {
         uint8_t nal_type = (param_buf[i + 4] >> 1) & 0x3f;
         if (nal_type == 32)
            saw_vps = true;
         else if (nal_type == 33)
            saw_sps = true;
         else if (nal_type == 34)
            saw_pps = true;
      }
   }
   CHECK(saw_vps && saw_sps && saw_pps);

   hk_DestroyVideoSessionParametersKHR(hk_device_to_handle(&dev), sp_h, NULL);
   hk_DestroyVideoSessionKHR(hk_device_to_handle(&dev), session_h, NULL);
}

/* -------------------------------------------------------------------------
 * Test 3: Rate control, QP->CQ curve, dynamic RC, -EOPNOTSUPP, 1-plane NV12
 * ------------------------------------------------------------------------- */

static void
test_v4l2_controls_rc_qp_and_eopnotsupp(void)
{
   /* 3a. QP -> constant quality curve anchors and monotonicity */
   CHECK(hk_v4l2_qp_to_constant_quality(-5) == 100);
   CHECK(hk_v4l2_qp_to_constant_quality(0) == 100);
   CHECK(hk_v4l2_qp_to_constant_quality(26) == 64);
   CHECK(hk_v4l2_qp_to_constant_quality(48) == 0);
   CHECK(hk_v4l2_qp_to_constant_quality(51) == 0);
   uint32_t prev = 100;
   for (int32_t qp = 0; qp <= 51; qp++) {
      uint32_t cq = hk_v4l2_qp_to_constant_quality(qp);
      CHECK(cq <= prev);
      prev = cq;
   }

   /* 3b. Level round-trip */
   const StdVideoH265LevelIdc levels[] = {
      STD_VIDEO_H265_LEVEL_IDC_1_0, STD_VIDEO_H265_LEVEL_IDC_2_0,
      STD_VIDEO_H265_LEVEL_IDC_3_0, STD_VIDEO_H265_LEVEL_IDC_4_0,
      STD_VIDEO_H265_LEVEL_IDC_4_1, STD_VIDEO_H265_LEVEL_IDC_5_0,
      STD_VIDEO_H265_LEVEL_IDC_5_1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(levels); i++) {
      uint32_t v = hk_v4l2_h265_level_from_std(levels[i]);
      CHECK(hk_v4l2_h265_level_to_std(v) == levels[i]);
   }

   /* 3c. Controls, dynamic RC update (no stream restart), FORCE_KEY_FRAME -EOPNOTSUPP */
   struct mock_v4l2_env env;
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   env.nodes[0].force_keyframe_eopnotsupp = true; /* Simulates M5 ave_layout_26a428 */
   struct hk_v4l2_ops ops = make_mock_ops(&env);

   struct hk_video_encode_caps caps;
   CHECK(hk_video_v4l2_probe(&ops, &caps));

   struct hk_v4l2_enc_session sess;
   hk_v4l2_enc_init(&sess, &ops);

   struct hk_v4l2_enc_config cfg = {
      .width = 320,
      .height = 240,
      .is_10bit = false,
      .want_dmabuf = false,
      .profile = V4L2_MPEG_VIDEO_HEVC_PROFILE_MAIN,
      .level = V4L2_MPEG_VIDEO_HEVC_LEVEL_4_1,
      .bitrate_mode = V4L2_MPEG_VIDEO_BITRATE_MODE_VBR,
      .bitrate = 8000000,
      .peak_bitrate = 12000000,
      .constant_quality = 64,
      .gop_size = 30,
      .min_qp = 12,
      .max_qp = 44,
      .fps_num = 90,
      .fps_den = 1,
      .prioritize_speed = true,
   };
   CHECK(hk_v4l2_enc_configure(&sess, &caps, &cfg) == 0);
   CHECK(env.streamon_count == 1);
   CHECK(env.saw_b_frames_ctrl && env.last_b_frames == 0);
   CHECK(env.saw_header_mode_ctrl &&
         env.last_header_mode == V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME);
   CHECK(env.last_bitrate_mode == V4L2_MPEG_VIDEO_BITRATE_MODE_VBR);
   CHECK(env.last_bitrate == 8000000);
   CHECK(env.last_peak_bitrate == 12000000);
   CHECK(env.last_gop_size == 30);
   CHECK(env.last_min_qp == 12 && env.last_max_qp == 44);
   CHECK(env.saw_prioritize_speed_ctrl && env.last_prioritize_speed == 1);

   /* Dynamic bitrate change must NOT restart streaming */
   cfg.bitrate = 15000000;
   cfg.peak_bitrate = 20000000;
   CHECK(hk_v4l2_enc_configure(&sess, &caps, &cfg) == 0);
   CHECK(env.streamon_count == 1);
   CHECK(env.streamoff_count == 0);
   CHECK(env.last_bitrate == 15000000);
   CHECK(env.last_peak_bitrate == 20000000);

   /* Encode two frames, second requesting forced IDR -> -EOPNOTSUPP tolerated */
   uint8_t y_buf[320 * 240];
   uint8_t uv_buf[320 * 120];
   memset(y_buf, 0x33, sizeof(y_buf));
   memset(uv_buf, 0x77, sizeof(uv_buf));
   struct hk_v4l2_linear_plane yp = { y_buf, 320, 320, 240 };
   struct hk_v4l2_linear_plane uvp = { uv_buf, 320, 320, 120 };
   uint8_t out_bs[1024];
   struct hk_v4l2_encode_result er;

   CHECK(hk_v4l2_enc_encode_mmap(&sess, &caps, &yp, &uvp, true, out_bs,
                                 sizeof(out_bs), &er) == 0);
   CHECK(er.bytes_written > 0 && !er.insufficient_buffer && er.keyframe);
   CHECK(env.force_keyframe_calls == 0); /* Frame 0 is already IDR */

   CHECK(hk_v4l2_enc_encode_mmap(&sess, &caps, &yp, &uvp, true, out_bs,
                                 sizeof(out_bs), &er) == 0);
   CHECK(er.bytes_written > 0 && !er.insufficient_buffer);
   CHECK(env.force_keyframe_calls == 1);
   CHECK(env.force_keyframe_eopnotsupp_hits == 1);

   hk_v4l2_enc_finish(&sess);

   /* 3d. 1-plane NV12 fallback with non-16-aligned height (360, align16=368):
    * UV must land at y_stride * 360 (matching apple-ave ave-sess.c:979). */
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   env.nodes[0].out_fmts[0] = V4L2_PIX_FMT_NV12;
   env.nodes[0].out_fmt_count = 1;
   env.nodes[0].supports_dmabuf = false;
   CHECK(hk_video_v4l2_probe(&ops, &caps));
   CHECK(caps.has_nv12 && !caps.has_nv12m);

   hk_v4l2_enc_init(&sess, &ops);
   cfg.width = 480;
   cfg.height = 360;
   CHECK(hk_v4l2_enc_configure(&sess, &caps, &cfg) == 0);

   uint8_t *y360 = malloc(480 * 360);
   uint8_t *uv360 = malloc(480 * 180);
   CHECK(y360 && uv360);
   memset(y360, 3, 480 * 360);
   memset(uv360, 5, 480 * 180);
   yp = (struct hk_v4l2_linear_plane){ y360, 480, 480, 360 };
   uvp = (struct hk_v4l2_linear_plane){ uv360, 480, 480, 180 };
   CHECK(hk_v4l2_enc_encode_mmap(&sess, &caps, &yp, &uvp, true, out_bs,
                                 sizeof(out_bs), &er) == 0);
   CHECK(env.last_out_pixfmt == V4L2_PIX_FMT_NV12);
   CHECK(env.last_y_sum == 3u * 480u * 360u);
   CHECK(env.last_uv_sum == 5u * 480u * 180u);
   hk_v4l2_enc_finish(&sess);
   free(y360);
   free(uv360);
}

/* -------------------------------------------------------------------------
 * Test 4: End-to-end command recording, execution, detiling, and queries
 * ------------------------------------------------------------------------- */

static void
init_mock_nv12_image(struct hk_device *dev, struct hk_image *img,
                     struct hk_image_view *view, struct hk_device_memory *mem,
                     uint8_t **storage_out, uint32_t w, uint32_t h,
                     enum ail_tiling tiling, uint8_t y_val, uint8_t uv_val)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   memset(mem, 0, sizeof(*mem));

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.base.device = &dev->vk;
   img->vk.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.extent = (VkExtent3D){ w, h, 1 };
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.usage = VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;
   img->plane_count = 2;

   const enum pipe_format fmts[2] = { PIPE_FORMAT_R8_UNORM,
                                      PIPE_FORMAT_R8G8_UNORM };
   uint64_t cursor = 0;
   for (uint32_t p = 0; p < 2; p++) {
      uint32_t pw = p == 0 ? w : w / 2u;
      uint32_t ph = p == 0 ? h : h / 2u;
      img->planes[p].layout = (struct ail_layout){
         .policy = AIL_LAYOUT_POLICY_LEGACY,
         .tiling = tiling,
         .format = fmts[p],
         .linear_stride_B =
            tiling == AIL_TILING_LINEAR
               ? align(util_format_get_stride(fmts[p], pw), HK_V4L2_STRIDE_ALIGN)
               : 0,
         .width_px = pw,
         .height_px = ph,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .writeable_image = true,
      };
      ail_make_miptree(&img->planes[p].layout);
      img->planes[p].offset_B = align64(cursor, 64);
      img->planes[p].bo_offset_B = img->planes[p].offset_B;
      img->planes[p].mem = mem;
      cursor = img->planes[p].offset_B + img->planes[p].layout.size_B;
   }

   uint8_t *buf = calloc(1, cursor);
   CHECK(buf != NULL);
   mem->vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem->vk.base.device = &dev->vk;
   mem->vk.size = cursor;
   mem->copy_map = buf;

   /* Populate Y and UV pixels directly (linear) or via ail_tile() (GPU tiled) */
   uint8_t *lin_y = malloc(w * h);
   uint8_t *lin_uv = malloc(w * (h / 2u));
   CHECK(lin_y && lin_uv);
   memset(lin_y, y_val, w * h);
   memset(lin_uv, uv_val, w * (h / 2u));

   if (tiling == AIL_TILING_LINEAR) {
      uint32_t sy = ail_get_linear_stride_B(&img->planes[0].layout, 0);
      uint32_t suv = ail_get_linear_stride_B(&img->planes[1].layout, 0);
      for (uint32_t r = 0; r < h; r++)
         memcpy(buf + img->planes[0].bo_offset_B + (size_t)r * sy,
                lin_y + (size_t)r * w, w);
      for (uint32_t r = 0; r < h / 2u; r++)
         memcpy(buf + img->planes[1].bo_offset_B + (size_t)r * suv,
                lin_uv + (size_t)r * w, w);
   } else {
      ail_tile(buf + img->planes[0].bo_offset_B, lin_y, &img->planes[0].layout,
               0, w, 0, 0, w, h);
      ail_tile(buf + img->planes[1].bo_offset_B, lin_uv, &img->planes[1].layout,
               0, w, 0, 0, w / 2u, h / 2u);
   }
   free(lin_y);
   free(lin_uv);

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.base.device = &dev->vk;
   view->vk.image = &img->vk;
   view->vk.format = img->vk.format;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;

   *storage_out = buf;
}

static void
test_e2e_encode_record_execute_and_queries(void)
{
   struct mock_v4l2_env env;
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   struct hk_v4l2_ops ops = make_mock_ops(&env);

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   CHECK(hk_video_v4l2_probe(&ops, &pdev.video_encode));
   pdev.queue_family_count = 2;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR,
      .queue_count = 1,
   };

   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G17P;
   dev.v4l2_ops = &ops;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice dev_h = hk_device_to_handle(&dev);

   /* Command pool & command buffer on video encode queue family (index 1) */
   VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 1,
   };
   VkCommandPool cpool_h = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pool_ci, NULL, &cpool_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_pool, cpool, cpool_h);

   struct vk_command_buffer *vk_cmd = NULL;
   CHECK(hk_cmd_buffer_ops.create(&cpool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                  &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VkCommandBuffer cmd_h = hk_cmd_buffer_to_handle(cmd);
   CHECK(hk_cmd_buffer_is_video(cmd));

   /* Video session (H.265 Main, 320x240) */
   VkVideoEncodeH265ProfileInfoKHR h265_main = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
      .stdProfileIdc = STD_VIDEO_H265_PROFILE_IDC_MAIN,
   };
   VkVideoProfileInfoKHR prof_main = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
      .pNext = &h265_main,
      .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
   };
   VkVideoSessionCreateInfoKHR sess_ci = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
      .queueFamilyIndex = 1,
      .pVideoProfile = &prof_main,
      .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .maxCodedExtent = { 320, 240 },
      .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .maxDpbSlots = 2,
      .maxActiveReferencePictures = 1,
      .pStdHeaderVersion = &h265_enc_std_version,
   };
   VkVideoSessionKHR session_h = VK_NULL_HANDLE;
   CHECK(hk_CreateVideoSessionKHR(dev_h, &sess_ci, NULL, &session_h) ==
         VK_SUCCESS);

   /* Feedback query pool (OFFSET | BYTES_WRITTEN) + Status-only query pool */
   VkQueryPoolVideoEncodeFeedbackCreateInfoKHR fb_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR,
      .pNext = &prof_main,
      .encodeFeedbackFlags =
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
         VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
   };
   VkQueryPoolCreateInfo qp_fb_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .pNext = &fb_ci,
      .queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
      .queryCount = 2,
   };
   VkQueryPool qp_fb_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_fb_ci, NULL, &qp_fb_h) == VK_SUCCESS);

   VkQueryPoolCreateInfo qp_st_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .pNext = &prof_main,
      .queryType = VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR,
      .queryCount = 1,
   };
   VkQueryPool qp_st_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_st_ci, NULL, &qp_st_h) == VK_SUCCESS);

   /* Source images: linear (Y=11, UV=22) and GPU-tiled (Y=33, UV=44) */
   struct hk_image img_lin, img_gpu;
   struct hk_image_view view_lin, view_gpu;
   struct hk_device_memory mem_lin, mem_gpu;
   uint8_t *raw_lin = NULL, *raw_gpu = NULL;
   init_mock_nv12_image(&dev, &img_lin, &view_lin, &mem_lin, &raw_lin, 320, 240,
                        AIL_TILING_LINEAR, 11, 22);
   init_mock_nv12_image(&dev, &img_gpu, &view_gpu, &mem_gpu, &raw_gpu, 320, 240,
                        AIL_TILING_GPU, 33, 44);

   /* Output bitstream buffer and query-copy destination buffer */
   uint8_t bs_storage[4096] = { 0 };
   struct hk_device_memory bs_mem = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_DEVICE_MEMORY, .device = &dev.vk },
              .size = sizeof(bs_storage) },
      .copy_map = bs_storage,
   };
   struct hk_buffer bs_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = sizeof(bs_storage),
              .usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR },
      .bound_mem = &bs_mem,
      .bound_offset = 0,
   };

   uint64_t qcopy_storage[16] = { 0 };
   struct hk_device_memory qcopy_mem = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_DEVICE_MEMORY, .device = &dev.vk },
              .size = sizeof(qcopy_storage) },
      .copy_map = qcopy_storage,
   };
   struct hk_buffer qcopy_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = sizeof(qcopy_storage),
              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT },
      .bound_mem = &qcopy_mem,
      .bound_offset = 0,
   };

   /* Record command buffer */
   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(hk_BeginCommandBuffer(cmd_h, &begin_info) == VK_SUCCESS);
   hk_CmdResetQueryPool(cmd_h, qp_fb_h, 0, 2);
   hk_CmdResetQueryPool(cmd_h, qp_st_h, 0, 1);

   VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
   hk_CmdPipelineBarrier2(cmd_h, &dep);

   VkVideoBeginCodingInfoKHR vbegin = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = session_h,
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vbegin);

   VkVideoEncodeQualityLevelInfoKHR qlevel = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR,
      .qualityLevel = 1,
   };
   VkVideoEncodeRateControlLayerInfoKHR rc_layer = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
      .averageBitrate = 12000000,
      .maxBitrate = 16000000,
      .frameRateNumerator = 60,
      .frameRateDenominator = 1,
   };
   VkVideoEncodeRateControlInfoKHR rc_info = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
      .pNext = &qlevel,
      .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_VBR_BIT_KHR,
      .layerCount = 1,
      .pLayers = &rc_layer,
   };
   VkVideoCodingControlInfoKHR vctrl = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
      .pNext = &rc_info,
      .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR |
               VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR |
               VK_VIDEO_CODING_CONTROL_ENCODE_QUALITY_LEVEL_BIT_KHR,
   };
   hk_CmdControlVideoCodingKHR(cmd_h, &vctrl);

   /* Frame 0: linear NV12, IDR, standard BeginQuery/EndQuery -> feedback[0] */
   StdVideoEncodeH265PictureInfo std_idr = {
      .pic_type = STD_VIDEO_H265_PICTURE_TYPE_IDR,
   };
   VkVideoEncodeH265PictureInfoKHR h265_idr = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR,
      .pStdPictureInfo = &std_idr,
   };
   VkVideoEncodeInfoKHR enc0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
      .pNext = &h265_idr,
      .dstBuffer = hk_buffer_to_handle(&bs_buf),
      .dstBufferOffset = 64,
      .dstBufferRange = 1024,
      .srcPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedOffset = { 0, 0 },
         .codedExtent = { 320, 240 },
         .baseArrayLayer = 0,
         .imageViewBinding = hk_image_view_to_handle(&view_lin),
      },
   };
   hk_CmdBeginQueryIndexedEXT(cmd_h, qp_fb_h, 0, 0, 0);
   hk_CmdEncodeVideoKHR(cmd_h, &enc0);
   hk_CmdEndQueryIndexedEXT(cmd_h, qp_fb_h, 0, 0);

   /* Frame 1: GPU-tiled NV12 (exercises ail_detile), P-frame, inline query
    * (VK_KHR_video_maintenance1) -> feedback[1] */
   StdVideoEncodeH265PictureInfo std_p = {
      .pic_type = STD_VIDEO_H265_PICTURE_TYPE_P,
   };
   VkVideoEncodeH265PictureInfoKHR h265_p = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR,
      .pStdPictureInfo = &std_p,
   };
   VkVideoInlineQueryInfoKHR inline_q1 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .pNext = &h265_p,
      .queryPool = qp_fb_h,
      .firstQuery = 1,
      .queryCount = 1,
   };
   VkVideoEncodeInfoKHR enc1 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
      .pNext = &inline_q1,
      .dstBuffer = hk_buffer_to_handle(&bs_buf),
      .dstBufferOffset = 1088,
      .dstBufferRange = 1024,
      .srcPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedOffset = { 0, 0 },
         .codedExtent = { 320, 240 },
         .baseArrayLayer = 0,
         .imageViewBinding = hk_image_view_to_handle(&view_gpu),
      },
   };
   hk_CmdEncodeVideoKHR(cmd_h, &enc1);

   /* Frame 2: undersized dstBufferRange (8 bytes) -> INSUFFICIENT_BITSTREAM_BUFFER_RANGE */
   VkVideoInlineQueryInfoKHR inline_q2 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .pNext = &h265_p,
      .queryPool = qp_st_h,
      .firstQuery = 0,
      .queryCount = 1,
   };
   VkVideoEncodeInfoKHR enc2 = enc0;
   enc2.pNext = &inline_q2;
   enc2.dstBufferOffset = 2112;
   enc2.dstBufferRange = 8;
   hk_CmdEncodeVideoKHR(cmd_h, &enc2);

   hk_CmdCopyQueryPoolResults(cmd_h, qp_fb_h, 0, 2,
                              hk_buffer_to_handle(&qcopy_buf), 0,
                              3 * sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);

   VkVideoEndCodingInfoKHR vend = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
   };
   hk_CmdEndVideoCodingKHR(cmd_h, &vend);
   CHECK(hk_EndCommandBuffer(cmd_h) == VK_SUCCESS);

   /* Before execution, queries must report VK_NOT_READY */
   int32_t pre_st = 99;
   CHECK(hk_GetQueryPoolResults(dev_h, qp_st_h, 0, 1, sizeof(pre_st), &pre_st,
                                sizeof(pre_st),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_NOT_READY);
   CHECK(pre_st == VK_QUERY_RESULT_STATUS_NOT_READY_KHR);

   /* Execute recorded video command buffer */
   CHECK(hk_video_execute_cmd_buffer(&dev, cmd) == VK_SUCCESS);

   /* Verify feedback query results (64-bit + WITH_STATUS_BIT_KHR) */
   uint64_t fb64[2][3] = { { 0 } };
   CHECK(hk_GetQueryPoolResults(dev_h, qp_fb_h, 0, 2, sizeof(fb64), fb64,
                                sizeof(fb64[0]),
                                VK_QUERY_RESULT_64_BIT |
                                   VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   /* Frame 0 (IDR: 30-byte header + 12-byte meta = 42 bytes) */
   CHECK(fb64[0][0] == 0);
   CHECK(fb64[0][1] == 42);
   CHECK((int64_t)fb64[0][2] == VK_QUERY_RESULT_STATUS_COMPLETE_KHR);
   /* Frame 1 (P-frame: 6-byte header + 12-byte meta = 18 bytes) */
   CHECK(fb64[1][0] == 0);
   CHECK(fb64[1][1] == 18);
   CHECK((int64_t)fb64[1][2] == VK_QUERY_RESULT_STATUS_COMPLETE_KHR);

   /* Verify 32-bit + WITH_AVAILABILITY_BIT query read */
   uint32_t fb32[2][3] = { { 0 } };
   CHECK(hk_GetQueryPoolResults(dev_h, qp_fb_h, 0, 2, sizeof(fb32), fb32,
                                sizeof(fb32[0]),
                                VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
         VK_SUCCESS);
   CHECK(fb32[0][1] == 42 && fb32[0][2] == 1);
   CHECK(fb32[1][1] == 18 && fb32[1][2] == 1);

   /* Verify CmdCopyQueryPoolResults buffer matches CPU readback word-for-word */
   CHECK(qcopy_storage[0] == fb64[0][0] && qcopy_storage[1] == fb64[0][1] &&
         qcopy_storage[2] == fb64[0][2]);
   CHECK(qcopy_storage[3] == fb64[1][0] && qcopy_storage[4] == fb64[1][1] &&
         qcopy_storage[5] == fb64[1][2]);

   /* Verify Frame 0 & Frame 1 bitstream headers and detiled pixel checksums */
   CHECK(bs_storage[64] == 0x00 && bs_storage[65] == 0x00 &&
         bs_storage[66] == 0x00 && bs_storage[67] == 0x01 &&
         bs_storage[68] == 0x40); /* VPS */
   uint32_t meta0[3], meta1[3];
   memcpy(meta0, bs_storage + 64 + 30, sizeof(meta0));
   CHECK(meta0[0] == 0);
   CHECK(meta0[1] == 11u * 320u * 240u);
   CHECK(meta0[2] == 22u * 320u * 120u);

   CHECK(bs_storage[1088] == 0x00 && bs_storage[1089] == 0x00 &&
         bs_storage[1090] == 0x00 && bs_storage[1091] == 0x01 &&
         bs_storage[1092] == 0x02); /* TRAIL_R */
   memcpy(meta1, bs_storage + 1088 + 6, sizeof(meta1));
   CHECK(meta1[0] == 1);
   CHECK(meta1[1] == 33u * 320u * 240u); /* Detiled GPU-tiled Y plane! */
   CHECK(meta1[2] == 44u * 320u * 120u); /* Detiled GPU-tiled UV plane! */

   /* Verify Frame 2 status-only query reported INSUFFICIENT_BITSTREAM_BUFFER_RANGE */
   int32_t st2 = 0;
   CHECK(hk_GetQueryPoolResults(dev_h, qp_st_h, 0, 1, sizeof(st2), &st2,
                                sizeof(st2),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   CHECK(st2 == VK_QUERY_RESULT_STATUS_INSUFFICIENT_BITSTREAM_BUFFER_RANGE_KHR);

   /* Verify host reset returns queries to NOT_READY */
   hk_ResetQueryPool(dev_h, qp_st_h, 0, 1);
   CHECK(hk_GetQueryPoolResults(dev_h, qp_st_h, 0, 1, sizeof(st2), &st2,
                                sizeof(st2),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_NOT_READY);
   CHECK(st2 == VK_QUERY_RESULT_STATUS_NOT_READY_KHR);

   /* Teardown */
   free(raw_lin);
   free(raw_gpu);
   hk_DestroyQueryPool(dev_h, qp_fb_h, NULL);
   hk_DestroyQueryPool(dev_h, qp_st_h, NULL);
   hk_DestroyVideoSessionKHR(dev_h, session_h, NULL);
   hk_cmd_buffer_ops.destroy(&cmd->vk);
   hk_DestroyCommandPool(dev_h, cpool_h, NULL);

   /* Regression check: NULL/unattached command buffers must not fault. */
   CHECK(!hk_cmd_buffer_is_video(NULL));
   struct hk_cmd_buffer *detached = calloc(1, sizeof(*detached));
   CHECK(detached != NULL);
   CHECK(!hk_cmd_buffer_is_video(detached));
   free(detached);
}

int
main(void)
{
   test_v4l2_probe_and_queue_families();
   test_h265_caps_formats_quality_and_param_sets();
   test_v4l2_controls_rc_qp_and_eopnotsupp();
   test_e2e_encode_record_execute_and_queries();
   printf("PASS hk_video_test\n");
   return 0;
}
