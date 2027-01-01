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
#include <stdalign.h>
#include <stddef.h>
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
#include "aurora/vulkan/hk_video_av1_fgs.h"
#include "aurora/vulkan/hk_video.h"
#include "aurora/vulkan/hk_video_v4l2.h"
#include "aurora/vulkan/hk_video_v4l2_dec.h"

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

/* -------------------------------------------------------------------------
 * H.264 encode and V4L2 Request API decode (H.264/HEVC/AV1/VP9) tests
 * ------------------------------------------------------------------------- */

static void
test_h264_encode_caps_and_param_sets(void)
{
   /* Verify H.264 level mapping roundtrip. */
   CHECK(hk_v4l2_h264_level_from_std(STD_VIDEO_H264_LEVEL_IDC_4_1) ==
         V4L2_MPEG_VIDEO_H264_LEVEL_4_1);
   CHECK(hk_v4l2_h264_level_to_std(V4L2_MPEG_VIDEO_H264_LEVEL_5_1) ==
         STD_VIDEO_H264_LEVEL_IDC_5_1);
   CHECK(hk_v4l2_h264_level_to_std(V4L2_MPEG_VIDEO_H264_LEVEL_5_2) ==
         STD_VIDEO_H264_LEVEL_IDC_5_2);

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.video_encode.supported = true;
   pdev.video_encode.has_nv12 = true;
   pdev.video_encode.has_h264 = true;
   pdev.video_encode.has_h264_constrained_baseline = true;
   pdev.video_encode.has_h264_main = true;
   pdev.video_encode.has_h264_high = true;
   pdev.video_encode.h264_min_width = 320;
   pdev.video_encode.h264_min_height = 240;
   pdev.video_encode.h264_max_width = 4096;
   pdev.video_encode.h264_max_height = 4096;
   pdev.video_encode.h264_max_level_idc = STD_VIDEO_H264_LEVEL_IDC_5_2;
   pdev.video_encode.h264_min_qp = 0;
   pdev.video_encode.h264_max_qp = 51;
   pdev.video_encode.has_vbr = true;
   pdev.video_encode.max_bitrate = 100000000u;

   VkVideoEncodeH264ProfileInfoKHR h264_prof = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
      .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_HIGH,
   };
   VkVideoProfileInfoKHR prof = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
      .pNext = &h264_prof,
      .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
   };
   CHECK(hk_video_validate_profile(&pdev, &prof) == VK_SUCCESS);

   /* H.264 10-bit encode must be rejected. */
   prof.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
   prof.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR;
   CHECK(hk_video_validate_profile(&pdev, &prof) != VK_SUCCESS);
   prof.lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   prof.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;

   VkVideoEncodeH264CapabilitiesKHR h264_caps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR,
   };
   VkVideoEncodeCapabilitiesKHR enc_caps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR,
      .pNext = &h264_caps,
   };
   VkVideoCapabilitiesKHR caps = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR,
      .pNext = &enc_caps,
   };
   CHECK(hk_GetPhysicalDeviceVideoCapabilitiesKHR(
            hk_physical_device_to_handle(&pdev), &prof, &caps) == VK_SUCCESS);
   CHECK(strcmp(caps.stdHeaderVersion.extensionName,
                VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME) == 0);
   CHECK(h264_caps.maxLevelIdc == STD_VIDEO_H264_LEVEL_IDC_5_2);
   CHECK(h264_caps.maxSliceCount == 1);

   VkVideoEncodeH264QualityLevelPropertiesKHR h264_ql = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUALITY_LEVEL_PROPERTIES_KHR,
   };
   VkVideoEncodeQualityLevelPropertiesKHR ql = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_PROPERTIES_KHR,
      .pNext = &h264_ql,
   };
   VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR ql_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR,
      .pVideoProfile = &prof,
      .qualityLevel = 0,
   };
   CHECK(hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
            hk_physical_device_to_handle(&pdev), &ql_info, &ql) == VK_SUCCESS);
   CHECK(h264_ql.preferredConsecutiveBFrameCount == 0);
   CHECK(h264_ql.preferredStdEntropyCodingModeFlag == VK_TRUE);
}

struct mock_dec_state {
   bool present;
   bool has_requests;
   uint32_t out_pixfmt;
   bool saw_10bit_presize;
   struct v4l2_ctrl_hevc_scaling_matrix last_hevc_sm;
   bool saw_hevc_sm;
   struct v4l2_ctrl_hevc_pps last_hevc_pps;
   bool saw_hevc_pps;
   struct v4l2_ctrl_h264_scaling_matrix last_h264_sm;
   bool saw_h264_sm;
   struct v4l2_ctrl_h264_decode_params last_h264_dp;
   bool saw_h264_dp;
   struct v4l2_ctrl_av1_frame last_av1_fr;
   bool saw_av1_fr;
   struct v4l2_ctrl_av1_film_grain last_av1_fg;
   bool saw_av1_fg;
   bool inject_dqbuf_cap_error;
   bool shrink_s_fmt;
   bool full_bus_info;
   uint32_t force_cap_num_planes;
   uint32_t force_cap_y_stride;
   uint32_t force_cap_uv_stride;
   uint32_t force_cap_plane_len;
   uint32_t last_cap_w;
   uint32_t last_cap_h;
   uint32_t last_cap_bpp;
   uint8_t *out_mem[4];
   uint8_t *cap_mem[24];
   uint32_t last_cap_idx;
   uint64_t last_out_ts_ns;
   uint32_t last_ctrl_ids[8];
   unsigned last_ctrl_count;
   int next_fd;
   int video_fd;
   int media_fd;
   int req_fds[4];
};

static int
mock_dec_enum_devices(void *ctx, char paths[][HK_V4L2_PATH_MAX],
                      unsigned max_paths)
{
   struct mock_dec_state *st = ctx;
   if (!st->present || max_paths == 0)
      return 0;
   snprintf(paths[0], HK_V4L2_PATH_MAX, "/dev/video13");
   return 1;
}

static int
mock_dec_open(void *ctx, const char *path, int flags)
{
   (void)flags;
   struct mock_dec_state *st = ctx;
   if (strcmp(path, "/dev/video13") == 0) {
      st->video_fd = 100;
      return st->video_fd;
   }
   if (strcmp(path, "/dev/media0") == 0) {
      st->media_fd = 101;
      return st->media_fd;
   }
   return -1;
}

static int
mock_dec_close(void *ctx, int fd)
{
   (void)ctx;
   (void)fd;
   return 0;
}

static void *
mock_dec_mmap(void *ctx, void *addr, size_t length, int prot, int flags,
              int fd, off_t offset)
{
   (void)addr;
   (void)prot;
   (void)flags;
   (void)fd;
   struct mock_dec_state *st = ctx;
   uint32_t is_cap = (uint32_t)(offset >> 24);
   uint32_t idx = (uint32_t)((offset >> 16) & 0xffu);
   uint8_t *p = calloc(1, length);
   if (is_cap)
      st->cap_mem[idx] = p;
   else
      st->out_mem[idx] = p;
   return p;
}

static int
mock_dec_munmap(void *ctx, void *addr, size_t length)
{
   (void)ctx;
   (void)length;
   free(addr);
   return 0;
}

static int
mock_dec_poll(void *ctx, struct pollfd *fds, nfds_t nfds, int timeout_ms)
{
   (void)ctx;
   (void)timeout_ms;
   if (nfds > 0)
      fds[0].revents = POLLPRI;
   return 1;
}

static int
mock_dec_ioctl(void *ctx, int fd, unsigned long req, void *arg)
{
   struct mock_dec_state *st = ctx;
   if (fd == st->media_fd) {
      if (req == MEDIA_IOC_DEVICE_INFO) {
         struct media_device_info *mi = arg;
         if (st->full_bus_info)
            memset(mi->bus_info, 'A', sizeof(mi->bus_info));
         else
            snprintf(mi->bus_info, sizeof(mi->bus_info), "platform:mock-avd");
         return 0;
      }
      if (req == MEDIA_IOC_REQUEST_ALLOC) {
         int *rfd = arg;
         *rfd = st->next_fd++;
         return 0;
      }
      return 0;
   }
   if (fd >= 200) {
      /* Request fd ioctls (QUEUE / REINIT). */
      return 0;
   }
   switch (req) {
   case VIDIOC_QUERYCAP: {
      struct v4l2_capability *vc = arg;
      vc->capabilities = V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_M2M_MPLANE |
                         V4L2_CAP_STREAMING;
      vc->device_caps = V4L2_CAP_VIDEO_M2M_MPLANE | V4L2_CAP_STREAMING;
      snprintf((char *)vc->driver, sizeof(vc->driver), "mock-avd");
      snprintf((char *)vc->card, sizeof(vc->card), "mock-avd");
      if (st->full_bus_info)
         memset(vc->bus_info, 'A', sizeof(vc->bus_info));
      else
         snprintf((char *)vc->bus_info, sizeof(vc->bus_info), "platform:mock-avd");
      return 0;
   }
   case VIDIOC_CREATE_BUFS: {
      struct v4l2_create_buffers *cb = arg;
      cb->capabilities = st->has_requests ? V4L2_BUF_CAP_SUPPORTS_REQUESTS : 0;
      return 0;
   }
   case VIDIOC_ENUM_FMT: {
      struct v4l2_fmtdesc *f = arg;
      if (f->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         const uint32_t fmts[4] = {
            V4L2_PIX_FMT_H264_SLICE,
            V4L2_PIX_FMT_HEVC_SLICE,
            V4L2_PIX_FMT_AV1_FRAME,
            V4L2_PIX_FMT_VP9_FRAME,
         };
         if (f->index >= 4) {
            errno = EINVAL;
            return -1;
         }
         f->pixelformat = fmts[f->index];
         return 0;
      }
      if (f->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         if (f->index == 0) {
            f->pixelformat = V4L2_PIX_FMT_NV12;
            return 0;
         }
         if (f->index == 1 && st->saw_10bit_presize) {
            f->pixelformat = V4L2_PIX_FMT_P010;
            return 0;
         }
         errno = EINVAL;
         return -1;
      }
      errno = EINVAL;
      return -1;
   }
   case VIDIOC_ENUM_FRAMESIZES: {
      struct v4l2_frmsizeenum *fs = arg;
      fs->type = V4L2_FRMSIZE_TYPE_CONTINUOUS;
      fs->stepwise.min_width = 16;
      fs->stepwise.min_height = 16;
      fs->stepwise.max_width = 4096;
      fs->stepwise.max_height = 4096;
      fs->stepwise.step_width = 1;
      fs->stepwise.step_height = 1;
      return 0;
   }
   case VIDIOC_QUERY_EXT_CTRL: {
      struct v4l2_query_ext_ctrl *q = arg;
      if (q->id == V4L2_CID_STATELESS_H264_DECODE_MODE) {
         q->minimum = 0;
         q->maximum = V4L2_STATELESS_H264_DECODE_MODE_FRAME_BASED;
         q->default_value = V4L2_STATELESS_H264_DECODE_MODE_FRAME_BASED;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_H264_START_CODE) {
         q->minimum = 0;
         q->maximum = V4L2_STATELESS_H264_START_CODE_ANNEX_B;
         q->default_value = V4L2_STATELESS_H264_START_CODE_ANNEX_B;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_HEVC_DECODE_MODE) {
         q->minimum = V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED;
         q->maximum = V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED;
         q->default_value = V4L2_STATELESS_HEVC_DECODE_MODE_FRAME_BASED;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_HEVC_START_CODE) {
         q->minimum = 0;
         q->maximum = 0;
         q->default_value = V4L2_STATELESS_HEVC_START_CODE_NONE;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_HEVC_SLICE_PARAMS) {
         q->dims[0] = 600;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_HEVC_ENTRY_POINT_OFFSETS) {
         q->dims[0] = 256;
         return 0;
      }
      if (q->id == V4L2_CID_MPEG_VIDEO_VP9_PROFILE) {
         q->minimum = 0;
         q->maximum = 2;
         return 0;
      }
      if (q->id == V4L2_CID_STATELESS_VP9_COMPRESSED_HDR ||
          q->id == V4L2_CID_STATELESS_AV1_FILM_GRAIN) {
         return 0;
      }
      errno = EINVAL;
      return -1;
   }
   case VIDIOC_S_FMT: {
      struct v4l2_format *fmt = arg;
      if (fmt->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE) {
         st->out_pixfmt = fmt->fmt.pix_mp.pixelformat;
         return 0;
      }
      if (fmt->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         if (st->shrink_s_fmt) {
            fmt->fmt.pix_mp.width /= 2u;
            fmt->fmt.pix_mp.height /= 2u;
         }
         uint32_t bpp = fmt->fmt.pix_mp.pixelformat == V4L2_PIX_FMT_P010 ? 2 : 1;
         uint32_t nplanes = st->force_cap_num_planes ? st->force_cap_num_planes : 1u;
         if (st->force_cap_num_planes == 0xffffffffu)
            nplanes = 0u;
         fmt->fmt.pix_mp.plane_fmt[0].bytesperline =
            st->force_cap_y_stride ? st->force_cap_y_stride
                                   : (fmt->fmt.pix_mp.width * bpp);
         if (nplanes >= 2 && nplanes <= HK_V4L2_MAX_PLANES) {
            fmt->fmt.pix_mp.plane_fmt[1].bytesperline =
               st->force_cap_uv_stride ? st->force_cap_uv_stride
                                       : fmt->fmt.pix_mp.width * bpp;
         }
         fmt->fmt.pix_mp.num_planes = (uint8_t)nplanes;
         st->last_cap_w = fmt->fmt.pix_mp.width;
         st->last_cap_h = fmt->fmt.pix_mp.height;
         st->last_cap_bpp = bpp;
         return 0;
      }
      return 0;
   }
   case VIDIOC_S_EXT_CTRLS: {
      struct v4l2_ext_controls *ext = arg;
      st->last_ctrl_count = ext->count < 8 ? ext->count : 8;
      for (unsigned i = 0; i < ext->count; i++) {
         const struct v4l2_ext_control *c = &ext->controls[i];
         if (i < 8)
            st->last_ctrl_ids[i] = c->id;
         if (c->id == V4L2_CID_STATELESS_HEVC_SPS) {
            const struct v4l2_ctrl_hevc_sps *s = c->ptr;
            if (s->bit_depth_luma_minus8 == 2)
               st->saw_10bit_presize = true;
         } else if (c->id == V4L2_CID_STATELESS_AV1_SEQUENCE) {
            const struct v4l2_ctrl_av1_sequence *s = c->ptr;
            if (s->bit_depth == 10)
               st->saw_10bit_presize = true;
         } else if (c->id == V4L2_CID_STATELESS_VP9_FRAME) {
            const struct v4l2_ctrl_vp9_frame *f = c->ptr;
            if (f->bit_depth == 10)
               st->saw_10bit_presize = true;
         } else if (c->id == V4L2_CID_STATELESS_HEVC_SCALING_MATRIX) {
            memcpy(&st->last_hevc_sm, c->ptr, sizeof(st->last_hevc_sm));
            st->saw_hevc_sm = true;
         } else if (c->id == V4L2_CID_STATELESS_HEVC_PPS) {
            memcpy(&st->last_hevc_pps, c->ptr, sizeof(st->last_hevc_pps));
            st->saw_hevc_pps = true;
         } else if (c->id == V4L2_CID_STATELESS_H264_SCALING_MATRIX) {
            memcpy(&st->last_h264_sm, c->ptr, sizeof(st->last_h264_sm));
            st->saw_h264_sm = true;
         } else if (c->id == V4L2_CID_STATELESS_H264_DECODE_PARAMS) {
            memcpy(&st->last_h264_dp, c->ptr, sizeof(st->last_h264_dp));
            st->saw_h264_dp = true;
         } else if (c->id == V4L2_CID_STATELESS_AV1_FRAME) {
            memcpy(&st->last_av1_fr, c->ptr, sizeof(st->last_av1_fr));
            st->saw_av1_fr = true;
         } else if (c->id == V4L2_CID_STATELESS_AV1_FILM_GRAIN) {
            memcpy(&st->last_av1_fg, c->ptr, sizeof(st->last_av1_fg));
            st->saw_av1_fg = true;
         }
      }
      return 0;
   }
   case VIDIOC_REQBUFS:
      return 0;
   case VIDIOC_QUERYBUF: {
      struct v4l2_buffer *vb = arg;
      bool is_cap = vb->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
      uint32_t w = st->last_cap_w ? st->last_cap_w : 128u;
      uint32_t h = st->last_cap_h ? st->last_cap_h : 128u;
      uint32_t bpp = st->last_cap_bpp ? st->last_cap_bpp : 1u;
      uint32_t y_stride = st->force_cap_y_stride ? st->force_cap_y_stride
                                                 : (w * bpp);
      uint32_t uv_stride = st->force_cap_uv_stride ? st->force_cap_uv_stride
                                                   : (w * bpp);
      uint32_t cap_len0 = st->force_cap_plane_len
                             ? st->force_cap_plane_len
                             : (y_stride * (h + (h + 1u) / 2u));
      if (is_cap) {
         vb->m.planes[0].length = cap_len0;
         vb->m.planes[0].m.mem_offset =
            (1u << 24) | ((vb->index & 0xffu) << 16);
         if (vb->length >= 2) {
            vb->m.planes[1].length = st->force_cap_plane_len
                                        ? st->force_cap_plane_len
                                        : (uv_stride * ((h + 1u) / 2u));
            vb->m.planes[1].m.mem_offset =
               (1u << 24) | ((vb->index & 0xffu) << 16) | 0x8000u;
         }
      } else {
         vb->m.planes[0].length = 2u * 1024u * 1024u;
         vb->m.planes[0].m.mem_offset = (vb->index & 0xffu) << 16;
      }
      return 0;
   }
   case VIDIOC_QBUF: {
      struct v4l2_buffer *vb = arg;
      if (vb->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
         st->last_cap_idx = vb->index;
      else
         st->last_out_ts_ns = (uint64_t)vb->timestamp.tv_sec * 1000000000ull +
                              (uint64_t)vb->timestamp.tv_usec * 1000ull;
      return 0;
   }
   case VIDIOC_DQBUF: {
      struct v4l2_buffer *vb = arg;
      if (vb->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
         vb->index = st->last_cap_idx;
         vb->flags = st->inject_dqbuf_cap_error ? V4L2_BUF_FLAG_ERROR : 0;
      } else {
         vb->index = 0;
         vb->flags = 0;
      }
      return 0;
   }
   case VIDIOC_STREAMON:
   case VIDIOC_STREAMOFF:
      return 0;
   default:
      errno = EINVAL;
      return -1;
   }
}

static void
test_v4l2_dec_probe_and_all_codecs(void)
{
   struct mock_dec_state st;
   memset(&st, 0, sizeof(st));
   st.next_fd = 200;

   struct hk_v4l2_ops ops = {
      .ctx = &st,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_video_decode_caps dcaps;
   /* Fail closed when absent. */
   CHECK(!hk_video_v4l2_dec_probe(&ops, &dcaps));
   CHECK(!dcaps.supported);

   /* Fail closed without V4L2_BUF_CAP_SUPPORTS_REQUESTS. */
   st.present = true;
   st.has_requests = false;
   CHECK(!hk_video_v4l2_dec_probe(&ops, &dcaps));
   CHECK(!dcaps.supported);

   /* Succeed with all 4 codecs + 10-bit P010 detected. */
   st.has_requests = true;
   CHECK(hk_video_v4l2_dec_probe(&ops, &dcaps));
   CHECK(dcaps.supported);
   CHECK(dcaps.h264.supported);
   CHECK(dcaps.hevc.supported && dcaps.hevc.has_10bit);
   CHECK(dcaps.av1.supported && dcaps.av1.has_10bit);
   CHECK(dcaps.vp9.supported && dcaps.vp9.has_10bit);
   CHECK(dcaps.has_av1_film_grain);
   CHECK(dcaps.has_vp9_compressed_hdr);
   CHECK(strcmp(dcaps.media_path, "/dev/media0") == 0);

   /* Exercise DPB binding and HEVC diagonal->raster scaling list conversion. */
   struct hk_v4l2_dec_session sess;
   hk_v4l2_dec_init(&sess, &ops);

   StdVideoH265SequenceParameterSet sps;
   StdVideoH265PictureParameterSet pps;
   StdVideoH265ScalingLists sm;
   StdVideoDecodeH265PictureInfo pic;
   memset(&sps, 0, sizeof(sps));
   memset(&pps, 0, sizeof(pps));
   memset(&sm, 0, sizeof(sm));
   memset(&pic, 0, sizeof(pic));
   sps.pic_width_in_luma_samples = 64;
   sps.pic_height_in_luma_samples = 64;
   sps.chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
   /* Put sentinel at diagonal index 2 -> must land at raster index 1 (row 0, col 1). */
   sm.ScalingList4x4[0][2] = 42;
   sm.ScalingList8x8[0][2] = 77;

   /* Minimal valid Annex-B IDR_N_LP slice NAL (I-slice, slice_qp_delta=0, stop bit). */
   const uint8_t hevc_idr[] = { 0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x80 };
   const uint32_t hevc_offs[1] = { 0 };
   struct hk_v4l2_dec_frame_out out_f;
   CHECK(hk_v4l2_dec_decode_hevc(&sess, &dcaps, &sps, &pps, &sm, &pic,
                                 hevc_offs, 1, NULL, 0, 3, 64, 64, false, 8,
                                 hevc_idr, sizeof(hevc_idr), &out_f) == 0);
   CHECK(st.saw_hevc_sm);
   CHECK(st.last_hevc_sm.scaling_list_4x4[0][1] == 42);
   CHECK(st.last_hevc_sm.scaling_list_8x8[0][1] == 77);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 3) == out_f.cap_timestamp);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 3) != 0);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 7) == 0);

   /* Verify H.264, AV1, and VP9 decode submission through mock backend. */
   StdVideoH264SequenceParameterSet h264_sps;
   StdVideoH264PictureParameterSet h264_pps;
   StdVideoDecodeH264PictureInfo h264_pic;
   memset(&h264_sps, 0, sizeof(h264_sps));
   memset(&h264_pps, 0, sizeof(h264_pps));
   memset(&h264_pic, 0, sizeof(h264_pic));
   const uint8_t h264_idr[] = { 0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x80, 0x40 };
   const uint32_t h264_offs[1] = { 0 };
   CHECK(hk_v4l2_dec_decode_h264(&sess, &dcaps, &h264_sps, &h264_pps, NULL,
                                 &h264_pic, h264_offs, 1, NULL, 0, 1, 64, 64,
                                 false, 8, h264_idr, sizeof(h264_idr),
                                 &out_f) == 0);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 1) == out_f.cap_timestamp);

   StdVideoAV1SequenceHeader av1_seq;
   StdVideoDecodeAV1PictureInfo av1_pic;
   memset(&av1_seq, 0, sizeof(av1_seq));
   memset(&av1_pic, 0, sizeof(av1_pic));
   int32_t av1_refs[STD_VIDEO_AV1_REFS_PER_FRAME] = { -1, -1, -1, -1, -1, -1, -1 };
   const uint8_t av1_bs[16] = { 0 };
   const uint32_t av1_toffs[1] = { 0 }, av1_tsizes[1] = { 8 };
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 2, 64, 64,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == 0);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 2) == out_f.cap_timestamp);

   StdVideoDecodeVP9PictureInfo vp9_pic;
   memset(&vp9_pic, 0, sizeof(vp9_pic));
   int32_t vp9_refs[STD_VIDEO_VP9_REFS_PER_FRAME] = { -1, -1, -1 };
   const uint8_t vp9_bs[16] = { 0 };
   CHECK(hk_v4l2_dec_decode_vp9(&sess, &dcaps, &vp9_pic, vp9_refs, 0, 4, 8,
                                NULL, 0, 4, 64, 64, false, 8, vp9_bs,
                                sizeof(vp9_bs), &out_f) == 0);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 4) == out_f.cap_timestamp);

   hk_v4l2_dec_finish(&sess);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 4) == 0);
}

static void
test_v4l2_dec_fixes(void)
{
   struct mock_dec_state st;
   memset(&st, 0, sizeof(st));
   st.present = true;
   st.has_requests = true;
   st.next_fd = 200;

   struct hk_v4l2_ops ops = {
      .ctx = &st,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_video_decode_caps dcaps;
   CHECK(hk_video_v4l2_dec_probe(&ops, &dcaps));

   struct hk_v4l2_dec_session sess;
   hk_v4l2_dec_init(&sess, &ops);
   struct hk_v4l2_dec_frame_out out_f;

   /* 1. H.264 scaling list zig-zag -> raster conversion. */
   StdVideoH264SequenceParameterSet h264_sps;
   StdVideoH264PictureParameterSet h264_pps;
   StdVideoH264ScalingLists h264_sm;
   StdVideoDecodeH264PictureInfo h264_pic;
   memset(&h264_sps, 0, sizeof(h264_sps));
   memset(&h264_pps, 0, sizeof(h264_pps));
   memset(&h264_sm, 0, sizeof(h264_sm));
   memset(&h264_pic, 0, sizeof(h264_pic));
   h264_sps.flags.frame_mbs_only_flag = 1;
   h264_sm.ScalingList4x4[0][2] = 33; /* zig-zag 2 -> raster 4 */
   h264_sm.ScalingList4x4[0][3] = 44; /* zig-zag 3 -> raster 8 */
   h264_sm.ScalingList8x8[0][2] = 55; /* zig-zag 2 -> raster 8 */
   h264_sm.ScalingList8x8[0][3] = 66; /* zig-zag 3 -> raster 16 */

   /* 2. Non-IDR I-frame must NOT set V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC. */
   h264_pic.flags.is_intra = 1;
   const uint8_t h264_non_idr_i[] = { 0x00, 0x00, 0x00, 0x01, 0x41, 0xb8, 0x00 };
   const uint32_t offs[1] = { 0 };
   CHECK(hk_v4l2_dec_decode_h264(&sess, &dcaps, &h264_sps, &h264_pps, &h264_sm,
                                 &h264_pic, offs, 1, NULL, 0, 0, 64, 64,
                                 false, 8, h264_non_idr_i,
                                 sizeof(h264_non_idr_i), &out_f) == 0);
   CHECK(st.saw_h264_sm);
   CHECK(st.last_h264_sm.scaling_list_4x4[0][4] == 33);
   CHECK(st.last_h264_sm.scaling_list_4x4[0][8] == 44);
   CHECK(st.last_h264_sm.scaling_list_8x8[0][8] == 55);
   CHECK(st.last_h264_sm.scaling_list_8x8[0][16] == 66);
   CHECK(st.saw_h264_dp);
   CHECK(!(st.last_h264_dp.flags & V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC));

   /* IDR slice MUST set V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC. */
   st.saw_h264_dp = false;
   const uint8_t h264_idr[] = { 0x00, 0x00, 0x00, 0x01, 0x65, 0xb8, 0x40 };
   CHECK(hk_v4l2_dec_decode_h264(&sess, &dcaps, &h264_sps, &h264_pps, &h264_sm,
                                 &h264_pic, offs, 1, NULL, 0, 1, 64, 64,
                                 false, 8, h264_idr, sizeof(h264_idr),
                                 &out_f) == 0);
   CHECK(st.saw_h264_dp);
   CHECK((st.last_h264_dp.flags & V4L2_H264_DECODE_PARAM_FLAG_IDR_PIC) != 0);

   /* 3. AV1 loop restoration size/shifts and superres downscaled width. */
   StdVideoAV1SequenceHeader av1_seq;
   StdVideoAV1LoopRestoration av1_lr;
   StdVideoDecodeAV1PictureInfo av1_pic;
   memset(&av1_seq, 0, sizeof(av1_seq));
   memset(&av1_lr, 0, sizeof(av1_lr));
   memset(&av1_pic, 0, sizeof(av1_pic));
   av1_lr.FrameRestorationType[0] = STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER;
   av1_lr.FrameRestorationType[1] = STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER;
   av1_lr.FrameRestorationType[2] = STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER;
   av1_lr.LoopRestorationSize[0] = 2; /* 128 */
   av1_lr.LoopRestorationSize[1] = 1; /* 64 */
   av1_lr.LoopRestorationSize[2] = 1; /* 64 */
   av1_pic.pLoopRestoration = &av1_lr;
   av1_pic.flags.use_superres = 1;
   av1_pic.coded_denom = 3; /* denom = 12 */
   int32_t av1_refs[STD_VIDEO_AV1_REFS_PER_FRAME] = { -1, -1, -1, -1, -1, -1, -1 };
   const uint8_t av1_bs[16] = { 0 };
   const uint32_t av1_toffs[1] = { 0 }, av1_tsizes[1] = { 8 };
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 2, 640, 360,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == 0);
   CHECK(st.saw_av1_fr);
   CHECK(st.last_av1_fr.upscaled_width == 640);
   CHECK(st.last_av1_fr.frame_width_minus_1 == 426);
   CHECK(st.last_av1_fr.loop_restoration.loop_restoration_size[0] == 128);
   CHECK(st.last_av1_fr.loop_restoration.loop_restoration_size[1] == 64);
   CHECK(st.last_av1_fr.loop_restoration.loop_restoration_size[2] == 64);
   CHECK(st.last_av1_fr.loop_restoration.lr_unit_shift == 1);
   CHECK(st.last_av1_fr.loop_restoration.lr_uv_shift == 1);
   CHECK(st.last_av1_fr.loop_restoration.flags &
         V4L2_AV1_LOOP_RESTORATION_FLAG_USES_LR);
   CHECK(st.last_av1_fr.loop_restoration.flags &
         V4L2_AV1_LOOP_RESTORATION_FLAG_USES_CHROMA_LR);

   /* 4. hk_v4l2_dec_submit() resets session on V4L2_BUF_FLAG_ERROR. */
   CHECK(sess.configured && sess.streaming);
   st.inject_dqbuf_cap_error = true;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 3, 640, 360,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == -EIO);
   CHECK(!sess.configured && !sess.streaming);

   hk_v4l2_dec_finish(&sess);
}

static void
test_av1_dpb_and_fgs(void)
{
   /* 1. AV1 8-slot DPB tracking (refresh_frame_flags -> ref_frame_idx). */
   struct mock_dec_state st;
   memset(&st, 0, sizeof(st));
   st.present = true;
   st.has_requests = true;
   st.next_fd = 200;

   struct hk_v4l2_ops ops = {
      .ctx = &st,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_video_decode_caps dcaps;
   CHECK(hk_video_v4l2_dec_probe(&ops, &dcaps));

   struct hk_v4l2_dec_session sess;
   hk_v4l2_dec_init(&sess, &ops);
   struct hk_v4l2_dec_frame_out out_f;

   StdVideoAV1SequenceHeader av1_seq;
   StdVideoDecodeAV1PictureInfo av1_pic;
   memset(&av1_seq, 0, sizeof(av1_seq));
   memset(&av1_pic, 0, sizeof(av1_pic));
   const uint8_t av1_bs[16] = { 0 };
   const uint32_t av1_toffs[1] = { 0 }, av1_tsizes[1] = { 8 };
   int32_t av1_refs[STD_VIDEO_AV1_REFS_PER_FRAME] = { -1, -1, -1, -1, -1, -1, -1 };

   /* Frame 0: key frame refreshing all 8 slots into DPB slot 0. */
   av1_pic.frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY;
   av1_pic.refresh_frame_flags = 0xff;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 0, 64, 64,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == 0);

   /* Frame 1: inter frame refreshing only bitstream slot 2 (0x04) into DPB slot 1. */
   av1_pic.frame_type = STD_VIDEO_AV1_FRAME_TYPE_INTER;
   av1_pic.refresh_frame_flags = 0x04;
   av1_refs[0] = 0;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 1, 64, 64,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == 0);

   /* Frame 2: ref_name_slots[4] = DPB slot 1 -> must map to ref_frame_idx[4] == 2. */
   av1_pic.refresh_frame_flags = 0x08;
   av1_pic.primary_ref_frame = 4;
   av1_refs[4] = 1;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                av1_toffs, av1_tsizes, 1, NULL, 0, 2, 64, 64,
                                false, 8, av1_bs, sizeof(av1_bs), &out_f) == 0);
   CHECK(st.last_av1_fr.ref_frame_idx[4] == 2);
   CHECK(st.last_av1_fr.reference_frame_ts[2] != 0);
   hk_v4l2_dec_finish(&sess);

   /* 2. AV1 Film Grain Synthesis (8-bit NV12 and 10-bit P010). */
   StdVideoAV1FilmGrain fg;
   memset(&fg, 0, sizeof(fg));
   fg.flags.overlap_flag = 1;
   fg.flags.clip_to_restricted_range = 1;
   fg.grain_seed = 1234;
   fg.grain_scaling_minus_8 = 0;
   fg.ar_coeff_lag = 0;
   fg.ar_coeff_shift_minus_6 = 0;
   fg.grain_scale_shift = 0;
   fg.num_y_points = 2;
   fg.point_y_value[0] = 0;
   fg.point_y_scaling[0] = 64;
   fg.point_y_value[1] = 255;
   fg.point_y_scaling[1] = 64;
   fg.num_cb_points = 2;
   fg.point_cb_value[0] = 0;
   fg.point_cb_scaling[0] = 32;
   fg.point_cb_value[1] = 255;
   fg.point_cb_scaling[1] = 32;
   fg.cb_mult = 128;
   fg.cb_luma_mult = 192;
   fg.cb_offset = 256;

   const uint32_t w = 64, h = 64;
   /* 8-bit NV12 */
   uint8_t src_y8[64 * 64], dst_y8[64 * 64];
   uint8_t src_uv8[64 * 32], dst_uv8[64 * 32];
   memset(src_y8, 128, sizeof(src_y8));
   memset(src_uv8, 128, sizeof(src_uv8));
   memset(dst_y8, 0, sizeof(dst_y8));
   memset(dst_uv8, 0, sizeof(dst_uv8));
   hk_av1_apply_film_grain(&fg, w, h, false,
                           src_y8, w, src_uv8, w,
                           dst_y8, w, dst_uv8, w);
   bool src_clean8 = true, diff8 = false, range_ok8 = true;
   for (uint32_t i = 0; i < w * h; i++) {
      if (src_y8[i] != 128) src_clean8 = false;
      if (dst_y8[i] != 128) diff8 = true;
      if (dst_y8[i] < 16 || dst_y8[i] > 235) range_ok8 = false;
   }
   CHECK(src_clean8 && diff8 && range_ok8);

   /* 10-bit P010 */
   uint16_t src_y10[64 * 64], dst_y10[64 * 64];
   uint16_t src_uv10[64 * 32], dst_uv10[64 * 32];
   for (uint32_t i = 0; i < w * h; i++) src_y10[i] = 512u << 6;
   for (uint32_t i = 0; i < w * 32; i++) src_uv10[i] = 512u << 6;
   memset(dst_y10, 0, sizeof(dst_y10));
   memset(dst_uv10, 0, sizeof(dst_uv10));
   hk_av1_apply_film_grain(&fg, w, h, true,
                           (const uint8_t *)src_y10, w * 2,
                           (const uint8_t *)src_uv10, w * 2,
                           (uint8_t *)dst_y10, w * 2,
                           (uint8_t *)dst_uv10, w * 2);
   bool src_clean10 = true, diff10 = false, range_ok10 = true, low6_zero = true;
   for (uint32_t i = 0; i < w * h; i++) {
      if (src_y10[i] != (512u << 6)) src_clean10 = false;
      if (dst_y10[i] != (512u << 6)) diff10 = true;
      uint16_t s = dst_y10[i] >> 6;
      if (s < (16u << 2) || s > (235u << 2)) range_ok10 = false;
      if (dst_y10[i] & 0x3fu) low6_zero = false;
   }
   CHECK(src_clean10 && diff10 && range_ok10 && low6_zero);
}

static void
test_v4l2_dec_review_hardening(void)
{
   struct mock_dec_state st;
   memset(&st, 0, sizeof(st));
   st.present = true;
   st.has_requests = true;
   st.next_fd = 200;

   struct hk_v4l2_ops ops = {
      .ctx = &st,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_video_decode_caps dcaps;
   CHECK(hk_video_v4l2_dec_probe(&ops, &dcaps));

   struct hk_v4l2_dec_session sess;
   hk_v4l2_dec_init(&sess, &ops);

   /* 1. Driver clamping S_FMT to a smaller size must fail configure(). */
   st.shrink_s_fmt = true;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               640, 480, false, 8, NULL) == -EINVAL);
   CHECK(!sess.configured && !sess.streaming);
   st.shrink_s_fmt = false;

   /* 2. Invalid cap_num_planes (0 and > HK_V4L2_MAX_PLANES) must fail. */
   st.force_cap_num_planes = 0xffffffffu; /* maps to 0 in mock */
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               64, 64, false, 8, NULL) == -EINVAL);
   st.force_cap_num_planes = HK_V4L2_MAX_PLANES + 1u;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               64, 64, false, 8, NULL) == -EINVAL);
   st.force_cap_num_planes = 0;

   /* 3. Undersized CAPTURE buffer must fail configure(). */
   st.force_cap_plane_len = 64;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               64, 64, false, 8, NULL) == -EINVAL);
   st.force_cap_plane_len = 0;

   /* 4. 2-plane CAPTURE with distinct plane-1 bytesperline reports uv_stride. */
   st.force_cap_num_planes = 2u;
   st.force_cap_uv_stride = 192u;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               64, 64, false, 8, NULL) == 0);
   struct hk_v4l2_dec_frame_out out_f;
   memset(&out_f, 0, sizeof(out_f));
   const uint8_t dummy_bs[16] = { 0 };
   CHECK(hk_v4l2_dec_submit(&sess, dummy_bs, sizeof(dummy_bs), NULL, 0,
                            0, 0, &out_f) == 0);
   CHECK(out_f.y_stride == 64u);
   CHECK(out_f.uv_stride == 192u);

   /* 5. Oversized bitstream must fail -ENOSPC before advancing next_out_idx
    * or evicting DPB slot 0. */
   uint32_t saved_next = sess.next_out_idx;
   uint64_t saved_ts = hk_v4l2_dec_dpb_timestamp(&sess, 0);
   CHECK(saved_ts != 0);
   static uint8_t huge_bs[2u * 1024u * 1024u];
   CHECK(hk_v4l2_dec_submit(&sess, huge_bs, sizeof(huge_bs), NULL, 0,
                            0, 1, &out_f) == -ENOSPC);
   CHECK(sess.next_out_idx == saved_next);
   CHECK(hk_v4l2_dec_dpb_timestamp(&sess, 0) == saved_ts);
   hk_v4l2_dec_finish(&sess);
   st.force_cap_num_planes = 0;
   st.force_cap_uv_stride = 0;

   /* 6. AV1 out-of-bounds tile_offsets / tile_sizes must fail -EINVAL. */
   hk_v4l2_dec_init(&sess, &ops);
   StdVideoAV1SequenceHeader av1_seq;
   StdVideoDecodeAV1PictureInfo av1_pic;
   memset(&av1_seq, 0, sizeof(av1_seq));
   memset(&av1_pic, 0, sizeof(av1_pic));
   int32_t av1_refs[STD_VIDEO_AV1_REFS_PER_FRAME] = { -1, -1, -1, -1, -1, -1, -1 };
   const uint32_t bad_toffs[1] = { 12 }, bad_tsizes[1] = { 8 };
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                bad_toffs, bad_tsizes, 1, NULL, 0, 0, 64, 64,
                                false, 8, dummy_bs, sizeof(dummy_bs), &out_f) == -EINVAL);
   hk_v4l2_dec_finish(&sess);

   /* 7. Adversarial AV1 FGS parameters must not OOB-read or shift UB. */
   StdVideoAV1FilmGrain bad_fg;
   memset(&bad_fg, 0, sizeof(bad_fg));
   bad_fg.num_y_points = 255;
   bad_fg.num_cb_points = 255;
   bad_fg.num_cr_points = 255;
   bad_fg.grain_scale_shift = 255;
   bad_fg.ar_coeff_shift_minus_6 = 255;
   bad_fg.grain_scaling_minus_8 = 255;
   bad_fg.ar_coeff_lag = 3;
   bad_fg.flags.overlap_flag = 1;
   uint8_t fy_s[32 * 32], fy_d[32 * 32], fuv_s[32 * 16], fuv_d[32 * 16];
   memset(fy_s, 128, sizeof(fy_s));
   memset(fuv_s, 128, sizeof(fuv_s));
   hk_av1_apply_film_grain(&bad_fg, 32, 32, false,
                           fy_s, 32, fuv_s, 32, fy_d, 32, fuv_d, 32);

   /* 8. HEVC PPS tile arrays must convert uint16_t -> __u8 element-by-element. */
   hk_v4l2_dec_init(&sess, &ops);
   StdVideoH265SequenceParameterSet hevc_sps;
   StdVideoH265PictureParameterSet hevc_pps;
   StdVideoDecodeH265PictureInfo hevc_pic;
   memset(&hevc_sps, 0, sizeof(hevc_sps));
   memset(&hevc_pps, 0, sizeof(hevc_pps));
   memset(&hevc_pic, 0, sizeof(hevc_pic));
   hevc_sps.pic_width_in_luma_samples = 64;
   hevc_sps.pic_height_in_luma_samples = 64;
   hevc_sps.chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
   hevc_pps.flags.tiles_enabled_flag = 1;
   hevc_pps.column_width_minus1[0] = 3;
   hevc_pps.column_width_minus1[1] = 5;
   hevc_pps.column_width_minus1[2] = 300; /* clamped to 255 */
   hevc_pps.column_width_minus1[18] = 7;
   hevc_pps.row_height_minus1[0] = 2;
   hevc_pps.row_height_minus1[3] = 512; /* clamped to 255 */
   hevc_pps.row_height_minus1[20] = 9;
   const uint8_t hevc_bs[] = { 0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x80, 0x80 };
   const uint32_t hevc_offs[1] = { 0 };
   st.saw_hevc_pps = false;
   CHECK(hk_v4l2_dec_decode_hevc(&sess, &dcaps, &hevc_sps, &hevc_pps, NULL,
                                 &hevc_pic, hevc_offs, 1, NULL, 0, 0, 64, 64,
                                 false, 8, hevc_bs, sizeof(hevc_bs), &out_f) == 0);
   CHECK(st.saw_hevc_pps);
   CHECK(st.last_hevc_pps.column_width_minus1[0] == 3);
   CHECK(st.last_hevc_pps.column_width_minus1[1] == 5);
   CHECK(st.last_hevc_pps.column_width_minus1[2] == 255);
   CHECK(st.last_hevc_pps.column_width_minus1[18] == 7);
   CHECK(st.last_hevc_pps.row_height_minus1[0] == 2);
   CHECK(st.last_hevc_pps.row_height_minus1[3] == 255);
   CHECK(st.last_hevc_pps.row_height_minus1[20] == 9);
   hk_v4l2_dec_finish(&sess);

   /* 9. AV1 V4L2 film grain point clamping, exact-length pMi*Starts, and
    *    negative cb_offset/cr_offset 10-bit FGS (no shift UB). */
   hk_v4l2_dec_init(&sess, &ops);
   StdVideoAV1FilmGrain fg_clamp;
   memset(&fg_clamp, 0, sizeof(fg_clamp));
   fg_clamp.num_y_points = 255;
   fg_clamp.num_cb_points = 255;
   fg_clamp.num_cr_points = 255;
   fg_clamp.point_y_value[13] = 0xab;
   fg_clamp.point_cb_value[9] = 0xcd;
   fg_clamp.point_cr_value[9] = 0xef;
   fg_clamp.cb_offset = 0;
   fg_clamp.cr_offset = 0;
   fg_clamp.cb_mult = 128;
   fg_clamp.cr_mult = 128;

   uint16_t *mi_cols = malloc(2 * sizeof(uint16_t));
   uint16_t *mi_rows = malloc(2 * sizeof(uint16_t));
   CHECK(mi_cols && mi_rows);
   mi_cols[0] = 0;
   mi_cols[1] = 16;
   mi_rows[0] = 0;
   mi_rows[1] = 16;
   StdVideoAV1TileInfo ti;
   memset(&ti, 0, sizeof(ti));
   ti.TileCols = 2;
   ti.TileRows = 2;
   ti.pMiColStarts = mi_cols;
   ti.pMiRowStarts = mi_rows;

   memset(&av1_seq, 0, sizeof(av1_seq));
   memset(&av1_pic, 0, sizeof(av1_pic));
   av1_pic.pFilmGrain = &fg_clamp;
   av1_pic.pTileInfo = &ti;
   const uint32_t ok_toffs[1] = { 0 }, ok_tsizes[1] = { 8 };
   st.saw_av1_fg = false;
   st.saw_av1_fr = false;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                ok_toffs, ok_tsizes, 1, NULL, 0, 0, 256, 128,
                                false, 8, dummy_bs, sizeof(dummy_bs), &out_f) == 0);
   CHECK(st.saw_av1_fg);
   CHECK(st.last_av1_fg.num_y_points == STD_VIDEO_AV1_MAX_NUM_Y_POINTS);
   CHECK(st.last_av1_fg.num_cb_points == STD_VIDEO_AV1_MAX_NUM_CB_POINTS);
   CHECK(st.last_av1_fg.num_cr_points == STD_VIDEO_AV1_MAX_NUM_CR_POINTS);
   CHECK(st.last_av1_fg.point_y_value[13] == 0xab);
   CHECK(st.last_av1_fg.point_y_value[14] == 0);
   CHECK(st.last_av1_fg.point_cb_value[9] == 0xcd);
   CHECK(st.last_av1_fg.point_cb_value[10] == 0);
   CHECK(st.last_av1_fg.point_cr_value[9] == 0xef);
   CHECK(st.last_av1_fg.point_cr_value[10] == 0);
   CHECK(st.saw_av1_fr);
   CHECK(st.last_av1_fr.tile_info.mi_col_starts[0] == 0);
   CHECK(st.last_av1_fr.tile_info.mi_col_starts[1] == 16);
   CHECK(st.last_av1_fr.tile_info.mi_col_starts[2] == 64);
   CHECK(st.last_av1_fr.tile_info.mi_row_starts[0] == 0);
   CHECK(st.last_av1_fr.tile_info.mi_row_starts[1] == 16);
   CHECK(st.last_av1_fr.tile_info.mi_row_starts[2] == 32);
   free(mi_cols);
   free(mi_rows);

   /* 10. AV1 seq max_frame_width_minus_1 exceeding codec caps must fail. */
   av1_pic.pTileInfo = NULL;
   av1_seq.max_frame_width_minus_1 = 65535;
   CHECK(hk_v4l2_dec_decode_av1(&sess, &dcaps, &av1_seq, &av1_pic, av1_refs, 0,
                                ok_toffs, ok_tsizes, 1, NULL, 0, 0, 64, 64,
                                false, 8, dummy_bs, sizeof(dummy_bs), &out_f) == -EINVAL);
   hk_v4l2_dec_finish(&sess);

   /* 11. 10-bit FGS with cb_offset/cr_offset < 256 (negative * (1 << bd_shift)). */
   uint16_t fy10_s[32 * 32], fy10_d[32 * 32], fuv10_s[32 * 16], fuv10_d[32 * 16];
   for (uint32_t i = 0; i < 32 * 32; i++)
      fy10_s[i] = 512u << 6;
   for (uint32_t i = 0; i < 32 * 16; i++)
      fuv10_s[i] = 512u << 6;
   fg_clamp.point_cb_scaling[0] = 32;
   fg_clamp.point_cr_scaling[0] = 32;
   hk_av1_apply_film_grain(&fg_clamp, 32, 32, true,
                           (const uint8_t *)fy10_s, 32 * 2,
                           (const uint8_t *)fuv10_s, 32 * 2,
                           (uint8_t *)fy10_d, 32 * 2,
                           (uint8_t *)fuv10_d, 32 * 2);

   /* 12. Odd-width UV stride validation (width = 63, height = 63). */
   hk_v4l2_dec_init(&sess, &ops);
   st.force_cap_y_stride = 63u;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               63, 63, false, 8, NULL) == -EINVAL);
   st.force_cap_y_stride = 64u;
   CHECK(hk_v4l2_dec_configure(&sess, &dcaps, V4L2_PIX_FMT_AV1_FRAME,
                               63, 63, false, 8, NULL) == 0);
   CHECK(hk_v4l2_dec_submit(&sess, dummy_bs, sizeof(dummy_bs), NULL, 0,
                            0, 0, &out_f) == 0);
   CHECK(out_f.y_row_bytes == 63u);
   CHECK(out_f.uv_row_bytes == 64u);
   CHECK(out_f.uv_stride == 64u);
   hk_v4l2_dec_finish(&sess);
   st.force_cap_y_stride = 0;

   /* Odd-width FGS with uv_stride = 64. */
   uint8_t oy_s[63 * 63], oy_d[63 * 63], ouv_s[64 * 32], ouv_d[64 * 32];
   memset(oy_s, 128, sizeof(oy_s));
   memset(ouv_s, 128, sizeof(ouv_s));
   hk_av1_apply_film_grain(&fg_clamp, 63, 63, false,
                           oy_s, 63, ouv_s, 64, oy_d, 63, ouv_d, 64);

   /* 13. VP9 header deltas > UINT16_MAX must fail -EINVAL. */
   hk_v4l2_dec_init(&sess, &ops);
   StdVideoDecodeVP9PictureInfo vp9_pic;
   memset(&vp9_pic, 0, sizeof(vp9_pic));
   int32_t vp9_refs[STD_VIDEO_VP9_REFS_PER_FRAME] = { -1, -1, -1 };
   static uint8_t vp9_big[70016];
   CHECK(hk_v4l2_dec_decode_vp9(&sess, &dcaps, &vp9_pic, vp9_refs,
                                0, 70000, 70008, NULL, 0, 0, 64, 64,
                                false, 8, vp9_big, sizeof(vp9_big),
                                &out_f) == -EINVAL);
   hk_v4l2_dec_finish(&sess);
}

static void
test_v4l2_dec_cmd_validation(void)
{
   struct mock_dec_state st;
   memset(&st, 0, sizeof(st));
   st.present = true;
   st.has_requests = true;
   st.next_fd = 200;
   struct hk_v4l2_ops ops = {
      .ctx = &st,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   CHECK(hk_video_v4l2_dec_probe(&ops, &pdev.video_decode));
   pdev.queue_family_count = 2;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_VIDEO_DECODE_BIT_KHR,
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

   VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 1,
   };
   VkCommandPool cpool_h = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pool_ci, NULL, &cpool_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_pool, cpool, cpool_h);

   /* Minimal H.264 and AV1 decode sessions. */
   struct hk_video_session h264_sess, av1_sess;
   memset(&h264_sess, 0, sizeof(h264_sess));
   memset(&av1_sess, 0, sizeof(av1_sess));
   h264_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   h264_sess.vk.base.device = &dev.vk;
   h264_sess.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
   h264_sess.vk.max_coded = (VkExtent2D){ 256, 256 };
   h264_sess.vk.luma_bit_depth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   h264_sess.vk.max_dpb_slots = 4;
   h264_sess.is_decode = true;
   simple_mtx_init(&h264_sess.lock, mtx_plain);
   hk_v4l2_dec_init(&h264_sess.v4l2_dec, &ops);

   av1_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   av1_sess.vk.base.device = &dev.vk;
   av1_sess.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
   av1_sess.vk.max_coded = (VkExtent2D){ 256, 256 };
   av1_sess.vk.luma_bit_depth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   av1_sess.vk.max_dpb_slots = 4;
   av1_sess.is_decode = true;
   simple_mtx_init(&av1_sess.lock, mtx_plain);
   hk_v4l2_dec_init(&av1_sess.v4l2_dec, &ops);

   struct vk_video_session_parameters bad_params;
   memset(&bad_params, 0, sizeof(bad_params));
   bad_params.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_PARAMETERS_KHR;
   bad_params.base.device = &dev.vk;
   bad_params.op = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;

   VkQueryPoolCreateInfo qp_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR,
      .queryCount = 3,
   };
   VkQueryPool qp_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_ci, NULL, &qp_h) == VK_SUCCESS);

   uint8_t src_mem_storage[64] = { 0 };
   struct hk_device_memory src_mem = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_DEVICE_MEMORY, .device = &dev.vk },
              .size = sizeof(src_mem_storage) },
      .copy_map = src_mem_storage,
   };
   struct hk_buffer src_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = 64,
              .usage = VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR },
      .bound_mem = &src_mem,
      .bound_offset = 0,
   };
   struct hk_buffer oob_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = 64,
              .usage = VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR },
      .bound_mem = &src_mem,
      .bound_offset = 48, /* bound_offset + range(32) > mem.size(64) */
   };

   struct vk_command_buffer *vk_cmd = NULL;
   CHECK(hk_cmd_buffer_ops.create(&cpool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                  &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VkCommandBuffer cmd_h = hk_cmd_buffer_to_handle(cmd);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(hk_BeginCommandBuffer(cmd_h, &bi) == VK_SUCCESS);
   hk_CmdResetQueryPool(cmd_h, qp_h, 0, 3);

   /* Case A: H.264 decode session + mismatched AV1 picture info pNext. */
   VkVideoBeginCodingInfoKHR vb_h264 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&h264_sess),
      .videoSessionParameters =
         vk_video_session_parameters_to_handle(&bad_params),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_h264);
   StdVideoDecodeAV1PictureInfo av1_std;
   memset(&av1_std, 0, sizeof(av1_std));
   VkVideoInlineQueryInfoKHR iq0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_h,
      .firstQuery = 0,
      .queryCount = 1,
   };
   VkVideoDecodeAV1PictureInfoKHR av1_pinfo = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
      .pNext = &iq0,
      .pStdPictureInfo = &av1_std,
   };
   VkVideoDecodeInfoKHR dec0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
      .pNext = &av1_pinfo,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .srcBufferOffset = 0,
      .srcBufferRange = 16,
      .dstPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 64, 64 },
      },
   };
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   /* Case B: AV1 decode session + H.264 session parameters (union mismatch). */
   VkVideoBeginCodingInfoKHR vb_av1 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&av1_sess),
      .videoSessionParameters =
         vk_video_session_parameters_to_handle(&bad_params),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_av1);
   VkVideoInlineQueryInfoKHR iq1 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_h,
      .firstQuery = 1,
      .queryCount = 1,
   };
   av1_pinfo.pNext = &iq1;
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);

   /* Case C: source buffer bound_offset + range exceeds backing memory. */
   VkVideoInlineQueryInfoKHR iq2 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_h,
      .firstQuery = 2,
      .queryCount = 1,
   };
   av1_pinfo.pNext = &iq2;
   dec0.srcBuffer = hk_buffer_to_handle(&oob_buf);
   dec0.srcBufferRange = 32;
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   CHECK(hk_EndCommandBuffer(cmd_h) == VK_SUCCESS);
   CHECK(hk_video_execute_cmd_buffer(&dev, cmd) == VK_SUCCESS);

   int32_t statuses[3] = { 0, 0, 0 };
   CHECK(hk_GetQueryPoolResults(dev_h, qp_h, 0, 3, sizeof(statuses), statuses,
                                sizeof(statuses[0]),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   CHECK(statuses[0] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(statuses[1] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(statuses[2] == VK_QUERY_RESULT_STATUS_ERROR_KHR);

   hk_cmd_buffer_ops.destroy(vk_cmd);
   hk_DestroyQueryPool(dev_h, qp_h, NULL);

   /* Case D: hk_video_validate_profile() with NULL pNext on all 4 decode
    * codecs must fail cleanly instead of crashing in vk_video_is_profile_supported(). */
   const VkVideoCodecOperationFlagBitsKHR dec_ops[4] = {
      VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
      VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
      VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
      VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR,
   };
   for (unsigned i = 0; i < 4; i++) {
      VkVideoProfileInfoKHR prof = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
         .pNext = NULL,
         .videoCodecOperation = dec_ops[i],
         .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
         .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
         .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
      };
      CHECK(hk_video_validate_profile(&pdev, &prof) ==
            VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR);
   }

   /* Case E: referenceSlotCount > 0 with pReferenceSlots == NULL must not crash. */
   struct hk_v4l2_dec_session null_ref_sess;
   hk_v4l2_dec_init(&null_ref_sess, &ops);
   struct hk_v4l2_dec_frame_out out_f;
   StdVideoH264SequenceParameterSet h264_sps;
   StdVideoH264PictureParameterSet h264_pps;
   StdVideoDecodeH264PictureInfo h264_pic;
   memset(&h264_sps, 0, sizeof(h264_sps));
   memset(&h264_pps, 0, sizeof(h264_pps));
   memset(&h264_pic, 0, sizeof(h264_pic));
   const uint8_t h264_bs[] = { 0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x80, 0x40 };
   const uint32_t offs0[1] = { 0 };
   CHECK(hk_v4l2_dec_decode_h264(&null_ref_sess, &pdev.video_decode,
                                 &h264_sps, &h264_pps, NULL, &h264_pic,
                                 offs0, 1, NULL, 4, 0, 64, 64, false, 8,
                                 h264_bs, sizeof(h264_bs), &out_f) == 0);
   StdVideoH265SequenceParameterSet hevc_sps;
   StdVideoH265PictureParameterSet hevc_pps;
   StdVideoDecodeH265PictureInfo hevc_pic;
   memset(&hevc_sps, 0, sizeof(hevc_sps));
   memset(&hevc_pps, 0, sizeof(hevc_pps));
   memset(&hevc_pic, 0, sizeof(hevc_pic));
   hevc_sps.pic_width_in_luma_samples = 64;
   hevc_sps.pic_height_in_luma_samples = 64;
   hevc_sps.chroma_format_idc = STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
   const uint8_t hevc_bs[] = { 0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x80 };
   CHECK(hk_v4l2_dec_decode_hevc(&null_ref_sess, &pdev.video_decode,
                                 &hevc_sps, &hevc_pps, NULL, &hevc_pic,
                                 offs0, 1, NULL, 4, 0, 64, 64, false, 8,
                                 hevc_bs, sizeof(hevc_bs), &out_f) == 0);
   hk_v4l2_dec_finish(&null_ref_sess);

   /* Case F: inline query bounds / uint32_t wraparound, NULL pReferenceSlots
    * in CmdDecodeVideoKHR, baseArrayLayer saturation, and encode union safety. */
   VkQueryPoolCreateInfo qp2_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR,
      .queryCount = 4,
   };
   VkQueryPool qp2_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp2_ci, NULL, &qp2_h) == VK_SUCCESS);

   struct hk_video_session hevc_enc_sess;
   memset(&hevc_enc_sess, 0, sizeof(hevc_enc_sess));
   hevc_enc_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   hevc_enc_sess.vk.base.device = &dev.vk;
   hevc_enc_sess.vk.op = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
   hevc_enc_sess.is_decode = false;
   simple_mtx_init(&hevc_enc_sess.lock, mtx_plain);
   hk_v4l2_enc_init(&hevc_enc_sess.v4l2, &ops);

   struct hk_image dst_img;
   struct hk_image_view dst_view;
   struct hk_device_memory dst_mem;
   uint8_t *dst_raw = NULL;
   init_mock_nv12_image(&dev, &dst_img, &dst_view, &dst_mem, &dst_raw,
                        64, 64, AIL_TILING_LINEAR, 0, 0);
   dst_view.vk.base_array_layer = 1; /* + UINT32_MAX must saturate, not wrap */

   CHECK(hk_cmd_buffer_ops.create(&cpool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                  &vk_cmd) == VK_SUCCESS);
   cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   cmd_h = hk_cmd_buffer_to_handle(cmd);
   CHECK(hk_BeginCommandBuffer(cmd_h, &bi) == VK_SUCCESS);
   hk_CmdResetQueryPool(cmd_h, qp2_h, 0, 4);

   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_av1);
   /* queryCount = UINT32_MAX -> dropped cleanly (query 0 stays NOT_READY). */
   VkVideoInlineQueryInfoKHR iq_huge = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp2_h,
      .firstQuery = 0,
      .queryCount = UINT32_MAX,
   };
   av1_pinfo.pNext = &iq_huge;
   dec0.srcBuffer = hk_buffer_to_handle(&src_buf);
   dec0.srcBufferRange = 16;
   dec0.referenceSlotCount = 4;
   dec0.pReferenceSlots = NULL;
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);

   /* firstQuery = UINT32_MAX, queryCount = 2 -> dropped (no wrap to query 0). */
   VkVideoInlineQueryInfoKHR iq_wrap = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp2_h,
      .firstQuery = UINT32_MAX,
      .queryCount = 2,
   };
   av1_pinfo.pNext = &iq_wrap;
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);

   /* baseArrayLayer = UINT32_MAX + view.base_array_layer = 1 -> ERROR_KHR (not 0). */
   VkVideoInlineQueryInfoKHR iq_layer = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp2_h,
      .firstQuery = 1,
      .queryCount = 1,
   };
   av1_pinfo.pNext = &iq_layer;
   dec0.dstPictureResource.imageViewBinding = hk_image_view_to_handle(&dst_view);
   dec0.dstPictureResource.baseArrayLayer = UINT32_MAX;
   hk_CmdDecodeVideoKHR(cmd_h, &dec0);

   /* Decode session passed to CmdEncodeVideoKHR must be safely ignored. */
   VkVideoEncodeInfoKHR enc_bad = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
      .dstBuffer = hk_buffer_to_handle(&src_buf),
      .dstBufferRange = 64,
      .srcPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 64, 64 },
         .imageViewBinding = hk_image_view_to_handle(&dst_view),
      },
   };
   hk_CmdEncodeVideoKHR(cmd_h, &enc_bad);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   /* H.265 encode session + mismatched H.264 encode pNext & mismatched params. */
   VkVideoBeginCodingInfoKHR vb_enc = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&hevc_enc_sess),
      .videoSessionParameters =
         vk_video_session_parameters_to_handle(&bad_params),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_enc);
   StdVideoEncodeH264PictureInfo h264_enc_std;
   memset(&h264_enc_std, 0, sizeof(h264_enc_std));
   VkVideoInlineQueryInfoKHR iq_enc0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp2_h,
      .firstQuery = 2,
      .queryCount = 1,
   };
   VkVideoEncodeH264PictureInfoKHR h264_enc_pi = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR,
      .pNext = &iq_enc0,
      .pStdPictureInfo = &h264_enc_std,
   };
   enc_bad.pNext = &h264_enc_pi;
   hk_CmdEncodeVideoKHR(cmd_h, &enc_bad);

   /* H.265 encode session + matching H.265 pNext, but mismatched bad_params. */
   StdVideoEncodeH265PictureInfo h265_enc_std;
   memset(&h265_enc_std, 0, sizeof(h265_enc_std));
   VkVideoInlineQueryInfoKHR iq_enc1 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp2_h,
      .firstQuery = 3,
      .queryCount = 1,
   };
   VkVideoEncodeH265PictureInfoKHR h265_enc_pi = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR,
      .pNext = &iq_enc1,
      .pStdPictureInfo = &h265_enc_std,
   };
   enc_bad.pNext = &h265_enc_pi;
   hk_CmdEncodeVideoKHR(cmd_h, &enc_bad);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   CHECK(hk_EndCommandBuffer(cmd_h) == VK_SUCCESS);
   CHECK(hk_video_execute_cmd_buffer(&dev, cmd) == VK_SUCCESS);

   int32_t q0 = 99;
   CHECK(hk_GetQueryPoolResults(dev_h, qp2_h, 0, 1, sizeof(q0), &q0,
                                sizeof(q0),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_NOT_READY);
   CHECK(q0 == VK_QUERY_RESULT_STATUS_NOT_READY_KHR);

   int32_t q123[3] = { 0, 0, 0 };
   CHECK(hk_GetQueryPoolResults(dev_h, qp2_h, 1, 3, sizeof(q123), q123,
                                sizeof(q123[0]),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   CHECK(q123[0] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(q123[1] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(q123[2] == VK_QUERY_RESULT_STATUS_ERROR_KHR);

   free(dst_raw);
   hk_cmd_buffer_ops.destroy(vk_cmd);
   hk_DestroyQueryPool(dev_h, qp2_h, NULL);
   hk_v4l2_enc_finish(&hevc_enc_sess.v4l2);
   simple_mtx_destroy(&hevc_enc_sess.lock);
   hk_DestroyCommandPool(dev_h, cpool_h, NULL);
   hk_v4l2_dec_finish(&h264_sess.v4l2_dec);
   hk_v4l2_dec_finish(&av1_sess.v4l2_dec);
   simple_mtx_destroy(&h264_sess.lock);
   simple_mtx_destroy(&av1_sess.lock);
}

static void
test_video_encode_and_query_hardening(void)
{
   struct mock_v4l2_env env;
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   struct hk_v4l2_ops enc_ops = make_mock_ops(&env);

   struct mock_dec_state dst;
   memset(&dst, 0, sizeof(dst));
   dst.present = true;
   dst.has_requests = true;
   dst.next_fd = 200;
   struct hk_v4l2_ops dec_ops = {
      .ctx = &dst,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   CHECK(hk_video_v4l2_probe(&enc_ops, &pdev.video_encode));
   CHECK(hk_video_v4l2_dec_probe(&dec_ops, &pdev.video_decode));
   pdev.queue_family_count = 2;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR | VK_QUEUE_VIDEO_DECODE_BIT_KHR,
      .queue_count = 1,
   };
   VkPhysicalDevice pdev_h = hk_physical_device_to_handle(&pdev);

   /* Nit: profileCount > 0 with pProfiles == NULL must not crash. */
   VkVideoProfileListInfoKHR null_profs = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
      .profileCount = 1,
      .pProfiles = NULL,
   };
   VkPhysicalDeviceVideoFormatInfoKHR vfi = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR,
      .pNext = &null_profs,
      .imageUsage = VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR,
   };
   uint32_t fmt_count = 0;
   CHECK(hk_GetPhysicalDeviceVideoFormatPropertiesKHR(pdev_h, &vfi, &fmt_count,
                                                      NULL) ==
         VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   /* Nit: decode profile rejected by EncodeQualityLevelPropertiesKHR. */
   VkVideoDecodeH264ProfileInfoKHR h264_dec_p = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
      .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN,
   };
   VkVideoProfileInfoKHR dec_prof = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
      .pNext = &h264_dec_p,
      .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
      .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
      .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
      .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
   };
   VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR ql_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR,
      .pVideoProfile = &dec_prof,
      .qualityLevel = 0,
   };
   VkVideoEncodeQualityLevelPropertiesKHR ql_props = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_PROPERTIES_KHR,
   };
   CHECK(hk_GetPhysicalDeviceVideoEncodeQualityLevelPropertiesKHR(
            pdev_h, &ql_info, &ql_props) ==
         VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR);

   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G17P;
   dev.v4l2_ops = &enc_ops;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice dev_h = hk_device_to_handle(&dev);

   VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 1,
   };
   VkCommandPool cpool_h = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pool_ci, NULL, &cpool_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_pool, cpool, cpool_h);

   struct hk_video_session enc_sess, dec_sess;
   memset(&enc_sess, 0, sizeof(enc_sess));
   memset(&dec_sess, 0, sizeof(dec_sess));
   enc_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   enc_sess.vk.base.device = &dev.vk;
   enc_sess.vk.op = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
   enc_sess.is_decode = false;
   simple_mtx_init(&enc_sess.lock, mtx_plain);
   hk_v4l2_enc_init(&enc_sess.v4l2, &enc_ops);

   dec_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   dec_sess.vk.base.device = &dev.vk;
   dec_sess.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
   dec_sess.vk.max_coded = (VkExtent2D){ 256, 256 };
   dec_sess.vk.luma_bit_depth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   dec_sess.is_decode = true;
   simple_mtx_init(&dec_sess.lock, mtx_plain);
   hk_v4l2_dec_init(&dec_sess.v4l2_dec, &dec_ops);

   VkQueryPoolCreateInfo qp_st_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR,
      .queryCount = 4,
   };
   VkQueryPool qp_st_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_st_ci, NULL, &qp_st_h) == VK_SUCCESS);

   VkQueryPoolCreateInfo qp_fb_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
      .queryCount = 2,
   };
   VkQueryPool qp_fb_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_fb_ci, NULL, &qp_fb_h) == VK_SUCCESS);

   /* Mock non-video (occlusion) query pool. */
   uint8_t occ_storage[128] = { 0 };
   struct hk_query_pool occ_pool;
   memset(&occ_pool, 0, sizeof(occ_pool));
   occ_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   occ_pool.vk.base.device = &dev.vk;
   occ_pool.vk.query_type = VK_QUERY_TYPE_OCCLUSION;
   occ_pool.vk.query_count = 4;
   occ_pool.query_start = 16;
   occ_pool.query_stride = 16;
   occ_pool.host_storage = occ_storage;

   /* Direct helper guards reject non-video query pool. */
   hk_video_query_reset_host(&occ_pool, 0, 4);
   hk_video_query_write_result(&occ_pool, 0, 0, 123,
                               VK_QUERY_RESULT_STATUS_COMPLETE_KHR);
   uint64_t dummy_dst = 0;
   CHECK(!hk_video_query_read_cpu(&occ_pool, 0, &dummy_dst,
                                  VK_QUERY_RESULT_64_BIT, true));
   for (size_t i = 0; i < sizeof(occ_storage); i++)
      CHECK(occ_storage[i] == 0);

   struct hk_image src_img;
   struct hk_image_view src_view;
   struct hk_device_memory src_mem;
   uint8_t *src_raw = NULL;
   init_mock_nv12_image(&dev, &src_img, &src_view, &src_mem, &src_raw,
                        320, 240, AIL_TILING_LINEAR, 16, 128);

   uint8_t bs_storage[64] = { 0 };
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
   struct hk_buffer oob_dst_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = sizeof(bs_storage),
              .usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR },
      .bound_mem = &bs_mem,
      .bound_offset = sizeof(bs_storage) + 16, /* past backing memory */
   };

   uint8_t qcopy_storage[16];
   memset(qcopy_storage, 0xaa, sizeof(qcopy_storage));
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
      .bound_offset = 12, /* only 4 bytes remaining (< 8-byte 64-bit status) */
   };

   struct vk_command_buffer *vk_cmd = NULL;
   CHECK(hk_cmd_buffer_ops.create(&cpool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                  &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VkCommandBuffer cmd_h = hk_cmd_buffer_to_handle(cmd);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(hk_BeginCommandBuffer(cmd_h, &bi) == VK_SUCCESS);
   hk_CmdResetQueryPool(cmd_h, qp_st_h, 0, 4);

   VkVideoBeginCodingInfoKHR vb_enc = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&enc_sess),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_enc);

   /* 1. Encode src_img out-of-bounds baseArrayLayer -> ERROR_KHR (no SIGSEGV). */
   VkVideoInlineQueryInfoKHR iq0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_st_h,
      .firstQuery = 0,
      .queryCount = 1,
   };
   VkVideoEncodeInfoKHR enc_oob = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
      .pNext = &iq0,
      .dstBuffer = hk_buffer_to_handle(&bs_buf),
      .dstBufferRange = sizeof(bs_storage),
      .srcPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 320, 240 },
         .baseArrayLayer = UINT32_MAX,
         .imageViewBinding = hk_image_view_to_handle(&src_view),
      },
   };
   hk_CmdEncodeVideoKHR(cmd_h, &enc_oob);

   /* 2. Encode negative codedOffset -> ERROR_KHR. */
   VkVideoInlineQueryInfoKHR iq1 = iq0;
   iq1.firstQuery = 1;
   enc_oob.pNext = &iq1;
   enc_oob.srcPictureResource.baseArrayLayer = 0;
   enc_oob.srcPictureResource.codedOffset = (VkOffset2D){ -1, 0 };
   hk_CmdEncodeVideoKHR(cmd_h, &enc_oob);

   /* 3. Encode dst_buf bound_offset past backing memory -> ERROR_KHR. */
   VkVideoInlineQueryInfoKHR iq2 = iq0;
   iq2.firstQuery = 2;
   enc_oob.pNext = &iq2;
   enc_oob.dstBuffer = hk_buffer_to_handle(&oob_dst_buf);
   enc_oob.srcPictureResource.codedOffset = (VkOffset2D){ 0, 0 };
   hk_CmdEncodeVideoKHR(cmd_h, &enc_oob);

   /* 4. Non-video (occlusion) inline query pool on encode -> ignored. */
   VkVideoInlineQueryInfoKHR iq_occ = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = hk_query_pool_to_handle(&occ_pool),
      .firstQuery = 0,
      .queryCount = 1,
   };
   enc_oob.pNext = &iq_occ;
   enc_oob.dstBuffer = hk_buffer_to_handle(&bs_buf);
   hk_CmdEncodeVideoKHR(cmd_h, &enc_oob);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   /* 5. Non-video and encode-feedback inline query pools on decode -> ignored. */
   VkVideoBeginCodingInfoKHR vb_dec = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&dec_sess),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_dec);
   StdVideoDecodeAV1PictureInfo av1_std;
   memset(&av1_std, 0, sizeof(av1_std));
   VkVideoDecodeAV1PictureInfoKHR av1_pi = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
      .pNext = &iq_occ,
      .pStdPictureInfo = &av1_std,
   };
   VkVideoDecodeInfoKHR dec_q = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
      .pNext = &av1_pi,
      .srcBuffer = hk_buffer_to_handle(&bs_buf),
      .srcBufferRange = 16,
      .dstPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 64, 64 },
      },
   };
   hk_CmdDecodeVideoKHR(cmd_h, &dec_q);

   VkVideoInlineQueryInfoKHR iq_fb = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_fb_h,
      .firstQuery = 0,
      .queryCount = 1,
   };
   av1_pi.pNext = &iq_fb;
   hk_CmdDecodeVideoKHR(cmd_h, &dec_q);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   /* 6. Copy query wraparound & undersized dst buffer checks. */
   hk_CmdCopyQueryPoolResults(cmd_h, qp_st_h, UINT32_MAX, 2,
                              hk_buffer_to_handle(&qcopy_buf), 0, 8,
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);
   hk_CmdCopyQueryPoolResults(cmd_h, qp_st_h, 0, 4,
                              hk_buffer_to_handle(&qcopy_buf), 0,
                              UINT64_MAX / 2,
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);
   hk_CmdCopyQueryPoolResults(cmd_h, qp_st_h, 0, 1,
                              hk_buffer_to_handle(&qcopy_buf), 0, 8,
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);

   CHECK(hk_EndCommandBuffer(cmd_h) == VK_SUCCESS);
   CHECK(hk_video_execute_cmd_buffer(&dev, cmd) == VK_SUCCESS);

   int32_t sts[3] = { 0, 0, 0 };
   CHECK(hk_GetQueryPoolResults(dev_h, qp_st_h, 0, 3, sizeof(sts), sts,
                                sizeof(sts[0]),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   CHECK(sts[0] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(sts[1] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(sts[2] == VK_QUERY_RESULT_STATUS_ERROR_KHR);

   for (size_t i = 0; i < sizeof(occ_storage); i++)
      CHECK(occ_storage[i] == 0);
   for (size_t i = 0; i < sizeof(qcopy_storage); i++)
      CHECK(qcopy_storage[i] == 0xaa);

   free(src_raw);
   hk_cmd_buffer_ops.destroy(vk_cmd);
   hk_DestroyQueryPool(dev_h, qp_fb_h, NULL);
   hk_DestroyQueryPool(dev_h, qp_st_h, NULL);
   hk_v4l2_enc_finish(&enc_sess.v4l2);
   hk_v4l2_dec_finish(&dec_sess.v4l2_dec);
   simple_mtx_destroy(&enc_sess.lock);
   simple_mtx_destroy(&dec_sess.lock);
   hk_DestroyCommandPool(dev_h, cpool_h, NULL);
}

static void
test_video_followup_defense_in_depth(void)
{
   struct mock_v4l2_env env;
   memset(&env, 0, sizeof(env));
   env.node_count = 1;
   env.nodes[0] = make_full_ave_node("/dev/video0");
   struct hk_v4l2_ops enc_ops = make_mock_ops(&env);

   struct mock_dec_state dst;
   memset(&dst, 0, sizeof(dst));
   dst.present = true;
   dst.has_requests = true;
   dst.next_fd = 200;
   dst.full_bus_info = true; /* non-NUL-terminated 32-byte bus_info */
   struct hk_v4l2_ops dec_ops = {
      .ctx = &dst,
      .open = mock_dec_open,
      .close = mock_dec_close,
      .ioctl = mock_dec_ioctl,
      .mmap = mock_dec_mmap,
      .munmap = mock_dec_munmap,
      .poll = mock_dec_poll,
      .enum_devices = mock_dec_enum_devices,
   };

   struct hk_physical_device pdev;
   memset(&pdev, 0, sizeof(pdev));
   pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   CHECK(hk_video_v4l2_probe(&enc_ops, &pdev.video_encode));
   /* 1. Non-NUL-terminated 32-byte bus_info matches safely without OOB read. */
   CHECK(hk_video_v4l2_dec_probe(&dec_ops, &pdev.video_decode));
   dst.full_bus_info = false;
   pdev.queue_family_count = 2;
   pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = 1,
   };
   pdev.queue_families[1] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR | VK_QUEUE_VIDEO_DECODE_BIT_KHR,
      .queue_count = 1,
   };

   /* 2. VP9 zero and oversized dimensions rejected before width - 1u. */
   struct hk_v4l2_dec_session vp9_sess;
   hk_v4l2_dec_init(&vp9_sess, &dec_ops);
   StdVideoDecodeVP9PictureInfo vp9_pic;
   memset(&vp9_pic, 0, sizeof(vp9_pic));
   int32_t vp9_refs[STD_VIDEO_VP9_REFS_PER_FRAME] = { -1, -1, -1 };
   const uint8_t vp9_bs[16] = { 0 };
   struct hk_v4l2_dec_frame_out out_f;
   CHECK(hk_v4l2_dec_decode_vp9(&vp9_sess, &pdev.video_decode, &vp9_pic,
                                vp9_refs, 0, 4, 8, NULL, 0, 0, 0, 64, false,
                                8, vp9_bs, sizeof(vp9_bs), &out_f) == -EINVAL);
   CHECK(hk_v4l2_dec_decode_vp9(&vp9_sess, &pdev.video_decode, &vp9_pic,
                                vp9_refs, 0, 4, 8, NULL, 0, 0, 64, 0, false,
                                8, vp9_bs, sizeof(vp9_bs), &out_f) == -EINVAL);
   CHECK(hk_v4l2_dec_decode_vp9(&vp9_sess, &pdev.video_decode, &vp9_pic,
                                vp9_refs, 0, 4, 8, NULL, 0, 0, 65537, 64,
                                false, 8, vp9_bs, sizeof(vp9_bs),
                                &out_f) == -EINVAL);
   hk_v4l2_dec_finish(&vp9_sess);

   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G17P;
   dev.v4l2_ops = &enc_ops;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice dev_h = hk_device_to_handle(&dev);

   VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 1,
   };
   VkCommandPool cpool_h = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pool_ci, NULL, &cpool_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_pool, cpool, cpool_h);

   VkQueryPoolCreateInfo qp_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR,
      .queryCount = 2,
   };
   VkQueryPool qp_h = VK_NULL_HANDLE;
   CHECK(hk_CreateQueryPool(dev_h, &qp_ci, NULL, &qp_h) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, qp, qp_h);

   /* 3. Unaligned hk_CmdCopyQueryPoolResults (dstOffset = 1, stride = 9). */
   hk_video_query_reset_host(qp, 0, 2);
   hk_video_query_write_result(qp, 0, 0, 0,
                               VK_QUERY_RESULT_STATUS_COMPLETE_KHR);
   hk_video_query_write_result(qp, 1, 0, 0,
                               VK_QUERY_RESULT_STATUS_ERROR_KHR);

   uint8_t ucopy_storage[32];
   memset(ucopy_storage, 0xcc, sizeof(ucopy_storage));
   struct hk_device_memory ucopy_mem = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_DEVICE_MEMORY, .device = &dev.vk },
              .size = sizeof(ucopy_storage) },
      .copy_map = ucopy_storage,
   };
   struct hk_buffer ucopy_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = sizeof(ucopy_storage),
              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT },
      .bound_mem = &ucopy_mem,
      .bound_offset = 0,
   };

   /* 4. Multisampled and AX03 planes rejected on encode and decode copyout. */
   struct hk_video_session enc_sess, dec_sess;
   memset(&enc_sess, 0, sizeof(enc_sess));
   memset(&dec_sess, 0, sizeof(dec_sess));
   enc_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   enc_sess.vk.base.device = &dev.vk;
   enc_sess.vk.op = VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
   enc_sess.is_decode = false;
   simple_mtx_init(&enc_sess.lock, mtx_plain);
   hk_v4l2_enc_init(&enc_sess.v4l2, &enc_ops);

   dec_sess.vk.base.type = VK_OBJECT_TYPE_VIDEO_SESSION_KHR;
   dec_sess.vk.base.device = &dev.vk;
   dec_sess.vk.op = VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
   dec_sess.vk.max_coded = (VkExtent2D){ 128, 128 };
   dec_sess.vk.luma_bit_depth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR;
   dec_sess.vk.max_dpb_slots = 4;
   dec_sess.is_decode = true;
   simple_mtx_init(&dec_sess.lock, mtx_plain);
   hk_v4l2_dec_init(&dec_sess.v4l2_dec, &dec_ops);

   struct hk_image ms_img, ax03_img;
   struct hk_image_view ms_view, ax03_view;
   struct hk_device_memory ms_mem, ax03_mem;
   uint8_t *ms_raw = NULL, *ax03_raw = NULL;
   init_mock_nv12_image(&dev, &ms_img, &ms_view, &ms_mem, &ms_raw,
                        320, 240, AIL_TILING_LINEAR, 0x5a, 0x5a);
   init_mock_nv12_image(&dev, &ax03_img, &ax03_view, &ax03_mem, &ax03_raw,
                        320, 240, AIL_TILING_LINEAR, 0x5a, 0x5a);
   ms_img.planes[0].layout.sample_count_sa = 4;
   ax03_img.planes[0].ax03.enabled = true;

   uint8_t bs_storage[256] = { 0 };
   struct hk_device_memory bs_mem = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_DEVICE_MEMORY, .device = &dev.vk },
              .size = sizeof(bs_storage) },
      .copy_map = bs_storage,
   };
   struct hk_buffer bs_buf = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_BUFFER, .device = &dev.vk },
              .size = sizeof(bs_storage),
              .usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR |
                       VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR },
      .bound_mem = &bs_mem,
      .bound_offset = 0,
   };

   struct vk_command_buffer *vk_cmd = NULL;
   CHECK(hk_cmd_buffer_ops.create(&cpool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                  &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   VkCommandBuffer cmd_h = hk_cmd_buffer_to_handle(cmd);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(hk_BeginCommandBuffer(cmd_h, &bi) == VK_SUCCESS);

   hk_CmdCopyQueryPoolResults(cmd_h, qp_h, 0, 2,
                              hk_buffer_to_handle(&ucopy_buf), 1, 9,
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_STATUS_BIT_KHR);

   VkVideoBeginCodingInfoKHR vb_enc = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&enc_sess),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_enc);
   VkVideoInlineQueryInfoKHR iq0 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR,
      .queryPool = qp_h,
      .firstQuery = 0,
      .queryCount = 1,
   };
   VkVideoEncodeInfoKHR enc_ms = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
      .pNext = &iq0,
      .dstBuffer = hk_buffer_to_handle(&bs_buf),
      .dstBufferRange = sizeof(bs_storage),
      .srcPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 320, 240 },
         .imageViewBinding = hk_image_view_to_handle(&ms_view),
      },
   };
   hk_CmdEncodeVideoKHR(cmd_h, &enc_ms);
   VkVideoInlineQueryInfoKHR iq1 = iq0;
   iq1.firstQuery = 1;
   enc_ms.pNext = &iq1;
   enc_ms.srcPictureResource.imageViewBinding = hk_image_view_to_handle(&ax03_view);
   hk_CmdEncodeVideoKHR(cmd_h, &enc_ms);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   VkVideoBeginCodingInfoKHR vb_dec = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
      .videoSession = hk_video_session_to_handle(&dec_sess),
   };
   hk_CmdBeginVideoCodingKHR(cmd_h, &vb_dec);
   VkVideoDecodeVP9PictureInfoKHR vp9_pinfo = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_VP9_PICTURE_INFO_KHR,
      .pStdPictureInfo = &vp9_pic,
      .uncompressedHeaderOffset = 0,
      .compressedHeaderOffset = 4,
      .tilesOffset = 8,
   };
   VkVideoDecodeInfoKHR dec_bad = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
      .pNext = &vp9_pinfo,
      .srcBuffer = hk_buffer_to_handle(&bs_buf),
      .srcBufferRange = 16,
      .dstPictureResource = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
         .codedExtent = { 64, 64 },
         .imageViewBinding = hk_image_view_to_handle(&ms_view),
      },
   };
   hk_CmdDecodeVideoKHR(cmd_h, &dec_bad);
   dec_bad.dstPictureResource.imageViewBinding = hk_image_view_to_handle(&ax03_view);
   hk_CmdDecodeVideoKHR(cmd_h, &dec_bad);
   hk_CmdEndVideoCodingKHR(cmd_h, NULL);

   CHECK(hk_EndCommandBuffer(cmd_h) == VK_SUCCESS);
   CHECK(hk_video_execute_cmd_buffer(&dev, cmd) == VK_SUCCESS);

   /* Verify unaligned 64-bit status writes at offsets 1 and 10. */
   uint64_t s0 = 0, s1 = 0;
   memcpy(&s0, ucopy_storage + 1, sizeof(s0));
   memcpy(&s1, ucopy_storage + 10, sizeof(s1));
   CHECK((int64_t)s0 == VK_QUERY_RESULT_STATUS_COMPLETE_KHR);
   CHECK((int64_t)s1 == VK_QUERY_RESULT_STATUS_ERROR_KHR);

   /* Verify multisampled and AX03 encode requests failed cleanly. */
   int32_t est[2] = { 0, 0 };
   CHECK(hk_GetQueryPoolResults(dev_h, qp_h, 0, 2, sizeof(est), est,
                                sizeof(est[0]),
                                VK_QUERY_RESULT_WITH_STATUS_BIT_KHR) ==
         VK_SUCCESS);
   CHECK(est[0] == VK_QUERY_RESULT_STATUS_ERROR_KHR);
   CHECK(est[1] == VK_QUERY_RESULT_STATUS_ERROR_KHR);

   /* Verify decode copyout left multisampled and AX03 Y plane untouched (0x5a). */
   CHECK(ms_raw[ms_img.planes[0].bo_offset_B] == 0x5a);
   CHECK(ax03_raw[ax03_img.planes[0].bo_offset_B] == 0x5a);

   free(ms_raw);
   free(ax03_raw);
   hk_cmd_buffer_ops.destroy(vk_cmd);
   hk_DestroyQueryPool(dev_h, qp_h, NULL);
   hk_v4l2_enc_finish(&enc_sess.v4l2);
   hk_v4l2_dec_finish(&dec_sess.v4l2_dec);
   simple_mtx_destroy(&enc_sess.lock);
   simple_mtx_destroy(&dec_sess.lock);
   hk_DestroyCommandPool(dev_h, cpool_h, NULL);
}

struct video_alloc_tracker {
   unsigned calls, live, foreign_frees, fail_at;
};

struct video_alloc_header {
   max_align_t alignment;
   struct video_alloc_tracker *owner;
   size_t size;
};

static VKAPI_ATTR void *VKAPI_CALL
video_test_allocate(void *data, size_t size, size_t alignment,
                    VkSystemAllocationScope scope)
{
   struct video_alloc_tracker *tracker = data;
   CHECK(alignment <= alignof(max_align_t));
   CHECK(scope == VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (++tracker->calls == tracker->fail_at)
      return NULL;
   struct video_alloc_header *header = malloc(sizeof(*header) + size);
   CHECK(header);
   header->owner = tracker;
   header->size = size;
   tracker->live++;
   return header + 1;
}

static VKAPI_ATTR void VKAPI_CALL
video_test_free(void *data, void *ptr)
{
   if (!ptr)
      return;
   struct video_alloc_tracker *tracker = data;
   struct video_alloc_header *header = (struct video_alloc_header *)ptr - 1;
   if (header->owner != tracker)
      tracker->foreign_frees++;
   CHECK(header->owner->live);
   header->owner->live--;
   free(header);
}

static VKAPI_ATTR void *VKAPI_CALL
video_test_reallocate(void *data, void *ptr, size_t size, size_t alignment,
                      VkSystemAllocationScope scope)
{
   if (!size) {
      video_test_free(data, ptr);
      return NULL;
   }
   void *replacement = video_test_allocate(data, size, alignment, scope);
   if (replacement && ptr) {
      struct video_alloc_header *header = (struct video_alloc_header *)ptr - 1;
      memcpy(replacement, ptr, MIN2(size, header->size));
      video_test_free(data, ptr);
   }
   return replacement;
}

static VkAllocationCallbacks
video_test_allocator(struct video_alloc_tracker *tracker)
{
   return (VkAllocationCallbacks) {
      .pUserData = tracker,
      .pfnAllocation = video_test_allocate,
      .pfnReallocation = video_test_reallocate,
      .pfnFree = video_test_free,
   };
}

static void
test_video_session_parameter_allocators(void)
{
   const VkVideoDecodeH264SessionParametersCreateInfoKHR dec264 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .maxStdSPSCount = 1, .maxStdPPSCount = 1,
   };
   const VkVideoDecodeH265SessionParametersCreateInfoKHR dec265 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .maxStdVPSCount = 1, .maxStdSPSCount = 1, .maxStdPPSCount = 1,
   };
   const VkVideoEncodeH264SessionParametersCreateInfoKHR enc264 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .maxStdSPSCount = 1, .maxStdPPSCount = 1,
   };
   const VkVideoEncodeH265SessionParametersCreateInfoKHR enc265 = {
      .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR,
      .maxStdVPSCount = 1, .maxStdSPSCount = 1, .maxStdPPSCount = 1,
   };
   const struct {
      VkVideoCodecOperationFlagBitsKHR op;
      const void *ci;
      unsigned allocations;
   } cases[] = {
      { VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR, &dec264, 3 },
      { VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR, &dec265, 4 },
      { VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR, &enc264, 3 },
      { VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR, &enc265, 4 },
   };

   struct video_alloc_tracker device_tracker, object_tracker;
   struct vk_device device = {0};
   device.alloc = video_test_allocator(&device_tracker);
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);
   const VkAllocationCallbacks object_alloc = video_test_allocator(&object_tracker);

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct vk_video_session session = { .op = cases[i].op };
      vk_object_base_init(&device, &session.base, VK_OBJECT_TYPE_VIDEO_SESSION_KHR);
      const VkVideoSessionParametersCreateInfoKHR ci = {
         .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
         .pNext = cases[i].ci,
         .videoSession = vk_video_session_to_handle(&session),
      };

      for (unsigned custom = 0; custom < 2; custom++) {
         const VkAllocationCallbacks *alloc = custom ? &object_alloc : NULL;
         struct video_alloc_tracker *owner = custom ? &object_tracker :
                                                     &device_tracker;
         struct video_alloc_tracker *other = custom ? &device_tracker :
                                                     &object_tracker;
         for (unsigned fail = 0; fail <= cases[i].allocations; fail++) {
            device_tracker = (struct video_alloc_tracker){0};
            object_tracker = (struct video_alloc_tracker){0};
            owner->fail_at = fail;
            struct vk_video_session_parameters *params =
               vk_video_session_parameters_create(&device, &ci, alloc,
                                                    sizeof(*params));
            CHECK((params != NULL) == (fail == 0));
            if (params) {
               CHECK(params->op == cases[i].op);
               CHECK(owner->live == cases[i].allocations);
               vk_video_session_parameters_destroy(&device, alloc, params);
            }
            CHECK(owner->live == 0 && other->live == 0);
            CHECK(owner->foreign_frees == 0 && other->foreign_frees == 0);
            CHECK(other->calls == 0);
         }
      }
      vk_object_base_finish(&session.base);
   }
   vk_object_base_finish(&device.base);
}

int
main(void)
{
   test_video_session_parameter_allocators();
   test_v4l2_probe_and_queue_families();
   test_h265_caps_formats_quality_and_param_sets();
   test_v4l2_controls_rc_qp_and_eopnotsupp();
   test_e2e_encode_record_execute_and_queries();
   test_h264_encode_caps_and_param_sets();
   test_v4l2_dec_probe_and_all_codecs();
   test_v4l2_dec_fixes();
   test_av1_dpb_and_fgs();
   test_v4l2_dec_review_hardening();
   test_v4l2_dec_cmd_validation();
   test_video_encode_and_query_hardening();
   test_video_followup_defense_in_depth();
   printf("PASS hk_video_test\n");
   return 0;
}
