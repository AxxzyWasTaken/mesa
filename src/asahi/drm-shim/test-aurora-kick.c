/* SPDX-License-Identifier: MIT */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>
#include "drm-uapi/aurora_drm.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%u: %s\n", __LINE__, #x); abort(); } } while (0)

struct render {
   struct drm_aurora_pkt_hdr hdr;
   struct drm_aurora_pkt_render body;
   struct drm_aurora_sub_hdr programs;
   struct drm_aurora_render_program_v2 program;
   struct drm_aurora_sub_hdr ranges;
   struct drm_aurora_attachment range[DRM_AURORA_MAX_ATTACHMENTS];
   struct drm_aurora_sub_hdr rays;
   struct drm_aurora_ray_query ray[2];
};

struct compute {
   struct drm_aurora_pkt_hdr hdr;
   struct drm_aurora_pkt_compute body;
   struct drm_aurora_sub_hdr rays;
   struct drm_aurora_ray_query ray;
};

struct compute_write {
   struct drm_aurora_pkt_hdr hdr;
   struct drm_aurora_pkt_compute body;
   struct drm_aurora_sub_hdr ranges;
   struct drm_aurora_attachment range;
};

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   struct drm_aurora_device_info info = {.size = sizeof(info)};
   CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_GET_INFO, &info));
   struct drm_aurora_vm_create vm = {0};
   CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_VM_CREATE, &vm));
   struct drm_aurora_queue_create q = {.vm_id = vm.vm_id};
   CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_QUEUE_CREATE, &q));
   uint8_t *ring = mmap(NULL, q.ring_bytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, q.ring_mmap_offset);
   CHECK(ring != MAP_FAILED);
   const struct drm_aurora_queue_progress *progress =
      mmap(NULL, info.vm_page_size, PROT_READ, MAP_SHARED, fd, q.progress_mmap_offset);
   CHECK(progress != MAP_FAILED);

   struct drm_aurora_kick k = {.queue_id = q.queue_id};
   CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k));
   struct compute *c = (void *)ring;
   *c = (struct compute){
      .hdr = {.type = DRM_AURORA_PKT_COMPUTE, .size_bytes = sizeof(*c)},
      .body = {.cdm_ctrl_stream_base = 0x4000, .cdm_ctrl_stream_end = 0x4040},
      .rays = {DRM_AURORA_SUB_RAY_QUERY, 1, sizeof(c->rays) + sizeof(c->ray)},
   };
   k.prod_bytes = sizeof(*c);
   int ret = drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k);
   if (!(info.feat_compat & DRM_AURORA_FEAT_COMPUTE_RAY_QUERY)) {
      CHECK(ret == -1 && errno == EOPNOTSUPP);
      CHECK(progress->ring_cons == 0);
   } else {
      CHECK(!ret && progress->ring_cons == sizeof(*c));
   }

   unsigned start = progress->ring_cons;
   struct render *r = (void *)(ring + start);
   *r = (struct render){
      .hdr = {.type = DRM_AURORA_PKT_RENDER, .size_bytes = sizeof(*r)},
      .body = {.width_px = 16, .height_px = 16, .layers = 1, .samples = 1,
               .utile_width_px = 16, .utile_height_px = 16,
               .vdm_ctrl_stream_base = 0x4000, .isp_scissor_base = 0x8000},
      .programs = {DRM_AURORA_SUB_RENDER_PROGRAMS_V2, 1,
                   sizeof(r->programs) + sizeof(r->program)},
      .ranges = {DRM_AURORA_SUB_ATTACHMENTS, DRM_AURORA_MAX_ATTACHMENTS,
                 sizeof(r->ranges) + sizeof(r->range)},
      .rays = {DRM_AURORA_SUB_RAY_QUERY, 2, sizeof(r->rays) + sizeof(r->ray)},
   };
   for (unsigned i = 0; i < DRM_AURORA_MAX_ATTACHMENTS; ++i)
      r->range[i] = (struct drm_aurora_attachment){.pointer = 0x4000 * (i + 1), .size = 0x4000};

   k.prod_bytes = start + sizeof(*r);
   if (info.feat_compat & DRM_AURORA_FEAT_RENDER_RESOURCES_V2) {
      /* Every refused packet must remain available for a corrected retry. */
      r->range[DRM_AURORA_MAX_ATTACHMENTS - 1].size = 0;
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EINVAL);
      r->range[DRM_AURORA_MAX_ATTACHMENTS - 1].size = 0x4000;
      r->ray[1].pad = 1;
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EINVAL);
      r->ray[1].pad = 0;
      r->programs.count = 2;
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EINVAL);
      r->programs.count = 1;
      CHECK(progress->ring_cons == start);
      CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k));
      CHECK(progress->ring_cons == k.prod_bytes);
   } else {
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EOPNOTSUPP);
      CHECK(progress->ring_cons == start);
   }

   /* Compute and render advertise attachment support independently. */
   start = progress->ring_cons;
   struct compute_write *w = (void *)(ring + start);
   *w = (struct compute_write){
      .hdr = {.type = DRM_AURORA_PKT_COMPUTE, .size_bytes = sizeof(*w)},
      .body = {.cdm_ctrl_stream_base = 0x4000, .cdm_ctrl_stream_end = 0x4040},
      .ranges = {DRM_AURORA_SUB_ATTACHMENTS, 1,
                 sizeof(w->ranges) + sizeof(w->range)},
      .range = {.pointer = 0x8000, .size = 0x4000},
   };
   k.prod_bytes = start + sizeof(*w);
   if (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS) {
      w->range.size = 0;
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EINVAL);
      CHECK(progress->ring_cons == start);
      w->range.size = 0x4000;
      CHECK(!drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k));
      CHECK(progress->ring_cons == k.prod_bytes);
   } else {
      CHECK(drmIoctl(fd, DRM_IOCTL_AURORA_KICK, &k) == -1 && errno == EOPNOTSUPP);
      CHECK(progress->ring_cons == start);
   }

   munmap((void *)progress, info.vm_page_size);
   munmap(ring, q.ring_bytes);
   close(fd);
   return 0;
}
