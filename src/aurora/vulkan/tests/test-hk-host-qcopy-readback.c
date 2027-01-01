/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * End-to-end tests for host_qcopy on multi-usage HOST_VISIBLE | HOST_COHERENT
 * readback buffers (e.g. TRANSFER_DST | TRANSFER_SRC | STORAGE_BUFFER |
 * SHADER_DEVICE_ADDRESS as used by DX12/vkd3d-proton suballocators):
 *
 *  1. Intended win: multi-usage readback buffer with BDA queried strips
 *     vkCmdCopyQueryPoolResults to host_qcopy (0 GPU CDM launches, exact
 *     timestamp copied, render-only host_flush elided, non-BDA shaders do not
 *     block stripping).
 *  2. Contrasting workload 1 (same-submit GPU read): CopyBuffer src, same-line
 *     64B neighbor, BDA read behind COPY->COMPUTE memory barrier, and BDA write
 *     behind COPY->COMPUTE execution barrier keep the copy on GPU.
 *  3. Contrasting workload 2 (cross-submit GPU read + head flush + sticky
 *     demotion): both CopyBuffer src and 3-submit split-barrier BDA read drain
 *     the host worker, force head cdm_host_write_flush on the consumer submit,
 *     and permanently demote the slab so subsequent submits run on GPU with
 *     zero host-wait stalls.
 *  4. Contrasting workload 3 (shared slab + static rejections + semaphore
 *     ordering): descriptor bind on a shared slab demotes cleanly; capture-
 *     replay, sparse, disallowed-usage, and non-coherent allocations stay on
 *     GPU; binary and timeline semaphore signaling order is preserved.
 */
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "vk_drm_syncobj.h"
#include "vk_semaphore.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <xf86drm.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

/* In-process DRM syncobj table so host_qcopy worker timeline/binary waits,
 * HandleToFD/FDToHandle duplication, transfers, and VkFence/VkSemaphore
 * signaling behave identically to the kernel under libasahi_noop_drm_shim. */
#define MOCK_SYNCOBJ_MAX 512u
#define MOCK_SYNCOBJ_XFERS 32u

struct mock_syncobj_xfer {
   uint64_t dst_pt;
   uint32_t src_obj;
   uint64_t src_pt;
};

struct mock_syncobj_obj {
   uint64_t point;
   bool binary_signaled;
   bool has_fence;
   uint32_t bin_dep_obj;
   uint64_t bin_dep_pt;
   struct mock_syncobj_xfer xfers[MOCK_SYNCOBJ_XFERS];
   unsigned xfer_count;
};

struct mock_syncobj_fd_entry {
   int fd;
   uint32_t obj;
};

static pthread_mutex_t mock_so_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mock_so_cond;
static bool mock_so_cond_init;
static bool mock_so_used[MOCK_SYNCOBJ_MAX];
static uint32_t mock_so_alias[MOCK_SYNCOBJ_MAX];
static struct mock_syncobj_obj mock_so_objs[MOCK_SYNCOBJ_MAX];
static struct mock_syncobj_fd_entry mock_so_fds[128];

static void
mock_so_lock(void)
{
   pthread_mutex_lock(&mock_so_mtx);
   if (!mock_so_cond_init) {
      pthread_condattr_t attr;
      pthread_condattr_init(&attr);
      pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
      pthread_cond_init(&mock_so_cond, &attr);
      pthread_condattr_destroy(&attr);
      mock_so_cond_init = true;
   }
}

static void
mock_so_unlock(void)
{
   pthread_mutex_unlock(&mock_so_mtx);
}

static uint32_t
mock_so_resolve_locked(uint32_t handle)
{
   if (handle == 0 || handle >= MOCK_SYNCOBJ_MAX || !mock_so_used[handle])
      return 0;
   return mock_so_alias[handle] ? mock_so_alias[handle] : handle;
}

static uint32_t
mock_so_alloc_locked(uint32_t target_obj)
{
   for (uint32_t h = 1; h < MOCK_SYNCOBJ_MAX; ++h) {
      if (!mock_so_used[h]) {
         mock_so_used[h] = true;
         mock_so_alias[h] = target_obj ? target_obj : h;
         if (!target_obj)
            memset(&mock_so_objs[h], 0, sizeof(mock_so_objs[h]));
         return h;
      }
   }
   return 0;
}

static bool
mock_so_reached_locked(uint32_t obj, uint64_t pt, bool avail_only,
                       unsigned depth)
{
   if (!obj || obj >= MOCK_SYNCOBJ_MAX || depth > 16)
      return false;
   const struct mock_syncobj_obj *o = &mock_so_objs[obj];
   if (pt == 0) {
      if (o->binary_signaled)
         return true;
      if (avail_only && o->has_fence)
         return true;
      if (o->bin_dep_obj)
         return mock_so_reached_locked(o->bin_dep_obj, o->bin_dep_pt,
                                       avail_only, depth + 1);
      return false;
   }
   bool covered = o->point >= pt;
   for (unsigned i = 0; i < o->xfer_count; ++i) {
      const struct mock_syncobj_xfer *x = &o->xfers[i];
      if (x->dst_pt <= pt) {
         if (!mock_so_reached_locked(x->src_obj, x->src_pt, avail_only,
                                     depth + 1))
            return false;
         if (x->dst_pt == pt)
            covered = true;
      } else if (x->dst_pt > pt && !covered &&
                 mock_so_reached_locked(x->src_obj, x->src_pt, avail_only,
                                        depth + 1)) {
         covered = true;
      }
   }
   return covered;
}

int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   if (!handle)
      return -EINVAL;
   mock_so_lock();
   uint32_t h = mock_so_alloc_locked(0);
   if (!h) {
      mock_so_unlock();
      return -ENOMEM;
   }
   if (flags & DRM_SYNCOBJ_CREATE_SIGNALED) {
      mock_so_objs[h].binary_signaled = true;
      mock_so_objs[h].has_fence = true;
   }
   *handle = h;
   mock_so_unlock();
   return 0;
}

int
drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   mock_so_lock();
   if (handle > 0 && handle < MOCK_SYNCOBJ_MAX) {
      mock_so_used[handle] = false;
      mock_so_alias[handle] = 0;
   }
   mock_so_unlock();
   return 0;
}

int
drmSyncobjHandleToFD(int fd, uint32_t handle, int *obj_fd)
{
   (void)fd;
   if (!obj_fd)
      return -EINVAL;
   mock_so_lock();
   uint32_t obj = mock_so_resolve_locked(handle);
   if (!obj) {
      mock_so_unlock();
      errno = EINVAL;
      return -EINVAL;
   }
   int slot = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(mock_so_fds); ++i) {
      if (mock_so_fds[i].fd == 0) {
         slot = (int)i;
         break;
      }
   }
   if (slot < 0) {
      mock_so_unlock();
      errno = EMFILE;
      return -EMFILE;
   }
   int tmp_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   if (tmp_fd < 0) {
      mock_so_unlock();
      return -errno;
   }
   mock_so_fds[slot] = (struct mock_syncobj_fd_entry){
      .fd = tmp_fd,
      .obj = obj,
   };
   *obj_fd = tmp_fd;
   mock_so_unlock();
   return 0;
}

int
drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
   (void)fd;
   if (!handle)
      return -EINVAL;
   mock_so_lock();
   uint32_t obj = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(mock_so_fds); ++i) {
      if (mock_so_fds[i].fd == obj_fd) {
         obj = mock_so_fds[i].obj;
         mock_so_fds[i] = (struct mock_syncobj_fd_entry){0};
         break;
      }
   }
   if (!obj) {
      mock_so_unlock();
      errno = EINVAL;
      return -EINVAL;
   }
   uint32_t dup_h = mock_so_alloc_locked(obj);
   if (!dup_h) {
      mock_so_unlock();
      errno = ENOMEM;
      return -ENOMEM;
   }
   *handle = dup_h;
   mock_so_unlock();
   return 0;
}

int
drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t handle_count)
{
   (void)fd;
   mock_so_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_so_resolve_locked(handles[i]);
      if (!obj) {
         mock_so_unlock();
         return -EINVAL;
      }
      mock_so_objs[obj].binary_signaled = true;
      mock_so_objs[obj].has_fence = true;
      mock_so_objs[obj].bin_dep_obj = 0;
      mock_so_objs[obj].bin_dep_pt = 0;
   }
   pthread_cond_broadcast(&mock_so_cond);
   mock_so_unlock();
   return 0;
}

int
drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
   (void)fd;
   mock_so_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_so_resolve_locked(handles[i]);
      if (!obj) {
         mock_so_unlock();
         return -EINVAL;
      }
      memset(&mock_so_objs[obj], 0, sizeof(mock_so_objs[obj]));
   }
   pthread_cond_broadcast(&mock_so_cond);
   mock_so_unlock();
   return 0;
}

int
drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points,
                         uint32_t handle_count)
{
   (void)fd;
   mock_so_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_so_resolve_locked(handles[i]);
      if (!obj) {
         mock_so_unlock();
         return -EINVAL;
      }
      if (points[i] > mock_so_objs[obj].point)
         mock_so_objs[obj].point = points[i];
      mock_so_objs[obj].has_fence = true;
   }
   pthread_cond_broadcast(&mock_so_cond);
   mock_so_unlock();
   return 0;
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   (void)fd;
   (void)flags;
   mock_so_lock();
   uint32_t dst = mock_so_resolve_locked(dst_handle);
   uint32_t src = mock_so_resolve_locked(src_handle);
   if (!dst || !src) {
      mock_so_unlock();
      return -EINVAL;
   }
   struct mock_syncobj_obj *d = &mock_so_objs[dst];
   if (dst_point == 0) {
      if (mock_so_reached_locked(src, src_point, false, 0)) {
         d->binary_signaled = true;
         d->bin_dep_obj = 0;
         d->bin_dep_pt = 0;
      } else {
         d->binary_signaled = false;
         d->bin_dep_obj = src;
         d->bin_dep_pt = src_point;
      }
      d->has_fence = true;
   } else if (mock_so_reached_locked(src, src_point, false, 0)) {
      if (dst_point > d->point)
         d->point = dst_point;
      d->has_fence = true;
   } else {
      bool replaced = false;
      for (unsigned i = 0; i < d->xfer_count; ++i) {
         if (d->xfers[i].dst_pt == dst_point) {
            d->xfers[i].src_obj = src;
            d->xfers[i].src_pt = src_point;
            replaced = true;
            break;
         }
      }
      if (!replaced) {
         if (d->xfer_count == MOCK_SYNCOBJ_XFERS) {
            memmove(&d->xfers[0], &d->xfers[1],
                    (MOCK_SYNCOBJ_XFERS - 1) * sizeof(d->xfers[0]));
            d->xfer_count--;
         }
         d->xfers[d->xfer_count++] = (struct mock_syncobj_xfer){
            .dst_pt = dst_point,
            .src_obj = src,
            .src_pt = src_point,
         };
      }
      d->has_fence = true;
   }
   pthread_cond_broadcast(&mock_so_cond);
   mock_so_unlock();
   return 0;
}

int
drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                 uint32_t handle_count, uint32_t flags)
{
   (void)fd;
   const bool avail_only =
      (flags & DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED) != 0;
   mock_so_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_so_resolve_locked(handles[i]);
      if (!obj) {
         mock_so_unlock();
         return -EINVAL;
      }
      const struct mock_syncobj_obj *o = &mock_so_objs[obj];
      uint64_t best = o->point;
      for (unsigned j = 0; j < o->xfer_count; ++j) {
         const uint64_t p = o->xfers[j].dst_pt;
         if (p > best && mock_so_reached_locked(obj, p, avail_only, 0))
            best = p;
      }
      points[i] = best;
   }
   mock_so_unlock();
   return 0;
}

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   return drmSyncobjQuery2(fd, handles, points, handle_count, 0);
}

int
drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                       unsigned num_handles, int64_t timeout_nsec,
                       unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   if (!num_handles)
      return 0;
   const bool wait_all = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
   const bool avail_only = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0;
   mock_so_lock();
   for (;;) {
      unsigned ready = 0;
      uint32_t first = 0;
      for (unsigned i = 0; i < num_handles; ++i) {
         uint32_t obj = mock_so_resolve_locked(handles[i]);
         if (!obj) {
            mock_so_unlock();
            return -EINVAL;
         }
         const uint64_t pt = points ? points[i] : 0;
         if (mock_so_reached_locked(obj, pt, avail_only, 0)) {
            if (!ready)
               first = i;
            ready++;
         }
      }
      if ((wait_all && ready == num_handles) || (!wait_all && ready > 0)) {
         if (first_signaled)
            *first_signaled = first;
         mock_so_unlock();
         return 0;
      }
      if (timeout_nsec <= 0) {
         mock_so_unlock();
         errno = ETIME;
         return -ETIME;
      }
      if (timeout_nsec >= INT64_MAX / 2) {
         pthread_cond_wait(&mock_so_cond, &mock_so_mtx);
      } else {
         struct timespec ts = {
            .tv_sec = (time_t)(timeout_nsec / 1000000000LL),
            .tv_nsec = (long)(timeout_nsec % 1000000000LL),
         };
         int rc = pthread_cond_timedwait(&mock_so_cond, &mock_so_mtx, &ts);
         if (rc == ETIMEDOUT) {
            mock_so_unlock();
            errno = ETIME;
            return -ETIME;
         }
      }
   }
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
               int64_t timeout_nsec, unsigned flags, uint32_t *first_signaled)
{
   return drmSyncobjTimelineWait(fd, handles, NULL, num_handles, timeout_nsec,
                                 flags, first_signaled);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static const char *context = "setup";
static VkDevice device;
static struct hk_device *dev;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static struct {
   unsigned cdm_count;
   unsigned vdm_count;
   uint64_t cdm_base[32];
} submit_log;

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);

static int
watch_submit(struct agx_device *agx, struct drm_asahi_submit *submit,
             struct agx_submit_virt *virt)
{
   const uint8_t *p = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   const uint8_t *end = p + submit->cmdbuf_size;
   while (p < end) {
      struct drm_asahi_cmd_header header;
      memcpy(&header, p, sizeof(header));
      p += sizeof(header);
      if (header.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         struct drm_asahi_cmd_compute cmd;
         memcpy(&cmd, p, sizeof(cmd));
         if (submit_log.cdm_count < ARRAY_SIZE(submit_log.cdm_base))
            submit_log.cdm_base[submit_log.cdm_count] = cmd.cdm_ctrl_stream_base;
         submit_log.cdm_count++;
      } else if (header.cmd_type == DRM_ASAHI_CMD_RENDER) {
         submit_log.vdm_count++;
      }
      p += header.size;
   }
   int ret = real_submit(agx, submit, virt);
   if (ret == 0 && submit->out_sync_count > 0 && submit->syncs) {
      const struct drm_asahi_sync *outs =
         (const struct drm_asahi_sync *)(uintptr_t)submit->syncs +
         submit->in_sync_count;
      for (uint32_t i = 0; i < submit->out_sync_count; ++i) {
         if (outs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ) {
            uint32_t h = outs[i].handle;
            drmSyncobjSignal(agx->fd, &h, 1);
         } else {
            uint32_t h = outs[i].handle;
            uint64_t pt = outs[i].timeline_value;
            drmSyncobjTimelineSignal(agx->fd, &h, &pt, 1);
         }
      }
   }
   return ret;
}

static void
reset_submit_log(void)
{
   memset(&submit_log, 0, sizeof(submit_log));
}

/* layout(local_size_x = 1) in;
 * layout(set = 0, binding = 0) buffer Out { uint v; } dst;
 * void main() { dst.v = 1u; } */
static const uint32_t cs_no_bda_code[] = {
   0x07230203u, 0x00010600u, 0x0008000bu, 0x00000011u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00060010u, 0x00000004u,
   0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
   0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
   0x00000007u, 0x0074754fu, 0x00040006u, 0x00000007u, 0x00000000u, 0x00000076u,
   0x00030005u, 0x00000009u, 0x00747364u, 0x00030047u, 0x00000007u, 0x00000002u,
   0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
   0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000022u,
   0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
   0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x0003001eu, 0x00000007u,
   0x00000006u, 0x00040020u, 0x00000008u, 0x0000000cu, 0x00000007u, 0x0004003bu,
   0x00000008u, 0x00000009u, 0x0000000cu, 0x00040015u, 0x0000000au, 0x00000020u,
   0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x0004002bu,
   0x00000006u, 0x0000000cu, 0x00000001u, 0x00040020u, 0x0000000du, 0x0000000cu,
   0x00000006u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000003u, 0x0006002cu,
   0x0000000fu, 0x00000010u, 0x0000000cu, 0x0000000cu, 0x0000000cu, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x00050041u, 0x0000000du, 0x0000000eu, 0x00000009u, 0x0000000bu, 0x0003003eu,
   0x0000000eu, 0x0000000cu, 0x000100fdu, 0x00010038u,
};

/* layout(buffer_reference, std430) readonly buffer Ptr { uint64_t val; };
 * layout(push_constant) uniform PC { uint64_t addr; } pc;
 * layout(set = 0, binding = 0) buffer Out { uint64_t v; } dst;
 * void main() { dst.v = Ptr(pc.addr).val; } */
static const uint32_t cs_bda_read_code[] = {
   0x07230203u, 0x00010600u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x0000000bu, 0x00020011u, 0x000014e3u, 0x0006000bu,
   0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
   0x000014e4u, 0x00000001u, 0x0007000fu, 0x00000005u, 0x00000004u, 0x6e69616du,
   0x00000000u, 0x00000009u, 0x0000000eu, 0x00060010u, 0x00000004u, 0x00000011u,
   0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00070004u, 0x455f4c47u, 0x625f5458u, 0x65666675u, 0x65725f72u, 0x65726566u,
   0x0065636eu, 0x000d0004u, 0x455f4c47u, 0x735f5458u, 0x65646168u, 0x78655f72u,
   0x63696c70u, 0x615f7469u, 0x68746972u, 0x6974656du, 0x79745f63u, 0x5f736570u,
   0x36746e69u, 0x00000034u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000007u, 0x0074754fu, 0x00040006u, 0x00000007u, 0x00000000u,
   0x00000076u, 0x00030005u, 0x00000009u, 0x00747364u, 0x00030005u, 0x0000000cu,
   0x00004350u, 0x00050006u, 0x0000000cu, 0x00000000u, 0x72646461u, 0x00000000u,
   0x00030005u, 0x0000000eu, 0x00006370u, 0x00030005u, 0x00000013u, 0x00727450u,
   0x00040006u, 0x00000013u, 0x00000000u, 0x006c6176u, 0x00030047u, 0x00000007u,
   0x00000002u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u,
   0x00040047u, 0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u,
   0x00000022u, 0x00000000u, 0x00030047u, 0x0000000cu, 0x00000002u, 0x00050048u,
   0x0000000cu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000013u,
   0x00000002u, 0x00040048u, 0x00000013u, 0x00000000u, 0x00000018u, 0x00050048u,
   0x00000013u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000040u,
   0x00000000u, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000008u,
   0x0000000cu, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x0000000cu,
   0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000au,
   0x0000000bu, 0x00000000u, 0x0003001eu, 0x0000000cu, 0x00000006u, 0x00040020u,
   0x0000000du, 0x00000009u, 0x0000000cu, 0x0004003bu, 0x0000000du, 0x0000000eu,
   0x00000009u, 0x00040020u, 0x0000000fu, 0x00000009u, 0x00000006u, 0x00030027u,
   0x00000012u, 0x000014e5u, 0x0003001eu, 0x00000013u, 0x00000006u, 0x00040020u,
   0x00000012u, 0x000014e5u, 0x00000013u, 0x00040020u, 0x00000015u, 0x000014e5u,
   0x00000006u, 0x00040020u, 0x00000018u, 0x0000000cu, 0x00000006u, 0x00040015u,
   0x0000001au, 0x00000020u, 0x00000000u, 0x00040017u, 0x0000001bu, 0x0000001au,
   0x00000003u, 0x0004002bu, 0x0000001au, 0x0000001cu, 0x00000001u, 0x0006002cu,
   0x0000001bu, 0x0000001du, 0x0000001cu, 0x0000001cu, 0x0000001cu, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x00050041u, 0x0000000fu, 0x00000010u, 0x0000000eu, 0x0000000bu, 0x0004003du,
   0x00000006u, 0x00000011u, 0x00000010u, 0x00040078u, 0x00000012u, 0x00000014u,
   0x00000011u, 0x00050041u, 0x00000015u, 0x00000016u, 0x00000014u, 0x0000000bu,
   0x0006003du, 0x00000006u, 0x00000017u, 0x00000016u, 0x00000002u, 0x00000010u,
   0x00050041u, 0x00000018u, 0x00000019u, 0x00000009u, 0x0000000bu, 0x0003003eu,
   0x00000019u, 0x00000017u, 0x000100fdu, 0x00010038u,
};

/* layout(buffer_reference, std430) writeonly buffer Ptr { uint64_t val; };
 * layout(push_constant) uniform PC { uint64_t addr; } pc;
 * void main() { Ptr(pc.addr).val = 42ul; } */
static const uint32_t cs_bda_write_code[] = {
   0x07230203u, 0x00010600u, 0x0008000bu, 0x00000019u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x0000000bu, 0x00020011u, 0x000014e3u, 0x0006000bu,
   0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
   0x000014e4u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du,
   0x00000000u, 0x00000009u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u,
   0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00070004u,
   0x455f4c47u, 0x625f5458u, 0x65666675u, 0x65725f72u, 0x65726566u, 0x0065636eu,
   0x000d0004u, 0x455f4c47u, 0x735f5458u, 0x65646168u, 0x78655f72u, 0x63696c70u,
   0x615f7469u, 0x68746972u, 0x6974656du, 0x79745f63u, 0x5f736570u, 0x36746e69u,
   0x00000034u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
   0x00000007u, 0x00004350u, 0x00050006u, 0x00000007u, 0x00000000u, 0x72646461u,
   0x00000000u, 0x00030005u, 0x00000009u, 0x00006370u, 0x00030005u, 0x00000010u,
   0x00727450u, 0x00040006u, 0x00000010u, 0x00000000u, 0x006c6176u, 0x00030047u,
   0x00000007u, 0x00000002u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00030047u, 0x00000010u, 0x00000002u, 0x00040048u, 0x00000010u,
   0x00000000u, 0x00000019u, 0x00050048u, 0x00000010u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
   0x00040015u, 0x00000006u, 0x00000040u, 0x00000000u, 0x0003001eu, 0x00000007u,
   0x00000006u, 0x00040020u, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003bu,
   0x00000008u, 0x00000009u, 0x00000009u, 0x00040015u, 0x0000000au, 0x00000020u,
   0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x00040020u,
   0x0000000cu, 0x00000009u, 0x00000006u, 0x00030027u, 0x0000000fu, 0x000014e5u,
   0x0003001eu, 0x00000010u, 0x00000006u, 0x00040020u, 0x0000000fu, 0x000014e5u,
   0x00000010u, 0x0005002bu, 0x00000006u, 0x00000012u, 0x0000002au, 0x00000000u,
   0x00040020u, 0x00000013u, 0x000014e5u, 0x00000006u, 0x00040015u, 0x00000015u,
   0x00000020u, 0x00000000u, 0x00040017u, 0x00000016u, 0x00000015u, 0x00000003u,
   0x0004002bu, 0x00000015u, 0x00000017u, 0x00000001u, 0x0006002cu, 0x00000016u,
   0x00000018u, 0x00000017u, 0x00000017u, 0x00000017u, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u,
   0x0000000cu, 0x0000000du, 0x00000009u, 0x0000000bu, 0x0004003du, 0x00000006u,
   0x0000000eu, 0x0000000du, 0x00040078u, 0x0000000fu, 0x00000011u, 0x0000000eu,
   0x00050041u, 0x00000013u, 0x00000014u, 0x00000011u, 0x0000000bu, 0x0005003eu,
   0x00000014u, 0x00000012u, 0x00000002u, 0x00000010u, 0x000100fdu, 0x00010038u,
};

static uint32_t
find_mem_type(const VkPhysicalDeviceMemoryProperties *props, uint32_t type_bits,
              VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid)
{
   for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
      if (!(type_bits & (1u << i)))
         continue;
      const VkMemoryPropertyFlags flags = props->memoryTypes[i].propertyFlags;
      if ((flags & req) == req && (flags & forbid) == 0)
         return i;
   }
   return UINT32_MAX;
}

static VkPipeline
create_compute_pipeline(VkPipelineLayout layout, const uint32_t *code,
                        size_t size)
{
   VkShaderModule mod;
   VK(PROC(CreateShaderModule)(
      device,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &mod));
   VkPipeline pipe;
   VK(PROC(CreateComputePipelines)(
      device, VK_NULL_HANDLE, 1,
      &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
         },
         .layout = layout,
      },
      NULL, &pipe));
   PROC(DestroyShaderModule)(device, mod, NULL);
   return pipe;
}

static VkCommandBuffer
alloc_begin_cb(VkCommandPool pool)
{
   VkCommandBuffer cb;
   VK(PROC(AllocateCommandBuffers)(
      device,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cb));
   VK(PROC(BeginCommandBuffer)(
      cb, &(VkCommandBufferBeginInfo){
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
          }));
   return cb;
}

static void
set_query_timestamps(VkQueryPool qpool, uint64_t t0, uint64_t t1)
{
   struct hk_query_pool *qp = hk_query_pool_from_handle(qpool);
   uint8_t *base = qp->bo_map ? qp->bo_map : agx_bo_map(qp->bo);
   CHECK(base != NULL);
   *(uint64_t *)(base + qp->query_start + 0 * qp->query_stride) = t0;
   *(uint64_t *)(base + qp->query_start + 1 * qp->query_stride) = t1;
}

static void
mock_so_set_materialized_unsignaled(uint32_t handle)
{
   mock_so_lock();
   uint32_t obj = mock_so_resolve_locked(handle);
   CHECK(obj != 0);
   mock_so_objs[obj].binary_signaled = false;
   mock_so_objs[obj].has_fence = true;
   pthread_cond_broadcast(&mock_so_cond);
   mock_so_unlock();
}

static uint32_t
vk_sem_syncobj(VkSemaphore sem)
{
   VK_FROM_HANDLE(vk_semaphore, s, sem);
   return vk_sync_as_drm_syncobj(&s->permanent)->syncobj;
}

static VkSemaphore
create_held_binary_sem(void)
{
   VkSemaphore sem;
   VK(PROC(CreateSemaphore)(
      device,
      &(VkSemaphoreCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      },
      NULL, &sem));
   mock_so_set_materialized_unsignaled(vk_sem_syncobj(sem));
   return sem;
}

struct conflict_releaser_args {
   struct hk_queue *q;
   uint32_t syncobj;
   uint64_t before_waits;
};

static void *
conflict_releaser_thread(void *arg)
{
   struct conflict_releaser_args *a = arg;
   struct timespec ts = {.tv_sec = 0, .tv_nsec = 100000}; /* 100 us */
   while (p_atomic_read(&a->q->host_qcopy.stats_conflict_waits) <=
          a->before_waits) {
      nanosleep(&ts, NULL);
   }
   uint32_t h = a->syncobj;
   CHECK(drmSyncobjSignal(dev->dev.fd, &h, 1) == 0);
   return NULL;
}

static VkSemaphore
create_timeline_sem(uint64_t initial)
{
   VkSemaphore sem;
   VkSemaphoreTypeCreateInfo type_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = initial,
   };
   VK(PROC(CreateSemaphore)(
      device,
      &(VkSemaphoreCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         .pNext = &type_info,
      },
      NULL, &sem));
   return sem;
}

/* Minimal ray generation shader for SBT host_qcopy tests (same SPIR-V as
 * test-hk-rt-multi-raygen-device.c: writes 1 to push-constant BDA). */
static const uint32_t rt_raygen_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000001c, 0x00000000, 0x00020011,
   0x0000117f, 0x00020011, 0x000014e3, 0x0006000a, 0x5f565053, 0x5f52484b,
   0x5f796172, 0x63617274, 0x00676e69, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0007000f, 0x000014c1, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c,
   0x00000014, 0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000009, 0x00000006,
   0x00000004, 0x00030047, 0x0000000a, 0x00000002, 0x00050048, 0x0000000a,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000014, 0x0000000b,
   0x000014c7, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
   0x00030027, 0x00000006, 0x000014e5, 0x0003001e, 0x00000007, 0x00000006,
   0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0003001d, 0x00000009,
   0x00000008, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020, 0x00000006,
   0x000014e5, 0x0000000a, 0x00040020, 0x0000000b, 0x00000009, 0x00000007,
   0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d,
   0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000,
   0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x00040017, 0x00000012,
   0x00000008, 0x00000003, 0x00040020, 0x00000013, 0x00000001, 0x00000012,
   0x0004003b, 0x00000013, 0x00000014, 0x00000001, 0x0004002b, 0x00000008,
   0x00000015, 0x00000000, 0x00040020, 0x00000016, 0x00000001, 0x00000008,
   0x0004002b, 0x00000008, 0x00000019, 0x00000001, 0x00040020, 0x0000001a,
   0x000014e5, 0x00000008, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010,
   0x0000000c, 0x0000000e, 0x0004003d, 0x00000006, 0x00000011, 0x00000010,
   0x00050041, 0x00000016, 0x00000017, 0x00000014, 0x00000015, 0x0004003d,
   0x00000008, 0x00000018, 0x00000017, 0x00060041, 0x0000001a, 0x0000001b,
   0x00000011, 0x0000000e, 0x00000018, 0x0005003e, 0x0000001b, 0x00000019,
   0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   VkInstance instance;
   VK(create_instance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));
#define IPROC(name)                                                            \
   ((PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name))

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= 0);

   VkPhysicalDeviceMemoryProperties mem_props;
   IPROC(GetPhysicalDeviceMemoryProperties)(pdev, &mem_props);

   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rt_maint1_avail = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipe_avail = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &rt_maint1_avail,
   };
   VkPhysicalDeviceVulkan12Features v12_avail = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &rt_pipe_avail,
   };
   VkPhysicalDeviceFeatures2 feats_avail = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v12_avail,
   };
   IPROC(GetPhysicalDeviceFeatures2)(pdev, &feats_avail);

   uint32_t ext_count = 0;
   VK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &ext_count, NULL));
   VkExtensionProperties *ext_props = calloc(ext_count, sizeof(*ext_props));
   CHECK(ext_props != NULL);
   VK(IPROC(EnumerateDeviceExtensionProperties)(pdev, NULL, &ext_count,
                                                ext_props));
   bool has_desc_buf = false;
   bool has_as = false;
   bool has_dho = false;
   bool has_rt_pipe_ext = false;
   bool has_rt_maint1_ext = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      if (!strcmp(ext_props[i].extensionName,
                  VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME))
         has_desc_buf = true;
      else if (!strcmp(ext_props[i].extensionName,
                       VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME))
         has_as = true;
      else if (!strcmp(ext_props[i].extensionName,
                       VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME))
         has_dho = true;
      else if (!strcmp(ext_props[i].extensionName,
                       VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME))
         has_rt_pipe_ext = true;
      else if (!strcmp(ext_props[i].extensionName,
                       VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME))
         has_rt_maint1_ext = true;
   }
   free(ext_props);

   const bool has_rt_pipeline =
      has_as && has_dho && has_rt_pipe_ext && rt_pipe_avail.rayTracingPipeline;
   const bool has_rt_indirect =
      has_rt_pipeline && rt_pipe_avail.rayTracingPipelineTraceRaysIndirect;
   const bool has_rt_indirect2 =
      has_rt_pipeline && has_rt_maint1_ext &&
      rt_maint1_avail.rayTracingMaintenance1 &&
      rt_maint1_avail.rayTracingPipelineTraceRaysIndirect2;

   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rt_maint1 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
      .rayTracingMaintenance1 = has_rt_indirect2,
      .rayTracingPipelineTraceRaysIndirect2 = has_rt_indirect2,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipe = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = has_rt_indirect2 ? &rt_maint1 : NULL,
      .rayTracingPipeline = has_rt_pipeline,
      .rayTracingPipelineTraceRaysIndirect = has_rt_indirect,
   };
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = has_rt_pipeline ? &rt_pipe : NULL,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &v13,
      .timelineSemaphore = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay =
         v12_avail.bufferDeviceAddressCaptureReplay,
   };

   VkPhysicalDeviceFeatures feats = {
      .shaderInt64 = VK_TRUE,
      .sparseBinding = feats_avail.features.sparseBinding,
   };
   const char *exts[8];
   uint32_t enabled_ext_count = 0;
   if (has_desc_buf)
      exts[enabled_ext_count++] = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   if (has_rt_pipeline) {
      exts[enabled_ext_count++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
      exts[enabled_ext_count++] =
         VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
      exts[enabled_ext_count++] = VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME;
      if (has_rt_indirect2)
         exts[enabled_ext_count++] =
            VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME;
   }
   VK(IPROC(CreateDevice)(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &v12,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = (float[]){1.0f},
            },
         .enabledExtensionCount = enabled_ext_count,
         .ppEnabledExtensionNames = enabled_ext_count ? exts : NULL,
         .pEnabledFeatures = &feats,
      },
      NULL, &device));
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(dev->host_qcopy_enabled);
   real_submit = dev->dev.ops.submit;
   dev->dev.ops.submit = watch_submit;

   VkQueue queue;
   PROC(GetDeviceQueue)(device, 0, 0, &queue);
   struct hk_queue *hq = container_of(vk_queue_from_handle(queue), struct hk_queue, vk);

   VkCommandPool cmd_pool;
   VK(PROC(CreateCommandPool)(
      device,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      },
      NULL, &cmd_pool));

   VkQueryPool qpool;
   VK(PROC(CreateQueryPool)(
      device,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = 4,
      },
      NULL, &qpool));

   /* Common descriptor set layout, pipeline layout, and pipelines. */
   VkDescriptorSetLayout dsl;
   VK(PROC(CreateDescriptorSetLayout)(
      device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            },
      },
      NULL, &dsl));
   VkPipelineLayout pipe_layout;
   VK(PROC(CreatePipelineLayout)(
      device,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
               .offset = 0,
               .size = sizeof(uint64_t),
            },
      },
      NULL, &pipe_layout));

   VkPipeline pipe_no_bda =
      create_compute_pipeline(pipe_layout, cs_no_bda_code, sizeof(cs_no_bda_code));
   VkPipeline pipe_bda_read =
      create_compute_pipeline(pipe_layout, cs_bda_read_code, sizeof(cs_bda_read_code));
   VkPipeline pipe_bda_write =
      create_compute_pipeline(pipe_layout, cs_bda_write_code, sizeof(cs_bda_write_code));

   /* Device-local scratch SSBO bound at set 0 binding 0 for shaders. */
   VkBuffer scratch_buf;
   VK(PROC(CreateBuffer)(
      device,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4096,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      },
      NULL, &scratch_buf));
   VkMemoryRequirements scratch_req;
   PROC(GetBufferMemoryRequirements)(device, scratch_buf, &scratch_req);
   VkDeviceMemory scratch_mem;
   VK(PROC(AllocateMemory)(
      device,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = scratch_req.size,
         .memoryTypeIndex = find_mem_type(&mem_props, scratch_req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
      },
      NULL, &scratch_mem));
   VK(PROC(BindBufferMemory)(device, scratch_buf, scratch_mem, 0));

   VkDescriptorPool dpool;
   VK(PROC(CreateDescriptorPool)(
      device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 4,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){
               .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .descriptorCount = 4,
            },
      },
      NULL, &dpool));
   VkDescriptorSet dset;
   VK(PROC(AllocateDescriptorSets)(
      device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &dset));
   PROC(UpdateDescriptorSets)(
      device, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo =
            &(VkDescriptorBufferInfo){
               .buffer = scratch_buf,
               .offset = 0,
               .range = 4096,
            },
      },
      0, NULL);

   /* Helper memory flags for BDA-capable HOST_VISIBLE | HOST_COHERENT slabs. */
   const VkBufferUsageFlags readback_usage =
      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
   VkMemoryAllocateFlagsInfo bda_alloc_flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };

   /* =========================================================================
    * 1. Intended win: vkd3d-proton READBACK multi-usage buffer with BDA queried
    * ========================================================================= */
   context = "1. intended win (multi-usage readback + BDA queried)";
   VkBuffer rb_buf;
   VK(PROC(CreateBuffer)(
      device,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 65536,
         .usage = readback_usage,
      },
      NULL, &rb_buf));
   VkMemoryRequirements rb_req;
   PROC(GetBufferMemoryRequirements)(device, rb_buf, &rb_req);
   const uint32_t host_coherent_idx = find_mem_type(
      &mem_props, rb_req.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      0);
   CHECK(host_coherent_idx != UINT32_MAX);
   VkDeviceMemory rb_mem;
   VK(PROC(AllocateMemory)(
      device,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &bda_alloc_flags,
         .allocationSize = rb_req.size,
         .memoryTypeIndex = host_coherent_idx,
      },
      NULL, &rb_mem));
   VK(PROC(BindBufferMemory)(device, rb_buf, rb_mem, 0));
   void *rb_map_void = NULL;
   VK(PROC(MapMemory)(device, rb_mem, 0, 65536, 0, &rb_map_void));
   uint64_t *rb_map = rb_map_void;
   memset(rb_map, 0, 256);

   /* Call vkGetBufferDeviceAddress just like vkd3d-proton does for every chunk. */
   const VkDeviceAddress rb_va = PROC(GetBufferDeviceAddress)(
      device,
      &(VkBufferDeviceAddressInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = rb_buf,
      });
   CHECK(rb_va != 0);
   struct hk_device_memory *hk_rb_mem = hk_device_memory_from_handle(rb_mem);
   CHECK(p_atomic_read(&hk_rb_mem->qcopy_bda_queried));
   CHECK(!p_atomic_read(&hk_rb_mem->qcopy_gpu_conflict_demoted));
   /* Finding 7: BDA query alone must NOT arm BDA stream-end memory flushes
    * until a BDA-queried slab is actually registered as a qcopy destination. */
   CHECK(!p_atomic_read(&dev->has_qcopy_dst_bda));

   set_query_timestamps(qpool, 0x1122334455667788ull, 0x8877665544332211ull);

   VkFence fence;
   VK(PROC(CreateFence)(
      device,
      &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL,
      &fence));

   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 2, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      /* Trailing COPY -> HOST_READ barrier (triggers host_flush on M4/M5 if
       * not elided). */
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                  .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
               },
         });
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      CHECK(p_atomic_read(&dev->has_qcopy_dst_bda));
      CHECK(rb_map[0] == 0x1122334455667788ull);
      CHECK(rb_map[1] == 0x8877665544332211ull);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s (cdm=0, exact timestamps copied)\n", context);
   }

   /* 1b. Render pass + CopyQueryPoolResults + COPY->HOST_READ barrier elides
    * both pre=123 AND the render-only deferred CDM host_flush. */
   context = "1b. render-only host_flush elision";
   {
      VkImage color_img;
      VK(PROC(CreateImage)(
         device,
         &(VkImageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {16, 16, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
         },
         NULL, &color_img));
      VkMemoryRequirements img_req;
      PROC(GetImageMemoryRequirements)(device, color_img, &img_req);
      VkDeviceMemory img_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = img_req.size,
            .memoryTypeIndex = find_mem_type(&mem_props, img_req.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0),
         },
         NULL, &img_mem));
      VK(PROC(BindImageMemory)(device, color_img, img_mem, 0));
      VkImageView color_view;
      VK(PROC(CreateImageView)(
         device,
         &(VkImageViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = color_img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         NULL, &color_view));

      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdBeginRendering)(
         cb,
         &(VkRenderingInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {16, 16}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments =
               &(VkRenderingAttachmentInfo){
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = color_view,
                  .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                  .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                  .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               },
         });
      PROC(CmdClearAttachments)(
         cb, 1,
         &(VkClearAttachment){
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .colorAttachment = 0,
            .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
         },
         1,
         &(VkClearRect){
            .rect = {{0, 0}, {8, 8}},
            .baseArrayLayer = 0,
            .layerCount = 1,
         });
      PROC(CmdEndRendering)(cb);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 64, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                  .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
               },
         });
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.vdm_count == 1);
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      CHECK(rb_map[8] == 0x1122334455667788ull);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      PROC(DestroyImageView)(device, color_view, NULL);
      PROC(DestroyImage)(device, color_img, NULL);
      PROC(FreeMemory)(device, img_mem, NULL);
      printf("ok   %s (vdm=1, cdm=0)\n", context);
   }

   /* 1c. Same-submit non-BDA compute shader behind COPY->COMPUTE barrier STILL
    * strips host_qcopy cleanly. */
   context = "1c. non-BDA shader behind barrier still strips";
   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 128, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
               },
         });
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_no_bda);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdDispatch)(cb, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      /* Only the non-BDA dispatch ran on GPU; copy was stripped. */
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s\n", context);
   }

   /* 1d. Contrasting t6041/AGX3 workload: unrelated writes_bda compute without
    * a HOST barrier must NOT set unpublished_dst_write_cdm or disable
    * host_qcopy for subsequent readback copies (both cross-submit and
    * same-submit), while an unflushed BDA write recorded before a BDA query
    * still safely falls back for that BDA-queried slab only. */
   context = "1d. interleaved writes_bda compute without HOST barrier keeps host_qcopy hitting";
   {
      const uint64_t dummy_bda = rb_va + 4096;

      /* Cross-submit: unrelated writes_bda compute (no HOST barrier), followed
       * by a readback query copy. */
      VkCommandBuffer cb_bda = alloc_begin_cb(cmd_pool);
      PROC(CmdBindPipeline)(cb_bda, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipe_bda_write);
      PROC(CmdPushConstants)(cb_bda, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(dummy_bda), &dummy_bda);
      PROC(CmdDispatch)(cb_bda, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb_bda));

      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_bda,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.unpublished_dst_write_cdm == 0);

      rb_map[20] = 0;
      VkCommandBuffer cb_qcopy = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_qcopy, qpool, 0, 1, rb_buf, 20 * sizeof(uint64_t), sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb_qcopy));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_qcopy,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      CHECK(rb_map[20] == 0x1122334455667788ull);

      /* Same-submit: writes_bda compute followed by readback query copy (no
       * HOST barrier) still strips the query copy cleanly. */
      rb_map[21] = 0;
      VkCommandBuffer cb_both = alloc_begin_cb(cmd_pool);
      PROC(CmdBindPipeline)(cb_both, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipe_bda_write);
      PROC(CmdPushConstants)(cb_both, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(dummy_bda), &dummy_bda);
      PROC(CmdDispatch)(cb_both, 1, 1, 1);
      PROC(CmdCopyQueryPoolResults)(
         cb_both, qpool, 1, 1, rb_buf, 21 * sizeof(uint64_t), sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb_both));

      const uint64_t ops_before2 = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_both,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before2 + 1);
      CHECK(rb_map[21] == 0x8877665544332211ull);

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_bda);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_qcopy);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_both);
      printf("ok   %s\n", context);
   }

   /* 1e. Foreign-wait semaphore prevents render-only host_flush elision on a
    * subsequent wait-free submit until a deferred host_flush executes. */
   context = "1e. foreign-wait refuses host_flush elision until flushed";
   {
      VkSemaphore sig_sem = create_held_binary_sem();
      uint32_t sig_h = vk_sem_syncobj(sig_sem);
      CHECK(drmSyncobjSignal(dev->dev.fd, &sig_h, 1) == 0);
      const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      /* Empty wait-only submit sets foreign_wait_unflushed. */
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &sig_sem,
            .pWaitDstStageMask = &wait_stage,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.foreign_wait_unflushed);

      /* Next wait-free submit with stripped query copy + ALL_COMMANDS->HOST
       * must NOT elide host_flush on hk_cdm_host_flush_needed() chips. */
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 22 * sizeof(uint64_t), sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                  .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
               },
         });
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      if (hk_cdm_host_flush_needed(dev)) {
         /* Copy was stripped, deferred host_flush was kept and cleared flag. */
         CHECK(submit_log.cdm_count == 1);
         CHECK(!hq->host_qcopy.foreign_wait_unflushed);
      }

      /* Following submit without a foreign wait elides host_flush again. */
      const uint64_t ops_before2 = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before2 + 1);

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      PROC(DestroySemaphore)(device, sig_sem, NULL);
      printf("ok   %s\n", context);
   }

   /* 1f. The host copy runs after the submission's GPU work, so a later GPU
    * reset of a copied query must keep the copy on the GPU. The shim's kernel
    * lacks DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS, so the reset is a GPU
    * dispatch on every chip. */
   context = "1f. later reset of a copied query keeps the copy on GPU";
   {
      CHECK(!(dev->dev.params.features &
              DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS));
      const struct {
         uint32_t reset_query;
         bool split_cb;
         bool stripped;
      } cases[] = {
         {0, false, false},
         {0, true, false},
         {2, false, true},
         {2, true, true},
      };
      for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
         VkCommandBuffer cbs[2];
         uint32_t cb_count = 0;
         cbs[cb_count++] = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(cbs[0], qpool, 0, 2, rb_buf, 256,
                                       sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT);
         if (cases[c].split_cb) {
            VK(PROC(EndCommandBuffer)(cbs[0]));
            cbs[cb_count++] = alloc_begin_cb(cmd_pool);
         }
         PROC(CmdResetQueryPool)(cbs[cb_count - 1], qpool,
                                 cases[c].reset_query, 1);
         VK(PROC(EndCommandBuffer)(cbs[cb_count - 1]));

         const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = cb_count,
               .pCommandBuffers = cbs,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops ==
               ops_before + (cases[c].stripped ? 1 : 0));
         PROC(FreeCommandBuffers)(device, cmd_pool, cb_count, cbs);
      }
      printf("ok   %s\n", context);
   }

   /* =========================================================================
    * 2. Contrasting workload 1: same-submit GPU reads stay on GPU
    * ========================================================================= */
   context = "2a. same-submit CopyBuffer src stays on GPU";
   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
               },
         });
      PROC(CmdCopyBuffer)(
         cb, rb_buf, scratch_buf, 1,
         &(VkBufferCopy){.srcOffset = 0, .dstOffset = 0, .size = 8});
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
      CHECK(submit_log.cdm_count >= 1);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s (cdm=%u)\n", context, submit_log.cdm_count);
   }

   context = "2b. same-submit 64B cache-line neighbor vs disjoint line";
   {
      /* Same 64B line (dst=0..8, src=16..24): must stay on GPU. */
      VkCommandBuffer cb_same = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_same, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdCopyBuffer)(
         cb_same, rb_buf, scratch_buf, 1,
         &(VkBufferCopy){.srcOffset = 16, .dstOffset = 0, .size = 8});
      VK(PROC(EndCommandBuffer)(cb_same));

      uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_same,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_same);

      /* Next 64B line (dst=0..8, src=64..72): disjoint -> strips cleanly. */
      VkCommandBuffer cb_disjoint = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_disjoint, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdCopyBuffer)(
         cb_disjoint, rb_buf, scratch_buf, 1,
         &(VkBufferCopy){.srcOffset = 64, .dstOffset = 0, .size = 8});
      VK(PROC(EndCommandBuffer)(cb_disjoint));

      ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_disjoint,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      CHECK(submit_log.cdm_count == 1);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_disjoint);
      printf("ok   %s\n", context);
   }

   context = "2c. same-submit BDA read behind COPY->COMPUTE mem barrier stays on GPU";
   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
               },
         });
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bda_read);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdPushConstants)(cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(rb_va), &rb_va);
      PROC(CmdDispatch)(cb, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
      CHECK(submit_log.cdm_count >= 2);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s (cdm=%u)\n", context, submit_log.cdm_count);
   }

   context = "2d. same-submit BDA write behind exec-only COPY->COMPUTE barrier stays on GPU";
   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = 0,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = 0,
               },
         });
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bda_write);
      PROC(CmdPushConstants)(cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(rb_va), &rb_va);
      PROC(CmdDispatch)(cb, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
      CHECK(submit_log.cdm_count >= 2);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s (cdm=%u)\n", context, submit_log.cdm_count);
   }

   context = "2e. same-submit split availability/visibility barrier keeps BDA read on GPU";
   {
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, rb_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      /* Barrier A: availability only (dstAccessMask == 0). */
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = 0,
               },
         });
      /* Barrier B: visibility only (srcAccessMask == 0). */
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .srcAccessMask = 0,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
               },
         });
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bda_read);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdPushConstants)(cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(rb_va), &rb_va);
      PROC(CmdDispatch)(cb, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count >= 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      printf("ok   %s\n", context);
   }

   /* =========================================================================
    * 3. Contrasting workload 2: cross-submit GPU read + head flush + sticky demotion
    * ========================================================================= */
   context = "3a. cross-submit CopyBuffer src drains + head flush + sticky demotion";
   {
      VkBuffer copy_buf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = readback_usage,
         },
         NULL, &copy_buf));
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, copy_buf, &req);
      VkDeviceMemory copy_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &copy_mem));
      VK(PROC(BindBufferMemory)(device, copy_buf, copy_mem, 0));
      struct hk_device_memory *hk_copy_mem = hk_device_memory_from_handle(copy_mem);

      VkCommandBuffer cb1 = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb1, qpool, 0, 1, copy_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb1));

      VkCommandBuffer cb2 = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyBuffer)(
         cb2, copy_buf, scratch_buf, 1,
         &(VkBufferCopy){.srcOffset = 0, .dstOffset = 0, .size = 8});
      VK(PROC(EndCommandBuffer)(cb2));

      VkSemaphore hold_sem = create_held_binary_sem();
      const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      const uint64_t waits_before =
         p_atomic_read(&hq->host_qcopy.stats_conflict_waits);
      const uint64_t waw_before =
         p_atomic_read(&hq->host_qcopy.stats_conflict_waw_dst);
      const uint64_t demoted_before =
         p_atomic_read(&hq->host_qcopy.stats_demoted_mems);

      /* Submit 1: stripped onto host worker, blocked on hold_sem. */
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &hold_sem,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb1,
         },
         VK_NULL_HANDLE));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);

      /* Release hold_sem as soon as Submit 2 enters conflict wait. */
      struct conflict_releaser_args rargs = {
         .q = hq,
         .syncobj = vk_sem_syncobj(hold_sem),
         .before_waits = waits_before,
      };
      pthread_t rel_thr;
      CHECK(pthread_create(&rel_thr, NULL, conflict_releaser_thread, &rargs) == 0);

      /* Submit 2: reads copy_buf on GPU -> waits on host worker, forces head
       * cdm_host_write_flush, and permanently demotes copy_mem. */
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb2,
         },
         fence));
      pthread_join(rel_thr, NULL);
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));

      CHECK(submit_log.cdm_count >= 1);
      if (dev->cdm_host_write_flush)
         CHECK((submit_log.cdm_base[0] & 1023) == 0);
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_waits) == waits_before + 1);
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_waw_dst) == waw_before + 1);
      CHECK(p_atomic_read(&hq->host_qcopy.stats_demoted_mems) == demoted_before + 1);
      CHECK(p_atomic_read(&hk_copy_mem->qcopy_gpu_conflict_demoted));

      /* The worker signals submit 1 as complete before it unlinks the job. A
       * submit in between counts a conflict wait against that finished job, so
       * let the worker go idle first. */
      hk_host_qcopy_worker_wait_idle(dev, hq);

      /* Submit 3 + 4: copy_mem is demoted, so copy runs on GPU with zero
       * host_qcopy offload and zero conflict waits! */
      const uint64_t ops_after_demote = hq->host_qcopy.stats_offloaded_ops;
      const uint64_t waits_after_demote =
         p_atomic_read(&hq->host_qcopy.stats_conflict_waits);
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb1,
         },
         VK_NULL_HANDLE));
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_after_demote);
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb2,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_waits) ==
            waits_after_demote);

      PROC(DestroySemaphore)(device, hold_sem, NULL);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb2);
      PROC(DestroyBuffer)(device, copy_buf, NULL);
      PROC(FreeMemory)(device, copy_mem, NULL);
      printf("ok   %s\n", context);
   }

   context = "3b. cross-submit 3-submit split-barrier BDA read drains + head flush + sticky demotion";
   {
      VkBuffer bda_buf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = readback_usage,
         },
         NULL, &bda_buf));
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, bda_buf, &req);
      VkDeviceMemory bda_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &bda_mem));
      VK(PROC(BindBufferMemory)(device, bda_buf, bda_mem, 0));
      const VkDeviceAddress bda_va = PROC(GetBufferDeviceAddress)(
         device,
         &(VkBufferDeviceAddressInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = bda_buf,
         });
      CHECK(bda_va != 0);
      struct hk_device_memory *hk_bda_mem = hk_device_memory_from_handle(bda_mem);

      /* Submit 1: host_qcopy to bda_buf (held in flight by hold_sem). */
      VkCommandBuffer cb1 = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb1, qpool, 0, 1, bda_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb1));

      /* Submit 2: barrier-only CB (COPY->COMPUTE mem barrier). */
      VkCommandBuffer cb_bar = alloc_begin_cb(cmd_pool);
      PROC(CmdPipelineBarrier2)(
         cb_bar,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
               },
         });
      VK(PROC(EndCommandBuffer)(cb_bar));

      /* Submit 3: BDA reader dispatch with NO barrier in cb3! */
      VkCommandBuffer cb3 = alloc_begin_cb(cmd_pool);
      PROC(CmdBindPipeline)(cb3, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bda_read);
      PROC(CmdBindDescriptorSets)(cb3, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdPushConstants)(cb3, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(bda_va), &bda_va);
      PROC(CmdDispatch)(cb3, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb3));

      VkSemaphore hold_sem = create_held_binary_sem();
      const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
      const uint64_t waits_before =
         p_atomic_read(&hq->host_qcopy.stats_conflict_waits);
      const uint64_t bda_before =
         p_atomic_read(&hq->host_qcopy.stats_conflict_bda);

      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &hold_sem,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb1,
         },
         VK_NULL_HANDLE));
      CHECK(submit_log.cdm_count == 0);

      /* Submit 2 (barrier-only): propagates trailing_xfer_mem_barrier without
       * stalling. */
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_bar,
         },
         VK_NULL_HANDLE));
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_waits) == waits_before);

      struct conflict_releaser_args rargs = {
         .q = hq,
         .syncobj = vk_sem_syncobj(hold_sem),
         .before_waits = waits_before,
      };
      pthread_t rel_thr;
      CHECK(pthread_create(&rel_thr, NULL, conflict_releaser_thread, &rargs) == 0);

      /* Submit 3: BDA dispatch triggers conflict wait, head flush, and sticky
       * demotion! */
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb3,
         },
         fence));
      pthread_join(rel_thr, NULL);
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));

      CHECK(submit_log.cdm_count >= 1);
      if (dev->cdm_host_write_flush)
         CHECK((submit_log.cdm_base[0] & 1023) == 0);
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_waits) == waits_before + 1);
      CHECK(p_atomic_read(&hq->host_qcopy.stats_conflict_bda) == bda_before + 1);
      CHECK(p_atomic_read(&hk_bda_mem->qcopy_gpu_conflict_demoted));

      /* Submit 4: bda_mem is permanently demoted -> runs on GPU. */
      const uint64_t ops_after = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb1,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_after);

      PROC(DestroySemaphore)(device, hold_sem, NULL);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb1);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_bar);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb3);
      PROC(DestroyBuffer)(device, bda_buf, NULL);
      PROC(FreeMemory)(device, bda_mem, NULL);
      printf("ok   %s\n", context);
   }

   context = "3c. bounded BDA demotion stops 4-clean/1-conflict oscillation";
   {
      VkBuffer osc_buf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = readback_usage,
         },
         NULL, &osc_buf));
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, osc_buf, &req);
      VkDeviceMemory osc_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &osc_mem));
      VK(PROC(BindBufferMemory)(device, osc_buf, osc_mem, 0));
      const VkDeviceAddress osc_va = PROC(GetBufferDeviceAddress)(
         device,
         &(VkBufferDeviceAddressInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = osc_buf,
         });
      CHECK(osc_va != 0);
      struct hk_device_memory *hk_osc_mem = hk_device_memory_from_handle(osc_mem);

      VkCommandBuffer cb_copy = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_copy, qpool, 0, 1, osc_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb_copy));

      VkCommandBuffer cb_bda = alloc_begin_cb(cmd_pool);
      PROC(CmdPipelineBarrier2)(
         cb_bda,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
               },
         });
      PROC(CmdBindPipeline)(cb_bda, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipe_bda_read);
      PROC(CmdBindDescriptorSets)(cb_bda, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdPushConstants)(cb_bda, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(osc_va), &osc_va);
      PROC(CmdDispatch)(cb_bda, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb_bda));

      for (unsigned round = 0; round < 4; ++round) {
         /* 4 clean offloads reset streak to 0, but lifetime count stays monotonic. */
         for (unsigned c = 0; c < 4; ++c) {
            VK(PROC(QueueSubmit)(
               queue, 1,
               &(VkSubmitInfo){
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                  .commandBufferCount = 1,
                  .pCommandBuffers = &cb_copy,
               },
               fence));
            VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(PROC(ResetFences)(device, 1, &fence));
         }
         CHECK(!p_atomic_read(&hk_osc_mem->qcopy_gpu_conflict_demoted));

         VkSemaphore hold_sem = create_held_binary_sem();
         const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
         const uint64_t waits_before =
            p_atomic_read(&hq->host_qcopy.stats_conflict_waits);
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .waitSemaphoreCount = 1,
               .pWaitSemaphores = &hold_sem,
               .pWaitDstStageMask = &wait_stage,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb_copy,
            },
            VK_NULL_HANDLE));

         struct conflict_releaser_args rargs = {
            .q = hq,
            .syncobj = vk_sem_syncobj(hold_sem),
            .before_waits = waits_before,
         };
         pthread_t rel_thr;
         CHECK(pthread_create(&rel_thr, NULL, conflict_releaser_thread, &rargs) == 0);
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb_bda,
            },
            fence));
         pthread_join(rel_thr, NULL);
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         PROC(DestroySemaphore)(device, hold_sem, NULL);

         if (round < 3)
            CHECK(!p_atomic_read(&hk_osc_mem->qcopy_gpu_conflict_demoted));
         else
            CHECK(p_atomic_read(&hk_osc_mem->qcopy_gpu_conflict_demoted));
      }
      CHECK(p_atomic_read(&hk_osc_mem->qcopy_bda_conflicts) == 4);

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_copy);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_bda);
      PROC(DestroyBuffer)(device, osc_buf, NULL);
      PROC(FreeMemory)(device, osc_mem, NULL);
      printf("ok   %s\n", context);
   }

   /* =========================================================================
    * 4. Contrasting workload 3: shared slab + static rejections + semaphores
    * ========================================================================= */
   context = "4a. shared slab with live SSBO descriptor trips sticky demotion";
   {
      VkBuffer qbuf, sbuf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 4096,
            .usage = readback_usage,
         },
         NULL, &qbuf));
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 4096,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
         },
         NULL, &sbuf));
      VkDeviceMemory shared_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = 65536,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &shared_mem));
      VK(PROC(BindBufferMemory)(device, qbuf, shared_mem, 0));
      VK(PROC(BindBufferMemory)(device, sbuf, shared_mem, 4096));
      struct hk_device_memory *hk_shared = hk_device_memory_from_handle(shared_mem);

      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, qbuf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb));

      /* Before sbuf is placed in a descriptor, qbuf offloads cleanly. */
      uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);

      /* Writing sbuf into a descriptor set immediately demotes shared_mem! */
      VkDescriptorSet dset2;
      VK(PROC(AllocateDescriptorSets)(
         device,
         &(VkDescriptorSetAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
         },
         &dset2));
      PROC(UpdateDescriptorSets)(
         device, 1,
         &(VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset2,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo =
               &(VkDescriptorBufferInfo){
                  .buffer = sbuf,
                  .offset = 0,
                  .range = 4096,
               },
         },
         0, NULL);
      CHECK(p_atomic_read(&hk_shared->qcopy_gpu_conflict_demoted));

      ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 1);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      PROC(DestroyBuffer)(device, qbuf, NULL);
      PROC(DestroyBuffer)(device, sbuf, NULL);
      PROC(FreeMemory)(device, shared_mem, NULL);
      printf("ok   %s\n", context);
   }

   context = "4b. capture-replay, disallowed usage, non-coherent, and sparse rejected";
   {
      /* Capture-replay buffer/memory rejected. */
      if (v12.bufferDeviceAddressCaptureReplay) {
         VkBuffer cr_buf;
         VK(PROC(CreateBuffer)(
            device,
            &(VkBufferCreateInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
               .size = 4096,
               .usage = readback_usage,
            },
            NULL, &cr_buf));
         VkMemoryRequirements req;
         PROC(GetBufferMemoryRequirements)(device, cr_buf, &req);
         VkMemoryAllocateFlagsInfo cr_flags = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                     VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
         };
         VkDeviceMemory cr_mem;
         VK(PROC(AllocateMemory)(
            device,
            &(VkMemoryAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &cr_flags,
               .allocationSize = req.size,
               .memoryTypeIndex = host_coherent_idx,
            },
            NULL, &cr_mem));
         VK(PROC(BindBufferMemory)(device, cr_buf, cr_mem, 0));

         VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(
            cb, qpool, 0, 1, cr_buf, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
         VK(PROC(EndCommandBuffer)(cb));
         const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
         PROC(DestroyBuffer)(device, cr_buf, NULL);
         PROC(FreeMemory)(device, cr_mem, NULL);
      }

      /* Disallowed usage (RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT) rejected. */
      if (has_desc_buf) {
         VkBuffer db_buf;
         VK(PROC(CreateBuffer)(
            device,
            &(VkBufferCreateInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .size = 4096,
               .usage = readback_usage |
                        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
            },
            NULL, &db_buf));
         VkMemoryRequirements req;
         PROC(GetBufferMemoryRequirements)(device, db_buf, &req);
         VkDeviceMemory db_mem;
         VK(PROC(AllocateMemory)(
            device,
            &(VkMemoryAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &bda_alloc_flags,
               .allocationSize = req.size,
               .memoryTypeIndex = host_coherent_idx,
            },
            NULL, &db_mem));
         VK(PROC(BindBufferMemory)(device, db_buf, db_mem, 0));

         VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(
            cb, qpool, 0, 1, db_buf, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
         VK(PROC(EndCommandBuffer)(cb));
         const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
         PROC(DestroyBuffer)(device, db_buf, NULL);
         PROC(FreeMemory)(device, db_mem, NULL);
      }

      /* Non-coherent memory type (if advertised) rejected. */
      const uint32_t non_coh_idx = find_mem_type(
         &mem_props, rb_req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      if (non_coh_idx != UINT32_MAX) {
         VkBuffer nc_buf;
         VK(PROC(CreateBuffer)(
            device,
            &(VkBufferCreateInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .size = 4096,
               .usage = readback_usage,
            },
            NULL, &nc_buf));
         VkDeviceMemory nc_mem;
         VK(PROC(AllocateMemory)(
            device,
            &(VkMemoryAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &bda_alloc_flags,
               .allocationSize = 4096,
               .memoryTypeIndex = non_coh_idx,
            },
            NULL, &nc_mem));
         VK(PROC(BindBufferMemory)(device, nc_buf, nc_mem, 0));
         VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(
            cb, qpool, 0, 1, nc_buf, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
         VK(PROC(EndCommandBuffer)(cb));
         const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
         PROC(DestroyBuffer)(device, nc_buf, NULL);
         PROC(FreeMemory)(device, nc_mem, NULL);
      }

      /* Sparse buffer rejected cleanly. */
      if (feats.sparseBinding) {
         VkBuffer sp_buf;
         VK(PROC(CreateBuffer)(
            device,
            &(VkBufferCreateInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
               .size = 65536,
               .usage = readback_usage,
            },
            NULL, &sp_buf));
         VkDeviceMemory sp_mem;
         VK(PROC(AllocateMemory)(
            device,
            &(VkMemoryAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &bda_alloc_flags,
               .allocationSize = 65536,
               .memoryTypeIndex = host_coherent_idx,
            },
            NULL, &sp_mem));
         VK(PROC(QueueBindSparse)(
            queue, 1,
            &(VkBindSparseInfo){
               .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
               .bufferBindCount = 1,
               .pBufferBinds =
                  &(VkSparseBufferMemoryBindInfo){
                     .buffer = sp_buf,
                     .bindCount = 1,
                     .pBinds =
                        &(VkSparseMemoryBind){
                           .resourceOffset = 0,
                           .size = 65536,
                           .memory = sp_mem,
                           .memoryOffset = 0,
                        },
                  },
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));

         VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(
            cb, qpool, 0, 1, sp_buf, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
         VK(PROC(EndCommandBuffer)(cb));
         const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before);
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
         PROC(DestroyBuffer)(device, sp_buf, NULL);
         PROC(FreeMemory)(device, sp_mem, NULL);
      }
      printf("ok   %s\n", context);
   }

   context = "4c. binary and timeline semaphore signal ordering preserved";
   {
      VkSemaphore bin_sem;
      VK(PROC(CreateSemaphore)(
         device,
         &(VkSemaphoreCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         },
         NULL, &bin_sem));
      VkSemaphore tl_sem = create_timeline_sem(0);

      set_query_timestamps(qpool, 0xabcdef0123456789ull, 0x9876543210fedcbaull);
      rb_map[32] = 0;

      VkCommandBuffer cb_copy = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_copy, qpool, 0, 1, rb_buf, 32 * sizeof(uint64_t), sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb_copy));

      VkCommandBuffer cb_wait = alloc_begin_cb(cmd_pool);
      PROC(CmdBindPipeline)(cb_wait, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_no_bda);
      PROC(CmdBindDescriptorSets)(cb_wait, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe_layout, 0, 1, &dset, 0, NULL);
      PROC(CmdDispatch)(cb_wait, 1, 1, 1);
      VK(PROC(EndCommandBuffer)(cb_wait));

      const VkSemaphore sig_sems[2] = {bin_sem, tl_sem};
      const uint64_t sig_vals[2] = {0, 7};
      const VkTimelineSemaphoreSubmitInfo tl_sig = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .signalSemaphoreValueCount = 2,
         .pSignalSemaphoreValues = sig_vals,
      };
      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &tl_sig,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_copy,
            .signalSemaphoreCount = 2,
            .pSignalSemaphores = sig_sems,
         },
         VK_NULL_HANDLE));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);

      const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &bin_sem,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_wait,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));

      uint64_t tl_val = 0;
      VK(PROC(GetSemaphoreCounterValue)(device, tl_sem, &tl_val));
      CHECK(tl_val == 7);
      CHECK(rb_map[32] == 0xabcdef0123456789ull);

      PROC(DestroySemaphore)(device, bin_sem, NULL);
      PROC(DestroySemaphore)(device, tl_sem, NULL);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_copy);
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_wait);
      printf("ok   %s\n", context);
   }

   /* Keep bloom-poisoned 4d slabs alive across scenario 17 so the VMA allocator
    * does not hand their 64 KB VA window back to 17's fresh slabs. */
   VkBuffer wbuf_4d = VK_NULL_HANDLE, pbuf_4d = VK_NULL_HANDLE;
   VkDeviceMemory wmem_4d = VK_NULL_HANDLE, pmem_4d = VK_NULL_HANDLE;
   context = "4d. raw-address descriptor note takes zero locks on non-qcopy & demoted VAs + bloom catches pre-reg";
   {
      /* Hold image_va_binds_lock across a non-qcopy_dst VA call: if it tried to
       * take the mutex, this test would deadlock immediately. */
      struct hk_buffer *hk_scratch = hk_buffer_from_handle(scratch_buf);
      const uint64_t scratch_va = hk_buffer_address(hk_scratch, 0, true);
      simple_mtx_lock(&dev->image_va_binds_lock);
      hk_device_memory_note_qcopy_gpu_bound_addr(dev, scratch_va);
      simple_mtx_unlock(&dev->image_va_binds_lock);

      /* Active watched qcopy_dst slab: first raw-addr hit demotes & unwatches it,
       * and a second call takes zero locks! */
      VkBuffer wbuf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = readback_usage,
         },
         NULL, &wbuf));
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, wbuf, &req);
      VkDeviceMemory wmem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &wmem));
      VK(PROC(BindBufferMemory)(device, wbuf, wmem, 0));
      const VkDeviceAddress wva = PROC(GetBufferDeviceAddress)(
         device,
         &(VkBufferDeviceAddressInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = wbuf,
         });
      struct hk_device_memory *hk_wmem = hk_device_memory_from_handle(wmem);

      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 1, wbuf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb));
      CHECK(p_atomic_read(&hk_wmem->qcopy_dst_watched));
      CHECK(!p_atomic_read(&hk_wmem->qcopy_gpu_conflict_demoted));

      hk_device_memory_note_qcopy_gpu_bound_addr(dev, wva);
      CHECK(p_atomic_read(&hk_wmem->qcopy_gpu_conflict_demoted));
      CHECK(!p_atomic_read(&hk_wmem->qcopy_dst_watched));

      /* Second call on the now-demoted slab must NOT take image_va_binds_lock. */
      simple_mtx_lock(&dev->image_va_binds_lock);
      hk_device_memory_note_qcopy_gpu_bound_addr(dev, wva);
      simple_mtx_unlock(&dev->image_va_binds_lock);

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);
      wbuf_4d = wbuf;
      wmem_4d = wmem;

      /* Pre-registration ordering: raw-addr called BEFORE first query copy on a
       * fresh slab is caught by the 64 Kbit bloom filter at registration time. */
      VkBuffer pbuf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = readback_usage,
         },
         NULL, &pbuf));
      PROC(GetBufferMemoryRequirements)(device, pbuf, &req);
      VkDeviceMemory pmem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &pmem));
      VK(PROC(BindBufferMemory)(device, pbuf, pmem, 0));
      const VkDeviceAddress pva = PROC(GetBufferDeviceAddress)(
         device,
         &(VkBufferDeviceAddressInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = pbuf,
         });
      struct hk_device_memory *hk_pmem = hk_device_memory_from_handle(pmem);

      /* Lock-free pre-registration raw-address note! */
      simple_mtx_lock(&dev->image_va_binds_lock);
      hk_device_memory_note_qcopy_gpu_bound_addr(dev, pva);
      simple_mtx_unlock(&dev->image_va_binds_lock);

      VkCommandBuffer cb_p = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb_p, qpool, 0, 1, pbuf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      VK(PROC(EndCommandBuffer)(cb_p));
      CHECK(p_atomic_read(&hk_pmem->qcopy_gpu_conflict_demoted));
      CHECK(!p_atomic_read(&hk_pmem->qcopy_dst_watched));

      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_p);
      pbuf_4d = pbuf;
      pmem_4d = pmem;
      printf("ok   %s\n", context);
   }

   /* =========================================================================
    * 17. DXR 1.0+ vkd3d-proton readback buffer (SHADER_BINDING_TABLE_BIT_KHR)
    *     + SBT bind demotion and TraceRaysIndirect2 BDA hazard coverage
    * ========================================================================= */
   context = "17. DXR 1.0+ SBT-flagged readback offload + SBT bind/Indirect2 demotion";
   {
      /* Drain any unpublished CDM writes left on queue by earlier tests (e.g.
       * 4c's cb_wait) so 17a verifies both query-copy stripping and host_flush
       * elision (cdm_count == 0) on chips where hk_cdm_host_flush_needed(). */
      {
         VkCommandBuffer cb_drain = alloc_begin_cb(cmd_pool);
         PROC(CmdPipelineBarrier2)(
            cb_drain,
            &(VkDependencyInfo){
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers =
                  &(VkMemoryBarrier2){
                     .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                     .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                     .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                     .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                  },
            });
         VK(PROC(EndCommandBuffer)(cb_drain));
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb_drain,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_drain);
      }

      const VkBufferUsageFlags dxr_readback_usage =
         readback_usage | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
         VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
         VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
         VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;

      /* 17a. Positive: full DXR 1.0+ vkd3d-proton READBACK buffer offloads. */
      VkBuffer dxr_buf;
      VK(PROC(CreateBuffer)(
         device,
         &(VkBufferCreateInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536,
            .usage = dxr_readback_usage,
         },
         NULL, &dxr_buf));
      VkMemoryRequirements req;
      PROC(GetBufferMemoryRequirements)(device, dxr_buf, &req);
      VkDeviceMemory dxr_mem;
      VK(PROC(AllocateMemory)(
         device,
         &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &bda_alloc_flags,
            .allocationSize = req.size,
            .memoryTypeIndex = host_coherent_idx,
         },
         NULL, &dxr_mem));
      VK(PROC(BindBufferMemory)(device, dxr_buf, dxr_mem, 0));
      void *dxr_map_void = NULL;
      VK(PROC(MapMemory)(device, dxr_mem, 0, 65536, 0, &dxr_map_void));
      uint64_t *dxr_map = dxr_map_void;
      memset(dxr_map, 0, 256);

      const VkDeviceAddress dxr_va = PROC(GetBufferDeviceAddress)(
         device,
         &(VkBufferDeviceAddressInfo){
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = dxr_buf,
         });
      CHECK(dxr_va != 0);
      struct hk_device_memory *hk_dxr_mem =
         hk_device_memory_from_handle(dxr_mem);
      CHECK(p_atomic_read(&hk_dxr_mem->qcopy_bda_queried));
      CHECK(!p_atomic_read(&hk_dxr_mem->qcopy_gpu_conflict_demoted));

      set_query_timestamps(qpool, 0x5566778899aabbccull, 0x11223344aabbccddull);
      VkCommandBuffer cb = alloc_begin_cb(cmd_pool);
      PROC(CmdCopyQueryPoolResults)(
         cb, qpool, 0, 2, dxr_buf, 0, sizeof(uint64_t),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      PROC(CmdPipelineBarrier2)(
         cb,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers =
               &(VkMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                  .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                  .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
               },
         });
      VK(PROC(EndCommandBuffer)(cb));

      const uint64_t ops_before = hq->host_qcopy.stats_offloaded_ops;
      reset_submit_log();
      VK(PROC(QueueSubmit)(
         queue, 1,
         &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         },
         fence));
      VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
      VK(PROC(ResetFences)(device, 1, &fence));
      CHECK(submit_log.cdm_count == 0);
      CHECK(hq->host_qcopy.stats_offloaded_ops == ops_before + 1);
      CHECK(dxr_map[0] == 0x5566778899aabbccull);
      CHECK(dxr_map[1] == 0x11223344aabbccddull);
      CHECK(!p_atomic_read(&hk_dxr_mem->qcopy_gpu_conflict_demoted));
      CHECK(p_atomic_read(&hk_dxr_mem->qcopy_dst_watched));
      PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb);

      /* 17b. Negative: ACCELERATION_STRUCTURE_STORAGE_BIT_KHR stays rejected. */
      {
         VkBuffer as_buf;
         VK(PROC(CreateBuffer)(
            device,
            &(VkBufferCreateInfo){
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .size = 4096,
               .usage = dxr_readback_usage |
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
            },
            NULL, &as_buf));
         VkMemoryRequirements as_req;
         PROC(GetBufferMemoryRequirements)(device, as_buf, &as_req);
         VkDeviceMemory as_mem;
         VK(PROC(AllocateMemory)(
            device,
            &(VkMemoryAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &bda_alloc_flags,
               .allocationSize = as_req.size,
               .memoryTypeIndex = host_coherent_idx,
            },
            NULL, &as_mem));
         VK(PROC(BindBufferMemory)(device, as_buf, as_mem, 0));

         VkCommandBuffer cb_as = alloc_begin_cb(cmd_pool);
         PROC(CmdCopyQueryPoolResults)(
            cb_as, qpool, 0, 1, as_buf, 0, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
         VK(PROC(EndCommandBuffer)(cb_as));
         const uint64_t ops_as = hq->host_qcopy.stats_offloaded_ops;
         reset_submit_log();
         VK(PROC(QueueSubmit)(
            queue, 1,
            &(VkSubmitInfo){
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cb_as,
            },
            fence));
         VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
         VK(PROC(ResetFences)(device, 1, &fence));
         CHECK(submit_log.cdm_count >= 1);
         CHECK(hq->host_qcopy.stats_offloaded_ops == ops_as);
         PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_as);
         PROC(DestroyBuffer)(device, as_buf, NULL);
         PROC(FreeMemory)(device, as_mem, NULL);
      }

      if (has_rt_pipeline) {
         const VkPushConstantRange rt_push = {
            .stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
            .offset = 0,
            .size = sizeof(VkDeviceAddress),
         };
         VkPipelineLayout rt_layout;
         VK(PROC(CreatePipelineLayout)(
            device,
            &(VkPipelineLayoutCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
               .pushConstantRangeCount = 1,
               .pPushConstantRanges = &rt_push,
            },
            NULL, &rt_layout));
         VkShaderModule rt_mod;
         VK(PROC(CreateShaderModule)(
            device,
            &(VkShaderModuleCreateInfo){
               .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
               .codeSize = sizeof(rt_raygen_code),
               .pCode = rt_raygen_code,
            },
            NULL, &rt_mod));
         VkPipelineShaderStageCreateInfo rt_stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
            .module = rt_mod,
            .pName = "main",
         };
         VkRayTracingShaderGroupCreateInfoKHR rt_group = {
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = 0,
            .closestHitShader = VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         };
         VkPipeline rt_pipe_handle;
         VK(PROC(CreateRayTracingPipelinesKHR)(
            device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
            &(VkRayTracingPipelineCreateInfoKHR){
               .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
               .stageCount = 1,
               .pStages = &rt_stage,
               .groupCount = 1,
               .pGroups = &rt_group,
               .maxPipelineRayRecursionDepth = 1,
               .layout = rt_layout,
            },
            NULL, &rt_pipe_handle));
         PROC(DestroyShaderModule)(device, rt_mod, NULL);

         const uint64_t scratch_va =
            hk_buffer_address(hk_buffer_from_handle(scratch_buf), 0, true);
         const VkStridedDeviceAddressRegionKHR none = {0};
         const VkStridedDeviceAddressRegionKHR scratch_sbt = {
            .deviceAddress = scratch_va,
            .stride = 64,
            .size = 64,
         };

         /* 17c. Negative: vkCmdTraceRaysKHR binding an SBT region inside an
          * already-registered qcopy_dst slab demotes it immediately and forces
          * subsequent query copies back to the GPU. */
         {
            const VkStridedDeviceAddressRegionKHR slab_sbt = {
               .deviceAddress = dxr_va + 256,
               .stride = 64,
               .size = 64,
            };
            VkCommandBuffer cb_tr = alloc_begin_cb(cmd_pool);
            PROC(CmdPushConstants)(cb_tr, rt_layout,
                                   VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                                   sizeof(scratch_va), &scratch_va);
            PROC(CmdBindPipeline)(cb_tr, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                  rt_pipe_handle);
            PROC(CmdTraceRaysKHR)(cb_tr, &scratch_sbt, &slab_sbt, &none, &none,
                                  1, 1, 1);
            VK(PROC(EndCommandBuffer)(cb_tr));
            CHECK(p_atomic_read(&hk_dxr_mem->qcopy_gpu_conflict_demoted));
            CHECK(!p_atomic_read(&hk_dxr_mem->qcopy_dst_watched));
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_tr);

            VkCommandBuffer cb_after = alloc_begin_cb(cmd_pool);
            PROC(CmdCopyQueryPoolResults)(
               cb_after, qpool, 0, 1, dxr_buf, 0, sizeof(uint64_t),
               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            VK(PROC(EndCommandBuffer)(cb_after));
            const uint64_t ops_dem = hq->host_qcopy.stats_offloaded_ops;
            reset_submit_log();
            VK(PROC(QueueSubmit)(
               queue, 1,
               &(VkSubmitInfo){
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                  .commandBufferCount = 1,
                  .pCommandBuffers = &cb_after,
               },
               fence));
            VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(PROC(ResetFences)(device, 1, &fence));
            CHECK(submit_log.cdm_count >= 1);
            CHECK(hq->host_qcopy.stats_offloaded_ops == ops_dem);
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_after);
         }

         /* 17d. Negative: vkCmdTraceRaysIndirectKHR with hit SBT in a second
          * registered slab (while indirectDeviceAddress is in scratch) demotes
          * that slab too. */
         VkBuffer ind_buf = VK_NULL_HANDLE;
         VkDeviceMemory ind_mem = VK_NULL_HANDLE;
         if (has_rt_indirect) {
            VK(PROC(CreateBuffer)(
               device,
               &(VkBufferCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = 65536,
                  .usage = dxr_readback_usage,
               },
               NULL, &ind_buf));
            VkMemoryRequirements ind_req;
            PROC(GetBufferMemoryRequirements)(device, ind_buf, &ind_req);
            VK(PROC(AllocateMemory)(
               device,
               &(VkMemoryAllocateInfo){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                  .pNext = &bda_alloc_flags,
                  .allocationSize = ind_req.size,
                  .memoryTypeIndex = host_coherent_idx,
               },
               NULL, &ind_mem));
            VK(PROC(BindBufferMemory)(device, ind_buf, ind_mem, 0));
            const VkDeviceAddress ind_va = PROC(GetBufferDeviceAddress)(
               device,
               &(VkBufferDeviceAddressInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                  .buffer = ind_buf,
               });
            struct hk_device_memory *hk_ind_mem =
               hk_device_memory_from_handle(ind_mem);

            VkCommandBuffer cb_reg = alloc_begin_cb(cmd_pool);
            PROC(CmdCopyQueryPoolResults)(
               cb_reg, qpool, 0, 1, ind_buf, 0, sizeof(uint64_t),
               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            VK(PROC(EndCommandBuffer)(cb_reg));
            CHECK(!p_atomic_read(&hk_ind_mem->qcopy_gpu_conflict_demoted));
            CHECK(p_atomic_read(&hk_ind_mem->qcopy_dst_watched));
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_reg);

            const VkStridedDeviceAddressRegionKHR hit_sbt = {
               .deviceAddress = ind_va + 512,
               .stride = 64,
               .size = 64,
            };
            VkCommandBuffer cb_tri = alloc_begin_cb(cmd_pool);
            PROC(CmdPushConstants)(cb_tri, rt_layout,
                                   VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                                   sizeof(scratch_va), &scratch_va);
            PROC(CmdBindPipeline)(cb_tri,
                                  VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                  rt_pipe_handle);
            PROC(CmdTraceRaysIndirectKHR)(cb_tri, &scratch_sbt, &none, &hit_sbt,
                                          &none, scratch_va + 1024);
            VK(PROC(EndCommandBuffer)(cb_tri));
            CHECK(p_atomic_read(&hk_ind_mem->qcopy_gpu_conflict_demoted));
            CHECK(!p_atomic_read(&hk_ind_mem->qcopy_dst_watched));
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_tri);
         }

         /* 17e. Negative: pre-registration vkCmdTraceRaysKHR callable SBT on a
          * fresh slab is caught by the 64 KB bloom filter at first qcopy. */
         VkBuffer pre_buf = VK_NULL_HANDLE;
         VkDeviceMemory pre_mem = VK_NULL_HANDLE;
         {
            VK(PROC(CreateBuffer)(
               device,
               &(VkBufferCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = 65536,
                  .usage = dxr_readback_usage,
               },
               NULL, &pre_buf));
            VkMemoryRequirements pre_req;
            PROC(GetBufferMemoryRequirements)(device, pre_buf, &pre_req);
            VK(PROC(AllocateMemory)(
               device,
               &(VkMemoryAllocateInfo){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                  .pNext = &bda_alloc_flags,
                  .allocationSize = pre_req.size,
                  .memoryTypeIndex = host_coherent_idx,
               },
               NULL, &pre_mem));
            VK(PROC(BindBufferMemory)(device, pre_buf, pre_mem, 0));
            const VkDeviceAddress pre_va = PROC(GetBufferDeviceAddress)(
               device,
               &(VkBufferDeviceAddressInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                  .buffer = pre_buf,
               });
            struct hk_device_memory *hk_pre_mem =
               hk_device_memory_from_handle(pre_mem);

            const VkStridedDeviceAddressRegionKHR call_sbt = {
               .deviceAddress = pre_va + 128,
               .stride = 64,
               .size = 64,
            };
            VkCommandBuffer cb_pre_tr = alloc_begin_cb(cmd_pool);
            PROC(CmdPushConstants)(cb_pre_tr, rt_layout,
                                   VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                                   sizeof(scratch_va), &scratch_va);
            PROC(CmdBindPipeline)(cb_pre_tr,
                                  VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                  rt_pipe_handle);
            PROC(CmdTraceRaysKHR)(cb_pre_tr, &scratch_sbt, &none, &none,
                                  &call_sbt, 1, 1, 1);
            VK(PROC(EndCommandBuffer)(cb_pre_tr));
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_pre_tr);

            VkCommandBuffer cb_pre_qc = alloc_begin_cb(cmd_pool);
            PROC(CmdCopyQueryPoolResults)(
               cb_pre_qc, qpool, 0, 1, pre_buf, 0, sizeof(uint64_t),
               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            VK(PROC(EndCommandBuffer)(cb_pre_qc));
            CHECK(p_atomic_read(&hk_pre_mem->qcopy_gpu_conflict_demoted));
            CHECK(!p_atomic_read(&hk_pre_mem->qcopy_dst_watched));

            const uint64_t ops_pre = hq->host_qcopy.stats_offloaded_ops;
            reset_submit_log();
            VK(PROC(QueueSubmit)(
               queue, 1,
               &(VkSubmitInfo){
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                  .commandBufferCount = 1,
                  .pCommandBuffers = &cb_pre_qc,
               },
               fence));
            VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(PROC(ResetFences)(device, 1, &fence));
            CHECK(submit_log.cdm_count >= 1);
            CHECK(hq->host_qcopy.stats_offloaded_ops == ops_pre);
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_pre_qc);
         }

         /* 17f. Negative: vkCmdTraceRaysIndirect2KHR (GPU-supplied SBT) after
          * COPY/TRANSFER_WRITE -> RAY_TRACING_SHADER barrier on a BDA-queried
          * slab refuses same-submit host_qcopy offload. */
         if (has_rt_indirect2) {
            VkBuffer i2_buf;
            VK(PROC(CreateBuffer)(
               device,
               &(VkBufferCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = 65536,
                  .usage = dxr_readback_usage,
               },
               NULL, &i2_buf));
            VkMemoryRequirements i2_req;
            PROC(GetBufferMemoryRequirements)(device, i2_buf, &i2_req);
            VkDeviceMemory i2_mem;
            VK(PROC(AllocateMemory)(
               device,
               &(VkMemoryAllocateInfo){
                  .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                  .pNext = &bda_alloc_flags,
                  .allocationSize = i2_req.size,
                  .memoryTypeIndex = host_coherent_idx,
               },
               NULL, &i2_mem));
            VK(PROC(BindBufferMemory)(device, i2_buf, i2_mem, 0));
            const VkDeviceAddress i2_va = PROC(GetBufferDeviceAddress)(
               device,
               &(VkBufferDeviceAddressInfo){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                  .buffer = i2_buf,
               });
            CHECK(i2_va != 0);

            VkCommandBuffer cb_i2 = alloc_begin_cb(cmd_pool);
            PROC(CmdCopyQueryPoolResults)(
               cb_i2, qpool, 0, 1, i2_buf, 0, sizeof(uint64_t),
               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            PROC(CmdPipelineBarrier2)(
               cb_i2,
               &(VkDependencyInfo){
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .memoryBarrierCount = 1,
                  .pMemoryBarriers =
                     &(VkMemoryBarrier2){
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        .dstStageMask =
                           VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                        .dstAccessMask =
                           VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR,
                     },
               });
            PROC(CmdPushConstants)(cb_i2, rt_layout,
                                   VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0,
                                   sizeof(scratch_va), &scratch_va);
            PROC(CmdBindPipeline)(cb_i2,
                                  VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                                  rt_pipe_handle);
            PROC(CmdTraceRaysIndirect2KHR)(cb_i2, scratch_va + 2048);
            VK(PROC(EndCommandBuffer)(cb_i2));

            const uint64_t ops_i2 = hq->host_qcopy.stats_offloaded_ops;
            reset_submit_log();
            VK(PROC(QueueSubmit)(
               queue, 1,
               &(VkSubmitInfo){
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                  .commandBufferCount = 1,
                  .pCommandBuffers = &cb_i2,
               },
               fence));
            VK(PROC(WaitForFences)(device, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(PROC(ResetFences)(device, 1, &fence));
            CHECK(submit_log.cdm_count >= 1);
            CHECK(hq->host_qcopy.stats_offloaded_ops == ops_i2);
            PROC(FreeCommandBuffers)(device, cmd_pool, 1, &cb_i2);
            PROC(DestroyBuffer)(device, i2_buf, NULL);
            PROC(FreeMemory)(device, i2_mem, NULL);
         }

         if (ind_buf != VK_NULL_HANDLE)
            PROC(DestroyBuffer)(device, ind_buf, NULL);
         if (ind_mem != VK_NULL_HANDLE)
            PROC(FreeMemory)(device, ind_mem, NULL);
         if (pre_buf != VK_NULL_HANDLE)
            PROC(DestroyBuffer)(device, pre_buf, NULL);
         if (pre_mem != VK_NULL_HANDLE)
            PROC(FreeMemory)(device, pre_mem, NULL);
         PROC(DestroyPipeline)(device, rt_pipe_handle, NULL);
         PROC(DestroyPipelineLayout)(device, rt_layout, NULL);
      }

      PROC(UnmapMemory)(device, dxr_mem);
      PROC(DestroyBuffer)(device, dxr_buf, NULL);
      PROC(FreeMemory)(device, dxr_mem, NULL);
      PROC(DestroyBuffer)(device, wbuf_4d, NULL);
      PROC(FreeMemory)(device, wmem_4d, NULL);
      PROC(DestroyBuffer)(device, pbuf_4d, NULL);
      PROC(FreeMemory)(device, pmem_4d, NULL);
      printf("ok   %s (rt=%s, indirect=%s, indirect2=%s)\n", context,
             has_rt_pipeline ? "yes" : "no",
             has_rt_indirect ? "yes" : "no",
             has_rt_indirect2 ? "yes" : "no");
   }

   VK(PROC(DeviceWaitIdle)(device));
   PROC(DestroyFence)(device, fence, NULL);
   PROC(UnmapMemory)(device, rb_mem);
   PROC(DestroyBuffer)(device, rb_buf, NULL);
   PROC(FreeMemory)(device, rb_mem, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyBuffer)(device, scratch_buf, NULL);
   PROC(FreeMemory)(device, scratch_mem, NULL);
   PROC(DestroyPipeline)(device, pipe_no_bda, NULL);
   PROC(DestroyPipeline)(device, pipe_bda_read, NULL);
   PROC(DestroyPipeline)(device, pipe_bda_write, NULL);
   PROC(DestroyPipelineLayout)(device, pipe_layout, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroyQueryPool)(device, qpool, NULL);
   PROC(DestroyCommandPool)(device, cmd_pool, NULL);
   PROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
