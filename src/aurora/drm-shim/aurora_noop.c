/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * ASAHI_SHIM_AURORA=1: the no-op shim speaks drm/aurora (DRM name
 * "aurora-agx", UAPI 3.1, aurora_drm.h) on an M5 Pro, so the aurora backend
 * (agx_device_aurora.c) runs offline as it does on the J714s.
 *
 * GET_INFO reports what drm/aurora reports there (chip.rs fill_device_info).
 * VM_CREATE, VM_BIND, GEM_CREATE, GEM_USERPTR, QUEUE_CREATE and KICK refuse
 * what drm/aurora's file.rs, vm.rs and ring.rs refuse, and print each
 * refusal, as does any asahi_drm.h ioctl that reaches an aurora ioctl number.
 * KICK checks packet layout and feature gates, not hardware resource plans
 * or shader scratch layouts. Nothing executes: packets are consumed at once.
 *
 * ASAHI_SHIM_AURORA_FEAT=<hex> sets feat_compat (default 0x3: compute
 * resources and visible completion, as r2b-A reports on the J714s).
 * ASAHI_SHIM_AURORA_HIGH=1 admits HIGH queues; by default they get EACCES,
 * as for a client without CAP_SYS_NICE that is not DRM master.
 * ASAHI_SHIM_AURORA_OTHERS=<vms>,<queues>,<graphs> is what other processes
 * (the compositor) hold of the device pools, for file.rs may_take.
 * ASAHI_SHIM_AURORA_TRACE=1 prints every KICK.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "drm-shim/drm_shim.h"
#include "drm-uapi/aurora_drm.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include "aurora_noop.h"

#define AURORA_PAGE           16384ull
#define AURORA_VM_START       0x4000ull
#define AURORA_VM_END         0x2fffff80000ull
#define AURORA_VM_KERNEL_MIN  0x200000000ull
#define AURORA_MIN_RING       16384u
#define AURORA_MAX_RING       (4u * 1024 * 1024)
#define AURORA_DEFAULT_RING   65536u
#define AURORA_MAX_QUEUES     32
#define AURORA_MAX_VMS        58
#define AURORA_GRAPH_POOL     32
#define AURORA_MAX_BIND_OPS   1024
#define AURORA_MAX_KICK_SYNCS 4096
#define AURORA_MAX_SAMPLERS   0x10000u

struct aurora_vm_range {
   uint64_t kstart, kend;
};

struct aurora_shim_vm {
   bool used;
   struct shim_fd *owner;
   uint32_t id;
   struct aurora_vm_range range;
   struct shim_bo *status;
};

struct aurora_shim_queue {
   bool used, graph;
   struct shim_fd *owner;
   uint32_t id, vm_id, ring_bytes, cons;
   uint64_t completed_timeline;
   struct shim_bo *ring, *progress;
};

static struct {
   simple_mtx_t lock;
   struct aurora_shim_vm vms[AURORA_MAX_VMS];
   struct aurora_shim_queue queues[AURORA_MAX_QUEUES];
   uint32_t next_vm, next_queue;
   uint64_t feat;
   bool trace, high;
   /* What other processes hold: VMs, queues, render graphs. */
   uint32_t others[3];
   unsigned kicks, packets, refusals;
   uint32_t peak[3];
} aurora = {
   .lock = SIMPLE_MTX_INITIALIZER,
   .next_vm = 1,
   .next_queue = 1,
};

static int
aurora_refuse(int err, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   fprintf(stderr, "shim(aurora): refused: ");
   vfprintf(stderr, fmt, ap);
   fprintf(stderr, " -> %s\n", strerror(err));
   va_end(ap);
   p_atomic_inc(&aurora.refusals);
   errno = err;
   return -1;
}

/* An asahi_drm.h ioctl with the same number reaches the aurora handler in the
 * DRM core, which copies the aurora struct's size: always a bug. */
static bool
aurora_wrong(unsigned long request, unsigned long expected, const char *name)
{
   if (request == expected)
      return false;
   fprintf(stderr,
           "shim(aurora): ioctl 0x%08lx is not DRM_IOCTL_AURORA_%s (0x%08lx): "
           "an asahi_drm.h ioctl reached drm/aurora\n",
           request, name, expected);
   p_atomic_inc(&aurora.refusals);
   errno = EINVAL;
   return true;
}

static struct shim_bo *
aurora_internal_bo(size_t size)
{
   struct shim_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return NULL;
   if (drm_shim_bo_init(bo, size)) {
      free(bo);
      return NULL;
   }
   static const uint8_t zero[16384];
   for (size_t off = 0; off < size; off += sizeof(zero))
      pwrite(shim_device.mem_fd, zero, MIN2(sizeof(zero), size - off),
             bo->mem_addr + off);
   return bo;
}

static struct aurora_shim_vm *
aurora_find_vm(uint32_t id)
{
   for (unsigned i = 0; i < AURORA_MAX_VMS; i++) {
      if (aurora.vms[i].used && aurora.vms[i].id == id)
         return &aurora.vms[i];
   }
   return NULL;
}

/* A VM slot may be reused once the lock is released. Keep one snapshot
 * for the entire bind operation, including all entries of a batch.
 */
static bool
aurora_get_vm_range(uint32_t id, struct aurora_vm_range *range)
{
   simple_mtx_lock(&aurora.lock);
   const struct aurora_shim_vm *vm = aurora_find_vm(id);
   if (vm)
      *range = vm->range;
   simple_mtx_unlock(&aurora.lock);
   return vm != NULL;
}

static struct aurora_shim_queue *
aurora_find_queue(uint32_t id)
{
   for (unsigned i = 0; i < AURORA_MAX_QUEUES; i++) {
      if (aurora.queues[i].used && aurora.queues[i].id == id)
         return &aurora.queues[i];
   }
   return NULL;
}

/* file.rs may_take: a process may hold half of a pool; beyond that it needs
 * an eighth of the pool left for the others, unless (for what it does not
 * keep with a VM) no other process holds any. */
static bool
aurora_may_take(unsigned kind, uint32_t held, uint32_t pool, bool keep)
{
   uint32_t total = held + aurora.others[kind];
   uint32_t reserve = MAX2(pool / 8, 1);
   return held < pool / 2 || (!keep && held == total) ||
          (pool > total + 1 && pool - (total + 1) >= reserve);
}

static uint32_t
aurora_held(unsigned kind)
{
   uint32_t n = 0;
   for (unsigned i = 0; i < AURORA_MAX_VMS && kind == 0; i++)
      n += aurora.vms[i].used;
   for (unsigned i = 0; i < AURORA_MAX_QUEUES && kind; i++) {
      n += kind == 1 ? aurora.queues[i].used
                     : (aurora.queues[i].used && aurora.queues[i].graph);
   }
   return n;
}

static void
aurora_note_peak(void)
{
   for (unsigned k = 0; k < 3; k++)
      aurora.peak[k] = MAX2(aurora.peak[k], aurora_held(k));
}

static void
aurora_fd_close(struct shim_fd *shim_fd)
{
   simple_mtx_lock(&aurora.lock);
   for (unsigned i = 0; i < AURORA_MAX_QUEUES; i++) {
      struct aurora_shim_queue *q = &aurora.queues[i];
      if (q->used && q->owner == shim_fd) {
         drm_shim_bo_put(q->ring);
         drm_shim_bo_put(q->progress);
         memset(q, 0, sizeof(*q));
      }
   }
   for (unsigned i = 0; i < AURORA_MAX_VMS; i++) {
      struct aurora_shim_vm *vm = &aurora.vms[i];
      if (vm->used && vm->owner == shim_fd) {
         drm_shim_bo_put(vm->status);
         memset(vm, 0, sizeof(*vm));
      }
   }
   simple_mtx_unlock(&aurora.lock);
}

/* vm.rs va_overlaps_reserved for an M5 VM. */
static const char *
aurora_va_reserved(const struct aurora_vm_range *vm, uint64_t va, uint64_t end)
{
   static const struct {
      uint64_t start, end;
      const char *name;
   } holes[] = {
      {0x1002000000ull, 0x1100000000ull, "SKSM render compact window"},
      {0x1104000000ull, 0x1184000000ull, "M5 compute USC pool"},
      {0x1200000000ull, 0x1300000000ull, "M5 render USC pool"},
      {0x8000000000ull, 0x9000000000ull, "M5 canonical control window"},
   };
   if (va < vm->kend && end > vm->kstart)
      return "VM kernel range";
   for (unsigned i = 0; i < ARRAY_SIZE(holes); i++) {
      if (va < holes[i].end && end > holes[i].start)
         return holes[i].name;
   }
   return NULL;
}

static int
aurora_validate_va(const struct aurora_vm_range *vm, uint64_t va, uint64_t size,
                   const char *what)
{
   if (!size || (va & (AURORA_PAGE - 1)) || (size & (AURORA_PAGE - 1)))
      return aurora_refuse(EINVAL, "%s va %#" PRIx64 " size %#" PRIx64
                           " not 16 KiB aligned", what, va, size);
   if (va + size < va || va < AURORA_VM_START || va + size > AURORA_VM_END)
      return aurora_refuse(EINVAL, "%s va %#" PRIx64 " size %#" PRIx64
                           " outside the VM", what, va, size);
   const char *hole = aurora_va_reserved(vm, va, va + size);
   if (hole)
      return aurora_refuse(EINVAL, "%s va %#" PRIx64 " size %#" PRIx64
                           " overlaps the %s", what, va, size, hole);
   return 0;
}

static int
aurora_validate_prot(uint32_t prot, bool require_access, const char *what)
{
   const uint32_t valid = DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE |
                          DRM_AURORA_VM_PROT_CACHED;
   if ((prot & ~valid) ||
       (require_access &&
        !(prot & (DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE))))
      return aurora_refuse(EINVAL, "%s prot %#x", what, prot);
   return 0;
}

static int
aurora_ioctl_get_info(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_GET_INFO, "GET_INFO"))
      return -1;
   struct drm_aurora_device_info *info = arg;
   if (info->size && info->size < sizeof(*info))
      return aurora_refuse(EINVAL, "GET_INFO size %u", info->size);

   memset(info, 0, sizeof(*info));
   info->size = sizeof(*info);
   info->gpu_generation = 17;
   info->gpu_variant = 'S';
   info->gpu_revision = 17;
   info->hal_generation = 300;
   info->chip_id = 0x6050;
   info->sched_tier = DRM_AURORA_TIER_SKSM_HAL300;
   info->fw_abi_major = 26;
   info->fw_abi_minor = 6;
   info->num_dies = 1;
   info->num_clusters_total = 2;
   info->num_cores_per_cluster = 10;
   info->num_cores_total = 20;
   info->core_masks[0] = 0x3ff;
   info->core_masks[1] = 0x3ff;
   info->vm_page_size = AURORA_PAGE;
   info->max_tile_buffer_bytes = 65536;
   info->vm_start = AURORA_VM_START;
   info->vm_end = AURORA_VM_END;
   info->vm_kernel_min_size = AURORA_VM_KERNEL_MIN;
   info->sparse_ro_offset = 0x4000000000ull;
   info->max_queues = AURORA_MAX_QUEUES / 2;
   info->max_in_flight = 64;
   info->max_mesh_workgroups = 2048;
   info->min_submit_ring_bytes = AURORA_MIN_RING;
   info->max_submit_ring_bytes = AURORA_MAX_RING;
   info->default_submit_ring_bytes = AURORA_DEFAULT_RING;
   /* 75 % (mem_limit_pct) of 48 GiB. */
   info->memory_limit = 36ull << 30;
   info->client_memory_limit = 36ull << 30;
   info->timestamp_freq_hz = 1000000000;
   info->caps = DRM_AURORA_CAP_SOFT_FAULTS;
   info->feat_compat = aurora.feat;
   return 0;
}

static int
aurora_ioctl_get_time(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_GET_TIME, "GET_TIME"))
      return -1;
   struct drm_aurora_get_time *t = arg;
   if (t->flags)
      return aurora_refuse(EINVAL, "GET_TIME flags %#" PRIx64, t->flags);
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   t->gpu_timestamp = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
   return 0;
}

static int
aurora_ioctl_vm_create(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_VM_CREATE, "VM_CREATE"))
      return -1;
   struct drm_aurora_vm_create *c = arg;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   if (c->flags)
      return aurora_refuse(EINVAL, "VM_CREATE flags %#x", c->flags);

   uint64_t ks = c->kernel_start, ke = c->kernel_end;
   if (!ks && !ke) {
      ks = (AURORA_VM_END - AURORA_VM_KERNEL_MIN) & ~(AURORA_PAGE - 1);
      ke = AURORA_VM_END & ~(AURORA_PAGE - 1);
   } else if ((ks & (AURORA_PAGE - 1)) || (ke & (AURORA_PAGE - 1)) ||
              ke <= ks || ks < AURORA_VM_START || ke > AURORA_VM_END ||
              ke - ks < AURORA_VM_KERNEL_MIN) {
      return aurora_refuse(EINVAL, "VM_CREATE kernel range %#" PRIx64
                           "..%#" PRIx64, ks, ke);
   }

   simple_mtx_lock(&aurora.lock);
   struct aurora_shim_vm *vm = NULL;
   for (unsigned i = 0; i < AURORA_MAX_VMS && !vm; i++) {
      if (!aurora.vms[i].used)
         vm = &aurora.vms[i];
   }
   if (!vm || !aurora_may_take(0, aurora_held(0), AURORA_MAX_VMS, true)) {
      uint32_t held = aurora_held(0);
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOSPC, "VM_CREATE: this process holds %u of %u "
                           "ASIDs, others %u", held, AURORA_MAX_VMS,
                           aurora.others[0]);
   }
   vm->status = aurora_internal_bo(AURORA_PAGE);
   if (!vm->status) {
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOMEM, "VM_CREATE status page");
   }
   vm->used = true;
   vm->owner = shim_fd;
   vm->id = aurora.next_vm++;
   vm->range = (struct aurora_vm_range){ks, ke};
   aurora_note_peak();
   c->vm_id = vm->id;
   c->kernel_start = ks;
   c->kernel_end = ke;
   c->status_mmap_offset = drm_shim_bo_get_mmap_offset(shim_fd, vm->status);
   simple_mtx_unlock(&aurora.lock);
   return 0;
}

static int
aurora_ioctl_vm_destroy(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_VM_DESTROY, "VM_DESTROY"))
      return -1;
   struct drm_aurora_vm_destroy *d = arg;
   if (d->flags)
      return aurora_refuse(EINVAL, "VM_DESTROY flags %#x", d->flags);
   simple_mtx_lock(&aurora.lock);
   struct aurora_shim_vm *vm = aurora_find_vm(d->vm_id);
   if (vm) {
      drm_shim_bo_put(vm->status);
      memset(vm, 0, sizeof(*vm));
   }
   simple_mtx_unlock(&aurora.lock);
   return vm ? 0 : aurora_refuse(ENOENT, "VM_DESTROY vm %u", d->vm_id);
}

static int
aurora_ioctl_vm_bind(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_VM_BIND, "VM_BIND"))
      return -1;
   struct drm_aurora_vm_bind *b = arg;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   if (b->flags || !b->num_ops || b->num_ops > AURORA_MAX_BIND_OPS)
      return aurora_refuse(EINVAL, "VM_BIND flags %#x num_ops %u", b->flags,
                           b->num_ops);
   if (b->op_stride && b->op_stride != sizeof(struct drm_aurora_vm_bind_op))
      return aurora_refuse(EINVAL, "VM_BIND op_stride %u", b->op_stride);

   struct aurora_vm_range range;
   if (!aurora_get_vm_range(b->vm_id, &range))
      return aurora_refuse(ENOENT, "VM_BIND vm %u", b->vm_id);

   const struct drm_aurora_vm_bind_op *ops =
      (const void *)(uintptr_t)b->ops_ptr;
   for (uint32_t i = 0; i < b->num_ops; i++) {
      const struct drm_aurora_vm_bind_op *op = &ops[i];
      if (op->pad)
         return aurora_refuse(EINVAL, "VM_BIND op %u pad", i);
      if (aurora_validate_va(&range, op->va, op->size, "VM_BIND"))
         return -1;
      switch (op->op) {
      case DRM_AURORA_VM_BIND_OP_MAP:
      case DRM_AURORA_VM_BIND_OP_MAP_SINGLE_PAGE: {
         if (aurora_validate_prot(op->prot, true, "VM_BIND map"))
            return -1;
         struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, op->handle);
         if (!bo)
            return aurora_refuse(ENOENT, "VM_BIND handle %u", op->handle);
         uint64_t bo_size = align64(bo->size, AURORA_PAGE);
         drm_shim_bo_put(bo);
         bool single = op->op == DRM_AURORA_VM_BIND_OP_MAP_SINGLE_PAGE;
         uint64_t span = single ? AURORA_PAGE : op->size;
         if (op->bo_offset & (AURORA_PAGE - 1) || op->bo_offset + span < span ||
             op->bo_offset + span > bo_size)
            return aurora_refuse(EINVAL, "VM_BIND handle %u offset %#" PRIx64
                                 " size %#" PRIx64 " past BO size %#" PRIx64,
                                 op->handle, op->bo_offset, op->size, bo_size);
         break;
      }
      case DRM_AURORA_VM_BIND_OP_MAP_ZERO:
      case DRM_AURORA_VM_BIND_OP_MAP_SCRATCH:
      case DRM_AURORA_VM_BIND_OP_UNMAP:
         if (aurora_validate_prot(op->prot, false, "VM_BIND"))
            return -1;
         break;
      default:
         return aurora_refuse(EINVAL, "VM_BIND op type %u", op->op);
      }
   }
   return 0;
}

static int
aurora_new_handle(int fd, uint64_t size, uint32_t *handle)
{
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   uint64_t aligned = align64(size, AURORA_PAGE);
   if (aligned > UINT32_MAX)
      return aurora_refuse(ENOMEM, "BO of %#" PRIx64 " bytes: the shim "
                           "holds at most 4 GiB", size);
   struct shim_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return aurora_refuse(ENOMEM, "BO allocation");
   int ret = drm_shim_bo_init(bo, aligned);
   if (ret) {
      free(bo);
      return aurora_refuse(-ret, "BO of %#" PRIx64 " bytes", aligned);
   }
   *handle = drm_shim_bo_get_handle(shim_fd, bo);
   drm_shim_bo_put(bo);
   return 0;
}

static int
aurora_ioctl_gem_create(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_GEM_CREATE, "GEM_CREATE"))
      return -1;
   struct drm_aurora_gem_create *c = arg;
   const uint32_t valid = DRM_AURORA_GEM_WRITEBACK | DRM_AURORA_GEM_VM_PRIVATE |
                          DRM_AURORA_GEM_BIND_ON_CREATE;
   if ((c->flags & ~valid) || !c->size)
      return aurora_refuse(EINVAL, "GEM_CREATE flags %#x size %#" PRIx64,
                           c->flags, c->size);
   bool bind = c->flags & DRM_AURORA_GEM_BIND_ON_CREATE;
   if (bind || (c->flags & DRM_AURORA_GEM_VM_PRIVATE)) {
      struct aurora_vm_range range;
      if (!c->vm_id || !aurora_get_vm_range(c->vm_id, &range))
         return aurora_refuse(c->vm_id ? ENOENT : EINVAL,
                              "GEM_CREATE vm %u", c->vm_id);
      if (bind &&
          (aurora_validate_va(&range, c->bind_va, align64(c->size, AURORA_PAGE),
                              "GEM_CREATE bind") ||
           aurora_validate_prot(c->bind_prot, true, "GEM_CREATE bind")))
         return -1;
   }
   return aurora_new_handle(fd, c->size, &c->handle);
}

static int
aurora_ioctl_gem_userptr(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_GEM_USERPTR, "GEM_USERPTR"))
      return -1;
   struct drm_aurora_gem_userptr *u = arg;
   const uint32_t valid = DRM_AURORA_GEM_VM_PRIVATE | DRM_AURORA_GEM_USERPTR_RO |
                          DRM_AURORA_GEM_BIND_ON_CREATE;
   if ((u->flags & ~valid) || !u->size || (u->userptr & 4095) ||
       (u->size & 4095))
      return aurora_refuse(EINVAL, "GEM_USERPTR flags %#x ptr %#" PRIx64
                           " size %#" PRIx64, u->flags, u->userptr, u->size);
   if ((u->flags & (DRM_AURORA_GEM_VM_PRIVATE | DRM_AURORA_GEM_BIND_ON_CREATE)) &&
       !u->vm_id)
      return aurora_refuse(EINVAL, "GEM_USERPTR without a VM");
   return aurora_new_handle(fd, u->size, &u->handle);
}

static int
aurora_ioctl_gem_mmap_offset(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_GEM_MMAP_OFFSET,
                    "GEM_MMAP_OFFSET"))
      return -1;
   struct drm_aurora_gem_mmap_offset *m = arg;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   if (m->flags)
      return aurora_refuse(EINVAL, "GEM_MMAP_OFFSET flags %#x", m->flags);
   struct shim_bo *bo = drm_shim_bo_lookup(shim_fd, m->handle);
   if (!bo)
      return aurora_refuse(ENOENT, "GEM_MMAP_OFFSET handle %u", m->handle);
   m->offset = drm_shim_bo_get_mmap_offset(shim_fd, bo);
   drm_shim_bo_put(bo);
   return 0;
}

static int
aurora_ioctl_queue_create(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_QUEUE_CREATE, "QUEUE_CREATE"))
      return -1;
   struct drm_aurora_queue_create *c = arg;
   struct shim_fd *shim_fd = drm_shim_fd_lookup(fd);
   if (c->flags || c->priority >= DRM_AURORA_PRIORITY_REALTIME)
      return aurora_refuse(EINVAL, "QUEUE_CREATE flags %#x priority %u",
                           c->flags, c->priority);
   if (c->priority == DRM_AURORA_PRIORITY_HIGH && !aurora.high)
      return aurora_refuse(EACCES, "QUEUE_CREATE HIGH without CAP_SYS_NICE "
                           "or DRM master");
   uint32_t ring = c->ring_bytes ? c->ring_bytes : AURORA_DEFAULT_RING;
   if (ring < AURORA_MIN_RING || ring > AURORA_MAX_RING ||
       !util_is_power_of_two_nonzero(ring))
      return aurora_refuse(EINVAL, "QUEUE_CREATE ring_bytes %u", c->ring_bytes);

   simple_mtx_lock(&aurora.lock);
   if (!aurora_find_vm(c->vm_id)) {
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOENT, "QUEUE_CREATE vm %u", c->vm_id);
   }
   struct aurora_shim_queue *q = NULL;
   unsigned held = 0;
   for (unsigned i = 0; i < AURORA_MAX_QUEUES; i++) {
      if (aurora.queues[i].used)
         held++;
      else if (!q)
         q = &aurora.queues[i];
   }
   if (!q || !aurora_may_take(1, held, AURORA_MAX_QUEUES, false)) {
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOSPC, "QUEUE_CREATE: this process holds %u of %u "
                           "queues, others %u", held, AURORA_MAX_QUEUES,
                           aurora.others[1]);
   }
   struct shim_bo *ring_bo = aurora_internal_bo(ring);
   struct shim_bo *progress = ring_bo ? aurora_internal_bo(AURORA_PAGE) : NULL;
   if (!progress) {
      if (ring_bo)
         drm_shim_bo_put(ring_bo);
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOMEM, "QUEUE_CREATE ring or progress page");
   }
   q->ring = ring_bo;
   q->progress = progress;
   q->used = true;
   q->owner = shim_fd;
   q->id = aurora.next_queue++;
   q->vm_id = c->vm_id;
   q->ring_bytes = ring;
   q->cons = 0;
   aurora_note_peak();
   c->queue_id = q->id;
   c->ring_bytes = ring;
   c->ring_mmap_offset = drm_shim_bo_get_mmap_offset(shim_fd, q->ring);
   c->progress_mmap_offset = drm_shim_bo_get_mmap_offset(shim_fd, q->progress);
   simple_mtx_unlock(&aurora.lock);
   return 0;
}

static int
aurora_ioctl_queue_destroy(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_QUEUE_DESTROY, "QUEUE_DESTROY"))
      return -1;
   struct drm_aurora_queue_destroy *d = arg;
   if (d->flags)
      return aurora_refuse(EINVAL, "QUEUE_DESTROY flags %#x", d->flags);
   simple_mtx_lock(&aurora.lock);
   struct aurora_shim_queue *q = aurora_find_queue(d->queue_id);
   if (q) {
      drm_shim_bo_put(q->ring);
      drm_shim_bo_put(q->progress);
      memset(q, 0, sizeof(*q));
   }
   simple_mtx_unlock(&aurora.lock);
   return q ? 0 : aurora_refuse(ENOENT, "QUEUE_DESTROY queue %u", d->queue_id);
}

/* ring.rs decode_packet with the M5 tier's limits (RenderLimits::of). */
static int
aurora_decode_packet(const uint8_t *pkt, uint32_t len, unsigned index)
{
   uint32_t render_flags =
      DRM_AURORA_RENDER_PROCESS_EMPTY_TILES | DRM_AURORA_RENDER_DBIAS_IS_INT |
      DRM_AURORA_RENDER_FEW_PRIMITIVES | DRM_AURORA_RENDER_MESH_OUTPUT |
      DRM_AURORA_RENDER_SHADER_WRITES | DRM_AURORA_RENDER_WHOLE_ATTACHMENTS;
   if (aurora.feat & DRM_AURORA_FEAT_SPLIT_EMPTY_TILES)
      render_flags |= DRM_AURORA_RENDER_SPLIT_EMPTY_TILES;
   uint32_t compute_flags = DRM_AURORA_COMPUTE_USES_MATRIX |
                            DRM_AURORA_COMPUTE_VISIBLE_COMPLETION;
   if (aurora.feat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS)
      compute_flags |= DRM_AURORA_COMPUTE_NO_QUERY_ACCESS;

   struct drm_aurora_pkt_hdr hdr;
   memcpy(&hdr, pkt, sizeof(hdr));
   if (hdr.flags)
      return aurora_refuse(EINVAL, "KICK packet %u flags %#x", index, hdr.flags);
   uint32_t off = sizeof(hdr);
   switch (hdr.type) {
   case DRM_AURORA_PKT_NOP:
      return 0;
   case DRM_AURORA_PKT_RENDER: {
      struct drm_aurora_pkt_render r;
      if (len < off + sizeof(r))
         return aurora_refuse(EINVAL, "KICK packet %u: short render", index);
      memcpy(&r, pkt + off, sizeof(r));
      uint64_t tb = (uint64_t)r.sample_size_bytes * r.utile_width_px *
                    r.utile_height_px * r.samples;
      bool utile = (r.utile_width_px == 16 && r.utile_height_px == 16) ||
                   (r.utile_width_px == 32 && r.utile_height_px == 16) ||
                   (r.utile_width_px == 32 && r.utile_height_px == 32);
      if (!r.width_px || !r.height_px || r.width_px > 16384 ||
          r.height_px > 16384 || r.layers > 2048 ||
          (r.render_flags & ~render_flags) || r.sampler_count > AURORA_MAX_SAMPLERS ||
          r.pad_sampler || r.bg.pad || r.eot.pad || r.partial_bg.pad ||
          r.partial_eot.pad)
         return aurora_refuse(EINVAL, "KICK packet %u: render %ux%ux%u flags "
                              "%#x (M5 takes %#x) samplers %u", index,
                              r.width_px, r.height_px, r.layers, r.render_flags,
                              render_flags, r.sampler_count);
      if (!(r.samples == 1 || r.samples == 2 || r.samples == 4 ||
            r.samples == 8) ||
          !utile || !r.layers || tb > 65536 || !r.vdm_ctrl_stream_base ||
          (r.vdm_ctrl_stream_base & 3) || !r.isp_scissor_base ||
          (r.isp_scissor_base & 7))
         return aurora_refuse(EINVAL, "KICK packet %u: render samples %u utile "
                              "%ux%u sample size %u (tile buffer %" PRIu64
                              ") vdm %#" PRIx64 " scissor %#" PRIx64, index,
                              r.samples, r.utile_width_px, r.utile_height_px,
                              r.sample_size_bytes, tb,
                              (uint64_t)r.vdm_ctrl_stream_base,
                              (uint64_t)r.isp_scissor_base);
      off += sizeof(r);
      break;
   }
   case DRM_AURORA_PKT_COMPUTE: {
      struct drm_aurora_pkt_compute c;
      if (len < off + sizeof(c))
         return aurora_refuse(EINVAL, "KICK packet %u: short compute", index);
      memcpy(&c, pkt + off, sizeof(c));
      if ((c.compute_flags & ~compute_flags) ||
          (c.prior_render_ta &&
           !(aurora.feat & DRM_AURORA_FEAT_COMPUTE_TA_BARRIERS)) ||
          c.pad1 ||
          c.sampler_count > AURORA_MAX_SAMPLERS || !c.cdm_ctrl_stream_base ||
          (c.cdm_ctrl_stream_base & 3) || (c.cdm_ctrl_stream_end & 3) ||
          c.cdm_ctrl_stream_end <= c.cdm_ctrl_stream_base)
         return aurora_refuse(EINVAL, "KICK packet %u: compute flags %#x (M5 "
                              "takes %#x) stream %#" PRIx64 "..%#" PRIx64,
                              index, c.compute_flags, compute_flags,
                              (uint64_t)c.cdm_ctrl_stream_base,
                              (uint64_t)c.cdm_ctrl_stream_end);
      off += sizeof(c);
      break;
   }
   default:
      return aurora_refuse(EINVAL, "KICK packet %u type %u", index, hdr.type);
   }

   const bool compute = hdr.type == DRM_AURORA_PKT_COMPUTE;
   bool resources = false, attachments = false, ray = false;
   bool compute_scratch = false;
   while (off < len) {
      struct drm_aurora_sub_hdr sub;
      if (len - off < sizeof(sub))
         return aurora_refuse(EINVAL, "KICK packet %u: short sub-block", index);
      memcpy(&sub, pkt + off, sizeof(sub));
      if (sub.size_bytes < sizeof(sub) || (sub.size_bytes & 7) ||
          sub.size_bytes > len - off)
         return aurora_refuse(EINVAL, "KICK packet %u: sub-block size %u", index,
                              sub.size_bytes);
      uint32_t pay = sub.size_bytes - sizeof(sub);
      switch (sub.type) {
      case DRM_AURORA_SUB_TIMESTAMPS:
         if (sub.count > 1 || pay != sizeof(struct drm_aurora_sub_timestamps))
            return aurora_refuse(EINVAL, "KICK packet %u: timestamps", index);
         break;
      case DRM_AURORA_SUB_RENDER_PROGRAMS_V2:
      case DRM_AURORA_SUB_RESOURCES: {
         bool v2 = sub.type == DRM_AURORA_SUB_RENDER_PROGRAMS_V2;
         if (v2 && compute)
            return aurora_refuse(EOPNOTSUPP, "KICK packet %u: render programs on compute",
                                 index);
         uint64_t need = compute ? DRM_AURORA_FEAT_COMPUTE_RESOURCES
                                 : DRM_AURORA_FEAT_RENDER_RESOURCES;
         if (v2)
            need = DRM_AURORA_FEAT_RENDER_RESOURCES_V2;
         if (!(aurora.feat & need))
            return aurora_refuse(EOPNOTSUPP, "KICK packet %u: %s resources "
                                 "without the feature", index,
                                 compute ? "compute" : "render");
         size_t stride = compute ? sizeof(struct drm_aurora_compute_program)
                                 : sizeof(struct drm_aurora_render_program);
         if (v2)
            stride = sizeof(struct drm_aurora_render_program_v2);
         if (resources || !sub.count || pay != sub.count * stride)
            return aurora_refuse(EINVAL, "KICK packet %u: resources count %u "
                                 "payload %u", index, sub.count, pay);
         resources = true;
         break;
      }
      case DRM_AURORA_SUB_ATTACHMENTS: {
         uint64_t need = compute ? DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS
                                 : DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
         if (!(aurora.feat & need))
            return aurora_refuse(EOPNOTSUPP, "KICK packet %u: attachments", index);
         struct drm_aurora_attachment a;
         if (attachments || !sub.count || sub.count > DRM_AURORA_MAX_ATTACHMENTS ||
             pay != sub.count * sizeof(a))
            return aurora_refuse(EINVAL, "KICK packet %u: attachment list", index);
         for (unsigned i = 0; i < sub.count; ++i) {
            memcpy(&a, pkt + off + sizeof(sub) + i * sizeof(a), sizeof(a));
            if (a.flags || a.pad || !a.size || a.pointer > UINT64_MAX - a.size)
               return aurora_refuse(EINVAL, "KICK packet %u: attachment %u", index, i);
         }
         attachments = true;
         break;
      }
      case DRM_AURORA_SUB_RAY_QUERY: {
         uint64_t need = compute ? DRM_AURORA_FEAT_COMPUTE_RAY_QUERY
                                 : DRM_AURORA_FEAT_RENDER_RAY_QUERY;
         if (!(aurora.feat & need))
            return aurora_refuse(EOPNOTSUPP, "KICK packet %u: ray query", index);
         struct drm_aurora_ray_query q;
         if (ray || sub.count != (compute ? 1 : 2) || pay != sub.count * sizeof(q))
            return aurora_refuse(EINVAL, "KICK packet %u: ray query stages", index);
         for (unsigned i = 0; i < sub.count; ++i) {
            memcpy(&q, pkt + off + sizeof(sub) + i * sizeof(q), sizeof(q));
            /* M5 compute scratch is enabled by a nonzero clique count. */
            if (compute)
               compute_scratch = (q.scs_layout >> 24) & 0xff;
            bool aux_ok = compute ? compute_scratch : q.intersection_pool != 0;
            if (q.pad || (q.auxiliary && (!aux_ok || q.auxiliary < 8 ||
                                          q.auxiliary > 32)))
               return aurora_refuse(EINVAL, "KICK packet %u: ray stage %u", index, i);
         }
         ray = true;
         break;
      }
      default:
         return aurora_refuse(EINVAL, "KICK packet %u: sub-block type %u",
                              index, sub.type);
      }
      off += sub.size_bytes;
   }
   if (compute_scratch && !resources)
      return aurora_refuse(EINVAL, "KICK packet %u: scratch without resources", index);
   return 0;
}

static int
aurora_ioctl_kick(int fd, unsigned long request, void *arg)
{
   if (aurora_wrong(request, DRM_IOCTL_AURORA_KICK, "KICK"))
      return -1;
   struct drm_aurora_kick *k = arg;
   uint64_t valid_flags = (aurora.feat & DRM_AURORA_FEAT_KICK_NO_QUERY_ACCESS)
                             ? DRM_AURORA_KICK_NO_QUERY_ACCESS
                             : 0;
   uint64_t total = (uint64_t)k->in_sync_count + k->out_sync_count;
   if ((k->flags & ~valid_flags) || total > AURORA_MAX_KICK_SYNCS ||
       (total && !k->syncs_ptr))
      return aurora_refuse(EINVAL, "KICK flags %#" PRIx64 " syncs %" PRIu64,
                           k->flags, total);

   const struct drm_aurora_sync *syncs = (const void *)(uintptr_t)k->syncs_ptr;
   bool cumulative = false;
   uint64_t cumulative_point = 0;
   for (uint32_t i = 0; i < total; i++) {
      const struct drm_aurora_sync *s = &syncs[i];
      bool in = i < k->in_sync_count;
      bool ok;
      switch (s->sync_type) {
      case DRM_AURORA_SYNC_SYNCOBJ:
         ok = !s->timeline_value;
         break;
      case DRM_AURORA_SYNC_TIMELINE_SYNCOBJ:
         ok = in || s->timeline_value;
         break;
      case DRM_AURORA_SYNC_TIMELINE_CUMULATIVE:
         ok = !in && s->timeline_value && !cumulative;
         cumulative = true;
         cumulative_point = s->timeline_value;
         break;
      default:
         ok = false;
      }
      if (!ok || !s->handle)
         return aurora_refuse(EINVAL, "KICK %s-sync %u type %u handle %u "
                              "value %" PRIu64, in ? "in" : "out", i,
                              s->sync_type, s->handle, s->timeline_value);
   }

   simple_mtx_lock(&aurora.lock);
   struct aurora_shim_queue *q = aurora_find_queue(k->queue_id);
   if (!q) {
      simple_mtx_unlock(&aurora.lock);
      return aurora_refuse(ENOENT, "KICK queue %u", k->queue_id);
   }
   uint32_t mask = q->ring_bytes - 1;
   uint32_t avail = k->prod_bytes - q->cons;
   int ret = 0;
   if ((k->prod_bytes & 7) || avail > q->ring_bytes) {
      ret = aurora_refuse(EINVAL, "KICK prod %u cons %u ring %u", k->prod_bytes,
                          q->cons, q->ring_bytes);
   }
   uint8_t *pkt = NULL;
   if (!ret && avail) {
      pkt = malloc(MIN2(avail, DRM_AURORA_MAX_PKT_BYTES));
      if (!pkt) {
         simple_mtx_unlock(&aurora.lock);
         return aurora_refuse(ENOMEM, "KICK packet buffer");
      }
   }
   unsigned index = 0;
   while (!ret && q->cons != k->prod_bytes) {
      avail = k->prod_bytes - q->cons;
      struct drm_aurora_pkt_hdr hdr;
      uint32_t pos = q->cons & mask;
      uint32_t first = MIN2(sizeof(hdr), q->ring_bytes - pos);
      pread(shim_device.mem_fd, &hdr, first, q->ring->mem_addr + pos);
      if (first < sizeof(hdr))
         pread(shim_device.mem_fd, (uint8_t *)&hdr + first, sizeof(hdr) - first,
               q->ring->mem_addr);
      if (avail < sizeof(hdr) || hdr.size_bytes < sizeof(hdr) ||
          hdr.size_bytes > avail || hdr.size_bytes > DRM_AURORA_MAX_PKT_BYTES ||
          (hdr.size_bytes & 7)) {
         ret = aurora_refuse(EINVAL, "KICK packet %u size %u (%u bytes left)",
                             index, hdr.size_bytes, avail);
         break;
      }
      first = MIN2(hdr.size_bytes, q->ring_bytes - pos);
      pread(shim_device.mem_fd, pkt, first, q->ring->mem_addr + pos);
      if (first < hdr.size_bytes)
         pread(shim_device.mem_fd, pkt + first, hdr.size_bytes - first,
               q->ring->mem_addr);
      ret = aurora_decode_packet(pkt, hdr.size_bytes, index);
      if (ret)
         break;
      /* queue.rs: a queue takes its render graph at its first render. */
      if (hdr.type == DRM_AURORA_PKT_RENDER && !q->graph) {
         uint32_t graphs = aurora_held(2);
         if (!aurora_may_take(2, graphs, AURORA_GRAPH_POOL, false)) {
            ret = aurora_refuse(ENOSPC, "KICK queue %u: render graph, this "
                                "process holds %u of %u, others %u", q->id,
                                graphs, AURORA_GRAPH_POOL, aurora.others[2]);
            break;
         }
         q->graph = true;
         aurora_note_peak();
      }
      q->cons += hdr.size_bytes;
      index++;
      aurora.packets++;
   }
   free(pkt);
   if (!ret && cumulative &&
       (aurora.feat & DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE) &&
       cumulative_point > q->completed_timeline)
      q->completed_timeline = cumulative_point;
   struct drm_aurora_queue_progress progress = {
      .ring_cons = q->cons,
      .completed_timeline = q->completed_timeline,
   };
   pwrite(shim_device.mem_fd, &progress, sizeof(progress), q->progress->mem_addr);
   aurora.kicks++;
   simple_mtx_unlock(&aurora.lock);
   if (aurora.trace)
      fprintf(stderr, "shim(aurora): KICK queue %u: %u packets, %" PRIu64
              " syncs%s\n", k->queue_id, index, total, ret ? ", refused" : "");
   return ret;
}

static ioctl_fn_t aurora_ioctls[] = {
   [DRM_AURORA_GET_INFO] = aurora_ioctl_get_info,
   [DRM_AURORA_GET_TIME] = aurora_ioctl_get_time,
   [DRM_AURORA_VM_CREATE] = aurora_ioctl_vm_create,
   [DRM_AURORA_VM_DESTROY] = aurora_ioctl_vm_destroy,
   [DRM_AURORA_VM_BIND] = aurora_ioctl_vm_bind,
   [DRM_AURORA_GEM_CREATE] = aurora_ioctl_gem_create,
   [DRM_AURORA_GEM_USERPTR] = aurora_ioctl_gem_userptr,
   [DRM_AURORA_GEM_MMAP_OFFSET] = aurora_ioctl_gem_mmap_offset,
   [DRM_AURORA_QUEUE_CREATE] = aurora_ioctl_queue_create,
   [DRM_AURORA_QUEUE_DESTROY] = aurora_ioctl_queue_destroy,
   [DRM_AURORA_KICK] = aurora_ioctl_kick,
};

static void
aurora_report(void)
{
   fprintf(stderr, "shim(aurora): %u KICKs, %u packets, %u refusals; peak "
           "held: %u VMs, %u queues, %u render graphs\n", aurora.kicks,
           aurora.packets, aurora.refusals, aurora.peak[0], aurora.peak[1],
           aurora.peak[2]);
}

bool
aurora_shim_init(void)
{
   const char *on = getenv("ASAHI_SHIM_AURORA");
   if (!on || strcmp(on, "1"))
      return false;
   const char *feat = getenv("ASAHI_SHIM_AURORA_FEAT");
   aurora.feat = feat ? strtoull(feat, NULL, 0)
                      : (DRM_AURORA_FEAT_COMPUTE_RESOURCES |
                         DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION);
   const char *high = getenv("ASAHI_SHIM_AURORA_HIGH");
   aurora.high = high && !strcmp(high, "1");
   const char *trace = getenv("ASAHI_SHIM_AURORA_TRACE");
   aurora.trace = trace && !strcmp(trace, "1");

   shim_device.driver_name = "aurora-agx";
   shim_device.version_major = 3;
   shim_device.version_minor = 1;
   shim_device.driver_ioctls = aurora_ioctls;
   shim_device.driver_ioctl_count = ARRAY_SIZE(aurora_ioctls);
   shim_device.driver_fd_close = aurora_fd_close;
   const char *others = getenv("ASAHI_SHIM_AURORA_OTHERS");
   if (others)
      sscanf(others, "%u,%u,%u", &aurora.others[0], &aurora.others[1],
             &aurora.others[2]);
   atexit(aurora_report);
   return true;
}
