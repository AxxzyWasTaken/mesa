/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_device.h"
#include "hk_private.h"

#include "aurora/lib/agx_bo.h"
#include "vk_device_memory.h"

#include "util/list.h"
#include "util/simple_mtx.h"

struct hk_device;
struct hk_image_plane;

/* What a shader can write in a memory object through a binding it is given:
 * the BO byte ranges of the buffers and storage images bound there. A range
 * is never taken out again, and ranges that touch are kept as one. Guarded
 * by this memory object's lock (hk_device_memory_note_binding()). */
#define HK_MEMORY_SHADER_RANGES 16

struct hk_memory_shader_reach {
   simple_mtx_t lock;
   /* More ranges than are kept: the whole memory. */
   bool all;
   /* A binding maps the memory at a GPU address that is not the memory's
    * own. */
   bool other_address;
   uint8_t count;
   struct {
      uint64_t lo, hi;
   } ranges[HK_MEMORY_SHADER_RANGES];
};

struct hk_device_memory {
   struct vk_device_memory vk;

   struct agx_bo *bo;

   void *map;

   /* map is this object's own mapping of map_size bytes rather than the
    * BO's shared one: the BO may be aliased by other memory objects. */
   size_t map_size;
   bool map_owned;

   /* The mapping host image copies go through (hk_device_memory_copy_map()),
    * NULL until the first copy. It covers the whole BO and lives until
    * vkFreeMemory. */
   void *copy_map;

   /* Residency preference the kernel accepted (memory priority 1.0). */
   bool keep_resident;

   /* An untracked import the GPU may write that another import can map at a
    * second address too (fd/dma-buf, or a writable host import under the
    * static M5 rule): counted in hk_device::va_alias_resources while it lives. */
   bool alias_import;

   /* A host import tracked in hk_device::host_alias.imports; counts in
    * hk_device::va_alias_resources (and hk_device::alias_live with
    * host_alias.dynamic) only while it may alias. */
   bool host_alias_tracked;
   /* An fd or dma-buf import. Under host_alias.scoped_fd, non-BDA imports
    * stay scoped (alias_fd_scoped, counted in host_alias.scoped_fd_live) and
    * promote atomically to alias_fd_global (holding one ref in alias_live) if
    * bound to BDA/descriptor-buffer/sparse/AS or written into a UAB set. */
   bool alias_fd;
   bool alias_fd_scoped;
   uint32_t alias_fd_global;

   /* Protected by dev->sparse_alias.lock: true once this memory's non-sparse
    * binding has been counted in its BO's direct_bind_count. */
   bool sparse_direct_bind_counted;

   /* Dedicated buffer handle from VkMemoryDedicatedAllocateInfo, if any.
    * Per VUID-vkBindBufferMemory-memory-01508, no other buffer or image may
    * be bound to this memory object. */
   VkBuffer dedicated_buffer;

   /* Atomic flags tracking whether an image or buffer has ever been bound to
    * this memory object. has_buffer_binding covers all direct buffer bindings
    * (including TRANSFER_DST-only clear buffers) for sparse VA-alias tracking;
    * has_non_clear_buffer_binding excludes pure VK_BUFFER_USAGE_TRANSFER_DST_BIT
    * buffers, which cannot be read by shaders or transfer sources. */
   bool has_image_binding;
   bool has_buffer_binding;
   bool has_non_clear_buffer_binding;

   /* Atomic flags tracking whether any GPU-readable buffer (usage outside
    * VK_BUFFER_USAGE_TRANSFER_DST_BIT) or any TRANSFER_DST-only query-copy
    * destination buffer has been bound to this memory object. Only updated
    * when hk_device::host_qcopy_enabled is true. */
   bool has_gpu_readable_binding;
   bool has_qcopy_dst_binding;

   /* Live non-disjoint optimal images and non-sparse buffers bound to this
    * memory object, linked via hk_image::va_bind_link and
    * hk_buffer::va_bind_link and guarded by hk_device::image_va_binds_lock.
    * has_image_va_binds / has_buffer_va_binds are set atomically on first
    * tracked bind so untracked memory objects skip the lock in hk_FreeMemory(). */
   struct list_head image_va_binds;
   struct list_head buffer_va_binds;
   bool has_image_va_binds;
   bool has_buffer_va_binds;
   bool image_va_binds_all_aliased;

   struct hk_memory_shader_reach shader_reach;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

/* Promotes an individual fd/dma-buf memory allocation from scoped tracking to
 * device-wide alias_live (idempotent, thread-safe). */
static inline void
hk_device_memory_promote_alias_fd(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem || !mem->alias_fd || !dev->host_alias.dynamic)
      return;
   if (__atomic_load_n(&mem->alias_fd_global, __ATOMIC_ACQUIRE))
      return;
   bool first = false;
   simple_mtx_lock(&dev->host_alias.lock);
   if (!__atomic_load_n(&mem->alias_fd_global, __ATOMIC_RELAXED)) {
      first = hk_device_alias_add(dev, 1);
      __atomic_store_n(&mem->alias_fd_global, 1, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->host_alias.lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
}

/* The device address of the start of the memory object */
static inline uint64_t
hk_device_memory_addr(const struct hk_device_memory *mem)
{
   return mem->bo->va->addr;
}

void *hk_device_memory_copy_map(struct hk_device_memory *mem);

void hk_device_memory_note_binding(struct hk_device_memory *mem, uint64_t lo,
                                   uint64_t hi, bool other_address);
bool hk_device_memory_writes_are_recorded(struct hk_device_memory *mem,
                                          uint64_t lo, uint64_t hi,
                                          bool shaders);
bool hk_zclear_device_enabled(const struct hk_device *dev);

/* The free system memory vkAllocateMemory keeps, max(1 GiB, 2% of RAM). */
uint64_t hk_memory_reserve(void);

extern const VkExternalMemoryProperties hk_opaque_fd_mem_props;
extern const VkExternalMemoryProperties hk_dma_buf_mem_props;
extern const VkExternalMemoryProperties hk_host_ptr_mem_props;
