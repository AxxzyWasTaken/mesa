/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The compute stream of ray-tracing pipelines on G15, G16G and G17P.
 *
 * In hk_dispatch_g17p_native() a launch that may overlap the one before it
 * drops that launch's 4-byte weak tail, so it adds 40 bytes to the stream
 * instead of 44. test-hk-agx3c-rt-overlap.c covers hk_dispatch_m5_native().
 *
 * vkCmdTraceRays*() record with the real precompiled setup kernels, and the
 * words they leave in the stream are checked. */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx3b_grid_helper_core.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_physical_device.h"
#include "hk_ray_tracing_pipeline.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[8];
static unsigned num_fake_bos;

__typeof__(agx_bo_create) __wrap_agx_bo_create;
__typeof__(agx_bo_unreference) __wrap_agx_bo_unreference;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   assert(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(size, 4096);
   void *map = aligned_alloc(4096, size);
   assert(map);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = dev->shader_base + (i + 1) * UINT64_C(0x100000),
      .size_B = size,
   };
   fake_bos[i].bo = (struct agx_bo){
      .dev = dev, .va = &fake_bos[i].va, .size = size, ._map = map,
      .flags = flags, .refcnt = 1,
   };
   return &fake_bos[i].bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (bo) {
      assert(bo->dev == dev && bo->refcnt > 0);
      if (--bo->refcnt == 0) {
         free(bo->_map);
         bo->_map = NULL;
      }
   }
}

static void *
bo_map(uint64_t va)
{
   for (unsigned i = 0; i < num_fake_bos; ++i) {
      const struct agx_va *bo_va = &fake_bos[i].va;
      if (va >= bo_va->addr && va - bo_va->addr < bo_va->size_B)
         return (uint8_t *)fake_bos[i].bo._map + (va - bo_va->addr);
   }
   assert(!"address of no BO");
   return NULL;
}

struct fixture {
   struct hk_device dev;
   struct agx_aurora_v2_state aurora;
   struct hk_physical_device physical;
   VkCommandPool pool;
   struct hk_cmd_buffer *cmd;
   struct hk_cs cs;
   struct hk_linked_shader linked;
   struct hk_shader shader;
   struct hk_api_shader *grid_helper;
   uint32_t stream[0x8000 / sizeof(uint32_t)];
};

static struct hk_api_shader *
create_api_shader(const struct hk_shader *variant)
{
   struct hk_api_shader *shader =
      calloc(1, hk_api_shader_size(MESA_SHADER_COMPUTE, 0));
   assert(shader);
   shader->vk.stage = MESA_SHADER_COMPUTE;
   shader->variants[0] = *variant;
   return shader;
}

static struct agx_bo *
create_upload(struct fixture *f, struct hk_uploader *uploader)
{
   struct agx_bo *bo = __wrap_agx_bo_create(
      &f->dev.dev, HK_CMD_BO_SIZE, 256, AGX_BO_WRITEBACK, "test upload");
   const VkAllocationCallbacks *alloc = &f->dev.vk.alloc;
   struct hk_cmd_bo *upload = vk_zalloc(alloc, sizeof(*upload), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(upload);
   upload->bo = bo;
   upload->map = uploader->map = bo->_map;
   upload->addr = uploader->base = bo->va->addr;
   upload->size = uploader->capacity = bo->size;
   uploader->offset = 0;
   uploader->cpu_cached = true;
   list_addtail(&upload->link, &uploader->bos);
   return bo;
}

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint64_t features)
{
   memset(f, 0, sizeof(*f));
   struct hk_device *dev = &f->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.physical = &f->physical.vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = f->physical.dev.chip = chip;
   dev->dev.params.num_clusters_total = 1;
   dev->dev.params.features = features;
   dev->dev.shader_base = UINT64_C(0x100000000);
   f->physical.vk.properties.maxComputeWorkGroupInvocations = 1024;
   assert(hk_CreateCommandPool(hk_device_to_handle(dev),
                               &(VkCommandPoolCreateInfo){
                                  .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                               }, NULL, &f->pool) == VK_SUCCESS);
   struct vk_command_buffer *cmd;
   assert(hk_cmd_buffer_ops.create((struct vk_command_pool *)(uintptr_t)f->pool,
                                   VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &cmd) == VK_SUCCESS);
   f->cmd = container_of(cmd, struct hk_cmd_buffer, vk);

   struct agx_bo *code = __wrap_agx_bo_create(
      &dev->dev, 256, 128, AGX_BO_EXEC, "test code");
   f->linked.b = (struct agx_linked_shader){.bo = code, .size = 256, .nr_gprs = 16};
   f->shader = (struct hk_shader){
      .only_linked = &f->linked,
      .info = {.stage = MESA_SHADER_COMPUTE, .agx3_uses_root = true,
               .set_count = 1},
      .root_descriptor_size = offsetof(struct hk_root_descriptor_table, cs) + 32,
      .b.info = {.stage = MESA_SHADER_COMPUTE, .binary_size = 256,
                 .workgroup_size = {32, 1, 1},
                 .agx3_staging_known = true, .agx3_staging_halfs = 12},
   };

   /* The grid helper of an indirect launch: any kernel without resources of
    * its own does, only its launch record is looked at. Chips with native
    * Mode-1 indirect groups need no non-sparse helper at all. */
   f->grid_helper = create_api_shader(&f->shader);
   dev->g17p_grid_helper =
      agx_dev_native_indirect_groups(&dev->dev) ? NULL : f->grid_helper;

   create_upload(f, &f->cmd->uploader.main);
   create_upload(f, &f->cmd->uploader.root);
   struct agx_bo *arena = __wrap_agx_bo_create(
      &f->dev.dev, HK_CMD_BO_SIZE, HK_IOTO_PROGRAM_ALIGNMENT,
      AGX_BO_EXEC | AGX_BO_LOW_VA, "test arena");
   util_dynarray_append(&f->cmd->large_bos, arena);
   f->cmd->ioto = (struct hk_ioto_arena){
      .bo = arena, .map = arena->_map, .base = arena->va->addr,
      .capacity = arena->size,
   };
   memset(f->stream, 0xcc, sizeof(f->stream));
   f->cs = (struct hk_cs){
      .cmd = f->cmd, .type = HK_CS_CDM, .start = f->stream,
      .current = f->stream, .end = f->stream + ARRAY_SIZE(f->stream),
   };
   f->cmd->current_cs.cs = &f->cs;
}

static void
fixture_fini(struct fixture *f)
{
   f->cmd->current_cs.cs = NULL;
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   hk_g17p_linked_compute_cache_finish(&f->linked);
   hk_DestroyCommandPool(hk_device_to_handle(&f->dev), f->pool, NULL);
   __wrap_agx_bo_unreference(&f->dev.dev, f->linked.b.bo);
   free(f->grid_helper);
   for (unsigned i = 0; i < num_fake_bos; ++i)
      assert(fake_bos[i].bo.refcnt == 0 && fake_bos[i].bo._map == NULL);
   num_fake_bos = 0;
}

static size_t
dispatch_grid_delta_B(struct fixture *f, struct agx_grid grid, bool is_rt,
                      uint32_t scratch_size, uint64_t trace_rays_addr)
{
   f->shader.b.info.uses_ray_traversal = is_rt;
   f->shader.b.info.ray_traversal_depth_nonzero = is_rt;
   f->shader.b.info.scratch_size = scratch_size;
   f->linked.b.scratch_size = scratch_size;
   f->linked.b.agx3_spectpr_scratch_size = scratch_size;
   f->cmd->state.cs.descriptors.root.cs.trace_rays_addr = trace_rays_addr;
   uint8_t *before = (uint8_t *)f->cs.current;
   hk_dispatch_g17p_native(f->cmd, &f->cs, &f->shader, grid,
                           (struct agx_workgroup){32, 1, 1});
   assert(!vk_command_buffer_has_error(&f->cmd->vk));
   return (size_t)((uint8_t *)f->cs.current - before);
}

static size_t
dispatch_delta_B(struct fixture *f, bool is_rt, uint32_t scratch_size,
                 uint64_t trace_rays_addr)
{
   return dispatch_grid_delta_B(f, agx_1d(1), is_rt, scratch_size,
                                trace_rays_addr);
}

static void
app_barrier(struct fixture *f)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(f->cmd),
                          &(VkDependencyInfo){
                             .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .memoryBarrierCount = 1,
                             .pMemoryBarriers = &mb,
                          });
   assert(!f->cs.app_dispatch_end);
}

static void
app_indirect_barrier(struct fixture *f)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(f->cmd),
                          &(VkDependencyInfo){
                             .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .memoryBarrierCount = 1,
                             .pMemoryBarriers = &mb,
                          });
   assert(!f->cs.app_dispatch_end);
}

static void
test_direct(enum agx_chip chip, uint64_t features)
{
   static struct fixture f;
   fixture_init(&f, chip, features);

   const size_t full = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   const size_t elided = full - AGX3_CDM_BARRIER_SIZE;
   assert(full == 44 && elided == 40);

   /* 1. Compute dispatches, ray queries and traces overlap in any order. */
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0x1000) == elided);
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(dispatch_delta_B(&f, true, 0, 0x2000) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);
   assert(dispatch_delta_B(&f, false, 0, 0x3000) == elided);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);

   /* 2. A barrier keeps the record before a trace, and the one after it. */
   app_barrier(&f);
   assert(dispatch_delta_B(&f, true, 0, 0x1000) == full);
   app_barrier(&f);
   assert(dispatch_delta_B(&f, true, 0, 0x2000) == full);
   assert(dispatch_delta_B(&f, true, 0, 0x3000) == elided);

   /* 3. Traces that share the global stack of the stream stay alone. Other
    * dispatches of that stream do not use it. */
   f.cs.rt_global_stack_bo = (struct agx_bo *)1;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, true, 0, 0x5000) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   f.cs.rt_global_stack_bo = NULL;

   /* 4. The largest scratch frame that overlaps, and one above it. */
   assert(dispatch_delta_B(&f, true, HK_M5_OVERLAP_MAX_SCRATCH_B, 0x1000) ==
          elided);
   assert(dispatch_delta_B(&f, true, HK_M5_OVERLAP_MAX_SCRATCH_B * 2, 0x1000) ==
          full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, true, HK_M5_OVERLAP_MAX_SCRATCH_B * 2, 0x2000) ==
          full);
   assert(dispatch_delta_B(&f, true, 0, 0x3000) == full);
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == elided);

   /* 5. A strong flush after a trace is not dropped either. */
   hk_cdm_cache_flush(&f.dev, &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(dispatch_delta_B(&f, true, 0, 0x5000) == full);

   /* 6. Meta dispatches stay alone. */
   f.cmd->in_meta = true;
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   f.cmd->in_meta = false;

   fixture_fini(&f);
}

/* Bytes that hk_flush_pending_indirect() writes for two batched indirect
 * traces: the second launch always has a barrier, the first one only if the
 * two may not overlap. */
static size_t
indirect_pair_B(struct fixture *f, bool is_rt, uint32_t scratch_size,
                uint64_t trace_rays_addr)
{
   const size_t helper = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;

   app_barrier(f);
   assert(dispatch_grid_delta_B(f, agx_grid_indirect(0x2000), is_rt,
                                scratch_size, trace_rays_addr) == helper);
   assert(dispatch_grid_delta_B(f, agx_grid_indirect(0x2010), is_rt,
                                scratch_size, trace_rays_addr) ==
          helper - AGX3_CDM_BARRIER_SIZE);
   assert(util_dynarray_num_elements(&f->cs.pending_indirect,
                                     struct hk_g17p_pending_indirect) == 2);

   const uint8_t *before = f->cs.current;
   hk_flush_pending_indirect(f->cmd, &f->cs);
   assert(!vk_command_buffer_has_error(&f->cmd->vk));
   assert(!f->cs.pending_indirect.size);
   assert(f->cs.weak_barrier_end == f->cs.current);
   return (size_t)((const uint8_t *)f->cs.current - before);
}

static void
test_batched_indirect(enum agx_chip chip, uint64_t features)
{
   static struct fixture f;
   fixture_init(&f, chip, features);

   assert(dispatch_delta_B(&f, false, 0, 0) ==
          AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);

   if (agx_dev_native_indirect_groups(&f.dev.dev)) {
      const size_t full = AGX3_G17P_NATIVE_INDIRECT_GROUPS_MAIN_SIZE;
      const size_t elided = full - AGX3_CDM_BARRIER_SIZE;
      const size_t direct_elided =
         AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE - AGX3_CDM_BARRIER_SIZE;
      assert(full == 40 && elided == 36);

      /* Indirect-read barrier keeps the ordering record (wide-visibility
       * 0x600215fe on G15, weak 0x60000160 on HAL200); the second Mode-1
       * launch overlaps. */
      app_indirect_barrier(&f);
      const uint32_t *bar_before = (const uint32_t *)f.cs.current - 1;
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2000), true, 0, 0) ==
             full);
      assert(!f.cs.pending_indirect.size);
      assert(*bar_before ==
             (agx_chip_indirect_geometry_flush(chip) ? 0x600215feu
                                                     : 0x60000160u));
      assert(f.cs.app_dispatch_end == f.cs.current);
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2010), true, 0,
                                   0x1000) == elided);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* Pure compute-to-compute SSBO barrier (without DRAW_INDIRECT) keeps
       * weak 0x60000160 on both G15 and HAL200 before a Mode-1 launch. */
      app_barrier(&f);
      bar_before = (const uint32_t *)f.cs.current - 1;
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2018), true, 0, 0) ==
             full);
      assert(*bar_before == 0x60000160u);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* Direct and Mode-1 indirect launches overlap in either order. */
      assert(dispatch_delta_B(&f, false, 0, 0) == direct_elided);
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2020), true, 0,
                                   0x1000) == elided);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* Global-stack RT traces stay isolated; plain indirect launches still
       * overlap with each other. */
      f.cs.rt_global_stack_bo = (struct agx_bo *)1;
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2030), true, 0,
                                   0x1000) == full);
      assert(!f.cs.app_dispatch_end);
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2040), true, 0, 0) ==
             full);
      assert(f.cs.app_dispatch_end == f.cs.current);
      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2050), true, 0, 0) ==
             elided);
      f.cs.rt_global_stack_bo = NULL;

      assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2060), true,
                                   HK_M5_OVERLAP_MAX_SCRATCH_B * 2,
                                   0x1000) == full);
      assert(!f.cs.app_dispatch_end);
      assert(!f.cs.pending_indirect.size);

      fixture_fini(&f);
      return;
   }

   const size_t full = 2 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   const size_t elided = full - AGX3_CDM_BARRIER_SIZE;
   const bool is_rt =
      agx_chip_native_hal200(chip) || agx_dev_g15_spill_launch(&f.dev.dev);

   assert(indirect_pair_B(&f, is_rt, 0, 0) == elided);
   assert(indirect_pair_B(&f, is_rt, 0, 0x1000) == elided);
   assert(f.cs.app_dispatch_end == f.cs.current);

   f.cs.rt_global_stack_bo = (struct agx_bo *)1;
   assert(indirect_pair_B(&f, is_rt, 0, 0x1000) == full);
   assert(!f.cs.app_dispatch_end);
   assert(indirect_pair_B(&f, is_rt, 0, 0) == elided);
   f.cs.rt_global_stack_bo = NULL;

   assert(indirect_pair_B(&f, is_rt, HK_M5_OVERLAP_MAX_SCRATCH_B * 2, 0x1000) ==
          full);
   assert(!f.cs.app_dispatch_end);

   fixture_fini(&f);
}

/* What vkCmdTraceRays*() need in addition: the precompiled kernels of the
 * device, and a stream the sync tracker knows. A barrier only names the open
 * stream if hk_sync_stream_created() registered it. Otherwise the barrier
 * resolves to earlier submissions, and hk_sync_check_cs() gives the next trace
 * a stream of its own. */
static void
programs_init(struct fixture *f)
{
   struct agx_device *dev = &f->dev.dev;

   dev->params.num_cores_per_cluster = 10;
   if (agx_chip_native_g15(dev->chip)) {
      dev->libagx_programs = agx_chip_needs_scheduling_stalls(dev->chip)
                                ? libagx_g15g
                                : libagx_g15s;
   } else {
      dev->libagx_programs =
         dev->chip == AGX_CHIP_G17P ? libagx_g17p : libagx_g16g;
   }
   agx_bg_eot_init(&f->dev.bg_eot, dev);

   list_addtail(&f->cs.node, &f->cmd->control_streams);
   hk_sync_stream_created(f->cmd, &f->cs, &f->cmd->current_cs.cs, true);
   assert(f->cs.sync.kind & HK_SYNC_COMPUTE);
}

static void
programs_fini(struct fixture *f)
{
   /* The driver kept to that stream, which it does not own. */
   assert(f->cmd->current_cs.cs == &f->cs);
   assert(list_is_singular(&f->cmd->control_streams));
   list_del(&f->cs.node);
   hk_g17p_compute_program_cache_finish(&f->dev);
   agx_bg_eot_cleanup(&f->dev.bg_eot);
}

static const uint32_t weak_word = 0x60000160u;

/* The strong flush of an application dependency while no memory has a second
 * address. */
static const uint32_t app_strong_word = 0x60001560u;

/* The strong tail of a setup launch, which on G15 has wide visibility. */
static uint32_t
strong_word(enum agx_chip chip)
{
   return agx_chip_native_g15(chip) ? 0x600215feu : 0x60001560u;
}

static struct hk_api_shader *
create_raygen(const struct fixture *f, bool writes_images)
{
   struct hk_shader raygen = f->shader;
   raygen.b.info.uses_ray_traversal = true;
   raygen.b.info.ray_traversal_depth_nonzero = true;
   raygen.info.writes_images = writes_images;
   return create_api_shader(&raygen);
}

/* A trace of a pipeline with more than one ray generation group: the select
 * launch, and a Stream Link to the slot it fills. Its ordering record is the
 * one of the launch in the slot, outside the stream. A buffer barrier between
 * the trace and a compute dispatch then needs none in the stream either. */
static void
test_single_kick(enum agx_chip chip, uint64_t features, bool aurora,
                 bool writes_images, bool dynamic_alias)
{
   static struct fixture f;
   fixture_init(&f, chip, features);
   if (aurora)
      f.dev.dev.aurora_v2 = &f.aurora;
   programs_init(&f);
   f.dev.host_alias.dynamic = dynamic_alias;
   f.dev.host_alias.flush_word = 0x6000157cu;

   struct hk_rt_kernel kernels[] = {
      {.shader = create_raygen(&f, false), .raygen_handle_index = 0},
      {.shader = create_raygen(&f, writes_images), .raygen_handle_index = 5},
   };
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = ARRAY_SIZE(kernels),
      .kernels = kernels,
   };
   f.cmd->rt.pipeline = &pipeline;

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x40000,
      .stride = 64,
      .size = 64,
   };
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(f.cmd);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 640, 480, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));

   const unsigned launch_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const uint32_t *words = f.stream;
   const uint32_t *end = words + launch_words + AGX3_CDM_STREAM_LINK_SIZE / 4;
   assert(f.cs.current == end);
   assert(words[launch_words - 1] == strong_word(chip));
   struct agx3_cdm_stream_link_info link;
   assert(agx3_cdm_stream_link_unpack(chip, &words[launch_words],
                                      AGX3_CDM_STREAM_LINK_SIZE, &link));
   assert(link.with_return);
   const uint32_t *slot = bo_map(link.target);
   assert(slot[0] == 0x60000000u && slot[12] == 0x80000000u);

   /* What can end the trace: the barrier before the link, or that of the
    * template which the select kernel copies. */
   assert(f.cs.link_weak_end == end);
   assert(f.cs.link_tail == &words[launch_words - 1]);
   assert(f.cs.link_template_count == ARRAY_SIZE(kernels));
   const uint32_t *tails = f.cs.link_template_tails;
   assert(tails[0] == weak_word && tails[launch_words] == weak_word);
   assert(f.cmd->state.cs.cdm_stream_has_images == writes_images);
   assert(f.cs.may_write_ro_shadow_buf);

   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   hk_CmdPipelineBarrier2(cb, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .memoryBarrierCount = 1,
                                 .pMemoryBarriers = &mb,
                              });
   if (writes_images) {
      assert(f.cs.current == end + 1 && *end == app_strong_word);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_ssbo_image_flush);
      assert(dispatch_delta_B(&f, false, 0, 0) ==
             AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   } else {
      assert(f.cs.current == end && !f.cs.strong_flush_end);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.alias_sites == (dynamic_alias ? 1 + ARRAY_SIZE(kernels) : 0));

      /* The dispatch follows the link directly. */
      assert(dispatch_delta_B(&f, false, 0, 0) ==
             AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
      assert(f.cs.current == end + launch_words);
      assert(*end >> 29 != AGX_CDM_BLOCK_TYPE_BARRIER);
      assert(end[launch_words - 1] == weak_word);

      hk_cmd_buffer_patch_alias_sites(f.cmd);
      const uint32_t patched = dynamic_alias ? 0x6000157cu : weak_word;
      assert(tails[0] == patched && tails[launch_words] == patched);
      assert(words[launch_words - 1] ==
             (dynamic_alias ? patched : strong_word(chip)));
   }
   assert(!vk_command_buffer_has_error(&f.cmd->vk));

   f.cmd->rt.pipeline = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i)
      free(kernels[i].shader);
   programs_fini(&f);
   fixture_fini(&f);
}

/* Three consecutive unbarriered single-kick traces coalesce into three select
 * launches sharing one strong barrier before all three returning Stream Links,
 * while an intervening barrier (even an elided pure-SSBO one) breaks the
 * batch. */
static void
test_single_kick_coalesce(enum agx_chip chip, uint64_t features)
{
   static struct fixture f;
   fixture_init(&f, chip, features);
   f.dev.dev.aurora_v2 = &f.aurora;
   programs_init(&f);

   struct hk_rt_kernel kernels[] = {
      {.shader = create_raygen(&f, false), .raygen_handle_index = 0},
      {.shader = create_raygen(&f, false), .raygen_handle_index = 5},
   };
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = ARRAY_SIZE(kernels),
      .kernels = kernels,
   };
   f.cmd->rt.pipeline = &pipeline;

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x40000,
      .stride = 64,
      .size = 64,
   };
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(f.cmd);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 640, 480, 1);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 320, 240, 1);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 160, 120, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));

   const unsigned launch_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const unsigned link_words = AGX3_CDM_STREAM_LINK_SIZE / 4;
   const uint32_t *words = f.stream;
   assert(f.cs.rt_batch_count == 3);
   assert(f.cs.current == words + 3 * launch_words + 3 * link_words);
   /* Select 1 and 2 downgraded to weak; select 3 keeps the shared strong tail. */
   assert(words[launch_words - 1] == weak_word);
   assert(words[2 * launch_words - 1] == weak_word);
   assert(words[3 * launch_words - 1] == strong_word(chip));
   uint64_t targets[3];
   for (unsigned i = 0; i < 3; ++i) {
      struct agx3_cdm_stream_link_info link;
      assert(agx3_cdm_stream_link_unpack(
         chip, &words[3 * launch_words + i * link_words],
         AGX3_CDM_STREAM_LINK_SIZE, &link));
      assert(link.with_return);
      targets[i] = link.target;
      const uint32_t *slot = bo_map(link.target);
      assert(slot[0] == 0x60000000u && slot[12] == 0x80000000u);
   }
   assert(targets[0] != targets[1] && targets[1] != targets[2] &&
          targets[0] != targets[2]);

   /* An intervening barrier prevents the 4th trace from coalescing. */
   app_barrier(&f);
   assert(f.cs.rt_batch_count == 0);
   const uint32_t *before_fourth = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 80, 60, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == before_fourth + launch_words + link_words);
   assert(before_fourth[launch_words - 1] == strong_word(chip));

   /* An intervening vkCmdWaitEvents2 breaks single-kick coalescing without
    * advancing cs->current. */
   struct hk_event event = {.addr = 0x100000};
   vk_object_base_init(&f.dev.vk, &event.base, VK_OBJECT_TYPE_EVENT);
   const VkEvent ev_handle = hk_event_to_handle(&event);
   const VkMemoryBarrier2 ev_mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo ev_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ev_mem,
   };
   const uint32_t *before_wait = f.cs.current;
   hk_CmdWaitEvents2(cb, 1, &ev_handle, &ev_dep);
   assert(f.cs.current == before_wait);
   assert(f.cs.rt_batch_count == 0 && !f.cs.rt_batch_end);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 80, 60, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == before_wait + launch_words + link_words);
   assert(before_fourth[launch_words - 1] == strong_word(chip));
   assert(before_wait[launch_words - 1] == strong_word(chip));

   /* Pinning the single-kick link_tail via hk_CmdSetEvent2() /
    * hk_cdm_note_alias_site() clears rt_batch state and prevents a subsequent
    * trace from overwriting the pinned barrier word. */
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = strong_word(chip);
   const uint32_t *before_set = f.cs.current;
   f.cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
   hk_CmdSetEvent2(cb, ev_handle, &ev_dep);
   f.cmd->vk.record_result = VK_SUCCESS;
   assert(f.cs.current == before_set);
   assert(f.cs.alias_pin == before_set);
   assert(f.cs.rt_batch_count == 0 && !f.cs.rt_batch_end);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 80, 60, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == before_set + launch_words + link_words);
   assert(before_wait[launch_words - 1] == strong_word(chip));
   assert(before_set[launch_words - 1] == strong_word(chip));

   /* Direct alias_pin guard: even with an active rt_batch at cs->current,
    * coalescing must not rewind or downgrade a pinned tail word. */
   const uint32_t *before_pin = f.cs.current;
   assert(f.cs.rt_batch_count == 1 && f.cs.rt_batch_end == before_pin);
   f.cs.alias_pin = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 80, 60, 1);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == before_pin + launch_words + link_words);
   assert(before_set[launch_words - 1] == strong_word(chip));
   assert(before_pin[launch_words - 1] == strong_word(chip));
   f.dev.host_alias.dynamic = false;

   f.cmd->rt.pipeline = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i)
      free(kernels[i].shader);
   programs_fini(&f);
   fixture_fini(&f);
}

/* Reads the stream as drm/asahi does at submit on G15 and G16G (g15/gate.rs,
 * g16/gate.rs): these are the records it admits, and the only link among them
 * is the one without return. Returns the number of launches. */
static unsigned
gate_launches(const struct fixture *f)
{
   const uint32_t *w = f->stream, *end = f->cs.current;
   unsigned launches = 0;

   while (w < end) {
      switch (*w >> 29) {
      case AGX_CDM_BLOCK_TYPE_LAUNCH: {
         static const unsigned mode_words[] = {10, 9, 6};
         const unsigned mode = (*w >> 27) & 3;
         assert(mode < ARRAY_SIZE(mode_words));
         w += mode_words[mode];
         launches++;
         break;
      }
      case AGX_CDM_BLOCK_TYPE_STREAM_LINK:
         assert((*w & 0xffff0000u) == 0x20000000u);
         w += AGX3_CDM_STREAM_LINK_SIZE / 4;
         break;
      default:
         assert(*w == 0x60000160u || *w == 0x60001560u || *w == 0x600215feu ||
                *w == 0x600201feu);
         w++;
         break;
      }
   }
   assert(w == end);
   return launches;
}

/* The same traces where the kernel refuses a returning link: a launch that
 * writes the group counts, then for every ray generation group the grid helper
 * and an indirect launch. Everything that runs is in the stream. */
static void
test_multi_dispatch(enum agx_chip chip, uint64_t features)
{
   static struct fixture f;
   fixture_init(&f, chip, features);
   programs_init(&f);

   struct hk_rt_kernel kernels[] = {
      {.shader = create_raygen(&f, false), .raygen_handle_index = 0},
      {.shader = create_raygen(&f, false), .raygen_handle_index = 5},
      {.shader = create_raygen(&f, false), .raygen_handle_index = 9},
   };
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = ARRAY_SIZE(kernels),
      .kernels = kernels,
   };
   f.cmd->rt.pipeline = &pipeline;

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x40000,
      .stride = 64,
      .size = 64,
   };
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(f.cmd);
   const bool native_groups = agx_dev_native_indirect_groups(&f.dev.dev);
   const unsigned per_trace =
      native_groups ? (1 + ARRAY_SIZE(kernels)) : (1 + 2 * ARRAY_SIZE(kernels));

   const unsigned launch_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const bool setup_needs_strong =
      agx_chip_indirect_geometry_flush(chip) && native_groups;

   for (unsigned form = 0; form < 3; ++form) {
      const uint32_t *setup_start = f.cs.current;
      if (form == 0)
         hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 640, 480, 1);
      else if (form == 1)
         hk_CmdTraceRaysIndirectKHR(cb, &sbt, &sbt, &sbt, &sbt, 0x123456000ull);
      else
         hk_CmdTraceRaysIndirect2KHR(cb, 0x234567000ull);
      assert(setup_start[launch_words - 1] ==
             (setup_needs_strong ? strong_word(chip) : weak_word));
      assert(!f.cmd->state.cs.cdm_stream_has_images);
      if (native_groups)
         assert(!f.cs.pending_indirect.size);
      hk_flush_pending_indirect(f.cmd, &f.cs);
      assert(!vk_command_buffer_has_error(&f.cmd->vk));

      assert(gate_launches(&f) == (form + 1) * per_trace);
      assert(!f.cs.calls_stream && !f.cs.link_weak_end);
   }

   f.cmd->rt.pipeline = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i)
      free(kernels[i].shader);
   programs_fini(&f);
   fixture_fini(&f);
}

/* The arguments of the only indirect setup launch that reads the size of the
 * trace at in_dims. */
static struct libagx_trace_rays_indirect_setup_args
find_setup_args(const struct fixture *f, uint64_t in_dims)
{
   const struct hk_uploader *uploader = &f->cmd->uploader.main;
   struct libagx_trace_rays_indirect_setup_args args, found = {0};
   for (uint32_t i = 0; i + sizeof(args) <= uploader->offset; i += 4) {
      memcpy(&args, (const uint8_t *)uploader->map + i, sizeof(args));
      if (args.in_dims == in_dims) {
         assert(!found.in_dims);
         found = args;
      }
   }
   assert(found.in_dims == in_dims);
   return found;
}

/* An indirect trace of a pipeline with one ray generation group: the setup
 * launch, whose tail is the flush the CDM needs to fetch what it wrote, and a
 * launch that reads its size from there. No grid helper runs in between. */
static void
test_indirect_trace(enum agx_chip chip, uint64_t features, bool native_rq)
{
   static struct fixture f;
   fixture_init(&f, chip, features);
   programs_init(&f);

   struct agx_bo *rq_state = NULL;
   struct agx_va as_table = {.addr = 0x7000000};
   if (native_rq) {
      rq_state = __wrap_agx_bo_create(&f.dev.dev, 4096, 4096, 0, "RQ state");
      f.dev.gen1_native_rq = true;
      f.dev.gen1_rq_state = rq_state;
      f.dev.gen1_as_table_pages.va = &as_table;
   }

   struct hk_rt_kernel kernel = {.shader = create_raygen(&f, false)};
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = 1,
      .kernels = &kernel,
   };
   f.cmd->rt.pipeline = &pipeline;

   const unsigned setup_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const unsigned trace_words = AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE / 4;
   assert(setup_words == 11 && trace_words == 7);

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x40000,
      .stride = 64,
      .size = 64,
   };
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(f.cmd);

   /* The size alone is in application memory, then the whole record. */
   for (unsigned whole_record = 0; whole_record < 2; ++whole_record) {
      const uint64_t indirect = whole_record ? 0x234567000ull : 0x123456000ull;
      const uint32_t *words = f.cs.current;
      uint64_t in_dims = indirect;
      if (whole_record) {
         in_dims += HK_RT_CMD_WIDTH;
         hk_CmdTraceRaysIndirect2KHR(cb, indirect);
      } else {
         hk_CmdTraceRaysIndirectKHR(cb, &sbt, &sbt, &sbt, &sbt, indirect);
      }
      assert(!vk_command_buffer_has_error(&f.cmd->vk));
      assert(f.cs.gen1_native_rq == native_rq);
      assert(!f.cs.pending_indirect.size);

      const uint32_t *trace = words + setup_words;
      assert(f.cs.current == trace + trace_words);
      assert(trace[-1] == strong_word(chip));
      assert(trace[trace_words - 1] == weak_word);
      assert(f.cs.weak_barrier_end == f.cs.current);
      assert(!f.cs.app_dispatch_end);
      assert(!f.cmd->state.cs.cdm_stream_has_images);

      const struct libagx_trace_rays_indirect_setup_args args =
         find_setup_args(&f, in_dims);
      assert(args.out_groups == f.cmd->rt.descriptors.root.cs.group_count_addr);
      if (whole_record) {
         assert(!args.out_record_dims);
      } else {
         const VkTraceRaysIndirectCommand2KHR *record =
            bo_map(args.out_record_dims - HK_RT_CMD_WIDTH);
         assert(record->raygenShaderRecordAddress == sbt.deviceAddress);
      }

      /* The launch reads the block of its setup, which launches nothing until
       * that has run. */
      const uint64_t geometry = ((uint64_t)trace[4] << 32) | trace[5];
      assert(geometry == args.out_geometry);
      const uint8_t zero[AGX3_G17P_INDIRECT_GEOMETRY_SIZE] = {0};
      assert(!memcmp(bo_map(geometry), zero, sizeof(zero)));

      /* A buffer barrier after it stays the weak tail, and the next dispatch
       * does not drop that. */
      const uint32_t *end = f.cs.current;
      app_barrier(&f);
      assert(f.cs.current == end && end[-1] == weak_word);
      assert(dispatch_delta_B(&f, false, 0, 0) ==
             AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   }

   /* The launch of a pipeline with a global stack has a fixed size, so its
    * setup launch only feeds global memory in the same stream and stays weak
    * unless VA aliasing or FULLCDMBARRIER forces a strong tail. */
   struct agx_va stack_va = {.addr = 0x8000000};
   struct agx_bo stack = {.va = &stack_va, .size = 1 << 30};
   pipeline.global_stack_stride = 64;
   f.cs.rt_global_stack_bo = &stack;
   const uint32_t *words = f.cs.current;
   hk_CmdTraceRaysIndirect2KHR(cb, 0x345678000ull);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.current == words + 2 * setup_words);
   assert(words[setup_words - 1] == weak_word);
   assert(words[2 * setup_words - 1] == weak_word);
   assert(!f.cmd->state.cs.cdm_stream_has_images);
   assert(!find_setup_args(&f, 0x345678000ull + HK_RT_CMD_WIDTH).out_geometry);

   f.dev.may_alias_memory = true;
   words = f.cs.current;
   hk_CmdTraceRaysIndirect2KHR(cb, 0x456789000ull);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.current == words + 2 * setup_words);
   assert(words[setup_words - 1] ==
          (hk_va_tagged_caches(chip) ? strong_word(chip) : weak_word));
   assert(words[2 * setup_words - 1] == weak_word);
   f.dev.may_alias_memory = false;

   f.dev.perftest = HK_PERF_FULLCDMBARRIER;
   words = f.cs.current;
   hk_CmdTraceRaysIndirect2KHR(cb, 0x56789a000ull);
   assert(!vk_command_buffer_has_error(&f.cmd->vk));
   assert(f.cs.current == words + 2 * setup_words);
   assert(words[setup_words - 1] == strong_word(chip));
   assert(words[2 * setup_words - 1] == weak_word);
   f.dev.perftest = 0;

   f.cs.rt_global_stack_bo = NULL;

   f.cmd->rt.pipeline = NULL;
   free(kernel.shader);
   programs_fini(&f);
   if (native_rq)
      __wrap_agx_bo_unreference(&f.dev.dev, rq_state);
   fixture_fini(&f);
}

int
main(void)
{
   static const struct {
      enum agx_chip chip;
      uint64_t features;
      /* drm/asahi runs a returning link here, as drm/aurora does everywhere. */
      bool asahi_returning_link;
   } devices[] = {
      /* The launch of a ray-traversal kernel carries thread-invariant spill,
       * which G15 has with this firmware only. */
      {AGX_CHIP_G15G, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, false},
      {AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, false},
      {AGX_CHIP_G15C, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, false},
      {AGX_CHIP_G16G, 0, false},
      {AGX_CHIP_G17P, 0, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i) {
      test_direct(devices[i].chip, devices[i].features);
      test_batched_indirect(devices[i].chip, devices[i].features);
      for (unsigned j = 0; j < 4; ++j) {
         test_single_kick(devices[i].chip, devices[i].features, true, j & 1,
                          j & 2);
         if (devices[i].asahi_returning_link)
            test_single_kick(devices[i].chip, devices[i].features, false, j & 1,
                             j & 2);
      }
      test_single_kick_coalesce(devices[i].chip, devices[i].features);
      if (!devices[i].asahi_returning_link)
         test_multi_dispatch(devices[i].chip, devices[i].features);
      test_indirect_trace(devices[i].chip, devices[i].features, false);
      if (agx_chip_native_hal200(devices[i].chip))
         test_indirect_trace(devices[i].chip, devices[i].features, true);
   }

   /* Legacy G15 without COMPUTE_TI_SPILL_LAUNCH keeps the batched grid-helper
    * + Mode-2 path. */
   test_batched_indirect(AGX_CHIP_G15S, 0);

   printf("hk_agx3b_rt_overlap: all checks passed\n");
   return 0;
}
