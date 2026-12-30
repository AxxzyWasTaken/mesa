/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>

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
} fake_bos[16];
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

struct fixture {
   struct hk_device dev;
   struct hk_physical_device physical;
   VkCommandPool pool;
   struct hk_cmd_buffer *cmd;
   struct hk_cs cs;
   struct hk_linked_shader linked;
   struct hk_shader shader;
   uint32_t stream[HK_M5_CDM_ROOT_SIZE / sizeof(uint32_t)];
};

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
fixture_init(struct fixture *f)
{
   struct hk_device *dev = &f->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.physical = &f->physical.vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.num_clusters_total = 2;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   dev->dev.shader_base = UINT64_C(0x100000000);
   dev->m5_rt.enabled = true;
   dev->m5_rt.as_table_uniform = __wrap_agx_bo_create(
      &dev->dev, 4096, 4096, AGX_BO_WRITEBACK, "test m5 rt uniform");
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
   struct agx_bo *preamble = __wrap_agx_bo_create(
      &dev->dev, 256, 128, AGX_BO_EXEC, "test preamble");
   f->linked.b = (struct agx_linked_shader){.bo = code, .size = 256, .nr_gprs = 16};
   f->shader = (struct hk_shader){
      .only_linked = &f->linked, .bo = preamble, .code_ptr = preamble->_map,
      .code_size = 256, .info = {.stage = MESA_SHADER_COMPUTE,
                                 .agx3_uses_root = true, .set_count = 1},
      .root_descriptor_size = offsetof(struct hk_root_descriptor_table, cs) + 32,
      .b.info = {.stage = MESA_SHADER_COMPUTE, .binary_size = 256,
                 .agx3_staging_known = true, .agx3_preamble_staging_known = true,
                 .agx3_preamble_tps_inputs = true, .has_preamble = true,
                 .preamble_offset = 64, .preamble_size = 4,
                 .preamble_scratch_size = 32,
                 .rodata = {.base_uniform = 8, .size_16 = 2, .offset = 128}},
   };
   assert(agx3_cprog_inputs_init((uint64_t[AGX3_CPROG_INPUT_WORDS]){1u << 8},
                                 &f->shader.b.info.agx3_preamble_inputs));

   create_upload(f, &f->cmd->uploader.main);
   create_upload(f, &f->cmd->uploader.root);
   struct agx_bo *streams = __wrap_agx_bo_create(
      &f->dev.dev, HK_CMD_BO_SIZE, 256, AGX_BO_WRITEBACK, "test streams");
   util_dynarray_append(&f->cmd->large_bos, streams);
   f->cmd->uploader.streams = (struct hk_uploader){
      .map = streams->_map, .base = streams->va->addr,
      .capacity = streams->size, .cpu_cached = true,
   };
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
   hk_g17p_linked_compute_cache_finish(&f->linked);
   hk_DestroyCommandPool(hk_device_to_handle(&f->dev), f->pool, NULL);
   __wrap_agx_bo_unreference(&f->dev.dev, f->dev.m5_rt.as_table_uniform);
   __wrap_agx_bo_unreference(&f->dev.dev, f->linked.b.bo);
   __wrap_agx_bo_unreference(&f->dev.dev, f->shader.bo);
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
   hk_dispatch_m5_native(f->cmd, &f->cs, &f->shader, grid,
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

static void *
fake_bo_map(uint64_t addr)
{
   for (unsigned i = 0; i < num_fake_bos; ++i) {
      const uint64_t base = fake_bos[i].va.addr;
      const uint64_t size = fake_bos[i].va.size_B;
      if (addr >= base && addr < base + size)
         return (uint8_t *)fake_bos[i].bo._map + (addr - base);
   }
   assert(!"fake_bo_map: address not found");
   return NULL;
}

static unsigned
count_words(const uint32_t *start, const uint32_t *end, uint32_t word)
{
   unsigned count = 0;
   for (const uint32_t *w = start; w < end; ++w)
      count += *w == word;
   return count;
}

/* A trace of a pipeline with several ray generation shaders: the select
 * launch, one strong flush, the record in front of a link, and the link. */
static void
test_trace_rays_select_flush(void)
{
   struct fixture f = {0};
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = f.cmd;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   list_addtail(&f.cs.node, &cmd->control_streams);
   hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.cs, true);

   struct agx_precompiled_shader select = {
      .b.workgroup = {1, 1, 1},
      .bo = f.linked.b.bo,
      .ptr = f.linked.b.bo->va->addr,
      .info = {.main_size = 256, .nr_gprs = 16, .agx3_staging_known = true},
   };
   f.dev.bg_eot.precomp[LIBAGX_TRACE_RAYS_SELECT_LAUNCH] = &select;

   f.shader.b.info.uses_ray_traversal = true;
   f.shader.b.info.ray_traversal_depth_nonzero = true;
   f.shader.b.info.workgroup_size[0] = 8;
   f.shader.b.info.workgroup_size[1] = 4;
   f.shader.b.info.workgroup_size[2] = 1;
   struct hk_rt_kernel kernels[2];
   for (unsigned k = 0; k < ARRAY_SIZE(kernels); ++k) {
      struct hk_api_shader *api =
         calloc(1, hk_api_shader_size(MESA_SHADER_COMPUTE, 0));
      assert(api);
      api->vk.stage = MESA_SHADER_COMPUTE;
      api->variants[0] = f.shader;
      kernels[k] = (struct hk_rt_kernel){.shader = api, .raygen_handle_index = k + 1};
   }
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = ARRAY_SIZE(kernels), .kernels = kernels,
   };
   cmd->rt.pipeline = &pipeline;

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x4000, .stride = 64, .size = 64,
   };
   const uint32_t weak = 0x60000160, strong = 0x60001560,
                  strong_memory = 0x6000157c, before_link = 0x60000960;

   /* No memory scope: nothing outside this trace reads what the select launch
    * wrote. The flush replaces the launch's weak tail. */
   uint32_t *start = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   uint32_t *end = f.cs.current;
   assert((size_t)(end - start) * 4 ==
          AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE + AGX3_CDM_BARRIER_SIZE +
             AGX3_CDM_STREAM_LINK_SIZE);
   assert(end[-3] == before_link && end[-4] == strong);
   assert(count_words(start, end, strong) == 1);
   assert(count_words(start, end, strong_memory) == 0);
   assert(count_words(start, end, weak) == 0);
   assert(f.cs.stats.flushes == 1 && f.cs.anatomy_m5_strong_tails == 0);
   assert(!cmd->state.cs.cdm_stream_has_images);
   /* The linked launch follows the flush. */
   assert(f.cs.strong_flush_end != f.cs.current);
   assert(f.cs.may_write_ro_shadow_buf);
   assert(f.cs.calls_stream);

   /* A dependency between two traces still flushes in front of the second
    * select launch, which reads the shader binding table. */
   const VkMemoryBarrier2 rtas_uav = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &rtas_uav,
   };
   start = f.cs.current;
   hk_CmdPipelineBarrier2(cb, &dep);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   end = f.cs.current;
   assert(start[0] == strong);
   assert(end[-3] == before_link && end[-4] == strong);
   assert(count_words(start, end, strong) == 2);
   assert(count_words(start, end, strong_memory) == 0);
   assert(f.cs.stats.flushes == 3);

   /* Ray generation shaders that write images leave the stream marked. */
   hk_CmdPipelineBarrier2(cb, &dep);
   kernels[1].shader->variants[0].info.writes_images = true;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(cmd->state.cs.cdm_stream_has_images);

   /* Where every dependency takes memory scope, so does this flush, while the
    * returning Stream Link still leaves may_write_ro_shadow_buf set. */
   hk_CmdPipelineBarrier2(cb, &dep);
   f.dev.may_alias_memory = true;
   start = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   end = f.cs.current;
   assert(end[-3] == before_link && end[-4] == strong_memory);
   assert(count_words(start, end, strong) == 0);
   assert(f.cs.may_write_ro_shadow_buf);

   /* Likewise when a pending sparse transfer upgrades the flush before the
    * link to memory scope via hk_cdm_deferred_memory_scope(). */
   hk_CmdPipelineBarrier2(cb, &dep);
   f.dev.may_alias_memory = false;
   f.cs.has_unflushed_sparse_xfer_dst = true;
   start = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   end = f.cs.current;
   assert(end[-3] == before_link && end[-4] == strong_memory);
   assert(!f.cs.has_unflushed_sparse_xfer_dst);
   assert(f.cs.may_write_ro_shadow_buf);

   cmd->rt.pipeline = NULL;
   for (unsigned k = 0; k < ARRAY_SIZE(kernels); ++k)
      free(kernels[k].shader);
   hk_sync_forget_stream(cmd, &f.cs);
   list_del(&f.cs.node);
   fixture_fini(&f);
}

/* Retroactive single-kick trace rays coalescing on M5 (single-die and dual-die
 * G17D): 4 consecutive unbarriered traces emit select0[weak]..select3[strong]
 * -> ONE 0x60000960 -> Link0..Link3, clear link_weak_end when rt_batch_count
 * > 1, preserve memory scope and image-write tracking across the batch, and
 * break cleanly on barriers, events, alias pins, and FULLCDMBARRIER. */
static void
test_trace_rays_single_kick_coalesce(enum agx_chip chip, bool alias_scope)
{
   struct fixture f = {0};
   fixture_init(&f);
   f.dev.dev.chip = chip;
   if (chip == AGX_CHIP_G17D) {
      f.dev.dev.params.num_clusters_total = 8;
      f.dev.dev.params.num_dies = 2;
      f.dev.may_alias_memory = true;
   } else {
      f.dev.dev.params.num_clusters_total = chip == AGX_CHIP_G17C ? 4 : 2;
      f.dev.dev.params.num_dies = 1;
      f.dev.may_alias_memory = alias_scope;
   }
   struct hk_cmd_buffer *cmd = f.cmd;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   list_addtail(&f.cs.node, &cmd->control_streams);
   hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.cs, true);

   struct agx_precompiled_shader select = {
      .b.workgroup = {1, 1, 1},
      .bo = f.linked.b.bo,
      .ptr = f.linked.b.bo->va->addr,
      .info = {.main_size = 256, .nr_gprs = 16, .agx3_staging_known = true},
   };
   f.dev.bg_eot.precomp[LIBAGX_TRACE_RAYS_SELECT_LAUNCH] = &select;

   f.shader.b.info.uses_ray_traversal = true;
   f.shader.b.info.ray_traversal_depth_nonzero = true;
   f.shader.b.info.workgroup_size[0] = 8;
   f.shader.b.info.workgroup_size[1] = 4;
   f.shader.b.info.workgroup_size[2] = 1;
   struct hk_rt_kernel kernels[2];
   for (unsigned k = 0; k < ARRAY_SIZE(kernels); ++k) {
      struct hk_api_shader *api =
         calloc(1, hk_api_shader_size(MESA_SHADER_COMPUTE, 0));
      assert(api);
      api->vk.stage = MESA_SHADER_COMPUTE;
      api->variants[0] = f.shader;
      kernels[k] =
         (struct hk_rt_kernel){.shader = api, .raygen_handle_index = k + 1};
   }
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = ARRAY_SIZE(kernels),
      .kernels = kernels,
   };
   cmd->rt.pipeline = &pipeline;

   const VkStridedDeviceAddressRegionKHR sbt = {
      .deviceAddress = 0x4000,
      .stride = 64,
      .size = 64,
   };
   const bool multi_die = agx_cdm_ordering_memory_scope(&f.dev.dev);
   assert(multi_die == (chip == AGX_CHIP_G17D));
   const uint32_t weak_word = multi_die ? 0x60000170u : 0x60000160u;
   const uint32_t strong_word =
      (multi_die || alias_scope) ? 0x6000157cu : 0x60001560u;
   const uint32_t before_link = 0x60000960u;
   const unsigned launch_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const unsigned link_words = AGX3_CDM_STREAM_LINK_SIZE / 4;

   /* 1. Four consecutive unbarriered traces coalesce into:
    *    select0[weak] + select1[weak] + select2[weak] + select3[strong]
    *    + 0x60000960 + Link0 + Link1 + Link2 + Link3. */
   const uint32_t *base = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 640, 480, 1);
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.link_weak_end == f.cs.current);
   assert(f.cs.stats.flushes == 1);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 320, 240, 1);
   assert(f.cs.rt_batch_count == 2);
   assert(f.cs.link_weak_end == NULL && f.cs.link_tail == NULL &&
          f.cs.link_template_tails == NULL && f.cs.link_template_count == 0);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 160, 120, 1);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 80, 60, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));

   assert(f.cs.rt_batch_count == 4);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.link_weak_end == NULL);
   assert(f.cs.current == base + 4 * launch_words + 1 + 4 * link_words);
   assert(base[launch_words - 1] == weak_word);
   assert(base[2 * launch_words - 1] == weak_word);
   assert(base[3 * launch_words - 1] == weak_word);
   assert(base[4 * launch_words - 1] == strong_word);
   assert(base[4 * launch_words] == before_link);
   assert(count_words(base, f.cs.current, strong_word) == 1);
   assert(count_words(base, f.cs.current, before_link) == 1);

   uint64_t targets[4];
   for (unsigned i = 0; i < 4; ++i) {
      struct agx3_cdm_stream_link_info link;
      assert(agx3_cdm_stream_link_unpack(
         chip, &base[4 * launch_words + 1 + i * link_words],
         AGX3_CDM_STREAM_LINK_SIZE, &link));
      assert(link.with_return);
      targets[i] = link.target;
      const uint32_t *slot = fake_bo_map(link.target);
      assert(slot[0] == 0x60000000u && slot[12] == 0x80000000u);
      for (unsigned j = 0; j < i; ++j)
         assert(targets[i] != targets[j]);
   }

   /* 2. An intervening compute barrier after a multi-trace batch (link_weak_end
    *    == NULL) emits an explicit strong flush, clears rt_batch, and starts a
    *    fresh single-kick batch on the 5th trace. */
   const VkMemoryBarrier2 ssbo_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo ssbo_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ssbo_mb,
   };
   const uint32_t *bar_pos = f.cs.current;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.rt_batch_count == 0 && f.cs.rt_batch_end == NULL);
   assert(f.cs.current == bar_pos + 1 && bar_pos[0] == strong_word);
   assert(f.cs.stats.flushes == 2);

   const uint32_t *fifth = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.link_weak_end == f.cs.current);
   assert(f.cs.current == fifth + launch_words + 1 + link_words);
   assert(fifth[launch_words - 1] == strong_word);
   assert(fifth[launch_words] == before_link);

   /* 3. With rt_batch_count == 1, link_weak_end lets G17D (and single-die M5
    *    when unaliased) keep 0 flushes on SSBO compute -> compute barrier while
    *    clearing rt_batch state so the next trace does not coalesce. */
   const unsigned flushes_before = f.cs.stats.flushes;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.rt_batch_count == 0 && f.cs.rt_batch_end == NULL);
   if (multi_die || !alias_scope)
      assert(f.cs.stats.flushes == flushes_before);
   else
      assert(f.cs.stats.flushes == flushes_before + 1);

   /* 4. Image-writing trace coalesced with non-image-writing trace keeps
    *    cdm_stream_has_images set. */
   kernels[1].shader->variants[0].info.writes_images = true;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 1 && cmd->state.cs.cdm_stream_has_images);
   kernels[1].shader->variants[0].info.writes_images = false;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 2 && cmd->state.cs.cdm_stream_has_images);

   /* 5. vkCmdWaitEvents2 breaks coalescing without advancing cs->current. */
   struct hk_event event = {.addr = 0x100000};
   vk_object_base_init(&f.dev.vk, &event.base, VK_OBJECT_TYPE_EVENT);
   const VkEvent ev_handle = hk_event_to_handle(&event);
   const uint32_t *after_batch = f.cs.current;
   hk_CmdWaitEvents2(cb, 1, &ev_handle, &ssbo_dep);
   assert(f.cs.rt_batch_count == 0 && !f.cs.rt_batch_end);
   const uint32_t *post_wait = f.cs.current;
   assert(post_wait >= after_batch);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == post_wait + launch_words + 1 + link_words);

   /* 6. alias_pin prevents rewinding a pinned batch tail. */
   const uint32_t *pinned = f.cs.current;
   f.cs.alias_pin = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.current == pinned + launch_words + 1 + link_words);

   /* 7. On non-aliased single-die M5, if the first trace flushed a prior
    *    has_unflushed_sparse_xfer_dst with 0x6000157c, coalescing a second
    *    trace preserves 0x6000157c via rt_batch_memory_scope. */
   if (!multi_die && !alias_scope) {
      const VkMemoryBarrier2 full_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
      };
      const VkDependencyInfo full_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &full_mb,
      };
      hk_CmdPipelineBarrier2(cb, &full_dep);
      assert(!f.cs.pending_ssbo_image_flush && !f.cs.pending_memory_read_flush);
      f.cs.has_unflushed_sparse_xfer_dst = true;
      const uint32_t *sp_base = f.cs.current;
      hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
      assert(f.cs.rt_batch_count == 1 && !f.cs.has_unflushed_sparse_xfer_dst);
      assert(f.cs.rt_batch_memory_scope);
      hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
      assert(f.cs.rt_batch_count == 2);
      assert(sp_base[launch_words - 1] == weak_word);
      assert(sp_base[2 * launch_words - 1] == 0x6000157cu);
      assert(sp_base[2 * launch_words] == before_link);
   }

   /* 8. FULLCDMBARRIER disables coalescing completely. */
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
   const uint32_t *full_base = f.cs.current;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 0 && !f.cs.rt_batch_end);
   assert(f.cs.current == full_base + 2 * (launch_words + 1 + link_words));
   f.dev.perftest = 0;

   /* 9. Single-die M5 dynamic alias pin: if a real COMPUTE -> FRAGMENT
    *    barrier defers pending_gfx_visibility_flush, Trace 0 materializes it
    *    in hk_cdm_visibility_flush() and pins link_tail in cmd->alias_sites
    *    (alias_pin == links_start). Trace 0 must refuse to arm rt_batch_end
    *    so Trace 1 never overwrites the pinned strong tail. */
   if (!multi_die && !alias_scope) {
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &ssbo_dep);
      /* Flush any pending SSBO barrier, then emit a real COMPUTE -> FRAGMENT
       * barrier that defers pending_gfx_visibility_flush on the open CS. */
      hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
      const VkMemoryBarrier2 c2f_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo c2f_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &c2f_mb,
      };
      hk_CmdPipelineBarrier2(cb, &c2f_dep);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(!f.cs.pending_ssbo_barrier_end);
      const uint32_t *pin_base = f.cs.current;
      hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cs.alias_pin == pin_base + launch_words);
      assert(f.cs.rt_batch_count == 0 && !f.cs.rt_batch_end);
      assert(pin_base[launch_words - 1] == strong_word);
      hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
      assert(pin_base[launch_words - 1] == strong_word);
      assert(f.cs.rt_batch_count == 1);
      f.dev.host_alias.dynamic = false;
      f.cs.alias_pin = NULL;
   }

   /* 10. Tight chunk headroom in [0x2050, 0x2807] (below 0x2000 +
    *     HK_CS_SPACE_PADDING + AGX_CDM_STREAM_LINK_LENGTH) must refuse
    *     coalescing so Trace 0's strong tail is never downgraded before
    *     Trace 1's select launch rolls over to a continuation chunk. */
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(f.cs.rt_batch_count == 1 && f.cs.rt_batch_tail && f.cs.rt_batch_links_start);
   const uint32_t *tight_tail = f.cs.rt_batch_tail;
   const uint32_t *tight_links = f.cs.rt_batch_links_start;
   assert(*tight_tail == strong_word);
   assert(*tight_links == before_link);
   uint32_t *tight_end = (uint32_t *)((uint8_t *)f.cs.rt_batch_links_start + 0x2400u);
   f.cs.end = tight_end;
   hk_CmdTraceRaysKHR(cb, &sbt, &sbt, &sbt, &sbt, 64, 64, 1);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(f.cs.stream_linked);
   assert(*tight_tail == strong_word);
   assert(*tight_links == before_link);
   assert(f.cs.rt_batch_count == 1);
   assert(f.cs.rt_batch_tail != tight_tail);

   cmd->rt.pipeline = NULL;
   for (unsigned k = 0; k < ARRAY_SIZE(kernels); ++k)
      free(kernels[k].shader);
   hk_sync_forget_stream(cmd, &f.cs);
   list_del(&f.cs.node);
   fixture_fini(&f);
}

/* Indirect trace setup on M5: single-die M5 (G17S) uses a weak tail when not
 * aliased or forced by FULLCDMBARRIER, while dual-die G17D keeps a strong
 * memory-scoped tail. */
static void
test_trace_rays_indirect_setup_barriers(enum agx_chip chip)
{
   struct fixture f = {0};
   fixture_init(&f);
   f.dev.dev.chip = chip;
   if (chip == AGX_CHIP_G17D) {
      f.dev.dev.params.num_clusters_total = 8;
      f.dev.dev.params.num_dies = 2;
   }
   struct hk_cmd_buffer *cmd = f.cmd;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   list_addtail(&f.cs.node, &cmd->control_streams);
   hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.cs, true);

   struct agx_precompiled_shader setup = {
      .b.workgroup = {1, 1, 1},
      .bo = f.linked.b.bo,
      .ptr = f.linked.b.bo->va->addr,
      .info = {.main_size = 256, .nr_gprs = 16, .agx3_staging_known = true},
   };
   f.dev.bg_eot.precomp[LIBAGX_TRACE_RAYS_INDIRECT_SETUP] = &setup;

   f.shader.b.info.uses_ray_traversal = true;
   f.shader.b.info.ray_traversal_depth_nonzero = true;
   f.shader.b.info.workgroup_size[0] = 32;
   f.shader.b.info.workgroup_size[1] = 1;
   f.shader.b.info.workgroup_size[2] = 1;
   struct hk_api_shader *api =
      calloc(1, hk_api_shader_size(MESA_SHADER_COMPUTE, 0));
   assert(api);
   api->vk.stage = MESA_SHADER_COMPUTE;
   api->variants[0] = f.shader;
   struct hk_rt_kernel kernel = {.shader = api, .raygen_handle_index = 1};
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = 1, .kernels = &kernel,
   };
   cmd->rt.pipeline = &pipeline;

   const unsigned setup_words = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
   const unsigned indirect_words =
      (AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE + 12u + AGX3_CDM_BARRIER_SIZE) / 4;
   const uint32_t weak = 0x60000160, weak_memory = 0x60000170,
                  strong_memory = 0x6000157c;
   const bool single_die = chip != AGX_CHIP_G17D;

   uint32_t *start = f.cs.current;
   hk_CmdTraceRaysIndirect2KHR(cb, 0x123456000ull);
   assert(!vk_command_buffer_has_error(&cmd->vk));
   assert(f.cs.current == start + setup_words + indirect_words);
   assert(start[setup_words - 1] == (single_die ? weak : strong_memory));
   assert(((const uint32_t *)f.cs.current)[-1] ==
          (single_die ? weak : weak_memory));
   assert(f.cs.anatomy_m5_strong_tails == (single_die ? 0u : 1u));
   assert(!cmd->state.cs.cdm_stream_has_images);

   if (single_die) {
      f.dev.may_alias_memory = true;
      start = f.cs.current;
      hk_CmdTraceRaysIndirect2KHR(cb, 0x234567000ull);
      assert(!vk_command_buffer_has_error(&cmd->vk));
      assert(f.cs.current == start + setup_words + indirect_words);
      assert(start[setup_words - 1] == strong_memory);
      assert(f.cs.anatomy_m5_strong_tails == 1u);
      f.dev.may_alias_memory = false;

      f.dev.perftest = HK_PERF_FULLCDMBARRIER;
      start = f.cs.current;
      hk_CmdTraceRaysIndirect2KHR(cb, 0x345678000ull);
      assert(!vk_command_buffer_has_error(&cmd->vk));
      assert(f.cs.current == start + setup_words + indirect_words);
      assert(start[setup_words - 1] == strong_memory);
      assert(f.cs.anatomy_m5_strong_tails == 2u);
      f.dev.perftest = 0;
   }

   cmd->rt.pipeline = NULL;
   free(api);
   hk_sync_forget_stream(cmd, &f.cs);
   list_del(&f.cs.node);
   fixture_fini(&f);
}

int
main(void)
{
   test_trace_rays_select_flush();
   test_trace_rays_single_kick_coalesce(AGX_CHIP_G17S, false);
   test_trace_rays_single_kick_coalesce(AGX_CHIP_G17S, true);
   test_trace_rays_single_kick_coalesce(AGX_CHIP_G17C, false);
   test_trace_rays_single_kick_coalesce(AGX_CHIP_G17D, true);
   test_trace_rays_indirect_setup_barriers(AGX_CHIP_G17S);
   test_trace_rays_indirect_setup_barriers(AGX_CHIP_G17D);

   struct fixture f = {0};
   fixture_init(&f);

   const size_t full = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   const size_t elided = full - AGX3_CDM_BARRIER_SIZE;
   /* M5 indirect-groups launch: 6-word header+addr + 3 local-size words + barrier. */
   const size_t indirect_full =
      AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE + 12u + AGX3_CDM_BARRIER_SIZE;
   const size_t indirect_elided = indirect_full - AGX3_CDM_BARRIER_SIZE;

   /* 1. non-RT -> non-RT, non-RT -> RT, RT -> non-RT, and RT -> RT elide weak barrier. */
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);
   assert(dispatch_delta_B(&f, true, 0, 0) == elided);

   /* 2. Explicit pipeline barrier prevents elision before next RT dispatch. */
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(f.cmd),
                          &(VkDependencyInfo){
                             .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .memoryBarrierCount = 1,
                             .pMemoryBarriers = &mb,
                          });
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, true, 0, 0) == full);

   /* 3. Ray-tracing pipeline dispatches (trace_rays_addr != 0) elide weak
    * barriers when no shared rt_global_stack_bo is active, and stay isolated
    * when rt_global_stack_bo is set. */
   assert(dispatch_delta_B(&f, true, 0, 0x1000) == elided);
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(dispatch_delta_B(&f, true, 0, 0x2000) == elided);
   f.cs.rt_global_stack_bo = (struct agx_bo *)1;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == full);
   assert(!f.cs.app_dispatch_end);
   f.cs.rt_global_stack_bo = NULL;
   assert(dispatch_delta_B(&f, true, 0, 0) == full);

   /* 4. Large-scratch RT dispatch (> HK_M5_OVERLAP_MAX_SCRATCH_B) stays isolated. */
   assert(dispatch_delta_B(&f, true, HK_M5_OVERLAP_MAX_SCRATCH_B * 2, 0) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, false, 0, 0) == full);

   /* 5. Ordinary meta dispatches stay isolated. */
   f.cmd->in_meta = true;
   f.cmd->state.as_build_recording = false;
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(!f.cs.app_dispatch_end);

   /* 6. Acceleration-structure build dispatches (direct and indirect) overlap
    * within a phase, and explicit BVH phase barriers stop elision. */
   f.cmd->state.as_build_recording = true;
   assert(dispatch_delta_B(&f, false, 0, 0) == full);
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2000), false, 0, 0) ==
          indirect_elided);
   assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2010), false, 0, 0) ==
          indirect_elided);
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(f.cmd),
                          &(VkDependencyInfo){
                             .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                             .memoryBarrierCount = 1,
                             .pMemoryBarriers = &mb,
                          });
   assert(!f.cs.app_dispatch_end);
   assert(dispatch_grid_delta_B(&f, agx_grid_indirect(0x2020), false, 0, 0) ==
          indirect_full);
   f.cmd->state.as_build_recording = false;
   f.cmd->in_meta = false;

   /* 7. hk_dispatch_m5_native() reuses per-cmd-buffer constant_data uploads
    * keyed by constant_data_id, clears constant_data_addr for shaders without
    * constant data without evicting the cached upload, and uploads anew when
    * constant_data_id changes. */
   const uint32_t const_a[16] = {
      0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u,
      0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u,
   };
   const uint32_t const_b[16] = {
      0xaaaaaaaau, 0xbbbbbbbbu, 0xccccccccu, 0xddddddddu,
   };
   f.shader.data_ptr = const_a;
   f.shader.data_size = sizeof(const_a);
   f.shader.constant_data_id = 101;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == elided);
   const uint64_t addr_a =
      f.cmd->state.cs.descriptors.root.cs.constant_data_addr;
   assert(addr_a != 0);
   assert((addr_a & (HK_MIN_UBO_ALIGNMENT - 1)) == 0);
   assert(memcmp((const uint8_t *)f.cmd->uploader.main.map +
                    (addr_a - f.cmd->uploader.main.base),
                 const_a, sizeof(const_a)) == 0);
   const uint32_t main_off_after_a = f.cmd->uploader.main.offset;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == elided);
   assert(f.cmd->state.cs.descriptors.root.cs.constant_data_addr == addr_a);
   assert(f.cmd->uploader.main.offset == main_off_after_a);

   /* Interleaving a shader with no constant data clears root.cs.constant_data_addr
    * without evicting the cached upload for constant_data_id 101. */
   f.shader.data_ptr = NULL;
   f.shader.data_size = 0;
   f.shader.constant_data_id = 0;
   assert(dispatch_delta_B(&f, false, 0, 0) == elided);
   assert(f.cmd->state.cs.descriptors.root.cs.constant_data_addr == 0);

   f.shader.data_ptr = const_a;
   f.shader.data_size = sizeof(const_a);
   f.shader.constant_data_id = 101;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == elided);
   assert(f.cmd->state.cs.descriptors.root.cs.constant_data_addr == addr_a);
   assert(f.cmd->uploader.main.offset == main_off_after_a);

   /* A distinct constant_data_id triggers a fresh upload at a distinct address. */
   f.shader.data_ptr = const_b;
   f.shader.data_size = sizeof(const_b);
   f.shader.constant_data_id = 102;
   assert(dispatch_delta_B(&f, true, 0, 0x4000) == elided);
   const uint64_t addr_b =
      f.cmd->state.cs.descriptors.root.cs.constant_data_addr;
   assert(addr_b != 0 && addr_b != addr_a);
   assert(memcmp((const uint8_t *)f.cmd->uploader.main.map +
                    (addr_b - f.cmd->uploader.main.base),
                 const_b, sizeof(const_b)) == 0);
   assert(memcmp((const uint8_t *)f.cmd->uploader.main.map +
                    (addr_a - f.cmd->uploader.main.base),
                 const_a, sizeof(const_a)) == 0);
   assert(f.cmd->uploader.main.offset > main_off_after_a);
   f.shader.data_ptr = NULL;
   f.shader.data_size = 0;
   f.shader.constant_data_id = 0;

   fixture_fini(&f);
   return 0;
}
