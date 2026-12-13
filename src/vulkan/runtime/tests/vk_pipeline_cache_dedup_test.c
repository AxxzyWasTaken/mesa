/* SPDX-License-Identifier: MIT */

/* Pipelines created with different VkPipelineCaches share their shaders
 * through vk_device::mem_cache: one compile for threads that need the same
 * shaders at once, the application's cache still gets every shader it used,
 * and the feedback only reports hits in the application's cache.
 */
#undef NDEBUG

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_physical_device.h"
#include "vk_pipeline_cache.h"
#include "vk_shader.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/os_time.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAYLOAD_SIZE 1000
#define LRU_SHADERS 8

struct test_shader {
   struct vk_shader vk;
   uint8_t payload[PAYLOAD_SIZE];
};

static int compiles, live_shaders;
static int entered;               /* threads that called vkCreate */
static int wait_for_entered;      /* gated compiles wait for this many */
static int in_gated_compile;
static int release_gate;
static const char *gate_name;     /* fragment shader name of gated compiles */
static const char *fail_name;     /* fragment shader name of failing compiles */

static nir_shader_compiler_options nir_options;

static void
test_shader_destroy(struct vk_device *device, struct vk_shader *shader,
                    const VkAllocationCallbacks *alloc)
{
   p_atomic_dec(&live_shaders);
   vk_shader_free(device, alloc, shader);
}

static bool
test_shader_serialize(struct vk_device *device, const struct vk_shader *shader,
                      struct blob *blob)
{
   const struct test_shader *s = container_of(shader, struct test_shader, vk);
   blob_write_bytes(blob, s->payload, sizeof(s->payload));
   return !blob->out_of_memory;
}

static const struct vk_shader_ops test_shader_ops = {
   .destroy = test_shader_destroy,
   .serialize = test_shader_serialize,
};

static const nir_shader_compiler_options *
get_nir_options(struct vk_physical_device *pdev, mesa_shader_stage stage,
                const struct vk_pipeline_robustness_state *rs)
{
   return &nir_options;
}

static struct spirv_to_nir_options
get_spirv_options(struct vk_physical_device *pdev, mesa_shader_stage stage,
                  const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options) { 0 };
}

static void
hash_state(struct vk_physical_device *pdev,
           const struct vk_graphics_pipeline_state *state,
           const struct vk_features *enabled_features,
           VkShaderStageFlags stages, blake3_hash blake3_out)
{
   memset(blake3_out, 0, sizeof(blake3_hash));
}

static struct vk_shader *
create_shader(struct vk_device *device, mesa_shader_stage stage,
              const VkAllocationCallbacks *alloc)
{
   struct test_shader *s =
      vk_shader_zalloc(device, &test_shader_ops, stage, alloc, sizeof(*s));
   assert(s != NULL);
   memset(s->payload, stage, sizeof(s->payload));
   p_atomic_inc(&live_shaders);
   return &s->vk;
}

static VkResult
compile(struct vk_device *device, uint32_t shader_count,
        struct vk_shader_compile_info *infos,
        const struct vk_graphics_pipeline_state *state,
        const struct vk_features *enabled_features,
        const VkAllocationCallbacks *alloc, struct vk_shader **shaders_out)
{
   const char *fs_name = infos[shader_count - 1].nir->info.name;
   p_atomic_inc(&compiles);

   if (gate_name != NULL && strcmp(fs_name, gate_name) == 0) {
      p_atomic_set(&in_gated_compile, 1);
      while (p_atomic_read(&entered) < p_atomic_read(&wait_for_entered) ||
             !p_atomic_read(&release_gate))
         os_time_sleep(1000);
      /* Let the other threads reach their lookup and claim */
      os_time_sleep(50000);
   }

   VkResult result = VK_SUCCESS;
   if (fail_name != NULL && strcmp(fs_name, fail_name) == 0)
      result = VK_ERROR_OUT_OF_HOST_MEMORY;

   for (uint32_t i = 0; i < shader_count; i++) {
      if (result == VK_SUCCESS)
         shaders_out[i] = create_shader(device, infos[i].stage, alloc);
      ralloc_free(infos[i].nir);
   }

   return result;
}

static const struct vk_device_shader_ops test_device_shader_ops = {
   .get_nir_options = get_nir_options,
   .get_spirv_options = get_spirv_options,
   .hash_state = hash_state,
   .compile = compile,
};

static void
get_physical_device_properties(VkPhysicalDevice pdev,
                               VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
   memset(props->pipelineCacheUUID, 0x42, VK_UUID_SIZE);
}

static struct vk_physical_device pdev;
static struct vk_device dev;
static VkDevice dev_h;

static nir_shader *
make_nir(mesa_shader_stage stage, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &nir_options, "%s",
                                                  name);
   return b.shader;
}

static VkPipelineCache
create_cache(void)
{
   const VkPipelineCacheCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache;
   VkResult result = vk_common_CreatePipelineCache(dev_h, &info, NULL, &cache);
   assert(result == VK_SUCCESS);
   return cache;
}

/* Object count of vkGetPipelineCacheData() */
static uint32_t
cache_data_count(VkPipelineCache cache)
{
   size_t size = 0;
   VkResult result = vk_common_GetPipelineCacheData(dev_h, cache, &size, NULL);
   assert(result == VK_SUCCESS);
   void *data = malloc(size);
   result = vk_common_GetPipelineCacheData(dev_h, cache, &size, data);
   assert(result == VK_SUCCESS);

   uint32_t count;
   memcpy(&count, (char *)data + sizeof(struct vk_pipeline_cache_header),
          sizeof(count));
   free(data);
   return count;
}

struct create_result {
   VkResult result;
   VkPipeline pipeline;
   VkPipelineCreationFeedback feedback;
   VkPipelineCreationFeedback stage_feedback[2];
};

static void
create_pipeline(VkPipelineCache cache, const char *fs_name,
                VkPipelineCreateFlags flags, struct create_result *out)
{
   VkPipelineShaderStageNirCreateInfoMESA nir_infos[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = make_nir(MESA_SHADER_VERTEX, "vs"),
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = make_nir(MESA_SHADER_FRAGMENT, fs_name),
      },
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[0],
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[1],
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
   };
   const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   VkPipelineCreationFeedbackCreateInfo feedback_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &out->feedback,
      .pipelineStageCreationFeedbackCount = 2,
      .pPipelineStageCreationFeedbacks = out->stage_feedback,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &feedback_info,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .flags = flags,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
   };

   p_atomic_inc(&entered);
   out->result = vk_common_CreateGraphicsPipelines(dev_h, cache, 1, &info,
                                                   NULL, &out->pipeline);
   ralloc_free(nir_infos[0].nir);
   ralloc_free(nir_infos[1].nir);
}

static bool
cache_hit(const struct create_result *r)
{
   const VkPipelineCreationFeedbackFlags hit =
      VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
   return (r->feedback.flags & hit) || (r->stage_feedback[0].flags & hit) ||
          (r->stage_feedback[1].flags & hit);
}

struct thread_arg {
   VkPipelineCache cache;
   const char *fs_name;
   VkPipelineCreateFlags flags;
   struct create_result r;
};

static int
create_thread(void *data)
{
   struct thread_arg *arg = data;
   create_pipeline(arg->cache, arg->fs_name, arg->flags, &arg->r);
   return 0;
}

static void
reset_counters(void)
{
   compiles = 0;
   entered = 0;
   wait_for_entered = 0;
   in_gated_compile = 0;
   release_gate = 1;
   gate_name = NULL;
   fail_name = NULL;
}

/* Threads with their own empty caches need the same pipeline at once: one
 * compile, and every cache returns both shaders in vkGetPipelineCacheData.
 */
static void
test_single_flight(void)
{
   enum { N = 8 };
   struct thread_arg args[N];
   thrd_t threads[N];

   reset_counters();
   gate_name = "single";
   wait_for_entered = N;

   for (int i = 0; i < N; i++) {
      args[i] = (struct thread_arg) { .cache = create_cache(), .fs_name = "single" };
      thrd_create(&threads[i], create_thread, &args[i]);
   }
   for (int i = 0; i < N; i++)
      thrd_join(threads[i], NULL);

   assert(compiles == 1);
   for (int i = 0; i < N; i++) {
      assert(args[i].r.result == VK_SUCCESS);
      assert(!cache_hit(&args[i].r));
      assert(cache_data_count(args[i].cache) == 2);
      vk_common_DestroyPipeline(dev_h, args[i].r.pipeline, NULL);
      vk_common_DestroyPipelineCache(dev_h, args[i].cache, NULL);
   }
}

/* A hit in the application's cache is reported, one in mem_cache is not. */
static void
test_feedback(void)
{
   struct create_result first, again, other;
   VkPipelineCache cache = create_cache(), other_cache = create_cache();

   reset_counters();
   create_pipeline(cache, "feedback", 0, &first);
   assert(first.result == VK_SUCCESS && compiles == 1 && !cache_hit(&first));

   create_pipeline(cache, "feedback", 0, &again);
   assert(again.result == VK_SUCCESS && compiles == 1);
   assert(again.feedback.flags &
          VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);

   create_pipeline(other_cache, "feedback", 0, &other);
   assert(other.result == VK_SUCCESS && compiles == 1 && !cache_hit(&other));
   assert(cache_data_count(other_cache) == 2);

   vk_common_DestroyPipeline(dev_h, first.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, again.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, other.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_common_DestroyPipelineCache(dev_h, other_cache, NULL);
}

/* FAIL_ON_PIPELINE_COMPILE_REQUIRED neither compiles nor waits for another
 * thread's compile of the same shaders, and hits once that is done.
 */
static void
test_fail_on_compile_required(void)
{
   const VkPipelineCreateFlags fail_on =
      VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   struct create_result r;

   reset_counters();
   VkPipelineCache cache = create_cache();
   create_pipeline(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_PIPELINE_COMPILE_REQUIRED);
   assert(r.pipeline == VK_NULL_HANDLE && compiles == 0);

   gate_name = "fail-on";
   release_gate = 0;
   struct thread_arg arg = { .cache = create_cache(), .fs_name = "fail-on" };
   thrd_t thread;
   thrd_create(&thread, create_thread, &arg);
   while (!p_atomic_read(&in_gated_compile))
      os_time_sleep(1000);

   /* Would never return if it waited for the gated compile */
   create_pipeline(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_PIPELINE_COMPILE_REQUIRED && compiles == 1);

   p_atomic_set(&release_gate, 1);
   thrd_join(thread, NULL);
   assert(arg.r.result == VK_SUCCESS);

   create_pipeline(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_SUCCESS && compiles == 1 && !cache_hit(&r));

   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, arg.r.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_common_DestroyPipelineCache(dev_h, arg.cache, NULL);
}

/* A failed compile wakes the waiting threads, which get the error too. */
static void
test_compile_failure(void)
{
   enum { N = 4 };
   struct thread_arg args[N];
   thrd_t threads[N];

   reset_counters();
   gate_name = "failure";
   fail_name = "failure";
   wait_for_entered = N;

   for (int i = 0; i < N; i++) {
      args[i] = (struct thread_arg) { .cache = create_cache(), .fs_name = "failure" };
      thrd_create(&threads[i], create_thread, &args[i]);
   }
   for (int i = 0; i < N; i++)
      thrd_join(threads[i], NULL);

   assert(compiles == N);
   for (int i = 0; i < N; i++) {
      assert(args[i].r.result == VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(args[i].r.pipeline == VK_NULL_HANDLE);
      vk_common_DestroyPipelineCache(dev_h, args[i].cache, NULL);
   }
}

/* Shaders of destroyed pipelines stay for the next pipeline, within the
 * LRU's byte budget.
 */
static void
test_bounded_lru(void)
{
   char name[32];
   struct create_result r;

   reset_counters();
   for (int i = 0; i < 4 * LRU_SHADERS; i++) {
      VkPipelineCache cache = create_cache();
      snprintf(name, sizeof(name), "lru%d", i);
      create_pipeline(cache, name, 0, &r);
      assert(r.result == VK_SUCCESS);
      vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
      vk_common_DestroyPipelineCache(dev_h, cache, NULL);

      assert(dev.mem_cache->lru_bytes <= dev.mem_cache->lru_budget);
      assert(live_shaders <= LRU_SHADERS);
   }
   assert(compiles == 4 * LRU_SHADERS);

   /* The newest pipeline's shaders are still there, the oldest are gone */
   VkPipelineCache cache = create_cache();
   create_pipeline(cache, name, 0, &r);
   assert(r.result == VK_SUCCESS && compiles == 4 * LRU_SHADERS);
   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);

   create_pipeline(cache, "lru0", 0, &r);
   assert(r.result == VK_SUCCESS && compiles == 4 * LRU_SHADERS + 1);
   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);

   vk_pipeline_cache_trim(dev.mem_cache);
   assert(live_shaders == 0);
   assert(dev.mem_cache->object_cache->entries == 0);
}

int
main(void)
{
   pdev.dispatch_table.GetPhysicalDeviceProperties =
      get_physical_device_properties;

   vk_object_base_init(NULL, &dev.base, VK_OBJECT_TYPE_DEVICE);
   dev.alloc = *vk_default_allocator();
   dev.physical = &pdev;
   dev.shader_ops = &test_device_shader_ops;
   dev_h = vk_device_to_handle(&dev);

   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .weak_ref = true,
      .lru_bytes = LRU_SHADERS * PAYLOAD_SIZE,
   };
   dev.mem_cache = vk_pipeline_cache_create(&dev, &mem_cache_info, NULL);
   assert(dev.mem_cache != NULL);

   test_single_flight();
   test_feedback();
   test_fail_on_compile_required();
   test_compile_failure();
   test_bounded_lru();

   vk_pipeline_cache_destroy(dev.mem_cache, NULL);
   printf("vk_pipeline_cache_dedup: ok\n");
   return 0;
}
