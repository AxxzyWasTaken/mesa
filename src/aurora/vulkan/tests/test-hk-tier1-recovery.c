/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Shaders whose Tier 1 compile a program did not wait for (run under the no-op
 * DRM shim, one run per chip). Each run below is an instance and a device of
 * its own on one shader cache directory. An interrupted run holds the
 * background compiles back until its device is gone, which cancels them, so it
 * leaves only Tier 0 shaders behind.
 */
#include <ftw.h>
#include <string.h>
#include <unistd.h>
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/os_time.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "vulkan/runtime/vk_graphics_state.h"
#include "vulkan/runtime/vk_pipeline.h"
#include "vulkan/runtime/vk_shader.h"
#include "compiler/agx_compile.h"
#include "hk_agx3_vdm_decode.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "hk_tier1_recovery_shaders.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond))                                                             \
         fail(__LINE__, #cond);                                                \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define NUM_SEEDS 24
#define FS_SEED   1000

static const char *step = "start";
static char *cache_dir;

static int
remove_entry(const char *path, const struct stat *st, int type, struct FTW *ftw)
{
   return remove(path);
}

static void
remove_cache_dir(void)
{
   if (cache_dir)
      nftw(cache_dir, remove_entry, 16, FTW_DEPTH | FTW_PHYS);
   free(cache_dir);
   cache_dir = NULL;
}

static void NORETURN
fail(int line, const char *cond)
{
   fprintf(stderr, "%s:%d (%s): %s\n", __FILE__, line, step, cond);
   remove_cache_dir();
   /* exit() waits for the background compiles, which can be held back. */
   _exit(1);
}

/* What the compiler did, counted for the thread that creates the pipelines and
 * for the others. */
static __thread bool app_thread;
static unsigned app_compiles, other_compiles;
/* Those of app_compiles that built Tier 1 of an application's shader. */
static unsigned app_full_compiles;
static bool refuse_tier1;
/* While set, no background compile of a compute shader gets any further. */
static bool hold_compute;
/* Cooperative-preemption test hooks: first N background compute compiles
 * park until agx_compile_should_abort() triggers or hold_until_abort clears. */
static bool hold_until_abort;
static bool hold_after_abort;
static uint32_t hold_abort_slots;
static uint32_t hold_abort_entered;
static uint32_t hold_abort_preempted;
/* Non-aborting holds on the first N background compute compiles, used to wedge
 * worker pools while verifying HOT promotion and requeue promotion. */
static bool hold_hard;
static uint32_t hold_hard_slots;
static uint32_t hold_hard_entered;
static bool hold_rec_hard;
static uint32_t hold_rec_hard_slots;
static uint32_t hold_rec_hard_entered;

static bool
take_slot(uint32_t *slots)
{
   uint32_t cur = __atomic_load_n(slots, __ATOMIC_ACQUIRE);
   while (cur > 0) {
      if (__atomic_compare_exchange_n(slots, &cur, cur - 1, true,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
         return true;
   }
   return false;
}

static bool
begin_compile(const nir_shader *nir, const struct agx_shader_key *key,
              struct agx_shader_part *out)
{
   p_atomic_inc(app_thread ? &app_compiles : &other_compiles);
   if (app_thread && !key->fast_compile && !nir->info.internal)
      p_atomic_inc(&app_full_compiles);
   while (!app_thread && nir->info.stage == MESA_SHADER_COMPUTE &&
          p_atomic_read(&hold_compute))
      os_time_sleep(1000);
   if (!app_thread && nir->info.stage == MESA_SHADER_COMPUTE &&
       p_atomic_read(&hold_hard) && take_slot(&hold_hard_slots)) {
      p_atomic_inc(&hold_hard_entered);
      while (p_atomic_read(&hold_hard))
         os_time_sleep(1000);
   }
   if (!app_thread && nir->info.stage == MESA_SHADER_COMPUTE &&
       p_atomic_read(&hold_rec_hard) && take_slot(&hold_rec_hard_slots)) {
      p_atomic_inc(&hold_rec_hard_entered);
      while (p_atomic_read(&hold_rec_hard))
         os_time_sleep(1000);
   }
   if (!app_thread && nir->info.stage == MESA_SHADER_COMPUTE &&
       p_atomic_read(&hold_until_abort) && take_slot(&hold_abort_slots)) {
      p_atomic_inc(&hold_abort_entered);
      while (p_atomic_read(&hold_until_abort) && !agx_compile_should_abort())
         os_time_sleep(1000);
      if (agx_compile_should_abort()) {
         p_atomic_inc(&hold_abort_preempted);
         while (p_atomic_read(&hold_after_abort))
            os_time_sleep(1000);
         memset(out, 0, sizeof(*out));
         out->aborted = true;
         return false;
      }
   }
   return !refuse_tier1 || key->fast_compile || app_thread;
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   return begin_compile(nir, key, out) &&
          __real_agx_compile_shader_nir(nir, key, out);
}

__typeof__(agx_compile_shader_nir_capture) __real_agx_compile_shader_nir_capture,
                                           __wrap_agx_compile_shader_nir_capture;
bool
__wrap_agx_compile_shader_nir_capture(nir_shader *nir, struct agx_shader_key *key,
                                      struct agx_shader_part *out,
                                      struct blob *blob)
{
   return begin_compile(nir, key, out) &&
          __real_agx_compile_shader_nir_capture(nir, key, out, blob);
}

__typeof__(agx_compile_shader_nir_capture_ex)
   __real_agx_compile_shader_nir_capture_ex,
   __wrap_agx_compile_shader_nir_capture_ex;
bool
__wrap_agx_compile_shader_nir_capture_ex(nir_shader *nir,
                                         struct agx_shader_key *key,
                                         struct agx_shader_part *out,
                                         struct blob *blob, nir_shader **post_opt)
{
   return begin_compile(nir, key, out) &&
          __real_agx_compile_shader_nir_capture_ex(nir, key, out, blob,
                                                   post_opt);
}

/* One run of a program. */
static struct {
   VkInstance instance;
   VkDevice device;
   struct hk_device *dev;
   PFN_vkGetDeviceProcAddr gdpa;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkPipelineLayout layout;
   VkShaderModule cs, vs, fs;
   VkPipelineCache cache;
   bool paused;
   bool rendering;
   thrd_t render_thread;
} run;

#define PROC(name) ((PFN_vk##name)run.gdpa(run.device, "vk" #name))

enum run_kind {
   INTERRUPTED, /* no background compile finishes */
   NORMAL,
   REPLAY,
};

/* Few enough jobs for the tests to go past the limit. */
#define MAX_JOBS 256u
static bool default_limit;

static void
begin_run(enum run_kind kind, const void *cache_data, size_t cache_size)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3,
      .pApplicationName = kind == REPLAY ? "fossilize_replay" : "test",
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   CHECK(((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(
            &instance_info, NULL, &run.instance) == VK_SUCCESS);
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(((PFN_vkEnumeratePhysicalDevices)gipa(
            run.instance, "vkEnumeratePhysicalDevices"))(run.instance, &count,
                                                         &pdev) >= VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE, .pipelineCreationCacheControl = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &vk13, .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT shader_object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = &vk12, .shaderObject = VK_TRUE,
   };
   VkPhysicalDevicePipelineBinaryFeaturesKHR pipeline_binary = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
      .pNext = &shader_object, .pipelineBinaries = VK_TRUE,
   };
   VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
      .pNext = &pipeline_binary, .maintenance5 = VK_TRUE,
   };
   VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT identifier = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT,
      .pNext = &maintenance5, .shaderModuleIdentifier = VK_TRUE,
   };
   VkPhysicalDevicePipelineRobustnessFeaturesEXT robustness = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT,
      .pNext = &identifier, .pipelineRobustness = VK_TRUE,
   };
   VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .pNext = &robustness, .graphicsPipelineLibrary = VK_TRUE,
   };
   const char *extensions[] = {
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
      VK_KHR_PIPELINE_BINARY_EXTENSION_NAME,
      VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
      VK_EXT_SHADER_MODULE_IDENTIFIER_EXTENSION_NAME,
      VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME,
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &gpl,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(((PFN_vkCreateDevice)gipa(run.instance, "vkCreateDevice"))(
            pdev, &device_info, NULL, &run.device) == VK_SUCCESS);
   run.gdpa = (PFN_vkGetDeviceProcAddr)gipa(run.instance, "vkGetDeviceProcAddr");
   run.dev = hk_device_from_handle(run.device);
   CHECK(run.dev->reopt.enabled == (kind != REPLAY));
   CHECK(run.dev->reopt.max_jobs == HK_REOPT_MAX_PENDING_JOBS &&
         run.dev->reopt.max_bytes >= hk_reopt_max_pending_bytes(0));
   if (!default_limit)
      run.dev->reopt.max_jobs = MAX_JOBS;

   run.paused = kind == INTERRUPTED;
   if (run.paused) {
      mtx_lock(&run.dev->reopt.pause_mtx);
      run.dev->reopt.pause_count++;
      mtx_unlock(&run.dev->reopt.pause_mtx);
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   CHECK(PROC(CreateCommandPool)(run.device, &pool_info, NULL, &run.pool) ==
         VK_SUCCESS);
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = run.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(run.device, &cmd_info, &run.cmd) ==
         VK_SUCCESS);

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges =
         &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, 8},
   };
   CHECK(PROC(CreatePipelineLayout)(run.device, &layout_info, NULL,
                                    &run.layout) == VK_SUCCESS);
   const struct {
      const uint32_t *code;
      size_t size;
      VkShaderModule *module;
   } modules[] = {
      {hk_tier1_recovery_comp, sizeof(hk_tier1_recovery_comp), &run.cs},
      {hk_tier1_recovery_vert, sizeof(hk_tier1_recovery_vert), &run.vs},
      {hk_tier1_recovery_frag, sizeof(hk_tier1_recovery_frag), &run.fs},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(modules); i++) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = modules[i].size, .pCode = modules[i].code,
      };
      CHECK(PROC(CreateShaderModule)(run.device, &info, NULL,
                                     modules[i].module) == VK_SUCCESS);
   }
   const VkPipelineCacheCreateInfo cache_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = cache_size, .pInitialData = cache_data,
   };
   CHECK(PROC(CreatePipelineCache)(run.device, &cache_info, NULL, &run.cache) ==
         VK_SUCCESS);

   p_atomic_set(&app_compiles, 0);
   p_atomic_set(&app_full_compiles, 0);
   p_atomic_set(&other_compiles, 0);
}

/* The driver takes the application for idle 500 ms after its last submission.
 * Keep submitting until stop_rendering() or the end of the run, so that a slow
 * machine doesn't make it idle in the middle of a check. */
static int
render_thread(void *data)
{
   while (p_atomic_read(&run.rendering)) {
      hk_device_reopt_note_submit(run.dev);
      os_time_sleep(10000);
   }
   return 0;
}

static void
start_rendering(void)
{
   CHECK(!run.rendering);
   hk_device_reopt_note_submit(run.dev);
   p_atomic_set(&run.rendering, true);
   CHECK(thrd_create(&run.render_thread, render_thread, NULL) == thrd_success);
}

static void
stop_rendering(void)
{
   if (!run.rendering)
      return;
   p_atomic_set(&run.rendering, false);
   thrd_join(run.render_thread, NULL);
}

static void
end_run(void)
{
   stop_rendering();
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PROC(DestroyPipelineCache)(run.device, run.cache, NULL);
   PROC(DestroyShaderModule)(run.device, run.cs, NULL);
   PROC(DestroyShaderModule)(run.device, run.vs, NULL);
   PROC(DestroyShaderModule)(run.device, run.fs, NULL);
   PROC(DestroyPipelineLayout)(run.device, run.layout, NULL);
   PROC(DestroyCommandPool)(run.device, run.pool, NULL);
   PROC(DestroyDevice)(run.device, NULL);
   ((PFN_vkDestroyInstance)gipa(run.instance, "vkDestroyInstance"))(run.instance,
                                                                    NULL);
   memset(&run, 0, sizeof(run));
}

static void
finish_background(void)
{
   CHECK(!run.paused);
   util_queue_finish(&run.dev->reopt.recover_queue);
   util_queue_finish(&run.dev->reopt.queue);
}

/* The runs after this one start from an empty cache. */
static void
new_cache_dir(void)
{
   remove_cache_dir();
   const char *tmp = getenv("TMPDIR");
   CHECK(asprintf(&cache_dir, "%s/hk-tier1-XXXXXX", tmp ? tmp : "/tmp") > 0);
   CHECK(mkdtemp(cache_dir));
   setenv("MESA_SHADER_CACHE_DIR", cache_dir, 1);
}

/* How to create a pipeline, besides its seed. */
struct how {
   VkPipelineCreateFlags flags;
   VkPipelineCreateFlags2KHR flags2;
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *identifier;
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *vs_identifier;
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT *fs_identifier;
   const VkPipelineBinaryInfoKHR *binaries;
   const VkPipelineRobustnessCreateInfoEXT *robustness;
};

#define SPEC(seed)                                                             \
   &(VkSpecializationInfo)                                                     \
   {                                                                           \
      1, &(VkSpecializationMapEntry){0, 0, 4}, 4, &(uint32_t){seed}            \
   }

static VkResult
create_compute(uint32_t seed, struct how how, VkPipeline *out)
{
   const VkPipelineCreateFlags2CreateInfoKHR flags2 = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
      .pNext = how.binaries, .flags = how.flags2 | how.flags,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .pNext = how.flags2 ? &flags2 : (const void *)how.binaries,
      .flags = how.flags, .layout = run.layout,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = how.identifier ? how.identifier : (const void *)how.robustness,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = how.identifier || how.binaries ? VK_NULL_HANDLE : run.cs,
         .pName = "main", .pSpecializationInfo = SPEC(seed),
      },
   };
   return PROC(CreateComputePipelines)(run.device, run.cache, 1, &info, NULL, out);
}

static VkResult
create_graphics(struct how how, VkPipeline *out)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = how.vs_identifier,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = how.vs_identifier ? VK_NULL_HANDLE : run.vs,
         .pName = "main",
      }, {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = how.fs_identifier,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = how.fs_identifier ? VK_NULL_HANDLE : run.fs,
         .pName = "main", .pSpecializationInfo = SPEC(FS_SEED),
      },
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &(VkFormat){VK_FORMAT_R8G8B8A8_UNORM},
   };
   const VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering, .flags = how.flags, .layout = run.layout,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .scissorCount = 1,
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){
            .colorWriteMask = 0xf,
         },
      },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = 2, .pDynamicStates = dynamic,
      },
   };
   return PROC(CreateGraphicsPipelines)(run.device, run.cache, 1, &info, NULL,
                                        out);
}

/* The shader of a pipeline as a dispatch uses it: Tier 1 if there is one. */
static struct hk_api_shader *
dispatched(VkPipeline pipeline)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(run.cmd, &begin) == VK_SUCCESS);
   PROC(CmdBindPipeline)(run.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdPushConstants)(run.cmd, run.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8,
                          &(uint64_t){0});
   PROC(CmdDispatch)(run.cmd, 1, 1, 1);
   struct hk_api_shader *shader =
      hk_cmd_buffer_from_handle(run.cmd)->state.cs.shader;
   CHECK(PROC(EndCommandBuffer)(run.cmd) == VK_SUCCESS);
   CHECK(shader);
   return shader;
}

static struct hk_api_shader *
tier0_of(struct hk_api_shader *shader)
{
   return shader->tier0_origin ? shader->tier0_origin : shader;
}

static struct hk_api_shader *
compute_shader(VkPipeline pipeline)
{
   return tier0_of(dispatched(pipeline));
}

static struct hk_api_shader *
fragment_shader(VkPipeline pipeline)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(run.cmd, &begin) == VK_SUCCESS);
   PROC(CmdBindPipeline)(run.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   struct hk_api_shader *shader =
      hk_cmd_buffer_from_handle(run.cmd)->state.gfx.shaders[MESA_SHADER_FRAGMENT];
   CHECK(PROC(EndCommandBuffer)(run.cmd) == VK_SUCCESS);
   CHECK(shader);
   return tier0_of(shader);
}

/* Still Tier 0, with (recovering) or without a compile of Tier 1 to come. */
static bool
is_fast(struct hk_api_shader *shader, bool recovering)
{
   return shader->is_tier0 && !p_atomic_read(&shader->tier1_twin) &&
          (shader->tier1_reopt != NULL) == recovering;
}

/* Tier 1 was built after shader was created or loaded in Tier 0. */
static bool
is_recovered(struct hk_api_shader *shader)
{
   return shader->is_tier0 && p_atomic_read(&shader->tier1_twin);
}

struct code {
   void *data;
   size_t size;
};

static struct code
copy_code(struct hk_api_shader *shader)
{
   const struct hk_shader *s = &shader->variants[0];
   struct code code = {malloc(s->code_size), s->code_size};
   CHECK(code.data && code.size);
   memcpy(code.data, s->code_ptr, code.size);
   return code;
}

static bool
has_code(struct hk_api_shader *shader, struct code code)
{
   const struct hk_shader *s = &shader->variants[0];
   return s->code_size == code.size && !memcmp(s->code_ptr, code.data, code.size);
}

static void
destroy(VkPipeline pipeline)
{
   PROC(DestroyPipeline)(run.device, pipeline, NULL);
}

static VkShaderEXT
create_object(VkShaderCodeTypeEXT type, const void *code, size_t size,
              uint32_t seed)
{
   const VkShaderCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .codeType = type, .codeSize = size,
      .pCode = code, .pName = "main", .pSpecializationInfo = SPEC(seed),
   };
   VkShaderEXT handle;
   CHECK(PROC(CreateShadersEXT)(run.device, 1, &info, NULL, &handle) ==
         VK_SUCCESS);
   return handle;
}

static struct hk_api_shader *
object_shader(VkShaderEXT handle)
{
   return container_of(vk_shader_from_handle(handle), struct hk_api_shader, vk);
}

static struct code reference[NUM_SEEDS], reference_fs;

/* What a run that compiles everything up front makes of the shaders. */
static void
make_references(void)
{
   step = "references";
   new_cache_dir();
   begin_run(REPLAY, NULL, 0);
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      VkPipeline p;
      CHECK(create_compute(i, (struct how){0}, &p) == VK_SUCCESS);
      CHECK(!compute_shader(p)->is_tier0);
      reference[i] = copy_code(compute_shader(p));
      destroy(p);
   }
   VkPipeline p;
   CHECK(create_graphics((struct how){0}, &p) == VK_SUCCESS);
   CHECK(!fragment_shader(p)->is_tier0);
   reference_fs = copy_code(fragment_shader(p));
   destroy(p);
   end_run();
}

/* What the interrupted run leaves with an application that stores it. */
static struct {
   void *cache;
   size_t cache_size;
   void *object;
   size_t object_size;
   void *binary;
   size_t binary_size;
   VkPipelineBinaryKeyKHR binary_key;
   VkShaderModuleIdentifierEXT identifier;
   VkShaderModuleIdentifierEXT vs_identifier;
   VkShaderModuleIdentifierEXT fs_identifier;
} app;

/* The first run, which creates everything and exits. */
static void
interrupted_run(void)
{
   step = "interrupted run";
   new_cache_dir();
   begin_run(INTERRUPTED, NULL, 0);
   VkPipeline p[NUM_SEEDS], gfx;
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(p[i]), true));
   }
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   CHECK(is_fast(fragment_shader(gfx), true));
   CHECK(app_compiles);

   app.identifier.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
   PROC(GetShaderModuleIdentifierEXT)(run.device, run.cs, &app.identifier);
   app.vs_identifier.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
   PROC(GetShaderModuleIdentifierEXT)(run.device, run.vs, &app.vs_identifier);
   app.fs_identifier.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
   PROC(GetShaderModuleIdentifierEXT)(run.device, run.fs, &app.fs_identifier);

   CHECK(PROC(GetPipelineCacheData)(run.device, run.cache, &app.cache_size,
                                    NULL) == VK_SUCCESS);
   app.cache = malloc(app.cache_size);
   CHECK(PROC(GetPipelineCacheData)(run.device, run.cache, &app.cache_size,
                                    app.cache) == VK_SUCCESS);

   const VkShaderEXT object =
      create_object(VK_SHADER_CODE_TYPE_SPIRV_EXT, hk_tier1_recovery_frag,
                    sizeof(hk_tier1_recovery_frag), FS_SEED + 1);
   CHECK(is_fast(object_shader(object), true));
   CHECK(PROC(GetShaderBinaryDataEXT)(run.device, object, &app.object_size,
                                      NULL) == VK_SUCCESS);
   app.object = malloc(app.object_size);
   CHECK(PROC(GetShaderBinaryDataEXT)(run.device, object, &app.object_size,
                                      app.object) == VK_SUCCESS);
   PROC(DestroyShaderEXT)(run.device, object, NULL);

   VkPipeline captured;
   const struct how capture = {
      .flags2 = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR,
   };
   CHECK(create_compute(0, capture, &captured) == VK_SUCCESS);
   const VkPipelineBinaryCreateInfoKHR binary_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pipeline = captured,
   };
   VkPipelineBinaryKHR binary;
   VkPipelineBinaryHandlesInfoKHR handles = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
      .pipelineBinaryCount = 1, .pPipelineBinaries = &binary,
   };
   CHECK(PROC(CreatePipelineBinariesKHR)(run.device, &binary_info, NULL,
                                         &handles) == VK_SUCCESS);
   const VkPipelineBinaryDataInfoKHR data_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
      .pipelineBinary = binary,
   };
   app.binary_key.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
   CHECK(PROC(GetPipelineBinaryDataKHR)(run.device, &data_info, &app.binary_key,
                                        &app.binary_size, NULL) == VK_SUCCESS);
   app.binary = malloc(app.binary_size);
   CHECK(PROC(GetPipelineBinaryDataKHR)(run.device, &data_info, &app.binary_key,
                                        &app.binary_size, app.binary) ==
         VK_SUCCESS);
   PROC(DestroyPipelineBinaryKHR)(run.device, binary, NULL);
   destroy(captured);

   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      CHECK(is_fast(compute_shader(p[i]), true));
      destroy(p[i]);
   }
   destroy(gfx);
   end_run();
}

/* A shader in Tier 0 is a shader: with FAIL_ON_PIPELINE_COMPILE_REQUIRED the
 * pipeline is created, without a compile on this thread, and its Tier 1 is
 * queued. That is also all there is if the program has only the identifier of
 * the module. One that is not in the cache still fails. This run is
 * interrupted as well, which leaves the shaders for the next one. */
static void
compile_required_run(void)
{
   step = "FAIL_ON_PIPELINE_COMPILE_REQUIRED";
   const struct how how = {
      .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
   };
   begin_run(INTERRUPTED, NULL, 0);
   VkPipeline p[NUM_SEEDS], gfx, other;
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      struct how by = how;
      const VkPipelineShaderStageModuleIdentifierCreateInfoEXT identifier = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
         .identifierSize = app.identifier.identifierSize,
         .pIdentifier = app.identifier.identifier,
      };
      if (i & 1)
         by.identifier = &identifier;
      CHECK(create_compute(i, by, &p[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(p[i]), true));
   }
   CHECK(create_graphics(how, &gfx) == VK_SUCCESS);
   CHECK(is_fast(fragment_shader(gfx), true));
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT vs_id = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = app.vs_identifier.identifierSize,
      .pIdentifier = app.vs_identifier.identifier,
   };
   const VkPipelineShaderStageModuleIdentifierCreateInfoEXT fs_id = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
      .identifierSize = app.fs_identifier.identifierSize,
      .pIdentifier = app.fs_identifier.identifier,
   };
   struct how gfx_by_id = how;
   gfx_by_id.vs_identifier = &vs_id;
   gfx_by_id.fs_identifier = &fs_id;
   VkPipeline gfx_id = VK_NULL_HANDLE;
   CHECK(create_graphics(gfx_by_id, &gfx_id) == VK_SUCCESS);
   CHECK(is_fast(fragment_shader(gfx_id), true));
   destroy(gfx_id);
   CHECK(!app_compiles && !other_compiles);
   /* New shaders still have all of their budget. */
   CHECK(!p_atomic_read(&run.dev->reopt.pending_jobs));

   CHECK(create_compute(NUM_SEEDS, how, &other) == VK_PIPELINE_COMPILE_REQUIRED &&
         !other && !app_compiles);

   for (unsigned i = 0; i < NUM_SEEDS; i++)
      destroy(p[i]);
   destroy(gfx);
   end_run();
}

/* A run that lasts gets all of Tier 1, in the background. */
static void
recovering_run(void)
{
   step = "recovering run";
   begin_run(NORMAL, NULL, 0);
   VkPipeline p[NUM_SEEDS], gfx;
   for (unsigned i = 0; i < NUM_SEEDS; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   finish_background();
   unsigned recovered = 0;
   for (unsigned i = 0; i < NUM_SEEDS; i++)
      recovered += is_recovered(compute_shader(p[i]));
   if (recovered != NUM_SEEDS)
      fprintf(stderr, "%u of %u shaders in Tier 1\n", recovered, NUM_SEEDS);
   CHECK(recovered == NUM_SEEDS);
   CHECK(!app_compiles && other_compiles);
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      CHECK(dispatched(p[i]) == compute_shader(p[i])->tier1_twin);
      CHECK(has_code(dispatched(p[i]), reference[i]));
      destroy(p[i]);
   }
   CHECK(is_recovered(fragment_shader(gfx)));
   CHECK(has_code(fragment_shader(gfx)->tier1_twin, reference_fs));
   destroy(gfx);
   end_run();
}

/* And leaves them for the next, which has nothing to compile. */
static void
warm_run(void)
{
   step = "warm run";
   begin_run(NORMAL, NULL, 0);
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      VkPipeline p;
      CHECK(create_compute(i, (struct how){0}, &p) == VK_SUCCESS);
      CHECK(!compute_shader(p)->is_tier0 && !compute_shader(p)->tier1_reopt);
      CHECK(has_code(compute_shader(p), reference[i]));
      destroy(p);
   }
   VkPipeline gfx;
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   CHECK(!fragment_shader(gfx)->is_tier0);
   CHECK(has_code(fragment_shader(gfx), reference_fs));
   destroy(gfx);
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   end_run();
}

/* The application kept the binaries, and the disk cache is empty or off. There
 * is no SPIR-V to compile, so they must load as they are. */
static void
application_binaries(bool disk_cache)
{
   step = disk_cache ? "application binaries" : "application binaries, no cache";
   new_cache_dir();
   setenv("MESA_SHADER_CACHE_DISABLE", disk_cache ? "false" : "true", 1);
   begin_run(NORMAL, app.cache, app.cache_size);

   const struct how how = {
      .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
   };
   VkPipeline p[NUM_SEEDS];
   for (unsigned i = 0; i < NUM_SEEDS; i++)
      CHECK(create_compute(i, how, &p[i]) == VK_SUCCESS);

   const VkShaderEXT object =
      create_object(VK_SHADER_CODE_TYPE_BINARY_EXT, app.object, app.object_size,
                    FS_SEED + 1);

   const VkPipelineBinaryDataKHR data = {app.binary_size, app.binary};
   const VkPipelineBinaryKeysAndDataKHR keys = {
      .binaryCount = 1, .pPipelineBinaryKeys = &app.binary_key,
      .pPipelineBinaryData = &data,
   };
   const VkPipelineBinaryCreateInfoKHR binary_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pKeysAndDataInfo = &keys,
   };
   VkPipelineBinaryKHR binary;
   VkPipelineBinaryHandlesInfoKHR handles = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
      .pipelineBinaryCount = 1, .pPipelineBinaries = &binary,
   };
   CHECK(PROC(CreatePipelineBinariesKHR)(run.device, &binary_info, NULL,
                                         &handles) == VK_SUCCESS);
   const VkPipelineBinaryInfoKHR binaries = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
      .binaryCount = 1, .pPipelineBinaries = &binary,
   };
   const VkPipelineCache cache = run.cache;
   run.cache = VK_NULL_HANDLE;
   VkPipeline from_binary;
   CHECK(create_compute(0, (struct how){.binaries = &binaries}, &from_binary) ==
         VK_SUCCESS);
   run.cache = cache;

   finish_background();
   CHECK(!app_compiles);
   for (unsigned i = 0; i < NUM_SEEDS; i++) {
      CHECK(is_recovered(compute_shader(p[i])));
      CHECK(has_code(dispatched(p[i]), reference[i]));
      destroy(p[i]);
   }
   CHECK(is_recovered(object_shader(object)));
   PROC(DestroyShaderEXT)(run.device, object, NULL);
   CHECK(has_code(dispatched(from_binary), reference[0]));
   destroy(from_binary);
   PROC(DestroyPipelineBinaryKHR)(run.device, binary, NULL);
   end_run();
   setenv("MESA_SHADER_CACHE_DISABLE", "false", 1);
}

/* A run that creates one pipeline and lets the background finish. */
static struct hk_api_shader *
begin_one(enum run_kind kind, VkPipeline *p)
{
   begin_run(kind, NULL, 0);
   CHECK(create_compute(0, (struct how){0}, p) == VK_SUCCESS);
   if (kind == NORMAL)
      finish_background();
   return compute_shader(*p);
}

static void
end_one(VkPipeline p)
{
   destroy(p);
   end_run();
}

/* A replay has no background compiles. It repairs the cache as it loads. */
static void
replay(void)
{
   step = "replay";
   new_cache_dir();
   VkPipeline p;
   CHECK(is_fast(begin_one(INTERRUPTED, &p), true));
   end_one(p);

   struct hk_api_shader *shader = begin_one(REPLAY, &p);
   CHECK(is_recovered(shader) && has_code(dispatched(p), reference[0]));
   end_one(p);

   /* It does so once. */
   shader = begin_one(REPLAY, &p);
   CHECK(!shader->is_tier0 && !app_compiles);
   end_one(p);

   shader = begin_one(NORMAL, &p);
   CHECK(!shader->is_tier0 && !app_compiles && !other_compiles);
   end_one(p);
}

/* The robustness of a pipeline selects the NIR options, which its cache entry
 * does not have. */
static void
robust_pipelines(void)
{
   step = "robust pipelines";
   static const VkPipelineRobustnessBufferBehaviorEXT behaviors[] = {
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
   };
   new_cache_dir();
   for (enum run_kind kind = INTERRUPTED; kind <= NORMAL; kind++) {
      begin_run(kind, NULL, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(behaviors); i++) {
         const VkPipelineRobustnessCreateInfoEXT robustness = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT,
            .storageBuffers = behaviors[i], .uniformBuffers = behaviors[i],
         };
         VkPipeline p;
         CHECK(create_compute(i, (struct how){.robustness = &robustness}, &p) ==
               VK_SUCCESS);
         if (kind == INTERRUPTED) {
            CHECK(is_fast(compute_shader(p), true));
         } else {
            finish_background();
            CHECK(is_recovered(compute_shader(p)) && !app_compiles);
         }
         destroy(p);
      }
      end_run();
   }
}

/* A run loads as many shaders in Tier 0 as the queue takes, and Tier 1 is so
 * slow that none of them is done before the run is. Its new shaders get theirs
 * regardless, and none is compiled in full on this thread. The device then goes
 * away with the others still queued. */
static void
new_shaders_with_backlog(void)
{
   step = "new shaders with a backlog";
   enum { OLD = MAX_JOBS, NEW = OLD * 9 / 8 };
   VkPipeline p[OLD];
   VkShaderEXT objects[NEW];
   begin_run(NORMAL, NULL, 0);
   p_atomic_set(&hold_compute, true);
   for (unsigned i = 0; i < OLD; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == OLD);
   CHECK(!app_compiles);

   /* The speed of the workers is not under test, so let them catch up, but not
    * forever: if they are stuck, the rest below is compiled in full. */
   const int64_t deadline = os_time_get_nano() + 30 * INT64_C(1000000000);
   unsigned full = 0;
   for (unsigned i = 0; i < NEW; i++) {
      while (p_atomic_read(&run.dev->reopt.pending_jobs) >= MAX_JOBS &&
             os_time_get_nano() < deadline)
         os_time_sleep(1000);
      objects[i] =
         create_object(VK_SHADER_CODE_TYPE_SPIRV_EXT, hk_tier1_recovery_frag,
                       sizeof(hk_tier1_recovery_frag), FS_SEED + 2 + i);
      full += !object_shader(objects[i])->is_tier0;
   }
   if (full) {
      fprintf(stderr, "%u of %u new shaders compiled in full on this thread\n",
              full, NEW);
   }
   CHECK(!full);
   util_queue_finish(&run.dev->reopt.queue);
   for (unsigned i = 0; i < NEW; i++) {
      CHECK(is_recovered(object_shader(objects[i])));
      PROC(DestroyShaderEXT)(run.device, objects[i], NULL);
   }
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == OLD);

   for (unsigned i = 0; i < OLD; i++) {
      CHECK(is_fast(compute_shader(p[i]), true));
      destroy(p[i]);
   }
   p_atomic_set(&hold_compute, false);
   end_run();
}

/* More shaders than the queue takes. Those left out load as well, and later
 * runs get to them. */
static void
many_shaders(void)
{
   step = "many shaders";
   enum { HALF = MAX_JOBS * 5 / 8, ALL = 2 * HALF };
   const struct how how = {
      .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
   };
   VkPipeline p[ALL];
   new_cache_dir();
   for (unsigned first = 0; first < ALL; first += HALF) {
      begin_run(INTERRUPTED, NULL, 0);
      for (unsigned i = first; i < first + HALF; i++) {
         CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
         CHECK(is_fast(compute_shader(p[i]), true));
         destroy(p[i]);
      }
      end_run();
   }

   unsigned queued = 0;
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < ALL; i++) {
      CHECK(create_compute(i, how, &p[i]) == VK_SUCCESS);
      queued += is_fast(compute_shader(p[i]), true);
   }
   CHECK(queued == MAX_JOBS && !app_compiles);
   for (unsigned i = 0; i < ALL; i++)
      destroy(p[i]);
   end_run();

   new_shaders_with_backlog();
   step = "many shaders";

   unsigned fast = ALL;
   for (unsigned run_nr = 0; fast && run_nr < 3; run_nr++) {
      fast = 0;
      begin_run(NORMAL, NULL, 0);
      for (unsigned i = 0; i < ALL; i++)
         CHECK(create_compute(i, how, &p[i]) == VK_SUCCESS);
      finish_background();
      for (unsigned i = 0; i < ALL; i++) {
         fast += is_fast(compute_shader(p[i]), false);
         destroy(p[i]);
      }
      CHECK(!app_compiles);
      end_run();
   }
   CHECK(!fast);
}

/* A program creates its shaders faster than the workers compile Tier 1: here
 * they do nothing at all. The application's thread still compiles only Tier 0,
 * and the device can go away with all of the jobs queued. */
static void
cold_load(void)
{
   step = "cold load";
   enum { COUNT = 3 * MAX_JOBS };
   VkShaderEXT objects[COUNT];
   new_cache_dir();
   default_limit = true;
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < COUNT; i++) {
      objects[i] =
         create_object(VK_SHADER_CODE_TYPE_SPIRV_EXT, hk_tier1_recovery_frag,
                       sizeof(hk_tier1_recovery_frag), FS_SEED + 2 + i);
      CHECK(is_fast(object_shader(objects[i]), true));
   }
   CHECK(p_atomic_read(&run.dev->reopt.pending_jobs) == COUNT);
   CHECK(p_atomic_read(&run.dev->reopt.pending_bytes) <=
         run.dev->reopt.max_bytes);
   CHECK(!app_full_compiles && !other_compiles);
   for (unsigned i = 0; i < COUNT; i++)
      PROC(DestroyShaderEXT)(run.device, objects[i], NULL);
   end_run();
   default_limit = false;
}

/* If the compiler refuses Tier 1, Tier 0 stays, and later runs know. */
static void
refused(enum run_kind kind)
{
   step = "refused";
   new_cache_dir();
   VkPipeline p;
   CHECK(is_fast(begin_one(INTERRUPTED, &p), true));
   end_one(p);

   begin_run(kind, NULL, 0);
   refuse_tier1 = true;
   app_thread = kind != REPLAY;
   CHECK(create_compute(0, (struct how){0}, &p) == VK_SUCCESS);
   app_thread = true;
   if (kind == NORMAL)
      finish_background();
   refuse_tier1 = false;
   struct hk_api_shader *shader = compute_shader(p);
   CHECK(is_fast(shader, true) && other_compiles);
   end_one(p);

   for (unsigned i = 0; i < 2; i++) {
      shader = begin_one(i ? NORMAL : REPLAY, &p);
      CHECK(is_fast(shader, false) && !app_compiles && !other_compiles);
      end_one(p);
   }
}

/* The cache drops entries one by one, and can damage them. */
static void
lost_entry(bool damaged)
{
   step = damaged ? "damaged entry" : "evicted entry";
   new_cache_dir();
   VkPipeline p;
   cache_key key;
   memcpy(key, begin_one(NORMAL, &p)->tier1_cache_key, sizeof(key));
   end_one(p);

   CHECK(!begin_one(NORMAL, &p)->is_tier0);
   struct disk_cache *cache = run.dev->vk.physical->disk_cache;
   disk_cache_remove(cache, key);
   if (damaged) {
      static const uint8_t garbage[256] = {1};
      disk_cache_put(cache, key, garbage, sizeof(garbage), NULL);
      disk_cache_wait_for_idle(cache);
   }
   end_one(p);

   CHECK(is_recovered(begin_one(NORMAL, &p)) && !app_compiles);
   end_one(p);
   CHECK(!begin_one(NORMAL, &p)->is_tier0 && !other_compiles);
   end_one(p);
}

static VkResult
load(const struct blob *blob, size_t size, struct vk_shader **out)
{
   struct blob_reader reader;
   blob_reader_init(&reader, blob->data, size);
   *out = NULL;
   return run.dev->vk.shader_ops->deserialize(
      &run.dev->vk, &reader, hk_shader_binary_version(run.dev->dev.chip), NULL,
      out);
}

/* A binary with the wrong key, as from a device with other features enabled,
 * loads and stays in Tier 0. One that ends early does not load. */
static void
foreign_binary(void)
{
   step = "foreign binary";
   new_cache_dir();
   VkPipeline p;
   struct hk_api_shader *shader = begin_one(INTERRUPTED, &p);
   struct blob blob, again;
   blob_init(&blob);
   blob_init(&again);
   CHECK(shader->vk.ops->serialize(&run.dev->vk, &shader->vk, &blob));
   struct vk_shader *loaded;
   CHECK(load(&blob, blob.size, &loaded) == VK_SUCCESS);
   CHECK(is_fast(container_of(loaded, struct hk_api_shader, vk), true));
   CHECK(loaded->ops->serialize(&run.dev->vk, loaded, &again));
   CHECK(again.size == blob.size && !memcmp(again.data, blob.data, blob.size));
   loaded->ops->destroy(&run.dev->vk, loaded, NULL);
   blob_finish(&again);

   uint8_t *key = memmem(blob.data, blob.size, shader->tier1_cache_key,
                         sizeof(shader->tier1_cache_key));
   CHECK(key);
   const size_t key_offset = key - blob.data;
   end_one(p);

   begin_run(NORMAL, NULL, 0);
   for (size_t size = key_offset; size < blob.size;
        size += MAX2((blob.size - size) / 3, 1)) {
      CHECK(load(&blob, size, &loaded) != VK_SUCCESS && !loaded);
   }

   /* The compile inputs follow the key: the size of the NIR, a byte of bits,
    * the flags and the robustness. One that is not valid is not used. */
   const size_t robustness =
      align(align(key_offset + sizeof(cache_key), 4) + 5, 4) + 4;
   static const size_t bools[] = {
      offsetof(struct vk_pipeline_robustness_state, null_uniform_buffer_descriptor),
      offsetof(struct vk_pipeline_robustness_state, null_storage_buffer_descriptor),
      offsetof(struct vk_pipeline_robustness_state, shader_64bit_indexing),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bools); i++) {
      uint8_t *byte = &blob.data[robustness + bools[i]];
      const uint8_t old = *byte;
      CHECK(old <= 1);
      *byte = 0x80;
      CHECK(load(&blob, blob.size, &loaded) == VK_SUCCESS);
      CHECK(is_fast(container_of(loaded, struct hk_api_shader, vk), false));
      loaded->ops->destroy(&run.dev->vk, loaded, NULL);
      *byte = old;
   }

   key[0] ^= 1;
   CHECK(load(&blob, blob.size, &loaded) == VK_SUCCESS);
   finish_background();
   shader = container_of(loaded, struct hk_api_shader, vk);
   CHECK(is_fast(shader, true) && !app_compiles && !other_compiles);
   size_t stored;
   CHECK(!disk_cache_get(run.dev->vk.physical->disk_cache, key, &stored));
   loaded->ops->destroy(&run.dev->vk, loaded, NULL);
   end_run();
   blob_finish(&blob);
}

/* A HOT shader preempts cold shaders occupying every reopt.queue worker,
 * compiles to Tier 1 first, and leaves the preempted cold shaders unpoisoned
 * so they resume and reach Tier 1 afterwards. */
static void
hot_shader_preempts_cold(void)
{
   step = "hot shader preempts cold";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);

   const unsigned workers = run.dev->reopt.queue.num_threads;
   CHECK(workers >= 1 && workers + 1 < NUM_SEEDS);
   VkPipeline cold[8], hot;
   CHECK(workers <= ARRAY_SIZE(cold));

   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, workers);
   p_atomic_set(&hold_until_abort, true);

   for (unsigned i = 0; i < workers; i++)
      CHECK(create_compute(i, (struct how){0}, &cold[i]) == VK_SUCCESS);

   const int64_t wait_enter = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < workers &&
          os_time_get_nano() < wait_enter)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == workers);

   CHECK(create_compute(workers, (struct how){0}, &hot) == VK_SUCCESS);
   /* A single direct dispatch contributes weight 4 (WARM) and must not
    * preempt running compiles; a second direct dispatch reaches
    * HK_REOPT_HOT_USES (8) and triggers preemption. */
   struct hk_api_shader *hot_t0 = tier0_of(dispatched(hot));
   CHECK(is_fast(hot_t0, true));
   CHECK(p_atomic_read(&run.dev->reopt.hot_new_pending) == 0);
   os_time_sleep(50000);
   CHECK(p_atomic_read(&hold_abort_preempted) == 0);
   CHECK(is_fast(hot_t0, true));

   (void)dispatched(hot);

   const int64_t wait_hot = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (!is_recovered(hot_t0) && os_time_get_nano() < wait_hot)
      os_time_sleep(1000);
   CHECK(is_recovered(hot_t0));
   CHECK(p_atomic_read(&hold_abort_preempted) >= 1);
   CHECK(has_code(dispatched(hot), reference[workers]));

   p_atomic_set(&hold_until_abort, false);
   finish_background();
   for (unsigned i = 0; i < workers; i++) {
      CHECK(is_recovered(compute_shader(cold[i])));
      CHECK(has_code(dispatched(cold[i]), reference[i]));
      destroy(cold[i]);
   }
   destroy(hot);
   end_run();
}

/* A HOT recovered shader is promoted onto dev->reopt.queue and compiles to
 * Tier 1 even when every recover_queue worker is wedged on cold backlogs. */
static void
hot_recovered_uses_reopt_pool(void)
{
   step = "hot recovered uses reopt pool";
   new_cache_dir();

   /* First interrupted run populates Tier 0 entries in the disk cache. */
   begin_run(INTERRUPTED, NULL, 0);
   const unsigned rec_workers = run.dev->reopt.recover_queue.num_threads;
   CHECK(rec_workers >= 1 && rec_workers + 1 < NUM_SEEDS);
   VkPipeline seed_p[8];
   CHECK(rec_workers + 1 <= ARRAY_SIZE(seed_p));
   for (unsigned i = 0; i <= rec_workers; i++) {
      CHECK(create_compute(i, (struct how){0}, &seed_p[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(seed_p[i]), true));
      destroy(seed_p[i]);
   }
   end_run();

   /* Second run wedges every recover_queue thread on cold recovered shaders,
    * then heats up another recovered shader so it promotes to reopt.queue. */
   begin_run(NORMAL, NULL, 0);
   p_atomic_set(&hold_hard_entered, 0);
   p_atomic_set(&hold_hard_slots, rec_workers);
   p_atomic_set(&hold_hard, true);

   for (unsigned i = 0; i < rec_workers; i++)
      CHECK(create_compute(i, (struct how){0}, &seed_p[i]) == VK_SUCCESS);

   const int64_t wait_wedge = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_hard_entered) < rec_workers &&
          os_time_get_nano() < wait_wedge)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_hard_entered) == rec_workers);

   VkPipeline hot_rec;
   CHECK(create_compute(rec_workers, (struct how){0}, &hot_rec) == VK_SUCCESS);
   /* A single direct dispatch leaves the recovered shader WARM behind the
    * wedged recover_queue workers; a second direct dispatch reaches
    * HK_REOPT_HOT_USES (8) and promotes it onto dev->reopt.queue. */
   struct hk_api_shader *hot_t0 = tier0_of(dispatched(hot_rec));
   CHECK(is_fast(hot_t0, true));
   CHECK(p_atomic_read(&run.dev->reopt.hot_recover_pending) == 0);
   os_time_sleep(50000);
   CHECK(is_fast(hot_t0, true));

   (void)dispatched(hot_rec);

   const int64_t wait_hot = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (!is_recovered(hot_t0) && os_time_get_nano() < wait_hot)
      os_time_sleep(1000);
   CHECK(is_recovered(hot_t0));
   CHECK(has_code(dispatched(hot_rec), reference[rec_workers]));

   p_atomic_set(&hold_hard, false);
   finish_background();
   for (unsigned i = 0; i < rec_workers; i++) {
      CHECK(is_recovered(compute_shader(seed_p[i])));
      CHECK(has_code(dispatched(seed_p[i]), reference[i]));
      destroy(seed_p[i]);
   }
   destroy(hot_rec);
   end_run();
}

/* A recovered shader that turns HOT between cooperative abort and requeue
 * must be promoted onto dev->reopt.queue on requeue; otherwise later uses
 * return early on in_hot_count_atomic and leave it stuck behind wedged
 * recover_queue workers even while reopt.queue workers are free. */
static void
hot_recovered_requeue_promotes_to_reopt(void)
{
   step = "hot recovered requeue promotes to reopt";
   new_cache_dir();

   /* Populate Tier 0 entries for recovered shaders: seed 0 = victim, seed 1 =
    * higher-priority trigger, seeds 2..rec_max = extra recover wedgers. */
   begin_run(INTERRUPTED, NULL, 0);
   const unsigned rec_max = run.dev->reopt.recover_queue.max_threads;
   const unsigned reopt_max = run.dev->reopt.queue.max_threads;
   CHECK(rec_max >= 1 && reopt_max >= 1);
   CHECK(rec_max + 1 + reopt_max <= NUM_SEEDS);
   VkPipeline seed_p[8];
   CHECK(rec_max + 1 <= ARRAY_SIZE(seed_p));
   for (unsigned i = 0; i <= rec_max; i++) {
      CHECK(create_compute(i, (struct how){0}, &seed_p[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(seed_p[i]), true));
      destroy(seed_p[i]);
   }
   end_run();

   begin_run(NORMAL, NULL, 0);
   util_queue_adjust_num_threads(&run.dev->reopt.queue, reopt_max);
   util_queue_adjust_num_threads(&run.dev->reopt.recover_queue, rec_max);
   CHECK(run.dev->reopt.queue.num_threads == reopt_max);
   CHECK(run.dev->reopt.recover_queue.num_threads == rec_max);

   /* 1. Wedge all reopt.queue workers on new shaders so they cannot steal
    *    `trigger` before it preempts `victim` and occupies recover_queue,
    *    and wedge any extra recover_queue workers (>1). */
   VkPipeline new_hold[8], rec_hold[8];
   CHECK(reopt_max <= ARRAY_SIZE(new_hold));
   CHECK(rec_max <= ARRAY_SIZE(rec_hold));

   p_atomic_set(&hold_hard_entered, 0);
   p_atomic_set(&hold_hard_slots, reopt_max);
   p_atomic_set(&hold_hard, true);
   for (unsigned i = 0; i < reopt_max; i++) {
      CHECK(create_compute(rec_max + 1 + i, (struct how){0}, &new_hold[i]) ==
            VK_SUCCESS);
   }
   const int64_t wait_reopt = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_hard_entered) < reopt_max &&
          os_time_get_nano() < wait_reopt)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_hard_entered) == reopt_max);

   p_atomic_set(&hold_rec_hard_entered, 0);
   p_atomic_set(&hold_rec_hard_slots, rec_max - 1);
   p_atomic_set(&hold_rec_hard, true);
   for (unsigned i = 0; i + 1 < rec_max; i++)
      CHECK(create_compute(2 + i, (struct how){0}, &rec_hold[i]) == VK_SUCCESS);
   const int64_t wait_rec_extra = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_rec_hard_entered) < rec_max - 1 &&
          os_time_get_nano() < wait_rec_extra)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_rec_hard_entered) == rec_max - 1);

   /* 2. Start `victim` (seed 0) on the single remaining recover_queue worker,
    *    armed to park right after cooperative abort before requeuing. */
   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);
   p_atomic_set(&hold_after_abort, true);
   p_atomic_set(&hold_until_abort, true);

   VkPipeline victim;
   CHECK(create_compute(0, (struct how){0}, &victim) == VK_SUCCESS);
   const int64_t wait_victim = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_victim)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   /* 3. Enqueue `trigger` (seed 1) and heat it to use_count 16 (HOT) so it
    *    preempts `victim` and strictly outranks `victim` (use_count 8) when
    *    the recover worker pops next. */
   VkPipeline trigger;
   CHECK(create_compute(1, (struct how){0}, &trigger) == VK_SUCCESS);
   struct hk_api_shader *trigger_t0 = tier0_of(dispatched(trigger));
   CHECK(is_fast(trigger_t0, true));
   for (unsigned i = 0; i < 3; i++)
      (void)dispatched(trigger);

   const int64_t wait_abort = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_preempted) < 1 &&
          os_time_get_nano() < wait_abort)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_preempted) == 1);

   /* 4. While `victim` is parked between abort and requeue (queued_atomic==0),
    *    dispatch it twice so it turns HOT (use_count 8). Arm one more
    *    hold_rec_hard slot so the recover worker wedges on `trigger` right
    *    after requeuing `victim`, then let `victim` finish aborting. */
   struct hk_api_shader *victim_t0 = tier0_of(dispatched(victim));
   CHECK(is_fast(victim_t0, true));
   (void)dispatched(victim);

   p_atomic_set(&hold_rec_hard_slots, 1);
   p_atomic_set(&hold_after_abort, false);

   const int64_t wait_trigger = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_rec_hard_entered) < rec_max &&
          os_time_get_nano() < wait_trigger)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_rec_hard_entered) == rec_max);
   CHECK(is_fast(victim_t0, true));

   /* 5. Every recover_queue worker is wedged. Dispatch `victim` again (later
    *    uses early-out on in_hot_count_atomic if requeue failed to promote),
    *    then release reopt.queue so it finishes `new_hold` and compiles
    *    the promoted `victim`. */
   (void)dispatched(victim);
   p_atomic_set(&hold_hard, false);

   const int64_t wait_promoted = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (!is_recovered(victim_t0) && os_time_get_nano() < wait_promoted)
      os_time_sleep(1000);
   CHECK(is_recovered(victim_t0));
   CHECK(has_code(dispatched(victim), reference[0]));

   /* 6. Unwedge recover_queue and verify all remaining jobs complete. */
   p_atomic_set(&hold_rec_hard, false);
   p_atomic_set(&hold_until_abort, false);
   finish_background();
   CHECK(is_recovered(trigger_t0));
   CHECK(has_code(dispatched(trigger), reference[1]));
   for (unsigned i = 0; i + 1 < rec_max; i++) {
      CHECK(is_recovered(compute_shader(rec_hold[i])));
      CHECK(has_code(dispatched(rec_hold[i]), reference[2 + i]));
      destroy(rec_hold[i]);
   }
   for (unsigned i = 0; i < reopt_max; i++) {
      CHECK(is_recovered(compute_shader(new_hold[i])));
      CHECK(has_code(dispatched(new_hold[i]), reference[rec_max + 1 + i]));
      destroy(new_hold[i]);
   }
   destroy(trigger);
   destroy(victim);
   end_run();
}

/* Destroying a shader object or device whose Tier 1 compile is in flight aborts
 * the worker promptly and does not poison the disk cache with a refusal entry. */
static void
cancel_aborts_inflight(void)
{
   step = "cancel aborts inflight";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);

   /* 1. Direct shader destruction (VkShaderEXT has no pipeline-cache ref). */
   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);
   p_atomic_set(&hold_until_abort, true);

   const VkShaderCreateInfoEXT cs_obj_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize = sizeof(hk_tier1_recovery_comp),
      .pCode = hk_tier1_recovery_comp,
      .pName = "main",
      .pushConstantRangeCount = 1,
      .pPushConstantRanges =
         &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, 8},
      .pSpecializationInfo = SPEC(0),
   };
   VkShaderEXT obj;
   CHECK(PROC(CreateShadersEXT)(run.device, 1, &cs_obj_info, NULL, &obj) ==
         VK_SUCCESS);
   const int64_t wait_obj = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_obj)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   PROC(DestroyShaderEXT)(run.device, obj, NULL);
   finish_background();
   CHECK(p_atomic_read(&hold_abort_preempted) == 1);
   CHECK(p_atomic_read(&run.dev->reopt.pending_jobs) == 0);

   /* 2. Device teardown while a cached pipeline's Tier 1 compile is in flight. */
   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);

   VkPipeline p;
   CHECK(create_compute(0, (struct how){0}, &p) == VK_SUCCESS);
   const int64_t wait_pipe = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_pipe)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   destroy(p);
   end_run();
   CHECK(p_atomic_read(&hold_abort_preempted) == 1);
   p_atomic_set(&hold_until_abort, false);

   /* A subsequent run still recovers Tier 1 cleanly (no refusal persisted). */
   struct hk_api_shader *shader = begin_one(NORMAL, &p);
   CHECK(is_recovered(shader) && has_code(dispatched(p), reference[0]));
   end_one(p);
}

/* Multiple shaders/pipelines sharing the same Tier 1 cache key deduplicate to
 * one background compile, fan out the Tier 1 twin to all live followers, and
 * survive cancelling either a follower or the leader. */
static void
dedup_identical_shaders_compile_once(void)
{
   step = "dedup identical shaders";
   new_cache_dir();

   /* 1. Cold creation: N identical VkShaderEXT fragment shaders enqueue 1
    *    leader job in pending_jobs and compile Tier 1 once for all N. */
   enum { N = 6 };
   VkShaderEXT objs[N];
   begin_run(NORMAL, NULL, 0);
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   for (unsigned i = 0; i < N; i++) {
      objs[i] = create_object(VK_SHADER_CODE_TYPE_SPIRV_EXT,
                              hk_tier1_recovery_frag,
                              sizeof(hk_tier1_recovery_frag), FS_SEED + 50);
      CHECK(is_fast(object_shader(objs[i]), true));
   }
   CHECK(p_atomic_read(&run.dev->reopt.pending_jobs) == 1);

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);
   finish_background();

   /* Baseline: compiling 1 fragment shader runs at most 2 agx_compile calls
    * (main + optional first-fan/static-tests); N=6 deduplicated must stay well
    * below 2*N and recover every object. */
   CHECK(other_compiles >= 1 && other_compiles <= 2);
   CHECK(p_atomic_read(&run.dev->reopt.pending_jobs) == 0);
   for (unsigned i = 0; i < N; i++) {
      CHECK(is_recovered(object_shader(objs[i])));
      PROC(DestroyShaderEXT)(run.device, objs[i], NULL);
   }
   end_run();

   /* 2. Warm recovery dedup + leader/follower cancellation: capture a Tier 0
    *    compute blob, then deserialize N copies simultaneously in a fresh run. */
   new_cache_dir();
   VkPipeline p;
   struct hk_api_shader *orig = begin_one(INTERRUPTED, &p);
   struct blob t0_blob;
   blob_init(&t0_blob);
   CHECK(orig->vk.ops->serialize(&run.dev->vk, &orig->vk, &t0_blob));
   end_one(p);

   begin_run(NORMAL, NULL, 0);
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   struct vk_shader *copies[N] = {0};
   for (unsigned i = 0; i < N; i++) {
      CHECK(load(&t0_blob, t0_blob.size, &copies[i]) == VK_SUCCESS);
      CHECK(is_fast(container_of(copies[i], struct hk_api_shader, vk), true));
   }
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 1);

   /* Cancel one follower and the original leader while paused; surviving
    * followers must promote a new leader, preserve the reserved job slot, and
    * still compile exactly once. */
   copies[1]->ops->destroy(&run.dev->vk, copies[1], NULL);
   copies[1] = NULL;
   copies[0]->ops->destroy(&run.dev->vk, copies[0], NULL);
   copies[0] = NULL;
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 1);

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);
   finish_background();

   CHECK(other_compiles == 1);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   for (unsigned i = 2; i < N; i++) {
      struct hk_api_shader *s =
         container_of(copies[i], struct hk_api_shader, vk);
      CHECK(is_recovered(s));
      struct hk_api_shader *twin = p_atomic_read(&s->tier1_twin);
      CHECK(twin && has_code(twin, reference[0]));
      copies[i]->ops->destroy(&run.dev->vk, copies[i], NULL);
   }
   end_run();

   /* 3. Warm restart hits Tier 1 directly from disk cache with 0 worker work. */
   begin_run(NORMAL, NULL, 0);
   for (unsigned i = 0; i < N; i++) {
      struct vk_shader *warm = NULL;
      CHECK(load(&t0_blob, t0_blob.size, &warm) == VK_SUCCESS);
      struct hk_api_shader *s = container_of(warm, struct hk_api_shader, vk);
      CHECK(!s->is_tier0 && !s->tier1_reopt && has_code(s, reference[0]));
      warm->ops->destroy(&run.dev->vk, warm, NULL);
   }
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   end_run();
   blob_finish(&t0_blob);
}

/* While the application is actively submitting frames, never-bound COLD
 * recovered shaders stay deferred (0 background CPU) instead of grinding
 * recover_queue, while any recovered shader actually bound compiles promptly
 * (including when woken via a deduplicated follower) and persists to disk. */
static void
active_rendering_defers_cold_recovery(void)
{
   step = "active rendering defers cold recovery";
   enum { COUNT = 6 };
   VkPipeline p[COUNT];
   VkPipeline gfx;
   new_cache_dir();

   /* 1. Interrupted run leaves Tier 0 entries without Tier 1 on disk. */
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < COUNT; i++) {
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
      destroy(p[i]);
   }
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   destroy(gfx);
   end_run();

   /* 2. Warm run with active frame submissions: loading cached Tier 0 shaders
    *    defers COLD recovery (0 compiles), then binding one compiles ONLY it. */
   begin_run(NORMAL, NULL, 0);
   start_rendering();
   for (unsigned i = 0; i < COUNT; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == COUNT + 1);

   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == COUNT + 1);

   /* Dispatch only p[2]: it leaves recover_cold_pending -> recover_used_pending
    * and compiles to Tier 1 while the remaining 6 unused shaders stay idle. */
   struct hk_api_shader *used = tier0_of(dispatched(p[2]));
   CHECK(is_fast(used, true));
   finish_background();
   CHECK(other_compiles == 1);
   CHECK(is_recovered(used) && has_code(dispatched(p[2]), reference[2]));
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == COUNT);

   for (unsigned i = 0; i < COUNT; i++)
      destroy(p[i]);
   destroy(gfx);
   end_run();

   /* 3. Verify cooperative active-render yield on an in-flight COLD recover
    *    compile (seed 0 is still un-recovered on disk!). */
   begin_run(NORMAL, NULL, 0);
   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);
   p_atomic_set(&hold_until_abort, true);

   CHECK(create_compute(0, (struct how){0}, &p[0]) == VK_SUCCESS);
   const int64_t wait_cold = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_cold)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   start_rendering();
   finish_background();
   CHECK(p_atomic_read(&hold_abort_preempted) == 1);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 1);
   p_atomic_set(&hold_until_abort, false);
   destroy(p[0]);
   end_run();

   /* 4. Next warm run: seed 2 (used in step 2) hits Tier 1 directly from disk
    *    cache with 0 compiles, while never-used seed 1 stays deferred. */
   begin_run(NORMAL, NULL, 0);
   start_rendering();
   CHECK(create_compute(2, (struct how){0}, &p[2]) == VK_SUCCESS);
   struct hk_api_shader *warm2 = compute_shader(p[2]);
   CHECK(!warm2->is_tier0 && !warm2->tier1_reopt &&
         has_code(warm2, reference[2]));
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   destroy(p[2]);
   end_run();

   /* 5. Using a deduplicated follower wakes its deferred COLD leader and
    *    delivers Tier 1 to both leader and follower with 1 compile. */
   new_cache_dir();
   VkPipeline orig_p;
   struct hk_api_shader *orig_s = begin_one(INTERRUPTED, &orig_p);
   struct blob t0_blob;
   blob_init(&t0_blob);
   CHECK(orig_s->vk.ops->serialize(&run.dev->vk, &orig_s->vk, &t0_blob));
   end_one(orig_p);

   begin_run(NORMAL, NULL, 0);
   start_rendering();
   struct vk_shader *leader_vk = NULL, *follower_vk = NULL;
   CHECK(load(&t0_blob, t0_blob.size, &leader_vk) == VK_SUCCESS);
   CHECK(load(&t0_blob, t0_blob.size, &follower_vk) == VK_SUCCESS);
   struct hk_api_shader *leader_s =
      container_of(leader_vk, struct hk_api_shader, vk);
   struct hk_api_shader *follower_s =
      container_of(follower_vk, struct hk_api_shader, vk);
   finish_background();
   CHECK(!other_compiles && is_fast(leader_s, true) &&
         is_fast(follower_s, true));

   hk_tier1_reopt_note_use(run.dev, follower_s->tier1_reopt,
                           HK_REOPT_USE_WEIGHT_DIRECT);
   finish_background();
   CHECK(other_compiles == 1);
   CHECK(is_recovered(leader_s) && is_recovered(follower_s));
   CHECK(has_code(p_atomic_read(&leader_s->tier1_twin), reference[0]));
   CHECK(has_code(p_atomic_read(&follower_s->tier1_twin), reference[0]));
   follower_vk->ops->destroy(&run.dev->vk, follower_vk, NULL);
   leader_vk->ops->destroy(&run.dev->vk, leader_vk, NULL);
   end_run();
   blob_finish(&t0_blob);
}

/* Synchronous Tier 1 compute fallback when pending_jobs is full populates the
 * disk cache so later runs hit Tier 1 directly without recompiling. */
static void
sync_compute_fallback_populates_cache(void)
{
   step = "sync compute fallback populates cache";
   enum { FILL = 2 };
   new_cache_dir();
   VkPipeline fill[FILL];

   const VkShaderCreateInfoEXT cs_obj_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize = sizeof(hk_tier1_recovery_comp),
      .pCode = hk_tier1_recovery_comp,
      .pName = "main",
      .pushConstantRangeCount = 1,
      .pPushConstantRanges =
         &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, 8},
      .pSpecializationInfo = SPEC(FILL),
   };

   begin_run(INTERRUPTED, NULL, 0);
   run.dev->reopt.max_jobs = FILL;
   for (unsigned i = 0; i < FILL; i++) {
      CHECK(create_compute(i, (struct how){0}, &fill[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(fill[i]), true));
   }
   /* Queue is full: VkShaderEXT (which bypasses vk_pipeline_cache) compiles
    * Tier 1 synchronously and stores it into the Tier 1 disk cache. */
   VkShaderEXT overflow_obj;
   CHECK(PROC(CreateShadersEXT)(run.device, 1, &cs_obj_info, NULL,
                                &overflow_obj) == VK_SUCCESS);
   struct hk_api_shader *ov = object_shader(overflow_obj);
   CHECK(!ov->is_tier0 && !ov->tier1_reopt &&
         has_code(ov, reference[FILL]));
   PROC(DestroyShaderEXT)(run.device, overflow_obj, NULL);
   for (unsigned i = 0; i < FILL; i++)
      destroy(fill[i]);
   /* hk_DestroyDevice() flushes disk_cache_wait_for_idle(). */
   end_run();

   /* A second run creating the same VkShaderEXT (even when pending_jobs is
    * full again!) must hit hk_tier1_variant_load() with 0 compiles. */
   begin_run(INTERRUPTED, NULL, 0);
   run.dev->reopt.max_jobs = FILL;
   for (unsigned i = 0; i < FILL; i++) {
      CHECK(create_compute(i, (struct how){0}, &fill[i]) == VK_SUCCESS);
   }
   app_compiles = 0;
   other_compiles = 0;
   VkShaderEXT warm_obj;
   CHECK(PROC(CreateShadersEXT)(run.device, 1, &cs_obj_info, NULL,
                                &warm_obj) == VK_SUCCESS);
   struct hk_api_shader *loaded = object_shader(warm_obj);
   CHECK(!loaded->is_tier0 && !loaded->tier1_reopt &&
         has_code(loaded, reference[FILL]));
   CHECK(!app_compiles && !other_compiles);
   PROC(DestroyShaderEXT)(run.device, warm_obj, NULL);
   for (unsigned i = 0; i < FILL; i++)
      destroy(fill[i]);
   end_run();
}

/* Unused deferred COLD recovery jobs occupying the full job-count or RAM
 * budget during active rendering must never strand drawn shaders in Tier 0:
 * drawing an initially-refused shader or an evicted COLD shader evicts waiting
 * unused COLD jobs as needed and recovers all drawn shaders to Tier 1. */
static void
budget_evicts_cold_for_drawn_shaders(void)
{
   step = "budget evicts cold for drawn shaders";
   enum { TOTAL = 16, CAP = 4 };
   CHECK(TOTAL <= NUM_SEEDS);
   VkPipeline p[TOTAL];
   VkPipeline gfx;
   new_cache_dir();

   /* 1. Interrupted run populates TOTAL compute shaders + 1 graphics shader in
    *    Tier 0 without Tier 1 entries on disk. */
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < TOTAL; i++) {
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
      destroy(p[i]);
   }
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   destroy(gfx);
   end_run();

   /* 2. Job-count budget (max_jobs = CAP) filled by unused COLD shaders during
    *    active rendering: drawn shaders loaded after the cap (10..14) AND
    *    evicted COLD shaders later drawn (0, 1) all recover to Tier 1, while
    *    never-drawn shaders remain deferred with zero wasted compiles. */
   begin_run(NORMAL, NULL, 0);
   run.dev->reopt.max_jobs = CAP;
   start_rendering();
   for (unsigned i = 0; i < TOTAL; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == CAP);

   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == CAP);

   /* Pause workers and dispatch CAP + 1 overflowed shaders in a single burst:
    * the first CAP (10..13) must evict all CAP initially queued COLD jobs
    * (0..3) while the (CAP+1)-th (14) must NOT evict any already-used job and
    * stays deferred until a slot frees. */
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   for (unsigned i = 10; i < 15; i++) {
      (void)dispatched(p[i]);
   }
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == CAP);

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);

   finish_background();
   for (unsigned i = 10; i < 14; i++) {
      struct hk_api_shader *t0 = tier0_of(dispatched(p[i]));
      CHECK(is_recovered(t0) && has_code(dispatched(p[i]), reference[i]));
   }
   CHECK(other_compiles == 4);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   /* Now draw shader 14 (which was deferred while all CAP slots were held by
    * used jobs): it must recover cleanly now that slots are free. */
   (void)dispatched(p[14]);
   finish_background();
   CHECK(other_compiles == 5);
   CHECK(is_recovered(tier0_of(dispatched(p[14]))) &&
         has_code(dispatched(p[14]), reference[14]));
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   /* Now draw two shaders (0 and 1) that were originally in
    * recover_cold_pending and got evicted above: both must also recover. */
   for (unsigned i = 0; i < 2; i++) {
      (void)dispatched(p[i]);
      finish_background();
      struct hk_api_shader *t0 = tier0_of(dispatched(p[i]));
      CHECK(is_recovered(t0) && has_code(dispatched(p[i]), reference[i]));
   }
   CHECK(other_compiles == 7);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   for (unsigned i = 0; i < TOTAL; i++)
      destroy(p[i]);
   end_run();

   /* 3. Subsequent active-rendering run with the same tight cap: all 7
    *    previously drawn shaders hit Tier 1 directly from disk (0 compiles),
    *    while another never-drawn shader (15) recovers cleanly when drawn. */
   begin_run(NORMAL, NULL, 0);
   run.dev->reopt.max_jobs = CAP;
   start_rendering();
   for (unsigned i = 0; i < TOTAL; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   for (unsigned i = 0; i < 2; i++) {
      struct hk_api_shader *s = compute_shader(p[i]);
      CHECK(!s->is_tier0 && !s->tier1_reopt && has_code(s, reference[i]));
   }
   for (unsigned i = 10; i < 15; i++) {
      struct hk_api_shader *s = compute_shader(p[i]);
      CHECK(!s->is_tier0 && !s->tier1_reopt && has_code(s, reference[i]));
   }
   CHECK(!app_compiles && !other_compiles);

   (void)dispatched(p[15]);
   finish_background();
   CHECK(other_compiles == 1);
   CHECK(is_recovered(tier0_of(dispatched(p[15]))) &&
         has_code(dispatched(p[15]), reference[15]));
   for (unsigned i = 0; i < TOTAL; i++)
      destroy(p[i]);
   end_run();

   /* 4. RAM-byte budget (max_bytes) filled by unused COLD shaders during
    *    active rendering (including the graphics shader bind path). */
   new_cache_dir();
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < 12; i++) {
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
      destroy(p[i]);
   }
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   destroy(gfx);
   end_run();

   begin_run(NORMAL, NULL, 0);
   start_rendering();
   CHECK(create_compute(0, (struct how){0}, &p[0]) == VK_SUCCESS);
   const uint64_t cs_bytes = p_atomic_read(&run.dev->reopt.recover_bytes);
   CHECK(cs_bytes > 0);
   /* Cap max_bytes to fit only 2 compute shaders so the rest overflow. */
   run.dev->reopt.max_bytes = cs_bytes * 2 + cs_bytes / 2;
   for (unsigned i = 1; i < 12; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 2);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) <=
         run.dev->reopt.max_bytes);

   /* Pause workers while dispatching 2 overflowed shaders (9, 10) so both
    * initially queued COLD jobs (0, 1) are evicted under the byte cap, then
    * unpause and also recover 11, evicted shader 0, and the overflowed
    * graphics pipeline. */
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);
   (void)dispatched(p[9]);
   (void)dispatched(p[10]);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 2);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) <=
         run.dev->reopt.max_bytes);
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);

   finish_background();
   for (unsigned idx = 9; idx <= 10; idx++) {
      CHECK(is_recovered(tier0_of(dispatched(p[idx]))) &&
            has_code(dispatched(p[idx]), reference[idx]));
   }
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   const unsigned drawn_cs[] = {11, 0};
   for (unsigned k = 0; k < ARRAY_SIZE(drawn_cs); k++) {
      const unsigned idx = drawn_cs[k];
      (void)dispatched(p[idx]);
      finish_background();
      CHECK(is_recovered(tier0_of(dispatched(p[idx]))) &&
            has_code(dispatched(p[idx]), reference[idx]));
   }
   CHECK(other_compiles == 4);

   struct hk_api_shader *fs_t0 = fragment_shader(gfx);
   finish_background();
   CHECK(is_recovered(fs_t0));
   CHECK(has_code(p_atomic_read(&fs_t0->tier1_twin), reference_fs));
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   for (unsigned i = 0; i < 12; i++)
      destroy(p[i]);
   destroy(gfx);
   end_run();

   /* 5. Evicting a COLD leader that has attached dedup followers (also testing
    *    zero-budget follower attachment when max_jobs is already full): drawing
    *    one evicted follower re-activates and compiles it to Tier 1, while
    *    destroying another evicted follower without use tears down cleanly
    *    with zero leaked budget. */
   new_cache_dir();
   VkPipeline orig_p;
   struct hk_api_shader *orig_s = begin_one(INTERRUPTED, &orig_p);
   struct blob t0_blob;
   blob_init(&t0_blob);
   CHECK(orig_s->vk.ops->serialize(&run.dev->vk, &orig_s->vk, &t0_blob));
   CHECK(create_compute(1, (struct how){0}, &p[1]) == VK_SUCCESS);
   destroy(p[1]);
   end_one(orig_p);

   begin_run(NORMAL, NULL, 0);
   run.dev->reopt.max_jobs = 1;
   start_rendering();
   /* Load leader (seed 0) filling max_jobs=1, then two identical followers
    * (seed 0) that attach via zero-budget dedup, plus overflow_p (seed 1). */
   struct vk_shader *leader_vk = NULL, *fa_vk = NULL, *fb_vk = NULL;
   VkPipeline overflow_p;
   CHECK(load(&t0_blob, t0_blob.size, &leader_vk) == VK_SUCCESS);
   CHECK(load(&t0_blob, t0_blob.size, &fa_vk) == VK_SUCCESS);
   CHECK(load(&t0_blob, t0_blob.size, &fb_vk) == VK_SUCCESS);
   CHECK(create_compute(1, (struct how){0}, &overflow_p) == VK_SUCCESS);
   struct hk_api_shader *leader_s =
      container_of(leader_vk, struct hk_api_shader, vk);
   struct hk_api_shader *fa_s = container_of(fa_vk, struct hk_api_shader, vk);
   struct hk_api_shader *fb_s = container_of(fb_vk, struct hk_api_shader, vk);
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 1);
   CHECK(is_fast(leader_s, true) && is_fast(fa_s, true) &&
         is_fast(fb_s, true));

   /* Dispatching overflow_p evicts leader_s and detaches fa_s / fb_s. */
   (void)dispatched(overflow_p);
   finish_background();
   CHECK(other_compiles == 1);
   CHECK(is_recovered(tier0_of(dispatched(overflow_p))) &&
         has_code(dispatched(overflow_p), reference[1]));
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   /* Destroy evicted fb_s without ever using it, then use fa_s. */
   fb_vk->ops->destroy(&run.dev->vk, fb_vk, NULL);
   hk_tier1_reopt_note_shader_use(run.dev, fa_s, HK_REOPT_USE_WEIGHT_DIRECT);
   finish_background();
   CHECK(other_compiles == 2);
   CHECK(is_recovered(fa_s));
   CHECK(has_code(p_atomic_read(&fa_s->tier1_twin), reference[0]));
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);

   fa_vk->ops->destroy(&run.dev->vk, fa_vk, NULL);
   leader_vk->ops->destroy(&run.dev->vk, leader_vk, NULL);
   destroy(overflow_p);
   end_run();
   blob_finish(&t0_blob);
}

/* Once frame submissions go idle (>= HK_REOPT_ACTIVE_RENDER_WINDOW_NS),
 * deferred COLD recovery jobs resume and drain cleanly without requiring any
 * new shader load or bind/dispatch (both for load-time deferred jobs and for
 * in-flight COLD jobs that yielded when rendering started). */
static void
idle_resumes_cold_recovery(void)
{
   step = "idle resumes cold recovery";
   enum { COUNT = 6 };
   VkPipeline p[COUNT];
   VkPipeline gfx;
   new_cache_dir();

   /* 1. Interrupted run leaves Tier 0 entries without Tier 1 on disk. */
   begin_run(INTERRUPTED, NULL, 0);
   for (unsigned i = 0; i < COUNT; i++) {
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
      destroy(p[i]);
   }
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   destroy(gfx);
   end_run();

   /* 2. Load while rendering is active (0 compiles), then go idle without
    *    adding or binding any shader: all COUNT + 1 COLD jobs must resume
    *    and finish once the active-render window expires. */
   begin_run(NORMAL, NULL, 0);
   start_rendering();
   for (unsigned i = 0; i < COUNT; i++)
      CHECK(create_compute(i, (struct how){0}, &p[i]) == VK_SUCCESS);
   CHECK(create_graphics((struct how){0}, &gfx) == VK_SUCCESS);
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == COUNT + 1);

   stop_rendering();
   const int64_t deadline = os_time_get_nano() + 30 * INT64_C(1000000000);
   while (p_atomic_read(&run.dev->reopt.recover_jobs) > 0 &&
          os_time_get_nano() < deadline)
      os_time_sleep(10000);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   CHECK(p_atomic_read(&run.dev->reopt.recover_bytes) == 0);
   finish_background();

   CHECK(other_compiles >= COUNT + 1);
   for (unsigned i = 0; i < COUNT; i++) {
      CHECK(is_recovered(compute_shader(p[i])));
      CHECK(has_code(dispatched(p[i]), reference[i]));
      destroy(p[i]);
   }
   CHECK(is_recovered(fragment_shader(gfx)));
   CHECK(has_code(fragment_shader(gfx)->tier1_twin, reference_fs));
   destroy(gfx);
   end_run();

   /* 3. An in-flight COLD recovery compile cooperatively yielded by active
    *    rendering must also resume automatically once rendering goes idle. */
   new_cache_dir();
   begin_run(INTERRUPTED, NULL, 0);
   CHECK(create_compute(0, (struct how){0}, &p[0]) == VK_SUCCESS);
   destroy(p[0]);
   end_run();

   begin_run(NORMAL, NULL, 0);
   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);
   p_atomic_set(&hold_until_abort, true);

   CHECK(create_compute(0, (struct how){0}, &p[0]) == VK_SUCCESS);
   const int64_t wait_enter = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_enter)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   start_rendering();
   finish_background();
   CHECK(p_atomic_read(&hold_abort_preempted) == 1);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 1);
   p_atomic_set(&hold_until_abort, false);

   /* Stop submitting and do not touch p[0] until idle resume completes it. */
   stop_rendering();
   const int64_t yield_deadline = os_time_get_nano() + 30 * INT64_C(1000000000);
   while (p_atomic_read(&run.dev->reopt.recover_jobs) > 0 &&
          os_time_get_nano() < yield_deadline)
      os_time_sleep(10000);
   CHECK(p_atomic_read(&run.dev->reopt.recover_jobs) == 0);
   finish_background();
   CHECK(is_recovered(compute_shader(p[0])));
   CHECK(has_code(dispatched(p[0]), reference[0]));
   destroy(p[0]);
   end_run();

   /* 4. Subsequent run hits Tier 1 directly from disk cache with 0 compiles. */
   begin_run(NORMAL, NULL, 0);
   CHECK(create_compute(0, (struct how){0}, &p[0]) == VK_SUCCESS);
   struct hk_api_shader *warm = compute_shader(p[0]);
   CHECK(!warm->is_tier0 && !warm->tier1_reopt && has_code(warm, reference[0]));
   finish_background();
   CHECK(!app_compiles && !other_compiles);
   destroy(p[0]);
   end_run();
}

/* Promoted HOT recovered shaders must use at most one reopt.queue worker at a
 * time so a burst of active recovered shaders cannot saturate every reopt
 * worker alongside recover_queue, while still draining sequentially through
 * that single slot without losing wakeups. */
static void
hot_recovered_reopt_concurrency_capped(void)
{
   step = "hot recovered reopt concurrency capped";
   new_cache_dir();

   begin_run(INTERRUPTED, NULL, 0);
   const unsigned rec_max = run.dev->reopt.recover_queue.max_threads;
   const unsigned reopt_max = run.dev->reopt.queue.max_threads;
   CHECK(rec_max >= 1 && reopt_max >= 1);
   CHECK(rec_max + 2 <= NUM_SEEDS);
   VkPipeline seed_p[8];
   CHECK(rec_max + 2 <= ARRAY_SIZE(seed_p));
   for (unsigned i = 0; i < rec_max + 2; i++) {
      CHECK(create_compute(i, (struct how){0}, &seed_p[i]) == VK_SUCCESS);
      CHECK(is_fast(compute_shader(seed_p[i]), true));
      destroy(seed_p[i]);
   }
   end_run();

   begin_run(NORMAL, NULL, 0);
   util_queue_adjust_num_threads(&run.dev->reopt.queue, reopt_max);
   util_queue_adjust_num_threads(&run.dev->reopt.recover_queue, rec_max);

   /* Wedge every recover_queue worker on cold recovered shaders. */
   p_atomic_set(&hold_hard_entered, 0);
   p_atomic_set(&hold_hard_slots, rec_max);
   p_atomic_set(&hold_hard, true);
   for (unsigned i = 0; i < rec_max; i++)
      CHECK(create_compute(i, (struct how){0}, &seed_p[i]) == VK_SUCCESS);

   const int64_t wait_wedge = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_hard_entered) < rec_max &&
          os_time_get_nano() < wait_wedge)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_hard_entered) == rec_max);

   /* Park any promoted recovered job that enters reopt.queue. */
   p_atomic_set(&hold_rec_hard_entered, 0);
   p_atomic_set(&hold_rec_hard_slots, 2);
   p_atomic_set(&hold_rec_hard, true);

   VkPipeline hot0, hot1;
   CHECK(create_compute(rec_max, (struct how){0}, &hot0) == VK_SUCCESS);
   CHECK(create_compute(rec_max + 1, (struct how){0}, &hot1) == VK_SUCCESS);
   struct hk_api_shader *t0_0 = tier0_of(dispatched(hot0));
   struct hk_api_shader *t0_1 = tier0_of(dispatched(hot1));
   (void)dispatched(hot0);
   (void)dispatched(hot1);

   const int64_t wait_one = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_rec_hard_entered) < 1 &&
          os_time_get_nano() < wait_one)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_rec_hard_entered) == 1);

   /* Even with multiple reopt.queue workers available, only one promoted
    * recovered job may occupy reopt.queue concurrently. */
   os_time_sleep(50000);
   CHECK(p_atomic_read(&hold_rec_hard_entered) == 1);
   CHECK(p_atomic_read(&run.dev->reopt.promoted_recover_active) == 1);

   /* Releasing the single slot must drain BOTH HOT recovered shaders even
    * while recover_queue remains wedged. */
   p_atomic_set(&hold_rec_hard, false);
   const int64_t wait_both = os_time_get_nano() + 10 * INT64_C(1000000000);
   while ((!is_recovered(t0_0) || !is_recovered(t0_1)) &&
          os_time_get_nano() < wait_both)
      os_time_sleep(1000);
   CHECK(is_recovered(t0_0) && is_recovered(t0_1));
   CHECK(has_code(dispatched(hot0), reference[rec_max]));
   CHECK(has_code(dispatched(hot1), reference[rec_max + 1]));

   p_atomic_set(&hold_hard, false);
   finish_background();
   for (unsigned i = 0; i < rec_max; i++) {
      CHECK(is_recovered(compute_shader(seed_p[i])));
      destroy(seed_p[i]);
   }
   destroy(hot0);
   destroy(hot1);
   end_run();
}

/* A compile that was already HOT when dispatched must not self-preempt if
 * use_epoch advances past HK_REOPT_RECENT_WINDOW while it is compiling. */
static void
started_hot_not_aborted_when_epoch_advances(void)
{
   step = "started hot not aborted when epoch advances";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);

   /* Pause workers so seed 0 reaches HOT before a worker pops it. */
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   VkPipeline hot0, hot1;
   CHECK(create_compute(0, (struct how){0}, &hot0) == VK_SUCCESS);
   struct hk_api_shader *t0_0 = tier0_of(dispatched(hot0));
   (void)dispatched(hot0);
   CHECK(is_fast(t0_0, true));

   p_atomic_set(&hold_abort_entered, 0);
   p_atomic_set(&hold_abort_preempted, 0);
   p_atomic_set(&hold_abort_slots, 1);
   p_atomic_set(&hold_until_abort, true);

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);

   const int64_t wait_enter = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_abort_entered) < 1 &&
          os_time_get_nano() < wait_enter)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_abort_entered) == 1);

   /* Advance use_epoch past HK_REOPT_RECENT_WINDOW and make another shader
    * HOT; the in-flight started_hot compile must NOT abort. */
   __atomic_add_fetch(&run.dev->reopt.use_epoch, HK_REOPT_RECENT_WINDOW + 100u,
                      __ATOMIC_RELAXED);
   CHECK(create_compute(1, (struct how){0}, &hot1) == VK_SUCCESS);
   (void)dispatched(hot1);
   (void)dispatched(hot1);

   os_time_sleep(50000);
   CHECK(p_atomic_read(&hold_abort_preempted) == 0);

   p_atomic_set(&hold_until_abort, false);
   finish_background();
   CHECK(is_recovered(t0_0));
   CHECK(has_code(dispatched(hot0), reference[0]));
   CHECK(has_code(dispatched(hot1), reference[1]));
   destroy(hot0);
   destroy(hot1);
   end_run();
}

struct bg_waiter_ctx {
   struct hk_device *dev;
   enum hk_bg_compile_prio prio;
   uint32_t cancel;
   uint32_t acquired;
   uint32_t release;
   uint32_t returned;
};

static bool
bg_waiter_cancel(void *arg)
{
   struct bg_waiter_ctx *ctx = arg;
   return __atomic_load_n(&ctx->cancel, __ATOMIC_ACQUIRE) != 0;
}

static int
bg_waiter_thread(void *arg)
{
   struct bg_waiter_ctx *ctx = arg;
   bool (*cancel_fn)(void *) =
      ctx->prio > HK_BG_COMPILE_PRIO_LOW ? bg_waiter_cancel : NULL;
   if (!hk_device_bg_compile_acquire(ctx->dev, ctx->prio, cancel_fn, ctx)) {
      __atomic_store_n(&ctx->returned, 1, __ATOMIC_RELEASE);
      return 0;
   }
   __atomic_store_n(&ctx->acquired, 1, __ATOMIC_RELEASE);
   while (!__atomic_load_n(&ctx->release, __ATOMIC_ACQUIRE))
      os_time_sleep(1000);
   hk_device_bg_compile_release(ctx->dev);
   __atomic_store_n(&ctx->returned, 1, __ATOMIC_RELEASE);
   return 0;
}

/* During active 3D rendering (< 500 ms since submit), reopt.queue,
 * recover_queue, and fs_mono share a single active_limit=1 budget with
 * HIGH priority ahead of NORMAL/LOW, then automatically resume parallel
 * idle_limit compilation once rendering goes idle. Also verifies that Tier-0
 * fragment shaders skip capturing g17p_mono_nir while Tier-1 twins keep it. */
static void
bg_compile_active_render_cap_and_idle_resume(void)
{
   step = "bg compile active render cap and idle resume";
   new_cache_dir();

   /* Seed 2 recovered shaders in an interrupted run. */
   begin_run(INTERRUPTED, NULL, 0);
   VkPipeline seed0, seed1;
   CHECK(create_compute(0, (struct how){0}, &seed0) == VK_SUCCESS);
   CHECK(create_compute(1, (struct how){0}, &seed1) == VK_SUCCESS);
   CHECK(is_fast(compute_shader(seed0), true));
   CHECK(is_fast(compute_shader(seed1), true));
   destroy(seed0);
   destroy(seed1);
   end_run();

   begin_run(NORMAL, NULL, 0);
   CHECK(run.dev->bg_compile.initialized);
   CHECK(run.dev->bg_compile.active_limit == 1);
   CHECK(run.dev->bg_compile.idle_limit >= 2);
   util_queue_adjust_num_threads(&run.dev->reopt.queue,
                                 run.dev->reopt.queue.max_threads);
   util_queue_adjust_num_threads(&run.dev->reopt.recover_queue,
                                 run.dev->reopt.recover_queue.max_threads);

   /* Tier-0 fragment shaders do not capture pre-optimized inline-blend NIR,
    * avoiding throwaway fs_mono compiles before Tier 1 supersedes them. */
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   VkPipeline gfx_p;
   CHECK(create_graphics((struct how){0}, &gfx_p) == VK_SUCCESS);
   struct hk_api_shader *fs_t0 = fragment_shader(gfx_p);
   CHECK(is_fast(fs_t0, true));
   CHECK(fs_t0->variants[0].g17p_mono_nir == NULL);

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);

   finish_background();
   CHECK(is_recovered(fs_t0));
   struct hk_api_shader *fs_t1 = p_atomic_read(&fs_t0->tier1_twin);
   CHECK(fs_t1 != NULL);
   if (agx_chip_agx3_path(run.dev->dev.chip) &&
       (agx_get_fs_structure_flags() & AGX_FS_STRUCTURE_INLINE_BLEND))
      CHECK(fs_t1->variants[0].g17p_mono_nir != NULL);
   destroy(gfx_p);

   /* Simulate active 3D rendering and queue simultaneous recover + new jobs. */
   __atomic_store_n(&run.dev->bg_compile.last_submit_ns,
                    (uint64_t)os_time_get_nano(), __ATOMIC_RELAXED);

   p_atomic_set(&hold_hard_entered, 0);
   p_atomic_set(&hold_hard_slots, 4);
   p_atomic_set(&hold_hard, true);

   VkPipeline rec0, rec1, new0, new1;
   CHECK(create_compute(0, (struct how){0}, &rec0) == VK_SUCCESS);
   CHECK(create_compute(1, (struct how){0}, &rec1) == VK_SUCCESS);
   CHECK(create_compute(2, (struct how){0}, &new0) == VK_SUCCESS);
   CHECK(create_compute(3, (struct how){0}, &new1) == VK_SUCCESS);

   const int64_t wait_one = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_hard_entered) < 1 &&
          os_time_get_nano() < wait_one)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&hold_hard_entered) == 1);

   /* Keep active-render timestamp fresh; no second worker across reopt or
    * recover may enter while active_limit == 1. */
   for (unsigned i = 0; i < 4; ++i) {
      __atomic_store_n(&run.dev->bg_compile.last_submit_ns,
                       (uint64_t)os_time_get_nano(), __ATOMIC_RELAXED);
      os_time_sleep(20000);
   }
   CHECK(p_atomic_read(&hold_hard_entered) == 1);
   CHECK(__atomic_load_n(&run.dev->bg_compile.active, __ATOMIC_RELAXED) == 1);

   /* Park a HIGH-priority waiter (fs_mono / HOT) while active_limit == 1;
    * it must wait until the active slot releases, then jump ahead of LOW/NORMAL
    * waiters when released. */
   struct bg_waiter_ctx high = {
      .dev = run.dev,
      .prio = HK_BG_COMPILE_PRIO_HIGH,
   };
   thrd_t high_thr;
   CHECK(thrd_create(&high_thr, bg_waiter_thread, &high) == thrd_success);
   const int64_t wait_park = os_time_get_nano() + 5 * INT64_C(1000000000);
   while (__atomic_load_n(&run.dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
             0 &&
          os_time_get_nano() < wait_park)
      os_time_sleep(1000);
   CHECK(__atomic_load_n(&run.dev->bg_compile.high_waiters, __ATOMIC_RELAXED) ==
         1);
   CHECK(__atomic_load_n(&high.acquired, __ATOMIC_ACQUIRE) == 0);

   /* Release the single active worker; HIGH waiter must acquire next while
    * remaining LOW/NORMAL workers stay blocked behind it. */
   __atomic_store_n(&run.dev->bg_compile.last_submit_ns,
                    (uint64_t)os_time_get_nano(), __ATOMIC_RELAXED);
   p_atomic_set(&hold_hard_slots, 3);
   p_atomic_set(&hold_hard, false);
   const int64_t wait_high = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (__atomic_load_n(&high.acquired, __ATOMIC_ACQUIRE) == 0 &&
          os_time_get_nano() < wait_high)
      os_time_sleep(1000);
   CHECK(__atomic_load_n(&high.acquired, __ATOMIC_ACQUIRE) == 1);

   /* Re-arm hold_hard before releasing HIGH waiter, then let rendering go idle
    * (500 ms window expires) without any extra wakeup: parked workers must
    * wake via monotonic timedwait and scale up to >= 2 concurrent compiles. */
   p_atomic_set(&hold_hard_entered, 0);
   p_atomic_set(&hold_hard_slots, 3);
   p_atomic_set(&hold_hard, true);
   const uint64_t now = (uint64_t)os_time_get_nano();
   __atomic_store_n(&run.dev->bg_compile.last_submit_ns,
                    now > (HK_BG_COMPILE_ACTIVE_WINDOW_NS - 80000000ull)
                       ? now - (HK_BG_COMPILE_ACTIVE_WINDOW_NS - 80000000ull)
                       : 1ull,
                    __ATOMIC_RELAXED);
   __atomic_store_n(&high.release, 1, __ATOMIC_RELEASE);
   CHECK(thrd_join(high_thr, NULL) == thrd_success);

   const int64_t wait_idle = os_time_get_nano() + 10 * INT64_C(1000000000);
   while (p_atomic_read(&hold_hard_entered) < 2 &&
          os_time_get_nano() < wait_idle)
      os_time_sleep(5000);
   CHECK(p_atomic_read(&hold_hard_entered) >= 2);

   p_atomic_set(&hold_hard, false);
   finish_background();
   CHECK(has_code(dispatched(rec0), reference[0]));
   CHECK(has_code(dispatched(rec1), reference[1]));
   CHECK(has_code(dispatched(new0), reference[2]));
   CHECK(has_code(dispatched(new1), reference[3]));
   destroy(rec0);
   destroy(rec1);
   destroy(new0);
   destroy(new1);
   end_run();
}

/* A cancelled parked HIGH waiter must broadcast to wake parked lower-priority
 * waiters when idle (unbounded u_cnd_monotonic_wait); otherwise a LOW waiter
 * that already saw higher_waiters > 0 and re-slept would deadlock forever. */
static void
bg_compile_cancelled_high_wakes_low(void)
{
   step = "bg compile cancelled high wakes low";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);

   struct hk_device *dev = run.dev;
   const uint32_t saved_idle_limit = dev->bg_compile.idle_limit;
   mtx_lock(&dev->bg_compile.lock);
   dev->bg_compile.idle_limit = 1;
   __atomic_store_n(&dev->bg_compile.last_submit_ns, 0, __ATOMIC_RELAXED);
   mtx_unlock(&dev->bg_compile.lock);

   /* Hold the single idle slot while parking HIGH then LOW waiters. */
   CHECK(hk_device_bg_compile_acquire(dev, HK_BG_COMPILE_PRIO_LOW, NULL, NULL));

   struct bg_waiter_ctx high = {
      .dev = dev,
      .prio = HK_BG_COMPILE_PRIO_HIGH,
   };
   struct bg_waiter_ctx low = {
      .dev = dev,
      .prio = HK_BG_COMPILE_PRIO_LOW,
   };
   thrd_t high_thr, low_thr;
   CHECK(thrd_create(&high_thr, bg_waiter_thread, &high) == thrd_success);

   const int64_t wait_high_park = os_time_get_nano() + 5 * INT64_C(1000000000);
   for (;;) {
      mtx_lock(&dev->bg_compile.lock);
      const uint32_t hw = dev->bg_compile.waiters[HK_BG_COMPILE_PRIO_HIGH];
      mtx_unlock(&dev->bg_compile.lock);
      if (hw == 1)
         break;
      CHECK(os_time_get_nano() < wait_high_park);
      os_time_sleep(1000);
   }

   CHECK(thrd_create(&low_thr, bg_waiter_thread, &low) == thrd_success);
   const int64_t wait_low_park = os_time_get_nano() + 5 * INT64_C(1000000000);
   for (;;) {
      mtx_lock(&dev->bg_compile.lock);
      const uint32_t lw = dev->bg_compile.waiters[HK_BG_COMPILE_PRIO_LOW];
      mtx_unlock(&dev->bg_compile.lock);
      if (lw == 1)
         break;
      CHECK(os_time_get_nano() < wait_low_park);
      os_time_sleep(1000);
   }

   /* Replicate the post-race state directly: active drops to 0 while LOW is
    * already asleep in u_cnd_monotonic_wait(), then wake only HIGH via signal
    * so LOW can wake strictly via HIGH's cancellation broadcast. */
   mtx_lock(&dev->bg_compile.lock);
   assert(dev->bg_compile.active == 1);
   __atomic_sub_fetch(&dev->bg_compile.active, 1, __ATOMIC_RELAXED);
   __atomic_store_n(&high.cancel, 1, __ATOMIC_RELEASE);
   const int64_t wait_high_exit = os_time_get_nano() + 5 * INT64_C(1000000000);
   while (dev->bg_compile.waiters[HK_BG_COMPILE_PRIO_HIGH] > 0) {
      CHECK(os_time_get_nano() < wait_high_exit);
      u_cnd_monotonic_signal(&dev->bg_compile.cnd);
      mtx_unlock(&dev->bg_compile.lock);
      os_time_sleep(10000);
      mtx_lock(&dev->bg_compile.lock);
   }
   mtx_unlock(&dev->bg_compile.lock);

   CHECK(thrd_join(high_thr, NULL) == thrd_success);
   CHECK(__atomic_load_n(&high.acquired, __ATOMIC_ACQUIRE) == 0);
   CHECK(__atomic_load_n(&high.returned, __ATOMIC_ACQUIRE) == 1);

   const int64_t wait_low_acq = os_time_get_nano() + 5 * INT64_C(1000000000);
   while (__atomic_load_n(&low.acquired, __ATOMIC_ACQUIRE) == 0 &&
          os_time_get_nano() < wait_low_acq)
      os_time_sleep(1000);
   CHECK(__atomic_load_n(&low.acquired, __ATOMIC_ACQUIRE) == 1);

   __atomic_store_n(&low.release, 1, __ATOMIC_RELEASE);
   CHECK(thrd_join(low_thr, NULL) == thrd_success);
   CHECK(__atomic_load_n(&low.returned, __ATOMIC_ACQUIRE) == 1);

   mtx_lock(&dev->bg_compile.lock);
   dev->bg_compile.idle_limit = saved_idle_limit;
   mtx_unlock(&dev->bg_compile.lock);

   end_run();
}

/* Large dynamic-sample-count GPL fragment shaders (state == NULL with discard)
 * must take Tier-0 fast compile for their 1x variant, publish a Tier-1 twin
 * with an independent cloned sample_source for lazy MSAA builds, and round-trip
 * through shader binary serialize/deserialize (both cold background recovery
 * and warm disk-cache upgrade). */
static void
sample_variants_gpl_tier0_reopt(void)
{
   step = "sample_variants GPL Tier-0 + reopt";
   new_cache_dir();
   begin_run(INTERRUPTED, NULL, 0);
   if (!agx_chip_agx3_path(run.dev->dev.chip)) {
      end_run();
      return;
   }

   const nir_shader_compiler_options *nir_opts = hk_get_nir_options(
      run.dev->vk.physical, MESA_SHADER_FRAGMENT, &vk_robustness_disabled);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, nir_opts, "gpl_sample_variants_tier0");
   b.shader->info.internal = false;
   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in0");
   in->data.location = VARYING_SLOT_VAR0;
   in->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out0");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *val = nir_load_var(&b, in);
   for (unsigned k = 0; k < 280; ++k) {
      val = nir_ffma(&b, val, nir_imm_float(&b, 1.0001f + k * 0.0001f),
                     nir_imm_float(&b, 0.001f * k));
   }
   nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, val, 0), 0.0f));
   nir_store_var(&b, out, val, 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *fs = NULL;
   p_atomic_set(&app_compiles, 0);
   p_atomic_set(&app_full_compiles, 0);
   CHECK(hk_compile_shader(run.dev, &info, NULL, &run.dev->vk.enabled_features,
                           &run.dev->vk.alloc, &fs) == VK_SUCCESS);
   CHECK(fs != NULL);
   CHECK(fs->g17p_sample_variants >= 3);
   CHECK(fs->sample_source != NULL);
   CHECK(hk_fs_sample_variant_ready(fs, 0));
   CHECK(!hk_fs_sample_variant_ready(fs, 2));
   CHECK(is_fast(fs, true));
   CHECK(fs->vk.variable_binary_size);
   CHECK(p_atomic_read(&app_compiles) > 0);
   CHECK(p_atomic_read(&app_full_compiles) == 0);

   struct blob tier0_blob;
   blob_init(&tier0_blob);
   CHECK(fs->vk.ops->serialize(&run.dev->vk, &fs->vk, &tier0_blob));
   CHECK(!tier0_blob.out_of_memory);
   hk_api_shader_destroy(&run.dev->vk, &fs->vk, &run.dev->vk.alloc);
   end_run();

   /* Cold deserialize recovers Tier-1 twin in background and clones
    * sample_source cleanly so lazy 4x MSAA builds work on the twin. */
   step = "sample_variants GPL Tier-0 cold recovery";
   begin_run(NORMAL, NULL, 0);
   const uint32_t ver = hk_shader_binary_version(run.dev->dev.chip);
   struct blob_reader r1;
   blob_reader_init(&r1, tier0_blob.data, tier0_blob.size);
   struct vk_shader *vk_rec = NULL;
   p_atomic_set(&app_compiles, 0);
   p_atomic_set(&other_compiles, 0);
   CHECK(hk_device_shader_ops.deserialize(&run.dev->vk, &r1, ver,
                                          &run.dev->vk.alloc, &vk_rec) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&app_compiles) == 0);
   struct hk_api_shader *rec = container_of(vk_rec, struct hk_api_shader, vk);
   CHECK(rec->g17p_sample_variants >= 3 && rec->sample_source != NULL);
   CHECK(hk_fs_sample_variant_ready(rec, 0));

   finish_background();
   CHECK(is_recovered(rec));
   CHECK(p_atomic_read(&other_compiles) > 0);
   struct hk_api_shader *twin = p_atomic_read(&rec->tier1_twin);
   CHECK(twin != NULL && twin->g17p_sample_variants == rec->g17p_sample_variants);
   CHECK(twin->sample_source != NULL && twin->sample_source != rec->sample_source);
   CHECK(hk_fs_sample_variant_ready(twin, 0));
   CHECK(!hk_fs_sample_variant_ready(twin, 2));

   CHECK(hk_fs_build_sample_variant(run.dev, twin, 4) == VK_SUCCESS);
   CHECK(hk_fs_sample_variant_ready(twin, 2));
   CHECK(!hk_fs_sample_variant_ready(rec, 2));
   hk_api_shader_destroy(&run.dev->vk, &rec->vk, &run.dev->vk.alloc);

   /* Warm deserialize upgrades variants[0] directly from disk cache without
    * compiling, and keeps sample_source intact for lazy 4x MSAA builds. */
   step = "sample_variants GPL Tier-0 warm upgrade";
   disk_cache_wait_for_idle(run.dev->vk.physical->disk_cache);
   struct blob_reader r2;
   blob_reader_init(&r2, tier0_blob.data, tier0_blob.size);
   struct vk_shader *vk_warm = NULL;
   p_atomic_set(&app_compiles, 0);
   CHECK(hk_device_shader_ops.deserialize(&run.dev->vk, &r2, ver,
                                          &run.dev->vk.alloc, &vk_warm) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&app_compiles) == 0);
   struct hk_api_shader *warm = container_of(vk_warm, struct hk_api_shader, vk);
   CHECK(!warm->is_tier0 && !warm->tier1_reopt);
   CHECK(warm->g17p_sample_variants >= 3 && warm->sample_source != NULL);
   CHECK(hk_fs_sample_variant_ready(warm, 0));
   CHECK(hk_fs_build_sample_variant(run.dev, warm, 4) == VK_SUCCESS);
   CHECK(hk_fs_sample_variant_ready(warm, 2));
   hk_api_shader_destroy(&run.dev->vk, &warm->vk, &run.dev->vk.alloc);

   blob_finish(&tier0_blob);
   end_run();
}

/* Large compute shaders with texture loops must take Tier-0 fast compile on
 * all admitted chips (including AGX3C) and upgrade to Tier-1 in the
 * background instead of stalling pipeline creation on synchronous Tier-1. */
static void
agx3c_compute_texture_loop_tier0_reopt(void)
{
   step = "compute texture loop Tier-0 + reopt";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorSetLayout)(run.device, &dsl_info, NULL, &dsl) ==
         VK_SUCCESS);
   struct vk_descriptor_set_layout *vk_dsl =
      vk_descriptor_set_layout_from_handle(dsl);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "compute_tex_loop_tier0");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex0");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *out_addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                              .base = 0, .range = 12);
   nir_def *trip = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8),
                                          .base = 0, .range = 12);

   nir_variable *var_i =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *var_acc =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_store_var(&b, var_i, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, var_acc, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, var_i);
      nir_push_if(&b, nir_uge(&b, i, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *fi = nir_u2f32(&b, i);
      nir_def *fx = nir_u2f32(&b, nir_channel(&b, gid, 0));
      nir_def *uv0 = nir_vec2(&b, fx, fi);
      nir_def *uv1 = nir_vec2(&b, nir_fadd_imm(&b, fx, 0.5f), fi);

      nir_tex_instr *t0 = nir_tex_instr_create(b.shader, 4);
      t0->op = nir_texop_txl;
      t0->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t0->coord_components = 2;
      t0->dest_type = nir_type_float32;
      t0->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      t0->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      t0->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv0);
      t0->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&t0->instr, &t0->def, 4, 32);
      nir_builder_instr_insert(&b, &t0->instr);

      nir_tex_instr *t1 = nir_tex_instr_create(b.shader, 4);
      t1->op = nir_texop_txl;
      t1->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t1->coord_components = 2;
      t1->dest_type = nir_type_float32;
      t1->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      t1->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      t1->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv1);
      t1->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&t1->instr, &t1->def, 4, 32);
      nir_builder_instr_insert(&b, &t1->instr);

      nir_def *acc = nir_fadd(&b, nir_load_var(&b, var_acc),
                              nir_fadd(&b, &t0->def, &t1->def));
      for (unsigned k = 0; k < 280; ++k) {
         acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.0001f + k * 0.0001f),
                        nir_imm_float(&b, 0.001f * k));
      }
      nir_store_var(&b, var_acc, acc, 0xf);
      nir_store_var(&b, var_i, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, var_acc);
   nir_def *dst = nir_iadd(
      &b, out_addr,
      nir_u2u64(&b, nir_imul_imm(&b, nir_channel(&b, gid, 0), 16)));
   nir_store_global(&b, res, dst, .write_mask = 0xf, .align_mul = 16);
   nir_shader_gather_info(b.shader, b.impl);
   CHECK(hk_compute_has_texture_loop(b.shader));

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = b.shader,
      .set_layout_count = 1,
      .set_layouts = &vk_dsl,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *cs = NULL;
   p_atomic_set(&app_compiles, 0);
   p_atomic_set(&app_full_compiles, 0);
   p_atomic_set(&other_compiles, 0);
   CHECK(hk_compile_shader(run.dev, &info, NULL, &run.dev->vk.enabled_features,
                           &run.dev->vk.alloc, &cs) == VK_SUCCESS);
   CHECK(cs != NULL);
   CHECK(cs->is_tier0);
   CHECK(p_atomic_read(&app_compiles) > 0);
   CHECK(p_atomic_read(&app_full_compiles) == 0);

   finish_background();
   CHECK(is_recovered(cs));
   CHECK(p_atomic_read(&other_compiles) > 0);

   hk_api_shader_destroy(&run.dev->vk, &cs->vk, &run.dev->vk.alloc);
   PROC(DestroyDescriptorSetLayout)(run.device, dsl, NULL);
   end_run();
}

/* Verify vk_graphics_pipeline_library_get_state() and the GPL is_gpl_link path
 * in hk_prelink_promoted_graphics_pipeline(): linking 4 GPL libraries merges
 * library states, resolves already-published tier1_twin shaders, and prelinks
 * the Tier-1 fragment epilog on the pipeline-creation thread. */
static void
gpl_link_prelinks_promoted_shaders(void)
{
   step = "gpl link prelinks promoted shaders";
   new_cache_dir();
   begin_run(NORMAL, NULL, 0);
   /* No background compile may finish before the Tier 0 check below. */
   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count++;
   mtx_unlock(&run.dev->reopt.pause_mtx);

   CHECK(vk_graphics_pipeline_library_get_state(NULL) == NULL);

   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState cb_att = {
      .colorWriteMask = 0xf,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cb_att,
   };
   const VkDynamicState dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT,
                                     VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2, .pDynamicStates = dynamic,
   };
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;

   const VkGraphicsPipelineLibraryCreateInfoEXT gpl_vi = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
   };
   VkPipeline lib_vi = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(
            run.device, run.cache, 1,
            &(VkGraphicsPipelineCreateInfo){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
               .pNext = &gpl_vi,
               .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
               .pVertexInputState = &vi,
               .pInputAssemblyState = &ia,
               .layout = run.layout,
            },
            NULL, &lib_vi) == VK_SUCCESS);

   const VkGraphicsPipelineLibraryCreateInfoEXT gpl_pre = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   const VkPipelineShaderStageCreateInfo vs_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .module = run.vs,
      .pName = "main",
   };
   VkPipeline lib_pre = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(
            run.device, run.cache, 1,
            &(VkGraphicsPipelineCreateInfo){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
               .pNext = &gpl_pre,
               .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
               .stageCount = 1,
               .pStages = &vs_stage,
               .pViewportState = &vp,
               .pRasterizationState = &rs,
               .pDynamicState = &dyn,
               .layout = run.layout,
            },
            NULL, &lib_pre) == VK_SUCCESS);

   const VkGraphicsPipelineLibraryCreateInfoEXT gpl_fs = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
   };
   const VkPipelineShaderStageCreateInfo fs_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .module = run.fs,
      .pName = "main",
      .pSpecializationInfo = SPEC(FS_SEED),
   };
   VkPipeline lib_fs = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(
            run.device, run.cache, 1,
            &(VkGraphicsPipelineCreateInfo){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
               .pNext = &gpl_fs,
               .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
               .stageCount = 1,
               .pStages = &fs_stage,
               .pMultisampleState = &ms,
               .layout = run.layout,
            },
            NULL, &lib_fs) == VK_SUCCESS);

   const VkGraphicsPipelineLibraryCreateInfoEXT gpl_out = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &gpl_out,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
   };
   VkPipeline lib_out = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(
            run.device, run.cache, 1,
            &(VkGraphicsPipelineCreateInfo){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
               .pNext = &rendering,
               .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
               .pMultisampleState = &ms,
               .pColorBlendState = &cb,
               .layout = run.layout,
            },
            NULL, &lib_out) == VK_SUCCESS);

   const struct vk_graphics_pipeline_state *st_vi =
      vk_graphics_pipeline_library_get_state(vk_pipeline_from_handle(lib_vi));
   const struct vk_graphics_pipeline_state *st_pre =
      vk_graphics_pipeline_library_get_state(vk_pipeline_from_handle(lib_pre));
   const struct vk_graphics_pipeline_state *st_fs =
      vk_graphics_pipeline_library_get_state(vk_pipeline_from_handle(lib_fs));
   const struct vk_graphics_pipeline_state *st_out =
      vk_graphics_pipeline_library_get_state(vk_pipeline_from_handle(lib_out));
   CHECK(st_vi && st_vi->vi && st_vi->ia);
   CHECK(st_pre && st_pre->rs);
   CHECK(st_fs && st_fs->ms);
   CHECK(st_out && st_out->rp && st_out->cb && st_out->ms);

   struct vk_shader *vk_vs =
      vk_pipeline_get_shader(vk_pipeline_from_handle(lib_pre),
                             MESA_SHADER_VERTEX);
   struct vk_shader *vk_fs =
      vk_pipeline_get_shader(vk_pipeline_from_handle(lib_fs),
                             MESA_SHADER_FRAGMENT);
   CHECK(vk_vs && vk_fs);
   struct hk_api_shader *vs_t0 = container_of(vk_vs, struct hk_api_shader, vk);
   struct hk_api_shader *fs_t0 = container_of(vk_fs, struct hk_api_shader, vk);
   CHECK(is_fast(fs_t0, true));

   mtx_lock(&run.dev->reopt.pause_mtx);
   run.dev->reopt.pause_count--;
   cnd_broadcast(&run.dev->reopt.pause_cnd);
   mtx_unlock(&run.dev->reopt.pause_mtx);
   finish_background();
   CHECK(is_recovered(fs_t0));
   struct hk_api_shader *fs_t1 = p_atomic_read(&fs_t0->tier1_twin);
   CHECK(fs_t1 != NULL);
   CHECK(fs_t1->variants[0].linked.ht == NULL);

   /* Clear prelink_pending so only is_gpl_link drives prelinking below. */
   p_atomic_set(&vs_t0->prelink_pending, 0);
   p_atomic_set(&fs_t0->prelink_pending, 0);

   const VkPipeline libs[] = {lib_vi, lib_pre, lib_fs, lib_out};
   const VkPipelineLibraryCreateInfoKHR link_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = ARRAY_SIZE(libs),
      .pLibraries = libs,
   };
   VkPipeline linked = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(
            run.device, run.cache, 1,
            &(VkGraphicsPipelineCreateInfo){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
               .pNext = &link_info,
               .layout = run.layout,
            },
            NULL, &linked) == VK_SUCCESS);

   CHECK(vk_graphics_pipeline_library_get_state(
            vk_pipeline_from_handle(linked)) == NULL);
   if (agx_chip_agx3_path(run.dev->dev.chip)) {
      CHECK(fs_t1->variants[0].linked.ht != NULL);
      CHECK(_mesa_hash_table_num_entries(fs_t1->variants[0].linked.ht) > 0);
   }

   destroy(linked);
   destroy(lib_out);
   destroy(lib_fs);
   destroy(lib_pre);
   destroy(lib_vi);
   end_run();
}

int
main(void)
{
   app_thread = true;
   setenv("MESA_SHADER_CACHE_DISABLE", "false", 1);

   make_references();
   interrupted_run();
   compile_required_run();
   recovering_run();
   warm_run();
   application_binaries(true);
   application_binaries(false);
   replay();
   robust_pipelines();
   many_shaders();
   cold_load();
   refused(NORMAL);
   refused(REPLAY);
   lost_entry(false);
   lost_entry(true);
   foreign_binary();
   hot_shader_preempts_cold();
   hot_recovered_uses_reopt_pool();
   hot_recovered_requeue_promotes_to_reopt();
   cancel_aborts_inflight();
   dedup_identical_shaders_compile_once();
   active_rendering_defers_cold_recovery();
   budget_evicts_cold_for_drawn_shaders();
   idle_resumes_cold_recovery();
   sync_compute_fallback_populates_cache();
   hot_recovered_reopt_concurrency_capped();
   started_hot_not_aborted_when_epoch_advances();
   bg_compile_active_render_cap_and_idle_resume();
   bg_compile_cancelled_high_wakes_low();
   sample_variants_gpl_tier0_reopt();
   agx3c_compute_texture_loop_tier0_reopt();
   gpl_link_prelinks_promoted_shaders();

   for (unsigned i = 0; i < NUM_SEEDS; i++)
      free(reference[i].data);
   free(reference_fs.data);
   free(app.cache);
   free(app.object);
   free(app.binary);
   remove_cache_dir();
   puts("hk_tier1_recovery passed");
   return 0;
}
