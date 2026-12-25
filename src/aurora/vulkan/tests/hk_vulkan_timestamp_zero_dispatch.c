/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A dispatch with a group count of zero does nothing, also after a timestamp.
 * It used to open a compute stream, which took the pending timestamp as its
 * start stamp, and then launch nothing. The timestamp kept the empty stream in
 * the submission, and M3 and M4 never complete a stream without a launch: the
 * submission hung the compute pipe until the GPU reset.
 *
 * Each case records timestamps around zero-size dispatches and submits them.
 * On hardware the submission must finish and every query must become available
 * with a value no smaller than the one before it. The no-op DRM shim runs
 * nothing, so --shim reads the submit log instead: the recording must submit
 * the same compute commands as it does without its zero-size dispatches, with
 * streams of the same length and the same timestamps.
 *
 * A zero-size dispatch must not leave its base group or its group count to the
 * dispatch after it either. The submit log does not show those: on hardware
 * the shader stores what it reads, and hk_fast_dispatch_desc_rebind checks the
 * recorded root for every chip with the fast dispatch path.
 *
 * Do not run this without --shim on an M3 or M4 whose driver lacks the fix,
 * unless that machine can be reset.
 *
 * Usage: hk-vulkan-timestamp-zero-dispatch [--shim]
 * Exit status 0 = pass, 77 = no timestamps on this device.
 */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define MAX_STAMPS   2
#define MAX_COMMANDS 8
#define MAX_ROWS     15
#define TIMEOUT_NS (5ull * 1000 * 1000 * 1000)

/* glslangValidator -V --target-env vulkan1.0:
 *    #version 450
 *    layout(set = 0, binding = 0) buffer Count { uint count; };
 *    void main() { atomicAdd(count, 1u); }
 */
static const uint32_t count_comp[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000011, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2,
   0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040005, 0x00000007,
   0x6e756f43, 0x00000074, 0x00050006, 0x00000007, 0x00000000, 0x6e756f63,
   0x00000074, 0x00030005, 0x00000009, 0x00000000, 0x00030047, 0x00000007,
   0x00000003, 0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000,
   0x00040047, 0x00000009, 0x00000021, 0x00000000, 0x00040047, 0x00000009,
   0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x0003001e,
   0x00000007, 0x00000006, 0x00040020, 0x00000008, 0x00000002, 0x00000007,
   0x0004003b, 0x00000008, 0x00000009, 0x00000002, 0x00040015, 0x0000000a,
   0x00000020, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000b, 0x00000000,
   0x00040020, 0x0000000c, 0x00000002, 0x00000006, 0x0004002b, 0x00000006,
   0x0000000e, 0x00000001, 0x0004002b, 0x00000006, 0x0000000f, 0x00000000,
   0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x00050041, 0x0000000c, 0x0000000d, 0x00000009, 0x0000000b,
   0x000700ea, 0x00000006, 0x00000010, 0x0000000d, 0x0000000e, 0x0000000f,
   0x0000000e, 0x000100fd, 0x00010038,
};

/* glslangValidator -V --target-env vulkan1.0:
 *    #version 450
 *    layout(push_constant) uniform Push { uint tag; };
 *    layout(set = 0, binding = 0) buffer Output {
 *       uint count;
 *       uvec4 rows[];
 *    };
 *    void main() {
 *       rows[atomicAdd(count, 1u)] =
 *          uvec4(gl_WorkGroupID.x, gl_NumWorkGroups.x, tag, 0u);
 *    }
 */
static const uint32_t ids_comp[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000026, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x0000001a, 0x00060010,
   0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003,
   0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
   0x00040005, 0x00000009, 0x7074754f, 0x00007475, 0x00050006, 0x00000009,
   0x00000000, 0x6e756f63, 0x00000074, 0x00050006, 0x00000009, 0x00000001,
   0x73776f72, 0x00000000, 0x00030005, 0x0000000b, 0x00000000, 0x00060005,
   0x00000016, 0x575f6c67, 0x476b726f, 0x70756f72, 0x00004449, 0x00070005,
   0x0000001a, 0x4e5f6c67, 0x6f576d75, 0x72476b72, 0x7370756f, 0x00000000,
   0x00040005, 0x0000001d, 0x68737550, 0x00000000, 0x00040006, 0x0000001d,
   0x00000000, 0x00676174, 0x00030005, 0x0000001f, 0x00000000, 0x00040047,
   0x00000008, 0x00000006, 0x00000010, 0x00030047, 0x00000009, 0x00000003,
   0x00050048, 0x00000009, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
   0x00000009, 0x00000001, 0x00000023, 0x00000010, 0x00040047, 0x0000000b,
   0x00000021, 0x00000000, 0x00040047, 0x0000000b, 0x00000022, 0x00000000,
   0x00040047, 0x00000016, 0x0000000b, 0x0000001a, 0x00040047, 0x0000001a,
   0x0000000b, 0x00000018, 0x00030047, 0x0000001d, 0x00000002, 0x00050048,
   0x0000001d, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
   0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
   0x00000000, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x0003001d,
   0x00000008, 0x00000007, 0x0004001e, 0x00000009, 0x00000006, 0x00000008,
   0x00040020, 0x0000000a, 0x00000002, 0x00000009, 0x0004003b, 0x0000000a,
   0x0000000b, 0x00000002, 0x00040015, 0x0000000c, 0x00000020, 0x00000001,
   0x0004002b, 0x0000000c, 0x0000000d, 0x00000001, 0x0004002b, 0x0000000c,
   0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000002, 0x00000006,
   0x0004002b, 0x00000006, 0x00000011, 0x00000001, 0x0004002b, 0x00000006,
   0x00000012, 0x00000000, 0x00040017, 0x00000014, 0x00000006, 0x00000003,
   0x00040020, 0x00000015, 0x00000001, 0x00000014, 0x0004003b, 0x00000015,
   0x00000016, 0x00000001, 0x00040020, 0x00000017, 0x00000001, 0x00000006,
   0x0004003b, 0x00000015, 0x0000001a, 0x00000001, 0x0003001e, 0x0000001d,
   0x00000006, 0x00040020, 0x0000001e, 0x00000009, 0x0000001d, 0x0004003b,
   0x0000001e, 0x0000001f, 0x00000009, 0x00040020, 0x00000020, 0x00000009,
   0x00000006, 0x00040020, 0x00000024, 0x00000002, 0x00000007, 0x00050036,
   0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
   0x00050041, 0x0000000f, 0x00000010, 0x0000000b, 0x0000000e, 0x000700ea,
   0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012, 0x00000011,
   0x00050041, 0x00000017, 0x00000018, 0x00000016, 0x00000012, 0x0004003d,
   0x00000006, 0x00000019, 0x00000018, 0x00050041, 0x00000017, 0x0000001b,
   0x0000001a, 0x00000012, 0x0004003d, 0x00000006, 0x0000001c, 0x0000001b,
   0x00050041, 0x00000020, 0x00000021, 0x0000001f, 0x0000000e, 0x0004003d,
   0x00000006, 0x00000022, 0x00000021, 0x00070050, 0x00000007, 0x00000023,
   0x00000019, 0x0000001c, 0x00000022, 0x00000012, 0x00060041, 0x00000024,
   0x00000025, 0x0000000b, 0x0000000d, 0x00000013, 0x0003003e, 0x00000025,
   0x00000023, 0x000100fd, 0x00010038,
};

/* What the shaders store in a descriptor set. */
struct output {
   uint32_t count;
   uint32_t pad[3];
   uint32_t rows[MAX_ROWS][4];
};
#define SET_COUNT 2
static_assert(sizeof(struct output) == 256,
              "a valid storage buffer offset on every device");

/* One recording, run left to right:
 *    T, B     timestamp at the top or the bottom of the pipe
 *    x, y, z  dispatch whose group count is zero in that dimension only
 *    d        dispatch of one group
 *    |        compute-to-compute memory barrier
 *    i, c     bind the pipeline that stores its IDs, or the one that only
 *             counts groups and is bound at the start
 *    2        dispatch of two groups, with the pipeline that stores its IDs
 *    o        dispatch with base group 5 and a group count of zero
 *    p, s     change the push constant or the descriptor set
 */
static const struct {
   const char *ops;
   bool secondary;
} cases[] = {
   {"Td", false},   {"Bx", false},   {"x", false},    {"Tx", false},
   {"Ty", false},   {"Tz", false},   {"Txyz", false}, {"Tx|", false},
   {"T|x", false},  {"d|Tx", false}, {"dBTx", false}, {"TxB", false},
   {"TxT", false},  {"Txd", false},  {"Tx|d", false}, {"Tx", true},
   {"T|x|", true},  {"dx", false},   {"dxd", false},  {"d|xTd", false},
   {"i22op2", false},   {"i22os2", false},   {"i22ops2", false},
   {"i22cxip2", false}, {"i22cxis2", false}, {"i22cxips2", false},
};
#define EMPTY_DISPATCHES "xyzo"

struct submit_log {
   unsigned count;
   struct {
      unsigned long long stream_B;
      bool start_stamp, end_stamp;
   } cmd[MAX_COMMANDS];
};

static struct submit_log
read_submit_log(const char *path)
{
   struct submit_log out;
   memset(&out, 0, sizeof(out));
   FILE *log = fopen(path, "r");
   if (!log) {
      perror(path);
      exit(2);
   }
   char line[512];
   while (fgets(line, sizeof(line), log)) {
      const char *len = strstr(line, " cdm_len=");
      unsigned start, start_offset, end, end_offset;
      if (len) {
         if (out.count == MAX_COMMANDS) {
            fprintf(stderr, "more than %u compute commands\n", MAX_COMMANDS);
            exit(2);
         }
         out.cmd[out.count++].stream_B =
            strtoull(len + strlen(" cdm_len="), NULL, 10);
      } else if (out.count && sscanf(line, " ts start=%u:%u end=%u:%u", &start,
                                     &start_offset, &end, &end_offset) == 4) {
         out.cmd[out.count - 1].start_stamp = start != 0;
         out.cmd[out.count - 1].end_stamp = end != 0;
      }
   }
   fclose(log);
   return out;
}

static void
print_submit_log(const char *name, const struct submit_log *log)
{
   printf("   %s:", name);
   for (unsigned i = 0; i < log->count; ++i)
      printf(" [%llu bytes%s%s]", log->cmd[i].stream_B,
             log->cmd[i].start_stamp ? ", start stamp" : "",
             log->cmd[i].end_stamp ? ", end stamp" : "");
   printf("\n");
}

struct context {
   VkDevice dev;
   VkQueue queue;
   VkCommandPool pool;
   VkFence fence;
   VkPipeline count_pipeline, ids_pipeline;
   VkPipelineLayout layout;
   VkDescriptorSet sets[SET_COUNT];
   VkQueryPool queries;
   const char *log_path; /* NULL on hardware */
};

static unsigned
record(const struct context *vk, VkCommandBuffer cmd, const char *ops)
{
   unsigned stamps = 0, set = 0;
   uint32_t tag = 0;
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->count_pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->layout, 0,
                           1, &vk->sets[set], 0, NULL);
   vkCmdPushConstants(cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(tag), &tag);
   for (; *ops; ++ops) {
      switch (*ops) {
      case 'T':
         vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             vk->queries, stamps++);
         break;
      case 'B':
         vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             vk->queries, stamps++);
         break;
      case 'x':
         vkCmdDispatch(cmd, 0, 1, 1);
         break;
      case 'y':
         vkCmdDispatch(cmd, 1, 0, 1);
         break;
      case 'z':
         vkCmdDispatch(cmd, 1, 1, 0);
         break;
      case 'd':
         vkCmdDispatch(cmd, 1, 1, 1);
         break;
      case 'i':
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                           vk->ids_pipeline);
         break;
      case 'c':
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                           vk->count_pipeline);
         break;
      case '2':
         vkCmdDispatch(cmd, 2, 1, 1);
         break;
      case 'o':
         vkCmdDispatchBase(cmd, 5, 0, 0, 0, 1, 1);
         break;
      case 'p':
         tag++;
         vkCmdPushConstants(cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(tag), &tag);
         break;
      case 's':
         set ^= 1;
         vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 vk->layout, 0, 1, &vk->sets[set], 0, NULL);
         break;
      case '|': {
         const VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
         };
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                              &barrier, 0, NULL, 0, NULL);
         break;
      }
      }
   }
   return stamps;
}

/* Record and submit one case. Returns the number of timestamps written. */
static unsigned
run(const struct context *vk, const char *ops, bool secondary)
{
   vkResetQueryPool(vk->dev, vk->queries, 0, MAX_STAMPS);

   VkCommandBuffer cmd[2];
   for (unsigned level = 0; level < 2; ++level) {
      const VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = vk->pool,
         .level = level ? VK_COMMAND_BUFFER_LEVEL_SECONDARY
                        : VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      CHECK(vkAllocateCommandBuffers(vk->dev, &cbai, &cmd[level]));
   }
   const VkCommandBufferInheritanceInfo inherit = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      .pInheritanceInfo = &inherit,
   };
   unsigned stamps;
   CHECK(vkBeginCommandBuffer(cmd[0], &begin));
   if (secondary) {
      CHECK(vkBeginCommandBuffer(cmd[1], &begin));
      stamps = record(vk, cmd[1], ops);
      CHECK(vkEndCommandBuffer(cmd[1]));
      vkCmdExecuteCommands(cmd[0], 1, &cmd[1]);
   } else {
      stamps = record(vk, cmd[0], ops);
   }
   CHECK(vkEndCommandBuffer(cmd[0]));

   /* The shim appends to the log, and reads the variable at every submission. */
   if (vk->log_path) {
      FILE *log = fopen(vk->log_path, "w");
      if (!log) {
         perror(vk->log_path);
         exit(2);
      }
      fclose(log);
      /* A stream is a flush longer while earlier work may still run. */
      CHECK(vkQueueWaitIdle(vk->queue));
      setenv("ASAHI_SHIM_SUBMIT_LOG", vk->log_path, 1);
   }
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd[0],
   };
   CHECK(vkQueueSubmit(vk->queue, 1, &submit, vk->fence));
   VkResult r = vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, TIMEOUT_NS);
   if (r != VK_SUCCESS) {
      printf("FAIL: the submission did not finish (%d)\n", r);
      exit(1);
   }
   unsetenv("ASAHI_SHIM_SUBMIT_LOG");
   CHECK(vkResetFences(vk->dev, 1, &vk->fence));
   vkFreeCommandBuffers(vk->dev, vk->pool, 2, cmd);
   return stamps;
}

/* Whether only the dispatches of "ops" that are not empty ran, each with its
 * own group IDs, group count, push constant and descriptor set. */
static bool
check_output(const char *ops, const struct output *out)
{
   uint32_t want[SET_COUNT] = {0};
   bool seen[SET_COUNT][MAX_ROWS] = {{false}};
   unsigned set = 0;
   uint32_t tag = 0;
   bool ok = true;
   for (; *ops; ++ops) {
      if (*ops == 'p') {
         tag++;
      } else if (*ops == 's') {
         set ^= 1;
      } else if (*ops == 'd') {
         want[set]++;
      } else if (*ops == '2') {
         want[set] += 2;
         for (uint32_t group = 0; group < 2; ++group) {
            const uint32_t row[4] = {group, 2, tag, 0};
            unsigned i = 0;
            for (; i < MAX_ROWS; ++i) {
               if (!seen[set][i] &&
                   !memcmp(out[set].rows[i], row, sizeof(row)))
                  break;
            }
            if (i < MAX_ROWS) {
               seen[set][i] = true;
            } else {
               printf("no group %u of 2 with push constant %u in set %u ",
                      group, tag, set);
               ok = false;
            }
         }
      }
   }
   for (set = 0; set < SET_COUNT; ++set) {
      if (out[set].count != want[set]) {
         printf("%u groups ran with set %u, not %u ", out[set].count, set,
                want[set]);
         ok = false;
      }
   }
   return ok;
}

static VkPipeline
create_pipeline(VkDevice dev, VkPipelineLayout layout, const uint32_t *code,
                size_t code_size)
{
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code_size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &module));
   const VkComputePipelineCreateInfo cpi = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(
      vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipeline));
   vkDestroyShaderModule(dev, module, NULL);
   return pipeline;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
   char log_path[512] = "";
   if (shim) {
      const char *tmp = getenv("TMPDIR");
      snprintf(log_path, sizeof(log_path), "%s/hk-ts-zero-dispatch-XXXXXX",
               tmp && *tmp ? tmp : "/tmp");
      int fd = mkstemp(log_path);
      if (fd < 0) {
         perror(log_path);
         return 2;
      }
      close(fd);
   }

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-timestamp-zero-dispatch",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   VkQueueFamilyProperties family;
   count = 1;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &count, &family);
   if (!count || !family.timestampValidBits) {
      printf("no timestamps, skipping\n");
      if (shim)
         unlink(log_path);
      vkDestroyInstance(instance, NULL);
      return 77;
   }

   const VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .hostQueryReset = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SET_COUNT * sizeof(struct output),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev, buffer, &reqs);
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & host) != host))
      type++;
   if (type == mem.memoryTypeCount) {
      fprintf(stderr, "no host-coherent memory\n");
      return 2;
   }
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &memory));
   CHECK(vkBindBufferMemory(dev, buffer, memory, 0));
   struct output *output;
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&output));

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &set_layout));
   const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      SET_COUNT};
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = SET_COUNT,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   VkDescriptorSet sets[SET_COUNT];
   for (unsigned i = 0; i < SET_COUNT; ++i) {
      const VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      };
      CHECK(vkAllocateDescriptorSets(dev, &dsai, &sets[i]));
      const VkDescriptorBufferInfo buffer_info = {
         buffer, i * sizeof(struct output), sizeof(struct output)};
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[i],
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &buffer_info,
      };
      vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
   }

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(uint32_t),
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

   const VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = MAX_STAMPS,
   };
   VkQueryPool queries;
   CHECK(vkCreateQueryPool(dev, &qpci, NULL, &queries));
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
   const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(dev, &fci, NULL, &fence));

   const struct context vk = {
      .dev = dev,
      .queue = queue,
      .pool = pool,
      .fence = fence,
      .count_pipeline =
         create_pipeline(dev, layout, count_comp, sizeof(count_comp)),
      .ids_pipeline = create_pipeline(dev, layout, ids_comp, sizeof(ids_comp)),
      .layout = layout,
      .sets = {sets[0], sets[1]},
      .queries = queries,
      .log_path = shim ? log_path : NULL,
   };
   unsigned failed = 0;
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      const char *ops = cases[i].ops;
      const bool secondary = cases[i].secondary;
      printf("%-9s%s ", ops, secondary ? " (secondary)" : "");
      fflush(stdout);

      bool ok = true;
      if (shim) {
         char without[16];
         unsigned length = 0;
         for (const char *op = ops; *op; ++op) {
            if (!strchr(EMPTY_DISPATCHES, *op))
               without[length++] = *op;
         }
         without[length] = '\0';

         struct submit_log want, got;
         run(&vk, without, secondary);
         want = read_submit_log(log_path);
         run(&vk, ops, secondary);
         got = read_submit_log(log_path);
         ok = !memcmp(&want, &got, sizeof(want));
         printf("%s\n", ok ? "ok" : "FAIL");
         if (!ok) {
            print_submit_log("submits", &got);
            print_submit_log("without the zero-size dispatches", &want);
         }
      } else {
         memset(output, 0, SET_COUNT * sizeof(*output));
         const unsigned stamps = run(&vk, ops, secondary);
         ok = check_output(ops, output);
         uint64_t last = 0;
         for (unsigned q = 0; q < stamps; ++q) {
            uint64_t value[2] = {0};
            r = vkGetQueryPoolResults(dev, vk.queries, q, 1, sizeof(value),
                                      value, sizeof(value),
                                      VK_QUERY_RESULT_64_BIT |
                                         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            ok &= r == VK_SUCCESS && value[1] && value[0] && value[0] >= last;
            last = value[0];
            printf("[%u] %llu%s ", q, (unsigned long long)value[0],
                   value[1] ? "" : " (unavailable)");
         }
         printf("%s\n", ok ? "ok" : "FAIL");
      }
      failed += !ok;
   }

   if (shim)
      unlink(log_path);
   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyQueryPool(dev, queries, NULL);
   vkDestroyPipeline(dev, vk.ids_pipeline, NULL);
   vkDestroyPipeline(dev, vk.count_pipeline, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyBuffer(dev, buffer, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "pass");
   return failed ? 1 : 0;
}
