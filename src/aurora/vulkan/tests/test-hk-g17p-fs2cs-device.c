/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * End-to-end drm-shim device tests for M5 tiny blended quad refusal (with
 * compute-sandwich coalescing guard), G17P tiny blended/masked quad fs2cs
 * retention, and G17P / M5 partial clear-rect background folding, submitting
 * every recorded command buffer through vkQueueSubmit2 so the AGX3B stream
 * validator checks every VDM, CDM, and GPU0 Ioto program.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"

#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define CHECK_MSG(cond, fmt, ...)                                              \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s (" fmt ")\n", __FILE__, __LINE__,     \
                 #cond, ##__VA_ARGS__);                                        \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static VkQueue queue;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

/* 6-vertex fullscreen quad (2 triangles) writing v_uv at location 0. */
static const uint32_t quad6_vert_spv[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000033, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x0000001f, 0x0000002a,
   0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
   0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00060005, 0x00000016,
   0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00050005, 0x0000001b,
   0x65646e69, 0x6c626178, 0x00000065, 0x00040005, 0x0000001f, 0x76755f76,
   0x00000000, 0x00060005, 0x00000028, 0x505f6c67, 0x65567265, 0x78657472,
   0x00000000, 0x00060006, 0x00000028, 0x00000000, 0x505f6c67, 0x7469736f,
   0x006e6f69, 0x00070006, 0x00000028, 0x00000001, 0x505f6c67, 0x746e696f,
   0x657a6953, 0x00000000, 0x00070006, 0x00000028, 0x00000002, 0x435f6c67,
   0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000028, 0x00000003,
   0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x0000002a,
   0x00000000, 0x00040047, 0x00000016, 0x0000000b, 0x0000002a, 0x00040047,
   0x0000001f, 0x0000001e, 0x00000000, 0x00030047, 0x00000028, 0x00000002,
   0x00050048, 0x00000028, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
   0x00000028, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000028,
   0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000028, 0x00000003,
   0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007,
   0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a,
   0x0000000b, 0x00000006, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b,
   0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c, 0x00000007,
   0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f,
   0x3f800000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
   0x0005002c, 0x00000007, 0x00000011, 0x0000000f, 0x0000000f, 0x0005002c,
   0x00000007, 0x00000012, 0x0000000d, 0x0000000f, 0x0009002c, 0x0000000c,
   0x00000013, 0x0000000e, 0x00000010, 0x00000011, 0x0000000e, 0x00000011,
   0x00000012, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x00040020,
   0x00000015, 0x00000001, 0x00000014, 0x0004003b, 0x00000015, 0x00000016,
   0x00000001, 0x0004002b, 0x00000014, 0x00000018, 0x00000006, 0x00040020,
   0x0000001a, 0x00000007, 0x0000000c, 0x00040020, 0x0000001e, 0x00000003,
   0x00000007, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000003, 0x0004002b,
   0x00000006, 0x00000021, 0x3f000000, 0x00040017, 0x00000025, 0x00000006,
   0x00000004, 0x0004002b, 0x0000000a, 0x00000026, 0x00000001, 0x0004001c,
   0x00000027, 0x00000006, 0x00000026, 0x0006001e, 0x00000028, 0x00000025,
   0x00000006, 0x00000027, 0x00000027, 0x00040020, 0x00000029, 0x00000003,
   0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000003, 0x0004002b,
   0x00000014, 0x0000002b, 0x00000000, 0x0004002b, 0x00000006, 0x0000002d,
   0x00000000, 0x00040020, 0x00000031, 0x00000003, 0x00000025, 0x00050036,
   0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
   0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003b, 0x0000001a,
   0x0000001b, 0x00000007, 0x0004003d, 0x00000014, 0x00000017, 0x00000016,
   0x0005008b, 0x00000014, 0x00000019, 0x00000017, 0x00000018, 0x0003003e,
   0x0000001b, 0x00000013, 0x00050041, 0x00000008, 0x0000001c, 0x0000001b,
   0x00000019, 0x0004003d, 0x00000007, 0x0000001d, 0x0000001c, 0x0003003e,
   0x00000009, 0x0000001d, 0x0004003d, 0x00000007, 0x00000020, 0x00000009,
   0x0005008e, 0x00000007, 0x00000022, 0x00000020, 0x00000021, 0x00050050,
   0x00000007, 0x00000023, 0x00000021, 0x00000021, 0x00050081, 0x00000007,
   0x00000024, 0x00000022, 0x00000023, 0x0003003e, 0x0000001f, 0x00000024,
   0x0004003d, 0x00000007, 0x0000002c, 0x00000009, 0x00050051, 0x00000006,
   0x0000002e, 0x0000002c, 0x00000000, 0x00050051, 0x00000006, 0x0000002f,
   0x0000002c, 0x00000001, 0x00070050, 0x00000025, 0x00000030, 0x0000002e,
   0x0000002f, 0x0000002d, 0x0000000f, 0x00050041, 0x00000031, 0x00000032,
   0x0000002a, 0x0000002b, 0x0003003e, 0x00000032, 0x00000030, 0x000100fd,
   0x00010038,
};

/* 3-vertex fullscreen triangle writing v_uv at location 0. */
static const uint32_t tri3_vert_spv[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000033, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000015, 0x0000001e, 0x00000029,
   0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
   0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00060005, 0x00000015,
   0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00050005, 0x0000001a,
   0x65646e69, 0x6c626178, 0x00000065, 0x00040005, 0x0000001e, 0x76755f76,
   0x00000000, 0x00060005, 0x00000027, 0x505f6c67, 0x65567265, 0x78657472,
   0x00000000, 0x00060006, 0x00000027, 0x00000000, 0x505f6c67, 0x7469736f,
   0x006e6f69, 0x00070006, 0x00000027, 0x00000001, 0x505f6c67, 0x746e696f,
   0x657a6953, 0x00000000, 0x00070006, 0x00000027, 0x00000002, 0x435f6c67,
   0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000027, 0x00000003,
   0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000029,
   0x00000000, 0x00040047, 0x00000015, 0x0000000b, 0x0000002a, 0x00040047,
   0x0000001e, 0x0000001e, 0x00000000, 0x00030047, 0x00000027, 0x00000002,
   0x00050048, 0x00000027, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
   0x00000027, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000027,
   0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000027, 0x00000003,
   0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007,
   0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a,
   0x0000000b, 0x00000003, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b,
   0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c, 0x00000007,
   0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f,
   0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
   0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c,
   0x0000000c, 0x00000012, 0x0000000e, 0x00000010, 0x00000011, 0x00040015,
   0x00000013, 0x00000020, 0x00000001, 0x00040020, 0x00000014, 0x00000001,
   0x00000013, 0x0004003b, 0x00000014, 0x00000015, 0x00000001, 0x0004002b,
   0x00000013, 0x00000017, 0x00000003, 0x00040020, 0x00000019, 0x00000007,
   0x0000000c, 0x00040020, 0x0000001d, 0x00000003, 0x00000007, 0x0004003b,
   0x0000001d, 0x0000001e, 0x00000003, 0x0004002b, 0x00000006, 0x00000020,
   0x3f000000, 0x00040017, 0x00000024, 0x00000006, 0x00000004, 0x0004002b,
   0x0000000a, 0x00000025, 0x00000001, 0x0004001c, 0x00000026, 0x00000006,
   0x00000025, 0x0006001e, 0x00000027, 0x00000024, 0x00000006, 0x00000026,
   0x00000026, 0x00040020, 0x00000028, 0x00000003, 0x00000027, 0x0004003b,
   0x00000028, 0x00000029, 0x00000003, 0x0004002b, 0x00000013, 0x0000002a,
   0x00000000, 0x0004002b, 0x00000006, 0x0000002c, 0x00000000, 0x0004002b,
   0x00000006, 0x0000002d, 0x3f800000, 0x00040020, 0x00000031, 0x00000003,
   0x00000024, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
   0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007,
   0x0004003b, 0x00000019, 0x0000001a, 0x00000007, 0x0004003d, 0x00000013,
   0x00000016, 0x00000015, 0x0005008b, 0x00000013, 0x00000018, 0x00000016,
   0x00000017, 0x0003003e, 0x0000001a, 0x00000012, 0x00050041, 0x00000008,
   0x0000001b, 0x0000001a, 0x00000018, 0x0004003d, 0x00000007, 0x0000001c,
   0x0000001b, 0x0003003e, 0x00000009, 0x0000001c, 0x0004003d, 0x00000007,
   0x0000001f, 0x00000009, 0x0005008e, 0x00000007, 0x00000021, 0x0000001f,
   0x00000020, 0x00050050, 0x00000007, 0x00000022, 0x00000020, 0x00000020,
   0x00050081, 0x00000007, 0x00000023, 0x00000021, 0x00000022, 0x0003003e,
   0x0000001e, 0x00000023, 0x0004003d, 0x00000007, 0x0000002b, 0x00000009,
   0x00050051, 0x00000006, 0x0000002e, 0x0000002b, 0x00000000, 0x00050051,
   0x00000006, 0x0000002f, 0x0000002b, 0x00000001, 0x00070050, 0x00000024,
   0x00000030, 0x0000002e, 0x0000002f, 0x0000002c, 0x0000002d, 0x00050041,
   0x00000031, 0x00000032, 0x00000029, 0x0000002a, 0x0003003e, 0x00000032,
   0x00000030, 0x000100fd, 0x00010038,
};

/* Fragment shader sampling set=0 binding=0 sampler2D with alpha=0.5. */
static const uint32_t tex_frag_spv[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000023, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000011, 0x00000015, 0x00030010,
   0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x00000063,
   0x00040005, 0x0000000d, 0x65745f75, 0x00000078, 0x00040005, 0x00000011,
   0x76755f76, 0x00000000, 0x00040005, 0x00000015, 0x6f635f6f, 0x00726f6c,
   0x00040047, 0x0000000d, 0x00000021, 0x00000000, 0x00040047, 0x0000000d,
   0x00000022, 0x00000000, 0x00040047, 0x00000011, 0x0000001e, 0x00000000,
   0x00040047, 0x00000015, 0x0000001e, 0x00000000, 0x00020013, 0x00000002,
   0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
   0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
   0x00000007, 0x00000007, 0x00090019, 0x0000000a, 0x00000006, 0x00000001,
   0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b,
   0x0000000b, 0x0000000a, 0x00040020, 0x0000000c, 0x00000000, 0x0000000b,
   0x0004003b, 0x0000000c, 0x0000000d, 0x00000000, 0x00040017, 0x0000000f,
   0x00000006, 0x00000002, 0x00040020, 0x00000010, 0x00000001, 0x0000000f,
   0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x00040020, 0x00000014,
   0x00000003, 0x00000007, 0x0004003b, 0x00000014, 0x00000015, 0x00000003,
   0x00040017, 0x00000016, 0x00000006, 0x00000003, 0x0004002b, 0x00000006,
   0x00000019, 0x3f59999a, 0x0004002b, 0x00000006, 0x0000001b, 0x3d4ccccd,
   0x0006002c, 0x00000016, 0x0000001c, 0x0000001b, 0x0000001b, 0x0000001b,
   0x0004002b, 0x00000006, 0x0000001e, 0x3f000000, 0x00050036, 0x00000002,
   0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b,
   0x00000008, 0x00000009, 0x00000007, 0x0004003d, 0x0000000b, 0x0000000e,
   0x0000000d, 0x0004003d, 0x0000000f, 0x00000012, 0x00000011, 0x00050057,
   0x00000007, 0x00000013, 0x0000000e, 0x00000012, 0x0003003e, 0x00000009,
   0x00000013, 0x0004003d, 0x00000007, 0x00000017, 0x00000009, 0x0008004f,
   0x00000016, 0x00000018, 0x00000017, 0x00000017, 0x00000000, 0x00000001,
   0x00000002, 0x0005008e, 0x00000016, 0x0000001a, 0x00000018, 0x00000019,
   0x00050081, 0x00000016, 0x0000001d, 0x0000001a, 0x0000001c, 0x00050051,
   0x00000006, 0x0000001f, 0x0000001d, 0x00000000, 0x00050051, 0x00000006,
   0x00000020, 0x0000001d, 0x00000001, 0x00050051, 0x00000006, 0x00000021,
   0x0000001d, 0x00000002, 0x00070050, 0x00000007, 0x00000022, 0x0000001f,
   0x00000020, 0x00000021, 0x0000001e, 0x0003003e, 0x00000015, 0x00000022,
   0x000100fd, 0x00010038,
};

/* Compute shader: readonly rgba8 image2D binding=0 -> writeonly rgba8 binding=1. */
static const uint32_t work_comp_spv[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000040, 0x00000000, 0x00020011,
   0x00000001, 0x00020011, 0x00000032, 0x0006000b, 0x00000001, 0x4c534c47,
   0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
   0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d,
   0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000008, 0x00000001,
   0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
   0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00080005, 0x0000000d,
   0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044,
   0x00030005, 0x00000012, 0x00007a73, 0x00040005, 0x00000016, 0x73645f75,
   0x00000074, 0x00030005, 0x00000030, 0x00000076, 0x00040005, 0x00000031,
   0x72735f75, 0x00000063, 0x00040047, 0x0000000d, 0x0000000b, 0x0000001c,
   0x00030047, 0x00000016, 0x00000019, 0x00040047, 0x00000016, 0x00000021,
   0x00000001, 0x00040047, 0x00000016, 0x00000022, 0x00000000, 0x00030047,
   0x00000031, 0x00000018, 0x00040047, 0x00000031, 0x00000021, 0x00000000,
   0x00040047, 0x00000031, 0x00000022, 0x00000000, 0x00040047, 0x0000003f,
   0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000001, 0x00040017,
   0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007,
   0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017,
   0x0000000b, 0x0000000a, 0x00000003, 0x00040020, 0x0000000c, 0x00000001,
   0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000001, 0x00040017,
   0x0000000e, 0x0000000a, 0x00000002, 0x00030016, 0x00000013, 0x00000020,
   0x00090019, 0x00000014, 0x00000013, 0x00000001, 0x00000000, 0x00000000,
   0x00000000, 0x00000002, 0x00000004, 0x00040020, 0x00000015, 0x00000000,
   0x00000014, 0x0004003b, 0x00000015, 0x00000016, 0x00000000, 0x00020014,
   0x00000019, 0x0004002b, 0x0000000a, 0x0000001a, 0x00000000, 0x00040020,
   0x0000001b, 0x00000007, 0x00000006, 0x0004002b, 0x0000000a, 0x00000024,
   0x00000001, 0x00040017, 0x0000002e, 0x00000013, 0x00000004, 0x00040020,
   0x0000002f, 0x00000007, 0x0000002e, 0x0004003b, 0x00000015, 0x00000031,
   0x00000000, 0x0004002b, 0x00000013, 0x00000038, 0x3c23d70a, 0x0004002b,
   0x00000013, 0x00000039, 0x3ca3d70a, 0x0004002b, 0x00000013, 0x0000003a,
   0x3cf5c28f, 0x0004002b, 0x00000013, 0x0000003b, 0x00000000, 0x0007002c,
   0x0000002e, 0x0000003c, 0x00000038, 0x00000039, 0x0000003a, 0x0000003b,
   0x0004002b, 0x0000000a, 0x0000003e, 0x00000008, 0x0006002c, 0x0000000b,
   0x0000003f, 0x0000003e, 0x0000003e, 0x00000024, 0x00050036, 0x00000002,
   0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b,
   0x00000008, 0x00000009, 0x00000007, 0x0004003b, 0x00000008, 0x00000012,
   0x00000007, 0x0004003b, 0x0000002f, 0x00000030, 0x00000007, 0x0004003d,
   0x0000000b, 0x0000000f, 0x0000000d, 0x0007004f, 0x0000000e, 0x00000010,
   0x0000000f, 0x0000000f, 0x00000000, 0x00000001, 0x0004007c, 0x00000007,
   0x00000011, 0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x0004003d,
   0x00000014, 0x00000017, 0x00000016, 0x00040068, 0x00000007, 0x00000018,
   0x00000017, 0x0003003e, 0x00000012, 0x00000018, 0x00050041, 0x0000001b,
   0x0000001c, 0x00000009, 0x0000001a, 0x0004003d, 0x00000006, 0x0000001d,
   0x0000001c, 0x00050041, 0x0000001b, 0x0000001e, 0x00000012, 0x0000001a,
   0x0004003d, 0x00000006, 0x0000001f, 0x0000001e, 0x000500af, 0x00000019,
   0x00000020, 0x0000001d, 0x0000001f, 0x000400a8, 0x00000019, 0x00000021,
   0x00000020, 0x000300f7, 0x00000023, 0x00000000, 0x000400fa, 0x00000021,
   0x00000022, 0x00000023, 0x000200f8, 0x00000022, 0x00050041, 0x0000001b,
   0x00000025, 0x00000009, 0x00000024, 0x0004003d, 0x00000006, 0x00000026,
   0x00000025, 0x00050041, 0x0000001b, 0x00000027, 0x00000012, 0x00000024,
   0x0004003d, 0x00000006, 0x00000028, 0x00000027, 0x000500af, 0x00000019,
   0x00000029, 0x00000026, 0x00000028, 0x000200f9, 0x00000023, 0x000200f8,
   0x00000023, 0x000700f5, 0x00000019, 0x0000002a, 0x00000020, 0x00000005,
   0x00000029, 0x00000022, 0x000300f7, 0x0000002c, 0x00000000, 0x000400fa,
   0x0000002a, 0x0000002b, 0x0000002c, 0x000200f8, 0x0000002b, 0x000100fd,
   0x000200f8, 0x0000002c, 0x0004003d, 0x00000014, 0x00000032, 0x00000031,
   0x0004003d, 0x00000007, 0x00000033, 0x00000009, 0x00050062, 0x0000002e,
   0x00000034, 0x00000032, 0x00000033, 0x0003003e, 0x00000030, 0x00000034,
   0x0004003d, 0x00000014, 0x00000035, 0x00000016, 0x0004003d, 0x00000007,
   0x00000036, 0x00000009, 0x0004003d, 0x0000002e, 0x00000037, 0x00000030,
   0x00050081, 0x0000002e, 0x0000003d, 0x00000037, 0x0000003c, 0x00040063,
   0x00000035, 0x00000036, 0x0000003d, 0x000100fd, 0x00010038,
};

struct test_image {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   uint32_t w, h;
   VkFormat fmt;
};

static VkSampler sampler;
static VkDescriptorSetLayout gfx_dsl, comp_dsl;
static VkDescriptorPool dpool;
static VkPipelineLayout gfx_layout, comp_layout;
static VkShaderModule vs_quad6, vs_tri3, fs_tex, cs_work;
static VkPipeline comp_pipe;

static VkShaderModule
create_shader(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule mod;
   CHECK(PROC(CreateShaderModule)(device, &ci, NULL, &mod) == VK_SUCCESS);
   return mod;
}

static struct test_image
create_image(VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage)
{
   struct test_image t = {.w = w, .h = h, .fmt = fmt};
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {w, h, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   CHECK(PROC(CreateImage)(device, &ci, NULL, &t.img) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.img, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &t.mem) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.img, t.mem, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &vi, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_image(struct test_image *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->img, NULL);
   PROC(FreeMemory)(device, t->mem, NULL);
}

static VkPipeline
create_gfx_pipeline_ex(VkShaderModule vs, VkFormat fmt, bool blend,
                       VkColorComponentFlags write_mask)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_tex,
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
   const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states),
      .pDynamicStates = dyn_states,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState att = {
      .blendEnable = blend ? VK_TRUE : VK_FALSE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = write_mask,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = gfx_layout,
   };
   VkPipeline pipe;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static VkPipeline
create_gfx_pipeline(VkShaderModule vs, VkFormat fmt, bool blend)
{
   return create_gfx_pipeline_ex(vs, fmt, blend, 0xf);
}

static VkDescriptorSet
alloc_gfx_ds(VkImageView view, VkImageLayout layout)
{
   VkDescriptorSet ds;
   const VkDescriptorSetAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &gfx_dsl,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &ai, &ds) == VK_SUCCESS);
   const VkDescriptorImageInfo ii = {
      .imageView = view,
      .imageLayout = layout,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &ii,
   };
   PROC(UpdateDescriptorSets)(device, 1, &w, 0, NULL);
   return ds;
}

static VkDescriptorSet
alloc_comp_ds(VkImageView src, VkImageView dst)
{
   VkDescriptorSet ds;
   const VkDescriptorSetAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &comp_dsl,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &ai, &ds) == VK_SUCCESS);
   const VkDescriptorImageInfo ii[2] = {
      {.imageView = src, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      {.imageView = dst, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
   };
   const VkWriteDescriptorSet w[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = ds,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &ii[0],
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = ds,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &ii[1],
      },
   };
   PROC(UpdateDescriptorSets)(device, 2, w, 0, NULL);
   return ds;
}

static VkCommandBuffer
begin_cb(VkCommandPool pool)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &ai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   return cb;
}

static void
submit_ended_and_free(VkCommandPool pool, VkCommandBuffer cb)
{
   const VkCommandBufferSubmitInfo cbsi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cb,
   };
   const VkSubmitInfo2 si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbsi,
   };
   CHECK(PROC(QueueSubmit2)(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static void
count_streams(const struct hk_cmd_buffer *cmd, unsigned *vdm_out,
              unsigned *cdm_out, unsigned *bg_clear_rect_out,
              unsigned *vdm_max_cmds_out)
{
   unsigned vdm = 0, cdm = 0, bg_clear_rect = 0, vdm_max_cmds = 0;
   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM) {
         vdm++;
         if (cs->bg_clear_rect)
            bg_clear_rect++;
         if (cs->stats.cmds > vdm_max_cmds)
            vdm_max_cmds = cs->stats.cmds;
      } else if (cs->type == HK_CS_CDM) {
         cdm++;
      }
   }
   *vdm_out = vdm;
   *cdm_out = cdm;
   if (bg_clear_rect_out)
      *bg_clear_rect_out = bg_clear_rect;
   if (vdm_max_cmds_out)
      *vdm_max_cmds_out = vdm_max_cmds;
}

static void
img_barrier(VkCommandBuffer cb, VkImage img, VkPipelineStageFlags2 src_stage,
            VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
            VkAccessFlags2 dst_access, VkImageLayout old_layout,
            VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
mem_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage,
            VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
            VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
set_vp_sc(VkCommandBuffer cb, uint32_t w, uint32_t h)
{
   const VkViewport vp = {.width = (float)w, .height = (float)h, .maxDepth = 1.0f};
   const VkRect2D sc = {.extent = {w, h}};
   PROC(CmdSetViewport)(cb, 0, 1, &vp);
   PROC(CmdSetScissor)(cb, 0, 1, &sc);
}

static void
record_draw_pass(VkCommandBuffer cb, const struct test_image *dst,
                 VkImageLayout layout, VkAttachmentLoadOp load_op,
                 VkPipeline pipe, VkDescriptorSet ds, uint32_t verts,
                 unsigned draws, const VkRect2D *subrect_clear)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = dst->view,
      .imageLayout = layout,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color = {.float32 = {0.1f, 0.2f, 0.3f, 1.0f}},
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {dst->w, dst->h}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   PROC(CmdBeginRendering)(cb, &ri);
   if (subrect_clear) {
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue.color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}},
      };
      const VkClearRect crect = {
         .rect = *subrect_clear,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      PROC(CmdClearAttachments)(cb, 1, &catt, 1, &crect);
   }
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   set_vp_sc(cb, dst->w, dst->h);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_layout,
                               0, 1, &ds, 0, NULL);
   for (unsigned i = 0; i < draws; ++i)
      PROC(CmdDraw)(cb, verts, 1, 0, 0);
   PROC(CmdEndRendering)(cb);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(IPROC(CreateDevice)(pdev, &dci, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   PROC(GetDeviceQueue)(device, 0, 0, &queue);

   const bool tiny_quad_prefers_render = agx_chip_g17_m5(dev->dev.chip);
   const bool clear_rect_fold_enabled =
      agx_chip_g17_m5(dev->dev.chip) || dev->dev.chip == AGX_CHIP_G17P;

   const VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
   CHECK(PROC(CreateSampler)(device, &sci, NULL, &sampler) == VK_SUCCESS);

   const VkDescriptorSetLayoutBinding gfx_b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = &sampler,
   };
   const VkDescriptorSetLayoutCreateInfo gfx_dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &gfx_b,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &gfx_dsl_ci, NULL, &gfx_dsl) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding comp_b[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo comp_dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = comp_b,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &comp_dsl_ci, NULL, &comp_dsl) ==
         VK_SUCCESS);

   const VkDescriptorPoolSize psizes[2] = {
      {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 32},
      {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 16},
   };
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 48,
      .poolSizeCount = 2,
      .pPoolSizes = psizes,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &dpci, NULL, &dpool) == VK_SUCCESS);

   const VkPipelineLayoutCreateInfo gpl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &gfx_dsl,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &gpl_ci, NULL, &gfx_layout) ==
         VK_SUCCESS);
   const VkPipelineLayoutCreateInfo cpl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &comp_dsl,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &cpl_ci, NULL, &comp_layout) ==
         VK_SUCCESS);

   vs_quad6 = create_shader(quad6_vert_spv, sizeof(quad6_vert_spv));
   vs_tri3 = create_shader(tri3_vert_spv, sizeof(tri3_vert_spv));
   fs_tex = create_shader(tex_frag_spv, sizeof(tex_frag_spv));
   cs_work = create_shader(work_comp_spv, sizeof(work_comp_spv));

   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = cs_work,
         .pName = "main",
      },
      .layout = comp_layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &cpci, NULL,
                                      &comp_pipe) == VK_SUCCESS);

   const VkImageUsageFlags color_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageUsageFlags comp_usage =
      color_usage | VK_IMAGE_USAGE_STORAGE_BIT;

   struct test_image img_src =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 64, 64, color_usage);
   struct test_image img_64 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 64, 64, color_usage);
   struct test_image img_64_b =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 64, 64, color_usage);
   struct test_image img_128 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 128, 128, color_usage);
   struct test_image img_128_b =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 128, 128, color_usage);
   struct test_image img_256x64 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 256, 64, color_usage);
   struct test_image img_256x64_b =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 256, 64, color_usage);
   struct test_image img_128x129 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 128, 129, color_usage);
   struct test_image img_129x128 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 129, 128, color_usage);
   struct test_image img_256 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 256, 256, color_usage);
   struct test_image img_512 =
      create_image(VK_FORMAT_R8G8B8A8_SRGB, 512, 512, color_usage);
   struct test_image img_rgba_unorm =
      create_image(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, color_usage);
   struct test_image img_bgra =
      create_image(VK_FORMAT_B8G8R8A8_UNORM, 64, 64, color_usage);
   struct test_image img_bgra_srgb =
      create_image(VK_FORMAT_B8G8R8A8_SRGB, 64, 64, color_usage);
   struct test_image img_rgb10a2 =
      create_image(VK_FORMAT_A2B10G10R10_UNORM_PACK32, 64, 64, color_usage);
   struct test_image img_f16 =
      create_image(VK_FORMAT_R16G16B16A16_SFLOAT, 64, 64, color_usage);
   struct test_image img_comp_a =
      create_image(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, comp_usage);
   struct test_image img_comp_b =
      create_image(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, comp_usage);

   VkDescriptorSet ds_src =
      alloc_gfx_ds(img_src.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_64 =
      alloc_gfx_ds(img_64.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_64_b =
      alloc_gfx_ds(img_64_b.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_128 =
      alloc_gfx_ds(img_128.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_128_b =
      alloc_gfx_ds(img_128_b.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_256x64 =
      alloc_gfx_ds(img_256x64.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_256x64_b =
      alloc_gfx_ds(img_256x64_b.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_comp_a =
      alloc_gfx_ds(img_comp_a.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_comp_b =
      alloc_gfx_ds(img_comp_b.view, VK_IMAGE_LAYOUT_GENERAL);
   VkDescriptorSet ds_cs_ab = alloc_comp_ds(img_comp_a.view, img_comp_b.view);

   VkPipeline pipe_srgb_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R8G8B8A8_SRGB, true);
   VkPipeline pipe_srgb_q6_mask =
      create_gfx_pipeline_ex(vs_quad6, VK_FORMAT_R8G8B8A8_SRGB, false, 0x7);
   VkPipeline pipe_srgb_q6_opaque =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R8G8B8A8_SRGB, false);
   VkPipeline pipe_srgb_t3_blend =
      create_gfx_pipeline(vs_tri3, VK_FORMAT_R8G8B8A8_SRGB, true);
   VkPipeline pipe_bgra_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_B8G8R8A8_UNORM, true);
   VkPipeline pipe_bgra_srgb_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_B8G8R8A8_SRGB, true);
   VkPipeline pipe_rgb10a2_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_A2B10G10R10_UNORM_PACK32, true);
   VkPipeline pipe_f16_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R16G16B16A16_SFLOAT, true);
   VkPipeline pipe_f16_q6_opaque =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R16G16B16A16_SFLOAT, false);
   VkPipeline pipe_unorm_q6_blend =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R8G8B8A8_UNORM, true);
   VkPipeline pipe_unorm_q6_opaque =
      create_gfx_pipeline(vs_quad6, VK_FORMAT_R8G8B8A8_UNORM, false);

   const VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_ci, NULL, &pool) == VK_SUCCESS);

   /* Pre-initialize all persistent test images to GENERAL with defined
    * contents so hk_undef_contents_begin_rendering() does not downgrade
    * LOAD_OP_LOAD passes to LOAD_OP_DONT_CARE before subtests run. */
   {
      struct test_image *init_imgs[] = {
         &img_src,        &img_64,      &img_64_b,   &img_128,   &img_128_b,
         &img_256x64,     &img_256x64_b, &img_128x129, &img_129x128, &img_256,
         &img_512,        &img_rgba_unorm, &img_bgra, &img_bgra_srgb,
         &img_rgb10a2,    &img_f16,     &img_comp_a, &img_comp_b,
      };
      const VkClearColorValue zero = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
      const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                             1};
      VkCommandBuffer icb = begin_cb(pool);
      for (unsigned i = 0; i < ARRAY_SIZE(init_imgs); ++i) {
         img_barrier(icb, init_imgs[i]->img, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
         PROC(CmdClearColorImage)(icb, init_imgs[i]->img,
                                  VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
      }
      CHECK(PROC(EndCommandBuffer)(icb) == VK_SUCCESS);
      submit_ended_and_free(pool, icb);
   }

   /* 1. Alternating render <-> tiny blended quad:
    *    On M5, all 10 tiny blended quads stay renders (20 VDM, 0 CDM). On G17P
    *    (A18 Pro, M4 Pro, M4 Max) and G16G, they dispatch on fs2cs compute. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;
      const uint64_t blend_ref0 =
         dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND];

      for (unsigned i = 0; i < 10; ++i) {
         /* Multi-draw render pass (> HK_FS2CS_MAX_DRAWS, always stays VDM). */
         record_draw_pass(cb, &img_src, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ATTACHMENT_LOAD_OP_CLEAR, pipe_srgb_q6_opaque,
                          ds_64, 6, 12, NULL);
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         /* Tiny 64x64 blended 6-vertex quad. */
         record_draw_pass(cb, &img_64, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, pipe_srgb_q6_blend,
                          ds_src, 6, 1, NULL);
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm, NULL, NULL);
      if (tiny_quad_prefers_render) {
         CHECK_MSG(vdm == 20 && cdm == 0, "vdm=%u cdm=%u", vdm, cdm);
         CHECK(dev->fs2cs.stats.hits == hits0);
         CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] >=
               blend_ref0 + 10);
      } else {
         CHECK_MSG(vdm == 10 && cdm == 10, "vdm=%u cdm=%u", vdm, cdm);
         CHECK(dev->fs2cs.stats.hits == hits0 + 10);
         CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] == blend_ref0);
      }
      submit_ended_and_free(pool, cb);
   }

   /* 1b. 32-step ping-pong tiny blended/masked quad chains (<= 128x128):
    *     G17P (A18 Pro, M4 Pro, M4 Max) and G16G must keep all 32 steps on
    *     fs2cs compute (0 VDM, coalesced CDM, 0 blend refusals). M5 routes
    *     them to 3D renders (32 VDM, 0 CDM). */
   {
      struct {
         struct test_image *a, *b;
         VkDescriptorSet ds_a, ds_b;
         VkPipeline pipe;
      } chains[] = {
         {&img_64, &img_64_b, ds_64, ds_64_b, pipe_srgb_q6_blend},
         {&img_128, &img_128_b, ds_128, ds_128_b, pipe_srgb_q6_blend},
         {&img_256x64, &img_256x64_b, ds_256x64, ds_256x64_b, pipe_srgb_q6_blend},
         {&img_128, &img_128_b, ds_128, ds_128_b, pipe_srgb_q6_mask},
      };
      for (unsigned c = 0; c < ARRAY_SIZE(chains); ++c) {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits0 = dev->fs2cs.stats.hits;
         const uint64_t blend_ref0 =
            dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND];

         for (unsigned i = 0; i < 32; ++i) {
            const struct test_image *dst = (i & 1) ? chains[c].b : chains[c].a;
            VkDescriptorSet src_ds = (i & 1) ? chains[c].ds_a : chains[c].ds_b;
            record_draw_pass(cb, dst, VK_IMAGE_LAYOUT_GENERAL,
                             VK_ATTACHMENT_LOAD_OP_LOAD, chains[c].pipe,
                             src_ds, 6, 1, NULL);
            mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         }

         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm, NULL, NULL);
         if (tiny_quad_prefers_render) {
            CHECK_MSG(vdm == 32 && cdm == 0, "c=%u vdm=%u cdm=%u", c, vdm, cdm);
            CHECK(dev->fs2cs.stats.hits == hits0);
            CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] >=
                  blend_ref0 + 32);
         } else {
            CHECK_MSG(vdm == 0 && cdm >= 1, "c=%u vdm=%u cdm=%u", c, vdm, cdm);
            CHECK(dev->fs2cs.stats.hits == hits0 + 32);
            CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] ==
                  blend_ref0);
         }
         submit_ended_and_free(pool, cb);
      }
   }

   /* 2. CP2077-style tiny subrect clear_rect + blended quad chain, plus all 5
    *    supported formats and fail-closed guards (R16G16B16A16_SFLOAT, 512x512)
    *    exercising both Draw-0 refusal and multi-draw flush folding on G17P/M5. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;
      const VkRect2D subrect = {.offset = {8, 8}, .extent = {32, 32}};

      for (unsigned i = 0; i < 8; ++i) {
         const struct test_image *dst = (i & 1) ? &img_64_b : &img_64;
         VkDescriptorSet src_ds = (i & 1) ? ds_64 : ds_64_b;
         record_draw_pass(cb, dst, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, pipe_srgb_q6_blend,
                          src_ds, 6, 1, &subrect);
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0, folded = 0, max_cmds = 0;
      count_streams(cmd, &vdm, &cdm, &folded, &max_cmds);
      if (tiny_quad_prefers_render) {
         CHECK_MSG(vdm == 8 && cdm == 0, "vdm=%u cdm=%u", vdm, cdm);
         CHECK_MSG(folded == 8, "folded=%u", folded);
         CHECK_MSG(max_cmds == 1, "max_cmds=%u", max_cmds);
         CHECK(dev->fs2cs.stats.hits == hits0);
      } else {
         CHECK_MSG(vdm == 0 && cdm >= 1, "vdm=%u cdm=%u", vdm, cdm);
         CHECK(dev->fs2cs.stats.hits == hits0 + 8);
      }
      submit_ended_and_free(pool, cb);

      /* All 5 supported formats + fail-closed cases with 12 user draws
       * (> HK_FS2CS_MAX_DRAWS) so every chip takes the render path. */
      struct {
         struct test_image *img;
         VkPipeline pipe;
         bool expect_fold;
      } fmt_cases[] = {
         {&img_64, pipe_srgb_q6_blend, true},
         {&img_rgba_unorm, pipe_unorm_q6_blend, true},
         {&img_bgra, pipe_bgra_q6_blend, true},
         {&img_bgra_srgb, pipe_bgra_srgb_q6_blend, true},
         {&img_rgb10a2, pipe_rgb10a2_q6_blend, true},
         {&img_f16, pipe_f16_q6_blend, false},
         {&img_512, pipe_srgb_q6_blend, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(fmt_cases); ++i) {
         VkCommandBuffer fcb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, fcmd, fcb);
         img_barrier(fcb, fmt_cases[i].img->img, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         record_draw_pass(fcb, fmt_cases[i].img,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, fmt_cases[i].pipe,
                          ds_src, 6, 12, &subrect);
         img_barrier(fcb, fmt_cases[i].img->img,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL);
         CHECK(PROC(EndCommandBuffer)(fcb) == VK_SUCCESS);
         unsigned fvdm = 0, fcdm = 0, ffolded = 0, fmax = 0;
         count_streams(fcmd, &fvdm, &fcdm, &ffolded, &fmax);
         CHECK_MSG(fvdm == 1 && fcdm == 0, "i=%u fvdm=%u fcdm=%u", i, fvdm,
                   fcdm);
         if (clear_rect_fold_enabled && fmt_cases[i].expect_fold) {
            CHECK_MSG(ffolded == 1, "i=%u ffolded=%u", i, ffolded);
            CHECK_MSG(fmax == 12, "i=%u fmax=%u", i, fmax);
         } else {
            CHECK_MSG(ffolded == 0, "i=%u ffolded=%u", i, ffolded);
            CHECK_MSG(fmax >= 13, "i=%u fmax=%u", i, fmax);
         }
         submit_ended_and_free(pool, fcb);
      }

      /* Direct Draw-0 FS2CS refusal (> HK_FS2CS_MAX_TRIS = 30 verts = 10 tris)
       * exercises hk_fs2cs_fold_pending_clear() directly on G17P and M5. */
      {
         VkCommandBuffer dcb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, dcmd, dcb);
         img_barrier(dcb, img_64.img, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         record_draw_pass(dcb, &img_64,
                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, pipe_srgb_q6_blend,
                          ds_src, 30, 1, &subrect);
         img_barrier(dcb, img_64.img,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL);
         CHECK(PROC(EndCommandBuffer)(dcb) == VK_SUCCESS);
         unsigned dvdm = 0, dcdm = 0, dfolded = 0, dmax = 0;
         count_streams(dcmd, &dvdm, &dcdm, &dfolded, &dmax);
         CHECK_MSG(dvdm == 1 && dcdm == 0, "dvdm=%u dcdm=%u", dvdm, dcdm);
         if (clear_rect_fold_enabled) {
            CHECK_MSG(dfolded == 1 && dmax == 1, "dfolded=%u dmax=%u", dfolded,
                      dmax);
         } else {
            CHECK_MSG(dfolded == 0 && dmax >= 2, "dfolded=%u dmax=%u", dfolded,
                      dmax);
         }
         submit_ended_and_free(pool, dcb);
      }
   }

   /* 3. Contrasting cutoff tests on both sides of 128x128, plus opaque quad,
    *    partial write mask, and 1-triangle blended draw (standalone, no open
    *    compute stream). M5 refuses <= 128x128 blended/masked quads; G17P and
    *    G16G dispatch all of them on fs2cs compute. */
   {
      struct {
         struct test_image *img;
         VkPipeline pipe;
         VkAttachmentLoadOp load_op;
         uint32_t verts;
         bool expect_render_on_m5;
      } cutoffs[] = {
         {&img_128, pipe_srgb_q6_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 6, true},
         {&img_128, pipe_srgb_q6_mask, VK_ATTACHMENT_LOAD_OP_LOAD, 6, true},
         {&img_256x64, pipe_srgb_q6_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 6, true},
         {&img_128x129, pipe_srgb_q6_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 6, false},
         {&img_129x128, pipe_srgb_q6_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 6, false},
         {&img_256, pipe_srgb_q6_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 6, false},
         {&img_64, pipe_srgb_q6_opaque, VK_ATTACHMENT_LOAD_OP_DONT_CARE, 6, false},
         {&img_64, pipe_srgb_t3_blend, VK_ATTACHMENT_LOAD_OP_LOAD, 3, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cutoffs); ++i) {
         VkCommandBuffer cb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
         const uint64_t hits0 = dev->fs2cs.stats.hits;
         record_draw_pass(cb, cutoffs[i].img, VK_IMAGE_LAYOUT_GENERAL,
                          cutoffs[i].load_op, cutoffs[i].pipe, ds_src,
                          cutoffs[i].verts, 1, NULL);
         CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
         unsigned vdm = 0, cdm = 0;
         count_streams(cmd, &vdm, &cdm, NULL, NULL);
         if (tiny_quad_prefers_render && cutoffs[i].expect_render_on_m5) {
            CHECK_MSG(vdm == 1 && cdm == 0, "i=%u vdm=%u cdm=%u", i, vdm, cdm);
            CHECK(dev->fs2cs.stats.hits == hits0);
         } else {
            CHECK_MSG(vdm == 0 && cdm == 1, "i=%u vdm=%u cdm=%u", i, vdm, cdm);
            CHECK(dev->fs2cs.stats.hits == hits0 + 1);
         }
         submit_ended_and_free(pool, cb);
      }
   }

   /* 4. Adversarial compute sandwich: 5x (C1 -> 64x64 blended quad -> C2).
    *    Must stay in 1 single CDM stream on ALL chips (0 VDM, 1 CDM). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;
      const uint64_t coal0 = dev->fs2cs.stats.coalesced;

      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);

      for (unsigned i = 0; i < 5; ++i) {
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         record_draw_pass(cb, &img_comp_a, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, pipe_unorm_q6_blend,
                          ds_comp_b, 6, 1, NULL);
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
         PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
         PROC(CmdDispatch)(cb, 8, 8, 1);
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm, NULL, NULL);
      CHECK_MSG(vdm == 0 && cdm == 1, "vdm=%u cdm=%u", vdm, cdm);
      CHECK(dev->fs2cs.stats.hits == hits0 + 5);
      CHECK(dev->fs2cs.stats.coalesced >= coal0 + 5);
      submit_ended_and_free(pool, cb);
   }

   /* 4b. Compute sandwich with UNDEFINED -> GENERAL layout transition right
    *     before Q0 (exercises closed brl_transition CDM merge on G17P / G16G
    *     where compressed storage images emit a metadata reset stream). */
   {
      struct test_image img_q =
         create_image(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, comp_usage);
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;

      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);

      {
         const VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         };
         const VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = 0,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img_q.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         PROC(CmdPipelineBarrier2)(cb, &dep);
      }
      if (dev->g17p_storage_decomp.enabled)
         CHECK(cmd->current_cs.cs == NULL);

      record_draw_pass(cb, &img_q, VK_IMAGE_LAYOUT_GENERAL,
                       VK_ATTACHMENT_LOAD_OP_LOAD, pipe_unorm_q6_blend,
                       ds_comp_b, 6, 1, NULL);

      mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm, NULL, NULL);
      CHECK_MSG(vdm == 0 && cdm == 1, "vdm=%u cdm=%u", vdm, cdm);
      CHECK(dev->fs2cs.stats.hits == hits0 + 1);
      submit_ended_and_free(pool, cb);
      destroy_image(&img_q);
   }

   /* 4c. Compute sandwich with explicitly closed preceding CDM stream
    *     (exercises closed-CDM merge path on ALL chips including M5). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;

      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      mem_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      hk_cmd_buffer_end_compute(cmd);
      CHECK(cmd->current_cs.cs == NULL);

      record_draw_pass(cb, &img_comp_a, VK_IMAGE_LAYOUT_GENERAL,
                       VK_ATTACHMENT_LOAD_OP_LOAD, pipe_unorm_q6_blend,
                       ds_comp_b, 6, 1, NULL);

      mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm, NULL, NULL);
      CHECK_MSG(vdm == 0 && cdm == 1, "vdm=%u cdm=%u", vdm, cdm);
      CHECK(dev->fs2cs.stats.hits == hits0 + 1);
      submit_ended_and_free(pool, cb);
   }

   /* 5. Adversarial trailing UI chain after compute: C1 -> 8x tiny blended quad.
    *    On M5, compute_follows is false for Q1..Q8 so the trailing UI chain
    *    stays on renders (1 CDM + 8 VDM) rather than dragging onto CDM. On
    *    G17P and G16G it stays coalesced on fs2cs compute (1 CDM + 0 VDM). */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;

      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      mem_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      for (unsigned i = 0; i < 8; ++i) {
         const struct test_image *dst = (i & 1) ? &img_comp_b : &img_comp_a;
         VkDescriptorSet src_ds = (i & 1) ? ds_comp_a : ds_comp_b;
         record_draw_pass(cb, dst, VK_IMAGE_LAYOUT_GENERAL,
                          VK_ATTACHMENT_LOAD_OP_LOAD, pipe_unorm_q6_blend,
                          src_ds, 6, 1, NULL);
         mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      }

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0;
      count_streams(cmd, &vdm, &cdm, NULL, NULL);
      if (tiny_quad_prefers_render) {
         CHECK_MSG(cdm == 1 && vdm == 8, "vdm=%u cdm=%u", vdm, cdm);
         CHECK(dev->fs2cs.stats.hits == hits0);
      } else {
         CHECK_MSG(cdm == 1 && vdm == 0, "vdm=%u cdm=%u", vdm, cdm);
         CHECK(dev->fs2cs.stats.hits == hits0 + 8);
      }
      submit_ended_and_free(pool, cb);
   }

   /* 6. Compute + subrect clear_rect + tiny blended quad -> compute:
    *    On M5, pending subrect clear refuses immediately so
    *    hk_fs2cs_fold_pending_clear() folds clear_rect into background. On
    *    G17P and G16G it stays coalesced in the single compute stream. */
   {
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkRect2D subrect = {.offset = {4, 4}, .extent = {24, 24}};

      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);
      mem_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      record_draw_pass(cb, &img_comp_a, VK_IMAGE_LAYOUT_GENERAL,
                       VK_ATTACHMENT_LOAD_OP_LOAD, pipe_unorm_q6_blend,
                       ds_comp_b, 6, 1, &subrect);

      mem_barrier(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
      PROC(CmdDispatch)(cb, 8, 8, 1);

      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0, folded = 0, max_cmds = 0;
      count_streams(cmd, &vdm, &cdm, &folded, &max_cmds);
      if (tiny_quad_prefers_render) {
         CHECK_MSG(vdm == 1 && cdm == 2 && folded == 1 && max_cmds == 1,
                   "vdm=%u cdm=%u folded=%u max_cmds=%u", vdm, cdm, folded,
                   max_cmds);
      } else {
         CHECK_MSG(vdm == 0 && cdm == 1, "vdm=%u cdm=%u", vdm, cdm);
      }
      submit_ended_and_free(pool, cb);
   }

   /* 7. Adversarial M5 multidraw checks:
    *    7a. Standalone [Opaque Draw 0 + Tiny Blended Draw 1]: stays deferred on
    *        fs2cs (0 VDM, 1 CDM on ALL chips including M5, matching upstream
    *        single-draw tiny-quad scope without Draw 0 capture/flush/replay).
    *    7b. Inside compute sandwich C1 -> [Draw 0 + Draw 1] -> C2 (open and
    *        explicitly closed CDM, both [Opaque + Tiny Blended] and
    *        [Tiny Blended + Opaque]): stays in 1 CDM on ALL chips.
    *    7c. Trailing C1 -> [Tiny Blended Draw 0 + Opaque Draw 1] (no C2):
    *        falls back to 1 CDM + 1 VDM on M5 (tiny_blend_quad carried from
    *        Draw 0).
    *    7d. Compute sandwich at HK_FS2CS_MAX_COALESCED_BATCH - 1 (both
    *        [Tiny Blended + Blended] and [Tiny Blended + Opaque], open and
    *        closed CDM): on M5, Draw 1 refuses immediately with zero late
    *        replay at EndRendering. */
   {
      /* 7a. Standalone opaque Draw 0 + tiny blended Draw 1. */
      VkCommandBuffer cb = begin_cb(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const uint64_t hits0 = dev->fs2cs.stats.hits;
      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = img_64.view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.extent = {img_64.w, img_64.h}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipe_srgb_q6_opaque);
      set_vp_sc(cb, img_64.w, img_64.h);
      PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  gfx_layout, 0, 1, &ds_src, 0, NULL);
      PROC(CmdDraw)(cb, 6, 1, 0, 0);
      PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipe_srgb_q6_blend);
      PROC(CmdDraw)(cb, 6, 1, 0, 0);
      CHECK(cmd->state.fs2cs.pending && !cmd->state.fs2cs.tiny_blend_quad &&
            cmd->state.fs2cs.draw_count == 2);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      unsigned vdm = 0, cdm = 0, max_cmds = 0;
      count_streams(cmd, &vdm, &cdm, NULL, &max_cmds);
      CHECK_MSG(vdm == 0 && cdm == 1, "7a vdm=%u cdm=%u", vdm, cdm);
      CHECK(dev->fs2cs.stats.hits == hits0 + 1);
      submit_ended_and_free(pool, cb);

      /* 7b. Compute sandwich C1 -> [Draw 0 + Draw 1] -> C2 with both open and
       *     explicitly closed C1, for both [Opaque + Tiny Blended] and
       *     [Tiny Blended + Opaque]. */
      for (unsigned closed = 0; closed < 2; ++closed) {
         for (unsigned order = 0; order < 2; ++order) {
            VkCommandBuffer scb = begin_cb(pool);
            VK_FROM_HANDLE(hk_cmd_buffer, scmd, scb);
            const uint64_t shits0 = dev->fs2cs.stats.hits;

            PROC(CmdBindPipeline)(scb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(scb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(scb, 8, 8, 1);
            mem_barrier(scb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            if (closed) {
               hk_cmd_buffer_end_compute(scmd);
               CHECK(scmd->current_cs.cs == NULL);
            }

            const VkRenderingAttachmentInfo satt = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = img_comp_a.view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo sri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {.extent = {img_comp_a.w, img_comp_a.h}},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &satt,
            };
            PROC(CmdBeginRendering)(scb, &sri);
            PROC(CmdBindPipeline)(
               scb, VK_PIPELINE_BIND_POINT_GRAPHICS,
               order == 0 ? pipe_unorm_q6_opaque : pipe_unorm_q6_blend);
            set_vp_sc(scb, img_comp_a.w, img_comp_a.h);
            PROC(CmdBindDescriptorSets)(scb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        gfx_layout, 0, 1, &ds_comp_b, 0, NULL);
            PROC(CmdDraw)(scb, 6, 1, 0, 0);
            PROC(CmdBindPipeline)(
               scb, VK_PIPELINE_BIND_POINT_GRAPHICS,
               order == 0 ? pipe_unorm_q6_blend : pipe_unorm_q6_opaque);
            PROC(CmdDraw)(scb, 6, 1, 0, 0);
            PROC(CmdEndRendering)(scb);

            mem_barrier(scb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            PROC(CmdBindPipeline)(scb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(scb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(scb, 8, 8, 1);

            CHECK(PROC(EndCommandBuffer)(scb) == VK_SUCCESS);
            unsigned svdm = 0, scdm = 0;
            count_streams(scmd, &svdm, &scdm, NULL, NULL);
            CHECK_MSG(svdm == 0 && scdm == 1,
                      "7b closed=%u order=%u vdm=%u cdm=%u", closed, order,
                      svdm, scdm);
            CHECK(dev->fs2cs.stats.hits == shits0 + 1);
            submit_ended_and_free(pool, scb);
         }
      }

      /* 7c. Trailing C1 -> [Tiny Blended Draw 0 + Opaque Draw 1] (no C2). */
      {
         VkCommandBuffer tcb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, tcmd, tcb);
         const uint64_t thits0 = dev->fs2cs.stats.hits;

         PROC(CmdBindPipeline)(tcb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
         PROC(CmdBindDescriptorSets)(tcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
         PROC(CmdDispatch)(tcb, 8, 8, 1);
         mem_barrier(tcb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

         const VkRenderingAttachmentInfo tatt = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = img_comp_a.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo tri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {img_comp_a.w, img_comp_a.h}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &tatt,
         };
         PROC(CmdBeginRendering)(tcb, &tri);
         PROC(CmdBindPipeline)(tcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipe_unorm_q6_blend);
         set_vp_sc(tcb, img_comp_a.w, img_comp_a.h);
         PROC(CmdBindDescriptorSets)(tcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     gfx_layout, 0, 1, &ds_comp_b, 0, NULL);
         PROC(CmdDraw)(tcb, 6, 1, 0, 0);
         PROC(CmdBindPipeline)(tcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipe_unorm_q6_opaque);
         PROC(CmdDraw)(tcb, 6, 1, 0, 0);
         PROC(CmdEndRendering)(tcb);

         CHECK(PROC(EndCommandBuffer)(tcb) == VK_SUCCESS);
         unsigned tvdm = 0, tcdm = 0, tmax = 0;
         count_streams(tcmd, &tvdm, &tcdm, NULL, &tmax);
         if (tiny_quad_prefers_render) {
            CHECK_MSG(tcdm == 1 && tvdm == 1 && tmax == 2,
                      "7c vdm=%u cdm=%u max=%u", tvdm, tcdm, tmax);
            CHECK(dev->fs2cs.stats.hits == thits0);
         } else {
            CHECK_MSG(tcdm == 1 && tvdm == 0, "7c vdm=%u cdm=%u", tvdm, tcdm);
            CHECK(dev->fs2cs.stats.hits == thits0 + 1);
         }
         submit_ended_and_free(pool, tcb);
      }

      /* 7d. Boundary at HK_FS2CS_MAX_COALESCED_BATCH - 1 (tiny blended Draw 0
       *     followed by either blended or opaque Draw 1, open and closed C1):
       *     on M5, Draw 1 refuses immediately with zero late replay at
       *     EndRendering. */
      for (unsigned closed = 0; closed < 2; ++closed) {
         for (unsigned order = 0; order < 2; ++order) {
            VkCommandBuffer bcb = begin_cb(pool);
            VK_FROM_HANDLE(hk_cmd_buffer, bcmd, bcb);
            const uint64_t bhits0 = dev->fs2cs.stats.hits;
            const uint64_t bblend0 =
               dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND];

            PROC(CmdBindPipeline)(bcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(bcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(bcb, 1, 1, 1);
            CHECK(bcmd->current_cs.cs != NULL);
            bcmd->current_cs.cs->stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH - 1;
            mem_barrier(bcb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            if (closed) {
               hk_cmd_buffer_end_compute(bcmd);
               CHECK(bcmd->current_cs.cs == NULL);
            }

            const VkRenderingAttachmentInfo batt = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = img_comp_a.view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo bri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {.extent = {img_comp_a.w, img_comp_a.h}},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &batt,
            };
            PROC(CmdBeginRendering)(bcb, &bri);
            PROC(CmdBindPipeline)(bcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe_unorm_q6_blend);
            set_vp_sc(bcb, img_comp_a.w, img_comp_a.h);
            PROC(CmdBindDescriptorSets)(bcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        gfx_layout, 0, 1, &ds_comp_b, 0, NULL);
            PROC(CmdDraw)(bcb, 6, 1, 0, 0);
            CHECK(bcmd->state.fs2cs.pending);
            PROC(CmdBindPipeline)(
               bcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
               order == 0 ? pipe_unorm_q6_blend : pipe_unorm_q6_opaque);
            PROC(CmdDraw)(bcb, 6, 1, 0, 0);
            if (tiny_quad_prefers_render) {
               /* Refused synchronously at Draw 1; never reaches execute_pending. */
               CHECK(!bcmd->state.fs2cs.pending);
               CHECK(bcmd->current_cs.gfx &&
                     bcmd->current_cs.gfx->stats.cmds == 2);
               CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] ==
                     bblend0 + 1);
            }
            PROC(CmdEndRendering)(bcb);

            mem_barrier(bcb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            PROC(CmdBindPipeline)(bcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(bcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(bcb, 1, 1, 1);

            CHECK(PROC(EndCommandBuffer)(bcb) == VK_SUCCESS);
            unsigned bvdm = 0, bcdm = 0, bmax = 0;
            count_streams(bcmd, &bvdm, &bcdm, NULL, &bmax);
            if (tiny_quad_prefers_render) {
               CHECK_MSG(bvdm == 1 && bcdm == 2 && bmax == 2,
                         "7d closed=%u order=%u vdm=%u cdm=%u max=%u", closed,
                         order, bvdm, bcdm, bmax);
               CHECK(dev->fs2cs.stats.hits == bhits0);
               CHECK(dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND] ==
                     bblend0 + 1);
            } else {
               CHECK_MSG(bvdm == 0, "7d closed=%u order=%u vdm=%u cdm=%u",
                         closed, order, bvdm, bcdm);
               CHECK(dev->fs2cs.stats.hits == bhits0 + 1);
            }
            submit_ended_and_free(pool, bcb);
         }
      }
   }

   /* 8. hk_fs2cs_flush_pending_slow() subrect clear-rect replay tests:
    *    Exercise both the uncaptured single-draw replay path and the
    *    state-captured replay path (plus fail-closed non-foldable F16 fallback)
    *    when Draw 0 + subrect clear defers and Draw 1 triggers refusal. */
   {
      const VkRect2D subrect = {.offset = {6, 6}, .extent = {28, 28}};
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue.color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}},
      };
      const VkClearRect crect = {
         .rect = subrect,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      struct {
         struct test_image *img;
         VkPipeline pipe0;
         VkPipeline pipe1;
         bool capture_state;
         uint32_t draw1_verts;
         bool expect_fold;
      } replay_cases[] = {
         /* Uncaptured single-draw replay: folds on G17P / M5. */
         {&img_64, pipe_srgb_q6_opaque, pipe_srgb_q6_opaque, false, 30, true},
         /* Captured-state replay via pipeline swap: folds on G17P / M5. */
         {&img_64, pipe_srgb_q6_opaque, pipe_srgb_q6_blend, true, 30, true},
         /* Uncaptured fallback on non-foldable F16: draws clear cleanly. */
         {&img_f16, pipe_f16_q6_opaque, pipe_f16_q6_opaque, false, 30, false},
         /* Captured fallback on non-foldable F16: draws clear cleanly. */
         {&img_f16, pipe_f16_q6_opaque, pipe_f16_q6_blend, true, 30, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(replay_cases); ++i) {
         VkCommandBuffer rcb = begin_cb(pool);
         VK_FROM_HANDLE(hk_cmd_buffer, rcmd, rcb);
         img_barrier(rcb, replay_cases[i].img->img, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         const VkRenderingAttachmentInfo ratt = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = replay_cases[i].img->view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingInfo rri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {.extent = {replay_cases[i].img->w,
                                      replay_cases[i].img->h}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &ratt,
         };
         PROC(CmdBeginRendering)(rcb, &rri);
         PROC(CmdClearAttachments)(rcb, 1, &catt, 1, &crect);
         CHECK(rcmd->state.fs2cs.pending_clear);
         PROC(CmdBindPipeline)(rcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               replay_cases[i].pipe0);
         set_vp_sc(rcb, replay_cases[i].img->w, replay_cases[i].img->h);
         PROC(CmdBindDescriptorSets)(rcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     gfx_layout, 0, 1, &ds_src, 0, NULL);
         PROC(CmdDraw)(rcb, 6, 1, 0, 0);
         CHECK(rcmd->state.fs2cs.pending && rcmd->state.fs2cs.pending_clear);
         CHECK(!rcmd->state.fs2cs.last_draw_captured);
         if (replay_cases[i].capture_state) {
            PROC(CmdBindDescriptorSets)(rcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        gfx_layout, 0, 1, &ds_64_b, 0, NULL);
            PROC(CmdBindPipeline)(rcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  replay_cases[i].pipe1);
            CHECK(rcmd->state.fs2cs.pending &&
                  rcmd->state.fs2cs.last_draw_captured);
         }
         PROC(CmdDraw)(rcb, replay_cases[i].draw1_verts, 1, 0, 0);
         CHECK(!rcmd->state.fs2cs.pending && !rcmd->state.fs2cs.pending_clear);
         PROC(CmdEndRendering)(rcb);
         img_barrier(rcb, replay_cases[i].img->img,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_GENERAL);

         CHECK(PROC(EndCommandBuffer)(rcb) == VK_SUCCESS);
         unsigned rvdm = 0, rcdm = 0, rfolded = 0, rmax = 0;
         count_streams(rcmd, &rvdm, &rcdm, &rfolded, &rmax);
         CHECK_MSG(rvdm == 1 && rcdm == 0, "8 i=%u vdm=%u cdm=%u", i, rvdm,
                   rcdm);
         if (clear_rect_fold_enabled && replay_cases[i].expect_fold) {
            CHECK_MSG(rfolded == 1 && rmax == 2,
                      "8 i=%u folded=%u max=%u", i, rfolded, rmax);
         } else {
            CHECK_MSG(rfolded == 0 && rmax >= 3,
                      "8 i=%u folded=%u max=%u", i, rfolded, rmax);
         }
         submit_ended_and_free(pool, rcb);
      }

      /* On M5 inside an open compute sandwich:
       * - pending subrect clear + tiny blended Draw 0 refuses at Draw 0 and
       *   folds the subrect clear onto VDM.
       * - pending subrect clear + opaque Draw 0 + tiny blended Draw 1 stays
       *   deferred on fs2cs in 1 coalesced CDM (base parity). */
      if (tiny_quad_prefers_render) {
         for (unsigned mode = 0; mode < 2; ++mode) {
            VkCommandBuffer mcb = begin_cb(pool);
            VK_FROM_HANDLE(hk_cmd_buffer, mcmd, mcb);
            const uint64_t mhits0 = dev->fs2cs.stats.hits;
            PROC(CmdBindPipeline)(mcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(mcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(mcb, 8, 8, 1);
            mem_barrier(mcb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            const VkRenderingAttachmentInfo matt = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
               .imageView = img_comp_a.view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
               .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            const VkRenderingInfo mri = {
               .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
               .renderArea = {.extent = {img_comp_a.w, img_comp_a.h}},
               .layerCount = 1,
               .colorAttachmentCount = 1,
               .pColorAttachments = &matt,
            };
            PROC(CmdBeginRendering)(mcb, &mri);
            PROC(CmdClearAttachments)(mcb, 1, &catt, 1, &crect);
            set_vp_sc(mcb, img_comp_a.w, img_comp_a.h);
            PROC(CmdBindDescriptorSets)(mcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        gfx_layout, 0, 1, &ds_comp_b, 0, NULL);
            if (mode == 0) {
               PROC(CmdBindPipeline)(mcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     pipe_unorm_q6_blend);
               PROC(CmdDraw)(mcb, 6, 1, 0, 0);
               CHECK(!mcmd->state.fs2cs.pending &&
                     !mcmd->state.fs2cs.pending_clear);
            } else {
               PROC(CmdBindPipeline)(mcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     pipe_unorm_q6_opaque);
               PROC(CmdDraw)(mcb, 6, 1, 0, 0);
               CHECK(mcmd->state.fs2cs.pending &&
                     mcmd->state.fs2cs.pending_clear);
               PROC(CmdBindDescriptorSets)(mcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                           gfx_layout, 0, 1, &ds_src, 0, NULL);
               PROC(CmdBindPipeline)(mcb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     pipe_unorm_q6_blend);
               CHECK(mcmd->state.fs2cs.last_draw_captured);
               PROC(CmdDraw)(mcb, 6, 1, 0, 0);
               CHECK(mcmd->state.fs2cs.pending &&
                     !mcmd->state.fs2cs.tiny_blend_quad &&
                     mcmd->state.fs2cs.draw_count == 2);
            }
            PROC(CmdEndRendering)(mcb);
            mem_barrier(mcb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            PROC(CmdBindPipeline)(mcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  comp_pipe);
            PROC(CmdBindDescriptorSets)(mcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        comp_layout, 0, 1, &ds_cs_ab, 0, NULL);
            PROC(CmdDispatch)(mcb, 8, 8, 1);

            CHECK(PROC(EndCommandBuffer)(mcb) == VK_SUCCESS);
            unsigned mvdm = 0, mcdm = 0, mfolded = 0, mmax = 0;
            count_streams(mcmd, &mvdm, &mcdm, &mfolded, &mmax);
            if (mode == 0) {
               CHECK_MSG(mvdm == 1 && mcdm == 2 && mfolded == 1 && mmax == 1,
                         "8m mode=0 vdm=%u cdm=%u folded=%u max=%u", mvdm,
                         mcdm, mfolded, mmax);
               CHECK(dev->fs2cs.stats.hits == mhits0);
            } else {
               CHECK_MSG(mvdm == 0 && mcdm == 1 && mfolded == 0,
                         "8m mode=1 vdm=%u cdm=%u folded=%u", mvdm, mcdm,
                         mfolded);
               CHECK(dev->fs2cs.stats.hits == mhits0 + 1);
            }
            submit_ended_and_free(pool, mcb);
         }
      }
   }

   printf("g17p-fs2cs %s: PASS (hits=%" PRIu64 " coalesced=%" PRIu64
          " blend_refused=%" PRIu64 ")\n",
          agx_chip_name(dev->dev.chip), dev->fs2cs.stats.hits,
          dev->fs2cs.stats.coalesced,
          dev->fs2cs.stats.refusals[HK_FS2CS_REFUSE_BLEND]);

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, comp_pipe, NULL);
   PROC(DestroyPipeline)(device, pipe_srgb_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_srgb_q6_mask, NULL);
   PROC(DestroyPipeline)(device, pipe_srgb_q6_opaque, NULL);
   PROC(DestroyPipeline)(device, pipe_srgb_t3_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_bgra_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_bgra_srgb_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_rgb10a2_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_f16_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_f16_q6_opaque, NULL);
   PROC(DestroyPipeline)(device, pipe_unorm_q6_blend, NULL);
   PROC(DestroyPipeline)(device, pipe_unorm_q6_opaque, NULL);
   PROC(DestroyShaderModule)(device, vs_quad6, NULL);
   PROC(DestroyShaderModule)(device, vs_tri3, NULL);
   PROC(DestroyShaderModule)(device, fs_tex, NULL);
   PROC(DestroyShaderModule)(device, cs_work, NULL);
   PROC(DestroyPipelineLayout)(device, gfx_layout, NULL);
   PROC(DestroyPipelineLayout)(device, comp_layout, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, gfx_dsl, NULL);
   PROC(DestroyDescriptorSetLayout)(device, comp_dsl, NULL);
   destroy_image(&img_src);
   destroy_image(&img_64);
   destroy_image(&img_64_b);
   destroy_image(&img_128);
   destroy_image(&img_128_b);
   destroy_image(&img_256x64);
   destroy_image(&img_256x64_b);
   destroy_image(&img_128x129);
   destroy_image(&img_129x128);
   destroy_image(&img_256);
   destroy_image(&img_512);
   destroy_image(&img_rgba_unorm);
   destroy_image(&img_bgra);
   destroy_image(&img_bgra_srgb);
   destroy_image(&img_rgb10a2);
   destroy_image(&img_f16);
   destroy_image(&img_comp_a);
   destroy_image(&img_comp_b);
   PROC(DestroySampler)(device, sampler, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
