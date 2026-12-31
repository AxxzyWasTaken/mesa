/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_ACCELERATION_STRUCTURE_H
#define HK_ACCELERATION_STRUCTURE_H

#include "hk_agx3_as_format.h"
#include "hk_bvh.h"

#include "vk_acceleration_structure.h"
#include "vk_queue.h"
#include "vk_sync.h"

struct hk_device;
struct hk_cmd_buffer;
struct hk_queue;
struct agx_scs_layout_gen2;
struct vk_buffer;

#define HK_GEN1_AS_TABLE_STACK_WAITS 16u

struct hk_gen1_as_table_submit_ctx {
   bool active;
   bool wait_added;
   uint64_t target_gen;
   struct vk_queue_submit wrapped_submit;
   struct vk_sync_wait stack_waits[HK_GEN1_AS_TABLE_STACK_WAITS];
   struct vk_sync_wait *heap_waits;
};

VkResult hk_gen1_as_table_submit_prepare(
   struct hk_device *dev, struct hk_queue *queue,
   struct vk_queue_submit *submit,
   struct hk_gen1_as_table_submit_ctx *ctx,
   struct vk_queue_submit **effective_out);
void hk_gen1_as_table_submit_retire(struct hk_device *dev,
                                    struct hk_queue *queue,
                                    struct hk_gen1_as_table_submit_ctx *ctx,
                                    VkResult submit_result);

bool hk_gen1_publish_buffer_as_addresses(struct hk_device *dev,
                                         const struct vk_buffer *buffer);
uint64_t hk_gen1_upload_as_table(struct hk_cmd_buffer *cmd);
uint64_t hk_gen1_as_metadata_addr(struct hk_cmd_buffer *cmd,
                                  struct vk_acceleration_structure *as);
struct hk_agx3_plan_args;

void hk_gen1_rq_finish(struct hk_device *dev);
void hk_host_as_device_finish(struct hk_device *dev);
VkResult hk_device_init_accel_struct_state(struct hk_device *device);
void hk_device_finish_accel_struct_state(struct hk_device *device);
struct hk_bvh_prewarm_spec;
unsigned hk_bvh_prewarm_collect_specs(struct hk_device *dev,
                                      struct hk_bvh_prewarm_spec *out,
                                      unsigned cap);
void hk_bvh_prewarm_start(struct hk_device *dev);
void hk_bvh_prewarm_finish(struct hk_device *dev);
void hk_bvh_prewarm_wait_name(struct hk_device *dev, const char *name);
void hk_bvh_prewarm_wait_common(struct vk_device *device,
                                enum vk_meta_object_key_type type,
                                uint32_t build_flags);
void hk_m5_as_buffer_bound(struct hk_device *dev, struct vk_buffer *buffer);

enum hk_bvh_prewarm_kind {
   HK_BVH_PREWARM_HK_SPV,
   HK_BVH_PREWARM_M5_SPV,
   HK_BVH_PREWARM_COMMON,
   HK_BVH_PREWARM_COMMON_SPV,
};

struct hk_bvh_prewarm_spec {
   enum hk_bvh_prewarm_kind kind;
   const char *name;
   enum vk_meta_object_key_type common_type;
   uint32_t build_flags;
   bool unaligned_dispatch;
   const uint32_t *spv;
   uint32_t spv_size;
   unsigned push_constant_size;
};

/* Plans, encodes and finalizes one triangle AS from common build IR, with
 * internal phase barriers and a GPU-written indirect node count. */
VkResult hk_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                                 const struct hk_agx3_plan_args *args,
                                 VkDeviceAddress node_status,
                                 VkDeviceAddress envelope_status,
                                 uint32_t slot_bias);
void hk_cmd_build_acceleration_structures(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides);

/* The SPIR-V that the node encoding and refit pipelines of each native AS
 * format are created from; hk_agx3_as_format_for_chip() selects the format.
 * GEN1 also has a triangle-pair encoder, M5 a batched one. */
const uint32_t *hk_agx3_node_encoder_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *hk_agx3_refit_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *hk_gen1_agx3_plan_spirv(bool fused, bool pairs, size_t *size_B);
const uint32_t *hk_gen1_agx3_node_encoder_spirv(bool pairs, size_t *size_B);
/* A GEN1 leaf or refit encoder program and its pipeline name. */
struct hk_gen1_program {
   const char *name;
   const uint32_t *code;
   size_t size_B;
};
/* Specialized direct triangle refit vertex-fetch modes for GEN1 BLASes. */
enum hk_agx3_direct_refit_mode {
   HK_AGX3_DIRECT_REFIT_GENERIC,
   HK_AGX3_DIRECT_REFIT_F32,
   HK_AGX3_DIRECT_REFIT_F16,
   HK_AGX3_DIRECT_REFIT_MODE_COUNT,
};

/* The GEN1 encoders that place triangle leaf records: quantized blocks first
 * (G16, G17), or records first (G15, hk_agx3_gen1_records_first(); HK_AGX3_LEAF_RECORD_SLOT_*). */
struct hk_gen1_leaf_programs {
   struct hk_gen1_program node, node_pairs, refit_encode,
      refit_encode_triangles, refit_encode_triangles_batched,
      refit_direct, refit_direct_f32, refit_direct_f16;
};
static inline const struct hk_gen1_program *
hk_gen1_direct_refit_program(const struct hk_gen1_leaf_programs *leaf,
                             enum hk_agx3_direct_refit_mode mode)
{
   switch (mode) {
   case HK_AGX3_DIRECT_REFIT_F32:
      return &leaf->refit_direct_f32;
   case HK_AGX3_DIRECT_REFIT_F16:
      return &leaf->refit_direct_f16;
   default:
      return &leaf->refit_direct;
   }
}
const struct hk_gen1_leaf_programs *hk_gen1_leaf_programs(bool records_first);
const uint32_t *hk_gen1_agx3_refit_spirv(size_t *size_B);
const uint32_t *hk_gen1_agx3_refit_top_spirv(size_t *size_B);
const uint32_t *hk_gen1_agx3_refit_encode_direct_spirv(size_t *size_B);
const uint32_t *hk_m5_agx3_node_encoder_spirv(size_t *size_B);
const uint32_t *hk_m5_agx3_refit_spirv(size_t *size_B);

void hk_agx3b_native_build_config(VkDevice device,
                                  struct vk_acceleration_structure_build_state *state);
uint64_t hk_gen1_ray_query_scs_layout_for(bool candidates);
uint64_t hk_gen1_ray_query_scs_layout(void);
uint64_t hk_gen1_query_state(struct hk_cmd_buffer *cmd,
                            const struct agx_scs_layout_gen2 *scs);

/* Writes one 64-bit property of a software-format (M1-M4) acceleration
 * structure to dst on the GPU (VkQueryType selects which). */
void hk_soft_as_write_property(VkCommandBuffer commandBuffer,
                               struct vk_acceleration_structure *as,
                               VkQueryType type, uint64_t dst);

#endif /* HK_ACCELERATION_STRUCTURE_H */
