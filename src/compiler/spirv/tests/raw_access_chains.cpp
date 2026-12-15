/*
 * Copyright © 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "helpers.h"
#include "compiler/nir/nir_builder.h"

#include <vector>

class RawAccessChainsTest : public spirv_test {
protected:
   void SetUp()
   {
      spirv_caps.RawAccessChainsNV = true;
      spirv_caps.Int16 = true;
      spirv_caps.Int64 = true;
      spirv_caps.StorageBuffer16BitAccess = true;
      spirv_caps.PhysicalStorageBufferAddresses = true;
      spirv_caps.ShaderNonUniform = true;
      spirv_caps.VariablePointersStorageBuffer = true;
      spirv_caps.UntypedPointersKHR = true;

      spirv_options.ssbo_addr_format = nir_address_format_64bit_bounded_global;
      spirv_options.ubo_addr_format = nir_address_format_64bit_bounded_global;
      spirv_options.phys_ssbo_addr_format = nir_address_format_64bit_global;
      spirv_options.min_ssbo_alignment = 16;
      spirv_options.min_ubo_alignment = 16;

      nir_options.has_load_global_bounded = true;
   }

   unsigned count_intrinsics(nir_intrinsic_op op)
   {
      unsigned count = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
      return count;
   }

   unsigned count_alu(nir_op op)
   {
      unsigned count = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               count++;
         }
      }
      return count;
   }

   nir_intrinsic_instr *find_ssbo_deref_intrinsic(nir_intrinsic_op op,
                                                  unsigned index = 0)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != op)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
            if (!deref || !nir_deref_mode_is(deref, nir_var_mem_ssbo))
               continue;
            if (index == 0)
               return in;
            index--;
         }
      }
      return NULL;
   }

   unsigned count_ifs()
   {
      unsigned count = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            count++;
      }
      return count;
   }
};

/* Validated with spirv-as/spirv-val --target-env vulkan1.3:
 * StorageBuffer OpRawAccessChainNV (stride=24, idx=gid.x, offset=8,
 * RobustnessPerElementNV) uvec4 load + store (Aligned 4).
 */
static const uint32_t spv_per_element_ssbo[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000017, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
   0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
   0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
   0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
   0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
   0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000a, 0x00000009, 0x00000003, 0x00040017,
   0x0000000b, 0x00000009, 0x00000004, 0x0003001d, 0x00000005, 0x00000009, 0x0003001e, 0x00000006,
   0x00000005, 0x00040020, 0x0000000c, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c,
   0x0000000b, 0x00040020, 0x0000000e, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000e, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000c, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000c, 0x00000004,
   0x0000000c, 0x0004002b, 0x00000009, 0x0000000f, 0x00000018, 0x0004002b, 0x00000009, 0x00000010,
   0x00000008, 0x00050036, 0x00000007, 0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x00000011,
   0x0004003d, 0x0000000a, 0x00000012, 0x00000002, 0x00050051, 0x00000009, 0x00000013, 0x00000012,
   0x00000000, 0x00081516, 0x0000000d, 0x00000014, 0x00000003, 0x0000000f, 0x00000013, 0x00000010,
   0x00000002, 0x0006003d, 0x0000000b, 0x00000015, 0x00000014, 0x00000002, 0x00000004, 0x00081516,
   0x0000000d, 0x00000016, 0x00000004, 0x0000000f, 0x00000013, 0x00000010, 0x00000002, 0x0005003e,
   0x00000016, 0x00000015, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

/* Validated with spirv-as/spirv-val --target-env vulkan1.3:
 * StorageBuffer OpRawAccessChainNV (stride=0, idx=0, offset=gid.x,
 * RobustnessPerComponentNV) uvec4 load + store (Aligned 4).
 */
static const uint32_t spv_per_component_bab[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000016, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
   0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
   0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
   0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
   0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
   0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000a, 0x00000009, 0x00000003, 0x00040017,
   0x0000000b, 0x00000009, 0x00000004, 0x0003001d, 0x00000005, 0x00000009, 0x0003001e, 0x00000006,
   0x00000005, 0x00040020, 0x0000000c, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c,
   0x0000000b, 0x00040020, 0x0000000e, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000e, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000c, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000c, 0x00000004,
   0x0000000c, 0x0004002b, 0x00000009, 0x0000000f, 0x00000000, 0x00050036, 0x00000007, 0x00000001,
   0x00000000, 0x00000008, 0x000200f8, 0x00000010, 0x0004003d, 0x0000000a, 0x00000011, 0x00000002,
   0x00050051, 0x00000009, 0x00000012, 0x00000011, 0x00000000, 0x00081516, 0x0000000d, 0x00000013,
   0x00000003, 0x0000000f, 0x0000000f, 0x00000012, 0x00000001, 0x0006003d, 0x0000000b, 0x00000014,
   0x00000013, 0x00000002, 0x00000004, 0x00081516, 0x0000000d, 0x00000015, 0x00000004, 0x0000000f,
   0x0000000f, 0x00000012, 0x00000001, 0x0005003e, 0x00000015, 0x00000014, 0x00000002, 0x00000004,
   0x000100fd, 0x00010038,
};

/* Validated with spirv-as/spirv-val --target-env vulkan1.1:
 * Uniform BufferBlock OpRawAccessChainNV (stride=20, idx=gid.x, offset=2,
 * RobustnessPerElementNV) u16vec2 load + store (Aligned 2).
 */
static const uint32_t spv_uniform_buffer_block_u16[] = {
   0x07230203, 0x00010300, 0x00070000, 0x00000018, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00000016, 0x00020011, 0x00001151, 0x00020011, 0x00001526, 0x0007000a, 0x5f565053, 0x5f52484b,
   0x69623631, 0x74735f74, 0x6761726f, 0x00000065, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761,
   0x73656363, 0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f,
   0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047,
   0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004, 0x00000003, 0x00050048, 0x00000004,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000005, 0x00000022, 0x00000000, 0x00040047,
   0x00000005, 0x00000021, 0x00000000, 0x00040047, 0x00000006, 0x00000022, 0x00000000, 0x00040047,
   0x00000006, 0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007,
   0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x00040015, 0x0000000a, 0x00000010, 0x00000000,
   0x00040017, 0x0000000b, 0x00000009, 0x00000003, 0x00040017, 0x0000000c, 0x0000000a, 0x00000002,
   0x0003001d, 0x00000003, 0x00000009, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x0000000d,
   0x00000002, 0x00000004, 0x00040020, 0x0000000e, 0x00000002, 0x0000000c, 0x00040020, 0x0000000f,
   0x00000001, 0x0000000b, 0x0004003b, 0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d,
   0x00000005, 0x00000002, 0x0004003b, 0x0000000d, 0x00000006, 0x00000002, 0x0004002b, 0x00000009,
   0x00000010, 0x00000014, 0x0004002b, 0x00000009, 0x00000011, 0x00000002, 0x00050036, 0x00000007,
   0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x00000012, 0x0004003d, 0x0000000b, 0x00000013,
   0x00000002, 0x00050051, 0x00000009, 0x00000014, 0x00000013, 0x00000000, 0x00081516, 0x0000000e,
   0x00000015, 0x00000005, 0x00000010, 0x00000014, 0x00000011, 0x00000002, 0x0006003d, 0x0000000c,
   0x00000016, 0x00000015, 0x00000002, 0x00000002, 0x00081516, 0x0000000e, 0x00000017, 0x00000006,
   0x00000010, 0x00000014, 0x00000011, 0x00000002, 0x0005003e, 0x00000017, 0x00000016, 0x00000002,
   0x00000002, 0x000100fd, 0x00010038,
};

/* Validated with spirv-as/spirv-val --target-env vulkan1.3:
 * PhysicalStorageBuffer OpRawAccessChainNV (stride=16, idx=gid.x, offset=gid.y)
 * uvec4 load + store (Aligned 4), no robustness operands.
 */
static const uint32_t spv_phys_ssbo_64bit[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000020, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x0000000b, 0x00020011, 0x000014e3, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e,
   0x615f7761, 0x73656363, 0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
   0x0007000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00060010,
   0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b,
   0x0000001c, 0x00040047, 0x00000004, 0x00000006, 0x00000004, 0x00030047, 0x00000005, 0x00000002,
   0x00050048, 0x00000005, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000006, 0x00000002,
   0x00050048, 0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000006, 0x00000001,
   0x00000023, 0x00000008, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040015, 0x0000000a, 0x00000040, 0x00000000, 0x00040017,
   0x0000000b, 0x00000009, 0x00000003, 0x00040017, 0x0000000c, 0x00000009, 0x00000004, 0x0003001d,
   0x00000004, 0x00000009, 0x0003001e, 0x00000005, 0x00000004, 0x00040020, 0x0000000d, 0x000014e5,
   0x00000005, 0x00040020, 0x0000000e, 0x000014e5, 0x0000000c, 0x0004001e, 0x00000006, 0x0000000d,
   0x0000000d, 0x00040020, 0x0000000f, 0x00000009, 0x00000006, 0x00040020, 0x00000010, 0x00000009,
   0x0000000d, 0x00040020, 0x00000011, 0x00000001, 0x0000000b, 0x0004003b, 0x00000011, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000f, 0x00000003, 0x00000009, 0x0004002b, 0x00000009, 0x00000012,
   0x00000000, 0x0004002b, 0x00000009, 0x00000013, 0x00000001, 0x0004002b, 0x00000009, 0x00000014,
   0x00000010, 0x00050036, 0x00000007, 0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x00000015,
   0x0004003d, 0x0000000b, 0x00000016, 0x00000002, 0x00050051, 0x00000009, 0x00000017, 0x00000016,
   0x00000000, 0x00050051, 0x00000009, 0x00000018, 0x00000016, 0x00000001, 0x00050041, 0x00000010,
   0x00000019, 0x00000003, 0x00000012, 0x0004003d, 0x0000000d, 0x0000001a, 0x00000019, 0x00050041,
   0x00000010, 0x0000001b, 0x00000003, 0x00000013, 0x0004003d, 0x0000000d, 0x0000001c, 0x0000001b,
   0x00071516, 0x0000000e, 0x0000001d, 0x0000001a, 0x00000014, 0x00000017, 0x00000018, 0x0006003d,
   0x0000000c, 0x0000001e, 0x0000001d, 0x00000002, 0x00000004, 0x00071516, 0x0000000e, 0x0000001f,
   0x0000001c, 0x00000014, 0x00000017, 0x00000018, 0x0005003e, 0x0000001f, 0x0000001e, 0x00000002,
   0x00000004, 0x000100fd, 0x00010038,
};

/* Validated with spirv-as/spirv-val --target-env vulkan1.3:
 * StorageBuffer OpRawAccessChainNV decorated with NonUniform, NonWritable,
 * and Coherent.
 */
static const uint32_t spv_nonuniform_decorations[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000017, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x000014b5, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363,
   0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005,
   0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001,
   0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c,
   0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048,
   0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000,
   0x00040047, 0x00000003, 0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000,
   0x00040047, 0x00000004, 0x00000021, 0x00000001, 0x00030047, 0x00000007, 0x000014b4, 0x00030047,
   0x00000007, 0x00000018, 0x00030047, 0x00000007, 0x00000017, 0x00020013, 0x00000008, 0x00030021,
   0x00000009, 0x00000008, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017, 0x0000000b,
   0x0000000a, 0x00000003, 0x00040017, 0x0000000c, 0x0000000a, 0x00000004, 0x0003001d, 0x00000005,
   0x0000000a, 0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x0000000d, 0x0000000c, 0x00000006,
   0x00040020, 0x0000000e, 0x0000000c, 0x0000000c, 0x00040020, 0x0000000f, 0x00000001, 0x0000000b,
   0x0004003b, 0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d, 0x00000003, 0x0000000c,
   0x0004003b, 0x0000000d, 0x00000004, 0x0000000c, 0x0004002b, 0x0000000a, 0x00000010, 0x00000010,
   0x0004002b, 0x0000000a, 0x00000011, 0x00000000, 0x00050036, 0x00000008, 0x00000001, 0x00000000,
   0x00000009, 0x000200f8, 0x00000012, 0x0004003d, 0x0000000b, 0x00000013, 0x00000002, 0x00050051,
   0x0000000a, 0x00000014, 0x00000013, 0x00000000, 0x00081516, 0x0000000e, 0x00000007, 0x00000003,
   0x00000010, 0x00000014, 0x00000011, 0x00000002, 0x0006003d, 0x0000000c, 0x00000015, 0x00000007,
   0x00000002, 0x00000010, 0x00081516, 0x0000000e, 0x00000016, 0x00000004, 0x00000010, 0x00000014,
   0x00000011, 0x00000002, 0x0005003e, 0x00000016, 0x00000015, 0x00000002, 0x00000010, 0x000100fd,
   0x00010038,
};

TEST_F(RawAccessChainsTest, StorageBufferPerElementLoadStore)
{
   get_nir(ARRAY_SIZE(spv_per_element_ssbo), spv_per_element_ssbo);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   nir_intrinsic_instr *store_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_store_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   ASSERT_NE(store_deref, nullptr);
   EXPECT_EQ(load_deref->num_components, 4u);
   EXPECT_EQ(store_deref->num_components, 4u);
   EXPECT_TRUE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_TRUE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_FALSE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_COMPONENT);
   EXPECT_FALSE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_COMPONENT);

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_ssbo,
                                     nir_address_format_64bit_bounded_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");

   /* RobustnessPerElementNV preserves vector load_global_bounded and a single
    * whole-vector guarded store_global instead of scalarizing per component. */
   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global_bounded), 1u);
   nir_intrinsic_instr *load = find_intrinsic(nir_intrinsic_load_global_bounded, 0);
   ASSERT_NE(load, nullptr);
   EXPECT_EQ(load->num_components, 4u);
   EXPECT_EQ(load->def.bit_size, 32u);
   EXPECT_EQ(nir_intrinsic_align_mul(load), 4u);
   EXPECT_TRUE(nir_intrinsic_access(load) & ACCESS_ROBUST_PER_ELEMENT);

   EXPECT_EQ(count_intrinsics(nir_intrinsic_store_global), 1u);
   EXPECT_EQ(count_ifs(), 1u);
   EXPECT_EQ(count_alu(nir_op_usub_sat), 1u);
   nir_intrinsic_instr *store = find_intrinsic(nir_intrinsic_store_global, 0);
   ASSERT_NE(store, nullptr);
   EXPECT_EQ(store->num_components, 4u);
   EXPECT_EQ(nir_intrinsic_align_mul(store), 4u);
   EXPECT_TRUE(nir_intrinsic_access(store) & ACCESS_ROBUST_PER_ELEMENT);
}

TEST_F(RawAccessChainsTest, StorageBufferPerComponentLoadStore)
{
   get_nir(ARRAY_SIZE(spv_per_component_bab), spv_per_component_bab);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   nir_intrinsic_instr *store_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_store_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   ASSERT_NE(store_deref, nullptr);
   EXPECT_FALSE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_FALSE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_TRUE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_COMPONENT);
   EXPECT_TRUE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_COMPONENT);

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_ssbo,
                                     nir_address_format_64bit_bounded_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");

   /* RobustnessPerComponentNV scalarizes into 4 per-component checked accesses. */
   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global_bounded), 4u);
   EXPECT_EQ(count_intrinsics(nir_intrinsic_store_global), 4u);
   EXPECT_EQ(count_ifs(), 4u);
}

TEST_F(RawAccessChainsTest, UniformBufferBlockStrideAndUnalignedOffset)
{
   get_nir(ARRAY_SIZE(spv_uniform_buffer_block_u16), spv_uniform_buffer_block_u16);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   EXPECT_EQ(load_deref->num_components, 2u);
   EXPECT_EQ(load_deref->def.bit_size, 16u);
   EXPECT_TRUE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_ELEMENT);

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_ssbo,
                                     nir_address_format_64bit_bounded_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");

   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global_bounded), 1u);
   nir_intrinsic_instr *load = find_intrinsic(nir_intrinsic_load_global_bounded, 0);
   ASSERT_NE(load, nullptr);
   EXPECT_EQ(load->num_components, 2u);
   EXPECT_EQ(load->def.bit_size, 16u);
   EXPECT_EQ(nir_intrinsic_align_mul(load), 2u);
}

TEST_F(RawAccessChainsTest, PhysicalStorageBuffer64BitUnsignedMath)
{
   get_nir(ARRAY_SIZE(spv_phys_ssbo_64bit), spv_phys_ssbo_64bit);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_global,
                                     nir_address_format_64bit_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");

   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global), 1u);
   EXPECT_EQ(count_intrinsics(nir_intrinsic_store_global), 1u);

   /* 32-bit unsigned Index and Offset must be zero-extended (u2u64), never
    * sign-extended (i2i64), on 64-bit PhysicalStorageBuffer addresses. */
   EXPECT_GE(count_alu(nir_op_u2u64), 2u);
   EXPECT_EQ(count_alu(nir_op_i2i64), 0u);
}

TEST_F(RawAccessChainsTest, NonUniformAndDecorationsPropagation)
{
   get_nir(ARRAY_SIZE(spv_nonuniform_decorations), spv_nonuniform_decorations);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   const enum gl_access_qualifier acc = nir_intrinsic_access(load_deref);
   EXPECT_TRUE(acc & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_TRUE(acc & ACCESS_NON_UNIFORM);
   EXPECT_TRUE(acc & ACCESS_NON_WRITEABLE);
   EXPECT_TRUE(acc & ACCESS_COHERENT);
}

TEST_F(RawAccessChainsTest, InvalidCombinationsRejected)
{
   /* 1. Mutually exclusive PerComponentNV | PerElementNV must be rejected. */
   {
      std::vector<uint32_t> bad(spv_per_element_ssbo,
                                spv_per_element_ssbo + ARRAY_SIZE(spv_per_element_ssbo));
      bool patched = false;
      for (size_t i = 5; i + 7 < bad.size();) {
         uint32_t op = bad[i] & 0xffffu;
         uint32_t wc = bad[i] >> 16;
         if (op == 5398 && wc == 8) {
            bad[i + 7] = 0x3u; /* PerComponentNV | PerElementNV */
            patched = true;
            break;
         }
         i += wc;
      }
      ASSERT_TRUE(patched);
      get_nir(bad.size(), bad.data());
      EXPECT_EQ(shader, nullptr);
   }

   /* 2. PerElementNV with Stride == 0 must be rejected. */
   {
      std::vector<uint32_t> bad(spv_per_component_bab,
                                spv_per_component_bab + ARRAY_SIZE(spv_per_component_bab));
      bool patched = false;
      for (size_t i = 5; i + 7 < bad.size();) {
         uint32_t op = bad[i] & 0xffffu;
         uint32_t wc = bad[i] >> 16;
         if (op == 5398 && wc == 8) {
            bad[i + 7] = 0x2u; /* PerElementNV on stride=0 */
            patched = true;
            break;
         }
         i += wc;
      }
      ASSERT_TRUE(patched);
      get_nir(bad.size(), bad.data());
      EXPECT_EQ(shader, nullptr);
   }

   /* 3. Reserved RawAccessChainOperands bit (0x4) must be rejected. */
   {
      std::vector<uint32_t> bad(spv_per_element_ssbo,
                                spv_per_element_ssbo + ARRAY_SIZE(spv_per_element_ssbo));
      bool patched = false;
      for (size_t i = 5; i + 7 < bad.size();) {
         uint32_t op = bad[i] & 0xffffu;
         uint32_t wc = bad[i] >> 16;
         if (op == 5398 && wc == 8) {
            bad[i + 7] = 0x4u; /* reserved operand bit */
            patched = true;
            break;
         }
         i += wc;
      }
      ASSERT_TRUE(patched);
      get_nir(bad.size(), bad.data());
      EXPECT_EQ(shader, nullptr);
   }

   /* 4. Float Index and float Offset must be rejected. */
   static const uint32_t spv_float_index_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000011, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
      0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004, 0x00000002, 0x00050048,
      0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002, 0x00000022, 0x00000000,
      0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005, 0x00030021, 0x00000006,
      0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000020,
      0x0003001d, 0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x00000009,
      0x0000000c, 0x00000004, 0x00040020, 0x0000000a, 0x0000000c, 0x00000007, 0x0004003b, 0x00000009,
      0x00000002, 0x0000000c, 0x0004002b, 0x00000007, 0x0000000b, 0x00000000, 0x0004002b, 0x00000007,
      0x0000000c, 0x00000004, 0x0004002b, 0x00000008, 0x0000000d, 0x3f800000, 0x00050036, 0x00000005,
      0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000e, 0x00081516, 0x0000000a, 0x0000000f,
      0x00000002, 0x0000000c, 0x0000000d, 0x0000000b, 0x00000002, 0x0006003d, 0x00000007, 0x00000010,
      0x0000000f, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_float_index_rawac), spv_float_index_rawac);
   EXPECT_EQ(shader, nullptr);

   static const uint32_t spv_float_offset_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000011, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
      0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004, 0x00000002, 0x00050048,
      0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002, 0x00000022, 0x00000000,
      0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005, 0x00030021, 0x00000006,
      0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000020,
      0x0003001d, 0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x00000009,
      0x0000000c, 0x00000004, 0x00040020, 0x0000000a, 0x0000000c, 0x00000007, 0x0004003b, 0x00000009,
      0x00000002, 0x0000000c, 0x0004002b, 0x00000007, 0x0000000b, 0x00000000, 0x0004002b, 0x00000007,
      0x0000000c, 0x00000004, 0x0004002b, 0x00000008, 0x0000000d, 0x3f800000, 0x00050036, 0x00000005,
      0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000e, 0x00081516, 0x0000000a, 0x0000000f,
      0x00000002, 0x0000000c, 0x0000000b, 0x0000000d, 0x00000002, 0x0006003d, 0x00000007, 0x00000010,
      0x0000000f, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_float_offset_rawac), spv_float_offset_rawac);
   EXPECT_EQ(shader, nullptr);
}

TEST_F(RawAccessChainsTest, UntypedBaseRejectedWithoutCrash)
{
   static const uint32_t spv_untyped_base_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000000f, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001179, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x5f52484b, 0x79746e75, 0x5f646570,
      0x6e696f70, 0x73726574, 0x00000000, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363,
      0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
      0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004,
      0x00000002, 0x00050048, 0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002,
      0x00000022, 0x00000000, 0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005,
      0x00030021, 0x00000006, 0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x0003001d,
      0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00031141, 0x00000008, 0x0000000c,
      0x00040020, 0x00000009, 0x0000000c, 0x00000007, 0x00051142, 0x00000008, 0x00000002, 0x0000000c,
      0x00000004, 0x0004002b, 0x00000007, 0x0000000a, 0x00000000, 0x0004002b, 0x00000007, 0x0000000b,
      0x00000004, 0x00050036, 0x00000005, 0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000c,
      0x00081516, 0x00000009, 0x0000000d, 0x00000002, 0x0000000b, 0x0000000a, 0x0000000a, 0x00000002,
      0x0006003d, 0x00000007, 0x0000000e, 0x0000000d, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_untyped_base_rawac), spv_untyped_base_rawac);
   EXPECT_EQ(shader, nullptr);
}

TEST_F(RawAccessChainsTest, SelectMixedRobustnessPrefersPerComponent)
{
   /* Validated with spirv-as/spirv-val --target-env vulkan1.3:
    * OpSelect combining RobustnessPerElementNV and RobustnessPerComponentNV.
    */
   static const uint32_t spv_select_mixed_robustness[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001159, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363,
      0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001,
      0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c,
      0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048,
      0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000,
      0x00040047, 0x00000003, 0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000,
      0x00040047, 0x00000004, 0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008,
      0x00000007, 0x00020014, 0x00000009, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017,
      0x0000000b, 0x0000000a, 0x00000003, 0x00040017, 0x0000000c, 0x0000000a, 0x00000004, 0x0003001d,
      0x00000005, 0x0000000a, 0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x0000000d, 0x0000000c,
      0x00000006, 0x00040020, 0x0000000e, 0x0000000c, 0x0000000c, 0x00040020, 0x0000000f, 0x00000001,
      0x0000000b, 0x0004003b, 0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d, 0x00000003,
      0x0000000c, 0x0004003b, 0x0000000d, 0x00000004, 0x0000000c, 0x0004002b, 0x0000000a, 0x00000010,
      0x00000000, 0x0004002b, 0x0000000a, 0x00000011, 0x00000010, 0x00050036, 0x00000007, 0x00000001,
      0x00000000, 0x00000008, 0x000200f8, 0x00000012, 0x0004003d, 0x0000000b, 0x00000013, 0x00000002,
      0x00050051, 0x0000000a, 0x00000014, 0x00000013, 0x00000000, 0x000500aa, 0x00000009, 0x00000015,
      0x00000014, 0x00000010, 0x00081516, 0x0000000e, 0x00000016, 0x00000003, 0x00000011, 0x00000014,
      0x00000010, 0x00000002, 0x00081516, 0x0000000e, 0x00000017, 0x00000003, 0x00000010, 0x00000010,
      0x00000014, 0x00000001, 0x000600a9, 0x0000000e, 0x00000018, 0x00000015, 0x00000016, 0x00000017,
      0x0006003d, 0x0000000c, 0x00000019, 0x00000018, 0x00000002, 0x00000004, 0x00081516, 0x0000000e,
      0x0000001a, 0x00000004, 0x00000011, 0x00000014, 0x00000010, 0x00000002, 0x00081516, 0x0000000e,
      0x0000001b, 0x00000004, 0x00000010, 0x00000010, 0x00000014, 0x00000001, 0x000600a9, 0x0000000e,
      0x0000001c, 0x00000015, 0x0000001a, 0x0000001b, 0x0005003e, 0x0000001c, 0x00000019, 0x00000002,
      0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_select_mixed_robustness), spv_select_mixed_robustness);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   nir_intrinsic_instr *store_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_store_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   ASSERT_NE(store_deref, nullptr);
   EXPECT_TRUE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_COMPONENT);
   EXPECT_FALSE(nir_intrinsic_access(load_deref) & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_TRUE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_COMPONENT);
   EXPECT_FALSE(nir_intrinsic_access(store_deref) & ACCESS_ROBUST_PER_ELEMENT);

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_ssbo,
                                     nir_address_format_64bit_bounded_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");

   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global_bounded), 4u);
   EXPECT_EQ(count_intrinsics(nir_intrinsic_store_global), 4u);
   EXPECT_EQ(count_ifs(), 4u);
}

TEST_F(RawAccessChainsTest, PhiMixedRobustnessPrefersPerComponent)
{
   /* Validated with spirv-as/spirv-val --target-env vulkan1.3:
    * OpPhi combining NonUniform RobustnessPerElementNV and
    * RobustnessPerComponentNV.
    */
   static const uint32_t spv_phi_mixed_robustness[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000001e, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001159, 0x00020011, 0x000014b5, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e,
      0x615f7761, 0x73656363, 0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
      0x0008000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004,
      0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002,
      0x0000000b, 0x0000001c, 0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006,
      0x00000002, 0x00050048, 0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003,
      0x00000022, 0x00000000, 0x00040047, 0x00000003, 0x00000021, 0x00000000, 0x00040047, 0x00000004,
      0x00000022, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000001, 0x00030047, 0x00000007,
      0x000014b4, 0x00020013, 0x00000008, 0x00030021, 0x00000009, 0x00000008, 0x00020014, 0x0000000a,
      0x00040015, 0x0000000b, 0x00000020, 0x00000000, 0x00040017, 0x0000000c, 0x0000000b, 0x00000003,
      0x00040017, 0x0000000d, 0x0000000b, 0x00000004, 0x0003001d, 0x00000005, 0x0000000b, 0x0003001e,
      0x00000006, 0x00000005, 0x00040020, 0x0000000e, 0x0000000c, 0x00000006, 0x00040020, 0x0000000f,
      0x0000000c, 0x0000000d, 0x00040020, 0x00000010, 0x00000001, 0x0000000c, 0x0004003b, 0x00000010,
      0x00000002, 0x00000001, 0x0004003b, 0x0000000e, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000e,
      0x00000004, 0x0000000c, 0x0004002b, 0x0000000b, 0x00000011, 0x00000000, 0x0004002b, 0x0000000b,
      0x00000012, 0x00000010, 0x00050036, 0x00000008, 0x00000001, 0x00000000, 0x00000009, 0x000200f8,
      0x00000013, 0x0004003d, 0x0000000c, 0x00000014, 0x00000002, 0x00050051, 0x0000000b, 0x00000015,
      0x00000014, 0x00000000, 0x000500aa, 0x0000000a, 0x00000016, 0x00000015, 0x00000011, 0x000300f7,
      0x00000017, 0x00000000, 0x000400fa, 0x00000016, 0x00000018, 0x00000019, 0x000200f8, 0x00000018,
      0x00081516, 0x0000000f, 0x00000007, 0x00000003, 0x00000012, 0x00000015, 0x00000011, 0x00000002,
      0x000200f9, 0x00000017, 0x000200f8, 0x00000019, 0x00081516, 0x0000000f, 0x0000001a, 0x00000003,
      0x00000011, 0x00000011, 0x00000015, 0x00000001, 0x000200f9, 0x00000017, 0x000200f8, 0x00000017,
      0x000700f5, 0x0000000f, 0x0000001b, 0x00000007, 0x00000018, 0x0000001a, 0x00000019, 0x0006003d,
      0x0000000d, 0x0000001c, 0x0000001b, 0x00000002, 0x00000004, 0x00081516, 0x0000000f, 0x0000001d,
      0x00000004, 0x00000012, 0x00000015, 0x00000011, 0x00000002, 0x0005003e, 0x0000001d, 0x0000001c,
      0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_phi_mixed_robustness), spv_phi_mixed_robustness);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_deref =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   ASSERT_NE(load_deref, nullptr);
   const enum gl_access_qualifier acc = nir_intrinsic_access(load_deref);
   EXPECT_TRUE(acc & ACCESS_ROBUST_PER_COMPONENT);
   EXPECT_FALSE(acc & ACCESS_ROBUST_PER_ELEMENT);
   EXPECT_TRUE(acc & ACCESS_NON_UNIFORM);

   ASSERT_TRUE(nir_lower_explicit_io(shader, nir_var_mem_ssbo,
                                     nir_address_format_64bit_bounded_global));
   nir_validate_shader(shader, "after nir_lower_explicit_io");
   EXPECT_EQ(count_intrinsics(nir_intrinsic_load_global_bounded), 4u);
}

TEST_F(RawAccessChainsTest, AliasedDecorationClearsInheritedRestrict)
{
   /* Validated with spirv-as/spirv-val --target-env vulkan1.3:
    * Restrict-decorated pointer followed by Aliased-decorated derived pointer.
    */
   static const uint32_t spv_aliased_clears_restrict[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000019, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
      0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
      0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
      0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
      0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
      0x00000021, 0x00000001, 0x00030047, 0x00000007, 0x00000013, 0x00030047, 0x00000008, 0x00000014,
      0x00020013, 0x00000009, 0x00030021, 0x0000000a, 0x00000009, 0x00040015, 0x0000000b, 0x00000020,
      0x00000000, 0x00040017, 0x0000000c, 0x0000000b, 0x00000003, 0x0003001d, 0x00000005, 0x0000000b,
      0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x0000000d, 0x0000000c, 0x00000006, 0x00040020,
      0x0000000e, 0x0000000c, 0x0000000b, 0x00040020, 0x0000000f, 0x00000001, 0x0000000c, 0x0004003b,
      0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d, 0x00000003, 0x0000000c, 0x0004003b,
      0x0000000d, 0x00000004, 0x0000000c, 0x0004002b, 0x0000000b, 0x00000010, 0x00000000, 0x0004002b,
      0x0000000b, 0x00000011, 0x00000004, 0x00050036, 0x00000009, 0x00000001, 0x00000000, 0x0000000a,
      0x000200f8, 0x00000012, 0x0004003d, 0x0000000c, 0x00000013, 0x00000002, 0x00050051, 0x0000000b,
      0x00000014, 0x00000013, 0x00000000, 0x00081516, 0x0000000e, 0x00000007, 0x00000003, 0x00000011,
      0x00000014, 0x00000010, 0x00000002, 0x00081516, 0x0000000e, 0x00000008, 0x00000007, 0x00000011,
      0x00000010, 0x00000010, 0x00000002, 0x0006003d, 0x0000000b, 0x00000015, 0x00000007, 0x00000002,
      0x00000004, 0x0006003d, 0x0000000b, 0x00000016, 0x00000008, 0x00000002, 0x00000004, 0x00050080,
      0x0000000b, 0x00000017, 0x00000015, 0x00000016, 0x00081516, 0x0000000e, 0x00000018, 0x00000004,
      0x00000011, 0x00000014, 0x00000010, 0x00000002, 0x0005003e, 0x00000018, 0x00000017, 0x00000002,
      0x00000004, 0x000100fd, 0x00010038,
   };
   get_nir(ARRAY_SIZE(spv_aliased_clears_restrict), spv_aliased_clears_restrict);
   ASSERT_NE(shader, nullptr);
   nir_validate_shader(shader, "after spirv_to_nir");

   nir_intrinsic_instr *load_res =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 0);
   nir_intrinsic_instr *load_ali =
      find_ssbo_deref_intrinsic(nir_intrinsic_load_deref, 1);
   ASSERT_NE(load_res, nullptr);
   ASSERT_NE(load_ali, nullptr);
   EXPECT_TRUE(nir_intrinsic_access(load_res) & ACCESS_RESTRICT);
   EXPECT_FALSE(nir_intrinsic_access(load_ali) & ACCESS_RESTRICT);
}
