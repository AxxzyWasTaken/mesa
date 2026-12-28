/*
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "util/memstream.h"

#include "helpers.h"

struct CooperativeMatrix : public spirv_test {
   void SetUp() {
     spirv_caps.CooperativeMatrixKHR = true;
     shader_text = NULL;
   }

   void TearDown() {
     free(shader_text);
   }

   // Prints the shader to a newly allocated null-terminated string, and
   // saves it into 'shader_text'. Returns NULL if resources were exhausted.
   char *to_string(nir_shader *shader) {
      free(shader_text);
      shader_text = NULL;
      size_t result_size = 0;
      struct u_memstream mem;
      if (u_memstream_open(&mem, &shader_text, &result_size)) {
         FILE * memf = u_memstream_get(&mem);
         nir_print_shader(shader, memf);
         u_memstream_close(&mem);
      }
      return shader_text;
   }

   char * shader_text;
};


TEST_F(CooperativeMatrix, VariableInitializer)
{
   // This module creates a cooperative matrix variable in Function storage
   // class with an initializer. spirv2nir should be able to print it,
   // including the initializer value.

   /*
   ; SPIR-V
   ; Version: 1.3
   ; Generator: Khronos SPIR-V Tools Assembler; 0
   ; Bound: 26
   ; Schema: 0
                  OpCapability Shader
                  OpCapability VulkanMemoryModel
                  OpCapability VulkanMemoryModelDeviceScope
                  OpCapability CooperativeMatrixKHR
                  OpExtension "SPV_KHR_vulkan_memory_model"
                  OpExtension "SPV_KHR_cooperative_matrix"
                  OpMemoryModel Logical Vulkan
                  OpEntryPoint GLCompute %main "main"
                  OpExecutionMode %main LocalSize 64 1 1
                  OpMemberName %buf_block_tint_explicit_layout 0 "inner"
                  OpName %buf_block_tint_explicit_layout "buf_block_tint_explicit_layout"
                  OpName %main "main"
                  OpName %m "m"
                  OpDecorate %_arr_float_uint_64 ArrayStride 4
                  OpMemberDecorate %buf_block_tint_explicit_layout 0 Offset 0
                  OpDecorate %buf_block_tint_explicit_layout Block
                  OpDecorate %5 DescriptorSet 0
                  OpDecorate %5 Binding 0
         %float = OpTypeFloat 32
          %uint = OpTypeInt 32 0
       %uint_64 = OpConstant %uint 64
   %_arr_float_uint_64 = OpTypeArray %float %uint_64
   %buf_block_tint_explicit_layout = OpTypeStruct %_arr_float_uint_64
   %_ptr_StorageBuffer_buf_block_tint_explicit_layout = OpTypePointer StorageBuffer %buf_block_tint_explicit_layout
             %5 = OpVariable %_ptr_StorageBuffer_buf_block_tint_explicit_layout StorageBuffer
          %void = OpTypeVoid
            %11 = OpTypeFunction %void
        %uint_3 = OpConstant %uint 3
        %uint_8 = OpConstant %uint 8
        %uint_2 = OpConstant %uint 2
            %15 = OpTypeCooperativeMatrixKHR %float %uint_3 %uint_8 %uint_8 %uint_2
   %_ptr_Function_15 = OpTypePointer Function %15
     %float_1_5 = OpConstant %float 1.5
            %18 = OpConstantComposite %15 %float_1_5
   %_ptr_StorageBuffer__arr_float_uint_64 = OpTypePointer StorageBuffer %_arr_float_uint_64
        %uint_0 = OpConstant %uint 0
   %_ptr_StorageBuffer_float = OpTypePointer StorageBuffer %float
          %main = OpFunction %void None %11
            %22 = OpLabel
             %m = OpVariable %_ptr_Function_15 Function %18
            %23 = OpLoad %15 %m None
            %24 = OpAccessChain %_ptr_StorageBuffer__arr_float_uint_64 %5 %uint_0
            %25 = OpAccessChain %_ptr_StorageBuffer_float %24 %uint_0
                  OpCooperativeMatrixStoreKHR %25 %23 %uint_0 %uint_8 NonPrivatePointer
                  OpReturn
                  OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010300, 0x00070000, 0x0000001a, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x000014e1, 0x00020011, 0x000014e2, 0x00020011,
      0x00001786, 0x0008000a, 0x5f565053, 0x5f52484b, 0x6b6c7576, 0x6d5f6e61,
      0x726f6d65, 0x6f6d5f79, 0x006c6564, 0x0008000a, 0x5f565053, 0x5f52484b,
      0x706f6f63, 0x74617265, 0x5f657669, 0x7274616d, 0x00007869, 0x0003000e,
      0x00000000, 0x00000003, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000040, 0x00000001,
      0x00000001, 0x00050006, 0x00000002, 0x00000000, 0x656e6e69, 0x00000072,
      0x000a0005, 0x00000002, 0x5f667562, 0x636f6c62, 0x69745f6b, 0x655f746e,
      0x696c7078, 0x5f746963, 0x6f79616c, 0x00007475, 0x00040005, 0x00000001,
      0x6e69616d, 0x00000000, 0x00030005, 0x00000003, 0x0000006d, 0x00040047,
      0x00000004, 0x00000006, 0x00000004, 0x00050048, 0x00000002, 0x00000000,
      0x00000023, 0x00000000, 0x00030047, 0x00000002, 0x00000002, 0x00040047,
      0x00000005, 0x00000022, 0x00000000, 0x00040047, 0x00000005, 0x00000021,
      0x00000000, 0x00030016, 0x00000006, 0x00000020, 0x00040015, 0x00000007,
      0x00000020, 0x00000000, 0x0004002b, 0x00000007, 0x00000008, 0x00000040,
      0x0004001c, 0x00000004, 0x00000006, 0x00000008, 0x0003001e, 0x00000002,
      0x00000004, 0x00040020, 0x00000009, 0x0000000c, 0x00000002, 0x0004003b,
      0x00000009, 0x00000005, 0x0000000c, 0x00020013, 0x0000000a, 0x00030021,
      0x0000000b, 0x0000000a, 0x0004002b, 0x00000007, 0x0000000c, 0x00000003,
      0x0004002b, 0x00000007, 0x0000000d, 0x00000008, 0x0004002b, 0x00000007,
      0x0000000e, 0x00000002, 0x00071168, 0x0000000f, 0x00000006, 0x0000000c,
      0x0000000d, 0x0000000d, 0x0000000e, 0x00040020, 0x00000010, 0x00000007,
      0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x3fc00000, 0x0004002c,
      0x0000000f, 0x00000012, 0x00000011, 0x00040020, 0x00000013, 0x0000000c,
      0x00000004, 0x0004002b, 0x00000007, 0x00000014, 0x00000000, 0x00040020,
      0x00000015, 0x0000000c, 0x00000006, 0x00050036, 0x0000000a, 0x00000001,
      0x00000000, 0x0000000b, 0x000200f8, 0x00000016, 0x0005003b, 0x00000010,
      0x00000003, 0x00000007, 0x00000012, 0x0005003d, 0x0000000f, 0x00000017,
      0x00000003, 0x00000000, 0x00050041, 0x00000013, 0x00000018, 0x00000005,
      0x00000014, 0x00050041, 0x00000015, 0x00000019, 0x00000018, 0x00000014,
      0x0006116a, 0x00000019, 0x00000017, 0x00000014, 0x0000000d, 0x00000020,
      0x000100fd, 0x00010038,
   };
   get_nir(sizeof(words) / sizeof(words[0]), words);
   ASSERT_TRUE(shader);

   char *text = to_string(shader);
   const char* expected = "m = { coopmat<float, SCOPE_SUBGROUP, 8, 8, ACCUMULATOR>(1.500000) }";
   EXPECT_NE(nullptr, strstr(text, expected)) << text;
}

TEST_F(CooperativeMatrix, TensorLoadDecodeFuncStride)
{
   /* OpCooperativeMatrixLoadTensorNV with a DecodeFunc whose first parameter
    * is PhysicalStorageBuffer pointer to Block34 (uint8_t[34]), while the
    * callee body casts that pointer to Block18 (uint8_t[18]) before reading.
    * spirv_to_nir must record the parameter pointee size (34), not 18.
    */
   spirv_caps.Int64 = true;
   spirv_caps.Int8 = true;
   spirv_caps.StorageBuffer8BitAccess = true;
   spirv_caps.PhysicalStorageBufferAddresses = true;
   spirv_caps.CooperativeMatrixTensorAddressingNV = true;
   spirv_caps.CooperativeMatrixBlockLoadsNV = true;
   spirv_caps.TensorAddressingNV = true;

   static const uint32_t words[] = {
      0x07230203, 0x00010600, 0x0008000b, 0x0000004c, 0x00000000, 0x00020011,
      0x00000001, 0x00020011, 0x0000000b, 0x00020011, 0x00000027, 0x00020011,
      0x00001160, 0x00020011, 0x000014e1, 0x00020011, 0x000014e3, 0x00020011,
      0x00001539, 0x00020011, 0x0000153a, 0x00020011, 0x0000153f, 0x00020011,
      0x00001786, 0x0008000a, 0x5f565053, 0x5f52484b, 0x706f6f63, 0x74617265,
      0x5f657669, 0x7274616d, 0x00007869, 0x0008000a, 0x5f565053, 0x635f564e,
      0x65706f6f, 0x69746172, 0x6d5f6576, 0x69727461, 0x00003278, 0x0008000a,
      0x5f565053, 0x745f564e, 0x6f736e65, 0x64615f72, 0x73657264, 0x676e6973,
      0x00000000, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
      0x00000000, 0x0003000e, 0x000014e4, 0x00000003, 0x0007000f, 0x00000005,
      0x00000004, 0x6e69616d, 0x00000000, 0x0000003d, 0x00000047, 0x00060010,
      0x00000004, 0x00000011, 0x00000020, 0x00000001, 0x00000001, 0x00040047,
      0x0000000a, 0x00000006, 0x00000001, 0x00030047, 0x0000000b, 0x00000002,
      0x00040048, 0x0000000b, 0x00000000, 0x00000018, 0x00050048, 0x0000000b,
      0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000010, 0x00000014,
      0x00040047, 0x00000017, 0x00000006, 0x00000001, 0x00030047, 0x00000018,
      0x00000002, 0x00040048, 0x00000018, 0x00000000, 0x00000018, 0x00050048,
      0x00000018, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000001a,
      0x000014ec, 0x00040047, 0x0000003a, 0x00000006, 0x00000001, 0x00030047,
      0x0000003b, 0x00000002, 0x00040048, 0x0000003b, 0x00000000, 0x00000018,
      0x00050048, 0x0000003b, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
      0x0000003d, 0x00000018, 0x00040047, 0x0000003d, 0x00000021, 0x00000000,
      0x00040047, 0x0000003d, 0x00000022, 0x00000000, 0x00040047, 0x00000044,
      0x00000006, 0x00000004, 0x00030047, 0x00000045, 0x00000002, 0x00040048,
      0x00000045, 0x00000000, 0x00000019, 0x00050048, 0x00000045, 0x00000000,
      0x00000023, 0x00000000, 0x00030047, 0x00000047, 0x00000019, 0x00040047,
      0x00000047, 0x00000021, 0x00000001, 0x00040047, 0x00000047, 0x00000022,
      0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
      0x00030027, 0x00000006, 0x000014e5, 0x00040015, 0x00000007, 0x00000008,
      0x00000000, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b,
      0x00000008, 0x00000009, 0x00000022, 0x0004001c, 0x0000000a, 0x00000007,
      0x00000009, 0x0003001e, 0x0000000b, 0x0000000a, 0x00040020, 0x00000006,
      0x000014e5, 0x0000000b, 0x0004002b, 0x00000008, 0x0000000c, 0x00000002,
      0x0004001c, 0x0000000d, 0x00000008, 0x0000000c, 0x00030016, 0x0000000e,
      0x00000020, 0x00060021, 0x0000000f, 0x0000000e, 0x00000006, 0x0000000d,
      0x0000000d, 0x00030027, 0x00000015, 0x000014e5, 0x0004002b, 0x00000008,
      0x00000016, 0x00000012, 0x0004001c, 0x00000017, 0x00000007, 0x00000016,
      0x0003001e, 0x00000018, 0x00000017, 0x00040020, 0x00000015, 0x000014e5,
      0x00000018, 0x00040020, 0x00000019, 0x00000007, 0x00000015, 0x00040015,
      0x0000001b, 0x00000040, 0x00000000, 0x00040015, 0x0000001f, 0x00000020,
      0x00000001, 0x0004002b, 0x0000001f, 0x00000020, 0x00000000, 0x0004002b,
      0x0000001f, 0x00000021, 0x00000001, 0x00040020, 0x00000023, 0x000014e5,
      0x00000007, 0x0004002b, 0x00000008, 0x00000029, 0x00000000, 0x000414fa,
      0x0000002a, 0x0000000c, 0x00000029, 0x00040020, 0x0000002b, 0x00000007,
      0x0000002a, 0x0004002b, 0x0000001f, 0x0000002d, 0x00000002, 0x0004002b,
      0x00000008, 0x00000030, 0x00000020, 0x0004002b, 0x00000008, 0x00000033,
      0x00000001, 0x0004002b, 0x00000008, 0x00000035, 0x00000003, 0x0004002b,
      0x00000008, 0x00000036, 0x00000010, 0x00071168, 0x00000037, 0x0000000e,
      0x00000035, 0x00000036, 0x00000036, 0x0000000c, 0x00040020, 0x00000038,
      0x00000007, 0x00000037, 0x0003001d, 0x0000003a, 0x00000007, 0x0003001e,
      0x0000003b, 0x0000003a, 0x00040020, 0x0000003c, 0x0000000c, 0x0000003b,
      0x0004003b, 0x0000003c, 0x0000003d, 0x0000000c, 0x00040020, 0x0000003e,
      0x0000000c, 0x00000007, 0x0003001d, 0x00000044, 0x0000000e, 0x0003001e,
      0x00000045, 0x00000044, 0x00040020, 0x00000046, 0x0000000c, 0x00000045,
      0x0004003b, 0x00000046, 0x00000047, 0x0000000c, 0x00040020, 0x00000048,
      0x0000000c, 0x0000000e, 0x00040017, 0x0000004a, 0x00000008, 0x00000003,
      0x0006002c, 0x0000004a, 0x0000004b, 0x00000030, 0x00000033, 0x00000033,
      0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
      0x00000005, 0x0004003b, 0x0000002b, 0x0000002c, 0x00000007, 0x0004003b,
      0x00000038, 0x00000039, 0x00000007, 0x000314fc, 0x0000002a, 0x0000002e,
      0x0003003e, 0x0000002c, 0x0000002e, 0x0004003d, 0x0000002a, 0x0000002f,
      0x0000002c, 0x000614fd, 0x0000002a, 0x00000031, 0x0000002f, 0x00000030,
      0x00000030, 0x0003003e, 0x0000002c, 0x00000031, 0x0004003d, 0x0000002a,
      0x00000032, 0x0000002c, 0x00061508, 0x0000002a, 0x00000034, 0x00000032,
      0x00000033, 0x00000030, 0x0003003e, 0x0000002c, 0x00000034, 0x00060041,
      0x0000003e, 0x0000003f, 0x0000003d, 0x00000020, 0x00000029, 0x0004003d,
      0x0000002a, 0x00000040, 0x0000002c, 0x0004003d, 0x00000037, 0x00000041,
      0x00000039, 0x000914f7, 0x00000037, 0x00000042, 0x0000003f, 0x00000041,
      0x00000040, 0x00000000, 0x00000002, 0x00000013, 0x0003003e, 0x00000039,
      0x00000042, 0x0004003d, 0x00000037, 0x00000043, 0x00000039, 0x00060041,
      0x00000048, 0x00000049, 0x00000047, 0x00000020, 0x00000029, 0x0006116a,
      0x00000049, 0x00000043, 0x00000020, 0x00000036, 0x00000000, 0x000100fd,
      0x00010038, 0x00050036, 0x0000000e, 0x00000013, 0x00000000, 0x0000000f,
      0x00030037, 0x00000006, 0x00000010, 0x00030037, 0x0000000d, 0x00000011,
      0x00030037, 0x0000000d, 0x00000012, 0x000200f8, 0x00000014, 0x0004003b,
      0x00000019, 0x0000001a, 0x00000007, 0x00040075, 0x0000001b, 0x0000001c,
      0x00000010, 0x00040078, 0x00000015, 0x0000001d, 0x0000001c, 0x0003003e,
      0x0000001a, 0x0000001d, 0x0004003d, 0x00000015, 0x0000001e, 0x0000001a,
      0x00050051, 0x00000008, 0x00000022, 0x00000012, 0x00000001, 0x00060041,
      0x00000023, 0x00000024, 0x0000001e, 0x00000020, 0x00000022, 0x0006003d,
      0x00000007, 0x00000025, 0x00000024, 0x00000002, 0x00000001, 0x00040070,
      0x0000000e, 0x00000026, 0x00000025, 0x000200fe, 0x00000026, 0x00010038,
   };

   get_nir(sizeof(words) / sizeof(words[0]), words);
   ASSERT_TRUE(shader);

   nir_function *decode_fn = NULL;
   nir_foreach_function(fn, shader) {
      if (fn->cmat_call)
         decode_fn = fn;
   }
   ASSERT_NE(decode_fn, nullptr);
   EXPECT_EQ(decode_fn->cmat_decode_stride, 34u);
}
