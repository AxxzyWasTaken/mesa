/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run accesses through an address that is the same for all invocations, behind
 * a check that it is valid.  With no invocation active the address is null and
 * nothing may access it.  With some or all active, those read the memory and
 * the others keep their value.
 *
 * LP_NATIVE_VECTOR_WIDTH sets the number of invocations.
 */

#include <setjmp.h>
#include <signal.h>
#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gallivm/lp_bld.h"
#include "gallivm/lp_bld_const.h"
#include "gallivm/lp_bld_flow.h"
#include "gallivm/lp_bld_init.h"
#include "gallivm/lp_bld_jit_sample.h"
#include "gallivm/lp_bld_jit_types.h"
#include "gallivm/lp_bld_nir.h"
#include "gallivm/lp_bld_tgsi.h"
#include "gallivm/lp_bld_type.h"
#include "nir_builder.h"
#include "util/macros.h"

#define INACTIVE 0x5a
#define STORED   0x5c

enum access {
   LOAD_GLOBAL,
   LOAD_GLOBAL_CONSTANT,
   LOAD_TASK_PAYLOAD,
   LOAD_SSBO,
   LOAD_UBO,
   LOAD_UBO_PER_LANE, /* with a different offset in each lane */
   IMAGE_SIZE,
   IMAGE_SAMPLES,
   GLOBAL_ATOMIC,
   STORE_GLOBAL,
};

static const char *const access_names[] = {
   [LOAD_GLOBAL] = "load_global",
   [LOAD_GLOBAL_CONSTANT] = "load_global_constant",
   [LOAD_TASK_PAYLOAD] = "load_task_payload",
   [LOAD_SSBO] = "load_ssbo",
   [LOAD_UBO] = "load_ubo",
   [LOAD_UBO_PER_LANE] = "load_ubo (offset per lane)",
   [IMAGE_SIZE] = "image_size",
   [IMAGE_SAMPLES] = "image_samples",
   [GLOBAL_ATOMIC] = "global_atomic",
   [STORE_GLOBAL] = "store_global",
};

enum guard {
   IF_NOT_NULL, /* if (address != 0) access(); */
   IF_LANE,     /* if (lanes & lane_bit) access(); */
   BREAK_LANE,  /* loop { if (!(lanes & lane_bit)) break; access(); break; } */
   NUM_GUARDS,
};

static const char *const guard_names[] = {
   [IF_NOT_NULL] = "if (address)",
   [IF_LANE] = "if (lane)",
   [BREAK_LANE] = "if (!lane) break",
};

struct args {
   uint64_t address;
   uint64_t out;
   uint64_t lanes;
};

typedef void (*shader_func)(const struct lp_jit_buffer *constants, const void *payload);

static sigjmp_buf fault_env;

static void
handle_fault(int sig)
{
   siglongjmp(fault_env, 1);
}

/* Returns false instead of crashing if the shader faults. */
static bool
call_shader(shader_func func, const struct lp_jit_buffer *constants, const void *payload)
{
   const struct sigaction action = { .sa_handler = handle_fault };
   struct sigaction old_segv, old_bus;
   sigaction(SIGSEGV, &action, &old_segv);
   sigaction(SIGBUS, &action, &old_bus);

   bool success = sigsetjmp(fault_env, 1) == 0;
   if (success)
      func(constants, payload);

   sigaction(SIGSEGV, &old_segv, NULL);
   sigaction(SIGBUS, &old_bus, NULL);
   return success;
}

static nir_def *
load_arg(nir_builder *b, unsigned offset)
{
   return nir_load_ubo(b, 1, 64, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 8, .range = ~0);
}

static nir_def *
build_access(nir_builder *b, enum access access, unsigned num_components,
             unsigned bit_size, nir_def *address, nir_def *lane)
{
   const unsigned align = bit_size / 8;
   nir_def *zero = nir_imm_int(b, 0);

   switch (access) {
   case LOAD_GLOBAL:
      return nir_load_global(b, num_components, bit_size, address, .align_mul = align);
   case LOAD_GLOBAL_CONSTANT:
      return nir_load_global_constant(b, num_components, bit_size, address, .align_mul = align);
   case LOAD_TASK_PAYLOAD:
      return nir_load_task_payload(b, num_components, bit_size, zero, .align_mul = align);
   case LOAD_SSBO:
      return nir_load_ssbo(b, num_components, bit_size, address, zero, .align_mul = align);
   case LOAD_UBO:
      return nir_load_ubo(b, num_components, bit_size, address, zero, .align_mul = align,
                          .range = ~0);
   case LOAD_UBO_PER_LANE:
      return nir_load_ubo(b, num_components, bit_size, address, nir_imul_imm(b, lane, align),
                          .align_mul = align, .range = ~0);
   case IMAGE_SIZE:
      return nir_bindless_image_size(b, 2, 32, address, zero, .image_dim = GLSL_SAMPLER_DIM_2D);
   case IMAGE_SAMPLES:
      return nir_bindless_image_samples(b, 32, address, .image_dim = GLSL_SAMPLER_DIM_MS);
   case GLOBAL_ATOMIC:
      return nir_global_atomic(b, 32, address, zero, .atomic_op = nir_atomic_op_iadd);
   case STORE_GLOBAL:
      nir_store_global(b, nir_imm_int(b, STORED), address, .align_mul = align);
      return nir_imm_int(b, STORED);
   }
   UNREACHABLE("invalid access");
}

/* Each lane writes the sum of the components, or INACTIVE, to args.out[lane]. */
static nir_shader *
build_shader(enum access access, enum guard guard, unsigned num_components, unsigned bit_size)
{
   static const nir_shader_compiler_options options = {
      .lower_extract_byte = true,
      .lower_extract_word = true,
      .lower_to_scalar = true,
   };
   nir_builder builder = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "test");
   nir_builder *b = &builder;

   nir_def *address = load_arg(b, offsetof(struct args, address));
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *active;
   if (guard == IF_NOT_NULL) {
      active = nir_ine_imm(b, address, 0);
   } else {
      nir_def *lanes = nir_u2u32(b, load_arg(b, offsetof(struct args, lanes)));
      active = nir_ine_imm(b, nir_iand(b, lanes, nir_ishl(b, nir_imm_int(b, 1), lane)), 0);
   }

   nir_variable *value =
      nir_local_variable_create(b->impl, glsl_uintN_t_type(bit_size), "value");
   nir_store_var(b, value, nir_imm_intN_t(b, INACTIVE, bit_size), 1);

   if (guard == BREAK_LANE) {
      nir_push_loop(b);
      nir_break_if(b, nir_inot(b, active));
   } else {
      nir_push_if(b, active);
   }

   nir_def *data = build_access(b, access, num_components, bit_size, address, lane);
   nir_def *sum = nir_channel(b, data, 0);
   for (unsigned c = 1; c < data->num_components; c++)
      sum = nir_iadd(b, sum, nir_channel(b, data, c));
   nir_store_var(b, value, sum, 1);

   if (guard == BREAK_LANE) {
      nir_jump(b, nir_jump_break);
      nir_pop_loop(b, NULL);
   } else {
      nir_pop_if(b, NULL);
   }

   nir_def *out = nir_iadd(b, load_arg(b, offsetof(struct args, out)),
                           nir_u2u64(b, nir_imul_imm(b, lane, sizeof(uint64_t))));
   nir_store_global(b, nir_u2u64(b, nir_load_var(b, value)), out, .align_mul = 8);

   return b->shader;
}

static LLVMValueRef
build_function(struct gallivm_state *gallivm, nir_shader *nir)
{
   LLVMContextRef context = gallivm->context;
   LLVMBuilderRef builder = gallivm->builder;

   LLVMTypeRef ptr_type = LLVMPointerType(LLVMInt8TypeInContext(context), 0);
   LLVMTypeRef arg_types[] = { ptr_type, ptr_type };
   LLVMValueRef func =
      LLVMAddFunction(gallivm->module, "test",
                      LLVMFunctionType(LLVMVoidTypeInContext(context), arg_types,
                                       ARRAY_SIZE(arg_types), 0));
   LLVMSetFunctionCallConv(func, LLVMCCallConv);
   LLVMPositionBuilderAtEnd(builder, LLVMAppendBasicBlockInContext(context, func, "entry"));

   struct lp_type type = lp_type_float_vec(32, lp_native_vector_width);
   struct lp_build_mask_context mask;
   lp_build_mask_begin(&mask, gallivm, type,
                       lp_build_const_int_vec(gallivm, lp_int_type(type), ~0));

   struct lp_bld_tgsi_system_values system_values = { 0 };
   struct lp_build_image_soa *image = lp_bld_llvm_image_soa_create(NULL, 0);
   const struct lp_build_tgsi_params params = {
      .type = type,
      .mask = &mask,
      .consts_ptr = LLVMGetParam(func, 0),
      .payload_ptr = LLVMGetParam(func, 1),
      .system_values = &system_values,
      .resources_type = lp_build_jit_resources_type(gallivm),
      .image = image,
      .current_func = func,
   };
   lp_build_nir_soa(gallivm, nir, &params, NULL);
   lp_bld_llvm_image_soa_destroy(image);

   lp_build_mask_end(&mask);
   LLVMBuildRetVoid(builder);
   gallivm_verify_function(gallivm, func);

   return func;
}

static uint64_t
read_uint(const uint8_t *data, unsigned bit_size, unsigned index)
{
   switch (bit_size) {
   case 8:
      return data[index];
   case 16:
      return ((const uint16_t *)data)[index];
   case 32:
      return ((const uint32_t *)data)[index];
   default:
      return ((const uint64_t *)data)[index];
   }
}

static bool
run_shader(shader_func func, enum access access, enum guard guard, unsigned num_components,
           unsigned bit_size, bool valid, uint32_t lanes)
{
   const unsigned num_lanes = lp_native_vector_width / 32;
   const uint32_t active =
      (guard == IF_NOT_NULL ? (valid ? ~0u : 0) : lanes) & BITFIELD_MASK(num_lanes);

   alignas(8) uint8_t data[256];
   for (unsigned i = 0; i < sizeof(data); i++)
      data[i] = i * 7 + 3;

   const struct lp_buffer_descriptor ubo = {
      .jit = { .u = (const uint32_t *)data, .num_elements = sizeof(data) / 4 },
   };
   const struct lp_buffer_descriptor ssbo = {
      .jit = { .u = (const uint32_t *)data, .num_elements = sizeof(data) },
   };
   const struct lp_image_descriptor image = {
      .image = { .width = 640, .height = 48, .depth = 1, .num_samples = 4 },
   };

   uint64_t expected[LP_MAX_VECTOR_LENGTH];
   for (unsigned i = 0; i < num_lanes; i++) {
      expected[i] = 0;
      if (!(active & BITFIELD_BIT(i))) {
         expected[i] = INACTIVE;
      } else if (access == IMAGE_SIZE) {
         expected[i] = image.image.width + image.image.height;
      } else if (access == IMAGE_SAMPLES) {
         expected[i] = image.image.num_samples;
      } else if (access == STORE_GLOBAL) {
         expected[i] = STORED;
      } else {
         for (unsigned c = 0; c < num_components; c++)
            expected[i] += read_uint(data, bit_size, (access == LOAD_UBO_PER_LANE ? i : 0) + c);
         expected[i] &= BITFIELD64_MASK(bit_size);
      }
   }
   const uint64_t expected_data =
      access == STORE_GLOBAL && active ? STORED : read_uint(data, 32, 0);

   const void *address = data;
   if (access == LOAD_UBO || access == LOAD_UBO_PER_LANE)
      address = &ubo;
   else if (access == LOAD_SSBO)
      address = &ssbo;
   else if (access == IMAGE_SIZE || access == IMAGE_SAMPLES)
      address = &image;

   uint64_t out[LP_MAX_VECTOR_LENGTH] = { 0 };
   const struct args args = {
      .address = valid ? (uintptr_t)address : 0,
      .out = (uintptr_t)out,
      .lanes = lanes,
   };
   const struct lp_jit_buffer constants = {
      .u = (const uint32_t *)&args,
      .num_elements = sizeof(args) / 4,
   };
   /* The payload follows the size of the mesh shader grid. */
   const void *payload = valid ? (const void *)((uintptr_t)data - 3 * sizeof(uint32_t)) : NULL;

   const char *failure = NULL;
   if (!call_shader(func, &constants, payload))
      failure = "faulted";
   else if (memcmp(out, expected, num_lanes * sizeof(out[0])) ||
            read_uint(data, 32, 0) != expected_data)
      failure = "wrong result";

   if (failure) {
      fprintf(stderr, "%s: %s, %ux%u bits, %s address, active lanes 0x%x: %s\n",
              access_names[access], guard_names[guard], num_components, bit_size,
              valid ? "valid" : "null", active, failure);
   }
   return !failure;
}

static bool
test_access(enum access access, unsigned num_components, unsigned bit_size)
{
   static const struct {
      bool valid;
      uint32_t lanes;
   } runs[] = {
      { false, 0 }, { true, 0 }, { true, 0x2 }, { true, 0xaaaa }, { true, ~0 },
   };
   bool success = true;

   for (enum guard guard = 0; guard < NUM_GUARDS; guard++) {
      lp_context_ref context;
      lp_context_create(&context);
      struct gallivm_state *gallivm = gallivm_create("lp_bld_nir_soa_test", &context, NULL);

      nir_shader *nir = build_shader(access, guard, num_components, bit_size);
      LLVMValueRef func = build_function(gallivm, nir);
      ralloc_free(nir);

      gallivm_compile_module(gallivm);
      shader_func shader = (shader_func)gallivm_jit_function(gallivm, func, "test");
      gallivm_free_ir(gallivm);

      for (unsigned i = 0; i < ARRAY_SIZE(runs); i++) {
         success &= run_shader(shader, access, guard, num_components, bit_size,
                               runs[i].valid, runs[i].lanes);
      }

      gallivm_destroy(gallivm);
      lp_context_destroy(&context);
   }

   return success;
}

int
main(void)
{
   if (!lp_build_init())
      return 1;

   printf("%u lanes\n", lp_native_vector_width / 32);

   bool success = true;

   for (enum access access = LOAD_GLOBAL; access <= LOAD_UBO_PER_LANE; access++) {
      for (unsigned bit_size = 8; bit_size <= 64; bit_size *= 2) {
         for (unsigned num_components = 1; num_components <= 16; num_components *= 4)
            success &= test_access(access, num_components, bit_size);
      }
   }

   for (enum access access = IMAGE_SIZE; access <= STORE_GLOBAL; access++)
      success &= test_access(access, 1, 32);

   return success ? 0 : 1;
}
