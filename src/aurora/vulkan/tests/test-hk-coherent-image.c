/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
 fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct counts {
   unsigned image_loads, image_stores, global_loads, global_stores;
   unsigned coherent_global;
};

static struct counts
count(nir_shader *s)
{
   struct counts c = {0};
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_bindless_image_load:
               c.image_loads++;
               break;
            case nir_intrinsic_bindless_image_store:
               c.image_stores++;
               break;
            case nir_intrinsic_load_global:
               c.global_loads++;
               c.coherent_global +=
                  !!(nir_intrinsic_access(intr) & ACCESS_COHERENT);
               break;
            case nir_intrinsic_store_global:
               c.global_stores++;
               c.coherent_global +=
                  !!(nir_intrinsic_access(intr) & ACCESS_COHERENT);
               break;
            default:
               break;
            }
         }
      }
   }
   return c;
}

/* One coherent and one plain load and store of an r32ui 2D storage image.
 * With the multi-cluster AGX2 option only the coherent pair becomes device
 * memory accesses, and those stay coherent; without it nothing does. */
static void
check(bool coherent_images_in_memory, enum pipe_format format)
{
   const unsigned generation = 8;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   CHECK(native.stride);

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = generation;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1, .stride = native.stride, .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "coherent image");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
   nir_variable *var = nir_variable_create(b.shader, nir_var_image, type,
                                           "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = format;

   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *plain = nir_image_deref_load(&b, 4, 32, img, coord, sample, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_RESTRICT, .dest_type = nir_type_uint32);
   nir_def *coherent = nir_image_deref_load(&b, 4, 32, img, coord, sample,
      lod, .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .dest_type = nir_type_uint32);
   nir_image_deref_store(&b, img, coord, sample, plain, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_RESTRICT, .src_type = nir_type_uint32);
   nir_image_deref_store(&b, img, coord, sample, coherent, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .src_type = nir_type_uint32);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false,
      coherent_images_in_memory, false, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors");

   const bool memory = coherent_images_in_memory &&
                       format == PIPE_FORMAT_R32_UINT;
   struct counts c = count(b.shader);
   CHECK(c.image_loads == (memory ? 1 : 2));
   CHECK(c.image_stores == (memory ? 1 : 2));
   CHECK(c.global_loads == (memory ? 1 : 0));
   CHECK(c.global_stores == (memory ? 1 : 0));
   CHECK(c.coherent_global == (memory ? 2 : 0));

   ralloc_free(b.shader);
   free(layout);
}

/* Verify that running nir_lower_memory_model() before nir_opt_access() keeps
 * ACCESS_COHERENT on read-only MakePointerVisible and write-only
 * MakePointerAvailable global/SSBO accesses. */
static void
check_memory_model_before_opt_access(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "vkmm_order");
   const struct glsl_type *u32_arr = glsl_array_type(glsl_uint_type(), 0, 4);
   nir_variable *ro_ssbo = nir_variable_create(b.shader, nir_var_mem_ssbo,
                                               u32_arr, "ro_ssbo");
   nir_variable *wo_ssbo = nir_variable_create(b.shader, nir_var_mem_ssbo,
                                               u32_arr, "wo_ssbo");
   ro_ssbo->data.access = ACCESS_RESTRICT;
   wo_ssbo->data.access = ACCESS_RESTRICT;
   ro_ssbo->data.binding = 0;
   wo_ssbo->data.binding = 1;

   nir_deref_instr *ro_elem = nir_build_deref_array_imm(
      &b, nir_build_deref_var(&b, ro_ssbo), 0);
   nir_deref_instr *wo_elem = nir_build_deref_array_imm(
      &b, nir_build_deref_var(&b, wo_ssbo), 0);

   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_QUEUE_FAMILY,
               .memory_semantics = NIR_MEMORY_MAKE_VISIBLE,
               .memory_modes = nir_var_mem_ssbo | nir_var_mem_global);
   nir_def *v = nir_load_deref(&b, ro_elem);
   nir_store_deref(&b, wo_elem, v, 1);
   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_QUEUE_FAMILY,
               .memory_semantics = NIR_MEMORY_MAKE_AVAILABLE,
               .memory_modes = nir_var_mem_ssbo | nir_var_mem_global);

   NIR_PASS(_, b.shader, nir_lower_memory_model);
   const nir_opt_access_options opt_access = {.is_vulkan = true};
   NIR_PASS(_, b.shader, nir_opt_access, &opt_access);

   unsigned loads = 0, stores = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_deref) {
               loads++;
               CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               stores++;
               CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
            }
         }
      }
   }
   CHECK(loads == 1 && stores == 1);
   ralloc_free(b.shader);
}

/* Verify non-atomic coherent 64-bit image loads/stores lower to 64-bit
 * coherent global memory accesses on multi-cluster AGX2 (returning (val,0,0,1)
 * in-bounds and (0,0,0,0) on null/OOB), while ACCESS_ATOMIC 64-bit loads and
 * stores stay on the bindless PBE path for agx_nir_lower_global_atomic64(). */
static void
check_r64(bool coherent_images_in_memory, enum pipe_format format)
{
   const unsigned generation = 8;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   CHECK(native.stride);

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = generation;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1, .stride = native.stride, .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   const bool is_sint = format == PIPE_FORMAT_R64_SINT;
   const nir_alu_type alu_type = is_sint ? nir_type_int64 : nir_type_uint64;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "coherent image r64");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false,
                      is_sint ? GLSL_TYPE_INT64 : GLSL_TYPE_UINT64);
   nir_variable *var = nir_variable_create(b.shader, nir_var_image, type,
                                           "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = format;

   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   /* Plain non-coherent 64-bit load/store. */
   nir_def *plain = nir_image_deref_load(&b, 4, 64, img, coord, sample, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_RESTRICT, .dest_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, plain, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_RESTRICT, .src_type = alu_type);

   /* Coherent non-atomic 64-bit load/store. */
   nir_def *coherent = nir_image_deref_load(&b, 4, 64, img, coord, sample, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .dest_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, coherent, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .src_type = alu_type);

   /* Atomic 64-bit load/store (must stay off non-atomic memory path). */
   nir_def *atomic_val = nir_image_deref_load(&b, 1, 64, img, coord, sample, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_ATOMIC | ACCESS_COHERENT, .dest_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, atomic_val, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_ATOMIC | ACCESS_COHERENT, .src_type = alu_type);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false,
      coherent_images_in_memory, false, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors r64");

   unsigned img_loads = 0, img_stores = 0;
   unsigned atomic_img_loads = 0, atomic_img_stores = 0;
   unsigned gload64 = 0, gstore64 = 0;
   bool saw_oob_zero_and_valid_alpha1 = false;

   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_bindless_image_load:
                  img_loads++;
                  if (nir_intrinsic_access(intr) & ACCESS_ATOMIC)
                     atomic_img_loads++;
                  break;
               case nir_intrinsic_bindless_image_store:
                  img_stores++;
                  if (nir_intrinsic_access(intr) & ACCESS_ATOMIC)
                     atomic_img_stores++;
                  break;
               case nir_intrinsic_load_global:
                  CHECK(intr->def.bit_size == 64 && intr->def.num_components == 1);
                  CHECK(nir_intrinsic_align_mul(intr) == 8);
                  CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
                  CHECK(!(nir_intrinsic_access(intr) & ACCESS_ATOMIC));
                  gload64++;
                  break;
               case nir_intrinsic_store_global:
                  CHECK(nir_src_bit_size(intr->src[0]) == 64 &&
                        nir_src_num_components(intr->src[0]) == 1);
                  CHECK(nir_intrinsic_align_mul(intr) == 8);
                  CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
                  CHECK(!(nir_intrinsic_access(intr) & ACCESS_ATOMIC));
                  gstore64++;
                  break;
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               if (phi->def.bit_size == 64 && phi->def.num_components == 4) {
                  bool has_zero4 = false, has_loaded_vec = false;
                  nir_foreach_phi_src(src, phi) {
                     if (nir_src_is_const(src->src)) {
                        has_zero4 |=
                           nir_src_comp_as_uint(src->src, 0) == 0 &&
                           nir_src_comp_as_uint(src->src, 1) == 0 &&
                           nir_src_comp_as_uint(src->src, 2) == 0 &&
                           nir_src_comp_as_uint(src->src, 3) == 0;
                     } else if (nir_def_instr(src->src.ssa)->type ==
                                nir_instr_type_alu) {
                        nir_alu_instr *vec =
                           nir_instr_as_alu(nir_def_instr(src->src.ssa));
                        if (vec->op == nir_op_vec4 &&
                            nir_src_is_const(vec->src[1].src) &&
                            nir_src_as_uint(vec->src[1].src) == 0 &&
                            nir_src_is_const(vec->src[2].src) &&
                            nir_src_as_uint(vec->src[2].src) == 0 &&
                            nir_src_is_const(vec->src[3].src) &&
                            nir_src_as_uint(vec->src[3].src) == 1) {
                           has_loaded_vec = true;
                        }
                     }
                  }
                  saw_oob_zero_and_valid_alpha1 |= (has_zero4 && has_loaded_vec);
               }
            }
         }
      }
   }

   CHECK(atomic_img_loads == 1);
   CHECK(atomic_img_stores == 1);
   if (coherent_images_in_memory) {
      CHECK(img_loads == 2);
      CHECK(img_stores == 2);
      CHECK(gload64 == 1);
      CHECK(gstore64 == 1);
      CHECK(saw_oob_zero_and_valid_alpha1);
   } else {
      CHECK(img_loads == 3);
      CHECK(img_stores == 3);
      CHECK(gload64 == 0);
      CHECK(gstore64 == 0);
   }

   ralloc_free(b.shader);
   free(layout);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check(false, PIPE_FORMAT_R32_UINT);
   check(true, PIPE_FORMAT_R32_UINT);
   /* Texels that are not their memory words keep the texture/PBE path. */
   check(true, PIPE_FORMAT_R8G8B8A8_UINT);
   check_r64(false, PIPE_FORMAT_R64_UINT);
   check_r64(true, PIPE_FORMAT_R64_UINT);
   check_r64(true, PIPE_FORMAT_R64_SINT);
   check_r64(true, PIPE_FORMAT_NONE);
   check_memory_model_before_opt_access();
   glsl_type_singleton_decref();
   return 0;
}
