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
            case nir_intrinsic_bindless_image_texel_address:
               /* Non-MSAA image_deref ops often carry undef as sample_idx (e.g.
                * DXIL / vkd3d-proton); texel address lowering must pass 0. */
               CHECK(nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS ||
                     (nir_src_is_const(intr->src[2]) &&
                      nir_src_as_uint(intr->src[2]) == 0));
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
               case nir_intrinsic_bindless_image_texel_address:
                  /* Non-MSAA image_deref ops often carry undef as sample_idx (e.g.
                   * DXIL / vkd3d-proton); texel address lowering must pass 0. */
                  CHECK(nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS ||
                        (nir_src_is_const(intr->src[2]) &&
                         nir_src_as_uint(intr->src[2]) == 0));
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

static void
check_r16(bool coherent_images_in_memory, enum pipe_format format,
          nir_alu_type alu_type)
{
   const unsigned generation = 10;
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
      &agx_nir_options, "coherent image r16");
   const enum glsl_base_type gtype =
      nir_alu_type_get_base_type(alu_type) == nir_type_float
         ? GLSL_TYPE_FLOAT
         : GLSL_TYPE_UINT;
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, gtype);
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
      .access = ACCESS_RESTRICT, .dest_type = alu_type);
   nir_def *coherent = nir_image_deref_load(&b, 4, 32, img, coord, sample,
      lod, .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .dest_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, plain, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_RESTRICT, .src_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, coherent, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = format,
      .access = ACCESS_COHERENT, .src_type = alu_type);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false,
      coherent_images_in_memory, false, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors r16");

   struct counts c = count(b.shader);
   CHECK(c.image_loads == (coherent_images_in_memory ? 1 : 2));
   CHECK(c.image_stores == (coherent_images_in_memory ? 1 : 2));
   CHECK(c.global_loads == (coherent_images_in_memory ? 1 : 0));
   CHECK(c.global_stores == (coherent_images_in_memory ? 1 : 0));
   CHECK(c.coherent_global == (coherent_images_in_memory ? 2 : 0));
   if (coherent_images_in_memory &&
       util_format_get_nr_components(format) < 4) {
      /* Out-of-bounds loads of 1/2-channel formats must pad missing channels
       * AFTER the in-bounds phi so alpha stays 1 (robustImageAccess2). */
      bool saw_oob_phi_padded_alpha1 = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *vec = nir_instr_as_alu(instr);
               if (vec->op != nir_op_vec4 || !nir_src_is_const(vec->src[3].src))
                  continue;
               const bool alpha_is_one =
                  nir_alu_type_get_base_type(alu_type) == nir_type_float
                     ? nir_src_as_float(vec->src[3].src) == 1.0
                     : nir_src_as_uint(vec->src[3].src) == 1u;
               if (alpha_is_one)
                  saw_oob_phi_padded_alpha1 = true;
            }
         }
      }
      CHECK(saw_oob_phi_padded_alpha1);
   }

   ralloc_free(b.shader);
   free(layout);
}

static void
check_formatless_gen10(bool coherent_images_in_memory, nir_alu_type alu_type)
{
   const unsigned generation = 10;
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
      &agx_nir_options, "coherent image formatless gen10");
   const enum glsl_base_type gtype =
      nir_alu_type_get_base_type(alu_type) == nir_type_float
         ? GLSL_TYPE_FLOAT
         : GLSL_TYPE_UINT;
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, gtype);
   nir_variable *var = nir_variable_create(b.shader, nir_var_image, type,
                                           "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = PIPE_FORMAT_NONE;

   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 0, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *plain = nir_image_deref_load(&b, 4, 32, img, coord, sample, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
      .access = ACCESS_RESTRICT, .dest_type = alu_type);
   nir_def *coherent = nir_image_deref_load(&b, 4, 32, img, coord, sample,
      lod, .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
      .access = ACCESS_COHERENT, .dest_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, plain, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
      .access = ACCESS_RESTRICT, .src_type = alu_type);
   nir_image_deref_store(&b, img, coord, sample, coherent, lod,
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
      .access = ACCESS_COHERENT, .src_type = alu_type);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false,
      coherent_images_in_memory, false, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors formatless");

   struct counts c = count(b.shader);
   /* Plain load/store stay native; coherent load/store emit 6 format-dispatched
    * global loads/stores plus 1 native fallback each when enabled. */
   CHECK(c.image_loads == 2);
   CHECK(c.image_stores == 2);
   CHECK(c.global_loads == (coherent_images_in_memory ? 6 : 0));
   CHECK(c.global_stores == (coherent_images_in_memory ? 6 : 0));
   CHECK(c.coherent_global == (coherent_images_in_memory ? 12 : 0));
   CHECK(b.shader->info.use_lowered_image_to_global ==
         coherent_images_in_memory);
   if (coherent_images_in_memory) {
      /* Gen10 mipmapped uncompressed PBEs set Extended (w3[31]) for mip-chain
       * words; formatless dispatch must test the Gen10 Compressed bit (w1[29])
       * rather than rejecting non-linear Extended descriptors. Out-of-bounds
       * loads must also select alpha (0 for RGBA, 1 for 1/2-channel formats). */
      bool saw_gen10_comp_mask = false;
      bool saw_oob_alpha_bcsel = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_iand &&
                   ((nir_src_is_const(alu->src[0].src) &&
                     nir_src_as_uint(alu->src[0].src) == (1u << 29)) ||
                    (nir_src_is_const(alu->src[1].src) &&
                     nir_src_as_uint(alu->src[1].src) == (1u << 29))))
                  saw_gen10_comp_mask = true;
               if (alu->op == nir_op_bcsel &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_is_const(alu->src[2].src)) {
                  const bool is_zero = nir_src_as_uint(alu->src[1].src) == 0u;
                  const bool is_one =
                     nir_alu_type_get_base_type(alu_type) == nir_type_float
                        ? nir_src_as_float(alu->src[2].src) == 1.0
                        : nir_src_as_uint(alu->src[2].src) == 1u;
                  if (is_zero && is_one)
                     saw_oob_alpha_bcsel = true;
               }
            }
         }
      }
      CHECK(saw_gen10_comp_mask);
      CHECK(saw_oob_alpha_bcsel);
   }

   /* Also verify variable-level ACCESS_COHERENT (as spirv_to_nir emits for
    * GLSL coherent / DX12 globallycoherent images, where intr access is 0). */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "var coherent formatless");
      nir_variable *v = nir_variable_create(vb.shader, nir_var_image, type,
                                            "vimg");
      v->data.descriptor_set = 0;
      v->data.binding = 0;
      v->data.image.format = PIPE_FORMAT_NONE;
      v->data.access = ACCESS_COHERENT | ACCESS_RESTRICT;

      nir_def *vimg = &nir_build_deref_var(&vb, v)->def;
      nir_def *vcoord = nir_imm_ivec4(&vb, 1, 2, 0, 0);
      nir_def *vsample = nir_undef(&vb, 1, 32);
      nir_def *vlod = nir_imm_int(&vb, 0);
      nir_def *vval = nir_image_deref_load(
         &vb, 4, 32, vimg, vcoord, vsample, vlod,
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
         .access = 0, .dest_type = alu_type);
      nir_image_deref_store(&vb, vimg, vcoord, vsample, vval, vlod,
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_NONE,
         .access = 0, .src_type = alu_type);

      CHECK(hk_nir_lower_descriptors(vb.shader, &vk_robustness_disabled, 1,
         layouts, false, false, 0, false, false, false,
         coherent_images_in_memory, false, false, false));
      nir_validate_shader(vb.shader, "after var-coherent formatless");

      struct counts vc = count(vb.shader);
      CHECK(vc.global_loads == (coherent_images_in_memory ? 6 : 0));
      CHECK(vc.global_stores == (coherent_images_in_memory ? 6 : 0));
      CHECK(vc.coherent_global == (coherent_images_in_memory ? 12 : 0));
      ralloc_free(vb.shader);
   }

   ralloc_free(b.shader);
   free(layout);
}

/* M5: coherent/volatile storage image lowering must also handle
 * GLSL_SAMPLER_DIM_CUBE (both imageCube and imageCubeArray) with 3-component
 * coordinates (x, y, face_or_layer) and 2D-array bounds queries so
 * imageCubeArray does not divide total face layers by 6 or use 4 coords. */
static void
check_cube(unsigned generation, bool array, bool coherent_images_in_memory,
           bool m5_store_window)
{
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
      .array_size = 1,
      .stride = m5_store_window
                   ? MAX2(native.stride,
                          HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
                   : native.stride,
      .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coherent cube image");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_CUBE, array, GLSL_TYPE_UINT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_image, type, "cube_img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = PIPE_FORMAT_R32_UINT;

   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 1, 2, 5, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *plain = nir_image_deref_load(
      &b, 4, 32, img, coord, sample, lod, .image_dim = GLSL_SAMPLER_DIM_CUBE,
      .image_array = array, .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_RESTRICT, .dest_type = nir_type_uint32);
   nir_def *coherent = nir_image_deref_load(
      &b, 4, 32, img, coord, sample, lod, .image_dim = GLSL_SAMPLER_DIM_CUBE,
      .image_array = array, .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_COHERENT, .dest_type = nir_type_uint32);
   nir_image_deref_store(&b, img, coord, sample, plain, lod,
                         .image_dim = GLSL_SAMPLER_DIM_CUBE,
                         .image_array = array, .format = PIPE_FORMAT_R32_UINT,
                         .access = ACCESS_RESTRICT,
                         .src_type = nir_type_uint32);
   nir_image_deref_store(&b, img, coord, sample, coherent, lod,
                         .image_dim = GLSL_SAMPLER_DIM_CUBE,
                         .image_array = array, .format = PIPE_FORMAT_R32_UINT,
                         .access = ACCESS_VOLATILE,
                         .src_type = nir_type_uint32);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
                                  layouts, false, false, 0, false, false,
                                  false, coherent_images_in_memory,
                                  m5_store_window, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors cube");

   struct counts c = count(b.shader);
   if (!m5_store_window) {
      CHECK(c.image_loads == (coherent_images_in_memory ? 1 : 2));
      CHECK(c.image_stores == (coherent_images_in_memory ? 1 : 2));
   }
   CHECK(c.global_loads == (coherent_images_in_memory ? 1 : 0));
   CHECK(c.global_stores == (coherent_images_in_memory ? 1 : 0));
   CHECK(b.shader->info.use_lowered_image_to_global ==
         coherent_images_in_memory);

   if (coherent_images_in_memory) {
      unsigned size_queries = 0;
      unsigned texel_addrs = 0;
      unsigned volatile_stores = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_bindless_image_size) {
                  size_queries++;
                  CHECK(intr->def.num_components == 3);
                  CHECK(nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D);
                  CHECK(nir_intrinsic_image_array(intr));
               } else if (intr->intrinsic ==
                          nir_intrinsic_bindless_image_texel_address) {
                  texel_addrs++;
                  CHECK(nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE);
                  CHECK(nir_intrinsic_image_array(intr) == array);
               } else if (intr->intrinsic == nir_intrinsic_store_global &&
                          (nir_intrinsic_access(intr) & ACCESS_VOLATILE)) {
                  volatile_stores++;
               }
            }
         }
      }
      CHECK(size_queries == 2);
      CHECK(texel_addrs == 2);
      CHECK(volatile_stores == 1);

      /* Downstream texture lowering must lower the 2D-array bounds query and
       * cube texel address cleanly without dividing total faces by 6. */
      agx_nir_lower_texture_for_generation(b.shader, generation);
      nir_validate_shader(b.shader, "after agx_nir_lower_texture cube");
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_udiv && nir_src_is_const(alu->src[1].src))
                  CHECK(nir_src_as_uint(alu->src[1].src) != 6u);
            }
         }
      }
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
   check_r16(false, PIPE_FORMAT_R16_FLOAT, nir_type_float32);
   check_r16(true, PIPE_FORMAT_R16_FLOAT, nir_type_float32);
   check_r16(true, PIPE_FORMAT_R16G16B16A16_UINT, nir_type_uint32);
   check_formatless_gen10(false, nir_type_float32);
   check_formatless_gen10(true, nir_type_float32);
   check_formatless_gen10(true, nir_type_uint32);
   check_cube(8, false, false, false);
   check_cube(8, false, true, false);
   check_cube(8, true, false, false);
   check_cube(8, true, true, false);
   check_cube(10, false, true, true);
   check_cube(10, true, true, true);
   check_memory_model_before_opt_access();
   glsl_type_singleton_decref();
   return 0;
}
