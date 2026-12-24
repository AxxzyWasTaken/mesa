/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_lower_robust_image.h"
#include "compiler/glsl_types.h"
#include "nir_builder.h"
#include <stdio.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: dim %u array %u format %u: %s\n", __func__,   \
                 __LINE__, dim, array, format, #cond);                         \
         return false;                                                         \
      }                                                                        \
   } while (0)

struct access {
   nir_shader *nir;
   nir_intrinsic_instr *intr;
   bool predicated;
   unsigned descriptor_words;
};

/* One image access at a runtime coordinate, lowered. */
static struct access
lower(nir_intrinsic_op op, enum glsl_sampler_dim dim, bool array,
      enum pipe_format format, bool ms_loads, bool stores)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "robust image");
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_image_type(dim, array, GLSL_TYPE_FLOAT),
      "image");
   nir_def *image = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_pad_vector(&b, nir_load_global_invocation_id(&b, 32), 4);
   nir_def *sample = nir_load_local_invocation_index(&b);
   nir_def *zero = nir_imm_int(&b, 0);

   switch (op) {
   case nir_intrinsic_image_deref_load: {
      nir_def *value = nir_image_deref_load(
         &b, 4, 32, image, coord, sample, zero, .image_dim = dim,
         .image_array = array, .format = format, .dest_type = nir_type_float32);
      nir_store_ssbo(&b, value, zero, zero, .align_mul = 4, .write_mask = 0xf);
      break;
   }
   case nir_intrinsic_image_deref_store:
      nir_image_deref_store(&b, image, coord, sample, nir_imm_vec4(&b, 1, 2, 3, 4),
                            zero, .image_dim = dim, .image_array = array,
                            .format = format, .src_type = nir_type_float32);
      break;
   case nir_intrinsic_image_deref_atomic:
      nir_image_deref_atomic(&b, 32, image, coord, sample, zero,
                             .image_dim = dim, .image_array = array,
                             .format = PIPE_FORMAT_R32_UINT,
                             .atomic_op = nir_atomic_op_iadd);
      break;
   default:
      UNREACHABLE("no such access");
   }

   hk_nir_lower_robust_image_access(b.shader, ms_loads, stores);
   nir_validate_shader(b.shader, "after hk_nir_lower_robust_image_access");

   struct access out = {.nir = b.shader};
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         out.descriptor_words +=
            intr->intrinsic == nir_intrinsic_load_image_descriptor_word_agx;
         if (intr->intrinsic == op) {
            out.intr = intr;
            out.predicated = block->cf_node.parent->type == nir_cf_node_if;
         }
      }
   }
   return out;
}

static const struct {
   enum glsl_sampler_dim dim;
   bool array;
} shapes[] = {
   {GLSL_SAMPLER_DIM_1D, false},   {GLSL_SAMPLER_DIM_1D, true},
   {GLSL_SAMPLER_DIM_2D, false},   {GLSL_SAMPLER_DIM_2D, true},
   {GLSL_SAMPLER_DIM_3D, false},   {GLSL_SAMPLER_DIM_CUBE, false},
   {GLSL_SAMPLER_DIM_CUBE, true},  {GLSL_SAMPLER_DIM_MS, false},
   {GLSL_SAMPLER_DIM_MS, true},    {GLSL_SAMPLER_DIM_BUF, false},
};

/* The predicate and the mark that stops agx_nir_lower_texture bounding the
 * access again go together. */
static bool
check(enum glsl_sampler_dim dim, bool array, enum pipe_format format)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      const bool ms_loads = mode & 1, stores = mode & 2;

      /* Only a multisampled load needs a predicate. Without a format its
       * out-of-bounds alpha comes from the bound view. */
      struct access a = lower(nir_intrinsic_image_deref_load, dim, array,
                              format, ms_loads, stores);
      const bool bound = ms_loads && dim == GLSL_SAMPLER_DIM_MS;
      CHECK(a.intr && a.predicated == bound);
      CHECK(!!(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS) == bound);
      CHECK(a.descriptor_words == (bound && format == PIPE_FORMAT_NONE));
      ralloc_free(a.nir);

      a = lower(nir_intrinsic_image_deref_store, dim, array, format, ms_loads,
                stores);
      CHECK(a.intr && a.predicated == stores);
      CHECK(!!(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS) == stores);
      ralloc_free(a.nir);

      a = lower(nir_intrinsic_image_deref_atomic, dim, array, format, ms_loads,
                stores);
      CHECK(a.intr && a.predicated);
      CHECK(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS);
      ralloc_free(a.nir);
   }
   return true;
}

int
main(void)
{
   unsigned failed = 0;
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
      failed += !check(shapes[i].dim, shapes[i].array, PIPE_FORMAT_NONE);
      failed += !check(shapes[i].dim, shapes[i].array, PIPE_FORMAT_R32_FLOAT);
   }
   glsl_type_singleton_decref();
   printf("robust image access: %u failures\n", failed);
   return failed != 0;
}
