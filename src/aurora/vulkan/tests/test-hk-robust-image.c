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
      enum pipe_format format, bool gen9_bounds)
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

   hk_nir_lower_robust_image_access(b.shader, gen9_bounds);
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

/* Whether the access takes channel c of the coordinate as it is, or else its
 * unsigned minimum with 65535. */
static bool
channel_is_saturated(const nir_intrinsic_instr *intr, unsigned c)
{
   nir_scalar s = nir_scalar_resolved(intr->src[1].ssa, c);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_umin)
      return false;

   nir_scalar limit = nir_scalar_chase_alu_src(s, 1);
   return nir_scalar_is_const(limit) && nir_scalar_as_uint(limit) == UINT16_MAX;
}

/* The predicate and the mark that stops agx_nir_lower_texture bounding the
 * access again go together. */
static bool
check(enum glsl_sampler_dim dim, bool array, enum pipe_format format)
{
   for (unsigned gen9 = 0; gen9 < 2; ++gen9) {
      const bool ms = dim == GLSL_SAMPLER_DIM_MS;

      /* Only a multisampled load needs a predicate. Without a format its
       * out-of-bounds alpha comes from the bound view. */
      struct access a =
         lower(nir_intrinsic_image_deref_load, dim, array, format, gen9);
      const bool bound = gen9 && ms;
      CHECK(a.intr && a.predicated == bound);
      CHECK(!!(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS) == bound);
      CHECK(a.descriptor_words == (bound && format == PIPE_FORMAT_NONE));
      ralloc_free(a.nir);

      /* A store goes to the hardware with its own coordinate, but for a layer
       * that does not fit in 16 bits. */
      a = lower(nir_intrinsic_image_deref_store, dim, array, format, gen9);
      CHECK(a.intr && !a.predicated);
      CHECK(!(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS));
      const bool layered = !ms && (array || dim == GLSL_SAMPLER_DIM_CUBE);
      const unsigned coords = nir_image_intrinsic_coord_components(a.intr);
      for (unsigned c = 0; c < coords; ++c) {
         CHECK(channel_is_saturated(a.intr, c) ==
               (gen9 && layered && c == coords - 1));
      }
      ralloc_free(a.nir);

      a = lower(nir_intrinsic_image_deref_atomic, dim, array, format, gen9);
      CHECK(a.intr && a.predicated);
      CHECK(nir_intrinsic_access(a.intr) & ACCESS_IN_BOUNDS);
      ralloc_free(a.nir);
   }
   return true;
}

enum layer_kind {
   LAYER_CONST_5,
   LAYER_CONST_U16_MAX,
   LAYER_CONST_U16_OVER,
   LAYER_U2U32_U16,
   LAYER_IAND_7,
   LAYER_IAND_17B,
   LAYER_UMOD_6,
   LAYER_UMOD_65536,
   LAYER_UMOD_65537,
   LAYER_UMOD_0,
   LAYER_UDIV_65536,
   LAYER_UDIV_65535,
   LAYER_USHR_16,
   LAYER_USHR_15,
   LAYER_USHR_32,
   LAYER_UBFE_8,
   LAYER_UBFE_16,
   LAYER_UBFE_17,
   LAYER_UBFE_OOB,
   LAYER_BCSEL_U16,
   LAYER_IADD_OVER,
   LAYER_LID_Z_FIXED,
   LAYER_LID_Z_VAR,
   LAYER_LIDX_FIXED,
   LAYER_LIDX_LARGE_WG,
   LAYER_GID_Z,
};

static bool
check_layer_kind(const char *name, enum layer_kind kind, bool expect_saturated)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 6;
   if (kind == LAYER_LID_Z_VAR) {
      b.shader->info.workgroup_size_variable = true;
   } else if (kind == LAYER_LIDX_LARGE_WG) {
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 256;
      b.shader->info.workgroup_size[2] = 2;
   }

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, true, GLSL_TYPE_FLOAT), "image");
   nir_def *image = &nir_build_deref_var(&b, var)->def;
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gidx = nir_channel(&b, gid, 0);
   nir_def *gidy = nir_channel(&b, gid, 1);
   nir_def *gidz = nir_channel(&b, gid, 2);

   nir_def *layer = NULL;
   switch (kind) {
   case LAYER_CONST_5:
      layer = nir_imm_int(&b, 5);
      break;
   case LAYER_CONST_U16_MAX:
      layer = nir_imm_int(&b, UINT16_MAX);
      break;
   case LAYER_CONST_U16_OVER:
      layer = nir_imm_int(&b, (uint32_t)UINT16_MAX + 1u);
      break;
   case LAYER_U2U32_U16:
      layer = nir_u2u32(&b, nir_u2u16(&b, gidz));
      break;
   case LAYER_IAND_7:
      layer = nir_iand_imm(&b, gidz, 7);
      break;
   case LAYER_IAND_17B:
      layer = nir_iand_imm(&b, gidz, 0x1ffff);
      break;
   case LAYER_UMOD_6:
      layer = nir_umod(&b, gidz, nir_imm_int(&b, 6));
      break;
   case LAYER_UMOD_65536:
      layer = nir_umod(&b, gidz, nir_imm_int(&b, 65536));
      break;
   case LAYER_UMOD_65537:
      layer = nir_umod(&b, gidz, nir_imm_int(&b, 65537));
      break;
   case LAYER_UMOD_0:
      layer = nir_umod(&b, gidz, nir_imm_int(&b, 0));
      break;
   case LAYER_UDIV_65536:
      layer = nir_udiv(&b, gidz, nir_imm_int(&b, 65536));
      break;
   case LAYER_UDIV_65535:
      layer = nir_udiv(&b, gidz, nir_imm_int(&b, 65535));
      break;
   case LAYER_USHR_16:
      layer = nir_ushr_imm(&b, gidz, 16);
      break;
   case LAYER_USHR_15:
      layer = nir_ushr_imm(&b, gidz, 15);
      break;
   case LAYER_USHR_32:
      layer = nir_ushr(&b, gidz, nir_imm_int(&b, 32));
      break;
   case LAYER_UBFE_8:
      layer = nir_ubitfield_extract(&b, gidz, nir_imm_int(&b, 4),
                                    nir_imm_int(&b, 8));
      break;
   case LAYER_UBFE_16:
      layer = nir_ubitfield_extract(&b, gidz, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 16));
      break;
   case LAYER_UBFE_17:
      layer = nir_ubitfield_extract(&b, gidz, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 17));
      break;
   case LAYER_UBFE_OOB:
      layer = nir_ubitfield_extract(&b, gidz, nir_imm_int(&b, 24),
                                    nir_imm_int(&b, 16));
      break;
   case LAYER_BCSEL_U16:
      layer = nir_bcsel(&b, nir_ieq_imm(&b, gidx, 0), nir_iand_imm(&b, gidz, 7),
                        nir_imm_int(&b, 3));
      break;
   case LAYER_IADD_OVER:
      layer = nir_iadd_imm(&b, nir_iand_imm(&b, gidz, UINT16_MAX), 1);
      break;
   case LAYER_LID_Z_FIXED:
   case LAYER_LID_Z_VAR:
      layer = nir_channel(&b, nir_load_local_invocation_id(&b), 2);
      break;
   case LAYER_LIDX_FIXED:
   case LAYER_LIDX_LARGE_WG:
      layer = nir_load_local_invocation_index(&b);
      break;
   case LAYER_GID_Z:
      layer = gidz;
      break;
   }

   nir_def *coord = nir_vec4(&b, gidx, gidy, layer, nir_imm_int(&b, 0));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, image, coord, zero, nir_imm_vec4(&b, 1, 2, 3, 4),
                         zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                         .image_array = true, .format = PIPE_FORMAT_R32_FLOAT,
                         .src_type = nir_type_float32);

   const bool progress = hk_nir_lower_robust_image_access(b.shader, true);
   nir_validate_shader(b.shader, "after check_layer_kind");

   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_image_deref_store)
            store = nir_instr_as_intrinsic(instr);
      }
   }

   bool ok = store && progress == expect_saturated &&
             channel_is_saturated(store, 2) == expect_saturated &&
             !channel_is_saturated(store, 0) && !channel_is_saturated(store, 1);
   if (!ok) {
      fprintf(stderr, "%s: expected saturated=%u, got progress=%u sat=%u\n",
              name, expect_saturated, progress,
              store ? channel_is_saturated(store, 2) : 0);
   }
   ralloc_free(b.shader);
   return ok;
}

static unsigned
check_layer_saturation_elision(void)
{
   static const struct {
      const char *name;
      enum layer_kind kind;
      bool expect_saturated;
   } cases[] = {
      {"const_5", LAYER_CONST_5, false},
      {"const_u16_max", LAYER_CONST_U16_MAX, false},
      {"const_u16_over", LAYER_CONST_U16_OVER, true},
      {"u2u32_u16", LAYER_U2U32_U16, false},
      {"iand_7", LAYER_IAND_7, false},
      {"iand_17b", LAYER_IAND_17B, true},
      {"umod_6", LAYER_UMOD_6, false},
      {"umod_65536", LAYER_UMOD_65536, false},
      {"umod_65537", LAYER_UMOD_65537, true},
      {"umod_0", LAYER_UMOD_0, true},
      {"udiv_65536", LAYER_UDIV_65536, false},
      {"udiv_65535", LAYER_UDIV_65535, true},
      {"ushr_16", LAYER_USHR_16, false},
      {"ushr_15", LAYER_USHR_15, true},
      {"ushr_32", LAYER_USHR_32, true},
      {"ubfe_8", LAYER_UBFE_8, false},
      {"ubfe_16", LAYER_UBFE_16, false},
      {"ubfe_17", LAYER_UBFE_17, true},
      {"ubfe_oob", LAYER_UBFE_OOB, true},
      {"bcsel_u16", LAYER_BCSEL_U16, false},
      {"iadd_over", LAYER_IADD_OVER, true},
      {"lid_z_fixed", LAYER_LID_Z_FIXED, false},
      {"lid_z_var", LAYER_LID_Z_VAR, true},
      {"lidx_fixed", LAYER_LIDX_FIXED, false},
      {"lidx_large_wg", LAYER_LIDX_LARGE_WG, true},
      {"gid_z", LAYER_GID_Z, true},
   };

   unsigned failed = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i)
      failed += !check_layer_kind(cases[i].name, cases[i].kind,
                                  cases[i].expect_saturated);
   return failed;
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
   failed += check_layer_saturation_elision();
   glsl_type_singleton_decref();
   printf("robust image access: %u failures\n", failed);
   return failed != 0;
}
