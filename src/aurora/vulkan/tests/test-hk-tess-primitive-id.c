/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * After tessellation, gl_PrimitiveID in a fragment shader is the index of the
 * patch in its instance. The hardware numbers the primitives that the patches
 * are split into, so the evaluation shader writes the index (issue #3730).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_uvs.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"
#include "poly/tessellator.h"
#include "util/blob.h"
#include "vk_graphics_state.h"

#include "hk_nir_eval_test.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Shader code needs a mapping but is not run. */
static struct {
   struct agx_bo bo;
   struct agx_va va;
} code[512];
static unsigned code_count;

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(code_count < ARRAY_SIZE(code));
   const size_t size_B = ALIGN_POT(MAX2(size, 1), 4096);
   struct agx_bo *bo = &code[code_count].bo;
   code[code_count].va = (struct agx_va){
      .addr = dev->shader_base + (code_count + 1) * UINT64_C(0x100000),
      .size_B = size_B,
   };
   *bo = (struct agx_bo){
      .dev = dev,
      .va = &code[code_count].va,
      .size = size_B,
      ._map = calloc(1, size_B),
   };
   CHECK(bo->_map);
   p_atomic_set(&bo->refcnt, 2);
   code_count++;
   return bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

static const struct tess_mode {
   const char *name;
   enum tess_primitive_mode mode;
   bool points;
   enum agx_primitive topology;
} modes[] = {
   {"triangles", TESS_PRIMITIVE_TRIANGLES, false, AGX_PRIMITIVE_TRIANGLES},
   {"quads", TESS_PRIMITIVE_QUADS, false, AGX_PRIMITIVE_TRIANGLES},
   {"isolines", TESS_PRIMITIVE_ISOLINES, false, AGX_PRIMITIVE_LINES},
   {"points", TESS_PRIMITIVE_TRIANGLES, true, AGX_PRIMITIVE_POINTS},
};

static nir_builder
stage_builder(mesa_shader_stage stage, const struct tess_mode *mode)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "tess primitive id");
   b.shader->info.internal = false;
   if (mode) {
      b.shader->info.tess._primitive_mode = mode->mode;
      b.shader->info.tess.point_mode = mode->points;
      b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
      b.shader->info.tess.tcs_vertices_out = 3;
   }
   return b;
}

/*
 * The value of the index. Run the evaluation shader for vertices of each patch.
 */
struct tes_run {
   struct poly_tess_params params;
   uint32_t raw_id;
   uint32_t patch_id, app_id;
   unsigned patch_id_writes;
};

static bool
tes_run_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct tes_run *run = env->data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      env->ssa[intr->def.index][0] = run->raw_id;
      return true;
   case nir_intrinsic_load_tess_param_buffer_poly:
      env->ssa[intr->def.index][0] = (uintptr_t)&run->params;
      return true;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      const uint64_t base = (uintptr_t)&run->params;
      const uint64_t addr = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const unsigned size_B = intr->def.bit_size / 8;
      CHECK(addr >= base && addr + intr->def.num_components * size_B <=
                               base + sizeof(run->params));
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         uint64_t value = 0;
         memcpy(&value, (const uint8_t *)(uintptr_t)addr + c * size_B, size_B);
         env->ssa[intr->def.index][c] = value;
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned slot = nir_intrinsic_io_semantics(intr).location;
      if (slot == VARYING_SLOT_PRIMITIVE_ID) {
         run->patch_id = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
         run->patch_id_writes++;
      } else if (slot == VARYING_SLOT_VAR0) {
         run->app_id = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      }
      return true;
   }
   default:
      return false;
   }
}

static nir_shader *
build_lowered_tes(const struct tess_mode *mode)
{
   nir_builder b = stage_builder(MESA_SHADER_TESS_EVAL, mode);
   b.shader->info.io_lowered = true;
   nir_store_output(
      &b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_output(
      &b, nir_load_primitive_id(&b), nir_imm_int(&b, 0), .write_mask = 0x1,
      .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static unsigned
count_patch_id_stores(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         count += intr->intrinsic == nir_intrinsic_store_output &&
                  nir_intrinsic_io_semantics(intr).location ==
                     VARYING_SLOT_PRIMITIVE_ID;
      }
   }
   return count;
}

static void
test_patch_index(const struct tess_mode *mode)
{
   /* Only the driver knows whether the fragment shader reads the index. */
   nir_shader *nir = build_lowered_tes(mode);
   CHECK(poly_nir_lower_tes(nir, true));
   CHECK(count_patch_id_stores(nir) == 0);
   ralloc_free(nir);

   /* The compute variant always writes it, and only once. */
   for (unsigned written = 0; written < 2; ++written) {
      nir = build_lowered_tes(mode);
      if (written)
         CHECK(poly_nir_write_tes_patch_id(nir));
      CHECK(poly_nir_lower_tes(nir, false));
      CHECK(count_patch_id_stores(nir) == 1);
      CHECK(nir->info.outputs_written & VARYING_BIT_PRIMITIVE_ID);
      ralloc_free(nir);
   }

   nir = build_lowered_tes(mode);
   CHECK(poly_nir_write_tes_patch_id(nir));
   CHECK(!poly_nir_write_tes_patch_id(nir));
   CHECK(count_patch_id_stores(nir) == 1);
   CHECK(poly_nir_lower_tes(nir, true));
   CHECK(count_patch_id_stores(nir) == 1);
   CHECK(nir->info.outputs_written & VARYING_BIT_PRIMITIVE_ID);
   nir_validate_shader(nir, "patch index");

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);
   struct tes_run run = {0};
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc + 1, sizeof(*env.ssa)),
      .num_ssa = impl->ssa_alloc + 1,
      .intrinsic = tes_run_intrinsic,
      .data = &run,
   };
   CHECK(env.ssa);

   /* One draw has the patches of all instances, one after the other. */
   static const unsigned patches[] = {1, 2, 5, 64};
   static const unsigned vertices[] = {0, 1, 9, POLY_TES_PATCH_ID_STRIDE - 1};
   const unsigned instances = 3;
   for (unsigned p = 0; p < ARRAY_SIZE(patches); ++p) {
      run.params.patches_per_instance = patches[p];
      for (unsigned i = 0; i < patches[p] * instances; ++i) {
         for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v) {
            run.raw_id = i * POLY_TES_PATCH_ID_STRIDE + vertices[v];
            run.patch_id = run.app_id = ~0u;
            run.patch_id_writes = 0;
            nir_block *prev = NULL;
            hk_eval_cf_list(&env, &impl->body, &prev);
            CHECK(run.patch_id_writes == 1);
            CHECK(run.patch_id == i % patches[p]);
            CHECK(run.app_id == run.patch_id);
         }
      }
   }
   free(env.ssa);
   ralloc_free(nir);
}

/*
 * The stages that the driver compiles, together and apart.
 */
struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_cmd_buffer *cmd;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   f->cmd = calloc(1, sizeof(*f->cmd));
   CHECK(f->instance && f->pdev && f->dev && f->cmd);

   struct hk_instance *instance = f->instance;
   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   struct hk_physical_device *pdev = f->pdev;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   struct hk_device *dev = f->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.tessellationShader = true;
   dev->vk.enabled_features.geometryShader = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   u_rwlock_init(&dev->shader_binary_cache.lock);
}

static void
fixture_fini(struct fixture *f)
{
   hk_shader_binary_cache_finish(f->dev);
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   for (unsigned i = 0; i < code_count; ++i)
      free(code[i].bo._map);
   code_count = 0;
   free(f->cmd);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
}

static nir_variable *
io_var(nir_builder *b, nir_variable_mode mode, const struct glsl_type *type,
       gl_varying_slot slot)
{
   nir_variable *var = nir_variable_create(b->shader, mode, type, NULL);
   var->data.location = slot;
   if (slot == VARYING_SLOT_PRIMITIVE_ID || slot >= VARYING_SLOT_VAR0)
      var->data.interpolation = INTERP_MODE_FLAT;
   return var;
}

static nir_def *
load_element(nir_builder *b, nir_variable *var, nir_def *index)
{
   return nir_load_deref(
      b, nir_build_deref_array(b, nir_build_deref_var(b, var), index));
}

static nir_shader *
build_vs(void)
{
   nir_builder b = stage_builder(MESA_SHADER_VERTEX, NULL);
   nir_variable *pos =
      io_var(&b, nir_var_shader_out, glsl_vec4_type(), VARYING_SLOT_POS);
   nir_def *id = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_var(&b, pos,
                 nir_vec4(&b, id, nir_fmul_imm(&b, id, 0.5f),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_tcs(const struct tess_mode *mode)
{
   nir_builder b = stage_builder(MESA_SHADER_TESS_CTRL, mode);
   nir_variable *in =
      io_var(&b, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 32, 0),
             VARYING_SLOT_POS);
   nir_variable *out =
      io_var(&b, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), 3, 0),
             VARYING_SLOT_POS);
   nir_def *id = nir_load_invocation_id(&b);
   nir_store_deref(&b,
                   nir_build_deref_array(&b, nir_build_deref_var(&b, out), id),
                   load_element(&b, in, id), 0xf);

   static const struct {
      gl_varying_slot slot;
      unsigned count;
   } levels[] = {{VARYING_SLOT_TESS_LEVEL_OUTER, 4},
                 {VARYING_SLOT_TESS_LEVEL_INNER, 2}};
   for (unsigned l = 0; l < ARRAY_SIZE(levels); ++l) {
      nir_variable *var =
         io_var(&b, nir_var_shader_out,
                glsl_array_type(glsl_float_type(), levels[l].count, 0),
                levels[l].slot);
      var->data.patch = true;
      var->data.compact = true;
      for (unsigned i = 0; i < levels[l].count; ++i) {
         nir_store_deref(
            &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), i),
            nir_imm_float(&b, 3.0f), 0x1);
      }
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static const struct glsl_type *
user_type(unsigned words, unsigned slot)
{
   return glsl_vector_type(GLSL_TYPE_UINT, MIN2(words - 4 * slot, 4));
}

/* Write `words` words for the fragment shader. The first is gl_PrimitiveID. */
static nir_shader *
build_tes(const struct tess_mode *mode, unsigned words)
{
   nir_builder b = stage_builder(MESA_SHADER_TESS_EVAL, mode);
   nir_variable *in =
      io_var(&b, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 32, 0),
             VARYING_SLOT_POS);
   nir_variable *pos =
      io_var(&b, nir_var_shader_out, glsl_vec4_type(), VARYING_SLOT_POS);
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned v = 0; v < 3; ++v) {
      sum = nir_fadd(&b, sum,
                     nir_fmul(&b, load_element(&b, in, nir_imm_int(&b, v)),
                              nir_replicate(&b, nir_channel(&b, coord, v), 4)));
   }
   nir_store_var(&b, pos, sum, 0xf);

   for (unsigned slot = 0; slot < DIV_ROUND_UP(words, 4); ++slot) {
      const struct glsl_type *type = user_type(words, slot);
      const unsigned comps = glsl_get_vector_elements(type);
      nir_variable *var =
         io_var(&b, nir_var_shader_out, type, VARYING_SLOT_VAR0 + slot);
      nir_def *value[4];
      for (unsigned c = 0; c < comps; ++c) {
         value[c] =
            nir_f2u32(&b, nir_fmul_imm(&b, nir_channel(&b, coord, c % 2),
                                       1000.0f * (4 * slot + c)));
      }
      if (slot == 0)
         value[0] = nir_load_primitive_id(&b);
      nir_store_var(&b, var, nir_vec(&b, value, comps), BITFIELD_MASK(comps));
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_fs(unsigned words, bool read_id)
{
   nir_builder b = stage_builder(MESA_SHADER_FRAGMENT, NULL);
   nir_def *first = NULL, *sum = nir_imm_int(&b, 0);
   for (unsigned slot = 0; slot < DIV_ROUND_UP(words, 4); ++slot) {
      const struct glsl_type *type = user_type(words, slot);
      nir_def *value = nir_load_var(
         &b, io_var(&b, nir_var_shader_in, type, VARYING_SLOT_VAR0 + slot));
      for (unsigned c = 0; c < glsl_get_vector_elements(type); ++c)
         sum = nir_ixor(&b, sum, nir_channel(&b, value, c));
      if (slot == 0)
         first = nir_channel(&b, value, 0);
   }
   if (read_id) {
      nir_def *id =
         nir_load_var(&b, io_var(&b, nir_var_shader_in, glsl_uint_type(),
                                 VARYING_SLOT_PRIMITIVE_ID));
      first = nir_isub(&b, first, id);
   }

   nir_variable *color = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_vec4_type(), "color");
   color->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, color,
                 nir_vec4(&b, nir_u2f32(&b, first), nir_u2f32(&b, sum),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static const struct vk_input_assembly_state ia = {
   .primitive_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
};
static const struct vk_rasterization_state rs = {
   .provoking_vertex = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
};
static const struct vk_multisample_state ms = {
   .rasterization_samples = 1,
};
static const struct vk_render_pass_state rp = {
   .color_attachment_count = 1,
   .color_attachment_formats = {VK_FORMAT_R16G16B16A16_SFLOAT},
};
static const struct vk_multiview_state mv = {
   .view_mask = 0,
};
static const struct vk_color_blend_state cb = {
   .attachment_count = 1,
   .attachments = {{.write_mask = 0xf}},
};
static const struct vk_color_attachment_location_state cal = {
   .color_map = {0},
};
static const struct vk_input_attachment_location_state ial = {0};

#define PRE_RASTER_STAGES                                                      \
   (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |    \
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)

/* A pipeline with these stages, or a library if it may get more of them. */
static struct vk_graphics_pipeline_state
pipeline_state(VkShaderStageFlags stages, bool library)
{
   return (struct vk_graphics_pipeline_state){
      .shader_stages = stages,
      .ia = &ia,
      .rs = &rs,
      .ms = &ms,
      .rp = &rp,
      .mv = &mv,
      .cb = &cb,
      .cal = &cal,
      .ial = library ? NULL : &ial,
   };
}

/* Compile stages that are known to go together. Without `state`, they are
 * shader objects. */
static void
compile(struct fixture *f, unsigned count, nir_shader *const *nir,
        VkShaderStageFlags next_stage,
        const struct vk_graphics_pipeline_state *state,
        struct hk_api_shader **out)
{
   struct vk_shader_compile_info infos[4] = {0};
   struct vk_shader *shaders[4] = {NULL};
   CHECK(count <= ARRAY_SIZE(infos));
   for (unsigned i = 0; i < count; ++i) {
      infos[i] = (struct vk_shader_compile_info){
         .stage = nir[i]->info.stage,
         .flags = count > 1 ? VK_SHADER_CREATE_LINK_STAGE_BIT_EXT : 0,
         .next_stage_mask = i + 1 < count
                               ? mesa_to_vk_shader_stage(nir[i + 1]->info.stage)
                               : next_stage,
         .nir = nir[i],
         .robustness = &vk_robustness_disabled,
      };
   }
   CHECK(
      hk_device_shader_ops.compile(&f->dev->vk, count, infos, state,
                                   state ? &f->dev->vk.enabled_features : NULL,
                                   &f->dev->vk.alloc, shaders) == VK_SUCCESS);
   for (unsigned i = 0; i < count; ++i) {
      CHECK(shaders[i]);
      out[i] = container_of(shaders[i], struct hk_api_shader, vk);
   }
}

static void
destroy(struct fixture *f, unsigned count, struct hk_api_shader **shaders)
{
   for (unsigned i = 0; i < count; ++i)
      vk_shader_destroy(&f->dev->vk, &shaders[i]->vk, &f->dev->vk.alloc);
}

static struct hk_api_shader *
compile_one(struct fixture *f, nir_shader *nir, VkShaderStageFlags next_stage)
{
   struct hk_api_shader *shader;
   compile(f, 1, &nir, next_stage, NULL, &shader);
   return shader;
}

static const struct agx_unlinked_uvs_layout *
hw_layout(const struct hk_api_shader *tes)
{
   const struct hk_shader *hw = &tes->variants[HK_VS_VARIANT_HW];
   CHECK(hw->compiled);
   /* Both describe the same outputs. */
   CHECK(!(hw->info.uvs.written & VARYING_BIT_PRIMITIVE_ID) ==
         !(hw->b.info.outputs & VARYING_BIT_PRIMITIVE_ID));
   CHECK(hw->info.uvs.components[VARYING_SLOT_PRIMITIVE_ID] ==
         !!(hw->info.uvs.written & VARYING_BIT_PRIMITIVE_ID));
   return &hw->info.uvs;
}

static bool
writes_id(const struct hk_api_shader *tes)
{
   return hw_layout(tes)->written & VARYING_BIT_PRIMITIVE_ID;
}

/* Link the two as a draw does. Return whether the fragment shader gets the
 * number of the primitive from the hardware. */
static bool
hardware_numbers(struct fixture *f, const struct tess_mode *mode,
                 struct hk_api_shader *vs, struct hk_api_shader *tes,
                 struct hk_api_shader *fs)
{
   struct hk_graphics_state *gfx = &f->cmd->state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   gfx->shaders[MESA_SHADER_TESS_EVAL] = tes;
   gfx->topology = mode->topology;
   gfx->provoking = 0;

   const struct hk_shader *hw = hk_bound_hw_vs(gfx);
   CHECK(hw == &tes->variants[HK_VS_VARIANT_HW]);
   const struct hk_shader *frag = hk_any_variant(fs);
   static struct hk_linked_shader linked;
   linked.b.cf = frag->b.info.varyings.fs;
   struct agx_varyings_fs *cf = &linked.b.cf;

   agx_assign_uvs(&gfx->linked_varyings, &hw->info.uvs,
                  frag->info.fs.interp.flat, frag->info.fs.interp.linear);
   static uint32_t words[(AGX_CF_BINDING_HEADER_LENGTH +
                          AGX_MAX_CF_BINDINGS * AGX_CF_BINDING_LENGTH) /
                         4];
   bool generated = false;
   agx_link_varyings_vs_fs(words, &gfx->linked_varyings, hw->info.uvs.user_size,
                           cf, gfx->provoking, 0, &generated);

   if (agx_chip_native_agx3(f->dev->dev.chip))
      CHECK(hk_g17p_smooth_varyings_supported(f->cmd, &linked));

   bool reads = false;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      if (cf->bindings[i].slot != VARYING_SLOT_PRIMITIVE_ID)
         continue;
      reads = true;
      CHECK(cf->bindings[i].count == 1 && !cf->bindings[i].smooth);
   }
   CHECK(!generated || reads);
   /* A word after gl_Position. */
   if (reads && !generated)
      CHECK(gfx->linked_varyings.slots[VARYING_SLOT_PRIMITIVE_ID] >= 4);
   return generated;
}

static void
test_pipeline(struct fixture *f, const struct tess_mode *mode)
{
   for (unsigned read = 0; read < 2; ++read) {
      nir_shader *nir[] = {build_vs(), build_tcs(mode), build_tes(mode, 6),
                           build_fs(6, read)};
      const struct vk_graphics_pipeline_state state = pipeline_state(
         PRE_RASTER_STAGES | VK_SHADER_STAGE_FRAGMENT_BIT, false);
      struct hk_api_shader *s[4];
      compile(f, 4, nir, 0, &state, s);

      /* It takes a word of every vertex, so write it only if it is read. */
      CHECK(writes_id(s[2]) == read);
      CHECK(!hardware_numbers(f, mode, s[0], s[2], s[3]));
      destroy(f, 4, s);
   }
}

static void
check_unlinked(struct fixture *f, const struct tess_mode *mode,
               struct hk_api_shader *vs, struct hk_api_shader *tes)
{
   CHECK(writes_id(tes));
   for (unsigned read = 0; read < 2; ++read) {
      struct hk_api_shader *fs = compile_one(f, build_fs(6, read), 0);
      CHECK(!hardware_numbers(f, mode, vs, tes, fs));
      destroy(f, 1, &fs);
   }
}

/* The fragment shader comes later. */
static void
test_library(struct fixture *f, const struct tess_mode *mode)
{
   nir_shader *nir[] = {build_vs(), build_tcs(mode), build_tes(mode, 6)};
   const struct vk_graphics_pipeline_state library =
      pipeline_state(PRE_RASTER_STAGES, true);
   struct hk_api_shader *s[3];
   compile(f, 3, nir, VK_SHADER_STAGE_FRAGMENT_BIT, &library, s);
   check_unlinked(f, mode, s[0], s[2]);
   destroy(f, 3, s);

   /* There is none. */
   nir_shader *discard_nir[] = {build_vs(), build_tcs(mode),
                                build_tes(mode, 6)};
   const struct vk_graphics_pipeline_state discard =
      pipeline_state(PRE_RASTER_STAGES, false);
   compile(f, 3, discard_nir, VK_SHADER_STAGE_FRAGMENT_BIT, &discard, s);
   CHECK(!writes_id(s[2]));
   destroy(f, 3, s);

   /* So the pipeline cache must tell the two apart. */
   blake3_hash hash[2];
   const struct vk_graphics_pipeline_state *states[] = {&library, &discard};
   for (unsigned i = 0; i < 2; ++i) {
      hk_device_shader_ops.hash_state(&f->pdev->vk, states[i],
                                      &f->dev->vk.enabled_features,
                                      PRE_RASTER_STAGES, hash[i]);
   }
   CHECK(memcmp(hash[0], hash[1], sizeof(hash[0])));
}

static struct hk_api_shader *
round_trip(struct fixture *f, struct hk_api_shader *shader)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *copy = NULL;
   CHECK(hk_device_shader_ops.deserialize(
            &f->dev->vk, &reader, hk_shader_binary_version(f->pdev->dev.chip),
            &f->dev->vk.alloc, &copy) == VK_SUCCESS);
   blob_finish(&blob);
   CHECK(copy);
   return container_of(copy, struct hk_api_shader, vk);
}

static void
test_shader_object(struct fixture *f, const struct tess_mode *mode)
{
   struct hk_api_shader *vs =
      compile_one(f, build_vs(), VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);

   struct hk_api_shader *tes =
      compile_one(f, build_tes(mode, 6), VK_SHADER_STAGE_FRAGMENT_BIT);
   check_unlinked(f, mode, vs, tes);
   struct hk_api_shader *copy = round_trip(f, tes);
   check_unlinked(f, mode, vs, copy);
   destroy(f, 1, &copy);

   /* The compute variant for the geometry shaders that the driver adds is
    * compiled from the same NIR on first use. */
   if (tes->sw_vs_source) {
      CHECK(hk_sw_vs_twin(f->dev, tes));
      const struct hk_shader *sw = hk_api_shader_sw_vs(tes);
      CHECK(sw->compiled);
      CHECK(sw->b.info.outputs & VARYING_BIT_PRIMITIVE_ID);
   } else {
      CHECK(mode->points || mode->mode == TESS_PRIMITIVE_ISOLINES);
   }
   destroy(f, 1, &tes);

   /* With a geometry shader, that one says what the fragment shader reads. */
   tes = compile_one(f, build_tes(mode, 6), VK_SHADER_STAGE_GEOMETRY_BIT);
   const struct hk_shader *hw = &tes->variants[HK_VS_VARIANT_HW];
   const struct hk_shader *sw = &tes->variants[HK_VS_VARIANT_SW];
   CHECK(!hw->compiled || !writes_id(tes));
   CHECK(sw->compiled && (sw->b.info.outputs & VARYING_BIT_PRIMITIVE_ID));
   destroy(f, 1, &tes);

   /* Either can follow. */
   tes =
      compile_one(f, build_tes(mode, 6),
                  VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
   sw = &tes->variants[HK_VS_VARIANT_SW];
   CHECK(sw->compiled && (sw->b.info.outputs & VARYING_BIT_PRIMITIVE_ID));
   check_unlinked(f, mode, vs, tes);
   destroy(f, 1, &tes);
   destroy(f, 1, &vs);
}

/* An evaluation shader can write all the words that the hardware interpolates.
 * The index then has none, as with the geometry shaders that the driver adds,
 * and Layer goes before the index does. */
static void
test_full_interface(struct fixture *f)
{
   const enum agx_chip chip = f->dev->dev.chip;
   const struct tess_mode *mode = &modes[0];
   const bool layer = agx_chip_agx3_path(chip);
   const unsigned max = agx_chip_max_vgt_output_components(chip) - 4;
   CHECK(max <= HK_MAX_INTERPOLATED_WORDS);

   struct hk_api_shader *vs =
      compile_one(f, build_vs(), VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);
   for (unsigned words = max - 3; words <= max; ++words) {
      struct hk_api_shader *tes =
         compile_one(f, build_tes(mode, words), VK_SHADER_STAGE_FRAGMENT_BIT);
      const struct agx_unlinked_uvs_layout *uvs = hw_layout(tes);
      const bool id_fits = words + 1 <= HK_MAX_INTERPOLATED_WORDS;
      const bool layer_fits = layer && words + 2 <= HK_MAX_INTERPOLATED_WORDS;
      CHECK(writes_id(tes) == id_fits);
      CHECK(!!(uvs->written & VARYING_BIT_LAYER) == layer_fits);
      CHECK(uvs->user_size == words + id_fits + layer_fits);
      CHECK(uvs->user_size <= HK_MAX_INTERPOLATED_WORDS);
      CHECK(uvs->size <= agx_chip_max_uvs_words(chip));

      struct hk_api_shader *fs = compile_one(f, build_fs(words, true), 0);
      CHECK(hardware_numbers(f, mode, vs, tes, fs) == !id_fits);
      destroy(f, 1, &fs);
      destroy(f, 1, &tes);
   }
   destroy(f, 1, &vs);
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
   } chips[] = {
      {"g13g", AGX_CHIP_G13G}, {"g14g", AGX_CHIP_G14G}, {"g15g", AGX_CHIP_G15G},
      {"g16g", AGX_CHIP_G16G}, {"g17p", AGX_CHIP_G17P}, {"g17g", AGX_CHIP_G17G},
      {"g18g", AGX_CHIP_G18G},
   };

   glsl_type_singleton_init_or_ref();
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m)
      test_patch_index(&modes[m]);

   unsigned tested = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (argc > 1 && strcmp(argv[1], chips[i].name))
         continue;
      struct fixture f;
      for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
         fprintf(stderr, "%s %s\n", chips[i].name, modes[m].name);
         fixture_init(&f, chips[i].chip);
         test_pipeline(&f, &modes[m]);
         test_library(&f, &modes[m]);
         test_shader_object(&f, &modes[m]);
         fixture_fini(&f);
      }
      fixture_init(&f, chips[i].chip);
      test_full_interface(&f);
      fixture_fini(&f);
      tested++;
   }
   glsl_type_singleton_decref();
   CHECK(tested);
   printf("hk_tess_primitive_id tests passed.\n");
   return 0;
}
