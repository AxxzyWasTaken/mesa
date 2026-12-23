/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A shader object can name a geometry or tessellation stage and be drawn
 * without it. The geometry shaders that the driver adds and PerVertexKHR
 * inputs then read its 16-bit outputs as 32-bit values, so the compute variant
 * writes them as such, and geometry and control shaders narrow what they read.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"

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

/* A half between -2 and -1, and the same number as a float. */
#define HALF_BITS(n)  (0xbe90u + (n))
#define FLOAT_BITS(n) (0xbfd20000u + ((n) << 13))

/* What the programs of one shader do. */
static struct {
   unsigned n;

   /* Constants, in the render and in the compute variant. */
   bool half_word[2], float_word[2];

   /* A 32-bit input that becomes a half. */
   bool narrows;
} seen;

static void
note_instr(nir_instr *instr, bool compute)
{
   if (instr->type == nir_instr_type_load_const) {
      const nir_load_const_instr *load = nir_instr_as_load_const(instr);
      for (unsigned c = 0; c < load->def.num_components; ++c) {
         if (load->def.bit_size != 32)
            continue;
         seen.half_word[compute] |= load->value[c].u32 == HALF_BITS(seen.n);
         seen.float_word[compute] |= load->value[c].u32 == FLOAT_BITS(seen.n);
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2f16_rtne &&
          alu->op != nir_op_f2f16_rtz)
         return;
      for (unsigned c = 0; c < alu->def.num_components; ++c) {
         nir_scalar src =
            nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, c), 0);
         seen.narrows |=
            nir_scalar_is_intrinsic(src) && src.def->bit_size == 32;
      }
   }
}

static void
note_program(const nir_shader *nir)
{
   nir_shader *s = nir_shader_clone(NULL, nir);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            note_instr(instr, s->info.stage == MESA_SHADER_COMPUTE);
      }
   }
   ralloc_free(s);
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   note_program(nir);
   return __real_agx_compile_shader_nir(nir, key, out);
}

__typeof__(agx_compile_shader_nir_capture_ex)
   __real_agx_compile_shader_nir_capture_ex,
   __wrap_agx_compile_shader_nir_capture_ex;
bool
__wrap_agx_compile_shader_nir_capture_ex(nir_shader *nir,
                                         struct agx_shader_key *key,
                                         struct agx_shader_part *out,
                                         struct blob *blob,
                                         nir_shader **post_opt)
{
   note_program(nir);
   return __real_agx_compile_shader_nir_capture_ex(nir, key, out, blob,
                                                   post_opt);
}

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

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
   free(f->dev);
   free(f->pdev);
   free(f->instance);
}

static nir_builder
stage_builder(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "vertex output width");
   b.shader->info.internal = false;
   if (stage == MESA_SHADER_TESS_CTRL || stage == MESA_SHADER_TESS_EVAL) {
      b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
      b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
      b.shader->info.tess.tcs_vertices_out = 3;
   } else if (stage == MESA_SHADER_GEOMETRY) {
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 3;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
   }
   return b;
}

static nir_variable *
io_var(nir_builder *b, nir_variable_mode mode, const struct glsl_type *type,
       gl_varying_slot slot)
{
   nir_variable *var = nir_variable_create(b->shader, mode, type, NULL);
   var->data.location = slot;
   return var;
}

static nir_deref_instr *
element(nir_builder *b, nir_variable *var, nir_def *index)
{
   return nir_build_deref_array(b, nir_build_deref_var(b, var), index);
}

/* Write a half that is a constant. */
static nir_shader *
build_producer(mesa_shader_stage stage)
{
   nir_builder b = stage_builder(stage);
   nir_variable *pos =
      io_var(&b, nir_var_shader_out, glsl_vec4_type(), VARYING_SLOT_POS);
   nir_variable *half =
      io_var(&b, nir_var_shader_out, glsl_float16_t_type(), VARYING_SLOT_VAR0);
   nir_def *x = stage == MESA_SHADER_VERTEX
                   ? nir_u2f32(&b, nir_load_vertex_id(&b))
                   : nir_channel(&b, nir_load_tess_coord(&b), 0);
   nir_store_var(&b, pos,
                 nir_vec4(&b, x, nir_fmul_imm(&b, x, 0.5f),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, half, nir_imm_intN_t(&b, HALF_BITS(seen.n), 16), 0x1);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Multiply the halves of two vertices. */
static nir_def *
product(nir_builder *b, nir_variable *in, nir_def *vertex)
{
   return nir_fmul(b, nir_load_deref(b, element(b, in, vertex)),
                   nir_load_deref(b, element(b, in, nir_imm_int(b, 0))));
}

static nir_shader *
build_gs(void)
{
   nir_builder b = stage_builder(MESA_SHADER_GEOMETRY);
   nir_variable *pos_in =
      io_var(&b, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 3, 0),
             VARYING_SLOT_POS);
   nir_variable *half_in =
      io_var(&b, nir_var_shader_in,
             glsl_array_type(glsl_float16_t_type(), 3, 0), VARYING_SLOT_VAR0);
   nir_variable *pos =
      io_var(&b, nir_var_shader_out, glsl_vec4_type(), VARYING_SLOT_POS);
   nir_variable *half =
      io_var(&b, nir_var_shader_out, glsl_float16_t_type(), VARYING_SLOT_VAR0);
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *vertex = nir_imm_int(&b, v);
      nir_def *value = nir_load_deref(&b, element(&b, pos_in, vertex));
      nir_store_var(&b, pos, nir_fmul_imm(&b, value, 0.5f), 0xf);
      nir_store_var(&b, half, product(&b, half_in, vertex), 0x1);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_tcs(void)
{
   nir_builder b = stage_builder(MESA_SHADER_TESS_CTRL);
   nir_variable *half_in =
      io_var(&b, nir_var_shader_in,
             glsl_array_type(glsl_float16_t_type(), 32, 0), VARYING_SLOT_VAR0);
   nir_variable *half =
      io_var(&b, nir_var_shader_out,
             glsl_array_type(glsl_float16_t_type(), 3, 0), VARYING_SLOT_VAR0);
   nir_def *id = nir_load_invocation_id(&b);
   nir_store_deref(&b, element(&b, half, id), product(&b, half_in, id), 0x1);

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
         nir_store_deref(&b, element(&b, var, nir_imm_int(&b, i)),
                         nir_imm_float(&b, 3.0f), 0x1);
      }
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Compile a shader object that is not linked. */
static void
compile(struct fixture *f, nir_shader *nir, VkShaderStageFlags next_stages)
{
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .next_stage_mask = next_stages,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_shader *shader = NULL;
   CHECK(hk_device_shader_ops.compile(&f->dev->vk, 1, &info, NULL, NULL,
                                      &f->dev->vk.alloc,
                                      &shader) == VK_SUCCESS);
   CHECK(shader);
   vk_shader_destroy(&f->dev->vk, shader, &f->dev->vk.alloc);
}

static void
test_producer(struct fixture *f, mesa_shader_stage stage,
              VkShaderStageFlags next_stages)
{
   /* No two shaders are the same, or the second would not be compiled. */
   static unsigned count;
   memset(&seen, 0, sizeof(seen));
   seen.n = count++;

   fprintf(stderr, "%s before stages 0x%x\n", mesa_shader_stage_name(stage),
           next_stages);
   compile(f, build_producer(stage), next_stages);
   CHECK(seen.float_word[true] && !seen.half_word[true]);
   CHECK(!seen.half_word[false]);
   if (next_stages & VK_SHADER_STAGE_FRAGMENT_BIT)
      CHECK(seen.float_word[false]);
}

static void
test_consumer(struct fixture *f, nir_shader *nir,
              VkShaderStageFlags next_stages)
{
   memset(&seen, 0, sizeof(seen));
   fprintf(stderr, "%s\n", mesa_shader_stage_name(nir->info.stage));
   compile(f, nir, next_stages);
   CHECK(seen.narrows);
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
   const VkShaderStageFlags tcs = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
   const VkShaderStageFlags tes = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
   const VkShaderStageFlags gs = VK_SHADER_STAGE_GEOMETRY_BIT;
   const VkShaderStageFlags fs = VK_SHADER_STAGE_FRAGMENT_BIT;

   glsl_type_singleton_init_or_ref();
   unsigned tested = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (argc > 1 && strcmp(argv[1], chips[i].name))
         continue;
      fprintf(stderr, "%s\n", chips[i].name);
      struct fixture f;
      fixture_init(&f, chips[i].chip);
      test_producer(&f, MESA_SHADER_VERTEX, gs);
      test_producer(&f, MESA_SHADER_VERTEX, tcs);
      test_producer(&f, MESA_SHADER_VERTEX, gs | fs);
      test_producer(&f, MESA_SHADER_VERTEX, tcs | gs | fs);
      test_producer(&f, MESA_SHADER_TESS_EVAL, gs);
      test_producer(&f, MESA_SHADER_TESS_EVAL, gs | fs);
      test_consumer(&f, build_gs(), fs);
      test_consumer(&f, build_tcs(), tes);
      fixture_fini(&f);
      tested++;
   }
   glsl_type_singleton_decref();
   CHECK(tested);
   printf("hk_vertex_output_width tests passed.\n");
   return 0;
}
