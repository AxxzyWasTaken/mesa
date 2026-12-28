/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A vertex shader with a ray query on AGX3B, as the driver compiles it. The
 * hardware variant runs in a render. The software variant, for a geometry or
 * tessellation stage behind it, is a compute kernel. The query context of a
 * render ends in four dwords and that of a kernel in two, and each variant must
 * take its own, whichever stage the application or the driver adds.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_vertex_preamble.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"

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
} code[128];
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

/* How many dwords the programs of each kind store at the end of the query
 * context. The software variant is a compute shader by the time it gets here. */
static unsigned render_dwords, kernel_dwords;
static unsigned last_intersect_ctx_base;

static void
note_compile(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
            last_intersect_ctx_base = nir_intrinsic_base(intr);
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_store_scs_agx ||
             nir_intrinsic_base(intr) != 0x6068)
            continue;

         CHECK(nir->info.stage == MESA_SHADER_VERTEX ||
               nir->info.stage == MESA_SHADER_COMPUTE);
         unsigned *dwords = nir->info.stage == MESA_SHADER_VERTEX
                               ? &render_dwords
                               : &kernel_dwords;
         CHECK(!*dwords || *dwords == intr->num_components);
         *dwords = intr->num_components;
      }
   }
}

__typeof__(agx_compile_shader_nir) __real_agx_compile_shader_nir,
                                   __wrap_agx_compile_shader_nir;
bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   note_compile(nir);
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
   note_compile(nir);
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
   dev->vk.enabled_features.transformFeedback = true;
   dev->vk.enabled_features.rayQuery = true;
   dev->vk.enabled_features.accelerationStructure = true;
   dev->dev = pdev->dev;
   dev->gen1_native_rq = true;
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

/* gl_Position depends on whether a ray hits. */
static nir_shader *
build_vs(bool xfb)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vertex query");
   b.shader->info.internal = false;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, UINT64_C(0x10003000000)), .align_mul = 8);
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_vec3(&b, x, nir_imm_float(&b, 0), nir_imm_float(&b, 0)),
                     nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 9));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_pop_loop(&b, NULL);
   nir_def *type =
      nir_rq_load(&b, 1, 32, rq,
                  .ray_query_value = nir_ray_query_value_intersection_type,
                  .committed = true);

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos,
                 nir_vec4(&b, x, nir_u2f32(&b, type), nir_imm_float(&b, 0),
                          nir_imm_float(&b, 1)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   if (xfb) {
      nir_xfb_info *info = rzalloc_size(b.shader, nir_xfb_info_size(1));
      CHECK(info);
      info->buffers_written = 1;
      info->streams_written = 1;
      info->buffers[0].stride = 16;
      info->buffers[0].varying_count = 1;
      info->output_count = 1;
      info->outputs[0] = (nir_xfb_output_info){
         .location = VARYING_SLOT_POS,
         .component_mask = 0xf,
      };
      b.shader->xfb_info = info;
      b.shader->info.has_transform_feedback_varyings = true;
   }
   return b.shader;
}

/* As a shader object. The software variant is compiled along with it if it is
 * known to be needed. */
static struct hk_api_shader *
compile(struct fixture *f, VkShaderStageFlags next_stage, bool xfb)
{
   nir_shader *nir = build_vs(xfb);
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered && !nir->xfb_info == !xfb);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .next_stage_mask = next_stage,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_shader *shader = NULL;
   render_dwords = kernel_dwords = 0;
   CHECK(hk_device_shader_ops.compile(
            &f->dev->vk, 1, &info, NULL, NULL, &f->dev->vk.alloc, &shader) ==
         VK_SUCCESS);
   CHECK(shader);

   struct hk_api_shader *vs = container_of(shader, struct hk_api_shader, vk);
   CHECK(vs->variants[HK_VS_VARIANT_HW].info.agx3_gen1_fragment_rq);
   CHECK(render_dwords == 4);
   return vs;
}

static void
check_software(const struct hk_shader *sw)
{
   CHECK(sw->compiled && sw->b.info.stage == MESA_SHADER_COMPUTE);
   CHECK(sw->b.info.uses_ray_traversal && sw->info.agx3_gen1_fragment_rq);
   CHECK(kernel_dwords == 2);
}

static void
test_variants(struct fixture *f)
{
   static const struct {
      VkShaderStageFlags next_stage;
      bool xfb;
   } cases[] = {
      {VK_SHADER_STAGE_GEOMETRY_BIT, false},
      {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, false},
      /* A shader object can name every stage that may follow. */
      {VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_GEOMETRY_BIT, false},
      /* The driver captures the outputs in a geometry shader of its own. */
      {VK_SHADER_STAGE_FRAGMENT_BIT, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      fprintf(stderr, "next stages 0x%x, transform feedback %u\n",
              cases[i].next_stage, cases[i].xfb);
      struct hk_api_shader *vs =
         compile(f, cases[i].next_stage, cases[i].xfb);
      check_software(&vs->variants[HK_VS_VARIANT_SW]);
      vk_shader_destroy(&f->dev->vk, &vs->vk, &f->dev->vk.alloc);
   }

   /* Dynamic state can ask for such a geometry shader too, for conservative
    * rasterization or stippled lines. The variant then comes from the NIR that
    * the shader keeps. */
   struct hk_api_shader *vs = compile(f, VK_SHADER_STAGE_FRAGMENT_BIT, false);
   CHECK(!vs->variants[HK_VS_VARIANT_SW].compiled && kernel_dwords == 0);
   CHECK(vs->sw_vs_source && hk_sw_vs_twin(f->dev, vs));
   check_software(hk_api_shader_sw_vs(vs));
   vk_shader_destroy(&f->dev->vk, &vs->vk, &f->dev->vk.alloc);
}

static nir_shader *
build_cs_rq(bool candidates)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      candidates ? "compute candidate query" : "compute compact query");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;
   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, UINT64_C(0x10003000000)), .align_mul = 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, candidates ? 0x0u : 0x201u),
                     nir_imm_int(&b, 0xff),
                     nir_vec3(&b, nir_u2f32(&b, gid), nir_imm_float(&b, 0),
                              nir_imm_float(&b, 0)),
                     nir_imm_float(&b, 0.001f), nir_imm_vec3(&b, 0, 0, 1),
                     nir_imm_float(&b, 100.0f));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   if (candidates) {
      nir_def *cand_type = nir_rq_load(
         &b, 1, 32, rq,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = false);
      nir_push_if(&b, nir_ieq_imm(&b, cand_type, 0));
      nir_rq_confirm_intersection(&b, rq);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, NULL);

   nir_def *inst_id = nir_rq_load(
      &b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_instance_id,
      .committed = true);
   nir_def *hit_t = nir_rq_load(
      &b, 1, 32, rq,
      .ray_query_value = nir_ray_query_value_intersection_t,
      .committed = true);
   nir_store_global(&b, nir_vec2(&b, inst_id, hit_t),
                    nir_iadd(&b, nir_imm_int64(&b, UINT64_C(0x200000000)),
                             nir_u2u64(&b, nir_imul_imm(&b, gid, 8))),
                    .align_mul = 8, .write_mask = 3);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
test_compute_rq_compact_detection(struct fixture *f)
{
   for (unsigned cand = 0; cand < 2; ++cand) {
      nir_shader *nir = build_cs_rq(cand != 0);
      hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                          &vk_robustness_disabled);
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_COMPUTE,
         .nir = nir,
         .robustness = &vk_robustness_disabled,
      };
      struct vk_shader *shader = NULL;
      render_dwords = kernel_dwords = 0;
      last_intersect_ctx_base = ~0u;
      CHECK(hk_device_shader_ops.compile(&f->dev->vk, 1, &info, NULL, NULL,
                                         &f->dev->vk.alloc, &shader) ==
            VK_SUCCESS);
      CHECK(shader);

      struct hk_api_shader *cs = container_of(shader, struct hk_api_shader, vk);
      const struct hk_shader *v = &cs->variants[0];
      CHECK(v->compiled && v->b.info.uses_ray_traversal);
      CHECK(v->info.agx3b_gen1_rq_compact == (cand == 0));
      CHECK(v->info.agx3_root_uniform == HK_NATIVE_QUERY_STATE_HALFS);
      CHECK(last_intersect_ctx_base ==
            (cand ? HK_GEN1_RQ_CANDIDATE_CONTEXT_UNIFORM
                  : HK_GEN1_RQ_COMPACT_CONTEXT_UNIFORM));
      vk_shader_destroy(&f->dev->vk, &cs->vk, &f->dev->vk.alloc);
   }
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      fprintf(stderr, "%s\n", agx_chip_name(chips[i]));
      struct fixture f;
      fixture_init(&f, chips[i]);
      test_variants(&f);
      test_compute_rq_compact_detection(&f);
      fixture_fini(&f);
   }
   glsl_type_singleton_decref();
   printf("hk_vertex_query_variants tests passed.\n");
   return 0;
}
