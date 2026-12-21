/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * On M5, compiling an unlinked mesh shader without a fragment shader tries
 * adding a default zero layer output and retries from m5_without_layer when
 * the extra layer word pushes user varyings past HK_AGX3_G17P_MAX_USER_WORDS.
 * If mesh_sw_nir was cloned onto nir before that retry, freeing nir must not
 * free mesh_sw_nir out from under the retry.
 */

#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

/* Build a triangle mesh shader writing exactly 125 user varying words
 * (HK_AGX3_G17P_MAX_USER_WORDS = 31 * vec4 + 1 * float). Adding the synthetic
 * default zero layer brings user_size to 126, forcing the m5_without_layer
 * retry path in hk_compile_shader_impl(). */
static nir_shader *
build_full_interface_m5_mesh(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vec4_type(), 3, 0), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *vars[32];
   for (unsigned i = 0; i < 31; ++i) {
      char vname[16];
      snprintf(vname, sizeof(vname), "v%u", i);
      vars[i] = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_array_type(glsl_vec4_type(), 3, 0), vname);
      vars[i]->data.location = VARYING_SLOT_VAR0 + i;
   }
   vars[31] = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_float_type(), 3, 0), "v31");
   vars[31]->data.location = VARYING_SLOT_VAR0 + 31;

   nir_variable *idx = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 1, 0),
      "gl_PrimitiveTriangleIndicesEXT");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1),
                                      nir_imm_int(&b, 0));

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ult_imm(&b, lid, 3));
   {
      nir_def *f = nir_u2f32(&b, lid);
      nir_def *v4 = nir_vec4(&b, f, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
      nir_store_deref(&b,
                      nir_build_deref_array(&b, nir_build_deref_var(&b, pos),
                                            lid),
                      v4, 0xf);
      for (unsigned i = 0; i < 31; ++i) {
         nir_store_deref(
            &b,
            nir_build_deref_array(&b, nir_build_deref_var(&b, vars[i]), lid),
            v4, 0xf);
      }
      nir_store_deref(
         &b,
         nir_build_deref_array(&b, nir_build_deref_var(&b, vars[31]), lid),
         f, 0x1);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   {
      nir_store_deref(
         &b,
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, idx), 0),
         nir_imm_ivec3(&b, 0, 1, 2), 0x7);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
run_for_chip(enum agx_chip chip)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.enabled_features.fragmentShaderBarycentric = true;
   dev->vk.enabled_extensions.EXT_conservative_rasterization = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_MESH,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .flags = VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT,
      .nir = build_full_interface_m5_mesh("full_interface_m5_mesh"),
      .robustness = &vk_robustness_disabled,
   };
   struct vk_features vk_feats = {
      .fragmentShaderBarycentric = true,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &vk_feats, &dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);

   struct hk_api_shader *api = container_of(vk_shader, struct hk_api_shader, vk);
   /* Confirm the default-layer attempt overflowed and retried via
    * m5_without_layer, and that the reparented software mesh variant
    * survived the retry and compiled cleanly. */
   CHECK(!(hk_any_variant(api)->info.mesh.vertex_outputs & VARYING_BIT_LAYER));
   CHECK(hk_sw_mesh_variant(api)->compiled);

   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   run_for_chip(AGX_CHIP_G17G);
   run_for_chip(AGX_CHIP_G17S);
   run_for_chip(AGX_CHIP_G17C);
   glsl_type_singleton_decref();
   printf("PASS: test-hk-m5-mesh-sw-reparent (G17G/G17S/G17C)\n");
   return 0;
}
