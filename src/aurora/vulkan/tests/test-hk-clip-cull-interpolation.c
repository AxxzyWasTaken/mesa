/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * gl_ClipDistance and gl_CullDistance share varying slots, but a fragment
 * shader can read them with different interpolation qualifiers (issue #3740).
 * Compile such stages as the driver does, together and apart, and check that:
 *  - each distance has a coefficient binding with its own qualifier;
 *  - the vertex has it among the words of that qualifier, as the clipper
 *    interpolates the smooth and linear words and copies the flat ones;
 *  - the native AGX3 draw path takes the bindings.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_uvs.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_graphics_state.h"

struct distance_case {
   unsigned clips, culls;

   /* The qualifiers. INTERP_MODE_NONE is an array that is not read. The
    * fragment shader does not declare it either, so it packs the other one at
    * another place than the vertex shader does. */
   enum glsl_interp_mode clip, cull;
};

static enum agx_chip current_chip;
static struct distance_case current;
static bool current_geometry, current_linked;

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr,                                                       \
                 "%s:%d: chip %d, %u clip (mode %d) + %u cull (mode %d), "     \
                 "geometry %d, linked %d: %s\n",                               \
                 __FILE__, __LINE__, current_chip, current.clips,              \
                 current.clip, current.culls, current.cull, current_geometry,  \
                 current_linked, #x);                                          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[1024];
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
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   /* Hold a fixture reference until free_fake_bos() releases the storage. */
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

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

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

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
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.shaderClipDistance = true;
   dev->vk.enabled_features.shaderCullDistance = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   u_rwlock_init(&dev->shader_binary_cache.lock);
}

static void
fixture_fini(struct fixture *f)
{
   hk_shader_binary_cache_finish(f->dev);
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   free(f->cmd);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

static nir_variable *
distance_variable(nir_shader *s, nir_variable_mode mode, gl_varying_slot slot,
                  unsigned size, enum glsl_interp_mode interp)
{
   nir_variable *var = nir_variable_create(
      s, mode, glsl_array_type(glsl_float_type(), size, 0),
      slot == VARYING_SLOT_CLIP_DIST0 ? "gl_ClipDistance" : "gl_CullDistance");
   var->data.location = slot;
   var->data.compact = true;
   var->data.interpolation = interp;
   return var;
}

/* What vk_spirv_to_nir() does with the distances. */
static nir_shader *
finish_shader(nir_builder *b)
{
   nir_gather_clip_cull_distance_sizes_from_vars(b->shader);
   nir_merge_clip_cull_distance_vars(b->shader);
   nir_shader_gather_info(b->shader, b->impl);
   return b->shader;
}

static void
store_distances(nir_builder *b, const struct distance_case *c,
                nir_variable *clip, nir_variable *cull, nir_def *x)
{
   for (unsigned i = 0; i < c->clips + c->culls; ++i) {
      const bool is_clip = i < c->clips;
      nir_deref_instr *elem = nir_build_deref_array_imm(
         b, nir_build_deref_var(b, is_clip ? clip : cull),
         is_clip ? i : i - c->clips);
      nir_store_deref(b, elem, nir_fsin(b, nir_fadd_imm(b, x, i + 1)), 1);
   }
}

/* A geometry shader computes the distances itself, and moves the vertices so
 * that it cannot be folded into the vertex shader. */
static nir_shader *
build_producer(const struct distance_case *c, mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "clip and cull distances %s",
      mesa_shader_stage_name(stage));
   b.shader->info.internal = false;

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *clip =
      distance_variable(b.shader, nir_var_shader_out, VARYING_SLOT_CLIP_DIST0,
                        c->clips, INTERP_MODE_NONE);
   nir_variable *cull =
      distance_variable(b.shader, nir_var_shader_out, VARYING_SLOT_CULL_DIST0,
                        c->culls, INTERP_MODE_NONE);

   if (stage == MESA_SHADER_VERTEX) {
      nir_def *id = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_store_var(&b, pos,
                    nir_vec4(&b, id, nir_fmul(&b, id, id), nir_imm_float(&b, 0),
                             nir_imm_float(&b, 1)),
                    0xf);
      store_distances(&b, c, clip, cull, id);
      return finish_shader(&b);
   }

   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in,
                          glsl_array_type(glsl_vec4_type(), 3, 0), "in_pos");
   in->data.location = VARYING_SLOT_POS;
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *value = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, in), v));
      nir_store_var(&b, pos, nir_fmul_imm(&b, value, 0.5f), 0xf);
      store_distances(&b, c, clip, cull, nir_channel(&b, value, 0));
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   return finish_shader(&b);
}

static nir_shader *
build_fs(const struct distance_case *c)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "clip and cull distances fs");
   b.shader->info.internal = false;

   nir_variable *colour = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "colour");
   colour->data.location = FRAG_RESULT_DATA0;

   nir_def *value = nir_imm_float(&b, 0);
   for (unsigned array = 0; array < 2; ++array) {
      const enum glsl_interp_mode mode = array ? c->cull : c->clip;
      const unsigned size = array ? c->culls : c->clips;
      if (mode == INTERP_MODE_NONE)
         continue;

      nir_variable *var = distance_variable(
         b.shader, nir_var_shader_in,
         array ? VARYING_SLOT_CULL_DIST0 : VARYING_SLOT_CLIP_DIST0, size, mode);
      for (unsigned i = 0; i < size; ++i) {
         nir_def *distance = nir_load_deref(
            &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), i));
         value = nir_fadd(&b, nir_fmul_imm(&b, value, 0.5f), distance);
      }
   }
   nir_store_var(&b, colour, nir_replicate(&b, value, 4), 0xf);
   return finish_shader(&b);
}

static void
compile(struct fixture *f, const struct distance_case *c, bool geometry,
        bool linked, struct vk_shader *out[3])
{
   struct vk_input_assembly_state ia = {
      .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   struct vk_rasterization_state rs = {
      .provoking_vertex = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };
   struct vk_multisample_state ms = {.rasterization_samples = 1};
   struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R16G16B16A16_SFLOAT},
   };
   struct vk_multiview_state mv = {.view_mask = 0};
   struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .attachments = {{.write_mask = 0xf}},
   };
   struct vk_color_attachment_location_state cal = {.color_map = {0}};
   struct vk_graphics_pipeline_state state = {
      .ia = &ia,
      .rs = &rs,
      .ms = &ms,
      .rp = &rp,
      .mv = &mv,
      .cb = &cb,
      .cal = &cal,
   };
   const VkShaderCreateFlagsEXT flags =
      linked ? VK_SHADER_CREATE_LINK_STAGE_BIT_EXT : 0;
   const unsigned count = geometry ? 3 : 2;
   struct vk_shader_compile_info infos[3];
   for (unsigned i = 0; i < count; ++i) {
      const mesa_shader_stage stage = i == count - 1 ? MESA_SHADER_FRAGMENT
                                      : i            ? MESA_SHADER_GEOMETRY
                                                     : MESA_SHADER_VERTEX;
      infos[i] = (struct vk_shader_compile_info){
         .stage = stage,
         .flags = flags,
         .next_stage_mask = stage == MESA_SHADER_FRAGMENT ? 0
                            : i == count - 2 ? VK_SHADER_STAGE_FRAGMENT_BIT
                                             : VK_SHADER_STAGE_GEOMETRY_BIT,
         .nir = stage == MESA_SHADER_FRAGMENT ? build_fs(c)
                                              : build_producer(c, stage),
         .robustness = &vk_robustness_disabled,
      };
   }

   for (unsigned i = 0; i < (linked ? 1 : count); ++i) {
      CHECK(hk_device_shader_ops.compile(
               &f->dev->vk, linked ? count : 1, &infos[i],
               linked ? &state : NULL, &f->dev->vk.enabled_features,
               &f->dev->vk.alloc, &out[i]) == VK_SUCCESS);
   }
}

static void
check_array(const struct agx_varyings_fs *cf,
            const struct agx_varyings_vs *linked, gl_varying_slot first_slot,
            unsigned size, enum glsl_interp_mode mode)
{
   const bool smooth = mode != INTERP_MODE_FLAT;
   const bool perspective = mode == INTERP_MODE_SMOOTH;

   agx_unpack(NULL, &linked->counts_32, VARYING_COUNTS, counts);
   const unsigned from = 4 + (perspective ? 0
                              : !smooth   ? counts.smooth
                                          : counts.smooth + counts.flat);
   const unsigned count = perspective ? counts.smooth
                          : !smooth   ? counts.flat
                                      : counts.linear;

   for (unsigned i = 0; i < size; ++i) {
      const unsigned slot = first_slot + i / 4, component = i % 4;
      unsigned bindings = 0;
      for (unsigned j = 0; j < cf->nr_bindings; ++j) {
         const struct agx_cf_binding *b = &cf->bindings[j];
         if (b->slot != slot || component < b->offset ||
             component >= b->offset + b->count)
            continue;

         CHECK(b->smooth == smooth && b->perspective == perspective);
         bindings++;
      }
      CHECK(bindings == (mode == INTERP_MODE_NONE ? 0 : 1));

      if (mode != INTERP_MODE_NONE) {
         const unsigned word = linked->slots[slot] + component;
         CHECK(word >= from && word < from + count);
      }
   }
}

static void
check_case(struct fixture *f, const struct distance_case *c, bool geometry,
           bool linked)
{
   current = *c;
   current_geometry = geometry;
   current_linked = linked;

   const unsigned count = geometry ? 3 : 2;
   struct vk_shader *out[3] = {NULL};
   compile(f, c, geometry, linked, out);

   struct hk_api_shader *vs = container_of(out[0], struct hk_api_shader, vk);
   struct hk_api_shader *last =
      container_of(out[count - 2], struct hk_api_shader, vk);
   struct hk_api_shader *fs =
      container_of(out[count - 1], struct hk_api_shader, vk);
   const struct hk_shader *hw =
      &last->variants[geometry ? (unsigned)HK_GS_VARIANT_RAST
                               : (unsigned)HK_VS_VARIANT_HW];
   const struct hk_shader *frag = hk_fs_variant(fs, 1);
   CHECK(hw->compiled && frag && frag->compiled);

   const struct agx_unlinked_uvs_layout *uvs = &hw->info.uvs;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(uvs->components[VARYING_SLOT_CLIP_DIST0 + i] ==
            CLAMP((int)c->clips - 4 * (int)i, 0, 4));
      CHECK(uvs->components[VARYING_SLOT_CULL_DIST0 + i] ==
            CLAMP((int)c->culls - 4 * (int)i, 0, 4));
   }
   /* The clipper gets the clip distances and no others. */
   CHECK(uvs->size - uvs->group_offs[UVS_CLIP_DIST] == c->clips);

   const struct agx_varyings_fs *cf = &frag->b.info.varyings.fs;
   for (unsigned i = 0; i < cf->nr_bindings; ++i)
      CHECK(cf->bindings[i].smooth || !cf->bindings[i].perspective);

   /* As hk_flush_dynamic_state() links them. */
   struct hk_cmd_buffer *cmd = f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &f->dev->vk;
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   gfx->shaders[MESA_SHADER_GEOMETRY] = geometry ? last : NULL;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->provoking = 0;
   agx_assign_uvs(&gfx->linked_varyings, uvs, frag->info.fs.interp.flat,
                  frag->info.fs.interp.linear);

   check_array(cf, &gfx->linked_varyings, VARYING_SLOT_CLIP_DIST0, c->clips,
               c->clip);
   check_array(cf, &gfx->linked_varyings, VARYING_SLOT_CULL_DIST0, c->culls,
               c->cull);

   if (agx_chip_agx3_path(f->dev->dev.chip)) {
      static struct hk_linked_shader link;
      link.b.cf = *cf;
      CHECK(hk_g17p_smooth_varyings_supported(cmd, &link));
   }

   for (unsigned i = 0; i < count; ++i)
      vk_shader_destroy(&f->dev->vk, out[i], &f->dev->vk.alloc);
}

int
main(void)
{
#define UNREAD INTERP_MODE_NONE
#define SMOOTH INTERP_MODE_SMOOTH
#define FLAT   INTERP_MODE_FLAT
#define LINEAR INTERP_MODE_NOPERSPECTIVE
   static const struct distance_case cases[] = {
      /* One slot */
      {1, 1, SMOOTH, FLAT},
      {1, 1, FLAT, SMOOTH},
      {1, 1, LINEAR, FLAT},
      {1, 1, FLAT, LINEAR},
      {1, 1, SMOOTH, LINEAR},
      {1, 1, LINEAR, SMOOTH},
      {1, 1, SMOOTH, SMOOTH},
      {1, 1, FLAT, FLAT},
      {1, 1, LINEAR, LINEAR},
      {1, 1, UNREAD, FLAT},
      {1, 1, SMOOTH, UNREAD},
      /* An array in both slots */
      {3, 2, SMOOTH, FLAT},
      {3, 2, FLAT, SMOOTH},
      {3, 2, LINEAR, FLAT},
      {3, 2, SMOOTH, LINEAR},
      {3, 2, UNREAD, FLAT},
      {2, 3, SMOOTH, FLAT},
      {2, 3, FLAT, SMOOTH},
      {2, 3, LINEAR, FLAT},
      {2, 3, SMOOTH, LINEAR},
      {2, 3, UNREAD, SMOOTH},
      {5, 3, FLAT, SMOOTH},
   };
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G15G, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G18G,
   };

   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      current_chip = chips[i];
      struct fixture f;
      fixture_init(&f, chips[i]);
      for (unsigned j = 0; j < ARRAY_SIZE(cases) * 4; ++j)
         check_case(&f, &cases[j / 4], j & 2, j & 1);
      fixture_fini(&f);
   }
   glsl_type_singleton_decref();
   printf("hk_clip_cull_interpolation tests passed.\n");
   return 0;
}
