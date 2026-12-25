/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A flat varying that a vertex shader makes from the instance index is zero in
 * a draw of one instance (hk_nir_single_instance.h):
 * - which outputs are proven zero, and which are not;
 * - which flat inputs are recognized and replaced;
 * - the inline-blend program of such a draw reads the constants of the
 *   instance in its constant program, and a draw of more instances keeps the
 *   program that reads the varying.
 */
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_single_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: chip %d: check failed: %s\n", __FILE__,       \
                 __LINE__, current_chip, #x);                                  \
         abort();                                                              \
      }                                                                        \
   } while (0)

static enum agx_chip current_chip;

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[256];
static unsigned bo_count;

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(bo_count < ARRAY_SIZE(bos));
   struct fake_bo *fake = &bos[bo_count++];
   size = ALIGN_POT(MAX2(size, 1), 4096);
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev, .va = &fake->va, .size = size, ._map = calloc(1, size)};
   CHECK(fake->bo._map);
   return &fake->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint32_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset_out)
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
}

#define SLOT(var, comp) BITFIELD64_BIT((var) * 4 + (comp))

/* The proof on a vertex shader's outputs. */

static void
store(nir_builder *b, unsigned var, unsigned component, nir_def *value,
      nir_def *offset, unsigned num_slots)
{
   nir_store_output(b, value, offset ? offset : nir_imm_int(b, 0),
                    .component = component,
                    .write_mask = nir_component_mask(value->num_components),
                    .io_semantics = {.location = VARYING_SLOT_VAR0 + var,
                                     .num_slots = num_slots},
                    .src_type = nir_type_uint | value->bit_size);
}

static void
check_outputs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "outputs");
   nir_def *id = nir_load_instance_id(&b);
   nir_def *base = nir_load_base_instance(&b);
   nir_def *vertex = nir_load_vertex_id(&b);
   nir_def *zero = nir_imm_int(&b, 0);

   /* VAR0: the index itself, scaled, biased, and from the base instance. */
   store(&b, 0, 0, id, NULL, 1);
   store(&b, 0, 1, nir_imul_imm(&b, id, 24), NULL, 1);
   store(&b, 0, 2, nir_iadd_imm(&b, id, 1), NULL, 1);
   store(&b, 0, 3, nir_iadd(&b, id, base), NULL, 1);
   uint64_t expect = SLOT(0, 0) | SLOT(0, 1);

   /* VAR1: whatever the other operand is. */
   store(&b, 1, 0, nir_imul(&b, id, vertex), NULL, 1);
   store(&b, 1, 1, nir_iand(&b, vertex, nir_ishl_imm(&b, id, 4)), NULL, 1);
   store(&b, 1, 2,
         nir_bcsel(&b, nir_ieq_imm(&b, vertex, 1), id, nir_imul_imm(&b, id, 3)),
         NULL, 1);
   store(&b, 1, 3, nir_ior(&b, id, vertex), NULL, 1);
   expect |= SLOT(1, 0) | SLOT(1, 1) | SLOT(1, 2);

   /* VAR2: floats. A product with an unknown can be NaN, and -0.0 has a bit
    * set. */
   nir_def *f = nir_u2f32(&b, id);
   store(&b, 2, 0, f, NULL, 1);
   store(&b, 2, 1, nir_fmul(&b, f, nir_u2f32(&b, vertex)), NULL, 1);
   store(&b, 2, 2, nir_fneg(&b, f), NULL, 1);
   store(&b, 2, 3, nir_fadd_imm(&b, f, 1.0), NULL, 1);
   expect |= SLOT(2, 0);

   /* VAR3: every store of a component counts. */
   store(&b, 3, 0, id, NULL, 1);
   store(&b, 3, 0, vertex, NULL, 1);
   store(&b, 3, 1, id, NULL, 1);
   store(&b, 3, 1, zero, NULL, 1);
   expect |= SLOT(3, 1);

   /* VAR4: a vector, by component. */
   store(&b, 4, 0, nir_vec3(&b, id, vertex, zero), NULL, 1);
   expect |= SLOT(4, 0) | SLOT(4, 2);

   /* VAR5-6: an offset picks the slot. VAR7-8: an unknown one spoils both. */
   store(&b, 5, 0, id, nir_imm_int(&b, 1), 2);
   store(&b, 7, 0, id, NULL, 1);
   store(&b, 8, 1, id, NULL, 1);
   store(&b, 7, 0, id, nir_iand_imm(&b, vertex, 1), 2);
   expect |= SLOT(6, 0) | SLOT(8, 1);

   /* VAR9: more operations than the evaluation follows. */
   nir_def *sum = id;
   for (unsigned i = 0; i < 40; ++i)
      sum = nir_iadd(&b, sum, sum);
   store(&b, 9, 0, sum, NULL, 1);

   /* Outside the tracked slots. */
   store(&b, HK_SINGLE_INSTANCE_SLOTS, 0, id, NULL, 1);
   nir_store_output(&b, id, zero, .component = 0, .write_mask = 1,
                    .io_semantics = {.location = VARYING_SLOT_PSIZ,
                                     .num_slots = 1},
                    .src_type = nir_type_uint32);

   CHECK(hk_nir_single_instance_zero_outputs(b.shader) == expect);
   ralloc_free(b.shader);
}

/* The flat inputs of a fragment shader. */

static nir_def *
flat_coefficients(nir_builder *b, unsigned var, unsigned component,
                  enum glsl_interp_mode mode, nir_def *offset)
{
   return nir_load_coefficients_agx(
      b, offset ? offset : nir_imm_int(b, 0), .component = component,
      .interp_mode = mode,
      .io_semantics = {.location = VARYING_SLOT_VAR0 + var, .num_slots = 1});
}

static void
export(nir_builder *b, nir_def *value, unsigned base)
{
   nir_export_agx(b, value, .base = base);
}

static void
check_inputs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "inputs");
   nir_def *flat = flat_coefficients(&b, 2, 1, INTERP_MODE_FLAT, NULL);
   nir_def *other = flat_coefficients(&b, 3, 0, INTERP_MODE_FLAT, NULL);
   nir_def *smooth = flat_coefficients(&b, 2, 0, INTERP_MODE_NOPERSPECTIVE, NULL);
   nir_def *plane = flat_coefficients(&b, 4, 0, INTERP_MODE_FLAT, NULL);
   nir_def *indirect = flat_coefficients(
      &b, 5, 0, INTERP_MODE_FLAT, nir_channel(&b, other, 2));
   export(&b, nir_channel(&b, flat, 2), 0);
   export(&b, nir_channel(&b, other, 2), 2);
   export(&b, nir_channel(&b, smooth, 2), 4);
   export(&b, nir_channel(&b, plane, 0), 6);
   export(&b, nir_channel(&b, indirect, 2), 8);

   CHECK(hk_nir_flat_inputs(b.shader) == (SLOT(2, 1) | SLOT(3, 0)));

   /* Only what the mask names goes. */
   CHECK(!hk_nir_fold_zero_flat_inputs(b.shader, SLOT(2, 0) | SLOT(4, 0) |
                                                    SLOT(5, 0)));
   CHECK(hk_nir_fold_zero_flat_inputs(b.shader, SLOT(2, 1)));
   CHECK(hk_nir_flat_inputs(b.shader) == SLOT(3, 0));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);

   unsigned exports = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_export_agx)
            continue;
         const nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, 0);
         CHECK(nir_scalar_is_const(s) == (nir_intrinsic_base(intr) == 0));
         if (nir_scalar_is_const(s))
            CHECK(nir_scalar_as_uint(s) == 0);
         exports++;
      }
   }
   CHECK(exports == 5);
   ralloc_free(b.shader);
}

/* The whole way from two shaders to a linked program. */

static struct hk_api_shader *
compile(struct hk_device *dev, nir_builder *b, VkShaderStageFlags next,
        struct vk_descriptor_set_layout **sets, unsigned set_count)
{
   nir_shader_gather_info(b->shader, b->impl);
   struct vk_shader_compile_info info = {
      .stage = b->shader->info.stage,
      .next_stage_mask = next,
      .nir = b->shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_count,
      .set_layouts = sets,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc, &api) ==
         VK_SUCCESS);
   return api;
}

/* A quad that hands on its instance index plus a bias. */
static struct hk_api_shader *
instance_vs(struct hk_device *dev, unsigned bias)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "instance");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *uv = nir_variable_create(b.shader, nir_var_shader_out,
                                          glsl_vec4_type(), "uv");
   uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *index = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_uint_type(), "index");
   index->data.location = VARYING_SLOT_VAR1;
   index->data.interpolation = INTERP_MODE_FLAT;

   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *p = nir_vec4(&b, x, y, one, one);
   nir_store_var(&b, pos, p, 0xf);
   nir_store_var(&b, uv, p, 0xf);
   nir_store_var(&b, index, nir_iadd_imm(&b, nir_load_instance_id(&b), bias), 1);
   return compile(dev, &b, VK_SHADER_STAGE_FRAGMENT_BIT, NULL, 0);
}

/* A colour from the constants of the instance and an interpolated one. */
static struct hk_api_shader *
instance_fs(struct hk_device *dev)
{
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = generation;
   set->native_sampler_indices = agx_chip_native_agx3(dev->dev.chip);
   set->binding_count = 1;
   set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .stride = sizeof(struct hk_buffer_address),
   };
   set->non_variable_descriptor_buffer_size = set->binding[0].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "instance constants");
   b.shader->info.internal = false;
   nir_variable *uv = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec4_type(), "uv");
   uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *index = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_uint_type(), "index");
   index->data.location = VARYING_SLOT_VAR1;
   index->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *resource = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0),
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *buffer = nir_load_vulkan_descriptor(
      &b, 4, 32, resource, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *constants = nir_build_deref_cast(
      &b, buffer, nir_var_mem_ubo, glsl_array_type(glsl_vec4_type(), 4096, 16),
      0);
   nir_def *first = nir_imul_imm(&b, nir_load_var(&b, index), 3);
   nir_def *colour = nir_load_var(&b, uv);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *k = nir_load_deref(
         &b, nir_build_deref_array(&b, constants, nir_iadd_imm(&b, first, i)));
      colour = nir_fmul(&b, colour, nir_fexp2(&b, k));
   }
   nir_store_var(&b, out, colour, 0xf);
   struct vk_descriptor_set_layout *sets[] = {&set->vk};
   struct hk_api_shader *fs = compile(dev, &b, 0, sets, 1);
   free(set);
   return fs;
}

static struct hk_linked_shader *
prelink(struct hk_device *dev, const struct hk_shader *vs,
        struct hk_api_shader *api, bool blend, unsigned samples)
{
   struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM},
   };
   struct vk_multisample_state ms = {
      .rasterization_samples = samples,
      .sample_mask = 0xffff,
   };
   struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .color_write_enables = 1,
      .attachments = {{
         .blend_enable = blend,
         .src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
         .dst_color_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .color_blend_op = VK_BLEND_OP_ADD,
         .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .alpha_blend_op = VK_BLEND_OP_ADD,
         .write_mask = 0xf,
      }},
   };
   struct vk_graphics_pipeline_state state = {.rp = &rp, .ms = &ms, .cb = &cb};
   struct hk_shader *fs = hk_fs_variant(api, samples);
   const unsigned before =
      fs->linked.ht ? _mesa_hash_table_num_entries(fs->linked.ht) : 0;
   hk_prelink_pipeline_fragment(dev, vs, api, &state);
   CHECK(fs->linked.ht &&
         _mesa_hash_table_num_entries(fs->linked.ht) == before + 1);

   const uint64_t expect =
      vs && agx_dev_native_graphics_preamble(&dev->dev)
         ? vs->info.single_instance_zero & fs->info.fs.flat_inputs : 0;
   hash_table_foreach(fs->linked.ht, entry) {
      struct hk_linked_shader *linked = entry->data;
      if (hk_fast_link_key_zero_flat(&linked->fast_key.fs) == expect &&
          linked->fast_key.fs.epilog.nr_samples == samples)
         return linked;
   }
   CHECK(!"linked for the draw");
   return NULL;
}

static void
check_chip(enum agx_chip chip)
{
   current_chip = chip;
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
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   /* Link the inline-blend program right away. */
   dev->fs_mono_at_creation = true;

   struct hk_api_shader *vs_api = instance_vs(dev, 0);
   struct hk_api_shader *biased_api = instance_vs(dev, 1);
   const struct hk_shader *vs = hk_any_variant(vs_api);
   const struct hk_shader *biased = hk_any_variant(biased_api);
   CHECK(vs->info.single_instance_zero == SLOT(1, 0));
   CHECK(biased->info.single_instance_zero == 0);
   const bool folds = agx_dev_native_graphics_preamble(&dev->dev);

   for (unsigned blend = 0; blend < 2; ++blend) {
      struct hk_api_shader *fs_api = instance_fs(dev);
      CHECK(hk_fs_variant(fs_api, 1)->info.fs.flat_inputs == SLOT(1, 0));

      struct hk_linked_shader *any = prelink(dev, NULL, fs_api, blend, 1);
      CHECK(hk_fast_link_key_zero_flat(&any->fast_key.fs) == 0);
      if (folds) {
         struct hk_linked_shader *one = prelink(dev, vs, fs_api, blend, 1);
         CHECK(one != any);
         CHECK(hk_fast_link_key_zero_flat(&one->fast_key.fs) == SLOT(1, 0));
         CHECK(one->g17p_layout);
         const struct agx_shader_info *info = &one->g17p_layout->b.info;
         printf("chip %d blend %u: program %zu -> %zu bytes, constant program "
                "%u bytes\n",
                chip, blend, any->b.size, one->b.size, info->preamble_size);
         CHECK(info->has_preamble);
         CHECK(one->b.size < any->b.size);
         /* A draw keeps its bindings when a late patch swaps the program
          * (hk_patch_graphics_lazy_twin_site()). */
         CHECK(!memcmp(&one->b.cf, &any->b.cf, sizeof(any->b.cf)));
      }
      hk_api_shader_destroy(&dev->vk, &fs_api->vk, &dev->vk.alloc);

      /* An index that is not zero changes nothing. */
      fs_api = instance_fs(dev);
      struct hk_linked_shader *nonzero = prelink(dev, biased, fs_api, blend, 1);
      CHECK(hk_fast_link_key_zero_flat(&nonzero->fast_key.fs) == 0);
      hk_api_shader_destroy(&dev->vk, &fs_api->vk, &dev->vk.alloc);
   }

   hk_api_shader_destroy(&dev->vk, &vs_api->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &biased_api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_outputs();
   check_inputs();
   check_chip(AGX_CHIP_G15G);
   check_chip(AGX_CHIP_G16G);
   check_chip(AGX_CHIP_G17P);
   check_chip(AGX_CHIP_G17G);
   check_chip(AGX_CHIP_G17S);
   check_chip(AGX_CHIP_G18G);
   glsl_type_singleton_decref();
   printf("hk_single_instance_flat: all checks passed\n");
   return 0;
}
