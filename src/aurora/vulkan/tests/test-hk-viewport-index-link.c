/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A fragment shader reads gl_ViewportIndex as zero if the stage before it does
 * not write it. Compiled apart, it takes an output without a word in the UVS
 * for one that is not written. Compiled together, linking can remove that word
 * and supply the input in another way, such as a constant (issue #4005).
 *
 * Compile stages as the driver does, together and apart, and link their
 * varyings as a draw does. Then evaluate the index that each fragment program
 * reads.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_uvs.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_graphics_state.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* How the last stage before the fragment shader writes gl_ViewportIndex. */
enum viewport_write {
   VIEWPORT_CONSTANT,
   VIEWPORT_PER_VERTEX,

   /* Per vertex, and another flat output has the same value. */
   VIEWPORT_SHARED,
   VIEWPORT_UNWRITTEN,
};

static const char *const viewport_names[] = {
   [VIEWPORT_CONSTANT] = "constant",
   [VIEWPORT_PER_VERTEX] = "per vertex",
   [VIEWPORT_SHARED] = "shared with another output",
   [VIEWPORT_UNWRITTEN] = "not written",
};

/* 30 vec4 and a vec3. With gl_ViewportIndex they take all the words that can be
 * interpolated. */
#define FULL_WORDS 123

struct viewport_case {
   enum viewport_write write;
   bool geometry;

   /* Words of the user varyings */
   unsigned words;
};

/* The fragment shader writes COLOR_BASE + COLOR_STEP * gl_ViewportIndex. */
#define COLOR_BASE 0x5a000000u
#define COLOR_STEP 0x00010001u

/* The index that a shader writes as a constant, the one that it writes per
 * vertex, and what an input without a word reads. */
#define CONSTANT_INDEX 1
#define VERTEX_INDEX   3
#define GARBAGE_INDEX  9
#define INDEX_COUNT    16

/* Shader code needs a mapping but is not run. */
static struct {
   struct agx_bo bo;
   struct agx_va va;
} code[1024];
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

/* The fragment programs of a case, before the driver replaces the UVS indices
 * with loads from the root table. */
static nir_shader *programs[16];
static unsigned program_count;

__typeof__(hk_lower_uvs_index) __real_hk_lower_uvs_index,
                               __wrap_hk_lower_uvs_index;
bool
__wrap_hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage,
                          unsigned nr_vbos, unsigned uniform_base)
{
   if (s->info.stage == MESA_SHADER_FRAGMENT && !s->info.internal) {
      CHECK(program_count < ARRAY_SIZE(programs));
      programs[program_count++] = nir_shader_clone(NULL, s);
   }
   return __real_hk_lower_uvs_index(s, sw_stage, nr_vbos, uniform_base);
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
   dev->vk.enabled_features.geometryShader = true;
   dev->vk.enabled_features.multiViewport = true;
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

static nir_variable *
io_var(nir_builder *b, nir_variable_mode mode, const struct glsl_type *type,
       gl_varying_slot slot, enum glsl_interp_mode interp)
{
   nir_variable *var = nir_variable_create(b->shader, mode, type, NULL);
   var->data.location = slot;
   var->data.interpolation = interp;
   return var;
}

/* Even locations are flat integers, odd ones smooth floats. */
static bool
is_flat(unsigned location)
{
   return !(location & 1);
}

static nir_variable *
user_var(nir_builder *b, nir_variable_mode mode, const struct viewport_case *c,
         unsigned location)
{
   const unsigned components = MIN2(c->words - 4 * location, 4);
   return io_var(b, mode,
                 is_flat(location) ? glsl_ivec_type(components)
                                   : glsl_vec_type(components),
                 VARYING_SLOT_VAR0 + location,
                 is_flat(location) ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH);
}

struct outputs {
   nir_variable *position, *viewport, *user[32];
};

static void
declare_outputs(nir_builder *b, const struct viewport_case *c,
                struct outputs *out)
{
   memset(out, 0, sizeof(*out));
   out->position = io_var(b, nir_var_shader_out, glsl_vec4_type(),
                          VARYING_SLOT_POS, INTERP_MODE_NONE);
   if (c->write != VIEWPORT_UNWRITTEN) {
      out->viewport = io_var(b, nir_var_shader_out, glsl_int_type(),
                             VARYING_SLOT_VIEWPORT, INTERP_MODE_NONE);
   }
   for (unsigned l = 0; 4 * l < c->words; ++l)
      out->user[l] = user_var(b, nir_var_shader_out, c, l);
}

/* Every word of a vertex differs, so that linking can neither remove nor merge
 * any other than the viewport index. */
static void
store_outputs(nir_builder *b, const struct viewport_case *c,
              const struct outputs *out, nir_def *id)
{
   nir_def *x = nir_i2f32(b, id);
   nir_def *per_vertex = nir_iand_imm(b, id, VERTEX_INDEX);

   nir_store_var(b, out->position,
                 nir_vec4(b, x, nir_fmul(b, x, x), nir_imm_float(b, 0.0f),
                          nir_imm_float(b, 1.0f)),
                 0xf);
   if (out->viewport) {
      nir_store_var(b, out->viewport,
                    c->write == VIEWPORT_CONSTANT
                       ? nir_imm_int(b, CONSTANT_INDEX)
                       : per_vertex,
                    0x1);
   }
   for (unsigned l = 0; 4 * l < c->words; ++l) {
      const unsigned components = MIN2(c->words - 4 * l, 4);
      nir_def *values[4];
      for (unsigned i = 0; i < components; ++i) {
         const unsigned word = 4 * l + i;
         values[i] = is_flat(l) ? nir_iadd_imm(b, id, 100 + word)
                                : nir_fmul_imm(b, x, 2 + word);
      }
      if (l == 0 && c->write == VIEWPORT_SHARED)
         values[0] = per_vertex;
      nir_store_var(b, out->user[l], nir_vec(b, values, components),
                    BITFIELD_MASK(components));
   }
}

static nir_builder
stage_builder(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "viewport index %s",
      mesa_shader_stage_name(stage));
   b.shader->info.internal = false;
   return b;
}

static nir_shader *
build_vs(const struct viewport_case *c)
{
   nir_builder b = stage_builder(MESA_SHADER_VERTEX);
   nir_def *id = nir_load_vertex_id(&b);
   if (c->geometry) {
      nir_variable *position = io_var(&b, nir_var_shader_out, glsl_vec4_type(),
                                      VARYING_SLOT_POS, INTERP_MODE_NONE);
      nir_def *x = nir_i2f32(&b, id);
      nir_store_var(&b, position,
                    nir_vec4(&b, x, nir_fmul(&b, x, x), nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    0xf);
   } else {
      struct outputs out;
      declare_outputs(&b, c, &out);
      store_outputs(&b, c, &out, id);
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_gs(const struct viewport_case *c)
{
   nir_builder b = stage_builder(MESA_SHADER_GEOMETRY);
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in =
      io_var(&b, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 3, 0),
             VARYING_SLOT_POS, INTERP_MODE_NONE);
   struct outputs out;
   declare_outputs(&b, c, &out);
   for (unsigned v = 0; v < 3; ++v) {
      nir_def *position = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, in), v));
      store_outputs(&b, c, &out, nir_f2i32(&b, nir_channel(&b, position, 1)));
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Write the viewport index, and a value that needs every other input. Multiply
 * the bits of each by something that only the fragment shader has, and do not
 * add the products: linking would move a sum of inputs into the stage before
 * and leave a single one. */
static nir_shader *
build_fs(const struct viewport_case *c)
{
   nir_builder b = stage_builder(MESA_SHADER_FRAGMENT);
   nir_variable *color =
      io_var(&b, nir_var_shader_out, glsl_uvec4_type(), FRAG_RESULT_DATA0,
             INTERP_MODE_NONE);
   nir_def *pixel = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   nir_def *mix = nir_imm_int(&b, 0);
   for (unsigned l = 0; 4 * l < c->words; ++l) {
      nir_def *value =
         nir_load_var(&b, user_var(&b, nir_var_shader_in, c, l));
      for (unsigned i = 0; i < value->num_components; ++i) {
         mix = nir_ixor(&b, mix,
                        nir_imul(&b, nir_channel(&b, value, i), pixel));
      }
   }

   nir_def *index = nir_load_var(
      &b, io_var(&b, nir_var_shader_in, glsl_int_type(), VARYING_SLOT_VIEWPORT,
                 INTERP_MODE_FLAT));
   nir_def *shown =
      nir_iadd_imm(&b, nir_imul_imm(&b, index, COLOR_STEP), COLOR_BASE);
   nir_store_var(&b, color, nir_vec4(&b, shown, mix, pixel, pixel), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
compile(struct fixture *f, const struct viewport_case *c, bool linked,
        struct vk_shader *out[3])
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
      .color_attachment_formats = {VK_FORMAT_R32G32B32A32_UINT},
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
   struct vk_shader_compile_info infos[3];
   unsigned count = 0;
   infos[count++] = (struct vk_shader_compile_info){
      .stage = MESA_SHADER_VERTEX,
      .next_stage_mask = c->geometry ? VK_SHADER_STAGE_GEOMETRY_BIT
                                     : VK_SHADER_STAGE_FRAGMENT_BIT,
      .nir = build_vs(c),
   };
   if (c->geometry) {
      infos[count++] = (struct vk_shader_compile_info){
         .stage = MESA_SHADER_GEOMETRY,
         .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
         .nir = build_gs(c),
      };
   }
   infos[count++] = (struct vk_shader_compile_info){
      .stage = MESA_SHADER_FRAGMENT,
      .nir = build_fs(c),
   };
   for (unsigned i = 0; i < count; ++i) {
      infos[i].flags = flags;
      infos[i].robustness = &vk_robustness_disabled;
   }

   for (unsigned i = 0; i < (linked ? 1 : count); ++i) {
      CHECK(hk_device_shader_ops.compile(
               &f->dev->vk, linked ? count : 1, &infos[i],
               linked ? &state : NULL, &f->dev->vk.enabled_features,
               &f->dev->vk.alloc, &out[i]) == VK_SUCCESS);
   }
}

struct draw {
   struct agx_varyings_vs varyings;

   /* The index that the stage before the fragment shader stores */
   unsigned stored;
};

/* Replace what depends on the draw: the UVS indices, and the coefficients. Give
 * each input that has a word the stored index, whichever one it is. */
static bool
bind_varyings(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct draw *draw = data;
   if (intr->intrinsic != nir_intrinsic_load_uvs_index_agx &&
       intr->intrinsic != nir_intrinsic_load_coefficients_agx)
      return false;

   const unsigned word =
      draw->varyings.slots[nir_intrinsic_io_semantics(intr).location];
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value;
   if (intr->intrinsic == nir_intrinsic_load_uvs_index_agx) {
      value = nir_imm_intN_t(b, word, 16);
   } else {
      value = nir_replicate(
         b, nir_imm_int(b, word ? draw->stored : GARBAGE_INDEX), 3);
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* The viewport indices that a fragment program can write, as a mask. */
static unsigned
viewports_read(const nir_shader *program, struct draw *draw)
{
   nir_shader *s = nir_shader_clone(NULL, program);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, bind_varyings,
            nir_metadata_control_flow, draw);
   bool progress = true;
   for (unsigned i = 0; progress && i < 16; ++i) {
      progress = false;
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_dce);
   }

   unsigned mask = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;

            const nir_load_const_instr *load = nir_instr_as_load_const(instr);
            for (unsigned i = 0; i < load->def.num_components; ++i) {
               if (load->def.bit_size != 32)
                  continue;

               const uint32_t delta = load->value[i].u32 - COLOR_BASE;
               if (delta % COLOR_STEP == 0 && delta / COLOR_STEP < INDEX_COUNT)
                  mask |= BITFIELD_BIT(delta / COLOR_STEP);
            }
         }
      }
   }
   ralloc_free(s);
   return mask;
}

/* Returns the number of checks that failed. */
static unsigned
test_case(struct fixture *f, const struct viewport_case *c, bool linked)
{
   const unsigned count = c->geometry ? 3 : 2;
   struct vk_shader *out[3] = {NULL};
   compile(f, c, linked, out);

   struct hk_api_shader *last =
      container_of(out[count - 2], struct hk_api_shader, vk);
   struct hk_api_shader *fs =
      container_of(out[count - 1], struct hk_api_shader, vk);
   const struct hk_shader *hw =
      &last->variants[c->geometry ? (unsigned)HK_GS_VARIANT_RAST
                                  : (unsigned)HK_VS_VARIANT_HW];
   const struct hk_shader *frag = hk_fs_variant(fs, 1);
   CHECK(hw->compiled && frag && frag->compiled);

   /* As hk_flush_dynamic_state() links them. */
   struct draw draw = {
      .stored = c->write == VIEWPORT_CONSTANT ? CONSTANT_INDEX : VERTEX_INDEX,
   };
   agx_assign_uvs(&draw.varyings, &hw->info.uvs, frag->info.fs.interp.flat,
                  frag->info.fs.interp.linear);

   unsigned failures = 0;
   const unsigned expected = c->write == VIEWPORT_UNWRITTEN ? 0 : draw.stored;
   printf("%s, %u words, index %s, %s:", c->geometry ? "geometry" : "vertex",
          c->words, viewport_names[c->write], linked ? "linked" : "separate");
   CHECK(program_count);
   for (unsigned i = 0; i < program_count; ++i) {
      const unsigned mask = viewports_read(programs[i], &draw);
      const bool pass = mask == BITFIELD_BIT(expected);
      printf(" reads mask 0x%x, expected 0x%x%s;", mask,
             BITFIELD_BIT(expected), pass ? "" : " FAIL");
      failures += !pass;
      ralloc_free(programs[i]);
   }
   program_count = 0;

   /* No other input may get lost, and each must have words to read. Linking
    * only leaves an index of its own if it differs per vertex: else it is a
    * constant, zero, or the same word as the other output. */
   const struct agx_varyings_fs *cf = &frag->b.info.varyings.fs;
   unsigned read = 0;
   bool present = true;
   for (unsigned i = 0; i < cf->nr_bindings; ++i) {
      const struct agx_cf_binding *binding = &cf->bindings[i];
      if (binding->slot >= VARYING_SLOT_VAR0) {
         read += binding->count;
         present &= draw.varyings.slots[binding->slot] != 0;
      } else if (binding->slot == VARYING_SLOT_VIEWPORT) {
         read += binding->count;
      }
   }
   const bool own_index = !linked || c->write == VIEWPORT_PER_VERTEX;
   const unsigned written = hw->info.uvs.user_size;
   const bool words = read == c->words + own_index && present &&
                      written <= AGX_MAX_INTERPOLATED_WORDS;
   printf(" %u words read, %u written%s\n", read, written,
          words ? "" : " FAIL");
   failures += !words;
   fflush(stdout);

   for (unsigned i = 0; i < count; ++i)
      vk_shader_destroy(&f->dev->vk, out[i], &f->dev->vk.alloc);
   return failures;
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
   static const struct viewport_case cases[] = {
      {VIEWPORT_CONSTANT, false, FULL_WORDS},
      {VIEWPORT_PER_VERTEX, false, FULL_WORDS},
      {VIEWPORT_SHARED, false, FULL_WORDS},
      {VIEWPORT_UNWRITTEN, false, FULL_WORDS},
      {VIEWPORT_CONSTANT, false, 4},
      {VIEWPORT_PER_VERTEX, false, 4},
      {VIEWPORT_SHARED, false, 4},
      {VIEWPORT_UNWRITTEN, false, 4},
      {VIEWPORT_CONSTANT, true, 4},
      {VIEWPORT_PER_VERTEX, true, 4},
      {VIEWPORT_SHARED, true, 4},
      {VIEWPORT_UNWRITTEN, true, 4},
   };

   glsl_type_singleton_init_or_ref();
   unsigned tested = 0, failures = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (argc > 1 && strcmp(argv[1], chips[i].name))
         continue;
      printf("%s\n", chips[i].name);
      struct fixture f;
      fixture_init(&f, chips[i].chip);
      for (unsigned j = 0; j < ARRAY_SIZE(cases); ++j) {
         failures += test_case(&f, &cases[j], true);
         failures += test_case(&f, &cases[j], false);
      }
      fixture_fini(&f);
      tested++;
   }
   glsl_type_singleton_decref();
   CHECK(tested);
   if (failures) {
      printf("hk_viewport_index_link: %u checks failed.\n", failures);
      return 1;
   }
   printf("hk_viewport_index_link tests passed.\n");
   return 0;
}
