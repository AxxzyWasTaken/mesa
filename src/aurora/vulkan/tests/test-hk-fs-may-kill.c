/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise first-draw coverage and background-program selection with real
 * compiled shaders and host-backed GPU allocations.
 */
#include "../hk_cmd_draw.c"
#include "aurora/compiler/agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "hk_buffer_view.h"
#include "hk_instance.h"
#include "vk_alloc.h"
#include "vk_pipeline_layout.h"
#include "util/blob.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[32];
static unsigned bo_count;
static enum agx_bg_eot_op background_op;
static enum agx_bg_eot_op background_ops[HK_MAX_RTS];

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(bo_count < ARRAY_SIZE(bos) && size < 0x100000);
   struct fake_bo *fake = &bos[bo_count++];
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = size,
      ._map = calloc(1, size),
      /* Keep a fixture reference so release never reaches the DRM backend. */
      .refcnt = 2,
   };
   CHECK(fake->bo._map);
   return &fake->bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

struct agx_bg_eot_shader *__real_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);
struct agx_bg_eot_shader *__wrap_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);

struct agx_bg_eot_shader *
__wrap_agx_get_bg_eot_shader_checked(struct agx_bg_eot_cache *cache,
                                    struct agx_bg_eot_key *key,
                                    enum agx_bg_eot_error *error)
{
   background_op = key->op[0];
   memcpy(background_ops, key->op, sizeof(background_ops));
   return __real_agx_get_bg_eot_shader_checked(cache, key, error);
}

static struct hk_api_shader *
compile(struct hk_device *dev, nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   struct vk_shader_compile_info info = {
      .stage = b->shader->info.stage,
      .nir = b->shader,
      .next_stage_mask = b->shader->info.stage == MESA_SHADER_VERTEX
                         ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *shader = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc,
                           &shader) == VK_SUCCESS);
   CHECK(shader);
   return shader;
}

static struct hk_api_shader *
fullscreen_vs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen triangle");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
   nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                   nir_imm_float(&b, 1.0f)), 0xf);
   return compile(dev, &b);
}

enum kill_mode { OPAQUE, TERMINATE, DEMOTE };

static struct hk_api_shader *
color_fs(struct hk_device *dev, enum kill_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "color output");
   if (mode != OPAQUE) {
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *discard = nir_flt_imm(&b, x, 16.0f);
      if (mode == TERMINATE) {
         nir_push_if(&b, discard);
         nir_terminate(&b);
         nir_pop_if(&b, NULL);
      } else {
         nir_demote_if(&b, discard);
      }
   }
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .src_type = nir_type_float32);
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;
   hk_preprocess_nir_internal(dev->vk.physical, b.shader);
   return compile(dev, &b);
}

static void
check_abs_product(void)
{
   /* 3 * (1/3) rounds to 1, but a fused cancellation leaves a residual.
    * The non-cancelling cases also check the sign of the fused product. */
   enum { mul = HK_POS_FIRST_OP, abs_reg, result };
   struct hk_cover_draw d = {
      .program = {
         .count = 3,
         .ops = {{HK_POS_MUL, 0, 1}, {HK_POS_ABS, mul}},
         .output = {result, 1, 3, 3},
      },
   };
   float reg[HK_POS_FIRST_OP + HK_POS_OPS] = {-3, 1.0f / 3, -1, 1};
   float dst[4];
   unsigned instruction;
   d.program.ops[2] = (struct hk_position_instr){HK_POS_ADD, abs_reg, 2};
   const char *miss = hk_cover_transform(dst, reg, &d, &instruction);
   CHECK(miss && !strcmp(miss, "contraction") && instruction == 2);
   reg[2] = 1;
   CHECK(!hk_cover_transform(dst, reg, &d, &instruction) && dst[0] == 2);

   d.program.ops[2] = (struct hk_position_instr){HK_POS_SUB, 2, abs_reg};
   reg[0] = 3;
   reg[1] = -1.0f / 3;
   miss = hk_cover_transform(dst, reg, &d, &instruction);
   CHECK(miss && !strcmp(miss, "contraction") && instruction == 2);
   reg[2] = -1;
   CHECK(!hk_cover_transform(dst, reg, &d, &instruction) && dst[0] == -2);
}

static void
check_later_stream_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_cs first = {.type = HK_CS_VDM}, stream = {.type = HK_CS_VDM};
   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   /* Resumed pass, closed first stream, and continued stream respectively. */
   const struct hk_cs *starts[] = {NULL, &first, &stream};
   for (unsigned i = 0; i < ARRAY_SIZE(starts); ++i) {
      render->zls_first_cs = starts[i];
      stream.m5_continued_pass = starts[i] == &stream;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, draw);
      CHECK(render->first_draw_seen);
      CHECK(!render->cover_stream && !stream.cover_draw.mask);
      CHECK(!render->color_covered && !render->depth_covered);
   }

   /* A later draw must also leave a prior stream's proof intact. */
   render->cover_stream = &first;
   render->color_covered = 1;
   render->depth_covered = true;
   render->zls_first_cs = &first;
   stream.m5_continued_pass = false;
   hk_g17p_note_stream_draw(cmd, &stream, draw);
   CHECK(render->cover_stream == &first && render->color_covered == 1 &&
         render->depth_covered);
   *render = (struct hk_rendering_state){0};
}

static void
check_draw(struct hk_cmd_buffer *cmd, enum kill_mode mode)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   struct hk_cs stream = {.type = HK_CS_VDM};
   render->zls_first_cs = &stream;
   render->first_draw_seen = false;
   render->color_written = 0;
   struct hk_api_shader *fs = color_fs(dev, mode);
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   CHECK(hk_bound_fs(cmd)->info.fs.may_kill == (mode != OPAQUE));

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(render->color_att[0].iview),
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   stream.cr.bg.main = hk_build_bg_eot(cmd, &info, false, false, false, NULL);
   CHECK(stream.cr.bg.main.usc);
   CHECK(background_op == AGX_BG_LOAD);
   const uint64_t load_program = stream.cr.bg.main.usc;

   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   hk_g17p_note_first_draw(cmd, &stream, draw);
   CHECK(render->first_draw_seen);
   CHECK(render->color_covered == (mode == OPAQUE ? BITFIELD_BIT(0) : 0));
   render->color_written = BITFIELD_BIT(0);
   hk_g17p_elide_untouched_color(cmd, &stream);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(stream.cr.bg.main.usc);
   const enum agx_bg_eot_op elided_bg =
      agx_chip_hal300_path(dev->dev.chip) ? AGX_BG_CLEAR : AGX_BG_EOT_NONE;
   CHECK(background_op == (mode == OPAQUE ? elided_bg : AGX_BG_LOAD));
   CHECK((stream.cr.bg.main.usc != load_program) == (mode == OPAQUE));
   hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
}

static void
compile_vs_prolog(struct hk_device *dev, const struct agx_vs_prolog_key *key,
                  struct agx_shader_part *part)
{
   nir_builder b = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   if (hk_chip_raw_vbo_fetch(dev->dev.chip))
      agx_nir_vs_prolog_raw(&b, key);
   else
      agx_nir_vs_prolog(&b, key);
   struct agx_shader_key backend = {
      .dev = agx_gather_device_key(&dev->dev),
      .secondary = true,
      .no_stop = true,
   };
   CHECK(agx_compile_shader_nir(b.shader, &backend, part));
   ralloc_free(b.shader);
}

/* Compare the ID-only program to the former key with an input mask. */
static void
check_vs_prolog_binary(struct hk_device *dev, struct agx_vs_prolog_key key)
{
   struct agx_shader_part parts[2] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      if (i) {
         key.uniform_base = AGX_ABI_G17P_TEXTURE_POINTER_HALFS;
         BITSET_SET_RANGE(key.component_mask, 0, 31);
      }
      compile_vs_prolog(dev, &key, &parts[i]);
   }
   CHECK(parts[0].info.binary_size == parts[1].info.binary_size);
   CHECK(memcmp(parts[0].binary, parts[1].binary, parts[0].info.binary_size) == 0);
   free(parts[0].binary);
   free(parts[1].binary);
}

/* Exercise the draw and prelink key builder on the same fake devices. */
static void
check_vs_prolog_mask(struct hk_device *dev)
{
   struct hk_shader vs = {0};
   vs.info.agx3_indexed_sampler_valid = true;
   vs.info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_SET(vs.info.vs.attrib_components_read, 1);
   const struct vk_vertex_input_state vi = {
      .bindings_valid = 1,
      .attributes_valid = 1,
      .attributes[0].format = VK_FORMAT_R32G32_SFLOAT,
   };
   const uint16_t strides[MESA_VK_MAX_VERTEX_BINDINGS] = {8};

   const struct {
      bool hw, fetch, expect_mask;
      enum mesa_prim prim;
   } cases[] = {
      {true, false, false, MESA_PRIM_TRIANGLES},
      {false, false, true, MESA_PRIM_TRIANGLES},
      {true, true, true, MESA_PRIM_TRIANGLES},
      {true, false, hk_vs_link_key_uses_topology(dev), MESA_PRIM_LINES_ADJACENCY},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      vs.info.vs.use_prolog = cases[i].fetch;
      struct hk_fast_link_key_vs key;
      hk_vs_link_key_build(
         dev, &vs, cases[i].hw, cases[i].prim, true, false, AGX_INDEX_SIZE_U32,
         false, &vi, strides, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      CHECK(!key.prolog.flatshade_first);
      if (cases[i].expect_mask) {
         CHECK(key.prolog.uniform_base == AGX_ABI_G17P_TEXTURE_POINTER_HALFS);
         CHECK(BITSET_EQUAL(key.prolog.component_mask,
                            vs.info.vs.attrib_components_read));
      } else {
         CHECK(key.prolog.uniform_base == 0);
         CHECK(BITSET_IS_EMPTY(key.prolog.component_mask));
         check_vs_prolog_binary(dev, key.prolog);
      }
   }

   /* Vulkan vertex inputs populate binding/offset metadata for raw VBO
    * coalescing and arm runtime bounds/alignment guards whenever robustness,
    * missing soft faults, legacyVertexAttributes, or narrow-only bindings
    * prevent proving those invariants statically. */
   {
      struct vk_vertex_input_state vi3 = {
         .bindings_valid = 1,
         .attributes_valid = 0x7,
         .bindings[0] = {.stride = 20, .divisor = 1},
         .attributes[0] = {.binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0},
         .attributes[1] = {.binding = 0, .format = VK_FORMAT_R8G8B8A8_UNORM, .offset = 12},
         .attributes[2] = {.binding = 0, .format = VK_FORMAT_R16G16_UINT, .offset = 16},
      };
      const uint16_t s20[MESA_VK_MAX_VERTEX_BINDINGS] = {20};
      struct hk_shader vs3 = vs;
      vs3.info.vs.use_prolog = true;
      vs3.info.vs.attribs_read = 0x7;
      BITSET_ZERO(vs3.info.vs.attrib_components_read);
      BITSET_SET_RANGE(vs3.info.vs.attrib_components_read, 0, 11);

      const uint64_t orig_features = dev->dev.params.features;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;

      struct hk_fast_link_key_vs key;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_binding);
         CHECK(key.prolog.attribs[slot].binding == 0);
         CHECK(key.prolog.attribs[slot].has_offset);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_align);
      }
      CHECK(key.prolog.attribs[0].offset == 0);
      CHECK(key.prolog.attribs[1].offset == 12);
      CHECK(key.prolog.attribs[2].offset == 16);

      /* Without soft faults, non-robust inputs still arm runtime bounds. */
      dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_offset);
         CHECK(key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_align);
      }
      dev->dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;

      /* Robust vertex inputs keep has_offset and arm runtime bounds. */
      dev->vk.enabled_features.robustBufferAccess = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.robustBufferAccess = false;
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_offset);
         CHECK(key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_align);
      }
      {
         struct agx_shader_part part = {0};
         compile_vs_prolog(dev, &key.prolog, &part);
         CHECK(part.info.binary_size > 0);
         free(part.binary);
      }

      /* legacyVertexAttributes keeps has_offset and arms runtime alignment. */
      dev->vk.enabled_features.legacyVertexAttributes = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.legacyVertexAttributes = false;
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_offset);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(key.prolog.attribs[slot].coalesce_runtime_align);
      }
      {
         struct agx_shader_part part = {0};
         compile_vs_prolog(dev, &key.prolog, &part);
         CHECK(part.info.binary_size > 0);
         free(part.binary);
      }

      /* Generated vertex buffers clear coalescing metadata and runtime flags. */
      dev->vk.enabled_features.robustBufferAccess = true;
      dev->vk.enabled_features.legacyVertexAttributes = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.robustBufferAccess = false;
      dev->vk.enabled_features.legacyVertexAttributes = false;
      hk_vs_link_key_generated_vb(&vs3, &vi3, BITFIELD_BIT(0), true, &key);
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].stride_in_base);
         CHECK(!key.prolog.attribs[slot].has_offset);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_align);
      }

      /* 16-bit-only binding keeps has_offset and arms runtime alignment. */
      struct vk_vertex_input_state vi16 = {
         .bindings_valid = 1,
         .attributes_valid = 0x3,
         .bindings[0] = {.stride = 8, .divisor = 1},
         .attributes[0] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 0},
         .attributes[1] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 4},
      };
      const uint16_t s8[MESA_VK_MAX_VERTEX_BINDINGS] = {8};
      vs3.info.vs.attribs_read = 0x3;
      BITSET_ZERO(vs3.info.vs.attrib_components_read);
      BITSET_SET_RANGE(vs3.info.vs.attrib_components_read, 0, 7);
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi16, s8, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      for (unsigned slot = 0; slot < 2; ++slot) {
         CHECK(key.prolog.attribs[slot].has_offset);
         CHECK(!key.prolog.attribs[slot].coalesce_runtime_bounds);
         CHECK(key.prolog.attribs[slot].coalesce_runtime_align);
      }
      {
         struct agx_shader_part part = {0};
         compile_vs_prolog(dev, &key.prolog, &part);
         CHECK(part.info.binary_size > 0);
         free(part.binary);
      }

      dev->dev.params.features = orig_features;
   }

   /* A prolog remapping a triangle strip with adjacency orders odd triangles
    * by the provoking mode (poly_map_adj_vertex()), so its key and program
    * follow the mode; other topologies keep one key for both modes (above).
    */
   if (hk_vs_link_key_uses_topology(dev)) {
      vs.info.vs.use_prolog = false;
      struct agx_shader_part parts[2] = {0};
      for (unsigned first = 0; first < 2; ++first) {
         struct hk_fast_link_key_vs key;
         hk_vs_link_key_build(
            dev, &vs, true, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, first, false,
            AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
         CHECK(key.prolog.adjacency == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY);
         CHECK(key.prolog.flatshade_first == first);
         compile_vs_prolog(dev, &key.prolog, &parts[first]);
      }
      CHECK(parts[0].info.binary_size != parts[1].info.binary_size ||
            memcmp(parts[0].binary, parts[1].binary,
                   parts[0].info.binary_size) != 0);
      free(parts[0].binary);
      free(parts[1].binary);
   }
}

/* A fixed raster sample count has a different key field on HAL300. Dynamic
 * depth writes should still allow the single-sample discard specialization,
 * including on cache hits. */
enum depth_case {
   FIXED_1X,
   DYNAMIC_A2C,
   DYNAMIC_SAMPLES,
   FIXED_4X,
   FEEDBACK,
   EARLY,
   FORCE_SAMPLE,
};

static void
check_depth_only_variant(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                         enum depth_case mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "depth only");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = mode == EARLY;
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
   b.shader->info.io_lowered = true;
   hk_preprocess_nir_internal(dev->vk.physical, b.shader);
   nir_shader_gather_info(b.shader, b.impl);

   const struct vk_multisample_state ms = {
      .rasterization_samples = mode == FIXED_4X ? 4 : 1,
      .sample_mask = mode == FIXED_4X ? 15 : 1,
      .sample_shading_enable = mode == FORCE_SAMPLE,
   };
   const struct vk_depth_stencil_state ds = {
      .depth = {.test_enable = true, .compare_op = VK_COMPARE_OP_LESS},
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   if (mode == DYNAMIC_A2C)
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
   if (mode == DYNAMIC_SAMPLES)
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   if (mode == FEEDBACK)
      state.pipeline_flags |=
         VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *fs = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &fs) == VK_SUCCESS);

   struct blob blob;
   blob_init(&blob);
   CHECK(fs->vk.ops->serialize(&dev->vk, &fs->vk, &blob));
   CHECK(!blob.out_of_memory);
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *cached = NULL;
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
            &dev->vk.alloc, &cached) == VK_SUCCESS);
   blob_finish(&blob);

   struct hk_api_shader *shaders[] = {
      fs,
      container_of(cached, struct hk_api_shader, vk),
   };
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ms.rasterization_samples = ms.rasterization_samples;
   dyn->ds = ds;
   for (unsigned i = 0; i < ARRAY_SIZE(shaders); ++i) {
      struct hk_shader *main =
         hk_fs_variant(shaders[i], ms.rasterization_samples);
      CHECK(!!shaders[i]->g17p_sample_variants == (mode == DYNAMIC_SAMPLES));
      if (mode == FIXED_4X || mode == EARLY || mode == FEEDBACK ||
          mode == FORCE_SAMPLE) {
         CHECK(!main->static_tests_variant);
         hk_api_shader_destroy(&dev->vk, &shaders[i]->vk, &dev->vk.alloc);
         continue;
      }

      CHECK(!main->info.fs.static_tests);
      CHECK(main->static_tests_variant &&
            main->static_tests_variant->info.fs.static_tests);
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = shaders[i];
      dyn->ds.depth.write_enable = true;
      CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      CHECK(!hk_g17p_fs_may_read_only_early_reject(dev, hk_bound_fs(cmd)));
      dyn->ds.depth.write_enable = false;
      CHECK(hk_bound_fs(cmd) == main);
      CHECK(hk_g17p_fs_may_read_only_early_reject(dev, hk_bound_fs(cmd)));
      dyn->ds.depth.write_enable = true;
      CHECK(hk_bound_fs(cmd) == main->static_tests_variant);

      if (mode == DYNAMIC_A2C) {
         dyn->ms.alpha_to_coverage_enable = true;
         CHECK(hk_bound_fs(cmd) == main);
         dyn->ms.alpha_to_coverage_enable = false;
         CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      }

      if (mode == DYNAMIC_SAMPLES) {
         CHECK(hk_fs_build_sample_variant(dev, shaders[i], 4) == VK_SUCCESS);
         dyn->ms.rasterization_samples = 4;
         CHECK(hk_bound_fs(cmd) == hk_fs_variant(shaders[i], 4));
         CHECK(!hk_bound_fs(cmd)->static_tests_variant);
         dyn->ms.rasterization_samples = 1;
         CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      }

      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      hk_api_shader_destroy(&dev->vk, &shaders[i]->vk, &dev->vk.alloc);
   }
}

static struct hk_vs_position
matrix_position(bool bad_column)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "instance matrix");
   nir_def *v = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   const struct glsl_type *columns = glsl_array_type(glsl_vec4_type(), 4, 16);
   nir_deref_instr *array = nir_build_deref_cast(
      &b, addr, nir_var_mem_ubo, glsl_array_type(columns, 8, 64), 0);
   nir_deref_instr *mat = nir_build_deref_array(&b, array, nir_load_instance_id(&b));
   nir_def *pos = nir_load_deref(&b, nir_build_deref_array_imm(&b, mat, 3));
   for (unsigned c = 0; c < 3; ++c) {
      nir_def *col = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, mat, bad_column && c == 1 ? 0 : c));
      pos = nir_ffma(&b, col, nir_channel(&b, v, c), pos);
   }
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position(b.shader);
   ralloc_free(b.shader);
   return p;
}

enum hk_vs_z_clamp {
   HK_VS_Z_NONE, HK_VS_Z_ZERO, HK_VS_Z_ZERO_W, HK_VS_Z_SAT,
};

enum index_form {
   INDEX_MUL, INDEX_SHIFTS, INDEX_CLAMP, INDEX_SELECT, INDEX_OPT, INDEX_BASE, INDEX_DYNAMIC,
};

/* Four consecutive vectors in a flat constant buffer, with a twelve-vector
 * record per instance. Exercise both pre- and post-deref byte addressing. */
static struct hk_vs_position
flat_matrix_position_ex(bool rows, bool bytes, enum hk_vs_z_clamp clamp,
                        int bias, bool flip, bool var_root, bool use_w,
                        enum index_form form, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "flat instance matrix");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   struct glsl_struct_field field = {
      .type = glsl_array_type(glsl_vec4_type(), 4096, 16),
      .name = "data", .offset = 0,
   };
   const struct glsl_type *block = glsl_struct_type(&field, 1, "cb0", false);
   nir_deref_instr *root = var_root
      ? nir_build_deref_var(&b, nir_variable_create(b.shader, nir_var_mem_ubo,
                                                   block, "cb0"))
      : nir_build_deref_cast(&b, addr, nir_var_mem_ubo, block, 0);
   nir_deref_instr *array = nir_build_deref_struct(&b, root, 0);
   nir_def *instance = nir_load_instance_id(&b);
   nir_def *base = nir_load_base_instance(&b);
   nir_def *relative = bytes ? nir_iadd(&b, instance, nir_ineg(&b, base))
                             : nir_isub(&b, instance, base);
   if (form == INDEX_BASE)
      relative = nir_iadd(&b, instance, base);
   nir_def *first = nir_imul_imm(&b, relative, 12);
   if (form == INDEX_SHIFTS)
      first = nir_iadd(&b, nir_ishl_imm(&b, relative, bytes ? 7 : 3),
                      nir_ishl_imm(&b, relative, bytes ? 6 : 2));
   if (bias)
      first = nir_iadd_imm(&b, first, bias);
   nir_def *m[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *index = nir_iadd_imm(&b, first, i);
      if (form == INDEX_CLAMP)
         index = nir_umin_imm(&b, nir_imax_imm(&b, index, 0), 4095);
      if (form == INDEX_SELECT) {
         nir_def *valid = nir_ult_imm(&b, index, 4096);
         nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, index, 4095), 8);
         index = nir_bcsel(&b, valid, nir_ushr_imm(&b, nir_ishr_imm(&b, shift, 4), 4),
                           nir_imm_int(&b, 4095));
      }
      if (form == INDEX_DYNAMIC)
         index = nir_load_vertex_id(&b);
      if (bytes) {
         nir_def *off = form == INDEX_SHIFTS ? nir_iadd_imm(&b, first, 16 * i) :
                        form == INDEX_DYNAMIC ? index :
                        nir_ishl_imm(&b, nir_u2u64(&b, index), 4);
         m[i] = nir_load_ubo(&b, 4, 32, addr, nir_u2u32(&b, off),
                             .align_mul = 16, .range = 65536);
      } else {
         m[i] = nir_load_deref(&b, nir_build_deref_array(&b, array, index));
      }
   }

   nir_def *pos;
   if (rows) {
      nir_def *xyzw = nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1),
                                nir_channel(&b, v, 2), nir_imm_float(&b, 1));
      pos = nir_vec4(&b, nir_fdot4(&b, xyzw, m[0]), nir_fdot4(&b, xyzw, m[1]),
                     nir_fdot4(&b, xyzw, m[2]), nir_fdot4(&b, xyzw, m[3]));
   } else if (flip) {
      pos = use_w ? nir_fmul(&b, nir_channel(&b, v, 3), m[3]) : m[3];
      for (int c = 2; c >= 0; --c)
         pos = nir_ffma(&b, nir_channel(&b, v, c), m[c], pos);
      pos = nir_vector_insert_imm(&b, pos, nir_fneg(&b, nir_channel(&b, pos, 1)), 1);
   } else {
      pos = nir_fmul(&b, nir_channel(&b, v, 0), m[0]);
      for (unsigned i = 1; i < 3; ++i)
         pos = nir_fadd(&b, pos, nir_fmul(&b, nir_channel(&b, v, i), m[i]));
      pos = nir_fadd(&b, pos, m[3]);
   }
   if (clamp) {
      nir_def *z = nir_channel(&b, pos, 2);
      z = clamp == HK_VS_Z_SAT ? nir_fsat(&b, z)
                                : nir_fmax(&b, z, nir_imm_float(&b, 0));
      if (clamp == HK_VS_Z_ZERO_W)
         z = nir_fmin(&b, z, nir_channel(&b, pos, 3));
      pos = nir_vector_insert_imm(&b, pos, z, 2);
   }
   for (unsigned c = 0; c < (flip ? 4 : 1); ++c) {
      nir_def *value = flip ? nir_channel(&b, pos, c) : pos;
      nir_store_output(&b, value, nir_imm_int(&b, 0), .component = c,
                       .write_mask = (flip ? 1 : 0xf),
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                       .src_type = nir_type_float32);
   }
   if (form == INDEX_OPT) {
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
   }
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

static struct hk_vs_position
flat_matrix_position(bool rows, bool bytes, enum hk_vs_z_clamp clamp, int bias)
{
   return flat_matrix_position_ex(rows, bytes, clamp, bias, false, false, false,
                                  INDEX_MUL, NULL);
}

enum position_tree {
   PAIRS, CHAIN, XY_CONSTANT, XY_ATTRIBUTE, SPARSE, COEFF_PRODUCT, COEFF_SUM,
   SCALED_ROW, NEGATED, ABSOLUTE, INLINE, DIVIDE, DUP_COLUMN, BAD_COEFF,
};

static struct hk_vs_position
tree_position(enum position_tree tree, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position trees");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *x = nir_channel(&b, v, 0), *y = nir_channel(&b, v, 1);
   nir_def *z = nir_channel(&b, v, 2), *w = nir_channel(&b, v, 3);
   nir_def *zero = nir_imm_float(&b, 0), *one = nir_imm_float(&b, 1);
   nir_def *out[4];
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *m[4];
      for (unsigned c = 0; c < 4; ++c) {
         m[c] = nir_load_ubo(&b, 1, 32, addr, nir_imm_int(&b, 16 * c + 4 * r),
                             .align_mul = 4, .range = 64);
      }
      nir_def *xy = nir_ffma(&b, m[0], x, nir_fmul(&b, m[1], y));
      nir_def *zw = nir_ffma(&b, m[2], z, nir_fmul(&b, m[3], w));
      switch (tree) {
      case PAIRS:
         out[r] = nir_fadd(&b, xy, zw);
         break;
      case CHAIN:
         out[r] = nir_ffma(&b, m[0], x, nir_ffma(&b, m[1], y, zw));
         break;
      case XY_CONSTANT:
      case XY_ATTRIBUTE:
         out[r] = r < 2 ? xy : tree == XY_CONSTANT ? (r == 2 ? zero : one)
                                                    : (r == 2 ? z : w);
         break;
      case SPARSE:
      case INLINE:
         /* Exactly the four reported component roots: mul, mul, fma, fma. */
         if (r < 2)
            out[r] = nir_fmul(&b, r ? y : x, tree == INLINE ? one : m[r]);
         else if (tree == INLINE)
            out[r] = nir_ffma(&b, one, r == 2 ? z : w, nir_fmul(&b, x, zero));
         else
            out[r] = nir_ffma(&b, m[2], z, nir_fmul(&b, m[3], r == 2 ? one : w));
         break;
      case COEFF_PRODUCT:
      case COEFF_SUM:
      case SCALED_ROW:
      case NEGATED:
      case ABSOLUTE:
      case BAD_COEFF:
         if (r >= 2) {
            out[r] = zw;
         } else if (tree == SCALED_ROW) {
            out[r] = nir_fmul(&b, xy, m[r]);
         } else {
            nir_def *scale = tree == COEFF_PRODUCT ? nir_fmul_imm(&b, m[r], 2.0f)
               : tree == COEFF_SUM ? nir_fadd_imm(&b, m[r], 0.5f)
               : tree == NEGATED ? nir_fneg(&b, m[r])
               : tree == ABSOLUTE ? nir_fabs(&b, m[r]) : nir_fsqrt(&b, m[r]);
            out[r] = nir_fmul(&b, r ? y : x, scale);
         }
         break;
      case DIVIDE:
         out[r] = r == 0 ? nir_fdiv(&b, x, m[0])
                  : r == 1 ? nir_fmul(&b, y, nir_frcp(&b, m[1]))
                  : r == 2 ? nir_fsub(&b, z, zero) : w;
         break;
      case DUP_COLUMN:
         out[r] = nir_ffma(&b, m[0], x, xy);
         break;
      }
   }
   nir_store_output(&b, nir_vec(&b, out, 4), nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

/* Two dense transforms share the four model-space results. Exercise both
 * separate bindings and a single instance-indexed block spanning 128 B. */
static struct hk_vs_position
two_stage_position(bool separate, unsigned extra, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "two position transforms");
   nir_def *pos = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                 .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                  .num_slots = 1},
                                 .dest_type = nir_type_float32);
   nir_def *base = nir_imul_imm(&b, nir_load_instance_id(&b), 128);
   for (unsigned stage = 0; stage < 2; ++stage) {
      nir_def *idx = nir_vulkan_resource_index(
         &b, 4, 32, nir_imm_int(&b, 0), .desc_set = separate ? stage : 0,
         .binding = 0, .desc_type = nir_descriptor_type_uniform_buffer,
         .resource_type = nir_resource_type_uniform_buffer);
      nir_def *addr = nir_load_vulkan_descriptor(
         &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *sum = NULL;
      for (unsigned c = 0; c < 4; ++c) {
         unsigned offset = (separate ? 0 : stage * 64) + c * 16;
         nir_def *col = nir_load_ubo(&b, 4, 32, addr, nir_iadd_imm(&b, base, offset),
                                     .align_mul = 16, .range = 128);
         nir_def *x = nir_channel(&b, pos, c);
         sum = c ? nir_ffma(&b, col, x, sum) : nir_fmul(&b, col, x);
      }
      pos = sum;
   }
   /* The X and Y roots multiply two FFMA results. Z and W end in FFMA. */
   nir_def *w = nir_channel(&b, pos, 3);
   nir_def *x = nir_fmul(&b, nir_channel(&b, pos, 0), w);
   nir_def *y = nir_fmul(&b, nir_channel(&b, pos, 1), w);
   for (unsigned i = 0; i < extra; ++i)
      x = nir_fneg(&b, x);
   pos = nir_vec4(&b, x, y, nir_channel(&b, pos, 2), w);
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

enum position_flow {
   FLOW_BRANCH, FLOW_EARLY_STORE, FLOW_LOOP,
   FLOW_SELECTED, FLOW_CONDITIONAL_STORE, FLOW_LOOP_STORE, FLOW_RETURN, FLOW_HALT,
};

/* A position straight from a vertex buffer beside control flow that computes
 * another output, as fullscreen passes with an exposure lookup have. Only the
 * first three forms store it for every invocation and with one value. */
static nir_shader *
flow_position_vs(enum position_flow flow)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position beside control flow");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0);
   nir_def *position = v, *user;
   const nir_io_semantics pos_io = {.location = VARYING_SLOT_POS, .num_slots = 1};

   if (flow == FLOW_EARLY_STORE)
      nir_store_output(&b, v, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics = pos_io, .src_type = nir_type_float32);
   if (flow == FLOW_LOOP || flow == FLOW_LOOP_STORE) {
      nir_push_loop(&b);
      if (flow == FLOW_LOOP_STORE)
         nir_store_output(&b, v, nir_imm_int(&b, 0), .write_mask = 0xf,
                          .io_semantics = pos_io, .src_type = nir_type_float32);
      nir_push_if(&b, odd);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      user = nir_channel(&b, v, 0);
   } else {
      nir_if *nif = nir_push_if(&b, odd);
      nir_def *then_user = nir_fexp2(&b, nir_channel(&b, v, 0));
      nir_def *then_pos = nir_fneg(&b, v);
      if (flow == FLOW_CONDITIONAL_STORE)
         nir_store_output(&b, v, nir_imm_int(&b, 0), .write_mask = 0xf,
                          .io_semantics = pos_io, .src_type = nir_type_float32);
      if (flow == FLOW_RETURN || flow == FLOW_HALT) {
         nir_jump(&b, flow == FLOW_RETURN ? nir_jump_return : nir_jump_halt);
         nir_pop_if(&b, nif);
         user = nir_channel(&b, v, 1);
      } else {
         nir_push_else(&b, nif);
         nir_def *else_user = nir_channel(&b, v, 1);
         nir_pop_if(&b, nif);
         user = nir_if_phi(&b, then_user, else_user);
         if (flow == FLOW_SELECTED)
            position = nir_if_phi(&b, then_pos, v);
      }
   }
   nir_store_output(&b, user, nir_imm_int(&b, 0), .write_mask = 1,
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
                    .src_type = nir_type_float32);
   if (flow != FLOW_EARLY_STORE && flow != FLOW_CONDITIONAL_STORE &&
       flow != FLOW_LOOP_STORE)
      nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics = pos_io, .src_type = nir_type_float32);
   return b.shader;
}

static void
check_position_control_flow(void)
{
   static const struct {
      enum position_flow flow;
      enum hk_vs_position_miss miss;
   } cases[] = {
      {FLOW_BRANCH}, {FLOW_EARLY_STORE}, {FLOW_LOOP},
      {FLOW_SELECTED, HK_POS_TERMS},
      {FLOW_CONDITIONAL_STORE, HK_POS_CONTROL_FLOW},
      {FLOW_LOOP_STORE, HK_POS_CONTROL_FLOW},
      {FLOW_RETURN, HK_POS_CONTROL_FLOW},
      {FLOW_HALT, HK_POS_CONTROL_FLOW},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_shader *s = flow_position_vs(cases[i].flow);
      struct hk_vs_position_note note = {0};
      struct hk_vs_position p = hk_vs_match_position_ex(s, &note);
      ralloc_free(s);
      if (cases[i].miss) {
         CHECK(!p.components && note.vs_miss_reason == cases[i].miss);
         continue;
      }
      CHECK(p.components == 4 && p.attrib == 0 && !p.program.count);
      for (unsigned c = 0; c < 4; ++c)
         CHECK(p.program.output[c] == c);
   }
}

static void
check_rg16_depth_load(struct hk_cmd_buffer *cmd, struct agx_draw strip)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dev->dev.chip != AGX_CHIP_G17P)
      return;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_rendering_state saved = *render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct vk_dynamic_graphics_state saved_dyn = *dyn;
   const VkFormat format = VK_FORMAT_R16G16_SFLOAT;
   struct hk_image_view color = *render->color_att[0].iview;
   struct hk_image_view depth = color;
   color.vk.format = format;
   depth.vk.format = VK_FORMAT_D32_SFLOAT;
   render->color_att[0].iview = &color;
   render->color_att[0].vk_format = format;
   render->depth_att = (struct hk_attachment){
      .iview = &depth, .vk_format = depth.vk.format,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD, .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   render->tilebuffer = hk_tilebuffer_layout(dev, &format, sizeof(format), 1, 1,
                                             false, false, 1);
   render->area.extent = (VkExtent2D){1204, 753};
   render->cr.width = 1204;
   render->cr.height = 753;
   dyn->vp.viewports[0].width = 1204;
   dyn->vp.viewports[0].height = 753;
   dyn->vp.scissors[0] = render->area;
   dyn->cb.attachments[0].write_mask = 3;
   dyn->ds.depth.test_enable = true;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;

   struct hk_cs pass = {.type = HK_CS_VDM, .g17p_pass_begins = true};
   render->zls_first_cs = &pass;
   agx_pack(&pass.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_format = AGX_ZLS_FORMAT_32F;
      cfg.z_load = cfg.z_store = true;
   }
   pass.cr.bg.main.usc = UINT64_C(0x100001000);
   pass.cr.bg.partial.usc = UINT64_C(0x100002000);
   pass.cr.eot.main.usc = UINT64_C(0x100003000);
   dev->frame_anatomy = (struct hk_frame_anatomy *)&pass; /* enable op capture */
   hk_g17p_note_stream_draw(cmd, &pass, strip);
   hk_g17p_finish_color(cmd, &pass);
   dev->frame_anatomy = NULL;
   const char *miss = NULL;
   const struct hk_bg_eot *selected = hk_cover_background(&pass, true, &miss);
   CHECK(selected == &pass.cover_draw.bg && selected->usc > UINT32_MAX);
   CHECK(HK_FA_OP_HW(selected->anatomy_ops[0]) == AGX_BG_EOT_NONE);
   CHECK(pass.cr.bg.main.usc == UINT64_C(0x100001000));
   CHECK(pass.cr.bg.partial.usc == UINT64_C(0x100002000));
   CHECK(pass.cr.eot.main.usc == UINT64_C(0x100003000));
   agx_unpack(NULL, &pass.cr.zls_control, ZLS_CONTROL, zls);
   CHECK(zls.z_load && zls.z_store && zls.z_format == AGX_ZLS_FORMAT_32F);
   CHECK(!pass.cover_draw.depth);

   /* With whole attachments and depth write enabled, a buffered cover draw
    * records depth coverage alongside color coverage (and keeps the recorded
    * z_load intact until submit-time evaluation). */
   render->active_depth = true;
   render->cr.whole_attachments = true;
   dyn->ds.depth.write_enable = true;
   struct hk_cs both = {.type = HK_CS_VDM, .g17p_pass_begins = true};
   render->zls_first_cs = &both;
   both.cr.zls_control = pass.cr.zls_control;
   both.cr.bg.main.usc = pass.cr.bg.main.usc;
   hk_g17p_note_stream_draw(cmd, &both, strip);
   CHECK(!render->depth_covered);
   CHECK(both.cover_draw.mask == 1 && both.cover_draw.depth);
   hk_g17p_finish_color(cmd, &both);
   CHECK(both.cover_draw.bg.usc && both.cover_draw.depth);
   CHECK(hk_cover_cs_pending(&both));
   CHECK(hk_cover_cs_applies(&both, true, &miss));
   CHECK(!hk_cover_cs_applies(&both, false, &miss));
   both.m5_continued_pass = true;
   CHECK(!hk_cover_cs_applies(&both, true, &miss));
   both.m5_continued_pass = false;
   agx_unpack(NULL, &both.cr.zls_control, ZLS_CONTROL, both_zls);
   CHECK(both_zls.z_load && both_zls.z_store);

   /* Depth-only buffered cover draw (no color outputs, with or without FS):
    * records cover_draw.depth even though cover_draw.mask == 0 and leaves
    * depth intact through hk_g17p_finish_color(). */
   render->color_att_count = 0;
   render->active_color_mask = 0;
   render->color_written = 0;
   struct hk_api_shader *saved_fs = cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT];
   for (unsigned no_fs = 0; no_fs < 2; ++no_fs) {
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = no_fs ? NULL : saved_fs;
      struct hk_cs zonly = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &zonly;
      zonly.cr.zls_control = pass.cr.zls_control;
      dev->cover_notes = true;
      hk_g17p_note_stream_draw(cmd, &zonly, strip);
      hk_g17p_finish_color(cmd, &zonly);
      dev->cover_notes = false;
      CHECK(!zonly.cover_draw.mask && !zonly.cover_draw.bg.usc);
      CHECK(zonly.cover_draw.depth && !zonly.anatomy_cover_miss);
      CHECK(hk_cover_cs_pending(&zonly));
      CHECK(hk_cover_cs_applies(&zonly, true, &miss));
      CHECK(!hk_cover_cs_applies(&zonly, false, &miss));
      zonly.cover_draw.required = HK_VS_COVER_WINDING_CCW;
      CHECK(!hk_cover_cs_applies(&zonly, true, &miss) &&
            !strcmp(miss, "winding"));
      zonly.cover_draw.required = 0;
      CHECK(hk_cover_background(&zonly, true, &miss) == &zonly.cr.bg.main);
   }
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = saved_fs;

   /* Negative depth-cover cases must never set cover_draw.depth. */
   for (unsigned neg = 0; neg < 6; ++neg) {
      struct hk_rendering_state prev = *render;
      struct vk_dynamic_graphics_state prev_dyn = *dyn;
      if (neg == 0)
         dyn->ds.depth.write_enable = false;
      else if (neg == 1)
         dyn->ds.depth.test_enable = false;
      else if (neg == 2)
         dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
      else if (neg == 3) {
         dyn->ds.depth.bounds_test.enable = true;
         dyn->ds.depth.bounds_test.min = 0.25f;
         dyn->ds.depth.bounds_test.max = 1.0f;
      } else if (neg == 4)
         render->cr.whole_attachments = false;
      else
         render->depth_att.load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

      struct hk_cs neg_cs = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &neg_cs;
      hk_g17p_note_stream_draw(cmd, &neg_cs, strip);
      CHECK(!neg_cs.cover_draw.depth);
      *render = prev;
      *dyn = prev_dyn;
   }

   render->color_att_count = 1;
   render->active_color_mask = 1;
   struct hk_cs reject = {.type = HK_CS_VDM};
   render->zls_first_cs = &reject;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
   hk_g17p_note_stream_draw(cmd, &reject, strip);
   CHECK(!reject.cover_draw.mask && !reject.cover_draw.depth);
   *render = saved;
   *dyn = saved_dyn;
}

static void
check_private_uploads(struct hk_cmd_buffer *cmd)
{
   enum {
      UPDATE, STAGING, EXACT, HOST_HOP, SEPARATE, POOL, POISON, SHORT, EMPTY, REVERSED,
      TOO_LARGE, NO_BUDGET, STORAGE_ONLY,
   };
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const unsigned pool_size = 128 * 1024;
   const float quad[4][3] = {
      {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
   };
   for (unsigned mode = UPDATE; mode <= STORAGE_ONLY; ++mode) {
      const bool pool = mode == POOL || mode == POISON || mode >= TOO_LARGE;
      const unsigned size = mode == TOO_LARGE ? HK_COVER_COPY_MAX + 4 :
                            pool ? pool_size : 64;
      uint8_t *bytes = calloc(1, size + 64);
      CHECK(bytes && !dev->cover_shadow_bytes);
      struct hk_device_memory mem[3] = {
         {.copy_map = bytes}, {.cover_private = true}, {.cover_private = true},
      };
      const bool exact = mode == EXACT || mode == HOST_HOP;
      if (mode == HOST_HOP) {
         mem[1].cover_private = false;
         mem[1].cover_mapped = true;
         mem[1].copy_map = bytes; /* Must never read this stale mapping. */
      }
      struct hk_buffer buf[3] = {0};
      for (unsigned i = 0; i < 3; ++i) {
         simple_mtx_init(&mem[i].shader_reach.lock, mtx_plain);
         mem[i].vk.size = mem[i].cover_size = size + 64;
         mem[i].cover_notes = true;
         buf[i].vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf[i].vk.base.device = cmd->vk.base.device;
         buf[i].vk.device_address = 0x10000 * (i + 1);
         buf[i].vk.size = size + 32;
         buf[i].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            (i == 2 ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
         buf[i].va_bind_mem = &mem[i];
         buf[i].va_bind_tracked = true;
         buf[i].va_bind_lo = 16;
      }
      const VkBufferCopy2 upload = {
         .srcOffset = 4, .dstOffset = (exact || mode == SEPARATE) ? 16 : 8,
         .size = (exact || mode == SEPARATE) ? sizeof(quad) : size,
      };
      VkBufferCopy2 copy = {
         .srcOffset = pool ? pool_size - 64 : 16, .dstOffset = 24, .size = sizeof(quad),
      };
      if (mode == NO_BUDGET)
         dev->cover_shadow_bytes = HK_COVER_DEVICE_BUDGET;
      if (mode == STORAGE_ONLY)
         buf[1].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      if (mode == UPDATE) {
         struct hk_cs cs = {.cmd = cmd, .type = HK_CS_CDM, .sync.kind = HK_SYNC_XFER};
         cmd->current_cs.cs = &cs;
         memcpy(bytes, quad, sizeof(quad));
         hk_CmdUpdateBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf[2]),
                            copy.dstOffset, copy.size, bytes);
         CHECK(cs.imm_writes.size);
         util_dynarray_fini(&cs.imm_writes);
         cmd->current_cs.cs = NULL;
         memset(bytes, 0, size + 64);
      } else {
         if (mode == REVERSED)
            hk_cover_note_copy(cmd, &buf[1], &buf[2], &copy);
         if (mode != EMPTY)
            hk_cover_note_copy(cmd, &buf[0], &buf[1], &upload);
         memcpy(bytes + buf[0].va_bind_lo + upload.srcOffset +
                   (copy.srcOffset - upload.dstOffset), quad, sizeof(quad));
         if (mode >= TOO_LARGE) {
            CHECK(!mem[1].cover_shadows && !cmd->cover_copies.size);
            struct hk_cover_copy_note note = hk_cover_copy_detail(
               &mem[1], buf[1].va_bind_lo + upload.dstOffset, size);
            CHECK(note.reason && !strcmp(note.reason, mode == TOO_LARGE ? "size" :
               mode == NO_BUDGET ? "device_budget" : "dst_usage"));
            dev->cover_shadow_bytes = 0;
         }
         if (mode == SEPARATE || mode == POOL || mode == POISON) {
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, NULL);
            CHECK(pending);
            hk_cover_finish_copies(pending, claimed, true, 0);
            pending = NULL;
            claimed = NULL;
            hk_cover_clear_cmd_copies(cmd);
            memset(bytes, 0, size + 64);
         }
         if (mode == SHORT)
            copy.srcOffset += 12;
         if (mode != REVERSED)
            hk_cover_note_copy(cmd, &buf[1], &buf[2], &copy);
         if (mode == POISON)
            hk_cover_buffer_write_range(&buf[1], copy.srcOffset + 4, 4, HK_COVER_WRITE_STORAGE);
      }
      struct hk_cover_input vb = {&mem[2], 16 + copy.dstOffset, sizeof(quad)};
      uint32_t n;
      struct hk_cover_shadow *mapped = NULL;
      CHECK(!hk_cover_map(vb, &n, (struct hk_cover_order){0}, &mapped) && !mapped);
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, NULL);
      struct hk_cover_order order = {.pending = pending, .copy_count = 2};
      const uint8_t *data = hk_cover_map(vb, &n, order, &mapped);
      if (mode <= POOL) {
         CHECK(data && mapped && n == sizeof(quad) && !memcmp(data, quad, n));
         hk_cover_shadow_unref(mapped);
         mapped = NULL;
         if (exact) {
            /* staging -> A -> B -> strip, all in one primary. Neither
             * upload has been committed. Check both sides of B's ordinal. */
            CHECK(sizeof(quad) == 48 && pending && pending->submit_next);
            CHECK(!pending->ready && !pending->submit_next->ready);
            struct hk_cover_draw d = {
               .vertex = vb, .stride = 12, .width = 12, .components = 3,
               .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 4,
               .shape = HK_VS_COVER_QUAD4_STRIP, .copy_count = 1,
               .program.output = {0, 1, 2, 3},
            };
            CHECK(hk_cover_evaluate_ordered(&d, order));
            d.copy_count++;
            CHECK(!hk_cover_evaluate_ordered(&d, order));
         }
         order.copy_count = (mode == STAGING || exact) ? 1 : 0;
         CHECK(!hk_cover_map(vb, &n, order, &mapped) && !mapped);
      } else {
         CHECK(!data && !mapped && hk_cover_input_miss(vb));
         struct hk_cover_copy_note note = hk_cover_copy_detail(&mem[2], vb.offset, vb.size);
         const char *why = mode >= TOO_LARGE ? "gpu_written(copy)" :
                           mode == EMPTY ? "private src_has_snap=0" :
                           mode == POISON ? "gpu_written(storage)" :
                                            "private src_snap_miss=1";
         CHECK(note.reason && !strcmp(note.reason, why));
         if (mode >= TOO_LARGE)
            CHECK(note.src_copy_size == size && note.size == sizeof(quad) &&
                  note.src_reason && !strcmp(note.src_reason, mode == TOO_LARGE ?
                     "size" : mode == NO_BUDGET ? "device_budget" : "dst_usage"));
      }
      hk_cover_finish_copies(pending, claimed, true, 0);
      data = hk_cover_map(vb, &n, (struct hk_cover_order){0}, &mapped);
      CHECK(!!data == (mode <= POOL) && !!mapped == !!data);
      if (mode == HOST_HOP) {
         struct hk_cover_input a = {&mem[1], 32, 48};
         struct hk_cover_shadow *amap = NULL;
         CHECK(!mem[1].cover_shadows->ready);
         CHECK(!hk_cover_map(a, &n, (struct hk_cover_order){0}, &amap) && !amap);
      }
      if (data) {
         CHECK(!memcmp(data, quad, sizeof(quad)));
         hk_cover_shadow_unref(mapped);
         mapped = NULL;
         hk_cover_note_update(cmd, &buf[2], copy.dstOffset + 4, 4, bytes);
         CHECK(hk_cover_input_miss(vb) && mem[2].cover_shadows->invalid);
      }
      hk_cover_clear_cmd_copies(cmd);
      for (unsigned i = 0; i < 3; ++i) {
         while (mem[i].cover_shadows) {
            struct hk_cover_shadow *s = mem[i].cover_shadows;
            mem[i].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&mem[i].cover_retired_ranges);
         util_dynarray_fini(&mem[i].cover_writes);
         simple_mtx_destroy(&mem[i].shader_reach.lock);
      }
      CHECK(!dev->cover_shadow_bytes);
      free(bytes);
   }
}

/* A staging slot is reused after an earlier transfer. Record the consumer
 * first to make sure only queue order determines which bytes are visible. */
static void
check_staging_reuse(struct hk_cmd_buffer *upload)
{
   enum {
      PRIVATE, HOST, INLINE, UNKNOWN_COPY, FAILED_SOURCE,
      SHORT, FILL, STORAGE, ALIAS, IMAGE_ALIAS, REVERSE, OTHER_QUEUE, REPLAY,
   };
   const float quad[4][3] = {
      {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
   };
   struct hk_cmd_buffer *consume = calloc(1, sizeof(*consume));
   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(consume && queues && sizeof(quad) == 48);
   consume->vk.base.device = upload->vk.base.device;
   for (unsigned mode = PRIVATE; mode <= REPLAY; mode++) {
      float stale[4][3] = {0};
      struct hk_device_memory mem[3] = {
         {.copy_map = (void *)quad},
         {.cover_private = mode != HOST && mode != INLINE,
          .cover_mapped = true, .copy_map = stale},
         {.cover_private = true},
      };
      struct hk_buffer buf[3] = {0};
      for (unsigned i = 0; i < 3; i++) {
         simple_mtx_init(&mem[i].shader_reach.lock, mtx_plain);
         mem[i].vk.size = mem[i].cover_size = sizeof(quad);
         mem[i].cover_notes = mode & 1;
         buf[i].vk.size = sizeof(quad);
         buf[i].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            (i == 2 ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
         buf[i].va_bind_mem = &mem[i];
         buf[i].va_bind_tracked = true;
      }
      if (mode == PRIVATE || mode == IMAGE_ALIAS) {
         mem[1].vk.size = mem[1].cover_size = 4096;
         mem[1].has_image_binding = mem[1].cover_image_ranges = true;
         hk_cover_note_range(&mem[1], mode == PRIVATE ? 48 : 47, 1024,
                             HK_COVER_WRITE_IMAGE);
      }
      const VkBufferCopy2 full = {.size = sizeof(quad)};
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      if (mode == UNKNOWN_COPY) {
         buf[0].va_bind_tracked = false;
         hk_cover_note_copy(upload, &buf[0], &buf[1], &full);
         buf[0].va_bind_tracked = true;
      } else if (mode == FAILED_SOURCE) {
         hk_cover_note_copy(upload, &buf[0], &buf[1], &full);
      } else {
         hk_cover_note_update(upload, &buf[1], 0, sizeof(stale), stale);
         hk_cover_note_fill(upload, &buf[1], 0, sizeof(stale));
      }
      hk_cover_prepare_copies(upload, 0, mode != FAILED_SOURCE, &pending,
                              &claimed, queues);
      hk_cover_finish_copies(pending, claimed, true, 0);
      pending = NULL;
      claimed = NULL;
      hk_cover_clear_cmd_copies(upload);
      struct hk_cover_input mid = {&mem[1], 0, sizeof(quad)};
      uint32_t available;
      struct hk_cover_shadow *mapped = NULL;
      CHECK(!hk_cover_map(mid, &available, (struct hk_cover_order){.queue = queues},
                          &mapped) && !mapped);

      hk_cover_note_copy(consume, &buf[1], &buf[2], &full);
      if (mode == ALIAS)
         hk_cover_note_range(&mem[1], 8, 4, HK_COVER_WRITE_STORAGE);
      VkBufferCopy2 region = full;
      if (mode == SHORT)
         region.size -= 4;
      if (mode == INLINE)
         hk_cover_note_update(upload, &buf[1], 0, sizeof(quad), quad);
      else
         hk_cover_note_copy(upload, &buf[0], &buf[1], &region);
      if (mode == FILL)
         hk_cover_note_fill(upload, &buf[1], 12, 4);
      if (mode == REVERSE)
         hk_cover_prepare_copies(consume, 0, true, &pending, &claimed, queues);
      hk_cover_prepare_copies(upload, mode == REVERSE, true, &pending, &claimed,
                              queues);
      if (mode == PRIVATE) {
         hk_cover_finish_copies(pending, claimed, true, 0);
         pending = NULL;
         claimed = NULL;
      }
      if (mode == STORAGE)
         hk_cover_note_range(&mem[1], 4, 4, HK_COVER_WRITE_STORAGE);
      if (mode == REPLAY)
         hk_cover_prepare_copies(upload, 1, true, &pending, &claimed, queues);
      if (mode != REVERSE)
         hk_cover_prepare_copies(consume, 2, true, &pending, &claimed,
                                 queues + (mode == OTHER_QUEUE));
      struct hk_cover_draw draw = {
         .vertex = {&mem[2], 0, sizeof(quad)}, .stride = 12, .width = 12,
         .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 4,
         .shape = HK_VS_COVER_QUAD4_STRIP, .program.output = {0, 1, 2, 3},
      };
      struct hk_cover_order order = {.queue = queues, .pending = pending, .cmd_index = 2};
      CHECK(hk_cover_evaluate_ordered(&draw, order));
      order.cmd_index++;
      const bool covered = mode <= FAILED_SOURCE;
      CHECK((hk_cover_evaluate_ordered(&draw, order) == NULL) == covered);
      hk_cover_finish_copies(pending, claimed, true, 0);
      CHECK((hk_cover_evaluate(&draw) == NULL) == covered);
      if (mode == HOST || mode == INLINE)
         CHECK(!hk_cover_map(mid, &available, (struct hk_cover_order){.queue = queues},
                             &mapped) && !mapped);
      hk_cover_clear_cmd_copies(upload);
      hk_cover_clear_cmd_copies(consume);
      for (unsigned i = 0; i < 3; i++) {
         while (mem[i].cover_shadows) {
            struct hk_cover_shadow *s = mem[i].cover_shadows;
            mem[i].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&mem[i].cover_retired_ranges);
         util_dynarray_fini(&mem[i].cover_writes);
         simple_mtx_destroy(&mem[i].shader_reach.lock);
      }
      CHECK(!hk_cmd_buffer_device(upload)->cover_shadow_bytes);
   }
   util_dynarray_fini(&consume->cover_copies);
   free(consume);
   free(queues);
}

static void
check_slab_copy(struct hk_cmd_buffer *cmd, const struct hk_cover_draw *draw,
                const float vertices[][4])
{
   uint8_t staging[4096 + 256] = {0};
   struct hk_device_memory src_mem = {
      .vk.size = sizeof(staging), .cover_size = sizeof(staging),
      .copy_map = staging,
   };
   struct hk_device_memory dst_mem = {
      .vk.size = 1 << 20, .cover_private = true, .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
   struct hk_buffer src = {
      .vk.size = sizeof(staging), .va_bind_mem = &src_mem, .va_bind_tracked = true,
   };
   struct hk_buffer dst = {
      .vk.size = dst_mem.vk.size, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBufferCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 256,
      .dstOffset = 8192, .size = 4096,
   };
   hk_cover_note_copy(cmd, &src, &dst, &region);
   CHECK(dst_mem.cover_shadows && dst_mem.cover_shadows->size == 4096);
   struct hk_cover_draw d = *draw;
   d.vertex = (struct hk_cover_input){&dst_mem, 8192 + 3072, 64};
   d.copy_count = 1;
   memcpy(staging + 256 + 3072, vertices, 64);
   struct hk_cover_order order = {0};
   struct hk_cover_shadow *pending = NULL, *claimed = NULL;
   hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, NULL);
   CHECK(pending);
   order.pending = pending;
   CHECK(!hk_cover_evaluate_ordered(&d, order));
   CHECK(hk_cover_evaluate(&d));
   hk_cover_buffer_write_range(&dst, 8192, 4, HK_COVER_WRITE_FILL);
   CHECK(hk_cover_evaluate_ordered(&d, order));
   hk_cover_finish_copies(pending, claimed, false, 0);
   CHECK(!pending->ready && hk_cover_evaluate(&d));
   region.dstOffset = 16384;
   region.size = HK_COVER_COPY_MAX + 1;
   hk_cover_note_copy(cmd, &src, &dst, &region);
   struct hk_cover_copy_note note = hk_cover_copy_detail(&dst_mem, 16384 + 32, 64);
   CHECK(note.size == region.size && note.owner == (uintptr_t)cmd);
   CHECK(!strcmp(note.reason, "size"));
   region.dstOffset = 524288;
   region.size = 512;
   hk_cover_note_range(&src_mem, 256, 4, HK_COVER_WRITE_STORAGE);
   hk_cover_note_copy(cmd, &src, &dst, &region);
   note = hk_cover_copy_detail(&dst_mem, region.dstOffset, 64);
   CHECK(note.size == 512 && !strcmp(note.reason, "gpu_written"));
   /* A saturated allocation still has room for a disjoint 48 B hop.
    * Never relax the byte-range exclusion or the device-wide cap. */
   region = (VkBufferCopy2){.dstOffset = 600000, .size = HK_COVER_SHADOW_BUDGET - 4096};
   uint8_t *pool = calloc(1, region.size);
   CHECK(pool);
   hk_cover_note_update(cmd, &dst, region.dstOffset, region.size, pool);
   free(pool);
   CHECK(dst_mem.cover_shadows->size == region.size);
   region = (VkBufferCopy2){.dstOffset = 409600, .size = 48};
   hk_cover_note_copy(cmd, &src, &dst, &region);
   CHECK(dst_mem.cover_shadows->size == 48);
   hk_cover_clear_cmd_copies(cmd);
   while (dst_mem.cover_shadows) {
      struct hk_cover_shadow *s = dst_mem.cover_shadows;
      dst_mem.cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   util_dynarray_fini(&src_mem.cover_retired_ranges);
   util_dynarray_fini(&dst_mem.cover_retired_ranges);
   util_dynarray_fini(&src_mem.cover_writes);
   util_dynarray_fini(&dst_mem.cover_writes);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   simple_mtx_destroy(&dst_mem.shader_reach.lock);
   CHECK(!hk_cmd_buffer_device(cmd)->cover_shadow_bytes);
}

static void
check_static_copy(struct hk_cmd_buffer *cmd, struct hk_buffer *src,
                  float vertices[][4], struct agx_draw strip)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_addr_range saved_vb = gfx->vb[0];
   const void *saved_cs = gfx->render.zls_first_cs;
   struct agx_va va = {.addr = 0x20000};
   struct agx_bo bo = {
      .va = &va, .size = 1024, .flags = AGX_BO_GPU_CACHED, .handle = 2,
   };
   struct hk_device_memory mem = {
      .vk.size = bo.size, .vk.memory_type_index = 1,
      .vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY, .vk.base.device = &dev->vk,
      .bo = &bo,
   };
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   pdev->mem_type_count = 2;
   pdev->mem_types[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   struct hk_buffer dst = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = 512, .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBindBufferMemoryInfo bind = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = hk_buffer_to_handle(&dst), .memory = hk_device_memory_to_handle(&mem),
      .memoryOffset = 256,
   };
   CHECK(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind) == VK_SUCCESS);
   CHECK(mem.cover_private && !hk_device_memory_copy_map(&mem));
   gfx->vb[0] = (struct hk_addr_range){dst.vk.device_address, dst.vk.size};
   struct hk_cs pass = {.type = HK_CS_VDM, .g17p_pass_begins = true};
   gfx->render.zls_first_cs = &pass;
   gfx->render.first_draw_seen = true; /* stale pass flag cannot skip this stream */
   dev->cover_notes = true;
   const VkBufferCopy2 region = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = 80};
   vertices[3][0] = 0.5f;
   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* Exercise the real entry point, stopping before GPU dispatch. */
      const VkCopyBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(src), .dstBuffer = hk_buffer_to_handle(&dst),
         .regionCount = 1, .pRegions = &region,
      };
      dev->meta.buffer_access.optimal_wg_size[4] = 64;
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &info);
      CHECK(cmd->copy_pending.batch.count == 1);
      cmd->copy_pending = (struct hk_copy_pending){0};
      free(cmd->copy_regions);
      cmd->copy_regions = NULL;
   } else {
      hk_cover_note_copy(cmd, src, &dst, &region);
   }
   hk_g17p_note_stream_draw(cmd, &pass, strip);
   CHECK(pass.cover_draw.mask == 1 && !pass.anatomy_cover_miss);
   pass.stats.cmds++;
   /* A barrier ends the first stream before EndRendering. */
   hk_g17p_finish_color(cmd, NULL);
   CHECK(pass.cover_draw.bg.usc && !pass.anatomy_cover_miss);
   const char *miss = NULL;
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   CHECK(!strcmp(miss, "no_static_copy"));
   vertices[3][0] = 1; /* host change between recording and submission */
   struct hk_cover_shadow *pending = NULL, *claimed = NULL;
   hk_cover_prepare_copies(cmd, 1, true, &pending, &claimed, NULL);
   CHECK(pending && !pending->ready);
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   struct hk_cover_order order = {.pending = pending, .cmd_index = 1};
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cover_draw.bg);
   CHECK(hk_cover_background_ordered(&pass, false, order, &miss) == &pass.cr.bg.main);
   pass.cover_draw.copy_count = 0; /* a draw recorded before the same-CB copy */
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cr.bg.main);
   order.cmd_index = 0;
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cr.bg.main);
   order.cmd_index = 2;
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cover_draw.bg);
   hk_cover_finish_copies(pending, claimed, true, 0);
   vertices[3][0] = 0.5f; /* staging reuse must not change the shadow */
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg);
   vertices[3][0] = 1;
   pass.cover_draw.first = 2;
   CHECK(!strcmp(hk_cover_evaluate(&pass.cover_draw), "bounds"));
   pass.cover_draw.first = 0;
   pass.cover_draw.vertex.size = 64;
   CHECK(!hk_cover_evaluate(&pass.cover_draw));
   hk_cover_buffer_write_range(&dst, 76, 4, HK_COVER_WRITE_FILL);
   CHECK(mem.cover_shadows->invalid && hk_cover_evaluate(&pass.cover_draw));
   hk_cover_buffer_write_range(&dst, 60, 4, HK_COVER_WRITE_FILL);
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   CHECK(!strcmp(miss, "gpu_written"));
   pending = NULL;
   claimed = NULL;
   hk_cover_prepare_copies(cmd, 1, true, &pending, &claimed, NULL);
   CHECK(!pending && !claimed && hk_cover_range_miss(&mem, 256, 1));

   dev->cover_notes = false;
   gfx->render.cover_stream = NULL;
   gfx->render.zls_first_cs = saved_cs;
   gfx->vb[0] = saved_vb;
   pdev->mem_type_count = 1;
   hk_sync_note_buffer_destroy(dev, &dst);
   rb_tree_remove(&dev->cover_inputs, &mem.cover_node);
   hk_cover_clear_cmd_copies(cmd);
   while (mem.cover_shadows) {
      struct hk_cover_shadow *s = mem.cover_shadows;
      mem.cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   util_dynarray_fini(&cmd->cover_copies);
   util_dynarray_fini(&mem.cover_retired_ranges);
   util_dynarray_fini(&mem.cover_writes);
   simple_mtx_destroy(&mem.shader_reach.lock);
   CHECK(!dev->cover_shadow_bytes);
}

/* Exercises shadow reclamation, tiered budgets, abandoned command buffer
 * teardown, post-unlink replay detection, hardware-retired cross-queue
 * handoff, small host-visible non-staging destinations, and used-shadow
 * preservation under private eviction. */
static void
check_cover_shadow_reclaim_and_retirement(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   CHECK(!dev->cover_shadow_bytes);
   /* 72-byte 6-vertex fullscreen quad (vec3 position, stride 12). */
   const float quad72[6][3] = {
      {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0},
      {-1, 1, 0},  {1, -1, 0}, {1, 1, 0},
   };
   CHECK(sizeof(quad72) == 72);

   struct hk_queue *queues = calloc(2, sizeof(*queues));
   struct hk_cmd_buffer *other_cmd = calloc(1, sizeof(*other_cmd));
   CHECK(queues && other_cmd);
   other_cmd->vk.base.device = cmd->vk.base.device;

   /* 1. 300 repeated 72 B copies to the same offset across both private and
    * host-visible memory (with and without TRANSFER_SRC_BIT): must never hit
    * per-memory budget/overlap and must keep cover_shadows at O(1). */
   for (unsigned variant = 0; variant < 4; ++variant) {
      const bool is_private = (variant & 1) != 0;
      const bool is_staging = (variant & 2) != 0;
      uint8_t src_bytes[128] = {0}, stale_dst[128] = {0};
      memcpy(src_bytes, quad72, sizeof(quad72));
      memcpy(stale_dst, quad72, sizeof(quad72));

      struct hk_device_memory src_mem = {
         .vk.size = sizeof(src_bytes), .cover_size = sizeof(src_bytes),
         .copy_map = src_bytes,
      };
      struct hk_device_memory dst_mem = {
         .vk.size = sizeof(stale_dst), .cover_size = sizeof(stale_dst),
         .cover_private = is_private, .cover_mapped = !is_private,
         .copy_map = is_private ? NULL : stale_dst, .cover_notes = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);

      struct hk_buffer src = {
         .vk.size = sizeof(src_bytes), .va_bind_mem = &src_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.size = sizeof(stale_dst), .va_bind_mem = &dst_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     (is_staging ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0),
      };
      const VkBufferCopy2 region = {.size = sizeof(quad72)};
      struct hk_cover_draw draw = {
         .vertex = {&dst_mem, 0, sizeof(quad72)}, .stride = 12, .width = 12,
         .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 6,
         .shape = HK_VS_COVER_QUAD6_LIST, .copy_count = 1,
         .program.output = {0, 1, 2, 3},
      };

      for (unsigned iter = 0; iter < 300; ++iter) {
         hk_cover_note_copy(cmd, &src, &dst, &region);
         CHECK(!hk_cover_range_miss(&dst_mem, 0, sizeof(quad72)));
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         CHECK(pending && claimed);
         struct hk_cover_order order = {
            .pending = pending, .queue = &queues[0], .cmd_index = 0,
         };
         CHECK(!hk_cover_evaluate_ordered(&draw, order));
         const uint64_t pt = iter + 1;
         hk_cover_finish_copies(pending, claimed, true, pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
         /* Superseded shadow was unlinked immediately during claim. */
         CHECK(dst_mem.cover_shadows && !dst_mem.cover_shadows->next);
         /* Host-visible destination must never fall through to stale copy_map
          * on a subsequent submission without a fresh ordered copy. */
         if (!is_private) {
            uint32_t avail = 0;
            struct hk_cover_shadow *mapped = NULL;
            CHECK(!hk_cover_map(draw.vertex, &avail,
                                (struct hk_cover_order){.queue = &queues[0]},
                                &mapped) && !mapped);
         }
      }
      /* Non-staging partial overwrite behavior:
       * - On private memory, the live 72 B shadow remains in cover_shadows and
       *   rejects a partial 4 B update as "overlap", poisoning the range.
       * - On host-visible memory, a retired transient shadow was reclaimed into
       *   cover_retired_ranges, so a fresh 4 B update at offset 0 still fails
       *   closed for the 72 B draw; an in-flight 72 B shadow rejects a partial
       *   4 B update as "overlap" and poisons the range. */
      if (!is_staging) {
         if (!is_private) {
            hk_cover_note_update(cmd, &dst, 0, 4, src_bytes);
            struct hk_cover_shadow *pending = NULL, *claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed,
                                    &queues[0]);
            struct hk_cover_order order = {
               .pending = pending, .queue = &queues[0], .cmd_index = 0,
            };
            CHECK(hk_cover_evaluate_ordered(&draw, order) != NULL);
            hk_cover_finish_copies(pending, claimed, true, 301);
            hk_queue_note_signalled(&queues[0], 301);
            hk_cover_clear_cmd_copies(cmd);
            /* Record an in-flight 72 B copy (not yet retired). */
            hk_cover_note_copy(cmd, &src, &dst, &region);
         }
         hk_cover_note_update(cmd, &dst, 4, 4, src_bytes);
         CHECK(hk_cover_input_miss(draw.vertex) != NULL);
         hk_cover_clear_cmd_copies(cmd);
      }
      while (dst_mem.cover_shadows) {
         struct hk_cover_shadow *s = dst_mem.cover_shadows;
         dst_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dst_mem.cover_retired_ranges);
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
      queues[0].drm.signalled_value = 0;
   }

   /* 2. Ring buffer of 200 distinct 72 B host-visible transient copies:
    * retired shadows coalesce into one cover_retired_ranges interval and never
    * fall through to CPU copy_map after reclamation. */
   {
      const unsigned slots = 200;
      const uint64_t ring_bytes = (uint64_t)slots * sizeof(quad72);
      uint8_t *src_bytes = calloc(1, sizeof(quad72));
      uint8_t *dst_bytes = calloc(1, ring_bytes);
      CHECK(src_bytes && dst_bytes);
      memcpy(src_bytes, quad72, sizeof(quad72));
      for (unsigned i = 0; i < slots; ++i)
         memcpy(dst_bytes + i * sizeof(quad72), quad72, sizeof(quad72));

      struct hk_device_memory src_mem = {
         .vk.size = sizeof(quad72), .cover_size = sizeof(quad72),
         .copy_map = src_bytes,
      };
      struct hk_device_memory dst_mem = {
         .vk.size = ring_bytes, .cover_size = ring_bytes,
         .cover_private = false, .cover_mapped = true, .copy_map = dst_bytes,
         .cover_notes = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = sizeof(quad72), .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.size = ring_bytes, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      for (unsigned i = 0; i < slots + 16; ++i) {
         const uint64_t off = (i % slots) * sizeof(quad72);
         const VkBufferCopy2 r = {.dstOffset = off, .size = sizeof(quad72)};
         hk_cover_note_copy(cmd, &src, &dst, &r);
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         CHECK(pending);
         struct hk_cover_draw draw = {
            .vertex = {&dst_mem, off, sizeof(quad72)}, .stride = 12, .width = 12,
            .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 6,
            .shape = HK_VS_COVER_QUAD6_LIST, .copy_count = 1,
            .program.output = {0, 1, 2, 3},
         };
         struct hk_cover_order order = {
            .pending = pending, .queue = &queues[0], .cmd_index = 0,
         };
         CHECK(!hk_cover_evaluate_ordered(&draw, order));
         const uint64_t pt = i + 1;
         hk_cover_finish_copies(pending, claimed, true, pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }
      /* Every previous retired transient shadow was reclaimed, leaving only
       * the latest shadow and one coalesced retired range. */
      CHECK(dst_mem.cover_shadows && !dst_mem.cover_shadows->next);
      CHECK(dst_mem.cover_retired_ranges.size == sizeof(uint64_t) * 2);
      uint32_t avail = 0;
      struct hk_cover_shadow *mapped = NULL;
      struct hk_cover_input reclaimed_slot = {&dst_mem, 0, sizeof(quad72)};
      CHECK(!hk_cover_map(reclaimed_slot, &avail,
                          (struct hk_cover_order){.queue = &queues[0]},
                          &mapped) && !mapped);
      while (dst_mem.cover_shadows) {
         struct hk_cover_shadow *s = dst_mem.cover_shadows;
         dst_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dst_mem.cover_retired_ranges);
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      free(src_bytes);
      free(dst_bytes);
      CHECK(!dev->cover_shadow_bytes);
      queues[0].drm.signalled_value = 0;
   }

   /* 3. Device-wide 256 KiB small-copy reserve: medium (> 256 B) uploads stop
    * at HK_COVER_DEVICE_BUDGET - 256 KiB while 72 B quad VB copies still fit. */
   {
      uint8_t src_bytes[1024] = {0};
      memcpy(src_bytes, quad72, sizeof(quad72));
      struct hk_device_memory src_mem = {
         .vk.size = sizeof(src_bytes), .cover_size = sizeof(src_bytes),
         .copy_map = src_bytes,
      };
      struct hk_device_memory dst_mem = {
         .vk.size = 4096, .cover_size = 4096, .cover_private = true,
         .cover_notes = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = sizeof(src_bytes), .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.size = 4096, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };
      const uint32_t synthetic_used = HK_COVER_DEVICE_BUDGET - 256 * 1024;
      dev->cover_shadow_bytes = synthetic_used;
      const VkBufferCopy2 medium = {.dstOffset = 512, .size = 512};
      hk_cover_note_copy(cmd, &src, &dst, &medium);
      struct hk_cover_copy_note note = hk_cover_copy_detail(&dst_mem, 512, 512);
      CHECK(note.reason && !strcmp(note.reason, "device_budget"));
      const VkBufferCopy2 small = {.dstOffset = 0, .size = sizeof(quad72)};
      hk_cover_note_copy(cmd, &src, &dst, &small);
      CHECK(!hk_cover_range_miss(&dst_mem, 0, sizeof(quad72)));
      CHECK(dst_mem.cover_shadows && dst_mem.cover_shadows->size == sizeof(quad72));
      hk_cover_clear_cmd_copies(cmd);
      while (dst_mem.cover_shadows) {
         struct hk_cover_shadow *s = dst_mem.cover_shadows;
         dst_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      CHECK(dev->cover_shadow_bytes == synthetic_used);
      dev->cover_shadow_bytes = 0;
      util_dynarray_fini(&dst_mem.cover_retired_ranges);
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
   }

   /* 4. Unsubmitted CB teardown both BEFORE and AFTER freeing dst memory:
    * abandoned unclaimed shadows are reclaimed cleanly with zero UAF/leaks. */
   {
      uint8_t src_bytes[128] = {0};
      memcpy(src_bytes, quad72, sizeof(quad72));
      struct hk_device_memory src_mem = {
         .vk.size = sizeof(src_bytes), .cover_size = sizeof(src_bytes),
         .copy_map = src_bytes,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = sizeof(src_bytes), .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      /* 4a: reset CB before freeing memory, then confirm reclaim on reserve. */
      struct hk_device_memory *dst_mem = calloc(1, sizeof(*dst_mem));
      CHECK(dst_mem);
      dst_mem->vk.size = dst_mem->cover_size = 64 * 1024;
      dst_mem->cover_private = true;
      simple_mtx_init(&dst_mem->shader_reach.lock, mtx_plain);
      struct hk_buffer dst = {
         .vk.size = 64 * 1024, .va_bind_mem = dst_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      for (unsigned i = 0; i < 200; ++i) {
         const VkBufferCopy2 r = {.dstOffset = i * 128, .size = sizeof(quad72)};
         hk_cover_note_copy(cmd, &src, &dst, &r);
      }
      hk_cover_clear_cmd_copies(cmd);
      const VkBufferCopy2 fresh = {.dstOffset = 0, .size = sizeof(quad72)};
      hk_cover_note_copy(cmd, &src, &dst, &fresh);
      /* All 200 abandoned shadows were reclaimed before adding fresh. */
      CHECK(dst_mem->cover_shadows && !dst_mem->cover_shadows->next);

      /* 4b: free destination memory FIRST, then clear cmd->cover_copies. */
      while (dst_mem->cover_shadows) {
         struct hk_cover_shadow *s = dst_mem->cover_shadows;
         dst_mem->cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dst_mem->cover_retired_ranges);
      util_dynarray_fini(&dst_mem->cover_writes);
      simple_mtx_destroy(&dst_mem->shader_reach.lock);
      free(dst_mem);
      CHECK(dev->cover_shadow_bytes > 0);
      hk_cover_clear_cmd_copies(cmd);
      CHECK(!dev->cover_shadow_bytes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
   }

   /* 5. Replay detection AFTER a shadow was superseded and unlinked from
    * mem->cover_shadows, plus 6. Hardware-retired cross-queue handoff vs
    * in-flight cross-queue fail-closed rejection. */
   {
      uint8_t src_bytes[128] = {0};
      memcpy(src_bytes, quad72, sizeof(quad72));
      struct hk_device_memory src_mem = {
         .vk.size = sizeof(src_bytes), .cover_size = sizeof(src_bytes),
         .copy_map = src_bytes,
      };
      struct hk_device_memory dst_mem = {
         .vk.size = 4096, .cover_size = 4096, .cover_private = true,
         .cover_notes = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = sizeof(src_bytes), .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.size = 4096, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      const VkBufferCopy2 r0 = {.dstOffset = 0, .size = sizeof(quad72)};
      /* Submit cmd on q0, then supersede with other_cmd on q0 (unlinks cmd's
       * shadow), then replay cmd: must still detect replay and poison [0,72). */
      hk_cover_note_copy(cmd, &src, &dst, &r0);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, 1);
      hk_cover_note_copy(other_cmd, &src, &dst, &r0);
      pending = claimed = NULL;
      hk_cover_prepare_copies(other_cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, 2);
      CHECK(dst_mem.cover_shadows && !dst_mem.cover_shadows->next);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      CHECK(!pending && !claimed && hk_cover_range_miss(&dst_mem, 0, sizeof(quad72)));
      hk_cover_clear_cmd_copies(cmd);
      hk_cover_clear_cmd_copies(other_cmd);

      /* Cross-queue test on disjoint offset 256: q0 writes twice so the shadow
       * is rewritten; q1 cannot read or overwrite while pt=10 is in flight,
       * succeeds once q0 signals 10, and q0 fails closed while q1's pt=20 is
       * still in flight. */
      const VkBufferCopy2 r1 = {.dstOffset = 256, .size = sizeof(quad72)};
      struct hk_cover_input vb1 = {&dst_mem, 256, sizeof(quad72)};
      for (unsigned k = 0; k < 2; ++k) {
         hk_cover_note_copy(cmd, &src, &dst, &r1);
         pending = claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         hk_cover_finish_copies(pending, claimed, true, k == 0 ? 5 : 10);
         hk_cover_clear_cmd_copies(cmd);
      }
      hk_queue_note_signalled(&queues[0], 9);
      uint32_t avail = 0;
      struct hk_cover_shadow *mapped = NULL;
      CHECK(!hk_cover_map(vb1, &avail,
                          (struct hk_cover_order){.queue = &queues[1]},
                          &mapped) && !mapped);
      hk_queue_note_signalled(&queues[0], 10);
      const uint8_t *bytes = hk_cover_map(
         vb1, &avail, (struct hk_cover_order){.queue = &queues[1]}, &mapped);
      CHECK(bytes && mapped && avail == sizeof(quad72) &&
            !memcmp(bytes, quad72, sizeof(quad72)));
      hk_cover_shadow_unref(mapped);
      mapped = NULL;

      /* Retired q0 shadow allows q1 overwrite without cross_queue poison. */
      hk_cover_note_copy(cmd, &src, &dst, &r1);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[1]);
      CHECK(pending && !hk_cover_range_miss(&dst_mem, 256, sizeof(quad72)));
      hk_cover_finish_copies(pending, claimed, true, 20);
      hk_cover_clear_cmd_copies(cmd);

      /* While q1's point 20 is NOT retired (signalled=19), q0 overwrite MUST
       * fail closed with cross_queue and poison [256, 328). */
      hk_queue_note_signalled(&queues[1], 19);
      hk_cover_note_copy(cmd, &src, &dst, &r1);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      CHECK(!pending && hk_cover_range_miss(&dst_mem, 256, sizeof(quad72)));
      struct hk_cover_copy_note note =
         hk_cover_copy_detail(&dst_mem, 256, sizeof(quad72));
      CHECK(note.reason && !strcmp(note.reason, "cross_queue"));
      hk_cover_finish_copies(pending, claimed, true, 21);
      hk_cover_clear_cmd_copies(cmd);

      while (dst_mem.cover_shadows) {
         struct hk_cover_shadow *s = dst_mem.cover_shadows;
         dst_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dst_mem.cover_retired_ranges);
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
      queues[0].drm.signalled_value = 0;
      queues[1].drm.signalled_value = 0;
   }

   /* 7. Private over-capacity eviction prefers unused retired shadows and
    * preserves a static 72 B quad VB actively used for draw coverage. */
   {
      const uint64_t slab_bytes = (uint64_t)(HK_COVER_SMALL_SHADOW_MAX + 64) * 128;
      uint8_t src_bytes[128] = {0};
      memcpy(src_bytes, quad72, sizeof(quad72));
      struct hk_device_memory src_mem = {
         .vk.size = sizeof(src_bytes), .cover_size = sizeof(src_bytes),
         .copy_map = src_bytes,
      };
      struct hk_device_memory dst_mem = {
         .vk.size = slab_bytes, .cover_size = slab_bytes, .cover_private = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = sizeof(src_bytes), .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.size = slab_bytes, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };
      const VkBufferCopy2 static_quad = {.dstOffset = 0, .size = sizeof(quad72)};
      hk_cover_note_copy(cmd, &src, &dst, &static_quad);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, 1);
      hk_queue_note_signalled(&queues[0], 1);
      hk_cover_clear_cmd_copies(cmd);

      struct hk_cover_draw draw = {
         .vertex = {&dst_mem, 0, sizeof(quad72)}, .stride = 12, .width = 12,
         .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 6,
         .shape = HK_VS_COVER_QUAD6_LIST, .program.output = {0, 1, 2, 3},
      };
      /* Marks the static quad shadow as used_by_cover. */
      CHECK(!hk_cover_evaluate(&draw));

      for (unsigned i = 1; i <= HK_COVER_SMALL_SHADOW_MAX + 32; ++i) {
         const VkBufferCopy2 r = {.dstOffset = (uint64_t)i * 128,
                                  .size = sizeof(quad72)};
         hk_cover_note_copy(cmd, &src, &dst, &r);
         pending = claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         CHECK(pending);
         const uint64_t pt = i + 1;
         hk_cover_finish_copies(pending, claimed, true, pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }
      /* The actively used quad VB at offset 0 survived over-capacity eviction. */
      CHECK(!hk_cover_evaluate(&draw));
      CHECK(dst_mem.cover_retired_ranges.size > 0);

      while (dst_mem.cover_shadows) {
         struct hk_cover_shadow *s = dst_mem.cover_shadows;
         dst_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dst_mem.cover_retired_ranges);
      util_dynarray_fini(&dst_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&dst_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
      queues[0].drm.signalled_value = 0;
   }

   /* 8. Retained command buffers (shadow refs > 1) must not bypass the 8 MiB
    * device budget, starve the small-copy reserve, or get drained from
    * cover_shadows while freeing nothing. */
   {
      const uint32_t copy_size = 128 * 1024;
      const uint32_t charge = HK_COVER_SHADOW_OVERHEAD + copy_size;
      const uint32_t large_limit = HK_COVER_DEVICE_BUDGET - 512 * 1024;
      uint8_t *src_bytes = calloc(1, copy_size);
      uint8_t other_hv_bytes[256] = {0};
      CHECK(src_bytes);
      memcpy(src_bytes, quad72, sizeof(quad72));

      struct hk_device_memory src_mem = {
         .vk.size = copy_size, .cover_size = copy_size, .copy_map = src_bytes,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = copy_size, .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      /* 8a: 80 disjoint 128 KiB uploads into one private allocation with every
       * recording CB retained (refs == 2). Must stay within budget, leave the
       * retained shadows intact, and keep small copies into other memory alive. */
      {
         const unsigned num_uploads = 80;
         const uint64_t slab_bytes = (uint64_t)num_uploads * copy_size;
         struct hk_cmd_buffer *kept_cmds =
            calloc(num_uploads, sizeof(*kept_cmds));
         CHECK(kept_cmds);
         struct hk_device_memory dst_mem = {
            .vk.size = slab_bytes, .cover_size = slab_bytes,
            .cover_private = true, .cover_notes = true,
         };
         struct hk_device_memory other_mem = {
            .vk.size = sizeof(other_hv_bytes),
            .cover_size = sizeof(other_hv_bytes),
            .cover_private = false, .cover_mapped = true,
            .copy_map = other_hv_bytes, .cover_notes = true,
         };
         simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
         simple_mtx_init(&other_mem.shader_reach.lock, mtx_plain);
         struct hk_buffer dst = {
            .vk.size = slab_bytes, .va_bind_mem = &dst_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };
         struct hk_buffer other_dst = {
            .vk.size = sizeof(other_hv_bytes), .va_bind_mem = &other_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };

         unsigned accepted = 0;
         uint32_t peak_bytes = 0;
         for (unsigned i = 0; i < num_uploads; ++i) {
            kept_cmds[i].vk.base.device = cmd->vk.base.device;
            const VkBufferCopy2 r = {
               .dstOffset = (uint64_t)i * copy_size, .size = copy_size,
            };
            hk_cover_note_copy(&kept_cmds[i], &src, &dst, &r);
            peak_bytes = MAX2(peak_bytes, dev->cover_shadow_bytes);
            CHECK(dev->cover_shadow_bytes <= large_limit);
            if (kept_cmds[i].cover_copies.size) {
               accepted++;
               struct hk_cover_shadow *pending = NULL, *claimed = NULL;
               hk_cover_prepare_copies(&kept_cmds[i], 0, true, &pending,
                                       &claimed, &queues[0]);
               CHECK(pending && claimed);
               const uint64_t pt = i + 1;
               hk_cover_finish_copies(pending, claimed, true, pt);
               hk_queue_note_signalled(&queues[0], pt);
            }
         }
         CHECK(accepted == HK_COVER_SHADOW_BUDGET / copy_size);
         CHECK(peak_bytes == accepted * charge);
         CHECK(!dst_mem.cover_retired_ranges.size);
         unsigned live = 0;
         for (struct hk_cover_shadow *s = dst_mem.cover_shadows; s; s = s->next)
            live++;
         CHECK(live == accepted);

         /* Small 72 B quad VB copy into a separate host-visible allocation must
          * still succeed cleanly. */
         const VkBufferCopy2 small_r = {.dstOffset = 0, .size = sizeof(quad72)};
         hk_cover_note_copy(cmd, &src, &other_dst, &small_r);
         CHECK(!hk_cover_range_miss(&other_mem, 0, sizeof(quad72)));
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         CHECK(pending && claimed);
         struct hk_cover_draw small_draw = {
            .vertex = {&other_mem, 0, sizeof(quad72)}, .stride = 12,
            .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
            .count = 6, .shape = HK_VS_COVER_QUAD6_LIST, .copy_count = 1,
            .program.output = {0, 1, 2, 3},
         };
         struct hk_cover_order order = {
            .pending = pending, .queue = &queues[0], .cmd_index = 0,
         };
         CHECK(!hk_cover_evaluate_ordered(&small_draw, order));
         hk_cover_finish_copies(pending, claimed, true, num_uploads + 1);
         hk_queue_note_signalled(&queues[0], num_uploads + 1);
         hk_cover_clear_cmd_copies(cmd);

         for (unsigned i = 0; i < num_uploads; ++i) {
            hk_cover_clear_cmd_copies(&kept_cmds[i]);
            util_dynarray_fini(&kept_cmds[i].cover_copies);
         }
         free(kept_cmds);
         while (dst_mem.cover_shadows) {
            struct hk_cover_shadow *s = dst_mem.cover_shadows;
            dst_mem.cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         while (other_mem.cover_shadows) {
            struct hk_cover_shadow *s = other_mem.cover_shadows;
            other_mem.cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&dst_mem.cover_retired_ranges);
         util_dynarray_fini(&dst_mem.cover_writes);
         util_dynarray_fini(&other_mem.cover_retired_ranges);
         util_dynarray_fini(&other_mem.cover_writes);
         simple_mtx_destroy(&dst_mem.shader_reach.lock);
         simple_mtx_destroy(&other_mem.shader_reach.lock);
         CHECK(!dev->cover_shadow_bytes);
         queues[0].drm.signalled_value = 0;
      }

      /* 8b: Saturate the 8 MiB device-wide budget across separate private
       * allocations, with the final 128 KiB shadow alone on target_mem and
       * retained by other_cmd (refs == 2, so per-memory budget is not hit and
       * device-budget eviction runs directly). */
      {
         const unsigned fill_count = large_limit / charge;
         CHECK(fill_count >= 2);
         const unsigned filler_count = fill_count - 1;
         const unsigned filler_mems = (filler_count + 1) / 2;
         struct hk_device_memory *fill_mem =
            calloc(filler_mems, sizeof(*fill_mem));
         struct hk_buffer *fill_buf = calloc(filler_mems, sizeof(*fill_buf));
         CHECK(fill_mem && fill_buf);
         for (unsigned m = 0; m < filler_mems; ++m) {
            fill_mem[m].vk.size = fill_mem[m].cover_size = 2 * copy_size;
            fill_mem[m].cover_private = true;
            simple_mtx_init(&fill_mem[m].shader_reach.lock, mtx_plain);
            fill_buf[m].vk.size = 2 * copy_size;
            fill_buf[m].va_bind_mem = &fill_mem[m];
            fill_buf[m].va_bind_tracked = true;
            fill_buf[m].vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
         }
         uint64_t pt = 0;
         for (unsigned i = 0; i < filler_count; ++i) {
            const VkBufferCopy2 r = {
               .dstOffset = (uint64_t)(i & 1) * copy_size, .size = copy_size,
            };
            hk_cover_note_copy(cmd, &src, &fill_buf[i / 2], &r);
            CHECK(cmd->cover_copies.size);
            struct hk_cover_shadow *pending = NULL, *claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed,
                                    &queues[0]);
            CHECK(pending && claimed);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }

         const uint64_t target_size = 16 * (uint64_t)copy_size;
         struct hk_device_memory target_mem = {
            .vk.size = target_size, .cover_size = target_size,
            .cover_private = true, .cover_notes = true,
         };
         struct hk_device_memory other_mem = {
            .vk.size = sizeof(other_hv_bytes),
            .cover_size = sizeof(other_hv_bytes),
            .cover_private = false, .cover_mapped = true,
            .copy_map = other_hv_bytes, .cover_notes = true,
         };
         simple_mtx_init(&target_mem.shader_reach.lock, mtx_plain);
         simple_mtx_init(&other_mem.shader_reach.lock, mtx_plain);
         struct hk_buffer target_dst = {
            .vk.size = target_size, .va_bind_mem = &target_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };
         struct hk_buffer other_dst = {
            .vk.size = sizeof(other_hv_bytes), .va_bind_mem = &other_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };

         /* Place the final 128 KiB shadow on target_mem via other_cmd and keep
          * other_cmd alive so refs == 2 (list + CB). */
         const VkBufferCopy2 r0 = {.dstOffset = 0, .size = copy_size};
         hk_cover_note_copy(other_cmd, &src, &target_dst, &r0);
         CHECK(other_cmd->cover_copies.size);
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(other_cmd, 0, true, &pending, &claimed,
                                 &queues[0]);
         CHECK(pending && claimed);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         CHECK(dev->cover_shadow_bytes == fill_count * charge);
         CHECK(dev->cover_shadow_bytes > large_limit - charge);
         struct hk_cover_shadow *retained = target_mem.cover_shadows;
         CHECK(retained && !retained->next && p_atomic_read(&retained->refs) == 2);

         /* Repeated 128 KiB copies into target_mem at the device-budget limit
          * MUST be refused with "device_budget", MUST NOT grow cover_shadow_bytes
          * past the limit, and MUST NOT evict the retained shadow. */
         for (unsigned k = 1; k <= 10; ++k) {
            const VkBufferCopy2 rk = {
               .dstOffset = (uint64_t)k * copy_size, .size = copy_size,
            };
            hk_cover_note_copy(cmd, &src, &target_dst, &rk);
            CHECK(!cmd->cover_copies.size);
            CHECK(dev->cover_shadow_bytes == fill_count * charge);
            CHECK(dev->cover_shadow_bytes <= large_limit);
            struct hk_cover_copy_note note =
               hk_cover_copy_detail(&target_mem, rk.dstOffset, copy_size);
            CHECK(note.reason && !strcmp(note.reason, "device_budget"));
            CHECK(target_mem.cover_shadows == retained && !retained->next);
            CHECK(!target_mem.cover_retired_ranges.size);
         }

         /* Small-copy reserve must remain intact for 72 B copies into another
          * allocation even at the large-copy device budget ceiling. */
         const VkBufferCopy2 small_r = {.dstOffset = 0, .size = sizeof(quad72)};
         hk_cover_note_copy(cmd, &src, &other_dst, &small_r);
         CHECK(cmd->cover_copies.size);
         CHECK(!hk_cover_range_miss(&other_mem, 0, sizeof(quad72)));
         pending = claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         CHECK(pending && claimed);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
         while (other_mem.cover_shadows) {
            struct hk_cover_shadow *s = other_mem.cover_shadows;
            other_mem.cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         CHECK(dev->cover_shadow_bytes == fill_count * charge);

         /* Release the recording CB (refs 2 -> 1), then hold an active copy-src
          * reader ref (refs 1 -> 2 without marking used_by_cover): a 128 KiB
          * copy must still refuse without evicting the active shadow. */
         hk_cover_clear_cmd_copies(other_cmd);
         CHECK(target_mem.cover_shadows == retained &&
               p_atomic_read(&retained->refs) == 1);
         uint32_t avail = 0;
         struct hk_cover_shadow *reader_ref = NULL;
         const uint8_t *mapped = hk_cover_resolve_ref(
            (struct hk_cover_input){&target_mem, 0, sizeof(quad72)}, &avail,
            (struct hk_cover_order){.queue = &queues[0]}, NULL, true,
            &reader_ref);
         CHECK(mapped && reader_ref == retained && avail == sizeof(quad72) &&
               !memcmp(mapped, quad72, sizeof(quad72)));
         CHECK(p_atomic_read(&retained->refs) == 2);

         const VkBufferCopy2 r_reader = {
            .dstOffset = 11 * (uint64_t)copy_size, .size = copy_size,
         };
         hk_cover_note_copy(cmd, &src, &target_dst, &r_reader);
         CHECK(!cmd->cover_copies.size);
         CHECK(dev->cover_shadow_bytes == fill_count * charge);
         CHECK(target_mem.cover_shadows == retained && !retained->next);
         hk_cover_shadow_unref(reader_ref);
         CHECK(p_atomic_read(&retained->refs) == 1);

         /* Once the sole remaining ref is target_mem.cover_shadows, a fresh
          * 128 KiB copy evicts the retired shadow, frees its bytes immediately,
          * and succeeds without exceeding the budget. Because src begins with
          * quad72, eviction salvages the canonical 72 B quad within budget
          * slack while retiring the 128 KiB parent shadow. */
         const uint64_t fresh_off = 12 * (uint64_t)copy_size;
         const VkBufferCopy2 r_fresh = {
            .dstOffset = fresh_off, .size = copy_size,
         };
         hk_cover_note_copy(cmd, &src, &target_dst, &r_fresh);
         CHECK(cmd->cover_copies.size);
         CHECK(!hk_cover_range_miss(&target_mem, fresh_off, copy_size));
         CHECK(target_mem.cover_shadows &&
               target_mem.cover_shadows->offset == fresh_off &&
               target_mem.cover_shadows->size == copy_size);
         if (target_mem.cover_shadows->next) {
            struct hk_cover_shadow *sq = target_mem.cover_shadows->next;
            CHECK(sq->offset == 0 && sq->size == sizeof(quad72) &&
                  sq->quad_candidate && !sq->next);
            CHECK(dev->cover_shadow_bytes ==
                  fill_count * charge + HK_COVER_SHADOW_OVERHEAD +
                     sizeof(quad72));
         } else {
            CHECK(dev->cover_shadow_bytes == fill_count * charge);
         }
         CHECK(target_mem.cover_retired_ranges.size > 0);
         CHECK(dev->cover_shadow_bytes <= large_limit);
         hk_cover_clear_cmd_copies(cmd);

         while (target_mem.cover_shadows) {
            struct hk_cover_shadow *s = target_mem.cover_shadows;
            target_mem.cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         for (unsigned m = 0; m < filler_mems; ++m) {
            while (fill_mem[m].cover_shadows) {
               struct hk_cover_shadow *s = fill_mem[m].cover_shadows;
               fill_mem[m].cover_shadows = s->next;
               hk_cover_shadow_unref(s);
            }
            util_dynarray_fini(&fill_mem[m].cover_retired_ranges);
            util_dynarray_fini(&fill_mem[m].cover_writes);
            simple_mtx_destroy(&fill_mem[m].shader_reach.lock);
         }
         free(fill_mem);
         free(fill_buf);
         util_dynarray_fini(&target_mem.cover_retired_ranges);
         util_dynarray_fini(&target_mem.cover_writes);
         util_dynarray_fini(&other_mem.cover_retired_ranges);
         util_dynarray_fini(&other_mem.cover_writes);
         simple_mtx_destroy(&target_mem.shader_reach.lock);
         simple_mtx_destroy(&other_mem.shader_reach.lock);
         CHECK(!dev->cover_shadow_bytes);
         queues[0].drm.signalled_value = 0;
      }

      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      free(src_bytes);
   }

   /* 9. Retired static 48 B quad preservation under device_budget saturation,
    * MRU/LRU promotion, and retired large-shadow sub-range replacement. */
   {
      const float quad48[4][3] = {
         {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
      };
      CHECK(sizeof(quad48) == 48);
      const uint32_t copy_size = 128 * 1024;
      const uint32_t charge = HK_COVER_SHADOW_OVERHEAD + copy_size;
      const uint32_t large_limit = HK_COVER_DEVICE_BUDGET - 512 * 1024;
      const unsigned fill_count = large_limit / charge;
      const unsigned filler_mems = (fill_count + 1) / 2;
      uint8_t *src_bytes = calloc(1, copy_size);
      CHECK(src_bytes);
      memcpy(src_bytes, quad48, sizeof(quad48));

      struct hk_device_memory src_mem = {
         .vk.size = copy_size, .cover_size = copy_size, .copy_map = src_bytes,
      };
      struct hk_device_memory vb_mem = {
         .vk.size = 32 * 1024 * 1024, .cover_size = 32 * 1024 * 1024,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer src = {
         .vk.size = copy_size, .va_bind_mem = &src_mem,
         .va_bind_tracked = true, .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer vb = {
         .vk.size = 32 * 1024 * 1024, .va_bind_mem = &vb_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      /* 9a: Upload a static 48 B quad at off=24584064 in an earlier submit and
       * retire it (refs == 1, used_by_cover == false). Saturate the global
       * device_budget on separate slabs, then issue large 128 KiB copies into
       * vb_mem itself: must NEVER evict the 48 B quad into retired ranges. */
      const uint64_t quad_off = 24584064;
      uint64_t pt = 0;
      const VkBufferCopy2 r_quad = {.dstOffset = quad_off, .size = sizeof(quad48)};
      hk_cover_note_copy(cmd, &src, &vb, &r_quad);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      CHECK(pending && claimed);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);
      CHECK(vb_mem.cover_shadows && p_atomic_read(&vb_mem.cover_shadows->refs) == 1);

      struct hk_device_memory *fill_mem = calloc(filler_mems, sizeof(*fill_mem));
      struct hk_buffer *fill_buf = calloc(filler_mems, sizeof(*fill_buf));
      CHECK(fill_mem && fill_buf);
      for (unsigned m = 0; m < filler_mems; ++m) {
         fill_mem[m].vk.size = fill_mem[m].cover_size = 2 * copy_size;
         fill_mem[m].cover_private = true;
         simple_mtx_init(&fill_mem[m].shader_reach.lock, mtx_plain);
         fill_buf[m].vk.size = 2 * copy_size;
         fill_buf[m].va_bind_mem = &fill_mem[m];
         fill_buf[m].va_bind_tracked = true;
         fill_buf[m].vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      }
      for (unsigned i = 0; i < fill_count; ++i) {
         const VkBufferCopy2 r = {
            .dstOffset = (uint64_t)(i & 1) * copy_size, .size = copy_size,
         };
         hk_cover_note_copy(cmd, &src, &fill_buf[i / 2], &r);
         if (cmd->cover_copies.size) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      const VkBufferCopy2 r_large = {.dstOffset = 0, .size = copy_size};
      hk_cover_note_copy(cmd, &src, &vb, &r_large);
      CHECK(!cmd->cover_copies.size);
      CHECK(!vb_mem.cover_retired_ranges.size);

      /* Draw consuming the retired 48 B quad must resolve cleanly (no retired
       * miss) and promote it to MRU head. */
      struct hk_cover_detail detail = {0};
      struct hk_cover_draw quad_draw = {
         .vertex = {&vb_mem, quad_off, sizeof(quad48)}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      CHECK(!hk_cover_evaluate_ordered(
         &quad_draw,
         (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      /* 9b: Free filler slabs, upload a retired large shadow covering [262144,
       * 262144+8192) (disjoint from the device_budget-rejected [0, 128 KiB)
       * range), then upload a 48 B quad inside [262144, 262144+48): must
       * cleanly retire the old large shadow rather than rejecting overlap. */
      for (unsigned m = 0; m < filler_mems; ++m) {
         while (fill_mem[m].cover_shadows) {
            struct hk_cover_shadow *s = fill_mem[m].cover_shadows;
            fill_mem[m].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&fill_mem[m].cover_retired_ranges);
         util_dynarray_fini(&fill_mem[m].cover_writes);
         simple_mtx_destroy(&fill_mem[m].shader_reach.lock);
      }
      free(fill_mem);
      free(fill_buf);

      const VkBufferCopy2 r_pool = {.dstOffset = 262144, .size = 8192};
      hk_cover_note_copy(cmd, &src, &vb, &r_pool);
      CHECK(cmd->cover_copies.size);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      const VkBufferCopy2 r_sub = {.dstOffset = 262144, .size = sizeof(quad48)};
      hk_cover_note_copy(cmd, &src, &vb, &r_sub);
      CHECK(cmd->cover_copies.size);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);
      struct hk_cover_draw sub_draw = quad_draw;
      sub_draw.vertex.offset = 262144;
      CHECK(!hk_cover_evaluate_ordered(
         &sub_draw, (struct hk_cover_order){.queue = &queues[0]}));

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      util_dynarray_fini(&src_mem.cover_retired_ranges);
      util_dynarray_fini(&src_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      simple_mtx_destroy(&src_mem.shader_reach.lock);
      free(src_bytes);
      CHECK(!dev->cover_shadow_bytes);
      queues[0].drm.signalled_value = 0;
   }

   hk_cover_clear_cmd_copies(cmd);
   util_dynarray_fini(&cmd->cover_copies);
   util_dynarray_fini(&other_cmd->cover_copies);
   free(other_cmd);
   free(queues);
}

/* Cross-queue semaphore-ordered shadow visibility, ordered cross-queue copy
 * handoff, no_static_copy sub-reason diagnostics, and sub-allocated VB/IB slab
 * offset slicing (8192x8192 z16 cover_miss=no_static_copy). */
static void
check_cover_cross_queue_waits_and_suballoc(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   CHECK(!dev->cover_shadow_bytes);

   /* 48-byte 4-vertex fullscreen strip quad (vec3 position, stride 12). */
   const float full_quad48[4][3] = {
      {-1.0f, -1.0f, 0.5f},
      { 1.0f, -1.0f, 0.5f},
      {-1.0f,  1.0f, 0.5f},
      { 1.0f,  1.0f, 0.5f},
   };
   const float half_quad48[4][3] = {
      {-1.0f, -1.0f, 0.5f},
      { 0.0f, -1.0f, 0.5f},
      {-1.0f,  1.0f, 0.5f},
      { 0.0f,  1.0f, 0.5f},
   };
   const uint16_t ib_data[6] = {0, 0, 6, 7, 8, 9};
   CHECK(sizeof(full_quad48) == 48);

   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(queues);

   uint8_t src_bytes[256] = {0};
   memcpy(src_bytes + 0, full_quad48, sizeof(full_quad48));
   memcpy(src_bytes + 64, half_quad48, sizeof(half_quad48));
   memcpy(src_bytes + 128, ib_data, sizeof(ib_data));

   struct hk_device_memory src_mem = {
      .vk.size = sizeof(src_bytes),
      .cover_size = sizeof(src_bytes),
      .copy_map = src_bytes,
   };
   struct hk_device_memory dst_mem = {
      .vk.size = 65536,
      .cover_size = 65536,
      .cover_private = true,
      .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);

   struct hk_buffer src = {
      .vk.size = sizeof(src_bytes),
      .va_bind_mem = &src_mem,
      .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   struct hk_buffer dst = {
      .vk.size = 65536,
      .va_bind_mem = &dst_mem,
      .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };

   /* Poison unrelated slab head [0, 64) to prove sub-allocated offset slicing
    * at 1024 / 3072 / 4092 ignores disjoint slab ranges. */
   hk_cover_note_range(&dst_mem, 0, 64, HK_COVER_WRITE_STORAGE);

   /* 1. Upload 48 B quad twice on q0 at sub-allocated offset 3072 so the
    *    shadow is rewritten and unretired (writer_point=20, signalled=19). */
   const VkBufferCopy2 r_vb = {.srcOffset = 0, .dstOffset = 3072, .size = 48};
   for (unsigned k = 0; k < 2; ++k) {
      hk_cover_note_copy(cmd, &src, &dst, &r_vb);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies_ordered(cmd, 0, true, &pending, &claimed,
                                      &queues[0], NULL);
      CHECK(pending && claimed);
      hk_cover_finish_copies(pending, claimed, true, k == 0 ? 10 : 20);
      hk_cover_clear_cmd_copies(cmd);
   }
   hk_queue_note_signalled(&queues[0], 19);

   struct hk_cover_draw draw = {
      .vertex = {&dst_mem, 0, 65536},
      .stride = 12,
      .width = 12,
      .components = 3,
      .format = VK_FORMAT_R32G32B32_SFLOAT,
      .first = 256, /* 256 * 12 = 3072 */
      .count = 4,
      .shape = HK_VS_COVER_QUAD4_STRIP,
      .program.output = {0, 1, 2, 3},
   };

   /* (a) Cross-queue consumer q1 without waits fails closed with
    *     no_static_copy and reports unretired_cross_queue sub-reason. */
   struct hk_cover_detail detail = {0};
   struct hk_cover_order ord_none = {
      .queue = &queues[1], .detail = &detail,
   };
   const char *miss = hk_cover_evaluate_ordered(&draw, ord_none);
   CHECK(miss && !strcmp(miss, "no_static_copy"));
   CHECK(strstr(detail.text, "reason=unretired_cross_queue") != NULL);

   /* (b) Stale draw_point (19 < 20) still fails closed. */
   struct hk_cover_wait_points waits = {
      .count = 1,
      .entries[0] = {.queue = &queues[0], .draw_point = 19, .copy_point = 20},
   };
   struct hk_cover_order ord_wait = {
      .queue = &queues[1], .waits = &waits,
   };
   CHECK(hk_cover_evaluate_ordered(&draw, ord_wait) != NULL);

   /* (c) Wrong stage mask (copy_point=20, draw_point=0) still fails closed. */
   waits.entries[0].draw_point = 0;
   waits.entries[0].copy_point = 20;
   CHECK(hk_cover_evaluate_ordered(&draw, ord_wait) != NULL);

   /* (d) Sufficient draw_point=20 succeeds while q0 is STILL unretired,
    *     and resolves firstVertex=256 inside the 64 KiB slab cleanly! */
   waits.entries[0].draw_point = 20;
   waits.entries[0].copy_point = 0;
   CHECK(hk_cover_evaluate_ordered(&draw, ord_wait) == NULL);

   /* (e) Non-indexed attribute offset=3072 (first=0) also resolves cleanly. */
   struct hk_cover_draw draw_aoff = draw;
   draw_aoff.first = 0;
   draw_aoff.offset = 3072;
   CHECK(hk_cover_evaluate_ordered(&draw_aoff, ord_wait) == NULL);

   /* (f) Indexed sub-allocated IB (offset 1024, firstIndex=2, vertexOffset=250,
    *     u16 indices {6,7,8,9} -> vertices 256..259 at VB offset 3072). */
   const VkBufferCopy2 r_ib = {
      .srcOffset = 128, .dstOffset = 1024, .size = sizeof(ib_data),
   };
   hk_cover_note_copy(cmd, &src, &dst, &r_ib);
   struct hk_cover_shadow *pending = NULL, *claimed = NULL;
   hk_cover_prepare_copies_ordered(cmd, 0, true, &pending, &claimed,
                                   &queues[0], NULL);
   CHECK(pending && claimed);
   hk_cover_finish_copies(pending, claimed, true, 20);
   hk_cover_clear_cmd_copies(cmd);

   struct hk_cover_draw draw_idx = draw;
   draw_idx.index = (struct hk_cover_input){&dst_mem, 0, 65536};
   draw_idx.index_size = 2;
   draw_idx.first = 1024 / 2 + 2;
   draw_idx.bias = 250;
   CHECK(hk_cover_evaluate_ordered(&draw_idx, ord_wait) == NULL);

   /* (g) Negative partial-coverage check at sub-allocated offset 4092
    *     (firstVertex=341, left half x in [-1, 0]): MUST reject "coverage". */
   const VkBufferCopy2 r_half = {.srcOffset = 64, .dstOffset = 4092, .size = 48};
   hk_cover_note_copy(cmd, &src, &dst, &r_half);
   pending = claimed = NULL;
   hk_cover_prepare_copies_ordered(cmd, 0, true, &pending, &claimed,
                                   &queues[0], NULL);
   CHECK(pending && claimed);
   hk_cover_finish_copies(pending, claimed, true, 20);
   hk_cover_clear_cmd_copies(cmd);

   struct hk_cover_draw draw_half = draw;
   draw_half.first = 341; /* 341 * 12 = 4092 */
   miss = hk_cover_evaluate_ordered(&draw_half, ord_wait);
   CHECK(miss && !strcmp(miss, "coverage"));

   /* 2. Cross-queue ordered copy handoff:
    *    q1 overwrites [3072, 3120) WITH copy_point=20 while q0 is unretired ->
    *    succeeds cleanly without poisoning; then q0 overwrites WITHOUT
    *    copy_point (only draw_point=30!) while q1 is unretired -> fails closed
    *    and poisons "cross_queue". */
   waits.entries[0].draw_point = 0;
   waits.entries[0].copy_point = 20;
   hk_cover_note_copy(cmd, &src, &dst, &r_vb);
   pending = claimed = NULL;
   hk_cover_prepare_copies_ordered(cmd, 0, true, &pending, &claimed,
                                   &queues[1], &waits);
   CHECK(pending && !hk_cover_range_miss(&dst_mem, 3072, 48));
   hk_cover_finish_copies(pending, claimed, true, 30);
   hk_cover_clear_cmd_copies(cmd);
   hk_queue_note_signalled(&queues[1], 29);

   struct hk_cover_wait_points bad_copy_waits = {
      .count = 1,
      .entries[0] = {.queue = &queues[1], .draw_point = 30, .copy_point = 0},
   };
   hk_cover_note_copy(cmd, &src, &dst, &r_vb);
   pending = claimed = NULL;
   hk_cover_prepare_copies_ordered(cmd, 0, true, &pending, &claimed,
                                   &queues[0], &bad_copy_waits);
   CHECK(!pending && hk_cover_range_miss(&dst_mem, 3072, 48));
   struct hk_cover_copy_note note = hk_cover_copy_detail(&dst_mem, 3072, 48);
   CHECK(note.reason && !strcmp(note.reason, "cross_queue"));
   hk_cover_finish_copies(pending, claimed, true, 21);
   hk_cover_clear_cmd_copies(cmd);

   while (dst_mem.cover_shadows) {
      struct hk_cover_shadow *s = dst_mem.cover_shadows;
      dst_mem.cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   util_dynarray_fini(&dst_mem.cover_retired_ranges);
   util_dynarray_fini(&dst_mem.cover_writes);
   util_dynarray_fini(&src_mem.cover_retired_ranges);
   util_dynarray_fini(&src_mem.cover_writes);
   simple_mtx_destroy(&dst_mem.shader_reach.lock);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   util_dynarray_fini(&cmd->cover_copies);
   CHECK(!dev->cover_shadow_bytes);
   free(queues);
}

/* v5 West-Coast-USA-scale cover-shadow retention, quad-priority eviction,
 * cross-slab global device_budget reclaim, embedded large-shadow quad salvage,
 * exact overlap invalidation, and exact retire sub-reason diagnostics. */
static void
check_cover_v5_slab_retention(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   CHECK(!dev->cover_shadow_bytes);

   const float ndc_quad48[4][3] = {
      {-1.0f, -1.0f, 0.5f},
      { 1.0f, -1.0f, 0.5f},
      {-1.0f,  1.0f, 0.5f},
      { 1.0f,  1.0f, 0.5f},
   };
   const float ortho_quad48[4][3] = {
      {   0.0f,    0.0f, 0.5f},
      {8192.0f,    0.0f, 0.5f},
      {   0.0f, 8192.0f, 0.5f},
      {8192.0f, 8192.0f, 0.5f},
   };
   const float junk_mesh48[4][3] = {
      { 0.137f, -2.419f,  5.881f},
      { 1.729f,  0.614f, -3.204f},
      {-4.812f,  3.117f,  0.923f},
      { 2.551f, -1.308f,  7.412f},
   };
   const uint16_t quad_ib12[6] = {0, 1, 2, 2, 1, 3};
   CHECK(sizeof(ndc_quad48) == 48);

   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(queues);
   queues[0].vk.base.device = &dev->vk;
   queues[1].vk.base.device = &dev->vk;

   const uint32_t src_sz = 256 * 1024;
   uint8_t *src_bytes = calloc(1, src_sz);
   CHECK(src_bytes);
   /* Fill entire staging slab with non-quad float32 junk first. */
   for (uint32_t off = 0; off + sizeof(junk_mesh48) <= src_sz;
        off += sizeof(junk_mesh48))
      memcpy(src_bytes + off, junk_mesh48, sizeof(junk_mesh48));
   /* Place canonical payloads at known offsets in src_bytes. */
   const uint32_t SRC_NDC_QUAD = 0;
   const uint32_t SRC_IB12 = 64;
   const uint32_t SRC_JUNK = 128;
   const uint32_t SRC_BATCH_64K = 65536;
   memcpy(src_bytes + SRC_NDC_QUAD, ndc_quad48, sizeof(ndc_quad48));
   memcpy(src_bytes + SRC_IB12, quad_ib12, sizeof(quad_ib12));
   /* Embed two 48 B fullscreen quads inside the 64 KiB batched upload. */
   memcpy(src_bytes + SRC_BATCH_64K + 8064, ndc_quad48, sizeof(ndc_quad48));
   memcpy(src_bytes + SRC_BATCH_64K + 8512, ndc_quad48, sizeof(ndc_quad48));

   struct hk_device_memory src_mem = {
      .vk.size = src_sz, .cover_size = src_sz, .copy_map = src_bytes,
      .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   struct hk_buffer src = {
      .vk.size = src_sz, .va_bind_mem = &src_mem, .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };

   uint64_t pt = 100;

   /* 10a: West-Coast-USA scale >4096 small non-quad uploads into a 32 MiB VMA
    * geometry slab BEFORE the static 48 B quad at off=24584064 or 12 B IB at
    * off=24584192 is ever drawn (used_by_cover == false). Both quad_candidate
    * entries MUST survive while non-quad junk is evicted with exact
    * reason=retired_bo_entries. */
   {
      const uint64_t slab_sz = 32ull * 1024 * 1024;
      const uint64_t quad_off = 24584064;
      const uint64_t ib_off = 24584192;
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      const VkBufferCopy2 r_q = {.srcOffset = SRC_NDC_QUAD, .dstOffset = quad_off, .size = 48};
      const VkBufferCopy2 r_ib = {.srcOffset = SRC_IB12, .dstOffset = ib_off, .size = 12};
      hk_cover_note_copy(cmd, &src, &vb, &r_q);
      hk_cover_note_copy(cmd, &src, &vb, &r_ib);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Verify both shadows were classified as quad_candidate at submit time. */
      unsigned quad_marked = 0;
      for (const struct hk_cover_shadow *s = vb_mem.cover_shadows; s; s = s->next) {
         if (s->quad_candidate)
            quad_marked++;
      }
      CHECK(quad_marked == 2);

      /* Push 4,500 non-quad 48 B mesh chunks (> 2x HK_COVER_SMALL_SHADOW_MAX). */
      const unsigned junk_count = HK_COVER_SMALL_SHADOW_MAX * 2 + 404;
      for (unsigned k = 0; k < junk_count; ++k) {
         const VkBufferCopy2 r_j = {
            .srcOffset = SRC_JUNK,
            .dstOffset = 4096 + (uint64_t)k * 64,
            .size = 48,
         };
         hk_cover_note_copy(cmd, &src, &vb, &r_j);
         if ((k & 63) == 63 || k + 1 == junk_count) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      CHECK(vb_mem.cover_retired_ranges.size > 0);
      CHECK(dev->cover_shadow_bytes <= HK_COVER_DEVICE_BUDGET);

      /* Both unused quad_candidate shadows must still resolve cleanly. */
      struct hk_cover_detail detail = {0};
      struct hk_cover_draw qdraw = {
         .vertex = {&vb_mem, quad_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      struct hk_cover_draw ibdraw = qdraw;
      ibdraw.index = (struct hk_cover_input){&vb_mem, ib_off, 12};
      ibdraw.index_size = 2;
      ibdraw.count = 6;
      ibdraw.shape = HK_VS_COVER_QUAD6_LIST;
      CHECK(!hk_cover_evaluate_ordered(
         &ibdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      /* An evicted junk slot MUST fail closed and report retired_bo_entries. */
      struct hk_cover_draw jdraw = qdraw;
      jdraw.vertex = (struct hk_cover_input){&vb_mem, 4096, 48};
      const char *jmiss = hk_cover_evaluate_ordered(
         &jdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail});
      CHECK(jmiss && !strcmp(jmiss, "no_static_copy"));
      CHECK(strstr(detail.text, "reason=retired_bo_entries") != NULL);
      CHECK(strstr(detail.text, "bo_sz=") != NULL);
      CHECK(strstr(detail.text, "bo_entries=") != NULL);
      CHECK(strstr(detail.text, "dev_bytes=") != NULL);
      CHECK(strstr(detail.text, "mem_flags=") != NULL);

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 10b: Cross-slab global HK_COVER_DEVICE_BUDGET saturation & reclaim:
    * register 30 filler slabs in dev->cover_inputs holding 7.5 MiB of cold
    * retired 128 KiB large shadows + 1 small-junk slab pushing device usage to
    * ~8 MiB, then upload our 48 B quad + 500 small copies into a fresh slab.
    * Cross-slab reclaim MUST evict cold filler large shadows with
    * retired_dev_budget and keep our 48 B quad intact. */
   {
      const unsigned nfill = 30;
      const uint64_t fill_sz = 512 * 1024;
      struct agx_va *fill_vas = calloc(nfill + 2, sizeof(*fill_vas));
      struct agx_bo *fill_bos = calloc(nfill + 2, sizeof(*fill_bos));
      struct hk_device_memory *fill_mems = calloc(nfill + 2, sizeof(*fill_mems));
      struct hk_buffer *fill_bufs = calloc(nfill + 2, sizeof(*fill_bufs));
      CHECK(fill_vas && fill_bos && fill_mems && fill_bufs);

      for (unsigned m = 0; m < nfill + 2; ++m) {
         const uint64_t sz = (m == nfill + 1) ? (32ull * 1024 * 1024) : fill_sz;
         fill_vas[m].addr = 0x100000000ull + (uint64_t)m * 0x04000000ull;
         fill_bos[m].va = &fill_vas[m];
         fill_bos[m].size = sz;
         fill_mems[m] = (struct hk_device_memory){
            .vk.base.device = &dev->vk,
            .vk.size = sz, .bo = &fill_bos[m],
            .cover_size = sz, .cover_private = true, .cover_notes = true,
         };
         simple_mtx_init(&fill_mems[m].shader_reach.lock, mtx_plain);
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_insert(&dev->cover_inputs, &fill_mems[m].cover_node,
                        hk_cover_input_order);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         fill_bufs[m] = (struct hk_buffer){
            .vk.size = sz, .va_bind_mem = &fill_mems[m],
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };
      }

      /* Fill 30 slabs x 2 x 128 KiB = 7.5 MiB of cold retired large shadows. */
      for (unsigned m = 0; m < nfill; ++m) {
         for (unsigned j = 0; j < 2; ++j) {
            const VkBufferCopy2 r = {
               .srcOffset = SRC_JUNK, .dstOffset = (uint64_t)j * (128 * 1024),
               .size = 128 * 1024,
            };
            hk_cover_note_copy(cmd, &src, &fill_bufs[m], &r);
         }
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }
      /* Push near 8 MiB with 1,500 non-quad 256 B shadows on slab nfill. */
      for (unsigned k = 0; k < 1500; ++k) {
         const VkBufferCopy2 r = {
            .srcOffset = SRC_JUNK, .dstOffset = (uint64_t)k * 256, .size = 256,
         };
         hk_cover_note_copy(cmd, &src, &fill_bufs[nfill], &r);
         if ((k & 63) == 63 || k + 1 == 1500) {
            struct hk_cover_shadow *pending = NULL, *claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      CHECK(dev->cover_shadow_bytes > HK_COVER_DEVICE_BUDGET - 512 * 1024);

      /* Now upload our 48 B quad at off=24584064 + 600 small uploads into
       * fresh slab nfill+1. Cross-slab reclaim MUST kick in and keep our quad. */
      struct hk_device_memory *vb_mem = &fill_mems[nfill + 1];
      struct hk_buffer *vb = &fill_bufs[nfill + 1];
      const uint64_t quad_off = 24584064;
      const VkBufferCopy2 r_q = {
         .srcOffset = SRC_NDC_QUAD, .dstOffset = quad_off, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, vb, &r_q);
      CHECK(cmd->cover_copies.size > 0);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      for (unsigned k = 0; k < 600; ++k) {
         const VkBufferCopy2 r = {
            .srcOffset = SRC_JUNK, .dstOffset = 4096 + (uint64_t)k * 256,
            .size = 256,
         };
         hk_cover_note_copy(cmd, &src, vb, &r);
         if ((k & 63) == 63 || k + 1 == 600) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      CHECK(dev->cover_shadow_bytes <= HK_COVER_DEVICE_BUDGET);

      /* Verify at least one filler slab had a cold large shadow globally
       * reclaimed with exact reason=retired_dev_budget. */
      bool found_global_reclaim = false;
      for (unsigned m = 0; m < nfill && !found_global_reclaim; ++m) {
         if (fill_mems[m].cover_retired_ranges.size) {
            struct hk_cover_detail d = {0};
            struct hk_cover_draw fdraw = {
               .vertex = {&fill_mems[m], 0, 48}, .stride = 12,
               .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
               .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
               .program.output = {0, 1, 2, 3},
            };
            const char *fmiss = hk_cover_evaluate_ordered(
               &fdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &d});
            if (fmiss && !strcmp(fmiss, "no_static_copy") &&
                strstr(d.text, "reason=retired_dev_budget"))
               found_global_reclaim = true;
         }
      }
      CHECK(found_global_reclaim);

      /* And our 48 B quad at off=24584064 on vb_mem MUST evaluate cleanly! */
      struct hk_cover_detail detail = {0};
      struct hk_cover_draw qdraw = {
         .vertex = {vb_mem, quad_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      for (unsigned m = 0; m < nfill + 2; ++m) {
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_remove(&dev->cover_inputs, &fill_mems[m].cover_node);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         while (fill_mems[m].cover_shadows) {
            struct hk_cover_shadow *s = fill_mems[m].cover_shadows;
            fill_mems[m].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&fill_mems[m].cover_retired_ranges);
         util_dynarray_fini(&fill_mems[m].cover_writes);
         simple_mtx_destroy(&fill_mems[m].shader_reach.lock);
      }
      free(fill_vas);
      free(fill_bos);
      free(fill_mems);
      free(fill_bufs);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 10c: vkCmdUpdateBuffer inline 48 B NDC + orthographic pixel-space quad
    * classification at record time & survival under >2048 non-quad churn. */
   {
      const uint64_t slab_sz = 1024 * 1024;
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      hk_cover_note_update(cmd, &vb, 0, 48, ndc_quad48);
      CHECK(vb_mem.cover_shadows && vb_mem.cover_shadows->quad_candidate);
      hk_cover_note_update(cmd, &vb, 64, 48, ortho_quad48);
      CHECK(vb_mem.cover_shadows && vb_mem.cover_shadows->quad_candidate);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      for (unsigned k = 0; k < HK_COVER_SMALL_SHADOW_MAX + 512; ++k) {
         hk_cover_note_update(cmd, &vb, 4096 + (uint64_t)k * 64, 48, junk_mesh48);
         if ((k & 63) == 63 || k + 1 == HK_COVER_SMALL_SHADOW_MAX + 512) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      struct hk_cover_draw qdraw = {
         .vertex = {&vb_mem, 0, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0]}));
      /* Ortho quad at offset 64 must also still be resident in cover_shadows. */
      uint32_t avail = 0;
      struct hk_cover_shadow *mapped = NULL;
      const uint8_t *ptr = hk_cover_map(
         (struct hk_cover_input){&vb_mem, 64, 48}, &avail,
         (struct hk_cover_order){.queue = &queues[0]}, &mapped);
      CHECK(ptr && avail == 48 && mapped && mapped->quad_candidate);
      hk_cover_shadow_unref(mapped);

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 10d: Embedded 48 B quads inside a 64 KiB batched VB upload:
    *  - Salvaged on per-slab HK_COVER_SHADOW_BUDGET (BO_BYTES) eviction while
    *    non-quad regions fail closed with retired_bo_bytes + orig=off+sz.
    *  - Exact overlap invalidation on retire_large_overlaps: overwritten quad
    *    is NOT salvaged (fails closed), while disjoint quad IS salvaged. */
   {
      const uint64_t slab_sz = 32ull * 1024 * 1024;
      const uint64_t batch_off = 24576000;
      const uint64_t quad_a_off = batch_off + 8064; /* 24584064 */
      const uint64_t quad_b_off = batch_off + 8512;
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      const VkBufferCopy2 r_batch = {
         .srcOffset = SRC_BATCH_64K, .dstOffset = batch_off, .size = 65536,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_batch);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Push 5 x 64 KiB (> HK_COVER_SHADOW_BUDGET = 256 KiB) to evict r_batch. */
      for (unsigned k = 0; k < 5; ++k) {
         const VkBufferCopy2 r_ev = {
            .srcOffset = SRC_JUNK, .dstOffset = 524288 + (uint64_t)k * 65536,
            .size = 65536,
         };
         hk_cover_note_copy(cmd, &src, &vb, &r_ev);
         pending = claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }

      /* Both embedded quads MUST have been salvaged and evaluate cleanly. */
      struct hk_cover_detail detail = {0};
      struct hk_cover_draw qdraw = {
         .vertex = {&vb_mem, quad_a_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      qdraw.vertex.offset = quad_b_off;
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));

      /* Unsalvaged non-quad bytes in r_batch MUST fail closed with exact
       * reason=retired_bo_bytes and orig=24576000+65536. */
      qdraw.vertex.offset = batch_off;
      const char *miss = hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail});
      CHECK(miss && !strcmp(miss, "no_static_copy"));
      CHECK(strstr(detail.text, "reason=retired_bo_bytes") != NULL);
      CHECK(strstr(detail.text, "orig=24576000+65536") != NULL);

      /* Overlap invalidation: upload 16 KiB batch containing two quads at
       * +8064 and +8512, retire it, then overwrite ONLY the first quad with
       * non-quad junk via a 48 B copy. First quad MUST NOT cover; disjoint
       * second quad MUST be salvaged and cover! */
      const uint64_t ov_base = 16384;
      const VkBufferCopy2 r_ov_batch = {
         .srcOffset = SRC_BATCH_64K, .dstOffset = ov_base, .size = 16384,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_ov_batch);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      const VkBufferCopy2 r_ov_kill = {
         .srcOffset = SRC_JUNK, .dstOffset = ov_base + 8064, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_ov_kill);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      qdraw.vertex.offset = ov_base + 8064;
      CHECK(hk_cover_evaluate_ordered(
               &qdraw, (struct hk_cover_order){.queue = &queues[0]}) != NULL);
      qdraw.vertex.offset = ov_base + 8512;
      CHECK(!hk_cover_evaluate_ordered(
         &qdraw, (struct hk_cover_order){.queue = &queues[0]}));

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 10e: Exact diagnostics for retired_dependency, never_copied_dev_only, and
    * never_copied_host_vis. */
   {
      struct hk_device_memory dev_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = 65536, .cover_size = 65536,
         .cover_private = true, .cover_notes = true,
      };
      struct hk_device_memory hv_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = 65536, .cover_size = 65536,
         .host_visible = true, .cover_mapped = false, .cover_notes = true,
      };
      simple_mtx_init(&dev_mem.shader_reach.lock, mtx_plain);
      simple_mtx_init(&hv_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer dev_vb = {
         .vk.size = 65536, .va_bind_mem = &dev_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      struct hk_cover_detail d1 = {0}, d2 = {0}, d3 = {0};
      struct hk_cover_draw draw = {
         .vertex = {&dev_mem, 1024, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program.output = {0, 1, 2, 3},
      };
      const char *m1 = hk_cover_evaluate_ordered(
         &draw, (struct hk_cover_order){.queue = &queues[0], .detail = &d1});
      CHECK(m1 && !strcmp(m1, "no_static_copy"));
      CHECK(strstr(d1.text, "reason=never_copied_dev_only") != NULL);

      draw.vertex.mem = &hv_mem;
      const char *m2 = hk_cover_evaluate_ordered(
         &draw, (struct hk_cover_order){.queue = &queues[0], .detail = &d2});
      CHECK(m2 && !strcmp(m2, "unmapped"));
      CHECK(strstr(d2.text, "reason=never_copied_host_vis") != NULL);

      /* Submit copy with inputs_ready = false -> retired_dependency on reclaim. */
      const VkBufferCopy2 r_dep = {
         .srcOffset = SRC_NDC_QUAD, .dstOffset = 2048, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &dev_vb, &r_dep);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, false, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);
      simple_mtx_lock(&dev_mem.shader_reach.lock);
      hk_cover_reclaim_shadows_locked(&dev_mem);
      simple_mtx_unlock(&dev_mem.shader_reach.lock);

      draw.vertex = (struct hk_cover_input){&dev_mem, 2048, 48};
      const char *m3 = hk_cover_evaluate_ordered(
         &draw, (struct hk_cover_order){.queue = &queues[0], .detail = &d3});
      CHECK(m3 && !strcmp(m3, "no_static_copy"));
      CHECK(strstr(d3.text, "reason=retired_dependency") != NULL);

      while (dev_mem.cover_shadows) {
         struct hk_cover_shadow *s = dev_mem.cover_shadows;
         dev_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&dev_mem.cover_retired_ranges);
      util_dynarray_fini(&dev_mem.cover_writes);
      util_dynarray_fini(&hv_mem.cover_retired_ranges);
      util_dynarray_fini(&hv_mem.cover_writes);
      simple_mtx_destroy(&dev_mem.shader_reach.lock);
      simple_mtx_destroy(&hv_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   util_dynarray_fini(&src_mem.cover_retired_ranges);
   util_dynarray_fini(&src_mem.cover_writes);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   util_dynarray_fini(&cmd->cover_copies);
   free(src_bytes);
   free(queues);
   CHECK(!dev->cover_shadow_bytes);
}

/* v6 hardening: broadened vec3/unit/XZ/YZ/planar/XFER quad_candidate hint,
 * 32 MiB slab with 500+ / >4096 bo_entries + >128 large entries retaining
 * unused 48 B R32G32B32_SFLOAT [0,1] & [-1,1] quads at off=24584064, small
 * (512 B) DEV_BUDGET salvage + zero-padded XY salvage alignment, 5-tier &
 * bounded 16 KiB global small reclaim, and 3-level retire-log priority ring. */
static void
check_cover_v6_vec3_slab_hardening(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   CHECK(!dev->cover_shadow_bytes);

   const float unit01_quad48[4][3] = {
      {0.0f, 0.0f, 0.5f},
      {1.0f, 0.0f, 0.5f},
      {0.0f, 1.0f, 0.5f},
      {1.0f, 1.0f, 0.5f},
   };
   const float unit01_z0_quad48[4][3] = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {1.0f, 1.0f, 0.0f},
   };
   const float half01_quad48[4][3] = {
      {0.0f, 0.0f, 0.5f},
      {0.5f, 0.0f, 0.5f},
      {0.0f, 1.0f, 0.5f},
      {0.5f, 1.0f, 0.5f},
   };
   const float ndc_quad48[4][3] = {
      {-1.0f, -1.0f, 1.0f},
      { 1.0f, -1.0f, 1.0f},
      {-1.0f,  1.0f, 1.0f},
      { 1.0f,  1.0f, 1.0f},
   };
   const float xz_quad48[4][3] = {
      {-1.0f, 0.5f, -1.0f},
      { 1.0f, 0.5f, -1.0f},
      {-1.0f, 0.5f,  1.0f},
      { 1.0f, 0.5f,  1.0f},
   };
   const float yz_quad48[4][3] = {
      {0.5f, -1.0f, -1.0f},
      {0.5f,  1.0f, -1.0f},
      {0.5f, -1.0f,  1.0f},
      {0.5f,  1.0f,  1.0f},
   };
   const float half_texel_quad48[4][3] = {
      {0.5f / 8192.0f, 0.5f / 8192.0f, 0.25f},
      {1.0f + 0.5f / 8192.0f, 0.5f / 8192.0f, 0.25f},
      {0.5f / 8192.0f, 1.0f + 0.5f / 8192.0f, 0.25f},
      {1.0f + 0.5f / 8192.0f, 1.0f + 0.5f / 8192.0f, 0.25f},
   };
   const float rotated_planar48[4][3] = {
      { 0.0f, -1.0f, 0.25f},
      { 1.0f,  0.0f, 0.25f},
      {-1.0f,  0.0f, 0.25f},
      { 0.0f,  1.0f, 0.25f},
   };
   const float unit01_two_tri72[6][3] = {
      {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 1.0f},
      {0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f},
   };
   const float degen_two_tri72[6][3] = {
      {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 1.0f},
      {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 1.0f},
   };
   const float degen_collinear72[6][3] = {
      {0.0f, 0.0f, 1.0f}, {0.2f, 0.0f, 1.0f}, {0.4f, 0.0f, 1.0f},
      {0.6f, 0.0f, 1.0f}, {0.8f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f},
   };
   const float junk_mesh48[4][3] = {
      { 0.137f, -2.419f,  5.881f},
      { 1.729f,  0.614f, -3.204f},
      {-4.812f,  3.117f,  0.923f},
      { 2.551f, -1.308f,  7.412f},
   };
   const float zeros48[4][3] = {{0}};
   const float nan48[4][3] = {
      {NAN, 0.0f, 0.5f}, {1.0f, NAN, 0.5f}, {0.0f, 1.0f, NAN}, {NAN, 1.0f, 0.5f},
   };
   const uint16_t quad_ib12[6] = {0, 1, 2, 2, 1, 3};

   /* 11a: Broadened quad_candidate classifier positive & negative checks. */
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)unit01_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)unit01_quad48, 48,
                                          HK_COVER_DST_XFER));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)ndc_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)xz_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)yz_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)half01_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)half_texel_quad48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)rotated_planar48, 48,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)unit01_two_tri72, 72,
                                          HK_COVER_DST_VB));
   CHECK(hk_cover_bytes_is_quad_candidate((const uint8_t *)quad_ib12, 12,
                                          HK_COVER_DST_XFER));
   CHECK(!hk_cover_bytes_is_quad_candidate((const uint8_t *)junk_mesh48, 48,
                                           HK_COVER_DST_VB));
   CHECK(!hk_cover_slice_is_f32_quad_axes((const uint8_t *)degen_two_tri72, 12,
                                          0, 4, 6));
   CHECK(!hk_cover_bytes_is_quad_candidate((const uint8_t *)degen_collinear72,
                                           72, HK_COVER_DST_VB));
   CHECK(!hk_cover_bytes_is_quad_candidate((const uint8_t *)zeros48, 48,
                                           HK_COVER_DST_VB));
   CHECK(!hk_cover_bytes_is_quad_candidate((const uint8_t *)nan48, 48,
                                           HK_COVER_DST_VB));
   CHECK(!hk_cover_bytes_is_quad_candidate((const uint8_t *)unit01_quad48, 48, 0));

   /* VS position program mapping [0, 1] unit quad -> [-1, 1] NDC:
    *   out.x = fma(in.x, 2.0, -1.0), out.y = fma(in.y, 2.0, -1.0),
    *   out.z = in.z, out.w = in.w (1.0). */
   struct hk_position_program unit01_prog = {
      .words = 2,
      .word = {fui(2.0f), fui(-1.0f)},
      .count = 2,
      .ops = {
         {.op = HK_POS_FMA, .a = 0, .b = 4, .c = 5},
         {.op = HK_POS_FMA, .a = 1, .b = 4, .c = 5},
      },
      .output = {HK_POS_FIRST_OP + 0, HK_POS_FIRST_OP + 1, 2, 3},
   };

   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(queues);
   queues[0].vk.base.device = &dev->vk;
   queues[1].vk.base.device = &dev->vk;

   const uint32_t src_sz = 256 * 1024;
   uint8_t *src_bytes = calloc(1, src_sz);
   CHECK(src_bytes);
   for (uint32_t off = 0; off + sizeof(junk_mesh48) <= src_sz;
        off += sizeof(junk_mesh48))
      memcpy(src_bytes + off, junk_mesh48, sizeof(junk_mesh48));

   const uint32_t SRC_UNIT01 = 0;
   const uint32_t SRC_NDC = 64;
   const uint32_t SRC_HALF01 = 128;
   const uint32_t SRC_JUNK = 192;
   const uint32_t SRC_BATCH_512 = 1024;
   const uint32_t SRC_BATCH_64K = 65536;
   memcpy(src_bytes + SRC_UNIT01, unit01_quad48, 48);
   memcpy(src_bytes + SRC_NDC, ndc_quad48, 48);
   memcpy(src_bytes + SRC_HALF01, half01_quad48, 48);
   /* 512 B batch containing a [0,1] vec3 quad at +64 (tests DEV_BUDGET salvage
    * for 257..1024 B batches). */
   memcpy(src_bytes + SRC_BATCH_512 + 64, unit01_quad48, 48);
   /* 64 KiB batch with zero-padded [0,1] (z=0) quad at +8064 (preceded by 0.0f
    * at +8060 to test YZ non-stealing), XZ quad at +8512, and YZ quad at +8960. */
   memset(src_bytes + SRC_BATCH_64K + 8000, 0, 64);
   memcpy(src_bytes + SRC_BATCH_64K + 8064, unit01_z0_quad48, 48);
   memcpy(src_bytes + SRC_BATCH_64K + 8512, xz_quad48, 48);
   memcpy(src_bytes + SRC_BATCH_64K + 8960, yz_quad48, 48);

   struct hk_device_memory src_mem = {
      .vk.size = src_sz, .cover_size = src_sz, .copy_map = src_bytes,
      .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   struct hk_buffer src = {
      .vk.size = src_sz, .va_bind_mem = &src_mem, .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };

   uint64_t pt = 500;

   /* 11b: Exact 32 MiB VMA slab repro with 500+ / >4096 small entries AND
    * >128 large entries before first draw. Both [0,1] (at off=24584064) and
    * [-1,1] (at off=24584128) R32G32B32_SFLOAT quads MUST survive with 0
    * retired_bo_entries misses, while partial [0,0.5] still fails closed. */
   {
      const uint64_t slab_sz = 32ull * 1024 * 1024;
      const uint64_t q_unit_off = 24584064;
      const uint64_t q_ndc_off = 24584128;
      const uint64_t q_half_off = 24584192;
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      const VkBufferCopy2 r_u = {.srcOffset = SRC_UNIT01, .dstOffset = q_unit_off, .size = 48};
      const VkBufferCopy2 r_n = {.srcOffset = SRC_NDC, .dstOffset = q_ndc_off, .size = 48};
      const VkBufferCopy2 r_h = {.srcOffset = SRC_HALF01, .dstOffset = q_half_off, .size = 48};
      hk_cover_note_copy(cmd, &src, &vb, &r_u);
      hk_cover_note_copy(cmd, &src, &vb, &r_n);
      hk_cover_note_copy(cmd, &src, &vb, &r_h);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      unsigned q_cnt = 0;
      for (const struct hk_cover_shadow *s = vb_mem.cover_shadows; s; s = s->next)
         if (s->quad_candidate)
            q_cnt++;
      CHECK(q_cnt == 3);

      /* Push 140 x 1 KiB large entries (> HK_COVER_LARGE_SHADOW_MAX = 128) +
       * 4,500 mixed non-quad small entries (> HK_COVER_SMALL_SHADOW_MAX = 4096). */
      for (unsigned k = 0; k < 140; ++k) {
         const VkBufferCopy2 rl = {
            .srcOffset = SRC_JUNK, .dstOffset = 8192 + (uint64_t)k * 1024, .size = 1024,
         };
         hk_cover_note_copy(cmd, &src, &vb, &rl);
         if ((k & 31) == 31 || k + 1 == 140) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      const unsigned small_churn = HK_COVER_SMALL_SHADOW_MAX + 404;
      for (unsigned k = 0; k < small_churn; ++k) {
         const uint32_t sz = (k & 1) ? 48u : 192u;
         const VkBufferCopy2 rs = {
            .srcOffset = SRC_JUNK, .dstOffset = 524288 + (uint64_t)k * 256, .size = sz,
         };
         hk_cover_note_copy(cmd, &src, &vb, &rs);
         if ((k & 63) == 63 || k + 1 == small_churn) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      CHECK(vb_mem.cover_retired_ranges.size > 0);
      CHECK(dev->cover_shadow_bytes <= HK_COVER_DEVICE_BUDGET);

      /* [0,1] quad at off=24584064 must cover cleanly via unit01_prog. */
      struct hk_cover_detail detail = {0};
      struct hk_cover_draw udraw = {
         .vertex = {&vb_mem, q_unit_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program = unit01_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &udraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      /* [-1,1] quad at off=24584128 must cover cleanly via identity prog. */
      struct hk_cover_draw ndraw = udraw;
      ndraw.vertex.offset = q_ndc_off;
      ndraw.program = (struct hk_position_program){.output = {0, 1, 2, 3}};
      CHECK(!hk_cover_evaluate_ordered(
         &ndraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail}));
      CHECK(!detail.text[0]);

      /* Partial [0,0.5] quad (quad_candidate == true for retention) MUST STILL
       * fail exact draw-time coverage check with "coverage"! */
      struct hk_cover_draw hdraw = udraw;
      hdraw.vertex.offset = q_half_off;
      const char *hmiss = hk_cover_evaluate_ordered(
         &hdraw, (struct hk_cover_order){.queue = &queues[0], .detail = &detail});
      CHECK(hmiss && !strcmp(hmiss, "coverage"));

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 11c: Salvage of zero-padded [0,1] (z=0) XY, XZ, and YZ vec3 quads from a
    * 64 KiB batch + salvage of a [0,1] quad from a 512 B batch under DEV_BUDGET. */
   {
      const uint64_t slab_sz = 32ull * 1024 * 1024;
      const uint64_t batch_off = 24576000;
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      const VkBufferCopy2 rb = {
         .srcOffset = SRC_BATCH_64K, .dstOffset = batch_off, .size = 65536,
      };
      hk_cover_note_copy(cmd, &src, &vb, &rb);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      for (unsigned k = 0; k < 5; ++k) {
         const VkBufferCopy2 rev = {
            .srcOffset = SRC_JUNK, .dstOffset = 524288 + (uint64_t)k * 65536,
            .size = 65536,
         };
         hk_cover_note_copy(cmd, &src, &vb, &rev);
         pending = claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }

      /* Zero-padded [0,1] (z=0) XY quad at 24584064 must cover cleanly! */
      struct hk_cover_draw udraw = {
         .vertex = {&vb_mem, batch_off + 8064, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program = unit01_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &udraw, (struct hk_cover_order){.queue = &queues[0]}));
      /* XZ quad at +8512 and YZ quad at +8960 must both be salvaged. */
      uint32_t avail = 0;
      struct hk_cover_shadow *m_xz = NULL, *m_yz = NULL;
      const uint8_t *p_xz = hk_cover_map(
         (struct hk_cover_input){&vb_mem, batch_off + 8512, 48}, &avail,
         (struct hk_cover_order){.queue = &queues[0]}, &m_xz);
      CHECK(p_xz && avail == 48 && m_xz && m_xz->quad_candidate);
      hk_cover_shadow_unref(m_xz);
      const uint8_t *p_yz = hk_cover_map(
         (struct hk_cover_input){&vb_mem, batch_off + 8960, 48}, &avail,
         (struct hk_cover_order){.queue = &queues[0]}, &m_yz);
      CHECK(p_yz && avail == 48 && m_yz && m_yz->quad_candidate);
      hk_cover_shadow_unref(m_yz);

      /* Also test 512 B batch salvage directly under HK_COVER_RETIRE_DEV_BUDGET. */
      const uint64_t b512_off = 16384;
      const VkBufferCopy2 r512 = {
         .srcOffset = SRC_BATCH_512, .dstOffset = b512_off, .size = 512,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r512);
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      simple_mtx_lock(&vb_mem.shader_reach.lock);
      /* Evict all large shadows under DEV_BUDGET -> 512 B batch must salvage its
       * embedded 48 B [0,1] quad at b512_off + 64! */
      while (hk_cover_evict_one_locked(&vb_mem, true, false, true, true, false,
                                       HK_COVER_RETIRE_DEV_BUDGET, UINT32_MAX,
                                       NULL, NULL))
         ;
      simple_mtx_unlock(&vb_mem.shader_reach.lock);
      udraw.vertex.offset = b512_off + 64;
      CHECK(!hk_cover_evaluate_ordered(
         &udraw, (struct hk_cover_order){.queue = &queues[0]}));

      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 11d: Global small reclaim anti-nuke (16 KiB batch, Tier-2 >64 B junk
    * evicted before Tier-3 <=64 B tiny VB, quad_candidate never evicted) +
    * large-copy cross-slab cold large reclaim + 3-level retire-log priority. */
   {
      const unsigned nfill = 30;
      const uint64_t slab_sz = 32ull * 1024 * 1024;
      struct agx_va *vas = calloc(nfill + 2, sizeof(*vas));
      struct agx_bo *bos = calloc(nfill + 2, sizeof(*bos));
      struct hk_device_memory *mems = calloc(nfill + 2, sizeof(*mems));
      struct hk_buffer *bufs = calloc(nfill + 2, sizeof(*bufs));
      CHECK(vas && bos && mems && bufs);

      for (unsigned m = 0; m < nfill + 2; ++m) {
         const uint64_t sz = (m >= nfill) ? slab_sz : (512ull * 1024);
         vas[m].addr = 0x200000000ull + (uint64_t)m * 0x04000000ull;
         bos[m].va = &vas[m];
         bos[m].size = sz;
         mems[m] = (struct hk_device_memory){
            .vk.base.device = &dev->vk,
            .vk.size = sz, .bo = &bos[m],
            .cover_size = sz, .cover_private = true, .cover_notes = true,
         };
         simple_mtx_init(&mems[m].shader_reach.lock, mtx_plain);
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_insert(&dev->cover_inputs, &mems[m].cover_node,
                        hk_cover_input_order);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         bufs[m] = (struct hk_buffer){
            .vk.size = sz, .va_bind_mem = &mems[m], .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         };
      }

      /* Saturate global budget with 30 x 256 KiB = 7.5 MiB cold large shadows. */
      for (unsigned m = 0; m < nfill; ++m) {
         for (unsigned j = 0; j < 2; ++j) {
            const VkBufferCopy2 r = {
               .srcOffset = SRC_JUNK, .dstOffset = (uint64_t)j * (128 * 1024),
               .size = 128 * 1024,
            };
            hk_cover_note_copy(cmd, &src, &bufs[m], &r);
         }
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
         hk_cover_finish_copies(pending, claimed, true, ++pt);
         hk_queue_note_signalled(&queues[0], pt);
         hk_cover_clear_cmd_copies(cmd);
      }

      /* A fresh 16 KiB large batch into slab nfill MUST reclaim cold large
       * shadows on filler slabs rather than failing with device_budget. */
      const VkBufferCopy2 r_fresh_batch = {
         .srcOffset = SRC_BATCH_64K, .dstOffset = 0, .size = 16384,
      };
      hk_cover_note_copy(cmd, &src, &bufs[nfill], &r_fresh_batch);
      CHECK(cmd->cover_copies.size > 0);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Now populate slab nfill with:
       *  - 48 B [0,1] quad_candidate at off=24584064
       *  - 20 non-quad 48 B tiny VB entries
       *  - 500 non-quad 240 B small entries
       * Then directly invoke hk_cover_evict_global(..., 16 KiB, false) after
       * draining large shadows: >64 B junk is evicted first, all 20 tiny VB
       * entries + our quad_candidate survive, and only ~16 KiB is trimmed! */
      struct hk_device_memory *slab = &mems[nfill];
      const uint64_t q_off = 24584064;
      const VkBufferCopy2 rq = {.srcOffset = SRC_UNIT01, .dstOffset = q_off, .size = 48};
      hk_cover_note_copy(cmd, &src, &bufs[nfill], &rq);
      for (unsigned k = 0; k < 20; ++k) {
         const VkBufferCopy2 rt = {
            .srcOffset = SRC_JUNK, .dstOffset = 65536 + (uint64_t)k * 64, .size = 48,
         };
         hk_cover_note_copy(cmd, &src, &bufs[nfill], &rt);
      }
      pending = claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      for (unsigned k = 0; k < 500; ++k) {
         const VkBufferCopy2 r240 = {
            .srcOffset = SRC_JUNK, .dstOffset = 131072 + (uint64_t)k * 256, .size = 240,
         };
         hk_cover_note_copy(cmd, &src, &bufs[nfill], &r240);
         if ((k & 63) == 63 || k + 1 == 500) {
            pending = claimed = NULL;
            hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
            hk_cover_finish_copies(pending, claimed, true, ++pt);
            hk_queue_note_signalled(&queues[0], pt);
            hk_cover_clear_cmd_copies(cmd);
         }
      }
      /* Drain all large shadows so global small reclaim hits pass 1/2. */
      (void)hk_cover_evict_global(dev, HK_COVER_DEVICE_BUDGET, true);
      const uint32_t before_bytes = p_atomic_read(&dev->cover_shadow_bytes);
      const uint32_t freed_small = hk_cover_evict_global(dev, 16u * 1024u, false);
      CHECK(freed_small >= 16u * 1024u && freed_small < 32u * 1024u);
      CHECK(before_bytes - p_atomic_read(&dev->cover_shadow_bytes) == freed_small);

      unsigned rem_240 = 0, rem_tiny = 0, rem_quad = 0;
      bool found_q_off = false;
      for (const struct hk_cover_shadow *s = slab->cover_shadows; s; s = s->next) {
         if (s->quad_candidate) {
            rem_quad++;
            if (s->offset == q_off && s->size == 48)
               found_q_off = true;
         } else if (s->size == 48)
            rem_tiny++;
         else if (s->size == 240)
            rem_240++;
      }
      /* 1 standalone quad at q_off + 3 quads salvaged from r_fresh_batch. */
      CHECK(rem_quad == 4 && found_q_off);
      CHECK(rem_tiny == 20);
      CHECK(rem_240 > 400 && rem_240 < 500);
      struct hk_cover_draw slab_qdraw = {
         .vertex = {slab, q_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program = unit01_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &slab_qdraw, (struct hk_cover_order){.queue = &queues[0]}));

      /* 3-level retire-log priority ring: level-2 (quad) note survives 64
       * level-1 (DEV_BUDGET) and 64 level-0 (BO_ENTRIES) retire notes! */
      simple_mtx_lock(&slab->shader_reach.lock);
      CHECK(hk_cover_retired_range_note_locked_ex(
         slab, 1048576, 48, HK_COVER_RETIRE_DEV_BUDGET, true));
      for (unsigned k = 0; k < 64; ++k) {
         CHECK(hk_cover_retired_range_note_locked_ex(
            slab, 2097152 + (uint64_t)k * 128, 48, HK_COVER_RETIRE_DEV_BUDGET,
            false));
         CHECK(hk_cover_retired_range_note_locked_ex(
            slab, 4194304 + (uint64_t)k * 128, 48, HK_COVER_RETIRE_BO_ENTRIES,
            false));
      }
      uint64_t got_off = 0;
      uint32_t got_sz = 0;
      enum hk_cover_retire_reason got_r = hk_cover_retired_range_reason_locked(
         slab, 1048576, 48, &got_off, &got_sz);
      simple_mtx_unlock(&slab->shader_reach.lock);
      CHECK(got_r == HK_COVER_RETIRE_DEV_BUDGET && got_off == 1048576 &&
            got_sz == 48);

      for (unsigned m = 0; m < nfill + 2; ++m) {
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_remove(&dev->cover_inputs, &mems[m].cover_node);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         while (mems[m].cover_shadows) {
            struct hk_cover_shadow *s = mems[m].cover_shadows;
            mems[m].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&mems[m].cover_retired_ranges);
         util_dynarray_fini(&mems[m].cover_writes);
         simple_mtx_destroy(&mems[m].shader_reach.lock);
      }
      free(vas);
      free(bos);
      free(mems);
      free(bufs);
      CHECK(!dev->cover_shadow_bytes);
   }

   util_dynarray_fini(&src_mem.cover_retired_ranges);
   util_dynarray_fini(&src_mem.cover_writes);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   util_dynarray_fini(&cmd->cover_copies);
   free(src_bytes);
   free(queues);
   CHECK(!dev->cover_shadow_bytes);
}

/* Test 12: Protected quad floor & zero cannibalization under unretired
 * in-flight small/large bursts.
 * Reproduces a large-slab upload burst where a 48 B retired NDC quad sits in
 * the same 32 MiB slab BO alongside thousands of unretired non-quad uploads.
 * Verifies:
 *   12a: 4,200 unretired in-flight vkCmdCopyBuffer + vkCmdUpdateBuffer non-quad
 *        uploads on the same 32 MiB slab BO NEVER evict retired off=24584064
 *        (bo_entries == 0); overlapping write still invalidates fail-closed.
 *   12b: 2,200 unretired 256 B non-quad uploads (bo_bytes saturation) and 8 MiB
 *        global saturation (dev_bytes + hk_cover_evict_global) NEVER evict
 *        quad=1, used=0 or used=1 shadows.
 *   12c: Protected 64-slot / 16 KiB quad floor admits incoming known quad=1
 *        updates even with 4,032 unretired non-quads in flight; quad-vs-quad
 *        evicts only LRU quad=1, used=0 and NEVER used=1.
 *   12d: Large-tier used=1 shadow is never evicted by >128 unretired large
 *        uploads. */
static void
check_cover_v7_protected_quad_floor(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   CHECK(!dev->cover_shadow_bytes);

   const float wc_ndc_quad48[4][3] = {
      {-1.0f,  1.0f, 0.0f},
      { 1.0f,  1.0f, 0.0f},
      {-1.0f, -1.0f, 0.0f},
      { 1.0f, -1.0f, 0.0f},
   };
   const float junk_mesh48[4][3] = {
      { 0.137f, -2.419f,  5.881f},
      { 1.729f,  0.614f, -3.204f},
      {-4.812f,  3.117f,  0.923f},
      { 2.551f, -1.308f,  7.412f},
   };
   struct hk_position_program ndc_prog = {.output = {0, 1, 2, 3}};

   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(queues);
   queues[0].vk.base.device = &dev->vk;
   queues[1].vk.base.device = &dev->vk;

   const uint32_t src_sz = 256 * 1024;
   uint8_t *src_bytes = calloc(1, src_sz);
   CHECK(src_bytes);
   for (uint32_t off = 0; off + sizeof(junk_mesh48) <= src_sz;
        off += sizeof(junk_mesh48))
      memcpy(src_bytes + off, junk_mesh48, sizeof(junk_mesh48));
   const uint32_t SRC_WC_QUAD = 0;
   const uint32_t SRC_JUNK = 64;
   const uint32_t SRC_LARGE_QUAD = 1024;
   memcpy(src_bytes + SRC_WC_QUAD, wc_ndc_quad48, sizeof(wc_ndc_quad48));
   memcpy(src_bytes + SRC_LARGE_QUAD, wc_ndc_quad48, sizeof(wc_ndc_quad48));

   struct hk_device_memory src_mem = {
      .vk.size = src_sz, .cover_size = src_sz, .copy_map = src_bytes,
      .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   struct hk_buffer src = {
      .vk.size = src_sz, .va_bind_mem = &src_mem, .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };

   uint64_t pt = 900;
   const uint64_t slab_sz = 32ull * 1024 * 1024;
   const uint64_t q_off = 24584064;

   /* 12a: Large-slab upload burst — upload & retire 48 B NDC quad at
    * off=24584064 (quad=1, used=0, ready=1), then burst 4,200 unretired
    * in-flight small vkCmdCopyBuffer + vkCmdUpdateBuffer uploads into the SAME
    * 32 MiB slab BO BEFORE the first 8K z16 cover draw. */
   {
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      const VkBufferCopy2 r_quad = {
         .srcOffset = SRC_WC_QUAD, .dstOffset = q_off, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_quad);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Confirm retired quad=1, used=0, ready=1, refs=1 before burst. */
      CHECK(vb_mem.cover_shadows && vb_mem.cover_shadows->offset == q_off &&
            vb_mem.cover_shadows->size == 48 &&
            vb_mem.cover_shadows->quad_candidate &&
            !vb_mem.cover_shadows->used_by_cover &&
            vb_mem.cover_shadows->ready &&
            p_atomic_read(&vb_mem.cover_shadows->refs) == 1);

      /* Burst 3,800 unretired small vkCmdCopyBuffer + 400 unretired non-quad
       * vkCmdUpdateBuffer uploads (4,200 total > HK_COVER_SMALL_SHADOW_MAX). */
      for (unsigned k = 0; k < 3800; ++k) {
         const VkBufferCopy2 r = {
            .srcOffset = SRC_JUNK,
            .dstOffset = 1048576 + (uint64_t)k * 256,
            .size = (k & 1u) ? 48 : 96,
         };
         hk_cover_note_copy(cmd, &src, &vb, &r);
      }
      for (unsigned k = 0; k < 400; ++k) {
         hk_cover_note_update(cmd, &vb,
                              1048576 + (uint64_t)(3800 + k) * 256,
                              sizeof(junk_mesh48), junk_mesh48);
      }

      /* ZERO bo_entries / bo_bytes evictions; off=24584064 survives intact! */
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_ENTRIES] == 0);
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 0);
      CHECK(vb_mem.cover_writes.size > 0);
      struct hk_cover_draw draw = {
         .vertex = {&vb_mem, q_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP,
         .program = ndc_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &draw, (struct hk_cover_order){.queue = &queues[0]}));

      /* Fail-closed safety: overlapping non-quad write to off=24584064 MUST
       * still invalidate/note the range so cover evaluation rejects it. */
      const VkBufferCopy2 r_ov = {
         .srcOffset = SRC_JUNK, .dstOffset = q_off, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_ov);
      CHECK(hk_cover_evaluate_ordered(
         &draw, (struct hk_cover_order){.queue = &queues[0]}) != NULL);

      hk_cover_clear_cmd_copies(cmd);
      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 12b: bo_bytes unretired saturation (2,200 x 256 B > 512 KiB) AND global
    * dev_bytes saturation (8 MiB unretired) NEVER evict quad=1, used=0 or
    * used=1 shadows. */
   {
      const unsigned nfill = 33;
      struct agx_va *vas = calloc(nfill + 1, sizeof(*vas));
      struct agx_bo *bos = calloc(nfill + 1, sizeof(*bos));
      struct hk_device_memory *mems = calloc(nfill + 1, sizeof(*mems));
      struct hk_buffer *bufs = calloc(nfill + 1, sizeof(*bufs));
      CHECK(vas && bos && mems && bufs);

      for (unsigned m = 0; m <= nfill; ++m) {
         const uint64_t sz = (m == nfill) ? slab_sz : (512ull * 1024);
         vas[m].addr = 0x300000000ull + (uint64_t)m * 0x04000000ull;
         bos[m].va = &vas[m];
         bos[m].size = sz;
         mems[m] = (struct hk_device_memory){
            .vk.base.device = &dev->vk,
            .vk.size = sz, .bo = &bos[m],
            .cover_size = sz, .cover_private = true, .cover_notes = true,
         };
         simple_mtx_init(&mems[m].shader_reach.lock, mtx_plain);
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_insert(&dev->cover_inputs, &mems[m].cover_node,
                        hk_cover_input_order);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         bufs[m] = (struct hk_buffer){
            .vk.size = sz, .va_bind_mem = &mems[m], .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
      }

      struct hk_device_memory *slab = &mems[nfill];
      const uint64_t q_used_off = q_off + 128;
      const VkBufferCopy2 rq1 = {
         .srcOffset = SRC_WC_QUAD, .dstOffset = q_off, .size = 48,
      };
      const VkBufferCopy2 rq2 = {
         .srcOffset = SRC_WC_QUAD, .dstOffset = q_used_off, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &bufs[nfill], &rq1);
      hk_cover_note_copy(cmd, &src, &bufs[nfill], &rq2);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Mark q_used_off as used_by_cover=true; leave q_off as quad=1, used=0. */
      struct hk_cover_draw draw_unused = {
         .vertex = {slab, q_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP, .program = ndc_prog,
      };
      struct hk_cover_draw draw_used = draw_unused;
      draw_used.vertex.offset = q_used_off;
      CHECK(!hk_cover_evaluate_ordered(
         &draw_used, (struct hk_cover_order){.queue = &queues[0]}));

      /* Burst 2,200 unretired 256 B copies (> 512 KiB bo_bytes). */
      for (unsigned k = 0; k < 2200; ++k) {
         const VkBufferCopy2 r = {
            .srcOffset = SRC_JUNK,
            .dstOffset = 1048576 + (uint64_t)k * 256,
            .size = 256,
         };
         hk_cover_note_copy(cmd, &src, &bufs[nfill], &r);
      }
      CHECK(slab->cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 0);
      CHECK(!hk_cover_evaluate_ordered(
         &draw_unused, (struct hk_cover_order){.queue = &queues[0]}));
      CHECK(!hk_cover_evaluate_ordered(
         &draw_used, (struct hk_cover_order){.queue = &queues[0]}));
      hk_cover_clear_cmd_copies(cmd);

      /* Now saturate global dev->cover_shadow_bytes (8 MiB) with unretired
       * 128 KiB copies across filler slabs, then trigger both local copy and
       * hk_cover_evict_global(..., false): neither quad=1 nor used=1 evicted. */
      for (unsigned m = 0; m < nfill; ++m) {
         for (unsigned j = 0; j < 2; ++j) {
            const VkBufferCopy2 rf = {
               .srcOffset = SRC_JUNK,
               .dstOffset = (uint64_t)j * (128 * 1024),
               .size = 128 * 1024,
            };
            hk_cover_note_copy(cmd, &src, &bufs[m], &rf);
         }
      }
      const VkBufferCopy2 r_extra = {
         .srcOffset = SRC_JUNK, .dstOffset = 4096, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &bufs[nfill], &r_extra);
      CHECK(hk_cover_evict_global(dev, 64u * 1024u, false) == 0);
      CHECK(slab->cover_retire_reason_counts[HK_COVER_RETIRE_DEV_BUDGET] == 0);
      CHECK(!hk_cover_evaluate_ordered(
         &draw_unused, (struct hk_cover_order){.queue = &queues[0]}));
      CHECK(!hk_cover_evaluate_ordered(
         &draw_used, (struct hk_cover_order){.queue = &queues[0]}));

      hk_cover_clear_cmd_copies(cmd);
      for (unsigned m = 0; m <= nfill; ++m) {
         simple_mtx_lock(&dev->image_va_binds_lock);
         rb_tree_remove(&dev->cover_inputs, &mems[m].cover_node);
         simple_mtx_unlock(&dev->image_va_binds_lock);
         while (mems[m].cover_shadows) {
            struct hk_cover_shadow *s = mems[m].cover_shadows;
            mems[m].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&mems[m].cover_retired_ranges);
         util_dynarray_fini(&mems[m].cover_writes);
         simple_mtx_destroy(&mems[m].shader_reach.lock);
      }
      free(vas);
      free(bos);
      free(mems);
      free(bufs);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 12c: Protected 16 KiB quad-byte floor admission during full non-quad
    * bo_bytes burst + quad-vs-quad LRU eviction of unused quads + absolute
    * used=1 immunity. Uses 256 B non-quads (1,984 = 496 KiB) + 64 x 256 B or
    * 48 B quads so the test stays fast under Meson's 30 s budget while
    * exercising every quad-floor admission & eviction branch. */
   {
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };

      /* Retire 1 quad at q_off (quad=1, used=0) + 63 more retired known
       * quad=1 inline updates (filling HK_COVER_SMALL_QUAD_FLOOR = 64). */
      const VkBufferCopy2 r_q0 = {
         .srcOffset = SRC_WC_QUAD, .dstOffset = q_off, .size = 48,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_q0);
      for (unsigned q = 1; q < HK_COVER_SMALL_QUAD_FLOOR; ++q) {
         hk_cover_note_update(cmd, &vb, q_off + (uint64_t)q * 64,
                              sizeof(wc_ndc_quad48), wc_ndc_quad48);
      }
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      /* Fill the entire non-quad byte cap (496 KiB = 1,984 x 256 B) with
       * unretired 256 B copies. */
      const unsigned nonquad_byte_slots =
         (HK_COVER_SMALL_SHADOW_BUDGET - HK_COVER_SMALL_QUAD_BYTES) / 256u;
      for (unsigned k = 0; k < nonquad_byte_slots; ++k) {
         const VkBufferCopy2 r = {
            .srcOffset = SRC_JUNK,
            .dstOffset = 1048576 + (uint64_t)k * 256,
            .size = 256,
         };
         hk_cover_note_copy(cmd, &src, &vb, &r);
      }
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 0);
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_ENTRIES] == 0);

      /* One more non-quad 256 B copy MUST return "budget" with ZERO quad evictions. */
      const VkBufferCopy2 r_overflow_nq = {
         .srcOffset = SRC_JUNK,
         .dstOffset = 1048576 + (uint64_t)nonquad_byte_slots * 256,
         .size = 256,
      };
      CHECK(!strcmp(hk_cover_reserve_copy(cmd, &src, &vb, &r_overflow_nq, NULL,
                                          HK_COVER_RETIRE_UNKNOWN),
                    "budget"));
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 0);

      /* Mark q_off as used=1, then fill remaining small-tier byte headroom
       * with retired known quad=1 inline updates (up to 512 KiB total = 16 KiB
       * quad bytes) and verify a further known incoming_quad=true evicts ONLY
       * an unused retired quad=1, used=0 (NEVER q_off!). */
      struct hk_cover_draw draw_q0 = {
         .vertex = {&vb_mem, q_off, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP, .program = ndc_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &draw_q0, (struct hk_cover_order){.queue = &queues[0]}));

      /* Admit known quad=1 updates into the 16 KiB protected quad-byte floor
       * even while all 496 KiB of non-quad bytes are unretired in flight! */
      unsigned q_idx = HK_COVER_SMALL_QUAD_FLOOR;
      const unsigned quad_fit = HK_COVER_SMALL_QUAD_BYTES / sizeof(wc_ndc_quad48);
      for (; q_idx < quad_fit; ++q_idx) {
         const VkBufferCopy2 rq = {
            .dstOffset = q_off + (uint64_t)q_idx * 64,
            .size = sizeof(wc_ndc_quad48),
         };
         CHECK(!hk_cover_reserve_copy(cmd, NULL, &vb, &rq, wc_ndc_quad48,
                                      HK_COVER_RETIRE_UNKNOWN));
      }
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 0);

      /* One more known quad=1 exceeds 512 KiB total -> evicts 1 retired
       * quad=1, used=0 (NOT q_off, which is used=1!). */
      const VkBufferCopy2 r_q_ev = {
         .dstOffset = q_off + (uint64_t)q_idx * 64,
         .size = sizeof(wc_ndc_quad48),
      };
      CHECK(!hk_cover_reserve_copy(cmd, NULL, &vb, &r_q_ev, wc_ndc_quad48,
                                   HK_COVER_RETIRE_UNKNOWN));
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 1);
      CHECK(!hk_cover_evaluate_ordered(
         &draw_q0, (struct hk_cover_order){.queue = &queues[0]}));

      /* Mark every remaining quad=1 shadow in vb_mem as used_by_cover=true:
       * a further known incoming_quad MUST now fail cleanly with "budget" and
       * NEVER evict any used=1 shadow! */
      for (struct hk_cover_shadow *s = vb_mem.cover_shadows; s; s = s->next) {
         if (s->quad_candidate)
            __atomic_store_n(&s->used_by_cover, true, __ATOMIC_RELEASE);
      }
      const VkBufferCopy2 r_q_blocked = {
         .dstOffset = q_off + (uint64_t)(q_idx + 1) * 64,
         .size = sizeof(wc_ndc_quad48),
      };
      CHECK(!strcmp(hk_cover_reserve_copy(cmd, NULL, &vb, &r_q_blocked,
                                          wc_ndc_quad48,
                                          HK_COVER_RETIRE_UNKNOWN),
                    "budget"));
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_BYTES] == 1);

      hk_cover_clear_cmd_copies(cmd);
      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   /* 12d: Large-tier used=1 shadow is never evicted by >128 unretired large
    * uploads. */
   {
      struct hk_device_memory vb_mem = {
         .vk.base.device = &dev->vk,
         .vk.size = slab_sz, .cover_size = slab_sz,
         .cover_private = true, .cover_notes = true,
      };
      simple_mtx_init(&vb_mem.shader_reach.lock, mtx_plain);
      struct hk_buffer vb = {
         .vk.size = slab_sz, .va_bind_mem = &vb_mem, .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };

      const VkBufferCopy2 r_l0 = {
         .srcOffset = SRC_LARGE_QUAD, .dstOffset = 0, .size = 1024,
      };
      hk_cover_note_copy(cmd, &src, &vb, &r_l0);
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &queues[0]);
      hk_cover_finish_copies(pending, claimed, true, ++pt);
      hk_queue_note_signalled(&queues[0], pt);
      hk_cover_clear_cmd_copies(cmd);

      struct hk_cover_draw draw_l0 = {
         .vertex = {&vb_mem, 0, 48}, .stride = 12,
         .width = 12, .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4, .shape = HK_VS_COVER_QUAD4_STRIP, .program = ndc_prog,
      };
      CHECK(!hk_cover_evaluate_ordered(
         &draw_l0, (struct hk_cover_order){.queue = &queues[0]}));

      for (unsigned k = 0; k < HK_COVER_LARGE_SHADOW_MAX + 12; ++k) {
         const VkBufferCopy2 rl = {
            .srcOffset = SRC_JUNK,
            .dstOffset = 65536 + (uint64_t)k * 1024,
            .size = 1024,
         };
         hk_cover_note_copy(cmd, &src, &vb, &rl);
      }
      CHECK(vb_mem.cover_retire_reason_counts[HK_COVER_RETIRE_BO_ENTRIES] == 0);
      CHECK(!hk_cover_evaluate_ordered(
         &draw_l0, (struct hk_cover_order){.queue = &queues[0]}));

      hk_cover_clear_cmd_copies(cmd);
      while (vb_mem.cover_shadows) {
         struct hk_cover_shadow *s = vb_mem.cover_shadows;
         vb_mem.cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      util_dynarray_fini(&vb_mem.cover_retired_ranges);
      util_dynarray_fini(&vb_mem.cover_writes);
      simple_mtx_destroy(&vb_mem.shader_reach.lock);
      CHECK(!dev->cover_shadow_bytes);
   }

   util_dynarray_fini(&src_mem.cover_retired_ranges);
   util_dynarray_fini(&src_mem.cover_writes);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   util_dynarray_fini(&cmd->cover_copies);
   free(src_bytes);
   free(queues);
   CHECK(!dev->cover_shadow_bytes);
}

static void
check_cover_write_notes(void)
{
   struct hk_device_memory mem = {.vk.size = 256, .cover_notes = true};
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   hk_cover_note_range(&mem, 16, 16, HK_COVER_WRITE_STORAGE);
   hk_cover_note_range(&mem, 48, 16, HK_COVER_WRITE_XFB);
   hk_cover_note_range(&mem, 0, 80, HK_COVER_WRITE_COPY);
   hk_cover_note_range(&mem, 32, 64, HK_COVER_WRITE_FILL);
   CHECK(!strcmp(hk_cover_range_miss(&mem, 15, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 16, 1), "gpu_written(storage)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 32, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 63, 1), "gpu_written(xfb)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 64, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 80, 1), "gpu_written(fill)"));
   CHECK(!hk_cover_range_miss(&mem, 96, 160));
   util_dynarray_fini(&mem.cover_writes);
   simple_mtx_destroy(&mem.shader_reach.lock);
}

/* A pass loads one target, which a quad from a vertex buffer covers, and does
 * not need the contents of a second one, which nothing draws. The store of the
 * second could be dropped, but the submission must still be able to drop the
 * load of the first. */
static void
check_undefined_store_beside_cover(struct hk_cmd_buffer *cmd,
                                   struct agx_draw quad,
                                   enum agx_bg_eot_op expected_bg)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   const struct hk_rendering_state saved = *render;
   const VkFormat formats[] = {VK_FORMAT_R8G8B8A8_UNORM,
                               VK_FORMAT_R8G8B8A8_UNORM};
   render->color_att_count = ARRAY_SIZE(formats);
   render->color_att[1] = render->color_att[0];
   render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   render->tilebuffer =
      hk_tilebuffer_layout(dev, formats, sizeof(formats[0]),
                           ARRAY_SIZE(formats), 1, false, false,
                           BITFIELD_MASK(ARRAY_SIZE(formats)));
   CHECK(render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD);
   CHECK(render->color_att[1].store_op == VK_ATTACHMENT_STORE_OP_STORE);
   CHECK(render->color_written == 1);

   struct hk_cs covered = {.type = HK_CS_VDM};
   render->zls_first_cs = &covered;
   hk_g17p_note_first_draw(cmd, &covered, quad);
   CHECK(!render->color_covered && covered.cover_draw.mask == 1);
   hk_g17p_elide_untouched_color(cmd, &covered);
   CHECK(covered.cover_draw.bg.usc && background_ops[0] == expected_bg);
   CHECK(!covered.render_pack_elided);
   const char *miss = NULL;
   CHECK(hk_cover_background(&covered, true, &miss) == &covered.cover_draw.bg);

   *render = saved;
}

static void
check_buffered_draws(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *saved = gfx->shaders[MESA_SHADER_VERTEX];
   const void *saved_cs = gfx->render.zls_first_cs;
   struct vk_vertex_input_state vi = {
      .attributes_valid = 1, .bindings_valid = 1,
      .attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   dyn->vi = &vi;
   dyn->vi_binding_strides[0] = 16;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "passthrough position");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                           glsl_vec4_type(), "vertex");
   in->data.location = VERT_ATTRIB_GENERIC0;
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos, nir_load_var(&b, in), 0xf);
   struct hk_api_shader *vs = compile(dev, &b);
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   struct hk_vs_position p = hk_bound_hw_vs(gfx)->info.vs.position;
   CHECK(p.components == 4 && p.attrib == 0 && !p.program.count);

   struct {
      uint8_t padding[256];
      float vertices[13][4];
      uint8_t vpad[48];
      uint32_t indices[64];
      float matrices[4][16];
   } slab = {.vertices = {
      {-1, -1, 0, 1}, {1, -1, 0, 1}, {-1, 1, 0, 1}, {1, 1, 0, 1},
      {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1},
      {-1, -1, 0, 1}, {1, -1, 0, 1}, {-1, 1, 0, 1},
      {-1, 1, 0, 1}, {1, -1, 0, 1}, {1, 1, 0, 1},
   }, .matrices[0] = {[0] = 1, [5] = 1, [10] = 1, [15] = 1}};
   float (*vertices)[4] = slab.vertices;
   float clip_quad[4][4];
   memcpy(clip_quad, vertices, sizeof(clip_quad));
   float *mat = slab.matrices[0];
   uint16_t i16[] = {0, 1, 2, 3, 3, 2, 4};
   uint32_t i32[] = {0, 1, 2, 3, 3, 2, 4};
   struct agx_va va = {.addr = 0x10000};
   struct agx_bo bo = {.va = &va, .size = sizeof(slab), .handle = 1};
   struct hk_device_memory mem = {
      .vk.size = sizeof(slab), .vk.alloc_flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      .vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY, .vk.base.device = &dev->vk,
      .bo = &bo, .map = &slab, .copy_map = &slab, .cover_mapped = true,
   };
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   CHECK(hk_cover_memory_reject(&mem, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
   CHECK(hk_cover_memory_reject(&mem, 0));
   bo.flags = AGX_BO_GPU_CACHED;
   CHECK(hk_cover_memory_reject(&mem, coherent));
   CHECK(!hk_device_memory_copy_map(&mem));
   bo.flags = AGX_BO_SHAREABLE;
   CHECK(hk_cover_memory_reject(&mem, coherent));
   bo.flags = AGX_BO_WRITEBACK;
   CHECK(!hk_cover_memory_reject(&mem, coherent));
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->mem_type_count = 1;
   pdev->mem_types[0].propertyFlags = coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   dev->dev.ops.bo_mmap_independent = true;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   dev->vk.enabled_features.descriptorBuffer = true;
   dev->vk.enabled_features.accelerationStructure = true;
   const VkBufferUsageFlags2 pooled =
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

   /* Describe storage before any draw input exists on this allocation. */
   struct hk_buffer output = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = sizeof(slab.padding),
      .vk.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkDevice device = hk_device_to_handle(dev);
   VkBuffer out = hk_buffer_to_handle(&output);
   VkBindBufferMemoryInfo output_bind = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = out, .memory = hk_device_memory_to_handle(&mem),
   };
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   VkDescriptorAddressInfoEXT ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = va.addr, .range = 16,
   };
   VkDescriptorGetInfoEXT get = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .data.pStorageBuffer = &ai,
   };
   uint8_t record[128] = {0};
   hk_GetDescriptorEXT(device, &get, sizeof(record), record);
   CHECK(hk_cover_range_miss(&mem, 15, 2));
   CHECK(!hk_cover_range_miss(&mem, 16, 240));
   ai.address += 64;
   ai.format = VK_FORMAT_R32_UINT;
   get.type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   get.data.pStorageTexelBuffer = &ai;
   hk_GetDescriptorEXT(device, &get, sizeof(record), record);
   CHECK(hk_cover_range_miss(&mem, 63, 2));
   CHECK(!hk_cover_range_miss(&mem, 16, 48));
   CHECK(!hk_cover_range_miss(&mem, 80, 176));
   CHECK(!dev->cover_physical_writes);

   struct hk_buffer buffers[3] = {0};
   const uint32_t sizes[] = {
      sizeof(slab.vertices), sizeof(slab.indices), sizeof(slab.matrices),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i) {
      buffers[i].vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buffers[i].vk.base.device = &dev->vk;
      buffers[i].vk.size = sizes[i];
      buffers[i].vk.usage = pooled;
      VkBindBufferMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
         .buffer = hk_buffer_to_handle(&buffers[i]),
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = 256 * (i + 1),
      };
      CHECK(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind) == VK_SUCCESS);
      CHECK(buffers[i].vk.device_address == va.addr + bind.memoryOffset);
   }
   CHECK(mem.cover_bda && !mem.cover_gpu_written && !mem.dedicated_buffer);
   gfx->vb[0] = (struct hk_addr_range){buffers[0].vk.device_address, sizes[0]};
   const char *miss = NULL;
   struct hk_cs cs = {.type = HK_CS_VDM};
   gfx->render.zls_first_cs = &cs;
   gfx->render.color_written = 1;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   struct agx_draw strip = {.b = agx_3d(4, 1, 1)};
   check_cover_write_notes();
   dyn->cb.attachments[0].blend_enable = true;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!cs.anatomy_cover_miss && !cs.cover_draw.mask);
   dev->cover_notes = true;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(blend)"));
   dyn->cb.attachments[0].blend_enable = false;
   dyn->cb.attachments[0].write_mask = 7;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(write_mask)"));
   dyn->cb.attachments[0].write_mask = 0xf;
   cs.anatomy_cover_miss = NULL;
   dyn->vp.scissors[0].extent.width--;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   hk_g17p_elide_untouched_color(cmd, &cs);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(scissor)"));
   dyn->vp.scissors[0].extent.width++;
   cs.anatomy_cover_miss = NULL;
   dev->cover_notes = false;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!gfx->render.color_covered && cs.cover_draw.mask == 1);
   hk_g17p_elide_untouched_color(cmd, &cs);
   const enum agx_bg_eot_op expected_bg =
      agx_chip_hal300_path(dev->dev.chip) ? AGX_BG_CLEAR : AGX_BG_EOT_NONE;
   CHECK(cs.cover_draw.bg.usc && background_op == expected_bg);
   check_undefined_store_beside_cover(cmd, strip, expected_bg);
   CHECK(hk_cover_background(&cs, false, &miss) == &cs.cr.bg.main);
   cs.m5_continued_pass = true;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   cs.m5_continued_pass = false;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cover_draw.bg);
   /* The same recording must reload after a host edit or unmap. */
   vertices[3][0] = 0.5f;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   vertices[3][0] = 1;
   vertices[3][2] = 2;
   CHECK(hk_cover_evaluate(&cs.cover_draw) != NULL);
   vertices[3][2] = 0;
   vertices[3][3] = 0;
   struct hk_cover_detail detail = {0};
   struct hk_cover_order debug = {.detail = &detail};
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "transform"));
   CHECK(strstr(detail.text, "w<=0 v=3"));
   vertices[3][3] = 1;
   vertices[3][2] = -0.5f;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "coverage"));
   CHECK(strstr(detail.text, "z_clip"));
   struct hk_cover_draw negative = cs.cover_draw;
   negative.negative_one_to_one = true;
   CHECK(!hk_cover_evaluate(&negative));
   vertices[3][2] = 0;
   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] *= 3;
      vertices[i][1] *= 3;
      vertices[i][3] = 3;
   }
   CHECK(!hk_cover_evaluate(&cs.cover_draw));
   vertices[3][0] = nextafterf(3, 0);
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "coverage"));
   CHECK(strstr(detail.text, "ndc_bbox="));
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   mem.cover_mapped = false;
   CHECK(hk_cover_evaluate(&cs.cover_draw) != NULL);
   mem.cover_mapped = true;
   check_rg16_depth_load(cmd, strip);
   check_slab_copy(cmd, &cs.cover_draw, vertices);
   check_private_uploads(cmd);
   check_staging_reuse(cmd);
   check_static_copy(cmd, &buffers[0], vertices, strip);
   check_cover_shadow_reclaim_and_retirement(cmd);
   check_cover_cross_queue_waits_and_suballoc(cmd);
   check_cover_v5_slab_retention(cmd);
   check_cover_v6_vec3_slab_hardening(cmd);
   check_cover_v7_protected_quad_floor(cmd);
   struct hk_cover_draw d = cs.cover_draw;
   d.required = HK_VS_COVER_WINDING_CCW;
   CHECK(hk_cover_evaluate(&d) != NULL);
   d.required = HK_VS_COVER_WINDING_CW;
   d.shape = HK_VS_COVER_QUAD4_FAN;
   CHECK(hk_cover_evaluate(&d) != NULL);
   vertices[2][0] = 1;
   vertices[3][0] = -1;
   CHECK(hk_cover_evaluate(&d) == NULL);
   vertices[2][0] = -1;
   vertices[3][0] = 1;
   d.shape = HK_VS_COVER_TRI3;
   d.first = 4;
   d.count = 3;
   CHECK(hk_cover_evaluate(&d) == NULL);
   d.shape = HK_VS_COVER_QUAD6_LIST;
   d.first = 7;
   d.count = 6;
   CHECK(hk_cover_evaluate(&d) == NULL);
   d.first++;
   CHECK(hk_cover_evaluate(&d) != NULL);

   for (unsigned i = 0; i < 2; ++i) {
      memcpy(slab.indices, i ? (void *)i32 : (void *)i16,
             i ? sizeof(i32) : sizeof(i16));
      struct agx_draw list = agx_draw_indexed(
         6, 1, 1, -1, 0, buffers[1].vk.device_address, i ? sizeof(i32) : sizeof(i16),
         i ? AGX_INDEX_SIZE_U32 : AGX_INDEX_SIZE_U16, false);
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) == NULL);
      CHECK(hk_cover_evaluate(&d) == NULL);
      d.bias = -2;
      CHECK(hk_cover_evaluate(&d) != NULL);
      list.restart = true;
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) != NULL);
      list.restart = false;
      list.start++;
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) != NULL);
   }
   gfx->vb[0].range++;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   gfx->vb[0].range--;
   const VkFormat formats[] = {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
                               VK_FORMAT_R16G16B16A16_SNORM};
   for (unsigned k = 0; k < ARRAY_SIZE(formats); ++k) {
      vi.attributes[0].format = formats[k];
      dyn->vi_binding_strides[0] = k ? 8 : 4;
      for (unsigned i = 0; i < 4; ++i) {
         uint8_t *out = (uint8_t *)vertices + i * dyn->vi_binding_strides[0];
         uint16_t xy[] = {i & 1 ? 0x3c00 : 0xbc00, i & 2 ? 0x3c00 : 0xbc00};
         int16_t sn[] = {i & 1 ? 32767 : -32768, i & 2 ? 32767 : -32767, 0, 32767};
         if (!k)
            memcpy(out, xy, 4);
         else if (k == 1)
            memcpy(out, clip_quad[i], 8);
         else
            memcpy(out, sn, 8);
      }
      CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK(!hk_cover_evaluate(&d));
      memset(vertices, 0, 2 * (k == 1 ? 2 : 1));
      CHECK(hk_cover_evaluate(&d));
   }
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   dyn->vi_binding_strides[0] = 16;
   vi.attributes[0].format = VK_FORMAT_R32G32B32A32_UINT;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   vi.attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
   vi.attributes[0].offset = 4;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   vi.attributes[0].offset = 0;
   dyn->vi_binding_strides[0] = 1024;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) == NULL);
   CHECK(hk_cover_evaluate(&d) != NULL);
   dyn->vi_binding_strides[0] = 16;

   p = matrix_position(false);
   CHECK(p.program.count == 12 && p.components == 3);
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .stride = 16, .array_size = 1,
   };
   struct hk_buffer_address addr = {.base_addr = buffers[2].vk.device_address, .size = 64};
   struct hk_descriptor_set set = {
      .layout = layout, .mapped_ptr = &addr, .size = sizeof(addr),
   };
   gfx->descriptors.sets[0] = &set;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) == NULL);
   CHECK(hk_cover_evaluate(&d) == NULL);

   /* A non-dyadic projection rounds to the exact edge. Contraction with
    * a nonzero translation can give a different result and must fail. */
   for (unsigned i = 0; i < 4; ++i)
      vertices[i][0] *= 3;
   mat[0] = 1.0f / 3;
   CHECK(!hk_cover_evaluate(&d));
   CHECK(!fesetround(FE_DOWNWARD));
   CHECK(!strcmp(hk_cover_evaluate_ordered(&d, debug), "transform"));
   CHECK(strstr(detail.text, "rounding_mode"));
   CHECK(!fesetround(FE_TONEAREST));
   mat[0] = nextafterf(mat[0], 0);
   CHECK(hk_cover_evaluate(&d));
   mat[0] = 1.0f / 3;
   mat[12] = 1;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&d, debug), "transform"));
   CHECK(strstr(detail.text, "contraction"));
   mat[12] = 0;
   mat[0] = 1;
   memcpy(vertices, clip_quad, sizeof(clip_quad));

   for (unsigned bytes = 0; bytes < 2; ++bytes) {
      for (unsigned form = INDEX_MUL; form <= INDEX_DYNAMIC; ++form) {
         struct hk_vs_position_note note = {0};
         struct hk_vs_position test = flat_matrix_position_ex(
            false, bytes, HK_VS_Z_NONE, 0, false, !bytes && form == INDEX_CLAMP,
            false, form, &note);
         if (form == INDEX_DYNAMIC) {
            CHECK(!test.components && note.vs_miss_reason == HK_POS_COEFFICIENT);
            CHECK(note.coeff_op == 1 + nir_num_opcodes +
                  (bytes ? nir_intrinsic_load_ubo : nir_intrinsic_load_deref));
            CHECK((bytes ? note.ubo_off_op : note.deref_idx_op) ==
                  1 + nir_num_opcodes + nir_intrinsic_load_vertex_id);
         } else {
            CHECK(test.components == 3 && test.program.loads[0] == 0xffff);
            struct hk_cover_draw proof;
            CHECK(!hk_cover_record(cmd, &proof, &test, strip, HK_VS_COVER_QUAD4_STRIP, 0));
            CHECK(!hk_cover_evaluate(&proof));
            if (form == INDEX_BASE) {
               CHECK(test.ubos[0].instance_stride == 192);
               struct agx_draw inst = strip;
               inst.start_instance = 1;
               CHECK(hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               addr.size = sizeof(slab.matrices);
               memcpy(slab.matrices[3], mat, 64);
               CHECK(!hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               CHECK(proof.ubos[0].offset == 768 + 192 && !hk_cover_evaluate(&proof));
               slab.matrices[3][0] = 0;
               CHECK(hk_cover_evaluate(&proof));
               inst.start_instance = UINT32_MAX;
               CHECK(hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               addr.size = 64;
            }
         }
      }
   }
   struct hk_vs_position_note rejected = {0};
   CHECK(!tree_position(BAD_COEFF, &rejected).components);
   CHECK(rejected.term_miss == HK_TERM_OP && rejected.term_row == 0 &&
         rejected.coeff_op == 1 + nir_op_fsqrt);
   struct hk_cover_draw proof;
   struct hk_vs_position duplicate = matrix_position(true);
   CHECK(!hk_cover_record(cmd, &proof, &duplicate, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(hk_cover_evaluate(&proof));
   duplicate = tree_position(DUP_COLUMN, NULL);
   CHECK(!hk_cover_record(cmd, &proof, &duplicate, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(hk_cover_evaluate(&proof));

   struct hk_vs_position divide = tree_position(DIVIDE, NULL);
   CHECK(!hk_cover_record(cmd, &proof, &divide, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(!hk_cover_evaluate(&proof));
   mat[0] = 2;
   CHECK(!strcmp(hk_cover_evaluate(&proof), "coverage"));
   mat[0] = 3;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "transform"));
   CHECK(strstr(detail.text, "divisor") && strstr(detail.text, "b=3"));
   mat[0] = 1;
   mat[5] = 0;
   CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
   mat[5] = 1;
   divide.program.ops[0].a = HK_POS_FIRST_OP;
   CHECK(hk_cover_record(cmd, &proof, &divide, strip, HK_VS_COVER_QUAD4_STRIP, 0));

   for (unsigned separate = 0; separate < 2; ++separate) {
      struct hk_vs_position stages = two_stage_position(separate, 0, NULL);
      CHECK(stages.components == 4 && stages.program.count == 34);
      CHECK(stages.program.words == 32 && !!stages.program.loads[1] == separate);
      const struct hk_position_program *prog = &stages.program;
      for (unsigned c = 0; c < 4; ++c) {
         CHECK(prog->output[c] >= HK_POS_FIRST_OP);
         struct hk_position_instr root = prog->ops[prog->output[c] - HK_POS_FIRST_OP];
         CHECK(root.op == (c < 2 ? HK_POS_MUL : HK_POS_FMA));
         if (c < 2) {
            CHECK(root.a >= HK_POS_FIRST_OP && root.b >= HK_POS_FIRST_OP);
            CHECK(prog->ops[root.a - HK_POS_FIRST_OP].op == HK_POS_FMA);
            CHECK(prog->ops[root.b - HK_POS_FIRST_OP].op == HK_POS_FMA);
         }
      }
      struct hk_buffer_address second = addr;
      second.base_addr += 64;
      struct hk_descriptor_set vp = set;
      vp.mapped_ptr = &second;
      if (separate)
         gfx->descriptors.sets[1] = &vp;
      else
         addr.size = 128;
      memcpy(slab.matrices[1], mat, 64);
      float *project = slab.matrices[1];
      mat[0] = 1024;
      mat[12] = 512;
      project[0] = 1.0f / 1024;
      project[12] = -0.5f;
      CHECK(!hk_cover_record(cmd, &proof, &stages, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK(!hk_cover_evaluate(&proof));
      /* Op 33 adds 1 * -5.00017881 to a rounded 5.01017952.
       * Fusing the product carried by C changes Z, but neither result
       * clips a vertex. Exercise the full two-stage position program. */
      CHECK(prog->output[2] == HK_POS_FIRST_OP + 33);
      struct hk_position_instr *z = &proof.program.ops[33];
      SWAP(z->a, z->b);
      mat[14] = 3;
      project[10] = 1.6700598f;
      project[14] = -5.00017881f;
      const float c = 5.01017952f;
      CHECK((float)(3.0 * project[10]) == c);
      CHECK(fmaf(3, project[10], project[14]) != c + project[14]);
      CHECK(!hk_cover_evaluate(&proof));
      /* At the near plane the unfused result is zero and the other
       * contraction is negative. Only the [-W,W] convention admits it. */
      project[14] = -c;
      CHECK(fmaf(3, project[10], -c) < 0);
      CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "coverage"));
      CHECK(strstr(detail.text, "z_clip"));
      proof.negative_one_to_one = true;
      CHECK(!hk_cover_evaluate(&proof));
      proof.negative_one_to_one = false;
      proof.depth_clip_disabled = true;
      CHECK(!hk_cover_evaluate(&proof));
      proof.depth_clip_disabled = false;
      mat[14] = 0;
      project[10] = 1;
      project[14] = 0;
      project[0] *= 0.5f;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "coverage"));
      project[0] *= 2;
      project[15] = -1;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      project[15] = 1;
      /* This addend would disappear even in a double, before projection. */
      mat[12] = 0x1p-70f;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      mat[0] = NAN;
      CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "transform"));
      CHECK(strstr(detail.text, "non_finite") && strstr(detail.text, "off=768") &&
            strstr(detail.text, stages.ubos[0].set ? "ubo=1" : "ubo=0"));
      mat[0] = 1;
      mat[12] = 0;
      project[1] = INFINITY;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      if (separate)
         second.size--;
      else
         addr.size--;
      CHECK(hk_cover_record(cmd, &proof, &stages, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      addr.size = 64;
      gfx->descriptors.sets[1] = NULL;
   }
   CHECK(two_stage_position(false, 30, NULL).program.count == HK_POS_OPS);
   CHECK(!two_stage_position(false, 31, &rejected).components);
   CHECK(rejected.term_miss == HK_TERM_LIMIT);
   for (unsigned form = PAIRS; form <= INLINE; ++form) {
      struct hk_vs_position tree = tree_position(form, NULL);
      CHECK(tree.program.count && tree.components == (form == XY_CONSTANT ? 2 : 4));
      CHECK(!hk_cover_record(cmd, &proof, &tree, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      if (form == COEFF_PRODUCT || form == COEFF_SUM)
         mat[0] = mat[5] = 0.5f;
      CHECK(!hk_cover_evaluate(&proof));
      mat[0] = (form == COEFF_PRODUCT || form == COEFF_SUM) ? 0.25f : 0.5f;
      CHECK((hk_cover_evaluate(&proof) == NULL) == (form == INLINE));
      if (form == COEFF_SUM || form == SCALED_ROW) {
         mat[0] = 0.1f;
         CHECK(!strcmp(hk_cover_evaluate(&proof),
                       form == COEFF_SUM ? "transform" : "coverage"));
      }
      mat[0] = mat[5] = 1;
   }
   for (unsigned form = 0; form < 3; ++form) {
      struct hk_vs_position flip = flat_matrix_position_ex(
         false, form == 1, HK_VS_Z_ZERO_W, 0, true, form == 2, form == 1,
         INDEX_MUL, NULL);
      CHECK(flip.components == (form == 1 ? 4 : 3) && flip.ubos[0].offset == 0);
      struct hk_cover_draw flipped;
      CHECK(!hk_cover_record(cmd, &flipped, &flip, strip, HK_VS_COVER_QUAD4_STRIP,
                             HK_VS_COVER_WINDING_CCW));
      CHECK(!hk_cover_evaluate(&flipped));
      flipped.required = HK_VS_COVER_WINDING_CW;
      CHECK(!strcmp(hk_cover_evaluate(&flipped), "winding"));
   }
   CHECK(!flat_matrix_position(false, false, HK_VS_Z_NONE, -1).components);
   CHECK(!flat_matrix_position(false, false, HK_VS_Z_NONE, 1 << 28).components);
   CHECK(!flat_matrix_position(false, true, HK_VS_Z_NONE, 1 << 28).components);
   CHECK(flat_matrix_position(true, true, HK_VS_Z_NONE, 4).ubos[0].offset == 64);
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   const struct hk_vs_position saved_pos = hw_vs->info.vs.position;
   for (unsigned mode = HK_VS_Z_NONE; mode <= HK_VS_Z_SAT; ++mode) {
      const bool rows = mode == HK_VS_Z_ZERO_W;
      struct hk_vs_position flat = flat_matrix_position(
         rows, mode == HK_VS_Z_SAT, mode, 0);
      CHECK(flat.components == 3 && flat.ubos[0].offset == 0);
      hw_vs->info.vs.position = flat;
      struct hk_cs pass = {.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &pass;
      struct agx_draw invalid = strip;
      invalid.b.count[1] = 2;
      hk_g17p_note_first_draw(cmd, &pass, invalid);
      CHECK(!pass.cover_draw.mask);
      invalid = strip;
      invalid.start_instance = 1;
      hk_g17p_note_first_draw(cmd, &pass, invalid);
      CHECK(!pass.cover_draw.mask);
      hk_g17p_note_first_draw(cmd, &pass, strip);
      CHECK(pass.cover_draw.mask == 1);
      hk_g17p_elide_untouched_color(cmd, &pass);
      const enum agx_bg_eot_op expected_bg =
         agx_chip_hal300_path(dev->dev.chip) ? AGX_BG_CLEAR : AGX_BG_EOT_NONE;
      CHECK(pass.cover_draw.bg.usc && background_op == expected_bg);
      CHECK(hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg);
      float *translate_z = &mat[rows ? 11 : 14];
      *translate_z = -0.5f;
      CHECK((hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg) ==
            (mode != HK_VS_Z_NONE));
      *translate_z = 1.5f;
      CHECK((hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg) ==
            (mode == HK_VS_Z_ZERO_W || mode == HK_VS_Z_SAT));
      *translate_z = 0;
   }
   hw_vs->info.vs.position = saved_pos;
   gfx->render.zls_first_cs = &cs;

   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] = i & 1;
      vertices[i][1] = i >> 1;
   }
   mat[0] = mat[5] = 2;
   mat[12] = mat[13] = -1;
   CHECK(hk_cover_evaluate(&d) == NULL);
   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] *= 1024;
      vertices[i][1] *= 512;
   }
   mat[0] /= 1024;
   mat[5] /= 512;
   CHECK(hk_cover_evaluate(&d) == NULL);
   mat[0] *= 0.5f;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mat[0] *= 2;
   mat[1] = 1.0f / 1024;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mat[1] = 0;
   mem.cover_mapped = false;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mem.cover_mapped = true;
   addr.size--;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   addr.size++;
   set.update_after_bind = true;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   set.update_after_bind = false;
   strip.start_instance = 1;
   /* load_instance_id alone is relative to firstInstance. */
   CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(!hk_cover_evaluate(&d));

   strip.start_instance = 0;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_pipeline_layout pl = {
      .base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT, .set_count = 1,
      .set_layouts[0] = &layout->vk,
   };
   struct hk_descriptor_set *dynamic =
      calloc(1, sizeof(*dynamic) + sizeof(dynamic->dynamic_buffers[0]));
   CHECK(dynamic);
   dynamic->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   dynamic->layout = layout;
   dynamic->dynamic_buffers[0] = addr;
   layout->vk.dynamic_descriptor_count = 1;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
   VkDescriptorSet handle = hk_descriptor_set_to_handle(dynamic);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   memcpy(slab.matrices[1], mat, 64);
   memcpy(slab.matrices[2], mat, 64);
   slab.matrices[2][0] *= 0.5f;
   desc->buffer_active = BITFIELD_BIT(1);
   for (uint32_t off = 64; off <= 256; off += 64) {
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&pl), 0, 1,
                               &handle, 1, &off);
      miss = hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0);
      if (off == 256) {
         CHECK(miss && !strcmp(miss, "bounds"));
      } else {
         CHECK(!miss && d.ubos[0].offset == 768 + off);
         CHECK((hk_cover_evaluate(&d) == NULL) == (off == 64));
      }
   }
   desc->buffer_active |= 1;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   desc->buffer_active &= ~1u;

   struct hk_push_descriptor_set push = {0};
   desc->push[0] = &push;
   layout->vk.dynamic_descriptor_count = 0;
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   layout->binding[0].offset = 16;
   layout->non_variable_descriptor_buffer_size = 32;
   p.ubos[0].push_ubo = hk_cover_push_ubo(layout, p.ubos[0].binding);
   CHECK(p.ubos[0].push_ubo == 17);
   VkDescriptorBufferInfo bi = {.buffer = hk_buffer_to_handle(&buffers[2]),
                                .range = 64};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1, .pBufferInfo = &bi,
   };
   VkPushDescriptorSetInfoKHR pi = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .layout = vk_pipeline_layout_to_handle(&pl),
      .descriptorWriteCount = 1, .pDescriptorWrites = &write,
   };
   for (unsigned i = 0; i < 2; ++i) {
      bi.offset = 64 * (i + 1);
      hk_CmdPushDescriptorSet2KHR(cb, &pi);
      CHECK(desc->push_active & 1);
      CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK((hk_cover_evaluate(&d) == NULL) == (i == 0));
   }
   /* The descriptor was snapped at recording, the matrix is read at
    * submission. A later write through another binding vetoes the draw. */
   memcpy(slab.matrices[2], mat, 64);
   CHECK(!hk_cover_evaluate(&d));
   mem.has_image_binding = true;
   CHECK(!strcmp(hk_cover_evaluate(&d), "image_alias"));
   mem.has_image_binding = false;
   dev->cover_physical_writes = true;
   CHECK(!strcmp(hk_cover_evaluate(&d), "bda"));
   dev->cover_physical_writes = false;
   CHECK(!hk_cover_evaluate(&d));
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   CHECK(!hk_cover_push_ubo(layout, p.ubos[0].binding));
   hk_CmdPushDescriptorSet2KHR(cb, &pi);
   CHECK(!mem.cover_gpu_written);
   CHECK(!strcmp(hk_cover_evaluate(&d), "gpu_written"));
   CHECK(!hk_cover_range_miss(&mem, 768, 128));
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   /* The output shares the slab with the live fullscreen vertex buffer.
    * Fill the gap between the two address descriptors and test both edges. */
   VkDeviceSize xfb_offset = 16, xfb_size = 48;
   hk_CmdBindTransformFeedbackBuffersEXT(cb, 0, 1, &out, &xfb_offset, &xfb_size);
   CHECK(hk_cover_range_miss(&mem, 16, 48));
   CHECK(!hk_cover_range_miss(&mem, 80, 176));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   layout->vk.flags = 0;
   layout->binding[0].offset = 0;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   layout->vk.dynamic_descriptor_count = 1;
   bi = (VkDescriptorBufferInfo){.buffer = out, .offset = 192, .range = 16};
   write.dstSet = handle;
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   CHECK(hk_cover_range_miss(&mem, 255, 1));
   CHECK(!hk_cover_range_miss(&mem, 80, 112));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   struct hk_buffer_view view = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER_VIEW,
      .vk.buffer = &output.vk, .vk.offset = 128, .vk.range = 16,
   };
   VkBufferView view_handle = hk_buffer_view_to_handle(&view);
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   layout->binding[0].stride = HK_MAX_DESCRIPTOR_SIZE;
   layout->descriptor_generation = agx_chip_descriptor_generation(dev->dev.chip);
   dynamic->mapped_ptr = record;
   dynamic->size = sizeof(record);
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   write.pTexelBufferView = &view_handle;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   CHECK(hk_cover_range_miss(&mem, 127, 2));
   CHECK(!hk_cover_range_miss(&mem, 144, 48));
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cover_draw.bg);
   hk_sync_note_buffer_destroy(dev, &output);

   /* A new alias cannot forget old writes. A storage-capable binding alone
    * must leave the original draw valid until a storage descriptor is made. */
   struct hk_buffer alias = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = 320, .vk.usage = pooled,
   };
   output_bind.buffer = hk_buffer_to_handle(&alias);
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   struct hk_cover_input input;
   CHECK(!strcmp(hk_cover_bind(dev, &input, (struct hk_addr_range){va.addr, 64},
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, va.addr),
                 "gpu_written"));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   layout->binding[0].stride = sizeof(struct hk_storage_buffer_address);
   bi = (VkDescriptorBufferInfo){.buffer = output_bind.buffer, .offset = 256,
                                 .range = VK_WHOLE_SIZE};
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   hk_sync_note_buffer_destroy(dev, &alias);
   CHECK(!strcmp(hk_cover_evaluate(&cs.cover_draw), "gpu_written"));
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   CHECK(!mem.cover_gpu_written);

   /* Acceleration structures may be anywhere in a pooled buffer. That alone
    * doesn't write it, but a build or a copy of one must veto the memory, even
    * if the buffer has no device address. */
   mem.cover_bda = false;
   alias.vk.device_address = 0;
   alias.vk.size = 64;
   alias.vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
   output_bind.memoryOffset = 640;
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   CHECK(!hk_cover_range_miss(&mem, 640, 64));
   CHECK(mem.cover_bda);
   input = (struct hk_cover_input){&mem, 640, 64};
   CHECK(!hk_cover_input_miss(input));
   dev->cover_physical_writes = true;
   CHECK(!strcmp(hk_cover_input_miss(input), "bda"));
   dev->cover_physical_writes = false;
   hk_sync_note_buffer_destroy(dev, &alias);

   /* A high usage bit must survive the 64-bit mask check. */
   alias.vk.device_address = 0;
   alias.vk.size = 64;
   alias.vk.usage |= VK_BUFFER_USAGE_2_MEMORY_DECOMPRESSION_BIT_EXT;
   output_bind.memoryOffset = 512;
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   hk_sync_note_buffer_destroy(dev, &alias);
   CHECK(!strcmp(hk_cover_range_miss(&mem, 512, 64), "usage"));
   hk_cover_address_write(dev, va.addr + sizeof(slab), 16);
   CHECK(dev->cover_physical_writes);
   dev->cover_physical_writes = false;
   dev->vk.enabled_features.descriptorBuffer = false;
   dev->vk.enabled_features.accelerationStructure = false;
   util_dynarray_fini(&mem.cover_writes);

   desc->push[0] = NULL;
   desc->sets[0] = NULL;
   desc->buffer_active = desc->push_active = desc->push_dirty = 0;
   free(dynamic);
   free(layout);
   for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i)
      hk_sync_note_buffer_destroy(dev, &buffers[i]);
   rb_tree_remove(&dev->cover_inputs, &mem.cover_node);
   simple_mtx_destroy(&mem.shader_reach.lock);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   gfx->vb[0] = (struct hk_addr_range){0};
   gfx->render.zls_first_cs = saved_cs;
   dyn->vi = NULL;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   gfx->shaders[MESA_SHADER_VERTEX] = saved;
   hk_api_shader_destroy(&dev->vk, &vs->vk, &dev->vk.alloc);
}

/* Bounds that cover [0, 1] must leave the pass's depth/stencil tracking, and
 * so its load and store, exactly as without the test. */
static void
check_identity_depth_bounds(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cmd && cs);
   cmd->vk.base.device = &dev->vk;
   struct hk_rendering_state *r = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const VkImageAspectFlags z = VK_IMAGE_ASPECT_DEPTH_BIT;
   const VkImageAspectFlags s = VK_IMAGE_ASPECT_STENCIL_BIT;
   r->active_depth = r->active_stencil = true;
   r->depth_att.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   r->stencil_att.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   r->g17p_zls_elide_mask = z | s;

   /* Every depth test, write, compare and stencil state. */
   for (unsigned bits = 0; bits < (1u << 4); ++bits) {
      dyn->ds.depth.test_enable = bits & 1;
      dyn->ds.depth.write_enable = bits & 2;
      dyn->ds.depth.compare_op =
         bits & 4 ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_GREATER;
      dyn->ds.stencil.test_enable = bits & 8;

      VkImageAspectFlags touched[3], written[3];
      struct hk_g17p_bind_tail_dyn_state snap[3];
      memset(snap, 0, sizeof(snap));
      for (unsigned i = 0; i < 3; ++i) {
         dyn->ds.depth.bounds_test.enable = i > 0;
         dyn->ds.depth.bounds_test.min = i == 2 ? 0.125f : 0.0f;
         dyn->ds.depth.bounds_test.max = 1.0f;
         CHECK(hk_draw_needs_depth_bounds_test(r, dyn) == (i == 2));
         r->g17p_zls_touched = r->g17p_zls_written = 0;
         hk_g17p_note_depth_use(cmd);
         touched[i] = r->g17p_zls_touched;
         written[i] = r->g17p_zls_written;
         hk_g17p_bind_tail_dyn_capture(dyn, &snap[i]);
      }
      CHECK(touched[0] == touched[1] && written[0] == written[1]);
      CHECK(touched[2] == (touched[0] | z) && written[2] == written[0]);
      CHECK(!memcmp(&snap[0], &snap[1], sizeof(snap[0])));
      CHECK(memcmp(&snap[0], &snap[2], sizeof(snap[0])));
   }

   /* A pass whose only depth use is [0, 1] bounds loads and stores no depth. */
   dyn->ds.depth.test_enable = dyn->ds.stencil.test_enable = false;
   dyn->ds.depth.bounds_test.min = 0.0f;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   list_inithead(&cmd->control_streams);
   list_addtail(&cs->node, &cmd->control_streams);
   r->zls_first_cs = cs;
   cs->type = HK_CS_VDM;
   cs->cr.depth.buffer = 0x10000;
   agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = cfg.z_store = true;
   }
   hk_g17p_zls_elide(cmd, r->g17p_zls_elide_mask & ~r->g17p_zls_touched);
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   CHECK(!zls.z_load && !zls.z_store && !cs->cr.depth.buffer);

   /* Without a depth attachment the test passes whatever the bounds. */
   dyn->ds.depth.bounds_test.min = 0.5f;
   CHECK(hk_draw_needs_depth_bounds_test(r, dyn));
   r->active_depth = false;
   CHECK(!hk_draw_needs_depth_bounds_test(r, dyn));

   free(cs);
   free(cmd);
}

static void
check_stencil_depth_store_elision(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cmd && cs);
   cmd->vk.base.device = &dev->vk;
   struct hk_rendering_state *r = &cmd->state.gfx.render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const VkImageAspectFlags z = VK_IMAGE_ASPECT_DEPTH_BIT;
   const VkImageAspectFlags s = VK_IMAGE_ASPECT_STENCIL_BIT;
   r->active_depth = r->active_stencil = true;
   r->depth_att.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   r->stencil_att.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   r->g17p_zls_elide_mask = z | s;
   r->g17p_zls_elide_store_mask = z | s;

   /* 1. rasterizer_discard_enable skips all depth/stencil reads and writes. */
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->rs.rasterizer_discard_enable = true;
   dyn->ds.depth.test_enable = true;
   dyn->ds.depth.write_enable = true;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_REPLACE, .pass = VK_STENCIL_OP_REPLACE,
             .depth_fail = VK_STENCIL_OP_REPLACE, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 1,
   };
   dyn->ds.stencil.back = dyn->ds.stencil.front;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == 0 && r->g17p_zls_written == 0);
   dyn->rs.rasterizer_discard_enable = false;

   /* 2. Face culling applies to polygons, never to points, lines, or GS/TES/MS. */
   dyn->ds.depth.write_enable = false;
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_KEEP,
             .depth_fail = VK_STENCIL_OP_KEEP, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 1,
   };
   dyn->ds.stencil.back = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_REPLACE, .pass = VK_STENCIL_OP_REPLACE,
             .depth_fail = VK_STENCIL_OP_REPLACE, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 2,
   };
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == (z | s) && r->g17p_zls_written == 0);

   /* Same cull_mode on POINT_LIST or LINE_LIST must keep back face active. */
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_written == s);

   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_written == s);

   /* Bound geometry shader disables polygon culling inference. */
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   struct hk_api_shader dummy_gs = {0};
   cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = &dummy_gs;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_written == s);
   cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = NULL;

   /* FRONT_AND_BACK culling on triangles skips all Z/S touches and writes;
    * on LINE_LIST it still touches and writes. */
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == 0 && r->g17p_zls_written == 0);
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == (z | s) && r->g17p_zls_written == s);
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;

   /* 3. COMPARE_OP_EQUAL with REPLACE on pass/depth_fail and full compare_mask
    *    reads stencil (keeps s_load) but does not write stencil (elides s_store). */
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_REPLACE,
             .depth_fail = VK_STENCIL_OP_REPLACE, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 0x3,
   };
   dyn->ds.stencil.back = dyn->ds.stencil.front;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == (z | s) && r->g17p_zls_written == 0);

   list_inithead(&cmd->control_streams);
   list_addtail(&cs->node, &cmd->control_streams);
   r->zls_first_cs = cs;
   cs->type = HK_CS_VDM;
   cs->cr.depth.buffer = 0x10000;
   cs->cr.stencil.buffer = 0x20000;
   agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = cfg.z_store = true;
      cfg.s_load = cfg.s_store = true;
   }
   const VkImageAspectFlags elide_store =
      r->g17p_zls_elide_store_mask & r->g17p_zls_touched & ~r->g17p_zls_written;
   CHECK(elide_store == (z | s));
   hk_g17p_zls_elide_store(cmd, elide_store);
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   CHECK(zls.z_load && !zls.z_store && zls.s_load && !zls.s_store);

   /* 4. COMPARE_OP_NEVER for depth still touches depth (keeps z_load so the
    *    test still rejects) but never writes depth and never reaches op.pass. */
   dyn->ds.depth.test_enable = true;
   dyn->ds.depth.write_enable = true;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_NEVER;
   dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   dyn->ds.stencil.front.op.fail = VK_STENCIL_OP_REPLACE;
   dyn->ds.stencil.front.op.depth_fail = VK_STENCIL_OP_KEEP;
   dyn->ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   dyn->ds.stencil.back = dyn->ds.stencil.front;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == z && r->g17p_zls_written == 0);

   /* With depth test disabled, op.depth_fail is unreachable. */
   dyn->ds.depth.test_enable = false;
   dyn->ds.stencil.front.op.depth_fail = VK_STENCIL_OP_REPLACE;
   dyn->ds.stencil.front.op.pass = VK_STENCIL_OP_KEEP;
   dyn->ds.stencil.back = dyn->ds.stencil.front;
   r->g17p_zls_touched = r->g17p_zls_written = 0;
   hk_g17p_note_depth_use(cmd);
   CHECK(r->g17p_zls_touched == 0 && r->g17p_zls_written == 0);

   free(cs);
   free(cmd);
}

static void
check_chip(enum agx_chip chip, unsigned clusters)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(instance && pdev && dev && cmd);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = clusters;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   cmd->vk.base.device = &dev->vk;
   check_later_stream_draw(cmd);
   check_identity_depth_bounds(dev);
   check_stencil_depth_store_elision(dev);
   if (agx_chip_agx3_path(chip)) {
      for (unsigned mode = FIXED_1X; mode <= FORCE_SAMPLE; ++mode) {
         check_depth_only_variant(dev, cmd, mode);
         while (bo_count)
            free(bos[--bo_count].bo._map);
      }
      cmd->vk.dynamic_graphics_state = (struct vk_dynamic_graphics_state){0};
   }

   if (agx_chip_agx3_path(chip))
      check_vs_prolog_mask(dev);
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);
   dev->rodata.bo = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);

   struct agx_bo *ioto = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->ioto = (struct hk_ioto_arena){
      .bo = ioto, .map = ioto->_map, .base = ioto->va->addr, .capacity = ioto->size,
   };
   struct agx_bo *usc = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->uploader.usc = (struct hk_uploader){
      .map = usc->_map, .base = usc->va->addr, .capacity = usc->size,
      .cpu_cached = true,
   };
   struct agx_bo *data = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->uploader.main = (struct hk_uploader){
      .map = data->_map, .base = data->va->addr, .capacity = data->size,
      .cpu_cached = true,
   };

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   struct hk_image image = {.vk.samples = VK_SAMPLE_COUNT_1_BIT};
   struct hk_image_view view = {.vk = {
      .image = &image.vk,
      .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
      .format = format,
   }};
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   gfx->render = (struct hk_rendering_state){
      .area.extent = {32, 32},
      .cr = {.width = 32, .height = 32, .layers = 1, .whole_attachments = true},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {.iview = &view, .vk_format = format,
                      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                      .store_op = VK_ATTACHMENT_STORE_OP_STORE},
      .tilebuffer = hk_tilebuffer_layout(dev, &format, sizeof(format), 1, 1,
                                         false, false, BITFIELD_BIT(0)),
   };
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = dyn->vp.scissor_count = 1;
   dyn->vp.viewports[0] = (VkViewport){.width = 32, .height = 32, .maxDepth = 1};
   dyn->vp.scissors[0] = gfx->render.area;
   dyn->ms.rasterization_samples = dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = BITFIELD_BIT(0);
   dyn->cb.attachments[0].write_mask = 0xf;
   gfx->fast_link_fs.app_color_written = BITFIELD_BIT(0);

   struct hk_api_shader *vs = fullscreen_vs(dev);
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_square);
   CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
          (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
           HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
         (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
   check_draw(cmd, OPAQUE);
   check_draw(cmd, TERMINATE);
   check_draw(cmd, DEMOTE);

   /* Shared opaque FS for coverage-prover matrix tests. */
   struct hk_api_shader *opaque_fs = color_fs(dev, OPAQUE);
   gfx->shaders[MESA_SHADER_FRAGMENT] = opaque_fs;
   struct hk_cs stream = {.type = HK_CS_VDM};
   gfx->render.zls_first_cs = &stream;

   dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
   check_buffered_draws(cmd);

   /* Raw load_vertex_id depends on firstVertex: non-zero start must not cover. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 3});
   CHECK(gfx->render.color_covered == 0);

   /* Zero instances never covers. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 0, 1)});
   CHECK(gfx->render.color_covered == 0);

   /* Non-zero start_instance and multi-instance still cover when VS ignores
    * instance system values. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(
      cmd, &stream,
      (struct agx_draw){.b = agx_3d(3, 2, 1), .start_instance = 7});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   /* Winding / cull_mode checks for fullscreen_vs: vertices (-1,-1),(3,-1),(-1,3)
    * have positive clip-space cross (+16 => CW for positive vp.height). */
   dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);

   /* Negative viewport height (DX12 Y-flip) flips framebuffer winding to CCW. */
   dyn->vp.viewports[0] = (VkViewport){.y = 32, .width = 32, .height = -32, .maxDepth = 1};
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);

   dyn->vp.viewports[0] = (VkViewport){.width = 32, .height = 32, .maxDepth = 1};
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;

   /* Stencil test with COMPARE_OP_ALWAYS on both faces cannot reject fragments. */
   gfx->render.stencil_att.iview = &view;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   dyn->ds.stencil.back.op.compare = VK_COMPARE_OP_ALWAYS;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);
   dyn->ds.stencil.test_enable = false;
   gfx->render.stencil_att.iview = NULL;

   /* DX12 SV_VertexID pattern (gl_VertexIndex - gl_BaseVertex) is proven
    * independent of firstVertex, so draw.start != 0 still elides LOAD. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "sv_vertex_id tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *sv_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = sv_vs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
              HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
            (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
             HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 12});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      hk_api_shader_destroy(&dev->vk, &sv_vs->vk, &dev->vk.alloc);
   }

   /* 4-vertex TRIANGLE_STRIP fullscreen quad: (-1,-1),(1,-1),(-1,1),(1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad strip");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 2), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.5f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *qvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = qvs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_QUAD4_STRIP_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
              HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
            (HK_VS_COVER_QUAD4_STRIP_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
             HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
      CHECK(!(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask & HK_VS_COVER_TRI3_BIT));

      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
      dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(4, 1, 1), .start = 8});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(!gfx->render.color_covered);
      dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;

      /* 3 vertices of a quad strip only draws half the screen: must not cover. */
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      /* Wrong topology (TRIANGLE_LIST with 4 verts) must not cover. */
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      dyn->rs.cull_mode = VK_CULL_MODE_NONE;
      hk_api_shader_destroy(&dev->vk, &qvs->vk, &dev->vk.alloc);
   }

   /* 4-vertex TRIANGLE_FAN fullscreen quad: (-1,-1),(1,-1),(1,1),(-1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad fan");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 2)),
         nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(
         &b, nir_ige_imm(&b, id, 2),
         nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *fvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = fvs;
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
            HK_VS_COVER_QUAD4_FAN_BIT);
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
      dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(!gfx->render.color_covered);
      dyn->rs.cull_mode = VK_CULL_MODE_NONE;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.color_covered);
      hk_api_shader_destroy(&dev->vk, &fvs->vk, &dev->vk.alloc);
   }

   /* 6-vertex TRIANGLE_LIST fullscreen quad:
    * (-1,-1),(1,-1),(-1,1) and (-1,1),(1,-1),(1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad list");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *is_hi_x = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 4)),
         nir_ieq_imm(&b, id, 5));
      nir_def *is_hi_y = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 2), nir_ieq_imm(&b, id, 3)),
         nir_ieq_imm(&b, id, 5));
      nir_def *x = nir_bcsel(&b, is_hi_x, nir_imm_float(&b, 1.0f),
                             nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, is_hi_y, nir_imm_float(&b, 1.0f),
                             nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *lvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = lvs;
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
            HK_VS_COVER_QUAD6_LIST_BIT);
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(6, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      hk_api_shader_destroy(&dev->vk, &lvs->vk, &dev->vk.alloc);
   }

   /* Partial 4-vertex quad covering only [-1, 0.5] x [-1, 1]: must NOT qualify. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "partial quad");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0),
                             nir_imm_float(&b, 0.5f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 2), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *pvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = pvs;
      CHECK(!hk_bound_hw_vs(gfx)->info.vs.covers_clip_square);
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask == 0);
      hk_api_shader_destroy(&dev->vk, &pvs->vk, &dev->vk.alloc);
   }

   /* Mixed CLEAR + LOAD MRT pass: RT0 is LOAD_OP_CLEAR with a non-zero clear
    * value, RT1 is LOAD_OP_LOAD and covered by the first draw. RT1's load must
    * be elided to CLEAR while RT0 keeps CLEAR. */
   {
      const VkFormat mrt_fmts[2] = {format, format};
      struct hk_rendering_state saved_render = gfx->render;
      const VkRenderingAttachmentInfo mrt_atts[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&view),
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&view),
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      const VkRenderingInfo mrt_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = saved_render.area,
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = mrt_atts,
      };
      gfx->render.color_att_count = 2;
      hk_attachment_init(&gfx->render.color_att[0], &mrt_atts[0]);
      memcpy(gfx->render.color_att[0].clear_colour, &mrt_atts[0].clearValue,
             sizeof(gfx->render.color_att[0].clear_colour));
      hk_attachment_init(&gfx->render.color_att[1], &mrt_atts[1]);
      gfx->render.tilebuffer = hk_tilebuffer_layout(
         dev, mrt_fmts, sizeof(VkFormat), 2, 1, false, false, 0x3);
      struct hk_cs mrt_stream = {.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &mrt_stream;
      mrt_stream.cr.bg.main =
         hk_build_bg_eot(cmd, &mrt_info, false, false, false, NULL);
      CHECK(mrt_stream.cr.bg.main.usc);
      const uint64_t mrt_load_usc = mrt_stream.cr.bg.main.usc;
      /* Mixed CLEAR+LOAD may reorder reloads before clears in the BG key. */
      CHECK((background_ops[0] == AGX_BG_CLEAR &&
             background_ops[1] == AGX_BG_LOAD) ||
            (background_ops[0] == AGX_BG_LOAD &&
             background_ops[1] == AGX_BG_CLEAR));

      gfx->shaders[MESA_SHADER_VERTEX] = vs;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->cb.color_write_enables = 0x3;
      dyn->cb.attachments[1].write_mask = 0xf;
      gfx->fast_link_fs.app_color_written = 0x3;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &mrt_stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0x3);
      gfx->render.color_written = 0x3;
      hk_g17p_elide_untouched_color(cmd, &mrt_stream);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(mrt_stream.cr.bg.main.usc != mrt_load_usc);
      const enum agx_bg_eot_op mrt_elided_bg =
         agx_chip_hal300_path(dev->dev.chip) ? AGX_BG_CLEAR : AGX_BG_EOT_NONE;
      CHECK(background_ops[0] == mrt_elided_bg);
      CHECK(background_ops[1] == mrt_elided_bg);

      /* Partial-coverage MRT: RT0 CLEAR uncovered + RT1 LOAD covered must keep
       * RT0 as AGX_BG_CLEAR while eliding RT1 to DONT_CARE (NONE / CLEAR). */
      mrt_stream = (struct hk_cs){.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &mrt_stream;
      mrt_stream.cr.bg.main =
         hk_build_bg_eot(cmd, &mrt_info, false, false, false, NULL);
      CHECK(mrt_stream.cr.bg.main.usc);
      const uint64_t mrt_partial_usc = mrt_stream.cr.bg.main.usc;
      dyn->cb.color_write_enables = 0x2;
      dyn->cb.attachments[0].write_mask = 0x0;
      dyn->cb.attachments[1].write_mask = 0xf;
      gfx->fast_link_fs.app_color_written = 0x2;
      gfx->render.color_covered = 0;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &mrt_stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0x2);
      gfx->render.color_written = 0x3;
      hk_g17p_elide_untouched_color(cmd, &mrt_stream);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(mrt_stream.cr.bg.main.usc != mrt_partial_usc);
      CHECK(background_ops[0] == AGX_BG_CLEAR);
      CHECK(background_ops[1] == mrt_elided_bg);

      /* Covered CLEAR + STORE_OP_NONE: non-HAL300 drops the clear to
       * AGX_BG_EOT_NONE without re-enabling AGX_BG_LOAD via the STORE_OP_NONE
       * workaround; HAL300 keeps its existing clear program untouched. */
      const VkRenderingAttachmentInfo clear_none_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view),
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      };
      const VkRenderingInfo clear_none_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = saved_render.area,
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &clear_none_att,
      };
      gfx->render.color_att_count = 1;
      hk_attachment_init(&gfx->render.color_att[0], &clear_none_att);
      memcpy(gfx->render.color_att[0].clear_colour, &clear_none_att.clearValue,
             sizeof(gfx->render.color_att[0].clear_colour));
      gfx->render.tilebuffer = saved_render.tilebuffer;
      struct hk_cs clear_none_stream = {.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &clear_none_stream;
      clear_none_stream.cr.bg.main =
         hk_build_bg_eot(cmd, &clear_none_info, false, false, false, NULL);
      CHECK(clear_none_stream.cr.bg.main.usc);
      const uint64_t clear_none_usc = clear_none_stream.cr.bg.main.usc;
      CHECK(background_op == AGX_BG_CLEAR);
      dyn->cb.color_write_enables = 0x1;
      dyn->cb.attachments[0].write_mask = 0xf;
      gfx->fast_link_fs.app_color_written = 0x1;
      gfx->render.color_covered = 0;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &clear_none_stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0x1);
      gfx->render.color_written = 0x1;
      hk_g17p_elide_untouched_color(cmd, &clear_none_stream);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      if (agx_chip_hal300_path(dev->dev.chip)) {
         CHECK(clear_none_stream.cr.bg.main.usc == clear_none_usc);
         CHECK(background_op == AGX_BG_CLEAR);
      } else {
         CHECK(clear_none_stream.cr.bg.main.usc != clear_none_usc);
         CHECK(background_op == AGX_BG_EOT_NONE);
      }
      gfx->render = saved_render;
   }

   /* Shrinking unused colour tilebuffer to 0B (DONT_CARE/DONT_CARE and
    * elided LOAD/STORE with no colour draws) drops imageblock allocation and
    * enables ZLS_DEPTH_ONLY on single-sample depth-only passes. */
   {
      struct hk_rendering_state saved_render = gfx->render;
      const VkRenderingAttachmentInfo dd_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&view),
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      };
      gfx->render.color_att_count = 1;
      hk_attachment_init(&gfx->render.color_att[0], &dd_att);
      gfx->render.color_written = 0;
      gfx->render.color_read = false;
      gfx->render.color_tib_touched = false;
      gfx->render.view_mask = 0;
      gfx->render.layer_count = 1;
      gfx->render.flags = 0;
      gfx->render.tilebuffer = saved_render.tilebuffer;

      struct hk_cs dd_stream = {
         .type = HK_CS_VDM,
         .tib = saved_render.tilebuffer,
      };
      dd_stream.tib.nr_samples = 1;
      dd_stream.tile_resources.imageblock_bytes =
         dd_stream.tib.tile_size * dd_stream.tib.sample_size_B;
      gfx->render.zls_first_cs = &dd_stream;

      /* Positive case: DONT_CARE/DONT_CARE with no colour writes/reads. */
      CHECK(hk_g17p_shrink_unused_color_tib(cmd, &dd_stream));
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(dd_stream.tib.sample_size_B == 0);
      CHECK(dd_stream.tib.logical_format[0] == PIPE_FORMAT_NONE);
      CHECK(dd_stream.tib.tile_size == saved_render.tilebuffer.tile_size);
      CHECK(!dd_stream.render_pack_has_full_programs);
      CHECK(dd_stream.render_pack_elided == 0);
      if (agx_chip_g17_m5(dev->dev.chip)) {
         CHECK(dd_stream.tile_resources.imageblock_bytes == 0);
         CHECK(dd_stream.tile_resources.multisample_bytes == 0);
      }

      /* Already 0B: idempotent no-op. */
      CHECK(!hk_g17p_shrink_unused_color_tib(cmd, &dd_stream));

      /* Negative control 1: draw touched colour tilebuffer. */
      struct hk_cs touched_stream = {
         .type = HK_CS_VDM,
         .tib = saved_render.tilebuffer,
      };
      touched_stream.tib.nr_samples = 1;
      gfx->render.zls_first_cs = &touched_stream;
      gfx->render.color_tib_touched = true;
      CHECK(!hk_g17p_shrink_unused_color_tib(cmd, &touched_stream));
      CHECK(touched_stream.tib.sample_size_B == saved_render.tilebuffer.sample_size_B);
      gfx->render.color_tib_touched = false;

      /* Negative control 2: LOAD_OP_CLEAR is not unused. */
      gfx->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(!hk_g17p_shrink_unused_color_tib(cmd, &touched_stream));
      CHECK(touched_stream.tib.sample_size_B == saved_render.tilebuffer.sample_size_B);

      /* Negative control 3: unelided LOAD/STORE is not unused. */
      gfx->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      gfx->render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
      CHECK(!hk_g17p_shrink_unused_color_tib(cmd, &touched_stream));

      /* Positive case 2: elided LOAD/STORE shrinks to 0B and clears
       * render_pack_has_full_programs / render_pack_elided. */
      touched_stream.render_pack_elided = 0x1;
      touched_stream.render_pack_has_full_programs = true;
      CHECK(hk_g17p_shrink_unused_color_tib(cmd, &touched_stream));
      CHECK(touched_stream.tib.sample_size_B == 0);
      CHECK(touched_stream.tib.logical_format[0] == PIPE_FORMAT_NONE);
      CHECK(!touched_stream.render_pack_has_full_programs);
      CHECK(touched_stream.render_pack_elided == 0);

      /* Negative control 4: multisampled stream stays untouched. */
      struct hk_cs ms_stream = {
         .type = HK_CS_VDM,
         .tib = saved_render.tilebuffer,
      };
      ms_stream.tib.nr_samples = 4;
      gfx->render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      gfx->render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      gfx->render.zls_first_cs = &ms_stream;
      CHECK(!hk_g17p_shrink_unused_color_tib(cmd, &ms_stream));

      gfx->render = saved_render;
   }

   /* Negative-Z fullscreen triangle (z = -0.5, w = 1.0): sets
    * HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT; rejected under default [0,1] depth
    * clip, accepted with negativeOneToOne or depthClampEnable. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "neg z tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, -0.5f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *nz_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = nz_vs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT)) ==
            (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT));
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->vp.depth_clip_negative_one_to_one = false;
      dyn->rs.depth_clamp_enable = false;
      dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      dyn->vp.depth_clip_negative_one_to_one = true;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      dyn->vp.depth_clip_negative_one_to_one = false;
      dyn->rs.depth_clamp_enable = true;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      dyn->rs.depth_clamp_enable = false;
      hk_api_shader_destroy(&dev->vk, &nz_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   /* Depth overwrite coverage: COMPARE_OP_ALWAYS + depthWriteEnable=true sets
    * depth_covered on a full-area LOAD depth attachment; COMPARE_OP_LESS does
    * not. */
   {
      gfx->render.active_depth = true;
      gfx->render.depth_att = (struct hk_attachment){
         .iview = &view,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      dyn->ds.depth.test_enable = true;
      dyn->ds.depth.write_enable = true;
      dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.depth_covered);

      dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.depth_covered);

      /* Depth attachment flags (e.g. feedback loop / local read) refuse. */
      dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
      gfx->render.depth_att.flags = VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.depth_covered);

      dyn->ds.depth.test_enable = false;
      dyn->ds.depth.write_enable = false;
      gfx->render.depth_att.iview = NULL;
      gfx->render.depth_att.flags = 0;
      gfx->render.active_depth = false;
   }

   /* Cross-term independence check: gl_Position shifts by
    * (firstVertex * firstInstance), so each parameter alone folds when the
    * other is 0, but joint independence is NOT proven and a draw with both
    * start != 0 and start_instance != 0 must be refused. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "cross term tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *fv = nir_load_first_vertex(&b);
      nir_def *bi = nir_load_base_instance(&b);
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), fv);
      nir_def *cross = nir_u2f32(&b, nir_imul(&b, fv, bi));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_fadd(&b, nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo),
                            cross);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *ct_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = ct_vs;
      const uint8_t m = hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask;
      CHECK(m & HK_VS_COVER_INDEP_FIRST_VERTEX_BIT);
      CHECK(m & HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT);
      CHECK(!(m & HK_VS_COVER_INDEP_BOTH_BIT));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 4});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream,
         (struct agx_draw){.b = agx_3d(3, 1, 1), .start_instance = 5});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream,
         (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 4, .start_instance = 5});
      CHECK(gfx->render.color_covered == 0);
      hk_api_shader_destroy(&dev->vk, &ct_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   /* 6-vertex TRIANGLE_LIST quad whose shared diagonal matches in NDC but NOT
    * in raw clip-space (x, y, w) (w=1 vs w=2): must NOT qualify. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "mismatched w quad");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *is_hi_x = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 4)),
         nir_ieq_imm(&b, id, 5));
      nir_def *is_hi_y = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 2), nir_ieq_imm(&b, id, 3)),
         nir_ieq_imm(&b, id, 5));
      nir_def *scale = nir_bcsel(&b, nir_ige_imm(&b, id, 3),
                                 nir_imm_float(&b, 2.0f), nir_imm_float(&b, 1.0f));
      nir_def *x = nir_fmul(&b, nir_bcsel(&b, is_hi_x, nir_imm_float(&b, 1.0f),
                                          nir_imm_float(&b, -1.0f)), scale);
      nir_def *y = nir_fmul(&b, nir_bcsel(&b, is_hi_y, nir_imm_float(&b, 1.0f),
                                          nir_imm_float(&b, -1.0f)), scale);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f), scale),
                    0xf);
      struct hk_api_shader *mw_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = mw_vs;
      CHECK(!(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
              HK_VS_COVER_QUAD6_LIST_BIT));
      hk_api_shader_destroy(&dev->vk, &mw_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   hk_api_shader_destroy(&dev->vk, &opaque_fs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &vs->vk, &dev->vk.alloc);
   hk_cmd_buffer_release_bos(cmd, &dev->dev);
   util_dynarray_fini(&cmd->large_bos);
   free(cmd->retained_set);
   agx_bg_eot_cleanup(&dev->bg_eot);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(cmd);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

static void
check_agx2_early_reject(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);

   const struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 1,
   };

   /* 1. Read-only depth test (depth_write = false): must NOT fold static_tests,
    * and must allow read-only early reject in the prolog. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2 discard readonly depth");
      b.shader->info.internal = false;
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 0.5f),
                       nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0,
                       .io_semantics.num_slots = 1,
                       .src_type = nir_type_float32);
      b.shader->info.io_lowered = true;
      hk_preprocess_nir_internal(dev->vk.physical, b.shader);
      nir_shader_gather_info(b.shader, b.impl);

      const struct vk_depth_stencil_state ds = {
         .depth = {
            .test_enable = true,
            .write_enable = false,
            .compare_op = VK_COMPARE_OP_LESS,
         },
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
      };
      struct hk_api_shader *fs = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &fs) == VK_SUCCESS);
      struct hk_shader *main = hk_fs_variant(fs, 1);
      CHECK(main && main->b.info.writes_sample_mask);
      CHECK(!main->info.fs.static_tests);
      CHECK(hk_g17p_fs_may_read_only_early_reject(dev, main));

      VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
      struct vk_dynamic_graphics_state dyn = {
         .ms = {.rasterization_samples = 1, .sample_mask = 1},
         .ds = ds,
         .cb = {
            .color_write_enables = 1,
            .attachments[0] = {
               .blend_enable = false,
               .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_color_blend_factor = VK_BLEND_FACTOR_ZERO,
               .color_blend_op = VK_BLEND_OP_ADD,
               .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
               .alpha_blend_op = VK_BLEND_OP_ADD,
               .write_mask = 0xf,
            },
         },
         .cal.color_map[0] = 0,
      };
      struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .color_formats = &color_fmt,
         .color_formats_stride = sizeof(color_fmt),
         .color_att_count = 1,
         .active_color_mask = 1,
         .depth_attachment = true,
      };
      /* Unblended full-write-mask PUNCH_THROUGH must not run prolog early-Z/S
       * reject (keeps HSR and avoids losing prior tile color on discard). */
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Trivial no-op blend (ONE, ZERO, ADD) stays PUNCH_THROUGH as well. */
      dyn.cb.attachments[0].blend_enable = true;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Real alpha blend reads TIB -> TRANSLUCENT_PUNCH_THROUGH -> allowed. */
      dyn.cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
      dyn.cb.attachments[0].dst_color_blend_factor =
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 4, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, true));

      /* Partial color write mask on unblended RT also reads TIB -> allowed. */
      dyn.cb.attachments[0].blend_enable = false;
      dyn.cb.attachments[0].write_mask = 0x7;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.attachments[0].write_mask = 0xf;

      /* Reading logic op (XOR) reads TIB -> allowed; COPY does not. */
      dyn.cb.logic_op_enable = true;
      dyn.cb.logic_op = VK_LOGIC_OP_COPY;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.logic_op = VK_LOGIC_OP_XOR;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.logic_op_enable = false;

      /* Stencil-only read-only reject follows the same TIB-read rule. */
      dyn.ds.depth.test_enable = false;
      dyn.ds.stencil.test_enable = true;
      dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
      dyn.ds.stencil.back.op.compare = VK_COMPARE_OP_EQUAL;
      in.depth_attachment = false;
      in.stencil_attachment = true;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.attachments[0].blend_enable = true;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Read-only early-reject prolog itself marks uses_fbfetch_output so the
       * linker keeps TRANSLUCENT_PUNCH_THROUGH and blocks HSR promotion. */
      {
         nir_builder pb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "early_reject_prolog");
         struct agx_fs_prolog_key pkey = {
            .api_sample_mask = 0xff,
            .run_zs_tests = true,
            .nr_samples = 1,
         };
         agx_nir_fs_prolog(&pb, &pkey);
         CHECK(pb.shader->info.fs.uses_fbfetch_output);
         ralloc_free(pb.shader);
      }
      hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
   }

   /* 2. Depth-writing static pipeline: folds static_tests and disables
    * read-only early reject. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2 discard depth write");
      b.shader->info.internal = false;
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
      b.shader->info.io_lowered = true;
      hk_preprocess_nir_internal(dev->vk.physical, b.shader);
      nir_shader_gather_info(b.shader, b.impl);

      const struct vk_depth_stencil_state ds = {
         .depth = {
            .test_enable = true,
            .write_enable = true,
            .compare_op = VK_COMPARE_OP_LESS,
         },
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
      };
      struct hk_api_shader *fs = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &fs) == VK_SUCCESS);
      struct hk_shader *main = hk_fs_variant(fs, 1);
      CHECK(main && main->b.info.writes_sample_mask);
      CHECK(main->info.fs.static_tests);
      CHECK(!hk_g17p_fs_may_read_only_early_reject(dev, main));
      hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
   }

   agx_bg_eot_cleanup(&dev->bg_eot);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

/* A fragment shader that reads color input attachment 0, discards and writes
 * color 0, compiled with a descriptor set layout holding that attachment. */
static struct hk_api_shader *
local_read_fs(struct hk_device *dev)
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
      .type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .stride = hk_sampled_image_descriptor_layout(generation).stride,
   };
   set->non_variable_descriptor_buffer_size = set->binding[0].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "local read cutout");
   b.shader->info.internal = false;
   nir_variable *ia = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT), "ia");
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
   nir_def *prior = nir_image_deref_input_attachment_load(
      &b, 4, 32, &nir_build_deref_var(&b, ia)->def, nir_imm_ivec2(&b, 0, 0),
      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_SUBPASS, .dest_type = nir_type_float32,
      .base = 0, .range = 1);
   nir_store_var(&b, out, nir_vec4(&b, nir_channel(&b, prior, 2),
                                   nir_channel(&b, prior, 1),
                                   nir_channel(&b, prior, 0),
                                   nir_imm_float(&b, 0.5f)), 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_descriptor_set_layout *layouts[] = {&set->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct hk_api_shader *fs = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &dev->vk.enabled_features,
                           &dev->vk.alloc, &fs) == VK_SUCCESS);
   free(set);
   return fs;
}

static bool
same_part(const struct agx_shader_part *a, const struct agx_shader_part *b)
{
   return a->info.main_size == b->info.main_size &&
          !memcmp((const uint8_t *)a->binary + a->info.main_offset,
                  (const uint8_t *)b->binary + b->info.main_offset,
                  a->info.main_size);
}

/* A blended cutout with a read-only stencil test rejects hidden fragments in
 * its prolog. That must not cost it the tile-read program: the draw follows a
 * by-region barrier in the same pass, and any other program makes the driver
 * split the pass to read the attachment from memory (issue #3554). */
static void
check_local_read_early_reject(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
      dev, &format, sizeof(format), 1, 1, false, false, BITFIELD_BIT(0));
   struct vk_dynamic_graphics_state dyn;
   vk_dynamic_graphics_state_init(&dyn);
   dyn.ms.rasterization_samples = 1;
   dyn.ms.sample_mask = 1;
   dyn.cb.attachment_count = 1;
   dyn.cb.color_write_enables = 1;
   dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
      .blend_enable = true,
      .src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dst_color_blend_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .color_blend_op = VK_BLEND_OP_ADD,
      .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
      .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
      .alpha_blend_op = VK_BLEND_OP_ADD,
      .write_mask = 0xf,
   };
   dyn.ds.depth.test_enable = false;
   dyn.ds.depth.bounds_test.enable = false;
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
   dyn.ds.stencil.back.op.compare = VK_COMPARE_OP_EQUAL;
   dyn.ds.stencil.front.op.pass = dyn.ds.stencil.back.op.pass =
      VK_STENCIL_OP_KEEP;
   dyn.ds.stencil.front.op.fail = dyn.ds.stencil.back.op.fail =
      VK_STENCIL_OP_KEEP;
   dyn.ds.stencil.front.op.depth_fail = dyn.ds.stencil.back.op.depth_fail =
      VK_STENCIL_OP_KEEP;
   const struct hk_fs_link_inputs in = {
      .dyn = &dyn,
      .tib = &tib,
      .color_formats = &format,
      .color_formats_stride = sizeof(format),
      .color_att_count = 1,
      .active_color_mask = 1,
      .stencil_attachment = true,
   };

   struct hk_api_shader *api = local_read_fs(dev);
   struct hk_shader *fs = hk_fs_variant(api, 1);
   CHECK(fs->local_read_nir);

   for (unsigned tested = 0; tested < 2; ++tested) {
      dyn.ds.stencil.test_enable = tested;
      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      /* The early reject itself has to stay. */
      CHECK(key.prolog.run_zs_tests == tested);
      CHECK(key.epilog.link.already_ran_zs == tested);
      CHECK(key.local_read.enabled);

      struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
      CHECK(linked && linked->uses_local_read_tile);
      agx_unpack(NULL, &linked->b.fragment_control, FRAGMENT_CONTROL, fc);
      CHECK(fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
   }

   /* With the tests already run the program only kills, so it may not be the
    * one that runs them. */
   {
      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      BITSET_DECLARE(partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
      hk_fs_tile_partitions(dev, &key.epilog, partitions);
      struct agx_shader_part *parts[2];
      for (unsigned i = 0; i < ARRAY_SIZE(parts); ++i) {
         key.epilog.link.already_ran_zs = i;
         parts[i] = hk_g17p_local_read_inline_epilog_part(
            dev, fs, &key.epilog, &key.local_read, partitions);
         CHECK(parts[i]);
      }
      CHECK(!same_part(parts[0], parts[1]));
      for (unsigned i = 0; i < ARRAY_SIZE(parts); ++i) {
         free(parts[i]->binary);
         ralloc_free(parts[i]);
      }
   }

   /* Any other prolog still rules the tile-read program out. */
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_fs_link_inputs other = in;
      other.statistics = i == 0;
      other.cull_distance_size = i == 1;
      other.line_stipple = i == 2;
      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &other, &key, true));
      CHECK(!key.local_read.enabled);
   }
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);

   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

/* A multisampled fragment shader with early_fragment_tests, an SSBO write, and
 * sample-rate subpassLoad() reading color input attachment 0. */
static struct hk_api_shader *
local_read_msaa_force_early_ssbo_fs(struct hk_device *dev, unsigned samples)
{
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + 2 * sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = generation;
   set->native_sampler_indices = agx_chip_native_agx3(dev->dev.chip);
   set->binding_count = 2;
   set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = hk_sampled_image_descriptor_layout(generation).stride,
   };
   const uint32_t ssbo_off =
      ALIGN_POT(set->binding[0].stride, sizeof(struct hk_storage_buffer_address));
   set->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = ssbo_off,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   set->non_variable_descriptor_buffer_size = ssbo_off + set->binding[1].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "local read msaa force early");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = true;
   nir_variable *ia = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS_MS, false, GLSL_TYPE_FLOAT),
      "ia");
   ia->data.descriptor_set = 0;
   ia->data.binding = 0;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *sid = nir_load_sample_id(&b);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo = nir_load_vulkan_descriptor(
      &b, 2, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo_deref =
      nir_build_deref_cast(&b, ssbo, nir_var_mem_ssbo, glsl_uint_type(), 4);
   nir_store_deref(&b, ssbo_deref, sid, 0x1);
   b.shader->info.num_ssbos = 1;

   nir_def *prior = nir_image_deref_input_attachment_load(
      &b, 4, 32, &nir_build_deref_var(&b, ia)->def, nir_imm_ivec2(&b, 0, 0),
      sid, nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_SUBPASS_MS,
      .dest_type = nir_type_float32, .base = 0, .range = 1);
   nir_def *scale = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, sid), 0.1f),
                                 0.5f);
   nir_store_var(&b, out,
                 nir_vec4(&b, nir_fmul(&b, nir_channel(&b, prior, 0), scale),
                          nir_channel(&b, prior, 1), nir_channel(&b, prior, 2),
                          nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_multisample_state ms = {
      .rasterization_samples = samples,
      .sample_shading_enable = true,
      .min_sample_shading = 1.0f,
      .sample_mask = (uint16_t)BITFIELD_MASK(samples),
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms};
   struct vk_descriptor_set_layout *layouts[] = {&set->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct hk_api_shader *fs = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &fs) == VK_SUCCESS);
   free(set);
   return fs;
}

/* Early fragment tests + buffer write + 2x/4x MSAA local_read must keep the
 * on-chip tile-read program across all-ones, partial, and zero pSampleMask on
 * M3/M4 (G15S/G16G/G17P) and M5 (G17S). pSampleMask is folded into the
 * forced-early update so all-ones, partial, and zero produce distinct
 * programs, while 0xffffffff matches BITFIELD_MASK(samples). */
static void
check_local_read_force_early_msaa_api_mask(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   const unsigned sample_counts[] = {2u, 4u};
   for (unsigned s = 0; s < ARRAY_SIZE(sample_counts); ++s) {
      const unsigned samples = sample_counts[s];
      const unsigned full_mask = BITFIELD_MASK(samples);
      const unsigned partial_mask = samples == 2u ? 0x1u : 0x5u;
      const unsigned masks[] = {full_mask, UINT32_MAX, partial_mask, 0x0u};

      struct hk_api_shader *api =
         local_read_msaa_force_early_ssbo_fs(dev, samples);
      struct hk_shader *fs = hk_fs_variant(api, samples);
      CHECK(fs && fs->local_read_nir);

      const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &format, sizeof(format), 1, samples, false, false,
         BITFIELD_BIT(0));
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = samples;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &format,
         .color_formats_stride = sizeof(format),
         .color_att_count = 1,
         .active_color_mask = 1,
         .depth_attachment = true,
      };

      struct agx_shader_part *parts[ARRAY_SIZE(masks)] = {NULL};
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         dyn.ms.sample_mask = masks[m];
         struct hk_fast_link_key_fs key;
         CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
         CHECK(key.local_read.enabled);

         struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
         CHECK(linked && linked->uses_local_read_tile);

         BITSET_DECLARE(partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
         hk_fs_tile_partitions(dev, &key.epilog, partitions);
         parts[m] = hk_g17p_local_read_inline_epilog_part(
            dev, fs, &key.epilog, &key.local_read, partitions);
         CHECK(parts[m]);
      }

      /* 0xffffffff (default NULL pSampleMask) matches BITFIELD_MASK(samples). */
      CHECK(same_part(parts[0], parts[1]));
      CHECK(!same_part(parts[0], parts[2]));
      CHECK(!same_part(parts[0], parts[3]));
      CHECK(!same_part(parts[2], parts[3]));
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         free(parts[m]->binary);
         ralloc_free(parts[m]);
      }
      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

static void
check_hal300_force_early_sample_shaded(enum agx_chip chip, unsigned samples,
                                       unsigned rt_count, bool expect_inline)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = generation;
   set->binding_count = 1;
   set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   set->non_variable_descriptor_buffer_size = set->binding[0].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hal300 force early msaa");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = true;

   nir_def *sid = nir_load_sample_id(&b);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo = nir_load_vulkan_descriptor(
      &b, 2, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo_deref =
      nir_build_deref_cast(&b, ssbo, nir_var_mem_ssbo, glsl_uint_type(), 4);
   nir_store_deref(&b, ssbo_deref, sid, 0x1);
   b.shader->info.num_ssbos = 1;

   nir_def *f = nir_u2f32(&b, sid);
   nir_def *col = nir_vec4(&b, f, f, f, nir_imm_float(&b, 1.0f));
   for (unsigned rt = 0; rt < rt_count; ++rt) {
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0 + rt;
      nir_store_var(&b, out, col, 0xf);
   }
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_multisample_state ms = {
      .rasterization_samples = samples,
      .sample_shading_enable = true,
      .min_sample_shading = 1.0f,
      .sample_mask = (uint16_t)(samples == 2 ? 0x1 : samples == 4 ? 0x5 : 0x55),
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms};
   struct vk_descriptor_set_layout *layouts[] = {&set->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &api) == VK_SUCCESS);
   free(set);

   struct hk_shader *fs = hk_fs_variant(api, samples);
   CHECK(fs);
   CHECK(fs->info.fs.m5_inline_sample_shading == expect_inline);

   /* Verify the fast-linked shader compiles cleanly with a partial pSampleMask
    * and suppresses the prolog API mask (since the main shader folds it). */
   VkFormat formats[8];
   for (unsigned rt = 0; rt < rt_count; ++rt)
      formats[rt] = expect_inline ? VK_FORMAT_R32G32B32A32_SFLOAT
                                  : VK_FORMAT_R8G8B8A8_UNORM;
   const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
      dev, formats, sizeof(formats[0]), rt_count, samples, false, false,
      BITFIELD_MASK(rt_count));
   struct vk_dynamic_graphics_state dyn;
   vk_dynamic_graphics_state_init(&dyn);
   dyn.ms.rasterization_samples = samples;
   dyn.ms.sample_mask = ms.sample_mask;
   dyn.cb.attachment_count = rt_count;
   dyn.cb.color_write_enables = BITFIELD_MASK(rt_count);
   for (unsigned rt = 0; rt < rt_count; ++rt)
      dyn.cb.attachments[rt] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
   const struct hk_fs_link_inputs in = {
      .dyn = &dyn,
      .tib = &tib,
      .color_formats = formats,
      .color_formats_stride = sizeof(formats[0]),
      .color_att_count = rt_count,
      .active_color_mask = BITFIELD_MASK(rt_count),
      .depth_attachment = true,
   };
   struct hk_fast_link_key_fs key;
   CHECK(hk_fs_link_key_build(dev, fs, &in, &key, false));
   CHECK(key.prolog.api_sample_mask == 0xff);
   struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
   CHECK(linked);
   CHECK(linked->b.bo != NULL);
   if (!expect_inline)
      CHECK(fs->b.info.binary_size > 0);

   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

/* Forced-early fragment shaders with memory writes must keep the entry
 * sample_mask update (writes_sample_mask=true, !early_z_testing) so TBDR HSR
 * cannot drop earlier writes behind a closer later opaque draw. Under
 * alpha-to-coverage (including with partial pSampleMask), the epilog keeps
 * already_ran_zs=true and TRANSLUCENT_PUNCH_THROUGH on both AGX2 and AGX3. */
static void
check_early_writes_memory_keeps_sample_mask(enum agx_chip chip,
                                            uint64_t features)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.features = features;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = generation;
   set->binding_count = 1;
   set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   set->non_variable_descriptor_buffer_size = set->binding[0].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "early wmem keeps sample mask");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = true;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *ssbo = nir_load_vulkan_descriptor(
      &b, 2, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo_deref =
      nir_build_deref_cast(&b, ssbo, nir_var_mem_ssbo, glsl_uint_type(), 4);
   nir_store_deref(&b, ssbo_deref, nir_imm_int(&b, 1), 0x1);
   b.shader->info.num_ssbos = 1;

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 0.0f), 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 0x1,
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms};
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
   struct vk_descriptor_set_layout *layouts[] = {&set->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &api) == VK_SUCCESS);
   free(set);

   CHECK(hk_fs_build_sample_variant(dev, api, 4) == VK_SUCCESS);
   struct hk_shader *fs1 = hk_fs_variant(api, 1);
   struct hk_shader *fs4 = hk_fs_variant(api, 4);
   CHECK(fs1 && fs4);
   CHECK(fs1->b.info.early_fragment_tests && fs1->b.info.writes_sample_mask);
   CHECK(fs4->b.info.early_fragment_tests && fs4->b.info.writes_sample_mask);

   const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const bool agx3 = agx_chip_agx3_path(chip);

   /* 1x plain & A2C */
   {
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, 1, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = 1;
      dyn.ms.sample_mask = 0x1;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs1, &in, &key, true));
      CHECK(!key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *plain = hk_get_fast_linked(dev, fs1, &key);
      CHECK(plain && plain->b.bo != NULL);
      agx_unpack(NULL, &plain->b.fragment_props, USC_FRAGMENT_PROPERTIES, fp);
      agx_unpack(NULL, &plain->b.fragment_control, FRAGMENT_CONTROL, fc);
      CHECK(!fp.early_z_testing);
      CHECK(fc.pass_type == AGX_PASS_TYPE_PUNCH_THROUGH);

      dyn.ms.alpha_to_coverage_enable = true;
      CHECK(hk_fs_link_key_build(dev, fs1, &in, &key, true));
      CHECK(!key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *a2c = hk_get_fast_linked(dev, fs1, &key);
      CHECK(a2c && a2c->b.bo != NULL);
      agx_unpack(NULL, &a2c->b.fragment_props, USC_FRAGMENT_PROPERTIES, a2c_fp);
      agx_unpack(NULL, &a2c->b.fragment_control, FRAGMENT_CONTROL, a2c_fc);
      CHECK(!a2c_fp.early_z_testing);
      CHECK(a2c_fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
   }

   /* 4x plain, partial pSampleMask=0x5, and A2C + pSampleMask=0x5 */
   {
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, 4, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = 4;
      dyn.ms.sample_mask = 0xf;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs4, &in, &key, true));
      CHECK(!key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *full = hk_get_fast_linked(dev, fs4, &key);
      CHECK(full && full->b.bo != NULL);
      agx_unpack(NULL, &full->b.fragment_props, USC_FRAGMENT_PROPERTIES, fp);
      agx_unpack(NULL, &full->b.fragment_control, FRAGMENT_CONTROL, fc);
      CHECK(!fp.early_z_testing);
      CHECK(fc.pass_type == AGX_PASS_TYPE_PUNCH_THROUGH);

      dyn.ms.sample_mask = 0x5;
      dyn.ms.alpha_to_coverage_enable = true;
      CHECK(hk_fs_link_key_build(dev, fs4, &in, &key, true));
      CHECK(!key.epilog.defer_api_sample_mask);
      CHECK(!key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      CHECK(key.prolog.api_sample_mask == (agx3 ? 0xff : 0x5));
      struct hk_linked_shader *pa2c = hk_get_fast_linked(dev, fs4, &key);
      CHECK(pa2c && pa2c->b.bo != NULL);
      agx_unpack(NULL, &pa2c->b.fragment_props, USC_FRAGMENT_PROPERTIES, pfp);
      agx_unpack(NULL, &pa2c->b.fragment_control, FRAGMENT_CONTROL, pfc);
      CHECK(!pfp.early_z_testing);
      CHECK(pfc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
   }

   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

/* Forced-early shaders without memory writes, discard, or Z/S exports use
 * hardware ISP early-Z on plain draws, and run Z/S tests once in the prolog
 * (with already_ran_zs=true on the epilog and no epilog deferral of
 * pSampleMask) whenever A2C, discard rectangles, or partial pSampleMask
 * disables hardware early-Z. */
static void
check_early_plain_prolog_zs(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "plain early prolog zs");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = true;

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.25f, 0.0f, 0.5f), 0xf);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 0x1,
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms};
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &api) == VK_SUCCESS);

   struct hk_shader *fs = hk_fs_variant(api, 1);
   CHECK(fs && fs->b.info.early_fragment_tests && !fs->b.info.writes_sample_mask);

   const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;

   /* 1x plain, A2C, and discard rectangles */
   {
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, 1, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = 1;
      dyn.ms.sample_mask = 0x1;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK(!key.prolog.run_zs_tests);
      CHECK(!key.epilog.link.already_ran_zs);
      struct hk_linked_shader *plain = hk_get_fast_linked(dev, fs, &key);
      CHECK(plain && plain->b.bo != NULL);
      agx_unpack(NULL, &plain->b.fragment_props, USC_FRAGMENT_PROPERTIES, fp);
      agx_unpack(NULL, &plain->b.fragment_control, FRAGMENT_CONTROL, fc);
      CHECK(fp.early_z_testing);
      CHECK(fc.pass_type == AGX_PASS_TYPE_OPAQUE);

      dyn.ms.alpha_to_coverage_enable = true;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK(key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *a2c = hk_get_fast_linked(dev, fs, &key);
      CHECK(a2c && a2c->b.bo != NULL);
      agx_unpack(NULL, &a2c->b.fragment_props, USC_FRAGMENT_PROPERTIES, a2c_fp);
      agx_unpack(NULL, &a2c->b.fragment_control, FRAGMENT_CONTROL, a2c_fc);
      CHECK(!a2c_fp.early_z_testing);
      CHECK(a2c_fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);

      dyn.ms.alpha_to_coverage_enable = false;
      struct hk_fs_link_inputs dr_in = in;
      dr_in.discard_rects = 1;
      CHECK(hk_fs_link_key_build(dev, fs, &dr_in, &key, true));
      CHECK(key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *dr = hk_get_fast_linked(dev, fs, &key);
      CHECK(dr && dr->b.bo != NULL);
      agx_unpack(NULL, &dr->b.fragment_props, USC_FRAGMENT_PROPERTIES, dr_fp);
      CHECK(!dr_fp.early_z_testing);
   }

   /* 4x partial pSampleMask and partial pSampleMask + A2C */
   {
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, 4, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = 4;
      dyn.ms.sample_mask = 0x5;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK(!key.epilog.defer_api_sample_mask);
      CHECK(key.prolog.api_sample_mask == 0x5);
      CHECK(key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *ms_partial = hk_get_fast_linked(dev, fs, &key);
      CHECK(ms_partial && ms_partial->b.bo != NULL);
      agx_unpack(NULL, &ms_partial->b.fragment_props, USC_FRAGMENT_PROPERTIES,
                 pfp);
      CHECK(!pfp.early_z_testing);

      dyn.ms.alpha_to_coverage_enable = true;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK(!key.epilog.defer_api_sample_mask);
      CHECK(key.prolog.api_sample_mask == 0x5);
      CHECK(key.prolog.run_zs_tests);
      CHECK(key.epilog.link.already_ran_zs);
      struct hk_linked_shader *ms_pa2c = hk_get_fast_linked(dev, fs, &key);
      CHECK(ms_pa2c && ms_pa2c->b.bo != NULL);
      agx_unpack(NULL, &ms_pa2c->b.fragment_control, FRAGMENT_CONTROL, pafc);
      CHECK(pafc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
   }

   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

/* Native AGX3B late-Z shaders with memory writes (!early_fragment_tests) must
 * keep deferring partial pSampleMask to the epilog so a prolog partial-kill
 * MOVMSK does not run ahead of the epilog's late store_zs_agx (which broke
 * samplemask_no_early_fragment_tests_depth_samples_{2,4} and M3 4x draws).
 * An empty mask must instead prevent the main part's memory writes. */
static void
check_late_writes_memory_defers_api_sample_mask(enum agx_chip chip)
{
   static const struct {
      unsigned samples;
      uint16_t mask;
      bool write_depth;
      bool dynamic_mask;
   } cases[] = {
      {1, 0, false, false},
      {1, 0, true, false},
      {2, 0, false, false},
      {2, 0, true, false},
      {2, 0x1, false, false},
      {2, 0x1, true, false},
      {2, 0x3, true, false},
      {2, 0x1, true, true},
      {4, 0, false, false},
      {4, 0, true, false},
      {4, 0xfff0, false, false}, /* Only bits outside the raster sample count. */
      {4, 0x5, false, false},
      {4, 0x5, true, false},
      {4, 0xf, true, false},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
      struct hk_instance *instance = calloc(1, sizeof(*instance));
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      CHECK(instance && pdev && dev);
      list_inithead(&instance->vk.debug_utils.callbacks);
      list_inithead(&instance->vk.debug_utils.instance_callbacks);
      mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
      pdev->vk.instance = &instance->vk;
      pdev->dev.chip = chip;
      pdev->dev.shader_base = UINT64_C(0x100000000);
      pdev->dev.params.num_clusters_total = 1;
      pdev->dev.params.num_cores_per_cluster = 10;
      dev->vk.base.device = &dev->vk;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      struct hk_descriptor_set_layout *set = calloc(
         1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
      CHECK(set);
      set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
      set->descriptor_generation = generation;
      set->binding_count = 1;
      set->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .array_size = 1,
         .offset = 0,
         .stride = sizeof(struct hk_storage_buffer_address),
      };
      set->non_variable_descriptor_buffer_size = set->binding[0].stride;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "late wmem defer api mask");
      b.shader->info.internal = false;
      b.shader->info.fs.early_fragment_tests = false;

      nir_def *idx = nir_vulkan_resource_index(
         &b, 2, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *ssbo = nir_load_vulkan_descriptor(
         &b, 2, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *ssbo_deref =
         nir_build_deref_cast(&b, ssbo, nir_var_mem_ssbo, glsl_uint_type(), 4);
      nir_store_deref(&b, ssbo_deref, nir_imm_int(&b, 1), 0x1);
      b.shader->info.num_ssbos = 1;

      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), 0xf);
      if (cases[ci].write_depth) {
         nir_variable *depth_out = nir_variable_create(
            b.shader, nir_var_shader_out, glsl_float_type(), "depth");
         depth_out->data.location = FRAG_RESULT_DEPTH;
         nir_store_var(&b, depth_out, nir_imm_float(&b, 0.5f), 0x1);
      }
      nir_shader_gather_info(b.shader, b.impl);

      struct vk_multisample_state ms = {
         .rasterization_samples = cases[ci].samples,
         .sample_mask = cases[ci].mask,
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms};
      if (cases[ci].dynamic_mask)
         BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK);
      struct vk_descriptor_set_layout *layouts[] = {&set->vk};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
         .set_layout_count = 1,
         .set_layouts = layouts,
      };
      struct hk_api_shader *api = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &api) == VK_SUCCESS);
      free(set);

      struct hk_shader *fs = hk_fs_variant(api, cases[ci].samples);
      CHECK(fs && fs->info.fs.writes_memory && !fs->b.info.early_fragment_tests);

      /* Late-test multisampled memory writers without a static full mask must
       * read draw.api_sample_mask into their helper-write guard; 1x and static
       * full-mask shaders skip that root read. Check on write_depth cases
       * where draw.no_epilog_discard is not read below draw.api_sample_mask. */
      const unsigned all = BITFIELD_MASK(cases[ci].samples);
      const unsigned mask = cases[ci].mask & all;
      const bool empty = mask == 0;
      const bool full = mask == all;
      if (cases[ci].write_depth) {
         const unsigned api_off =
            hk_root_descriptor_offset(draw.api_sample_mask);
         const bool reads_api_mask =
            fs->info.agx3_root_spans.end_B[0] > api_off &&
            fs->info.agx3_root_spans.start_B[0] <= api_off;
         const bool expect_api_mask =
            cases[ci].samples > 1 && (cases[ci].dynamic_mask || !full);
         CHECK(reads_api_mask == expect_api_mask);
      }

      const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, cases[ci].samples, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = cases[ci].samples;
      dyn.ms.sample_mask = cases[ci].mask;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK(key.epilog.defer_api_sample_mask == (!empty && !full));
      CHECK(key.epilog.api_sample_mask == mask);
      CHECK(key.prolog.api_sample_mask == (empty ? 0 : 0xff));
      CHECK(!key.prolog.run_zs_tests);
      struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
      CHECK(linked && linked->b.bo != NULL);

      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
      hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
      while (bo_count)
         free(bos[--bo_count].bo._map);
      free(dev);
      free(pdev);
      mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
      free(instance);
   }
}

/* End-to-end Vulkan GPL split ROV (interlock + color + late-Z / A2C / blend)
 * check through hk_compile_shader() -> hk_fs_link_key_build() ->
 * hk_get_fast_linked(). Decodes the linked AGX3 binary and verifies:
 *  - at most one 0x200 entry gate across the linked program,
 *  - zero duplicate pair-0 (0xc) waits across Main -> Epilog,
 *  - class 1 is never acquired after colour class pair 0 is already held,
 *  - no class is re-acquired after being released,
 *  - the final 0x200 release closes the linked program.
 */
static void
check_split_interlock_epilog_link(enum agx_chip chip)
{
   static const struct {
      unsigned samples;
      bool early_tests;
      bool write_depth;
      bool blend;
      bool a2c;
      bool cond_discard;
   } cases[] = {
      {1, false, true, false, false, true},
      {4, false, true, false, false, true},
      {1, true, false, true, false, false},
      {4, false, false, false, true, false},
      {1, false, false, true, false, false},
   };

   const bool is_agx3d = agx_chip_is_agx3d(chip);
   const bool is_agx3c = agx_chip_g17_m5(chip) && !is_agx3d;
   const agx3_table *table =
      is_agx3d ? &agx3d_table : (is_agx3c ? &agx3c_table : &agx3b_table);

   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
      struct hk_instance *instance = calloc(1, sizeof(*instance));
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      CHECK(instance && pdev && dev);
      list_inithead(&instance->vk.debug_utils.callbacks);
      list_inithead(&instance->vk.debug_utils.instance_callbacks);
      mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
      pdev->vk.instance = &instance->vk;
      pdev->dev.chip = chip;
      pdev->dev.shader_base = UINT64_C(0x100000000);
      pdev->dev.params.num_clusters_total = 1;
      pdev->dev.params.num_cores_per_cluster = 10;
      dev->vk.base.device = &dev->vk;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      struct hk_descriptor_set_layout *set = calloc(
         1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
      CHECK(set);
      set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
      set->descriptor_generation = generation;
      set->binding_count = 1;
      set->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .array_size = 1,
         .offset = 0,
         .stride = sizeof(struct hk_storage_buffer_address),
      };
      set->non_variable_descriptor_buffer_size = set->binding[0].stride;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "split interlock epilog");
      b.shader->info.internal = false;
      b.shader->info.fs.early_fragment_tests = cases[ci].early_tests;
      b.shader->info.fs.pixel_interlock_ordered = true;

      const nir_address_format ssbo_fmt = hk_buffer_addr_format(
         vk_robustness_disabled.storage_buffers, false,
         hk_device_ssbo_addr_has_map(&dev->dev), false);
      const unsigned ssbo_comps = nir_address_format_num_components(ssbo_fmt);
      nir_def *idx = nir_vulkan_resource_index(
         &b, ssbo_comps, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *ssbo = nir_load_vulkan_descriptor(
         &b, ssbo_comps, 32, idx,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *ssbo_deref =
         nir_build_deref_cast(&b, ssbo, nir_var_mem_ssbo, glsl_uint_type(), 4);

      nir_begin_invocation_interlock(&b);
      nir_def *prev = nir_load_deref(&b, ssbo_deref);
      nir_def *next = nir_iadd_imm(&b, prev, 1);
      nir_store_deref(&b, ssbo_deref, next, 0x1);
      nir_end_invocation_interlock(&b);
      b.shader->info.num_ssbos = 1;

      if (cases[ci].cond_discard)
         nir_discard_if(&b, nir_ieq_imm(&b, prev, 0));

      nir_def *val = nir_u2f32(&b, next);
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_vec4(&b, val, val, val, val), 0xf);
      if (cases[ci].write_depth) {
         nir_variable *depth_out = nir_variable_create(
            b.shader, nir_var_shader_out, glsl_float_type(), "depth");
         depth_out->data.location = FRAG_RESULT_DEPTH;
         nir_store_var(&b, depth_out, val, 0x1);
      }
      nir_shader_gather_info(b.shader, b.impl);

      struct vk_multisample_state ms = {
         .rasterization_samples = cases[ci].samples,
         .sample_mask = 0xff,
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms};
      if (cases[ci].a2c)
         BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
      struct vk_descriptor_set_layout *layouts[] = {&set->vk};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
         .set_layout_count = 1,
         .set_layouts = layouts,
      };
      struct hk_api_shader *api = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &api) == VK_SUCCESS);
      free(set);

      struct hk_shader *fs = hk_fs_variant(api, cases[ci].samples);
      CHECK(fs && fs->b.info.agx3_colour_link.interlock);

      const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
      const struct agx_tilebuffer_layout tib = hk_tilebuffer_layout(
         dev, &fmt, sizeof(fmt), 1, cases[ci].samples, false, false, 0x1);
      struct vk_dynamic_graphics_state dyn;
      vk_dynamic_graphics_state_init(&dyn);
      dyn.ms.rasterization_samples = cases[ci].samples;
      dyn.ms.sample_mask = 0xff;
      dyn.ms.alpha_to_coverage_enable = cases[ci].a2c;
      dyn.cb.attachment_count = 1;
      dyn.cb.color_write_enables = 0x1;
      dyn.cb.attachments[0] = (struct vk_color_blend_attachment_state){
         .blend_enable = cases[ci].blend,
         .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_color_blend_factor = VK_BLEND_FACTOR_ONE,
         .color_blend_op = VK_BLEND_OP_ADD,
         .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .alpha_blend_op = VK_BLEND_OP_ADD,
         .write_mask = 0xf,
      };
      const struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .tib = &tib,
         .color_formats = &fmt,
         .color_formats_stride = sizeof(fmt),
         .color_att_count = 1,
         .active_color_mask = 0x1,
         .depth_attachment = true,
      };

      struct hk_fast_link_key_fs key;
      CHECK(hk_fs_link_key_build(dev, fs, &in, &key, true));
      CHECK((key.epilog.main_pixel_held & 0xc) == 0xc);
      if (cases[ci].write_depth || cases[ci].a2c)
         CHECK((key.epilog.main_pixel_held & 0xd) == 0xd);
      struct hk_linked_shader *linked = hk_get_fast_linked(dev, fs, &key);
      CHECK(linked && linked->b.bo != NULL && linked->b.bo->_map != NULL);
      CHECK(linked->b.entry_offset < linked->b.bo->size);

      const uint8_t *code =
         (const uint8_t *)linked->b.bo->_map + linked->b.entry_offset;
      const size_t code_sz = linked->b.bo->size - linked->b.entry_offset;
      uint32_t held = 0, released = 0;
      unsigned entry_count = 0, final_rel_count = 0, stores = 0;
      bool saw_end = false;
      for (size_t at = 0; at < code_sz;) {
         int len = is_agx3d ? agx3d_instr_length(code + at, code_sz - at, NULL)
                   : is_agx3c
                      ? agx3c_instr_length(code + at, code_sz - at, NULL)
                      : agx3b_instr_length(code + at, code_sz - at, NULL);
         CHECK(len > 0);
         uint64_t f[AGX3_MAX_FIELDS] = {0};
         if (agx3_decode(table, code + at, len, AGX3_MN_pixwait, f) >= 0) {
            const uint32_t mask = (uint32_t)f[14];
            if (mask == 0x200) {
               entry_count++;
               CHECK(held == 0 && released == 0);
            } else {
               CHECK(entry_count == 1);
               CHECK(!(mask & released));
               CHECK(!(mask & held));
               if ((mask & 0x1u) && (held & 0xcu))
                  CHECK(!"class 1 acquired while pair 0 is held");
               held |= mask;
            }
         } else if (agx3_decode(table, code + at, len, AGX3_MN_pixrel, f) >= 0) {
            const uint32_t mask = (uint32_t)f[14];
            if (mask & 0x200u) {
               final_rel_count++;
               released |= held;
               held = 0;
            } else {
               released |= mask;
               held &= ~mask;
            }
         } else if (agx3_decode(table, code + at, len, AGX3_MN_lstcol, f) >= 0) {
            CHECK((held & 0xcu) == 0xcu);
            stores++;
         } else if (agx3_decode(table, code + at, len, AGX3_MN_end, f) >= 0) {
            saw_end = true;
            break;
         }
         at += (size_t)len;
      }
      CHECK(saw_end);
      CHECK(entry_count == 1);
      CHECK(final_rel_count == 1);
      CHECK(stores > 0);

      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
      hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
      while (bo_count)
         free(bos[--bo_count].bo._map);
      free(dev);
      free(pdev);
      mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
      free(instance);
   }
}

static void
check_subrect_depth_helpers(void)
{
   /* 1. hk_vs_buffer_coverage_rect(): sub-rect hit, miss, winding, and
    * invalid/non-dyadic clip-rect rejections. */
   const float q_tr[4] = {0.0f, -1.0f, 1.0f, 0.0f};
   const float quad_tr_cw[6][4] = {
      {0.0f, -1.0f, 1.0f, 1.0f},
      {1.0f, -1.0f, 1.0f, 1.0f},
      {0.0f, 0.0f, 1.0f, 1.0f},
      {1.0f, 0.0f, 1.0f, 1.0f},
   };
   const float quad_tr_ccw[6][4] = {
      {0.0f, -1.0f, 1.0f, 1.0f},
      {0.0f, 0.0f, 1.0f, 1.0f},
      {1.0f, -1.0f, 1.0f, 1.0f},
      {1.0f, 0.0f, 1.0f, 1.0f},
   };
   const float quad_tl[6][4] = {
      {-1.0f, -1.0f, 1.0f, 1.0f},
      {0.0f, -1.0f, 1.0f, 1.0f},
      {-1.0f, 0.0f, 1.0f, 1.0f},
      {0.0f, 0.0f, 1.0f, 1.0f},
   };
   const float quad_short[6][4] = {
      {0.0625f, -1.0f, 1.0f, 1.0f},
      {1.0f, -1.0f, 1.0f, 1.0f},
      {0.0625f, 0.0f, 1.0f, 1.0f},
      {1.0f, 0.0f, 1.0f, 1.0f},
   };
   const float fs_tri[6][4] = {
      {-1.0f, -1.0f, 1.0f, 1.0f},
      {3.0f, -1.0f, 1.0f, 1.0f},
      {-1.0f, 3.0f, 1.0f, 1.0f},
   };

   enum hk_vs_cover_winding w = HK_VS_COVER_WINDING_MIXED;
   CHECK(hk_vs_buffer_coverage_rect(quad_tr_cw, HK_VS_COVER_QUAD4_STRIP,
                                    q_tr, &w));
   CHECK(w == HK_VS_COVER_WINDING_CW);
   CHECK(hk_vs_buffer_coverage_rect(quad_tr_ccw, HK_VS_COVER_QUAD4_STRIP,
                                    q_tr, &w));
   CHECK(w == HK_VS_COVER_WINDING_CCW);
   CHECK(hk_vs_buffer_coverage_rect(fs_tri, HK_VS_COVER_TRI3, q_tr, &w));
   CHECK(!hk_vs_buffer_coverage_rect(quad_tl, HK_VS_COVER_QUAD4_STRIP,
                                     q_tr, &w));
   CHECK(!hk_vs_buffer_coverage_rect(quad_short, HK_VS_COVER_QUAD4_STRIP,
                                     q_tr, &w));

   const float bad_nondyadic[4] = {0.1f, -1.0f, 1.0f, 0.0f};
   const float bad_empty[4] = {0.5f, -1.0f, 0.5f, 0.0f};
   const float bad_inverted[4] = {0.5f, -1.0f, 0.0f, 0.0f};
   const float bad_oob[4] = {0.0f, -1.0f, 1.5f, 0.0f};
   CHECK(!hk_vs_buffer_coverage_rect(quad_tr_cw, HK_VS_COVER_QUAD4_STRIP,
                                     NULL, &w));
   CHECK(!hk_vs_buffer_coverage_rect(fs_tri, HK_VS_COVER_TRI3,
                                     bad_nondyadic, &w));
   CHECK(!hk_vs_buffer_coverage_rect(fs_tri, HK_VS_COVER_TRI3,
                                     bad_empty, &w));
   CHECK(!hk_vs_buffer_coverage_rect(fs_tri, HK_VS_COVER_TRI3,
                                     bad_inverted, &w));
   CHECK(!hk_vs_buffer_coverage_rect(fs_tri, HK_VS_COVER_TRI3,
                                     bad_oob, &w));

   /* 2. hk_compute_const_window_depth(): [0,1], [-1,1], reversed-Z, clip,
    * and clamp behavior. */
   struct vk_dynamic_graphics_state dyn = {0};
   dyn.rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
   VkViewport vp = {.width = 4096.0f, .height = 4096.0f,
                    .minDepth = 0.0f, .maxDepth = 1.0f};
   float out_z = -1.0f;
   CHECK(hk_compute_const_window_depth(&dyn, &vp, 1.0f, &out_z) &&
         out_z == 1.0f);
   CHECK(hk_compute_const_window_depth(&dyn, &vp, 0.0f, &out_z) &&
         out_z == 0.0f);
   CHECK(!hk_compute_const_window_depth(&dyn, &vp, -0.5f, &out_z));
   CHECK(!hk_compute_const_window_depth(&dyn, &vp, NAN, &out_z));

   dyn.vp.depth_clip_negative_one_to_one = true;
   CHECK(hk_compute_const_window_depth(&dyn, &vp, -0.5f, &out_z) &&
         out_z == 0.25f);
   dyn.vp.depth_clip_negative_one_to_one = false;

   VkViewport rev_vp = {.width = 4096.0f, .height = 4096.0f,
                        .minDepth = 1.0f, .maxDepth = 0.0f};
   CHECK(hk_compute_const_window_depth(&dyn, &rev_vp, 0.25f, &out_z) &&
         out_z == 0.75f);

   dyn.rs.depth_clamp_enable = true;
   VkViewport clamp_vp = {.width = 4096.0f, .height = 4096.0f,
                          .minDepth = 0.2f, .maxDepth = 0.8f};
   CHECK(hk_compute_const_window_depth(&dyn, &clamp_vp, 1.5f, &out_z) &&
         out_z == 0.8f);
}

static void
check_subrect_depth_clear(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(instance && pdev && dev && cmd);

   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   const VkMemoryPropertyFlags coherent =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdev->mem_type_count = 1;
   pdev->mem_types[0].propertyFlags =
      coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   dev->dev.ops.bo_mmap_independent = true;
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   simple_mtx_init(&dev->linear_alias_lock, mtx_plain);
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);

   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;

   /* Compile constant-Z, canonicalized -0.0f Z, varying-Z, raw-vertex-id, and
    * VBO passthrough vertex shaders + an opaque fragment shader. */
   struct hk_api_shader *const_z_vs = NULL;
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "const z tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id =
         nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 1.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      const_z_vs = compile(dev, &b);
   }
   struct hk_api_shader *negzero_z_vs = NULL;
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "negzero z tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id =
         nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -2.0f), *hi = nir_imm_float(&b, 6.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, -0.0f),
                                      nir_imm_float(&b, 2.0f)), 0xf);
      negzero_z_vs = compile(dev, &b);
   }
   struct hk_api_shader *varying_z_vs = NULL;
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "varying z tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id =
         nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_def *z = nir_bcsel(&b, nir_ieq_imm(&b, id, 1),
                             nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, z, nir_imm_float(&b, 1.0f)),
                    0xf);
      varying_z_vs = compile(dev, &b);
   }
   struct hk_api_shader *raw_id_vs = fullscreen_vs(dev);
   struct hk_api_shader *opaque_fs = color_fs(dev, OPAQUE);
   /* Precompile dev->null_fs matching hk_CreateDevice(), plus a separate empty
    * application FS to verify non-null app shaders are still rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "empty FS");
      dev->null_fs = compile(dev, &b);
   }
   struct hk_api_shader *empty_app_fs = NULL;
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "empty app FS");
      empty_app_fs = compile(dev, &b);
   }
   struct hk_api_shader *vbo_vs = NULL;
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "subrect vbo pos");
      nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec4_type(), "vertex");
      in->data.location = VERT_ATTRIB_GENERIC0;
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_store_var(&b, pos, nir_load_var(&b, in), 0xf);
      vbo_vs = compile(dev, &b);
   }

   /* Verify hk_vs_analyze_coverage() constant-Z flags. */
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = const_z_vs;
   CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_z_mask &
          (HK_VS_COVER_Z_CONST_BIT | HK_VS_COVER_Z_INDEP_FIRST_VERTEX_BIT |
           HK_VS_COVER_Z_INDEP_FIRST_INSTANCE_BIT |
           HK_VS_COVER_Z_INDEP_BOTH_BIT)) ==
         (HK_VS_COVER_Z_CONST_BIT | HK_VS_COVER_Z_INDEP_FIRST_VERTEX_BIT |
          HK_VS_COVER_Z_INDEP_FIRST_INSTANCE_BIT |
          HK_VS_COVER_Z_INDEP_BOTH_BIT));
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z == 1.0f);

   gfx->shaders[MESA_SHADER_VERTEX] = negzero_z_vs;
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z_mask &
         HK_VS_COVER_Z_CONST_BIT);
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z == 0.0f &&
         !signbit(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z));

   gfx->shaders[MESA_SHADER_VERTEX] = varying_z_vs;
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask & HK_VS_COVER_TRI3_BIT);
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z_mask == 0);

   gfx->shaders[MESA_SHADER_VERTEX] = raw_id_vs;
   CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_z_mask &
          (HK_VS_COVER_Z_CONST_BIT | HK_VS_COVER_Z_INDEP_FIRST_VERTEX_BIT |
           HK_VS_COVER_Z_INDEP_FIRST_INSTANCE_BIT |
           HK_VS_COVER_Z_INDEP_BOTH_BIT)) ==
         (HK_VS_COVER_Z_CONST_BIT | HK_VS_COVER_Z_INDEP_FIRST_INSTANCE_BIT));
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_z == 0.0f);

   /* Set up compressed 8192x8192 Z16_UNORM shadow atlas attachment. */
   struct hk_image z_img = {0};
   z_img.vk.image_type = VK_IMAGE_TYPE_2D;
   z_img.vk.format = VK_FORMAT_D16_UNORM;
   z_img.vk.extent = (VkExtent3D){8192, 8192, 1};
   z_img.vk.mip_levels = 1;
   z_img.vk.array_layers = 1;
   z_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   z_img.plane_count = 1;
   z_img.planes[0].addr = UINT64_C(0x400000000);
   z_img.planes[0].layout = (struct ail_layout){
      .width_px = 8192,
      .height_px = 8192,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(chip)),
      .g18g = agx_chip_is_agx3d(chip),
      .format = PIPE_FORMAT_Z16_UNORM,
   };
   ail_make_miptree(&z_img.planes[0].layout);
   CHECK(ail_is_level_logically_compressed(&z_img.planes[0].layout, 0));

   struct hk_image_view z_view = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
         .image = &z_img.vk,
         .format = VK_FORMAT_D16_UNORM,
         .base_mip_level = 0,
         .base_array_layer = 0,
         .layer_count = 1,
      },
   };

   struct hk_rendering_state *render = &gfx->render;
   *render = (struct hk_rendering_state){
      .area = {{0, 0}, {8192, 8192}},
      .cr = {.width = 8192, .height = 8192, .layers = 1,
             .whole_attachments = true},
      .layer_count = 1,
      .active_depth = true,
      .depth_att = {
         .iview = &z_view,
         .vk_format = VK_FORMAT_D16_UNORM,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
      .tilebuffer.nr_samples = 1,
   };

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = 1;
   dyn->vp.scissor_count = 1;
   dyn->ms.rasterization_samples = 1;
   dyn->ms.sample_mask = 1;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
   dyn->ds.depth.test_enable = true;
   dyn->ds.depth.write_enable = true;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;

   const bool stale_meta = agx_chip_raw_metadata_writes_stale(chip);
   const struct agx_draw tri3 = {.b = agx_3d(3, 1, 1)};
   const VkRect2D quadrants[4] = {
      {{0, 0}, {4096, 4096}},
      {{4096, 0}, {4096, 4096}},
      {{0, 4096}, {4096, 4096}},
      {{4096, 4096}, {4096, 4096}},
   };

   /* 1. All 4 quadrants via real Vulkan null-FS binding (hk_cmd_bind_graphics_shader
    * substitutes dev->null_fs when binding stageCount=1 depth-only pipelines):
    * Layer 1 activates on chips where raw metadata writes stay coherent and
    * falls back cleanly to Layer 2 on stale-metadata chips. */
   gfx->shaders[MESA_SHADER_VERTEX] = const_z_vs;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
   CHECK(gfx->shaders[MESA_SHADER_FRAGMENT] == dev->null_fs);
   CHECK(hk_bound_fs(cmd) != NULL);
   for (unsigned q = 0; q < ARRAY_SIZE(quadrants); ++q) {
      const float expected_z = q == 1 ? 0.3f : 1.0f;
      dyn->vp.viewports[0] = (VkViewport){
         .x = (float)quadrants[q].offset.x,
         .y = (float)quadrants[q].offset.y,
         .width = (float)quadrants[q].extent.width,
         .height = (float)quadrants[q].extent.height,
         .minDepth = 0.0f,
         .maxDepth = expected_z,
      };
      dyn->vp.scissors[0] = quadrants[q];
      struct hk_cs stream = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &stream;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      if (stale_meta) {
         CHECK(!render->depth_fast_clear.valid);
      } else {
         CHECK(render->depth_fast_clear.valid);
         CHECK(render->depth_fast_clear.rect.offset.x == quadrants[q].offset.x);
         CHECK(render->depth_fast_clear.rect.offset.y == quadrants[q].offset.y);
         CHECK(render->depth_fast_clear.rect.extent.width == 4096);
         CHECK(render->depth_fast_clear.rect.extent.height == 4096);
         CHECK(render->depth_fast_clear.depth == expected_z);
      }

      /* 2nd draw in the same stream invalidates both Layer 1 and Layer 2. */
      stream.stats.cmds = 1;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
   }

   /* Unbound NULL fragment shader (no dev->null_fs substitution) still qualifies
    * identically to dev->null_fs. */
   {
      gfx->shaders[MESA_SHADER_FRAGMENT] = NULL;
      dyn->vp.viewports[0] = (VkViewport){
         .x = 0.0f, .y = 0.0f, .width = 4096.0f, .height = 4096.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = quadrants[0];
      struct hk_cs stream = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &stream;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      CHECK(render->depth_fast_clear.valid == !stale_meta);
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
      CHECK(gfx->shaders[MESA_SHADER_FRAGMENT] == dev->null_fs);
   }

   /* 2. Continuation stream (cs != zls_first_cs) also invalidates sub-rect
    * Layer 1 and Layer 2 state. */
   {
      dyn->vp.viewports[0] = (VkViewport){
         .x = 4096.0f, .y = 0.0f, .width = 4096.0f, .height = 4096.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = quadrants[1];
      struct hk_cs first = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      struct hk_cs next = {.type = HK_CS_VDM};
      render->zls_first_cs = &first;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &first, tri3);
      CHECK(render->depth_covered_subrect);
      CHECK(render->depth_fast_clear.valid == !stale_meta);
      hk_g17p_note_stream_draw(cmd, &next, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
   }

   /* 3. Layer 1 fallback to Layer 2 on varying-Z, any non-null application FS
    * (color-writing, empty app FS, or fbl_fs override), depth_bias, and
    * uncompressed depth. */
   {
      struct hk_cs stream = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &stream;
      dyn->vp.viewports[0] = (VkViewport){
         .x = 0.0f, .y = 4096.0f, .width = 4096.0f, .height = 4096.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = quadrants[2];

      gfx->shaders[MESA_SHADER_VERTEX] = varying_z_vs;
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);

      gfx->shaders[MESA_SHADER_VERTEX] = const_z_vs;
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, opaque_fs);
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);

      /* An application-supplied empty FS (distinct from dev->null_fs) must
       * still be rejected by Layer 1. */
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, empty_app_fs);
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);

      /* fbl_fs override rejects Layer 1 even when shaders[FS] == dev->null_fs. */
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
      gfx->fbl_fs = empty_app_fs;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      gfx->fbl_fs = NULL;

      /* Defensive check on dev->null_fs variant properties: a depth override
       * or memory write on the bound FS variant rejects Layer 1. */
      struct hk_shader *null_fs_var = hk_bound_fs(cmd);
      CHECK(null_fs_var != NULL);
      null_fs_var->info.fs.epilog_key.write_z = 1;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      null_fs_var->info.fs.epilog_key.write_z = 0;

      null_fs_var->info.fs.writes_memory = true;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      null_fs_var->info.fs.writes_memory = false;

      dyn->rs.depth_bias.enable = true;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      dyn->rs.depth_bias.enable = false;

      z_img.planes[0].layout.compressed = false;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);
      z_img.planes[0].layout.compressed = true;

      /* Active occlusion queries (including overlapping D3D12 queries that
       * both end before EndRendering, leaving occlusion state clear there)
       * must reject Layer 1 at draw-record time while keeping Layer 2. */
      gfx->occlusion.mode = AGX_VISIBILITY_MODE_BOOLEAN;
      gfx->occlusion.active_count = 1;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);

      gfx->occlusion.mode = AGX_VISIBILITY_MODE_COUNTING;
      gfx->occlusion.active_count = 2;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(render->depth_covered && render->depth_covered_subrect);

      gfx->occlusion.mode = AGX_VISIBILITY_MODE_NONE;
      gfx->occlusion.active_count = 0;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(render->depth_fast_clear.valid == !stale_meta);
      CHECK(render->depth_covered && render->depth_covered_subrect);
   }

   /* 4. Alignment distinctions: 16x16-only sub-rect qualifies for Layer 1 on
    * coherent-metadata chips but NOT 32x32 Layer 2; 8px unaligned fails both. */
   {
      struct hk_cs stream = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &stream;
      dyn->vp.viewports[0] = (VkViewport){
         .x = 16.0f, .y = 16.0f, .width = 32.0f, .height = 32.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = (VkRect2D){{16, 16}, {32, 32}};
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
      CHECK(render->depth_fast_clear.valid == !stale_meta);

      dyn->vp.viewports[0].x = 8.0f;
      dyn->vp.scissors[0].offset.x = 8;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
      CHECK(!render->depth_fast_clear.valid);

      /* Non-32-aligned edge on !whole_attachments must NOT elide z_load. */
      struct hk_rendering_state saved_r = *render;
      render->cr.width = 1204;
      render->cr.height = 753;
      render->cr.whole_attachments = false;
      render->area = (VkRect2D){{0, 0}, {1204, 753}};
      dyn->vp.viewports[0] = (VkViewport){
         .x = 0.0f, .y = 0.0f, .width = 1204.0f, .height = 753.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = render->area;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, tri3);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
      CHECK(!render->depth_fast_clear.valid);
      *render = saved_r;
   }

   /* 5. Buffered VBO sub-rect Layer 2: full viewport + quadrant scissor
    * records cover_draw.depth_subrect + clip_rect, evaluates hit/miss at
    * submit time via hk_vs_buffer_coverage_rect(), and invalidates on 2nd
    * draw. */
   {
      struct {
         float verts[4][4];
      } vbo_slab = {
         .verts = {
            {0.0f, -1.0f, 1.0f, 1.0f},
            {1.0f, -1.0f, 1.0f, 1.0f},
            {0.0f, 0.0f, 1.0f, 1.0f},
            {1.0f, 0.0f, 1.0f, 1.0f},
         },
      };
      struct agx_va va = {.addr = 0x20000};
      struct agx_bo bo = {.va = &va, .size = sizeof(vbo_slab), .handle = 1,
                          .flags = AGX_BO_WRITEBACK};
      struct hk_device_memory mem = {
         .vk.size = sizeof(vbo_slab),
         .vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY,
         .vk.base.device = &dev->vk,
         .bo = &bo,
         .map = &vbo_slab,
         .copy_map = &vbo_slab,
         .cover_mapped = true,
      };
      simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

      struct hk_buffer vbuf = {
         .vk.base.type = VK_OBJECT_TYPE_BUFFER,
         .vk.base.device = &dev->vk,
         .vk.size = sizeof(vbo_slab),
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
      };
      VkBindBufferMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
         .buffer = hk_buffer_to_handle(&vbuf),
         .memory = hk_device_memory_to_handle(&mem),
      };
      CHECK(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind) ==
            VK_SUCCESS);

      struct vk_vertex_input_state vi = {
         .attributes_valid = 1,
         .bindings_valid = 1,
         .attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT,
      };
      dyn->vi = &vi;
      dyn->vi_binding_strides[0] = 16;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      dyn->vp.viewports[0] = (VkViewport){
         .x = 0.0f, .y = 0.0f, .width = 8192.0f, .height = 8192.0f,
         .minDepth = 0.0f, .maxDepth = 1.0f,
      };
      dyn->vp.scissors[0] = quadrants[1]; /* (4096, 0) + 4096x4096 */
      gfx->shaders[MESA_SHADER_VERTEX] = vbo_vs;
      gfx->shaders[MESA_SHADER_FRAGMENT] = NULL;
      gfx->vb[0] = (struct hk_addr_range){vbuf.vk.device_address, vbuf.vk.size};

      struct hk_cs bcs = {.type = HK_CS_VDM, .g17p_pass_begins = true};
      render->zls_first_cs = &bcs;
      render->first_draw_seen = false;
      const struct agx_draw strip4 = {.b = agx_3d(4, 1, 1)};
      hk_g17p_note_stream_draw(cmd, &bcs, strip4);
      CHECK(!render->depth_fast_clear.valid);
      CHECK(!render->depth_covered && !render->depth_covered_subrect);
      CHECK(bcs.cover_draw.depth && bcs.cover_draw.depth_subrect);
      CHECK(bcs.cover_draw.has_clip_rect);
      CHECK(bcs.cover_draw.clip_rect[0] == 0.0f &&
            bcs.cover_draw.clip_rect[1] == -1.0f &&
            bcs.cover_draw.clip_rect[2] == 1.0f &&
            bcs.cover_draw.clip_rect[3] == 0.0f);

      const char *miss = NULL;
      CHECK(hk_cover_cs_applies(&bcs, true, &miss));

      /* Move quad to the opposite quadrant: submit-time check must reject. */
      vbo_slab.verts[0][0] = -1.0f;
      vbo_slab.verts[1][0] = 0.0f;
      vbo_slab.verts[2][0] = -1.0f;
      vbo_slab.verts[3][0] = 0.0f;
      CHECK(!hk_cover_cs_applies(&bcs, true, &miss));

      /* 2nd draw in the same stream invalidates cover_draw.depth_subrect. */
      bcs.stats.cmds = 1;
      hk_g17p_note_stream_draw(cmd, &bcs, strip4);
      CHECK(!bcs.cover_draw.depth && !bcs.cover_draw.depth_subrect);

      hk_device_memory_note_buffer_destroy(dev, &vbuf);
      hk_sync_note_buffer_destroy(dev, &vbuf);
      rb_tree_remove(&dev->cover_inputs, &mem.cover_node);
      util_dynarray_fini(&mem.cover_writes);
      simple_mtx_destroy(&mem.shader_reach.lock);
   }

   hk_api_shader_destroy(&dev->vk, &vbo_vs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &empty_app_fs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, &dev->vk.alloc);
   dev->null_fs = NULL;
   hk_api_shader_destroy(&dev->vk, &opaque_fs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &raw_id_vs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &varying_z_vs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &negzero_z_vs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &const_z_vs->vk, &dev->vk.alloc);
   agx_bg_eot_cleanup(&dev->bg_eot);
   simple_mtx_destroy(&dev->linear_alias_lock);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(cmd);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

static void
check_salvage_viable_prefilter(void)
{
   struct hk_device_memory mem = {
      .cover_private = true,
   };
   const uint32_t buf_size = 256u * 1024u;
   struct hk_cover_shadow *s = calloc(1, sizeof(*s) + buf_size);
   CHECK(s != NULL);
   s->size = buf_size;
   s->ready = true;
   s->dst_flags = HK_COVER_DST_VB;

   /* Fill with ordinary non-quad mesh floats (positions/normals/UVs). */
   uint32_t rng = 0x12345678u;
   for (uint32_t off = 0; off < buf_size; off += 4) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      float f = ((float)(rng & 0xfffffu) / 65536.0f) - 8.0f;
      memcpy(s->data + off, &f, 4);
   }

   /* Plant 5 supported shapes across all counts {3,4,6} and planes XY/XZ/YZ. */
   const float q4_xy[4][4] = {
      {-1.0f, -1.0f, 0.25f, 1.0f},
      { 1.0f, -1.0f, 0.35f, 1.0f},
      {-1.0f,  1.0f, 0.45f, 1.0f},
      { 1.0f,  1.0f, 0.55f, 1.0f},
   };
   memcpy(s->data + 4096, q4_xy, sizeof(q4_xy));

   const float q6_xz[6][5] = {
      {0.0f, 0.1f, 0.0f, 0.0f, 1.0f},
      {1.0f, 0.2f, 0.0f, 1.0f, 1.0f},
      {0.0f, 0.3f, 1.0f, 0.0f, 0.0f},
      {0.0f, 0.4f, 1.0f, 0.0f, 0.0f},
      {1.0f, 0.5f, 0.0f, 1.0f, 1.0f},
      {1.0f, 0.6f, 1.0f, 1.0f, 0.0f},
   };
   memcpy(s->data + 65536, q6_xz, sizeof(q6_xz));

   const float t3_yz[3][3] = {
      {0.5f, -1.0f, -1.0f},
      {0.5f,  3.0f, -1.0f},
      {0.5f, -1.0f,  3.0f},
   };
   memcpy(s->data + 131072, t3_yz, sizeof(t3_yz));

   const float q4_s8[4][2] = {
      {-0.0f, 0.0f},
      { 1.0f, 0.0f},
      { 0.0f, 1.0f},
      { 1.0f, 1.0f},
   };
   memcpy(s->data + 200000, q4_s8, sizeof(q4_s8));

   const float q6_s32[6][8] = {
      {-1.0f, -1.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f},
      { 1.0f, -1.0f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f},
      {-1.0f,  1.0f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
      {-1.0f,  1.0f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f},
      { 1.0f, -1.0f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f},
      { 1.0f,  1.0f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.1f},
   };
   memcpy(s->data + 245760, q6_s32, sizeof(q6_s32));

   struct hk_cover_salvage_buf out;
   hk_cover_salvage_scan_locked(&mem, s, 0, 0, &out);
   CHECK(out.count == 5);
   CHECK(out.slices[0].offset == 4096 && out.slices[0].size == 64);
   CHECK(out.slices[1].offset == 65536 && out.slices[1].size == 120);
   CHECK(out.slices[2].offset == 131072 && out.slices[2].size == 36);
   CHECK(out.slices[3].offset == 200000 && out.slices[3].size == 32);
   CHECK(out.slices[4].offset == 245760 && out.slices[4].size == 192);
   free(s);

   /* Cover remaining strides (24, 28) and confirm NaN is never marked viable. */
   const uint32_t small_size = 1024;
   struct hk_cover_shadow *s2 = calloc(1, sizeof(*s2) + small_size);
   CHECK(s2 != NULL);
   s2->size = small_size;
   s2->ready = true;
   s2->dst_flags = HK_COVER_DST_VB;
   for (uint32_t off = 0; off < small_size; off += 4) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      float f = ((float)(rng & 0xfffffu) / 65536.0f) - 8.0f;
      memcpy(s2->data + off, &f, 4);
   }
   const float q4_s24[4][6] = {
      {0.0f, 0.0f, 0.1f, 0.2f, 0.3f, 0.4f},
      {1.0f, 0.0f, 0.2f, 0.3f, 0.4f, 0.5f},
      {0.0f, 1.0f, 0.3f, 0.4f, 0.5f, 0.6f},
      {1.0f, 1.0f, 0.4f, 0.5f, 0.6f, 0.7f},
   };
   const float q4_s28[4][7] = {
      {-1.0f, -1.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f},
      { 1.0f, -1.0f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f},
      {-1.0f,  1.0f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f},
      { 1.0f,  1.0f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
   };
   memcpy(s2->data + 128, q4_s24, sizeof(q4_s24));
   memcpy(s2->data + 512, q4_s28, sizeof(q4_s28));
   hk_cover_salvage_scan_locked(&mem, s2, 0, 0, &out);
   CHECK(out.count == 2);
   CHECK(out.slices[0].offset == 128 && out.slices[0].size == 96);
   CHECK(out.slices[1].offset == 512 && out.slices[1].size == 112);

   static const uint8_t strides[] = {12, 16, 20, 24, 28, 32, 8};
   const float nan_q[3][3] = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {NAN,  1.0f, 0.0f},
   };
   CHECK(hk_cover_salvage_viable((const uint8_t *)nan_q, sizeof(nan_q), strides,
                                 ARRAY_SIZE(strides), true, true, true) == 0);
   free(s2);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_salvage_viable_prefilter();
   check_abs_product();
   check_position_control_flow();
   check_subrect_depth_helpers();
   check_subrect_depth_clear(AGX_CHIP_G16G);
   check_subrect_depth_clear(AGX_CHIP_G17G);
   check_subrect_depth_clear(AGX_CHIP_G18G);
   check_agx2_early_reject(AGX_CHIP_G13G);
   check_agx2_early_reject(AGX_CHIP_G14G);
   check_agx2_early_reject(AGX_CHIP_G16G);
   check_agx2_early_reject(AGX_CHIP_G17P);
   check_agx2_early_reject(AGX_CHIP_G17G);
   check_local_read_early_reject(AGX_CHIP_G13G);
   check_local_read_early_reject(AGX_CHIP_G14G);
   check_local_read_early_reject(AGX_CHIP_G15G);
   check_local_read_early_reject(AGX_CHIP_G16G);
   check_local_read_early_reject(AGX_CHIP_G17P);
   check_local_read_early_reject(AGX_CHIP_G17G);
   check_local_read_force_early_msaa_api_mask(AGX_CHIP_G15S);
   check_local_read_force_early_msaa_api_mask(AGX_CHIP_G16G);
   check_local_read_force_early_msaa_api_mask(AGX_CHIP_G17P);
   check_local_read_force_early_msaa_api_mask(AGX_CHIP_G17S);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G17G, 2, 1, false);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G17G, 4, 1, false);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G17G, 8, 1, false);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G17G, 8, 5, true);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G18G, 2, 1, false);
   check_hal300_force_early_sample_shaded(AGX_CHIP_G18G, 4, 1, false);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G14G, 0);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G15G, 0);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G15S, 0);
   check_early_writes_memory_keeps_sample_mask(
      AGX_CHIP_G15S, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G16G, 0);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G17P, 0);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G17G, 0);
   check_early_writes_memory_keeps_sample_mask(AGX_CHIP_G18G, 0);
   check_early_plain_prolog_zs(AGX_CHIP_G14G);
   check_early_plain_prolog_zs(AGX_CHIP_G15S);
   check_early_plain_prolog_zs(AGX_CHIP_G16G);
   check_early_plain_prolog_zs(AGX_CHIP_G17P);
   check_early_plain_prolog_zs(AGX_CHIP_G17G);
   check_early_plain_prolog_zs(AGX_CHIP_G18G);
   check_late_writes_memory_defers_api_sample_mask(AGX_CHIP_G15G);
   check_late_writes_memory_defers_api_sample_mask(AGX_CHIP_G15S);
   check_late_writes_memory_defers_api_sample_mask(AGX_CHIP_G16G);
   check_late_writes_memory_defers_api_sample_mask(AGX_CHIP_G17P);
   check_split_interlock_epilog_link(AGX_CHIP_G17P);
   check_split_interlock_epilog_link(AGX_CHIP_G17G);
   check_split_interlock_epilog_link(AGX_CHIP_G18G);
   check_chip(AGX_CHIP_G13G, 1);
   check_chip(AGX_CHIP_G14G, 1);
   check_chip(AGX_CHIP_G15S, 2);
   check_chip(AGX_CHIP_G16G, 1);
   check_chip(AGX_CHIP_G17P, 1);
   check_chip(AGX_CHIP_G17C, 4);
   check_chip(AGX_CHIP_G17D, 8);
   check_chip(AGX_CHIP_G17S, 2);
   check_chip(AGX_CHIP_G17G, 1);
   check_chip(AGX_CHIP_G18G, 1);
   glsl_type_singleton_decref();
   return 0;
}
