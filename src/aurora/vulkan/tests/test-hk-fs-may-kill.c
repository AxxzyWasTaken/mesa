/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise first-draw coverage and background-program selection with real
 * compiled shaders and host-backed GPU allocations.
 */
#include "../hk_cmd_draw.c"
#include "hk_instance.h"
#include "vk_alloc.h"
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
   CHECK(background_op == (mode == OPAQUE ? AGX_BG_CLEAR : AGX_BG_LOAD));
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

   /* Non-robust Vulkan vertex inputs populate binding/offset metadata for raw
    * VBO coalescing only when the binding base is guaranteed 4-byte aligned. */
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

      struct hk_fast_link_key_vs key;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_binding);
         CHECK(key.prolog.attribs[slot].binding == 0);
         CHECK(key.prolog.attribs[slot].has_offset);
      }
      CHECK(key.prolog.attribs[0].offset == 0);
      CHECK(key.prolog.attribs[1].offset == 12);
      CHECK(key.prolog.attribs[2].offset == 16);

      /* Robust vertex inputs must disable coalescing. */
      dev->vk.enabled_features.robustBufferAccess = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.robustBufferAccess = false;
      for (unsigned slot = 0; slot < 3; ++slot)
         CHECK(!key.prolog.attribs[slot].has_offset);

      /* legacyVertexAttributes must disable coalescing even on 32-bit bindings. */
      dev->vk.enabled_features.legacyVertexAttributes = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.legacyVertexAttributes = false;
      for (unsigned slot = 0; slot < 3; ++slot)
         CHECK(!key.prolog.attribs[slot].has_offset);

      /* 16-bit-only binding cannot assume 4-byte base alignment under Vulkan spec. */
      struct vk_vertex_input_state vi16 = {
         .bindings_valid = 1,
         .attributes_valid = 0x3,
         .bindings[0] = {.stride = 8, .divisor = 1},
         .attributes[0] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 0},
         .attributes[1] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 4},
      };
      const uint16_t s8[MESA_VK_MAX_VERTEX_BINDINGS] = {8};
      vs3.info.vs.attribs_read = 0x3;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi16, s8, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      CHECK(!key.prolog.attribs[0].has_offset);
      CHECK(!key.prolog.attribs[1].has_offset);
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
      CHECK(background_ops[0] == AGX_BG_CLEAR);
      CHECK(background_ops[1] == AGX_BG_CLEAR);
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

      struct vk_dynamic_graphics_state dyn = {
         .ms = {.rasterization_samples = 1, .sample_mask = 1},
         .ds = ds,
      };
      struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .depth_attachment = true,
      };
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 4, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, true));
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

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_agx2_early_reject(AGX_CHIP_G13G);
   check_agx2_early_reject(AGX_CHIP_G14G);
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
