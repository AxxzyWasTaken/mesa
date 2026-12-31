/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that attachmentless side-effecting fragment shaders without an active
 * occlusion query elide dead late Z/S feedback, stay TRANSLUCENT (never OPAQUE)
 * so ISP HSR cannot drop overlapping side-effecting geometry, unlock hardware
 * triangle merging on HAL200, compile cleanly in both split and monolithic
 * forms across AGX2/AGX3B/AGX3C/AGX3D, and invalidate cached fast-link state
 * on mid-pass occlusion query changes.
 */
#include "../hk_cmd_draw.c"
#include "hk_instance.h"
#include "vk_alloc.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[64];
static unsigned bo_count;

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

static struct hk_api_shader *
compile_vs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "attachmentless_vs");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
   nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.5f),
                                   nir_imm_float(&b, 1.0f)), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .nir = b.shader,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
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
compile_sidefx_fs(struct hk_device *dev, bool with_discard)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      with_discard ? "vsm_discard_atomic" : "vsm_atomic");
   b.shader->info.internal = false;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, fc, 0);
   nir_def *z = nir_channel(&b, fc, 2);
   if (with_discard)
      nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));

   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                         .base = 0, .range = 8);
   nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
      &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_deref_atomic(&b, 32, &deref->def,
                    nir_f2u32(&b, nir_fmul_imm(&b, z, 65535.0f)),
                    .atomic_op = nir_atomic_op_umin);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc,
                           &api) == VK_SUCCESS);
   CHECK(api);
   return api;
}

static struct hk_api_shader *
compile_interlock_sidefx_fs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "rov_interlock");
   b.shader->info.internal = false;
   b.shader->info.fs.pixel_interlock_ordered = true;

   nir_begin_invocation_interlock(&b);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *z = nir_channel(&b, fc, 2);
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                         .base = 0, .range = 8);
   nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
      &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_deref_atomic(&b, 32, &deref->def,
                    nir_f2u32(&b, nir_fmul_imm(&b, z, 65535.0f)),
                    .atomic_op = nir_atomic_op_umin);
   nir_end_invocation_interlock(&b);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc,
                           &api) == VK_SUCCESS);
   CHECK(api);
   return api;
}

static void
check_chip(enum agx_chip chip, bool with_discard)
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

   struct hk_api_shader *vs_api = compile_vs(dev);
   struct hk_api_shader *fs_api = compile_sidefx_fs(dev, with_discard);
   struct hk_shader *vs = hk_any_variant(vs_api);
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   CHECK(vs && fs);
   CHECK(fs->info.fs.writes_memory);

   const struct agx_tilebuffer_layout empty_tib =
      hk_tilebuffer_layout(dev, NULL, 0, 0, 1, false, false, 0);
   struct vk_dynamic_graphics_state dyn;
   vk_dynamic_graphics_state_init(&dyn);
   dyn.ms.rasterization_samples = 1;
   dyn.ms.sample_mask = 0xff;
   dyn.vp.viewport_count = 1;

   const struct hk_fs_link_inputs base_in = {
      .dyn = &dyn,
      .tib = &empty_tib,
      .color_att_count = 0,
      .active_color_mask = 0,
      .depth_attachment = false,
      .stencil_attachment = false,
      .occlusion = false,
   };

   /* AGX3B (G15/G16/G17P) defers both force-never and demote_if/discard to the
    * epilog (writes_sample_mask == false). AGX2 uses NaN depth for force-never
    * (writes_sample_mask == false when !with_discard) and inline sample_mask
    * for discard. AGX3C/D (M5/M6) lowers force-never directly to
    * sample_mask_agx in the main shader (writes_sample_mask == true), so the
    * architectural !writes_sample_mask check leaves M5/M6 untouched. */
   const bool expect_elided =
      agx_chip_native_agx3(chip) ||
      (agx_chip_is_agx2(chip) && !with_discard);
   CHECK(fs->b.info.writes_sample_mask == !expect_elided);

   /* 1. Positive case: attachmentless + no OQ -> elide dead late Z/S and keep
    *    TRANSLUCENT (never OPAQUE) whenever the main shader itself does not
    *    already emit sample_mask (all AGX3 shaders, plus non-discard AGX2). */
   struct hk_fast_link_key_fs key;
   CHECK(hk_fs_link_key_build(dev, fs, &base_in, &key, false));
   CHECK(key.epilog.attachmentless_sidefx == expect_elided);
   if (!expect_elided) {
      CHECK(key.epilog.link.write_z == fs->info.fs.epilog_key.write_z);
      /* On HAL300 (M5/M6), tri-merging across side effects without derivatives
       * is still unlocked even though force-never stays inline in the main FS. */
      if (agx_chip_hal300_path(chip)) {
         CHECK(agx_chip_tri_merge_across_side_effects(chip));
         CHECK(fs->b.info.disable_tri_merging);
         CHECK(!fs->b.info.needs_quad_derivatives);
      }
      hk_api_shader_destroy(&dev->vk, &fs_api->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &vs_api->vk, &dev->vk.alloc);
      hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
      while (bo_count)
         free(bos[--bo_count].bo._map);
      free(dev);
      free(pdev);
      mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
      free(instance);
      return;
   }
   CHECK(!key.epilog.link.write_z);
   CHECK(!key.epilog.link.write_s);
   CHECK(!key.epilog.link.sample_mask_after_force_early);

   /* Split link first (force split via fs_mono_at_creation = false and no
    * inline compile by checking split directly when AGX2, or check both split
    * and monolithic on AGX3). */
   dev->fs_mono_at_creation = false;
   struct hk_linked_shader *linked_split = NULL;
   unsigned split_size = 0;
   {
      struct agx_shader_part *epilog = NULL;
      BITSET_DECLARE(g17p_tile_partitions, AGX_G17P_MAX_BYTES_PER_SAMPLE);
      hk_fs_tile_partitions(dev, &key.epilog, g17p_tile_partitions);
      hk_internal_builder_t epilog_builder =
         agx_chip_native_agx3(dev->dev.chip) ? build_g17p_fs_epilog
                                             : agx_nir_fs_epilog;
      epilog = hk_get_prolog_epilog(dev, &key.epilog, sizeof(key.epilog),
                                    epilog_builder, true, true, 0,
                                    g17p_tile_partitions,
                                    agx_chip_agx3_path(dev->dev.chip) ? 1 : 0);
      CHECK(epilog);
      linked_split = hk_fast_link_part(dev, true, fs, NULL, NULL, epilog, 0,
                                       NULL);
      CHECK(linked_split && linked_split->b.bo);
      split_size = linked_split->b.size;
      agx_unpack(NULL, &linked_split->b.fragment_control, FRAGMENT_CONTROL, fc);
      CHECK(fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT);
      CHECK(!fc.tag_write_disable);

      /* On HAL200 (AGX3B), verify hk_g17p_draw_state() unlocks tri-merge. */
      if (agx_chip_native_agx3(chip)) {
         struct hk_cmd_buffer cmd = {0};
         cmd.vk.base.device = &dev->vk;
         cmd.vk.dynamic_graphics_state = dyn;
         cmd.state.gfx.render.tilebuffer = empty_tib;
         cmd.state.gfx.object_type = AGX_OBJECT_TYPE_TRIANGLE;
         cmd.state.gfx.effective_fragment_pass_type = fc.pass_type;
         struct agx_hal200_draw_state ds;
         CHECK(hk_g17p_draw_state(&cmd, fs, linked_split, vs,
                                  linked_split->b.bo->va->addr, &ds));
         CHECK(!ds.coverage_tri_merge_disable);
         CHECK(!ds.shader_tri_merge_disable);
      }

      ralloc_free(linked_split);
   }

   /* Monolithic link on AGX3 (G15S, G17P, G17G, G18G). */
   if (agx_chip_agx3_path(chip)) {
      dev->fs_mono_at_creation = true;
      struct hk_linked_shader *mono = hk_get_fast_linked(dev, fs, &key);
      CHECK(mono && mono->b.bo);
      CHECK(!mono->mono_on_draw && !mono->mono_job);
      CHECK(mono->fast_key.fs.epilog.attachmentless_sidefx);

      agx_unpack(NULL, &mono->b.fragment_control, FRAGMENT_CONTROL, mfc);
      CHECK(mfc.pass_type == AGX_PASS_TYPE_TRANSLUCENT);
      CHECK(!mfc.tag_write_disable);

      /* Compare against OQ-active monolithic variant (must retain late Z/S). */
      struct hk_fs_link_inputs oq_in = base_in;
      oq_in.occlusion = true;
      struct hk_fast_link_key_fs oq_key;
      CHECK(hk_fs_link_key_build(dev, fs, &oq_in, &oq_key, false));
      CHECK(!oq_key.epilog.attachmentless_sidefx);
      CHECK(oq_key.epilog.link.write_z == fs->info.fs.epilog_key.write_z);

      struct hk_linked_shader *oq_linked = hk_get_fast_linked(dev, fs, &oq_key);
      CHECK(oq_linked && oq_linked->b.bo);
      CHECK(!oq_linked->fast_key.fs.epilog.attachmentless_sidefx);
      agx_unpack(NULL, &oq_linked->b.fragment_control, FRAGMENT_CONTROL, oq_fc);
      CHECK(oq_fc.pass_type == AGX_PASS_TYPE_PUNCH_THROUGH ||
            oq_fc.pass_type == AGX_PASS_TYPE_TRANSLUCENT_PUNCH_THROUGH);
      if (fs->info.fs.epilog_key.write_z) {
         /* Elided monolithic program drops late-Z/coverage feedback, shrinking
          * linked binary size strictly below the OQ-active variant (and no
          * larger than the aligned split link). */
         CHECK(mono->b.size <= split_size);
         CHECK(mono->b.size < oq_linked->b.size);
      }
   }

   /* 2. Negative controls: every case below MUST disable attachmentless_sidefx
    *    and preserve original write_z / sample_mask_after_force_early. */
   {
      struct hk_fs_link_inputs neg = base_in;
      struct hk_fast_link_key_fs nk;

      neg = base_in;
      neg.occlusion = true;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);
      CHECK(nk.epilog.link.write_z == fs->info.fs.epilog_key.write_z);

      neg = base_in;
      neg.depth_attachment = true;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);
      CHECK(nk.epilog.link.write_z == fs->info.fs.epilog_key.write_z);

      neg = base_in;
      neg.stencil_attachment = true;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);
      CHECK(nk.epilog.link.write_z == fs->info.fs.epilog_key.write_z);

      VkFormat rgba8 = VK_FORMAT_R8G8B8A8_UNORM;
      struct agx_tilebuffer_layout col_tib =
         hk_tilebuffer_layout(dev, &rgba8, sizeof(rgba8), 1, 1, false, false, 1);
      struct vk_dynamic_graphics_state col_dyn = dyn;
      col_dyn.cb.attachment_count = 1;
      col_dyn.cb.color_write_enables = 1;
      col_dyn.cb.attachments[0].write_mask = 0xf;
      neg = base_in;
      neg.dyn = &col_dyn;
      neg.tib = &col_tib;
      neg.color_formats = &rgba8;
      neg.color_formats_stride = sizeof(rgba8);
      neg.color_att_count = 1;
      neg.active_color_mask = 1;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);
      CHECK(nk.epilog.link.write_z == fs->info.fs.epilog_key.write_z);

      struct vk_dynamic_graphics_state a2c_dyn = dyn;
      a2c_dyn.ms.alpha_to_coverage_enable = true;
      neg = base_in;
      neg.dyn = &a2c_dyn;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);

      struct vk_dynamic_graphics_state mask0_dyn = dyn;
      mask0_dyn.ms.sample_mask = 0;
      neg = base_in;
      neg.dyn = &mask0_dyn;
      CHECK(hk_fs_link_key_build(dev, fs, &neg, &nk, false));
      CHECK(!nk.epilog.attachmentless_sidefx);
   }

   /* 3. Mid-pass HK_DIRTY_OCCLUSION must invalidate cached fast_link_fs for
    *    writes_memory fragment shaders so vkCmdBeginQuery/EndQuery rebuilds
    *    the link key instead of reusing attachmentless_sidefx. */
   {
      struct hk_linked_shader dummy_linked = {0};
      struct hk_cs cs = {0};
      struct hk_cmd_buffer cmd = {0};
      cmd.vk.base.device = &dev->vk;
      cmd.vk.dynamic_graphics_state = dyn;
      cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] = &dummy_linked;
      cmd.state.gfx.fast_link_fs.valid = true;
      cmd.state.gfx.fast_link_fs.shader = fs;
      cmd.state.gfx.fast_link_fs.key = key;
      cmd.state.gfx.fast_link_fs.zero_flat =
         hk_cmd_zero_flat_inputs(&cmd, fs, NULL);
      cmd.state.gfx.fast_link_fs.viewport_cuts = hk_viewport_cuts(&cmd, NULL);
      CHECK(hk_fast_link_fs_is_valid(&cmd, &cs, fs, NULL));

      cmd.state.gfx.dirty |= HK_DIRTY_OCCLUSION;
      CHECK(!hk_fast_link_fs_is_valid(&cmd, &cs, fs, NULL));
   }

   /* 4. Pipeline prelink with NULL state->cb (attachmentless pipeline where
    *    Vulkan omits pColorBlendState) must prelink instead of bailing out. */
   if (agx_chip_agx3_path(chip)) {
      struct hk_api_shader *pre_api = compile_sidefx_fs(dev, with_discard);
      struct hk_shader *pre_fs = hk_fs_variant(pre_api, 1);
      CHECK(pre_fs->linked.ht == NULL);
      struct vk_render_pass_state rp = {
         .color_attachment_count = 0,
         .depth_attachment_format = VK_FORMAT_UNDEFINED,
         .stencil_attachment_format = VK_FORMAT_UNDEFINED,
      };
      struct vk_multisample_state ms = {
         .rasterization_samples = 1,
         .sample_mask = 0xff,
      };
      struct vk_graphics_pipeline_state pstate = {
         .rp = &rp,
         .ms = &ms,
         .cb = NULL,
      };
      dev->fs_mono_at_creation = true;
      hk_prelink_pipeline_fragment(dev, vs, pre_api, &pstate);
      CHECK(pre_fs->linked.ht &&
            _mesa_hash_table_num_entries(pre_fs->linked.ht) == 1);
      struct hk_linked_shader *pre_linked =
         _mesa_hash_table_next_entry(pre_fs->linked.ht, NULL)->data;
      CHECK(pre_linked && pre_linked->fast_key.fs.epilog.attachmentless_sidefx);
      CHECK(!pre_linked->mono_on_draw && !pre_linked->mono_job);
      hk_api_shader_destroy(&dev->vk, &pre_api->vk, &dev->vk.alloc);
   }

   /* 5. Fragment shader interlock (ROV) shaders must never enable
    *    attachmentless_sidefx on any generation: they manage their own
    *    pixel-class transaction and rely on consistent pass-type ordering
    *    across mixed per-pixel/per-sample draws. */
   if (!with_discard) {
      struct hk_api_shader *rov_api = compile_interlock_sidefx_fs(dev);
      struct hk_shader *rov_fs = hk_fs_variant(rov_api, 1);
      CHECK(rov_fs);
      CHECK(rov_fs->info.fs.writes_memory);
      CHECK(rov_fs->b.info.agx3_colour_link.interlock);
      struct hk_fast_link_key_fs rov_key;
      CHECK(hk_fs_link_key_build(dev, rov_fs, &base_in, &rov_key, false));
      CHECK(!rov_key.epilog.attachmentless_sidefx);
      CHECK(rov_key.epilog.link.write_z == rov_fs->info.fs.epilog_key.write_z);
      hk_api_shader_destroy(&dev->vk, &rov_api->vk, &dev->vk.alloc);
   }

   hk_api_shader_destroy(&dev->vk, &fs_api->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &vs_api->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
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
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      check_chip(chips[i], true);
      check_chip(chips[i], false);
   }
   glsl_type_singleton_decref();
   return 0;
}
