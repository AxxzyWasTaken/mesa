/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host-only test for narrowing hk_fs_key depth/A2C test bits when the fragment
 * stage cannot discard (VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT).
 */
#undef NDEBUG
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_graphics_state.h"
#include "vk_shader.h"
#include "vk_shader_module.h"
#include "compiler/spirv/spirv.h"

#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static void
init_base_state(struct vk_graphics_pipeline_state *state,
                struct vk_vertex_input_state *vi,
                struct vk_input_assembly_state *ia,
                struct vk_rasterization_state *rs,
                struct vk_multisample_state *ms,
                struct vk_depth_stencil_state *ds,
                struct vk_render_pass_state *rp,
                struct vk_color_attachment_location_state *cal,
                struct vk_multiview_state *mv)
{
   memset(state, 0, sizeof(*state));
   memset(vi, 0, sizeof(*vi));
   memset(ia, 0, sizeof(*ia));
   memset(rs, 0, sizeof(*rs));
   memset(ms, 0, sizeof(*ms));
   memset(ds, 0, sizeof(*ds));
   memset(rp, 0, sizeof(*rp));
   memset(cal, 0, sizeof(*cal));
   memset(mv, 0, sizeof(*mv));

   ia->primitive_topology = MESA_PRIM_TRIANGLES;
   ms->rasterization_samples = 1;
   ms->sample_mask = 1;
   ds->depth.test_enable = true;
   ds->depth.write_enable = true;
   ds->depth.compare_op = VK_COMPARE_OP_LESS;
   rp->attachments = MESA_VK_RP_ATTACHMENT_COLOR_BIT(0) | MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
   rp->color_attachment_count = 1;
   rp->color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
   rp->depth_attachment_format = VK_FORMAT_D32_SFLOAT;

   state->shader_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   state->vi = vi;
   state->ia = ia;
   state->rs = rs;
   state->ms = ms;
   state->ds = ds;
   state->rp = rp;
   state->cal = cal;
   state->mv = mv;
}

static bool
hash_eq(const blake3_hash a, const blake3_hash b)
{
   return memcmp(a, b, sizeof(blake3_hash)) == 0;
}

int
main(void)
{
   struct hk_physical_device pdev = {0};
   struct vk_features features = {0};

   struct vk_graphics_pipeline_state st_wr, st_ro, st_off, st_always, st_bounds,
      st_dyn, st_msaa_noa2c, st_a2c, st_nocolor_noa2c, st_nocolor_a2c,
      st_fbl_noa2c, st_fbl_a2c;
   struct vk_vertex_input_state vi;
   struct vk_input_assembly_state ia;
   struct vk_rasterization_state rs;
   struct vk_multisample_state ms_wr, ms_msaa_noa2c, ms_a2c;
   struct vk_depth_stencil_state ds_wr, ds_ro, ds_off, ds_always, ds_bounds;
   struct vk_render_pass_state rp_color, rp_nocolor;
   struct vk_color_attachment_location_state cal;
   struct vk_multiview_state mv;

   init_base_state(&st_wr, &vi, &ia, &rs, &ms_wr, &ds_wr, &rp_color, &cal, &mv);
   ms_msaa_noa2c = ms_wr;
   ms_msaa_noa2c.rasterization_samples = 4;
   ms_msaa_noa2c.sample_mask = 0xf;
   ms_a2c = ms_msaa_noa2c;
   ms_a2c.alpha_to_coverage_enable = true;
   rp_nocolor = rp_color;
   rp_nocolor.attachments = MESA_VK_RP_ATTACHMENT_DEPTH_BIT;
   rp_nocolor.color_attachment_count = 0;

   ds_ro = ds_wr;
   ds_ro.depth.write_enable = false;

   ds_off = ds_wr;
   ds_off.depth.test_enable = false;
   ds_off.depth.write_enable = false;

   ds_always = ds_ro;
   ds_always.depth.compare_op = VK_COMPARE_OP_ALWAYS;

   ds_bounds = ds_ro;
   ds_bounds.depth.bounds_test.enable = true;
   ds_bounds.depth.bounds_test.max = 0.5f;

   st_ro = st_wr;
   st_ro.ds = &ds_ro;

   st_off = st_wr;
   st_off.ds = &ds_off;

   st_always = st_wr;
   st_always.ds = &ds_always;

   st_bounds = st_wr;
   st_bounds.ds = &ds_bounds;

   st_dyn = st_ro;
   BITSET_SET(st_dyn.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);

   st_msaa_noa2c = st_wr;
   st_msaa_noa2c.ms = &ms_msaa_noa2c;

   st_a2c = st_wr;
   st_a2c.ms = &ms_a2c;

   st_nocolor_noa2c = st_msaa_noa2c;
   st_nocolor_noa2c.rp = &rp_nocolor;

   st_nocolor_a2c = st_nocolor_noa2c;
   st_nocolor_a2c.ms = &ms_a2c;

   st_fbl_noa2c = st_msaa_noa2c;
   st_fbl_noa2c.pipeline_flags |=
      VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   st_fbl_a2c = st_fbl_noa2c;
   st_fbl_a2c.ms = &ms_a2c;

   CHECK(hk_device_shader_ops.hash_state_with_hints != NULL);

   /* Non-discarding FS (standalone and monolithic VS+FS / MS+FS): all depth
    * state variants and static A2C (with color outputs and no FBL) must share
    * one cache key. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };
   const VkShaderStageFlags stage_sets[] = {
      VK_SHADER_STAGE_FRAGMENT_BIT,
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); c++) {
      pdev.dev.chip = chips[c];
      for (unsigned i = 0; i < ARRAY_SIZE(stage_sets); i++) {
         const VkShaderStageFlags stages = stage_sets[i];
         blake3_hash h_wr, h_ro, h_off, h_always, h_bounds, h_dyn, h_msaa, h_a2c;
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_wr, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_wr);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_ro, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_ro);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_off, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_off);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_always, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_always);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_bounds, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_bounds);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_dyn, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_dyn);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_msaa_noa2c, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_msaa);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_a2c, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_a2c);

         CHECK(hash_eq(h_wr, h_ro));
         CHECK(hash_eq(h_wr, h_off));
         CHECK(hash_eq(h_wr, h_always));
         CHECK(hash_eq(h_wr, h_bounds));
         CHECK(hash_eq(h_wr, h_dyn));
         CHECK(hash_eq(h_msaa, h_a2c));

         /* Depth-only (no color attachments): A2C still changes
          * discard_color_outputs, so the keys must stay distinct. */
         blake3_hash h_nc0, h_nc1;
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_nocolor_noa2c, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_nc0);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_nocolor_a2c, &features, stages,
            VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_nc1);
         CHECK(!hash_eq(h_nc0, h_nc1));

         /* Depth/stencil feedback loop forces uses_discard at compile time, so
          * native AGX3 static A2C stays in the key. */
         if (agx_chip_native_agx3(chips[c])) {
            blake3_hash h_fbl0, h_fbl1;
            hk_device_shader_ops.hash_state_with_hints(
               &pdev.vk, &st_fbl_noa2c, &features, stages,
               VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_fbl0);
            hk_device_shader_ops.hash_state_with_hints(
               &pdev.vk, &st_fbl_a2c, &features, stages,
               VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT, h_fbl1);
            CHECK(!hash_eq(h_fbl0, h_fbl1));
         }

         /* Discarding FS (hints == 0): depth-write, read-only depth, and dynamic
          * depth must remain distinct so hk_fold_tests_zs, read_only_early_reject,
          * and static_tests_variant are preserved. */
         blake3_hash d_wr, d_ro, d_dyn;
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_wr, &features, stages, 0, d_wr);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_ro, &features, stages, 0, d_ro);
         hk_device_shader_ops.hash_state_with_hints(
            &pdev.vk, &st_dyn, &features, stages, 0, d_dyn);
         CHECK(!hash_eq(d_wr, d_ro));
         CHECK(!hash_eq(d_wr, d_dyn));
         CHECK(!hash_eq(d_ro, d_dyn));
      }
   }

   /* Verify signed-zero attachment format bits are dropped whenever the FS
    * does not preserve signed zero or does not write the corresponding depth
    * or float color outputs, and that VS-only stages never hash FS formats. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      pdev.dev.chip = chips[c];

      struct vk_graphics_pipeline_state st_unorm, st_fp16, st_2rt_fp16,
         st_d24, st_d32;
      struct vk_vertex_input_state vi2[5];
      struct vk_input_assembly_state ia2[5];
      struct vk_rasterization_state rs2[5];
      struct vk_multisample_state ms2[5];
      struct vk_depth_stencil_state ds2[5];
      struct vk_render_pass_state rp2[5];
      struct vk_color_attachment_location_state cal2[5];
      struct vk_multiview_state mv2[5];

      init_base_state(&st_unorm, &vi2[0], &ia2[0], &rs2[0], &ms2[0], &ds2[0],
                      &rp2[0], &cal2[0], &mv2[0]);
      init_base_state(&st_fp16, &vi2[1], &ia2[1], &rs2[1], &ms2[1], &ds2[1],
                      &rp2[1], &cal2[1], &mv2[1]);
      rp2[1].color_attachment_formats[0] = VK_FORMAT_R16G16B16A16_SFLOAT;

      init_base_state(&st_2rt_fp16, &vi2[2], &ia2[2], &rs2[2], &ms2[2],
                      &ds2[2], &rp2[2], &cal2[2], &mv2[2]);
      rp2[2].attachments |= MESA_VK_RP_ATTACHMENT_COLOR_BIT(1);
      rp2[2].color_attachment_count = 2;
      rp2[2].color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
      rp2[2].color_attachment_formats[1] = VK_FORMAT_R16G16B16A16_SFLOAT;
      cal2[2].color_map[0] = 0;
      cal2[2].color_map[1] = 1;

      init_base_state(&st_d24, &vi2[3], &ia2[3], &rs2[3], &ms2[3], &ds2[3],
                      &rp2[3], &cal2[3], &mv2[3]);
      rp2[3].depth_attachment_format = VK_FORMAT_X8_D24_UNORM_PACK32;

      init_base_state(&st_d32, &vi2[4], &ia2[4], &rs2[4], &ms2[4], &ds2[4],
                      &rp2[4], &cal2[4], &mv2[4]);
      rp2[4].depth_attachment_format = VK_FORMAT_D32_SFLOAT;

      const VkShaderStageFlags vs_fs =
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

      /* Without signed-zero preservation, all color & depth formats share key. */
      const uint32_t no_sz = VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT;
      blake3_hash a, b, d;
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_unorm, &features,
                                                 vs_fs, no_sz, a);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_fp16, &features,
                                                 vs_fs, no_sz, b);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d24, &features,
                                                 vs_fs, no_sz, d);
      CHECK(hash_eq(a, b));
      CHECK(hash_eq(a, d));

      /* With signed-zero preservation but NO FragDepth write, D24 and D32 share key. */
      const uint32_t loc0_only =
         VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT |
         ((uint32_t)(uint8_t)~BITFIELD_BIT(0) << VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d24, &features,
                                                 vs_fs, loc0_only, a);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d32, &features,
                                                 vs_fs, loc0_only, b);
      CHECK(hash_eq(a, b));

      /* 1-RT(UNORM) vs 2-RT(UNORM, FP16) share key when FS writes only loc 0. */
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_unorm, &features,
                                                 vs_fs, loc0_only, a);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_2rt_fp16, &features,
                                                 vs_fs, loc0_only, b);
      CHECK(hash_eq(a, b));

      /* When FS writes loc 0 with signed-zero preservation, UNORM vs FP16 stay distinct. */
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_fp16, &features,
                                                 vs_fs, loc0_only, b);
      CHECK(!hash_eq(a, b));

      /* When FS writes FragDepth with signed-zero preservation, D24 vs D32 stay distinct. */
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d24, &features,
                                                 vs_fs, 0, a);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d32, &features,
                                                 vs_fs, 0, b);
      CHECK(!hash_eq(a, b));

      /* VS-only partition never hashes FS color or depth formats. */
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_unorm, &features,
                                                 VK_SHADER_STAGE_VERTEX_BIT, 0, a);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_fp16, &features,
                                                 VK_SHADER_STAGE_VERTEX_BIT, 0, b);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_d24, &features,
                                                 VK_SHADER_STAGE_VERTEX_BIT, 0, d);
      CHECK(hash_eq(a, b));
      CHECK(hash_eq(a, d));
   }

   /* Verify vk_spirv_fs_hash_hints() SPIR-V scanner directly. */
   {
      const uint32_t spv_simple[] = {
         SpvMagicNumber, 0x00010500u, 0, 16, 0,
         (4u << SpvWordCountShift) | SpvOpDecorate, 5, SpvDecorationLocation, 0,
         (3u << SpvWordCountShift) | SpvOpTypeFloat, 2, 32,
         (4u << SpvWordCountShift) | SpvOpTypeVector, 3, 2, 4,
         (4u << SpvWordCountShift) | SpvOpTypePointer, 4, SpvStorageClassOutput, 3,
         (4u << SpvWordCountShift) | SpvOpVariable, 4, 5, SpvStorageClassOutput,
      };
      const uint32_t h_simple = vk_spirv_fs_hash_hints(spv_simple, sizeof(spv_simple));
      CHECK(h_simple & VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT);
      CHECK(h_simple & VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT);
      CHECK(h_simple & VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT);
      const uint8_t no_locs =
         (h_simple & VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_MASK) >>
         VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT;
      CHECK(no_locs == (uint8_t)~BITFIELD_BIT(0));

      const uint32_t spv_sz_depth[] = {
         SpvMagicNumber, 0x00010500u, 0, 32, 0,
         (4u << SpvWordCountShift) | SpvOpExecutionMode, 1,
            SpvExecutionModeSignedZeroInfNanPreserve, 32,
         (4u << SpvWordCountShift) | SpvOpDecorate, 5, SpvDecorationLocation, 0,
         (4u << SpvWordCountShift) | SpvOpDecorate, 9, SpvDecorationLocation, 1,
         (4u << SpvWordCountShift) | SpvOpDecorate, 10, SpvDecorationBuiltIn,
            SpvBuiltInFragDepth,
         (3u << SpvWordCountShift) | SpvOpTypeFloat, 2, 32,
         (4u << SpvWordCountShift) | SpvOpTypeVector, 3, 2, 4,
         (4u << SpvWordCountShift) | SpvOpTypePointer, 4, SpvStorageClassOutput, 3,
         (4u << SpvWordCountShift) | SpvOpVariable, 4, 5, SpvStorageClassOutput,
         (4u << SpvWordCountShift) | SpvOpTypeInt, 6, 32, 0,
         (4u << SpvWordCountShift) | SpvOpTypeVector, 7, 6, 4,
         (4u << SpvWordCountShift) | SpvOpTypePointer, 8, SpvStorageClassOutput, 7,
         (4u << SpvWordCountShift) | SpvOpVariable, 8, 9, SpvStorageClassOutput,
         (4u << SpvWordCountShift) | SpvOpTypePointer, 11, SpvStorageClassOutput, 2,
         (4u << SpvWordCountShift) | SpvOpVariable, 11, 10, SpvStorageClassOutput,
      };
      const uint32_t h_sz = vk_spirv_fs_hash_hints(spv_sz_depth, sizeof(spv_sz_depth));
      CHECK(h_sz & VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT);
      CHECK(!(h_sz & VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT));
      CHECK(!(h_sz & VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT));
      const uint8_t no_locs_sz =
         (h_sz & VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_MASK) >>
         VK_SHADER_HASH_STATE_FS_NO_COLOR_LOC_SHIFT;
      CHECK(no_locs_sz == (uint8_t)~BITFIELD_BIT(0));

      /* GLSL.std.450 Atan2 lowers via nir_atan2() with
       * nir_fp_preserve_signed_zero, so UNORM and FP16 pipelines must not
       * collide in the pipeline cache. */
      const uint32_t spv_atan2[] = {
         SpvMagicNumber, 0x00010500u, 0, 16, 0,
         (6u << SpvWordCountShift) | SpvOpExtInstImport, 1,
            0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u,
         (4u << SpvWordCountShift) | SpvOpDecorate, 5, SpvDecorationLocation, 0,
         (3u << SpvWordCountShift) | SpvOpTypeFloat, 2, 32,
         (4u << SpvWordCountShift) | SpvOpTypeVector, 3, 2, 4,
         (4u << SpvWordCountShift) | SpvOpTypePointer, 4, SpvStorageClassOutput, 3,
         (4u << SpvWordCountShift) | SpvOpVariable, 4, 5, SpvStorageClassOutput,
         (7u << SpvWordCountShift) | SpvOpExtInst, 2, 6, 1, 25u /* Atan2 */, 7, 8,
      };
      const uint32_t h_atan2 =
         vk_spirv_fs_hash_hints(spv_atan2, sizeof(spv_atan2));
      CHECK(h_atan2 & VK_SHADER_HASH_STATE_FS_NO_DISCARD_BIT);
      CHECK(h_atan2 & VK_SHADER_HASH_STATE_FS_NO_DEPTH_OUTPUT_BIT);
      CHECK(!(h_atan2 & VK_SHADER_HASH_STATE_FS_NO_SIGNED_ZERO_PRESERVE_BIT));

      struct vk_graphics_pipeline_state st_u, st_f;
      struct vk_vertex_input_state viu[2];
      struct vk_input_assembly_state iau[2];
      struct vk_rasterization_state rsu[2];
      struct vk_multisample_state msu[2];
      struct vk_depth_stencil_state dsu[2];
      struct vk_render_pass_state rpu[2];
      struct vk_color_attachment_location_state calu[2];
      struct vk_multiview_state mvu[2];
      init_base_state(&st_u, &viu[0], &iau[0], &rsu[0], &msu[0], &dsu[0],
                      &rpu[0], &calu[0], &mvu[0]);
      rpu[0].color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
      init_base_state(&st_f, &viu[1], &iau[1], &rsu[1], &msu[1], &dsu[1],
                      &rpu[1], &calu[1], &mvu[1]);
      rpu[1].color_attachment_formats[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
      blake3_hash hu, hf;
      const VkShaderStageFlags vs_fs =
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_u, &features,
                                                 vs_fs, h_atan2, hu);
      hk_device_shader_ops.hash_state_with_hints(&pdev.vk, &st_f, &features,
                                                 vs_fs, h_atan2, hf);
      CHECK(!hash_eq(hu, hf));

      CHECK(vk_spirv_fs_hash_hints(NULL, 0) == 0);
      CHECK(vk_spirv_fs_hash_hints(spv_simple, 12) == 0);
   }

   return 0;
}
