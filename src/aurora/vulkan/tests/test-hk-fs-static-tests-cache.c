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

   return 0;
}
