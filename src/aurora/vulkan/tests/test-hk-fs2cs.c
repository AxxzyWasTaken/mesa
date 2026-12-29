/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx3_ioto_uniform_program.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/layout/layout.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "util/u_math.h"
#include "hk-fs2cs-test.h"

struct fs2cs_nir_counts {
   unsigned tex_tex;
   unsigned tex_txl;
   unsigned tex_txd;
   unsigned shuffle_xor;
   unsigned load_gid;
   unsigned load_lid_idx;
   unsigned bindless_image_load;
   unsigned bindless_image_store;
   unsigned bindless_image_store_block;
   unsigned store_local_pixel;
   unsigned wg_barriers;
   unsigned load_lid;
   enum pipe_format last_block_store_fmt;
   unsigned store_output;
   unsigned load_interp;
   unsigned load_vid;
   unsigned ddx_ddy;
   unsigned ifs;
   unsigned pbe_desc_set_matches;
   unsigned tex_desc_set_matches;
   unsigned load_non_writeable;
   unsigned fsat_count;
   nir_alu_type last_store_type;
};

static void
analyze_cf_list(struct exec_list *cf_list, unsigned expected_pbe_set,
                struct fs2cs_nir_counts *c)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         c->ifs++;
         analyze_cf_list(&nif->then_list, expected_pbe_set, c);
         analyze_cf_list(&nif->else_list, expected_pbe_set, c);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         analyze_cf_list(&loop->body, expected_pbe_set, c);
      } else if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               if (nir_instr_as_alu(instr)->op == nir_op_fsat)
                  c->fsat_count++;
            } else if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op == nir_texop_tex)
                  c->tex_tex++;
               else if (tex->op == nir_texop_txl)
                  c->tex_txl++;
               else if (tex->op == nir_texop_txd)
                  c->tex_txd++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_shuffle_xor:
                  c->shuffle_xor++;
                  break;
               case nir_intrinsic_load_global_invocation_id:
                  c->load_gid++;
                  break;
               case nir_intrinsic_load_local_invocation_index:
                  c->load_lid_idx++;
                  break;
               case nir_intrinsic_load_local_invocation_id:
                  c->load_lid++;
                  break;
               case nir_intrinsic_store_local_pixel_agx:
                  c->store_local_pixel++;
                  break;
               case nir_intrinsic_bindless_image_store_block_agx:
                  c->bindless_image_store_block++;
                  c->last_block_store_fmt = nir_intrinsic_format(intr);
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->pbe_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_barrier:
                  if (nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
                     c->wg_barriers++;
                  break;
               case nir_intrinsic_bindless_image_load:
                  c->bindless_image_load++;
                  if (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE)
                     c->load_non_writeable++;
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->tex_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_bindless_image_store:
                  c->bindless_image_store++;
                  c->last_store_type = nir_intrinsic_src_type(intr);
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->pbe_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_store_output:
                  c->store_output++;
                  break;
               case nir_intrinsic_load_interpolated_input:
                  c->load_interp++;
                  break;
               case nir_intrinsic_load_vertex_id:
                  c->load_vid++;
                  break;
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddy_fine:
               case nir_intrinsic_ddy_coarse:
                  c->ddx_ddy++;
                  break;
               default:
                  break;
               }
            }
         }
      }
   }
}

static struct fs2cs_nir_counts
analyze_cs(nir_shader *cs, unsigned expected_pbe_set)
{
   struct fs2cs_nir_counts c = {0};
   nir_foreach_function_impl(impl, cs)
      analyze_cf_list(&impl->body, expected_pbe_set, &c);
   return c;
}

static nir_if *
find_first_top_if(nir_shader *cs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(cs);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static void
check_vs_eligibility(void)
{
   /* Eligible fullscreen VS. */
   nir_shader *ok = make_fullscreen_vs();
   CHECK(hk_fs2cs_vs_eligible(ok));
   ralloc_free(ok);

   /* Null / wrong stage. */
   CHECK(!hk_fs2cs_vs_eligible(NULL));
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   CHECK(!hk_fs2cs_vs_eligible(fs));
   ralloc_free(fs);

   /* Missing VARYING_BIT_POS. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "no_pos");
      nir_io_semantics sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(b.shader));
      ralloc_free(b.shader);
   }

   /* Forbidden output (layer). */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_io_semantics sem = {.location = VARYING_SLOT_LAYER, .num_slots = 1};
      nir_store_output(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0x1);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }

   /* Side effects (store_global). */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x1000));
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }

   /* Subgroup op in VS. */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      (void)nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }
}

static void
check_fs_eligibility(void)
{
   /* Eligible 2D tex FS. */
   nir_shader *ok = make_test_fs(TEST_FS_AFFINE_TEX);
   CHECK(hk_fs2cs_fs_eligible(ok, NULL));

   /* Shader metadata rejection (input attachments / image writes). */
   struct hk_shader meta = {0};
   meta.info.fs.has_input_attachments = true;
   CHECK(!hk_fs2cs_fs_eligible(ok, &meta));
   meta.info.fs.has_input_attachments = false;
   meta.info.writes_external_memory = true;
   CHECK(!hk_fs2cs_fs_eligible(ok, &meta));
   ralloc_free(ok);

   /* Discard / demote rejected. */
   {
      nir_shader *s = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_demote(&b);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(s, NULL));
      ralloc_free(s);
   }

   /* Depth write rejected. */
   {
      nir_shader *s = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_io_semantics sem = {.location = FRAG_RESULT_DEPTH, .num_slots = 1};
      nir_store_output(&b, nir_imm_float(&b, 0.5f), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0x1);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(s, NULL));
      ralloc_free(s);
   }

   /* Cube implicit-LOD texture rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "cube_fs");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec3(&b, 0, 0, 1));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Dual-source blend rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "dual_src_fs");
      nir_io_semantics out0 = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_io_semantics out1 = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
         .dual_source_blend_index = 1,
      };
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = out0, .write_mask = 0xf);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = out1, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* PerVertexKHR explicit vertex input (load_input_vertex) rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "per_vertex_fs");
      nir_io_semantics in_sem = {
         .location = VARYING_SLOT_VAR0,
         .num_slots = 1,
      };
      nir_def *v = nir_load_input_vertex(&b, 4, 32, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0),
                                         .io_semantics = in_sem);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, v, nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Fragment-only fully_covered / view_index / pixel_coord rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fully_covered_fs");
      nir_def *fc = nir_b2f32(&b, nir_load_fully_covered(&b));
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, nir_vec4(&b, fc, fc, fc, fc), nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Quad votes (both before and after lowering to quad_ballot_agx) must be
    * rejected so FS2CS never linearizes 2x2 quad lanes. */
   for (unsigned lowered = 0; lowered < 2; ++lowered) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "quad_vote_divergent_fs");
      b.shader->info.internal = false;
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_f2i32(&b, nir_channel(&b, fc, 0));
      nir_def *y = nir_f2i32(&b, nir_channel(&b, fc, 1));
      nir_def *cond = nir_igt_imm(&b, nir_irem(&b, x, nir_imm_int(&b, 8)), 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *r_val = zero;
      nir_def *g_val = zero;
      nir_if *nif = nir_push_if(&b, cond);
      {
         nir_def *v = nir_igt_imm(&b, nir_irem(&b, y, nir_imm_int(&b, 8)), 4);
         nir_def *any_v = nir_quad_vote_any(&b, 1, v);
         nir_def *all_v = nir_quad_vote_all(&b, 1, v);
         r_val = nir_bcsel(&b, any_v, nir_imm_float(&b, 1.0f), r_val);
         g_val = nir_bcsel(&b, all_v, nir_imm_float(&b, 1.0f), g_val);
      }
      nir_pop_if(&b, nif);
      nir_def *r = nir_if_phi(&b, r_val, zero);
      nir_def *g = nir_if_phi(&b, g_val, zero);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, nir_vec4(&b, r, g, nir_imm_float(&b, 0.0f),
                                    nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      if (lowered)
         agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17C);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Explicit quad-control execution modes must be rejected even without
    * surviving quad intrinsics. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_shader *s = make_test_fs(TEST_FS_AFFINE_TEX);
      if (mode == 0)
         s->info.fs.require_full_quads = true;
      else
         s->info.fs.quad_derivatives = true;
      CHECK(!hk_fs2cs_fs_eligible(s, NULL));
      ralloc_free(s);
   }

   /* Reading gl_FragCoord.xy is eligible, while reading gl_FragCoord.z must be
    * rejected because software z interpolation can differ by 1 ULP from the
    * hardware rasterizer. */
   for (unsigned comp = 0; comp < 3; ++comp) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fragcoord_comp_fs");
      b.shader->info.internal = false;
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *v = nir_channel(&b, fc, comp);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, nir_vec4(&b, v, v, v, v), nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      if (comp == 2)
         CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      else
         CHECK(hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }
}

static void
check_build_1tri_affine_txl_and_unswizzle(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);

   struct hk_fs2cs_key key = {
      .vs_id = 1,
      .fs_id = 2,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .indexed = 0,
      .rt_count = 1,
      .pbe_set = 2,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};

   bool uses_txd = true;
   nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs != NULL);
   CHECK(!uses_txd);
   CHECK(cs->info.stage == MESA_SHADER_COMPUTE);
   CHECK(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8 &&
         cs->info.workgroup_size[2] == 1);

   struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
   CHECK(c.tex_tex == 0);
   CHECK(c.tex_txd == 0);
   CHECK(c.tex_txl == 2); /* fast full_cover branch + slow fallback branch */
   CHECK(c.shuffle_xor == 0);
   CHECK(c.load_gid == 1);
   CHECK(c.bindless_image_store == 2);
   CHECK(c.pbe_desc_set_matches == 2);
   CHECK(c.last_store_type == nir_type_float32);
   CHECK(c.store_output == 0);
   CHECK(c.load_interp == 0);
   CHECK(c.load_vid == 0);
   CHECK(c.ifs >= 3); /* full_cover + fast/slow do_store */

   /* Fast full_cover branch must un-swizzle to global_invocation_id with zero
    * local_invocation_index or shuffle_xor and lower tex to txl. */
   nir_if *fc_if = find_first_top_if(cs);
   CHECK(fc_if != NULL);
   struct fs2cs_nir_counts fast = {0};
   analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
   CHECK(fast.tex_tex == 0);
   CHECK(fast.tex_txd == 0);
   CHECK(fast.tex_txl == 1);
   CHECK(fast.shuffle_xor == 0);
   CHECK(fast.load_gid == 1);
   CHECK(fast.load_lid_idx == 0);
   CHECK(fast.bindless_image_store == 1);
   CHECK(fast.pbe_desc_set_matches == 1);

   ralloc_free(cs);
   ralloc_free(vs);
   ralloc_free(fs);
}

static void
check_build_2tri_strip_fan_and_list(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   nir_shader *fs_uint = make_test_fs(TEST_FS_UINT_SOLID);
   struct agx_robustness vbo_rs = {0};

   /* 2-tri strip (4 verts) and 2-tri fan (4 verts): full_cover fast path gets
    * affine txl while slow path handles partial coverage. */
   const enum hk_fs2cs_topology topos[2] = {
      HK_FS2CS_TOPO_TRI_STRIP,
      HK_FS2CS_TOPO_TRI_FAN,
   };
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_fs2cs_key key = {
         .vs_id = 10 + i,
         .fs_id = 20,
         .num_verts = 4,
         .topology = topos[i],
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 3,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_tex == 0);
      CHECK(c.tex_txl >= 1); /* fast-path full_cover branch */
      CHECK(c.bindless_image_store == 2); /* fast path + slow path */
      CHECK(c.pbe_desc_set_matches == 2);
      CHECK(c.store_output == 0);
      CHECK(c.load_interp == 0);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.tex_txl == 1);
      CHECK(fast.shuffle_xor == 0);
      CHECK(fast.load_gid == 1);
      CHECK(fast.load_lid_idx == 0);
      ralloc_free(cs);
   }

   /* Indexed 2-tri list (6 verts) targeting UINT RT: 6-vertex TRI_LIST quads
    * now emit both the runtime-verified full_cover fast path and the general
    * slow path. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 30,
         .fs_id = 31,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 1,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_uint, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.shuffle_xor == 0);
      CHECK(c.bindless_image_store == 2);
      CHECK(c.pbe_desc_set_matches == 2);
      CHECK(c.last_store_type == nir_type_uint32);
      CHECK(c.store_output == 0);
      ralloc_free(cs);
   }

   /* 2-tri list (6 verts) with affine textured FS gets affine txl + no
    * shuffle_xor in its full_cover fast branch, matching strip/fan quads. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 32,
         .fs_id = 33,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_tex == 0);
      CHECK(c.tex_txl >= 1);
      CHECK(c.bindless_image_store == 2);
      CHECK(c.pbe_desc_set_matches == 2);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.tex_txl == 1);
      CHECK(fast.shuffle_xor == 0);
      CHECK(fast.load_gid == 1);
      CHECK(fast.load_lid_idx == 0);
      ralloc_free(cs);
   }

   ralloc_free(vs);
   ralloc_free(fs_tex);
   ralloc_free(fs_uint);
}

static void
check_build_non_uniform_fallback_and_affine_ddx(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Non-affine texture coordinates (uv * uv) must fall back to txd +
    * shuffle_xor quad derivatives and keep local_invocation_index swizzling. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 40,
         .fs_id = 41,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_tex == 0);
      CHECK(c.tex_txl == 0);
      CHECK(c.tex_txd == 2);
      CHECK(c.shuffle_xor >= 8); /* 2 branches x 2 comps x (ddx + ddy) */
      CHECK(c.load_gid == 0);
      CHECK(c.load_lid_idx >= 1);
      CHECK(c.bindless_image_store == 2);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Explicit ddx/ddy on affine varying must fold analytically without
    * shuffle_xor and un-swizzle the fast branch to global_invocation_id. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_DDX_DDY);
      struct hk_fs2cs_key key = {
         .vs_id = 42,
         .fs_id = 43,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.ddx_ddy == 0);
      CHECK(c.shuffle_xor == 0);
      CHECK(c.load_gid == 1);
      CHECK(c.bindless_image_store == 2);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.shuffle_xor == 0);
      CHECK(fast.load_gid == 1);
      CHECK(fast.load_lid_idx == 0);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Invalid inputs return NULL cleanly. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key bad = {.num_verts = 5, .rt_count = 1};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad, vbo_rs, NULL) == NULL);
      struct hk_fs2cs_key bad_rt0 = {.num_verts = 3, .rt_count = 0};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad_rt0, vbo_rs, NULL) == NULL);
      struct hk_fs2cs_key bad_rt5 = {
         .num_verts = 3, .rt_count = HK_FS2CS_MAX_RTS + 1};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad_rt5, vbo_rs, NULL) == NULL);
      CHECK(hk_nir_build_fs2cs(NULL, fs, &bad, vbo_rs, NULL) == NULL);
      ralloc_free(fs);
   }

   ralloc_free(vs);
}

static void
check_back_face_agx_lowering(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "back_face_fs");
   nir_def *bf = nir_load_back_face_agx(&b, 1);
   nir_def *col = nir_bcsel(&b, bf, nir_imm_vec4(&b, 1, 0, 0, 1),
                            nir_imm_vec4(&b, 0, 1, 0, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&b, col, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   CHECK(hk_fs2cs_fs_eligible(b.shader, NULL));

   struct hk_fs2cs_key key = {
      .vs_id = 50,
      .fs_id = 51,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, b.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               CHECK(op != nir_intrinsic_load_back_face_agx);
               CHECK(op != nir_intrinsic_load_front_face);
            }
         }
      }
   }

   ralloc_free(cs);
   ralloc_free(b.shader);
   ralloc_free(vs);
}

static void
check_2tri_overlap_order_t1_wins(void)
{
   /* Two identical overlapping triangles (k=0..2 and k=3..5): primitive 1 must
    * win over primitive 0 when both cover the pixel. With the inverted
    * (!t0.covered && t1.covered) bug, CSE collapses t0.covered == t1.covered
    * and folds prim_id to constant 0. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "overlap_vs");
   nir_def *vid = nir_umod_imm(&vb, nir_load_vertex_id(&vb), 3);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "prim_id_fs");
   nir_def *pid = nir_load_primitive_id(&fb);
   nir_def *tag = nir_bcsel(&fb, nir_ieq_imm(&fb, pid, 1),
                            nir_imm_int(&fb, 0x1111),
                            nir_imm_int(&fb, 0x2222));
   nir_def *col = nir_vec4(&fb, tag, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                           nir_imm_int(&fb, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 60,
      .fs_id = 61,
      .num_verts = 6,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* With t1 winning overlap (use_t1 = t1.covered), covered pixels select
    * 0x1111 (primitive 1), never 0x2222 (primitive 0). */
   unsigned stores = 0;
   bool saw_prim1 = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_store)
               continue;
            stores++;
            nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
            if (nir_scalar_is_alu(ch0) &&
                nir_scalar_alu_op(ch0) == nir_op_bcsel) {
               nir_scalar tval = nir_scalar_chase_alu_src(ch0, 1);
               CHECK(!nir_scalar_is_const(tval) ||
                     nir_scalar_as_uint(tval) == 0x1111);
               if (nir_scalar_is_const(tval) &&
                   nir_scalar_as_uint(tval) == 0x1111)
                  saw_prim1 = true;
               else if (nir_scalar_is_alu(tval) &&
                        nir_scalar_alu_op(tval) == nir_op_bcsel) {
                  nir_scalar inner = nir_scalar_chase_alu_src(tval, 1);
                  if (nir_scalar_is_const(inner) &&
                      nir_scalar_as_uint(inner) == 0x1111)
                     saw_prim1 = true;
               }
            }
         }
      }
   }
   CHECK(stores == 1);
   CHECK(saw_prim1);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_varying_primitive_id_strip(void)
{
   /* Vulkan SPIR-V -> NIR delivers fragment gl_PrimitiveID as load_input at
    * VARYING_SLOT_PRIMITIVE_ID before backend lowering. On a 4-vertex
    * fullscreen TRIANGLE_STRIP (two triangles, prim 0 and prim 1), FS2CS must:
    *  1. route VARYING_SLOT_PRIMITIVE_ID to fs_prim_id (not an unwritten VS
    *     varying that folds to 0), and
    *  2. skip the convex-quad single-tri fast path (which hardcodes prim_id=0).
    */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "quad_strip_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *x = nir_bcsel(&vb, nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 1), 0),
                          nir_imm_float(&vb, 1.0f), nir_imm_float(&vb, -1.0f));
   nir_def *y = nir_bcsel(&vb, nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 2), 0),
                          nir_imm_float(&vb, 1.0f), nir_imm_float(&vb, -1.0f));
   nir_def *pos =
      nir_vec4(&vb, x, y, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "varying_prim_id_fs");
   nir_io_semantics pid_sem = {
      .location = VARYING_SLOT_PRIMITIVE_ID,
      .num_slots = 1,
   };
   nir_def *pid = nir_load_input(&fb, 1, 32, nir_imm_int(&fb, 0),
                                 .io_semantics = pid_sem,
                                 .dest_type = nir_type_uint32);
   nir_def *tag = nir_bcsel(&fb, nir_ieq_imm(&fb, pid, 1),
                            nir_imm_int(&fb, 0x3333),
                            nir_imm_int(&fb, 0x4444));
   nir_def *col = nir_vec4(&fb, tag, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                           nir_imm_int(&fb, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   CHECK(hk_fs2cs_vs_eligible(vb.shader));
   CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

   struct hk_fs2cs_key key = {
      .vs_id = 62,
      .fs_id = 63,
      .num_verts = 4,
      .topology = HK_FS2CS_TOPO_TRI_STRIP,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* Must emit a non-constant selection reaching 0x3333 (prim 1) and must NOT
    * take the convex-quad fast path (which emits a second store with prim=0). */
   unsigned stores = 0;
   bool saw_prim1_tag = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               for (unsigned c = 0; c < lc->def.num_components; ++c) {
                  if (lc->def.bit_size == 32 && lc->value[c].u32 == 0x3333)
                     saw_prim1_tag = true;
               }
            }
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_bindless_image_store) {
               stores++;
            }
         }
      }
   }
   CHECK(stores == 1);
   CHECK(saw_prim1_tag);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_flat_f16_varying_narrowing(void)
{
   /* VS loads dynamic f16 and u16 from a global constant address so they cannot
    * constant-fold away, then stores them to VAR0 (f16) and VAR1 (u16). */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "flat16_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);

   nir_def *dyn_addr = nir_iadd_imm(&vb, nir_load_root_agx(&vb), 64);
   nir_def *f16_in = nir_load_global_constant(&vb, 1, 16, dyn_addr, .align_mul = 2);
   nir_def *u16_in =
      nir_load_global_constant(&vb, 1, 16, nir_iadd_imm(&vb, dyn_addr, 2),
                               .align_mul = 2);
   nir_io_semantics var0 = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
   nir_io_semantics var1 = {.location = VARYING_SLOT_VAR1, .num_slots = 1};
   nir_store_output(&vb, f16_in, nir_imm_int(&vb, 0), .io_semantics = var0,
                    .write_mask = 0x1, .src_type = nir_type_float16);
   nir_store_output(&vb, u16_in, nir_imm_int(&vb, 0), .io_semantics = var1,
                    .write_mask = 0x1, .src_type = nir_type_uint16);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "flat16_fs");
   nir_def *f16 = nir_load_input(&fb, 1, 16, nir_imm_int(&fb, 0),
                                 .io_semantics = var0,
                                 .dest_type = nir_type_float16);
   nir_def *u16 = nir_load_input(&fb, 1, 16, nir_imm_int(&fb, 0),
                                 .io_semantics = var1,
                                 .dest_type = nir_type_uint16);
   nir_def *col = nir_vec4(&fb, nir_f2f32(&fb, f16), nir_u2f32(&fb, u16),
                           nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 70,
      .fs_id = 71,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* Verify the flat float16 path does NOT use u2u16 on the float16 value
    * (f2f32(f2f16(f2f32(f16_in))) may fold to f2f32(f16_in) via algebraic opt,
    * whereas the broken path kept u2u16(f2f32(f16_in))). */
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_u2u16) {
               nir_instr *src_instr = nir_def_instr(alu->src[0].src.ssa);
               if (src_instr->type == nir_instr_type_alu)
                  CHECK(nir_instr_as_alu(src_instr)->op != nir_op_f2f32);
            }
         }
      }
   }

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_frag_coord_center(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragcoord_center_fs");
   nir_def *fc = nir_load_frag_coord(&fb);
   nir_def *x = nir_channel(&fb, fc, 0), *y = nir_channel(&fb, fc, 1);
   nir_def *color = nir_vec4(&fb, x, y, nir_ddx(&fb, x), nir_ddy(&fb, y));
   nir_io_semantics sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, color, nir_imm_int(&fb, 0), .io_semantics = sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   /* Match the single-sample fragment program retained for FS2CS. */
   nir_lower_wpos_center(fb.shader);
   agx_nir_lower_sample_intrinsics(fb.shader, false);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   unsigned stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(cs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_bindless_image_store)
            continue;

         /* Both paths must write (pixel.xy + 0.5, 1, 1). On the general
          * path take the covered value, ignoring the clear color.
          */
         for (unsigned i = 0; i < 4; ++i) {
            nir_scalar s = nir_scalar_resolved(intr->src[3].ssa, i);
            if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel)
               s = nir_scalar_chase_alu_src(s, 1);
            if (i >= 2) {
               CHECK(nir_scalar_is_const(s) && nir_scalar_as_float(s) == 1.0);
               continue;
            }
            CHECK(nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fadd);
            nir_scalar a = nir_scalar_chase_alu_src(s, 0);
            unsigned c = nir_scalar_is_const(a) ? 0 : 1;
            nir_scalar offset = nir_scalar_chase_alu_src(s, c);
            nir_scalar xy = nir_scalar_chase_alu_src(s, 1 - c);
            CHECK(nir_scalar_is_const(offset) &&
                  nir_scalar_as_float(offset) == 0.5);
            CHECK(nir_scalar_is_alu(xy) &&
                  nir_scalar_alu_op(xy) == nir_op_i2f32);
            CHECK(nir_scalar_equal(nir_scalar_chase_alu_src(xy, 0),
                                   nir_scalar_resolved(intr->src[1].ssa, i)));
         }
         stores++;
      }
   }
   CHECK(stores == 2);
   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_depth_clamp_and_clip_separation(void)
{
   /* Use z_ndc = 2.0 (outside [0, 1] and [-1, 1]) so depth clipping depends on
    * HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE while z_frag clamping independently
    * depends on HK_FS2CS_FLAG_DEPTH_CLAMP. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "z2_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 2.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);
   nir_shader *vs = vb.shader;
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragcoord_fs");
   nir_def *fc = nir_load_frag_coord(&fb);
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, fc, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 80,
      .fs_id = 81,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   bool saw_clamp_flag = false;
   bool saw_clip_disable_flag = false;
   bool saw_fmin = false;
   bool saw_fmax = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iand) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_is_const(alu->src[i].src)) {
                     uint64_t v = nir_src_as_uint(alu->src[i].src);
                     if (v == HK_FS2CS_FLAG_DEPTH_CLAMP)
                        saw_clamp_flag = true;
                     if (v == HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE)
                        saw_clip_disable_flag = true;
                  }
               }
            } else if (alu->op == nir_op_fmin) {
               saw_fmin = true;
            } else if (alu->op == nir_op_fmax) {
               saw_fmax = true;
            }
         }
      }
   }
   CHECK(saw_clamp_flag);
   CHECK(saw_clip_disable_flag);
   CHECK(saw_fmin && saw_fmax);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_mrt_and_color_map_remapping(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* 4-RT MRT with mixed FLOAT/UINT/SINT types and distinct PBE descriptor
    * offsets (0, 32, 64, 96). */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt4_fs");
      for (unsigned rt = 0; rt < 4; ++rt) {
         nir_io_semantics sem = {
            .location = FRAG_RESULT_DATA0 + rt,
            .num_slots = 1,
         };
         nir_def *v =
            rt == 1 ? nir_imm_ivec4(&fb, 10, 20, 30, 40)
            : rt == 2 ? nir_imm_ivec4(&fb, -1, -2, -3, -4)
                      : nir_imm_vec4(&fb, 0.25f * (rt + 1), 0.5f, 0.75f, 1.0f);
         nir_alu_type st =
            rt == 1 ? nir_type_uint32
            : rt == 2 ? nir_type_int32
                      : nir_type_float32;
         nir_store_output(&fb, v, nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = st);
      }
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_fs2cs_key key = {
         .vs_id = 90,
         .fs_id = 91,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 4,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_UINT, 1),
            make_rt_key(HK_FS2CS_RT_SINT, 2),
            make_rt_key(HK_FS2CS_RT_FLOAT, 3),
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      CHECK(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8);
      CHECK(cs->info.num_images == 4);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_store == 4);
      CHECK(fast.pbe_desc_set_matches == 4);
      CHECK(fast.bindless_image_load == 0);
      CHECK(fast.wg_barriers == 0);

      /* Check distinct PBE descriptor offsets 0, 32, 64, 96 and per-RT types. */
      uint32_t seen_off_mask = 0;
      nir_alu_type rt_types[4] = {0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               CHECK(nir_src_is_const(h->src[0]));
               unsigned off = nir_src_as_uint(h->src[0]);
               CHECK(off % sizeof(struct hk_native_pbe_descriptor) == 0);
               unsigned idx = off / sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 4);
               seen_off_mask |= BITFIELD_BIT(idx);
               rt_types[idx] = nir_intrinsic_src_type(intr);
            }
         }
      }
      CHECK(seen_off_mask == 0xf);
      CHECK(rt_types[0] == nir_type_float32);
      CHECK(rt_types[1] == nir_type_uint32);
      CHECK(rt_types[2] == nir_type_int32);
      CHECK(rt_types[3] == nir_type_float32);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* 2-RT MRT with swapped color_map (att 0 <- DATA1, att 1 <- DATA0) and
    * FRAG_RESULT_COLOR broadcast check. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_remap_fs");
      nir_io_semantics sem0 = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
      nir_io_semantics sem1 = {.location = FRAG_RESULT_DATA1, .num_slots = 1};
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xAAAA, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem0,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xBBBB, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem1,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 92,
         .fs_id = 93,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .pbe_set = 1,
         .rts = {
            make_rt_key(HK_FS2CS_RT_UINT, 1), /* att 0 reads DATA1 (0xBBBB) */
            make_rt_key(HK_FS2CS_RT_UINT, 0), /* att 1 reads DATA0 (0xAAAA) */
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      uint32_t rt_val[2] = {0, 0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               unsigned idx =
                  nir_src_as_uint(h->src[0]) /
                  sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 2);
               nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
               CHECK(nir_scalar_is_const(ch0));
               rt_val[idx] = nir_scalar_as_uint(ch0);
            }
         }
      }
      CHECK(rt_val[0] == 0xBBBB);
      CHECK(rt_val[1] == 0xAAAA);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* 2-RT MRT FRAG_RESULT_COLOR broadcast: both RT0 and RT1 must receive the
    * broadcast color regardless of fs_loc mapping. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_bcast_fs");
      nir_io_semantics sem = {.location = FRAG_RESULT_COLOR, .num_slots = 1};
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xCAFE, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_fs2cs_key key = {
         .vs_id = 94,
         .fs_id = 95,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .pbe_set = 1,
         .rts = {
            make_rt_key(HK_FS2CS_RT_UINT, 0),
            make_rt_key(HK_FS2CS_RT_UINT, 1),
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      uint32_t rt_val[2] = {0, 0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               unsigned idx =
                  nir_src_as_uint(h->src[0]) /
                  sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 2);
               nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
               CHECK(nir_scalar_is_const(ch0));
               rt_val[idx] = nir_scalar_as_uint(ch0);
            }
         }
      }
      CHECK(rt_val[0] == 0xCAFE);
      CHECK(rt_val[1] == 0xCAFE);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* FS writing only FRAG_RESULT_DATA1 is eligible for MRT; FS writing only
    * FRAG_RESULT_DATA4 (beyond HK_FS2CS_MAX_RTS) is rejected. */
   {
      nir_builder b1 = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "data1_only_fs");
      nir_io_semantics sem1 = {.location = FRAG_RESULT_DATA1, .num_slots = 1};
      nir_store_output(&b1, nir_imm_vec4(&b1, 1, 0, 0, 1), nir_imm_int(&b1, 0),
                       .io_semantics = sem1, .write_mask = 0xf);
      nir_shader_gather_info(b1.shader, b1.impl);
      CHECK(hk_fs2cs_fs_eligible(b1.shader, NULL));
      ralloc_free(b1.shader);

      nir_builder b4 = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "data4_only_fs");
      nir_io_semantics sem4 = {.location = FRAG_RESULT_DATA4, .num_slots = 1};
      nir_store_output(&b4, nir_imm_vec4(&b4, 1, 0, 0, 1), nir_imm_int(&b4, 0),
                       .io_semantics = sem4, .write_mask = 0xf);
      nir_shader_gather_info(b4.shader, b4.impl);
      CHECK(!hk_fs2cs_fs_eligible(b4.shader, NULL));
      ralloc_free(b4.shader);
   }

   ralloc_free(vs);
}

static void
check_blend_and_partial_writemask(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* 1-RT alpha blend on UNORM:
    * - 16x16 workgroup
    * - 1 bindless_image_load per branch at offset 1 * sizeof(pbe) with
    *   access == 0 (never ACCESS_NON_WRITEABLE)
    * - workgroup execution barrier strictly before bindless_image_store
    * - UNORM fsat clamping on src, dst, blend_constants, and output */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 100,
         .fs_id = 101,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_CONSTANT_COLOR,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
            },
         },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      CHECK(cs->info.workgroup_size[0] == 16 && cs->info.workgroup_size[1] == 16);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_load == 1);
      CHECK(fast.tex_desc_set_matches == 1);
      CHECK(fast.load_non_writeable == 0);
      CHECK(fast.wg_barriers == 1);
      CHECK(fast.bindless_image_store == 1);
      CHECK(fast.pbe_desc_set_matches == 1);
      /* src, dst, blend_constants, and final output all clamped via fsat. */
      CHECK(fast.fsat_count >= 4);

      /* Verify load < barrier < store ordering in fast branch. */
      int phase = 0;
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type == nir_cf_node_if) {
            struct fs2cs_nir_counts sub = {0};
            analyze_cf_list(&nir_cf_node_as_if(n)->then_list, key.pbe_set, &sub);
            if (sub.bindless_image_load) {
               CHECK(phase == 0);
               phase = 1;
            }
            if (sub.bindless_image_store) {
               CHECK(phase == 2);
               phase = 3;
            }
         } else if (n->type == nir_cf_node_block) {
            nir_foreach_instr(instr, nir_cf_node_as_block(n)) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_barrier) {
                  CHECK(phase == 1);
                  phase = 2;
               }
            }
         }
      }
      CHECK(phase == 3);
      ralloc_free(cs);
   }

   /* Exercise all 5 blend ops + SNORM clamping + SRC_ALPHA_SATURATE. */
   const VkBlendOp ops[5] = {
      VK_BLEND_OP_ADD,
      VK_BLEND_OP_SUBTRACT,
      VK_BLEND_OP_REVERSE_SUBTRACT,
      VK_BLEND_OP_MIN,
      VK_BLEND_OP_MAX,
   };
   for (unsigned i = 0; i < 5; ++i) {
      struct hk_fs2cs_key key = {
         .vs_id = 110 + i,
         .fs_id = 115,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_SNORM,
               .write_mask = 0x7,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = (uint8_t)ops[i],
               .alpha_op = (uint8_t)ops[i],
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
               .dst_color = VK_BLEND_FACTOR_DST_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      CHECK(cs->info.workgroup_size[0] == 16 && cs->info.workgroup_size[1] == 16);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_load == 2);
      CHECK(c.wg_barriers == 2);
      CHECK(c.bindless_image_store == 2);
      ralloc_free(cs);
   }

   /* 3-RT MRT mixed pass:
    * - RT0: partial write_mask = 0x7, unblended -> reads dst (offset 3 * 32)
    * - RT1: full write_mask = 0xf, unblended (e.g. non-partial alpha-less RT)
    *        -> MUST NOT read dst!
    * - RT2: write_mask = 0x0 -> MUST NOT read dst! Only clear-gated store! */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_mixed_mask_fs");
      for (unsigned rt = 0; rt < 3; ++rt) {
         nir_io_semantics sem = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1};
         nir_store_output(&fb, nir_imm_vec4(&fb, 0.2f, 0.4f, 0.6f, 0.8f),
                          nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = nir_type_float32);
      }
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 120,
         .fs_id = 121,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 3,
         .needs_dst_read = 1,
         .pbe_set = 1,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x7,
               .fs_loc = 0,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 1,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x0,
               .fs_loc = 2,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_load == 1); /* ONLY RT0 reads dst! */
      CHECK(fast.wg_barriers == 1);
      CHECK(fast.bindless_image_store == 3);
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   ralloc_free(fs_tex);
   ralloc_free(vs);
}

static void
check_clear_color_normalization(void)
{
   const uint32_t raw_f[4] = {fui(0.25f), fui(0.5f), fui(0.75f), fui(0.0f)};
   uint32_t out[4];

   /* Full RGBA / BGRA formats keep all 4 channels verbatim. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8A8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == raw_f[3]);
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_B8G8R8A8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == raw_f[3]);

   /* Alpha-less float/norm formats force missing alpha to 1.0f so LOAD_OP_CLEAR
    * + DST_ALPHA / ONE_MINUS_DST_ALPHA / SRC_ALPHA_SATURATE matches txf. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8X8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == fui(1.0f));
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R11G11B10_FLOAT, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == fui(1.0f));

   /* 1- and 2-channel formats zero missing RGB channels and set alpha to 1.0f. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == 0u && out[2] == 0u &&
         out[3] == fui(1.0f));
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R16G16_FLOAT, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == 0u &&
         out[3] == fui(1.0f));

   /* Pure integer formats normalize missing channels to 0u / 1u. */
   const uint32_t raw_u[4] = {7u, 9u, 11u, 0u};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8_UINT, raw_u, out);
   CHECK(out[0] == 7u && out[1] == 0u && out[2] == 0u && out[3] == 1u);

   /* Unsigned float (R11G11B10_FLOAT) clamps negative/NaN channels to 0.0f
    * while preserving positive values > 1.0f and forcing alpha to 1.0f. */
   const uint32_t raw_uf[4] = {fui(-1.0f), fui(NAN), fui(3.5f), fui(0.0f)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R11G11B10_FLOAT, raw_uf, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 0.0f && uif(out[2]) == 3.5f &&
         uif(out[3]) == 1.0f);

   /* UNORM/sRGB clamp to [0, 1] in linear space; SNORM clamps to [-1, 1];
    * NaN clamps to 0.0f. */
   const uint32_t raw_oob[4] = {fui(-2.0f), fui(2.0f), fui(0.5f), fui(NAN)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_B8G8R8X8_SRGB, raw_oob, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 1.0f && uif(out[2]) == 0.5f &&
         uif(out[3]) == 1.0f);
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8A8_SNORM, raw_oob, out);
   CHECK(uif(out[0]) == -1.0f && uif(out[1]) == 1.0f && uif(out[2]) == 0.5f &&
         uif(out[3]) == 0.0f);

   /* A8_UNORM zeros missing RGB and clamps alpha to [0, 1]. */
   const uint32_t raw_a8[4] = {fui(1.0f), fui(1.0f), fui(1.0f), fui(1.5f)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_A8_UNORM, raw_a8, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 0.0f && uif(out[2]) == 0.0f &&
         uif(out[3]) == 1.0f);
}

static void
verify_m5_indexed_dst_loads(nir_shader *cs, unsigned pbe_set, unsigned rt_count,
                            uint32_t expected_rt_mask)
{
   CHECK(agx_nir_lower_g17g_indexed_reads(cs));
   NIR_PASS(_, cs, nir_opt_constant_folding);
   NIR_PASS(_, cs, nir_opt_copy_prop);
   nir_validate_shader(cs, "fs2cs_m5_indexed_reads");

   const size_t upload_B =
      offsetof(struct hk_fs2cs_desc_table, tex_heap[rt_count]);
   uint32_t seen_rt_mask = 0;
   unsigned load_count = 0;

   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;

            load_count++;
            /* M5 indexed read rewrites handle to desc_set 0 carrying u2u64(idx). */
            nir_intrinsic_instr *h =
               nir_src_as_intrinsic(intr->src[0]);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(nir_intrinsic_desc_set(h) == 0);

            nir_alu_instr *widen = nir_src_as_alu(h->src[0]);
            CHECK(widen && widen->op == nir_op_u2u64);

            nir_intrinsic_instr *idx_ld =
               nir_src_as_intrinsic(widen->src[0].src);
            CHECK(idx_ld &&
                  idx_ld->intrinsic == nir_intrinsic_load_global_constant);
            CHECK(idx_ld->def.bit_size == 32 &&
                  idx_ld->def.num_components == 1);

            /* Address must be load_descriptor_set_agx(pbe_set) + exact
             * tex_heap[rt].index offset within the uploaded desc table. */
            nir_alu_instr *add = nir_src_as_alu(idx_ld->src[0]);
            CHECK(add && add->op == nir_op_iadd);

            nir_intrinsic_instr *set_ld = NULL;
            uint64_t byte_off = 0;
            bool found_off = false;
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(add->src[s].src)) {
                  byte_off = nir_src_as_uint(add->src[s].src);
                  found_off = true;
               } else {
                  nir_intrinsic_instr *cand =
                     nir_src_as_intrinsic(add->src[s].src);
                  if (cand &&
                      cand->intrinsic == nir_intrinsic_load_descriptor_set_agx)
                     set_ld = cand;
               }
            }
            CHECK(set_ld != NULL && found_off);
            CHECK(nir_intrinsic_desc_set(set_ld) == pbe_set);
            CHECK(byte_off >= offsetof(struct hk_fs2cs_desc_table, tex_heap));
            CHECK(byte_off + sizeof(uint32_t) <= upload_B);

            const size_t rel =
               byte_off - offsetof(struct hk_fs2cs_desc_table, tex_heap);
            const size_t stride =
               sizeof(((struct hk_fs2cs_desc_table *)0)->tex_heap[0]);
            CHECK((rel % stride) == 0);
            unsigned rt = rel / stride;
            CHECK(rt < rt_count);
            seen_rt_mask |= BITFIELD_BIT(rt);
         }
      }
   }

   CHECK(seen_rt_mask == expected_rt_mask);
   CHECK(load_count == util_bitcount(expected_rt_mask) * 2u); /* fast + slow */
}

static void
check_m5_indexed_read_abi(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* 1-RT blended pass. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_UINT_SOLID);
      struct hk_fs2cs_key key = {
         .vs_id = 140,
         .fs_id = 141,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      verify_m5_indexed_dst_loads(cs, key.pbe_set, 1, BITFIELD_BIT(0));
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* 4-RT MRT with RT0 blended, RT1 full-mask unblended (no dst read),
    * RT2 partial write_mask=0x7, RT3 blended. Exercises all 4 tex_heap slots
    * and confirms zero OOB loads past tex_heap[4]. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt4_m5_abi_fs");
      for (unsigned rt = 0; rt < 4; ++rt) {
         nir_io_semantics sem = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1};
         nir_store_output(&fb, nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 0.5f),
                          nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = nir_type_float32);
      }
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 142,
         .fs_id = 143,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 4,
         .needs_dst_read = 1,
         .pbe_set = 3,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_ONE,
               .dst_color = VK_BLEND_FACTOR_ONE,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE,
            },
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x7,
               .fs_loc = 2,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_SNORM,
               .write_mask = 0xf,
               .fs_loc = 3,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ZERO,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      verify_m5_indexed_dst_loads(
         cs, key.pbe_set, 4,
         BITFIELD_BIT(0) | BITFIELD_BIT(2) | BITFIELD_BIT(3));
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   ralloc_free(vs);
}

static void
check_attachment_layout_feedback_guard(void)
{
   const VkImageUsageFlags rt_only =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags rt_fbl =
      rt_only | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   /* Ordinary COLOR_ATTACHMENT_OPTIMAL is always admitted. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt_only, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt_fbl, true,
      VK_IMAGE_ASPECT_COLOR_BIT));

   /* VK_KHR_unified_image_layouts (e.g. VKD3D-Proton): GENERAL layout without
    * VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT or per-attachment
    * VkAttachmentFeedbackLoopInfoEXT::feedbackLoopEnable is admitted even when
    * the pipeline sets VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, false, VK_IMAGE_ASPECT_COLOR_BIT));

   /* GENERAL layout with feedbackLoopEnable or FEEDBACK_LOOP_BIT_EXT is
    * admitted when color feedback loops are not enabled on the pipeline/
    * dynamic state. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, true, VK_IMAGE_ASPECT_DEPTH_BIT));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, true, 0));

   /* GENERAL layout with active color feedback loop and either per-attachment
    * feedbackLoopEnable (even without FEEDBACK_LOOP_BIT_EXT) or image
    * FEEDBACK_LOOP_BIT_EXT must be refused. */
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, true, VK_IMAGE_ASPECT_COLOR_BIT));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, false, VK_IMAGE_ASPECT_COLOR_BIT));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, true, VK_IMAGE_ASPECT_COLOR_BIT));

   /* Explicit ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT is always refused. */
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, rt_only, false, 0));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, rt_fbl, true,
      VK_IMAGE_ASPECT_COLOR_BIT));
}

static void
check_cs_coalesceable_guards(void)
{
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));
   cs.type = HK_CS_CDM;
   cs.sync.kind = HK_SYNC_GFX;
   cs.stats.cmds = 1;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Plain compute streams (with or without GFX_MEM) coalesce with FS2CS. */
   cs.sync.kind = HK_SYNC_COMPUTE;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Non-CDM or non-GFX/COMPUTE kinds must not coalesce. */
   CHECK(!hk_fs2cs_cs_coalesceable(NULL));
   cs.type = HK_CS_VDM;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.type = HK_CS_CDM;

   const uint16_t forbidden_kinds[] = {
      0,
      HK_SYNC_XFER,
      HK_SYNC_ALL,
      HK_SYNC_COMPUTE | HK_SYNC_XFER,
      HK_SYNC_GFX | HK_SYNC_STAMP,
      HK_SYNC_COMPUTE | HK_SYNC_QRESET,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(forbidden_kinds); ++i) {
      cs.sync.kind = forbidden_kinds[i];
      CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   }
   cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Batch limit. */
   cs.stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.stats.cmds = 1;

   /* Unsafe special CDM stream flags must all refuse coalescing. */
   cs.g18_dispatch_sealed = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.g18_dispatch_sealed = false;

   cs.as_build = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.as_build = false;

   cs.m5_native_rq = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.m5_native_rq = false;

   cs.gen1_native_rq = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.gen1_native_rq = false;

   cs.imm_writes.size = 16;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.imm_writes.size = 0;

   cs.query_reset_pending = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.query_reset_pending = false;

   cs.query_access = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.query_access = false;

   cs.stats.query_copy_dispatches = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.stats.query_copy_dispatches = 0;

   cs.host_qcopies.size = 16;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.host_qcopies.size = 0;

   cs.cdm_barrier_split = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.cdm_barrier_split = false;

   cs.rt_global_stack_bo = (struct agx_bo *)(uintptr_t)0x1000;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.rt_global_stack_bo = NULL;

   cs.visible_completion = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.visible_completion = false;

   cs.has_host_flush = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.has_host_flush = false;

   cs.sync.heap_slot = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.heap_slot = 0;

   /* TOP_OF_PIPE start timestamp on an open CDM stream stays coalesceable
    * (HK_SYNC_GFX / HK_SYNC_COMPUTE are already in HK_SYNC_QRESET_SCOPE so
    * note_timestamp_on_stream() never adds HK_SYNC_STAMP), while HK_SYNC_STAMP
    * or any end/vertex/event stamp still disqualifies coalescing. */
   cs.timestamp.start.handle = 1;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind |= HK_SYNC_STAMP;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind &= ~HK_SYNC_STAMP;
   cs.timestamp.start.handle = 0;

   cs.timestamp.end.handle = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.end.handle = 0;

   cs.timestamp.vtx_end.handle = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.vtx_end.handle = 0;

   cs.timestamp.end.event = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.end.event = false;

   CHECK(hk_fs2cs_cs_coalesceable(&cs));
}

static void
check_lod_bias_min_lod_lowering(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Uniform affine UV with nir_tex_src_lod_bias_min_agx -> uniform txl with
    * fmax(lod + bias, min_lod) and no residual lod_bias_min_agx or min_lod. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_function_impl *impl = nir_shader_get_entrypoint(fs);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            b.cursor = nir_before_instr(&tex->instr);
            tex->op = nir_texop_txb;
            nir_tex_instr_add_src(
               tex, nir_tex_src_lod_bias_min_agx,
               nir_pack_32_2x16_split(&b, nir_imm_float16(&b, 0.5f),
                                      nir_imm_float16(&b, 2.0f)));
         }
      }
      nir_validate_shader(fs, "fs_lbm_uniform");

      CHECK(hk_fs2cs_fs_eligible(fs, NULL));
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      nir_validate_shader(cs, "fs2cs_lbm_uniform");

      bool saw_txl = false;
      nir_foreach_function_impl(cimpl, cs) {
         nir_foreach_block(block, cimpl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(nir_tex_instr_src_index(t, nir_tex_src_lod_bias_min_agx) < 0);
               if (t->op == nir_texop_txl) {
                  saw_txl = true;
                  CHECK(nir_tex_instr_src_index(t, nir_tex_src_min_lod) < 0);
               }
            }
         }
      }
      CHECK(saw_txl);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Non-affine UV with nir_tex_src_lod_bias_min_agx -> txd with bias folded
    * into ddx/ddy and fp16 nir_tex_src_min_lod preserved. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      nir_function_impl *impl = nir_shader_get_entrypoint(fs);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            b.cursor = nir_before_instr(&tex->instr);
            tex->op = nir_texop_txb;
            nir_tex_instr_add_src(
               tex, nir_tex_src_lod_bias_min_agx,
               nir_pack_32_2x16_split(&b, nir_imm_float16(&b, 0.25f),
                                      nir_imm_float16(&b, 1.5f)));
         }
      }
      nir_validate_shader(fs, "fs_lbm_txd");

      CHECK(hk_fs2cs_fs_eligible(fs, NULL));
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      nir_validate_shader(cs, "fs2cs_lbm_txd");

      bool saw_txd_min = false;
      nir_foreach_function_impl(cimpl, cs) {
         nir_foreach_block(block, cimpl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(nir_tex_instr_src_index(t, nir_tex_src_lod_bias_min_agx) < 0);
               if (t->op == nir_texop_txd) {
                  int m_idx = nir_tex_instr_src_index(t, nir_tex_src_min_lod);
                  CHECK(m_idx >= 0);
                  CHECK(t->src[m_idx].src.ssa->bit_size == 16);
                  saw_txd_min = true;
               }
            }
         }
      }
      CHECK(saw_txd_min);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   ralloc_free(vs);
}

static void
check_fs2cs_raster_and_deriv_regressions(void)
{
   struct agx_robustness vbo_rs = {0};

   /* 1. Convexity depth-clip bypass (verts_in_z): dynamic XY triangle lying on
    *    the far plane z = 1.0, w = 1.0 must not emit per-pixel z_ndc <= 1.0
    *    clipping that would punch rounding holes inside the triangle. */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_z1");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *addr = nir_iadd(&vb, nir_imm_int64(&vb, 0x10000),
                               nir_u2u64(&vb, nir_ishl_imm(&vb, vid, 3)));
      nir_def *xy = nir_load_global_constant(&vb, 2, 32, addr, .align_mul = 8);
      nir_def *pos = nir_vec4(&vb, nir_channel(&vb, xy, 0),
                              nir_channel(&vb, xy, 1), nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, 1.0f));
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_shader *fs = make_test_fs(TEST_FS_UINT_SOLID);
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_UINT, 0)},
      };
      nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fs, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      nir_validate_shader(cs, "fs2cs_z1_convex");

      /* With z_i = 1.0, w_i = 1.0, verts_in_z folds to true for both [0, 1]
       * and [-1, 1] clip conventions, so no fge(1.0f, z_ndc) remains. */
      bool saw_z_clip_1 = false;
      nir_foreach_function_impl(impl, cs) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_fge &&
                   nir_src_is_const(alu->src[0].src) &&
                   nir_src_comp_as_float(alu->src[0].src,
                                         alu->src[0].swizzle[0]) == 1.0f) {
                  saw_z_clip_1 = true;
               }
            }
         }
      }
      CHECK(!saw_z_clip_1);
      ralloc_free(cs);
      ralloc_free(fs);
      ralloc_free(vb.shader);
   }

   /* 2. Watertight unscaled edge cofactors: 2x2 cofactor fsub/fmul must carry
    *    nir_fp_exact so FMA contraction cannot break exact antisymmetry along
    *    a shared diagonal of projected 2-triangle draws. */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_proj_quad");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *addr = nir_iadd(&vb, nir_imm_int64(&vb, 0x20000),
                               nir_u2u64(&vb, nir_ishl_imm(&vb, vid, 4)));
      nir_def *pos = nir_load_global_constant(&vb, 4, 32, addr, .align_mul = 16);
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_io_semantics uv_sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&vb, nir_trim_vector(&vb, pos, 2), nir_imm_int(&vb, 0),
                       .io_semantics = uv_sem, .write_mask = 0x3,
                       .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      /* 2a. With implicit-LOD texture op, slow branch emits two vote_any
       *     guarded per-triangle passes so shuffle_xor never crosses t0/t1. */
      nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      nir_shader *cs_tex =
         hk_nir_build_fs2cs(vb.shader, fs_tex, &key, vbo_rs, NULL);
      CHECK(cs_tex != NULL);
      nir_validate_shader(cs_tex, "fs2cs_proj_2tri_tex");

      unsigned exact_fadd_sub = 0;
      unsigned vote_any_count = 0;
      unsigned txd_count = 0;
      nir_foreach_function_impl(impl, cs_tex) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if ((alu->op == nir_op_fsub || alu->op == nir_op_fadd) &&
                      (alu->fp_math_ctrl & nir_fp_exact))
                     exact_fadd_sub++;
               } else if (instr->type == nir_instr_type_intrinsic) {
                  if (nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_vote_any)
                     vote_any_count++;
               } else if (instr->type == nir_instr_type_tex) {
                  if (nir_instr_as_tex(instr)->op == nir_texop_txd)
                     txd_count++;
               }
            }
         }
      }
      /* 9 exact 2x2 cofactors per triangle x 2 triangles = 18 exact adds/subs. */
      CHECK(exact_fadd_sub >= 18);
      /* Two subgroup-uniform per-triangle passes, each with its own txd. */
      CHECK(vote_any_count == 2);
      CHECK(txd_count == 2);
      ralloc_free(cs_tex);
      ralloc_free(fs_tex);

      /* 2b. Without implicit derivatives, 2-tri slow branch stays single-pass
       *     with zero vote_any overhead. */
      nir_shader *fs_solid = make_test_fs(TEST_FS_UINT_SOLID);
      key.rts[0] = make_rt_key(HK_FS2CS_RT_UINT, 0);
      nir_shader *cs_solid =
         hk_nir_build_fs2cs(vb.shader, fs_solid, &key, vbo_rs, NULL);
      CHECK(cs_solid != NULL);
      nir_validate_shader(cs_solid, "fs2cs_proj_2tri_solid");
      unsigned solid_votes = 0;
      nir_foreach_function_impl(impl, cs_solid) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_vote_any)
                  solid_votes++;
            }
         }
      }
      CHECK(solid_votes == 0);
      ralloc_free(cs_solid);
      ralloc_free(fs_solid);
      ralloc_free(vb.shader);
   }

   /* 3. Per-channel affine plane invariance: packed varying slot with a
    *    non-affine saddle in .x and an affine plane in .y forces the slow
    *    branch, yet channel .y still folds to the exact same affine plane as
    *    the fast branch (no t0/t1 bcsel on .y). */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_mixed_pack");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *is_x = nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 1), 0);
      nir_def *is_y = nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 2), 0);
      nir_def *px = nir_bcsel(&vb, is_x, nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, -1.0f));
      nir_def *py = nir_bcsel(&vb, is_y, nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, -1.0f));
      nir_def *pos =
         nir_vec4(&vb, px, py, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);

      /* .x = saddle (1,0,0,1), .y = affine (0,0,1,1) packed into VAR0.xy. */
      nir_def *ch_x = nir_bcsel(&vb, nir_ieq(&vb, is_x, is_y),
                                nir_imm_float(&vb, 1.0f),
                                nir_imm_float(&vb, 0.0f));
      nir_def *ch_y = nir_bcsel(&vb, is_y, nir_imm_float(&vb, 1.0f),
                                nir_imm_float(&vb, 0.0f));
      nir_io_semantics v0_sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&vb, nir_vec2(&vb, ch_x, ch_y), nir_imm_int(&vb, 0),
                       .io_semantics = v0_sem, .write_mask = 0x3,
                       .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_mixed_pack");
      nir_def *bary =
         nir_load_barycentric_pixel(&fb, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *v = nir_load_interpolated_input(
         &fb, 2, 32, bary, nir_imm_int(&fb, 0), .io_semantics = v0_sem,
         .dest_type = nir_type_float32);
      nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
      nir_store_output(&fb,
                       nir_vec4(&fb, nir_channel(&fb, v, 0),
                                nir_channel(&fb, v, 1),
                                nir_imm_float(&fb, 0.0f),
                                nir_imm_float(&fb, 1.0f)),
                       nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .num_verts = 4,
         .topology = HK_FS2CS_TOPO_TRI_STRIP,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      nir_shader *cs =
         hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      nir_validate_shader(cs, "fs2cs_mixed_pack");

      /* Find the slow-branch bindless_image_store and verify channel 0 (saddle)
       * selects per-triangle values while channel 1 (affine) carries the
       * dispatch-uniform affine-plane fast path (ffma) in its true arm. */
      nir_if *top_if = find_first_top_if(cs);
      struct exec_list *slow_cf =
         top_if ? &top_if->else_list : &nir_shader_get_entrypoint(cs)->body;
      bool checked_store = false;
      foreach_list_typed(nir_cf_node, node, node, slow_cf) {
         if (node->type != nir_cf_node_if)
            continue;
         nir_if *store_if = nir_cf_node_as_if(node);
         foreach_list_typed(nir_cf_node, sn, node, &store_if->then_list) {
            if (sn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(sn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               /* Slow branch wraps out_val in vec4 bcsel(covered, out, clear). */
               nir_alu_instr *cov_sel = nir_def_as_alu_or_null(intr->src[3].ssa);
               CHECK(cov_sel && cov_sel->op == nir_op_bcsel);
               nir_alu_instr *vec =
                  nir_def_as_alu_or_null(cov_sel->src[1].src.ssa);
               CHECK(vec && vec->op == nir_op_vec4);
               /* Both channels have a dispatch-uniform bcsel(use_aff, aff, slow),
                * where the affine arm is an ffma plane; verify they do NOT share
                * the exact same use_aff condition (channel 0 saddle != channel 1
                * affine). */
               nir_alu_instr *r_aff_sel =
                  nir_def_as_alu_or_null(vec->src[0].src.ssa);
               nir_alu_instr *g_aff_sel =
                  nir_def_as_alu_or_null(vec->src[1].src.ssa);
               CHECK(r_aff_sel && r_aff_sel->op == nir_op_bcsel);
               CHECK(g_aff_sel && g_aff_sel->op == nir_op_bcsel);
               CHECK(r_aff_sel->src[0].src.ssa != g_aff_sel->src[0].src.ssa);
               nir_alu_instr *g_aff =
                  nir_def_as_alu_or_null(g_aff_sel->src[1].src.ssa);
               CHECK(g_aff && g_aff->op == nir_op_ffma);
               checked_store = true;
            }
         }
      }
      CHECK(checked_store);
      ralloc_free(cs);
      ralloc_free(fb.shader);
      ralloc_free(vb.shader);
   }
}

static void
check_unwritten_rt_suppression(void)
{
   /* 1. Direct loc_written mapping (sparse outputs: locations 0, 1, 3 written,
    *    location 2 omitted as in VK_KHR_dynamic_rendering / location_no_attachment). */
   struct agx_fs_epilog_link_info sparse = {
      .loc_written = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(3),
      .broadcast_rt0 = 0,
   };
   CHECK(hk_fs2cs_rt_written(&sparse, 0));
   CHECK(hk_fs2cs_rt_written(&sparse, 1));
   CHECK(!hk_fs2cs_rt_written(&sparse, 2));
   CHECK(hk_fs2cs_rt_written(&sparse, 3));

   /* 2. gl_FragColor broadcast_rt0 maps location 0 onto every attachment. */
   struct agx_fs_epilog_link_info broadcast = {
      .loc_written = BITFIELD_BIT(0),
      .broadcast_rt0 = 1,
   };
   for (unsigned loc = 0; loc < HK_FS2CS_MAX_RTS; ++loc)
      CHECK(hk_fs2cs_rt_written(&broadcast, (uint8_t)loc));

   /* 3. Verify NIR lowering with an unwritten RT (write_mask == 0) emits zero
    *    dst reads and guards the RT2 store solely on rt_clear (in_ra & clear),
    *    so LOAD_OP_LOAD leaves the unwritten attachment untouched. */
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_sparse_mrt");
   nir_def *c0 = nir_imm_vec4(&fb, 1.0f, 0.0f, 0.0f, 1.0f);
   nir_def *c1 = nir_imm_vec4(&fb, 0.0f, 1.0f, 0.0f, 1.0f);
   nir_def *c3 = nir_imm_vec4(&fb, 0.0f, 0.0f, 1.0f, 1.0f);
   nir_store_output(&fb, c0, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c1, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA1, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c3, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA3, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 4,
      .needs_dst_read = 0,
      .pbe_set = 1,
      .rts = {
         make_rt_key(HK_FS2CS_RT_FLOAT, 0),
         make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0,
            .fs_loc = 2,
         },
         make_rt_key(HK_FS2CS_RT_FLOAT, 3),
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);
   nir_validate_shader(cs, "fs2cs_sparse_mrt_unwritten");
   struct fs2cs_nir_counts counts = analyze_cs(cs, key.pbe_set);
   CHECK(counts.bindless_image_load == 0);
   CHECK(counts.wg_barriers == 0);
   CHECK(counts.bindless_image_store >= 4);
   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_agx3b_block_store_and_chip_support(void)
{
   /* Chip gate: AGX2 + AGX3B + HAL300 (M5 / G18G) supported; unsupported chips rejected. */
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G13G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G14G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17P));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G16G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15S));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15C));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17S));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17C));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17D));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G18G));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G15P));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G16S));

   /* Combined-sampler FS lowering zeroes fs->info.set_count after fs2cs_nir
    * was captured with set-0 accesses; hk_fs2cs_pbe_set() must stay >= 1. */
   {
      struct hk_shader vs_s = {0};
      struct hk_shader fs_s = {0};
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 0);
      fs_s.info.agx3_combined_sampler_valid = true;
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 1);
      vs_s.info.set_count = 2;
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 2);
   }

   /* Block-store register/spill budget gate (capability-based compute CProg). */
   struct agx_device dev_g15_legacy = {.chip = AGX_CHIP_G15G};
   struct agx_device dev_g15_spill = {
      .chip = AGX_CHIP_G15G,
      .params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
   };
   struct agx_device dev_g16 = {.chip = AGX_CHIP_G16G};
   struct agx_device dev_g17p = {.chip = AGX_CHIP_G17P};
   struct agx_device dev_g13 = {.chip = AGX_CHIP_G13G};
   struct agx_device dev_g17c = {.chip = AGX_CHIP_G17C};

   CHECK(hk_fs2cs_block_store_fs_ok(0));
   CHECK(hk_fs2cs_block_store_fs_ok(HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS));
   CHECK(!hk_fs2cs_block_store_fs_ok(HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS + 1));
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g15_legacy) ==
         HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g15_spill) ==
         HK_FS2CS_BLOCK_STORE_CPROG_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g16) ==
         HK_FS2CS_BLOCK_STORE_CPROG_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g17p) ==
         HK_FS2CS_BLOCK_STORE_CPROG_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g13) ==
         HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_max_fs_gprs(&dev_g17c) ==
         HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS);
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_legacy, 48, false));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_legacy, 49, false));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_spill, 49, false));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_spill, 104, false));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_spill, 105, false));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_spill, 48, true));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g15_spill, 49, true));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g16, 49, false));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g16, 104, false));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g16, 105, false));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g16, 48, true));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g16, 49, true));
   CHECK(hk_fs2cs_block_store_fs_ok_for_dev(&dev_g17p, 104, false));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g17p, 105, false));
   CHECK(!hk_fs2cs_block_store_fs_ok_for_dev(&dev_g17p, 49, true));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g15_legacy, 1, false, 64));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g15_spill, 1, false, 48));
   CHECK(hk_fs2cs_block_store_roll_fast_loop(&dev_g15_spill, 1, false, 49));
   CHECK(hk_fs2cs_block_store_roll_fast_loop(&dev_g15_spill, 1, false, 104));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g15_spill, 1, true, 64));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g15_spill, 2, false, 64));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g16, 1, false, 48));
   CHECK(hk_fs2cs_block_store_roll_fast_loop(&dev_g16, 1, false, 49));
   CHECK(hk_fs2cs_block_store_roll_fast_loop(&dev_g17p, 1, false, 104));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g16, 1, true, 64));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g16, 2, false, 64));
   CHECK(!hk_fs2cs_block_store_roll_fast_loop(&dev_g17c, 1, false, 64));
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G16G, false, false) ==
         HK_FS2CS_MAX_PIXELS);
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G16G, false, true) ==
         HK_FS2CS_BLOCK_STORE_HEAVY_STANDALONE_MAX_PIXELS);
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G16G, true, true) ==
         HK_FS2CS_MAX_PIXELS);
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G17P, false, true) ==
         HK_FS2CS_BLOCK_STORE_HEAVY_STANDALONE_MAX_PIXELS);
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G17P, true, true) ==
         HK_FS2CS_MAX_PIXELS);
   CHECK(hk_fs2cs_block_store_max_pixels(AGX_CHIP_G18G, false, true) ==
         HK_FS2CS_MAX_PIXELS_AGX3D_STANDALONE);
   CHECK(hk_fs2cs_block_store_cs_ok(HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS, 0, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS + 1, 0, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 16, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 0, 1, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 0, 0, 1));

   /* Block-format classification & stride contract. */
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_UNORM) ==
         HK_FS2CS_BLOCK_U8NORM_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_B8G8R8A8_SRGB) ==
         HK_FS2CS_BLOCK_SRGBA8_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_SNORM) ==
         HK_FS2CS_BLOCK_S8NORM_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8_UNORM) ==
         HK_FS2CS_BLOCK_U8NORM_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_UINT) ==
         HK_FS2CS_BLOCK_I8_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8_SINT) ==
         HK_FS2CS_BLOCK_I8_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R10G10B10A2_UNORM) ==
         HK_FS2CS_BLOCK_RGB10A2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R11G11B10_FLOAT) ==
         HK_FS2CS_BLOCK_RG11B10F);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_UINT) ==
         HK_FS2CS_BLOCK_I16_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32G32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32G32B32A32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_4);
   /* 2-channel 8-bit formats map to W8 padded 4-byte slots; 16-bit norm
    * formats stay closed. */
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_UNORM) ==
         HK_FS2CS_BLOCK_U8NORM_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SNORM) ==
         HK_FS2CS_BLOCK_S8NORM_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SRGB) ==
         HK_FS2CS_BLOCK_SRGBA8_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_UINT) ==
         HK_FS2CS_BLOCK_I8_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SINT) ==
         HK_FS2CS_BLOCK_I8_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_UNORM) ==
         HK_FS2CS_BLOCK_NONE);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_SNORM) ==
         HK_FS2CS_BLOCK_NONE);

   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Verify NIR structure and full AGX3B compilation across all block formats. */
   const struct {
      enum hk_fs2cs_block_fmt fmt;
      enum hk_fs2cs_rt_base_type base_type;
      enum pipe_format imgwblk_fmt;
      unsigned expected_st_tiles;
      uint16_t expected_stride;
   } cases[] = {
      {HK_FS2CS_BLOCK_U8NORM_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_S8NORM_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_SRGBA8_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_U8NORM_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_S8NORM_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_SRGBA8_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_U8NORM_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_I8_4, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_I8, 4, 4},
      {HK_FS2CS_BLOCK_I8_2, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_I8, 4, 4},
      {HK_FS2CS_BLOCK_I8_1, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_I8, 4, 4},
      {HK_FS2CS_BLOCK_RGB10A2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_F16_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 4, 4},
      {HK_FS2CS_BLOCK_F16_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 4, 4},
      {HK_FS2CS_BLOCK_F16_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 8, 8},
      {HK_FS2CS_BLOCK_I16_4, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_F16, 8, 8},
      {HK_FS2CS_BLOCK_I32_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 4, 4},
      {HK_FS2CS_BLOCK_I32_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 8, 8},
      {HK_FS2CS_BLOCK_I32_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 16, 16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      CHECK(hk_fs2cs_block_fmt_stride_B(cases[i].fmt) ==
            cases[i].expected_stride);

      /* Solid FS (no external textures) lets us test full AGX3B backend
       * compilation directly through agx_compile_shader_nir(). */
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_blk_solid_fs");
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_def *col = cases[i].base_type == HK_FS2CS_RT_UINT
                        ? nir_imm_ivec4(&fb, 7, 13, 29, 255)
                        : nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 1.0f);
      nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf,
                       .src_type = cases[i].base_type == HK_FS2CS_RT_UINT
                                      ? nir_type_uint32
                                      : nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 300 + i,
         .fs_id = 400 + i,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .block_fmt = (uint8_t)cases[i].fmt,
         .pbe_set = 4,
         .rts = {make_rt_key(cases[i].base_type, 0)},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      CHECK(cs->info.workgroup_size[0] == 16 &&
            cs->info.workgroup_size[1] == 16 &&
            cs->info.workgroup_size[2] == 1);
      CHECK(cs->info.cs.image_block_size_per_thread_agx ==
            cases[i].expected_stride);

      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_store == 0);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.pbe_desc_set_matches == 1);
      CHECK(c.last_block_store_fmt == cases[i].imgwblk_fmt);
      CHECK(c.store_local_pixel == cases[i].expected_st_tiles);
      CHECK(c.wg_barriers == 1);
      CHECK(c.load_lid >= 1);

      /* Lower load_root_agx to a preamble base load just as hk_shader.c does,
       * then compile all the way to AGX3B (G17P) binary to verify st_tile,
       * imageblock barrier, and IMGWBLK packing succeed for every format. */
      nir_function_impl *impl = nir_shader_get_entrypoint(cs);
      nir_builder rb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_root_agx) {
               rb.cursor = nir_before_instr(instr);
               nir_def *root = nir_load_preamble(&rb, 1, 64, .base = 0);
               nir_def_replace(&intr->def, root);
            }
         }
      }
      agx_preprocess_nir_native(cs, AGX_CHIP_G17P);
      struct agx_shader_key akey = {0};
      akey.dev.chip = AGX_CHIP_G17P;
      akey.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      akey.reserved_preamble = 64;
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(cs, &akey, &part));
      CHECK(part.binary != NULL && part.info.binary_size > 16);
      CHECK(part.info.imageblock_stride == cases[i].expected_stride);
      CHECK(part.info.agx3_staging_known);
      free(part.binary);
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* Affine textured FS + RGBA16F additive blend (needs_dst_read=1) in
    * AGX3B compressed block-store mode: fast branch lowers to txl (no txd),
    * reads dst via bindless_image_load, writes 8 st_tiles + 1 IMGWBLK(F16). */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 500,
         .fs_id = 501,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .block_fmt = HK_FS2CS_BLOCK_F16_4,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_ONE,
               .dst_color = VK_BLEND_FACTOR_ONE,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE,
            },
         },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_txl >= 1);
      CHECK(c.bindless_image_load >= 1);
      CHECK(c.tex_desc_set_matches == c.bindless_image_load);
      CHECK(c.bindless_image_store == 0);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.last_block_store_fmt == (enum pipe_format)AIL_ISA_FORMAT_F16);
      CHECK(c.store_local_pixel == 8);
      CHECK(c.wg_barriers == 1);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Non-affine textured FS in AGX3B compressed block-store mode: keeps 2x2
    * quad layout for shuffle_xor derivatives across all 4 quadrants. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 510,
         .fs_id = 511,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .block_fmt = HK_FS2CS_BLOCK_U8NORM_4,
         .pbe_set = 2,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_txd >= 1);
      CHECK(c.shuffle_xor >= 2);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.store_local_pixel == 4);
      CHECK(c.wg_barriers == 1);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* AGX3B storage-image decompression guard: an FS with read-only
    * bindless_image_load is eligible for FS2CS NIR capture, so
    * hk_fs2cs_get_bound_shaders() must refuse fusion whenever
    * g17p_storage_decomp is enabled and either shader uses storage images
    * (preventing hk_fs2cs_try_defer_draw() from bypassing
    * hk_g17p_storage_flush_dirty_gfx()). */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_storage_load_fs");
      nir_def *coord = nir_imm_ivec4(&fb, 0, 0, 0, 0);
      nir_def *val = nir_bindless_image_load(
         &fb, 4, 32, nir_imm_int(&fb, 0), coord, nir_imm_int(&fb, 0),
         nir_imm_int(&fb, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
         .access = ACCESS_NON_WRITEABLE, .dest_type = nir_type_float32);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&fb, val, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      CHECK(pdev && dev && cmd && vs_api && fs_api);

      dev->vk.physical = &pdev->vk;
      cmd->vk.base.device = &dev->vk;
      vs_api->vk.stage = MESA_SHADER_VERTEX;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vs;
      fs_api->variants[0].fs2cs_nir = fb.shader;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_shader *vs_out = NULL, *fs_out = NULL;
      dev->g17p_storage_decomp.enabled = true;
      CHECK(hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* FS reading a storage image must be refused while decomp is enabled. */
      fs_api->variants[0].info.reads_storage_images = true;
      CHECK(!hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* With storage decomp disabled (e.g. M5), the same shader is admitted. */
      dev->g17p_storage_decomp.enabled = false;
      CHECK(hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* VS reading a storage image must also be refused while enabled. */
      fs_api->variants[0].info.reads_storage_images = false;
      vs_api->variants[HK_VS_VARIANT_HW].info.reads_storage_images = true;
      dev->g17p_storage_decomp.enabled = true;
      CHECK(!hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      free(fs_api);
      free(vs_api);
      free(cmd);
      free(dev);
      free(pdev);
      ralloc_free(fb.shader);
   }

   /* Native AGX3B uniform DMA range helper with root override: non-4-byte
    * UBO sizes round up to cover the trailing dword, and pointer spans follow
    * root_override->sets[]. */
   {
      struct hk_descriptor_state desc = {0};
      struct hk_root_descriptor_table root_override = {0};
      struct hk_shader s = {0};
      struct hk_buffer_address ubo = {
         .base_addr = 0x1000000ULL,
         .size = 6,
      };
      memcpy(&desc.root.dynamic_buffers[0], &ubo, sizeof(ubo));
      desc.root.sets[1] = 0x2000000ULL;
      root_override.sets[1] = 0x3000000ULL;

      s.info.agx3_root_uniform = 20;
      s.b.info.agx3_uniform_dma_count = 2;
      s.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = 20,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
         .offset_B = 0,
         .dest = 64,
         .halfs = 6,
      };
      s.b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 20 + 4 + 4 * 1,
         .offset_B = 16,
         .dest = 72,
         .halfs = 4,
      };

      struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
      size_t count = 0;
      CHECK(hk_g17p_dma_ranges_with_root(&desc, &root_override, &s,
                                         0x4000000ULL, ranges,
                                         ARRAY_SIZE(ranges), &count, NULL));
      /* 6-byte UBO rounds up to 8 bytes (4 halfs) from buffer + 2 halfs zero. */
      CHECK(count == 3);
      CHECK(ranges[0].start_halfs == 64 && ranges[0].size_halfs == 4 &&
            ranges[0].address == 0x1000000ULL);
      CHECK(ranges[1].start_halfs == 68 && ranges[1].size_halfs == 2 &&
            ranges[1].address == AGX_ZERO_PAGE_ADDRESS);
      CHECK(ranges[2].start_halfs == 72 && ranges[2].size_halfs == 4 &&
            ranges[2].address == 0x3000010ULL);
   }

   ralloc_free(vs);
}

static void
check_agx2_raw_tex_desc_and_chip_gate(void)
{
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G13G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G14G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G16G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17P));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G18G));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G15P));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G16S));

   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_agx2_blend_mrt");
   nir_def *c0 = nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 0.5f);
   nir_def *c1 = nir_imm_vec4(&fb, 1.0f, 0.0f, 0.0f, 1.0f);
   nir_store_output(&fb, c0, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c1, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA1, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 2,
      .needs_dst_read = 1,
      .raw_tex_desc = 1,
      .pbe_set = 2,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0xf,
            .fs_loc = 0,
            .blend_enable = 1,
            .color_op = VK_BLEND_OP_ADD,
            .alpha_op = VK_BLEND_OP_ADD,
            .src_color = VK_BLEND_FACTOR_ONE,
            .dst_color = VK_BLEND_FACTOR_ONE,
            .src_alpha = VK_BLEND_FACTOR_ONE,
            .dst_alpha = VK_BLEND_FACTOR_ZERO,
         },
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0x5,
            .fs_loc = 1,
         },
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);
   nir_validate_shader(cs, "fs2cs_agx2_raw_tex_desc");

   uint32_t seen_rt_mask = 0;
   unsigned load_count = 0;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;
            load_count++;
            nir_intrinsic_instr *h = nir_src_as_intrinsic(intr->src[0]);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(nir_intrinsic_desc_set(h) == key.pbe_set);
            CHECK(nir_src_is_const(h->src[0]));
            uint32_t off = nir_src_as_uint(h->src[0]);
            bool matched = false;
            for (unsigned rt = 0; rt < key.rt_count; ++rt) {
               if (off == offsetof(struct hk_fs2cs_desc_table, tex[rt])) {
                  seen_rt_mask |= BITFIELD_BIT(rt);
                  matched = true;
               }
            }
            CHECK(matched);
         }
      }
   }
   CHECK(load_count >= 2);
   CHECK(seen_rt_mask == 0x3u);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static unsigned
count_packed_vbo_loads(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_agx ||
                 intr->intrinsic == nir_intrinsic_load_constant_agx) &&
                (nir_intrinsic_base(intr) & AGX_NIR_MEMORY_PACKED_COUNT_MASK))
               n++;
         }
      }
   }
   return n;
}

static void
check_agx2_legacy_vbo_lowering(void)
{
   /* Build a fullscreen VS reading a packed R8G8_UINT vertex attribute (as in
    * dEQP-VK.draw.renderpass.output_location.array.r8g8-uint-mediump-output-uint).
    * With legacy_vbo=1 (AGX2), hk_nir_build_fs2cs() must use agx_nir_lower_vbo()
    * and emit zero AGX_NIR_MEMORY_PACKED_COUNT_MASK loads so AGX2 backend
    * compilation succeeds without asserting in agx_emit_load(). */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_agx2_r8g8_uint");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *x = nir_bcsel(&vb, nir_ieq_imm(&vb, vid, 1),
                          nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
   nir_def *y = nir_bcsel(&vb, nir_ieq_imm(&vb, vid, 2),
                          nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
   nir_def *pos =
      nir_vec4(&vb, x, y, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_def *attr = nir_load_input(
      &vb, 2, 16, nir_imm_int(&vb, 0),
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1},
      .dest_type = nir_type_uint16);
   nir_store_output(&vb, nir_u2u32(&vb, attr), nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
                    .write_mask = 0x3, .src_type = nir_type_uint32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_agx2_r8g8_uint");
   nir_def *v = nir_load_input(
      &fb, 2, 32, nir_imm_int(&fb, 0),
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
      .dest_type = nir_type_uint32);
   nir_def *out = nir_vec4(&fb, nir_channel(&fb, v, 0), nir_channel(&fb, v, 1),
                           nir_imm_int(&fb, 0), nir_imm_int(&fb, 1));
   nir_store_output(&fb, out, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .attribs_read = BITFIELD_BIT(0),
      .attribs = {
         [0] = {
            .format = PIPE_FORMAT_R8G8_UINT,
         },
      },
      .dynamic_strides = 1,
      .legacy_vbo = 1,
      .rt_count = 1,
      .pbe_set = 0,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_UINT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0xf,
            .fs_loc = 0,
         },
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs_agx2 = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs_agx2 != NULL);
   CHECK(count_packed_vbo_loads(cs_agx2) == 0);
   agx_preprocess_nir_for_encoding(cs_agx2, AGX_ISA_ENCODING_AGX2);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_legacy_vbo");
   CHECK(count_packed_vbo_loads(cs_agx2) == 0);

   /* Contrast: AGX3 path (legacy_vbo=0) uses raw packed VBO loads. */
   key.legacy_vbo = 0;
   nir_shader *cs_agx3 = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs_agx3 != NULL);
   CHECK(count_packed_vbo_loads(cs_agx3) > 0);

   ralloc_free(cs_agx3);
   ralloc_free(cs_agx2);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
check_d3d_float_rt_rtz(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_d3d_float_rtz");
   nir_def *p = nir_load_frag_coord(&fb);
   nir_def *c = nir_fmul_imm(&fb, p, 1000.0f);
   nir_store_output(&fb, c, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct agx_robustness vbo_rs = {0};

   /* 1. Block-store F16_4: float_rtz selects f2f16_rtz over f2f16. */
   struct hk_fs2cs_key blk_key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .block_fmt = HK_FS2CS_BLOCK_F16_4,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0xf,
            .fs_loc = 0,
            .float_rtz = HK_FS2CS_FLOAT_RTZ_NONE,
         },
      },
   };
   nir_shader *cs_blk_off =
      hk_nir_build_fs2cs(vs, fb.shader, &blk_key, vbo_rs, NULL);
   CHECK(cs_blk_off != NULL);
   nir_validate_shader(cs_blk_off, "fs2cs_blk_f16_off");
   CHECK(count_alu_op(cs_blk_off, nir_op_f2f16) > 0);
   CHECK(count_alu_op(cs_blk_off, nir_op_f2f16_rtz) == 0);

   blk_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_F16;
   nir_shader *cs_blk_on =
      hk_nir_build_fs2cs(vs, fb.shader, &blk_key, vbo_rs, NULL);
   CHECK(cs_blk_on != NULL);
   nir_validate_shader(cs_blk_on, "fs2cs_blk_f16_on");
   CHECK(count_alu_op(cs_blk_on, nir_op_f2f16) == 0);
   CHECK(count_alu_op(cs_blk_on, nir_op_f2f16_rtz) > 0);

   /* 2. Scalar PBE F16: float_rtz narrows via f2f16_rtz before widening for PBE. */
   struct hk_fs2cs_key pbe_key = blk_key;
   pbe_key.block_fmt = HK_FS2CS_BLOCK_NONE;
   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_NONE;
   nir_shader *cs_pbe_off =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_off != NULL);
   nir_validate_shader(cs_pbe_off, "fs2cs_pbe_f16_off");
   CHECK(count_alu_op(cs_pbe_off, nir_op_f2f16_rtz) == 0);

   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_F16;
   nir_shader *cs_pbe_f16 =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_f16 != NULL);
   nir_validate_shader(cs_pbe_f16, "fs2cs_pbe_f16_on");
   CHECK(count_alu_op(cs_pbe_f16, nir_op_f2f16_rtz) > 0);

   /* 3. Scalar PBE R11G11B10F: float_rtz clamps finite RGB to [0, 65024]/[0, 64512]. */
   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_R11G11B10F;
   nir_shader *cs_pbe_r11 =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_r11 != NULL);
   nir_validate_shader(cs_pbe_r11, "fs2cs_pbe_r11_on");
   CHECK(count_alu_op(cs_pbe_r11, nir_op_fmin) > 0);
   CHECK(count_alu_op(cs_pbe_r11, nir_op_fmax) > 0);

   ralloc_free(cs_pbe_r11);
   ralloc_free(cs_pbe_f16);
   ralloc_free(cs_pbe_off);
   ralloc_free(cs_blk_on);
   ralloc_free(cs_blk_off);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_agx2_tex_extent_unpack(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* AGX2 24-byte texture descriptors have no spare extent word at offset 28:
    * with no_tex_extent_spare=1, uniform-gradient 2D tex must still lower to
    * txl by unpacking words 0..1 at descriptor offset 0, with zero loads at
    * AGX_GEN10_IMAGE_EXTENT_OFFSET. */
   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .no_tex_extent_spare = 1,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
   };
   bool uses_txd = true;
   nir_shader *cs_agx2 = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs_agx2 != NULL);
   CHECK(!uses_txd);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_tex_extent");

   bool saw_txl = false;
   bool saw_w01_load = false;
   bool saw_spare_offset_load = false;
   nir_foreach_function_impl(impl, cs_agx2) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(t->op != nir_texop_tex);
               if (t->op == nir_texop_txl)
                  saw_txl = true;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            nir_def *addr = intr->src[0].ssa;
            nir_intrinsic_instr *ai = nir_src_as_intrinsic(intr->src[0]);
            if (ai && ai->intrinsic == nir_intrinsic_load_from_texture_handle_agx &&
                intr->def.num_components == 2 && intr->def.bit_size == 32) {
               saw_w01_load = true;
            } else if (nir_def_instr(addr)->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(addr));
               if (alu->op == nir_op_iadd) {
                  for (unsigned s = 0; s < 2; ++s) {
                     if (nir_src_is_const(alu->src[s].src) &&
                         nir_src_as_uint(alu->src[s].src) ==
                            AGX_GEN10_IMAGE_EXTENT_OFFSET) {
                        nir_intrinsic_instr *other =
                           nir_src_as_intrinsic(alu->src[1 - s].src);
                        if (other &&
                            other->intrinsic ==
                               nir_intrinsic_load_from_texture_handle_agx)
                           saw_spare_offset_load = true;
                     }
                  }
               }
            }
         }
      }
   }
   CHECK(saw_txl);
   CHECK(saw_w01_load);
   CHECK(!saw_spare_offset_load);

   agx_preprocess_nir_for_encoding(cs_agx2, AGX_ISA_ENCODING_AGX2);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_tex_extent_preproc");

   /* Contrast: Gen9/Gen10 (no_tex_extent_spare=0) uses the single packed
    * level-0 extent load at AGX_GEN10_IMAGE_EXTENT_OFFSET. */
   key.no_tex_extent_spare = 0;
   uses_txd = true;
   nir_shader *cs_agx3 = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs_agx3 != NULL);
   CHECK(!uses_txd);

   bool saw_gen10_load = false;
   nir_foreach_function_impl(impl, cs_agx3) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant ||
                intr->def.num_components != 1 || intr->def.bit_size != 32)
               continue;
            nir_def *addr = intr->src[0].ssa;
            if (nir_def_instr(addr)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(addr));
            if (alu->op != nir_op_iadd)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_uint(alu->src[s].src) ==
                      AGX_GEN10_IMAGE_EXTENT_OFFSET) {
                  nir_intrinsic_instr *other =
                     nir_src_as_intrinsic(alu->src[1 - s].src);
                  if (other &&
                      other->intrinsic ==
                         nir_intrinsic_load_from_texture_handle_agx)
                     saw_gen10_load = true;
               }
            }
         }
      }
   }
   CHECK(saw_gen10_load);

   ralloc_free(cs_agx3);
   ralloc_free(cs_agx2);
   ralloc_free(fs);
   ralloc_free(vs);
}

static void
check_agx2_precomp_direct_cs_preserves_open_fs2cs(void)
{
   /* Regression test for AGX2 coalesced FS2CS compressed-metadata reset:
    * emitting the reset precomp directly onto open_cs while cmd->current_cs.gfx
    * depends on open_cs must keep cmd->current_cs.cs == &open_cs (never closing
    * open_cs via hk_cmd_buffer_get_cs_general()) and append both the precomp
    * launch and its trailing CDM flush directly into open_cs. */
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *open_cs = calloc(1, sizeof(*open_cs));
   struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
   CHECK(dev && cmd && open_cs && vdm_cs);

   dev->dev.chip = AGX_CHIP_G13G;
   dev->dev.shader_base = 0x100000000ULL;
   dev->cdm_barrier_default_mask = AGX_CDM_BARRIER_FULL_WORD;

   struct agx_precompiled_shader prog = {0};
   prog.b.workgroup = agx_workgroup(8, 8, 1);
   const unsigned prog_idx = LIBAGX_RESET_COMPRESSION_METADATA(1);
   dev->bg_eot.precomp[prog_idx] = &prog;

   cmd->vk.base.device = &dev->vk;
   uint8_t usc_mem[4096] = {0};
   uint8_t main_mem[4096] = {0};
   uint8_t cs_mem[0x4000] = {0};

   cmd->uploader.usc.map = usc_mem;
   cmd->uploader.usc.base = dev->dev.shader_base + 0x1000;
   cmd->uploader.usc.capacity = sizeof(usc_mem);
   cmd->uploader.main.map = main_mem;
   cmd->uploader.main.base = 0x200000000ULL;
   cmd->uploader.main.capacity = sizeof(main_mem);

   open_cs->cmd = cmd;
   open_cs->type = HK_CS_CDM;
   open_cs->start = cs_mem;
   open_cs->current = cs_mem;
   open_cs->end = cs_mem + sizeof(cs_mem);
   open_cs->stats.cmds = 1;
   open_cs->sync.kind = HK_SYNC_GFX;
   open_cs->cdm_flush_pending = true;

   vdm_cs->cmd = cmd;
   vdm_cs->type = HK_CS_VDM;
   vdm_cs->sync.dep[HK_SYNC_CDM].cut = open_cs;

   cmd->current_cs.cs = open_cs;
   cmd->current_cs.gfx = vdm_cs;

   const uint64_t dummy_args[4] = {0x300000000ULL, 0x1234, 64, 16};
   CHECK(hk_fs2cs_dispatch_precomp_agx2(cmd, open_cs, 8, 8, 1, prog_idx,
                                        dummy_args, sizeof(dummy_args)));
   CHECK(cmd->current_cs.cs == open_cs);
   CHECK(cmd->current_cs.gfx == vdm_cs);
   CHECK(open_cs->stats.cmds == 2);
   CHECK(open_cs->stats.flushes == 2);
   CHECK(!open_cs->cdm_flush_pending);
   CHECK(open_cs->strong_flush_end == open_cs->current);
   CHECK(open_cs->current > open_cs->start);
   CHECK(hk_fs2cs_cs_coalesceable(open_cs));

   /* Non-AGX2 chips and non-CDM streams are rejected cleanly. */
   CHECK(!hk_fs2cs_dispatch_precomp_agx2(cmd, vdm_cs, 8, 8, 1, prog_idx,
                                         dummy_args, sizeof(dummy_args)));
   dev->dev.chip = AGX_CHIP_G17G;
   CHECK(!hk_fs2cs_dispatch_precomp_agx2(cmd, open_cs, 8, 8, 1, prog_idx,
                                         dummy_args, sizeof(dummy_args)));

   free(vdm_cs);
   free(open_cs);
   free(cmd);
   free(dev);
}

static void
check_fs2cs_audit_regressions(void)
{
   struct agx_robustness vbo_rs = {0};

   /* 1. 6-vertex TRIANGLE_LIST with dynamic VS positions:
    *    (a) Without PrimitiveID, full_cover is dynamic and then_list uses
    *        affine txl (uses_txd == false), while else_list still lowers
    *        general derivatives to txd + shuffle_xor.
    *    (b) When the FS reads PrimitiveID, full_cover is statically false so
    *        else_list is the only live branch and uses_txd must inspect
    *        else_list and report true (never dead then_list). */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_dyn_6vert_list");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *root = nir_load_root_agx(&vb);
      nir_def *off = nir_u2u64(&vb, nir_ishl_imm(&vb, vid, 4));
      nir_def *pos = nir_load_global_constant(&vb, 4, 32, nir_iadd(&vb, root, off),
                                              .align_mul = 16);
      nir_def *uv = nir_vec4(&vb, nir_channel(&vb, pos, 0),
                             nir_channel(&vb, pos, 1), nir_imm_float(&vb, 0.0f),
                             nir_imm_float(&vb, 1.0f));
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0),
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_store_output(&vb, uv, nir_imm_int(&vb, 0),
                       .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
                       .write_mask = 0x3, .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 910,
         .fs_id = 911,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0}, slow = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      analyze_cf_list(&fc_if->else_list, key.pbe_set, &slow);
      CHECK(fast.tex_txl == 1 && fast.tex_txd == 0 && fast.shuffle_xor == 0);
      CHECK(slow.tex_txd >= 1 && slow.shuffle_xor >= 2);
      ralloc_free(cs);
      ralloc_free(fs);

      /* (b) FS reading PrimitiveID forces full_cover=false statically. */
      nir_builder fb_pid = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_prim_id_tex");
      nir_def *bary = nir_load_barycentric_pixel(&fb_pid, 32,
                                                 .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *in_uv = nir_load_interpolated_input(
         &fb_pid, 2, 32, bary, nir_imm_int(&fb_pid, 0),
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
         .dest_type = nir_type_float32);
      nir_tex_instr *tex = nir_tex_instr_create(fb_pid.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, in_uv);
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_texture_handle,
         nir_bindless_image_agx(&fb_pid, nir_imm_int(&fb_pid, 0), .desc_set = 0));
      tex->src[2] = nir_tex_src_for_ssa(
         nir_tex_src_sampler_handle,
         nir_bindless_image_agx(&fb_pid, nir_imm_int(&fb_pid, 0), .desc_set = 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&fb_pid, &tex->instr);
      nir_def *pid_f = nir_u2f32(&fb_pid, nir_load_primitive_id(&fb_pid));
      nir_def *out_c = nir_fadd(&fb_pid, &tex->def,
                                nir_vec4(&fb_pid, pid_f, pid_f, pid_f, pid_f));
      nir_store_output(&fb_pid, out_c, nir_imm_int(&fb_pid, 0),
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(fb_pid.shader, fb_pid.impl);

      uses_txd = false;
      key.fs_id = 912;
      nir_shader *cs_pid =
         hk_nir_build_fs2cs(vb.shader, fb_pid.shader, &key, vbo_rs, &uses_txd);
      CHECK(cs_pid != NULL);
      CHECK(uses_txd);
      struct fs2cs_nir_counts c_pid = analyze_cs(cs_pid, key.pbe_set);
      CHECK(c_pid.tex_txd >= 1);
      CHECK(c_pid.shuffle_xor >= 2);

      ralloc_free(cs_pid);
      ralloc_free(fb_pid.shader);
      ralloc_free(vb.shader);
   }

   /* 2. VK_EXT_sample_locations active must be refused by hk_fs2cs_try_defer_draw(). */
   {
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
      CHECK(dev && cmd && vdm_cs);

      dev->dev.chip = AGX_CHIP_G17P;
      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd->sync.in_pass = true;
      cmd->sync.pass_vdm = vdm_cs;
      cmd->current_cs.gfx = vdm_cs;
      vdm_cs->g17p_pass_begins = true;

      cmd->state.gfx.render.layer_count = 1;
      cmd->state.gfx.render.tilebuffer.nr_samples = 1;
      cmd->state.gfx.render.color_att_count = 1;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
      dyn->rs.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      dyn->vp.viewport_count = 1;
      dyn->vp.scissor_count = 1;
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->ms.sample_mask = 1;
      dyn->ms.sample_locations_enable = true;

      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      CHECK(!cmd->state.fs2cs.pending);

      free(vdm_cs);
      free(cmd);
      free(dev);
   }

   /* 3. key.vbo_robustness must fit in 2 bits and distinguish D3D vs disabled
    *    vertex robustness levels in the FS2CS cache key. */
   {
      struct hk_fs2cs_key k_off = {.vbo_robustness = AGX_ROBUSTNESS_DISABLED};
      struct hk_fs2cs_key k_gl = {.vbo_robustness = AGX_ROBUSTNESS_GL};
      struct hk_fs2cs_key k_d3d = {.vbo_robustness = AGX_ROBUSTNESS_D3D};
      CHECK(k_off.vbo_robustness == AGX_ROBUSTNESS_DISABLED);
      CHECK(k_gl.vbo_robustness == AGX_ROBUSTNESS_GL);
      CHECK(k_d3d.vbo_robustness == AGX_ROBUSTNESS_D3D);
      CHECK(memcmp(&k_off, &k_d3d, sizeof(k_off)) != 0);
      CHECK(memcmp(&k_gl, &k_d3d, sizeof(k_gl)) != 0);
   }
}

static void
check_fs2cs_read_img_scope(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_descriptor_set_layout *layout = calloc(1, sizeof(*layout));
   struct hk_descriptor_set *set = calloc(1, sizeof(*set));
   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   struct hk_shader vs = {0};
   struct hk_shader fs = {0};
   CHECK(dev && cmd && layout && set && push);

   dev->dev.chip = AGX_CHIP_G17P;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;

   const uint64_t bloom_a = hk_sync_image_bloom(0x40000000ull);
   const uint64_t bloom_b = hk_sync_image_bloom(0x80000000ull);

   /* 1. Neither VS nor FS reads images -> (0, 0). */
   uint64_t bloom = UINT64_MAX;
   uint8_t stages = HK_SYNC_CDM_RO_STAGE_ALL;
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == 0 && stages == 0);

   /* 2. FS samples known descriptor set image B -> exact bloom_b, FRAG only. */
   fs.info.reads_images = true;
   set->layout = layout;
   set->gfx_img_bloom = bloom_b;
   cmd->state.gfx.descriptors.sets[0] = set;
   cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == bloom_b && stages == HK_SYNC_CDM_RO_STAGE_FRAG);

   /* 3. Push descriptor set unions its bloom; VS reading adds VTX stage. */
   vs.info.reads_images = true;
   push->gfx_img_bloom = bloom_a;
   cmd->state.gfx.descriptors.push[1] = push;
   cmd->state.gfx.descriptors.push_active = BITFIELD_BIT(1);
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == (bloom_a | bloom_b) && stages == HK_SYNC_CDM_RO_STAGE_ALL);

   /* 4. Update-after-bind layout falls back conservatively to UINT64_MAX. */
   layout->has_uab_gfx_images = true;
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == UINT64_MAX && stages == HK_SYNC_CDM_RO_STAGE_ALL);
   layout->has_uab_gfx_images = false;

   /* 5. Unsafe descriptor set falls back conservatively to UINT64_MAX. */
   set->gfx_img_unsafe = true;
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == UINT64_MAX);
   set->gfx_img_unsafe = false;

   /* 6. Descriptor buffer active falls back conservatively to UINT64_MAX. */
   cmd->state.gfx.descriptors.buffer_active = true;
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == UINT64_MAX);

   /* 7. Descriptor buffer active with neither VS nor FS reading images still
    *    returns (0, 0) (no image-read stage). */
   vs.info.reads_images = false;
   fs.info.reads_images = false;
   hk_fs2cs_read_img_scope(cmd, &vs, &fs, &bloom, &stages);
   CHECK(bloom == 0 && stages == 0);

   free(push);
   free(set);
   free(layout);
   free(cmd);
   free(dev);
}

/* Paired descriptor-buffer (desc->buffer_active) vs ordinary descriptor-set
 * check with a pending CDM producer barrier on image A, covering both matching
 * image A and unrelated image B (plus a non-sampling pass). Separately tracks
 * stream reuse, stream splits, in-stream visibility flushes, and fresh-stream
 * producer waits so equal join counts cannot hide an in-stream flush. */
static void
check_fs2cs_buffer_active_cdm_ro_paired(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_descriptor_set_layout *layout = calloc(1, sizeof(*layout));
   struct hk_descriptor_set *set_a = calloc(1, sizeof(*set_a));
   struct hk_descriptor_set *set_b = calloc(1, sizeof(*set_b));
   CHECK(dev && layout && set_a && set_b);

   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   dev->load_hazard_frag = false;

   struct hk_image img_a = {
      .vk.base.type = VK_OBJECT_TYPE_IMAGE,
      .vk.tiling = VK_IMAGE_TILING_OPTIMAL,
      .plane_count = 1,
   };
   img_a.planes[0].addr = 0x40000000ull;

   const uint64_t bloom_a = hk_sync_image_bloom(0x40000000ull);
   const uint64_t bloom_b = hk_sync_image_bloom(0x80000000ull);
   CHECK((bloom_a & bloom_b) == 0);

   set_a->layout = layout;
   set_a->gfx_img_bloom = bloom_a;
   set_b->layout = layout;
   set_b->gfx_img_bloom = bloom_b;

   struct hk_shader vs_none = {0};
   struct hk_shader fs_none = {0};
   struct hk_shader fs_reads = {0};
   fs_reads.info.reads_images = true;

   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstAccessMask = VK_ACCESS_2_NONE,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&img_a),
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   struct paired_case {
      const char *label;
      bool buffer_active;
      struct hk_descriptor_set *set;
      const struct hk_shader *fs;
      bool expect_open_reuse;
      bool expect_open_flush;
      bool expect_older_reuse;
      bool expect_fresh_wait;
   };
   const struct paired_case cases[] = {
      {"desc-set matching A", false, set_a, &fs_reads, true, true, false, true},
      {"desc-set unrelated B", false, set_b, &fs_reads, true, false, true, false},
      {"buffer_active matching A", true, set_a, &fs_reads, true, true, false, true},
      {"buffer_active unrelated B", true, set_b, &fs_reads, true, true, false, true},
      {"buffer_active non-sampling", true, set_b, &fs_none, true, false, true, false},
   };

   /* Scenario 1: pending producer c_prod IS the open FS2CS stream.
    * Under buffer_active=true, unrelated image B still joins c_prod (same
    * reuse/join count as ordinary desc-set), but triggers overlaps=true
    * (vis_flushes=1 vs 0 on ordinary desc-set). */
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct paired_case *tc = &cases[i];
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *c_prod = calloc(1, sizeof(*c_prod));
      struct hk_cs *vdm = calloc(1, sizeof(*vdm));
      struct hk_cs *cs_fresh = calloc(1, sizeof(*cs_fresh));
      CHECK(cmd && c_prod && vdm && cs_fresh);

      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd->control_streams);
      util_dynarray_init(&cmd->sync_pass_records, NULL);
      hk_sync_reset(cmd);
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);

      c_prod->type = HK_CS_CDM;
      list_addtail(&c_prod->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, c_prod, &c_prod, true);
      c_prod->stats.cmds = 1;
      cmd->current_cs.cs = c_prod;

      hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));

      hk_sync_begin_rendering(cmd, false);
      vdm->type = HK_CS_VDM;
      list_addtail(&vdm->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm;
      hk_sync_stream_created(cmd, vdm, &cmd->current_cs.gfx, false);

      cmd->state.gfx.descriptors.buffer_active = tc->buffer_active;
      cmd->state.gfx.descriptors.sets[0] = tc->set;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);

      uint64_t read_bloom = 0;
      uint8_t cdm_ro_stages = 0;
      hk_fs2cs_read_img_scope(cmd, &vs_none, tc->fs, &read_bloom,
                              &cdm_ro_stages);
      if (tc->buffer_active && tc->fs->info.reads_images)
         CHECK(read_bloom == UINT64_MAX &&
               cdm_ro_stages == HK_SYNC_CDM_RO_STAGE_FRAG);

      bool overlaps = false;
      const bool reused = hk_sync_can_reuse_fs2cs_cs_bloom(
         cmd, vdm, c_prod, read_bloom, cdm_ro_stages, &overlaps);
      const unsigned reuse_cnt = reused ? 1u : 0u;
      const unsigned split_cnt = reused ? 0u : 1u;
      const unsigned flush_cnt = (reused && overlaps) ? 1u : 0u;

      CHECK(reused == tc->expect_open_reuse);
      CHECK((reused && overlaps) == tc->expect_open_flush);

      /* Fresh-stream replacement: check whether a new stream waits on c_prod. */
      struct list_head *before = cmd->control_streams.prev;
      cmd->current_cs.cs = NULL;
      cmd->sync.kind_override = HK_SYNC_GFX;
      cs_fresh->type = HK_CS_CDM;
      list_addtail(&cs_fresh->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, cs_fresh, &cs_fresh, true);
      cmd->sync.kind_override = 0;
      cs_fresh->stats.cmds = 1;
      hk_sync_replace_render_ex(cmd, vdm, before, read_bloom, cdm_ro_stages);
      const bool waited = cs_fresh->sync.dep[HK_SYNC_CDM].cut == c_prod;
      CHECK(waited == tc->expect_fresh_wait);

      fprintf(stderr,
              "[fs2cs-buffer-active] open-producer %-26s: reuse=%u split=%u vis_flush=%u fresh_wait=%u\n",
              tc->label, reuse_cnt, split_cnt, flush_cnt, waited ? 1u : 0u);

      hk_sync_forget_stream(cmd, vdm);
      list_del(&vdm->node);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);
      util_dynarray_fini(&cmd->sync_pass_records);
      free(cs_fresh);
      free(vdm);
      free(c_prod);
      free(cmd);
   }

   /* Scenario 2: open FS2CS stream c0 (HK_SYNC_GFX) does not cover a pending
    * prior-submission compute producer on image A (deferred into
    * cdm_ro_img_barriers[] with cdm_prior=HK_SYNC_COMPUTE via
    * hk_sync_pipeline_barrier_info()). Ordinary desc-set on unrelated B reuses
    * c0 (reuse=1, split=0, vis_flush=0); buffer_active=true on unrelated B
    * conservatively splits (reuse=0, split=1) while a non-sampling pass under
    * buffer_active=true still reuses c0. */
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct paired_case *tc = &cases[i];
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *c0 = calloc(1, sizeof(*c0));
      struct hk_cs *vdm = calloc(1, sizeof(*vdm));
      CHECK(cmd && c0 && vdm);

      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd->control_streams);
      util_dynarray_init(&cmd->sync_pass_records, NULL);
      hk_sync_reset(cmd);

      cmd->sync.kind_override = HK_SYNC_GFX;
      c0->type = HK_CS_CDM;
      list_addtail(&c0->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, c0, &c0, true);
      cmd->sync.kind_override = 0;
      c0->stats.cmds = 1;
      cmd->current_cs.cs = c0;

      cmd->sync.cdm_ro_img_barrier_count = 1;
      cmd->sync.cdm_ro_img_barrier_frag_count = 1;
      cmd->sync.cdm_ro_img_barrier_vtx_count = 0;
      cmd->sync.cdm_ro_img_barrier_prior = HK_SYNC_COMPUTE;
      cmd->sync.cdm_ro_img_barrier_frag_prior = HK_SYNC_COMPUTE;
      cmd->sync.cdm_ro_img_barrier_bloom = bloom_a;
      cmd->sync.cdm_ro_img_barrier_frag_bloom = bloom_a;
      cmd->sync.cdm_ro_img_barriers[0] = (struct hk_sync_cdm_ro_img_barrier){
         .cdm_cut = NULL,
         .img_bloom = bloom_a,
         .cdm_prior = HK_SYNC_COMPUTE,
         .pending_stages = HK_SYNC_CDM_RO_STAGE_FRAG,
      };

      hk_sync_begin_rendering(cmd, false);
      vdm->type = HK_CS_VDM;
      list_addtail(&vdm->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm;
      hk_sync_stream_created(cmd, vdm, &cmd->current_cs.gfx, false);

      cmd->state.gfx.descriptors.buffer_active = tc->buffer_active;
      cmd->state.gfx.descriptors.sets[0] = tc->set;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);

      uint64_t read_bloom = 0;
      uint8_t cdm_ro_stages = 0;
      hk_fs2cs_read_img_scope(cmd, &vs_none, tc->fs, &read_bloom,
                              &cdm_ro_stages);

      bool overlaps = false;
      const bool reused = hk_sync_can_reuse_fs2cs_cs_bloom(
         cmd, vdm, c0, read_bloom, cdm_ro_stages, &overlaps);
      const unsigned reuse_cnt = reused ? 1u : 0u;
      const unsigned split_cnt = reused ? 0u : 1u;
      const unsigned flush_cnt = (reused && overlaps) ? 1u : 0u;

      CHECK(reused == tc->expect_older_reuse);
      CHECK(flush_cnt == 0);

      fprintf(stderr,
              "[fs2cs-buffer-active] prior-producer %-26s: reuse=%u split=%u vis_flush=%u\n",
              tc->label, reuse_cnt, split_cnt, flush_cnt);

      hk_sync_forget_stream(cmd, vdm);
      list_del(&vdm->node);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);
      util_dynarray_fini(&cmd->sync_pass_records);
      free(vdm);
      free(c0);
      free(cmd);
   }

   free(set_b);
   free(set_a);
   free(layout);
   free(dev);
}

static void
check_agx3b_block_store_rmw_draw_shape(void)
{
   /* Regression for AGX3B compressed block-store RMW draw-shape gating:
    * When AGX3B compressed block-store requires dst-tile preservation
    * (LOAD_OP_LOAD or a non-32x32-tile-aligned renderArea), it becomes a
    * dst-reading RMW pass just like blended/partial-mask passes and must be
    * restricted to non-indexed 3-vertex fullscreen triangles. Otherwise 1-RT
    * compressed 4-vertex LOAD_OP_LOAD draws (e.g. output_location.array
    * reference passes) diverge onto software FS2CS interpolation while their
    * 3-RT compressed siblings fall back to HW 3D, breaking bit-exact highp
    * comparison. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "agx3b_rmw_vs");
   nir_store_output(&vb, nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_rmw_fs");
   nir_store_output(&fb, nir_imm_vec4(&fb, 0.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_image *imgs[3] = {0};
   struct hk_image_view *iviews[3] = {0};
   CHECK(pdev && dev && cmd && vdm_cs && vs_api && fs_api);
   for (unsigned i = 0; i < 3; ++i) {
      imgs[i] = calloc(1, sizeof(*imgs[i]));
      iviews[i] = calloc(1, sizeof(*iviews[i]));
      CHECK(imgs[i] && iviews[i]);
      imgs[i]->vk.image_type = VK_IMAGE_TYPE_2D;
      imgs[i]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      imgs[i]->vk.extent = (VkExtent3D){60, 60, 1};
      imgs[i]->vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      imgs[i]->plane_count = 1;
      imgs[i]->planes[0].layout.width_px = 60;
      imgs[i]->planes[0].layout.height_px = 60;
      imgs[i]->planes[0].layout.depth_px = 1;
      imgs[i]->planes[0].layout.sample_count_sa = 1;
      imgs[i]->planes[0].layout.levels = 1;
      imgs[i]->planes[0].layout.compressed = true;
      imgs[i]->planes[0].layout.tiling = AIL_TILING_GPU;
      imgs[i]->planes[0].layout.policy = AIL_LAYOUT_POLICY_LEGACY;
      iviews[i]->vk.image = &imgs[i]->vk;
      iviews[i]->vk.format = VK_FORMAT_R32_SFLOAT;
      iviews[i]->plane_count = 1;
      iviews[i]->planes[0].eot_pbe_valid = true;
   }

   dev->vk.physical = &pdev->vk;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync.in_pass = true;
   cmd->sync.pass_vdm = vdm_cs;
   cmd->current_cs.gfx = vdm_cs;
   vdm_cs->g17p_pass_begins = true;

   vs_api->vk.stage = MESA_SHADER_VERTEX;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vb.shader;
   fs_api->variants[0].fs2cs_nir = fb.shader;
   fs_api->variants[0].b.info.nr_gprs = 16;
   fs_api->variants[0].info.fs.epilog_key.loc_written = 0x7;
   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->layer_count = 1;
   render->tilebuffer.nr_samples = 1;
   render->area = (VkRect2D){{0, 0}, {60, 60}};
   for (unsigned i = 0; i < 3; ++i) {
      render->color_att[i].iview = iviews[i];
      render->color_att[i].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render->color_att[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      render->color_att[i].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   }

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 60.0f, 60.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {60, 60}};
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = 0x7;
   for (unsigned i = 0; i < 3; ++i) {
      dyn->cal.color_map[i] = i;
      dyn->cb.attachments[i].write_mask = 0xf;
   }

   const VkFormat fmts[] = {
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_R16G16_SFLOAT,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   const enum agx_chip agx3b_chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G16G,
      AGX_CHIP_G15G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(agx3b_chips); ++c) {
      dev->dev.chip = agx3b_chips[c];
      for (unsigned f = 0; f < ARRAY_SIZE(fmts); ++f) {
         for (unsigned i = 0; i < 3; ++i)
            iviews[i]->vk.format = fmts[f];

         /* 3-RT compressed draw on AGX3B is refused (HW 3D). */
         render->color_att_count = 3;
         render->area = (VkRect2D){{0, 0}, {60, 60}};
         render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
         cmd->state.fs2cs.pending = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));

         /* 1-RT compressed LOAD_OP_LOAD 4-vertex quad must also be refused so
          * it stays on HW 3D alongside its 3-RT sibling (issue #3426). */
         render->color_att_count = 1;
         cmd->state.fs2cs.pending = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
         CHECK(!cmd->state.fs2cs.pending);

         /* 1-RT compressed LOAD_OP_LOAD indexed 3-vertex draw is refused. */
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         cmd->state.fs2cs.pending = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, true, 3, 1, 0, 0, 0));
         CHECK(!cmd->state.fs2cs.pending);

         /* 1-RT compressed LOAD_OP_LOAD non-indexed 3-vertex fullscreen
          * triangle stays admitted (bloom upsample / single-tri RMW). */
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending);

         /* 1-RT compressed tile-aligned CLEAR / DONT_CARE 4-vertex quad
          * requires no dst read and stays admitted. */
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
         render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending);

         render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending);

         /* Non-32x32-tile-aligned renderArea on CLEAR/DONT_CARE needs dst
          * preservation across the 32x32 tile -> refuse 4-vertex quad, admit
          * non-indexed 3-vertex fullscreen triangle. */
         render->area = (VkRect2D){{8, 8}, {44, 44}};
         cmd->state.fs2cs.pending = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
         CHECK(!cmd->state.fs2cs.pending);

         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending);
      }

      /* Uncompressed LOAD_OP_LOAD 4-vertex quad on AGX3B does not use
       * block-store RMW and stays admitted (symmetric with uncompressed MRT). */
      imgs[0]->planes[0].layout.compressed = false;
      iviews[0]->vk.format = VK_FORMAT_R32_SFLOAT;
      render->color_att_count = 1;
      render->area = (VkRect2D){{0, 0}, {60, 60}};
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending);
      imgs[0]->planes[0].layout.compressed = true;
   }

   /* M5 (AGX3C / native compressed storage PBE) admits both 1-RT and 3-RT
    * compressed LOAD_OP_LOAD 4-vertex quads symmetrically. */
   dev->dev.chip = AGX_CHIP_G17G;
   iviews[0]->vk.format = VK_FORMAT_R32_SFLOAT;
   iviews[1]->vk.format = VK_FORMAT_R32_SFLOAT;
   iviews[2]->vk.format = VK_FORMAT_R32_SFLOAT;
   render->area = (VkRect2D){{0, 0}, {60, 60}};
   render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   render->color_att_count = 1;
   cmd->state.fs2cs.pending = false;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.pending);
   render->color_att_count = 3;
   cmd->state.fs2cs.pending = false;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.pending);

   /* A draw covers the pixels that have their center in the viewport, from the
    * lower edge to before the upper edge. */
   static const struct {
      float start, size;
      bool draws;
   } edges[] = {
      {10.4f, 0.2f, true},   {10.6f, 0.8f, false},   {11.4f, -0.8f, false},
      {10.5f, 0.25f, true},  {10.25f, 0.25f, false}, {10.5f, -0.25f, false},
      {59.6f, 10.0f, false}, {59.4f, 10.0f, true},
   };
   for (unsigned i = 0; i < 2 * ARRAY_SIZE(edges); ++i) {
      const float start = edges[i / 2].start, size = edges[i / 2].size;
      dyn->vp.viewports[0] =
         i & 1 ? (VkViewport){0.0f, start, 60.0f, size, 0.0f, 1.0f}
               : (VkViewport){start, 0.0f, size, 60.0f, 0.0f, 1.0f};
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0) ==
            edges[i / 2].draws);
      CHECK(cmd->state.fs2cs.pending == edges[i / 2].draws);
   }

   /* A draw may cover as many pixels as a dispatch may in a stream with other
    * work. hk_fs2cs_execute_pending() knows whether there is one. */
   static const struct {
      enum agx_chip chip;
      uint32_t w, h;
      bool draws;
   } sizes[] = {
      {AGX_CHIP_G13G, 1024, 640, true},
      {AGX_CHIP_G13G, 1024, 641, false},
      {AGX_CHIP_G15S, 1024, 640, true},
      {AGX_CHIP_G15S, 1024, 641, false},
      {AGX_CHIP_G16G, 1024, 640, true},
      {AGX_CHIP_G16G, 1024, 641, false},
      {AGX_CHIP_G17G, 1000, 600, true},
      {AGX_CHIP_G17G, 1000, 601, false},
      {AGX_CHIP_G18G, 512, 512, true},
      {AGX_CHIP_G18G, 512, 513, false},
   };
   imgs[0]->planes[0].layout.compressed = false;
   iviews[0]->vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   render->color_att_count = 1;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      const uint32_t w = sizes[i].w, h = sizes[i].h;
      dev->dev.chip = sizes[i].chip;
      imgs[0]->vk.extent = (VkExtent3D){w, h, 1};
      render->area = (VkRect2D){{0, 0}, {w, h}};
      dyn->vp.scissors[0] = render->area;
      dyn->vp.viewports[0] =
         (VkViewport){0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) ==
            sizes[i].draws);
      CHECK(cmd->state.fs2cs.pending == sizes[i].draws);
   }

   /* AGX2 (M1/M2) compressed color targets cannot merge LOAD or partial
    * renderArea via per-pixel PBE; verify try_defer_draw() refuses them
    * up front instead of deferring and replaying at EndRendering. */
   dev->dev.chip = AGX_CHIP_G13G;
   imgs[0]->vk.extent = (VkExtent3D){128, 128, 1};
   imgs[0]->planes[0].addr = 0x10000000ull;
   imgs[0]->planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
   };
   iviews[0]->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   render->color_att_count = 1;
   render->area = (VkRect2D){{0, 0}, {128, 128}};
   dyn->vp.scissors[0] = render->area;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
   /* LOAD on compressed AGX2 RT -> refused early. */
   render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   cmd->state.fs2cs.pending = false;
   CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(!cmd->state.fs2cs.pending);
   /* DONT_CARE with partial renderArea -> refused early. */
   render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   render->area = (VkRect2D){{0, 0}, {64, 128}};
   cmd->state.fs2cs.pending = false;
   CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(!cmd->state.fs2cs.pending);
   /* DONT_CARE with full-level renderArea -> admitted. */
   render->area = (VkRect2D){{0, 0}, {128, 128}};
   cmd->state.fs2cs.pending = false;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.pending);
   cmd->state.fs2cs.pending = false;
   for (unsigned i = 0; i < 3; ++i) {
      free(iviews[i]);
      free(imgs[i]);
   }
   free(fs_api);
   free(vs_api);
   free(vdm_cs);
   free(cmd);
   free(dev);
   free(pdev);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

/* A program whose draws are all refused writes its statistics while it runs, as
 * one with hits does. */
static void
check_stats_of_refusals(const char *path)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(pdev && dev && cmd);
   dev->dev.chip = AGX_CHIP_G17P;
   dev->vk.physical = &pdev->vk;
   cmd->vk.base.device = &dev->vk;
   CHECK(hk_fs2cs_stats_enabled());
   CHECK(truncate(path, 0) == 0);

   /* No render pass is open. */
   for (unsigned i = 0; i < 16384; ++i)
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(dev->fs2cs.stats.hits == 0);

   char line[512] = "";
   FILE *file = fopen(path, "r");
   CHECK(file);
   CHECK(fgets(line, sizeof(line), file));
   CHECK(strstr(line, "[HK_FS2CS periodic] hits=0 "));
   CHECK(strstr(line, " not_first_draw="));
   CHECK(!fgets(line, sizeof(line), file));
   fclose(file);

   free(cmd);
   free(dev);
   free(pdev);
}

/* A pass on its own has a lower limit than one in a stream with other
 * dispatches where a render is cheap to start. */
static void
check_limits(void)
{
   static const struct {
      enum agx_chip chip;
      uint32_t w, h;
      bool standalone, in_stream;
   } passes[] = {
      {AGX_CHIP_G13G, 1024, 640, true, true},
      {AGX_CHIP_G13G, 1024, 641, false, false},
      {AGX_CHIP_G15S, 1024, 640, true, true},
      {AGX_CHIP_G16G, 1024, 640, true, true},
      {AGX_CHIP_G17S, 1000, 600, true, true},
      {AGX_CHIP_G17S, 1000, 601, false, false},
      {AGX_CHIP_G18G, 128, 256, true, true},
      {AGX_CHIP_G18G, 192, 192, false, true},
      {AGX_CHIP_G18G, 512, 512, false, true},
      {AGX_CHIP_G18G, 512, 513, false, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
      const enum agx_chip chip = passes[i].chip;
      const uint64_t pixels = passes[i].w * passes[i].h;
      CHECK((pixels <= hk_fs2cs_max_pixels_for_stream(chip, false)) ==
            passes[i].standalone);
      CHECK((pixels <= hk_fs2cs_max_pixels_for_stream(chip, true)) ==
            passes[i].in_stream);
      /* What a draw may cover to wait for the end of its pass. */
      CHECK((pixels <= hk_fs2cs_max_pixels(chip)) == passes[i].in_stream);
   }
}

/* FS2CS compiles application VS+FS shaders, so the fused compute NIR must not
 * carry nir_builder_init_simple_shader()'s info.internal flag (which triggers
 * software IEEE flog2/fdiv/frcp expansion in agx_nir_lower_math). In AGX3B
 * block-store mode, single-triangle draws keep the fallback !full_cover
 * quadrant loop rolled while leaving the full_cover fast loop unrollable;
 * two-triangle draws leave both loops unrollable so M3 (no compute CProg
 * preamble) stays within HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS. */
static void
check_app_shader_internal_and_slow_loop_unroll(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* 1-triangle block-store draw: !info.internal, fast loop unrollable,
    * fallback !full_cover loop marked dont_unroll. */
   struct hk_fs2cs_key key1 = {
      .vs_id = 910,
      .fs_id = 911,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .block_fmt = HK_FS2CS_BLOCK_F16_4,
      .pbe_set = 2,
      .rts = {{.base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 0}},
   };
   nir_shader *cs1 = hk_nir_build_fs2cs(vs, fs, &key1, vbo_rs, NULL);
   CHECK(cs1 != NULL);
   CHECK(cs1->info.internal);
   CHECK(cs1->info.app_math_agx);

   nir_function_impl *impl1 = nir_shader_get_entrypoint(cs1);
   unsigned fast_loops = 0, slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl1->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control ==
                  nir_loop_control_dont_unroll);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs1);

   /* 1-triangle block-store draw without compute CProg preamble (G15):
    * both loops stay unrollable so setup stays under MAX_CS_GPRS. */
   struct hk_fs2cs_key key1_nocprog = key1;
   key1_nocprog.no_compute_cprog = 1;
   nir_shader *cs1_nc = hk_nir_build_fs2cs(vs, fs, &key1_nocprog, vbo_rs, NULL);
   CHECK(cs1_nc != NULL);
   CHECK(cs1_nc->info.internal);
   CHECK(cs1_nc->info.app_math_agx);
   nir_function_impl *impl1_nc = nir_shader_get_entrypoint(cs1_nc);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl1_nc->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control == nir_loop_control_none);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs1_nc);

   /* 2-triangle strip block-store draw: info.internal + app_math_agx.
    * With implicit FS derivatives (TEST_FS_AFFINE_TEX), fast_loop stays
    * unrollable while slow_loop is marked dont_unroll on compute-CProg chips
    * to avoid 8x cold FS duplication; without compute CProg (legacy G15) or
    * without implicit derivatives, both loops stay unrollable. */
   struct hk_fs2cs_key key2 = key1;
   key2.num_verts = 4;
   key2.topology = HK_FS2CS_TOPO_TRI_STRIP;
   nir_shader *cs2 = hk_nir_build_fs2cs(vs, fs, &key2, vbo_rs, NULL);
   CHECK(cs2 != NULL);
   CHECK(cs2->info.internal);
   CHECK(cs2->info.app_math_agx);

   nir_function_impl *impl2 = nir_shader_get_entrypoint(cs2);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl2->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control ==
                  nir_loop_control_dont_unroll);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs2);

   struct hk_fs2cs_key key2_nc = key2;
   key2_nc.no_compute_cprog = 1;
   nir_shader *cs2_nc = hk_nir_build_fs2cs(vs, fs, &key2_nc, vbo_rs, NULL);
   CHECK(cs2_nc != NULL);
   nir_function_impl *impl2_nc = nir_shader_get_entrypoint(cs2_nc);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl2_nc->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control == nir_loop_control_none);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs2_nc);

   /* Non-deriv 2-triangle strip block-store draw keeps both loops unrollable
    * even on compute-CProg chips. */
   nir_builder nd_fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "noderiv_fs");
   nir_store_output(&nd_fb, nir_imm_vec4(&nd_fb, 0.2f, 0.4f, 0.6f, 1.0f),
                    nir_imm_int(&nd_fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(nd_fb.shader, nd_fb.impl);
   nir_shader *cs2_nd = hk_nir_build_fs2cs(vs, nd_fb.shader, &key2, vbo_rs, NULL);
   CHECK(cs2_nd != NULL);
   nir_function_impl *impl2_nd = nir_shader_get_entrypoint(cs2_nd);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl2_nd->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control == nir_loop_control_none);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs2_nd);
   ralloc_free(nd_fb.shader);

   /* Rolled heavy (>48-GPR) block-store draws on compute-CProg chips:
    * both fast_loop and slow_loop stay marked dont_unroll for both 1-tri and
    * 2-tri draws, while G15 (no_compute_cprog = 1) defensively leaves both
    * loops unrollable even if roll_block_fast_loop is set. */
   struct hk_fs2cs_key key1_rolled = key1;
   key1_rolled.roll_block_fast_loop = 1;
   nir_shader *cs1_r = hk_nir_build_fs2cs(vs, fs, &key1_rolled, vbo_rs, NULL);
   CHECK(cs1_r != NULL);
   nir_function_impl *impl1_r = nir_shader_get_entrypoint(cs1_r);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl1_r->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control ==
                  nir_loop_control_dont_unroll);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control ==
                  nir_loop_control_dont_unroll);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs1_r);

   struct hk_fs2cs_key key2_rolled = key2;
   key2_rolled.roll_block_fast_loop = 1;
   nir_shader *cs2_r = hk_nir_build_fs2cs(vs, fs, &key2_rolled, vbo_rs, NULL);
   CHECK(cs2_r != NULL);
   nir_function_impl *impl2_r = nir_shader_get_entrypoint(cs2_r);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl2_r->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control ==
                  nir_loop_control_dont_unroll);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control ==
                  nir_loop_control_dont_unroll);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs2_r);

   struct hk_fs2cs_key key1_rolled_nc = key1_rolled;
   key1_rolled_nc.no_compute_cprog = 1;
   nir_shader *cs1_rnc =
      hk_nir_build_fs2cs(vs, fs, &key1_rolled_nc, vbo_rs, NULL);
   CHECK(cs1_rnc != NULL);
   nir_function_impl *impl1_rnc = nir_shader_get_entrypoint(cs1_rnc);
   fast_loops = 0;
   slow_loops = 0;
   foreach_list_typed(nir_cf_node, node, node, &impl1_rnc->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, tn, node, &nif->then_list) {
         if (tn->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(tn)->control == nir_loop_control_none);
            fast_loops++;
         }
      }
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control == nir_loop_control_none);
            slow_loops++;
         }
      }
   }
   CHECK(fast_loops == 1 && slow_loops == 1);
   ralloc_free(cs1_rnc);

   /* Canonical key packing distinguishes roll_block_fast_loop. */
   uint8_t ck_unr[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
   uint8_t ck_rol[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
   const size_t n_unr =
      hk_fs2cs_pack_canonical_key(&key1, ck_unr, sizeof(ck_unr));
   const size_t n_rol =
      hk_fs2cs_pack_canonical_key(&key1_rolled, ck_rol, sizeof(ck_rol));
   CHECK(n_unr > 0 && n_unr == n_rol);
   CHECK(memcmp(ck_unr, ck_rol, n_unr) != 0);

   /* 5-tap texelFetch block-store FS2CS draw: imageblock occupies threadgroup
    * memory, so workgroup_tex_tile must skip it (keeping shared_size == 0)
    * rather than adding shared memory that AGX3B compute launches reject. */
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "txf5_fs");
   nir_def *fc = nir_f2i32(&fb, nir_trim_vector(&fb, nir_load_frag_coord(&fb), 2));
   nir_def *px = nir_channel(&fb, fc, 0);
   nir_def *py = nir_channel(&fb, fc, 1);
   nir_def *tex_off = nir_load_preamble(&fb, 1, 16, .base = 32);
   static const int offs[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   nir_def *sum = nir_imm_vec4(&fb, 0, 0, 0, 0);
   for (unsigned i = 0; i < 5; ++i) {
      nir_tex_instr *txf = nir_tex_instr_create(fb.shader, 3);
      txf->op = nir_texop_txf;
      txf->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txf->dest_type = nir_type_float32;
      txf->coord_components = 2;
      txf->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord,
         nir_vec2(&fb, nir_iadd_imm(&fb, px, offs[i][0]),
                  nir_iadd_imm(&fb, py, offs[i][1])));
      txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&fb, 0));
      txf->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
      nir_def_init(&txf->instr, &txf->def, 4, 32);
      nir_builder_instr_insert(&fb, &txf->instr);
      sum = nir_fadd(&fb, sum, &txf->def);
   }
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, sum, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   nir_shader *cs_txf = hk_nir_build_fs2cs(vs, fb.shader, &key1, vbo_rs, NULL);
   CHECK(cs_txf != NULL);
   CHECK(cs_txf->info.internal);
   CHECK(cs_txf->info.app_math_agx);
   CHECK(cs_txf->info.cs.image_block_size_per_thread_agx != 0);
   CHECK(cs_txf->info.shared_size == 0);
   CHECK(!agx_nir_opt_workgroup_tex_tile(cs_txf));
   CHECK(cs_txf->info.shared_size == 0);
   ralloc_free(cs_txf);
   ralloc_free(fb.shader);

   ralloc_free(vs);
   ralloc_free(fs);
}

static void
check_multi_tri_nir_and_canonical_key(void)
{
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "mt_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *iid = nir_load_instance_id(&vb);
   nir_def *fx = nir_fadd(&vb, nir_i2f32(&vb, vid), nir_i2f32(&vb, iid));
   nir_def *pos = nir_vec4(&vb, fx, nir_imm_float(&vb, 0.0f),
                           nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "mt_fs");
   nir_def *bary = nir_load_barycentric_pixel(&fb, 32,
                                              .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *in0 = nir_load_interpolated_input(
      &fb, 4, 32, bary, nir_imm_int(&fb, 0),
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
      .dest_type = nir_type_float32);
   nir_store_output(&fb, in0, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   const struct agx_robustness vbo_rs = {0};

   /* 1. AGX3B compressed block-store multi-tri (G15: no_compute_cprog = 1). */
   struct hk_fs2cs_key key_blk = {
      .num_verts = HK_FS2CS_NUM_VERTS_MULTI_TRI,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .indexed = 0,
      .needs_dst_read = 1,
      .rt_count = 1,
      .pbe_set = 2,
      .block_fmt = HK_FS2CS_BLOCK_SRGBA8_4,
      .no_compute_cprog = 1,
      .rts[0] = {
         .base_type = HK_FS2CS_RT_FLOAT,
         .clamp_mode = HK_FS2CS_CLAMP_UNORM,
         .write_mask = 0xf,
         .fs_loc = 0,
      },
   };
   nir_shader *cs_blk =
      hk_nir_build_fs2cs(vb.shader, fb.shader, &key_blk, vbo_rs, NULL);
   CHECK(cs_blk != NULL);
   CHECK(cs_blk->info.cs.image_block_size_per_thread_agx == 4);
   struct fs2cs_nir_counts c_blk = analyze_cs(cs_blk, 2);
   CHECK(c_blk.bindless_image_store_block == 1);
   CHECK(c_blk.bindless_image_load == 1);
   CHECK(c_blk.store_local_pixel == 4);
   CHECK(c_blk.wg_barriers == 1);
   CHECK(c_blk.load_vid == 0);
   CHECK(c_blk.store_output == 0);
   CHECK(c_blk.load_interp == 0);
   ralloc_free(cs_blk);

   /* 2. Indexed TRIANGLE_STRIP block-store multi-tri. */
   key_blk.topology = HK_FS2CS_TOPO_TRI_STRIP;
   key_blk.indexed = 1;
   nir_shader *cs_idx =
      hk_nir_build_fs2cs(vb.shader, fb.shader, &key_blk, vbo_rs, NULL);
   CHECK(cs_idx != NULL);
   struct fs2cs_nir_counts c_idx = analyze_cs(cs_idx, 2);
   CHECK(c_idx.bindless_image_store_block == 1);
   CHECK(c_idx.bindless_image_load == 1);
   ralloc_free(cs_idx);

   /* 3. Scalar PBE TRIANGLE_FAN blended multi-tri. */
   struct hk_fs2cs_key key_pbe = {
      .num_verts = HK_FS2CS_NUM_VERTS_MULTI_TRI,
      .topology = HK_FS2CS_TOPO_TRI_FAN,
      .indexed = 0,
      .needs_dst_read = 1,
      .rt_count = 1,
      .pbe_set = 1,
      .block_fmt = HK_FS2CS_BLOCK_NONE,
      .rts[0] = {
         .base_type = HK_FS2CS_RT_FLOAT,
         .clamp_mode = HK_FS2CS_CLAMP_UNORM,
         .write_mask = 0xf,
         .fs_loc = 0,
         .blend_enable = 1,
         .color_op = VK_BLEND_OP_ADD,
         .alpha_op = VK_BLEND_OP_ADD,
         .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
         .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .src_alpha = VK_BLEND_FACTOR_ONE,
         .dst_alpha = VK_BLEND_FACTOR_ZERO,
      },
   };
   nir_shader *cs_pbe =
      hk_nir_build_fs2cs(vb.shader, fb.shader, &key_pbe, vbo_rs, NULL);
   CHECK(cs_pbe != NULL);
   struct fs2cs_nir_counts c_pbe = analyze_cs(cs_pbe, 1);
   CHECK(c_pbe.bindless_image_store == 1);
   CHECK(c_pbe.bindless_image_load == 1);
   CHECK(c_pbe.wg_barriers == 1);
   ralloc_free(cs_pbe);

   /* 4. Canonical key distinguishes num_verts == 0 (multi_tri) from 3/4/6. */
   uint8_t k0[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
   uint8_t k3[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
   struct hk_fs2cs_key key3 = key_pbe;
   key3.num_verts = 3;
   const size_t n0 = hk_fs2cs_pack_canonical_key(&key_pbe, k0, sizeof(k0));
   const size_t n3 = hk_fs2cs_pack_canonical_key(&key3, k3, sizeof(k3));
   CHECK(n0 > 0 && n0 == n3);
   CHECK(memcmp(k0, k3, n0) != 0);

   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_multidraw_and_multitri_deferral(void)
{
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "md_vs");
   nir_store_output(&vb, nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "md_fs");
   nir_store_output(&fb, nir_imm_vec4(&fb, 0.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
   struct hk_api_shader *vs0 =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs0 =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_api_shader *vs1 =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs1 =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_image *img = calloc(1, sizeof(*img));
   struct hk_image_view *iview = calloc(1, sizeof(*iview));
   CHECK(pdev && dev && cmd && vdm_cs && vs0 && fs0 && vs1 && fs1 && img &&
         iview);

   dev->dev.chip = AGX_CHIP_G15S;
   dev->vk.physical = &pdev->vk;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync.in_pass = true;
   cmd->sync.pass_vdm = vdm_cs;
   cmd->current_cs.gfx = vdm_cs;
   vdm_cs->g17p_pass_begins = true;

   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.extent = (VkExtent3D){64, 64, 1};
   img->vk.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   img->plane_count = 1;
   img->planes[0].layout.width_px = 64;
   img->planes[0].layout.height_px = 64;
   img->planes[0].layout.depth_px = 1;
   img->planes[0].layout.sample_count_sa = 1;
   img->planes[0].layout.levels = 1;
   img->planes[0].layout.compressed = true;
   img->planes[0].layout.tiling = AIL_TILING_GPU;
   img->planes[0].layout.policy = AIL_LAYOUT_POLICY_LEGACY;
   iview->vk.image = &img->vk;
   iview->vk.format = VK_FORMAT_R8G8B8A8_SRGB;
   iview->plane_count = 1;
   iview->planes[0].eot_pbe_valid = true;

   vs0->vk.stage = MESA_SHADER_VERTEX;
   fs0->vk.stage = MESA_SHADER_FRAGMENT;
   vs0->variants[HK_VS_VARIANT_HW].fs2cs_nir = vb.shader;
   fs0->variants[0].fs2cs_nir = fb.shader;
   fs0->variants[0].b.info.nr_gprs = 17;
   fs0->variants[0].info.fs.epilog_key.loc_written = 0x1;

   vs1->vk.stage = MESA_SHADER_VERTEX;
   fs1->vk.stage = MESA_SHADER_FRAGMENT;
   vs1->variants[HK_VS_VARIANT_HW].fs2cs_nir = vb.shader;
   fs1->variants[0].fs2cs_nir = fb.shader;
   fs1->variants[0].b.info.nr_gprs = 24;
   fs1->variants[0].info.fs.epilog_key.loc_written = 0x1;

   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs0;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs0;

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->layer_count = 1;
   render->tilebuffer.nr_samples = 1;
   render->color_att_count = 1;
   render->area = (VkRect2D){{0, 0}, {64, 64}};
   render->color_att[0].iview = iview;
   render->color_att[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   render->color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = 0x1;
   dyn->cal.color_map[0] = 0;
   dyn->cb.attachments[0].write_mask = 0xf;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   /* > HK_FS2CS_MAX_TRIS (9 tris = 27 verts) is refused. */
   CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 27, 1, 0, 0, 0));
   CHECK(!cmd->state.fs2cs.pending);

   /* Draw 0: 6-triangle compressed sRGB LOAD_OP_LOAD draw is admitted. */
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 18, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.pending);
   CHECK(cmd->state.fs2cs.draw_count == 1);
   CHECK(cmd->state.fs2cs.multidraw_eligible);
   CHECK(!cmd->state.fs2cs.last_draw_captured);

   /* State change before Draw 1 captures Draw 0 without flushing. */
   hk_fs2cs_before_state_change(cmd);
   CHECK(cmd->state.fs2cs.pending);
   CHECK(cmd->state.fs2cs.draw_count == 1);
   CHECK(cmd->state.fs2cs.last_draw_captured);
   CHECK(cmd->state.fs2cs.multidraw != NULL);

   /* Swap to Draw 1's shaders + 4-vert strip and defer Draw 1. */
   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs1;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs1;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.pending);
   CHECK(cmd->state.fs2cs.draw_count == 2);
   CHECK(!cmd->state.fs2cs.last_draw_captured);

   /* Defer Draws 2 and 3 (instanced) up to HK_FS2CS_MAX_DRAWS (4). */
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 2, 0, 0, 0));
   CHECK(cmd->state.fs2cs.draw_count == 3);
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 2, 0, 0, 0));
   CHECK(cmd->state.fs2cs.draw_count == 4);

   /* 5th draw is refused while leaving the 4 deferred draws intact. */
   CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.draw_count == 4);

   /* Target > HK_FS2CS_MULTIDRAW_MAX_PIXELS (512x512) admits Draw 0 with
    * multidraw_eligible == false and refuses Draw 1. */
   img->planes[0].layout.compressed = false;
   img->vk.extent = (VkExtent3D){512, 512, 1};
   render->area = (VkRect2D){{0, 0}, {512, 512}};
   dyn->vp.scissors[0] = render->area;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 512.0f, 512.0f, 0.0f, 1.0f};
   cmd->state.fs2cs.pending = false;
   cmd->state.fs2cs.draw_count = 0;
   cmd->state.fs2cs.last_draw_captured = false;
   CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(!cmd->state.fs2cs.multidraw_eligible);
   CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
   CHECK(cmd->state.fs2cs.draw_count == 1);

   /* A draw that loops over its triangles has a limit on pixels times
    * triangles. A refused draw leaves nothing behind. */
   static const struct {
      uint32_t w, h, count, instances;
      bool strip, blend, deferred;
   } loops[] = {
      {256, 256, 24, 1, false, false, true},
      {256, 257, 24, 1, false, false, false},
      {512, 512, 24, 1, false, false, false},
      {512, 256, 12, 1, false, false, true},
      {512, 257, 12, 1, false, false, false},
      {512, 341, 9, 1, false, false, true},
      {512, 342, 9, 1, false, false, false},
      /* Instances count like the triangles of one. */
      {512, 512, 3, 2, false, false, true},
      {512, 513, 3, 2, false, false, false},
      {512, 256, 4, 2, true, false, true},
      {512, 257, 4, 2, true, false, false},
      /* Blending on 1- or 2-triangle draws stays on the specialized 2-tri path
       * (with painter's-order slow loop), not multi_tri. 3+ blended triangles
       * still hit the multi_tri pixel*tri cap. */
      {512, 512, 4, 1, true, true, true},
      {512, 513, 4, 1, true, true, true},
      {512, 513, 6, 1, false, true, true},
      {512, 342, 9, 1, false, true, false},
      {1024, 640, 3, 1, false, true, true},
      /* One triangle in the loop, and two without it. */
      {1024, 640, 4, 1, false, false, true},
      {1024, 640, 4, 1, true, false, true},
      {1024, 640, 6, 1, false, false, true},
   };
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      dev->dev.chip = chips[c];
      for (unsigned i = 0; i < ARRAY_SIZE(loops); ++i) {
         const uint32_t w = loops[i].w, h = loops[i].h;
         img->vk.extent = (VkExtent3D){w, h, 1};
         render->area = (VkRect2D){{0, 0}, {w, h}};
         dyn->vp.scissors[0] = render->area;
         dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, w, h, 0.0f, 1.0f};
         dyn->ia.primitive_topology = loops[i].strip
                                         ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                         : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         dyn->cb.attachments[0].blend_enable = loops[i].blend;
         dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_ONE;
         dyn->cb.attachments[0].src_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.draw_count = 0;
         /* The chip limit still comes first. */
         const bool deferred =
            loops[i].deferred && w * h <= hk_fs2cs_max_pixels(chips[c]);
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, loops[i].count,
                                       loops[i].instances, 0, 0,
                                       0) == deferred);
         CHECK(cmd->state.fs2cs.pending == deferred);
         CHECK(cmd->state.fs2cs.draw_count == (deferred ? 1 : 0));
      }
   }

   /* A blended quad on a tiny target stays a render on M5, and only there.
    * G17P (Apple A18 Pro, M4 Pro, M4 Max) and earlier chips keep tiny blended
    * and masked quads on fs2cs compute. One triangle, an opaque quad and a
    * larger target (both sides of the 128x128 cutoff) are dispatches as
    * before. A partial write mask reads the target like blending does. */
   static const struct {
      uint32_t w, h, count;
      bool blend, partial_mask, m5_render;
   } tiny[] = {
      {64, 64, 6, true, false, true},
      {128, 128, 6, true, false, true},
      {256, 64, 6, true, false, true},
      {128, 128, 6, false, true, true},
      {128, 128, 9, true, false, true},
      {128, 129, 6, true, false, false},
      {129, 128, 6, true, false, false},
      {256, 256, 6, true, false, false},
      {64, 64, 3, true, false, false},
      {128, 128, 6, false, false, false},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      dev->dev.chip = chips[c];
      const bool prefers_render = agx_chip_g17_m5(chips[c]);
      for (unsigned i = 0; i < ARRAY_SIZE(tiny); ++i) {
         const uint32_t w = tiny[i].w, h = tiny[i].h;
         img->vk.extent = (VkExtent3D){w, h, 1};
         render->area = (VkRect2D){{0, 0}, {w, h}};
         dyn->vp.scissors[0] = render->area;
         dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, w, h, 0.0f, 1.0f};
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         dyn->cb.attachments[0].blend_enable = tiny[i].blend;
         dyn->cb.attachments[0].write_mask = tiny[i].partial_mask ? 0x7 : 0xf;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;
         const bool deferred = !tiny[i].m5_render || !prefers_render;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, tiny[i].count, 1, 0, 0,
                                       0) == deferred);
         /* A refused draw leaves nothing behind; non-M5 (including G17P) never
          * marks tiny_blend_quad. */
         CHECK(cmd->state.fs2cs.pending == deferred);
         CHECK(!cmd->state.fs2cs.tiny_blend_quad);
         CHECK(cmd->state.fs2cs.draw_count == (deferred ? 1 : 0));
      }
   }

   /* Compute-sandwich guard for tiny blended quads on M5 (and explicit check
    * that G17P keeps tiny blended/masked quads on fs2cs unconditionally):
    * - On M5, open coalesceable CDM stream defers with tiny_blend_quad=true,
    *   then hk_fs2cs_execute_pending() refuses when compute_follows is false.
    * - On M5, pending subrect clear still refuses immediately even with open
    *   CDM so clear_rect folds into background instead of deferring.
    * - On M5, closed mergeable preceding CDM stream (e.g. layout-transition
    *   metadata init right before the draw) also defers with
    *   tiny_blend_quad=true, while non-mergeable CDM or VDM predecessors refuse
    *   immediately.
    * - On G17P, tiny blended/masked quads defer with tiny_blend_quad=false
    *   regardless of predecessor stream (VDM, open CDM, closed CDM, or none)
    *   and even with a pending subrect clear. */
   {
      struct hk_cs *prev_cs = calloc(1, sizeof(*prev_cs));
      CHECK(prev_cs);
      list_inithead(&cmd->control_streams);
      list_addtail(&prev_cs->node, &cmd->control_streams);
      list_addtail(&vdm_cs->node, &cmd->control_streams);

      img->vk.extent = (VkExtent3D){64, 64, 1};
      render->area = (VkRect2D){{0, 0}, {64, 64}};
      dyn->vp.scissors[0] = render->area;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->cb.attachments[0].blend_enable = true;
      dyn->cb.attachments[0].write_mask = 0xf;

      /* G17P: never enters tiny_blend_quad guard; always defers on fs2cs. */
      dev->dev.chip = AGX_CHIP_G17P;
      for (unsigned mask_mode = 0; mask_mode < 2; ++mask_mode) {
         dyn->cb.attachments[0].blend_enable = (mask_mode == 0);
         dyn->cb.attachments[0].write_mask = (mask_mode == 0) ? 0xf : 0x7;

         /* Preceding VDM render stream still defers without tiny_blend_quad. */
         memset(prev_cs, 0, sizeof(*prev_cs));
         list_inithead(&cmd->control_streams);
         list_addtail(&prev_cs->node, &cmd->control_streams);
         list_addtail(&vdm_cs->node, &cmd->control_streams);
         prev_cs->type = HK_CS_VDM;
         prev_cs->stats.cmds = 1;
         cmd->current_cs.cs = NULL;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.pending_clear = false;
         cmd->state.fs2cs.draw_count = 0;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && !cmd->state.fs2cs.tiny_blend_quad);

         /* Open CDM stream also defers without tiny_blend_quad. */
         prev_cs->type = HK_CS_CDM;
         prev_cs->sync.kind = HK_SYNC_COMPUTE;
         cmd->current_cs.cs = prev_cs;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && !cmd->state.fs2cs.tiny_blend_quad);

         /* Pending subrect clear also fuses into fs2cs on G17P. */
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.draw_count = 0;
         cmd->state.fs2cs.pending_clear = true;
         cmd->state.fs2cs.pending_clear_from_begin_rendering = false;
         cmd->state.fs2cs.pending_clear_x0 = 0;
         cmd->state.fs2cs.pending_clear_y0 = 0;
         cmd->state.fs2cs.pending_clear_x1 = 32;
         cmd->state.fs2cs.pending_clear_y1 = 32;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && !cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending_clear = false;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.draw_count = 0;
      }

      dyn->cb.attachments[0].blend_enable = true;
      dyn->cb.attachments[0].write_mask = 0xf;
      const enum agx_chip guard_chips[] = {
         AGX_CHIP_G17G,
         AGX_CHIP_G17C,
         AGX_CHIP_G17S,
      };
      for (unsigned c = 0; c < ARRAY_SIZE(guard_chips); ++c) {
         dev->dev.chip = guard_chips[c];

         /* Open coalesceable CDM stream -> defers with tiny_blend_quad=true. */
         memset(prev_cs, 0, sizeof(*prev_cs));
         list_inithead(&cmd->control_streams);
         list_addtail(&prev_cs->node, &cmd->control_streams);
         list_addtail(&vdm_cs->node, &cmd->control_streams);
         prev_cs->type = HK_CS_CDM;
         prev_cs->sync.kind = HK_SYNC_COMPUTE;
         prev_cs->stats.cmds = 1;
         cmd->current_cs.cs = prev_cs;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.pending_clear = false;
         cmd->state.fs2cs.draw_count = 0;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending);
         CHECK(cmd->state.fs2cs.tiny_blend_quad);

         /* Without a following compute dispatch, execute_pending refuses early. */
         cmd->state.fs2cs.compute_follows = false;
         CHECK(!hk_fs2cs_execute_pending(cmd));
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         /* Pending subrect clear refuses immediately even with open CDM. */
         cmd->state.fs2cs.pending_clear = true;
         cmd->state.fs2cs.pending_clear_from_begin_rendering = false;
         cmd->state.fs2cs.pending_clear_x0 = 0;
         cmd->state.fs2cs.pending_clear_y0 = 0;
         cmd->state.fs2cs.pending_clear_x1 = 32;
         cmd->state.fs2cs.pending_clear_y1 = 32;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(!cmd->state.fs2cs.pending);
         cmd->state.fs2cs.pending_clear = false;

         /* Closed non-transition HK_SYNC_XFER refuses; brl_transition defers. */
         cmd->current_cs.cs = NULL;
         prev_cs->sync.kind = HK_SYNC_XFER;
         prev_cs->sync.brl_transition = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(!cmd->state.fs2cs.pending);

         prev_cs->sync.brl_transition = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         /* Closed mergeable HK_SYNC_COMPUTE stream defers. */
         prev_cs->sync.brl_transition = false;
         prev_cs->sync.kind = HK_SYNC_COMPUTE;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         /* Non-mergeable closed CDM (barrier split / no_merge / empty / batch
          * cap / dual start timestamp / over attachment limit) refuses. */
         prev_cs->cdm_barrier_split = true;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         prev_cs->cdm_barrier_split = false;
         prev_cs->g17p_storage_no_merge = true;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         prev_cs->g17p_storage_no_merge = false;
         prev_cs->stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         prev_cs->stats.cmds = 0;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         prev_cs->stats.cmds = 1;
         prev_cs->timestamp.start.handle = 1;
         vdm_cs->timestamp.start.handle = 2;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         prev_cs->timestamp.start.handle = 0;
         vdm_cs->timestamp.start.handle = 0;

         /* Pending lead timestamp / stamp copies / pending start timestamp
          * inject a carrier CDM stream in hk_cmd_buffer_get_cs(cmd, true),
          * breaking adjacency with closed prev_cs. */
         cmd->sync.lead_ts.handle = 1;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->sync.lead_ts.handle = 0;

         cmd->sync.stamp_copy_count = 1;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->sync.stamp_copy_count = 0;

         cmd->sync.lead_ts_vdm = vdm_cs;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->sync.lead_ts_vdm = NULL;

         cmd->sync.pending_start_ts.handle = 1;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->sync.pending_start_ts.handle = 0;

         /* Direct sync-delay guard checks for closed-CDM merge (vdm->prior,
          * dep_ta alignment with COMPUTE_TA_BARRIERS, internal sync dep,
          * pending graphics req waiting on prev_cs, and another VDM waiting on
          * prev_cs vs skipping vdm_cs itself). */
         cmd->sync.in_pass = true;
         vdm_cs->type = HK_CS_VDM;
         prev_cs->sync.seq = 1;
         vdm_cs->sync.seq = 2;
         memset(&vdm_cs->sync.dep, 0, sizeof(vdm_cs->sync.dep));
         memset(&vdm_cs->sync.dep_ta, 0, sizeof(vdm_cs->sync.dep_ta));
         memset(&cmd->sync.req, 0, sizeof(cmd->sync.req));
         memset(&cmd->sync.pass_req, 0, sizeof(cmd->sync.pass_req));
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = prev_cs;
         CHECK(hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));

         /* Uncovered prior VDM dependency blocks merge when !next_waits_on_cs,
          * and is permitted when vdm_cs already waits on prev_cs. */
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = NULL;
         vdm_cs->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
         CHECK(!hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = prev_cs;
         CHECK(hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         /* dep_ta[CDM] waiting on prev_cs also establishes next_waits_on_cs. */
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = NULL;
         vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut = prev_cs;
         CHECK(hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut = NULL;
         vdm_cs->sync.dep[HK_SYNC_VDM].prior = 0;

         /* With COMPUTE_TA_BARRIERS active, prev_cs->sync.dep_cdm_vdm_ta only
          * covers TA completion, whereas hk_sync_replace_render_ex() promotes
          * from->sync.dep_ta[VDM] into full dep[VDM]. Ensure the merge guard
          * rejects when prev_cs lacks full dep[VDM] coverage, and that
          * hk_sync_replace_render_ex() propagates from->sync.dep_ta intact. */
         {
            const uint64_t saved_features = dev->dev.params.features;
            dev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS;
            struct hk_cs *earlier_vdm = calloc(1, sizeof(*earlier_vdm));
            struct hk_cs *rep_cs = calloc(1, sizeof(*rep_cs));
            CHECK(earlier_vdm && rep_cs);
            earlier_vdm->type = HK_CS_VDM;
            earlier_vdm->sync.seq = 1;
            prev_cs->sync.seq = 2;
            vdm_cs->sync.seq = 3;
            list_inithead(&cmd->control_streams);
            list_addtail(&earlier_vdm->node, &cmd->control_streams);
            list_addtail(&prev_cs->node, &cmd->control_streams);
            list_addtail(&vdm_cs->node, &cmd->control_streams);

            prev_cs->sync.dep[HK_SYNC_VDM].cut = NULL;
            prev_cs->sync.dep_cdm_vdm_ta.cut = earlier_vdm;
            vdm_cs->sync.dep[HK_SYNC_VDM].cut = NULL;
            vdm_cs->sync.dep_ta[HK_SYNC_VDM].cut = earlier_vdm;
            CHECK(!hk_sync_can_merge_fs2cs_prev_cdm_ex(
               cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));

            prev_cs->sync.dep[HK_SYNC_VDM].cut = earlier_vdm;
            CHECK(hk_sync_can_merge_fs2cs_prev_cdm_ex(
               cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));

            /* Verify hk_sync_replace_render_ex() propagates from->sync.dep_ta
             * (both cuts and prior bits) onto the replacement CDM stream. */
            rep_cs->type = HK_CS_CDM;
            rep_cs->sync.kind = HK_SYNC_GFX;
            rep_cs->sync.seq = 4;
            vdm_cs->sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX_MEM;
            vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut = prev_cs;
            vdm_cs->sync.dep_ta[HK_SYNC_CDM].prior = HK_SYNC_COMPUTE;
            const struct list_head *before_rep = cmd->control_streams.prev;
            list_addtail(&rep_cs->node, &cmd->control_streams);
            hk_sync_replace_render_ex(cmd, vdm_cs, before_rep, 0, 0);
            CHECK(rep_cs->sync.dep[HK_SYNC_VDM].cut == earlier_vdm);
            CHECK((rep_cs->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX_MEM) != 0);
            CHECK(rep_cs->sync.dep[HK_SYNC_CDM].cut == prev_cs);
            CHECK((rep_cs->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_COMPUTE) != 0);

            /* Restore control_streams and sync fields for subsequent checks. */
            list_del(&rep_cs->node);
            list_del(&earlier_vdm->node);
            free(rep_cs);
            free(earlier_vdm);
            prev_cs->sync.dep[HK_SYNC_VDM].cut = NULL;
            prev_cs->sync.dep_cdm_vdm_ta.cut = NULL;
            memset(&vdm_cs->sync.dep, 0, sizeof(vdm_cs->sync.dep));
            memset(&vdm_cs->sync.dep_ta, 0, sizeof(vdm_cs->sync.dep_ta));
            prev_cs->sync.seq = 1;
            vdm_cs->sync.seq = 2;
            dev->dev.params.features = saved_features;
         }

         /* Active internal sync dependency is included in merge check. */
         cmd->sync.internal_active = true;
         cmd->sync.internal[HK_SYNC_VDM].prior = HK_SYNC_GFX;
         CHECK(!hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         cmd->sync.internal[HK_SYNC_VDM].prior = 0;
         cmd->sync.internal_active = false;

         /* Pending graphics req waiting on prev_cs blocks merge when
          * !next_waits_on_cs, and is permitted when vdm_cs waits on prev_cs. */
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = NULL;
         cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut = prev_cs;
         CHECK(!hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = prev_cs;
         CHECK(hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut = NULL;

         /* Another VDM stream waiting on prev_cs blocks merge unconditionally. */
         struct hk_cs *other_vdm = calloc(1, sizeof(*other_vdm));
         CHECK(other_vdm != NULL);
         other_vdm->type = HK_CS_VDM;
         other_vdm->sync.seq = 3;
         other_vdm->sync.dep[HK_SYNC_CDM].cut = prev_cs;
         list_addtail(&other_vdm->node, &cmd->control_streams);
         CHECK(!hk_sync_can_merge_fs2cs_prev_cdm_ex(
            cmd, vdm_cs, prev_cs, HK_SYNC_GFX, 0, 0, false));
         list_del(&other_vdm->node);
         free(other_vdm);
         vdm_cs->sync.dep[HK_SYNC_CDM].cut = NULL;

         /* Preceding VDM render stream refuses immediately. */
         prev_cs->type = HK_CS_VDM;
         prev_cs->stats.cmds = 1;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));

         /* Multidraw (draw_idx > 0) M5 guard checks:
          * - Standalone opaque Draw 0 + tiny blended/masked Draw 1 stays on
          *   fs2cs (matching upstream single-draw tiny-quad scope, without
          *   marking tiny_blend_quad or triggering mid-pass Draw 0 replay).
          * - Open/closed CDM sandwich with tiny blended Draw 0 + Draw 1 keeps
          *   tiny_blend_quad=true, and trailing (!compute_follows) refuses at
          *   execute_pending.
          * - Capacity boundary HK_FS2CS_MAX_COALESCED_BATCH - 1 refuses at
          *   Draw 1 (no late replay) when Draw 0 set tiny_blend_quad (both
          *   blended + opaque and blended + blended), while MAX_COALESCED_BATCH
          *   - 2 defers both; opaque Draw 0 + blended Draw 1 defers normally.
          * - Pending subrect clear refuses tiny blended Draw 0 and also guards
          *   Draw 1 when tiny_blend_quad is already set.
          * - Non-adjacent open CDM refuses tiny blended Draw 0 (and guards
          *   Draw 1 when tiny_blend_quad is set), while opaque Draw 0 + tiny
          *   blended Draw 1 stays deferred on fs2cs. */
         dyn->cb.attachments[0].blend_enable = false;
         dyn->cb.attachments[0].write_mask = 0xf;
         cmd->current_cs.cs = NULL;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.pending && !cmd->state.fs2cs.tiny_blend_quad &&
               cmd->state.fs2cs.multidraw_eligible);
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.draw_count == 2 &&
               !cmd->state.fs2cs.tiny_blend_quad);
         dyn->cb.attachments[0].blend_enable = false;
         dyn->cb.attachments[0].write_mask = 0x7;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.draw_count == 3 &&
               !cmd->state.fs2cs.tiny_blend_quad);
         dyn->cb.attachments[0].write_mask = 0xf;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.draw_count = 0;

         for (unsigned closed = 0; closed < 2; ++closed) {
            memset(prev_cs, 0, sizeof(*prev_cs));
            list_inithead(&cmd->control_streams);
            list_addtail(&prev_cs->node, &cmd->control_streams);
            list_addtail(&vdm_cs->node, &cmd->control_streams);
            prev_cs->type = HK_CS_CDM;
            prev_cs->sync.kind = HK_SYNC_COMPUTE;
            prev_cs->stats.cmds = 1;
            cmd->current_cs.cs = closed ? NULL : prev_cs;

            /* Tiny blended Draw 0 + opaque Draw 1 keeps tiny_blend_quad=true;
             * trailing (!compute_follows) refuses at execute_pending. */
            dyn->cb.attachments[0].blend_enable = true;
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.tiny_blend_quad);
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 2 &&
                  cmd->state.fs2cs.tiny_blend_quad);
            cmd->state.fs2cs.compute_follows = false;
            CHECK(!hk_fs2cs_execute_pending(cmd));
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;

            /* Opaque Draw 0 + tiny blended Draw 1 defers without setting
             * tiny_blend_quad. */
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            dyn->cb.attachments[0].blend_enable = true;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 2 &&
                  !cmd->state.fs2cs.tiny_blend_quad);
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;

            /* Boundary MAX_COALESCED_BATCH - 1: Draw 1 refuses immediately when
             * Draw 0 set tiny_blend_quad (both blended -> opaque and blended ->
             * blended), while opaque -> blended defers normally. */
            prev_cs->stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH - 1;
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            dyn->cb.attachments[0].blend_enable = true;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 2 &&
                  !cmd->state.fs2cs.tiny_blend_quad);
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;

            dyn->cb.attachments[0].blend_enable = true;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.tiny_blend_quad);
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 1 &&
                  cmd->state.fs2cs.tiny_blend_quad);
            dyn->cb.attachments[0].blend_enable = true;
            CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;

            /* Boundary MAX_COALESCED_BATCH - 2: both orders fit 2 draws. */
            prev_cs->stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH - 2;
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            dyn->cb.attachments[0].blend_enable = true;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 2 &&
                  !cmd->state.fs2cs.tiny_blend_quad);
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;

            dyn->cb.attachments[0].blend_enable = true;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            dyn->cb.attachments[0].blend_enable = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
            CHECK(cmd->state.fs2cs.draw_count == 2 &&
                  cmd->state.fs2cs.tiny_blend_quad);
            cmd->state.fs2cs.pending = false;
            cmd->state.fs2cs.tiny_blend_quad = false;
            cmd->state.fs2cs.draw_count = 0;
         }

         /* Pending subrect clear refuses tiny blended Draw 0 (and guards Draw 1
          * if tiny_blend_quad is already set), while opaque Draw 0 + tiny
          * blended Draw 1 defers normally. */
         prev_cs->stats.cmds = 1;
         cmd->current_cs.cs = prev_cs;
         cmd->state.fs2cs.pending_clear = true;
         cmd->state.fs2cs.pending_clear_from_begin_rendering = false;
         cmd->state.fs2cs.pending_clear_x0 = 0;
         cmd->state.fs2cs.pending_clear_y0 = 0;
         cmd->state.fs2cs.pending_clear_x1 = 32;
         cmd->state.fs2cs.pending_clear_y1 = 32;
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         dyn->cb.attachments[0].blend_enable = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.draw_count == 2 &&
               !cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending_clear = false;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         /* Defensive draw_idx > 0 guard: deferred tiny blended Draw 0 refuses
          * Draw 1 if pending_clear is set. */
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending_clear = true;
         dyn->cb.attachments[0].blend_enable = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->state.fs2cs.pending_clear = false;
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         /* Non-adjacent open CDM refuses tiny blended Draw 0 (and Draw 1 when
          * tiny_blend_quad is already set), while opaque Draw 0 + tiny blended
          * Draw 1 defers normally. */
         struct hk_cs *mid_cs = calloc(1, sizeof(*mid_cs));
         CHECK(mid_cs != NULL);
         mid_cs->type = HK_CS_VDM;
         list_inithead(&cmd->control_streams);
         list_addtail(&prev_cs->node, &cmd->control_streams);
         list_addtail(&mid_cs->node, &cmd->control_streams);
         list_addtail(&vdm_cs->node, &cmd->control_streams);
         cmd->current_cs.cs = prev_cs;
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         dyn->cb.attachments[0].blend_enable = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.draw_count == 2 &&
               !cmd->state.fs2cs.tiny_blend_quad);
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;

         list_del(&mid_cs->node);
         dyn->cb.attachments[0].blend_enable = true;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         CHECK(cmd->state.fs2cs.tiny_blend_quad);
         list_add(&mid_cs->node, &prev_cs->node);
         dyn->cb.attachments[0].blend_enable = false;
         CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
         cmd->state.fs2cs.pending = false;
         cmd->state.fs2cs.tiny_blend_quad = false;
         cmd->state.fs2cs.draw_count = 0;
         list_del(&mid_cs->node);
         free(mid_cs);
         dyn->cb.attachments[0].blend_enable = true;
      }

      /* Attachment-hint headroom & AGX3D launch capacity checks for
       * hk_fs2cs_prev_mergeable_cdm() on chips where
       * agx_chip_uses_attachment_hints() is true (G17P, G18G). */
      const enum agx_chip att_hint_chips[] = {
         AGX_CHIP_G17P,
         AGX_CHIP_G18G,
      };
      for (unsigned c = 0; c < ARRAY_SIZE(att_hint_chips); ++c) {
         dev->dev.chip = att_hint_chips[c];
         CHECK(agx_chip_uses_attachment_hints(dev->dev.chip));
         const uint32_t saved_max_att = dev->dev.params.max_attachments;
         dev->dev.params.max_attachments = 2;

         memset(prev_cs, 0, sizeof(*prev_cs));
         list_inithead(&cmd->control_streams);
         list_addtail(&prev_cs->node, &cmd->control_streams);
         list_addtail(&vdm_cs->node, &cmd->control_streams);
         prev_cs->type = HK_CS_CDM;
         prev_cs->sync.kind = HK_SYNC_COMPUTE;
         prev_cs->stats.cmds = 1;
         cmd->current_cs.cs = NULL;

         prev_cs->compute_attachments.count = 2;
         prev_cs->compute_attachments.list[0] =
            (struct drm_asahi_attachment){.pointer = 0x1000, .size = 0x1000};
         prev_cs->compute_attachments.list[1] =
            (struct drm_asahi_attachment){.pointer = 0x3000, .size = 0x1000};

         /* Distinct color RT span exceeds att_limit -> refuses. */
         img->planes[0].addr = 0x5000;
         img->planes[0].layout.size_B = 0x1000;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));

         /* Matching existing color RT span fits within att_limit -> accepts. */
         img->planes[0].addr = 0x1000;
         CHECK(hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false) == prev_cs);

         /* Stencil span pushing distinct count over att_limit -> refuses. */
         struct hk_image *simg = calloc(1, sizeof(*simg));
         struct hk_image_view *siview = calloc(1, sizeof(*siview));
         CHECK(simg && siview);
         simg->vk.format = VK_FORMAT_S8_UINT;
         simg->planes[0].addr = 0x7000;
         simg->planes[0].layout.size_B = 0x1000;
         siview->vk.image = &simg->vk;
         render->stencil_att.iview = siview;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, true));
         simg->planes[0].addr = 0x3000;
         CHECK(hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, true) == prev_cs);
         render->stencil_att.iview = NULL;
         free(siview);
         free(simg);

         /* Unknown (addr == 0) RT reserves 1 slot against att_limit. */
         img->planes[0].addr = 0;
         img->planes[0].layout.size_B = 0;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         prev_cs->compute_attachments.count = 1;
         CHECK(hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false) == prev_cs);

         /* Overflowed attachment set refuses even when count < att_limit. */
         prev_cs->compute_attachments.overflowed = true;
         CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false));
         prev_cs->compute_attachments.overflowed = false;

         /* G18G launch budget boundary accounts for draw_count. */
         if (agx_chip_is_agx3d(dev->dev.chip)) {
            prev_cs->stats.cmds = HK_AGX3D_BATCH_LAUNCHES - 1;
            CHECK(hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 1, false) ==
                  prev_cs);
            CHECK(!hk_fs2cs_prev_mergeable_cdm(cmd, vdm_cs, 2, false));
         }

         prev_cs->compute_attachments.count = 0;
         dev->dev.params.max_attachments = saved_max_att;
      }

      cmd->current_cs.cs = NULL;
      free(prev_cs);
   }

   free(cmd->state.fs2cs.multidraw);
   free(iview);
   free(img);
   free(fs1);
   free(vs1);
   free(fs0);
   free(vs0);
   free(vdm_cs);
   free(cmd);
   free(dev);
   free(pdev);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_ds_untouched_predicates(void)
{
   /* Attachment-level checks: only LOAD/DONT_CARE/NONE + STORE/DONT_CARE/NONE
    * + RESOLVE_MODE_NONE leave an untouched aspect valid. */
   const VkAttachmentLoadOp ok_loads[] = {
      VK_ATTACHMENT_LOAD_OP_LOAD,
      VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      VK_ATTACHMENT_LOAD_OP_NONE,
   };
   const VkAttachmentStoreOp ok_stores[] = {
      VK_ATTACHMENT_STORE_OP_STORE,
      VK_ATTACHMENT_STORE_OP_DONT_CARE,
      VK_ATTACHMENT_STORE_OP_NONE,
   };
   for (unsigned l = 0; l < ARRAY_SIZE(ok_loads); ++l) {
      for (unsigned s = 0; s < ARRAY_SIZE(ok_stores); ++s) {
         CHECK(hk_fs2cs_ds_attachment_untouched_ok(ok_loads[l], ok_stores[s],
                                                   VK_RESOLVE_MODE_NONE));
         CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
            ok_loads[l], ok_stores[s], VK_RESOLVE_MODE_SAMPLE_ZERO_BIT));
         CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
            ok_loads[l], ok_stores[s], VK_RESOLVE_MODE_MIN_BIT));
      }
   }
   CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
      VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
      VK_RESOLVE_MODE_NONE));
   CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
      VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
      VK_RESOLVE_MODE_NONE));
   CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
      (VkAttachmentLoadOp)99, VK_ATTACHMENT_STORE_OP_STORE,
      VK_RESOLVE_MODE_NONE));
   CHECK(!hk_fs2cs_ds_attachment_untouched_ok(
      VK_ATTACHMENT_LOAD_OP_LOAD, (VkAttachmentStoreOp)99,
      VK_RESOLVE_MODE_NONE));

   /* Layout feedback-loop checks for depth/stencil attachments. */
   const VkImageLayout ok_ds_layouts[] = {
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_GENERAL,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ok_ds_layouts); ++i) {
      CHECK(hk_fs2cs_ds_layout_ok(ok_ds_layouts[i],
                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
                                  false, 0, VK_IMAGE_ASPECT_DEPTH_BIT));
      CHECK(!hk_fs2cs_ds_layout_ok(ok_ds_layouts[i],
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   true, 0, VK_IMAGE_ASPECT_DEPTH_BIT));
   }
   CHECK(!hk_fs2cs_ds_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, false, 0,
      VK_IMAGE_ASPECT_DEPTH_BIT));
   CHECK(!hk_fs2cs_ds_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, false, 0,
      VK_IMAGE_ASPECT_STENCIL_BIT));
   /* GENERAL + dynamic feedback loop refuses matching aspect with loop usage. */
   CHECK(!hk_fs2cs_ds_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
      false, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_DEPTH_BIT));
   CHECK(hk_fs2cs_ds_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
      false, VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_ASPECT_DEPTH_BIT));
   CHECK(hk_fs2cs_ds_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      false, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_DEPTH_BIT));

   /* Dynamic state checks. */
   struct vk_dynamic_graphics_state dyn = {0};
   dyn.rs.cull_mode = VK_CULL_MODE_NONE;

   /* Neither depth nor stencil active: always untouched regardless of DS state. */
   dyn.ds.depth.test_enable = true;
   dyn.ds.depth.write_enable = true;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_NEVER;
   dyn.ds.depth.bounds_test.enable = true;
   dyn.ds.depth.bounds_test.min = 0.2f;
   dyn.ds.depth.bounds_test.max = 0.8f;
   dyn.ds.stencil.test_enable = true;
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_NEVER;
   dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   dyn.ds.stencil.front.write_mask = 0xff;
   dyn.ds.stencil.back = dyn.ds.stencil.front;
   CHECK(hk_fs2cs_ds_state_untouched(false, false, &dyn));

   /* Active depth: test disabled allows write_enable/compare_op (Vulkan 1.4). */
   memset(&dyn, 0, sizeof(dyn));
   dyn.ds.depth.test_enable = false;
   dyn.ds.depth.write_enable = true;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_LESS;
   CHECK(hk_fs2cs_ds_state_untouched(true, false, &dyn));
   /* Stencil state is ignored when only depth is bound. */
   dyn.ds.stencil.test_enable = true;
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_NEVER;
   dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   dyn.ds.stencil.front.write_mask = 0xff;
   CHECK(hk_fs2cs_ds_state_untouched(true, false, &dyn));

   /* Active depth with test enabled: only ALWAYS + !write is untouched. */
   memset(&dyn, 0, sizeof(dyn));
   dyn.ds.depth.test_enable = true;
   dyn.ds.depth.write_enable = false;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
   CHECK(hk_fs2cs_ds_state_untouched(true, false, &dyn));

   dyn.ds.depth.write_enable = true;
   CHECK(!hk_fs2cs_ds_state_untouched(true, false, &dyn));

   dyn.ds.depth.write_enable = false;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_LESS;
   CHECK(!hk_fs2cs_ds_state_untouched(true, false, &dyn));
   dyn.ds.depth.compare_op = VK_COMPARE_OP_NEVER;
   CHECK(!hk_fs2cs_ds_state_untouched(true, false, &dyn));

   /* Depth bounds test: [0, 1] is inactive; narrower range is active. */
   memset(&dyn, 0, sizeof(dyn));
   dyn.ds.depth.bounds_test.enable = true;
   dyn.ds.depth.bounds_test.min = 0.0f;
   dyn.ds.depth.bounds_test.max = 1.0f;
   CHECK(hk_fs2cs_ds_state_untouched(true, false, &dyn));
   dyn.ds.depth.bounds_test.min = 0.1f;
   CHECK(!hk_fs2cs_ds_state_untouched(true, false, &dyn));

   /* Active stencil: test disabled, or ALWAYS + KEEP / zero 8-bit writeMask. */
   memset(&dyn, 0, sizeof(dyn));
   CHECK(hk_fs2cs_ds_state_untouched(false, true, &dyn));
   dyn.ds.stencil.test_enable = true;
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_KEEP;
   dyn.ds.stencil.front.op.fail = VK_STENCIL_OP_REPLACE;
   dyn.ds.stencil.front.op.depth_fail = VK_STENCIL_OP_REPLACE;
   dyn.ds.stencil.front.write_mask = 0xff;
   dyn.ds.stencil.back = dyn.ds.stencil.front;
   CHECK(hk_fs2cs_ds_state_untouched(false, true, &dyn));

   /* Non-KEEP pass op with zero write mask does not write. */
   dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
   dyn.ds.stencil.front.write_mask = 0;
   CHECK(hk_fs2cs_ds_state_untouched(false, true, &dyn));
   dyn.ds.stencil.front.write_mask = 0x01;
   CHECK(!hk_fs2cs_ds_state_untouched(false, true, &dyn));

   /* Non-ALWAYS compare op rejects/reads even with write_mask == 0. */
   dyn.ds.stencil.front.write_mask = 0;
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_NEVER;
   CHECK(!hk_fs2cs_ds_state_untouched(false, true, &dyn));
   dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
   CHECK(!hk_fs2cs_ds_state_untouched(false, true, &dyn));

   /* Culled faces do not execute stencil ops. */
   dyn.rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   CHECK(hk_fs2cs_ds_state_untouched(false, true, &dyn));
   dyn.rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   CHECK(!hk_fs2cs_ds_state_untouched(false, true, &dyn));

   /* Both faces culled: no fragments reach depth/stencil tests, except
    * non-identity depth bounds which Borealis VDM still rejects. */
   dyn.rs.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
   dyn.ds.depth.test_enable = true;
   dyn.ds.depth.write_enable = true;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_LESS;
   CHECK(hk_fs2cs_ds_state_untouched(true, true, &dyn));
   dyn.ds.depth.bounds_test.enable = true;
   dyn.ds.depth.bounds_test.min = 0.2f;
   dyn.ds.depth.bounds_test.max = 0.8f;
   CHECK(!hk_fs2cs_ds_state_untouched(true, true, &dyn));
   CHECK(hk_fs2cs_ds_state_untouched(false, true, &dyn));

   /* Combined Z+S active: both must be untouched. */
   memset(&dyn, 0, sizeof(dyn));
   CHECK(hk_fs2cs_ds_state_untouched(true, true, &dyn));
   dyn.ds.depth.test_enable = true;
   dyn.ds.depth.compare_op = VK_COMPARE_OP_LESS;
   CHECK(!hk_fs2cs_ds_state_untouched(true, true, &dyn));
}

static void
check_ds_footprint_pruning_and_reuse(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *open_cs = calloc(1, sizeof(*open_cs));
   struct hk_cs *vdm = calloc(1, sizeof(*vdm));
   CHECK(dev && cmd && open_cs && vdm);

   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, NULL);
   hk_sync_reset(cmd);

   const int img_c0 = 0, img_c1 = 0, img_ds = 0;
   const VkRect2D area = {.extent = {128, 128}};

   /* Pass 1 on open_cs recorded color c0 plus an untouched ds footprint. */
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans_ex(cmd, &img_c0, 0, 0, 1, 128, 128, area,
                                      false, false, true, true, true, false,
                                      0x10000000ull, 0x10100000ull, 0, 0, 0, 0);
   hk_sync_pass_footprint_va_spans_ex(cmd, &img_ds, 0, 0, 1, 128, 128, area,
                                      false, true, true, true, true, true,
                                      0x20000000ull, 0x20100000ull, 0, 0, 0, 0);
   CHECK(cmd->sync.pass_fp_count == 2);
   CHECK(!cmd->sync.pass_fp[0].is_zs);
   CHECK(cmd->sync.pass_fp[1].is_zs);

   /* Pruning drops only is_zs and preserves color entry + pass_fp_exact. */
   hk_sync_pass_prune_zs_footprints(cmd);
   CHECK(cmd->sync.pass_fp_count == 1);
   CHECK(cmd->sync.pass_fp[0].image == &img_c0);
   CHECK(!cmd->sync.pass_fp[0].is_zs);
   CHECK(cmd->sync.pass_fp_exact);

   open_cs->type = HK_CS_CDM;
   list_addtail(&open_cs->node, &cmd->control_streams);
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, open_cs, &cmd->current_cs.cs, true);
   cmd->sync.kind_override = 0;
   open_cs->stats.cmds = 1;
   cmd->current_cs.cs = open_cs;
   cmd->sync.pass_tile_first = open_cs;
   cmd->sync.pass_tile_last = open_cs;
   hk_sync_end_rendering(cmd, false);

   /* Verify only img_c0 was committed to sync_pass_records. */
   CHECK(util_dynarray_num_elements(&cmd->sync_pass_records,
                                    struct hk_sync_pass_record) == 1);

   /* Pass 2 writes disjoint color c1 with untouched ds: skipping is_zs keeps
    * reuse exact and avoids false overlap. */
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans_ex(cmd, &img_c1, 0, 0, 1, 128, 128, area,
                                      false, false, true, true, true, false,
                                      0x30000000ull, 0x30100000ull, 0, 0, 0, 0);
   hk_sync_pass_footprint_va_spans_ex(cmd, &img_ds, 0, 0, 1, 128, 128, area,
                                      false, true, true, true, true, true,
                                      0x20000000ull, 0x20100000ull, 0, 0, 0, 0);
   hk_sync_pass_footprints_done(cmd);
   vdm->type = HK_CS_VDM;
   list_addtail(&vdm->node, &cmd->control_streams);
   cmd->current_cs.gfx = vdm;
   hk_sync_stream_created(cmd, vdm, &cmd->current_cs.gfx, false);

   bool overlaps = true;
   CHECK(hk_sync_can_reuse_fs2cs_cs_bloom(cmd, vdm, open_cs, 0, 0, &overlaps));
   CHECK(!overlaps);

   /* Inexact depth/stencil flips pass_fp_exact=false; pruning must NOT restore it. */
   hk_sync_pass_footprint_inexact(cmd);
   CHECK(!cmd->sync.pass_fp_exact);
   hk_sync_pass_prune_zs_footprints(cmd);
   CHECK(cmd->sync.pass_fp_count == 1);
   CHECK(!cmd->sync.pass_fp_exact);

   util_dynarray_fini(&cmd->sync_pass_records);
   free(vdm);
   free(open_cs);
   free(cmd);
   free(dev);
}

static bool
ssa_addr_const_offset(nir_def *addr, uint64_t *off_out, unsigned depth)
{
   if (!addr || depth == 0)
      return false;
   nir_instr *instr = nir_def_instr(addr);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_mov)
      return ssa_addr_const_offset(alu->src[0].src.ssa, off_out, depth - 1);
   if (alu->op == nir_op_iadd) {
      for (unsigned s = 0; s < 2; ++s) {
         if (nir_src_is_const(alu->src[s].src)) {
            *off_out = nir_src_as_uint(alu->src[s].src);
            return true;
         }
      }
   }
   return false;
}

static bool
ssa_depends_on_fs2cs_param(nir_def *def, uint64_t param_off, unsigned depth)
{
   if (!def || depth == 0)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_global_constant ||
          intr->intrinsic == nir_intrinsic_load_global) {
         uint64_t base_off = 0;
         if (ssa_addr_const_offset(intr->src[0].ssa, &base_off, 4)) {
            const uint64_t bytes =
               ((uint64_t)intr->def.num_components * intr->def.bit_size) / 8u;
            if (param_off >= base_off && param_off < base_off + bytes)
               return true;
         }
      }
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nsrc; ++s) {
         if (ssa_depends_on_fs2cs_param(alu->src[s].src.ssa, param_off,
                                        depth - 1))
            return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(psrc, phi) {
         if (ssa_depends_on_fs2cs_param(psrc->src.ssa, param_off, depth - 1))
            return true;
      }
      return false;
   }
   return false;
}

static bool
ssa_is_bcsel_selecting_param(nir_def *def, uint64_t param_off, unsigned depth)
{
   if (!def || depth == 0)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_bcsel) {
      return ssa_depends_on_fs2cs_param(alu->src[1].src.ssa, param_off, 16) ||
             ssa_depends_on_fs2cs_param(alu->src[2].src.ssa, param_off, 16);
   }
   if (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
       alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
      const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nsrc; ++s) {
         if (ssa_is_bcsel_selecting_param(alu->src[s].src.ssa, param_off,
                                          depth - 1))
            return true;
      }
   }
   return false;
}

static bool
fast_branch_scalar_store_preserves_fail_pixels(nir_function_impl *impl)
{
   const uint64_t clear_col_off = offsetof(struct hk_fs2cs_params, clear_color);
   const uint64_t clear_mask_off =
      offsetof(struct hk_fs2cs_params, load_clear_mask);

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *top_if = nir_cf_node_as_if(node);
      unsigned checked_stores = 0;
      foreach_list_typed(nir_cf_node, tnode, node, &top_if->then_list) {
         nir_foreach_block_in_cf_node(blk, tnode) {
            nir_foreach_instr(instr, blk) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               /* Store value must come from a bcsel selecting clear_color. */
               if (!ssa_is_bcsel_selecting_param(intr->src[3].ssa,
                                                 clear_col_off, 8))
                  return false;
               /* An enclosing if inside the fast branch must guard the store
                * with load_clear_mask (so LOAD_OP_LOAD skips failing pixels
                * while LOAD_OP_CLEAR writes clear_color). */
               bool guard_uses_clear_mask = false;
               for (nir_cf_node *p = blk->cf_node.parent;
                    p && p != &top_if->cf_node; p = p->parent) {
                  if (p->type == nir_cf_node_if &&
                      ssa_depends_on_fs2cs_param(
                         nir_cf_node_as_if(p)->condition.ssa, clear_mask_off,
                         16)) {
                     guard_uses_clear_mask = true;
                     break;
                  }
               }
               if (!guard_uses_clear_mask)
                  return false;
               checked_stores++;
            }
         }
      }
      return checked_stores >= 1;
   }
   return false;
}

static void
check_ro_stencil_nir_and_r8g8_block_store(void)
{
   /* 1. Read-only stencil predicate & dynamic-state packing matrix. */
   {
      struct vk_dynamic_graphics_state dyn = {0};
      bool uses_s = false;
      dyn.rs.cull_mode = VK_CULL_MODE_NONE;
      dyn.ds.stencil.test_enable = true;
      dyn.ds.stencil.front.op.fail = VK_STENCIL_OP_KEEP;
      dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_KEEP;
      dyn.ds.stencil.front.op.depth_fail = VK_STENCIL_OP_KEEP;
      dyn.ds.stencil.front.compare_mask = 0xff;
      dyn.ds.stencil.front.write_mask = 0xff;
      dyn.ds.stencil.front.reference = 0x5a;
      dyn.ds.stencil.back = dyn.ds.stencil.front;

      for (unsigned op = VK_COMPARE_OP_NEVER; op <= VK_COMPARE_OP_ALWAYS; ++op) {
         dyn.ds.stencil.front.op.compare = (VkCompareOp)op;
         dyn.ds.stencil.back.op.compare = (VkCompareOp)op;
         CHECK(hk_fs2cs_ds_state_ok(false, true, &dyn, &uses_s));
         CHECK(uses_s == (op != VK_COMPARE_OP_ALWAYS));
         const uint32_t packed =
            hk_fs2cs_pack_stencil_face(&dyn.ds.stencil.front);
         CHECK((packed & 0x7u) == op);
         CHECK(((packed >> 8) & 0xffu) == 0xffu);
         CHECK(((packed >> 16) & 0xffu) == 0x5au);
      }

      /* Compare mask masks reference cleanly on CPU packing. */
      dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
      dyn.ds.stencil.front.compare_mask = 0x0fu;
      dyn.ds.stencil.front.reference = 0x5au;
      const uint32_t pm = hk_fs2cs_pack_stencil_face(&dyn.ds.stencil.front);
      CHECK((pm & 0x7u) == VK_COMPARE_OP_EQUAL);
      CHECK(((pm >> 8) & 0xffu) == 0x0fu);
      CHECK(((pm >> 16) & 0xffu) == 0x0au);

      /* Non-KEEP ops with write_mask == 0 are strictly read-only. */
      dyn.ds.stencil.front.op.pass = VK_STENCIL_OP_REPLACE;
      dyn.ds.stencil.front.op.fail = VK_STENCIL_OP_INVERT;
      dyn.ds.stencil.front.write_mask = 0u;
      CHECK(hk_fs2cs_ds_state_ok(false, true, &dyn, &uses_s));
      CHECK(uses_s);

      /* Non-KEEP with non-zero write_mask refuses unless culled. */
      dyn.ds.stencil.front.write_mask = 0x01u;
      CHECK(!hk_fs2cs_ds_state_ok(false, true, &dyn, &uses_s));
      dyn.rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
      dyn.ds.stencil.back.op.compare = VK_COMPARE_OP_NOT_EQUAL;
      dyn.ds.stencil.back.op.pass = VK_STENCIL_OP_KEEP;
      dyn.ds.stencil.back.op.fail = VK_STENCIL_OP_KEEP;
      CHECK(hk_fs2cs_ds_state_ok(false, true, &dyn, &uses_s));
      CHECK(uses_s);

      /* Both faces culled -> untouched (uses_stencil = false). */
      dyn.rs.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
      CHECK(hk_fs2cs_ds_state_ok(false, true, &dyn, &uses_s));
      CHECK(!uses_s);

      /* Active depth test with read-only stencil must refuse. */
      dyn.rs.cull_mode = VK_CULL_MODE_NONE;
      dyn.ds.stencil.front.write_mask = 0;
      dyn.ds.depth.test_enable = true;
      dyn.ds.depth.compare_op = VK_COMPARE_OP_LESS;
      CHECK(!hk_fs2cs_ds_state_ok(true, true, &dyn, &uses_s));
   }

   /* 2. R8G8_* AGX3B compressed block-store mapping & layout. */
   {
      CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_UNORM) ==
            HK_FS2CS_BLOCK_U8NORM_2);
      CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SNORM) ==
            HK_FS2CS_BLOCK_S8NORM_2);
      CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SRGB) ==
            HK_FS2CS_BLOCK_SRGBA8_2);
      CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_UINT) ==
            HK_FS2CS_BLOCK_I8_2);
      CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_SINT) ==
            HK_FS2CS_BLOCK_I8_2);
      CHECK(hk_fs2cs_block_fmt_stride_B(HK_FS2CS_BLOCK_U8NORM_2) == 4);
      CHECK(hk_fs2cs_block_fmt_stride_B(HK_FS2CS_BLOCK_S8NORM_2) == 4);
      CHECK(hk_fs2cs_block_fmt_stride_B(HK_FS2CS_BLOCK_SRGBA8_2) == 4);
      CHECK(hk_fs2cs_block_fmt_stride_B(HK_FS2CS_BLOCK_I8_2) == 4);

      struct hk_fs2cs_key lk = {
         .rt_count = 2,
         .block_fmt = HK_FS2CS_BLOCK_U8NORM_2,
         .block_fmt1 = HK_FS2CS_BLOCK_U8NORM_2,
      };
      uint8_t offs[2] = {0};
      uint8_t stride = 0;
      CHECK(hk_fs2cs_block_layout(&lk, offs, &stride));
      CHECK(offs[0] == 0 && offs[1] == 4 && stride == 8);
   }

   /* 3. NIR generation, indexed-read lowering, canonical key sensitivity, and
    * full AGX3B compilation (occupancy & zero spills) for R8G8_UNORM +
    * read-only stencil (Roblox i=5 CLEAR & i=6 LOAD shapes), scalar PBE,
    * AGX2 raw_tex_desc, 2-tri strip, and multi_tri. */
   {
      nir_shader *vs = make_fullscreen_vs();
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      const struct agx_robustness vbo_rs = {0};

      /* Non-stencil vs stencil canonical keys differ cleanly, while non-stencil
       * keeps exact zero stencil loads. */
      struct hk_fs2cs_key k_no_s = {
         .vs_id = 3100,
         .fs_id = 3200,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 4,
         .block_fmt = HK_FS2CS_BLOCK_U8NORM_2,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      struct hk_fs2cs_key k_s = k_no_s;
      k_s.stencil_test = 1;
      uint8_t cb0[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t cb1[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      const size_t n0 = hk_fs2cs_pack_canonical_key(&k_no_s, cb0, sizeof(cb0));
      const size_t n1 = hk_fs2cs_pack_canonical_key(&k_s, cb1, sizeof(cb1));
      CHECK(n0 > 0 && n0 == n1 && memcmp(cb0, cb1, n0) != 0);

      const struct {
         enum hk_fs2cs_block_fmt bfmt;
         bool needs_dst;
         bool raw_tex;
         uint8_t num_verts;
         uint8_t topo;
         bool compile_agx3b;
      } shapes[] = {
         /* Roblox i=5: compressed R8G8_UNORM LOAD_OP_CLEAR + stencil */
         {HK_FS2CS_BLOCK_U8NORM_2, false, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         /* Roblox i=6: compressed R8G8_UNORM LOAD_OP_LOAD + stencil */
         {HK_FS2CS_BLOCK_U8NORM_2, true, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         /* Other R8G8_* formats with stencil */
         {HK_FS2CS_BLOCK_S8NORM_2, false, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         {HK_FS2CS_BLOCK_SRGBA8_2, false, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         {HK_FS2CS_BLOCK_I8_2, false, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         /* RGBA8 compressed block-store + stencil (LOAD) */
         {HK_FS2CS_BLOCK_U8NORM_4, true, false, 3, HK_FS2CS_TOPO_TRI_LIST, true},
         /* Scalar PBE AGX3 (M5/G18G) + stencil (no dst read, and blended) */
         {HK_FS2CS_BLOCK_NONE, false, false, 3, HK_FS2CS_TOPO_TRI_LIST, false},
         {HK_FS2CS_BLOCK_NONE, true, false, 3, HK_FS2CS_TOPO_TRI_LIST, false},
         /* 2-tri strip + stencil (fast & slow paths) */
         {HK_FS2CS_BLOCK_NONE, false, false, 4, HK_FS2CS_TOPO_TRI_STRIP, false},
         /* multi_tri + stencil (block-store & scalar) */
         {HK_FS2CS_BLOCK_U8NORM_2, true, false, HK_FS2CS_NUM_VERTS_MULTI_TRI,
          HK_FS2CS_TOPO_TRI_LIST, true},
         {HK_FS2CS_BLOCK_NONE, false, false, HK_FS2CS_NUM_VERTS_MULTI_TRI,
          HK_FS2CS_TOPO_TRI_LIST, false},
         /* AGX2 raw_tex_desc + stencil */
         {HK_FS2CS_BLOCK_NONE, false, true, 3, HK_FS2CS_TOPO_TRI_LIST, false},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
         struct hk_fs2cs_key key = {
            .vs_id = 3300 + i,
            .fs_id = 3400 + i,
            .num_verts = shapes[i].num_verts,
            .topology = shapes[i].topo,
            .needs_dst_read = shapes[i].needs_dst ? 1 : 0,
            .raw_tex_desc = shapes[i].raw_tex ? 1 : 0,
            .rt_count = 1,
            .pbe_set = 4,
            .block_fmt = (uint8_t)shapes[i].bfmt,
            .stencil_test = 1,
            .rts = {make_rt_key(shapes[i].bfmt == HK_FS2CS_BLOCK_I8_2
                                   ? HK_FS2CS_RT_UINT
                                   : HK_FS2CS_RT_FLOAT,
                                0)},
         };
         bool uses_txd = true;
         nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
         CHECK(cs != NULL);
         if (shapes[i].num_verts != HK_FS2CS_NUM_VERTS_MULTI_TRI)
            CHECK(!uses_txd);
         CHECK(cs->info.num_textures >= 1);

         /* Verify stencil bindless_image_load targets slot 4 at exact ABI off,
          * and verify dst-read presence for LOAD vs absence for CLEAR in
          * compressed 32x32 block-store (fail-pixel preservation). */
         const unsigned want_s_off =
            shapes[i].raw_tex
               ? (unsigned)offsetof(struct hk_fs2cs_desc_table,
                                    tex[HK_FS2CS_STENCIL_TEX_SLOT])
               : HK_FS2CS_TEX_DESC_OFF(HK_FS2CS_STENCIL_TEX_SLOT);
         const unsigned want_dst0_off =
            shapes[i].raw_tex
               ? (unsigned)offsetof(struct hk_fs2cs_desc_table, tex[0])
               : HK_FS2CS_TEX_DESC_OFF(0);
         unsigned seen_stencil_loads = 0;
         unsigned seen_dst0_loads = 0;
         nir_function_impl *impl = nir_shader_get_entrypoint(cs);
         nir_foreach_block(blk, impl) {
            nir_foreach_instr(instr, blk) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_load)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               CHECK(h->intrinsic == nir_intrinsic_bindless_image_agx);
               const unsigned off = nir_src_as_uint(h->src[0]);
               if (off == want_s_off)
                  seen_stencil_loads++;
               if (off == want_dst0_off)
                  seen_dst0_loads++;
            }
         }
         CHECK(seen_stencil_loads >= 1);
         if (shapes[i].bfmt != HK_FS2CS_BLOCK_NONE) {
            if (shapes[i].needs_dst)
               CHECK(seen_dst0_loads >= 1);
            else
               CHECK(seen_dst0_loads == 0);
         }

         /* Verify uncompressed scalar PBE fast branch selects clear_color via
          * bcsel on the bindless_image_store value AND guards that store with
          * load_clear_mask when stencil_test=1 (preserving prior pixels on
          * LOAD_OP_LOAD and writing clear_color on LOAD_OP_CLEAR), and verify
          * by contrast that the same shader with stencil_test=0 (fast_covered
          * = true) does NOT match this check. */
         if (shapes[i].bfmt == HK_FS2CS_BLOCK_NONE &&
             shapes[i].num_verts == 3 && !shapes[i].needs_dst &&
             !shapes[i].raw_tex) {
            CHECK(fast_branch_scalar_store_preserves_fail_pixels(impl));

            struct hk_fs2cs_key k_fast = key;
            k_fast.stencil_test = 0;
            bool fast_txd = true;
            nir_shader *cs_fast =
               hk_nir_build_fs2cs(vs, fs, &k_fast, vbo_rs, &fast_txd);
            CHECK(cs_fast != NULL);
            CHECK(!fast_branch_scalar_store_preserves_fail_pixels(
               nir_shader_get_entrypoint(cs_fast)));
            ralloc_free(cs_fast);
         }

         if (!shapes[i].raw_tex) {
            nir_shader *clone = nir_shader_clone(NULL, cs);
            CHECK(agx_nir_lower_g17g_indexed_reads(clone));
            ralloc_free(clone);
         }

         /* Compile ALL shapes through the backend:
          * - G17P (AGX3B) for compressed 32x32 block-store shapes
          * - G17C (AGX3C / M5) for scalar PBE + 2-tri strip + multi_tri shapes
          * - G13G (AGX2) for raw_tex_desc shape */
         {
            const enum agx_chip chip = shapes[i].compile_agx3b ? AGX_CHIP_G17P
                                     : shapes[i].raw_tex       ? AGX_CHIP_G13G
                                                               : AGX_CHIP_G17C;
            agx_nir_lower_texture(cs);
            if (chip == AGX_CHIP_G17P) {
               CHECK(agx_nir_lower_g17p_indexed_samplers(cs, true));
            } else if (chip == AGX_CHIP_G17C) {
               CHECK(agx_nir_lower_g17g_indexed_reads(cs));
            }
            nir_builder rb = nir_builder_create(impl);
            nir_foreach_block(blk, impl) {
               nir_foreach_instr_safe(instr, blk) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_root_agx) {
                     rb.cursor = nir_before_instr(instr);
                     nir_def_replace(&intr->def,
                                     nir_load_preamble(&rb, 1, 64, .base = 8));
                  } else if (intr->intrinsic ==
                             nir_intrinsic_load_descriptor_set_agx) {
                     rb.cursor = nir_before_instr(instr);
                     const unsigned base = 16 + 4 * nir_intrinsic_desc_set(intr);
                     nir_def_replace(&intr->def,
                                     nir_load_preamble(&rb, 1, 64, .base = base));
                  } else if (chip != AGX_CHIP_G13G &&
                             intr->intrinsic == nir_intrinsic_bindless_image_agx &&
                             nir_src_is_const(intr->src[0])) {
                     rb.cursor = nir_before_instr(instr);
                     const unsigned rec =
                        nir_src_as_uint(intr->src[0]) /
                        sizeof(struct hk_native_pbe_descriptor);
                     nir_src_rewrite(&intr->src[0], nir_imm_int(&rb, rec));
                  }
               }
            }
            if (chip == AGX_CHIP_G17P)
               agx_preprocess_nir_native(cs, chip);
            else if (chip == AGX_CHIP_G17C)
               agx_preprocess_nir_m5_chip(cs, chip);
            else
               agx_preprocess_nir(cs);

            struct agx_shader_key akey = {0};
            akey.dev.chip = chip;
            akey.dev.encoding = agx_chip_isa_encoding(chip);
            akey.reserved_preamble = 64;
            if (chip != AGX_CHIP_G13G) {
               akey.g17p_native_uniforms = true;
               akey.agx3_native_cprog = true;
               akey.agx3_cprog_require_qualified = true;
               akey.agx3_cprog_max_spill_B = 16384u;
               akey.agx3_cprog_max_local_B = 32768u;
               akey.agx3_cprog_reject_tex_state = true;
            }
            struct agx_shader_part part = {0};
            if (!agx_compile_shader_nir(cs, &akey, &part)) {
               fprintf(stderr, "ro-stencil compile fail i=%u chip=%d: %s\n", i,
                       (int)chip, agx_last_compile_refusal());
               CHECK(false);
            }
            CHECK(part.binary != NULL && part.info.binary_size > 16);
            CHECK(part.info.stats.spills == 0 && part.info.stats.fills == 0);
            if (chip == AGX_CHIP_G17P) {
               CHECK(part.info.imageblock_stride == 4);
               CHECK(hk_fs2cs_block_store_cs_ok(part.info.nr_gprs,
                                                part.info.scratch_size,
                                                part.info.stats.spills,
                                                part.info.stats.fills));
            }
            printf("ro-stencil shape[%u] (chip=%d): nr_gprs=%u spills=%u fills=%u scratch=%u bin=%uB\n",
                   i, (int)chip, part.info.nr_gprs, part.info.stats.spills,
                   part.info.stats.fills, part.info.scratch_size,
                   part.info.binary_size);
            free(part.binary);
         }
         ralloc_free(cs);
      }

      ralloc_free(fs);
      ralloc_free(vs);
   }

   /* 4. Stencil texture descriptor packing: standalone S8_UINT (including
    * compressed tail mip) + split D32_SFLOAT_S8_UINT / D16_UNORM_S8_UINT with
    * combined DEPTH|STENCIL views must target physical plane 1 (S8_UINT). */
   {
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_image *s8_img = calloc(1, sizeof(*s8_img));
      struct hk_image *ds_img = calloc(1, sizeof(*ds_img));
      struct hk_image_view *s8_view = calloc(1, sizeof(*s8_view));
      struct hk_image_view *ds_view = calloc(1, sizeof(*ds_view));
      CHECK(dev && s8_img && ds_img && s8_view && ds_view);

      s8_img->vk.image_type = VK_IMAGE_TYPE_2D;
      s8_img->vk.format = VK_FORMAT_S8_UINT;
      s8_img->vk.extent = (VkExtent3D){256, 256, 1};
      s8_img->vk.mip_levels = 9;
      s8_img->vk.array_layers = 1;
      s8_img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      s8_img->vk.aspects = VK_IMAGE_ASPECT_STENCIL_BIT;
      s8_img->plane_count = 1;
      s8_img->planes[0].addr = 0x20000000ull;
      s8_img->planes[0].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 256,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 9,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_S8_UINT,
         .renderable = true,
      };
      ail_make_miptree(&s8_img->planes[0].layout);
      s8_view->vk.image = &s8_img->vk;
      s8_view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      s8_view->vk.format = VK_FORMAT_S8_UINT;
      s8_view->vk.view_format = VK_FORMAT_S8_UINT;
      s8_view->vk.aspects = VK_IMAGE_ASPECT_STENCIL_BIT;
      s8_view->vk.level_count = 1;
      s8_view->vk.layer_count = 1;
      s8_view->vk.swizzle = (VkComponentMapping){
         VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
         VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
      };
      s8_view->plane_count = 1;
      s8_view->planes[0].image_plane = 0;

      /* Combined D32_SFLOAT_S8_UINT view: view->planes[0].image_plane == 0
       * (depth), while stencil physically lives in image->planes[1]. */
      ds_img->vk.image_type = VK_IMAGE_TYPE_2D;
      ds_img->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_img->vk.extent = (VkExtent3D){256, 256, 1};
      ds_img->vk.mip_levels = 1;
      ds_img->vk.array_layers = 1;
      ds_img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      ds_img->vk.aspects =
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      ds_img->plane_count = 2;
      ds_img->planes[0].addr = 0x30000000ull;
      ds_img->planes[0].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 256,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_Z32_FLOAT,
         .renderable = true,
      };
      ail_make_miptree(&ds_img->planes[0].layout);
      ds_img->planes[1].addr = 0x40000000ull;
      ds_img->planes[1].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 256,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_S8_UINT,
         .renderable = true,
      };
      ail_make_miptree(&ds_img->planes[1].layout);
      ds_view->vk.image = &ds_img->vk;
      ds_view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      ds_view->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_view->vk.view_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_view->vk.aspects =
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      ds_view->vk.level_count = 1;
      ds_view->vk.layer_count = 1;
      /* Non-identity user swizzle must be ignored by FS2CS stencil packing. */
      ds_view->vk.swizzle = (VkComponentMapping){
         VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE,
         VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
      };
      ds_view->plane_count = 1;
      ds_view->planes[0].image_plane = 0;

      /* On G17P (AGX3B), verify compressed S8_UINT keeps compressed=true even
       * on tail mip (matching ZLS / sampled layout) and combined D32S8 selects
       * plane 1's address (0x40000000) rather than plane 0's (0x30000000). */
      dev->dev.chip = AGX_CHIP_G17P;
      s8_view->vk.base_mip_level = 5;
      struct hk_native_texture_descriptor tex = {0};
      struct AGX_TEXTURE_GEN9 dec9 = {0};
      CHECK(hk_image_view_pack_fs2cs_stencil_tex(dev, s8_view, &tex));
      CHECK(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)tex.opaque, &dec9));
      CHECK(dec9.address == 0x20000000ull);
      CHECK(dec9.first_level == 5 && dec9.last_level == 5);
      CHECK(dec9.compressed && dec9.acceleration_buffer != 0);

      memset(&tex, 0, sizeof(tex));
      memset(&dec9, 0, sizeof(dec9));
      CHECK(hk_image_view_pack_fs2cs_stencil_tex(dev, ds_view, &tex));
      CHECK(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)tex.opaque, &dec9));
      CHECK(dec9.address == 0x40000000ull);
      CHECK(dec9.compressed && dec9.acceleration_buffer != 0);

      /* Also verify AGX2 packing targets plane 1 on combined D32S8 view. */
      dev->dev.chip = AGX_CHIP_G13G;
      memset(&tex, 0, sizeof(tex));
      struct AGX_TEXTURE dec8 = {0};
      CHECK(hk_image_view_pack_fs2cs_stencil_tex(dev, ds_view, &tex));
      CHECK(AGX_TEXTURE_unpack(NULL, (const uint8_t *)tex.opaque, &dec8));
      CHECK(dec8.address == 0x40000000ull);
      CHECK(dec8.compressed && dec8.acceleration_buffer != 0);

      free(ds_view);
      free(s8_view);
      free(ds_img);
      free(s8_img);
      free(dev);
   }

   /* 5. Sync footprint pruning & coalescing RAW guard for read-only stencil. */
   {
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *vdm_s = calloc(1, sizeof(*vdm_s));
      struct hk_cs *open_cs = calloc(1, sizeof(*open_cs));
      struct hk_cs *vdm_cur = calloc(1, sizeof(*vdm_cur));
      CHECK(dev && cmd && vdm_s && open_cs && vdm_cur);

      dev->dev.chip = AGX_CHIP_G17P;
      dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd->control_streams);
      util_dynarray_init(&cmd->sync_pass_records, NULL);
      hk_sync_reset(cmd);

      const int img_c0 = 0, img_c1 = 0, img_ds = 0;
      const VkRect2D area = {.extent = {128, 128}};

      /* Pass 0 (VDM): writes stencil plane of img_ds (VA 0x40000000). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans_aspect(
         cmd, &img_ds, 0, 0, 1, 128, 128, area, false, false, true, true, true,
         true, true, 0x40000000ull, 0x40100000ull, 0, 0, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      vdm_s->type = HK_CS_VDM;
      list_addtail(&vdm_s->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm_s;
      hk_sync_stream_created(cmd, vdm_s, &cmd->current_cs.gfx, false);
      cmd->sync.pass_tile_first = vdm_s;
      cmd->sync.pass_tile_last = vdm_s;
      hk_sync_end_rendering(cmd, false);

      /* Pass 1 (CDM open_cs): disjoint color c0, does NOT wait on vdm_s. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans_aspect(
         cmd, &img_c0, 0, 0, 1, 128, 128, area, false, false, true, true, true,
         false, false, 0x10000000ull, 0x10100000ull, 0, 0, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      open_cs->type = HK_CS_CDM;
      list_addtail(&open_cs->node, &cmd->control_streams);
      cmd->sync.kind_override = HK_SYNC_GFX;
      hk_sync_stream_created(cmd, open_cs, &cmd->current_cs.cs, true);
      cmd->sync.kind_override = 0;
      open_cs->stats.cmds = 1;
      cmd->current_cs.cs = open_cs;
      cmd->sync.pass_tile_first = open_cs;
      cmd->sync.pass_tile_last = open_cs;
      hk_sync_end_rendering(cmd, false);
      CHECK(open_cs->sync.dep[HK_SYNC_VDM].cut == NULL);

      /* Pass 2 (c1 + depth + stencil): reads stencil of img_ds.
       * - With reads_stencil=false (untouched DS), coalescing is allowed.
       * - With reads_stencil=true, coalescing MUST be rejected because open_cs
       *   has NOT waited on vdm_s (which wrote img_ds's stencil plane). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans_aspect(
         cmd, &img_c1, 0, 0, 1, 128, 128, area, false, false, true, true, true,
         false, false, 0x20000000ull, 0x20100000ull, 0, 0, 0, 0);
      hk_sync_pass_footprint_va_spans_aspect(
         cmd, &img_ds, 0, 0, 1, 128, 128, area, false, false, true, true, true,
         true, false, 0x30000000ull, 0x30100000ull, 0, 0, 0, 0);
      hk_sync_pass_footprint_va_spans_aspect(
         cmd, &img_ds, 0, 0, 1, 128, 128, area, false, false, true, true, true,
         true, true, 0x40000000ull, 0x40100000ull, 0, 0, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      vdm_cur->type = HK_CS_VDM;
      list_addtail(&vdm_cur->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm_cur;
      hk_sync_stream_created(cmd, vdm_cur, &cmd->current_cs.gfx, false);

      bool overlaps = false;
      CHECK(hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, vdm_cur, open_cs, 0, 0,
                                               false, &overlaps));
      CHECK(!hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, vdm_cur, open_cs, 0, 0,
                                                true, &overlaps));

      /* Once open_cs waits on vdm_s, reads_stencil=true coalescing succeeds. */
      open_cs->sync.dep[HK_SYNC_VDM].cut = vdm_s;
      CHECK(hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, vdm_cur, open_cs, 0, 0,
                                               true, &overlaps));
      CHECK(!overlaps);

      /* Selective prune keeps stencil (marked preserve=true) and drops depth;
       * full prune then drops stencil before pass commit. */
      CHECK(cmd->sync.pass_fp_count == 3);
      hk_sync_pass_prune_zs_footprints_ex(cmd, true);
      CHECK(cmd->sync.pass_fp_count == 2);
      CHECK(!cmd->sync.pass_fp[0].is_zs);
      CHECK(cmd->sync.pass_fp[1].is_zs && cmd->sync.pass_fp[1].is_stencil &&
            cmd->sync.pass_fp[1].preserve);
      hk_sync_pass_prune_zs_footprints(cmd);
      CHECK(cmd->sync.pass_fp_count == 1);
      CHECK(!cmd->sync.pass_fp[0].is_zs);

      util_dynarray_fini(&cmd->sync_pass_records);
      free(vdm_cur);
      free(open_cs);
      free(vdm_s);
      free(cmd);
      free(dev);
   }
}

/* Verify AGX3B 2-MRT compressed block-store layout, NIR emission, full
 * backend compilation (occupancy & zero spills), cache-key distinctness,
 * and try_defer_draw admission/refusal matrix. */
static void
check_agx3b_2mrt_block_store(void)
{
   /* 1. Layout & register-budget helper contract. */
   {
      struct agx_device d = {.chip = AGX_CHIP_G15G};
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 1u);
      d.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 2u);
      d.chip = AGX_CHIP_G15S;
      d.params.features = 0;
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 1u);
      d.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 2u);
      d.chip = AGX_CHIP_G16G;
      d.params.features = 0;
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 2u);
      d.chip = AGX_CHIP_G17P;
      CHECK(hk_fs2cs_block_store_max_rts(&d) == 2u);
   }
   CHECK(hk_fs2cs_block_store_2mrt_fs_ok(0));
   CHECK(hk_fs2cs_block_store_2mrt_fs_ok(HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS));
   CHECK(!hk_fs2cs_block_store_2mrt_fs_ok(
      HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS + 1));

   const struct {
      uint8_t rt_count;
      enum hk_fs2cs_block_fmt f0;
      enum hk_fs2cs_block_fmt f1;
      bool ok;
      uint8_t off0, off1, stride;
   } layout_cases[] = {
      {1, HK_FS2CS_BLOCK_NONE, HK_FS2CS_BLOCK_NONE, false, 0, 0, 0},
      {1, HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_1, false, 0, 0, 0},
      {1, HK_FS2CS_BLOCK_I32_4, HK_FS2CS_BLOCK_NONE, true, 0, 0, 16},
      {2, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F, true, 0, 4, 8},
      {2, HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_1, true, 0, 8, 12},
      {2, HK_FS2CS_BLOCK_U8NORM_4, HK_FS2CS_BLOCK_F16_4, true, 0, 8, 16},
      {2, HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_4, true, 0, 8, 16},
      {2, HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_NONE, true, 0, 0, 8},
      {2, HK_FS2CS_BLOCK_NONE, HK_FS2CS_BLOCK_RG11B10F, true, 0, 0, 4},
      {2, HK_FS2CS_BLOCK_I32_4, HK_FS2CS_BLOCK_NONE, true, 0, 0, 16},
      {2, HK_FS2CS_BLOCK_NONE, HK_FS2CS_BLOCK_I32_4, true, 0, 0, 16},
      /* Exceeds 16 B/px occupancy cap. */
      {2, HK_FS2CS_BLOCK_I32_4, HK_FS2CS_BLOCK_RG11B10F, false, 0, 0, 0},
      {2, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_I32_4, false, 0, 0, 0},
      {2, HK_FS2CS_BLOCK_I32_4, HK_FS2CS_BLOCK_I32_4, false, 0, 0, 0},
      /* 3-RT stays closed. */
      {3, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F, false, 0, 0, 0},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(layout_cases); ++i) {
      struct hk_fs2cs_key k = {
         .rt_count = layout_cases[i].rt_count,
         .block_fmt = (uint8_t)layout_cases[i].f0,
         .block_fmt1 = (uint8_t)layout_cases[i].f1,
      };
      uint8_t offs[HK_FS2CS_BLOCK_STORE_MAX_RTS] = {0xff, 0xff};
      uint8_t stride = 0xff;
      const bool ok = hk_fs2cs_block_layout(&k, offs, &stride);
      CHECK(ok == layout_cases[i].ok);
      if (ok) {
         CHECK(offs[0] == layout_cases[i].off0);
         CHECK(offs[1] == layout_cases[i].off1);
         CHECK(stride == layout_cases[i].stride);
      }
   }

   /* 2. Full AGX3B NIR + binary compile tests (dual-compressed, mixed, noop). */
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Build a 2-MRT fragment shader writing DATA0 and DATA1 from frag_coord. */
   nir_builder fb2 = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_2mrt_fs");
   nir_def *fc2 = nir_load_frag_coord(&fb2);
   nir_def *c0 = nir_fmul_imm(&fb2, fc2, 0.001f);
   nir_def *c1 = nir_fadd_imm(&fb2, c0, 0.25f);
   nir_io_semantics sem0 = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_io_semantics sem1 = {.location = FRAG_RESULT_DATA1, .num_slots = 1};
   nir_store_output(&fb2, c0, nir_imm_int(&fb2, 0), .io_semantics = sem0,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb2, c1, nir_imm_int(&fb2, 0), .io_semantics = sem1,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb2.shader, fb2.impl);

   const struct {
      enum hk_fs2cs_block_fmt f0, f1;
      uint8_t wmask1;
      uint8_t expected_stride;
      unsigned expected_st_tiles;
      unsigned expected_imgwblk;
      unsigned expected_scalar_stores;
      unsigned expected_barriers;
      unsigned expected_off0, expected_off1;
   } compile_cases[] = {
      /* Dual-compressed 2x R11G11B10F (stride 8, offs 0 and 4). */
      {HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F, 0xf, 8, 8, 2, 0, 1, 0,
       4},
      /* Dual-compressed RGBA16F + R16F (stride 12, offs 0 and 8). */
      {HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_1, 0xf, 12, 12, 2, 0, 1, 0, 8},
      /* Dual-compressed RGBA8_UNORM + RGBA16F (stride 16, offs 0 and 8). */
      {HK_FS2CS_BLOCK_U8NORM_4, HK_FS2CS_BLOCK_F16_4, 0xf, 16, 12, 2, 0, 1, 0,
       8},
      /* Dual-compressed RGBA16F + RGBA16F (stride 16, offs 0 and 8). */
      {HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_4, 0xf, 16, 16, 2, 0, 1, 0, 8},
      /* Mixed compressed RT0 (RGBA16F) + uncompressed RT1 (scalar PBE). */
      {HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_NONE, 0xf, 8, 8, 1, 2, 1, 0, 0},
      /* Mixed uncompressed RT0 + compressed RT1 (R11G11B10F). */
      {HK_FS2CS_BLOCK_NONE, HK_FS2CS_BLOCK_RG11B10F, 0xf, 4, 4, 1, 2, 1, 0, 0},
      /* Untouched compressed RT1 (write_mask=0, block_fmt1=NONE). */
      {HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_NONE, 0x0, 4, 4, 1, 2, 1, 0, 0},
   };

   const struct {
      enum agx_chip chip;
      bool has_cprog;
   } compile_targets[] = {
      {AGX_CHIP_G17P, true},
      {AGX_CHIP_G16G, true},
      {AGX_CHIP_G15G, true},
      {AGX_CHIP_G15G, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compile_cases); ++i) {
      struct hk_fs2cs_key key = {
         .vs_id = 1200 + i,
         .fs_id = 1300 + i,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .block_fmt = (uint8_t)compile_cases[i].f0,
         .block_fmt1 = (uint8_t)compile_cases[i].f1,
         .pbe_set = 4,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         },
      };
      key.rts[1].write_mask = compile_cases[i].wmask1;

      for (unsigned ci = 0; ci < ARRAY_SIZE(compile_targets); ++ci) {
         const enum agx_chip chip = compile_targets[ci].chip;
         const bool has_cprog = compile_targets[ci].has_cprog;
         key.no_compute_cprog = has_cprog ? 0 : 1;
         bool uses_txd = true;
         nir_shader *cs =
            hk_nir_build_fs2cs(vs, fb2.shader, &key, vbo_rs, &uses_txd);
         CHECK(cs != NULL);
         CHECK(!uses_txd);
         CHECK(cs->info.workgroup_size[0] == 16 &&
               cs->info.workgroup_size[1] == 16 &&
               cs->info.workgroup_size[2] == 1);
         CHECK(cs->info.cs.image_block_size_per_thread_agx ==
               compile_cases[i].expected_stride);

         struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
         CHECK(c.store_local_pixel == compile_cases[i].expected_st_tiles);
         CHECK(c.bindless_image_store_block ==
               compile_cases[i].expected_imgwblk);
         CHECK(c.bindless_image_store ==
               compile_cases[i].expected_scalar_stores);
         CHECK(c.wg_barriers == compile_cases[i].expected_barriers);

         /* Verify exact block-store handle byte offsets and imageblock offsets. */
         unsigned seen_blk = 0;
         nir_function_impl *impl = nir_shader_get_entrypoint(cs);
         nir_foreach_block(blk, impl) {
            nir_foreach_instr(instr, blk) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic !=
                   nir_intrinsic_bindless_image_store_block_agx)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               CHECK(h->intrinsic == nir_intrinsic_bindless_image_agx);
               const unsigned handle_off = nir_src_as_uint(h->src[0]);
               const unsigned blk_off = nir_src_as_uint(intr->src[1]);
               const unsigned expect_rt =
                  (compile_cases[i].f0 == HK_FS2CS_BLOCK_NONE) ? 1u : seen_blk;
               CHECK(handle_off ==
                     expect_rt * sizeof(struct hk_native_pbe_descriptor));
               CHECK(blk_off == (expect_rt == 0 ? compile_cases[i].expected_off0
                                                : compile_cases[i].expected_off1));
               seen_blk++;
            }
         }
         CHECK(seen_blk == compile_cases[i].expected_imgwblk);

         /* Lower load_root_agx and storage PBE byte offsets -> record indices
          * (matching hk_shader.c) and compile to AGX3B binary, verifying full
          * occupancy (<= 104 GPRs) and zero spills/fills/scratch. */
         nir_builder rb = nir_builder_create(impl);
         nir_foreach_block(blk, impl) {
            nir_foreach_instr_safe(instr, blk) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_root_agx) {
                  rb.cursor = nir_before_instr(instr);
                  nir_def_replace(&intr->def,
                                  nir_load_preamble(&rb, 1, 64, .base = 0));
               } else if (intr->intrinsic == nir_intrinsic_bindless_image_agx) {
                  rb.cursor = nir_before_instr(instr);
                  const unsigned rec =
                     nir_src_as_uint(intr->src[0]) /
                     sizeof(struct hk_native_pbe_descriptor);
                  nir_src_rewrite(&intr->src[0], nir_imm_int(&rb, rec));
               }
            }
         }
         agx_preprocess_nir_native(cs, chip);
         struct agx_shader_key akey = {0};
         akey.dev.chip = chip;
         akey.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         akey.reserved_preamble = 64;
         akey.g17p_native_uniforms = true;
         if (!has_cprog) {
            akey.no_preamble = true;
         } else {
            akey.agx3_native_cprog = true;
            akey.agx3_cprog_require_qualified = true;
            akey.agx3_cprog_max_spill_B = 16384u;
            akey.agx3_cprog_max_local_B = 32768u;
            akey.agx3_cprog_reject_tex_state = true;
         }
         struct agx_shader_part part = {0};
         if (!agx_compile_shader_nir(cs, &akey, &part)) {
            fprintf(stderr, "2mrt compile fail i=%u chip=%s cprog=%d: %s\n", i,
                    agx_chip_name(chip), has_cprog ? 1 : 0,
                    agx_last_compile_refusal());
            CHECK(false);
         }
         CHECK(part.binary != NULL && part.info.binary_size > 16);
         CHECK(part.info.imageblock_stride == compile_cases[i].expected_stride);
         CHECK(part.info.agx3_staging_known);
         if (has_cprog) {
            CHECK(hk_fs2cs_block_store_cs_ok(part.info.nr_gprs,
                                             part.info.scratch_size,
                                             part.info.stats.spills,
                                             part.info.stats.fills));
         }
         free(part.binary);
         ralloc_free(cs);
      }
   }

   /* 3. Per-RT selective block_dst_read: RT0 reads dst (LOAD), RT1 does not
    * (DONT_CARE) -> only RT0's tex_heap slot is read, never RT1's. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 1400,
         .fs_id = 1401,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .needs_dst_read = 1,
         .rt_count = 2,
         .block_fmt = HK_FS2CS_BLOCK_F16_4,
         .block_fmt1 = HK_FS2CS_BLOCK_F16_1,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         },
      };
      key.rts[0].block_dst_read = 1;
      key.rts[1].block_dst_read = 0;

      nir_shader *cs = hk_nir_build_fs2cs(vs, fb2.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      unsigned rt0_loads = 0, rt1_loads = 0;
      nir_function_impl *impl = nir_shader_get_entrypoint(cs);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;
            nir_intrinsic_instr *h =
               nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
            const unsigned off = nir_src_as_uint(h->src[0]);
            if (off == HK_FS2CS_TEX_DESC_OFF(0))
               rt0_loads++;
            else if (off == HK_FS2CS_TEX_DESC_OFF(1))
               rt1_loads++;
            else
               CHECK(false);
         }
      }
      CHECK(rt0_loads >= 1);
      CHECK(rt1_loads == 0);
      ralloc_free(cs);

      /* Canonical key sensitivity: block_fmt1 and block_dst_read produce
       * distinct cache keys from 1-RT, scalar 2-MRT, and each other. */
      uint8_t k_dual[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t k_mixed[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t k_nodst[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t k_scalar[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      struct hk_fs2cs_key km = key;
      km.block_fmt1 = HK_FS2CS_BLOCK_NONE;
      struct hk_fs2cs_key kd = key;
      kd.rts[0].block_dst_read = 0;
      struct hk_fs2cs_key ks = key;
      ks.block_fmt = HK_FS2CS_BLOCK_NONE;
      ks.block_fmt1 = HK_FS2CS_BLOCK_NONE;
      const size_t n0 = hk_fs2cs_pack_canonical_key(&key, k_dual, sizeof(k_dual));
      const size_t n1 = hk_fs2cs_pack_canonical_key(&km, k_mixed, sizeof(k_mixed));
      const size_t n2 = hk_fs2cs_pack_canonical_key(&kd, k_nodst, sizeof(k_nodst));
      const size_t n3 = hk_fs2cs_pack_canonical_key(&ks, k_scalar, sizeof(k_scalar));
      CHECK(n0 > 0 && n0 == n1 && n0 == n2 && n0 == n3);
      CHECK(memcmp(k_dual, k_mixed, n0) != 0);
      CHECK(memcmp(k_dual, k_nodst, n0) != 0);
      CHECK(memcmp(k_dual, k_scalar, n0) != 0);
      CHECK(memcmp(k_mixed, k_scalar, n0) != 0);
   }

   /* 4. Mixed compressed RT0 + blended uncompressed RT1 emits workgroup
    * texture barrier between uncompressed dst read and scalar PBE store. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 1410,
         .fs_id = 1411,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .needs_dst_read = 1,
         .rt_count = 2,
         .block_fmt = HK_FS2CS_BLOCK_F16_4,
         .block_fmt1 = HK_FS2CS_BLOCK_NONE,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 1,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_ONE,
               .dst_color = VK_BLEND_FACTOR_ONE,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb2.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_load >= 1);
      CHECK(c.bindless_image_store >= 1);
      CHECK(c.bindless_image_store_block == 1);
      /* Uncompressed RT1 has no shared compression tile, so only the single
       * imageblock barrier before IMGWBLK is emitted (zero per-quadrant
       * barriers). */
      CHECK(c.wg_barriers == 1);
      ralloc_free(cs);
   }

   /* 4b. R11G11B10F RTZ clamp flag is honored by block-store packing (clamps
    * finite RGB to [0, 65024]/[0, 64512] when enabled, zero overhead when off). */
   {
      struct hk_fs2cs_key k_plain = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .block_fmt = HK_FS2CS_BLOCK_RG11B10F,
         .block_fmt1 = HK_FS2CS_BLOCK_RG11B10F,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         },
      };
      struct hk_fs2cs_key k_rtz = k_plain;
      k_rtz.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_R11G11B10F;
      k_rtz.rts[1].float_rtz = HK_FS2CS_FLOAT_RTZ_R11G11B10F;

      nir_shader *cs_plain =
         hk_nir_build_fs2cs(vs, fb2.shader, &k_plain, vbo_rs, NULL);
      nir_shader *cs_rtz =
         hk_nir_build_fs2cs(vs, fb2.shader, &k_rtz, vbo_rs, NULL);
      CHECK(cs_plain != NULL && cs_rtz != NULL);

      bool found_65024_plain = false, found_65024_rtz = false;
      bool found_64512_rtz = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(cs_plain)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size == 32 && lc->value[0].f32 == 65024.0f)
               found_65024_plain = true;
         }
      }
      nir_foreach_block(block, nir_shader_get_entrypoint(cs_rtz)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size == 32 && lc->value[0].f32 == 65024.0f)
               found_65024_rtz = true;
            if (lc->def.bit_size == 32 && lc->value[0].f32 == 64512.0f)
               found_64512_rtz = true;
         }
      }
      CHECK(!found_65024_plain);
      CHECK(found_65024_rtz && found_64512_rtz);
      ralloc_free(cs_plain);
      ralloc_free(cs_rtz);
   }

   /* 5. hk_fs2cs_try_defer_draw() 2-MRT admission & adversarial refusal matrix. */
   {
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      struct hk_image *imgs[3] = {0};
      struct hk_image_view *iviews[3] = {0};
      CHECK(pdev && dev && cmd && vdm_cs && vs_api && fs_api);

      for (unsigned i = 0; i < 3; ++i) {
         imgs[i] = calloc(1, sizeof(*imgs[i]));
         iviews[i] = calloc(1, sizeof(*iviews[i]));
         CHECK(imgs[i] && iviews[i]);
         imgs[i]->vk.image_type = VK_IMAGE_TYPE_2D;
         imgs[i]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
         imgs[i]->vk.extent = (VkExtent3D){64, 64, 1};
         imgs[i]->vk.usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
         imgs[i]->plane_count = 1;
         imgs[i]->planes[0].addr = UINT64_C(0x10000000) + i * UINT64_C(0x100000);
         imgs[i]->planes[0].layout.width_px = 64;
         imgs[i]->planes[0].layout.height_px = 64;
         imgs[i]->planes[0].layout.depth_px = 1;
         imgs[i]->planes[0].layout.sample_count_sa = 1;
         imgs[i]->planes[0].layout.levels = 1;
         imgs[i]->planes[0].layout.size_B = 0x40000;
         imgs[i]->planes[0].layout.compressed = true;
         imgs[i]->planes[0].layout.tiling = AIL_TILING_GPU;
         imgs[i]->planes[0].layout.policy = AIL_LAYOUT_POLICY_LEGACY;
         iviews[i]->vk.image = &imgs[i]->vk;
         iviews[i]->vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
         iviews[i]->plane_count = 1;
         iviews[i]->planes[0].eot_pbe_valid = true;
      }

      dev->dev.chip = AGX_CHIP_G17P;
      dev->vk.physical = &pdev->vk;
      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd->sync.in_pass = true;
      cmd->sync.pass_vdm = vdm_cs;
      cmd->current_cs.gfx = vdm_cs;
      vdm_cs->g17p_pass_begins = true;

      vs_api->vk.stage = MESA_SHADER_VERTEX;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vs;
      fs_api->variants[0].fs2cs_nir = fb2.shader;
      fs_api->variants[0].b.info.nr_gprs = 25;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x3;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_rendering_state *render = &cmd->state.gfx.render;
      render->layer_count = 1;
      render->tilebuffer.nr_samples = 1;
      render->area = (VkRect2D){{0, 0}, {64, 64}};
      render->color_att_count = 2;
      for (unsigned i = 0; i < 3; ++i) {
         render->color_att[i].iview = iviews[i];
         render->color_att[i].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
         render->color_att[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
         render->color_att[i].store_op = VK_ATTACHMENT_STORE_OP_STORE;
      }

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
      dyn->rs.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      dyn->vp.viewport_count = 1;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
      dyn->vp.scissor_count = 1;
      dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->ms.sample_mask = 1;
      dyn->cb.color_write_enables = 0x7;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      for (unsigned i = 0; i < 3; ++i) {
         dyn->cal.color_map[i] = i;
         dyn->cb.attachments[i].write_mask = 0xf;
      }

      /* Intended wins: dual-compressed 2x R11G11B10F and RGBA16F + R16F. */
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending);

      iviews[0]->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      iviews[1]->vk.format = VK_FORMAT_R16_SFLOAT;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending);

      /* Mixed compressed + uncompressed 2-MRT admitted in both RT orders. */
      imgs[1]->planes[0].layout.compressed = false;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      imgs[0]->planes[0].layout.compressed = false;
      imgs[1]->planes[0].layout.compressed = true;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      imgs[0]->planes[0].layout.compressed = true;

      /* Adversarial: high-GPR 2-MRT FS refused at 33, admitted at 32; 1-RT
       * still admits up to 48. */
      fs_api->variants[0].b.info.nr_gprs =
         HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      fs_api->variants[0].b.info.nr_gprs =
         HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS + 1;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->color_att_count = 1;
      fs_api->variants[0].b.info.nr_gprs = HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->color_att_count = 2;
      fs_api->variants[0].b.info.nr_gprs = 25;

      /* Adversarial: >16B stride (RGBA32F + R16F) refused unless RT1 is
       * unwritten + LOAD (noop). DONT_CARE + unwritten must NOT be treated as
       * a no-op so metadata is never left uninitialized. */
      iviews[0]->vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      iviews[1]->vk.format = VK_FORMAT_R16_SFLOAT;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x1;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x3;
      iviews[0]->vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;

      /* G15 lacks compute CProg preambles and must refuse 2-MRT compressed
       * upfront without triggering a compile. */
      dev->dev.chip = AGX_CHIP_G15G;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      dev->dev.chip = AGX_CHIP_G17P;

      /* Adversarial: aliased VA ranges between RT0 and RT1 refused. */
      const uint64_t saved_addr1 = imgs[1]->planes[0].addr;
      imgs[1]->planes[0].addr = imgs[0]->planes[0].addr + 0x10000;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      imgs[1]->planes[0].addr = saved_addr1;

      /* Adversarial: mismatched extents refused. */
      imgs[1]->vk.extent = (VkExtent3D){32, 32, 1};
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      imgs[1]->vk.extent = (VkExtent3D){64, 64, 1};

      /* Adversarial: unsupported compressed format on RT1 refused. */
      iviews[1]->vk.format = VK_FORMAT_R16G16B16A16_UNORM;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      iviews[1]->vk.format = VK_FORMAT_R16_SFLOAT;

      /* Adversarial: 3-RT compressed refused. */
      render->color_att_count = 3;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->color_att_count = 2;

      /* Adversarial: LOAD 4-vert quad refused, tile-aligned DONT_CARE 4-vert
       * quad admitted, unaligned DONT_CARE 4-vert quad refused. */
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
      /* Multi-draw deferral stays strictly 1-RT: a 2-MRT pass must never set
       * multidraw_eligible and must refuse a second deferred draw. */
      CHECK(!cmd->state.fs2cs.multidraw_eligible);
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      render->area = (VkRect2D){{8, 8}, {44, 44}};
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0));
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));

      for (unsigned i = 0; i < 3; ++i) {
         free(iviews[i]);
         free(imgs[i]);
      }
      free(fs_api);
      free(vs_api);
      free(vdm_cs);
      free(cmd);
      free(dev);
      free(pdev);
   }

   /* 7. Multi-triangle (HK_FS2CS_NUM_VERTS_MULTI_TRI) 2-MRT block-store:
    * dual-compressed and mixed compressed+uncompressed emit valid NIR with
    * exact per-RT IMGWBLK tile offsets, scalar PBE stores, and selective
    * block_dst_read loads, plus distinct canonical cache keys. */
   {
      struct hk_fs2cs_key k_dual_mt = {
         .vs_id = 1420,
         .fs_id = 1421,
         .num_verts = HK_FS2CS_NUM_VERTS_MULTI_TRI,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .needs_dst_read = 1,
         .rt_count = 2,
         .block_fmt = HK_FS2CS_BLOCK_RG11B10F,
         .block_fmt1 = HK_FS2CS_BLOCK_RG11B10F,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         },
      };
      k_dual_mt.rts[0].block_dst_read = 1;
      k_dual_mt.rts[1].block_dst_read = 0;

      nir_shader *cs_dual =
         hk_nir_build_fs2cs(vs, fb2.shader, &k_dual_mt, vbo_rs, NULL);
      CHECK(cs_dual != NULL);
      CHECK(cs_dual->info.cs.image_block_size_per_thread_agx == 8);
      unsigned imgwblks = 0, scalar_stores = 0, rt0_loads = 0, rt1_loads = 0;
      unsigned blk_offs[2] = {0, 0};
      nir_foreach_block(blk, nir_shader_get_entrypoint(cs_dual)) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindless_image_store_block_agx) {
               CHECK(imgwblks < 2);
               blk_offs[imgwblks++] = nir_src_as_uint(intr->src[1]);
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
               scalar_stores++;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_load) {
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               const unsigned off = nir_src_as_uint(h->src[0]);
               if (off == HK_FS2CS_TEX_DESC_OFF(0))
                  rt0_loads++;
               else if (off == HK_FS2CS_TEX_DESC_OFF(1))
                  rt1_loads++;
               else
                  CHECK(false);
            }
         }
      }
      CHECK(imgwblks == 2 && blk_offs[0] == 0 && blk_offs[1] == 4);
      CHECK(scalar_stores == 0);
      CHECK(rt0_loads >= 1 && rt1_loads == 0);
      ralloc_free(cs_dual);

      struct hk_fs2cs_key k_mix_mt = k_dual_mt;
      k_mix_mt.block_fmt = HK_FS2CS_BLOCK_NONE;
      k_mix_mt.block_fmt1 = HK_FS2CS_BLOCK_RG11B10F;
      k_mix_mt.rts[0].block_dst_read = 0;
      k_mix_mt.rts[0].blend_enable = 1;
      k_mix_mt.rts[0].color_op = VK_BLEND_OP_ADD;
      k_mix_mt.rts[0].alpha_op = VK_BLEND_OP_ADD;
      k_mix_mt.rts[0].src_color = VK_BLEND_FACTOR_ONE;
      k_mix_mt.rts[0].dst_color = VK_BLEND_FACTOR_ONE;
      k_mix_mt.rts[0].src_alpha = VK_BLEND_FACTOR_ONE;
      k_mix_mt.rts[0].dst_alpha = VK_BLEND_FACTOR_ONE;
      k_mix_mt.rts[1].block_dst_read = 1;

      nir_shader *cs_mix =
         hk_nir_build_fs2cs(vs, fb2.shader, &k_mix_mt, vbo_rs, NULL);
      CHECK(cs_mix != NULL);
      CHECK(cs_mix->info.cs.image_block_size_per_thread_agx == 4);
      imgwblks = 0;
      scalar_stores = 0;
      rt0_loads = 0;
      rt1_loads = 0;
      nir_foreach_block(blk, nir_shader_get_entrypoint(cs_mix)) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_bindless_image_store_block_agx) {
               CHECK(nir_src_as_uint(intr->src[1]) == 0);
               imgwblks++;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
               scalar_stores++;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_load) {
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               const unsigned off = nir_src_as_uint(h->src[0]);
               if (off == HK_FS2CS_TEX_DESC_OFF(0))
                  rt0_loads++;
               else if (off == HK_FS2CS_TEX_DESC_OFF(1))
                  rt1_loads++;
               else
                  CHECK(false);
            }
         }
      }
      CHECK(imgwblks == 1);
      CHECK(scalar_stores == 1);
      CHECK(rt0_loads >= 1 && rt1_loads >= 1);
      ralloc_free(cs_mix);

      /* Canonical key differs between 1-tri (num_verts=3) and multi-tri
       * (num_verts=0) 2-MRT block-store. */
      uint8_t k_mt_bytes[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t k_1t_bytes[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      struct hk_fs2cs_key k_dual_1t = k_dual_mt;
      k_dual_1t.num_verts = 3;
      const size_t n_mt =
         hk_fs2cs_pack_canonical_key(&k_dual_mt, k_mt_bytes, sizeof(k_mt_bytes));
      const size_t n_1t =
         hk_fs2cs_pack_canonical_key(&k_dual_1t, k_1t_bytes, sizeof(k_1t_bytes));
      CHECK(n_mt > 0 && n_mt == n_1t);
      CHECK(memcmp(k_mt_bytes, k_1t_bytes, n_mt) != 0);
   }

   ralloc_free(fb2.shader);
   ralloc_free(vs);
}

/* On AGX3B, tail mip levels (< 16px in either dimension) of a compressed
 * image are stored uncompressed (including the narrow tail where metadata
 * space is reserved but ail_is_level_logically_compressed() is false). FS2CS
 * must take the scalar uncompressed PBE path for those tail mips instead of
 * forcing block-store admission, and pack an uncompressed Gen9 mip-chain PBE
 * without a compression bit or acceleration buffer pointer. */
static void
check_agx3b_uncompressed_tail_mip(void)
{
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "agx3b_tail_vs");
   nir_store_output(&vb, nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_tail_fs");
   nir_store_output(&fb, nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   struct hk_image *imgs[4] = {0};
   struct hk_image_view *iviews[4] = {0};
   CHECK(pdev && dev && cmd && vdm_cs && vs_api && fs_api);

   for (unsigned i = 0; i < 4; ++i) {
      imgs[i] = calloc(1, sizeof(*imgs[i]));
      iviews[i] = calloc(1, sizeof(*iviews[i]));
      CHECK(imgs[i] && iviews[i]);
      imgs[i]->vk.image_type = VK_IMAGE_TYPE_2D;
      imgs[i]->vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      imgs[i]->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      imgs[i]->vk.extent = (VkExtent3D){256, 128, 1};
      imgs[i]->vk.mip_levels = 9;
      imgs[i]->vk.array_layers = 1;
      imgs[i]->vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      imgs[i]->plane_count = 1;
      imgs[i]->planes[0].addr = 0x100000000ull + (uint64_t)i * 0x1000000ull;
      imgs[i]->planes[0].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 128,
         .depth_px = 1,
         .sample_count_sa = 1,
         .policy = AIL_LAYOUT_POLICY_LEGACY,
         .levels = 9,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
         .renderable = true,
      };
      ail_make_miptree(&imgs[i]->planes[0].layout);

      iviews[i]->vk.image = &imgs[i]->vk;
      iviews[i]->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      iviews[i]->vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      iviews[i]->vk.view_format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      iviews[i]->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      iviews[i]->vk.swizzle = (VkComponentMapping){
         .r = VK_COMPONENT_SWIZZLE_R,
         .g = VK_COMPONENT_SWIZZLE_G,
         .b = VK_COMPONENT_SWIZZLE_B,
         .a = VK_COMPONENT_SWIZZLE_A,
      };
      iviews[i]->vk.level_count = 1;
      iviews[i]->vk.layer_count = 1;
      iviews[i]->plane_count = 1;
      iviews[i]->planes[0].eot_pbe_valid = true;
   }

   /* Verify 256x128 mip chain boundary:
    * - levels 0..3 (256x128..32x16): logically compressed
    * - level 4 (16x8): narrow tail (allocated compressed, logically uncompressed)
    * - levels 5..8 (8x4..1x1): neither allocated nor logically compressed */
   for (unsigned l = 0; l < 4; ++l) {
      CHECK(ail_is_level_logically_compressed(&imgs[0]->planes[0].layout, l));
      CHECK(ail_is_level_allocated_compressed(&imgs[0]->planes[0].layout, l));
   }
   CHECK(!ail_is_level_logically_compressed(&imgs[0]->planes[0].layout, 4));
   CHECK(ail_is_level_allocated_compressed(&imgs[0]->planes[0].layout, 4));
   for (unsigned l = 5; l < 9; ++l) {
      CHECK(!ail_is_level_logically_compressed(&imgs[0]->planes[0].layout, l));
      CHECK(!ail_is_level_allocated_compressed(&imgs[0]->planes[0].layout, l));
   }

   dev->vk.physical = &pdev->vk;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->sync.in_pass = true;
   cmd->sync.pass_vdm = vdm_cs;
   cmd->current_cs.gfx = vdm_cs;
   vdm_cs->g17p_pass_begins = true;

   vs_api->vk.stage = MESA_SHADER_VERTEX;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vb.shader;
   fs_api->variants[0].fs2cs_nir = fb.shader;
   fs_api->variants[0].info.fs.epilog_key.loc_written = 0xf;
   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

   struct hk_rendering_state *render = &cmd->state.gfx.render;
   render->layer_count = 1;
   render->tilebuffer.nr_samples = 1;
   for (unsigned i = 0; i < 4; ++i) {
      render->color_att[i].iview = iviews[i];
      render->color_att[i].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render->color_att[i].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      render->color_att[i].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   }

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   dyn->vp.viewport_count = 1;
   dyn->vp.scissor_count = 1;
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = 0xf;
   for (unsigned i = 0; i < 4; ++i) {
      dyn->cal.color_map[i] = i;
      dyn->cb.attachments[i].write_mask = 0xf;
   }

   const struct {
      enum agx_chip chip;
      uint64_t features;
   } agx3b_targets[] = {
      {AGX_CHIP_G15G, 0},
      {AGX_CHIP_G15G, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH},
      {AGX_CHIP_G16G, 0},
      {AGX_CHIP_G17P, 0},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(agx3b_targets); ++c) {
      dev->dev.chip = agx3b_targets[c].chip;
      dev->dev.params.features = agx3b_targets[c].features;

      /* High-GPR FS that exceeds any block-store FS GPR cap:
       * - compressed levels 0..3 (32x16 and up) must be refused by block-store
       * - tail levels 4..8 (16x8 narrow tail down to 1x1) must be admitted on
       *   the scalar uncompressed PBE path (both 1-RT and 2-RT, and 4-vert
       *   LOAD_OP_LOAD quads without block-store RMW restriction). */
      fs_api->variants[0].b.info.nr_gprs = 128;
      for (unsigned l = 0; l < 9; ++l) {
         const uint32_t w = u_minify(256, l);
         const uint32_t h = u_minify(128, l);
         for (unsigned i = 0; i < 4; ++i)
            iviews[i]->vk.base_mip_level = l;
         render->area = (VkRect2D){{0, 0}, {w, h}};
         dyn->vp.scissors[0] = render->area;
         dyn->vp.viewports[0] =
            (VkViewport){0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};

         const bool tail = l >= 4;

         render->color_att_count = 1;
         render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) == tail);
         CHECK(cmd->state.fs2cs.pending == tail);

         /* 2-RT on uncompressed tail mips is admitted regardless of GPR count
          * or G15 1-RT block-store limit; compressed levels obey the 2-MRT
          * block-store gates (refused on G15 at any GPR count, refused on
          * G16/G17P above HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS, admitted on
          * G16/G17P at <= 32 GPRs). */
         render->color_att_count = 2;
         fs_api->variants[0].b.info.nr_gprs =
            HK_FS2CS_BLOCK_STORE_2MRT_MAX_FS_GPRS + 1;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) == tail);
         CHECK(cmd->state.fs2cs.pending == tail);

         fs_api->variants[0].b.info.nr_gprs = 16;
         const bool expect_2rt_low_gpr =
            tail || hk_fs2cs_block_store_max_rts(&dev->dev) >= 2u;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) ==
               expect_2rt_low_gpr);
         CHECK(cmd->state.fs2cs.pending == expect_2rt_low_gpr);

         /* 2-RT LOAD_OP_LOAD 4-vert quad on tail mips takes the scalar
          * uncompressed path and is admitted; compressed levels stay refused
          * by the block-store 4-vert LOAD restriction on all AGX3B chips. */
         render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
         render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0) == tail);
         CHECK(cmd->state.fs2cs.pending == tail);
         render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;

         /* LOAD_OP_LOAD 4-vert quad on 1-RT tail mips does not trigger
          * block-store 32x32 RMW refusal; compressed levels still refuse
          * 4-vert LOAD. */
         render->color_att_count = 1;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 4, 1, 0, 0, 0) == tail);
         CHECK(cmd->state.fs2cs.pending == tail);
         fs_api->variants[0].b.info.nr_gprs = 128;

         /* Blended 3-vert pass (rt_needs_dst) on tail mips with >48 GPRs is
          * admitted on the scalar uncompressed path; compressed levels stay
          * refused. */
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
         dyn->cb.attachments[0].blend_enable = true;
         dyn->cb.attachments[0].color_blend_op = VK_BLEND_OP_ADD;
         dyn->cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
         dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_ONE;
         dyn->cb.attachments[0].dst_color_blend_factor = VK_BLEND_FACTOR_ONE;
         dyn->cb.attachments[0].src_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
         dyn->cb.attachments[0].dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
         cmd->state.fs2cs.pending = false;
         CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) == tail);
         CHECK(cmd->state.fs2cs.pending == tail);
         dyn->cb.attachments[0].blend_enable = false;

         /* Paired FS2CS dst-read texture descriptor must match the PBE
          * compression state on AGX3B: compressed levels 0..3 keep compression
          * and aux address; uncompressed tail mips 4..8 (including narrow 16x8
          * level 4) clear compressed and acceleration_buffer. */
         {
            struct hk_native_texture_descriptor tex = {0};
            struct AGX_TEXTURE_GEN9 decoded_tex = {0};
            CHECK(hk_image_view_pack_fs2cs_tex(dev, iviews[0], &tex));
            CHECK(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)tex.opaque,
                                          &decoded_tex));
            CHECK(decoded_tex.first_level == l && decoded_tex.last_level == l);
            CHECK(decoded_tex.compressed == !tail);
            if (tail)
               CHECK(decoded_tex.acceleration_buffer == 0);
            else
               CHECK(decoded_tex.acceleration_buffer != 0);
         }

         /* 3-RT and 4-RT on uncompressed tail mips are admitted on all AGX3B
          * chips; compressed levels remain refused (> 2-MRT block-store max). */
         for (unsigned rts = 3; rts <= 4; ++rts) {
            render->color_att_count = rts;
            dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            cmd->state.fs2cs.pending = false;
            CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) == tail);
            CHECK(cmd->state.fs2cs.pending == tail);
         }
         render->color_att_count = 1;

         /* Verify hk_fs2cs_pbe_force_uncompressed() agrees with per-level
          * compression and g17p_uncompressed_eot on AGX3B. */
         const bool force_uncomp = hk_fs2cs_pbe_force_uncompressed(
            dev->dev.chip, &imgs[0]->planes[0].layout, l, false);
         CHECK(force_uncomp == tail);
         CHECK(hk_fs2cs_pbe_force_uncompressed(
            dev->dev.chip, &imgs[0]->planes[0].layout, l, true));

         /* Packing the uncompressed FS2CS PBE for each tail mip (including
          * narrow 16x8 level 4) through force_uncomp must produce an
          * uncompressed Gen9 mip-chain descriptor (word0 bit59 clear, bit58
          * set, word1 bit63 set, word2 holding level and levels-1 with zero
          * aux address). */
         if (tail) {
            struct hk_native_pbe_descriptor pbe = {0};
            CHECK(hk_image_view_pack_fs2cs_pbe_ex(dev, iviews[0], force_uncomp,
                                                  &pbe));
            uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            memcpy(&w0, &pbe.opaque[0], 8);
            memcpy(&w1, &pbe.opaque[2], 8);
            memcpy(&w2, &pbe.opaque[4], 8);
            memcpy(&w3, &pbe.opaque[6], 8);
            CHECK((w0 & (UINT64_C(1) << 59)) == 0);
            CHECK((w0 & (UINT64_C(1) << 58)) != 0);
            CHECK((w1 & (UINT64_C(1) << 63)) != 0);
            CHECK((w2 & ((UINT64_C(1) << 44) - 1)) == 0);
            CHECK(((w2 >> 44) & 0xfu) == l);
            CHECK(((w2 >> 48) & 0xfu) == 8u);
            CHECK(w3 == 0);
         }
      }

      /* 2-MRT mixing a logically compressed level (level 3 = 32x16) with an
       * uncompressed tail mip (level 4 = 16x8):
       * - When both are written, extents mismatch -> refused on all AGX3B.
       * - When the compressed RT is unwritten + LOAD_OP_LOAD (compressed
       *   no-op) and only the tail mip is written, G16/G17P admit (scalar on
       *   the tail RT, no-op on the compressed RT) while G15 refuses upfront
       *   (2-MRT compressed > max_rts 1). */
      iviews[0]->vk.base_mip_level = 3;
      iviews[1]->vk.base_mip_level = 4;
      render->color_att_count = 2;
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      render->color_att[1].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      render->area = (VkRect2D){{0, 0}, {16, 8}};
      dyn->vp.scissors[0] = render->area;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 16.0f, 8.0f, 0.0f, 1.0f};
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      fs_api->variants[0].b.info.nr_gprs = 16;
      cmd->state.fs2cs.pending = false;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0));
      CHECK(!cmd->state.fs2cs.pending);

      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x2;
      const bool expect_noop_tail =
         hk_fs2cs_block_store_max_rts(&dev->dev) >= 2u;
      cmd->state.fs2cs.pending = false;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 3, 1, 0, 0, 0) ==
            expect_noop_tail);
      CHECK(cmd->state.fs2cs.pending == expect_noop_tail);
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0xf;
   }

   /* AGX2/Gen8 (M1/M2, no compressed storage PBE) must also clear compressed
    * and acceleration_buffer on single-level FS2CS dst-read descriptors for
    * uncompressed tail mips (matching force_uncompressed PBE), while preserving
    * compressed descriptors on logically compressed levels 0..3. */
   {
      dev->dev.chip = AGX_CHIP_G13G;
      for (unsigned l = 0; l < 9; ++l) {
         const bool tail = l >= 4;
         iviews[0]->vk.base_mip_level = l;
         CHECK(hk_fs2cs_pbe_force_uncompressed(
            dev->dev.chip, &imgs[0]->planes[0].layout, l, false));
         struct hk_native_texture_descriptor tex8 = {0};
         struct AGX_TEXTURE decoded_tex8 = {0};
         CHECK(hk_image_view_pack_fs2cs_tex(dev, iviews[0], &tex8));
         CHECK(AGX_TEXTURE_unpack(NULL, (const uint8_t *)tex8.opaque,
                                  &decoded_tex8));
         CHECK(decoded_tex8.first_level == l && decoded_tex8.last_level == l);
         CHECK(decoded_tex8.compressed == !tail);
         if (tail)
            CHECK(decoded_tex8.acceleration_buffer == 0);
         else
            CHECK(decoded_tex8.acceleration_buffer != 0);
      }
   }

   /* M5/Gen10 (native compressed storage PBE, AIL_LAYOUT_POLICY_M5) must keep
    * compressed set on FS2CS mip-chain texture descriptors across all levels so
    * hardware uses the compressed 2 KiB-aligned mip-chain layout. */
   {
      dev->dev.chip = AGX_CHIP_G17G;
      imgs[0]->planes[0].layout = (struct ail_layout){
         .width_px = 256,
         .height_px = 128,
         .depth_px = 1,
         .sample_count_sa = 1,
         .policy = AIL_LAYOUT_POLICY_M5,
         .levels = 9,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
         .renderable = true,
      };
      ail_make_miptree(&imgs[0]->planes[0].layout);
      iviews[0]->vk.base_mip_level = 4;
      CHECK(!hk_fs2cs_pbe_force_uncompressed(
         dev->dev.chip, &imgs[0]->planes[0].layout, 4, false));
      CHECK(!hk_fs2cs_pbe_force_uncompressed(
         AGX_CHIP_G18G, &imgs[0]->planes[0].layout, 4, false));
      struct hk_native_texture_descriptor tex10 = {0};
      struct AGX_TEXTURE_GEN10 decoded_tex10 = {0};
      CHECK(hk_image_view_pack_fs2cs_tex(dev, iviews[0], &tex10));
      CHECK(AGX_TEXTURE_GEN10_unpack(NULL, (const uint8_t *)tex10.opaque,
                                     &decoded_tex10));
      CHECK(decoded_tex10.compressed);
      CHECK(decoded_tex10.acceleration_buffer != 0);
   }

   for (unsigned i = 0; i < 4; ++i) {
      free(iviews[i]);
      free(imgs[i]);
   }
   free(fs_api);
   free(vs_api);
   free(vdm_cs);
   free(cmd);
   free(dev);
   free(pdev);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_2tri_rmw_subrect_clear_and_descbuf(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* 1. 6-vertex TRI_LIST blended RMW on scalar PBE:
    *    - fast (full_cover) branch keeps 1 affine txl, 0 shuffle_xor, 1 dst
    *      load, 1 wg barrier, 1 store.
    *    - slow (!full_cover) branch uses a rolled 2-tri painter's-order loop
    *      with 1 dst load + 1 wg barrier before the loop and 1 store after. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 1200,
         .fs_id = 1201,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {{
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0xf,
            .fs_loc = 0,
            .blend_enable = 1,
            .color_op = VK_BLEND_OP_ADD,
            .alpha_op = VK_BLEND_OP_ADD,
            .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
            .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .src_alpha = VK_BLEND_FACTOR_ONE,
            .dst_alpha = VK_BLEND_FACTOR_ZERO,
         }},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0}, slow = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      analyze_cf_list(&fc_if->else_list, key.pbe_set, &slow);
      CHECK(fast.tex_txl == 1 && fast.shuffle_xor == 0);
      CHECK(fast.bindless_image_load == 1 && fast.wg_barriers == 1 &&
            fast.bindless_image_store == 1);
      CHECK(slow.bindless_image_load == 1 && slow.wg_barriers == 1 &&
            slow.bindless_image_store == 1);

      unsigned slow_tri_loops = 0;
      foreach_list_typed(nir_cf_node, en, node, &fc_if->else_list) {
         if (en->type == nir_cf_node_loop) {
            CHECK(nir_cf_node_as_loop(en)->control ==
                  nir_loop_control_dont_unroll);
            slow_tri_loops++;
         }
      }
      CHECK(slow_tri_loops == 1);
      ralloc_free(cs);
   }

   /* 2. 6-vertex TRI_LIST blended RMW on AGX3B compressed block-store:
    *    - With compute CProg (no_compute_cprog == 0): full_cover fast/slow
    *      split is emitted, and slow_loop is rolled (dont_unroll) and contains
    *      the rolled inner 2-tri painter's-order loop (dont_unroll).
    *    - Without compute CProg (legacy G15, no_compute_cprog == 1):
    *      6-vertex TRI_LIST full_cover is gated off so slow_loop sits directly
    *      in the entrypoint body, stays unrollable (none), and contains the
    *      rolled inner tri_loop (dont_unroll). */
   for (unsigned nocprog = 0; nocprog < 2; ++nocprog) {
      struct hk_fs2cs_key key = {
         .vs_id = 1202 + nocprog,
         .fs_id = 1204,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .block_fmt = HK_FS2CS_BLOCK_SRGBA8_4,
         .no_compute_cprog = nocprog,
         .rts = {{
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0xf,
            .fs_loc = 0,
            .blend_enable = 1,
            .color_op = VK_BLEND_OP_ADD,
            .alpha_op = VK_BLEND_OP_ADD,
            .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
            .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .src_alpha = VK_BLEND_FACTOR_ONE,
            .dst_alpha = VK_BLEND_FACTOR_ZERO,
         }},
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(cs->info.cs.image_block_size_per_thread_agx == 4);
      CHECK(uses_txd == (nocprog != 0));
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_store_block == 1);

      struct exec_list *slow_list = NULL;
      if (nocprog) {
         slow_list = &nir_shader_get_entrypoint(cs)->body;
      } else {
         nir_if *fc_if = find_first_top_if(cs);
         CHECK(fc_if != NULL);
         slow_list = &fc_if->else_list;
      }
      unsigned slow_loops = 0, inner_tri_loops = 0;
      foreach_list_typed(nir_cf_node, en, node, slow_list) {
         if (en->type != nir_cf_node_loop)
            continue;
         nir_loop *sl = nir_cf_node_as_loop(en);
         CHECK(sl->control == (nocprog ? nir_loop_control_none
                                       : nir_loop_control_dont_unroll));
         slow_loops++;
         foreach_list_typed(nir_cf_node, sn, node, &sl->body) {
            if (sn->type == nir_cf_node_loop) {
               CHECK(nir_cf_node_as_loop(sn)->control ==
                     nir_loop_control_dont_unroll);
               inner_tri_loops++;
            }
         }
      }
      CHECK(slow_loops == 1 && inner_tri_loops == 1);
      ralloc_free(cs);
   }

   /* 3. Descriptor-buffer multi-draw deferral + subrect CmdClearAttachments
    *    deferral & fusion with Draw 0. */
   {
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      struct hk_image *img = calloc(1, sizeof(*img));
      struct hk_image_view *iview = calloc(1, sizeof(*iview));
      CHECK(pdev && dev && cmd && vdm_cs && vs_api && fs_api && img && iview);

      dev->dev.chip = AGX_CHIP_G17P;
      dev->vk.physical = &pdev->vk;
      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd->sync.in_pass = true;
      cmd->sync.pass_vdm = vdm_cs;
      cmd->current_cs.gfx = vdm_cs;
      vdm_cs->g17p_pass_begins = true;

      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->vk.extent = (VkExtent3D){128, 128, 1};
      img->vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .width_px = 128,
         .height_px = 128,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .policy = AIL_LAYOUT_POLICY_LEGACY,
         .format = PIPE_FORMAT_R8G8B8A8_SRGB,
         .renderable = true,
      };
      iview->vk.image = &img->vk;
      iview->vk.format = VK_FORMAT_R8G8B8A8_SRGB;
      iview->plane_count = 1;
      iview->planes[0].eot_pbe_valid = true;

      vs_api->vk.stage = MESA_SHADER_VERTEX;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vs;
      fs_api->variants[0].fs2cs_nir = fs_tex;
      fs_api->variants[0].b.info.nr_gprs = 24;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x1;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_rendering_state *render = &cmd->state.gfx.render;
      render->layer_count = 1;
      render->tilebuffer.nr_samples = 1;
      render->color_att_count = 1;
      render->area = (VkRect2D){{0, 0}, {128, 128}};
      render->color_att[0].iview = iview;
      render->color_att[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      render->color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
      dyn->rs.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      dyn->vp.viewport_count = 1;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
      dyn->vp.scissor_count = 1;
      dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {32, 64}};
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->ms.sample_mask = 1;
      dyn->cb.color_write_enables = 0x1;
      dyn->cal.color_map[0] = 0;
      dyn->cb.attachments[0].write_mask = 0xf;
      dyn->cb.attachments[0].blend_enable = true;
      dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
      dyn->cb.attachments[0].dst_color_blend_factor =
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      dyn->cb.attachments[0].src_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
      dyn->cb.attachments[0].dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      /* (3a) Subrect clear deferral on compressed R8G8B8A8_SRGB LOAD_OP_LOAD. */
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{4, 8}, {28, 56}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      CHECK(hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));
      CHECK(cmd->state.fs2cs.pending_clear);
      CHECK(!cmd->state.fs2cs.pending);
      CHECK(cmd->state.fs2cs.pending_clear_x0 == 4 &&
            cmd->state.fs2cs.pending_clear_y0 == 8 &&
            cmd->state.fs2cs.pending_clear_x1 == 32 &&
            cmd->state.fs2cs.pending_clear_y1 == 64);

      /* Second subrect clear while pending_clear is set refuses deferral. */
      CHECK(!hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));

      /* Blended 6-vert TRI_LIST draw with descriptor buffers active fuses with
       * pending_clear and stays multi-draw eligible. */
      cmd->state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.root.sets[0] = 0x10000;
      cmd->state.gfx.descriptors.set_sizes[0] = 0x400;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending && cmd->state.fs2cs.pending_clear);
      CHECK(cmd->state.fs2cs.draw_count == 1);
      CHECK(cmd->state.fs2cs.multidraw_eligible);

      /* State change snapshots Draw 0's descriptor-buffer state without
       * flushing, then Draw 1 defers with updated offset. */
      hk_fs2cs_before_state_change(cmd);
      CHECK(cmd->state.fs2cs.pending && cmd->state.fs2cs.last_draw_captured);
      CHECK(cmd->state.fs2cs.multidraw != NULL);

      cmd->state.gfx.descriptors.root.sets[0] = 0x20000;
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.draw_count == 2);

      /* Push descriptors still refuse multi-draw eligibility. */
      cmd->state.fs2cs.pending = false;
      cmd->state.fs2cs.pending_clear = false;
      cmd->state.fs2cs.draw_count = 0;
      cmd->state.fs2cs.last_draw_captured = false;
      cmd->state.gfx.descriptors.push_active = BITFIELD_BIT(0);
      CHECK(hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));
      CHECK(!cmd->state.fs2cs.multidraw_eligible);
      CHECK(!hk_fs2cs_try_defer_draw(cmd, false, 6, 1, 0, 0, 0));

      /* (3b) Fail-closed subrect clear cases: LOAD_OP_CLEAR, empty clipped
       * rect, and AGX2 compressed image. */
      cmd->state.fs2cs.pending = false;
      cmd->state.fs2cs.pending_clear = false;
      cmd->state.gfx.descriptors.push_active = 0;

      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(!hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));
      CHECK(!cmd->state.fs2cs.pending_clear);
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

      const VkClearRect oob_rect = {
         .rect = {{200, 200}, {16, 16}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      CHECK(!hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &oob_rect));

      dev->dev.chip = AGX_CHIP_G13G;
      CHECK(!hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));
      img->planes[0].layout.compressed = false;
      CHECK(hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));
      CHECK(cmd->state.fs2cs.pending_clear);

      free(cmd->state.fs2cs.multidraw);
      free(iview);
      free(img);
      free(fs_api);
      free(vs_api);
      free(vdm_cs);
      free(cmd);
      free(dev);
      free(pdev);
   }

   ralloc_free(vs);
   ralloc_free(fs_tex);
}

static void
check_fs2cs_unblock_paths(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* 1. primitive_restart requires indexed == 1 and changes the canonical key. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 1500,
         .fs_id = 1501,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .indexed = 0,
         .primitive_restart = 1,
         .pbe_set = 2,
         .rts = {{
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0xf,
            .fs_loc = 0,
         }},
      };
      CHECK(hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, NULL) == NULL);

      key.indexed = 1;
      struct hk_fs2cs_key key_nopr = key;
      key_nopr.primitive_restart = 0;
      uint8_t b_pr[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      uint8_t b_nopr[HK_FS2CS_PREFUSION_KEY_MAX_BYTES];
      const size_t n_pr = hk_fs2cs_pack_canonical_key(&key, b_pr, sizeof(b_pr));
      const size_t n_nopr =
         hk_fs2cs_pack_canonical_key(&key_nopr, b_nopr, sizeof(b_nopr));
      CHECK(n_pr > 0 && n_pr == n_nopr);
      CHECK(memcmp(b_pr, b_nopr, n_pr) != 0);
   }

   /* 2. Indexed primitive_restart NIR construction and AGX3B compilation for
    *    2-tri (num_verts = 3, 4, 6) and multi-tri across LIST/STRIP/FAN on
    *    both scalar PBE and compressed block-store. */
   {
      const struct {
         uint8_t num_verts;
         uint8_t topo;
         uint8_t block_fmt;
      } cases[] = {
         {3, HK_FS2CS_TOPO_TRI_LIST, HK_FS2CS_BLOCK_NONE},
         {4, HK_FS2CS_TOPO_TRI_STRIP, HK_FS2CS_BLOCK_NONE},
         {4, HK_FS2CS_TOPO_TRI_FAN, HK_FS2CS_BLOCK_NONE},
         {6, HK_FS2CS_TOPO_TRI_LIST, HK_FS2CS_BLOCK_NONE},
         {3, HK_FS2CS_TOPO_TRI_LIST, HK_FS2CS_BLOCK_SRGBA8_4},
         {4, HK_FS2CS_TOPO_TRI_STRIP, HK_FS2CS_BLOCK_SRGBA8_4},
         {4, HK_FS2CS_TOPO_TRI_FAN, HK_FS2CS_BLOCK_SRGBA8_4},
         {6, HK_FS2CS_TOPO_TRI_LIST, HK_FS2CS_BLOCK_SRGBA8_4},
         {HK_FS2CS_NUM_VERTS_MULTI_TRI, HK_FS2CS_TOPO_TRI_LIST,
          HK_FS2CS_BLOCK_NONE},
         {HK_FS2CS_NUM_VERTS_MULTI_TRI, HK_FS2CS_TOPO_TRI_STRIP,
          HK_FS2CS_BLOCK_SRGBA8_4},
         {HK_FS2CS_NUM_VERTS_MULTI_TRI, HK_FS2CS_TOPO_TRI_FAN,
          HK_FS2CS_BLOCK_SRGBA8_4},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct hk_fs2cs_key key = {
            .vs_id = 1510 + i,
            .fs_id = 1530 + i,
            .num_verts = cases[i].num_verts,
            .topology = cases[i].topo,
            .rt_count = 1,
            .indexed = 1,
            .primitive_restart = 1,
            .needs_dst_read = cases[i].block_fmt != HK_FS2CS_BLOCK_NONE ? 1 : 0,
            .block_fmt = cases[i].block_fmt,
            .pbe_set = 2,
            .rts = {{
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = cases[i].block_fmt != HK_FS2CS_BLOCK_NONE ? 1 : 0,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ZERO,
            }},
         };
         nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, NULL);
         CHECK(cs != NULL);

         /* Multi-tri primitive_restart must contain a rolled adv_loop. */
         if (cases[i].num_verts == HK_FS2CS_NUM_VERTS_MULTI_TRI) {
            unsigned dont_unroll_loops = 0;
            nir_function_impl *impl = nir_shader_get_entrypoint(cs);
            foreach_list_typed(nir_cf_node, n, node, &impl->body) {
               if (n->type == nir_cf_node_loop &&
                   nir_cf_node_as_loop(n)->control ==
                      nir_loop_control_dont_unroll)
                  dont_unroll_loops++;
               else if (n->type == nir_cf_node_if) {
                  nir_if *nif = nir_cf_node_as_if(n);
                  foreach_list_typed(nir_cf_node, ln, node, &nif->then_list) {
                     if (ln->type == nir_cf_node_loop &&
                         nir_cf_node_as_loop(ln)->control ==
                            nir_loop_control_dont_unroll)
                        dont_unroll_loops++;
                  }
               }
            }
            CHECK(dont_unroll_loops >= 1);
         }

         /* Compile pure-ALU compressed block-store cases to AGX3B binary on
          * G15+CProg and G17P and confirm full occupancy (<=104 GPRs, 0 spills). */
         if (cases[i].block_fmt != HK_FS2CS_BLOCK_NONE) {
            nir_builder cfb = nir_builder_init_simple_shader(
               MESA_SHADER_FRAGMENT, &agx_nir_options, "pr_compile_fs");
            nir_store_output(
               &cfb, nir_imm_vec4(&cfb, 0.25f, 0.5f, 0.75f, 1.0f),
               nir_imm_int(&cfb, 0),
               .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
               .write_mask = 0xf, .src_type = nir_type_float32);
            nir_shader_gather_info(cfb.shader, cfb.impl);
            struct hk_fs2cs_key ckey = key;
            ckey.needs_dst_read = 0;
            ckey.rts[0].blend_enable = 0;
            nir_shader *ccs =
               hk_nir_build_fs2cs(vs, cfb.shader, &ckey, vbo_rs, NULL);
            CHECK(ccs != NULL);
            const enum agx_chip chips[2] = {AGX_CHIP_G15G, AGX_CHIP_G17P};
            for (unsigned c = 0; c < 2; ++c) {
               nir_shader *cl = nir_shader_clone(NULL, ccs);
               nir_function_impl *impl = nir_shader_get_entrypoint(cl);
               nir_builder rb = nir_builder_create(impl);
               nir_foreach_block(blk, impl) {
                  nir_foreach_instr_safe(instr, blk) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic == nir_intrinsic_load_root_agx) {
                        rb.cursor = nir_before_instr(instr);
                        nir_def_replace(
                           &intr->def,
                           nir_load_preamble(&rb, 1, 64, .base = 0));
                     } else if (intr->intrinsic ==
                                nir_intrinsic_bindless_image_agx) {
                        rb.cursor = nir_before_instr(instr);
                        nir_intrinsic_set_desc_set(
                           intr, 4 * nir_intrinsic_desc_set(intr));
                        const unsigned rec =
                           nir_src_as_uint(intr->src[0]) /
                           sizeof(struct hk_native_pbe_descriptor);
                        nir_src_rewrite(&intr->src[0], nir_imm_int(&rb, rec));
                     }
                  }
               }
               agx_preprocess_nir_native(cl, chips[c]);
               struct agx_shader_key akey = {0};
               akey.dev.chip = chips[c];
               akey.dev.encoding = AGX_ISA_ENCODING_AGX3B;
               akey.reserved_preamble = 64;
               akey.g17p_native_uniforms = true;
               akey.agx3_native_cprog = true;
               akey.agx3_cprog_require_qualified = true;
               akey.agx3_cprog_max_spill_B = 16384u;
               akey.agx3_cprog_max_local_B = 32768u;
               akey.agx3_cprog_reject_tex_state = true;
               struct agx_shader_part part = {0};
               if (!agx_compile_shader_nir(cl, &akey, &part)) {
                  fprintf(stderr,
                          "primitive_restart compile fail i=%u chip=%s: %s\n",
                          i, agx_chip_name(chips[c]),
                          agx_last_compile_refusal());
                  CHECK(false);
               }
               CHECK(part.binary != NULL && part.info.binary_size > 16);
               CHECK(hk_fs2cs_block_store_cs_ok(part.info.nr_gprs,
                                                part.info.scratch_size,
                                                part.info.stats.spills,
                                                part.info.stats.fills));
               free(part.binary);
               ralloc_free(cl);
            }
            ralloc_free(ccs);
            ralloc_free(cfb.shader);
         }
         ralloc_free(cs);
      }
   }

   /* 3. hk_fs2cs_try_defer_draw + hk_fs2cs_try_defer_begin_clear admission:
    *    multi-viewport/scissor (>= 1 admitted, 0 refused), primitiveRestartEnable
    *    admitted on indexed draws, and LOAD_OP_CLEAR begin-clear deferral. */
   {
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      struct hk_image *img = calloc(1, sizeof(*img));
      struct hk_image_view *iview = calloc(1, sizeof(*iview));
      CHECK(pdev && dev && cmd && vdm_cs && vs_api && fs_api && img && iview);

      dev->dev.chip = AGX_CHIP_G15G;
      dev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      dev->vk.physical = &pdev->vk;
      cmd->vk.base.device = &dev->vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd->sync.in_pass = true;
      cmd->sync.pass_vdm = vdm_cs;
      cmd->current_cs.gfx = vdm_cs;
      vdm_cs->g17p_pass_begins = true;

      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->vk.extent = (VkExtent3D){128, 128, 1};
      img->vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .width_px = 128,
         .height_px = 128,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .policy = AIL_LAYOUT_POLICY_LEGACY,
         .format = PIPE_FORMAT_R8G8B8A8_SRGB,
         .renderable = true,
      };
      iview->vk.image = &img->vk;
      iview->vk.format = VK_FORMAT_R8G8B8A8_SRGB;
      iview->plane_count = 1;
      iview->planes[0].eot_pbe_valid = true;

      vs_api->vk.stage = MESA_SHADER_VERTEX;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vs;
      fs_api->variants[0].fs2cs_nir = fs_tex;
      fs_api->variants[0].b.info.nr_gprs = 24;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x1;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_rendering_state *render = &cmd->state.gfx.render;
      render->layer_count = 1;
      render->tilebuffer.nr_samples = 1;
      render->color_att_count = 1;
      render->area = (VkRect2D){{0, 0}, {64, 64}};
      render->color_att[0].iview = iview;
      render->color_att[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      render->color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
      dyn->rs.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      dyn->vp.viewport_count = 2;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
      dyn->vp.scissor_count = 2;
      dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->ms.sample_mask = 1;
      dyn->cb.color_write_enables = 0x1;
      dyn->cal.color_map[0] = 0;
      dyn->cb.attachments[0].write_mask = 0xf;
      dyn->cb.attachments[0].blend_enable = true;
      dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
      dyn->cb.attachments[0].dst_color_blend_factor =
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      dyn->cb.attachments[0].src_alpha_blend_factor = VK_BLEND_FACTOR_ONE;
      dyn->cb.attachments[0].dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->ia.primitive_restart_enable = true;

      /* (3a) Multi-viewport/scissor (>= 1) + primitiveRestartEnable admitted. */
      CHECK(hk_fs2cs_try_defer_draw(cmd, true, 6, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending);
      cmd->state.fs2cs.pending = false;
      cmd->state.fs2cs.draw_count = 0;

      dyn->vp.viewport_count = 16;
      dyn->vp.scissor_count = 16;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      CHECK(hk_fs2cs_try_defer_draw(cmd, true, 10, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending);
      cmd->state.fs2cs.pending = false;
      cmd->state.fs2cs.draw_count = 0;

      /* Zero viewports or scissors must still be refused. */
      dyn->vp.viewport_count = 0;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, true, 6, 1, 0, 0, 0));
      dyn->vp.viewport_count = 1;
      dyn->vp.scissor_count = 0;
      CHECK(!hk_fs2cs_try_defer_draw(cmd, true, 6, 1, 0, 0, 0));
      dyn->vp.scissor_count = 1;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      /* (3b) hk_fs2cs_try_defer_begin_clear: LOAD_OP_CLEAR only, respects
       *      coalescing_clear_vdm and pending_clear, and fuses cleanly with
       *      unaligned incomplete renderArea Draw 0. */
      const VkClearAttachment catt = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}}},
      };
      const VkClearRect crect = {
         .rect = {{4, 8}, {28, 56}},
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      render->area = crect.rect;
      dyn->vp.scissors[0] = crect.rect;

      /* Refused when load_op != LOAD_OP_CLEAR. */
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(!hk_fs2cs_try_defer_begin_clear(cmd, &catt, &crect));
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(!hk_fs2cs_try_defer_begin_clear(cmd, &catt, &crect));

      /* Refused when coalescing_clear_vdm is active. */
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      cmd->state.coalescing_clear_vdm = true;
      CHECK(!hk_fs2cs_try_defer_begin_clear(cmd, &catt, &crect));
      cmd->state.coalescing_clear_vdm = false;

      /* Admitted for LOAD_OP_CLEAR; sets pending_clear_from_begin_rendering. */
      CHECK(hk_fs2cs_try_defer_begin_clear(cmd, &catt, &crect));
      CHECK(cmd->state.fs2cs.pending_clear);
      CHECK(cmd->state.fs2cs.pending_clear_from_begin_rendering);
      CHECK(cmd->state.fs2cs.pending_clear_x0 == 4 &&
            cmd->state.fs2cs.pending_clear_y0 == 8 &&
            cmd->state.fs2cs.pending_clear_x1 == 32 &&
            cmd->state.fs2cs.pending_clear_y1 == 64);

      /* Second begin clear or CmdClearAttachments while pending refuses. */
      CHECK(!hk_fs2cs_try_defer_begin_clear(cmd, &catt, &crect));
      CHECK(!hk_fs2cs_try_defer_clear(cmd, 1, &catt, 1, &crect));

      /* Draw 0 defers cleanly with pending_clear_from_begin_rendering. */
      CHECK(hk_fs2cs_try_defer_draw(cmd, true, 6, 1, 0, 0, 0));
      CHECK(cmd->state.fs2cs.pending && cmd->state.fs2cs.pending_clear &&
            cmd->state.fs2cs.pending_clear_from_begin_rendering);

      free(iview);
      free(img);
      free(fs_api);
      free(vs_api);
      free(vdm_cs);
      free(cmd);
      free(dev);
      free(pdev);
   }

   ralloc_free(vs);
   ralloc_free(fs_tex);
}

int
main(void)
{
   /* The driver reads these once. */
   char stats_path[] = "/tmp/hk-fs2cs-stats-XXXXXX";
   const int stats_fd = mkstemp(stats_path);
   CHECK(stats_fd >= 0);
   close(stats_fd);
   setenv("HK_FS2CS_STATS", "true", 1);
   setenv("HK_FS2CS_STATS_FILE", stats_path, 1);

   glsl_type_singleton_init_or_ref();

   check_vs_eligibility();
   check_fs_eligibility();
   check_build_1tri_affine_txl_and_unswizzle();
   check_build_2tri_strip_fan_and_list();
   check_build_non_uniform_fallback_and_affine_ddx();
   check_back_face_agx_lowering();
   check_2tri_overlap_order_t1_wins();
   check_varying_primitive_id_strip();
   check_flat_f16_varying_narrowing();
   check_frag_coord_center();
   check_depth_clamp_and_clip_separation();
   check_mrt_and_color_map_remapping();
   check_blend_and_partial_writemask();
   check_clear_color_normalization();
   check_m5_indexed_read_abi();
   check_attachment_layout_feedback_guard();
   check_cs_coalesceable_guards();
   check_lod_bias_min_lod_lowering();
   check_fs2cs_raster_and_deriv_regressions();
   check_unwritten_rt_suppression();
   check_agx3b_block_store_and_chip_support();
   check_agx2_raw_tex_desc_and_chip_gate();
   check_agx2_legacy_vbo_lowering();
   check_d3d_float_rt_rtz();
   check_agx2_tex_extent_unpack();
   check_agx2_precomp_direct_cs_preserves_open_fs2cs();
   check_fs2cs_audit_regressions();
   check_fs2cs_read_img_scope();
   check_fs2cs_buffer_active_cdm_ro_paired();
   check_agx3b_block_store_rmw_draw_shape();
   check_agx3b_2mrt_block_store();
   check_agx3b_uncompressed_tail_mip();
   check_app_shader_internal_and_slow_loop_unroll();
   check_multi_tri_nir_and_canonical_key();
   check_multidraw_and_multitri_deferral();
   check_2tri_rmw_subrect_clear_and_descbuf();
   check_fs2cs_unblock_paths();
   check_ds_untouched_predicates();
   check_ds_footprint_pruning_and_reuse();
   check_ro_stencil_nir_and_r8g8_block_store();
   check_stats_of_refusals(stats_path);
   check_limits();

   unlink(stats_path);
   glsl_type_singleton_decref();
   return 0;
}
