/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "hk_fs2cs.h"
#include "hk_shader.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fs2cs_nir_counts {
   unsigned tex_tex;
   unsigned tex_txl;
   unsigned tex_txd;
   unsigned shuffle_xor;
   unsigned load_gid;
   unsigned load_lid_idx;
   unsigned bindless_image_store;
   unsigned store_output;
   unsigned load_interp;
   unsigned load_vid;
   unsigned ddx_ddy;
   unsigned ifs;
   unsigned pbe_desc_set_matches;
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
            if (instr->type == nir_instr_type_tex) {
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

/* Build a standard fullscreen triangle/quad VS:
 *   pos = vec4(u * 2 - 1, v * 2 - 1, 0, 1)
 *   VAR0.xy = vec2(u, v)
 */
static nir_shader *
make_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fs2cs_vs");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *u = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *v = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *pos = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, u, 2.0f), -1.0f),
                           nir_fadd_imm(&b, nir_fmul_imm(&b, v, 2.0f), -1.0f),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_io_semantics pos_sem = {
      .location = VARYING_SLOT_POS,
      .num_slots = 1,
   };
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);

   nir_io_semantics uv_sem = {
      .location = VARYING_SLOT_VAR0,
      .num_slots = 1,
   };
   nir_store_output(&b, nir_vec2(&b, u, v), nir_imm_int(&b, 0),
                    .io_semantics = uv_sem, .write_mask = 0x3,
                    .src_type = nir_type_float32);

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_fullscreen_vs");
   return b.shader;
}

/* Build a 2D texture-sampling FS with either affine UV, non-affine UV (uv*uv),
 * or explicit ddx/ddy on affine UV. */
enum test_fs_mode {
   TEST_FS_AFFINE_TEX = 0,
   TEST_FS_NON_AFFINE_TEX,
   TEST_FS_AFFINE_DDX_DDY,
   TEST_FS_UINT_SOLID,
};

static nir_shader *
make_test_fs(enum test_fs_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs_fs");
   nir_def *color;

   if (mode == TEST_FS_UINT_SOLID) {
      color = nir_imm_ivec4(&b, 1, 2, 3, 4);
   } else {
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_io_semantics uv_sem = {
         .location = VARYING_SLOT_VAR0,
         .num_slots = 1,
      };
      nir_def *uv = nir_load_interpolated_input(
         &b, 2, 32, bary, nir_imm_int(&b, 0), .io_semantics = uv_sem,
         .dest_type = nir_type_float32);

      if (mode == TEST_FS_AFFINE_DDX_DDY) {
         nir_def *dx = nir_ddx(&b, uv);
         nir_def *dy = nir_ddy(&b, uv);
         color = nir_vec4(&b, nir_channel(&b, dx, 0), nir_channel(&b, dx, 1),
                          nir_channel(&b, dy, 0), nir_channel(&b, dy, 1));
      } else {
         nir_def *coord =
            (mode == TEST_FS_NON_AFFINE_TEX) ? nir_fmul(&b, uv, uv) : uv;
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[1] = nir_tex_src_for_ssa(
            nir_tex_src_texture_handle,
            nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0));
         tex->src[2] = nir_tex_src_for_ssa(
            nir_tex_src_sampler_handle,
            nir_bindless_sampler_agx(&b, nir_imm_int(&b, 0),
                                     nir_imm_intN_t(&b, 0, 16), .desc_set = 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         color = &tex->def;
      }
   }

   nir_io_semantics out_sem = {
      .location = FRAG_RESULT_DATA0,
      .num_slots = 1,
   };
   nir_store_output(&b, color, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf,
                    .src_type = mode == TEST_FS_UINT_SOLID ? nir_type_uint32
                                                           : nir_type_float32);

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_test_fs");
   return b.shader;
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
      .rt_base_type = HK_FS2CS_RT_FLOAT,
      .pbe_set = 2,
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
         .rt_base_type = HK_FS2CS_RT_FLOAT,
         .pbe_set = 3,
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

   /* Indexed 2-tri list (6 verts) targeting UINT RT: full_cover is statically
    * false so dead_cf drops the fast branch and keeps the general path. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 30,
         .fs_id = 31,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 1,
         .rt_base_type = HK_FS2CS_RT_UINT,
         .pbe_set = 1,
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_uint, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.shuffle_xor == 0);
      CHECK(c.bindless_image_store == 1);
      CHECK(c.pbe_desc_set_matches == 1);
      CHECK(c.last_store_type == nir_type_uint32);
      CHECK(c.store_output == 0);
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
         .rt_base_type = HK_FS2CS_RT_FLOAT,
         .pbe_set = 2,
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
         .rt_base_type = HK_FS2CS_RT_FLOAT,
         .pbe_set = 2,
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
      struct hk_fs2cs_key bad = {.num_verts = 5};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad, vbo_rs, NULL) == NULL);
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
      .rt_base_type = HK_FS2CS_RT_FLOAT,
      .pbe_set = 1,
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
      .rt_base_type = HK_FS2CS_RT_UINT,
      .pbe_set = 1,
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
      .rt_base_type = HK_FS2CS_RT_FLOAT,
      .pbe_set = 1,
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
      .rt_base_type = HK_FS2CS_RT_FLOAT,
      .pbe_set = 1,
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

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   check_vs_eligibility();
   check_fs_eligibility();
   check_build_1tri_affine_txl_and_unswizzle();
   check_build_2tri_strip_fan_and_list();
   check_build_non_uniform_fallback_and_affine_ddx();
   check_back_face_agx_lowering();
   check_2tri_overlap_order_t1_wins();
   check_flat_f16_varying_narrowing();
   check_depth_clamp_and_clip_separation();

   glsl_type_singleton_decref();
   return 0;
}
