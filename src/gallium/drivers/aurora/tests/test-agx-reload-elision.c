/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify fullscreen-triangle NIR coverage analysis, unconditional fragment
 * colour output analysis, and first-draw colour tilebuffer reload elision
 * (both positive elision and every negative guard). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static nir_shader *
build_fs_tri_vs(bool cw, float z_val, bool partial)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen-tri-vs");

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *px = nir_u2f32(&b, nir_iand_imm(&b, nir_ishl_imm(&b, vid, 1), 2));
   nir_def *py = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   if (cw) {
      nir_def *tmp = px;
      px = py;
      py = tmp;
   }
   nir_def *scale = nir_imm_float(&b, partial ? 1.0f : 2.0f);
   nir_def *x = nir_fadd_imm(&b, nir_fmul(&b, px, scale), -1.0f);
   nir_def *y = nir_fadd_imm(&b, nir_fmul(&b, py, scale), -1.0f);
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, z_val),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs_quad_strip_vs(bool partial)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen-strip4-vs");

   /* vid 0=(-1,-1), 1=(1,-1), 2=(-1,1), 3=(1,1) (or partial x in [-1, 0]). */
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bx = nir_u2f32(&b, nir_iand_imm(&b, vid, 1));
   nir_def *by = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, vid, 1), 1));
   nir_def *x = nir_fadd_imm(&b, nir_fmul_imm(&b, bx, partial ? 1.0f : 2.0f), -1.0f);
   nir_def *y = nir_fadd_imm(&b, nir_fmul_imm(&b, by, 2.0f), -1.0f);
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs_quad_fan_vs(bool bowtie)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen-fan4-vs");

   nir_def *vid = nir_load_vertex_id(&b);
   /* Fan: 0=(-1,-1), 1=(1,-1), 2=(1,1), 3=(-1,1); bowtie swaps 2 and 3. */
   nir_def *is0 = nir_ieq_imm(&b, vid, 0);
   nir_def *is1 = nir_ieq_imm(&b, vid, 1);
   nir_def *is2 = nir_ieq_imm(&b, vid, 2);
   nir_def *x = nir_bcsel(&b, is0, nir_imm_float(&b, -1.0f),
                          nir_bcsel(&b, is1, nir_imm_float(&b, 1.0f),
                                    nir_bcsel(&b, is2,
                                              nir_imm_float(&b, bowtie ? -1.0f : 1.0f),
                                              nir_imm_float(&b, bowtie ? 1.0f : -1.0f))));
   nir_def *y = nir_bcsel(&b, nir_ior(&b, is0, is1), nir_imm_float(&b, -1.0f),
                          nir_imm_float(&b, 1.0f));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs_verts_vs(const float (*verts)[4], unsigned count, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "%s", name);

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *comp[4];
   for (unsigned c = 0; c < 4; ++c) {
      comp[c] = nir_imm_float(&b, verts[count - 1][c]);
      for (int i = (int)count - 2; i >= 0; --i) {
         nir_def *eq = nir_ieq_imm(&b, vid, (unsigned)i);
         comp[c] = nir_bcsel(&b, eq, nir_imm_float(&b, verts[i][c]), comp[c]);
      }
   }
   nir_def *pos = nir_vec4(&b, comp[0], comp[1], comp[2], comp[3]);
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_vbo_passthrough_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vbo-passthrough-vs");

   nir_variable *in_pos = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec4_type(), "vaPosition");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = BITFIELD64_BIT(VERT_ATTRIB_GENERIC0);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs_quad6_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen-quad6-vs");

   /* 6-vertex TRIANGLES: (-1,-1),(1,-1),(1,1), (-1,-1),(1,1),(-1,1). */
   static const float xs[6] = {-1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f};
   static const float ys[6] = {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f};
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_imm_float(&b, xs[5]);
   nir_def *y = nir_imm_float(&b, ys[5]);
   for (int i = 4; i >= 0; --i) {
      nir_def *eq = nir_ieq_imm(&b, vid, i);
      x = nir_bcsel(&b, eq, nir_imm_float(&b, xs[i]), x);
      y = nir_bcsel(&b, eq, nir_imm_float(&b, ys[i]), y);
   }
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_vbo_unit_quad_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vbo-unit-quad-vs");

   nir_variable *in_pos = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec4_type(), "vaPosition");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_def *p = nir_load_var(&b, in_pos);
   nir_def *x = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channel(&b, p, 0), 2.0f), -1.0f);
   nir_def *y = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channel(&b, p, 1), 2.0f), -1.0f);
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = BITFIELD64_BIT(VERT_ATTRIB_GENERIC0);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_vbo_mvp_quad_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vbo-mvp-quad-vs");

   nir_variable *in_pos = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec4_type(), "vaPosition");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_def *p = nir_load_var(&b, in_pos);
   /* Column-major mat4 in UBO 0 at byte offsets 0, 16, 32, 48. */
   nir_def *c0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                              .align_mul = 16, .range_base = 0, .range = 64);
   nir_def *c1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 16, .range_base = 0, .range = 64);
   nir_def *c2 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 32),
                              .align_mul = 16, .range_base = 0, .range = 64);
   nir_def *c3 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 48),
                              .align_mul = 16, .range_base = 0, .range = 64);
   nir_def *pos = nir_fmul(&b, c0, nir_channel(&b, p, 0));
   pos = nir_fadd(&b, pos, nir_fmul(&b, c1, nir_channel(&b, p, 1)));
   pos = nir_fadd(&b, pos, nir_fmul(&b, c2, nir_channel(&b, p, 2)));
   pos = nir_fadd(&b, pos, nir_fmul(&b, c3, nir_channel(&b, p, 3)));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = BITFIELD64_BIT(VERT_ATTRIB_GENERIC0);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   b.shader->info.num_ubos = 1;
   return b.shader;
}

static nir_shader *
build_color_fs_masked(const uint8_t rt_wmask[PIPE_MAX_COLOR_BUFS],
                      bool discard, bool conditional)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "color-fs");

   nir_def *fc = nir_load_frag_coord(&b);
   if (discard)
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, fc, 0), 1.0f));

   nir_if *nif = NULL;
   if (conditional)
      nif = nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, fc, 0), 1.0f));

   nir_def *c = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (!rt_wmask[rt])
         continue;
      nir_store_output(&b, c, nir_imm_int(&b, 0), .base = rt,
                       .write_mask = rt_wmask[rt],
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }

   if (conditional)
      nir_pop_if(&b, nif);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_color_fs(uint8_t rt_mask, bool discard, bool conditional)
{
   uint8_t rt_wmask[PIPE_MAX_COLOR_BUFS] = {0};
   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (rt_mask & BITFIELD_BIT(rt))
         rt_wmask[rt] = 0xf;
   }
   return build_color_fs_masked(rt_wmask, discard, conditional);
}

static void
check_nir_analyzers(void)
{
   bool z01 = false, zm11 = false;

   nir_shader *vs_ccw = build_fs_tri_vs(false, 0.0f, false);
   CHECK(agx_nir_analyze_fullscreen_tri(vs_ccw, &z01, &zm11) == 1);
   CHECK(z01 && zm11);
   ralloc_free(vs_ccw);

   nir_shader *vs_cw = build_fs_tri_vs(true, -0.5f, false);
   CHECK(agx_nir_analyze_fullscreen_tri(vs_cw, &z01, &zm11) == 2);
   CHECK(!z01 && zm11);
   ralloc_free(vs_cw);

   nir_shader *vs_partial = build_fs_tri_vs(false, 0.0f, true);
   CHECK(agx_nir_analyze_fullscreen_tri(vs_partial, &z01, &zm11) == 0);
   ralloc_free(vs_partial);

   nir_shader *vs_strip4 = build_fs_quad_strip_vs(false);
   CHECK(agx_nir_analyze_fullscreen_quad(vs_strip4, MESA_PRIM_TRIANGLE_STRIP, 4,
                                         &z01, &zm11) == 1);
   CHECK(z01 && zm11);
   ralloc_free(vs_strip4);

   nir_shader *vs_strip4_part = build_fs_quad_strip_vs(true);
   CHECK(agx_nir_analyze_fullscreen_quad(vs_strip4_part, MESA_PRIM_TRIANGLE_STRIP,
                                         4, &z01, &zm11) == 0);
   ralloc_free(vs_strip4_part);

   nir_shader *vs_fan4 = build_fs_quad_fan_vs(false);
   CHECK(agx_nir_analyze_fullscreen_quad(vs_fan4, MESA_PRIM_TRIANGLE_FAN, 4,
                                         &z01, &zm11) == 1);
   CHECK(z01 && zm11);
   ralloc_free(vs_fan4);

   nir_shader *vs_bowtie = build_fs_quad_fan_vs(true);
   CHECK(agx_nir_analyze_fullscreen_quad(vs_bowtie, MESA_PRIM_TRIANGLE_FAN, 4,
                                         &z01, &zm11) == 0);
   ralloc_free(vs_bowtie);

   nir_shader *vs_quad6 = build_fs_quad6_vs();
   CHECK(agx_nir_analyze_fullscreen_quad(vs_quad6, MESA_PRIM_TRIANGLES, 6,
                                         &z01, &zm11) == 1);
   CHECK(z01 && zm11);
   ralloc_free(vs_quad6);

   /* Regression: large half-screen fan/quad along y = x must be rejected
    * despite binary32 cancellation (M +/- 1 rounding to M at M = 2^26).
    * Test both 4-vertex TRIANGLE_FAN and 6-vertex TRIANGLES (0,1,2,0,2,3)
    * across M = 2^26, M = 1e7, M = 2^20, and M = 1e5 (within the 1e6 NDC
    * coordinate bound). */
   static const float halfscreen_scales[] = {
      67108864.0f, /* 2^26 */
      1e7f,
      1048576.0f,  /* 2^20 */
      1e5f,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(halfscreen_scales); ++i) {
      const float m = halfscreen_scales[i];
      const float fan_v[4][4] = {
         {-m, -m, 0.0f, 1.0f},
         { m,  m, 0.0f, 1.0f},
         { m, 3.0f * m, 0.0f, 1.0f},
         {-m,  m, 0.0f, 1.0f},
      };
      const float tri6_v[6][4] = {
         {-m, -m, 0.0f, 1.0f},
         { m,  m, 0.0f, 1.0f},
         { m, 3.0f * m, 0.0f, 1.0f},
         {-m, -m, 0.0f, 1.0f},
         { m, 3.0f * m, 0.0f, 1.0f},
         {-m,  m, 0.0f, 1.0f},
      };
      nir_shader *vs_half_fan = build_fs_verts_vs(fan_v, 4, "halfscreen-fan4");
      CHECK(agx_nir_analyze_fullscreen_quad(vs_half_fan, MESA_PRIM_TRIANGLE_FAN,
                                            4, &z01, &zm11) == 0);
      ralloc_free(vs_half_fan);

      nir_shader *vs_half_q6 = build_fs_verts_vs(tri6_v, 6, "halfscreen-q6");
      CHECK(agx_nir_analyze_fullscreen_quad(vs_half_q6, MESA_PRIM_TRIANGLES,
                                            6, &z01, &zm11) == 0);
      ralloc_free(vs_half_q6);
   }

   /* Regression: ill-conditioned giant quads exceeding the 1e6 NDC bound
    * (M = 2^20 and M = 1e7) are conservatively rejected. */
   static const float extreme_scales[] = {1048576.0f, 1e7f};
   for (unsigned i = 0; i < ARRAY_SIZE(extreme_scales); ++i) {
      const float m = extreme_scales[i];
      const float giant_v[4][4] = {
         {-m, -m, 0.0f, 1.0f},
         { m, -m, 0.0f, 1.0f},
         { m,  m, 0.0f, 1.0f},
         {-m,  m, 0.0f, 1.0f},
      };
      nir_shader *vs_giant = build_fs_verts_vs(giant_v, 4, "giant-fan4");
      CHECK(agx_nir_analyze_fullscreen_quad(vs_giant, MESA_PRIM_TRIANGLE_FAN,
                                            4, &z01, &zm11) == 0);
      ralloc_free(vs_giant);
   }

   /* Regression: near-boundary quads missing [-1, 1]^2 by 1 fp32 ULP or via
    * non-unit w must be rejected, as must near-zero/non-positive w. */
   {
      const float near_miss[4][4] = {
         {-1.0f, -1.0f, 0.0f, 1.0f},
         {1.0f - 1.0f / 8388608.0f, -1.0f, 0.0f, 1.0f},
         {1.0f - 1.0f / 8388608.0f,  1.0f, 0.0f, 1.0f},
         {-1.0f,  1.0f, 0.0f, 1.0f},
      };
      nir_shader *vs_miss = build_fs_verts_vs(near_miss, 4, "near-miss-fan4");
      CHECK(agx_nir_analyze_fullscreen_quad(vs_miss, MESA_PRIM_TRIANGLE_FAN,
                                            4, &z01, &zm11) == 0);
      ralloc_free(vs_miss);

      const float near_miss_w3[4][4] = {
         {-3.0f, -3.0f, 0.0f, 3.0f},
         {3.0f - 1e-6f, -3.0f, 0.0f, 3.0f},
         {3.0f - 1e-6f,  3.0f, 0.0f, 3.0f},
         {-3.0f,  3.0f, 0.0f, 3.0f},
      };
      nir_shader *vs_miss_w3 =
         build_fs_verts_vs(near_miss_w3, 4, "near-miss-w3");
      CHECK(agx_nir_analyze_fullscreen_quad(vs_miss_w3, MESA_PRIM_TRIANGLE_FAN,
                                            4, &z01, &zm11) == 0);
      ralloc_free(vs_miss_w3);

      static const float bad_ws[] = {0.0f, -1.0f, 1e-20f, 1e-10f};
      for (unsigned i = 0; i < ARRAY_SIZE(bad_ws); ++i) {
         const float w = bad_ws[i];
         const float bad_w_v[4][4] = {
            {-1.0f, -1.0f, 0.0f, w},
            { 1.0f, -1.0f, 0.0f, w},
            { 1.0f,  1.0f, 0.0f, w},
            {-1.0f,  1.0f, 0.0f, w},
         };
         nir_shader *vs_bad_w = build_fs_verts_vs(bad_w_v, 4, "bad-w-fan4");
         CHECK(agx_nir_analyze_fullscreen_quad(vs_bad_w, MESA_PRIM_TRIANGLE_FAN,
                                               4, &z01, &zm11) == 0);
         ralloc_free(vs_bad_w);
      }
   }

   /* Legitimate fullscreen quads ([-1,1] with w=3, [-1,3], [-2,2], [-100,100])
    * must still be accepted cleanly. */
   {
      const struct {
         float x0, y0, x1, y1, w;
      } valid_quads[] = {
         {-3.0f, -3.0f, 3.0f, 3.0f, 3.0f},
         {-1.0f, -1.0f, 3.0f, 3.0f, 1.0f},
         {-2.0f, -2.0f, 2.0f, 2.0f, 1.0f},
         {-100.0f, -100.0f, 100.0f, 100.0f, 1.0f},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(valid_quads); ++i) {
         const float x0 = valid_quads[i].x0, y0 = valid_quads[i].y0;
         const float x1 = valid_quads[i].x1, y1 = valid_quads[i].y1;
         const float w = valid_quads[i].w;
         const float fan_v[4][4] = {
            {x0, y0, 0.0f, w},
            {x1, y0, 0.0f, w},
            {x1, y1, 0.0f, w},
            {x0, y1, 0.0f, w},
         };
         const float tri6_v[6][4] = {
            {x0, y0, 0.0f, w}, {x1, y0, 0.0f, w}, {x1, y1, 0.0f, w},
            {x0, y0, 0.0f, w}, {x1, y1, 0.0f, w}, {x0, y1, 0.0f, w},
         };
         nir_shader *vs_ok_fan = build_fs_verts_vs(fan_v, 4, "valid-fan4");
         CHECK(agx_nir_analyze_fullscreen_quad(
                  vs_ok_fan, MESA_PRIM_TRIANGLE_FAN, 4, &z01, &zm11) == 1);
         CHECK(z01 && zm11);
         ralloc_free(vs_ok_fan);

         nir_shader *vs_ok_q6 = build_fs_verts_vs(tri6_v, 6, "valid-q6");
         CHECK(agx_nir_analyze_fullscreen_quad(
                  vs_ok_q6, MESA_PRIM_TRIANGLES, 6, &z01, &zm11) == 1);
         CHECK(z01 && zm11);
         ralloc_free(vs_ok_q6);
      }
   }

   bool uses_discard = false;
   nir_shader *fs_mrt = build_color_fs(0x5, false, false);
   CHECK(agx_nir_analyze_fs_color_outputs(fs_mrt, &uses_discard) == 0x5);
   CHECK(!uses_discard);
   ralloc_free(fs_mrt);

   nir_shader *fs_disc = build_color_fs(0x1, true, false);
   CHECK(agx_nir_analyze_fs_color_outputs(fs_disc, &uses_discard) == 0);
   CHECK(uses_discard);
   ralloc_free(fs_disc);

   nir_shader *fs_cond = build_color_fs(0x1, false, true);
   CHECK(agx_nir_analyze_fs_color_outputs(fs_cond, &uses_discard) == 0);
   CHECK(!uses_discard);
   ralloc_free(fs_cond);

   const uint8_t partial_wmask[PIPE_MAX_COLOR_BUFS] = {0xf, 0x3, 0x7, 0x1};
   nir_shader *fs_partial = build_color_fs_masked(partial_wmask, false, false);
   uint8_t masks[PIPE_MAX_COLOR_BUFS] = {0};
   agx_nir_analyze_fs_color_output_masks(fs_partial, masks, &uses_discard);
   CHECK(!uses_discard);
   CHECK(masks[0] == 0xf && masks[1] == 0x3 && masks[2] == 0x7 &&
         masks[3] == 0x1);
   CHECK(agx_nir_analyze_fs_color_outputs(fs_partial, &uses_discard) == 0x1);
   ralloc_free(fs_partial);
}

static struct pipe_resource *
create_rt_format(struct pipe_screen *screen, enum pipe_format format,
                 unsigned w, unsigned h, unsigned samples)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = w,
      .height0 = h,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rsrc = screen->resource_create(screen, &templ);
   CHECK(rsrc);
   /* Mark level 0 valid so agx_batch_init_state() schedules a colour reload. */
   agx_resource_set_valid(agx_resource(rsrc), 0);
   return rsrc;
}

static struct pipe_resource *
create_rt(struct pipe_screen *screen, unsigned w, unsigned h, unsigned samples)
{
   return create_rt_format(screen, PIPE_FORMAT_R8G8B8A8_UNORM, w, h, samples);
}

static uint32_t
run_first_draw_case(struct pipe_context *pctx, struct pipe_resource *rt0,
                    struct pipe_resource *rt1, void *vs, void *fs,
                    const struct pipe_rasterizer_state *rs_desc,
                    const struct pipe_blend_state *blend_desc,
                    const struct pipe_depth_stencil_alpha_state *zsa_desc,
                    const struct pipe_viewport_state *vp,
                    const struct pipe_scissor_state *ss,
                    unsigned sample_mask, unsigned draw_count)
{
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_framebuffer_state fb = {
      .width = rt0->width0,
      .height = rt0->height0,
      .nr_cbufs = rt1 ? 2 : 1,
   };
   fb.cbufs[0].texture = rt0;
   fb.cbufs[0].format = rt0->format;
   if (rt1) {
      fb.cbufs[1].texture = rt1;
      fb.cbufs[1].format = rt1->format;
   }
   pctx->set_framebuffer_state(pctx, &fb);

   void *rs = pctx->create_rasterizer_state(pctx, rs_desc);
   void *bl = pctx->create_blend_state(pctx, blend_desc);
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, zsa_desc);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bl);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->set_viewport_states(pctx, 0, 1, vp);
   if (ss)
      pctx->set_scissor_states(pctx, 0, 1, ss);
   pctx->set_sample_mask(pctx, sample_mask);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {
      .start = 0,
      .count = draw_count,
   };
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   struct agx_batch *batch = agx_get_batch(ctx);
   const uint32_t load_mask = batch->load;

   pctx->flush(pctx, NULL, 0);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, bl);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   return load_mask;
}

static void
check_draw_elision(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_shader_state vs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_fs_tri_vs(false, 0.0f, false),
   };
   void *vs = pctx->create_vs_state(pctx, &vs_cso);
   struct pipe_shader_state fs0_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_color_fs(0x1, false, false),
   };
   void *fs0 = pctx->create_fs_state(pctx, &fs0_cso);
   struct pipe_shader_state fs01_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_color_fs(0x3, false, false),
   };
   void *fs01 = pctx->create_fs_state(pctx, &fs01_cso);
   struct pipe_shader_state fs_disc_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_color_fs(0x1, true, false),
   };
   void *fs_disc = pctx->create_fs_state(pctx, &fs_disc_cso);

   /* The fullscreen triangle has no vertex inputs, but the driver links the
    * VS prolog from the bound vertex elements state on every draw, as any
    * Gallium frontend guarantees one is bound. */
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(ve);
   pctx->bind_vertex_elements_state(pctx, ve);

   struct pipe_resource *rt0 = create_rt(screen, 128, 64, 1);
   struct pipe_resource *rt1 = create_rt(screen, 128, 64, 1);
   struct pipe_resource *rt_ms = create_rt(screen, 128, 64, 4);

   const struct pipe_rasterizer_state base_rs = {
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .front_ccw = false,
      .cull_face = PIPE_FACE_BACK,
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   const struct pipe_blend_state base_bl = {
      .rt[0] = {.colormask = PIPE_MASK_RGBA},
   };
   const struct pipe_depth_stencil_alpha_state base_zs = {0};
   const struct pipe_viewport_state base_vp = {
      .scale = {64.0f, 32.0f, 0.5f},
      .translate = {64.0f, 32.0f, 0.5f},
   };
   const struct pipe_scissor_state full_ss = {0, 0, 128, 64};

   /* Positive: single-RT opaque fullscreen triangle elides COLOR0 reload. */
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) == 0);

   /* Positive: 4x MSAA full sample mask elides COLOR0 reload. */
   CHECK((run_first_draw_case(pctx, rt_ms, NULL, vs, fs0, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) == 0);

   /* Partial MRT: FS writes only RT0 -> elide COLOR0, keep COLOR1 reload. */
   uint32_t mrt_load = run_first_draw_case(pctx, rt0, rt1, vs, fs0, &base_rs,
                                           &base_bl, &base_zs, &base_vp,
                                           &full_ss, 0xf, 3);
   CHECK((mrt_load & PIPE_CLEAR_COLOR0) == 0);
   CHECK((mrt_load & PIPE_CLEAR_COLOR1) != 0);

   /* Full MRT: FS writes RT0 + RT1 -> elide both reloads. */
   CHECK((run_first_draw_case(pctx, rt0, rt1, vs, fs01, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_COLOR1)) == 0);

   /* Negative: scissor smaller than FB keeps reload. */
   struct pipe_rasterizer_state sc_rs = base_rs;
   sc_rs.scissor = true;
   struct pipe_scissor_state small_ss = {0, 0, 127, 64};
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &sc_rs, &base_bl,
                              &base_zs, &base_vp, &small_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: culled front face keeps reload. */
   struct pipe_rasterizer_state cull_rs = base_rs;
   cull_rs.cull_face = PIPE_FACE_FRONT;
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &cull_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: blending enabled keeps reload. */
   struct pipe_blend_state blend_on = base_bl;
   blend_on.rt[0].blend_enable = true;
   blend_on.rt[0].rgb_func = PIPE_BLEND_ADD;
   blend_on.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
   blend_on.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   blend_on.rt[0].alpha_func = PIPE_BLEND_ADD;
   blend_on.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
   blend_on.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &base_rs, &blend_on,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: partial colormask keeps reload. */
   struct pipe_blend_state mask_rgb = base_bl;
   mask_rgb.rt[0].colormask = PIPE_MASK_RGB;
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &base_rs, &mask_rgb,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: fragment discard keeps reload. */
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs_disc, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: depth test keeps reload. */
   struct pipe_depth_stencil_alpha_state depth_on = base_zs;
   depth_on.depth_enabled = true;
   depth_on.depth_func = PIPE_FUNC_LESS;
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs0, &base_rs, &base_bl,
                              &depth_on, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: partial MSAA sample mask keeps reload. */
   CHECK((run_first_draw_case(pctx, rt_ms, NULL, vs, fs0, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0x3, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Format-aware reload elision: R32_FLOAT (wmask 0x1), R16G16_FLOAT (0x3),
    * and R8G8B8X8_UNORM (0x7) elide reloads when all live channels are written,
    * while missing a live channel preserves the reload. */
   const uint8_t wmask_r_rg[PIPE_MAX_COLOR_BUFS] = {0x1, 0x3};
   struct pipe_shader_state fs_r_rg_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_color_fs_masked(wmask_r_rg, false, false),
   };
   void *fs_r_rg = pctx->create_fs_state(pctx, &fs_r_rg_cso);

   const uint8_t wmask_rgb[PIPE_MAX_COLOR_BUFS] = {0x7};
   struct pipe_shader_state fs_rgb_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_color_fs_masked(wmask_rgb, false, false),
   };
   void *fs_rgb = pctx->create_fs_state(pctx, &fs_rgb_cso);

   struct pipe_resource *rt_r32f =
      create_rt_format(screen, PIPE_FORMAT_R32_FLOAT, 128, 64, 1);
   struct pipe_resource *rt_rg16f =
      create_rt_format(screen, PIPE_FORMAT_R16G16_FLOAT, 128, 64, 1);
   struct pipe_resource *rt_rgbx =
      create_rt_format(screen, PIPE_FORMAT_R8G8B8X8_UNORM, 128, 64, 1);

   /* Positive: R32_FLOAT + R16G16_FLOAT with matching FS masks and colormasks. */
   struct pipe_blend_state bl_r_rg = {
      .independent_blend_enable = true,
      .rt[0] = {.colormask = PIPE_MASK_R},
      .rt[1] = {.colormask = PIPE_MASK_R | PIPE_MASK_G},
   };
   CHECK((run_first_draw_case(pctx, rt_r32f, rt_rg16f, vs, fs_r_rg, &base_rs,
                              &bl_r_rg, &base_zs, &base_vp, &full_ss, 0xf, 3) &
          (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_COLOR1)) == 0);

   /* Positive: R8G8B8X8_UNORM with RGB-only FS output and RGB colormask. */
   CHECK((run_first_draw_case(pctx, rt_rgbx, NULL, vs, fs_rgb, &base_rs,
                              &mask_rgb, &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) == 0);

   /* Negative: R16G16_FLOAT with R-only FS output keeps reload. */
   CHECK((run_first_draw_case(pctx, rt_rg16f, NULL, vs, fs_r_rg, &base_rs,
                              &base_bl, &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: R16G16_FLOAT with R-only blend colormask keeps reload. */
   struct pipe_blend_state bl_r_only = {
      .rt[0] = {.colormask = PIPE_MASK_R},
   };
   CHECK((run_first_draw_case(pctx, rt_rg16f, NULL, vs, fs0, &base_rs,
                              &bl_r_only, &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Negative: RGBA8 with RGB-only FS output keeps reload. */
   CHECK((run_first_draw_case(pctx, rt0, NULL, vs, fs_rgb, &base_rs, &base_bl,
                              &base_zs, &base_vp, &full_ss, 0xf, 3) &
          PIPE_CLEAR_COLOR0) != 0);

   /* Inputless fullscreen quads: 4-vertex TRIANGLE_STRIP, 4-vertex
    * TRIANGLE_FAN, and 6-vertex TRIANGLES all elide COLOR0 reload. */
   {
      struct pipe_shader_state strip_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_fs_quad_strip_vs(false),
      };
      void *vs_strip = pctx->create_vs_state(pctx, &strip_cso);
      struct pipe_shader_state fan_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_fs_quad_fan_vs(false),
      };
      void *vs_fan = pctx->create_vs_state(pctx, &fan_cso);
      struct pipe_shader_state q6_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_fs_quad6_vs(),
      };
      void *vs_q6 = pctx->create_vs_state(pctx, &q6_cso);

      void *rs_cso = pctx->create_rasterizer_state(pctx, &base_rs);
      void *bl_cso = pctx->create_blend_state(pctx, &base_bl);
      void *zs_cso = pctx->create_depth_stencil_alpha_state(pctx, &base_zs);
      struct pipe_framebuffer_state fb = {
         .width = rt0->width0,
         .height = rt0->height0,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = rt0, .format = rt0->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      pctx->bind_rasterizer_state(pctx, rs_cso);
      pctx->bind_blend_state(pctx, bl_cso);
      pctx->bind_depth_stencil_alpha_state(pctx, zs_cso);
      pctx->bind_fs_state(pctx, fs0);
      pctx->set_viewport_states(pctx, 0, 1, &base_vp);
      pctx->set_scissor_states(pctx, 0, 1, &full_ss);
      pctx->set_sample_mask(pctx, 0xf);

      struct {
         void *vs_prog;
         enum mesa_prim mode;
         unsigned count;
      } quad_cases[] = {
         {vs_strip, MESA_PRIM_TRIANGLE_STRIP, 4},
         {vs_fan, MESA_PRIM_TRIANGLE_FAN, 4},
         {vs_q6, MESA_PRIM_TRIANGLES, 6},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(quad_cases); ++i) {
         pctx->bind_vs_state(pctx, quad_cases[i].vs_prog);
         struct pipe_draw_info dinfo = {
            .mode = quad_cases[i].mode,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias d = {
            .start = 0,
            .count = quad_cases[i].count,
         };
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
         CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) == 0);
         pctx->flush(pctx, NULL, 0);
      }

      /* VBO-backed fullscreen quads:
       * (a) [0,1] strip quad with VS pos.xy * 2 - 1
       * (b) Iris-style [0,1] quad with UBO ortho matrix + indexed TRIANGLES(6) */
      struct pipe_shader_state unit_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_vbo_unit_quad_vs(),
      };
      void *vs_unit = pctx->create_vs_state(pctx, &unit_cso);
      struct pipe_shader_state mvp_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_vbo_mvp_quad_vs(),
      };
      void *vs_mvp = pctx->create_vs_state(pctx, &mvp_cso);

      struct pipe_vertex_element ve_pos = {
         .src_offset = 0,
         .src_stride = 12,
         .vertex_buffer_index = 0,
         .src_format = PIPE_FORMAT_R32G32B32_FLOAT,
      };
      void *ve_vbo = pctx->create_vertex_elements_state(pctx, 1, &ve_pos);
      pctx->bind_vertex_elements_state(pctx, ve_vbo);

      const float strip_verts[4][3] = {
         {0.0f, 0.0f, 0.0f},
         {1.0f, 0.0f, 0.0f},
         {0.0f, 1.0f, 0.0f},
         {1.0f, 1.0f, 0.0f},
      };
      struct pipe_resource *vbo_strip = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_IMMUTABLE,
         sizeof(strip_verts));
      CHECK(vbo_strip);
      pipe_buffer_write(pctx, vbo_strip, 0, sizeof(strip_verts), strip_verts);
      struct pipe_vertex_buffer vb = {.buffer.resource = vbo_strip};
      pctx->set_vertex_buffers(pctx, 1, &vb);

      pctx->bind_vs_state(pctx, vs_unit);
      {
         struct pipe_draw_info dinfo = {
            .mode = MESA_PRIM_TRIANGLE_STRIP,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias d = {.start = 0, .count = 4};
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
         CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) == 0);
         pctx->flush(pctx, NULL, 0);
      }

      /* Iris-style [0,1] quad + ortho(0, 1, 0, 1, -1, 1) UBO + indexed 6-vert TRIANGLES */
      const float quad_verts[4][3] = {
         {0.0f, 0.0f, 0.0f},
         {1.0f, 0.0f, 0.0f},
         {1.0f, 1.0f, 0.0f},
         {0.0f, 1.0f, 0.0f},
      };
      const uint16_t quad_idx[6] = {0, 1, 2, 0, 2, 3};
      const float ortho_mvp[16] = {
          2.0f,  0.0f,  0.0f, 0.0f,
          0.0f,  2.0f,  0.0f, 0.0f,
          0.0f,  0.0f, -1.0f, 0.0f,
         -1.0f, -1.0f,  0.0f, 1.0f,
      };
      struct pipe_resource *vbo_quad = pipe_buffer_create(
         screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_IMMUTABLE,
         sizeof(quad_verts));
      struct pipe_resource *ibo_quad = pipe_buffer_create(
         screen, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_IMMUTABLE,
         sizeof(quad_idx));
      CHECK(vbo_quad && ibo_quad);
      pipe_buffer_write(pctx, vbo_quad, 0, sizeof(quad_verts), quad_verts);
      pipe_buffer_write(pctx, ibo_quad, 0, sizeof(quad_idx), quad_idx);

      struct pipe_vertex_buffer vb_quad = {.buffer.resource = vbo_quad};
      pctx->set_vertex_buffers(pctx, 1, &vb_quad);
      struct pipe_constant_buffer cb = {
         .user_buffer = ortho_mvp,
         .buffer_size = sizeof(ortho_mvp),
      };
      pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb);
      pctx->bind_vs_state(pctx, vs_mvp);

      /* Positive: indexed VBO + UBO quad elides COLOR0 reload. */
      {
         struct pipe_draw_info dinfo = {
            .mode = MESA_PRIM_TRIANGLES,
            .index_size = 2,
            .index.resource = ibo_quad,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias d = {.start = 0, .count = 6};
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
         CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) == 0);
         pctx->flush(pctx, NULL, 0);
      }

      /* Negative: primitive restart on indexed draw keeps COLOR0 reload. */
      {
         struct pipe_draw_info dinfo = {
            .mode = MESA_PRIM_TRIANGLES,
            .index_size = 2,
            .primitive_restart = true,
            .restart_index = 0xffff,
            .index.resource = ibo_quad,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias d = {.start = 0, .count = 6};
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
         CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
         pctx->flush(pctx, NULL, 0);
      }

      /* Negative: partial VBO quad keeps COLOR0 reload. */
      const float half_mvp[16] = {
          1.0f,  0.0f,  0.0f, 0.0f,
          0.0f,  2.0f,  0.0f, 0.0f,
          0.0f,  0.0f, -1.0f, 0.0f,
         -1.0f, -1.0f,  0.0f, 1.0f,
      };
      struct pipe_constant_buffer cb_half = {
         .user_buffer = half_mvp,
         .buffer_size = sizeof(half_mvp),
      };
      pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb_half);
      {
         struct pipe_draw_info dinfo = {
            .mode = MESA_PRIM_TRIANGLES,
            .index_size = 2,
            .index.resource = ibo_quad,
            .instance_count = 1,
         };
         struct pipe_draw_start_count_bias d = {.start = 0, .count = 6};
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
         CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
         pctx->flush(pctx, NULL, 0);
      }

      /* Draw-time regression: RyanTheTide's M = 2^26 half-screen fan/quad
       * counterexample (both 4-vertex TRIANGLE_FAN and 6-vertex TRIANGLES
       * 012023), plus M = 2^20, M = 1e7, M = 1e5, and 1-ULP near-boundary miss
       * must NOT elide COLOR0 reload; legitimate [-1,3], [-2,2], [-100,100]
       * fullscreen quads STILL elide COLOR0 reload. */
      {
         pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, NULL);
         pctx->set_vertex_buffers(pctx, 0, NULL);
         pctx->bind_vertex_elements_state(pctx, ve);

         static const float bad_scales[] = {
            67108864.0f, /* 2^26 */
            1048576.0f,  /* 2^20 */
            1e7f,
            1e5f,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(bad_scales); ++i) {
            const float m = bad_scales[i];
            const float fan_v[4][4] = {
               {-m, -m, 0.0f, 1.0f},
               { m,  m, 0.0f, 1.0f},
               { m, 3.0f * m, 0.0f, 1.0f},
               {-m,  m, 0.0f, 1.0f},
            };
            const float tri6_v[6][4] = {
               {-m, -m, 0.0f, 1.0f},
               { m,  m, 0.0f, 1.0f},
               { m, 3.0f * m, 0.0f, 1.0f},
               {-m, -m, 0.0f, 1.0f},
               { m, 3.0f * m, 0.0f, 1.0f},
               {-m,  m, 0.0f, 1.0f},
            };
            struct pipe_shader_state f_cso = {
               .type = PIPE_SHADER_IR_NIR,
               .ir.nir = build_fs_verts_vs(fan_v, 4, "draw-half-fan4"),
            };
            void *vs_hf = pctx->create_vs_state(pctx, &f_cso);
            pctx->bind_vs_state(pctx, vs_hf);
            struct pipe_draw_info df = {
               .mode = MESA_PRIM_TRIANGLE_FAN,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d4 = {.start = 0, .count = 4};
            pctx->draw_vbo(pctx, &df, 0, NULL, &d4, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
            pctx->flush(pctx, NULL, 0);
            pctx->bind_vs_state(pctx, NULL);
            pctx->delete_vs_state(pctx, vs_hf);

            struct pipe_shader_state q_cso = {
               .type = PIPE_SHADER_IR_NIR,
               .ir.nir = build_fs_verts_vs(tri6_v, 6, "draw-half-q6"),
            };
            void *vs_hq = pctx->create_vs_state(pctx, &q_cso);
            pctx->bind_vs_state(pctx, vs_hq);
            struct pipe_draw_info dq = {
               .mode = MESA_PRIM_TRIANGLES,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d6 = {.start = 0, .count = 6};
            pctx->draw_vbo(pctx, &dq, 0, NULL, &d6, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
            pctx->flush(pctx, NULL, 0);
            pctx->bind_vs_state(pctx, NULL);
            pctx->delete_vs_state(pctx, vs_hq);
         }

         /* Near-boundary 1-ULP miss keeps COLOR0 reload. */
         {
            const float miss_v[4][4] = {
               {-1.0f, -1.0f, 0.0f, 1.0f},
               {1.0f - 1.0f / 8388608.0f, -1.0f, 0.0f, 1.0f},
               {1.0f - 1.0f / 8388608.0f,  1.0f, 0.0f, 1.0f},
               {-1.0f,  1.0f, 0.0f, 1.0f},
            };
            struct pipe_shader_state m_cso = {
               .type = PIPE_SHADER_IR_NIR,
               .ir.nir = build_fs_verts_vs(miss_v, 4, "draw-miss-fan4"),
            };
            void *vs_m = pctx->create_vs_state(pctx, &m_cso);
            pctx->bind_vs_state(pctx, vs_m);
            struct pipe_draw_info dm = {
               .mode = MESA_PRIM_TRIANGLE_FAN,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d4 = {.start = 0, .count = 4};
            pctx->draw_vbo(pctx, &dm, 0, NULL, &d4, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
            pctx->flush(pctx, NULL, 0);
            pctx->bind_vs_state(pctx, NULL);
            pctx->delete_vs_state(pctx, vs_m);
         }

         /* Legitimate fullscreen quads ([-1,3], [-2,2], [-100,100]) still
          * elide COLOR0 reload. */
         const struct {
            float x0, y0, x1, y1;
         } ok_quads[] = {
            {-1.0f, -1.0f, 3.0f, 3.0f},
            {-2.0f, -2.0f, 2.0f, 2.0f},
            {-100.0f, -100.0f, 100.0f, 100.0f},
         };
         for (unsigned i = 0; i < ARRAY_SIZE(ok_quads); ++i) {
            const float x0 = ok_quads[i].x0, y0 = ok_quads[i].y0;
            const float x1 = ok_quads[i].x1, y1 = ok_quads[i].y1;
            const float fan_v[4][4] = {
               {x0, y0, 0.0f, 1.0f},
               {x1, y0, 0.0f, 1.0f},
               {x1, y1, 0.0f, 1.0f},
               {x0, y1, 0.0f, 1.0f},
            };
            struct pipe_shader_state ok_cso = {
               .type = PIPE_SHADER_IR_NIR,
               .ir.nir = build_fs_verts_vs(fan_v, 4, "draw-ok-fan4"),
            };
            void *vs_ok = pctx->create_vs_state(pctx, &ok_cso);
            pctx->bind_vs_state(pctx, vs_ok);
            struct pipe_draw_info dok = {
               .mode = MESA_PRIM_TRIANGLE_FAN,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d4 = {.start = 0, .count = 4};
            pctx->draw_vbo(pctx, &dok, 0, NULL, &d4, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) == 0);
            pctx->flush(pctx, NULL, 0);
            pctx->bind_vs_state(pctx, NULL);
            pctx->delete_vs_state(pctx, vs_ok);
         }

         /* VBO-backed M = 2^26 half-screen counterexample (4-vert TRIANGLE_FAN
          * and indexed 6-vert TRIANGLES 012023) keeps COLOR0 reload, while
          * VBO-backed [-100, 100] fullscreen quad elides COLOR0 reload. */
         struct pipe_shader_state pt_cso = {
            .type = PIPE_SHADER_IR_NIR,
            .ir.nir = build_vbo_passthrough_vs(),
         };
         void *vs_pt = pctx->create_vs_state(pctx, &pt_cso);
         struct pipe_vertex_element ve_v4 = {
            .src_offset = 0,
            .src_stride = 16,
            .vertex_buffer_index = 0,
            .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         };
         void *ve_pt = pctx->create_vertex_elements_state(pctx, 1, &ve_v4);
         pctx->bind_vertex_elements_state(pctx, ve_pt);
         pctx->bind_vs_state(pctx, vs_pt);

         const float m26 = 67108864.0f;
         const float bad_vbo_verts[4][4] = {
            {-m26, -m26, 0.0f, 1.0f},
            { m26,  m26, 0.0f, 1.0f},
            { m26, 3.0f * m26, 0.0f, 1.0f},
            {-m26,  m26, 0.0f, 1.0f},
         };
         struct pipe_resource *vbo_bad = pipe_buffer_create(
            screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_IMMUTABLE,
            sizeof(bad_vbo_verts));
         CHECK(vbo_bad);
         pipe_buffer_write(pctx, vbo_bad, 0, sizeof(bad_vbo_verts),
                           bad_vbo_verts);
         struct pipe_vertex_buffer vb_bad = {.buffer.resource = vbo_bad};
         pctx->set_vertex_buffers(pctx, 1, &vb_bad);

         {
            struct pipe_draw_info dinfo = {
               .mode = MESA_PRIM_TRIANGLE_FAN,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d = {.start = 0, .count = 4};
            pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
            pctx->flush(pctx, NULL, 0);
         }
         {
            struct pipe_draw_info dinfo = {
               .mode = MESA_PRIM_TRIANGLES,
               .index_size = 2,
               .index.resource = ibo_quad,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d = {.start = 0, .count = 6};
            pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) != 0);
            pctx->flush(pctx, NULL, 0);
         }

         const float ok100_verts[4][4] = {
            {-100.0f, -100.0f, 0.0f, 1.0f},
            { 100.0f, -100.0f, 0.0f, 1.0f},
            { 100.0f,  100.0f, 0.0f, 1.0f},
            {-100.0f,  100.0f, 0.0f, 1.0f},
         };
         struct pipe_resource *vbo_ok100 = pipe_buffer_create(
            screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_IMMUTABLE,
            sizeof(ok100_verts));
         CHECK(vbo_ok100);
         pipe_buffer_write(pctx, vbo_ok100, 0, sizeof(ok100_verts),
                           ok100_verts);
         struct pipe_vertex_buffer vb_ok100 = {.buffer.resource = vbo_ok100};
         pctx->set_vertex_buffers(pctx, 1, &vb_ok100);
         {
            struct pipe_draw_info dinfo = {
               .mode = MESA_PRIM_TRIANGLES,
               .index_size = 2,
               .index.resource = ibo_quad,
               .instance_count = 1,
            };
            struct pipe_draw_start_count_bias d = {.start = 0, .count = 6};
            pctx->draw_vbo(pctx, &dinfo, 0, NULL, &d, 1);
            CHECK((agx_get_batch(agx_context(pctx))->load & PIPE_CLEAR_COLOR0) == 0);
            pctx->flush(pctx, NULL, 0);
         }

         pctx->set_vertex_buffers(pctx, 0, NULL);
         pctx->bind_vertex_elements_state(pctx, ve);
         pctx->delete_vertex_elements_state(pctx, ve_pt);
         pctx->bind_vs_state(pctx, NULL);
         pctx->delete_vs_state(pctx, vs_pt);
         pipe_resource_reference(&vbo_bad, NULL);
         pipe_resource_reference(&vbo_ok100, NULL);
      }

      pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, NULL);
      pctx->set_vertex_buffers(pctx, 0, NULL);
      pctx->bind_vertex_elements_state(pctx, ve);
      pctx->delete_vertex_elements_state(pctx, ve_vbo);
      pctx->bind_rasterizer_state(pctx, NULL);
      pctx->bind_blend_state(pctx, NULL);
      pctx->bind_depth_stencil_alpha_state(pctx, NULL);
      pctx->delete_rasterizer_state(pctx, rs_cso);
      pctx->delete_blend_state(pctx, bl_cso);
      pctx->delete_depth_stencil_alpha_state(pctx, zs_cso);
      pctx->bind_vs_state(pctx, NULL);
      pctx->delete_vs_state(pctx, vs_strip);
      pctx->delete_vs_state(pctx, vs_fan);
      pctx->delete_vs_state(pctx, vs_q6);
      pctx->delete_vs_state(pctx, vs_unit);
      pctx->delete_vs_state(pctx, vs_mvp);
      pipe_resource_reference(&vbo_strip, NULL);
      pipe_resource_reference(&vbo_quad, NULL);
      pipe_resource_reference(&ibo_quad, NULL);
   }

   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs0);
   pctx->delete_fs_state(pctx, fs01);
   pctx->delete_fs_state(pctx, fs_disc);
   pctx->delete_fs_state(pctx, fs_r_rg);
   pctx->delete_fs_state(pctx, fs_rgb);
   pipe_resource_reference(&rt0, NULL);
   pipe_resource_reference(&rt1, NULL);
   pipe_resource_reference(&rt_ms, NULL);
   pipe_resource_reference(&rt_r32f, NULL);
   pipe_resource_reference(&rt_rg16f, NULL);
   pipe_resource_reference(&rt_rgbx, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
}

static unsigned
count_psiz_stores(nir_shader *s, unsigned *top_level_out,
                  unsigned *before_return_out, unsigned *nonzero_mask_out)
{
   unsigned total = 0, top_level = 0, before_return = 0, nonzero_mask = 0;
   nir_function_impl *entry = NULL;
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_entrypoint) {
         entry = impl;
         break;
      }
   }
   if (!entry)
      return 0;

   nir_foreach_block(block, entry) {
      bool block_ends_return = false;
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_return)
         block_ends_return = true;

      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
            continue;
         total++;
         if (block->cf_node.parent == &entry->cf_node)
            top_level++;
         if (block_ends_return && instr != last)
            before_return++;
         if (nir_intrinsic_component(intr) == 0 &&
             (nir_intrinsic_write_mask(intr) & 1))
            nonzero_mask++;
      }
   }
   if (top_level_out)
      *top_level_out = top_level;
   if (before_return_out)
      *before_return_out = before_return;
   if (nonzero_mask_out)
      *nonzero_mask_out = nonzero_mask;
   return total;
}

static void
check_psiz_null_shader(void)
{
   nir_shader *volatile null_nir = NULL;
   CHECK(!agx_nir_lower_point_size(null_nir, false));
   CHECK(!agx_nir_lower_point_size(null_nir, true));
}

static void
check_psiz_no_entrypoint(void)
{
   nir_shader *s =
      nir_shader_create(NULL, MESA_SHADER_VERTEX, &agx_nir_options);
   CHECK(!agx_nir_lower_point_size(s, true));
   CHECK((s->info.outputs_written & VARYING_BIT_PSIZ) == 0);
   ralloc_free(s);
}

static void
check_psiz_mediump_16bit(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "psiz-fp16");
   nir_store_output(&b, nir_imm_float16(&b, 0.25f), nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_PSIZ,
                    .io_semantics.num_slots = 1, .write_mask = 1,
                    .src_type = nir_type_float16);
   nir_validate_shader(b.shader, "before psiz 16-bit");
   CHECK(agx_nir_lower_point_size(b.shader, false));
   nir_validate_shader(b.shader, "after psiz 16-bit");

   bool found_store = false, found_fmax = false, found_fixed = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_fmax) {
            CHECK(nir_instr_as_alu(instr)->def.bit_size == 32);
            found_fmax = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_fixed_point_size_agx) {
               found_fixed = true;
            } else if (intr->intrinsic == nir_intrinsic_store_output &&
                       nir_intrinsic_io_semantics(intr).location ==
                          VARYING_SLOT_PSIZ) {
               CHECK(intr->src[0].ssa->bit_size == 16);
               found_store = true;
            }
         }
      }
   }
   CHECK(found_store && found_fmax && found_fixed);
   CHECK((b.shader->info.outputs_written & VARYING_BIT_PSIZ) != 0);
   ralloc_free(b.shader);
}

static void
check_psiz_trailing_jump(void)
{
   /* Last block ends in return: inserted store must precede the jump. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-trailing-return");
      nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                       nir_imm_int(&b, 0),
                       .io_semantics.location = VARYING_SLOT_POS,
                       .io_semantics.num_slots = 1, .write_mask = 0xf,
                       .src_type = nir_type_float32);
      nir_jump(&b, nir_jump_return);
      nir_validate_shader(b.shader, "before psiz trailing return");
      CHECK(agx_nir_lower_point_size(b.shader, true));
      nir_validate_shader(b.shader, "after psiz trailing return");
      unsigned before_ret = 0;
      CHECK(count_psiz_stores(b.shader, NULL, &before_ret, NULL) == 1);
      CHECK(before_ret == 1);
      CHECK((b.shader->info.outputs_written & VARYING_BIT_PSIZ) != 0);
      ralloc_free(b.shader);
   }

   /* Last block ends in halt: nothing may be emitted after the jump. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-trailing-halt");
      nir_jump(&b, nir_jump_halt);
      nir_validate_shader(b.shader, "before psiz trailing halt");
      CHECK(!agx_nir_lower_point_size(b.shader, true));
      nir_validate_shader(b.shader, "after psiz trailing halt");
      CHECK(count_psiz_stores(b.shader, NULL, NULL, NULL) == 0);
      ralloc_free(b.shader);
   }
}

static void
check_psiz_early_return(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "psiz-early-return");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_push_if(&b, nir_ieq_imm(&b, vid, 0));
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1, .write_mask = 0xf,
                    .src_type = nir_type_float32);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1, .write_mask = 0xf,
                    .src_type = nir_type_float32);
   nir_validate_shader(b.shader, "before psiz early return");
   CHECK(agx_nir_lower_point_size(b.shader, true));
   nir_validate_shader(b.shader, "after psiz early return");

   unsigned top_level = 0, before_ret = 0;
   CHECK(count_psiz_stores(b.shader, &top_level, &before_ret, NULL) == 2);
   CHECK(top_level == 1 && before_ret == 1);
   CHECK((b.shader->info.outputs_written & VARYING_BIT_PSIZ) != 0);
   ralloc_free(b.shader);
}

static void
check_psiz_empty_mask_and_vector(void)
{
   /* A dead write_mask=0 store at PSIZ must not suppress insert_write. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-empty-mask");
      nir_intrinsic_instr *dead_store = nir_store_output(
         &b, nir_imm_float(&b, 2.0f), nir_imm_int(&b, 0),
         .io_semantics.location = VARYING_SLOT_PSIZ,
         .io_semantics.num_slots = 1, .src_type = nir_type_float32);
      nir_intrinsic_set_write_mask(dead_store, 0);
      CHECK(nir_intrinsic_write_mask(dead_store) == 0);
      nir_validate_shader(b.shader, "before psiz empty mask");
      CHECK(agx_nir_lower_point_size(b.shader, true));
      nir_validate_shader(b.shader, "after psiz empty mask");
      unsigned nonzero_mask = 0;
      CHECK(count_psiz_stores(b.shader, NULL, NULL, &nonzero_mask) == 2);
      CHECK(nonzero_mask == 1);
      CHECK((b.shader->info.outputs_written & VARYING_BIT_PSIZ) != 0);
      ralloc_free(b.shader);
   }

   /* A multi-component store_output writing PSIZ in component 0 must clamp and
    * override scalar component 0 only, keeping vector width intact. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-vec4");
      nir_store_output(&b, nir_imm_vec4(&b, 0.5f, 2.0f, 3.0f, 4.0f),
                       nir_imm_int(&b, 0),
                       .io_semantics.location = VARYING_SLOT_PSIZ,
                       .io_semantics.num_slots = 1, .write_mask = 1,
                       .src_type = nir_type_float32);
      nir_validate_shader(b.shader, "before psiz vec4");
      CHECK(agx_nir_lower_point_size(b.shader, false));
      nir_validate_shader(b.shader, "after psiz vec4");
      bool found_fmax = false, found_store = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fmax) {
               CHECK(nir_instr_as_alu(instr)->def.num_components == 1);
               found_fmax = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_output &&
                   nir_intrinsic_io_semantics(intr).location ==
                      VARYING_SLOT_PSIZ) {
                  CHECK(intr->src[0].ssa->num_components == 4);
                  found_store = true;
               }
            }
         }
      }
      CHECK(found_fmax && found_store);
      ralloc_free(b.shader);
   }
}

static void
check_psiz_conditional_write(void)
{
   /* Conditional gl_PointSize write with insert_write=true needs an
    * unconditional top-level fallback so untaken paths still export the fixed
    * API point size when GL_PROGRAM_POINT_SIZE is disabled. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-conditional");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_push_if(&b, nir_ieq_imm(&b, vid, 0));
      nir_store_output(&b, nir_imm_float(&b, 4.0f), nir_imm_int(&b, 0),
                       .io_semantics.location = VARYING_SLOT_PSIZ,
                       .io_semantics.num_slots = 1, .write_mask = 1,
                       .src_type = nir_type_float32);
      nir_pop_if(&b, NULL);
      nir_validate_shader(b.shader, "before psiz conditional");
      CHECK(agx_nir_lower_point_size(b.shader, true));
      nir_validate_shader(b.shader, "after psiz conditional");
      unsigned top_level = 0;
      CHECK(count_psiz_stores(b.shader, &top_level, NULL, NULL) == 2);
      CHECK(top_level == 1);
      CHECK((b.shader->info.outputs_written & VARYING_BIT_PSIZ) != 0);
      ralloc_free(b.shader);
   }

   /* Unconditional top-level gl_PointSize write must not add a duplicate store. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "psiz-unconditional");
      nir_store_output(&b, nir_imm_float(&b, 4.0f), nir_imm_int(&b, 0),
                       .io_semantics.location = VARYING_SLOT_PSIZ,
                       .io_semantics.num_slots = 1, .write_mask = 1,
                       .src_type = nir_type_float32);
      nir_validate_shader(b.shader, "before psiz unconditional");
      CHECK(agx_nir_lower_point_size(b.shader, true));
      nir_validate_shader(b.shader, "after psiz unconditional");
      unsigned top_level = 0;
      CHECK(count_psiz_stores(b.shader, &top_level, NULL, NULL) == 1);
      CHECK(top_level == 1);
      ralloc_free(b.shader);
   }
}

static void
check_point_size_lowering(void)
{
   check_psiz_null_shader();
   check_psiz_no_entrypoint();
   check_psiz_mediump_16bit();
   check_psiz_trailing_jump();
   check_psiz_early_return();
   check_psiz_empty_mask_and_vector();
   check_psiz_conditional_write();
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-psiz-null-shader") == 0) {
         check_psiz_null_shader();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-no-entrypoint") == 0) {
         check_psiz_no_entrypoint();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-mediump-16bit") == 0) {
         check_psiz_mediump_16bit();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-trailing-jump") == 0) {
         check_psiz_trailing_jump();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-early-return") == 0) {
         check_psiz_early_return();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-empty-mask-and-vector") == 0) {
         check_psiz_empty_mask_and_vector();
         return 0;
      }
      if (strcmp(argv[1], "--check-psiz-conditional-write") == 0) {
         check_psiz_conditional_write();
         return 0;
      }
   }

   check_nir_analyzers();
   check_point_size_lowering();
   if (argc > 1 && strcmp(argv[1], "--nir-only") == 0)
      return 0;
   check_draw_elision();
   return 0;
}
