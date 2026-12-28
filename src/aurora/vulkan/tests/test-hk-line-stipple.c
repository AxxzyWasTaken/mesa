/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir_agx3c_mesh.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_linker.h"
#include "aurora/lib/agx_viewport.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "libagx.h"
#include "libagx_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool
lower_fs_root_test(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT));
   return true;
}

static void
test_stipple_reciprocal_division(void)
{
   for (uint32_t factor = 1; factor <= 256; ++factor) {
      const uint32_t recip =
         factor == 1u
            ? 0u
            : (uint32_t)(((UINT64_C(1) << 32) + factor - 1u) / factor);

      for (uint32_t s = 0; s <= 65536; ++s) {
         const uint32_t q =
            recip == 0u ? s : (uint32_t)(((uint64_t)s * recip) >> 32);
         assert(q == s / factor);
      }

      /* Spot-check large stipple counters up to 16M pixels. */
      static const uint32_t large[] = {
         100000u, 1000000u, 8388607u, 16000000u, 16777215u,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(large); ++i) {
         const uint32_t s = large[i];
         const uint32_t q =
            recip == 0u ? s : (uint32_t)(((uint64_t)s * recip) >> 32);
         assert(q == s / factor);
      }
   }
}

static void
test_root_fragment_visibility(void)
{
   struct hk_root_descriptor_table a = {0}, b = {0};
   assert(hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));

   b.draw.line_stipple_params = 0x00ffu;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_recip = 0x80000000u;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_buf = 0x100000000ull;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_vp[0] = 128.0f;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
   b = a;

   b.draw.line_stipple_flags = 1u;
   assert(!hk_root_matches_for_fragment(&a, sizeof(a), &b, sizeof(b)));
}

static void
test_precompiled_setup_kernel(void)
{
   const struct agx_precompiled_kernel_info *const kernels[] = {
      (const void *)libagx_g15g[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g15s[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g16g[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g17p[LIBAGX_LINE_STIPPLE_SETUP],
      (const void *)libagx_g17g[LIBAGX_LINE_STIPPLE_SETUP],
   };
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i) {
      const struct agx_precompiled_kernel_info *info = kernels[i];
      assert(info != NULL);
      assert(info->main_size > 0 && info->nr_gprs > 0);
      assert(info->main_offset <= info->binary_size);
      assert(info->main_size <= info->binary_size - info->main_offset);
      assert(info->workgroup_size[0] == 64);
      assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   }
}

static void
test_fs_prolog_compile(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "line_stipple_prolog");
      b.shader->info.internal = true;
      struct agx_fs_prolog_key pkey = {
         .api_sample_mask = 0xff,
         .line_stipple = true,
         .run_zs_tests = true,
         .nr_samples = 1,
         .cf_base = 4,
      };
      agx_nir_fs_prolog(&b, &pkey);
      NIR_PASS(_, b.shader, hk_lower_uvs_index, MESA_SHADER_FRAGMENT, 0, 0);
      NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_fs_root_test,
               nir_metadata_control_flow, NULL);
      assert(b.shader->info.fs.uses_discard);

      struct agx_shader_key key = {
         .reserved_preamble = AGX_ABI_FUNI_ROOT + 4,
         .no_preamble = true,
         .fs.cf_base = pkey.cf_base,
         .fs.nr_samples = 1,
      };
      agx_device_key_set_target(&key.dev, chips[i]);
      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      assert(ok);
      assert(part.binary != NULL);
      assert(part.info.binary_size > 0);
      assert(part.info.varyings.fs.nr_bindings == 1);
      const struct agx_cf_binding *cf = &part.info.varyings.fs.bindings[0];
      assert(cf->slot == AGX_LINE_STIPPLE_SLOT);
      assert(cf->offset == 0 && cf->count == 2);
      assert(!cf->smooth && !cf->perspective);
      assert(cf->cf_base == pkey.cf_base);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

static nir_shader *
build_simple_line_mesh_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "line_stipple_mesh");
   b.shader->info.workgroup_size[0] = 2;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 2;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_LINES;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES;
   b.shader->info.per_primitive_outputs = VARYING_BIT_PRIMITIVE_INDICES;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 2),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_store_per_vertex_output(
      &b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), lid, nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_primitive_output(
      &b, nir_imm_ivec2(&b, 0, 1), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x3, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES, .num_slots = 1});
   return b.shader;
}

static void
test_mesh_line_stipple_lowering(void)
{
   for (int m5 = 0; m5 <= 1; ++m5) {
      nir_shader *s = build_simple_line_mesh_shader();
      struct agx_m5_mesh_varyings v = {0};
      bool gathered = m5 ? agx_m5_mesh_gather_varyings(s, &v)
                         : agx_gen1_mesh_gather_varyings(s, &v, 0);
      assert(gathered);
      assert(v.size == 4);

      agx_mesh_reserve_line_stipple(
         &v, m5 != 0, hk_root_descriptor_offset(draw.line_stipple_vp));
      assert(v.components[AGX_LINE_STIPPLE_SLOT] == 2);
      assert(v.first[AGX_LINE_STIPPLE_SLOT] == 4);
      assert(v.size == 6);
      assert(!v.dynamic);

      bool lowered = m5 ? agx_nir_lower_m5_mesh(s, &v)
                        : agx_nir_lower_gen1_mesh(s, &v);
      assert(lowered);
      nir_validate_shader(s, "mesh line stipple");
      ralloc_free(s);

      /* >128 lines exceeds 256 unwelded vertices and must be refused on both
       * mesh lowerings so shared endpoints never race on stipple records. */
      nir_shader *too_many = build_simple_line_mesh_shader();
      too_many->info.mesh.max_primitives_out = 129;
      struct agx_m5_mesh_varyings v2 = {0};
      assert(m5 ? agx_m5_mesh_gather_varyings(too_many, &v2)
                : agx_gen1_mesh_gather_varyings(too_many, &v2, 0));
      agx_mesh_reserve_line_stipple(
         &v2, m5 != 0, hk_root_descriptor_offset(draw.line_stipple_vp));
      assert(!(m5 ? agx_nir_lower_m5_mesh(too_many, &v2)
                  : agx_nir_lower_gen1_mesh(too_many, &v2)));
      ralloc_free(too_many);
   }
}

/* The record of a stippled line: the column (row, if y-major) its pattern
 * starts at, how many columns it draws, and whether it goes toward lower
 * coordinates. A fragment's position in the pattern is its distance from the
 * start in that direction (agx_nir_lower_line_stipple()). */
struct line_record {
   int32_t start;
   uint32_t steps;
   bool y_major, backward;
   uint32_t words[2];
};

struct test_line {
   float x0, y0, x1, y1;
};

struct test_viewport {
   float left, top, width, height;
};

#define RECORD_ROOT_B   64
#define RECORD_VIEWPORT ((struct test_viewport){0.0f, 0.0f, 1024.0f, 1024.0f})

struct record_root {
   uint32_t flags;
   float scale_x, scale_y, trans_x, trans_y;
};

static bool
lower_record_root(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct record_root *root = data;
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_root_agx) {
      nir_def_replace(&intr->def, nir_imm_int64(b, 0));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_global_constant)
      return false;
   if (!nir_src_is_const(intr->src[0]))
      return false;
   if (nir_src_as_uint(intr->src[0]) == RECORD_ROOT_B) {
      nir_def_replace(&intr->def, nir_imm_vec4(b, root->scale_x, root->scale_y,
                                               root->trans_x, root->trans_y));
   } else {
      assert(nir_src_as_uint(intr->src[0]) == RECORD_ROOT_B + 16);
      nir_def_replace(&intr->def, nir_imm_int(b, root->flags));
   }
   return true;
}

/* Evaluate the records of @lines as the setup kernel computes them, or as a
 * native mesh shader does, by folding the shader code. @flip gives the viewport
 * a negative height, and clip space the other y direction, so the lines are in
 * the same place in the window. */
static void
evaluate_line_records(const struct test_line *lines, unsigned count, bool wide,
                      bool mesh, bool flip, struct test_viewport vp,
                      struct line_record *out)
{
   /* As the driver computes it from the API's viewport. */
   const float scale_x = vp.width * 0.5f, trans_x = vp.left + scale_x;
   const float scale_y = (flip ? -vp.height : vp.height) * 0.5f;
   const float trans_y = (flip ? vp.top + vp.height : vp.top) + scale_y;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "line_stipple_record");
   for (unsigned i = 0; i < count; ++i) {
      /* The viewport maps multiples of 1/1024 pixel exactly. */
      const float w = i & 1 ? 2.0f : 1.0f;
      const float sx = w / scale_x, sy = w / scale_y;
      nir_def *p[2] = {
         nir_imm_vec4(&b, (lines[i].x0 - trans_x) * sx,
                      (lines[i].y0 - trans_y) * sy, 0.5f * w, w),
         nir_imm_vec4(&b, (lines[i].x1 - trans_x) * sx,
                      (lines[i].y1 - trans_y) * sy, 0.5f * w, w),
      };
      nir_def *record;
      if (mesh) {
         record = agx_nir_mesh_line_stipple_record(&b, p[0], p[1],
                                                   RECORD_ROOT_B, false);
      } else {
         record = libagx_line_stipple_segment_record(
            &b, p[0], p[1], nir_imm_int(&b, 1), nir_imm_bool(&b, wide),
            nir_imm_float(&b, scale_x), nir_imm_float(&b, scale_y),
            nir_imm_float(&b, trans_x), nir_imm_float(&b, trans_y));
      }
      nir_store_global(&b, record, nir_imm_int64(&b, i * 8), .align_mul = 4);
   }

   struct record_root root = {
      .flags = 1u | (wide ? 4u : 0u),
      .scale_x = scale_x,
      .scale_y = scale_y,
      .trans_x = trans_x,
      .trans_y = trans_y,
   };
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_shader_intrinsics_pass,
               lower_record_root, nir_metadata_control_flow, &root);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dead_cf);
      NIR_PASS(progress, b.shader, nir_opt_remove_phis);
      NIR_PASS(progress, b.shader, nir_opt_dce);
      /* Constant folding keeps selects that have an undefined source, even if
       * the condition is constant and picks the other one. */
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
   } while (progress);

   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         assert(intr->intrinsic == nir_intrinsic_store_global);
         assert(nir_src_is_const(intr->src[0]) &&
                nir_src_is_const(intr->src[1]));
         const int32_t start = nir_src_comp_as_int(intr->src[0], 0);
         const uint32_t steps = nir_src_comp_as_uint(intr->src[0], 1);
         out[nir_src_as_uint(intr->src[1]) / 8] = (struct line_record){
            .start = start >> 1,
            .steps = mesh ? 0 : steps >> 1,
            .y_major = steps & 1,
            .backward = start & 1,
            .words = {start, steps},
         };
         stores++;
      }
   }
   assert(stores == count);
   ralloc_free(b.shader);
}

/* Exact window coordinates, in 1/1024 pixel. */
#define FIXED(x)   ((int64_t)((x) * 1024.0f))
#define FIXED_HALF 512

/* Whether the point (@x, @y) / @q is in the diamond around (@cx, @cy), as the
 * hardware sees it at width 1: with the lower half of the outline and the
 * bottom tip, without the upper half and the other tips. */
static bool
in_hw_diamond(int64_t x, int64_t y, int64_t q, int64_t cx, int64_t cy)
{
   const int64_t dx = q < 0 ? cx * q - x : x - cx * q;
   const int64_t dy = q < 0 ? cy * q - y : y - cy * q;
   const int64_t distance = llabs(dx) + llabs(dy), half = FIXED_HALF * llabs(q);
   return distance < half || (distance == half && dy > 0);
}

/* The columns a line of width 1 draws: those with a diamond that the line is in
 * at some point, but does not end in. The distance to the center of a diamond
 * is convex along the line, so its minimum is at an end or where the line
 * passes the center in x or y. */
static struct line_record
reference_record(const struct test_line *l)
{
   const int64_t x[2] = {FIXED(l->x0), FIXED(l->x1)};
   const int64_t y[2] = {FIXED(l->y0), FIXED(l->y1)};
   const int64_t dx = x[1] - x[0], dy = y[1] - y[0];
   const bool y_major = llabs(dy) > llabs(dx);
   const float u[2] = {y_major ? l->y0 : l->x0, y_major ? l->y1 : l->x1};
   const float v[2] = {y_major ? l->x0 : l->y0, y_major ? l->x1 : l->y1};

   const int dir = u[0] < u[1] ? 1 : -1;
   const int rows[2] = {floorf(MIN2(v[0], v[1])) - 1,
                        floorf(MAX2(v[0], v[1])) + 1};
   struct line_record r = {.y_major = y_major, .backward = dir < 0};
   for (int c = floorf(u[0]) - 2 * dir; c != (int)floorf(u[1]) + 3 * dir;
        c += dir) {
      bool drawn = false;
      for (int row = rows[0]; row <= rows[1]; ++row) {
         const int64_t cx = FIXED((y_major ? row : c) + 0.5f);
         const int64_t cy = FIXED((y_major ? c : row) + 0.5f);
         const bool passes_x = dx && (cx - x[0]) * (cx - x[1]) <= 0;
         const bool passes_y = dy && (cy - y[0]) * (cy - y[1]) <= 0;
         /* A y-major line on the edge between two pixels passes only side tips.
          * The hardware draws one of the pixels. */
         const bool passes_tip =
            y_major && passes_y && cy != y[1] &&
            x[0] * dy + dx * (cy - y[0]) == (cx + FIXED_HALF) * dy;
         drawn |=
            !in_hw_diamond(x[1], y[1], 1, cx, cy) &&
            (in_hw_diamond(x[0], y[0], 1, cx, cy) || passes_tip ||
             (passes_x && in_hw_diamond(cx * dx, y[0] * dx + dy * (cx - x[0]),
                                        dx, cx, cy)) ||
             (passes_y && in_hw_diamond(x[0] * dy + dx * (cy - y[0]), cy * dy,
                                        dy, cx, cy)));
      }
      if (!drawn)
         continue;
      if (!r.steps)
         r.start = c;
      assert(c == r.start + dir * (int)r.steps && "no gaps");
      r.steps++;
   }
   return r;
}

/* Whether a point is on the lower half of the outline of a diamond, or on the
 * bottom tip (@tip). */
static bool
on_lower_outline(float x, float y, bool tip)
{
   const float dx = fabsf(x - floorf(x) - 0.5f), dy = y - ceilf(y) + 0.5f;
   return dx + dy == 0.5f && dy > 0.0f && (dx == 0.0f) == tip;
}

/* The columns a line wider than 1 pixel draws. The hardware does not use the
 * diamond-exit rule for it, but draws every column with its center in
 * [lower end, upper end). */
static struct line_record
reference_wide_record(const struct test_line *l)
{
   const bool y_major = fabs(l->y1 - l->y0) > fabs(l->x1 - l->x0);
   const double u0 = y_major ? l->y0 : l->x0, u1 = y_major ? l->y1 : l->x1;
   const int first = ceil(MIN2(u0, u1) - 0.5);
   const int end = ceil(MAX2(u0, u1) - 0.5);
   return (struct line_record){
      .start = u0 < u1 ? first : end - 1,
      .steps = end - first,
      .y_major = y_major,
      .backward = u1 < u0,
   };
}

/* Whether a line goes toward lower coordinates from the center of a column on
 * the edge between two rows (for even widths, on the center of a row). Width 1
 * draws that column, wider lines do not. */
static bool
starts_on_corner(const struct test_line *l)
{
   const bool y_major = fabs(l->y1 - l->y0) > fabs(l->x1 - l->x0);
   const float u0 = y_major ? l->y0 : l->x0, u1 = y_major ? l->y1 : l->x1;
   const float v0 = y_major ? l->x0 : l->y0;
   return u1 < u0 && u0 - floorf(u0) == 0.5f && v0 * 2 == floorf(v0 * 2);
}

static bool
check_line_record(const char *path, const struct test_line *l, bool wide,
                  bool flip, const struct line_record *got,
                  const struct line_record *want, bool has_steps)
{
   if (!want->steps && (!has_steps || !got->steps))
      return true;
   if (got->start == want->start && got->y_major == want->y_major &&
       got->backward == want->backward &&
       (!has_steps || got->steps == want->steps))
      return true;

   fprintf(stderr,
           "FAIL %s, width %s%s: line %g,%g -> %g,%g: starts at %d, goes %s",
           path, wide ? "2 or more" : "1", flip ? ", flipped viewport" : "",
           l->x0, l->y0, l->x1, l->y1, got->start, got->backward ? "-" : "+");
   if (has_steps)
      fprintf(stderr, ", draws %u", got->steps);
   const int dir = l->x1 + l->y1 > l->x0 + l->y0 ? 1 : -1;
   fprintf(stderr, " (want %d, %u); pattern positions", want->start,
           want->steps);
   for (int i = 0; i < 4; ++i)
      fprintf(stderr, " %d", abs(want->start + dir * i - got->start));
   fprintf(stderr, ", ...\n");
   return false;
}

/* The line as the hardware sees it: it rounds to 1/256 pixel first, and halves
 * up. */
static struct test_line
snapped(const struct test_line *l)
{
   return (struct test_line){floorf(l->x0 * 256.0f + 0.5f) / 256.0f,
                             floorf(l->y0 * 256.0f + 0.5f) / 256.0f,
                             floorf(l->x1 * 256.0f + 0.5f) / 256.0f,
                             floorf(l->y1 * 256.0f + 0.5f) / 256.0f};
}

/* Whether the major coordinate of an end is 1/512 pixel after the center of a
 * column. The hardware rounds it away from the center. */
static bool
ends_after_center(const struct test_line *l)
{
   const bool y_major = fabsf(l->y1 - l->y0) > fabsf(l->x1 - l->x0);
   const float u0 = y_major ? l->y0 : l->x0, u1 = y_major ? l->y1 : l->x1;
   const float after = 0.5f + 1.0f / 512.0f;
   return u0 - floorf(u0) == after || u1 - floorf(u1) == after;
}

#define BATCH               32
#define IN_FLIPPED_BATCH(i) ((i) / BATCH % 2 == 1)
#define IN_NUDGED_BATCH(i)  ((i) / BATCH % 4 >= 2)

/* The pattern of a line starts at its first fragment, wherever the line is
 * between pixel centers and edges, in both records. */
static void
test_line_record_start(void)
{
   static struct test_line lines[4096];
   static struct line_record want[ARRAY_SIZE(lines)], got[ARRAY_SIZE(lines)];
   unsigned failures = 0;

   for (int wide = 0; wide <= 1; ++wide) {
      unsigned count = 0, tips[2] = {0}, outlines[2] = {0}, corners = 0,
               halves = 0;
#define LINE(xa, ya, xb, yb)                                                   \
   do {                                                                        \
      assert(count + 4 <= ARRAY_SIZE(lines));                                  \
      lines[count++] = (struct test_line){xa, ya, xb, yb};                     \
      lines[count++] = (struct test_line){xb, yb, xa, ya};                     \
      lines[count++] = (struct test_line){ya, xa, yb, xb};                     \
      lines[count++] = (struct test_line){yb, xb, ya, xa};                     \
   } while (0)
      /* Around and on a pixel edge, and joined segments of a strip on it. */
      for (int i = -4; i <= 4; ++i)
         LINE(2.0f, 120.0f + i * 0.125f, 117.0f, 120.0f + i * 0.125f);
      LINE(2.0f, 120.0f, 60.0f, 120.0f);
      LINE(60.0f, 120.0f, 117.0f, 120.0f);

      /* Between the centers of pixel edges, in all four directions, whole and
       * as joined segments. Going down it starts on the bottom tip of the
       * diamond above, which the hardware draws. */
      LINE(479.5f, 2.0f, 479.5f, 117.0f);
      LINE(479.5f, 2.0f, 479.5f, 60.0f);
      LINE(479.5f, 60.0f, 479.5f, 117.0f);
      /* Slanted, from the same point, and from the lower edges of a diamond. */
      LINE(713.5f, 12.0f, 720.5f, 23.5f);
      LINE(673.75f, 77.75f, 682.5f, 77.75f);

      /* Rounding to 1/256 pixel moves the first of these to a pixel center, and
       * makes the second exactly diagonal: it is y-major before. */
      LINE(817.5004f, 331.8646f, 827.5725f, 337.687f);
      LINE(300.5f, 200.5f, 310.5004f, 210.5012f);

      /* Through pixel centers, where even widths have their row edges. */
      LINE(189.0f, 12.5f, 196.5f, 12.5f);

      static const float lengths[] = {0.25f, 0.5f, 1.0f, 1.75f, 5.0f, 5.25f};
      for (float x0 = 2.0f; x0 < 3.0f; x0 += 0.25f) {
         for (unsigned j = 0; j < ARRAY_SIZE(lengths); ++j) {
            const float dx = lengths[j], x1 = x0 + dx;
            const float dy[] = {0.0f, dx / 4, dx / 2, -dx / 2, dx, -dx};
            for (float y0 = 20.0f; y0 < 21.0f; y0 += 0.25f) {
               for (unsigned i = 0; i < ARRAY_SIZE(dy); ++i)
                  LINE(x0, y0, x1, y0 + dy[i]);
            }
         }
      }
#undef LINE

      /* Move the lines of half of the batches by less than the hardware sees,
       * or by exactly half of the distance that it does see. */
      static const float nudges[] = {-0.0012f, 1.0f / 512.0f,  0.0004f,
                                     0.0012f,  -1.0f / 512.0f, -0.0004f,
                                     0.0f};
      for (unsigned i = 0; i < count; ++i) {
         if (!IN_NUDGED_BATCH(i))
            continue;
         lines[i].x0 += nudges[i % 7];
         lines[i].y0 += nudges[(i + 3) % 7];
         lines[i].x1 += nudges[(i + 1) % 7];
         lines[i].y1 += nudges[(i + 4) % 7];
      }

      for (unsigned i = 0; i < count; ++i) {
         const struct test_line line = snapped(&lines[i]), *l = &line;
         want[i] = wide ? reference_wide_record(l) : reference_record(l);
         corners += wide && want[i].steps && starts_on_corner(l);
         halves += want[i].steps && ends_after_center(&lines[i]);
         const bool flip = IN_FLIPPED_BATCH(i);
         tips[flip] += want[i].steps && want[i].y_major && l->y1 > l->y0 &&
                       on_lower_outline(l->x0, l->y0, true);
         outlines[flip] +=
            want[i].steps && (on_lower_outline(l->x0, l->y0, false) ||
                              on_lower_outline(l->x1, l->y1, false));
      }
      /* Lines that go down from a bottom tip, lines with an end on the lower
       * edges of a diamond, both in both viewports, wide lines that must not
       * start where one of width 1 does, and lines with an end that must not be
       * rounded onto the center of a column. */
      assert(MIN2(tips[0], tips[1]) >= 10);
      assert(MIN2(outlines[0], outlines[1]) >= 100);
      assert(!wide || corners >= 40);
      assert(halves >= 40);

      /* Every other batch of lines gets a flipped viewport. */
      for (int mesh = 1; mesh >= 0; --mesh) {
         for (unsigned i = 0; i < count; i += BATCH) {
            evaluate_line_records(lines + i, MIN2(count - i, BATCH), wide, mesh,
                                  IN_FLIPPED_BATCH(i), RECORD_VIEWPORT,
                                  got + i);
         }
         unsigned shown = 0;
         for (unsigned i = 0; i < count; ++i) {
            if (shown >= 8)
               break;
            shown += !check_line_record(mesh ? "mesh" : "kernel", &lines[i],
                                        wide, IN_FLIPPED_BATCH(i), &got[i],
                                        &want[i], !mesh);
         }
         failures += shown;
      }
   }
   assert(!failures);
}

/* Two segments of a strip that go on in the same direction draw the columns of
 * the whole line, each once, wherever they join. */
static void
test_strip_joints(void)
{
   static const float dirs[][2] = {
      {0, 1},     {1, 0},      {1, 1},     {1, -1},
      {0.25f, 1}, {-0.25f, 1}, {1, 0.25f}, {1, -0.25f},
   };
   struct test_line lines[3 * ARRAY_SIZE(dirs)];
   struct line_record r[ARRAY_SIZE(lines)];

   for (unsigned i = 0; i < 64; ++i) {
      const float x = 20.0f + (i & 3) * 0.25f, y = 30.0f + (i >> 2 & 3) * 0.25f;
      const float sign = i & 16 ? -1.0f : 1.0f;
      const bool wide = i & 32;
      for (unsigned d = 0; d < ARRAY_SIZE(dirs); ++d) {
         const float dx = dirs[d][0] * sign, dy = dirs[d][1] * sign;
         const float x0 = x - 4 * dx, y0 = y - 4 * dy;
         const float x1 = x + 5 * dx, y1 = y + 5 * dy;
         /* The hardware rounds this away, for both segments alike. */
         const float jx = x + 0.0012f, jy = y - 0.0012f;
         lines[3 * d + 0] = (struct test_line){x0, y0, jx, jy};
         lines[3 * d + 1] = (struct test_line){jx, jy, x1, y1};
         lines[3 * d + 2] = (struct test_line){x0, y0, x1, y1};
      }
      evaluate_line_records(lines, ARRAY_SIZE(lines), wide, false, false,
                            RECORD_VIEWPORT, r);
      for (unsigned d = 0; d < ARRAY_SIZE(dirs); ++d) {
         const struct line_record *a = &r[3 * d], *b = a + 1, *whole = a + 2;
         const float du = whole->y_major ? dirs[d][1] : dirs[d][0];
         const int dir = du * sign > 0.0f ? 1 : -1;
         assert(a->steps && b->steps && a->start == whole->start);
         assert(b->start == a->start + dir * (int)a->steps);
         assert(a->steps + b->steps == whole->steps);
      }
   }
}

/* The pattern counts only rows inside the viewport, for lines that start, end
 * or cross at its top and bottom edges. The hardware does not clip lines there.
 * It draws the rows outside too, where the scissor cuts them off. */
static void
test_viewport_edges(void)
{
   static const float outside[] = {10.0f, 0.25f, 0.0f},
                      slopes[] = {0.0f, 0.25f};
   static const struct test_viewport viewports[] = {
      RECORD_VIEWPORT,
      {0.0f, 64.0f, 1024.0f, 1024.0f},
      /* 100 + height / 2 - height / 2 is less than 100 here. */
      {0.0f, 100.0f, 1024.0f, 1012.7f},
   };
   struct test_line lines[128];
   struct line_record want[ARRAY_SIZE(lines)], got[ARRAY_SIZE(lines)];
   unsigned failures = 0;

   for (unsigned view = 0; view < 2 * ARRAY_SIZE(viewports); ++view) {
      const struct test_viewport vp = viewports[view / 2];
      const float top = vp.top, bottom = vp.top + vp.height;
      const bool whole = bottom == floorf(bottom), flip = view & 1;
      unsigned count = 0, tips = 0, first_row, end_row;

      /* The scissor has to show the rows that the pattern counts. */
      agx_viewport_pixel_range(flip ? bottom : top, flip ? top : bottom, 0, 0,
                               16384, &first_row, &end_row);
      assert(first_row == (unsigned)top && end_row == (unsigned)ceilf(bottom));

      for (unsigned i = 0; i < 3 * 3 * 2 * 4; ++i) {
         /* Where the line meets the edge, and how far it goes past it. */
         const float x = 479.25f + (i % 3) * 0.25f, out = outside[i / 3 % 3];
         const float slope = slopes[i / 9 % 2];
         const bool at_bottom = i / 18 & 1, up = i / 36;
         const float edge = at_bottom ? bottom : top;
         if (at_bottom && !whole)
            continue;
         const struct test_line down = {x + slope * (at_bottom ? -5.5f : -out),
                                        edge + (at_bottom ? -5.5f : -out),
                                        x + slope * (at_bottom ? out : 5.5f),
                                        edge + (at_bottom ? out : 5.5f)};
         const struct test_line line =
            up ? (struct test_line){down.x1, down.y1, down.x0, down.y0} : down;
         const struct line_record all = reference_record(&line);
         struct line_record r = {.y_major = all.y_major,
                                 .backward = all.backward};
         for (unsigned s = 0; s < all.steps; ++s) {
            const int row = all.start + (up ? -1 : 1) * (int)s;
            if (row >= top && row < bottom && !r.steps++)
               r.start = row;
         }
         assert(r.y_major && r.steps);
         tips += !up && x == 479.5f && (!at_bottom || out > 0.0f);
         lines[count] = line;
         want[count++] = r;
      }
      /* Lines going down that meet an edge on the tips of two diamonds. */
      assert(tips == (whole ? 10 : 6));

      for (int mesh = 1; mesh >= 0; --mesh) {
         for (unsigned i = 0; i < count; i += BATCH) {
            evaluate_line_records(lines + i, MIN2(count - i, BATCH), false,
                                  mesh, flip, vp, got + i);
         }
         for (unsigned i = 0; i < count; ++i) {
            failures +=
               !check_line_record(mesh ? "mesh" : "kernel", &lines[i], false,
                                  flip, &got[i], &want[i], !mesh);
         }
      }
   }
   assert(!failures);
}

/* What the prolog of the fragment shader knows about a fragment. */
struct prolog_inputs {
   uint32_t record[2];
   unsigned x, y;
   uint16_t pattern;
};

static bool
lower_prolog_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct prolog_inputs *in = data;
   nir_def *value;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_coefficients_agx: {
      assert(nir_intrinsic_io_semantics(intr).location ==
             AGX_LINE_STIPPLE_SLOT);
      nir_def *word = nir_imm_int(b, in->record[nir_intrinsic_component(intr)]);
      value = nir_vec3(b, nir_imm_int(b, 0), nir_imm_int(b, 0), word);
      break;
   }
   case nir_intrinsic_load_pixel_coord:
      value = nir_vec2(b, nir_imm_intN_t(b, in->x, 16),
                       nir_imm_intN_t(b, in->y, 16));
      break;
   case nir_intrinsic_load_line_stipple_params_agx:
      value = nir_imm_int(b, in->pattern);
      break;
   case nir_intrinsic_load_line_stipple_recip_agx:
      value = nir_imm_int(b, 0);
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* Whether the prolog leaves a fragment alive, by folding it. */
static bool
prolog_shows_fragment(struct prolog_inputs in)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "line_stipple_prolog");
   const struct agx_fs_prolog_key key = {
      .api_sample_mask = 0xff,
      .line_stipple = true,
      .run_zs_tests = true,
      .nr_samples = 1,
      .cf_base = 4,
   };
   agx_nir_fs_prolog(&b, &key);
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_prolog_inputs,
            nir_metadata_control_flow, &in);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   unsigned live = 0xff, updates = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         assert(intr->intrinsic == nir_intrinsic_sample_mask_agx);
         live &= ~nir_src_as_uint(intr->src[0]) | nir_src_as_uint(intr->src[1]);
         updates++;
      }
   }
   assert(updates && (live == 0 || live == 0xff));
   ralloc_free(b.shader);
   return live;
}

/* A line that comes in over an edge of the viewport starts there. If the edge
 * is between two pixels, the scissor has to show the pixel that it goes
 * through, and the hardware draws that pixel. It is not a part of the line if
 * the line starts after its center, so the fragment shader has to hide it. This
 * goes from the line to its fragments, in all four directions. */
static void
test_fragments_at_viewport_edges(void)
{
   static const struct test_viewport viewports[] = {
      /* From 10.7 to 100.2, from 10.3 to 100.6, and with whole edges. */
      {10.7f, 10.7f, 89.5f, 89.5f},
      {10.3f, 10.3f, 90.3f, 90.3f},
      {10.0f, 10.0f, 90.0f, 90.0f},
   };
   const uint16_t pattern = 0x3b0b;
   unsigned failures = 0, hidden = 0;

   for (unsigned view = 0; view < 2 * ARRAY_SIZE(viewports); ++view) {
      const struct test_viewport vp = viewports[view / 2];
      const bool flip = view & 1;
      const float low = vp.left, high = vp.left + vp.width;
      struct test_line lines[4 * 4];
      struct line_record want[ARRAY_SIZE(lines)], got[ARRAY_SIZE(lines)];

      for (unsigned i = 0; i < ARRAY_SIZE(lines); ++i) {
         const bool y_major = i & 1, backward = i & 2;
         const float v = 50.0f + (i >> 2) * 0.25f, from = backward ? 110 : 2,
                     edge = backward ? high : low;
         lines[i] = y_major ? (struct test_line){v, from, v, 50.0f}
                            : (struct test_line){from, v, 50.0f, v};
         const struct test_line inside =
            snapped(y_major ? &(struct test_line){v, edge, v, 50.0f}
                            : &(struct test_line){edge, v, 50.0f, v});
         want[i] = reference_record(&inside);
         /* A line down from the top edge starts in the bottom tip of the row
          * above. The viewport hides that row, and the pattern does not count
          * it (test_viewport_edges()). */
         if (want[i].start + 1 == low) {
            want[i].start++;
            want[i].steps--;
         }
         assert(want[i].y_major == y_major && want[i].steps > 30);
      }

      for (int mesh = 1; mesh >= 0; --mesh) {
         evaluate_line_records(lines, ARRAY_SIZE(lines), false, mesh, flip, vp,
                               got);
         for (unsigned i = 0; i < ARRAY_SIZE(lines); ++i) {
            const struct line_record *w = &want[i];
            unsigned first, end;
            agx_viewport_pixel_range(low, high, 0, 0, 128, &first, &end);

            for (int pos = -2; pos < 18; ++pos) {
               const unsigned u = w->start + (w->backward ? -pos : pos);
               const unsigned v = 50, s0 = i;
               if (u < first || u >= end)
                  continue;

               const bool shown = prolog_shows_fragment((struct prolog_inputs){
                  .record = {got[i].words[0], (s0 << 1) | w->y_major},
                  .x = w->y_major ? v : u,
                  .y = w->y_major ? u : v,
                  .pattern = pattern,
               });
               const bool wanted =
                  pos >= 0 && (pattern >> ((s0 + pos) & 15) & 1);
               hidden += pos < 0;
               if (shown == wanted)
                  continue;
               fprintf(
                  stderr,
                  "FAIL %s%s: line %g,%g -> %g,%g in a viewport from %g to "
                  "%g: %s %u is %s, position %d\n",
                  mesh ? "mesh" : "kernel", flip ? ", flipped viewport" : "",
                  lines[i].x0, lines[i].y0, lines[i].x1, lines[i].y1, low, high,
                  w->y_major ? "row" : "column", u, shown ? "shown" : "hidden",
                  pos);
               failures++;
            }
         }
      }
   }
   /* The scissor shows some pixels that the lines do not have. */
   assert(hidden >= 16);
   assert(!failures);
}

/* Hardware switches to the wide-line column rule above packed 1.0 px (15). */
static void
test_line_is_wide(void)
{
   assert(!hk_line_is_wide(1.0f));
   assert(!hk_line_is_wide(1.03f));
   assert(hk_line_is_wide(1.0625f));
   assert(hk_line_is_wide(1.25f));
   assert(hk_line_is_wide(1.4375f));
   for (unsigned sixteenths = 16; sixteenths <= 256; ++sixteenths) {
      const float width = sixteenths / 16.0f;
      assert(hk_line_is_wide(width) == (sixteenths > 16));
   }
}

static void
test_long_strip_counter_wrap(void)
{
   /* Verify that reducing s0 = (s0 + steps) % (16 * factor) across a strip
    * exceeding both 2^24 and 2^31 total pixels produces the exact same stipple
    * pattern bit as 64-bit arithmetic while keeping s0 < 4096 and
    * (s0 << 1) | major free of overflow. */
   static const uint32_t seg_lengths[] = {
      1u, 7u, 13u, 64u, 255u, 1024u, 4093u, 16384u,
   };

   for (uint32_t factor = 1; factor <= 256; ++factor) {
      const uint32_t period = 16u * factor;
      const uint32_t recip =
         factor == 1u
            ? 0u
            : (uint32_t)(((UINT64_C(1) << 32) + factor - 1u) / factor);

      /* Jump past 2^31 pixels via repeated large chunks, then sweep segments. */
      uint64_t exact_total = UINT64_C(2200000000);
      uint32_t s0 = (uint32_t)(exact_total % period);
      assert(s0 < 4096u);

      for (unsigned i = 0; i < 512; ++i) {
         const uint32_t len = seg_lengths[i % ARRAY_SIZE(seg_lengths)];
         assert(s0 < period && s0 < 4096u);
         assert(((s0 << 1) >> 1) == s0);

         for (uint32_t d = 0; d < len; d += (len > 32 ? len / 8 : 1)) {
            const uint32_t counter = s0 + d;
            assert(counter < (1u << 24));
            const uint32_t q =
               recip == 0u ? counter
                           : (uint32_t)(((uint64_t)counter * recip) >> 32);
            const uint32_t exact_bit = (uint32_t)(((exact_total + d) / factor) & 15u);
            assert((q & 15u) == exact_bit);
         }

         s0 = (s0 + len) % period;
         exact_total += len;
      }
      assert(s0 == (uint32_t)(exact_total % period));
   }
}

static void
test_parallel_chunk_scan_equivalence(void)
{
   /* Mirror line_stipple_scan_range() 64-lane 2-pass chunk scan against a
    * serial reference across edge-case lengths and stipple factors. */
   static const uint32_t lengths[] = {
      0u, 1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 1000u, 4097u,
   };
   static const uint32_t factors[] = {1u, 3u, 17u, 256u};

   uint32_t steps[4097];
   uint32_t got[4097];
   uint32_t ref[4097];

   for (unsigned fi = 0; fi < ARRAY_SIZE(factors); ++fi) {
      const uint32_t period = 16u * factors[fi];
      for (unsigned li = 0; li < ARRAY_SIZE(lengths); ++li) {
         const uint32_t len = lengths[li];
         uint32_t s = 0u;
         for (uint32_t i = 0; i < len; ++i) {
            steps[i] = (i * 37u + 11u) % 4099u;
            ref[i] = s;
            s = (s + steps[i]) % period;
         }

         uint32_t s_chunk[64] = {0};
         const uint32_t chunk = (len + 63u) / 64u;
         for (uint32_t tid = 0; tid < 64u; ++tid) {
            uint32_t c_start = tid * chunk < len ? tid * chunk : len;
            uint32_t c_end = c_start + chunk < len ? c_start + chunk : len;
            uint32_t local_s = 0u;
            for (uint32_t i = c_start; i < c_end; ++i) {
               got[i] = local_s;
               local_s = (local_s + steps[i]) % period;
            }
            s_chunk[tid] = local_s;
         }
         uint32_t acc = 0u;
         for (uint32_t lane = 0; lane < 64u; ++lane) {
            uint32_t t = s_chunk[lane];
            s_chunk[lane] = acc;
            acc = (acc + t) % period;
         }
         for (uint32_t tid = 0; tid < 64u; ++tid) {
            uint32_t offset = s_chunk[tid];
            if (offset == 0u)
               continue;
            uint32_t c_start = tid * chunk < len ? tid * chunk : len;
            uint32_t c_end = c_start + chunk < len ? c_start + chunk : len;
            for (uint32_t i = c_start; i < c_end; ++i)
               got[i] = (got[i] + offset) % period;
         }

         for (uint32_t i = 0; i < len; ++i)
            assert(got[i] == ref[i]);
      }
   }
}

static void
test_stipple_table_size_bounds(void)
{
   uint32_t size_B = 0xdeadbeefu;

   /* Zero primitives fit and require 0 bytes. */
   assert(hk_line_stipple_table_size_B(0u, 0u, &size_B) && size_B == 0u);
   assert(hk_line_stipple_table_size_B(0u, 0x20000008u, &size_B) &&
          size_B == 0u);
   assert(hk_line_stipple_table_size_B(0x20000008u, 0u, &size_B) &&
          size_B == 0u);

   /* Small and maximum representable counts (2^29 - 1 lines). */
   assert(hk_line_stipple_table_size_B(1u, 1u, &size_B) && size_B == 8u);
   assert(hk_line_stipple_table_size_B(1u, (1u << 29) - 1u, &size_B) &&
          size_B == (((1u << 29) - 1u) * 8u));
   assert(hk_line_stipple_table_size_B((1u << 29) - 1u, 1u, &size_B) &&
          size_B == (((1u << 29) - 1u) * 8u));

   /* 2^29 lines would wrap uint32_t byte size to 0; 0x20000008 would wrap to 64. */
   size_B = 0xdeadbeefu;
   assert(!hk_line_stipple_table_size_B(1u, 1u << 29, &size_B));
   assert(size_B == 0xdeadbeefu);
   assert(!hk_line_stipple_table_size_B(1u << 29, 1u, &size_B));
   assert(!hk_line_stipple_table_size_B(1u, 0x20000008u, &size_B));
   assert(!hk_line_stipple_table_size_B(1u << 15, 1u << 14, &size_B));

   /* 32-bit multiply wrap (2^32 and UINT32_MAX * UINT32_MAX). */
   assert(!hk_line_stipple_table_size_B(1u << 16, 1u << 16, &size_B));
   assert(!hk_line_stipple_table_size_B(UINT32_MAX, UINT32_MAX, &size_B));
}

int
main(void)
{
   test_stipple_reciprocal_division();
   test_long_strip_counter_wrap();
   test_parallel_chunk_scan_equivalence();
   test_root_fragment_visibility();
   test_precompiled_setup_kernel();
   test_fs_prolog_compile();
   test_mesh_line_stipple_lowering();
   test_line_is_wide();
   test_fragments_at_viewport_edges();
   test_line_record_start();
   test_strip_joints();
   test_viewport_edges();
   test_stipple_table_size_bounds();
   puts(
      "line stipple: reciprocal, long-strip wrap, parallel scan, root visibility, precomp, FS prolog, mesh lowering, wide lines, fragments at viewport edges, record start, strip joints, viewport edges, table bounds passed");
   return 0;
}
