/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir_agx3c_mesh.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_linker.h"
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
         .dev = {
            .chip = chips[i],
            .encoding = agx_chip_isa_encoding(chips[i]),
         },
         .reserved_preamble = AGX_ABI_FUNI_ROOT + 4,
         .no_preamble = true,
         .fs.cf_base = pkey.cf_base,
         .fs.nr_samples = 1,
      };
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
      ralloc_free(s);
   }
}

/* The record of a stippled line: the column (row, if y-major) its pattern
 * starts at, and how many columns it draws. A fragment's position in the
 * pattern is its distance from the start (agx_nir_lower_line_stipple()). */
struct line_record {
   int32_t start;
   uint32_t steps;
   bool y_major;
};

struct test_line {
   float x0, y0, x1, y1;
};

#define RECORD_ROOT_B 64
#define RECORD_SCALE  128.0f

struct record_root {
   uint32_t flags;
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
      nir_def_replace(&intr->def,
                      nir_imm_vec4(b, RECORD_SCALE, RECORD_SCALE, RECORD_SCALE,
                                   RECORD_SCALE));
   } else {
      assert(nir_src_as_uint(intr->src[0]) == RECORD_ROOT_B + 16);
      nir_def_replace(&intr->def, nir_imm_int(b, root->flags));
   }
   return true;
}

/* Evaluate the records of @lines as the setup kernel computes them, or as a
 * native mesh shader does, by folding the shader code. */
static void
evaluate_line_records(const struct test_line *lines, unsigned count, bool wide,
                      bool mesh, struct line_record *out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "line_stipple_record");
   for (unsigned i = 0; i < count; ++i) {
      /* The viewport maps multiples of 1/1024 pixel exactly. */
      const float w = i & 1 ? 2.0f : 1.0f, scale = w / RECORD_SCALE;
      nir_def *p[2] = {
         nir_imm_vec4(&b, (lines[i].x0 - RECORD_SCALE) * scale,
                      (lines[i].y0 - RECORD_SCALE) * scale, 0.5f * w, w),
         nir_imm_vec4(&b, (lines[i].x1 - RECORD_SCALE) * scale,
                      (lines[i].y1 - RECORD_SCALE) * scale, 0.5f * w, w),
      };
      nir_def *record;
      if (mesh) {
         record = agx_nir_mesh_line_stipple_record(&b, p[0], p[1],
                                                   RECORD_ROOT_B, false);
      } else {
         nir_def *vp = nir_imm_float(&b, RECORD_SCALE);
         record = libagx_line_stipple_segment_record(
            &b, p[0], p[1], nir_imm_int(&b, 1), nir_imm_bool(&b, wide), vp, vp,
            vp, vp);
      }
      nir_store_global(&b, record, nir_imm_int64(&b, i * 8), .align_mul = 4);
   }

   struct record_root root = {.flags = 1u | (wide ? 4u : 0u)};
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
         const uint32_t word = nir_src_comp_as_uint(intr->src[0], 1);
         out[nir_src_as_uint(intr->src[1]) / 8] = (struct line_record){
            .start = nir_src_comp_as_int(intr->src[0], 0),
            .steps = mesh ? 0 : word >> 1,
            .y_major = word & 1,
         };
         stores++;
      }
   }
   assert(stores == count);
   ralloc_free(b.shader);
}

/* The distance from the segment to the center of a diamond, as the diamond
 * measures it. It is convex along the segment, so its minimum is at an end
 * or where the segment passes the center in x or y. */
static double
diamond_distance(const double u[2], const double v[2], double cu, double cv)
{
   double t[4] = {0.0, 1.0, 0.0, 0.0}, best = INFINITY;
   if (u[0] != u[1])
      t[2] = CLAMP((cu - u[0]) / (u[1] - u[0]), 0.0, 1.0);
   if (v[0] != v[1])
      t[3] = CLAMP((cv - v[0]) / (v[1] - v[0]), 0.0, 1.0);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i) {
      const double d = fabs(u[0] + (u[1] - u[0]) * t[i] - cu) +
                       fabs(v[0] + (v[1] - v[0]) * t[i] - cv);
      best = MIN2(best, d);
   }
   return best;
}

/* The columns a line of width 1 draws by the diamond-exit rule, with the line
 * moved by @nudge in its minor coordinate. */
static struct line_record
reference_record(const struct test_line *l, double nudge)
{
   const bool y_major = fabs(l->y1 - l->y0) > fabs(l->x1 - l->x0);
   const double u[2] = {y_major ? l->y0 : l->x0, y_major ? l->y1 : l->x1};
   double v[2] = {y_major ? l->x0 : l->y0, y_major ? l->x1 : l->y1};
   for (unsigned i = 0; i < 2; ++i)
      v[i] += nudge;

   const int dir = u[0] < u[1] ? 1 : -1;
   const int rows[2] = {floor(MIN2(v[0], v[1])) - 1,
                        floor(MAX2(v[0], v[1])) + 1};
   struct line_record r = {.y_major = y_major};
   for (int c = floor(u[0]) - dir; c != (int)floor(u[1]) + 2 * dir; c += dir) {
      bool drawn = false;
      for (int row = rows[0]; row <= rows[1]; ++row) {
         const double cu = c + 0.5, cv = row + 0.5;
         drawn |= diamond_distance(u, v, cu, cv) < 0.5 &&
                  fabs(u[1] - cu) + fabs(v[1] - cv) >= 0.5;
      }
      if (!drawn)
         continue;
      if (!r.steps)
         r.start = c;
      assert((!nudge || c == r.start + dir * (int)r.steps) && "no gaps");
      r.steps++;
   }
   return r;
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
                  const struct line_record *got, const struct line_record *want,
                  bool has_steps)
{
   if (!want->steps && (!has_steps || !got->steps))
      return true;
   if (got->start == want->start && got->y_major == want->y_major &&
       (!has_steps || got->steps == want->steps))
      return true;

   fprintf(stderr, "FAIL %s, width %s: line %g,%g -> %g,%g: starts at %d", path,
           wide ? "2 or more" : "1", l->x0, l->y0, l->x1, l->y1, got->start);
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

/* The pattern of a line starts at its first fragment, wherever the line is
 * between pixel centers and edges, in both records. */
static void
test_line_record_start(void)
{
   static struct test_line lines[4096];
   static struct line_record want[ARRAY_SIZE(lines)], got[ARRAY_SIZE(lines)];
   unsigned failures = 0;

   for (int wide = 0; wide <= 1; ++wide) {
      unsigned count = 0, edges = 0, corners = 0;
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
      const unsigned straight = count;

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

      /* A line of width 1 on a tie must be drawn like the lines next to it.
       * Where they differ (it ends on the outline of a diamond) either is
       * right. The rule for wider lines has no such ties. */
      bool compare[ARRAY_SIZE(lines)];
      for (unsigned i = 0; i < count; ++i) {
         if (wide) {
            want[i] = reference_wide_record(&lines[i]);
            compare[i] = true;
            corners += want[i].steps && starts_on_corner(&lines[i]);
            continue;
         }
         want[i] = reference_record(&lines[i], -0x1p-20);
         const struct line_record other = reference_record(&lines[i], 0x1p-20);
         compare[i] =
            want[i].start == other.start && want[i].steps == other.steps;
         assert((compare[i] && want[i].steps) || i >= straight);
         const struct line_record exact = reference_record(&lines[i], 0.0);
         edges += compare[i] && (exact.steps != want[i].steps ||
                                 exact.start != want[i].start);
      }
      /* Lines that only touch the diamonds of a column in some column, and wide
       * lines that must not start where one of width 1 does. */
      assert(wide ? corners >= 40 : edges >= 40);

      for (int mesh = 1; mesh >= 0; --mesh) {
         for (unsigned i = 0; i < count; i += 32) {
            evaluate_line_records(lines + i, MIN2(count - i, 32), wide, mesh,
                                  got + i);
         }
         unsigned shown = 0;
         for (unsigned i = 0; i < count; ++i) {
            if (!compare[i] || shown >= 8)
               continue;
            shown += !check_line_record(mesh ? "mesh" : "kernel", &lines[i],
                                        wide, &got[i], &want[i], !mesh);
         }
         failures += shown;
      }
   }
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
   test_line_record_start();
   test_stipple_table_size_bounds();
   puts(
      "line stipple: reciprocal, long-strip wrap, parallel scan, root visibility, precomp, FS prolog, mesh lowering, wide lines, record start, table bounds passed");
   return 0;
}
