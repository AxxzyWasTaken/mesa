/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Conservative overestimate rasterization applies only to triangle mesh
 * shaders. On M5, point and line mesh shaders also compile
 * HK_MESH_VARIANT_SW for PerVertexKHR fragment inputs; binding one with
 * overestimate set must not select the triangle-only conservative geometry
 * shader. That shader has to keep clip and cull distances of the input
 * triangle (issue #3544).
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"
#include "hk_nir_eval_test.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct mesh_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_buffer cmd;
   struct hk_api_shader *mesh;
   struct hk_api_shader *fs;
};

static void
fixture_init(struct mesh_fixture *f, enum mesa_prim prim)
{
   memset(f, 0, sizeof(*f));
   f->mesh = calloc(1, sizeof(struct hk_api_shader) +
                          HK_MESH_VARIANTS * sizeof(struct hk_shader));
   f->fs = calloc(1, sizeof(struct hk_api_shader) + sizeof(struct hk_shader));
   CHECK(f->mesh && f->fs);

   f->pdev.dev.chip = AGX_CHIP_G17G;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = AGX_CHIP_G17G;
   f->cmd.vk.base.device = &f->dev.vk;

   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;

   f->mesh->vk.stage = MESA_SHADER_MESH;
   hk_sw_mesh_variant(f->mesh)->compiled = true;
   hk_sw_mesh_variant(f->mesh)->info.mesh.prim = prim;
   f->fs->vk.stage = MESA_SHADER_FRAGMENT;
   f->cmd.state.gfx.shaders[MESA_SHADER_MESH] = f->mesh;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs;
}

static void
fixture_fini(struct mesh_fixture *f)
{
   free(f->fs);
   free(f->mesh);
}

static void
test_overestimate_needs_triangles(void)
{
   static const enum mesa_prim prims[] = {
      MESA_PRIM_POINTS,
      MESA_PRIM_LINES,
      MESA_PRIM_TRIANGLES,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(prims); ++i) {
      struct mesh_fixture f;
      fixture_init(&f, prims[i]);

      const bool triangles = prims[i] == MESA_PRIM_TRIANGLES;
      CHECK(hk_conservative_rast_mesh_active(&f.cmd) == triangles);
      CHECK(hk_conservative_rast_active(&f.cmd) == triangles);

      fixture_fini(&f);
   }
}

static void
test_per_vertex_non_triangles_keep_sw_mesh(void)
{
   static const enum mesa_prim prims[] = {
      MESA_PRIM_POINTS,
      MESA_PRIM_LINES,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(prims); ++i) {
      struct mesh_fixture f;
      fixture_init(&f, prims[i]);
      hk_any_variant(f.fs)->info.fs.per_vertex_inputs =
         BITFIELD64_BIT(VARYING_SLOT_VAR0);

      /* The software mesh path stays on for PerVertexKHR inputs, with the
       * native passthrough geometry shader in place of the conservative one.
       */
      CHECK(!hk_conservative_rast_mesh_active(&f.cmd));
      CHECK(hk_m5_mesh_per_vertex_active(&f.cmd));
      CHECK(hk_mesh_sw_active(&f.cmd));

      fixture_fini(&f);
   }
}

#define DIST_CLIP 3
#define DIST_CULL 3
#define DIST_ALL  (DIST_CLIP + DIST_CULL)
#define HALF_PX   (1.0f / 64.0f)

struct cons_vertex {
   float pos[4];
   float dist[8];
   float var[4];
};

struct cons_run {
   struct cons_vertex in[3];
   float half_px;
   struct cons_vertex cur, out[HK_CONSERVATIVE_OUT_MAX_VERTS];
   unsigned count;
};

/* The outputs that the fragment shader does not read as smooth. */
static uint64_t flat_mask = UINT64_MAX;
static bool provoking_last;

#define CLIP_SLOTS (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1)
#define CULL_SLOTS (VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1)

/* flat_mask of a fragment shader that reads both kinds of distances. */
#define CLIP_READ (~(CLIP_SLOTS | CULL_SLOTS))

static float *
cons_slot(struct cons_vertex *v, unsigned location)
{
   switch (location) {
   case VARYING_SLOT_POS:
      return v->pos;
   case VARYING_SLOT_CLIP_DIST0:
      return v->dist;
   case VARYING_SLOT_CLIP_DIST1:
      return v->dist + 4;
   case VARYING_SLOT_CULL_DIST0:
      return v->dist + DIST_CLIP;
   case VARYING_SLOT_CULL_DIST1:
      return v->dist + DIST_CLIP + 4;
   case VARYING_SLOT_VAR0:
      return v->var;
   default:
      CHECK(!"unexpected varying");
      return NULL;
   }
}

static bool
cons_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct cons_run *run = env->data;
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index] : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_per_vertex_input: {
      const unsigned v = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      const unsigned location = nir_intrinsic_io_semantics(intr).location +
                                hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(v < 3 && intr->def.bit_size == 32);
      const float *slot = cons_slot(&run->in[v], location);
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         def[c] = hk_eval_f2u(slot[nir_intrinsic_component(intr) + c]);
      return true;
   }
   case nir_intrinsic_load_geometry_param_buffer_poly:
      def[0] = 0;
      return true;
   case nir_intrinsic_load_provoking_last:
      def[0] = provoking_last;
      return true;
   case nir_intrinsic_load_global: {
      const uint64_t addr = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      if (addr == offsetof(struct poly_geometry_params, flat_outputs)) {
         CHECK(intr->def.bit_size == 64);
         def[0] = flat_mask;
      } else {
         /* Half a pixel, and behind it a framebuffer that cuts nothing. */
         const uint64_t half =
            offsetof(struct poly_geometry_params, conservative_ndc_half_x);
         CHECK(addr == half || addr == half + 2 * sizeof(float));
         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            def[c] = hk_eval_f2u(addr == half ? run->half_px
                                 : c < 2      ? -1e30f
                                              : 1e30f);
         }
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned location = nir_intrinsic_io_semantics(intr).location +
                                hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      float *slot = cons_slot(&run->cur, location);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         slot[nir_intrinsic_component(intr) + c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      }
      return true;
   }
   case nir_intrinsic_emit_vertex:
      CHECK(run->count < ARRAY_SIZE(run->out));
      run->out[run->count++] = run->cur;
      return true;
   case nir_intrinsic_end_primitive:
      return true;
   default:
      return false;
   }
}

static nir_shader *
conservative_gs(void)
{
   struct poly_passthrough_gs_key *key =
      calloc(1, poly_passthrough_gs_key_size(0));
   CHECK(key);
   key->prim = MESA_PRIM_TRIANGLES;
   key->outputs = VARYING_BIT_POS | VARYING_BIT_CLIP_DIST0 |
                  VARYING_BIT_CLIP_DIST1 | VARYING_BIT_VAR(0);
   key->clip_distance_array_size = DIST_CLIP;
   key->cull_distance_array_size = DIST_CULL;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
      key->output_components[i] = 4;
      key->output_types[i] = nir_type_uint32;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "conservative");
   hk_nir_passthrough_gs_conservative(&b, key);
   free(key);

   NIR_PASS(_, b.shader, nir_lower_alu_to_scalar, NULL, NULL);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_cse);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   return b.shader;
}

static void
conservative_run(nir_shader *s, struct cons_run *run)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc,
      .intrinsic = cons_intrinsic,
      .data = run,
   };
   CHECK(env.ssa);
   run->count = 0;
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(env.ssa);
}

enum tri_shape {
   TRI_IN_FRONT,  /* every vertex in front of the camera */
   TRI_CROSSES_W, /* one vertex behind it */
   TRI_UNCHANGED, /* no viewport size: emitted as it is */
   TRI_SHAPES,
};

/* The triangle of issue #3544 with vertex `first` leading. Every distance is
 * the clip-space x coordinate, so an emitted clip distance has to be its
 * vertex's own x. */
static struct cons_run
conservative_triangle(enum tri_shape shape, unsigned first)
{
   static const float xy[3][2] = {{-1, -1}, {3, -1}, {-1, 3}};
   struct cons_run run = {
      .half_px = shape == TRI_UNCHANGED ? 0.0f : HALF_PX,
   };
   for (unsigned v = 0; v < 3; ++v) {
      const unsigned i = (first + v) % 3;
      struct cons_vertex *in = &run.in[v];
      in->pos[0] = xy[i][0];
      in->pos[1] = xy[i][1];
      in->pos[2] = 0.25f;
      in->pos[3] = shape == TRI_CROSSES_W && i == 2 ? -0.5f : 1.0f;
      for (unsigned c = 0; c < DIST_ALL; ++c)
         in->dist[c] = in->pos[0];
      for (unsigned c = 0; c < 4; ++c)
         in->var[c] = 10.0f * v + c;
   }
   return run;
}

static void
test_conservative_clip_distance(void)
{
   nir_shader *s = conservative_gs();
   for (unsigned shape = 0; shape < TRI_SHAPES; ++shape) {
      for (unsigned test = 0; test < 3 * 2 * 2; ++test) {
         const unsigned first = test % 3;
         const bool read = (test / 3) % 2;
         provoking_last = test / 6;
         struct cons_run run = conservative_triangle(shape, first);
         const struct cons_vertex *flat = &run.in[provoking_last ? 2 : 0];
         flat_mask = read ? CLIP_READ : UINT64_MAX;
         conservative_run(s, &run);
         flat_mask = UINT64_MAX;
         CHECK(run.count >= 3);
         bool negative = false, positive = false;
         for (unsigned v = 0; v < run.count; ++v) {
            const struct cons_vertex *out = &run.out[v];
            const float x = out->pos[0];
            const float tolerance = 1e-3f * MAX2(fabsf(x), 1.0f);
            for (unsigned c = 0; read && c < DIST_ALL; ++c)
               CHECK(fabsf(out->dist[c] - x) <= tolerance);
            negative |= out->dist[0] < 0.0f;
            positive |= out->dist[0] > 0.0f;

            /* Anything that the fragment shader does not read stays flat. */
            if (shape != TRI_UNCHANGED) {
               CHECK(!memcmp(out->var, flat->var, sizeof(out->var)));
               CHECK(read || !memcmp(out->dist, flat->dist, sizeof(out->dist)));
            }
         }
         CHECK(!read || (negative && positive));
      }
   }
   provoking_last = false;
   ralloc_free(s);
}

static void
test_conservative_cull_distance(void)
{
   nir_shader *s = conservative_gs();
   /* The geometry shader decides for the whole triangle. */
   CHECK(s->info.clip_distance_array_size == 0);
   CHECK(s->info.cull_distance_array_size == 0);

   for (unsigned shape = 0; shape < TRI_SHAPES; ++shape) {
      for (unsigned c = 0; c < DIST_ALL; ++c) {
         struct cons_run run = conservative_triangle(shape, 0);
         for (unsigned v = 0; v < 3; ++v) {
            for (unsigned i = 0; i < DIST_ALL; ++i)
               run.in[v].dist[i] = 1.0f;
            run.in[v].dist[c] = -1.0f;
         }

         /* Negative at every vertex drops the triangle. */
         conservative_run(s, &run);
         CHECK(run.count == 0);

         /* Zero at any one vertex keeps it from being culled. A clip distance
          * leaves only that vertex, which has no area. */
         for (unsigned v = 0; v < 3; ++v) {
            struct cons_run keep = run;
            keep.in[v].dist[c] = 0.0f;
            conservative_run(s, &keep);
            CHECK((keep.count >= 3) == (c >= DIST_CLIP));
            CHECK(keep.count == 0 || keep.count >= 3);
         }
      }

      /* No single half-space rejects all three vertices. */
      struct cons_run run = conservative_triangle(shape, 0);
      for (unsigned v = 0; v < 3; ++v) {
         for (unsigned i = 0; i < DIST_ALL; ++i)
            run.in[v].dist[i] = i == DIST_CLIP + v ? -1.0f : 1.0f;
      }
      conservative_run(s, &run);
      CHECK(run.count >= 3);
   }
   ralloc_free(s);
}

/* The pixels of the 64x64 viewport whose centre the emitted strip covers and
 * its clip and cull distances keep. A centre on an edge counts as covered. */
#define VIEW 64
struct cons_pixels {
   uint64_t row[VIEW];
};

/* The perspective-correct weights of the triangle `v` at the centre of pixel
 * `p`, not normalized. Returns whether the triangle covers the centre. */
static bool
pixel_weights(const struct cons_vertex *v, unsigned p, double weight[3])
{
   const double px = (p % VIEW + 0.5) * 2.0 / VIEW - 1.0;
   const double py = (p / VIEW + 0.5) * 2.0 / VIEW - 1.0;
   double x[3], y[3];
   for (unsigned i = 0; i < 3; ++i) {
      CHECK(v[i].pos[3] > 0.0f);
      x[i] = (double)v[i].pos[0] / v[i].pos[3];
      y[i] = (double)v[i].pos[1] / v[i].pos[3];
   }
   const double area =
      (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
   if (area == 0.0)
      return false;

   bool covered = true;
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned j = (i + 1) % 3, k = (i + 2) % 3;
      weight[i] =
         ((x[j] - px) * (y[k] - py) - (x[k] - px) * (y[j] - py)) / area;
      covered &= weight[i] >= -1e-5;
      weight[i] /= v[i].pos[3];
   }
   return covered;
}

static struct cons_pixels
conservative_pixels(const nir_shader *s, const struct cons_run *run)
{
   const unsigned clips = s->info.clip_distance_array_size;
   const unsigned culls = s->info.cull_distance_array_size;
   struct cons_pixels pixels = {0};

   for (unsigned t = 0; t + 2 < run->count; ++t) {
      const struct cons_vertex *v = &run->out[t];
      bool culled = false;
      for (unsigned c = clips; c < clips + culls; ++c) {
         culled |= !(v[0].dist[c] >= 0.0f || v[1].dist[c] >= 0.0f ||
                     v[2].dist[c] >= 0.0f);
      }
      if (culled)
         continue;

      for (unsigned p = 0; p < VIEW * VIEW; ++p) {
         double weight[3];
         bool drawn = pixel_weights(v, p, weight);
         for (unsigned c = 0; drawn && c < clips; ++c) {
            double distance = 0.0;
            for (unsigned i = 0; i < 3; ++i)
               distance += MAX2(weight[i], 0.0) * v[i].dist[c];
            drawn = distance >= 0.0;
         }
         if (drawn)
            pixels.row[p / VIEW] |= BITFIELD64_BIT(p % VIEW);
      }
   }
   return pixels;
}

static unsigned
pixel_count(const struct cons_pixels *pixels)
{
   unsigned count = 0;
   for (unsigned y = 0; y < VIEW; ++y)
      count += util_bitcount64(pixels->row[y]);
   return count;
}

/* Run the triangle with vertex `first` leading, distance `c` as given and every
 * other distance 1. */
static struct cons_run
conservative_draw(nir_shader *s, const float xyw[3][3], const float dist[3],
                  unsigned c, unsigned first)
{
   struct cons_run run = {.half_px = HALF_PX};
   for (unsigned v = 0; v < 3; ++v) {
      const unsigned i = (first + v) % 3;
      struct cons_vertex *in = &run.in[v];
      in->pos[0] = xyw[i][0];
      in->pos[1] = xyw[i][1];
      in->pos[2] = 0.25f;
      in->pos[3] = xyw[i][2];
      for (unsigned d = 0; d < DIST_ALL; ++d)
         in->dist[d] = d == c ? dist[i] : 1.0f;
   }
   conservative_run(s, &run);
   return run;
}

static struct cons_pixels
conservative_unclipped(nir_shader *s, const float xyw[3][3], unsigned first)
{
   const float ones[3] = {1.0f, 1.0f, 1.0f};
   struct cons_run run = conservative_draw(s, xyw, ones, 0, first);
   struct cons_pixels pixels = conservative_pixels(s, &run);
   CHECK(pixel_count(&pixels) > 0);
   return pixels;
}

/* A flat read gets the value of one vertex in the whole triangle, for a clip
 * distance (issue #3665) as for a cull distance. It changes neither the pixels
 * nor the other slot, which can be read smooth. */
static void
test_conservative_flat_distance_read(void)
{
   nir_shader *s = conservative_gs();
   for (unsigned test = 0; test < TRI_SHAPES * 3; ++test) {
      const unsigned shape = test / 3, first = test % 3;
      struct cons_run run = conservative_triangle(shape, first);
      /* The first plane cuts the triangle, the others do not. */
      for (unsigned v = 0; v < 3; ++v) {
         for (unsigned c = 0; c < DIST_ALL; ++c)
            run.in[v].dist[c] = run.in[v].pos[0] + c;
      }

      flat_mask = 0;
      struct cons_run smooth = run;
      conservative_run(s, &smooth);
      CHECK(smooth.count >= 3);
      const struct cons_pixels pixels = conservative_pixels(s, &smooth);

      for (unsigned slots = 0; slots < 4; ++slots) {
         flat_mask =
            (slots & 1 ? CLIP_SLOTS : 0) | (slots & 2 ? CULL_SLOTS : 0);
         conservative_run(s, &run);
         CHECK(run.count == smooth.count);
         for (unsigned v = 0; v < run.count; ++v) {
            const struct cons_vertex *out = &run.out[v];
            const float x = out->pos[0];
            const float tolerance = 1e-3f * MAX2(fabsf(x), 1.0f);
            for (unsigned c = 0; c < DIST_ALL; ++c) {
               if (shape == TRI_UNCHANGED)
                  CHECK(out->dist[c] == run.in[v].dist[c]);
               else if (slots & BITFIELD_BIT(c >= DIST_CLIP))
                  CHECK(out->dist[c] == run.in[0].dist[c]);
               else
                  CHECK(fabsf(out->dist[c] - (x + c)) <= tolerance);
            }
         }
         const struct cons_pixels drawn = conservative_pixels(s, &run);
         CHECK(!memcmp(&drawn, &pixels, sizeof(drawn)));
      }
   }
   ralloc_free(s);
   flat_mask = UINT64_MAX;
}

enum clip_side {
   CLIP_INSIDE,    /* no vertex is clipped: every pixel stays */
   CLIP_OUTSIDE,   /* no area is left: no pixel stays */
   CLIP_STRADDLES, /* the plane cuts the triangle and its pixels */
};

/* The emitted vertices lie up to half a pixel outside the input triangle, where
 * a distance can have a sign that the triangle has nowhere. That must neither
 * hide nor show a pixel, and does not change the distance that is emitted. */
static void
test_conservative_clip_side(void)
{
   /* The distance to the plane is x - plane * w. */
   static const struct {
      enum clip_side side;
      float plane;
      float xyw[3][3];
   } cases[] = {
      /* An edge on the plane, and the same just inside it. */
      {CLIP_INSIDE, 0.02f, {{0.02f, -0.8f, 1}, {0.8f, 0, 1}, {0.02f, 0.8f, 1}}},
      {CLIP_INSIDE, 0.01f, {{0.02f, -0.8f, 1}, {0.8f, 0, 1}, {0.02f, 0.8f, 1}}},
      /* One vertex on the plane. */
      {CLIP_INSIDE, 0.02f, {{0.02f, 0, 1}, {0.8f, -0.8f, 1}, {0.8f, 0.8f, 1}}},
      /* Smaller than a pixel, whose centre is on the other side. */
      {CLIP_INSIDE, 0.02f,
       {{0.022f, 0.002f, 1}, {0.030f, 0.002f, 1}, {0.026f, 0.012f, 1}}},
      /* The same far from the plane: the distance is the interpolated one. */
      {CLIP_INSIDE, -1.0f,
       {{0.022f, 0.002f, 1}, {0.030f, 0.002f, 1}, {0.026f, 0.012f, 1}}},
      /* An edge on the plane that continues behind the camera. */
      {CLIP_INSIDE, 0.02f,
       {{0.02f, -0.8f, 1}, {0.8f, 0, 1}, {-0.01f, 0.8f, -0.5f}}},

      /* An edge just outside the plane. */
      {CLIP_OUTSIDE, 0.0105f,
       {{-0.8f, 0, 1}, {0.01f, -0.8f, 1}, {0.01f, 0.8f, 1}}},
      {CLIP_OUTSIDE, 0.0105f,
       {{-0.8f, 0, 1}, {0.01f, -0.8f, 1}, {-0.00575f, 0.8f, -0.5f}}},
      /* Smaller than a pixel, whose centre is on the other side. */
      {CLIP_OUTSIDE, 0.0125f,
       {{0.002f, 0.002f, 1}, {0.010f, 0.002f, 1}, {0.006f, 0.012f, 1}}},
      /* Clipping leaves only the edge or the vertex on the plane. */
      {CLIP_OUTSIDE, 0.01f,
       {{-0.8f, 0, 1}, {0.01f, -0.8f, 1}, {0.01f, 0.8f, 1}}},
      {CLIP_OUTSIDE, 0.01f,
       {{-0.8f, -0.8f, 1}, {0.01f, 0, 1}, {-0.8f, 0.8f, 1}}},

      {CLIP_STRADDLES, 0.02f,
       {{-0.8f, -0.8f, 1}, {0.8f, 0, 1}, {-0.8f, 0.8f, 1}}},
      {CLIP_STRADDLES, 0.02f,
       {{0.8f, -0.8f, 1}, {-0.8f, 0, 1}, {0.8f, 0.8f, 1}}},
      {CLIP_STRADDLES, 0.02f,
       {{-0.8f, -0.8f, 1}, {0.8f, 0, 1}, {-0.8f, 0.8f, -0.5f}}},
   };

   nir_shader *s = conservative_gs();
   flat_mask = CLIP_READ;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const float plane = cases[i].plane;
      float dist[3];
      for (unsigned v = 0; v < 3; ++v)
         dist[v] = cases[i].xyw[v][0] - plane * cases[i].xyw[v][2];

      for (unsigned test = 0; test < DIST_CLIP * 3; ++test) {
         const unsigned c = test / 3, first = test % 3;
         struct cons_run run =
            conservative_draw(s, cases[i].xyw, dist, c, first);
         CHECK((run.count == 0) == (cases[i].side == CLIP_OUTSIDE));
         for (unsigned v = 0; v < run.count; ++v) {
            const float *pos = run.out[v].pos;
            const float tolerance =
               1e-3f * MAX2(MAX2(fabsf(pos[0]), pos[3]), 1.0f);
            CHECK(fabsf(run.out[v].dist[c] - (pos[0] - plane * pos[3])) <=
                  tolerance);
         }

         /* The plane decides about a pixel that is on one side of it. */
         const struct cons_pixels whole =
            conservative_unclipped(s, cases[i].xyw, first);
         const struct cons_pixels drawn = conservative_pixels(s, &run);
         for (unsigned p = 0; p < VIEW * VIEW; ++p) {
            const float x = (p % VIEW + 0.5f) * 2.0f / VIEW - 1.0f;
            const bool in_whole =
               whole.row[p / VIEW] & BITFIELD64_BIT(p % VIEW);
            const bool in_drawn =
               drawn.row[p / VIEW] & BITFIELD64_BIT(p % VIEW);
            if (cases[i].side == CLIP_OUTSIDE)
               CHECK(!in_drawn);
            else if (cases[i].side == CLIP_INSIDE || x - HALF_PX >= plane)
               CHECK(in_drawn == in_whole);
            else
               CHECK(!in_drawn || (in_whole && x + HALF_PX >= plane));
         }
      }
   }
   flat_mask = UINT64_MAX;
   ralloc_free(s);
}

/* Zero of either sign is inside. A NaN is not, and hides the triangle. */
static void
test_conservative_clip_special(void)
{
   static const float xyw[3][3] = {
      {0.02f, -0.8f, 1}, {0.8f, 0, 1}, {0.02f, 0.8f, 1},
   };
   static const struct {
      float dist[3];
      bool nan;
   } cases[] = {
      {{0.0f, 0.0f, 0.0f}, false},
      {{-0.0f, -0.0f, -0.0f}, false},
      {{-0.0f, 0.78f, 0.0f}, false},
      {{NAN, 1.0f, 1.0f}, true},
      {{NAN, 0.0f, 0.0f}, true},
      {{NAN, -1.0f, 1.0f}, true},
      {{NAN, -1.0f, -1.0f}, true},
   };

   nir_shader *s = conservative_gs();
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned test = 0; test < DIST_CLIP * 3; ++test) {
         const unsigned c = test / 3, first = test % 3;
         struct cons_run run =
            conservative_draw(s, xyw, cases[i].dist, c, first);
         CHECK((run.count == 0) == cases[i].nan);

         struct cons_pixels expected = conservative_unclipped(s, xyw, first);
         if (cases[i].nan)
            memset(&expected, 0, sizeof(expected));
         const struct cons_pixels drawn = conservative_pixels(s, &run);
         CHECK(!memcmp(&drawn, &expected, sizeof(drawn)));
      }
   }
   ralloc_free(s);
}

/* The input triangle is culled or kept as a whole. */
static void
test_conservative_cull_whole_triangle(void)
{
   /* (10, 10) (20, 10) (10, 20) in pixels. */
   static const float xyw[3][3] = {
      {-0.6875f, -0.6875f, 1}, {-0.375f, -0.6875f, 1}, {-0.6875f, -0.375f, 1},
   };
   static const struct {
      float dist[3];
      bool culled;
   } cases[] = {
      {{-0.01f, -5.0f, -5.0f}, true},
      {{-1.0f, -1.0f, -1.0f}, true},
      {{NAN, -1.0f, -1.0f}, true},
      {{NAN, NAN, NAN}, true},
      {{1.0f, -1.0f, -1.0f}, false},
      {{0.0f, -1.0f, -1.0f}, false},
      {{-0.0f, -1.0f, -1.0f}, false},
      {{1.0f, 1.0f, -1.0f}, false},
      {{0.0f, 0.0f, 1.0f}, false},
      {{-0.0f, -0.0f, -0.0f}, false},
      {{1.0f, 2.0f, 3.0f}, false},
      {{NAN, 1.0f, -1.0f}, false},
      {{NAN, 1.0f, 2.0f}, false},
      {{NAN, NAN, 0.0f}, false},
   };

   nir_shader *s = conservative_gs();
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned test = 0; test < DIST_CULL * 3; ++test) {
         const unsigned c = DIST_CLIP + test / 3, first = test % 3;
         struct cons_run run =
            conservative_draw(s, xyw, cases[i].dist, c, first);
         CHECK((run.count == 0) == cases[i].culled);

         struct cons_pixels expected = conservative_unclipped(s, xyw, first);
         if (cases[i].culled)
            memset(&expected, 0, sizeof(expected));
         const struct cons_pixels drawn = conservative_pixels(s, &run);
         CHECK(!memcmp(&drawn, &expected, sizeof(drawn)));
      }
   }
   ralloc_free(s);
}

static bool
distance_close(float a, float b, float tolerance)
{
   return isnan(a) || isnan(b) ? isnan(a) && isnan(b)
                               : fabsf(a - b) <= tolerance;
}

/* A fragment shader that reads the cull distances gets the interpolated value
 * of a triangle that is kept, which can be negative at each vertex of an
 * emitted triangle (issue #3658). */
static void
test_conservative_cull_read(void)
{
   static const float xyw[3][3] = {
      {-0.75f, -0.75f, 1}, {0.75f, -0.75f, 1}, {-0.75f, 0.75f, 1},
   };
   static const struct {
      float dist[3];
      bool culled;
   } cases[] = {
      {{1.0f, 2.0f, 3.0f}, false},
      {{1.0f, -1.0f, -1.0f}, false},
      {{-1.0f, 2.0f, -1.0f}, false},
      {{NAN, 1.0f, 2.0f}, false},
      {{-1.0f, -2.0f, -3.0f}, true},
      {{-0.01f, -5.0f, -5.0f}, true},
      {{NAN, -1.0f, -1.0f}, true},
      {{NAN, NAN, NAN}, true},
   };

   flat_mask = 0;
   nir_shader *s = conservative_gs();
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const float *d = cases[i].dist;
      for (unsigned test = 0; test < DIST_CULL * 3; ++test) {
         const unsigned c = DIST_CLIP + test / 3, first = test % 3;
         struct cons_run run = conservative_draw(s, xyw, d, c, first);
         CHECK((run.count == 0) == cases[i].culled);
         if (cases[i].culled)
            continue;

         CHECK(run.count >= 3);
         for (unsigned v = 0; v < run.count; ++v) {
            const float x = (run.out[v].pos[0] + 0.75f) / 1.5f;
            const float y = (run.out[v].pos[1] + 0.75f) / 1.5f;
            const float want = d[0] + x * (d[1] - d[0]) + y * (d[2] - d[0]);
            CHECK(distance_close(run.out[v].dist[c], want, 1e-3f));
         }

         const struct cons_pixels drawn = conservative_pixels(s, &run);
         const struct cons_pixels all = conservative_unclipped(s, xyw, first);
         CHECK(!memcmp(&drawn, &all, sizeof(drawn)));
      }
   }
   ralloc_free(s);
   flat_mask = UINT64_MAX;
}

struct cons_fragment {
   const struct cons_vertex *v;
   double weight[3];
   float dist[8];
};

static bool
cons_fs_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct cons_fragment *frag = env->data;
   const unsigned base =
      nir_intrinsic_has_component(intr) ? nir_intrinsic_component(intr) : 0;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      return true;
   case nir_intrinsic_load_interpolated_input: {
      const unsigned slot = nir_intrinsic_io_semantics(intr).location -
                            VARYING_SLOT_CLIP_DIST0 +
                            hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(slot < 2);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         double sum = 0.0, total = 0.0;
         for (unsigned i = 0; i < 3; ++i) {
            sum += frag->weight[i] * frag->v[i].dist[slot * 4 + base + c];
            total += frag->weight[i];
         }
         env->ssa[intr->def.index][c] = hk_eval_f2u(sum / total);
      }
      return true;
   }
   case nir_intrinsic_store_output: {
      const unsigned slot = nir_intrinsic_io_semantics(intr).location -
                            FRAG_RESULT_DATA0 +
                            hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      CHECK(slot < 2);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         frag->dist[slot * 4 + base + c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      }
      return true;
   }
   default:
      return false;
   }
}

/* A fragment shader that writes every gl_ClipDistance and gl_CullDistance to
 * its colour outputs. Both arrays share the two slots. */
static nir_shader *
distance_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "read distances");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   for (unsigned slot = 0; slot < DIV_ROUND_UP(DIST_ALL, 4); ++slot) {
      const unsigned comps = MIN2(DIST_ALL - slot * 4, 4);
      nir_def *value = nir_load_interpolated_input(
         &b, comps, 32, bary, nir_imm_int(&b, slot),
         .dest_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_CLIP_DIST0,
         .io_semantics.num_slots = DIV_ROUND_UP(DIST_ALL, 4));
      nir_store_output(&b, value, nir_imm_int(&b, 0),
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + slot,
                       .io_semantics.num_slots = 1);
   }
   return b.shader;
}

static void
fragment_run(nir_shader *fs, struct cons_fragment *frag)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_index_ssa_defs(impl);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc,
      .intrinsic = cons_fs_intrinsic,
      .data = frag,
   };
   CHECK(env.ssa);
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(env.ssa);
}

/* A fragment shader that reads both arrays gets the distances of the input
 * triangle at its pixel. */
static void
test_conservative_distance_read(void)
{
   static const float xyw[][3][3] = {
      /* (10, 10) (20, 10) (10, 20) in pixels, also with perspective. */
      {{-0.6875f, -0.6875f, 1}, {-0.375f, -0.6875f, 1}, {-0.6875f, -0.375f, 1}},
      {{-0.6875f, -0.6875f, 1},
       {-0.75f, -1.375f, 2},
       {-0.34375f, -0.1875f, 0.5f}},
      /* (8.3, 8.2) (56.4, 8.2) (8.3, 56.1), 1225 pixels. */
      {{-0.740625f, -0.74375f, 1},
       {0.7625f, -0.74375f, 1},
       {-0.740625f, 0.753125f, 1}},
   };
   /* The clip distances of the second row cut the triangle. */
   static const float dist[2][DIST_ALL][3] = {
      {{4, 5, 6}, {6, 5, 4}, {5, 5, 5}, {1, 2, 3}, {1, -1, -1}, {-1, 2, -1}},
      {{1, -1, 1}, {6, 5, 4}, {1, 1, -1}, {1, 2, 3}, {1, -1, -1}, {-1, 2, -1}},
   };
   /* What the cull distances reach in the last triangle. */
   static const float range[DIST_CULL][2] = {
      {1.017f, 3.021f}, {-1.025f, 0.979f}, {-0.988f, 2.006f},
   };

   flat_mask = CLIP_READ;
   nir_shader *fs = distance_fs();
   nir_shader *s = conservative_gs();
   for (unsigned test = 0; test < ARRAY_SIZE(xyw) * 2 * 3; ++test) {
      const unsigned row = test & 1;
      const unsigned first = (test >> 1) % 3, shape = test / 6;

      struct cons_run run = {.half_px = HALF_PX};
      for (unsigned v = 0; v < 3; ++v) {
         const unsigned i = (first + v) % 3;
         run.in[v].pos[0] = xyw[shape][i][0];
         run.in[v].pos[1] = xyw[shape][i][1];
         run.in[v].pos[2] = 0.25f;
         run.in[v].pos[3] = xyw[shape][i][2];
         for (unsigned c = 0; c < DIST_ALL; ++c)
            run.in[v].dist[c] = dist[row][c][i];
      }
      conservative_run(s, &run);

      float lo[DIST_CULL], hi[DIST_CULL];
      for (unsigned c = 0; c < DIST_CULL; ++c) {
         lo[c] = INFINITY;
         hi[c] = -INFINITY;
      }
      unsigned covered = 0;
      for (unsigned p = 0; p < VIEW * VIEW; ++p) {
         struct cons_fragment expected = {.v = run.in};
         pixel_weights(run.in, p, expected.weight);
         fragment_run(fs, &expected);

         bool any = false;
         for (unsigned t = 0; t + 2 < run.count; ++t) {
            struct cons_fragment frag = {.v = &run.out[t]};
            if (!pixel_weights(frag.v, p, frag.weight))
               continue;
            any = true;
            fragment_run(fs, &frag);
            for (unsigned c = 0; c < DIST_ALL; ++c)
               CHECK(distance_close(frag.dist[c], expected.dist[c], 2e-3f));
            for (unsigned c = 0; c < DIST_CULL; ++c) {
               lo[c] = MIN2(lo[c], frag.dist[DIST_CLIP + c]);
               hi[c] = MAX2(hi[c], frag.dist[DIST_CLIP + c]);
            }
         }
         covered += any;
      }

      /* The whole triangle unless the geometry shader clips it. */
      const bool whole = !row || s->info.clip_distance_array_size;
      CHECK(covered > (whole ? 50 : 20));
      if (whole && shape == ARRAY_SIZE(xyw) - 1) {
         CHECK(covered == 1225);
         for (unsigned c = 0; c < DIST_CULL; ++c) {
            CHECK(distance_close(lo[c], range[c][0], 2e-3f));
            CHECK(distance_close(hi[c], range[c][1], 2e-3f));
         }
      }
   }
   ralloc_free(s);
   ralloc_free(fs);
   flat_mask = UINT64_MAX;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_overestimate_needs_triangles();
   test_per_vertex_non_triangles_keep_sw_mesh();
   test_conservative_clip_distance();
   test_conservative_cull_distance();
   test_conservative_flat_distance_read();
   test_conservative_clip_side();
   test_conservative_clip_special();
   test_conservative_cull_whole_triangle();
   test_conservative_cull_read();
   test_conservative_distance_read();
   glsl_type_singleton_decref();
   printf("hk_conservative_mesh_prim tests passed.\n");
   return 0;
}
