/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * With multisampling, a viewport can end between the samples of a pixel. The
 * scissor has to show that pixel, and the hardware does not cut triangles at
 * the viewport. So the prolog or the epilog of the fragment shader has to kill
 * the samples outside (agx_viewport_cut).
 *
 * This builds these parts, puts in the values of one pixel, and folds them.
 * What is left tells which samples the pixel keeps.
 */
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <vector>
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_debug.h"
#include "compiler/nir/nir_builder.h"
#include "agx_abi.h"
#include "agx_linker.h"
#include "agx_tilebuffer.h"
#include "agx_viewport.h"
extern "C" {
#include "aurora/compiler/agx_nir.h"
}

namespace {

constexpr uint64_t ROOT = 0x100000, TABLE = 0x200000;
constexpr unsigned ROOT_OFFSET = 0x148;
constexpr unsigned SIZE = 128;

/* What a forced-early shader says about the samples that it wants to keep. */
constexpr unsigned SHADER_MASK = 0xb;

struct Samples {
   uint64_t positions;
   unsigned count;
};

/* agx_default_sample_positions(), and two samples on the left. */
constexpr Samples sample_sets[] = {
   {0x44cc, 2},
   {0xeaa26e26, 4},
   {0x1ffb71d3359db759, 8},
   {0xc141, 2},
};

struct Viewport {
   float x0, y0, x1, y1;
};

const std::vector<Viewport> views[] = {
   {{10.7f, 10.7f, 100.2f, 100.2f}},
   {{10.3f, 10.3f, 100.5f, 100.5f}},
   {{10.7f, 100.2f, 100.6f, 10.3f}},
   {{-5.3f, 20.6f, 300.7f, 127.4f}},
   {{16.0f, 8.0f, 80.0f, 108.3f}},
   /* Both edges in one pixel. */
   {{40.2f, 40.3f, 40.8f, 41.7f}},
   /* The shader does not know which one the primitive uses. */
   {{10.7f, 10.7f, 100.2f, 100.2f}, {50.6f, 10.3f, 100.7f, 60.4f}},
   {{10.7f, 10.7f, 40.4f, 40.4f}, {40.6f, 40.6f, 90.5f, 90.5f}},
};

int
fixed(float v)
{
   return (int)floorf(v * 256.0f + 0.5f);
}

unsigned
samples_inside(const Viewport &vp, const Samples &samples, unsigned x,
               unsigned y)
{
   unsigned mask = 0;
   for (unsigned i = 0; i < samples.count; ++i) {
      const unsigned pos = samples.positions >> (8 * i) & 0xff;
      const int at[2] = {(int)(x * 256 + (pos & 0xf) * 16),
                         (int)(y * 256 + (pos >> 4) * 16)};
      const int a[2] = {fixed(vp.x0), fixed(vp.y0)};
      const int b[2] = {fixed(vp.x1), fixed(vp.y1)};
      bool inside = true;
      for (unsigned c = 0; c < 2; ++c)
         inside &= at[c] >= MIN2(a[c], b[c]) && at[c] < MAX2(a[c], b[c]);
      mask |= inside ? 1u << i : 0;
   }
   return mask;
}

struct Pixel {
   unsigned x, y;
   unsigned want;
};

/* A set of viewports, as the shader gets it, and some pixels that they show:
 * all in the first and last column and row, and one inside, but of each side
 * only one. */
struct Scene {
   std::vector<struct agx_viewport_cut> cuts;
   std::vector<Pixel> pixels;
   bool hides = false;

   Scene(const std::vector<Viewport> &viewports, const Samples &samples)
   {
      const struct agx_pixel_inset inset =
         agx_pixel_inset_samples(samples.positions, samples.count);
      std::vector<unsigned> at[2];
      unsigned shown[2][2][2];

      for (unsigned v = 0; v < viewports.size(); ++v) {
         const Viewport &vp = viewports[v];
         cuts.push_back(agx_viewport_cut(vp.x0, vp.x1, vp.y0, vp.y1,
                                         samples.positions, samples.count, SIZE,
                                         SIZE));
         hides |= agx_viewport_cut_hides(&cuts.back());

         agx_viewport_pixel_range(vp.x0, vp.x1, inset.left, inset.right, SIZE,
                                  &shown[v][0][0], &shown[v][0][1]);
         agx_viewport_pixel_range(vp.y0, vp.y1, inset.top, inset.bottom, SIZE,
                                  &shown[v][1][0], &shown[v][1][1]);
         for (unsigned c = 0; c < 2; ++c) {
            const unsigned first = shown[v][c][0], end = shown[v][c][1];
            if (first < end) {
               at[c].push_back(first);
               at[c].push_back((first + end) / 2);
               at[c].push_back(end - 1);
            }
         }
      }

      for (unsigned x : at[0]) {
         for (unsigned y : at[1]) {
            bool visible = false;
            unsigned want = 0;
            for (unsigned v = 0; v < viewports.size(); ++v) {
               visible |= x >= shown[v][0][0] && x < shown[v][0][1] &&
                          y >= shown[v][1][0] && y < shown[v][1][1];
               want |= samples_inside(viewports[v], samples, x, y);
            }
            if (visible)
               pixels.push_back({x, y, want});
         }
      }
   }
};

/* What the shader reads, which has to be the pointer in the root or a part of
 * the table. */
const uint8_t *
memory(const Scene &scene, uint64_t address, unsigned size)
{
   static const uint64_t table = TABLE;
   const uint64_t table_size = scene.cuts.size() * sizeof(scene.cuts[0]);

   if (address >= ROOT + ROOT_OFFSET &&
       address + size <= ROOT + ROOT_OFFSET + sizeof(table))
      return (const uint8_t *)&table + (address - (ROOT + ROOT_OFFSET));
   if (address >= TABLE && address + size <= TABLE + table_size)
      return (const uint8_t *)scene.cuts.data() + (address - TABLE);

   ADD_FAILURE() << "read of " << size << " bytes at " << address;
   return nullptr;
}

struct Inputs {
   const Scene *scene;
   unsigned x, y;
};

bool
lower_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const Inputs *in = (const Inputs *)data;
   nir_def *value;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      EXPECT_EQ(nir_intrinsic_base(intr), (int)AGX_ABI_FUNI_ROOT);
      value = nir_imm_int64(b, ROOT);
      break;
   case nir_intrinsic_load_pixel_coord:
      value = nir_vec2(b, nir_imm_intN_t(b, in->x, 16),
                       nir_imm_intN_t(b, in->y, 16));
      break;
   case nir_intrinsic_load_exported_agx:
      if (nir_intrinsic_base(intr) != AGX_ABI_FOUT_WRITE_SAMPLES)
         return false;
      value = nir_imm_intN_t(b, SHADER_MASK, 16);
      break;
   case nir_intrinsic_load_global_constant: {
      if (!nir_src_is_const(intr->src[0]))
         return false;
      const uint64_t address = nir_src_as_uint(intr->src[0]);
      const unsigned component = intr->def.bit_size / 8;
      const unsigned size = intr->def.num_components * component;
      const uint8_t *from = memory(*in->scene, address, size);
      nir_const_value words[NIR_MAX_VEC_COMPONENTS] = {};
      for (unsigned i = 0; from && i < intr->def.num_components; ++i)
         memcpy(&words[i], from + i * component, component);
      value = nir_build_imm(b, intr->def.num_components, intr->def.bit_size,
                            words);
      break;
   }
   default:
      return false;
   }

   EXPECT_EQ(value->num_components, intr->def.num_components);
   EXPECT_EQ(value->bit_size, intr->def.bit_size);
   nir_def_replace(&intr->def, value);
   return true;
}

void
fold(nir_shader *s)
{
   bool progress;
   do {
      progress = nir_lower_vars_to_ssa(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_algebraic(s);
      progress |= nir_opt_dead_cf(s);
      progress |= nir_opt_loop_unroll(s);
      progress |= nir_opt_remove_phis(s);
      progress |= nir_opt_dce(s);
   } while (progress);
}

struct Result {
   /* The samples that are alive at the end. */
   unsigned live;
   /* The samples that get a colour, and a depth. */
   unsigned colour = 0, depth = 0;
};

/* Run a shader part for a pixel of which the primitive covers @coverage. */
Result
run(nir_shader *s, const Scene &scene, const Pixel &pixel, unsigned coverage)
{
   Inputs in = {&scene, pixel.x, pixel.y};
   bool progress;
   do {
      progress = nir_shader_intrinsics_pass(s, lower_inputs,
                                            nir_metadata_control_flow, &in);
      fold(s);
   } while (progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop)
         nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
   }
   fold(s);

   for (;;) {
      Result result = {coverage};
      nir_intrinsic_instr *read = nullptr;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (read || instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned src = 0;
            switch (intr->intrinsic) {
            case nir_intrinsic_load_sample_mask:
            case nir_intrinsic_load_active_samples_agx:
               read = intr;
               continue;
            case nir_intrinsic_sample_mask_agx:
            case nir_intrinsic_store_zs_agx:
               break;
            case nir_intrinsic_store_local_pixel_agx:
               src = 1;
               break;
            default:
               continue;
            }

            EXPECT_EQ(block->cf_node.parent, &impl->cf_node);
            EXPECT_TRUE(nir_src_is_const(intr->src[src]));
            if (!nir_src_is_const(intr->src[src]))
               return result;
            const unsigned mask = nir_src_as_uint(intr->src[src]);

            if (intr->intrinsic == nir_intrinsic_sample_mask_agx) {
               EXPECT_TRUE(nir_src_is_const(intr->src[1]));
               if (!nir_src_is_const(intr->src[1]))
                  return result;
               result.live &= ~mask | nir_src_as_uint(intr->src[1]);
            } else if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
               result.depth |= mask & result.live;
            } else {
               result.colour |= mask & result.live;
            }
         }
      }
      if (!read)
         return result;

      /* What follows can depend on it. */
      nir_builder b = nir_builder_at(nir_before_instr(&read->instr));
      nir_def_replace(&read->def,
                      nir_imm_intN_t(&b, result.live, read->def.bit_size));
      fold(s);
   }
}

struct Shape {
   const char *name;
   unsigned targets;
   unsigned colormask;
   bool blend;
   bool depth;
   bool sample_shading;
   /* The shader forces early tests, and has a mask of its own. */
   bool early, shader_mask;
   unsigned api_mask;
};

constexpr Shape shapes[] = {
   {"store", 1, 0xf, false, false, false, false, false, 0xff},
   {"blend", 1, 0xf, true, false, false, false, false, 0xff},
   {"some channels", 1, 0x7, false, false, false, false, false, 0xff},
   {"keep", 1, 0, false, false, false, false, false, 0xff},
   {"no target", 0, 0, false, false, false, false, false, 0xff},
   {"three targets", 3, 0xf, true, false, false, false, false, 0xff},
   {"depth", 1, 0xf, false, true, false, false, false, 0xff},
   {"depth and blend", 1, 0xf, true, true, false, false, false, 0xff},
   {"only depth", 0, 0, false, true, false, false, false, 0xff},
   {"API mask", 1, 0xf, false, false, false, false, false, 0x5a},
   {"API mask and blend", 1, 0xf, true, false, false, false, false, 0x5a},
   {"per sample", 1, 0xf, false, false, true, false, false, 0xff},
   {"per sample and blend", 1, 0xf, true, false, true, false, false, 0xff},
   {"early", 1, 0xf, false, false, false, true, false, 0xff},
   {"early and blend", 1, 0xf, true, false, false, true, false, 0xff},
   {"early with a mask", 1, 0xf, false, false, false, true, true, 0xff},
   {"early with a mask, and blend", 1, 0xf, true, false, false, true, true,
    0xff},
};

/* Whether this epilog kills the samples. Of these chips only M5 has 8 of them.
 */
bool
epilog_cuts(enum agx_chip chip, const Shape &shape, unsigned samples)
{
   return agx_viewport_cuts_in_epilog(chip, shape.early) &&
          (samples < 8 || agx_chip_g17_m5(chip));
}

struct agx_fs_epilog_key
epilog_key(enum agx_chip chip, const Shape &shape, unsigned samples,
           unsigned cuts)
{
   const bool m5 = agx_chip_g17_m5(chip);
   struct agx_fs_epilog_key key = {};
   key.nr_samples = samples;
   key.native_imageblock = m5;
   key.max_sample_size_B =
      m5 ? AGX_MAX_RENDER_TARGETS * 16 : AGX_G17P_MAX_BYTES_PER_SAMPLE;
   key.max_bytes_per_tile = m5 ? 65536 : 32768;
   key.max_samples_per_tile = 2048;
   if (agx_chip_is_agx3d(chip)) {
      /* The policy has the limits of M6. */
      key.max_sample_size_B = 0;
      key.max_bytes_per_tile = 0;
      key.max_samples_per_tile = 0;
   }
   agx_fs_epilog_apply_device_policy(chip, &key);

   key.link.loc_written = (uint8_t)BITFIELD_MASK(shape.targets);
   key.link.size_32 = key.link.loc_written;
   key.link.colour_comps = BITFIELD_MASK(4 * shape.targets);
   key.link.write_z = shape.depth;
   key.link.sample_shading = shape.sample_shading;
   key.link.already_ran_zs = shape.early;
   key.link.sample_mask_after_force_early = shape.shader_mask;
   key.defer_api_sample_mask = shape.api_mask != 0xff;
   key.api_sample_mask = shape.api_mask & BITFIELD_MASK(samples);
   key.viewport_cuts = cuts;
   key.viewport_cut_root_B = cuts ? ROOT_OFFSET : 0;

   const auto dst =
      shape.blend ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO;
   for (unsigned rt = 0; rt < ARRAY_SIZE(key.remap); ++rt) {
      key.remap[rt] = rt < shape.targets ? rt : -1;
      if (rt < shape.targets) {
         key.rt_formats[rt] = PIPE_FORMAT_R8G8B8A8_UNORM;
         key.blend.rt[rt].colormask = shape.colormask;
         key.blend.rt[rt].mode = agx_pack_blend_standard(
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, dst, PIPE_BLEND_ADD,
            PIPE_BLENDFACTOR_ONE, dst);
      }
   }
   return key;
}

unsigned
count(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
   }
   return n;
}

/* As hk_get_prolog_epilog_locked() does. */
nir_shader *
build_epilog(enum agx_chip chip, const struct agx_fs_epilog_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "viewport cut epilog");

   if (agx_chip_native_agx3(chip) || key->link.sample_shading) {
      agx_nir_fs_epilog_g17p(&b, key);
      agx_preprocess_nir(b.shader);
      if (!key->link.sample_shading &&
          (count(b.shader, nir_intrinsic_store_zs_agx) > 1 ||
           count(b.shader, nir_intrinsic_sample_mask_agx) > 1))
         agx_nir_hoist_g17p_zs_writes(b.shader);
   } else {
      agx_nir_fs_epilog(&b, key);
      agx_preprocess_nir(b.shader);
   }

   if (agx_chip_is_agx3d(chip))
      agx_nir_lower_g18_tile_samples(b.shader, key->nr_samples);
   else
      agx_nir_lower_g17p_tile_samples(b.shader, key->nr_samples);
   return b.shader;
}

class ViewportCut : public ::testing::Test {
 protected:
   ViewportCut() { glsl_type_singleton_init_or_ref(); }
   ~ViewportCut() { glsl_type_singleton_decref(); }
};

TEST_F(ViewportCut, Part)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G15S,
         AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S,
         AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));
      EXPECT_EQ(agx_viewport_cuts_in_epilog(chip, false),
                agx_chip_native_agx3(chip));
      EXPECT_EQ(agx_viewport_cuts_in_epilog(chip, true),
                agx_chip_agx3_path(chip));
   }
}

TEST_F(ViewportCut, Prolog)
{
   unsigned partial = 0;

   for (const Samples &samples : sample_sets) {
      const unsigned all = BITFIELD_MASK(samples.count);

      for (const std::vector<Viewport> &viewports : views) {
         const Scene scene(viewports, samples);
         for (const Pixel &pixel : scene.pixels) {
            for (unsigned api_mask : {0xffu, 0x5au}) {
               for (bool tests : {false, true}) {
                  SCOPED_TRACE(::testing::Message()
                               << samples.count << " samples, view "
                               << &viewports - views << ", pixel " << pixel.x
                               << ", " << pixel.y << ", API mask " << api_mask
                               << ", tests=" << tests);
                  struct agx_fs_prolog_key key = {};
                  key.api_sample_mask = api_mask;
                  key.run_zs_tests = tests;
                  key.nr_samples = samples.count;
                  key.viewport_cuts = scene.cuts.size();
                  key.viewport_cut_root_B = ROOT_OFFSET;

                  nir_builder b = nir_builder_init_simple_shader(
                     MESA_SHADER_FRAGMENT, &agx_nir_options, "cut prolog");
                  agx_nir_fs_prolog(&b, &key);
                  agx_preprocess_nir(b.shader);
                  const Result result = run(b.shader, scene, pixel, all);
                  EXPECT_EQ(result.live, pixel.want & api_mask);
                  ralloc_free(b.shader);
               }
            }
            partial += pixel.want && pixel.want != all;
         }
      }
   }
   EXPECT_GT(partial, 0u);
}

/* Draws without an edge between two samples keep the prolog they had. */
TEST_F(ViewportCut, NoCutNoWork)
{
   struct agx_fs_prolog_key key = {};
   key.api_sample_mask = 0xff;
   key.nr_samples = 4;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "prolog");
   agx_nir_fs_prolog(&b, &key);
   EXPECT_FALSE(b.shader->info.fs.uses_discard);
   EXPECT_EQ(count(b.shader, nir_intrinsic_sample_mask_agx), 0u);
   EXPECT_EQ(count(b.shader, nir_intrinsic_load_global_constant), 0u);
   ralloc_free(b.shader);

   for (const Shape &shape : shapes) {
      SCOPED_TRACE(shape.name);
      const struct agx_fs_epilog_key ekey =
         epilog_key(AGX_CHIP_G17P, shape, 4, 0);
      nir_shader *s = build_epilog(AGX_CHIP_G17P, &ekey);
      EXPECT_EQ(count(s, nir_intrinsic_load_global_constant), 0u);
      ralloc_free(s);
   }
}

TEST_F(ViewportCut, Epilog)
{
   unsigned partial = 0;

   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
                              AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (const Shape &shape : shapes) {
         for (const Samples &samples : sample_sets) {
            if (!epilog_cuts(chip, shape, samples.count))
               continue;
            for (const std::vector<Viewport> &viewports : views) {
               /* All views with one shape, and a few with the others. */
               if (&shape != shapes && (&viewports - views) % 3)
                  continue;
               const Scene scene(viewports, samples);
               const struct agx_fs_epilog_key key =
                  epilog_key(chip, shape, samples.count, scene.cuts.size());
               nir_shader *built = build_epilog(chip, &key);

               for (const Pixel &pixel : scene.pixels) {
                  const unsigned all = BITFIELD_MASK(samples.count);
                  const unsigned coverage =
                     (pixel.x ^ pixel.y) & 1 ? all : all & 0x6e;
                  SCOPED_TRACE(::testing::Message()
                               << agx_chip_name(chip) << ", " << shape.name
                               << ", " << samples.count << " samples, view "
                               << &viewports - views << ", pixel " << pixel.x
                               << ", " << pixel.y);

                  nir_shader *s = nir_shader_clone(nullptr, built);
                  const Result result = run(s, scene, pixel, coverage);
                  ralloc_free(s);

                  const unsigned want =
                     pixel.want & coverage & shape.api_mask &
                     (shape.shader_mask ? SHADER_MASK : ~0u);

                  /* If the shader has run the tests, the samples stay alive and
                   * only their colours are left out. On M3, M4 and A18 Pro a
                   * depth write runs them for the samples that it names, and
                   * must not have a coverage update that does it again. */
                  if (shape.early ||
                      (shape.depth && agx_chip_native_agx3(chip))) {
                     EXPECT_EQ(result.live & want, want);
                  } else {
                     EXPECT_EQ(result.live, want);
                  }

                  /* One of the samples is enough to keep a target. */
                  if (shape.targets && shape.colormask) {
                     EXPECT_EQ(result.colour, want);
                  } else {
                     EXPECT_EQ(result.colour & ~want, 0u);
                  }
                  EXPECT_EQ(result.depth, shape.depth ? want : 0);
                  partial += want && want != (coverage & shape.api_mask);
               }
               ralloc_free(built);
            }
         }
      }
   }
   EXPECT_GT(partial, 0u);
}

/* The lookup must not leave a loop over the samples around the tile accesses,
 * however many viewports there are. */
TEST_F(ViewportCut, EpilogKeepsItsShape)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
                              AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      for (const Shape &shape : shapes) {
         for (unsigned samples : {2u, 4u, 8u}) {
            if (!epilog_cuts(chip, shape, samples))
               continue;

            unsigned without = 0;
            for (unsigned viewports : {0u, 1u, 7u, 16u}) {
               SCOPED_TRACE(::testing::Message()
                            << agx_chip_name(chip) << ", " << shape.name << ", "
                            << samples << " samples, " << viewports
                            << " viewports");
               const struct agx_fs_epilog_key key =
                  epilog_key(chip, shape, samples, viewports);
               nir_shader *s = build_epilog(chip, &key);
               unsigned loops = 0;

               nir_foreach_block(block, nir_shader_get_entrypoint(s))
                  loops += nir_block_get_following_loop(block) != nullptr;
               ralloc_free(s);

               if (viewports) {
                  EXPECT_LE(loops, without);
               } else {
                  without = loops;
               }
            }
         }
      }
   }
}

TEST_F(ViewportCut, NativeEpilogsCompile)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      for (const Shape &shape : shapes) {
         for (unsigned samples : {2u, 4u}) {
            for (unsigned viewports : {1u, 2u, 7u, 16u}) {
               SCOPED_TRACE(::testing::Message()
                            << agx_chip_name(chip) << ", " << shape.name << ", "
                            << samples << " samples, " << viewports
                            << " viewports");
               const struct agx_fs_epilog_key fs =
                  epilog_key(chip, shape, samples, viewports);
               nir_shader *s = build_epilog(chip, &fs);

               struct agx_shader_key key = {};
               agx_device_key_set_target(&key.dev, chip);
               key.no_preamble = true;
               key.secondary = true;
               key.fs.nr_samples = samples;
               key.fs.generated_blend = true;
               if (shape.targets > 1) {
                  for (unsigned rt = 0; rt < shape.targets; ++rt)
                     BITSET_SET(key.g17p_tile_partitions, 4 * rt);
               }
               struct agx_shader_part part = {};
               EXPECT_TRUE(agx_compile_shader_nir(s, &key, &part))
                  << agx_last_compile_refusal();
               free(part.binary);
               ralloc_free(s);
            }
         }
      }
   }
}

} // namespace
