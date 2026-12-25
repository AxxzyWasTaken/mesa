/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <string.h>

#include "aurora/compiler/agx_compiler.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_native_descriptor.h"
#include "hk_nir_eval_test.h"
#include "hk_nir_lower_sampler_minmax.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "vk_alloc.h"

/* Keep assert() active in NDEBUG builds, while letting NIR headers above see
 * the build's NDEBUG so nir_validate_shader() matches libnir (inline no-op
 * when NDEBUG is defined). */
#undef NDEBUG
#include <assert.h>

/* Capture descriptors added by hk_CreateSampler without a GPU heap. */
static struct hk_native_sampler_descriptor packed[4];
static struct hk_rc_sampler entries[4];
static unsigned packed_count;

static unsigned failures;

__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   assert(packed_count < ARRAY_SIZE(packed));
   packed[packed_count] = *desc;
   entries[packed_count].index = packed_count + 1;
   memcpy(&entries[packed_count].key, desc->opaque,
          sizeof(entries[packed_count].key));
   *out = &entries[packed_count];
   packed_count++;
   return VK_SUCCESS;
}

__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;
void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   assert(rc >= &entries[0] && rc < &entries[ARRAY_SIZE(entries)]);
}

static void
check_sampler_creation(struct hk_device *dev, enum agx_chip chip,
                       VkFilter filter, VkSamplerMipmapMode mipmap,
                       VkSamplerReductionMode mode,
                       bool expect_emulated)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->dev.chip = dev->dev.chip = chip;
   p_atomic_set(&pdev->minmax_emulation, 0);
   packed_count = 0;

   const VkSamplerReductionModeCreateInfo reduction = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = mode,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &reduction,
      .magFilter = filter,
      .minFilter = filter,
      .mipmapMode = mipmap,
   };
   VkSampler vk_samp;
   VkResult result =
      hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &vk_samp);
   assert(result == VK_SUCCESS);

   struct hk_sampler *sampler = hk_sampler_from_handle(vk_samp);
   if (expect_emulated) {
      const uint16_t expected_flag =
         mode == VK_SAMPLER_REDUCTION_MODE_MIN ? HK_SAMPLER_REDUCTION_MODE_MIN
                                               : HK_SAMPLER_REDUCTION_MODE_MAX;
      assert(sampler->minmax_flags == expected_flag);
      assert(p_atomic_read(&pdev->minmax_emulation) == 1);
      if (hk_descriptor_generation_is_agx2(
             agx_chip_descriptor_generation(chip))) {
         assert(packed_count == 1);
         assert(sampler->minmax_orig_word.opaque[0] != 0 || sampler->minmax_orig_word.opaque[1] != 0);
      } else {
         /* Gen9 keeps original state in planes[0].hw and point-tap in unbiased. */
         assert(packed_count == 2);
         assert(sampler->planes[0].unbiased != NULL);
      }
   } else {
      assert(sampler->minmax_flags == 0);
      assert(p_atomic_read(&pdev->minmax_emulation) == 0);
      assert(packed_count == 1);
      if (hk_chip_has_native_sampler_minmax(chip) &&
          mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
         const struct hk_native_sampler_state expected = {
            .maximum_anisotropy = 1,
            .magnify = filter == VK_FILTER_LINEAR ? AGX_FILTER_LINEAR
                                                  : AGX_FILTER_NEAREST,
            .minify = filter == VK_FILTER_LINEAR ? AGX_FILTER_LINEAR
                                                 : AGX_FILTER_NEAREST,

            .wrap_s = AGX_WRAP_REPEAT,
            .wrap_t = AGX_WRAP_REPEAT,
            .wrap_r = AGX_WRAP_REPEAT,
            .reduction_mode =
               mode == VK_SAMPLER_REDUCTION_MODE_MIN
                  ? HK_SAMPLER_REDUCTION_MINIMUM
                  : HK_SAMPLER_REDUCTION_MAXIMUM,
         };
         struct hk_native_sampler_descriptor reference;
         assert(hk_pack_native_sampler(chip, &reference, &expected));
         assert(memcmp(&packed[0], &reference, sizeof(reference)) == 0);
      }
   }

   hk_DestroySampler(hk_device_to_handle(dev), vk_samp, NULL);
}

static void
check_nir_lowering(enum agx_chip chip, bool expect_lowered)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &opts, "minmax_test");

   nir_def *tex_handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                                .desc_set = 0);
   nir_def *samp_handle = nir_bindless_sampler_agx(&b, nir_imm_int(&b, 0),
                                                   nir_imm_intN_t(&b, 0, 16),
                                                   .desc_set = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.75f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .io_semantics.location = FRAG_RESULT_DATA0);
   nir_validate_shader(b.shader, "before minmax");

   assert(hk_nir_has_minmax_candidates(b.shader));
   bool progress = hk_nir_lower_sampler_minmax(b.shader, chip, false);
   assert(progress == expect_lowered);
   nir_validate_shader(b.shader, "after minmax");

   ralloc_free(b.shader);
}

/*
 * Run a magnified MIN/MAX sample end to end: a sampler from hk_CreateSampler(),
 * the lowered shader after the preamble pass, and each tap filtered with the
 * sampler state the hardware would read. The preamble pass matters because it
 * can bind a sampler from its descriptor instead of from the sampler heap.
 */
#define SIZE  8
#define CUBES 2

/* Shader addresses are host pointers into this block. */
static struct {
   struct hk_root_descriptor_table root;
   struct hk_sampled_image_descriptor desc;
   uint64_t sampler_heap[ARRAY_SIZE(packed) + 1][4];
} gpu;

/* Shader inputs, as word offsets into sim.input. */
enum {
   IN_COORD = 0,
   IN_LOD = 4, /* or bias */
   IN_MIN_LOD = 5,
   IN_DDX = 8,
   IN_DDY = 12,
};

struct sim {
   float input[16];
   uint32_t result[4];
   void (*tex)(struct hk_eval_env *env, nir_tex_instr *tex);
   unsigned border_shift; /* of the border colour in a sampler word */
   unsigned tap_count;
   unsigned txs_count;
   uint64_t uniforms[512];
   uint64_t bound_samplers[16];
};

/* Texels are distinct in every channel, and each channel orders them its own
 * way, so choosing or blending any wrong texel shows up. */
static float
texel(unsigned layer, unsigned x, unsigned y, unsigned c)
{
   static const unsigned mul[4] = {1, 1023, 389, 717};
   const unsigned id = (layer * SIZE + y) * SIZE + x;
   return (id * mul[c]) & 1023;
}

/* Vulkan's cube face selection, on a direction or an exact surface point. */
static unsigned
cube_face(const float *d, float *s, float *t)
{
   const float ax = fabsf(d[0]), ay = fabsf(d[1]), az = fabsf(d[2]);
   unsigned face;
   float sc, tc, ma;
   if (az >= ax && az >= ay) {
      face = d[2] < 0 ? 5 : 4;
      sc = d[2] < 0 ? -d[0] : d[0];
      tc = -d[1];
      ma = az;
   } else if (ay >= ax) {
      face = d[1] < 0 ? 3 : 2;
      sc = d[0];
      tc = d[1] < 0 ? -d[2] : d[2];
      ma = ay;
   } else {
      face = d[0] < 0 ? 1 : 0;
      sc = d[0] < 0 ? d[2] : -d[2];
      tc = -d[1];
      ma = ax;
   }
   *s = 0.5f * sc / ma + 0.5f;
   *t = 0.5f * tc / ma + 0.5f;
   return face;
}

static void
cube_point(unsigned face, float sc, float tc, float ma, float *d)
{
   const float p[6][3] = {
      {ma, -tc, -sc}, {-ma, -tc, sc}, {sc, ma, tc},
      {sc, -ma, -tc}, {sc, -tc, ma},  {-sc, -tc, -ma},
   };
   memcpy(d, p[face], sizeof(p[face]));
}

/* Move a texel one step past an edge of its cube face to the adjacent face. In
 * half texels the faces lie at +-size, and the texel is the one whose centre is
 * one half texel down the adjacent face. */
static unsigned
cube_cross_edge(unsigned layer, int size, int *x, int *y)
{
   const float sc = CLAMP(2 * *x + 1 - size, -size, size);
   const float tc = CLAMP(2 * *y + 1 - size, -size, size);
   float d[3], s, t;
   cube_point(layer % 6, sc, tc, size - 1, d);
   layer = layer - layer % 6 + cube_face(d, &s, &t);
   *x = (int)floorf(s * size);
   *y = (int)floorf(t * size);
   return layer;
}

/* The four texels of a linear footprint, with seamless cube edges. A cube
 * corner has only three; the missing one gets no weight. */
struct footprint {
   unsigned layer[4];
   int x[4], y[4];
   float weight[4];
   bool edge, corner;
};

static struct footprint
linear_footprint(bool cube, unsigned layer, float s, float t)
{
   const float u = s * SIZE - 0.5f, v = t * SIZE - 0.5f;
   struct footprint f = {0};
   for (unsigned i = 0; i < 4; ++i) {
      const int x = (int)floorf(u) + (i & 1), y = (int)floorf(v) + (i >> 1);
      const bool out_x = x < 0 || x >= SIZE, out_y = y < 0 || y >= SIZE;
      f.layer[i] = layer;
      f.x[i] = x;
      f.y[i] = y;
      f.weight[i] = (1 - fabsf(u - x)) * (1 - fabsf(v - y));
      f.edge |= out_x || out_y;
      if (!cube || !(out_x || out_y))
         continue;
      if (out_x && out_y) {
         f.corner = true;
         f.weight[i] = 0;
         continue;
      }

      f.layer[i] = cube_cross_edge(layer, SIZE, &f.x[i], &f.y[i]);
   }
   return f;
}

static float
fetch(const struct footprint *f, unsigned i, unsigned c, float border)
{
   if (f->x[i] < 0 || f->x[i] >= SIZE || f->y[i] < 0 || f->y[i] >= SIZE)
      return border;
   return texel(f->layer[i], f->x[i], f->y[i], c);
}

static void
read_tex_srcs(struct hk_eval_env *env, nir_tex_instr *tex,
              uint32_t src[nir_num_tex_src_types][4])
{
   for (unsigned s = 0; s < tex->num_srcs; ++s) {
      nir_def *def = tex->src[s].src.ssa;
      for (unsigned c = 0; c < def->num_components; ++c)
         src[tex->src[s].src_type][c] = hk_eval_read_ssa(env, def, c);
   }
}

/* The state word that the hardware reads for a sample. */
static uint64_t
sampler_state(const struct sim *sim, const nir_tex_instr *tex,
              uint32_t src[nir_num_tex_src_types][4])
{
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {
      assert(tex->sampler_index < ARRAY_SIZE(sim->bound_samplers));
      return sim->bound_samplers[tex->sampler_index];
   }
   const unsigned index = src[nir_tex_src_sampler_handle][0];
   assert(index >= 1 && index <= packed_count);
   uint64_t state;
   memcpy(&state, packed[index - 1].opaque, sizeof(state));
   return state;
}

static void
sim_tex(struct hk_eval_env *env, nir_tex_instr *tex)
{
   const struct sim *sim = env->data;
   uint64_t *dst = env->ssa[tex->def.index];
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels) {
      for (unsigned c = 0; c < tex->def.num_components; ++c)
         dst[c] = tex->op == nir_texop_query_levels ? 1 : c < 2 ? SIZE : CUBES;
      return;
   }

   assert(tex->op == nir_texop_txl && "every tap names its level");
   uint32_t src[nir_num_tex_src_types][4] = {{0}};
   read_tex_srcs(env, tex, src);
   assert(src[nir_tex_src_lod][0] == 0);

   const uint64_t state = sampler_state(sim, tex, src);
   const unsigned magnify = (state >> 23) & 3;
   const float border =
      ((state >> sim->border_shift) & 3) == AGX_BORDER_COLOUR_OPAQUE_WHITE;

   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   float coord[4], s, t;
   memcpy(coord, src[nir_tex_src_coord], sizeof(coord));
   unsigned layer = 0;
   if (cube) {
      layer = tex->is_array ? 6 * (unsigned)coord[3] : 0;
      layer += cube_face(coord, &s, &t);
   } else {
      s = coord[0];
      t = coord[1];
   }

   struct footprint f = {.weight = {1}};
   if (magnify == AGX_FILTER_LINEAR) {
      f = linear_footprint(cube, layer, s, t);
   } else {
      f.layer[0] = layer;
      f.x[0] = (int)floorf(s * SIZE);
      f.y[0] = (int)floorf(t * SIZE);
   }
   for (unsigned c = 0; c < tex->def.num_components; ++c) {
      float value = 0;
      for (unsigned i = 0; i < 4; ++i)
         value += f.weight[i] ? f.weight[i] * fetch(&f, i, c, border) : 0;
      dst[c] = hk_eval_f2u(value);
   }
}

static bool
sim_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   struct sim *sim = env->data;
   uint64_t *dst = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared: {
      const unsigned base = hk_eval_read_ssa(env, intr->src[0].ssa, 0) / 4;
      assert(base + intr->def.num_components <= ARRAY_SIZE(sim->input));
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         dst[c] = hk_eval_f2u(sim->input[base + c]);
      return true;
   }
   case nir_intrinsic_store_shared:
      for (unsigned c = 0; c < 4; ++c)
         sim->result[c] = hk_eval_read_ssa(env, intr->src[0].ssa, c);
      return true;
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddy: {
      /* Only the coordinate is differentiated. */
      const unsigned base =
         intr->intrinsic == nir_intrinsic_ddx ? IN_DDX : IN_DDY;
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         dst[c] = hk_eval_f2u(sim->input[base + c]);
      return true;
   }
   case nir_intrinsic_load_global_constant: {
      const uint64_t offset =
         hk_eval_read_ssa(env, intr->src[0].ssa, 0) - (uintptr_t)&gpu;
      const unsigned size = intr->def.bit_size / 8;
      assert(offset + size * intr->def.num_components <= sizeof(gpu));
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         dst[c] = 0;
         memcpy(&dst[c], (uint8_t *)&gpu + offset + c * size, size);
      }
      return true;
   }
   case nir_intrinsic_bindless_image_agx:
      dst[0] = 0;
      return true;
   case nir_intrinsic_bindless_sampler_agx:
      dst[0] = hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      return true;
   case nir_intrinsic_load_preamble:
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         dst[c] = sim->uniforms[nir_intrinsic_base(intr) +
                                c * DIV_ROUND_UP(intr->def.bit_size, 16)];
      return true;
   case nir_intrinsic_store_preamble: {
      nir_def *value = intr->src[0].ssa;
      const unsigned base = nir_intrinsic_base(intr);
      if (nir_intrinsic_preamble_class(intr) == nir_preamble_class_image)
         return true;
      if (nir_intrinsic_preamble_class(intr) == nir_preamble_class_sampler) {
         /* sampler_state_store reads the state at the descriptor offset. */
         nir_intrinsic_instr *handle = nir_def_as_intrinsic(value);
         const uint64_t offset = hk_eval_read_ssa(env, handle->src[0].ssa, 0);
         assert(base < ARRAY_SIZE(sim->bound_samplers));
         assert(offset + sizeof(uint64_t) <= sizeof(gpu.desc));
         memcpy(&sim->bound_samplers[base], (uint8_t *)&gpu.desc + offset,
                sizeof(uint64_t));
         return true;
      }
      for (unsigned c = 0; c < value->num_components; ++c)
         sim->uniforms[base + c * DIV_ROUND_UP(value->bit_size, 16)] =
            hk_eval_read_ssa(env, value, c);
      return true;
   }
   default:
      return false;
   }
}

static void
sim_run(struct sim *sim, nir_function_impl *impl)
{
   nir_index_ssa_defs(impl);
   uint64_t (*ssa)[4] = calloc(impl->ssa_alloc + 1, sizeof(*ssa));
   assert(ssa);
   struct hk_eval_env env = {
      .ssa = ssa,
      .num_ssa = impl->ssa_alloc + 1,
      .intrinsic = sim_intrinsic,
      .tex = sim->tex,
      .data = sim,
   };
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(ssa);
}

/* As lower_uniforms() in hk_shader.c: the root address, then the sets. They
 * start at uniform 0, or at the one that data points to. */
static bool
lower_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned root = data ? *(const unsigned *)data : 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = root));
      return true;
   case nir_intrinsic_load_descriptor_set_agx:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def,
                      nir_load_preamble(b, 1, 64, .base = root + 4));
      return true;
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      nir_intrinsic_set_desc_set(intr, root + 4);
      return true;
   default:
      return false;
   }
}

struct sample {
   nir_texop op;
   enum glsl_sampler_dim dim;
   nir_alu_type type;
   bool array;
   bool border; /* emulate custom borders */
   bool offset;
   bool unnormalized;
   bool seamful;
   bool nan; /* some texels are NaN */
};

static const int sample_offset[3] = {-3, 2, 1};

static unsigned
spatial_comps(enum glsl_sampler_dim dim)
{
   return dim == GLSL_SAMPLER_DIM_1D                                   ? 1
          : dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE ? 3
                                                                       : 2;
}

static nir_shader *
build_sample_shader(const struct sample *sample, unsigned sampler_offs_B)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "minmax sample");
   const nir_texop op = sample->op;
   const unsigned spatial = spatial_comps(sample->dim);
   const unsigned comps = spatial + sample->array;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *in[ARRAY_SIZE(((struct sim *)0)->input) / 4];
   for (unsigned i = 0; i < ARRAY_SIZE(in); ++i)
      in[i] =
         nir_load_shared(&b, 4, 32, nir_imm_int(&b, 16 * i), .align_mul = 16);
   nir_def *lod = nir_channel(&b, in[IN_LOD / 4], IN_LOD % 4);
   nir_def *min_lod = nir_channel(&b, in[IN_MIN_LOD / 4], IN_MIN_LOD % 4);
   if (op != nir_texop_txl)
      b.shader->info.derivative_group = DERIVATIVE_GROUP_QUADS;

   /* The first sampler created has heap index 1. */
   nir_def *texture = nir_bindless_image_agx(&b, zero, .desc_set = 0);
   nir_def *sampler =
      nir_bindless_sampler_agx(&b, nir_imm_int(&b, sampler_offs_B),
                               nir_imm_intN_t(&b, 1, 16), .desc_set = 0);

   nir_tex_src srcs[8];
   unsigned n = 0;
   srcs[n++] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_trim_vector(&b, in[IN_COORD / 4], comps));
   srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
   srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);
   if (op == nir_texop_txl)
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   else
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_min_lod, min_lod);
   if (op == nir_texop_txb)
      srcs[n++] = nir_tex_src_for_ssa(nir_tex_src_bias, lod);
   if (op == nir_texop_txd) {
      srcs[n++] = nir_tex_src_for_ssa(
         nir_tex_src_ddx, nir_trim_vector(&b, in[IN_DDX / 4], spatial));
      srcs[n++] = nir_tex_src_for_ssa(
         nir_tex_src_ddy, nir_trim_vector(&b, in[IN_DDY / 4], spatial));
   }
   if (sample->offset) {
      nir_def *offset[3];
      for (unsigned i = 0; i < spatial; ++i)
         offset[i] = nir_imm_int(&b, sample_offset[i]);
      srcs[n++] =
         nir_tex_src_for_ssa(nir_tex_src_offset, nir_vec(&b, offset, spatial));
   }

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, n);
   tex->op = op;
   tex->sampler_dim = sample->dim;
   tex->is_array = sample->array;
   tex->dest_type = sample->type;
   tex->coord_components = comps;
   for (unsigned i = 0; i < n; ++i)
      tex->src[i] = srcs[i];
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_shared(&b, &tex->def, zero, .align_mul = 16);
   nir_validate_shader(b.shader, "before minmax");
   return b.shader;
}

static nir_shader *
build_minmax_shader(enum agx_chip chip, const struct sample *sample,
                    unsigned sampler_offs_B)
{
   nir_shader *nir = build_sample_shader(sample, sampler_offs_B);
   assert(hk_nir_lower_sampler_minmax(nir, chip, sample->border));
   nir_validate_shader(nir, "after minmax");
   nir_shader_intrinsics_pass(nir, lower_uniforms, nir_metadata_control_flow,
                              NULL);
   nir_opt_constant_folding(nir);
   nir_opt_cse(nir);
   nir_opt_dce(nir);
   nir_divergence_analysis(nir);

   /* As agx_optimize_nir(): only AGX2 can bind state from a descriptor. */
   const bool agx2 = agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   unsigned sizes[] = {8, agx2 ? 0 : 1000, agx2 ? 1 : 1000};
   const nir_opt_peephole_select_options flatten = {
      .limit = 64,
      .expensive_alu_ok = true,
   };
   assert(agx_nir_opt_preamble(nir, sizes, !agx2, false, &flatten));
   nir_validate_shader(nir, "after preamble");
   return nir;
}

/* Publish a sampler's descriptor as hk_descriptor_set.c does. Returns the
 * offset of the sampler in the combined descriptor. */
static unsigned
publish_sampler(enum agx_chip chip, const struct hk_sampler *sampler)
{
   const unsigned gen = agx_chip_descriptor_generation(chip);
   memset(&gpu, 0, sizeof(gpu));
   for (unsigned i = 0; i < packed_count; ++i)
      memcpy((uint8_t *)gpu.sampler_heap +
                (i + 1) * agx_chip_sampler_heap_element_size(chip),
             packed[i].opaque, sizeof(uint64_t));
   struct hk_sampled_image_descriptor_sw sw = {
      .sampler_index = sampler->planes[0].hw->index,
      .clamp_0_sampler_index_or_negative =
         sampler->has_border
            ? sampler->planes[1].hw->index |
                 (sampler->border_is_int ? HK_BORDER_IS_INT_BIT : 0)
            : -1,
      .scaled_conversion = sampler->minmax_flags,
   };
   if (hk_descriptor_generation_is_agx2(gen)) {
      sw.sampler = sampler->minmax_flags ? sampler->minmax_orig_word
                                         : sampler->planes[0].hw->key;
   } else {
      const struct hk_rc_sampler *point[2];
      for (unsigned i = 0; i < 2; ++i)
         point[i] = sampler->planes[i].unbiased ? sampler->planes[i].unbiased
                                                : sampler->planes[i].hw;
      sw.g17p.unbiased_sampler_index = point[0]->index;
      if (sampler->has_border)
         sw.g17p.unbiased_clamp_0_sampler_index = point[1]->index;
   }
   memcpy(sw.border, &sampler->custom_border, sizeof(sw.border));
   const unsigned sampler_offs_B = hk_texture_descriptor_size(gen);
   memcpy((uint8_t *)&gpu.desc + sampler_offs_B, &sw, sizeof(sw));
   gpu.root.sets[0] = (uintptr_t)&gpu.desc;
   gpu.root.sampler_heap_address = (uintptr_t)gpu.sampler_heap;
   return sampler_offs_B;
}

static struct sim
sim_init(enum agx_chip chip,
         void (*tex)(struct hk_eval_env *env, nir_tex_instr *tex))
{
   return (struct sim){
      .tex = tex,
      .border_shift =
         agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4_HAL200
            ? 61
            : 55,
      .uniforms = {[0] = (uintptr_t)&gpu.root, [4] = (uintptr_t)&gpu.desc},
   };
}

static void
check_magnified(struct hk_device *dev, enum agx_chip chip,
                enum glsl_sampler_dim dim, bool array,
                VkSamplerReductionMode mode)
{
   static const VkClearColorValue border = {
      .float32 = {-1.0f, -2.0f, 2000.0f, 3000.0f},
   };
   const bool cube = dim == GLSL_SAMPLER_DIM_CUBE;
   const bool max = mode == VK_SAMPLER_REDUCTION_MODE_MAX;
   hk_device_physical(dev)->dev.chip = dev->dev.chip = chip;
   packed_count = 0;

   /* The cubes use seamless edges and the 2D image a custom border. */
   const VkSamplerCustomBorderColorCreateInfoEXT custom = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor = border,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   const VkSamplerReductionModeCreateInfo reduction = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .pNext = cube ? NULL : &custom,
      .reductionMode = mode,
   };
   const VkSamplerAddressMode wrap =
      cube ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
           : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &reduction,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = wrap,
      .addressModeV = wrap,
      .addressModeW = wrap,
      .maxLod = 0.25f,
      .borderColor = cube ? VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
                          : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
   };
   VkSampler vk_samp;
   VkResult result =
      hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &vk_samp);
   assert(result == VK_SUCCESS);
   const struct hk_sampler *sampler = hk_sampler_from_handle(vk_samp);

   const unsigned sampler_offs_B = publish_sampler(chip, sampler);
   const struct sample sample = {
      .op = nir_texop_txl,
      .dim = dim,
      .array = array,
      .type = nir_type_float32,
      .border = !cube,
   };
   nir_shader *nir = build_minmax_shader(chip, &sample, sampler_offs_B);
   struct sim sim = sim_init(chip, sim_tex);
   sim_run(&sim, nir_shader_get_preamble(nir));

   /* Two samples per texel each way, nudged off the texel centres. */
   unsigned edges = 0, wrong = 0;
   const unsigned layers = !cube ? 1 : array ? 6 * CUBES : 6;
   for (unsigned i = 0; i < layers * 4 * SIZE * SIZE; ++i) {
      const unsigned x = i % (2 * SIZE), y = i / (2 * SIZE) % (2 * SIZE);
      const unsigned layer = i / (4 * SIZE * SIZE);
      float s = (x + 0.5f) / (2 * SIZE) + 0.001f;
      float t = (y + 0.5f) / (2 * SIZE) + 0.001f;
      if (cube) {
         cube_point(layer % 6, 2 * s - 1, 2 * t - 1, 1, sim.input);
         sim.input[3] = layer / 6;
         cube_face(sim.input, &s, &t);
      } else {
         sim.input[0] = s;
         sim.input[1] = t;
      }

      const struct footprint f = linear_footprint(cube, layer, s, t);
      if (f.corner)
         continue;
      edges += f.edge;
      sim_run(&sim, nir_shader_get_entrypoint(nir));

      bool match = true;
      for (unsigned c = 0; c < 4; ++c) {
         float want = max ? -INFINITY : INFINITY;
         for (unsigned j = 0; j < 4; ++j) {
            const float v = fetch(&f, j, c, border.float32[c]);
            want = max ? fmaxf(want, v) : fminf(want, v);
         }
         match &= hk_eval_u2f(sim.result[c]) == want;
      }
      wrong += !match;
   }
   printf("%s %s%s %s: %u footprints cross an edge, %u samples wrong\n",
          agx_chip_name(chip), cube ? "cube" : "2D border",
          array ? " array" : "", max ? "MAX" : "MIN", edges, wrong);
   assert(edges > 0);
   failures += wrong != 0;

   ralloc_free(nir);
   hk_DestroySampler(hk_device_to_handle(dev), vk_samp, NULL);
}

/*
 * Compare every filter, mipmap and reduction mode with the texels that Vulkan
 * selects from a mipmapped image. Coordinates and levels are exact in floating
 * point, and include texel centres, texel edges and integer levels, where a
 * texel or level of zero weight must not take part.
 */
#define LEVELS 4

static const VkSamplerAddressMode repeat = VK_SAMPLER_ADDRESS_MODE_REPEAT;
static const VkSamplerAddressMode mirror =
   VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
static const VkSamplerAddressMode edge = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
static const VkSamplerAddressMode to_border =
   VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;

/* The sample that sim_mip_tex() serves. */
static struct {
   struct sample sample;
   VkSamplerAddressMode wrap[3];
} mip;

static unsigned
mip_size(unsigned axis, unsigned level)
{
   const bool cube = mip.sample.dim == GLSL_SAMPLER_DIM_CUBE;
   const unsigned size[3] = {8, cube ? 8 : 6, 4};
   return axis < (cube ? 2 : spatial_comps(mip.sample.dim))
             ? MAX2(size[axis] >> level, 1)
             : 1;
}

static unsigned
mip_layers(void)
{
   const unsigned faces = mip.sample.dim == GLSL_SAMPLER_DIM_CUBE ? 6 : 1;
   return faces * (mip.sample.array ? 2 : 1);
}

static int
wrap_texel(VkSamplerAddressMode mode, int i, int size)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return ((i % size) + size) % size;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      i = ((i % (2 * size)) + 2 * size) % (2 * size);
      return i < size ? i : 2 * size - 1 - i;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return i < 0 || i >= size ? -1 : i;
   default:
      return CLAMP(i, 0, size - 1);
   }
}

/* Texels are distinct across the whole image, as in texel(). Integers cover
 * both signs, or both halves of the unsigned range. */
static uint32_t
mip_texel(unsigned level, unsigned layer, const int *pos, unsigned c,
          uint32_t border)
{
   static const unsigned mul[4] = {1, 1023, 389, 717};
   unsigned id = 0;
   for (unsigned l = 0; l < level; ++l)
      id += mip_size(0, l) * mip_size(1, l) * mip_size(2, l) * mip_layers();

   unsigned texel = layer;
   for (int axis = 2; axis >= 0; --axis) {
      const int size = mip_size(axis, level);
      const int i = axis < spatial_comps(mip.sample.dim)
                       ? wrap_texel(mip.wrap[axis], pos[axis], size)
                       : 0;
      if (i < 0)
         return border;
      texel = texel * size + i;
   }

   const uint32_t value = ((id + texel) * mul[c]) & 4095;
   if (mip.sample.nan && (value & 8))
      return hk_eval_f2u(NAN);
   switch (nir_alu_type_get_base_type(mip.sample.type)) {
   case nir_type_float:
      return hk_eval_f2u((float)value - 2048.0f);
   case nir_type_int:
      return value - 2048;
   default:
      return value << 20;
   }
}

static int
nearest_level(float lod)
{
   return CLAMP((int)ceilf(lod + 0.5f) - 1, 0, LEVELS - 1);
}

static void
sim_mip_tex(struct hk_eval_env *env, nir_tex_instr *tex)
{
   struct sim *sim = env->data;
   const enum glsl_sampler_dim dim = mip.sample.dim;
   const bool cube = dim == GLSL_SAMPLER_DIM_CUBE;
   const unsigned comps = spatial_comps(dim);
   uint64_t *dst = env->ssa[tex->def.index];
   uint32_t src[nir_num_tex_src_types][4] = {{0}};
   read_tex_srcs(env, tex, src);

   if (tex->op == nir_texop_query_levels) {
      dst[0] = LEVELS;
      return;
   }
   if (tex->op == nir_texop_txs) {
      sim->txs_count++;
      const unsigned level = src[nir_tex_src_lod][0],
                     size_comps = cube ? 2 : comps;
      assert(level < LEVELS);
      for (unsigned c = 0; c < tex->def.num_components; ++c)
         dst[c] = c < size_comps ? mip_size(c, level) : 2;
      return;
   }

   /* One texel per tap, whatever the application's filters are. */
   assert(tex->op == nir_texop_txl && "every tap names its level");
   sim->tap_count++;
   const uint64_t state = sampler_state(sim, tex, src);
   assert(((state >> 23) & 3) == AGX_FILTER_NEAREST);
   assert(((state >> 25) & 3) == AGX_FILTER_NEAREST);
   assert(((state >> 27) & 3) != AGX_MIP_FILTER_LINEAR);
   const float min_lod = (state & 0x3ff) / 64.0f;
   const float max_lod = ((state >> 10) & 0x3ff) / 64.0f;
   const int level = nearest_level(
      CLAMP(hk_eval_u2f(src[nir_tex_src_lod][0]), min_lod, max_lod));
   const bool pixels = (state >> 38) & 1;
   assert(pixels == mip.sample.unnormalized);

   float coord[4];
   memcpy(coord, src[nir_tex_src_coord], sizeof(coord));
   unsigned layer = mip.sample.array ? (unsigned)coord[comps] : 0;
   if (cube) {
      float s, t;
      layer = 6 * layer + cube_face(coord, &s, &t);
      coord[0] = s;
      coord[1] = t;
      coord[2] = 0;
   }
   int pos[3] = {0};
   for (unsigned i = 0; i < comps; ++i)
      pos[i] = (int)floorf(coord[i] * (pixels ? 1 : mip_size(i, level))) +
               (int)src[nir_tex_src_offset][i];

   const bool white =
      ((state >> sim->border_shift) & 3) == AGX_BORDER_COLOUR_OPAQUE_WHITE;
   const uint32_t border =
      !white ? 0
      : nir_alu_type_get_base_type(tex->dest_type) == nir_type_float
         ? hk_eval_f2u(1.0f)
         : 1;
   for (unsigned c = 0; c < tex->def.num_components; ++c)
      dst[c] = mip_texel(level, layer, pos, c, border);
}

static bool
less(uint32_t a, uint32_t b)
{
   switch (nir_alu_type_get_base_type(mip.sample.type)) {
   case nir_type_float:
      return hk_eval_u2f(a) < hk_eval_u2f(b);
   case nir_type_int:
      return (int32_t)a < (int32_t)b;
   default:
      return a < b;
   }
}

static bool
is_nan(uint32_t v)
{
   return nir_alu_type_get_base_type(mip.sample.type) == nir_type_float &&
          isnan(hk_eval_u2f(v));
}

struct coverage {
   unsigned points, samples, two_levels, one_texel, partial, borders, edges,
      nans;
};

/* The texels Vulkan reduces for a sample at `coord`, already on its cube face,
 * at level of detail `lod`. False where a cube corner leaves the footprint to
 * the implementation.
 *
 * This folds the texels one after another and the shader reduces them in pairs.
 * Both must agree, also where a number has to win over a NaN on either side. */
static bool
expect(const VkSamplerCreateInfo *info, bool max, const float *coord,
       unsigned layer, float lod, const uint32_t *border, uint32_t *want,
       struct coverage *cov)
{
   const bool cube = mip.sample.dim == GLSL_SAMPLER_DIM_CUBE;
   const unsigned axes = cube ? 2 : spatial_comps(mip.sample.dim);
   const bool linear =
      (lod <= 0 ? info->magFilter : info->minFilter) == VK_FILTER_LINEAR;
   const float d = CLAMP(lod, 0, LEVELS - 1);
   int first = nearest_level(d), last = first;
   if (info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR) {
      first = (int)floorf(d);
      last = (int)ceilf(d);
   }

   bool any = false;
   for (int level = first; level <= last; ++level) {
      int texel[3][2] = {{0}};
      unsigned count[3] = {1, 1, 1};
      for (unsigned i = 0; i < axes; ++i) {
         const int size = mip_size(i, level);
         const int offset = mip.sample.offset ? sample_offset[i] : 0;
         float u = coord[i] * (mip.sample.unnormalized ? 1 : size);
         if (linear)
            u -= 0.5f;
         texel[i][0] = (int)floorf(u) + offset;
         texel[i][1] = texel[i][0] + 1;
         /* The upper texel's weight is the fraction of u. */
         count[i] = linear && u != floorf(u) ? 2 : 1;
      }
      const unsigned total = count[0] * count[1] * count[2];
      cov->one_texel += !linear;
      cov->partial += linear && total < 1u << axes;

      for (unsigned i = 0; i < total; ++i) {
         int pos[3] = {
            texel[0][i % count[0]],
            texel[1][i / count[0] % count[1]],
            texel[2][i / (count[0] * count[1])],
         };
         unsigned texel_layer = layer;
         if (cube) {
            const int size = mip_size(0, level);
            const bool out_x = pos[0] < 0 || pos[0] >= size;
            const bool out_y = pos[1] < 0 || pos[1] >= size;
            cov->edges += out_x || out_y;
            if (mip.sample.seamful) {
               pos[0] = CLAMP(pos[0], 0, size - 1);
               pos[1] = CLAMP(pos[1], 0, size - 1);
            } else if (out_x && out_y) {
               return false;
            } else if (out_x || out_y) {
               texel_layer = cube_cross_edge(layer, size, &pos[0], &pos[1]);
            }
         }
         for (unsigned c = 0; c < 4; ++c) {
            const uint32_t v = mip_texel(level, texel_layer, pos, c, border[c]);
            cov->borders += v == border[c];
            cov->nans += any && is_nan(want[c]) != is_nan(v);
            if (!any || is_nan(want[c]) ||
                (max ? less(want[c], v) : less(v, want[c])))
               want[c] = v;
         }
         any = true;
      }
   }
   cov->two_levels += last != first;
   cov->samples++;
   return true;
}

static void
check_filter(struct hk_device *dev, enum agx_chip chip, nir_shader **nir,
             VkSamplerCreateInfo info, VkSamplerReductionMode mode,
             struct coverage *cov, unsigned *wrong)
{
   const struct sample *sample = &mip.sample;
   const nir_alu_type base = nir_alu_type_get_base_type(sample->type);
   const bool cube = sample->dim == GLSL_SAMPLER_DIM_CUBE;
   const bool hal200 =
      agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4_HAL200;
   const unsigned comps = spatial_comps(sample->dim);

   /* Some channels of the border win each reduction. */
   VkClearColorValue border = {.float32 = {-3000.0f, 3000.0f, 0.5f, -0.5f}};
   if (base == nir_type_int)
      border = (VkClearColorValue){.int32 = {-3000, 3000, 9000, -9000}};
   else if (base == nir_type_uint)
      border = (VkClearColorValue){.uint32 = {0, UINT32_MAX, 5, 1u << 31}};
   const VkSamplerCustomBorderColorCreateInfoEXT custom = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor = border,
   };
   const bool is_custom =
      info.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT ||
      info.borderColor == VK_BORDER_COLOR_INT_CUSTOM_EXT;
   if (!is_custom) {
      const uint32_t one = base == nir_type_float ? hk_eval_f2u(1.0f) : 1;
      const bool white =
         info.borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ||
         info.borderColor == VK_BORDER_COLOR_INT_OPAQUE_WHITE;
      for (unsigned c = 0; c < 4; ++c)
         border.uint32[c] = white ? one : 0;
   }
   const VkSamplerReductionModeCreateInfo reduction = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .pNext = is_custom ? &custom : NULL,
      .reductionMode = mode,
   };
   info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
   info.pNext = &reduction;
   mip.wrap[0] = info.addressModeU;
   mip.wrap[1] = info.addressModeV;
   mip.wrap[2] = info.addressModeW;

   packed_count = 0;
   VkSampler vk_samp;
   VkResult result =
      hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &vk_samp);
   assert(result == VK_SUCCESS);
   const struct hk_sampler *sampler = hk_sampler_from_handle(vk_samp);
   const unsigned sampler_offs_B = publish_sampler(chip, sampler);
   if (!*nir)
      *nir = build_minmax_shader(chip, sample, sampler_offs_B);
   struct sim sim = sim_init(chip, sim_mip_tex);
   sim_run(&sim, nir_shader_get_preamble(*nir));

   static const float lods[] = {-1, 0,    0.25f, 0.5f, 0.75f,
                                1,  1.5f, 2.25f, 3,    9};
   for (unsigned n = 0; n < 8 * ARRAY_SIZE(lods); ++n, ++cov->points) {
      float lod = sample->unnormalized ? 0 : lods[n % ARRAY_SIZE(lods)];
      /* Move on for each sampler, and meet each level with even and odd i. */
      const unsigned i = cov->points + cov->points / ARRAY_SIZE(lods);
      const unsigned step[3] = {37, 53, 71}, layer = i % mip_layers();
      float at[4] = {0}, coord[4];

      /* In 64ths of the image, every other sample in 16ths to meet the texel
       * centres and edges of the coarser levels. Cubes stay inside a face. */
      for (unsigned c = 0; c < (cube ? 2 : comps); ++c) {
         const int k = i & 1 ? (int)(i * step[c] % 97) - 16
                             : 4 * (int)(i / 2 * step[c] % 25) - 16;
         at[c] = (cube ? 1 + (k + 16) % 63 : k) / 64.0f;
         if (sample->unnormalized)
            at[c] *= 8;
      }
      memcpy(coord, at, sizeof(coord));
      if (cube) {
         cube_point(layer % 6, 2 * at[0] - 1, 2 * at[1] - 1, 1, coord);
         coord[3] = layer / 6;
      } else if (sample->array) {
         coord[comps] = layer;
      }
      memset(sim.input, 0, sizeof(sim.input));
      memcpy(&sim.input[IN_COORD], coord, sizeof(coord));
      sim.input[IN_LOD] = lod;

      /* One texel of level l per pixel is level of detail l. */
      if (sample->op != nir_texop_txl) {
         const float whole = floorf(lod);
         sim.input[IN_DDX] = exp2f(whole) / mip_size(0, 0);
         sim.input[IN_LOD] = lod - whole;
         sim.input[IN_MIN_LOD] = n % 3 ? 0 : 1.25f;
         if (sample->op != nir_texop_txb)
            lod = whole;
         if (hal200 && sample->op != nir_texop_txb)
            lod += info.mipLodBias;
      }
      lod = CLAMP(lod, info.minLod, MIN2(info.maxLod, 15.0f));
      if (sample->op != nir_texop_txl)
         lod = MAX2(lod, sim.input[IN_MIN_LOD]);

      uint32_t want[4];
      if (!expect(&info, mode == VK_SAMPLER_REDUCTION_MODE_MAX, at, layer, lod,
                  border.uint32, want, cov))
         continue;
      sim.tap_count = 0;
      sim.txs_count = 0;
      sim_run(&sim, nir_shader_get_entrypoint(*nir));
      *wrong += memcmp(sim.result, want, sizeof(want)) != 0;

      /* Verify dynamic tap/txs counts: nearest-filtered levels execute a single
       * point tap (skipping txs and linear taps), while rectangle textures
       * never query txs and implicit/grad LOD reuses level-0 size. */
      const bool emulated = sampler->minmax_flags != 0;
      const bool linear =
         (lod <= 0 ? info.magFilter : info.minFilter) == VK_FILTER_LINEAR;
      const float d = sample->unnormalized ? 0.0f : CLAMP(lod, 0.0f, LEVELS - 1);
      const unsigned levels_hit =
         (emulated && !sample->unnormalized &&
          info.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR && d != floorf(d))
            ? 2u
            : 1u;
      const unsigned custom_mul =
         (emulated && sample->border && sampler->has_border) ? 2u : 1u;
      if (!emulated) {
         assert(sim.tap_count == 1 && sim.txs_count == 0);
      } else if (!linear) {
         assert(sim.tap_count == levels_hit * custom_mul);
         assert(sim.txs_count <=
                (sample->op == nir_texop_txl ||
                 sample->dim == GLSL_SAMPLER_DIM_RECT
                    ? 0u
                    : 1u));
      } else {
         const unsigned linear_taps = cube ? 4u : (1u << comps);
         assert(sim.tap_count == levels_hit * linear_taps * custom_mul);
         if (sample->dim == GLSL_SAMPLER_DIM_RECT)
            assert(sim.txs_count == 0);
         else
            assert(sim.txs_count <= levels_hit);
      }
   }
   hk_DestroySampler(hk_device_to_handle(dev), vk_samp, NULL);
}

static void
check_filters(struct hk_device *dev, enum agx_chip chip)
{
#define DIM(d) .dim = GLSL_SAMPLER_DIM_##d
#define TXL    .op = nir_texop_txl, .type = nir_type_float32
   static const struct {
      const char *name;
      struct sample sample;
   } samples[] = {
      {"1D", {TXL, DIM(1D)}},
      {"1D array border", {TXL, DIM(1D), .array = true, .border = true}},
      {"2D", {TXL, DIM(2D)}},
      {"2D border", {TXL, DIM(2D), .border = true}},
      {"2D offset", {TXL, DIM(2D), .offset = true}},
      {"2D array offset border",
       {TXL, DIM(2D), .array = true, .offset = true, .border = true}},
      {"2D int border",
       {nir_texop_txl, DIM(2D), .type = nir_type_int32, .border = true}},
      {"2D uint border",
       {nir_texop_txl, DIM(2D), .type = nir_type_uint32, .border = true}},
      {"2D unnormalized", {TXL, DIM(2D), .unnormalized = true, .border = true}},
      {"rectangle", {TXL, DIM(RECT), .unnormalized = true}},
      {"2D implicit", {nir_texop_tex, DIM(2D), .type = nir_type_float32}},
      {"2D bias", {nir_texop_txb, DIM(2D), .type = nir_type_float32}},
      {"2D gradient", {nir_texop_txd, DIM(2D), .type = nir_type_float32}},
      {"3D", {TXL, DIM(3D)}},
      {"3D offset border", {TXL, DIM(3D), .offset = true, .border = true}},
      {"3D NaN", {TXL, DIM(3D), .nan = true}},
      {"3D NaN border", {TXL, DIM(3D), .nan = true, .border = true}},
      {"cube", {TXL, DIM(CUBE)}},
      {"cube array", {TXL, DIM(CUBE), .array = true}},
      {"cube seamful", {TXL, DIM(CUBE), .seamful = true}},
   };
#undef TXL
#undef DIM

   hk_device_physical(dev)->dev.chip = dev->dev.chip = chip;
   for (unsigned s = 0; s < ARRAY_SIZE(samples); ++s) {
      const struct sample *sample = &samples[s].sample;
      const bool is_int =
         nir_alu_type_get_base_type(sample->type) != nir_type_float;
      nir_shader *nir = NULL;
      struct coverage cov = {0};
      unsigned wrong = 0;
      mip.sample = *sample;

      for (unsigned i = 0; i < 64; ++i) {
         const VkFilter mag = i & 1, min = (i >> 1) & 1;
         const VkSamplerMipmapMode mipmap = (i >> 2) & 1;
         const VkSamplerReductionMode mode = i & 8
                                                ? VK_SAMPLER_REDUCTION_MODE_MAX
                                                : VK_SAMPLER_REDUCTION_MODE_MIN;
         const unsigned alt = i >> 4;

         /* A point sampler is not emulated: the hardware takes the sample, with
          * the level and border that other passes prepare. */
         const bool point = !mag && !min && !mipmap;
         if (point && (sample->border || sample->op != nir_texop_txl))
            continue;
         if (sample->unnormalized && (mag != min || mipmap))
            continue;

         VkSamplerCreateInfo info = {
            .flags = sample->seamful
                        ? VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT
                        : 0,
            .magFilter = mag,
            .minFilter = min,
            .mipmapMode = mipmap,
            .addressModeU = alt & 1 ? mirror : repeat,
            .addressModeV = alt & 1 ? edge : mirror,
            .addressModeW = alt & 1 ? repeat : edge,
            .minLod = alt == 2 ? 0.75f : 0.0f,
            .maxLod = alt == 2 ? 1.25f : VK_LOD_CLAMP_NONE,
            .mipLodBias = sample->op != nir_texop_txl &&
                                agx_chip_sampler_has_lod_bias(chip) && alt == 3
                             ? 0.5f
                             : 0.0f,
            .anisotropyEnable = alt == 1 && !point && !sample->unnormalized,
            .maxAnisotropy = 16.0f,
            .unnormalizedCoordinates = sample->unnormalized,
         };
         if (sample->dim == GLSL_SAMPLER_DIM_CUBE || sample->unnormalized)
            info.addressModeU = info.addressModeV = info.addressModeW = edge;
         if (sample->unnormalized)
            info.minLod = info.maxLod = 0.0f;
         if (sample->border) {
            /* Custom colours are emulated and the others come from hardware. */
            static const VkBorderColor colors[2][4] = {
               {VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
                VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
                VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK},
               {VK_BORDER_COLOR_INT_CUSTOM_EXT,
                VK_BORDER_COLOR_INT_OPAQUE_WHITE,
                VK_BORDER_COLOR_INT_CUSTOM_EXT,
                VK_BORDER_COLOR_INT_TRANSPARENT_BLACK},
            };
            info.borderColor = colors[is_int][alt];
            info.addressModeU = info.addressModeW = to_border;
            info.addressModeV =
               alt == 2 && !sample->unnormalized ? repeat : to_border;
         }
         check_filter(dev, chip, &nir, info, mode, &cov, &wrong);
      }

      printf("%s %s: %u samples, %u wrong\n", agx_chip_name(chip),
             samples[s].name, cov.samples, wrong);
      failures += wrong != 0;

      /* The cases above must reach what they are for. */
      assert(cov.samples && cov.partial);
      assert(sample->unnormalized || (cov.one_texel && cov.two_levels));
      assert(!sample->border || cov.borders);
      assert(!sample->nan || cov.nans);
      assert(sample->dim != GLSL_SAMPLER_DIM_CUBE || cov.edges);
      ralloc_free(nir);
   }
}

/*
 * Every sample that may use a MIN or MAX sampler carries the emulation, so its
 * size multiplies through a shader. It takes the original sample and, for each
 * of at most two levels, one tap per texel of a linear footprint, or two with
 * custom borders.
 */
static void
check_cost(enum agx_chip chip)
{
   static const struct {
      const char *name;
      enum glsl_sampler_dim dim;
      unsigned taps, levels;
   } dims[] = {
      {"1D", GLSL_SAMPLER_DIM_1D, 2, 2},
      {"2D", GLSL_SAMPLER_DIM_2D, 4, 2},
      {"3D", GLSL_SAMPLER_DIM_3D, 8, 2},
      {"cube", GLSL_SAMPLER_DIM_CUBE, 4, 2},
      {"rectangle", GLSL_SAMPLER_DIM_RECT, 4, 1},
   };

   for (unsigned i = 0; i < 2 * ARRAY_SIZE(dims); ++i) {
      const struct sample sample = {
         .op = nir_texop_txl,
         .type = nir_type_float32,
         .dim = dims[i / 2].dim,
         .border = i & 1,
      };
      nir_shader *nir = build_sample_shader(&sample, 64);
      assert(hk_nir_lower_sampler_minmax(nir, chip, sample.border));
      bool progress;
      do {
         progress = nir_opt_copy_prop(nir);
         progress |= nir_opt_constant_folding(nir);
         progress |= nir_opt_algebraic(nir);
         progress |= nir_opt_cse(nir);
         progress |= nir_opt_dce(nir);
         progress |= nir_opt_dead_cf(nir);
      } while (progress);

      unsigned samples = 0, sizes = 0, instrs = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               instrs += instr->type != nir_instr_type_load_const &&
                         instr->type != nir_instr_type_undef;
               if (instr->type != nir_instr_type_tex)
                  continue;
               const nir_texop op = nir_instr_as_tex(instr)->op;
               sizes += op == nir_texop_txs;
               samples += op != nir_texop_txs && op != nir_texop_query_levels;
            }
         }
      }
      const unsigned want =
         1 + dims[i / 2].levels * (dims[i / 2].taps + 1) *
                (sample.border ? 2 : 1);
      const unsigned max_sizes =
         dims[i / 2].dim == GLSL_SAMPLER_DIM_RECT ? 0 : dims[i / 2].levels;
      printf("%s %s%s: %u samples, %u size queries, %u NIR instructions\n",
             agx_chip_name(chip), dims[i / 2].name,
             sample.border ? " border" : "", samples, sizes, instrs);
      if (samples != want || sizes > max_sizes) {
         printf("expected %u samples and at most %u size queries\n", want,
                max_sizes);
         failures++;
      }
      ralloc_free(nir);
   }
}

/*
 * A shader runs as many threads as its registers allow at their peak, so the
 * emulation costs the whole shader threads if it keeps too many taps live. Take
 * the most taps, a 3D sample's, with other values live across them.
 */
static void
check_occupancy(enum agx_chip chip)
{
   /* AGX3 has the texture and sampler heaps in uniforms 0 to 7. */
   const bool agx2 = agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   unsigned root = agx2 ? 0 : AGX_G17P_TXF_ROOT_HALFS;
   for (unsigned i = 0; i < 6; ++i) {
      const bool border = i & 1;
      const unsigned num_live = i / 2;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "minmax occupancy");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr =
         nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = root + 8),
                  nir_u2u64(&b, nir_ishl_imm(&b, id, 6)));
      nir_def *in = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
      nir_def *live[2];
      for (unsigned v = 0; v < num_live; ++v) {
         live[v] = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, addr, 16 * (v + 1)), .align_mul = 16);
      }

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 3;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_trim_vector(&b, in, 3));
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_channel(&b, in, 3));
      tex->src[2] = nir_tex_src_for_ssa(
         nir_tex_src_texture_handle,
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0));
      tex->src[3] = nir_tex_src_for_ssa(
         nir_tex_src_sampler_handle,
         nir_bindless_sampler_agx(
            &b,
            nir_imm_int(&b, hk_texture_descriptor_size(
                               agx_chip_descriptor_generation(chip))),
            nir_imm_intN_t(&b, 1, 16), .desc_set = 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_def *out = &tex->def;
      for (unsigned v = 0; v < num_live; ++v)
         out = nir_fadd(&b, nir_fmul(&b, out, live[v]), live[v]);
      nir_store_global(&b, out, addr, .align_mul = 16);

      /* As hk_lower_nir() and hk_compile_nir(). */
      assert(hk_nir_lower_sampler_minmax(b.shader, chip, border));
      agx_nir_lower_texture_for_generation(
         b.shader, agx_chip_descriptor_generation(chip));
      if (agx2)
         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);
      else
         agx_preprocess_nir_native(b.shader, chip);
      if (!agx2)
         assert(agx_nir_lower_g17p_indexed_samplers(b.shader, true));
      nir_shader_intrinsics_pass(b.shader, lower_uniforms,
                                 nir_metadata_control_flow, &root);

      struct agx_shader_key key = {
         .reserved_preamble = root + 12,
         .has_scratch = true,
         .promote_constants = true,
         .promote_textures = true,
         .agx3_native_cprog = !agx2,
         .g17p_native_uniforms = !agx2,
         .g17p_uniform_dma = !agx2,
         .g17p_dma_root = root,
         .g17p_dma_set_mask = 1,
      };
      agx_device_key_set_target(&key.dev, chip);
      struct agx_shader_part part = {0};
      assert(agx_compile_shader_nir(b.shader, &key, &part));

      const struct agx2_stats *stats = &part.info.stats;
      const unsigned most = agx_occupancy_for_register_count(0).max_threads;
      printf("%s 3D%s, %u live vec4: %u half registers, %u threads, "
             "%u spills\n",
             agx_chip_name(chip), border ? " border" : "", num_live,
             (unsigned)stats->gprs, (unsigned)stats->threads,
             (unsigned)stats->spills);
      if (stats->threads < most || stats->spills) {
         printf("expected %u threads and no spills\n", most);
         failures++;
      }
      free(part.binary);
      ralloc_free(b.shader);
   }
}

static unsigned
instr_if_depth(const nir_instr *instr)
{
   unsigned depth = 0;
   for (const nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_if)
         depth++;
   }
   return depth;
}

/* Verify that uniform samplers defer implicit derivatives inside if (is_minmax)
 * and keep custom-border loads branchless for preamble hoisting, while
 * divergent or non-uniform samplers compute derivatives outside the branch and
 * guard custom-border loads behind has_custom_border; also verify implicit LOD
 * reuses level-0 size instead of issuing a third txs. */
static void
check_uniform_deriv_and_divergent_border(enum agx_chip chip)
{
   static const nir_shader_compiler_options opts = {0};
   const struct {
      bool divergent_sampler;
      bool sampler_non_uniform;
      bool border_active;
   } cases[] = {
      {false, false, false},
      {false, false, true},
      {true, false, true},
      {false, true, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "minmax_uniform_deriv");
      nir_def *tex_h =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *samp_off =
         cases[i].divergent_sampler
            ? nir_imul_imm(&b, nir_load_subgroup_invocation(&b), 64)
            : nir_imm_int(&b, 64);
      nir_def *samp_h = nir_bindless_sampler_agx(
         &b, samp_off, nir_imm_intN_t(&b, 1, 16), .desc_set = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->sampler_non_uniform = cases[i].sampler_non_uniform;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.75f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);

      assert(hk_nir_lower_sampler_minmax(b.shader, chip,
                                         cases[i].border_active));
      nir_validate_shader(b.shader, "after uniform deriv / border check");

      unsigned top_derivs = 0, nested_derivs = 0, txs_count = 0;
      unsigned border_load_depth = 0, border_loads = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               const unsigned depth = instr_if_depth(instr);
               if (instr->type == nir_instr_type_tex) {
                  if (nir_instr_as_tex(instr)->op == nir_texop_txs)
                     txs_count++;
               } else if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_ddx ||
                      intr->intrinsic == nir_intrinsic_ddy) {
                     if (depth == 0)
                        top_derivs++;
                     else
                        nested_derivs++;
                  } else if (intr->intrinsic ==
                                nir_intrinsic_load_global_constant &&
                             intr->def.num_components == 4 &&
                             intr->def.bit_size == 32) {
                     border_loads++;
                     border_load_depth = depth;
                  }
               }
            }
         }
      }

      const bool expect_deferred =
         !cases[i].divergent_sampler && !cases[i].sampler_non_uniform;
      assert(top_derivs == (expect_deferred ? 0u : 2u));
      assert(nested_derivs == (expect_deferred ? 2u : 0u));
      assert(txs_count == 2u);
      if (cases[i].border_active) {
         assert(border_loads == 1u);
         assert(border_load_depth == (cases[i].divergent_sampler ? 2u : 1u));
      } else {
         assert(border_loads == 0u);
      }
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   glsl_type_singleton_init_or_ref();
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const enum agx_chip gen4_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   const enum agx_chip gen5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(gen4_chips); ++i) {
      for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
           mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
         /* Non-point MIN/MAX activates software emulation on Gen4/Gen4_HAL200. */
         check_sampler_creation(&dev, gen4_chips[i], VK_FILTER_LINEAR,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, true);
         /* Point MIN/MAX needs no software emulation (single tap). */
         check_sampler_creation(&dev, gen4_chips[i], VK_FILTER_NEAREST,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, false);
      }
      check_nir_lowering(gen4_chips[i], true);

      for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
           mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
         check_magnified(&dev, gen4_chips[i], GLSL_SAMPLER_DIM_CUBE, false,
                         mode);
         check_magnified(&dev, gen4_chips[i], GLSL_SAMPLER_DIM_CUBE, true,
                         mode);
         check_magnified(&dev, gen4_chips[i], GLSL_SAMPLER_DIM_2D, false, mode);
      }
      check_filters(&dev, gen4_chips[i]);
      check_cost(gen4_chips[i]);
      check_occupancy(gen4_chips[i]);
      check_uniform_deriv_and_divergent_border(gen4_chips[i]);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(gen5_chips); ++i) {
      for (unsigned mode = VK_SAMPLER_REDUCTION_MODE_MIN;
           mode <= VK_SAMPLER_REDUCTION_MODE_MAX; ++mode) {
         /* Gen5 (M5/M6) uses native hardware reduction; never sets minmax_emulation. */
         check_sampler_creation(&dev, gen5_chips[i], VK_FILTER_LINEAR,
                                VK_SAMPLER_MIPMAP_MODE_NEAREST, mode, false);
      }
      check_nir_lowering(gen5_chips[i], false);
   }

   vk_object_base_finish(&dev.vk.base);
   glsl_type_singleton_decref();
   return failures ? 1 : 0;
}
