/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <string.h>

#include "aurora/compiler/agx_compiler.h"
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

struct sim {
   float coord[4];
   float result[4];
   unsigned border_shift; /* of the border colour in a sampler word */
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

      /* In half texels the faces lie at +-SIZE. A texel one step past an edge
       * is the one whose centre is one half texel down the adjacent face. */
      const float sc = CLAMP(2 * x + 1 - SIZE, -SIZE, SIZE);
      const float tc = CLAMP(2 * y + 1 - SIZE, -SIZE, SIZE);
      float d[3], ns, nt;
      cube_point(layer % 6, sc, tc, SIZE - 1, d);
      f.layer[i] = layer - layer % 6 + cube_face(d, &ns, &nt);
      f.x[i] = (int)floorf(ns * SIZE);
      f.y[i] = (int)floorf(nt * SIZE);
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
   for (unsigned s = 0; s < tex->num_srcs; ++s) {
      nir_def *def = tex->src[s].src.ssa;
      for (unsigned c = 0; c < def->num_components; ++c)
         src[tex->src[s].src_type][c] = hk_eval_read_ssa(env, def, c);
   }
   assert(src[nir_tex_src_lod][0] == 0);

   uint64_t state;
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0) {
      const unsigned index = src[nir_tex_src_sampler_handle][0];
      assert(index >= 1 && index <= packed_count);
      memcpy(&state, packed[index - 1].opaque, sizeof(state));
   } else {
      assert(tex->sampler_index < ARRAY_SIZE(sim->bound_samplers));
      state = sim->bound_samplers[tex->sampler_index];
   }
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
   case nir_intrinsic_load_shared:
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         dst[c] = hk_eval_f2u(sim->coord[c]);
      return true;
   case nir_intrinsic_store_shared:
      for (unsigned c = 0; c < 4; ++c)
         sim->result[c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      return true;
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
      .tex = sim_tex,
      .data = sim,
   };
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(ssa);
}

/* As lower_uniforms() in hk_shader.c: the root address, then the sets. */
static bool
lower_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = 0));
      return true;
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      nir_intrinsic_set_desc_set(intr, 4);
      return true;
   default:
      return false;
   }
}

static nir_shader *
build_minmax_shader(enum agx_chip chip, enum glsl_sampler_dim dim, bool array,
                    unsigned sampler_offs_B, bool border)
{
   static const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "magnified minmax");
   const unsigned comps = (dim == GLSL_SAMPLER_DIM_CUBE ? 3 : 2) + array;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *coord = nir_load_shared(&b, comps, 32, zero, .align_mul = 16);
   nir_def *texture = nir_bindless_image_agx(&b, zero, .desc_set = 0);
   nir_def *sampler =
      nir_bindless_sampler_agx(&b, nir_imm_int(&b, sampler_offs_B),
                               nir_imm_intN_t(&b, 0, 16), .desc_set = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = dim;
   tex->is_array = array;
   tex->dest_type = nir_type_float32;
   tex->coord_components = comps;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_shared(&b, &tex->def, zero, .align_mul = 16);

   assert(hk_nir_lower_sampler_minmax(b.shader, chip, border));
   nir_shader_intrinsics_pass(b.shader, lower_uniforms,
                              nir_metadata_control_flow, NULL);
   nir_opt_constant_folding(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);

   /* As agx_optimize_nir(): only AGX2 can bind state from a descriptor. */
   const bool agx2 = agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   unsigned sizes[] = {8, agx2 ? 0 : 1000, agx2 ? 1 : 1000};
   const nir_opt_peephole_select_options flatten = {
      .limit = 64,
      .expensive_alu_ok = true,
   };
   assert(agx_nir_opt_preamble(b.shader, sizes, !agx2, false, &flatten));
   nir_validate_shader(b.shader, "after preamble");
   return b.shader;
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

   /* Publish the descriptor as hk_descriptor_set.c does. */
   const unsigned gen = agx_chip_descriptor_generation(chip);
   const bool agx2 = hk_descriptor_generation_is_agx2(gen);
   memset(&gpu, 0, sizeof(gpu));
   for (unsigned i = 0; i < packed_count; ++i)
      memcpy((uint8_t *)gpu.sampler_heap +
                (i + 1) * agx_chip_sampler_heap_element_size(chip),
             packed[i].opaque, sizeof(uint64_t));
   struct hk_sampled_image_descriptor_sw sw = {
      .sampler_index = sampler->planes[0].hw->index,
      .clamp_0_sampler_index_or_negative =
         sampler->has_border ? sampler->planes[1].hw->index : -1,
      .scaled_conversion = sampler->minmax_flags,
   };
   if (agx2) {
      sw.sampler = sampler->minmax_orig_word;
   } else {
      sw.g17p.unbiased_sampler_index = sampler->planes[0].unbiased->index;
      if (sampler->has_border)
         sw.g17p.unbiased_clamp_0_sampler_index =
            sampler->planes[1].unbiased->index;
   }
   memcpy(sw.border, &sampler->custom_border, sizeof(sw.border));
   const unsigned sampler_offs_B = hk_texture_descriptor_size(gen);
   memcpy((uint8_t *)&gpu.desc + sampler_offs_B, &sw, sizeof(sw));
   gpu.root.sets[0] = (uintptr_t)&gpu.desc;
   gpu.root.sampler_heap_address = (uintptr_t)gpu.sampler_heap;

   nir_shader *nir =
      build_minmax_shader(chip, dim, array, sampler_offs_B, !cube);
   struct sim sim = {
      .border_shift =
         agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4_HAL200
            ? 61
            : 55,
      .uniforms = {[0] = (uintptr_t)&gpu.root, [4] = (uintptr_t)&gpu.desc},
   };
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
         cube_point(layer % 6, 2 * s - 1, 2 * t - 1, 1, sim.coord);
         sim.coord[3] = layer / 6;
         cube_face(sim.coord, &s, &t);
      } else {
         sim.coord[0] = s;
         sim.coord[1] = t;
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
         match &= sim.result[c] == want;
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

int
main(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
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
   return failures ? 1 : 0;
}
