/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_image_view_min_lod.h"
#include "hk_native_descriptor.h"
#include "agx_nir_texture.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "util/u_dynarray.h"

static bool
tex_needs_min_lod(const nir_tex_instr *tex)
{
   if (nir_tex_instr_is_query(tex))
      return false;

   /* Buffer textures don't have levels-of-detail */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;

   if (tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)
      return false;

   return true;
}

uint32_t
hk_nir_tex_min_lod_class_mask(const nir_tex_instr *tex)
{
   if (!tex_needs_min_lod(tex))
      return 0;

   enum hk_min_lod_dim dim;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      dim = tex->is_array ? HK_MIN_LOD_DIM_1D_ARRAY : HK_MIN_LOD_DIM_1D;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
   case GLSL_SAMPLER_DIM_SUBPASS:
      dim = tex->is_array ? HK_MIN_LOD_DIM_2D_ARRAY : HK_MIN_LOD_DIM_2D;
      break;
   case GLSL_SAMPLER_DIM_3D:
      dim = HK_MIN_LOD_DIM_3D;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      dim = tex->is_array ? HK_MIN_LOD_DIM_CUBE_ARRAY : HK_MIN_LOD_DIM_CUBE;
      break;
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      dim = HK_MIN_LOD_DIM_MS;
      break;
   default:
      return HK_MIN_LOD_ALL_MASK;
   }

   if (tex->is_shadow)
      return HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_SHADOW);

   switch (nir_alu_type_get_base_type(tex->dest_type)) {
   case nir_type_float:
      return HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_FLOAT);
   case nir_type_int:
   case nir_type_uint:
      return HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_INT);
   default:
      return HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_FLOAT) |
             HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_INT) |
             HK_MIN_LOD_CLASS_BIT(dim, HK_MIN_LOD_TYPE_SHADOW);
   }
}

uint32_t
hk_nir_min_lod_candidate_mask(const nir_shader *nir)
{
   uint32_t mask = 0;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               mask |= hk_nir_tex_min_lod_class_mask(nir_instr_as_tex(instr));
         }
      }
   }

   return mask;
}

bool
hk_nir_needs_image_view_min_lod(const nir_shader *nir)
{
   return hk_nir_min_lod_candidate_mask(nir) != 0;
}

static nir_def *
query_min_lod(nir_builder *b, nir_tex_instr *tex, bool int_coords)
{
   nir_alu_type T = int_coords ? nir_type_uint16 : nir_type_float16;
   return nir_build_texture_query(b, tex, nir_texop_image_min_lod_agx, 1, T,
                                  false, false);
}

static nir_def *
load_min_lod_post_desc(nir_builder *b, nir_tex_instr *tex, bool int_coords,
                       unsigned descriptor_generation)
{
   const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (handle < 0)
      return NULL;

   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(descriptor_generation);
   assert(native.stride);

   nir_def *desc =
      nir_load_from_texture_handle_agx(b, tex->src[handle].src.ssa);
   /* Use 4-byte aligned 32-bit loads (matching lower_scaled_sample in
    * hk_shader.c) so narrow descriptor reads keep the folded uniform-base form:
    * min_lod (fp16) sits in the upper 16 bits of the 32-bit word at
    * native.min_lod - 2, and min_lod_uint (uint16) sits in the lower 16 bits
    * of the 32-bit word at native.min_lod_uint. */
   if (int_coords) {
      assert(((native.min_lod_uint - native.texture) & 3) == 0);
      nir_def *word = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, desc, native.min_lod_uint - native.texture),
         .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
      return nir_u2u16(b, word);
   } else {
      assert(((native.min_lod - 2 - native.texture) & 3) == 0);
      nir_def *word = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, desc, native.min_lod - 2 - native.texture),
         .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
      return nir_u2u16(b, nir_ushr_imm(b, word, 16));
   }
}

struct min_lod_cache_entry {
   nir_def *key;
   bool int_coords;
   nir_block *block;
   nir_def *min_lod;
};

static nir_def *
min_lod_cache_key(const nir_tex_instr *tex, unsigned descriptor_generation)
{
   if (descriptor_generation) {
      int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
      return handle >= 0 ? tex->src[handle].src.ssa : NULL;
   }

   if (nir_tex_instr_src_index(tex, nir_tex_src_plane) >= 0)
      return NULL;

   int deref = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   return deref >= 0 ? tex->src[deref].src.ssa : NULL;
}

static bool
lower_min_lod_with(nir_builder *b, nir_tex_instr *tex,
                   unsigned descriptor_generation, uint32_t class_mask,
                   struct util_dynarray *cache)
{
   if ((hk_nir_tex_min_lod_class_mask(tex) & class_mask) == 0)
      return false;

   bool int_coords = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms ||
                     tex->op == nir_texop_tg4;

   nir_def *key = min_lod_cache_key(tex, descriptor_generation);
   nir_def *min_lod = NULL;
   if (key && cache) {
      util_dynarray_foreach(cache, struct min_lod_cache_entry, e) {
         if (e->key == key && e->int_coords == int_coords &&
             nir_block_dominates(e->block, tex->instr.block)) {
            min_lod = e->min_lod;
            break;
         }
      }
   }

   b->cursor = nir_before_instr(&tex->instr);
   if (!min_lod) {
      min_lod = descriptor_generation
                   ? load_min_lod_post_desc(b, tex, int_coords,
                                            descriptor_generation)
                   : query_min_lod(b, tex, int_coords);
      if (!min_lod)
         return false;

      if (key && cache) {
         struct min_lod_cache_entry entry = {
            .key = key,
            .int_coords = int_coords,
            .block = tex->instr.block,
            .min_lod = min_lod,
         };
         util_dynarray_append(cache, entry);
      }
   }
   nir_def *other_min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

   if (int_coords) {
      assert(other_min_lod == NULL && "no API min lod for integer fetches");

      /* The descriptor stores max(floor(view minLod) - baseMipLevel, 0).
       * Integer Texel Coordinate Operations select baseMipLevel + Lod;
       * they do not clamp or offset Lod by minLod. Below the minimum,
       * robustImageAccess2 requires all components to be zero. Gathering
       * and multisample fetches implicitly use level zero.
       *
       * Keep this integer threshold out of nir_tex_src_min_lod, which is
       * floating point and describes a sampling clamp. Ordinary coordinate
       * and level robustness remains in the common texture lowering.
       */
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *oob = lod_idx >= 0
                       ? nir_ult(b, nir_u2u32(b, tex->src[lod_idx].src.ssa),
                                 nir_u2u32(b, min_lod))
                       : nir_ine_imm(b, min_lod, 0);
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *old = &tex->def;
      nir_def *zero = nir_imm_zero(b, old->num_components, old->bit_size);
      nir_def *new_ = nir_bcsel(b, oob, zero, old);
      nir_def_rewrite_uses_after(old, new_);
   } else if (tex->op == nir_texop_txl) {
      assert(other_min_lod == NULL && "txl doesn't have an API min lod");

      nir_def *lod = nir_steal_tex_src(tex, nir_tex_src_lod);
      if (lod) {
         min_lod = nir_fmax(b, nir_f2fN(b, lod, min_lod->bit_size), min_lod);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_lod, min_lod);
   } else {
      if (other_min_lod) {
         assert(!int_coords && "no API min lod");
         min_lod = nir_fmax(b, min_lod, nir_f2f16(b, other_min_lod));
      }

      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, min_lod);
   }

   return true;
}

static bool
lower_min_lod_shader(nir_shader *nir, unsigned descriptor_generation,
                     uint32_t class_mask)
{
   if (!class_mask)
      return false;

   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      struct util_dynarray cache = UTIL_DYNARRAY_INIT;
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               impl_progress |= lower_min_lod_with(
                  &b, nir_instr_as_tex(instr), descriptor_generation,
                  class_mask, &cache);
            }
         }
      }

      util_dynarray_fini(&cache);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

bool
hk_nir_lower_image_view_min_lod_masked(nir_shader *nir, uint32_t class_mask)
{
   return lower_min_lod_shader(nir, 0, class_mask);
}

bool
hk_nir_lower_image_view_min_lod(nir_shader *nir)
{
   return lower_min_lod_shader(nir, 0, HK_MIN_LOD_ALL_MASK);
}

bool
hk_nir_lower_image_view_min_lod_post_desc_masked(nir_shader *nir,
                                                 unsigned descriptor_generation,
                                                 uint32_t class_mask)
{
   return lower_min_lod_shader(nir, descriptor_generation, class_mask);
}

bool
hk_nir_lower_image_view_min_lod_post_desc(nir_shader *nir,
                                          unsigned descriptor_generation)
{
   return lower_min_lod_shader(nir, descriptor_generation, HK_MIN_LOD_ALL_MASK);
}

bool
hk_nir_tex_needs_lod_bias(const nir_tex_instr *tex)
{
   /* Mirrors nir_lower_tex's lower_sampler_lod_bias() gate for Gen4 samplers:
    * tg4 takes a sampler but ignores LOD bias; queries other than
    * textureQueryLod (nir_texop_lod) take no sampler or have no LOD bias;
    * rectangle textures have no mipmaps and lower to explicit level 0. */
   if (!nir_tex_instr_need_sampler(tex))
      return false;
   if (tex->op == nir_texop_tg4)
      return false;
   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return false;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT)
      return false;
   return true;
}

bool
hk_nir_has_lod_bias_ops(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                hk_nir_tex_needs_lod_bias(nir_instr_as_tex(instr)))
               return true;
         }
      }
   }
   return false;
}

static nir_def *
load_lod_bias_from_clamp0_load(nir_builder *b, nir_def *def,
                               unsigned clamp0_delta_B)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   nir_def *addr = NULL;
   if (load->intrinsic == nir_intrinsic_load_global_constant &&
       load->def.bit_size == 16 && load->def.num_components == 1) {
      addr = nir_iadd_imm(b, load->src[0].ssa, clamp0_delta_B);
   } else if (load->intrinsic == nir_intrinsic_load_global_constant_offset &&
              load->def.bit_size == 16 && load->def.num_components == 1) {
      nir_def *offset = nir_iadd_imm(b, load->src[1].ssa, clamp0_delta_B);
      addr = nir_iadd(b, load->src[0].ssa, nir_u2u64(b, offset));
   } else {
      return NULL;
   }
   return nir_load_global_constant(
      b, 1, 16, addr, .align_mul = 4, .align_offset = 0,
      .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_lod_bias_from_handle(nir_builder *b, nir_def *sampler_def,
                          unsigned delta_B, unsigned clamp0_delta_B)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(sampler_def, 0));
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *handle = nir_instr_as_intrinsic(instr);
      if (handle->intrinsic == nir_intrinsic_bindless_sampler_agx) {
         nir_def *set_addr =
            nir_load_descriptor_set_agx(b, nir_intrinsic_desc_set(handle));
         nir_def *offset = nir_iadd_imm(b, handle->src[0].ssa, delta_B);
         nir_def *addr = nir_iadd(b, set_addr, nir_u2u64(b, offset));
         return nir_load_global_constant(
            b, 1, 16, addr, .align_mul = 4, .align_offset = 0,
            .access = ACCESS_CAN_SPECULATE);
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_iand) {
         /* Custom-border clamp-to-0 samples lower their sampler handle to
          * load_global_constant(clamp_0_sampler_index) & mask without
          * bindless_sampler_agx. */
         nir_def *bias = load_lod_bias_from_clamp0_load(b, alu->src[0].src.ssa,
                                                        clamp0_delta_B);
         if (!bias)
            bias = load_lod_bias_from_clamp0_load(b, alu->src[1].src.ssa,
                                                  clamp0_delta_B);
         return bias;
      }
      if (alu->op == nir_op_bcsel) {
         nir_def *t = load_lod_bias_from_handle(b, alu->src[1].src.ssa, delta_B,
                                                clamp0_delta_B);
         nir_def *f = load_lod_bias_from_handle(b, alu->src[2].src.ssa, delta_B,
                                                clamp0_delta_B);
         if (t && f)
            return nir_bcsel(b, alu->src[0].src.ssa, t, f);
      }
   }
   return NULL;
}

struct lod_bias_cache_entry {
   nir_def *key;
   nir_block *block;
   nir_def *bias;
};

static bool
lower_lod_bias_post_desc_tex(nir_builder *b, nir_tex_instr *tex,
                             unsigned delta_B, unsigned clamp0_delta_B,
                             struct util_dynarray *cache)
{
   if (!hk_nir_tex_needs_lod_bias(tex))
      return false;

   const int handle_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (handle_idx < 0)
      return false;

   nir_def *key = tex->src[handle_idx].src.ssa;
   nir_def *bias = NULL;
   if (cache) {
      util_dynarray_foreach(cache, struct lod_bias_cache_entry, e) {
         if (e->key == key && nir_block_dominates(e->block, tex->instr.block)) {
            bias = e->bias;
            break;
         }
      }
   }

   b->cursor = nir_before_instr(&tex->instr);
   if (!bias) {
      bias = load_lod_bias_from_handle(b, key, delta_B, clamp0_delta_B);
      if (!bias)
         return false;

      if (cache) {
         struct lod_bias_cache_entry entry = {
            .key = key,
            .block = tex->instr.block,
            .bias = bias,
         };
         util_dynarray_append(cache, entry);
      }
   }

   if (tex->op == nir_texop_txd) {
      nir_def *ddx = nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_ddx));
      nir_def *ddy = nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_ddy));
      nir_def *scale = nir_fexp2(b, nir_f2f32(b, bias));

      nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_fmul(b, ddx, scale));
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_fmul(b, ddy, scale));
   } else if (tex->op == nir_texop_tex) {
      tex->op = nir_texop_txb;
      nir_tex_instr_add_src(tex, nir_tex_src_bias, bias);
   } else {
      nir_tex_src_type src =
         tex->op == nir_texop_txl ? nir_tex_src_lod : nir_tex_src_bias;

      nir_def *orig = nir_steal_tex_src(tex, src);
      if (orig)
         bias = nir_fadd(b, bias, nir_f2f16(b, orig));

      nir_tex_instr_add_src(tex, src, bias);
   }

   return true;
}

bool
hk_nir_lower_lod_bias_post_desc(nir_shader *nir, unsigned descriptor_generation)
{
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(descriptor_generation);
   assert(native.stride);
   assert(native.lod_bias > native.sampler);
   assert(native.lod_bias > native.clamp_0_sampler_index);
   const unsigned delta_B = native.lod_bias - native.sampler;
   const unsigned clamp0_delta_B =
      native.lod_bias - native.clamp_0_sampler_index;
   assert((delta_B & 3u) == 0);

   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      struct util_dynarray cache = UTIL_DYNARRAY_INIT;
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               impl_progress |= lower_lod_bias_post_desc_tex(
                  &b, nir_instr_as_tex(instr), delta_B, clamp0_delta_B, &cache);
            }
         }
      }

      util_dynarray_fini(&cache);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
