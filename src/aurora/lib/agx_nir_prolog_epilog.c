/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "agx_nir_format_helpers.h"
#include "gallium/include/pipe/p_defines.h"
#include "poly/cl/libpoly.h"
#include "poly/nir/poly_nir.h"
#include "util/format/u_formats.h"
#include "agx_abi.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"
#include "agx_viewport.h"
#include "libagx.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_lower_blend.h"
#include "shader_enums.h"

/* A mask of the samples of this pixel that are outside of all viewports which
 * show the pixel, from the @count records in the table that the root has at
 * @root_B (struct agx_viewport_cut).
 *
 * A fragment shader does not know the viewport of its primitive. With several
 * of them, a sample is only hidden if none can have drawn it.
 */
static nir_def *
samples_outside_viewports(nir_builder *b, unsigned count, unsigned root_B)
{
   nir_def *root = nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT);
   nir_def *table = nir_load_global_constant(
      b, 1, 64, nir_iadd_imm(b, root, root_B), .align_mul = 8);
   nir_def *coord = nir_load_pixel_coord(b);
   nir_def *position[2] = {nir_u2u32(b, nir_channel(b, coord, 0)),
                           nir_u2u32(b, nir_channel(b, coord, 1))};
   nir_def *hidden = NULL;

   for (unsigned i = 0; i < count; ++i) {
      nir_def *cut = nir_load_global_constant(
         b, 4, 32,
         nir_iadd_imm(b, table, i * sizeof(struct agx_viewport_cut)),
         .align_mul = 16);
      nir_def *outside = nir_imm_int(b, 0);
      nir_def *shown = NULL;

      for (unsigned e = 0; e < 4; ++e) {
         nir_def *at = position[e & 1];
         nir_def *edge = nir_channel(b, cut, e);
         nir_def *pixel = nir_iand_imm(b, edge, 0xffff);

         outside = nir_ior(b, outside,
                           nir_bcsel(b, nir_ieq(b, at, pixel),
                                     nir_ushr_imm(b, edge, 16),
                                     nir_imm_int(b, 0)));
         if (count > 1) {
            nir_def *in = e < 2 ? nir_uge(b, at, pixel) : nir_uge(b, pixel, at);
            shown = shown ? nir_iand(b, shown, in) : in;
         }
      }

      if (count > 1)
         outside = nir_bcsel(b, shown, outside, nir_imm_int(b, 0xffff));
      hidden = hidden ? nir_iand(b, hidden, outside) : outside;
   }

   /* No viewport shows the pixel. The scissors have all of them hidden, so this
    * does not happen, but keep the pixel as it is. */
   if (count > 1)
      hidden = nir_bcsel(b, nir_ieq_imm(b, hidden, 0xffff), nir_imm_int(b, 0),
                         hidden);

   return nir_u2u16(b, hidden);
}

static bool
d3d_float_rt_classify(enum pipe_format format, bool *is_f16)
{
   switch (format) {
   case PIPE_FORMAT_R11G11B10_FLOAT:
      *is_f16 = false;
      return true;
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
      *is_f16 = true;
      return true;
   default:
      return false;
   }
}

static bool
rt_blend_is_replace(const nir_lower_blend_rt *rt)
{
   return !rt->advanced_blend &&
          rt->rgb.func == PIPE_BLEND_ADD &&
          rt->rgb.src_factor == PIPE_BLENDFACTOR_ONE &&
          rt->rgb.dst_factor == PIPE_BLENDFACTOR_ZERO &&
          rt->alpha.func == PIPE_BLEND_ADD &&
          rt->alpha.src_factor == PIPE_BLENDFACTOR_ONE &&
          rt->alpha.dst_factor == PIPE_BLENDFACTOR_ZERO;
}

struct d3d_float_rt_widen_ctx {
   const struct agx_fs_epilog_key *key;
   const nir_lower_blend_options *opts;
};

/* Widen 16-bit fragment outputs targeting blended float RTs to fp32 before
 * nir_lower_blend so finite blend sums cannot overflow to +-Inf in fp16
 * RTNE arithmetic prior to RTZ narrowing/clamping. */
static bool
widen_d3d_float_rt_blend_input(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const struct d3d_float_rt_widen_ctx *ctx = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0 || sem.location > FRAG_RESULT_DATA7)
      return false;

   const unsigned rt = sem.location - FRAG_RESULT_DATA0;
   bool is_f16 = false;
   if (!d3d_float_rt_classify(ctx->key->rt_formats[rt], &is_f16))
      return false;

   if (ctx->opts->logicop_enable || rt_blend_is_replace(&ctx->opts->rt[rt]))
      return false;

   nir_def *val = intr->src[0].ssa;
   if (val->bit_size != 16)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_f2f32(b, val));
   nir_intrinsic_set_src_type(intr, nir_type_float32);
   return true;
}

bool
agx_nir_widen_d3d_float_rt_blend_inputs(nir_shader *s,
                                        const struct agx_fs_epilog_key *key,
                                        const nir_lower_blend_options *opts)
{
   if (!key->d3d_clamp_float_rt)
      return false;

   struct d3d_float_rt_widen_ctx ctx = {
      .key = key,
      .opts = opts,
   };
   return nir_shader_intrinsics_pass(s, widen_d3d_float_rt_blend_input,
                                     nir_metadata_control_flow, &ctx);
}

struct d3d_float_rt_clamp_ctx {
   const struct agx_fs_epilog_key *key;
   const struct agx_tilebuffer_layout *tib;
   bool native_r11g11b10_rtz;
};

static bool
clamp_d3d_float_rt_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct d3d_float_rt_clamp_ctx *ctx = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0 || sem.location > FRAG_RESULT_DATA7)
      return false;

   const unsigned rt = sem.location - FRAG_RESULT_DATA0;
   bool is_f16 = false;
   if (!d3d_float_rt_classify(ctx->key->rt_formats[rt], &is_f16))
      return false;

   nir_def *val = intr->src[0].ssa;
   const unsigned bs = val->bit_size;
   if (is_f16) {
      /* Finite fp16 values are already within [-65504, 65504]. Narrow fp32
       * via f2f16_rtz: 1-instruction hardware RTZ on AGX3B/AGX3C/G18G (replacing
       * the RTNE narrowing in agx_emit_local_store_pixel), lowered to exact
       * software step-back RTZ on AGX2 by agx_nir_lower_f2f16_rtz(). */
      if (bs != 32)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      const uint32_t prev_fp_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *res = nir_f2f16_rtz(b, val);
      b->fp_math_ctrl = prev_fp_ctrl;
      nir_src_rewrite(&intr->src[0], res);
      nir_intrinsic_set_src_type(intr, nir_type_float16);
      return true;
   }

   /* R11G11B10_FLOAT: unspilled native epilogs already round toward zero
    * (AGX3_PACKED_RG11B10 on AGX3B/AGX3C, and nir_format_pack_11f11f10f ->
    * f2f16_rtz + bit truncation on G18G). Only AGX2 tile stores (rg11b10f
    * RTNE) and spilled RTs (PBE image stores) need a software max-finite
    * clamp. */
   if (ctx->native_r11g11b10_rtz && !ctx->tib->spilled[rt])
      return false;
   if (bs != 16 && bs != 32)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const uint32_t prev_fp_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan;

   const unsigned comps = val->num_components;
   const unsigned comp_base = nir_intrinsic_component(intr);
   nir_def *inf = nir_imm_floatN_t(b, INFINITY, bs);
   nir_def *ninf = nir_imm_floatN_t(b, -INFINITY, bs);
   nir_def *zero = nir_imm_floatN_t(b, 0.0, bs);
   nir_def *max_rg = nir_imm_floatN_t(b, 65024.0, bs);
   nir_def *max_b = nir_imm_floatN_t(b, 64512.0, bs);
   nir_def *ch[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < comps; ++c) {
      const unsigned ch_idx = comp_base + c;
      nir_def *x = nir_channel(b, val, c);
      if (ch_idx < 3) {
         nir_def *is_finite = nir_flt(b, nir_fabs(b, x), inf);
         nir_def *is_ninf = nir_feq(b, x, ninf);
         nir_def *hi = (ch_idx == 2) ? max_b : max_rg;
         nir_def *clamped = nir_fclamp(b, x, zero, hi);
         ch[c] = nir_bcsel(b, is_finite, clamped,
                           nir_bcsel(b, is_ninf, zero, x));
      } else {
         ch[c] = x;
      }
   }

   b->fp_math_ctrl = prev_fp_ctrl;
   nir_src_rewrite(&intr->src[0], nir_vec(b, ch, comps));
   return true;
}

bool
agx_nir_clamp_d3d_float_rt_outputs(nir_shader *s,
                                   const struct agx_fs_epilog_key *key,
                                   const struct agx_tilebuffer_layout *tib,
                                   bool native_r11g11b10_rtz)
{
   if (!key->d3d_clamp_float_rt)
      return false;

   struct d3d_float_rt_clamp_ctx ctx = {
      .key = key,
      .tib = tib,
      .native_r11g11b10_rtz = native_r11g11b10_rtz,
   };
   return nir_shader_intrinsics_pass(s, clamp_d3d_float_rt_output,
                                     nir_metadata_control_flow, &ctx);
}

/* Mesa's "every sample" spelling, shared with agx_nir_lower_tilebuffer. */
#define ALL_SAMPLES 0xFF

/*
 * Insert code into a fragment shader to lower polygon stipple. The stipple is
 * passed in a sideband, rather than requiring a texture binding. This is
 * simpler for drivers to integrate and might be more efficient.
 */
static bool
agx_nir_lower_poly_stipple(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   /* Insert at the beginning for performance. */
   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   /* The stipple coordinate is defined at the window coordinate mod 32. It's
    * reversed along the X-axis to simplify the driver, hence the NOT.
    */
   nir_def *raw = nir_u2u32(b, nir_load_pixel_coord(b));
   nir_def *coord = nir_umod_imm(
      b,
      nir_vec2(b, nir_inot(b, nir_channel(b, raw, 0)), nir_channel(b, raw, 1)),
      32);

   /* Extract the column from the packed bitfield */
   nir_def *pattern = nir_load_polygon_stipple_agx(b, nir_channel(b, coord, 1));
   nir_def *bit = nir_ubitfield_extract(b, pattern, nir_channel(b, coord, 0),
                                        nir_imm_int(b, 1));

   /* Discard fragments where the pattern is 0 */
   nir_demote_if(b, nir_ieq_imm(b, bit, 0));
   s->info.fs.uses_discard = true;

   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

/*
 * Insert code into a fragment shader prolog to lower Vulkan stippled Bresenham
 * lines. The pre-fragment stage supplies {(start_coord << 1) | is_backward,
 * (s0 << 1) | is_y_major} as a 2-component flat varying in
 * AGX_LINE_STIPPLE_SLOT.
 */
static bool
agx_nir_lower_line_stipple(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_def *cf0 = nir_load_coefficients_agx(
      b, nir_imm_int(b, 0), .component = 0,
      .io_semantics.location = AGX_LINE_STIPPLE_SLOT,
      .io_semantics.num_slots = 1,
      .interp_mode = INTERP_MODE_FLAT);
   nir_def *cf1 = nir_load_coefficients_agx(
      b, nir_imm_int(b, 0), .component = 1,
      .io_semantics.location = AGX_LINE_STIPPLE_SLOT,
      .io_semantics.num_slots = 1,
      .interp_mode = INTERP_MODE_FLAT);

   nir_def *start = nir_channel(b, cf0, 2);
   nir_def *start_coord = nir_ishr_imm(b, start, 1);
   nir_def *is_backward = nir_ine_imm(b, nir_iand_imm(b, start, 1), 0);
   nir_def *packed = nir_channel(b, cf1, 2);
   nir_def *is_y_major = nir_ine_imm(b, nir_iand_imm(b, packed, 1), 0);
   nir_def *s0 = nir_ushr_imm(b, packed, 1);

   nir_def *params = nir_load_line_stipple_params_agx(b);
   nir_def *recip = nir_load_line_stipple_recip_agx(b);

   nir_def *px = nir_u2u32(b, nir_load_pixel_coord(b));
   nir_def *coord = nir_bcsel(b, is_y_major, nir_channel(b, px, 1),
                              nir_channel(b, px, 0));

   /* Negative before the first pixel of the line. The hardware can draw such a
    * pixel if the line enters the viewport at an edge between two pixels. */
   nir_def *delta = nir_bcsel(b, is_backward, nir_isub(b, start_coord, coord),
                              nir_isub(b, coord, start_coord));
   nir_def *counter = nir_iadd(b, s0, delta);

   /* Exact unsigned division by lineStippleFactor in [1, 256]:
    * recip == 0 for factor == 1; otherwise ceil(2^32 / factor) makes
    * umul_high(counter, recip) == counter / factor for counter < 2^24. */
   nir_def *q = nir_bcsel(b, nir_ieq_imm(b, recip, 0), counter,
                          nir_umul_high(b, counter, recip));
   nir_def *bit_idx = nir_iand_imm(b, q, 15);
   nir_def *bit = nir_iand_imm(b, nir_ushr(b, params, bit_idx), 1);

   nir_demote_if(b,
                 nir_ior(b, nir_ilt_imm(b, delta, 0), nir_ieq_imm(b, bit, 0)));
   s->info.fs.uses_discard = true;

   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

/*
 * Insert code into a fragment shader prolog for the discard rectangle test of
 * VK_EXT_discard_rectangles. The rectangles come from a table in memory, so
 * moving them does not need another prolog.
 */
static bool
agx_nir_lower_discard_rects(nir_shader *s, unsigned count, bool inclusive)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_def *pixel = nir_load_pixel_coord(b);
   nir_def *table = nir_load_discard_rects_agx(b);
   nir_def *inside = nir_imm_false(b);

   for (unsigned i = 0; i < count; ++i) {
      nir_def *rect = nir_load_global_constant(
         b, 4, 16, nir_iadd_imm(b, table, i * AGX_DISCARD_RECT_SIZE_B),
         .align_mul = AGX_DISCARD_RECT_SIZE_B);
      nir_def *in_rect =
         nir_iand(b, nir_uge(b, pixel, nir_channels(b, rect, 0x3)),
                  nir_ult(b, pixel, nir_channels(b, rect, 0xc)));

      inside = nir_ior(b, inside,
                       nir_iand(b, nir_channel(b, in_rect, 0),
                                nir_channel(b, in_rect, 1)));
   }

   nir_demote_if(b, inclusive ? nir_inot(b, inside) : inside);
   s->info.fs.uses_discard = true;

   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

static int
map_vs_part_uniform(nir_intrinsic_instr *intr, unsigned nr_attribs,
                    unsigned uniform_base)
{
   int uniform;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vbo_base_agx:
      uniform = AGX_ABI_VUNI_VBO_BASE(nir_src_as_uint(intr->src[0]));
      break;

   case nir_intrinsic_load_attrib_clamp_agx:
      uniform =
         AGX_ABI_VUNI_VBO_CLAMP(nr_attribs, nir_src_as_uint(intr->src[0]));
      break;

   case nir_intrinsic_load_first_vertex:
      uniform = AGX_ABI_VUNI_FIRST_VERTEX(nr_attribs);
      break;

   case nir_intrinsic_load_base_instance:
      uniform = AGX_ABI_VUNI_BASE_INSTANCE(nr_attribs);
      break;

   case nir_intrinsic_load_vertex_param_buffer_poly:
      uniform = AGX_ABI_VUNI_VERTEX_PARAMS(nr_attribs);
      break;

   default:
      return -1;
   }

   return uniform_base + uniform;
}

static int
map_fs_blend_const_channel(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_blend_const_color_r_float:
      return 0;

   case nir_intrinsic_load_blend_const_color_g_float:
      return 1;

   case nir_intrinsic_load_blend_const_color_b_float:
      return 2;

   case nir_intrinsic_load_blend_const_color_a_float:
      return 3;

   default:
      return -1;
   }
}

static int
map_fs_part_uniform(nir_intrinsic_instr *intr,
                    const struct agx_fs_epilog_key *key)
{
   const unsigned blend_base = key && key->blend_constant_base
                                  ? key->blend_constant_base
                                  : AGX_ABI_FUNI_BLEND_R;
   const int ch = map_fs_blend_const_channel(intr);
   return ch >= 0 ? (int)(blend_base + 2u * (unsigned)ch) : -1;
}

static bool
lower_native_emrt_handle(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_texture_handle_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const struct agx_fs_epilog_key *key = data;
   nir_def *index = intr->src[0].ssa;
   /* API bindings precede Gallium's private spill records. Only those
    * records expand from two logical handles to three native slots. */
   unsigned base = key->native_spill_generation == 10
                      ? key->link.rt_spill_base : 0;
   index = nir_iadd_imm(b, index, -(int)base);
   nir_def *rt = nir_ushr_imm(b, index, 1);
   nir_def *offset = nir_iadd(b, nir_imul_imm(b, rt, AGX_G17P_EMRT_DESCRIPTOR_SIZE),
                            nir_ishl_imm(b, nir_iand_imm(b, index, 1), 5));
   offset = nir_iadd_imm(b, offset, base * 32);
   nir_def_replace(&intr->def, nir_bindless_image_agx(b, offset, .desc_set = 0));
   return true;
}

/* G17G spills: the handles of the descriptor crawls left after
 * agx_nir_rebind_spilled_rts(), at the stride of the 32-byte Gen10
 * descriptors rather than the AGX2 AGX_TEXTURE_LENGTH. */
static bool
lower_gen10_texture_handle(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_texture_handle_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = nir_imul_imm(b, nir_u2u32(b, intr->src[0].ssa), 32);
   nir_def_replace(&intr->def, nir_bindless_image_agx(b, offset, .desc_set = 0));
   return true;
}

static bool
lower_native_emrt_uniforms(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_fs_epilog_key *key = data;
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
      /* G17P's existing bindless store consumes native 32-byte PBE records,
       * not byte offsets. Descriptor crawls retain their byte handles. */
      nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
      assert(handle && handle->intrinsic == nir_intrinsic_bindless_image_agx);
      nir_src_rewrite(&intr->src[0], nir_bindless_image_agx(
         b, nir_ushr_imm(b, handle->src[0].ssa, 5),
         .desc_set = key->emrt_heap_base));
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_descriptor_set_agx) {
      assert(nir_intrinsic_desc_set(intr) == 0);
      nir_def_replace(&intr->def,
         nir_load_preamble(b, 1, 64, .base = key->emrt_heap_base));
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_from_texture_handle_agx) {
      nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
      assert(handle && handle->intrinsic == nir_intrinsic_bindless_image_agx);
      nir_def_replace(&intr->def, nir_iadd(b,
         nir_load_preamble(b, 1, 64, .base = key->emrt_heap_base),
         nir_u2u64(b, handle->src[0].ssa)));
      return true;
   }
   return false;
}

static bool
lower_non_monolithic_uniforms(nir_builder *b, nir_intrinsic_instr *intr,
                              void *data)
{
   int unif;
   if (b->shader->info.stage == MESA_SHADER_VERTEX) {
      const struct agx_vs_prolog_key *layout = data;
      unif = map_vs_part_uniform(intr,
                                 DIV_ROUND_UP(BITSET_LAST_BIT(
                                                 layout->component_mask),
                                              4),
                                 layout->uniform_base);
   } else {
      const struct agx_fs_epilog_key *key = data;
      if (key && key->blend_const_from_root) {
         const int ch = map_fs_blend_const_channel(intr);
         if (ch >= 0 ||
             intr->intrinsic == nir_intrinsic_load_blend_const_color_rgba) {
            b->cursor = nir_instr_remove(&intr->instr);
            nir_def *root =
               nir_load_preamble(b, 1, 64, .base = AGX_ABI_FUNI_ROOT);
            const unsigned off =
               key->blend_const_root_B + (ch >= 0 ? 4u * (unsigned)ch : 0u);
            /* Root-backed blend constants are chosen only when no uniform
             * slots remain; use a plain read-only global load rather than
             * load_global_constant so uniform DMA / preamble hoisting does not
             * try to promote the load back into uniforms and break the
             * monolithic uniform layout match. */
            nir_def *load = nir_load_global(
               b, intr->def.num_components, intr->def.bit_size,
               nir_iadd_imm(b, root, off), .align_mul = 4,
               .access = ACCESS_NON_WRITEABLE);
            nir_def_rewrite_uses(&intr->def, load);
            return true;
         }
      }
      unif = map_fs_part_uniform(intr, key);
   }

   if (unif >= 0) {
      b->cursor = nir_instr_remove(&intr->instr);
      nir_def *load = nir_load_preamble(b, 1, intr->def.bit_size, .base = unif);
      nir_def_rewrite_uses(&intr->def, load);
      return true;
   } else if (intr->intrinsic == nir_intrinsic_load_texture_handle_agx) {
      b->cursor = nir_instr_remove(&intr->instr);
      nir_def *offs =
         nir_imul_imm(b, nir_u2u32(b, intr->src[0].ssa), AGX_TEXTURE_LENGTH);
      nir_def_rewrite_uses(&intr->def,
                           nir_bindless_image_agx(b, offs, .desc_set = 0));
      return true;
   } else {
      return false;
   }
}

bool
agx_nir_lower_non_monolithic_uniforms_at(nir_shader *nir, unsigned nr,
                                         unsigned uniform_base)
{
   struct agx_vs_prolog_key layout = {.uniform_base = uniform_base};
   if (nr)
      BITSET_SET_COUNT(layout.component_mask, 0, nr * 4);

   return nir_shader_intrinsics_pass(nir, lower_non_monolithic_uniforms,
                                     nir_metadata_control_flow, &layout);
}

bool
agx_nir_lower_non_monolithic_uniforms(nir_shader *nir, unsigned nr)
{
   return agx_nir_lower_non_monolithic_uniforms_at(nir, nr, 0);
}

static bool
lower_adjacency(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_vs_prolog_key *key = data;
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   nir_def *id = nir_load_vertex_id(b);

   if (key->adjacency == MESA_PRIM_LINES_ADJACENCY) {
      id = poly_map_to_line_adj(b, id);
   } else if (key->adjacency == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      id = poly_map_to_tri_strip_adj(b, id,
                                     nir_imm_int(b, key->flatshade_first));
   } else if (key->adjacency == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      id = poly_map_to_line_strip_adj(b, id);
   } else if (key->adjacency == MESA_PRIM_TRIANGLES_ADJACENCY) {
      /* Sequence (0, 2, 4), (6, 8, 10), ... */
      id = nir_imul_imm(b, id, 2);
   } else {
      UNREACHABLE("unknown");
   }

   id = poly_nir_load_vertex_id(b, id);

   nir_def_replace(&intr->def, id);
   return true;
}

/* A software VS fetches for the draw's instance, not the dispatch's. */
static bool
lower_sw_instance_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 1);
   nir_def_replace(&intr->def,
                   nir_iadd(b, id, poly_nir_load_instance_offset(b)));
   return true;
}

static void
agx_nir_vs_prolog_impl(nir_builder *b, const void *key_, bool native_raw)
{
   const struct agx_vs_prolog_key *key = key_;
   b->shader->info.stage = MESA_SHADER_VERTEX;
   b->shader->info.name = "VS prolog";

   /* First, construct a passthrough shader reading each attribute and exporting
    * the value. We also need to export vertex/instance ID in their usual regs.
    *
    * Read every attribute before the first export: lowering a read can add
    * control flow, and exports must stay in the last block, where nothing
    * reuses the registers they write.
    */
   if (!key->static_vi) {
      unsigned i = 0;
      nir_def *vecs[AGX_MAX_ATTRIBS] = {NULL};
      BITSET_FOREACH_SET(i, key->component_mask, AGX_MAX_ATTRIBS * 4) {
         unsigned a = i / 4;

         if (!vecs[a])
            vecs[a] = nir_load_input(b, 4, 32, nir_imm_int(b, 0), .base = a);
      }

      BITSET_FOREACH_SET(i, key->component_mask, AGX_MAX_ATTRIBS * 4) {
         nir_export_agx(b, nir_channel(b, vecs[i / 4], i % 4),
                        .base = AGX_ABI_VIN_ATTRIB(i));
      }
   }

   if (!key->hw) {
      nir_export_agx(b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0),
                     .base = AGX_ABI_VIN_VERTEX_ID_ZERO_BASE);
   }

   nir_export_agx(b, nir_load_vertex_id(b), .base = AGX_ABI_VIN_VERTEX_ID);

   /* With an instance offset the exported ID stays the dispatch's: the main
    * shader lays its outputs out by it, and adds the offset to the ID it
    * reads itself.
    */
   const bool instance_offset = !key->hw && key->sw_instance_offset;
   nir_export_agx(b,
                  instance_offset
                     ? nir_channel(b, nir_load_global_invocation_id(b, 32), 1)
                     : nir_load_instance_id(b),
                  .base = AGX_ABI_VIN_INSTANCE_ID);

   /* Now lower the resulting program using the key */
   if (!key->static_vi) {
      if (native_raw)
         agx_nir_lower_vbo_raw(b->shader, key->attribs, key->robustness, false);
      else
         agx_nir_lower_vbo(b->shader, key->attribs, key->robustness, false);

      /* Clean up redundant vertex ID loads */
      if (!key->hw || key->adjacency) {
         NIR_PASS(_, b->shader, nir_opt_cse);
         NIR_PASS(_, b->shader, nir_opt_dce);
      }
   }

   if (!key->hw) {
      b->cursor = nir_before_impl(nir_shader_get_entrypoint(b->shader));
      /* Only the fetches still read the instance ID here. */
      if (instance_offset)
         nir_shader_intrinsics_pass(b->shader, lower_sw_instance_offset,
                                    nir_metadata_control_flow, NULL);
      poly_nir_lower_sw_vs(b->shader);
   } else if (key->adjacency) {
      nir_shader_intrinsics_pass(b->shader, lower_adjacency,
                                 nir_metadata_control_flow, (void *)key);
   }
   nir_inline_sysval(b->shader, nir_intrinsic_load_index_size_poly,
                     key->sw_index_size_B);

   /* Finally, lower uniforms according to our ABI */
   nir_shader_intrinsics_pass(b->shader, lower_non_monolithic_uniforms,
                              nir_metadata_control_flow, (void *)key);
   b->shader->info.io_lowered = true;
}

void
agx_nir_vs_prolog(nir_builder *b, const void *key)
{
   agx_nir_vs_prolog_impl(b, key, false);
}

void
agx_nir_vs_prolog_raw(nir_builder *b, const void *key)
{
   agx_nir_vs_prolog_impl(b, key, true);
}

/*
 * Map a lowered load_input to its slot in the vertex input ABI.
 *
 * The prolog publishes every attribute component as a full 32-bit value in
 * its own pair of half-registers: agx_nir_vs_prolog_impl() fetches with
 * nir_load_input(b, 4, 32, ...) and exports each channel at
 * AGX_ABI_VIN_ATTRIB(4 * attrib + comp) = 2 * (8 + i), two halves apart.
 * struct agx_vs_prolog_key carries no bit sizes at all -- only a component
 * mask in these same 32-bit slot units -- so the prolog cannot publish
 * anything narrower even in principle.
 *
 * A main shader may still declare a narrower input, since we advertise
 * VK_KHR_16bit_storage's storageInputOutput16. That does not change the slot
 * arithmetic: lowered NIR IO keeps nir_intrinsic_component() in 32-bit slot
 * components even for 16-bit loads (nir_validate asserts component +
 * num_components <= 4), and the only way two 16-bit values share one
 * component is nir_io_semantics::high_16bits, which nir_lower_io never sets
 * and which is produced for varyings alone (nir_lower_mediump's 16-bit
 * varying slots and nir_opt_vectorize_io, neither of which we run). So one
 * declared component is still exactly one 32-bit ABI slot, and all the main
 * shader has to do is narrow the value the prolog handed it.
 */
static unsigned
vs_input_abi_slot(nir_intrinsic_instr *intr)
{
   ASSERTED nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   assert(!sem.high_16bits && "VS inputs never share a 32-bit slot");
   assert(intr->def.bit_size <= 32 && "64-bit attributes need two ABI slots");

   unsigned idx = nir_src_as_uint(intr->src[0]) + nir_intrinsic_base(intr);
   unsigned comp = nir_intrinsic_component(intr);
   assert(comp + intr->def.num_components <= 4);

   return 4 * idx + comp;
}

static bool
gather_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   unsigned base = vs_input_abi_slot(intr);

   b->cursor = nir_before_instr(&intr->instr);
   BITSET_WORD *comps_read = data;
   nir_component_mask_t mask = nir_def_components_read(&intr->def);

   u_foreach_bit(c, mask) {
      assert(base + c < AGX_MAX_ATTRIBS * 4 &&
             "attribute slot beyond component mask capacity");
      BITSET_SET(comps_read, base + c);
   }

   return false;
}

bool
agx_nir_gather_vs_inputs(nir_shader *s, BITSET_WORD *attrib_components_read)
{
   return nir_shader_intrinsics_pass(
      s, gather_inputs, nir_metadata_control_flow, attrib_components_read);
}

static bool
lower_input_to_prolog(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   unsigned base = vs_input_abi_slot(intr);

   b->cursor = nir_before_instr(&intr->instr);

   /* Always read the ABI slot at its published width. Loading at the narrow
    * width would be silently wrong rather than merely slow: agx_load_exported
    * strides the base by the DESTINATION size, so a 16-bit load would take
    * component 1 out of component 0's high half.
    */
   nir_def *val = nir_load_exported_agx(b, intr->def.num_components, 32,
                                        .base = AGX_ABI_VIN_ATTRIB(base));

   if (intr->def.bit_size != 32) {
      /* The prolog's vertex fetch already converted the attribute into the
       * 32-bit slot with the format's own numeric type (agx_nir_lower_vbo
       * emits f2f32/i2i32/u2u32), so narrowing by the declared base type
       * recovers the value exactly.
       */
      nir_alu_type base_type =
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));

      assert((base_type == nir_type_float || base_type == nir_type_int ||
              base_type == nir_type_uint) &&
             "narrow vertex input without a numeric type");

      val = nir_convert_to_bit_size(b, val, base_type, intr->def.bit_size);
   }

   nir_def_replace(&intr->def, val);
   return true;
}

bool
agx_nir_lower_vs_input_to_prolog(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_input_to_prolog,
                                     nir_metadata_control_flow, NULL);
}

static bool
lower_active_samples_to_register(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_active_samples_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id =
      nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);

   nir_def_replace(&intr->def, id);
   return true;
}

static bool
lower_tests_zs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool *value = data;
   if (intr->intrinsic != nir_intrinsic_load_shader_part_tests_zs_agx)
      return false;

   b->cursor = nir_instr_remove(&intr->instr);
   nir_def_rewrite_uses(&intr->def, nir_imm_intN_t(b, *value ? 0xFF : 0, 16));
   return true;
}

static bool
lower_tests_zs(nir_shader *s, bool value)
{
   if (!s->info.fs.uses_discard)
      return false;

   return nir_shader_intrinsics_pass(s, lower_tests_zs_intr,
                                     nir_metadata_control_flow, &value);
}

/* A shader part that does not own Z/S tests only kills its targeted samples.
 * Its generated LIVE complement is disjoint from TARGET, so canonicalize
 * LIVE to zero before source provenance is lost during later lowering. */
static bool
lower_sample_mask_kill_only(nir_builder *b, nir_intrinsic_instr *intr,
                            UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_sample_mask_agx)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[1],
                   nir_imm_intN_t(b, 0, intr->src[1].ssa->bit_size));
   nir_intrinsic_set_flags(intr, nir_intrinsic_flags(intr) &
                                    ~AGX_SAMPLE_MASK_FORCE_TESTS);
   return true;
}

static inline bool
blend_uses_2src(struct agx_blend_rt_key rt)
{
   assert(rt.advanced_blend == false);
   const struct agx_blend_standard blend = agx_unpack_blend_standard(rt.mode);

   enum pipe_blendfactor factors[] = {
      blend.rgb_src_factor,
      blend.rgb_dst_factor,
      blend.alpha_src_factor,
      blend.alpha_dst_factor,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(factors); ++i) {
      switch (factors[i]) {
      case PIPE_BLENDFACTOR_SRC1_COLOR:
      case PIPE_BLENDFACTOR_SRC1_ALPHA:
      case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
      case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
         return true;
      default:
         break;
      }
   }

   return false;
}

static void
copy_colour(nir_builder *b, const struct agx_fs_epilog_key *key,
            unsigned out_rt, unsigned in_loc, bool dual_src)
{
   unsigned size = (key->link.size_32 & BITFIELD_BIT(in_loc)) ? 32 : 16;

   struct agx_g17p_colour_layout layout;
   agx_g17p_colour_layout_init(&layout, key->link.loc_written,
                               key->link.size_32, key->link.colour_comps,
                               key->link.packed_colour);

   /* Packed colours hold only the components the main fragment exported.
    * Everything past them is undefined in the API too, so read what is there
    * and leave the rest undefined rather than reading the next location's
    * registers -- a location with no components of its own shares its base
    * with the next one. The ABI layout keeps all four components and is
    * unchanged. */
   const unsigned nr = layout.comps[in_loc];
   nir_def *value = NULL;

   if (nr > 0) {
      value = nir_load_exported_agx(
         b, nr, size, .base = agx_g17p_sample_colour_base(&layout, 0, in_loc));
   }

   if (nr < 4) {
      nir_def *comps[4];

      for (unsigned c = 0; c < 4; ++c)
         comps[c] = c < nr ? nir_channel(b, value, c) : nir_undef(b, 1, size);

      value = nir_vec(b, comps, 4);
   }

   if (key->link.loc0_w_1 && in_loc == 0) {
      value =
         nir_vector_insert_imm(b, value, nir_imm_floatN_t(b, 1.0, size), 3);
   }

   if (key->smooth_line_alpha && in_loc == 0 && !dual_src) {
      nir_def *alpha = nir_fmul_imm(b, nir_channel(b, value, 3), 0.5);
      value = nir_vector_insert_imm(b, value, alpha, 3);
   }

   nir_store_output(b, value, nir_imm_int(b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0 + out_rt,
                    .io_semantics.dual_source_blend_index = dual_src,
                    .src_type = nir_type_float | size);
}

/* Blend in the API format, then restore the wider physical store shape.
 * Padding is never observable through a public view or image transfer. */
static bool
pad_blended_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_fs_epilog_key *key = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0 || sem.location > FRAG_RESULT_DATA7)
      return false;

   unsigned rt = sem.location - FRAG_RESULT_DATA0;
   if (key->blend_formats[rt] == PIPE_FORMAT_NONE &&
       key->scaled_formats[rt] == PIPE_FORMAT_NONE)
      return false;

   unsigned old_comps = intr->num_components;
   unsigned comps = util_format_get_nr_components(key->rt_formats[rt]);
   if (old_comps >= comps)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_pad_vector(b, intr->src[0].ssa, comps));
   intr->num_components = comps;
   /* nir_lower_blend trims write_mask to the API component count; widen it
    * back to the physical store width when all API channels are written so
    * padded 3-channel RGB targets emit full 4-channel tile stores. */
   if (nir_intrinsic_write_mask(intr) == BITFIELD_MASK(old_comps))
      nir_intrinsic_set_write_mask(intr, BITFIELD_MASK(comps));
   return true;
}

/* Scaled Vulkan attachments have floating-point shader semantics and integer
 * physical storage. Convert after blending and before tilebuffer lowering. */
static bool
convert_scaled_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_fs_epilog_key *key = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0 || sem.location > FRAG_RESULT_DATA7)
      return false;

   const unsigned rt = sem.location - FRAG_RESULT_DATA0;
   const enum pipe_format format = key->scaled_formats[rt];
   if (format == PIPE_FORMAT_NONE)
      return false;

   const struct util_format_description *desc =
      util_format_description(format);
   const bool is_signed = desc->channel[0].type == UTIL_FORMAT_TYPE_SIGNED;
   unsigned component_bits[4];
   for (unsigned c = 0; c < intr->num_components; ++c) {
      /* Meta fragment shaders may carry a fourth value into a three-component
       * attachment. Constant format swizzles need no special range, so retain
       * the format's uniform channel width for that otherwise-unobservable
       * lane. Packed formats map all four logical components to real channels. */
      const unsigned channel = desc->swizzle[c] < PIPE_SWIZZLE_0
                                  ? desc->swizzle[c]
                                  : 0;
      if (desc->channel[channel].normalized ||
          desc->channel[channel].type != desc->channel[0].type)
         return false;

      component_bits[c] = desc->channel[channel].size;
      if (component_bits[c] == 0 || component_bits[c] >= 32)
         return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *upper_components[4];
   nir_def *lower_components[4];
   for (unsigned c = 0; c < intr->num_components; ++c) {
      const unsigned bits = component_bits[c];
      nir_def *limit = nir_imm_float(b, 1u << bits);
      nir_def *signed_limit = nir_fmul_imm(b, limit, 0.5);
      upper_components[c] = nir_fadd_imm(
         b, is_signed ? signed_limit : limit, -1);
      lower_components[c] =
         is_signed ? nir_fneg(b, signed_limit) : nir_imm_float(b, 0);
   }

   nir_def *upper = nir_vec(b, upper_components, intr->num_components);
   nir_def *lower = nir_vec(b, lower_components, intr->num_components);
   nir_def *src = intr->src[0].ssa;
   if (src->bit_size != 32)
      src = nir_f2f32(b, src);
   nir_def *rounded = nir_fround_even(b, src);
   nir_def *clamped = nir_fmin(b, nir_fmax(b, rounded, lower), upper);
   nir_src_rewrite(&intr->src[0],
                   is_signed ? nir_f2i32(b, clamped)
                             : nir_f2u32(b, clamped));
   nir_intrinsic_set_src_type(intr, is_signed ? nir_type_int32
                                               : nir_type_uint32);
   return true;
}

static bool
hoist_ssa_src_cb(nir_src *src, void *state)
{
   nir_instr *target = state;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->block != target->block || instr->pass_flags)
      return true;

   instr->pass_flags = 1;
   nir_foreach_src(instr, hoist_ssa_src_cb, target);
   nir_instr_move(nir_before_instr(target), instr);
   return true;
}

static void
hoist_ssa_before(nir_def *def, nir_instr *target)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != target->block || instr->pass_flags)
      return;

   instr->pass_flags = 1;
   nir_foreach_src(instr, hoist_ssa_src_cb, target);
   nir_instr_move(nir_before_instr(target), instr);
}

static void
disable_blend(nir_lower_blend_rt *rt)
{
   rt->advanced_blend = false;
   rt->rgb = rt->alpha = (nir_lower_blend_channel){
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };
}

static void
agx_nir_fs_epilog_native(nir_builder *b, const void *key_,
                         struct agx_fs_epilog_result *res)
{
   const struct agx_fs_epilog_key *key = key_;
   if (res)
      *res = (struct agx_fs_epilog_result){0};
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   b->shader->info.name = "FS epilog";

   struct agx_tilebuffer_layout tib = agx_fs_epilog_tilebuffer_layout(key);

   /* Native1130 (run 1139): Apple's fragments for a G18 mixed-format tile
    * neither load nor store a target whose write mask selects none of its
    * channels -- 39 such targets in 16 of the 39 workloads; the fragment of
    * the one whose four targets are all masked is the 512 entry and its final
    * release alone, which is what an empty epilog emits. The tile keeps the
    * background's value. (A packed R11G11B10F target with an alpha-only mask
    * still reaches lower_tilebuffer with a nonzero mask and keeps its
    * read-modify-write, as Apple's does.) */
   const bool preserve_zero_mask =
      key->preserve_zero_mask && !key->g18_native_mixed;

   unsigned rt_order[AGX_MAX_RENDER_TARGETS];
   for (unsigned rt = 0; rt < ARRAY_SIZE(rt_order); ++rt)
      rt_order[rt] = rt;

   if (key->native_spills && agx_tilebuffer_spills(&tib)) {
      /* Spill stores introduce conditional image accesses. Emit those first,
       * then the resident attachments, so every sample finishes its tile
       * stores in one block. These outputs address distinct attachments;
       * sorting before blend lowering keeps each destination load with its
       * own store and does not move accesses across sample iterations.
       *
       * G18's grounded multisample protocol loads resident partitions in
       * ascending order, so only Gen9 sorts resident targets descending. */
      const bool gen9_desc = key->native_spill_generation != 10;
      for (unsigned i = 0; i < ARRAY_SIZE(rt_order); ++i) {
         for (unsigned j = i + 1; j < ARRAY_SIZE(rt_order); ++j) {
            unsigned a = rt_order[i], c = rt_order[j];
            if ((!tib.spilled[a] && tib.spilled[c]) ||
                (!tib.spilled[a] && !tib.spilled[c] &&
                 (gen9_desc
                     ? agx_tilebuffer_offset_B(&tib, a) <
                          agx_tilebuffer_offset_B(&tib, c)
                     : agx_tilebuffer_offset_B(&tib, a) >
                          agx_tilebuffer_offset_B(&tib, c))))
               SWAP(rt_order[i], rt_order[j]);
         }
      }
   }

   /* Import masks before the colour stores: alpha-to-coverage is inserted
    * before those stores and must be dominated by the imported write mask. */
   nir_def *sample_id = NULL, *write_samples = NULL;
   if (key->link.sample_shading) {
      sample_id =
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_SAMPLE_MASK);
   }

   if (key->link.sample_mask_after_force_early) {
      write_samples =
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_WRITE_SAMPLES);
   }

   if (key->viewport_cuts) {
      nir_def *inside = nir_ixor(
         b, samples_outside_viewports(b, key->viewport_cuts,
                                      key->viewport_cut_root_B),
         nir_imm_intN_t(b, 0xff, 16));
      write_samples =
         write_samples ? nir_iand(b, write_samples, inside) : inside;
   }

   if (key->defer_api_sample_mask) {
      nir_def *api_mask = nir_imm_intN_t(b, key->api_sample_mask, 16);
      write_samples = write_samples ? nir_iand(b, write_samples, api_mask)
                                    : api_mask;
   }

   /* With targets in memory, a multisampled epilog loads and stores every
    * target in the tile (agx_nir_lower_tilebuffer()). One that the shader does
    * not write takes its turn in rt_order, as with its write off. Behind the
    * others its loads break the order that the compiler needs in each sample.
    */
   uint8_t unwritten_rt = 0;
   const bool stores_every_target =
      preserve_zero_mask && key->native_spills && key->nr_samples > 1 &&
      agx_tilebuffer_spills(&tib);
   if (stores_every_target) {
      for (unsigned rt = 0; rt < ARRAY_SIZE(key->remap); ++rt) {
         const int location = key->remap[rt];
         if (key->rt_formats[rt] != PIPE_FORMAT_NONE && !tib.spilled[rt] &&
             (location < 0 ||
              !(key->link.loc_written & BITFIELD_BIT(location))) &&
             agx_fs_epilog_clear_fill_for_rt(key, rt) ==
                AGX_EPILOG_CLEAR_FILL_NONE)
            unwritten_rt |= BITFIELD_BIT(rt);
      }
      unwritten_rt &= ~key->preserve_rt;
   }
   const uint8_t preserve_rt = key->preserve_rt | unwritten_rt;

   /* First, construct a passthrough shader reading each colour and outputting
    * the value.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(key->remap); ++i) {
      unsigned rt = rt_order[i];
      int location = key->remap[rt];

      const bool written =
         location >= 0 && (key->link.loc_written & BITFIELD_BIT(location));

      /* A write-disabled attachment stores its own tile value back; blending
       * cannot express this for pure-integer formats (nir_lower_blend skips
       * them: dynamic_rendering.*.local_read.interaction_with_color_write_
       * enable on r32_uint).
       *
       * With preserve_zero_mask it goes the way of an empty write mask below:
       * the tile is read right before that store, behind the coverage updates
       * and the depth/stencil write, and alpha-to-coverage still sees the
       * shader's alpha. A colour that the shader does not write is undefined;
       * take an opaque one, or for an unwritten_rt one without an alpha, which
       * alpha-to-coverage leaves out as it does without an output. */
      if ((preserve_rt & BITFIELD_BIT(rt)) &&
          key->rt_formats[rt] != PIPE_FORMAT_NONE) {
         if (preserve_zero_mask && written) {
            copy_colour(b, key, rt, location, false);
            continue;
         } else if (preserve_zero_mask) {
            nir_def *colour = unwritten_rt & BITFIELD_BIT(rt)
                                 ? nir_imm_zero(b, 3, 32)
                                 : nir_imm_vec4(b, 0, 0, 0, 1);
            nir_store_output(b, colour, nir_imm_int(b, 0),
                             .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                             .src_type = nir_type_float32);
            continue;
         }

         nir_io_semantics sem = {
            .location = FRAG_RESULT_DATA0 + rt,
            .num_slots = 1,
            .fb_fetch_output = true,
         };
         b->shader->info.outputs_read |= BITFIELD64_BIT(sem.location);
         b->shader->info.fs.uses_fbfetch_output = true;
         nir_def *dst = nir_load_output(b, 4, 32, nir_imm_int(b, 0),
                                        .dest_type = nir_type_float32,
                                        .io_semantics = sem);
         nir_store_output(b, dst, nir_imm_int(b, 0),
                          .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                          .src_type = nir_type_float32);
         continue;
      }

      /* Constant clear-fill for an unwritten LOAD_OP_CLEAR attachment so every
       * bound attachment is written and the draw can stay OPAQUE/PUNCH_THROUGH
       * for ISP hidden-surface removal even across hardware partial renders. */
      const enum agx_epilog_clear_fill cf =
         agx_fs_epilog_clear_fill_for_rt(key, rt);
      if (cf != AGX_EPILOG_CLEAR_FILL_NONE &&
          key->rt_formats[rt] != PIPE_FORMAT_NONE) {
         const enum pipe_format fmt = key->rt_formats[rt];
         nir_def *val;
         if (util_format_is_pure_integer(fmt)) {
            const uint32_t c0 = cf == AGX_EPILOG_CLEAR_FILL_WHITE ? 1u : 0u;
            const uint32_t ca = cf == AGX_EPILOG_CLEAR_FILL_ZERO ? 0u : 1u;
            val = nir_imm_ivec4(b, c0, c0, c0, ca);
         } else {
            const float c0 = cf == AGX_EPILOG_CLEAR_FILL_WHITE ? 1.0f : 0.0f;
            const float ca = cf == AGX_EPILOG_CLEAR_FILL_ZERO ? 0.0f : 1.0f;
            val = nir_imm_vec4(b, c0, c0, c0, ca);
         }
         const nir_alu_type src_type =
            util_format_is_pure_sint(fmt)   ? nir_type_int32
            : util_format_is_pure_uint(fmt) ? nir_type_uint32
                                            : nir_type_float32;
         nir_store_output(b, val, nir_imm_int(b, 0),
                          .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                          .src_type = src_type);
         continue;
      }

      /* Negative remaps indicate the attachment isn't written. */
      if (written) {
         copy_colour(b, key, rt, location, false);

         /* If this render target uses dual source blending, also copy the dual
          * source colour. While the copy_colour above is needed even for
          * missing attachments to handle alpha-to-coverage, this copy is only
          * for blending so should be suppressed for missing attachments or
          * dead/masked-out blend state to keep the assert from blowing up on
          * OpenGL and avoid dead exports.
          */
         if (key->rt_formats[rt] != PIPE_FORMAT_NONE) {
            const struct agx_blend_rt_key canon = agx_canonicalize_blend_rt(
               agx_fs_epilog_api_format(key, rt), key->blend.rt[rt],
               key->blend.logicop_enable);
            if (!canon.advanced_blend && blend_uses_2src(canon)) {
               assert(location == 0);
               copy_colour(b, key, rt, 1, true);
            }
         }
      }
   }

   /* Now lower the resulting program using the key */
   if (key->force_small_tile)
      tib.tile_size = 16 * 16;

   bool force_translucent = false;
   bool non_unwritten_translucent = false;
   nir_lower_blend_options opts = {
      .scalar_blend_const = true,
      .logicop_enable = key->blend.logicop_enable,
      .logicop_func = key->blend.logicop_func,
   };

   /* The logic op NO_OP leaves a target alone, unless its format is float or
    * sRGB, to which logic ops do not apply. nir_lower_blend deletes the store
    * for it. Where every target has to be stored in its turn, take NO_OP as an
    * empty write mask instead, and no blending.
    */
   const bool no_op_as_mask = stores_every_target && opts.logicop_enable &&
                              opts.logicop_func == PIPE_LOGICOP_NOOP;
   if (no_op_as_mask)
      opts.logicop_enable = false;

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");

   bool any_logicop_target = false;
   for (unsigned i = 0; i < 8; ++i) {
      const enum pipe_format api_fmt = agx_fs_epilog_api_format(key, i);
      const enum pipe_format blend_fmt =
         key->blend_formats[i] != PIPE_FORMAT_NONE ? key->blend_formats[i]
                                                   : key->rt_formats[i];
      if (key->rt_formats[i] != PIPE_FORMAT_NONE &&
          agx_format_supports_logicop(blend_fmt))
         any_logicop_target = true;

      if (agx_fs_epilog_clear_fill_for_rt(key, i) !=
          AGX_EPILOG_CLEAR_FILL_NONE) {
         opts.rt[i] = (nir_lower_blend_rt){
            .format = key->rt_formats[i],
            .rgb.src_factor = PIPE_BLENDFACTOR_ONE,
            .rgb.dst_factor = PIPE_BLENDFACTOR_ZERO,
            .rgb.func = PIPE_BLEND_ADD,
            .alpha.src_factor = PIPE_BLENDFACTOR_ONE,
            .alpha.dst_factor = PIPE_BLENDFACTOR_ZERO,
            .alpha.func = PIPE_BLEND_ADD,
            .colormask = (uint8_t)BITFIELD_MASK(4),
         };
      } else {
         const struct agx_blend_rt_key canon = agx_canonicalize_blend_rt(
            api_fmt, key->blend.rt[i], key->blend.logicop_enable);
         if (canon.advanced_blend) {
            const struct agx_blend_advanced blend =
               agx_unpack_blend_advanced(canon.mode);

            opts.rt[i] = (nir_lower_blend_rt){
               .format = blend_fmt,
               .advanced_blend = true,
               .colormask = canon.colormask,
               .blend_mode = blend.op,
               .src_premultiplied = blend.src_premultiplied,
               .dst_premultiplied = blend.dst_premultiplied,
               .clamp_results = blend.clamp_results,
               .overlap = blend.overlap,
            };
         } else {
            const struct agx_blend_standard blend =
               agx_unpack_blend_standard(canon.mode);

            opts.rt[i] = (nir_lower_blend_rt){
               .format = blend_fmt,

               .rgb.src_factor = blend.rgb_src_factor,
               .rgb.dst_factor = blend.rgb_dst_factor,
               .rgb.func = blend.rgb_func,

               .alpha.src_factor = blend.alpha_src_factor,
               .alpha.dst_factor = blend.alpha_dst_factor,
               .alpha.func = blend.alpha_func,

               .dst_term_first = key->blend_dst_first,
               .colormask = canon.colormask,
            };
         }
      }

      /* Blending would only read an unwritten or preserved target once more,
       * and split the depth/stencil write into one for each sample. */
      if (no_op_as_mask || (unwritten_rt & BITFIELD_BIT(i)) ||
          (preserve_zero_mask && (preserve_rt & BITFIELD_BIT(i))))
         disable_blend(&opts.rt[i]);
   }

   /* COPY is a passthrough on all formats, and logic ops do not apply to
    * float/sRGB formats (while blending has already been disabled above). */
   if (opts.logicop_enable &&
       (opts.logicop_func == PIPE_LOGICOP_COPY || !any_logicop_target))
      opts.logicop_enable = false;

   /* It's more efficient to use masked stores (with
    * agx_nir_lower_tilebuffer) than to emulate colour masking with
    * nir_lower_blend. Not where multisampled tile accesses move whole
    * samples (ms_whole_sample, at 2x/4x): a mask that leaves some of the
    * format's channels unwritten there reads, merges and stores each sample
    * whole, as blending does. A mask of every channel the format has is a
    * full one. Alpha-to-coverage keeps the masked store: its epilog computes
    * the coverage, which the merge's per-sample stores cannot take as their
    * mask.
    */
   uint8_t colormasks[8] = {0};
   bool writes_colour = false;
   const bool g18_ms = key->ms_whole_sample && key->nr_samples > 1 &&
                       !key->blend.alpha_to_coverage;

   for (unsigned i = 0; i < 8; ++i) {
      if (key->rt_formats[i] == PIPE_FORMAT_NONE)
         continue;

      const enum pipe_format api_fmt = agx_fs_epilog_api_format(key, i);
      const unsigned exist_mask =
         util_format_colormask(util_format_description(api_fmt));
      const uint8_t eff_mask = key->blend.rt[i].colormask & exist_mask;
      if (agx_fs_epilog_clear_fill_for_rt(key, i) !=
          AGX_EPILOG_CLEAR_FILL_NONE) {
         colormasks[i] = (uint8_t)BITFIELD_MASK(4);
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
      } else if (eff_mask == 0 ||
                 (preserve_zero_mask && (preserve_rt & BITFIELD_BIT(i))) ||
                 (no_op_as_mask && agx_format_supports_logicop(opts.rt[i].format))) {
         /* Writing nothing needs no masked store, so this costs nothing even
          * where the tilebuffer cannot mask -- and it must go this way. Left
          * to nir_lower_blend, a mask of zero deletes the store outright, and
          * a covered fragment that stores nothing loses the tile it was drawn
          * over: agx_nir_lower_tilebuffer preserves the destination instead.
          */
         colormasks[i] = 0;
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
         disable_blend(&opts.rt[i]);
      } else if (eff_mask == exist_mask) {
         /* Every channel present in the API format is written: mark full so
          * nir_lower_blend never emits a dead destination load on packed or
          * sub-4-channel formats (e.g. R11G11B10F with RGB mask 0x7). */
         colormasks[i] = (uint8_t)BITFIELD_MASK(4);
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
      } else if (!g18_ms && agx_tilebuffer_supports_mask(&tib, i)) {
         colormasks[i] = eff_mask;
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
      } else {
         colormasks[i] = (uint8_t)BITFIELD_MASK(4);
         opts.rt[i].colormask = eff_mask;
      }

      /* If not all bound RTs are fully written to, we need to force
       * translucent pass type. agx_nir_lower_tilebuffer will take
       * care of this for its own colormasks input.
       */
      if ((opts.rt[i].colormask & exist_mask) != exist_mask) {
         force_translucent = true;
         non_unwritten_translucent = true;
      }
      const bool no_op = opts.logicop_enable &&
                         opts.logicop_func == PIPE_LOGICOP_NOOP &&
                         agx_format_supports_logicop(opts.rt[i].format);
      writes_colour |= !no_op && (colormasks[i] & exist_mask);
   }

   /* If a multisampled draw writes no target, take that as empty write masks
    * for all of them. Blending and logic ops would only read the targets, and
    * an epilog that reads one goes sample by sample.
    */
   if (!writes_colour && key->nr_samples > 1) {
      opts.logicop_enable = false;
      for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
         colormasks[i] = 0;
         opts.rt[i].colormask = (uint8_t)BITFIELD_MASK(4);
         disable_blend(&opts.rt[i]);
      }
   }

   /* Alpha-to-coverage must be lowered before alpha-to-one */
   const bool discards_before_a2c = b->shader->info.fs.uses_discard;
   if (key->blend.alpha_to_coverage && !key->a2c_in_main)
      NIR_PASS(_, b->shader, nir_lower_alpha_to_coverage, false,
               NULL);

   /* Native late SampleMask writes cross the main/epilog split in a register.
    * Combine them with alpha coverage before the one test-triggering update,
    * as Apple's G17P sample-mask + alpha-coverage fragment does. Applying the
    * mask only to the tile store would still update depth for killed samples.
    * Early-tested shaders must not run the tests again.
    *
    * At two and four samples the G17P depth/stencil write names the surviving
    * samples in its own per-sample coverage words, so it already excludes the
    * killed ones and needs no coverage update of its own. Issuing one anyway
    * makes the hardware run the depth/stencil test on each surviving sample
    * twice -- measured as four INCREMENT_AND_WRAP steps where the API asked
    * for two, on renderpasses.*.multisample.d32_sfloat_s8_uint.samples_4. At
    * one sample the write's word has no mask field at all, so there the kill
    * is the only thing that can hold the test back, as
    * fragment_operations.early_fragment.discard_no_early_fragment_tests_stencil
    * depends on.
    *
    * A deferred epilog is cloned per sample after this point, and coalesces
    * its kills itself (agx_nir_hoist_g17p_zs_writes). On AGX3B the coalesced
    * kill still removes only some of the pixel's samples, and so tests the
    * others at the interpolated depth before their depth is written. If the
    * main shader exported its sample mask, each sample's depth/stencil word
    * and colour stores leave out what the mask does: no kill there either.
    * With only an API sample mask, the deferred shape stays as it is. */
   const bool agx3b_sample_mask = key->g17p_tile_formats &&
                                  !key->m5_coverage &&
                                  key->link.sample_mask_after_force_early;
   const bool zs_carries_write_samples =
      (key->link.write_z || key->link.write_s) && key->nr_samples > 1 &&
      (!key->defer_monolithic_msaa || agx3b_sample_mask);

   /* When the main shader or prolog already ran depth/stencil tests, a
    * multisampled epilog must not emit a hardware sample_mask kill: on AGX3B,
    * any partial-kill MOVMSK re-runs the depth/stencil tests on every surviving
    * sample against the already-written depth/stencil buffer, rejecting
    * surviving samples under strict compares (e.g. LESS) and double-stepping
    * stencil ops. Fold alpha-to-coverage into write_samples and mask colour
    * stores directly (intersected with live SR39 coverage in tile/spill
    * lowering). Single-sample epilogs keep the kill because 1x LSTCOL has no
    * register sample mask operand and 1x has no partial-survival case. */
   const bool manual_msaa_mask =
      key->link.already_ran_zs && key->nr_samples > 1 &&
      !(key->link.write_z || key->link.write_s);

   /* An M5 epilog that writes depth or stencil at pixel rate takes alpha
    * coverage into write_samples as well. Its depth words name the samples to
    * write, and need no separate kill: a MOVMSK ahead of them would be a second
    * coverage update. But a sample that they leave out stays alive. The colour
    * stores need the same mask, or they write that sample too: seen on an M5
    * Pro, with colour stores left unmasked as the native G17G compiler has them
    * in these fragments. Sample-rate epilogs keep the kill: they are lowered
    * per sample below. */
   const bool m5_zs_mask = key->m5_coverage && zs_carries_write_samples &&
                           !key->link.sample_shading;

   /* A pixel-rate AGX3B memory writer passes its mask and depth to the
    * epilog. A partial alpha kill tests the surviving samples before the
    * depth write tests them again, so LESS loses them. Intersect alpha with
    * the exported mask for both depth and colour. The deferred epilog will
    * be unrolled per sample and handles its own coverage updates. */
   const bool agx3b_zs_mask = agx3b_sample_mask && zs_carries_write_samples &&
                              !key->link.sample_shading &&
                              !key->defer_monolithic_msaa;

   /* A single-sample epilog that spills an attachment emits spilled stores
    * ahead of RT0's store_output (rt_order above), while
    * nir_lower_alpha_to_coverage inserts its demote_samples right before
    * RT0's store_output. Fold 1x alpha-to-coverage into write_samples before
    * first_store so both the spilled store_memory() predicates and the 1x
    * hardware kill emitted below execute ahead of every store. */
   const bool spill_1x_a2c =
      key->nr_samples == 1 && agx_tilebuffer_spills(&tib);

   if ((manual_msaa_mask || m5_zs_mask || agx3b_zs_mask || spill_1x_a2c) &&
       key->blend.alpha_to_coverage && !key->a2c_in_main) {
      nir_block *start = nir_start_block(b->impl);
      nir_instr *first_store = NULL;
      nir_foreach_instr(instr, start) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_output) {
            first_store = instr;
            break;
         }
      }
      bool before_first = true;
      nir_foreach_instr(instr, start) {
         if (instr == first_store)
            before_first = false;
         instr->pass_flags = before_first ? 1 : 0;
      }

      nir_foreach_block(block, b->impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_demote_samples)
               continue;
            nir_instr *anchor =
               (first_store && block == start && !instr->pass_flags)
                  ? first_store
                  : instr;
            if (anchor == first_store)
               hoist_ssa_before(intr->src[0].ssa, first_store);
            nir_builder mask_b = nir_builder_at(nir_before_instr(anchor));
            nir_def *covered =
               nir_u2u16(&mask_b, nir_inot(&mask_b, intr->src[0].ssa));
            write_samples = write_samples
               ? nir_iand(&mask_b, write_samples, covered) : covered;
            if (key->defer_api_sample_mask) {
               /* Keep the constant API sample mask at the outermost iand so
                * per-sample unrolling folds (write_samples & (1 << s)) to 0
                * for excluded samples and drops their tile stores (#4018). */
               write_samples = nir_iand_imm(&mask_b, write_samples,
                                            key->api_sample_mask);
            }
            nir_instr_remove(instr);
         }
      }
      b->shader->info.fs.uses_discard = discards_before_a2c;
   }

   /* already_ran_zs says the main shader has already triggered the
    * depth/stencil tests, so the epilog must not trigger them again.  At one
    * sample, a forced-early shader runs the tests at its start with only the
    * API mask (hk_g17p_apply_api_mask_to_force_early) and exports the coverage
    * its discards and SampleMask writes produced in FOUT_WRITE_SAMPLES for us;
    * 1x LSTCOL carries no sample mask operand, so single-sample epilogs still
    * kill via demote_samples (lowered to kill-only sample_mask_agx below).
    * Multisampled already_ran_zs epilogs skip the kill above (manual_msaa_mask)
    * and apply write_samples directly to their colour stores instead. */
   bool single_sample_coverage_applied = false;
   if (write_samples && manual_msaa_mask) {
      /* Even with zero colour targets or colour write disabled, keep the draw
       * ordered so HSR cannot drop pixels behind killed samples. */
      force_translucent = true;
      non_unwritten_translucent = true;
   } else if (write_samples) {
      bool kills = false;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_demote_samples)
               continue;
            nir_builder mask_b = nir_builder_at(nir_before_instr(instr));
            nir_def *killed = nir_ixor(
               &mask_b, write_samples, nir_imm_intN_t(&mask_b, ALL_SAMPLES, 16));
            killed = nir_u2uN(&mask_b, killed, intr->src[0].ssa->bit_size);
            nir_src_rewrite(&intr->src[0],
                            nir_ior(&mask_b, intr->src[0].ssa, killed));
            kills = true;
         }
      }
      if (!kills && !zs_carries_write_samples) {
         nir_instr *imported = nir_def_instr(write_samples);
         nir_builder mask_b = nir_builder_at(nir_after_instr(imported));

         /* Two builders sharing one insertion point emit in reverse order.
          * `b` is parked on the imported mask itself whenever no colour was
          * copied, so without carrying it past the kill everything `b`
          * appends next -- the depth/stencil write below among it -- is
          * threaded in *ahead* of the kill, and a coverage update after the
          * write that triggered the tests is far too late. */
         const bool b_shares_cursor = b->cursor.option == nir_cursor_after_instr &&
                                      b->cursor.instr == imported;

         nir_demote_samples(&mask_b,
                            nir_ixor(&mask_b, write_samples,
                                      nir_imm_intN_t(&mask_b, ALL_SAMPLES, 16)));
         if (b_shares_cursor)
            b->cursor = mask_b.cursor;

         kills = true;
      }

      if (kills) {
         b->shader->info.fs.uses_discard = true;
         single_sample_coverage_applied =
            (key->m5_coverage || key->native_epilog) && key->nr_samples == 1;
      }
   }

   /* Depth/stencil writes must be deferred until after all discards,
    * particularly alpha-to-coverage.
    */
   if (key->link.write_z || key->link.write_s) {
      nir_def *zs_samples = nir_imm_intN_t(b, 0xFF, 16);
      if (write_samples && !single_sample_coverage_applied) {
         /* M5's depth words read the live coverage themselves. Reading it here
          * as well would tie the write to the sample loop, and split it. */
         zs_samples = key->m5_coverage
                         ? write_samples
                         : nir_iand(b, write_samples,
                                    nir_load_active_samples_agx(b));
      }
      nir_def *depth =
         nir_load_exported_agx(b, 1, 32, .base = AGX_ABI_FOUT_Z);

      nir_store_zs_agx(
         b, zs_samples, depth,
         nir_load_exported_agx(b, 1, 16, .base = AGX_ABI_FOUT_S),
         .base = (key->link.write_z ? 1 : 0) | (key->link.write_s ? 2 : 0));

      if (key->link.write_z)
         b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);

      if (key->link.write_s)
         b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_STENCIL);
   }

   /* Alpha-to-one must be lowered before blending */
   if (key->blend.alpha_to_one)
      NIR_PASS(_, b->shader, nir_lower_alpha_to_one);

   if (key->d3d_clamp_float_rt)
      NIR_PASS(_, b->shader, agx_nir_widen_d3d_float_rt_blend_inputs, key,
               &opts);

   NIR_PASS(_, b->shader, nir_lower_blend, &opts);
   if (key->colour_unit_range)
      NIR_PASS(_, b->shader, agx_nir_drop_unit_range_source_clamps);
   nir_shader_intrinsics_pass(b->shader, convert_scaled_output,
                              nir_metadata_control_flow, (void *)key);
   nir_shader_intrinsics_pass(b->shader, pad_blended_output,
                              nir_metadata_control_flow, (void *)key);
   if (key->d3d_clamp_float_rt)
      NIR_PASS(_, b->shader, agx_nir_clamp_d3d_float_rt_outputs, key, &tib,
               true);

   /* A single-sample tile store already observes the kill above. Passing
    * the same dynamic mask to the store would require a per-sample MRT
    * transaction. Image spills still need their explicit predicate.
    */
   nir_def *store_samples =
      single_sample_coverage_applied && !agx_tilebuffer_spills(&tib)
         ? NULL : write_samples;
   if (write_samples && !store_samples) {
      /* A masked colour store still requires a translucent pass. */
      for (unsigned rt = 0; rt < ARRAY_SIZE(tib.logical_format); ++rt) {
         if (tib.logical_format[rt] != PIPE_FORMAT_NONE) {
            force_translucent = true;
            non_unwritten_translucent = true;
         }
      }
   }
   unsigned rt_spill = key->link.rt_spill_base;
   struct agx_tilebuffer_lower_info tib_info = {0};
   /* An epilog that runs once for each sample gets its own sample below. */
   const bool runs_per_pixel = key->sample_loop_mrt &&
                               !key->link.sample_shading &&
                               !key->defer_monolithic_msaa;
   NIR_PASS(_, b->shader, agx_nir_lower_tilebuffer_with_conversions_info, &tib,
            colormasks, &rt_spill, store_samples, &force_translucent,
            preserve_zero_mask, key->lower_srgb, key->lower_r11g11b10,
            key->ms_whole_sample, key->g17p_tile_formats, key->native_epilog,
            runs_per_pixel, &tib_info);
   if (single_sample_coverage_applied && agx_tilebuffer_spills(&tib)) {
      /* Resident 1x tile stores already observe the hardware kill above, so
       * keep their immediate whole-pixel sample mask while spilled image
       * stores retain their explicit write_samples predicate. */
      NIR_PASS(_, b->shader, agx_nir_lower_g17p_1x_tile_samples);
   }
   non_unwritten_translucent |= tib_info.translucent_other;
   const bool native_spills = key->native_spills && agx_tilebuffer_spills(&tib);
   const unsigned spill_generation = native_spills
      ? (key->native_spill_generation ? key->native_spill_generation : 9) : 0;
   if (native_spills) {
      NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lower_native_emrt_handle,
               nir_metadata_control_flow, (void *)key);
   }
   /* G17G's spilled attachments use its Gen10 descriptors; G18G's native eMRT
    * path uses Gen10 descriptors with G18G's private-table MSAA sideband. */
   const unsigned generation =
      native_spills
         ? (spill_generation == 10
               ? (10u | AGX_NIR_TEXTURE_GENERATION_G18G)
               : spill_generation)
         : (key->rt0_resident && agx_tilebuffer_spills(&tib)) ? 10 : 0;
   NIR_PASS(_, b->shader, agx_nir_lower_texture_for_generation, generation);
   NIR_PASS(_, b->shader, agx_nir_lower_multisampled_image_store_for_generation,
            generation);
   if (key->rt0_resident && generation == 10) {
      NIR_PASS(_, b->shader, agx_nir_rebind_spilled_rts);
      NIR_PASS(_, b->shader, nir_shader_intrinsics_pass,
               lower_gen10_texture_handle, nir_metadata_control_flow, NULL);
   }

   /* If the API shader runs once per sample, then the epilog runs once per
    * sample as well, so we need to lower our code to run for a single sample.
    *
    * If the API shader runs once per pixel, then the epilog runs once per
    * pixel. So we run through the monolithic MSAA lowering, which wraps the
    * epilog in the sample loop if needed. This localizes sample shading
    * to the epilog, when sample shading is not used but blending is.
    */
   if (key->link.sample_shading) {
      /* Lower the resulting discards. Done in agx_nir_lower_monolithic_msaa for
       * the pixel shaded path. Must be done before agx_nir_lower_to_per_sample
       * to avoid duplicating tests.
       */
      if (b->shader->info.fs.uses_discard) {
         if (key->m5_coverage)
            NIR_PASS(_, b->shader, agx_nir_lower_sample_mask_m5);
         else
            NIR_PASS(_, b->shader, agx_nir_lower_sample_mask);
      }

      NIR_PASS(_, b->shader, agx_nir_lower_to_per_sample);
      NIR_PASS(_, b->shader, agx_nir_lower_fs_active_samples_to_register);

      /* Ensure the sample ID is preserved in register. We do this late since it
       * has to go in the last block, and the above passes might add control
       * flow when lowering.
       */
      b->cursor = nir_after_impl(b->impl);
      nir_export_agx(b, sample_id, .base = AGX_ABI_FIN_SAMPLE_MASK);
   } else if (!key->defer_monolithic_msaa) {
      /* Zero-mask preservation can introduce tile loads after blend lowering.
       * Those loads must retain each sample's previous value. Pure stores can
       * broadcast the pixel-shaded colour to the live coverage mask without a
       * sample loop, and an epilog that keeps all targets by putting one
       * sample back has only that one. Preserve any sample-shading request
       * already set above. */
      bool preserve_only = false;
      if (key->sample_loop_mrt && !tib_info.keeps_one_sample) {
         bool reads_tile = false;
         nir_foreach_block(block, b->impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_local_pixel_agx)
                  reads_tile = true;
            }
         }
         /* An unwritten attachment that is stored at every sample needs its
          * own previous value at each. Broadcasting one loaded value would
          * overwrite the other samples. */
         preserve_only = reads_tile &&
                         !b->shader->info.fs.uses_sample_shading &&
                         !key->native_epilog;
         /* Alpha-to-coverage and the edges of a viewport update the coverage
          * once for the pixel, ahead of the samples: not every caller joins an
          * update for each. */
         preserve_only |=
            (key->blend.alpha_to_coverage || key->viewport_cuts) &&
            !key->native_spills && !key->native_epilog;
         b->shader->info.fs.uses_sample_shading |= reads_tile;
      }
      if (key->m5_coverage)
         NIR_PASS(_, b->shader, agx_nir_lower_monolithic_msaa_m5, key->nr_samples);
      else if (preserve_only)
         NIR_PASS(_, b->shader, agx_nir_lower_monolithic_msaa_preserve,
                  key->nr_samples);
      else
         NIR_PASS(_, b->shader, agx_nir_lower_monolithic_msaa, key->nr_samples);
   } else if (b->shader->info.fs.uses_discard) {
      /* G17P can keep a pixel-shaded multisample blend as one tile
       * load/store pair carrying the live coverage register. Lower the
       * alpha discard while the epilog's test intrinsics are still available;
       * doing it after this function leaves a newly introduced test query
       * past divergence analysis. */
      if (key->m5_coverage)
         NIR_PASS(_, b->shader, agx_nir_lower_sample_mask_m5);
      else
         NIR_PASS(_, b->shader, agx_nir_lower_sample_mask);
   }

   /* The sample loop also has the lookup of the samples outside in it. With
    * many viewports that costs too much for nir_opt_loop_unroll(). A loop would
    * then stay around the tile accesses and the depth/stencil write, where
    * agx_nir_hoist_g17p_zs_writes() cannot move the write. So always unroll it,
    * as happens without the lookup. Its copies are all the same and become one.
    */
   if (key->viewport_cuts) {
      foreach_list_typed(nir_cf_node, node, node, &b->impl->body) {
         if (node->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control == nir_loop_control_none)
            loop->control = nir_loop_control_unroll;
      }
   }

   /* M5 writes whole-pixel depth or stencil alone in one covered-sample
    * DEPTHF loop, as native G17G does. A sample-rate epilog writes its own
    * sample instead. A blended epilog's write qualifies once the MSAA
    * lowering has kept it ahead of the sample loop; one left inside that
    * loop does not run once and stays as it is. */
   if (key->m5_coverage && !key->link.sample_shading &&
       !key->defer_monolithic_msaa)
      NIR_PASS(_, b->shader, agx_nir_lower_m5_zs_sample_loop, key->nr_samples);

   if (native_spills) {
      /* The generated loop has exactly two or four iterations. G17P's MRT
       * transaction is specialized for those sample groups; do not let the
       * general cost heuristic leave a dynamic loop around the spill crawl. */
      foreach_list_typed(nir_cf_node, node, node, &b->impl->body) {
         if (node->type == nir_cf_node_loop)
            nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
      }
      NIR_PASS(_, b->shader, nir_opt_constant_folding);
      NIR_PASS(_, b->shader, agx_nir_lower_g17p_indexed_samplers, false);
      NIR_PASS(_, b->shader, nir_shader_intrinsics_pass, lower_native_emrt_uniforms,
               nir_metadata_control_flow, (void *)key);
   }

   /* Finally, lower uniforms according to our ABI */
   nir_shader_intrinsics_pass(b->shader, lower_non_monolithic_uniforms,
                              nir_metadata_control_flow, (void *)key);

   /* There is no shader part after the epilog, so we're always responsible for
    * running our own tests, unless the fragment shader forced early tests.
    */
   NIR_PASS(_, b->shader, lower_tests_zs, !key->link.already_ran_zs);
   if (key->link.already_ran_zs && b->shader->info.fs.uses_discard) {
      NIR_PASS(_, b->shader, nir_shader_intrinsics_pass,
               lower_sample_mask_kill_only, nir_metadata_control_flow, NULL);
      /* The main shader ran Z/S tests before this epilog kill (for instance a
       * forced-early shader with alpha-to-coverage and no main-shader discard).
       * Keep the draw ordered so HSR cannot drop pixels behind killed samples. */
      force_translucent = true;
      non_unwritten_translucent = true;
   }

   if (key->attachmentless_sidefx) {
      /* An attachmentless side-effecting draw with elided late Z/S feedback
       * still needs TRANSLUCENT pass type so ISP HSR never drops overlapping
       * fragments that write storage images or buffers. */
      force_translucent = true;
      non_unwritten_translucent = true;
   }

   non_unwritten_translucent |= b->shader->info.fs.uses_fbfetch_output;
   b->shader->info.io_lowered = true;
   b->shader->info.fs.uses_fbfetch_output |= force_translucent;
   b->shader->info.fs.uses_sample_shading = key->link.sample_shading;
   if (res) {
      res->translucent_only_for_unwritten_rts =
         force_translucent && tib_info.has_unwritten_rt &&
         !non_unwritten_translucent && tib_info.outputs_written != 0;
      res->color_rts_written = tib_info.outputs_written;
   }
   /* The epilog runs inside the interlock its main opened by waiting for
    * the read class alone (a framebuffer fetch); agx_compile.c seeds the
    * epilog's waited classes from this. */
   b->shader->info.fs.pixel_interlock_ordered =
      (key->main_pixel_held & 0xc) == 0x8;
}

void
agx_nir_fs_epilog_ex(nir_builder *b, const struct agx_fs_epilog_key *key,
                     struct agx_fs_epilog_result *res)
{
   if (res)
      *res = (struct agx_fs_epilog_result){0};
   if (!key->g17p_tile_formats && !key->native_epilog) {
      assert(!key->viewport_cuts && "AGX2 has them in the prolog");
      agx_nir_fs_epilog_agx2(b, key);
   } else {
      agx_nir_fs_epilog_native(b, key, res);
   }
}

void
agx_nir_fs_epilog(nir_builder *b, const void *key_)
{
   agx_nir_fs_epilog_ex(b, key_, NULL);
}

/*
 * AGX_G17P_UNIT_RANGE_BLEND.
 *
 * Honeykrisp's split epilog cannot see the main shader's values, so
 * nir_lower_blend clamps every UNORM blend source (four f32add.sat per RGBA8
 * pixel). The main shader proves that every colour output channel lies in
 * [0, 1] using exact IEEE-754 interval arithmetic enclosing RTNE, RTZ, FTZ,
 * and backend fmul+fadd -> ffma fusion; the epilog key carries the proof bit;
 * both native (AGX3) and legacy (AGX2) epilogs then drop fsat of the exported
 * colour.
 */
struct unit_interval {
   double lo;
   double hi;
   /* Unrounded product endpoints (equal to [lo, hi] everywhere except
    * fmul/fmulz and sign/abs transforms over them) so downstream fadd/fsub
    * soundly encloses backend fmul+fadd -> ffma fusion. Always satisfies
    * real_lo <= lo <= hi <= real_hi. */
   double real_lo;
   double real_hi;
};

static inline void
unit_interval_set_exact(struct unit_interval *out, double lo, double hi)
{
   out->lo = lo;
   out->hi = hi;
   out->real_lo = lo;
   out->real_hi = hi;
}

static inline bool
unit_interval_is_finite(const struct unit_interval *x)
{
   return isfinite(x->lo) && isfinite(x->hi) && isfinite(x->real_lo) &&
          isfinite(x->real_hi);
}

static inline void
unit_interval_abs(double lo, double hi, double *out_lo, double *out_hi)
{
   if (hi <= 0.0) {
      *out_lo = -hi;
      *out_hi = -lo;
   } else if (lo >= 0.0) {
      *out_lo = lo;
      *out_hi = hi;
   } else {
      *out_lo = 0.0;
      *out_hi = MAX2(-lo, hi);
   }
}

/* Error-free Knuth TwoSum: s + *err == x + y exactly for finite doubles. */
static inline double
unit_two_sum(double x, double y, double *err)
{
   const double s = x + y;
   const double v = s - x;
   *err = (x - (s - v)) + (y - v);
   return s;
}

/* Sound downward rounding to a `bs`-bit float (enclosing FTZ on subnormals). */
static double
unit_round_down_f(double x, unsigned bs)
{
   if (isnan(x))
      return -INFINITY;
   if (isinf(x))
      return x;

   if (bs == 32) {
      if (x >= 0.0 && x < (double)FLT_MIN)
         return 0.0;
      if (x > (double)FLT_MAX)
         return (double)FLT_MAX;
      if (x < -(double)FLT_MAX)
         return -INFINITY;
      float f = (float)x;
      if ((double)f > x)
         f = nextafterf(f, -INFINITY);
      if (f > 0.0f && f < FLT_MIN)
         return 0.0;
      return (double)f;
   }

   assert(bs == 16);
   const double fp16_min_normal = 0x1p-14;
   if (x >= 0.0 && x < fp16_min_normal)
      return 0.0;
   if (x > FP16_MAX_F)
      return FP16_MAX_F;
   if (x < -FP16_MAX_F)
      return -INFINITY;
   uint16_t h = _mesa_float_to_half((float)x);
   double hd = (double)_mesa_half_to_float(h);
   if (hd > x) {
      if ((h & 0x7fffu) == 0u)
         h = 0x8001u;
      else if (h & 0x8000u)
         h++;
      else
         h--;
      hd = (double)_mesa_half_to_float(h);
   }
   if (hd > 0.0 && hd < fp16_min_normal)
      return 0.0;
   return hd;
}

/* Sound upward rounding to a `bs`-bit float (enclosing FTZ on subnormals). */
static double
unit_round_up_f(double x, unsigned bs)
{
   if (isnan(x))
      return INFINITY;
   if (isinf(x))
      return x;

   if (bs == 32) {
      if (x < 0.0 && x > -(double)FLT_MIN)
         return 0.0;
      if (x > (double)FLT_MAX)
         return INFINITY;
      if (x < -(double)FLT_MAX)
         return -(double)FLT_MAX;
      float f = (float)x;
      if ((double)f < x)
         f = nextafterf(f, INFINITY);
      if (f < 0.0f && f > -FLT_MIN)
         return 0.0;
      return (double)f;
   }

   assert(bs == 16);
   const double fp16_min_normal = 0x1p-14;
   if (x < 0.0 && x > -fp16_min_normal)
      return 0.0;
   if (x > FP16_MAX_F)
      return INFINITY;
   if (x < -FP16_MAX_F)
      return -FP16_MAX_F;
   uint16_t h = _mesa_float_to_half((float)x);
   double hd = (double)_mesa_half_to_float(h);
   if (hd < x) {
      if ((h & 0x7fffu) == 0u)
         h = 0x0001u;
      else if (h & 0x8000u)
         h--;
      else
         h++;
      hd = (double)_mesa_half_to_float(h);
   }
   if (hd < 0.0 && hd > -fp16_min_normal)
      return 0.0;
   return hd;
}

/* Sound lower bound on hardware rounding (RTNE, RTZ, FTZ) of exact `s + err`. */
static double
unit_hw_round_lo(double s, double err, unsigned bs)
{
   if (isnan(s) || isnan(err))
      return -INFINITY;
   const double s_lo = err < 0.0 ? nextafter(s, -INFINITY) : s;
   if (isinf(s_lo))
      return s_lo;
   if (s_lo > 0.0)
      return unit_round_down_f(s_lo, bs);

   if (bs == 32) {
      if (s_lo < -(double)FLT_MAX)
         return -INFINITY;
      return (double)(float)s_lo;
   }

   assert(bs == 16);
   if (s_lo < -FP16_MAX_F)
      return -INFINITY;
   float f = (float)s_lo;
   if ((double)f == s_lo)
      return (double)_mesa_half_to_float(_mesa_float_to_half(f));
   return unit_round_down_f(s_lo, 16);
}

/* Sound upper bound on hardware rounding (RTNE, RTZ, FTZ) of exact `s + err`. */
static double
unit_hw_round_hi(double s, double err, unsigned bs)
{
   if (isnan(s) || isnan(err))
      return INFINITY;
   const double s_hi = err > 0.0 ? nextafter(s, INFINITY) : s;
   if (isinf(s_hi))
      return s_hi;
   if (s_hi < 0.0)
      return unit_round_up_f(s_hi, bs);

   if (bs == 32) {
      if (s_hi > (double)FLT_MAX)
         return INFINITY;
      return (double)(float)s_hi;
   }

   assert(bs == 16);
   if (s_hi > FP16_MAX_F)
      return INFINITY;
   float f = (float)s_hi;
   if ((double)f == s_hi)
      return (double)_mesa_half_to_float(_mesa_float_to_half(f));
   return unit_round_up_f(s_hi, 16);
}

static bool
unit_bound(nir_shader *s, struct hash_table *ht, nir_scalar v,
           struct unit_interval *out, unsigned depth)
{
   if (depth > 24)
      return false;

   v = nir_scalar_chase_movs(v);
   const unsigned bs = v.def->bit_size;
   if (bs != 16 && bs != 32)
      return false;

   if (nir_scalar_is_const(v)) {
      const double c = nir_scalar_as_float(v);
      if (!isfinite(c))
         return false;
      unit_interval_set_exact(out, unit_round_down_f(c, bs),
                              unit_round_up_f(c, bs));
      return true;
   }

   if (!nir_scalar_is_alu(v))
      return false;

   const nir_op op = nir_scalar_alu_op(v);
   switch (op) {
   case nir_op_fsat:
   case nir_op_b2f16:
   case nir_op_b2f32:
      unit_interval_set_exact(out, 0.0, 1.0);
      return true;

   case nir_op_u2f32:
   case nir_op_u2f16: {
      const uint32_t ub =
         nir_unsigned_upper_bound(s, ht, nir_scalar_chase_alu_src(v, 0));
      const double hi = unit_hw_round_hi((double)ub, 0.0, bs);
      if (!isfinite(hi))
         return false;
      unit_interval_set_exact(out, 0.0, hi);
      return true;
   }

   case nir_op_f2f32: {
      nir_scalar src = nir_scalar_chase_alu_src(v, 0);
      if (src.def->bit_size != 16 && src.def->bit_size != 32)
         return false;
      struct unit_interval a = {0};
      if (!unit_bound(s, ht, src, &a, depth + 1))
         return false;
      *out = a;
      return true;
   }

   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_scalar src = nir_scalar_chase_alu_src(v, 0);
      if (src.def->bit_size != 16 && src.def->bit_size != 32)
         return false;
      struct unit_interval a = {0};
      if (!unit_bound(s, ht, src, &a, depth + 1) ||
          !unit_interval_is_finite(&a))
         return false;
      const double lo = unit_hw_round_lo(a.lo, 0.0, 16);
      const double hi = unit_hw_round_hi(a.hi, 0.0, 16);
      if (!isfinite(lo) || !isfinite(hi))
         return false;
      unit_interval_set_exact(out, lo, hi);
      return true;
   }

   case nir_op_fneg: {
      struct unit_interval a = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1))
         return false;
      out->lo = -a.hi;
      out->hi = -a.lo;
      out->real_lo = -a.real_hi;
      out->real_hi = -a.real_lo;
      return true;
   }

   case nir_op_fabs: {
      struct unit_interval a = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1))
         return false;
      unit_interval_abs(a.lo, a.hi, &out->lo, &out->hi);
      unit_interval_abs(a.real_lo, a.real_hi, &out->real_lo, &out->real_hi);
      return true;
   }

   case nir_op_ffract: {
      struct unit_interval a = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1) ||
          !unit_interval_is_finite(&a))
         return false;
      unit_interval_set_exact(out, 0.0, 1.0);
      return true;
   }

   case nir_op_fadd:
   case nir_op_fsub: {
      struct unit_interval a = {0}, b = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1) ||
          !unit_bound(s, ht, nir_scalar_chase_alu_src(v, 1), &b, depth + 1) ||
          !unit_interval_is_finite(&a) || !unit_interval_is_finite(&b))
         return false;
      const double b_lo = op == nir_op_fsub ? -b.real_hi : b.real_lo;
      const double b_hi = op == nir_op_fsub ? -b.real_lo : b.real_hi;
      double err_lo = 0.0, err_hi = 0.0;
      const double s_lo = unit_two_sum(a.real_lo, b_lo, &err_lo);
      const double s_hi = unit_two_sum(a.real_hi, b_hi, &err_hi);
      const double lo = unit_hw_round_lo(s_lo, err_lo, bs);
      const double hi = unit_hw_round_hi(s_hi, err_hi, bs);
      if (!isfinite(lo) || !isfinite(hi))
         return false;
      unit_interval_set_exact(out, lo, hi);
      return true;
   }

   case nir_op_fmul:
   case nir_op_fmulz:
   case nir_op_ffma:
   case nir_op_ffmaz: {
      struct unit_interval a = {0}, b = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1) ||
          !unit_bound(s, ht, nir_scalar_chase_alu_src(v, 1), &b, depth + 1) ||
          !unit_interval_is_finite(&a) || !unit_interval_is_finite(&b))
         return false;

      /* Finite f16/f32 endpoints have <= 24 significand bits, so all four
       * corner products are exact in double (<= 48 <= 53 bits). */
      const double p0 = a.lo * b.lo;
      const double p1 = a.lo * b.hi;
      const double p2 = a.hi * b.lo;
      const double p3 = a.hi * b.hi;
      const double r_lo = MIN2(MIN2(p0, p1), MIN2(p2, p3));
      const double r_hi = MAX2(MAX2(p0, p1), MAX2(p2, p3));

      if (op == nir_op_ffma || op == nir_op_ffmaz) {
         struct unit_interval c = {0};
         if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 2), &c,
                         depth + 1) ||
             !unit_interval_is_finite(&c))
            return false;
         double err_lo = 0.0, err_hi = 0.0;
         const double s_lo = unit_two_sum(r_lo, c.lo, &err_lo);
         const double s_hi = unit_two_sum(r_hi, c.hi, &err_hi);
         const double lo = unit_hw_round_lo(s_lo, err_lo, bs);
         const double hi = unit_hw_round_hi(s_hi, err_hi, bs);
         if (!isfinite(lo) || !isfinite(hi))
            return false;
         unit_interval_set_exact(out, lo, hi);
         return true;
      }

      const double lo = unit_hw_round_lo(r_lo, 0.0, bs);
      const double hi = unit_hw_round_hi(r_hi, 0.0, bs);
      if (!isfinite(lo) || !isfinite(hi))
         return false;
      out->lo = lo;
      out->hi = hi;
      out->real_lo = MIN2(lo, r_lo);
      out->real_hi = MAX2(hi, r_hi);
      return true;
   }

   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx: {
      const bool is_min = (op == nir_op_fmin || op == nir_op_fmin_agx);
      struct unit_interval a = {0}, b = {0};
      const bool has_a =
         unit_bound(s, ht, nir_scalar_chase_alu_src(v, 0), &a, depth + 1);
      const bool has_b =
         unit_bound(s, ht, nir_scalar_chase_alu_src(v, 1), &b, depth + 1);
      if (!has_a && !has_b)
         return false;

      /* AGX fmin/fmax/fmin_agx/fmax_agx implement IEEE minNum/maxNum, so a
       * single non-NaN bounded operand bounds that side even when the other
       * operand is unknown (including NaN or infinity). */
      double lo, hi;
      if (has_a && has_b) {
         lo = is_min ? MIN2(a.lo, b.lo) : MAX2(a.lo, b.lo);
         hi = is_min ? MIN2(a.hi, b.hi) : MAX2(a.hi, b.hi);
      } else {
         const struct unit_interval *k = has_a ? &a : &b;
         if (is_min) {
            if (!isfinite(k->hi))
               return false;
            lo = -INFINITY;
            hi = k->hi;
         } else {
            if (!isfinite(k->lo))
               return false;
            lo = k->lo;
            hi = INFINITY;
         }
      }
      unit_interval_set_exact(out, lo, hi);
      return true;
   }

   case nir_op_bcsel: {
      struct unit_interval a = {0}, b = {0};
      if (!unit_bound(s, ht, nir_scalar_chase_alu_src(v, 1), &a, depth + 1) ||
          !unit_bound(s, ht, nir_scalar_chase_alu_src(v, 2), &b, depth + 1))
         return false;
      unit_interval_set_exact(out, MIN2(a.lo, b.lo), MAX2(a.hi, b.hi));
      return true;
   }

   default:
      return false;
   }
}

bool
agx_nir_fs_colour_outputs_unit_range(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);
   bool any = false, all = true;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location != FRAG_RESULT_COLOR &&
                sem.location < FRAG_RESULT_DATA0)
               continue;

            nir_def *vec = intr->src[0].ssa;
            if (vec->bit_size != 16 && vec->bit_size != 32) {
               all = false;
               continue;
            }
            u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
               struct unit_interval iv = {0};
               any = true;
               if (!unit_bound(s, ht, nir_get_scalar(vec, c), &iv, 0) ||
                   !(iv.lo >= 0.0 && iv.hi <= 1.0)) {
                  all = false;
                  break;
               }
            }
         }
      }
   }
   _mesa_hash_table_destroy(ht, NULL);
   return any && all;
}

static bool
is_unit_range_exported_colour(nir_scalar src)
{
   src = nir_scalar_chase_movs(src);

   if (nir_scalar_is_alu(src)) {
      switch (nir_scalar_alu_op(src)) {
      case nir_op_f2f32:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
         src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(src, 0));
         break;
      default:
         return false;
      }
   }

   if (nir_scalar_is_const(src)) {
      if (src.def->bit_size != 16 && src.def->bit_size != 32)
         return false;
      const double c = nir_scalar_as_float(src);
      return isfinite(c) && c >= 0.0 && c <= 1.0;
   }

   if (!nir_def_is_intrinsic(src.def) ||
       nir_scalar_intrinsic_op(src) != nir_intrinsic_load_exported_agx)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(src.def));
   return nir_intrinsic_base(intr) >= AGX_ABI_FOUT_COLOUR(0);
}

static bool
drop_unit_range_source_clamp(nir_builder *b, nir_alu_instr *alu,
                             UNUSED void *data)
{
   if (alu->op != nir_op_fsat)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar src =
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[c]);
      if (!is_unit_range_exported_colour(src))
         return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_mov_alu(b, alu->src[0],
                                          alu->def.num_components));
   return true;
}

bool
agx_nir_drop_unit_range_source_clamps(nir_shader *s)
{
   return nir_shader_alu_pass(s, drop_unit_range_source_clamp,
                              nir_metadata_control_flow, NULL);
}

struct lower_epilog_ctx {
   struct agx_fs_epilog_link_info *info;
   nir_variable *masked_samples;
   bool preserve_early_demote;
   bool preserve_memory_demote;
   bool preserve_alpha_one;
};

/* Does a sample-shaded shader leave its discards to the masks of the epilog's
 * depth/stencil writes and colour stores? On AGX3B an update that kills some of
 * a pixel's samples runs the depth/stencil tests on the others, at the
 * interpolated depth. Killing each sample where it discards then tests the
 * samples before the epilog writes the depth they should be tested with. */
static bool
sample_shaded_zs_masks_discards(const struct lower_epilog_ctx *ctx,
                                const shader_info *info)
{
   const uint64_t zs = BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                       BITFIELD64_BIT(FRAG_RESULT_STENCIL);

   return ctx->preserve_memory_demote && info->fs.uses_sample_shading &&
          (info->outputs_written & zs);
}

static bool
lower_output_to_epilog(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_epilog_ctx *ctx = data;
   struct agx_fs_epilog_link_info *info = ctx->info;

   if (intr->intrinsic == nir_intrinsic_store_zs_agx) {
      assert(nir_src_as_uint(intr->src[0]) == 0xff && "msaa not yet lowered");
      b->cursor = nir_instr_remove(&intr->instr);

      unsigned base = nir_intrinsic_base(intr);
      info->write_z = !!(base & 1);
      info->write_s = !!(base & 2);

      if (info->write_z)
         nir_export_agx(b, intr->src[1].ssa, .base = AGX_ABI_FOUT_Z);

      if (info->write_s)
         nir_export_agx(b, intr->src[2].ssa, .base = AGX_ABI_FOUT_S);

      return true;
   }

   if (intr->intrinsic == nir_intrinsic_demote_samples &&
       (b->shader->info.fs.early_fragment_tests ||
        (ctx->preserve_memory_demote && b->shader->info.writes_memory) ||
        sample_shaded_zs_masks_discards(ctx, &b->shader->info) ||
        (ctx->preserve_early_demote &&
         !b->shader->info.fs.uses_sample_shading &&
         (b->shader->info.outputs_written &
          BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))))) {

      /* G17P carries the discard mask across the split for both early and
       * late tests. LSTCOL consumes it directly, and late DEPTHF must use it
       * too: MOVMSK does not make a split epilog's reconstructed depth word
       * retain the main shader's discard predicate. Late per-pixel SampleMask
       * outputs must also combine with alpha coverage before triggering tests.
       * Keep ordinary discard-only shaders on their existing lowering. */

      if (!ctx->masked_samples) {
         b->cursor = nir_before_impl(nir_shader_get_entrypoint(b->shader));

         ctx->masked_samples =
            nir_local_variable_create(b->impl, glsl_uint16_t_type(), NULL);

         nir_store_var(b, ctx->masked_samples, nir_imm_intN_t(b, 0xFF, 16),
                       nir_component_mask(1));
      }

      b->cursor = nir_before_instr(&intr->instr);

      nir_def *mask = nir_load_var(b, ctx->masked_samples);
      /* The demoted-sample mask arrives as 16-bit from the sample-mask
       * lowering but as 32-bit when it comes straight from gl_SampleMask
       * (fragment_operations.early_fragment.samplemask_*). Coverage is eight
       * bits, so narrow it before combining with the 16-bit accumulator. */
      nir_def *demoted = nir_u2uN(b, intr->src[0].ssa, 16);
      nir_def *mask_2 = nir_ixor(b, demoted, nir_imm_intN_t(b, 0xff, 16));

      mask = nir_iand(b, mask, mask_2);
      nir_store_var(b, ctx->masked_samples, mask, nir_component_mask(1));

      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   /* Fix up gl_FragColor */
   if (sem.location == FRAG_RESULT_COLOR) {
      sem.location = FRAG_RESULT_DATA0;
      info->broadcast_rt0 = true;
   }

   /* We don't use the epilog for sample mask writes */
   if (sem.location < FRAG_RESULT_DATA0)
      return false;

   /* Determine the ABI location. Dual source blending aliases a second
    * render target, so get that out of the way now.
    */
   unsigned loc = sem.location - FRAG_RESULT_DATA0;
   loc += nir_src_as_uint(intr->src[1]);

   if (sem.dual_source_blend_index) {
      assert(loc == 0);
      loc = 1;
   }

   b->cursor = nir_instr_remove(&intr->instr);
   nir_def *vec = intr->src[0].ssa;

   info->loc_written |= BITFIELD_BIT(loc);

   if (vec->bit_size == 32)
      info->size_32 |= BITFIELD_BIT(loc);
   else
      assert(vec->bit_size == 16);

   uint32_t one_f = (vec->bit_size == 32 ? fui(1.0) : _mesa_float_to_half(1.0));
   unsigned comp = nir_intrinsic_component(intr);

   /* Record the whole write mask, including a W the loc0_w_1 case elides
    * below: the epilog materializes that component into the loaded vector, so
    * the slot has to be there to insert it into. */
   info->colour_comps |=
      (uint32_t)((nir_intrinsic_write_mask(intr) << comp) & 0xf) << (4 * loc);

   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      nir_scalar s = nir_scalar_resolved(vec, c);
      /* G17P's mixed-width MRT epilog cannot materialize the elided alpha
       * through AGX2's 16-bit immediate move. Keep it in the ordinary export
       * ABI, which is also what native multi-target shaders use. */
      if (!ctx->preserve_alpha_one && loc == 0 && c == 3 &&
          nir_scalar_is_const(s) &&
          nir_scalar_as_uint(s) == one_f) {

         info->loc0_w_1 = true;
      } else {
         unsigned stride = vec->bit_size / 16;

         nir_export_agx(b, nir_channel(b, vec, c),
                        .base = AGX_ABI_FOUT_COLOUR(loc) + (comp + c) * stride);
      }
   }

   return true;
}

static bool
lower_fs_output_to_epilog(nir_shader *s, struct agx_fs_epilog_link_info *out,
                          bool preserve_early_demote, bool preserve_memory_demote,
                          bool preserve_alpha_one)
{
   struct lower_epilog_ctx ctx = {
      .info = out,
      .preserve_early_demote = preserve_early_demote,
      .preserve_memory_demote = preserve_memory_demote,
      .preserve_alpha_one = preserve_alpha_one,
   };

   nir_shader_intrinsics_pass(s, lower_output_to_epilog,
                              nir_metadata_control_flow, &ctx);

   if (ctx.masked_samples) {
      nir_builder b =
         nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));

      nir_export_agx(&b, nir_load_var(&b, ctx.masked_samples),
                     .base = AGX_ABI_FOUT_WRITE_SAMPLES);
      out->sample_mask_after_force_early = true;

      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, s, nir_lower_vars_to_ssa);
         NIR_PASS(progress, s, nir_opt_dce);
      } while (progress);
   }

   out->sample_shading = s->info.fs.uses_sample_shading;
   return true;
}

bool
agx_nir_lower_fs_output_to_epilog(nir_shader *s,
                                  struct agx_fs_epilog_link_info *out)
{
   return lower_fs_output_to_epilog(s, out, false, false, false);
}

bool
agx_nir_lower_fs_output_to_epilog_g17p(
   nir_shader *s, struct agx_fs_epilog_link_info *out)
{
   return agx_nir_lower_fs_output_to_epilog_for_device(s, AGX_CHIP_G17P, out);
}

bool
agx_nir_lower_fs_output_to_epilog_for_device(
   nir_shader *s, enum agx_chip chip, struct agx_fs_epilog_link_info *out)
{
   return lower_fs_output_to_epilog(
      s, out, agx_chip_agx3_path(chip),
      agx_chip_native_agx3(chip), agx_chip_native_agx3(chip));
}

static bool
pack_colour_export(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_g17p_colour_layout *layout = data;

   if (intr->intrinsic != nir_intrinsic_export_agx &&
       intr->intrinsic != nir_intrinsic_load_exported_agx)
      return false;

   /* Depth, stencil and the masks live below the first colour. */
   const unsigned base = nir_intrinsic_base(intr);
   if (base < AGX_ABI_FOUT_COLOUR(0))
      return false;

   const unsigned loc = (base - AGX_ABI_FOUT_COLOUR(0)) / 8;
   assert(loc < 8 && "colour exports name a render target");

   /* Only the location's base moves; a component's place inside it does not */
   const unsigned half = base - AGX_ABI_FOUT_COLOUR(loc);
   nir_intrinsic_set_base(
      intr, agx_g17p_sample_colour_base(layout, 0, loc) + half);

   return true;
}

/*
 * Move a fragment's colour exports onto the packed layout, which gives each
 * location the components it writes instead of the ABI's four. Record it, so
 * the epilog reads the registers the main fragment wrote.
 */
bool
agx_nir_pack_g17p_colour_exports(nir_shader *s,
                                 struct agx_fs_epilog_link_info *link)
{
   struct agx_g17p_colour_layout layout;
   agx_g17p_colour_layout_init(&layout, link->loc_written, link->size_32,
                               link->colour_comps, true);

   link->packed_colour = true;

   return nir_shader_intrinsics_pass(s, pack_colour_export,
                                     nir_metadata_control_flow, &layout);
}

/*
 * What lower_fs_output_to_epilog() would record for this shader, without
 * lowering it. A caller deciding whether a fragment's per-sample exports can
 * fit the register file needs the layout before the split happens.
 *
 * Anything this cannot account for is reported as a full four-component
 * 32-bit location, which is the ABI's own slot, so the answer is never
 * smaller than what the lowering goes on to produce.
 */
void
agx_nir_gather_fs_colour_exports(const nir_shader *s_, uint8_t *loc_written,
                                 uint8_t *size_32, uint32_t *colour_comps)
{
   nir_shader *s = (nir_shader *)s_;

   *loc_written = 0;
   *size_32 = 0;
   *colour_comps = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;

            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            unsigned location = sem.location;

            if (location == FRAG_RESULT_COLOR)
               location = FRAG_RESULT_DATA0;

            /* Sample mask and depth/stencil do not go through the epilog */
            if (location < FRAG_RESULT_DATA0)
               continue;

            if (!nir_src_is_const(intr->src[1])) {
               /* The lowering requires a constant index. Give up exactly */
               *loc_written = BITFIELD_MASK(8);
               *size_32 = BITFIELD_MASK(8);
               *colour_comps = ~0u;
               return;
            }

            unsigned loc = (location - FRAG_RESULT_DATA0) +
                           nir_src_as_uint(intr->src[1]);

            if (sem.dual_source_blend_index)
               loc = 1;

            if (loc >= 8)
               continue;

            *loc_written |= BITFIELD_BIT(loc);

            if (intr->src[0].ssa->bit_size == 32)
               *size_32 |= BITFIELD_BIT(loc);

            *colour_comps |=
               (uint32_t)((nir_intrinsic_write_mask(intr)
                           << nir_intrinsic_component(intr)) &
                          0xf)
               << (4 * loc);
         }
      }
   }
}


static bool
lower_single_active_sample(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_active_samples_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 1, intr->def.bit_size));
   return true;
}

bool
agx_nir_lower_g17p_1x_sample_shading(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   const bool sample_shading = s->info.fs.uses_sample_shading;
   nir_lower_single_sampled_options options = {
      .lower_sample_mask_in = true,
   };
   bool progress = nir_lower_single_sampled(s, &options);

   /* Gallium lowers sample-rate helper checks before the raster sample count
    * is known. Their active-sample mask names the sample-loop iteration, not
    * hardware coverage. With a single sample the sole iteration is bit0;
    * leaving it dynamic would import a register from a loop we just removed.
    * Keep the separate load_sample_mask in those checks so helper lanes and
    * samples rejected by the hardware still cannot perform side effects. */
   progress |= nir_shader_intrinsics_pass(s, lower_single_active_sample,
                                          nir_metadata_control_flow, NULL);

   /* With one rasterization sample, per-sample and per-pixel invocation are
    * identical. Leaving this set makes agx_fast_link append its AGX2 sample
    * loop header/footer (including 0x0088 STOP) to AGX3 code, whereas G17P's
    * grounded terminator is 0x0000000e. */
   s->info.fs.uses_sample_shading = false;
   return progress || sample_shading;
}

bool
agx_nir_lower_fs_active_samples_to_register(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_active_samples_to_register,
                                     nir_metadata_control_flow, NULL);
}

static bool
agx_nir_lower_stats_fs(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);
   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_push_if(b, nir_inot(b, nir_load_helper_invocation(b, 1)));
   nir_def *samples = nir_bit_count(b, nir_load_sample_mask_in(b));
   unsigned query = PIPE_STAT_QUERY_PS_INVOCATIONS;

   nir_def *addr = nir_load_stat_query_address_poly(b, .base = query);
   nir_global_atomic(b, 32, addr, samples, .atomic_op = nir_atomic_op_iadd);
   s->info.writes_memory = true;

   nir_pop_if(b, NULL);
   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

void
agx_nir_fs_prolog(nir_builder *b, const void *key_)
{
   const struct agx_fs_prolog_key *key = key_;
   b->shader->info.stage = MESA_SHADER_FRAGMENT;
   b->shader->info.name = "FS prolog";

   /* First, insert code for any emulated features. Kill samples that are NOT
    * covered by the API mask, or that no viewport contains, all at once.
    */
   nir_def *killed = NULL;
   if (key->viewport_cuts) {
      killed = samples_outside_viewports(b, key->viewport_cuts,
                                         key->viewport_cut_root_B);
   }

   if (key->api_sample_mask != 0xff) {
      nir_def *masked = nir_imm_intN_t(b, key->api_sample_mask ^ 0xff, 16);
      killed = killed ? nir_ior(b, killed, masked) : masked;
   }

   if (killed) {
      nir_demote_samples(b, killed);
      b->shader->info.fs.uses_discard = true;
   }

   if (key->statistics) {
      NIR_PASS(_, b->shader, agx_nir_lower_stats_fs);
   }

   if (key->cull_distance_size) {
      NIR_PASS(_, b->shader, agx_nir_lower_cull_distance_fs,
               key->cull_distance_size);
   }

   if (key->polygon_stipple) {
      NIR_PASS(_, b->shader, agx_nir_lower_poly_stipple);
   }

   if (key->line_stipple) {
      NIR_PASS(_, b->shader, agx_nir_lower_line_stipple);
   }

   /* Last, so that it runs first: the discard rectangle test precedes all
    * other fragment operations, including the count of invocations. */
   if (key->discard_rects) {
      NIR_PASS(_, b->shader, agx_nir_lower_discard_rects, key->discard_rects,
               key->discard_rects_inclusive);
   }

   /* A read-only early-reject prolog has no coverage to change: it only asks
    * the depth/stencil unit to test the complete incoming mask.  Ordinarily a
    * prolog runs tests while lowering its API-mask or cull-distance demotes;
    * make the all-live form explicit so a later shader-part discard can stay
    * deferred without also deferring rejection. */
   if (key->run_zs_tests && !b->shader->info.fs.uses_discard) {
      nir_def *all = nir_imm_intN_t(b, 0xff, 16);
      nir_sample_mask_agx(b, all, all);
      /* Running Z/S tests with an all-live mask ahead of a later shader part
       * discard commits punch-through visibility to ISP HSR before the discard
       * executes, which drops prior tile color on discarded samples under
       * AGX_PASS_TYPE_PUNCH_THROUGH. Mark the prolog as reading the tilebuffer
       * so agx_fast_link() keeps the linked program TRANSLUCENT_PUNCH_THROUGH
       * and prevents partial-MRT HSR promotion back to PUNCH_THROUGH. */
      b->shader->info.fs.uses_fbfetch_output = true;
   }

   /* Then, lower the prolog */
   NIR_PASS(_, b->shader, agx_nir_lower_discard_zs_emit);
   NIR_PASS(_, b->shader, agx_nir_lower_sample_mask);
   NIR_PASS(_, b->shader, nir_shader_intrinsics_pass,
            lower_non_monolithic_uniforms, nir_metadata_control_flow, NULL);
   NIR_PASS(_, b->shader, lower_tests_zs, key->run_zs_tests);
   /* Exact on every generation: without the tests, TARGET and LIVE are
    * disjoint, so each update only kills. The backend (agx_compile.c) can
    * only prove "no Z/S tests" from a constant LIVE; a register LIVE gets the
    * testing form (wait_pix, and the testing MOVMSK on AGX3). This follows
    * from sample_mask semantics, not from a chip. */
   if (!key->run_zs_tests)
      NIR_PASS(_, b->shader, nir_shader_intrinsics_pass,
               lower_sample_mask_kill_only, nir_metadata_control_flow, NULL);

   b->shader->info.io_lowered = true;
}

void
agx_nir_fs_epilog_g17p_ex(nir_builder *b, const struct agx_fs_epilog_key *key,
                          struct agx_fs_epilog_result *res)
{
   if (res)
      *res = (struct agx_fs_epilog_result){0};
   if (key->link.sample_shading) {
      /* The main fragment exported every sample's colours. Build the per-pixel
       * epilog, then store and blend each sample from its own colours. */
      struct agx_fs_epilog_key pixel = *key;
      pixel.link.sample_shading = false;
      pixel.defer_monolithic_msaa = true;
      agx_nir_fs_epilog_native(b, &pixel, res);

      struct agx_g17p_colour_layout layout;
      agx_g17p_colour_layout_init(&layout, key->link.loc_written,
                                  key->link.size_32, key->link.colour_comps,
                                  key->link.packed_colour);

      NIR_PASS(_, b->shader, agx_nir_lower_to_per_sample);
      NIR_PASS(_, b->shader, agx_nir_unroll_g17p_samples_layout,
               key->nr_samples, &layout);
      bool opt_progress;
      do {
         opt_progress = false;
         NIR_PASS(opt_progress, b->shader, nir_opt_constant_folding);
         NIR_PASS(opt_progress, b->shader, nir_opt_algebraic);
         /* M5 folds dead branches so its sample-rate coverage updates
          * coalesce ahead of the colour stores. Other parts keep their
          * qualified epilog shape. */
         if (key->m5_coverage)
            NIR_PASS(opt_progress, b->shader, nir_opt_dead_cf);
      } while (opt_progress);
      if (key->m5_coverage)
         NIR_PASS(_, b->shader, agx_nir_hoist_m5_zs_writes);
      else
         NIR_PASS(_, b->shader, agx_nir_hoist_g17p_zs_writes);
   } else {
      /* A tile load returns one value however many samples its mask names, so
       * an epilog that reads the tile, to blend or to put a colour back, goes
       * sample by sample, with alpha-to-coverage too. One that only stores
       * stays one masked store for the pixel, and one that writes no colour
       * puts one sample back. */
      agx_nir_fs_epilog_native(b, key, res);
   }

   NIR_PASS(_, b->shader, agx_nir_lower_g17p_tile_samples, key->nr_samples);
}

void
agx_nir_fs_epilog_g17p(nir_builder *b, const void *key_)
{
   agx_nir_fs_epilog_g17p_ex(b, key_, NULL);
}

/* Both API frontends use the same bounded register ABI for an unrolled main
 * and its epilog. Keep layout selection and the register-file limit together.
 */
bool
agx_nir_lower_g17p_sample_shading_file(nir_shader *nir,
                                       struct agx_fs_epilog_link_info *link,
                                       unsigned samples, unsigned registers,
                                       bool eight_samples)
{
   if (samples != 2 && samples != 4 && !(eight_samples && samples == 8))
      return false;

   struct agx_g17p_colour_layout layout;
   agx_g17p_colour_layout_init(&layout, link->loc_written, link->size_32,
                               link->colour_comps, false);
   if (agx_g17p_sample_exports_end(&layout, samples) > registers) {
      NIR_PASS(_, nir, agx_nir_pack_g17p_colour_exports, link);
      agx_g17p_colour_layout_init(&layout, link->loc_written, link->size_32,
                                  link->colour_comps, true);
   }
   if (agx_g17p_sample_exports_end(&layout, samples) > registers)
      return false;

   NIR_PASS(_, nir, agx_nir_lower_to_per_sample);
   NIR_PASS(_, nir, agx_nir_unroll_g17p_samples_layout, samples, &layout);
   nir->info.fs.uses_sample_shading = false;
   return true;
}

/* G17P: two or four samples within its 192-half register file. */
bool
agx_nir_lower_g17p_sample_shading(nir_shader *nir,
                                  struct agx_fs_epilog_link_info *link,
                                  unsigned samples)
{
   return agx_nir_lower_g17p_sample_shading_file(nir, link, samples,
                                                 AGX3B_NUM_REGS, false);
}

/*
 * Inline blending: append a colour epilog to the fragment main it was built
 * for, so the backend compiles a single program.
 *
 * In a split link, export_agx copies a value into GPRs at the end of the main
 * and load_exported_agx reads those GPRs at the start of the epilog. Nothing
 * runs in between, so in one program each such load is the exported value
 * itself. That holds only for a load of exactly what the main exported, so
 * this refuses:
 *
 *  - a main that reads exported registers itself (a prolog's exports or a
 *    hardware preload): load_exported_agx must stay in the first block of its
 *    shader part;
 *  - an export outside the main's last block, or one overlapping another;
 *  - a load of an exported register at another width or offset;
 *  - a load of a register below the colour exports that the main never wrote.
 *    The split epilog reads whatever the hardware or the prolog left there.
 *
 * A colour component the main never wrote is undefined in the API. The split
 * epilog reads a register nothing wrote, and the single program reads an
 * undefined value.
 */
#define AGX_EXPORT_HALFS 256

bool
agx_nir_inline_fs_epilog(nir_shader *nir, nir_shader *epilog)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   assert(epilog->info.stage == MESA_SHADER_FRAGMENT);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last = nir_impl_last_block(impl);
   nir_scalar value[AGX_EXPORT_HALFS];
   uint8_t width[AGX_EXPORT_HALFS] = {0};
   bool written[AGX_EXPORT_HALFS] = {false};

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_exported_agx)
            return false;
         if (intr->intrinsic != nir_intrinsic_export_agx)
            continue;

         nir_def *v = intr->src[0].ssa;
         if (block != last || (v->bit_size != 16 && v->bit_size != 32))
            return false;

         const unsigned step = v->bit_size / 16;
         for (unsigned c = 0; c < v->num_components; ++c) {
            const unsigned h = nir_intrinsic_base(intr) + c * step;
            if (h + step > AGX_EXPORT_HALFS)
               return false;

            for (unsigned i = 0; i < step; ++i) {
               if (written[h + i])
                  return false;

               written[h + i] = true;
            }

            value[h] = nir_get_scalar(v, c);
            width[h] = v->bit_size;
         }

         nir_instr_remove(instr);
      }
   }

   /* The epilog runs where the main ends. */
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   if (!remap)
      return false;

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_inline_function_impl(&b, nir_shader_get_entrypoint(epilog), NULL,
                            remap);
   _mesa_hash_table_destroy(remap, NULL);

   /* The main's exports are gone, so every load left is the epilog's. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_exported_agx)
            continue;

         nir_def *def = &intr->def;
         if (def->bit_size != 16 && def->bit_size != 32)
            return false;

         const unsigned step = def->bit_size / 16;
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         b.cursor = nir_before_instr(instr);

         for (unsigned c = 0; c < def->num_components; ++c) {
            const unsigned h = nir_intrinsic_base(intr) + c * step;
            if (h + step > AGX_EXPORT_HALFS)
               return false;

            if (width[h] == def->bit_size) {
               comps[c] = nir_mov_scalar(&b, value[h]);
            } else if (written[h] || written[h + step - 1] ||
                       h < AGX_ABI_FOUT_COLOUR(0)) {
               return false;
            } else {
               comps[c] = nir_undef(&b, 1, def->bit_size);
            }
         }

         nir_def_replace(def, nir_vec(&b, comps, def->num_components));
      }
   }

   /* What the backend derives from the shader info must cover both parts. */
   nir->info.outputs_read |= epilog->info.outputs_read;
   nir->info.outputs_written |= epilog->info.outputs_written;
   BITSET_OR(nir->info.system_values_read, nir->info.system_values_read,
             epilog->info.system_values_read);
   nir->info.writes_memory |= epilog->info.writes_memory;
   nir->info.fs.uses_discard |= epilog->info.fs.uses_discard;
   nir->info.fs.uses_fbfetch_output |= epilog->info.fs.uses_fbfetch_output;
   nir->info.fs.uses_sample_shading |= epilog->info.fs.uses_sample_shading;

   nir_index_ssa_defs(impl);
   nir_progress(true, impl, nir_metadata_none);
   return true;
}
