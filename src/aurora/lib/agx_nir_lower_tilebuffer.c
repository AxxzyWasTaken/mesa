/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include "compiler/glsl_types.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "agx_nir_format_helpers.h"
#include "agx_tilebuffer.h"
#include "compiler/nir/nir_format_convert.h"
#include "layout.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"

#define AGX_NUM_TEXTURE_STATE_REGS 16
#define ALL_SAMPLES                0xFF

struct ctx {
   struct agx_tilebuffer_layout *tib;
   uint8_t *colormasks;
   bool *translucent;
   bool translucent_other;
   unsigned bindless_base;
   bool any_memory_stores;
   uint8_t outputs_written;
   uint8_t preserved_rts;
   nir_def *write_samples;
   bool preserve_zero_mask;
   /* Targets that the shader keeps are left alone (keeps_without_access()). */
   bool keep_without_access;
   /* No store writes a colour. One target is put back for all of them. */
   bool keep_one_target;
   bool lower_srgb;
   bool lower_r11g11b10;
   bool ms_whole_sample;
   bool lower_g17p_formats;
   bool x_alpha_one;
};

static void
store_tilebuffer(nir_builder *b, struct agx_tilebuffer_layout *tib,
                 enum pipe_format format, enum pipe_format logical_format,
                 unsigned rt, nir_def *value, nir_def *samples,
                 unsigned write_mask)
{
   /* The hardware cannot extend for a 32-bit format. Extend ourselves. */
   if (format == PIPE_FORMAT_R32_UINT && value->bit_size == 16) {
      if (util_format_is_pure_sint(logical_format))
         value = nir_i2i32(b, value);
      else if (util_format_is_pure_uint(logical_format))
         value = nir_u2u32(b, value);
      else
         value = nir_f2f32(b, value);
   }

   /* Pure integer formatss need to be clamped in software, at least in some
    * cases. We do so on store. Piglit gl-3.0-render-integer checks this, as
    * does KHR-GL33.packed_pixels.*.
    */
   const struct util_format_description *desc =
      util_format_description(logical_format);
   unsigned c = util_format_get_first_non_void_channel(logical_format);

   if (desc->channel[c].size <= 16 &&
       util_format_is_pure_integer(logical_format)) {

      unsigned bits[4] = {
         desc->channel[0].size,
         desc->channel[1].size,
         desc->channel[2].size,
         desc->channel[3].size,
      };

      if (util_format_is_pure_sint(logical_format))
         value = nir_format_clamp_sint(b, value, bits);
      else
         value = nir_format_clamp_uint(b, value, bits);

      value = nir_u2u16(b, value);
   }

   if (!samples)
      samples = nir_imm_intN_t(b, ALL_SAMPLES, 16);

   uint8_t offset_B = agx_tilebuffer_offset_B(tib, rt);
   nir_store_local_pixel_agx(b, value, samples, nir_undef(b, 2, 16),
                             .base = offset_B, .write_mask = write_mask,
                             .format = format, .target = rt);
}

static nir_def *
nir_build_fsat_signed(nir_builder *b, nir_def *x)
{
   return nir_fclamp(b, x, nir_imm_floatN_t(b, -1.0, x->bit_size),
                     nir_imm_floatN_t(b, +1.0, x->bit_size));
}

static nir_def *
nir_fsat_to_format(nir_builder *b, nir_def *x, enum pipe_format format)
{
   if (util_format_is_unorm(format))
      return nir_fsat(b, x);
   else if (util_format_is_snorm(format))
      return nir_build_fsat_signed(b, x);
   else
      return x;
}

static nir_def *
load_tilebuffer(nir_builder *b, struct ctx *ctx,
                uint8_t load_comps, uint8_t bit_size, unsigned rt,
                enum pipe_format format, enum pipe_format logical_format,
                nir_def *samples)
{
   struct agx_tilebuffer_layout *tib = ctx->tib;
   unsigned comps = util_format_get_nr_components(logical_format);
   bool f16 = (format == PIPE_FORMAT_R16_FLOAT);
   /* The G18 native-format path already selects lower_r11g11b10. Native844
    * shows that its integer16 fetches return consecutive half-width lanes;
    * widening the load itself would read the next component as high bits. */
   const bool integer16 = ctx->lower_r11g11b10 &&
                          format == PIPE_FORMAT_R16_UINT &&
                          util_format_is_pure_integer(logical_format);

   /* The hardware cannot narrow a 32-bit tile load into 16-bit registers.
    * Load at 32 bits and narrow explicitly, matching store_tilebuffer(). */
   const bool narrow_32 =
      format == PIPE_FORMAT_R32_UINT && bit_size == 16;

   /* Don't load with F16, except where multisampled tile accesses move whole
    * samples (G18 at 2x/4x): those take U8NORM, I32 and F16 accesses and
    * refuse I16, so a blended RGBA16F epilog reads its target as F16. */
   if (f16 && !(ctx->ms_whole_sample && tib->nr_samples > 1))
      format = PIPE_FORMAT_R16_UINT;

   if (!samples)
      samples = nir_imm_intN_t(b, ALL_SAMPLES, 16);

   uint8_t offset_B = agx_tilebuffer_offset_B(tib, rt);
   nir_def *res = nir_load_local_pixel_agx(
      b, MIN2(load_comps, comps),
      (f16 || integer16) ? 16 : narrow_32 ? 32 : bit_size, samples,
      .base = offset_B, .format = format, .target = rt);

   /* Keep the raw unsigned bits before the existing logical signed
    * extension below (including formats with fewer than16 significant bits). */
   if (integer16 && bit_size != 16) {
      assert(bit_size == 32);
      res = nir_u2u32(b, res);
   }

   /* Extend floats */
   if (f16 && bit_size != 16) {
      assert(bit_size == 32);
      res = nir_f2f32(b, res);
   }

   /* Some formats like RGB565 are float in the tilebuffer but logically
    * normalized. We need to clamp on load to get proper blending semantics, as
    * the APIs require clamping here and nir_lower_blend (correctly) assumes
    * load_output is clamped. The spilled path is unaffected as the clamping
    * implicitly happens when roundtripping to memory.
    */
   if (f16)
      res = nir_fsat_to_format(b, res, logical_format);

   res = nir_sign_extend_if_sint(b, res, logical_format);
   if (narrow_32) {
      if (util_format_is_pure_sint(logical_format))
         res = nir_i2i16(b, res);
      else if (util_format_is_pure_uint(logical_format))
         res = nir_u2u16(b, res);
      else
         res = nir_f2f16(b, res);
   }
   return nir_pad_vector(b, res, load_comps);
}

/*
 * As a simple implementation, we use image load/store instructions to access
 * spilled render targets. The driver will supply corresponding texture and PBE
 * descriptors for each render target, accessed bindlessly
 *
 * Note that this lower happens after driver bindings are lowered, so the
 * bindless handle is in the AGX-specific format.
 */
static nir_def *
handle_for_rt(nir_builder *b, unsigned base, unsigned rt, bool pbe)
{
   unsigned index = base + (2 * rt) + (pbe ? 1 : 0);
   return nir_load_texture_handle_agx(b, nir_imm_int(b, index));
}

static enum glsl_sampler_dim
dim_for_rt(nir_builder *b, unsigned nr_samples, nir_def **sample)
{
   if (nr_samples == 1) {
      *sample = nir_imm_intN_t(b, 0, 16);
      return GLSL_SAMPLER_DIM_2D;
   } else {
      *sample = nir_u2u16(b, nir_load_sample_id(b));
      b->shader->info.fs.uses_sample_shading = true;
      return GLSL_SAMPLER_DIM_MS;
   }
}

static nir_def *
image_coords(nir_builder *b)
{
   nir_def *xy__ = nir_pad_vec4(b, nir_u2u32(b, nir_load_pixel_coord(b)));
   return nir_vector_insert_imm(b, xy__, nir_load_layer_id(b), 2);
}

static void
store_memory(nir_builder *b, unsigned bindless_base, unsigned nr_samples,
             enum pipe_format format, unsigned rt, nir_def *value,
             nir_def *samples, bool predicate_helpers)
{
   /* AGX3 image writes take 32-bit sources. Widen 16-bit fragment outputs
    * according to the attachment format class before storing to a spilled
    * render target. */
   if (value->bit_size == 16) {
      if (util_format_is_pure_sint(format))
         value = nir_i2i32(b, value);
      else if (util_format_is_pure_uint(format))
         value = nir_u2u32(b, value);
      else
         value = nir_f2f32(b, value);
   }

   nir_def *image = handle_for_rt(b, bindless_base, rt, true);
   nir_def *tex_image = handle_for_rt(b, bindless_base, rt, false);
   nir_def *zero = nir_imm_intN_t(b, 0, 16);
   nir_def *lod = zero;

   nir_def *sample;
   enum glsl_sampler_dim dim = dim_for_rt(b, nr_samples, &sample);
   nir_def *coords = image_coords(b);

   nir_def *size =
      nir_bindless_image_size(b, 3, 32, tex_image, nir_imm_int(b, 0),
                              .image_array = true, .image_dim = dim);

   nir_begin_invocation_interlock(b);

   /* XXX: We should not get out-of-bounds image coords. Yet here we are :-/
    *
    * Fixes faults in:
    *
    * dEQP-VK.pipeline.monolithic.multisample.misc.dynamic_rendering.multi_renderpass.r8g8b8a8_unorm_r16g16b16a16_sfloat_r32g32b32a32_uint_d16_unorm.random_68
    *
    * which hits eMRT with multisampled image stores on an odd framebuffer size,
    * and we get coordinates that go all the way up to align((width,height),
    * (32,32)) despite setting scissor and such.
    *
    * XXX: needs more investigation, macOS seems to not choke on this so what
    * are we doing wrong?
    */
   nir_def *cond = nir_ball(b, nir_ult(b, nir_trim_vector(b, coords, 2),
                                       nir_trim_vector(b, size, 2)));

   if (nr_samples > 1) {
      nir_def *coverage = nir_load_sample_mask(b);

      if (samples != NULL)
         coverage = nir_iand(b, coverage, nir_u2u32(b, samples));

      nir_def *covered = nir_ubitfield_extract(
         b, coverage, nir_u2u32(b, sample), nir_imm_int(b, 1));

      cond = nir_iand(b, cond, nir_ine_imm(b, covered, 0));
   } else {
      /* On AGX3, native image writes (imgwci) are not hardware-predicated on
       * active fragment invocations, so single-sample spilled stores must
       * suppress helper and killed lanes explicitly. Also test only bit 0 of
       * `samples`: epilog write_samples masks start from 0xFF and clear only
       * the killed sample bits, leaving upper bits set when sample 0 is dead. */
      if (predicate_helpers) {
         cond =
            nir_iand(b, cond, nir_inot(b, nir_load_helper_invocation(b, 1)));
      }
      if (samples != NULL) {
         cond = nir_iand(b, cond,
                         nir_ine_imm(b, nir_iand_imm(b, samples, 1), 0));
      }
   }

   nir_push_if(b, cond);
   {
      nir_bindless_image_store(b, image, coords, sample, value, lod,
                               .image_dim = dim, .image_array = true,
                               .format = format,
                               .access = (nr_samples > 1 || predicate_helpers)
                                            ? ACCESS_INCLUDE_HELPERS
                                            : 0,
                               .src_type =
                                  (util_format_is_pure_sint(format) ? nir_type_int :
                                   util_format_is_pure_uint(format) ? nir_type_uint :
                                   nir_type_float) | value->bit_size);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
load_memory(nir_builder *b, unsigned bindless_base, unsigned nr_samples,
            uint8_t comps, uint8_t bit_size, unsigned rt,
            enum pipe_format format)
{
   nir_def *image = handle_for_rt(b, bindless_base, rt, false);
   nir_def *zero = nir_imm_intN_t(b, 0, 16);
   nir_def *lod = zero;

   nir_def *sample;
   enum glsl_sampler_dim dim = dim_for_rt(b, nr_samples, &sample);
   nir_def *coords = image_coords(b);

   /* Ensure pixels below this one have written out their results */
   nir_begin_invocation_interlock(b);

   return nir_bindless_image_load(b, comps, bit_size, image, coords, sample,
                                  lod, .image_dim = dim, .image_array = true,
                                  .format = format, .access = ACCESS_IN_BOUNDS);
}

static nir_def *
convert_srgb(nir_builder *b, nir_def *value, unsigned comps, bool encode)
{
   nir_def *channels[4];
   const unsigned bit_size = value->bit_size;
   const unsigned color_comps = MIN2(comps, 3);
   nir_def *rgb = nir_trim_vector(b, value, color_comps);
   if (bit_size != 32)
      rgb = nir_f2f32(b, rgb);

   rgb = encode ? nir_format_linear_to_srgb(b, rgb)
                : nir_format_srgb_to_linear(b, rgb);

   if (!encode && bit_size != 32)
      rgb = nir_f2f16(b, rgb);

   for (unsigned i = 0; i < comps; ++i) {
      if (i < color_comps) {
         channels[i] = nir_channel(b, rgb, i);
      } else {
         nir_def *alpha = nir_channel(b, value, i);
         channels[i] = encode && bit_size != 32 ? nir_f2f32(b, alpha) : alpha;
      }
   }

   return nir_vec(b, channels, comps);
}

static bool
rebind_spilled_rt(nir_builder *b, nir_intrinsic_instr *intr,
                  UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_bindless_image_load &&
       intr->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   nir_intrinsic_instr *handle = nir_src_as_intrinsic(intr->src[0]);
   if (!handle || handle->intrinsic != nir_intrinsic_load_texture_handle_agx ||
       !nir_src_is_const(handle->src[0]) ||
       nir_src_as_uint(handle->src[0]) >= AGX_NUM_TEXTURE_STATE_REGS)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_rewrite_image_intrinsic(
      intr, nir_imm_intN_t(b, nir_src_as_uint(handle->src[0]), 16),
      nir_image_intrinsic_type_default);
   return true;
}

/*
 * G17G's image accesses name an immediate texture state slot; it has no
 * grounded write through a bindless handle (agx3_pack_binary.c). The
 * spilled render target accesses above use constant handles, which are
 * table slots: once texture lowering has crawled their descriptors, put the
 * loads and stores back on those slots.
 */
bool
agx_nir_rebind_spilled_rts(nir_shader *shader)
{
   bool progress = nir_shader_intrinsics_pass(
      shader, rebind_spilled_rt, nir_metadata_control_flow, NULL);
   if (progress)
      NIR_PASS(_, shader, nir_opt_dce);
   return progress;
}

/* The channels that a shader's store writes: masked by the blend state, and
 * by the store's own mask where the tile can leave channels out. That mask is
 * only an optimization hint, so the others are free to ignore it. */
static unsigned
stored_channels(const struct ctx *ctx, nir_intrinsic_instr *store, unsigned rt)
{
   unsigned mask = BITFIELD_MASK(
      util_format_get_nr_components(ctx->tib->logical_format[rt]));
   if (ctx->colormasks)
      mask &= ctx->colormasks[rt];
   if (agx_tilebuffer_supports_mask(ctx->tib, rt))
      mask &= nir_intrinsic_write_mask(store);
   return mask;
}

/* What the shader does with the colours of the bound targets. */
struct colour_access {
   bool reads;
   /* Some store writes a channel, or one that every covered pixel runs. */
   bool writes, always_writes;
};

static struct colour_access
gather_colour_access(nir_shader *shader, const struct ctx *ctx)
{
   struct colour_access access = {0};
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool store = intr->intrinsic == nir_intrinsic_store_output;
            access.reads |=
               intr->intrinsic == nir_intrinsic_load_local_pixel_agx;
            if (!store && intr->intrinsic != nir_intrinsic_load_output)
               continue;
            const unsigned location = nir_intrinsic_io_semantics(intr).location;
            if (location < FRAG_RESULT_DATA0)
               continue;
            const unsigned rt = location - FRAG_RESULT_DATA0;
            if (ctx->tib->logical_format[rt] == PIPE_FORMAT_NONE)
               continue;
            if (!store) {
               access.reads = true;
            } else if (stored_channels(ctx, intr, rt)) {
               access.writes = true;
               access.always_writes |=
                  block->cf_node.parent == &impl->cf_node;
            }
         }
      }
   }
   return access;
}

/* Whether a multisampled shader can leave targets alone that it keeps.
 *
 * Loading and storing the same sample puts back what was there, so it changes
 * no value. It is needed for two other reasons. A covered fragment that stores
 * nothing to the tile loses the tile's clear or load, and a layout with targets
 * in memory has to store every target in the tile. */
static bool
keeps_multisampled(const struct ctx *ctx)
{
   return ctx->preserve_zero_mask && ctx->tib->nr_samples >= 2 &&
          !agx_tilebuffer_spills(ctx->tib);
}

/* Whether a shader can keep a target by not touching it at all: another target
 * is stored in every covered pixel, and the layout has no targets in memory.
 * The shader then takes the form that it has without an output for the kept
 * target: it waits for the pixel classes of the stored targets only, and at
 * 2x/4x stores each once for all samples instead of once for each.
 *
 * At 2x/4x, not with a target that is read (its samples need the loop anyway).
 * At 1x there is no sample loop, so leaving kept targets untouched beside
 * blended targets matches Apple's native G17P form in both split epilogs and
 * multi-block monolithic inline-blend shaders. */
static bool
keeps_without_access(const struct ctx *ctx, const struct colour_access *access)
{
   if (!ctx->preserve_zero_mask || agx_tilebuffer_spills(ctx->tib) ||
       !access->always_writes)
      return false;

   return ctx->tib->nr_samples == 1 || !access->reads;
}

/* How a load/store pair moves a target that it puts back. */
struct preserve_form {
   enum pipe_format format;
   unsigned comps, bit_size;
};

/* The pair must not convert: it moves sRGB as raw U8NORM bytes, and packed
 * floats as one raw word. Keep pure half-float tile preservation at 16-bit so
 * the roundtrip stays a raw W16 load/store without F16->F32->F16 NaN
 * canonicalization. The other formats go at 32-bit, whatever the shader's
 * output has: reloading 32-bit, RGB10A2, RGB9E5, or 16-bit normalized tiles at
 * 16-bit truncates the untouched destination or emits an unencodable AGX3 tile
 * load. */
static struct preserve_form
preserve_form(const struct ctx *ctx, unsigned rt)
{
   const enum pipe_format logical = ctx->tib->logical_format[rt];
   if ((ctx->lower_r11g11b10 && (logical == PIPE_FORMAT_R11G11B10_FLOAT ||
                                 logical == PIPE_FORMAT_R9G9B9E5_FLOAT)) ||
       (ctx->lower_g17p_formats && logical == PIPE_FORMAT_R11G11B10_FLOAT))
      return (struct preserve_form){PIPE_FORMAT_R32_UINT, 1, 32};

   const enum pipe_format format =
      (ctx->lower_srgb || ctx->lower_g17p_formats) &&
            util_format_is_srgb(logical)
         ? (enum pipe_format)AIL_ISA_FORMAT_U8NORM
         : agx_tilebuffer_physical_format(ctx->tib, rt);
   const bool raw_f16 =
      format == PIPE_FORMAT_R16_FLOAT && util_format_is_float(logical);
   return (struct preserve_form){format, util_format_get_nr_components(logical),
                                 raw_f16 ? 16 : 32};
}

/* On G17P, a covered fragment with no tile store still dirties the tile and
 * loses the background clear at EOT. Preserve the destination with a real
 * load/store pair so fragment and query side effects still run. */
static void
preserve_target(nir_builder *b, struct ctx *ctx, unsigned rt,
                nir_def *load_samples, nir_def *store_samples)
{
   const enum pipe_format logical = ctx->tib->logical_format[rt];
   const struct preserve_form form = preserve_form(ctx, rt);
   nir_def *value = load_tilebuffer(b, ctx, form.comps, form.bit_size, rt,
                                    form.format, logical, load_samples);
   store_tilebuffer(b, ctx->tib, form.format, logical, rt, value,
                    store_samples, BITFIELD_MASK(form.comps));
}

/* The target that a load/store pair moves with the fewest registers, then the
 * one with the fewest bytes in the tile, or -1 if there is none. */
static int
cheapest_target(const struct ctx *ctx)
{
   int best = -1;
   unsigned best_bits = 0, best_size_B = 0;
   for (unsigned rt = 0; rt < ARRAY_SIZE(ctx->tib->logical_format); ++rt) {
      const enum pipe_format logical = ctx->tib->logical_format[rt];
      if (logical == PIPE_FORMAT_NONE || ctx->tib->spilled[rt])
         continue;

      const struct preserve_form form = preserve_form(ctx, rt);
      const unsigned bits = form.comps * form.bit_size;
      const unsigned size_B = util_format_get_blocksize(logical);
      if (best < 0 || bits < best_bits ||
          (bits == best_bits && size_B < best_size_B)) {
         best = rt;
         best_bits = bits;
         best_size_B = size_B;
      }
   }
   return best;
}

/* The lowest sample that the fragment covers at this point, or no sample if it
 * covers none. */
static nir_def *
lowest_covered_sample(nir_builder *b)
{
   nir_def *covered = nir_u2u16(b, nir_load_sample_mask(b));
   return nir_iand(b, covered, nir_ineg(b, covered));
}

static bool
pass(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_load_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   assert(sem.dual_source_blend_index == 0 && "dual source blending lowered");
   if (sem.location < FRAG_RESULT_DATA0)
      return false;

   b->cursor = nir_instr_remove(&intr->instr);

   struct ctx *ctx = data;
   struct agx_tilebuffer_layout *tib = ctx->tib;
   unsigned rt = sem.location - FRAG_RESULT_DATA0;
   assert(rt < ARRAY_SIZE(tib->logical_format));

   enum pipe_format logical_format = tib->logical_format[rt];
   enum pipe_format format = agx_tilebuffer_physical_format(tib, rt);
   unsigned comps = util_format_get_nr_components(logical_format);
   /* G17P keeps an R11G11B10 target as one raw 32-bit tile word. Colour
    * stores and reads keep the packed-float format: the backend converts with
    * the native pack/unpack layout 2, as Apple's G17P code does
    * (rgb9e5/native/rgb9e5.py). Only the destination-preserving copy moves
    * the raw word. */
   const bool lower_r11g11b10 =
      ctx->lower_r11g11b10 &&
      (logical_format == PIPE_FORMAT_R11G11B10_FLOAT ||
       logical_format == PIPE_FORMAT_R9G9B9E5_FLOAT);
   const bool native_r11g11b10 =
      ctx->lower_g17p_formats && logical_format == PIPE_FORMAT_R11G11B10_FLOAT;
   const bool native_rgb9e5 =
      ctx->lower_g17p_formats && logical_format == PIPE_FORMAT_R9G9B9E5_FLOAT;
   const bool lower_srgb =
      ctx->lower_srgb && util_format_is_srgb(logical_format);
   /* G17P stores an 8-bit sRGB target as U8NORM bytes. The colour stores and
    * reads below keep the sRGB format: the backend encodes and decodes with
    * the native fltnorm/normflt sRGB modes, as Apple's G17P code does. Only
    * the destination-preserving copy, which must not convert at all, moves
    * the raw bytes as U8NORM (preserve_form()). */
   const enum pipe_format lowered_format =
      lower_r11g11b10 ? PIPE_FORMAT_R32_UINT
      : lower_srgb    ? (enum pipe_format)AIL_ISA_FORMAT_U8NORM
                      : format;

   if (intr->intrinsic == nir_intrinsic_store_output) {
      /* Only write components that actually exist */
      uint16_t write_mask = (uint16_t)BITFIELD_MASK(comps);

      /* Delete stores to nonexistent render targets */
      if (logical_format == PIPE_FORMAT_NONE)
         return NIR_LOWER_INSTR_PROGRESS_REPLACE;

      /* Only write colours masked by the blend state */
      if (ctx->colormasks)
         write_mask &= ctx->colormasks[rt];

      /* Masked stores require a translucent pass type */
      if (write_mask != BITFIELD_MASK(comps)) {
         assert(ctx->translucent != NULL &&
                "colour masking requires translucency");

         /* Writing nothing takes no masked store: the preserve below issues
          * a full store of the value it has just loaded. */
         assert(write_mask == 0 || agx_tilebuffer_supports_mask(tib, rt));
         *(ctx->translucent) = true;
         if (write_mask != 0)
            ctx->translucent_other = true;
      }

      if (ctx->write_samples) {
         assert(ctx->translucent != NULL &&
                "sample masking requires translucency");

         *(ctx->translucent) = true;
         ctx->translucent_other = true;
      }

      /* But we ignore the NIR write mask for that, since it's basically an
       * optimization hint.
       */
      if (agx_tilebuffer_supports_mask(tib, rt))
         write_mask &= nir_intrinsic_write_mask(intr);

      /* Preserve the destination instead, unless that is done once for all
       * targets or not needed. */
      if (!write_mask) {
         if (ctx->preserve_zero_mask && !tib->spilled[rt] &&
             !ctx->keep_without_access && !ctx->keep_one_target) {
            preserve_target(b, ctx, rt, NULL, ctx->write_samples);
            ctx->preserved_rts |= BITFIELD_BIT(rt);
            if (ctx->translucent)
               *(ctx->translucent) = true;
            ctx->translucent_other = true;
         }
         return true;
      }

      ctx->outputs_written |= BITFIELD_BIT(rt);

      nir_def *value = intr->src[0].ssa;

      /* Trim to format as required by hardware */
      value = nir_trim_vector(b, intr->src[0].ssa, comps);

      /* An RGBX/BGRX target lives in a 4-channel tile whose fourth channel
       * reaches memory (the PBE has no constant swizzle source).  Write 1.0
       * there so the X channel is all-ones rather than whatever the tile held:
       * a display firmware that blends the channel as alpha (Apple H17P, or
       * DCP L10R on 10-bit RGBX) otherwise shows the frame scaled by it.
       * Requested by G18G for all RGBX/BGRX formats, and required on G17P/M5
       * for RGB10X2/BGR10X2 because AGX3's packed RGB10A2 tile store always
       * encodes all four channels into one 32-bit word.
       */
      const struct util_format_description *ldesc =
         util_format_description(logical_format);
      const bool x_alpha =
         (ctx->x_alpha_one ||
          (ctx->lower_g17p_formats &&
           (enum ail_isa_format)format == AIL_ISA_FORMAT_RGB10A2)) &&
         comps == 3 && ldesc->nr_channels == 4 &&
         ldesc->channel[3].type == UTIL_FORMAT_TYPE_VOID &&
         util_format_get_nr_components(format) == 4 &&
         !util_format_is_pure_integer(logical_format) && !lower_r11g11b10;

      if (x_alpha) {
         value = nir_vec4(b, nir_channel(b, value, 0), nir_channel(b, value, 1),
                          nir_channel(b, value, 2),
                          nir_imm_floatN_t(b, 1.0, value->bit_size));
         write_mask |= BITFIELD_BIT(3);
      }

      if (tib->spilled[rt]) {
         store_memory(b, ctx->bindless_base, tib->nr_samples, logical_format,
                      rt, value, ctx->write_samples,
                      ctx->lower_g17p_formats || ctx->x_alpha_one);
         ctx->any_memory_stores = true;
      } else {
         if (lower_r11g11b10) {
            if (value->bit_size != 32)
               value = nir_f2f32(b, value);
            value = nir_format_pack_rgba(b, logical_format, value);
            format = lowered_format;
            write_mask = 1;
         } else if (lower_srgb) {
            nir_def *rgb = convert_srgb(b, nir_trim_vector(b, value, comps),
                                        comps, true);
            value = x_alpha ? nir_vec4(b, nir_channel(b, rgb, 0),
                                       nir_channel(b, rgb, 1),
                                       nir_channel(b, rgb, 2),
                                       nir_imm_floatN_t(b, 1.0, rgb->bit_size))
                            : rgb;
            format = lowered_format;
         }
         /* Every native packed-float witness takes f32 lanes. */
         if ((native_r11g11b10 || native_rgb9e5) && value->bit_size != 32)
            value = nir_f2f32(b, value);

         store_tilebuffer(b, tib, format, logical_format, rt, value,
                          ctx->write_samples, write_mask);
      }
   } else {
      uint8_t bit_size = intr->def.bit_size;
      nir_def *def;

      /* Loads from non-existent render targets are undefined in NIR but not
       * possible to encode in the hardware, delete them.
       */
      if (logical_format == PIPE_FORMAT_NONE) {
         def = nir_undef(b, intr->num_components, bit_size);
      } else if (tib->spilled[rt]) {
         *(ctx->translucent) = true;
         ctx->translucent_other = true;

         def = load_memory(b, ctx->bindless_base, tib->nr_samples,
                           intr->num_components, bit_size, rt, logical_format);
      } else if (lower_r11g11b10 || lower_srgb) {
         ctx->translucent_other = true;
         /* G17G/G18 keep their qualified explicit format conversions. */
         def = load_tilebuffer(
            b, ctx, lower_r11g11b10 ? 1 : intr->num_components,
            32, rt, lowered_format, logical_format, NULL);
         if (lower_r11g11b10)
            def = nir_trim_vector(
               b, nir_format_unpack_rgba(b, def, logical_format),
               intr->num_components);
         else
            def = convert_srgb(b, def, intr->num_components, false);
         if (bit_size != 32)
            def = nir_f2f16(b, def);
      } else {
         ctx->translucent_other = true;
         /* AGX3 has no grounded half-width tile load for RGB10A2, RGB9E5, or
          * R11G11B10 (ld_tile d16 is refused, which drops blended mediump
          * draws). Load at 32 bits and narrow explicitly. */
         const bool widen_agx3_packed =
            native_r11g11b10 || native_rgb9e5 ||
            ((ctx->lower_g17p_formats || ctx->lower_r11g11b10) &&
             (enum ail_isa_format)format == AIL_ISA_FORMAT_RGB10A2);

         def = load_tilebuffer(b, ctx, intr->num_components,
                               (widen_agx3_packed && bit_size != 32) ? 32
                                                                     : bit_size,
                               rt, format, logical_format, NULL);

         /* The native unpack produces f32 lanes. */
         if (widen_agx3_packed && bit_size != 32)
            def = nir_f2f16(b, def);
      }

      nir_def_rewrite_uses(&intr->def, def);
   }

   return true;
}

bool
agx_nir_lower_tilebuffer_with_conversions_info(
   nir_shader *shader, struct agx_tilebuffer_layout *tib, uint8_t *colormasks,
   unsigned *bindless_base, nir_def *write_samples, bool *translucent,
   bool preserve_zero_mask, bool lower_srgb, bool lower_r11g11b10,
   bool ms_whole_sample, bool lower_g17p_formats, bool x_alpha_one,
   bool keep_one_sample, struct agx_tilebuffer_lower_info *info_out)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   struct ctx ctx = {
      .tib = tib,
      .colormasks = colormasks,
      .translucent = translucent,
      .write_samples = write_samples,
      .preserve_zero_mask = preserve_zero_mask,
      .lower_srgb = lower_srgb,
      .lower_r11g11b10 = lower_r11g11b10,
      .ms_whole_sample = ms_whole_sample,
      .lower_g17p_formats = lower_g17p_formats,
      .x_alpha_one = x_alpha_one,
   };

   /* Allocate 1 texture + 1 PBE descriptor for each spilled descriptor */
   if (agx_tilebuffer_spills(tib)) {
      assert(bindless_base != NULL && "must be specified if spilling");
      ctx.bindless_base = *bindless_base;
      *bindless_base += (AGX_MAX_RENDER_TARGETS * 2);
   }

   const struct colour_access access = gather_colour_access(shader, &ctx);
   ctx.keep_without_access = keeps_without_access(&ctx, &access);
   ctx.keep_one_target = keeps_multisampled(&ctx) && !access.writes;

   bool progress =
      nir_shader_intrinsics_pass(shader, pass, nir_metadata_none, &ctx);

   /* Flush at end */
   if (ctx.any_memory_stores) {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_fence_pbe_to_tex_pixel_agx(&b);
   }

   /* If there are any render targets bound to the framebuffer that aren't
    * statically written by the fragment shader, that acts as an implicit mask
    * and requires translucency.
    *
    * XXX: Could be optimized.
    */
   bool has_unwritten_rt = false;
   for (unsigned i = 0; i < ARRAY_SIZE(tib->logical_format); ++i) {
      bool exists = tib->logical_format[i] != PIPE_FORMAT_NONE;
      bool written = ctx.outputs_written & BITFIELD_BIT(i);
      bool preserved = ctx.preserved_rts & BITFIELD_BIT(i);

      if (exists && !written) {
         has_unwritten_rt = true;
         if (translucent)
            *translucent = true;
      }

      /* HAL200 coverage dirties the tile even when this shader has no color
       * output at all (for example, a depth-only meta clear). The explicit
       * zero-mask path above cannot see such an attachment. Preserve it with
       * the same load/store pair, otherwise EOT publishes undefined color.
       * G17P's partial-MRT shaders already acquire/release only the classes
       * they write. Keep that native subset protocol unchanged.
       */
      /* A multisample eMRT epilog has to store every partition. The packer's
       * grounded combined-acquire form holds every stored partition's classes
       * across the whole unrolled sample loop, and it fails closed on a
       * multisample eMRT epilog that leaves a partition unstored
       * (agx3_pack_binary.c). agx_nir_fs_epilog_native() gives every attachment
       * a store in its turn, also one that the fragment shader never writes.
       * One without a store is preserved here, behind the others.
       *
       * Scoped to spilling multisample on purpose. Without spilling, an
       * unwritten attachment beside a written one is left alone: the native
       * partial-MRT subset protocol acquires only the classes of the
       * attachments that the epilog accesses. */
      const bool emrt_multisample =
         tib->nr_samples > 1 && agx_tilebuffer_spills(tib);

      if (preserve_zero_mask && exists && !written && !preserved &&
          !tib->spilled[i] && !ctx.keep_one_target &&
          (((ctx.outputs_written | ctx.preserved_rts) == 0) ||
           emrt_multisample)) {
         nir_function_impl *impl = nir_shader_get_entrypoint(shader);
         nir_builder b = nir_builder_at(nir_after_impl(impl));
         preserve_target(&b, &ctx, i, NULL, write_samples);
         ctx.translucent_other = true;
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }

   /* A multisampled shader that writes no colour only has to store something
    * in each pixel that it covers. The targets and samples that it leaves
    * alone keep their values, as they do beside a colour store. So one target
    * is enough, and where the shader runs once for the pixel, one sample.
    *
    * The sample has to be one that the fragment still covers here, behind its
    * coverage updates and its depth/stencil tests. At a triangle's edge a
    * fixed one may not be, and then the fragment would store nothing. It need
    * not be in write_samples: a sample that those leave out gets its own value
    * back too.
    *
    * If the shader reads the tile, its samples need the loop anyway. */
   bool one_sample = false;
   const int kept = ctx.keep_one_target ? cheapest_target(&ctx) : -1;
   if (kept >= 0) {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      one_sample = keep_one_sample && !access.reads;
      nir_def *sample = one_sample ? lowest_covered_sample(&b) : NULL;
      preserve_target(&b, &ctx, kept, sample,
                      one_sample ? sample : write_samples);
      ctx.translucent_other = true;
      if (translucent)
         *translucent = true;
      nir_progress(true, impl, nir_metadata_control_flow);
      progress = true;
   }

   if (info_out) {
      info_out->translucent_other =
         ctx.translucent_other || agx_tilebuffer_spills(tib);
      info_out->has_unwritten_rt = has_unwritten_rt;
      info_out->outputs_written = ctx.outputs_written;
      info_out->keeps_one_sample = one_sample;
   }

   return progress;
}

bool
agx_nir_lower_tilebuffer_with_conversions(
   nir_shader *shader, struct agx_tilebuffer_layout *tib, uint8_t *colormasks,
   unsigned *bindless_base, nir_def *write_samples, bool *translucent,
   bool preserve_zero_mask, bool lower_srgb, bool lower_r11g11b10,
   bool ms_whole_sample, bool lower_g17p_formats, bool x_alpha_one)
{
   return agx_nir_lower_tilebuffer_with_conversions_info(
      shader, tib, colormasks, bindless_base, write_samples, translucent,
      preserve_zero_mask, lower_srgb, lower_r11g11b10, ms_whole_sample,
      lower_g17p_formats, x_alpha_one, false, NULL);
}

bool
agx_nir_lower_tilebuffer(nir_shader *shader, struct agx_tilebuffer_layout *tib,
                         uint8_t *colormasks, unsigned *bindless_base,
                         nir_def *write_samples, bool *translucent,
                         bool preserve_zero_mask, bool lower_g17p_formats)
{
   return agx_nir_lower_tilebuffer_with_conversions(
      shader, tib, colormasks, bindless_base, write_samples, translucent,
      preserve_zero_mask, false, false, false, lower_g17p_formats, false);
}
