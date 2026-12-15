/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir_lower_vbo.h"

#include "aurora/compiler/agx_nir.h"
#include "aurora/layout/layout.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "util/bitset.h"
#include <stdlib.h>
#include "util/u_math.h"
#include "agx_abi.h"
#include "agx_linker.h"
#include "shader_enums.h"

struct ctx {
   const struct agx_velem_key *attribs;
   struct agx_robustness rs;
   bool dynamic_strides;
   bool native_raw;
};


/* G17P's general multiply-high encoding is not hardware-qualified yet, while
 * nir_opt_idiv_const lowers non-power-of-two udiv to multiply-high. Vertex
 * divisors are pipeline constants, so use exact binary long division composed
 * only of the already-grounded integer shift, compare/select and subtract
 * families. The remainder never underflows and every shifted divisor fits in
 * 32 bits by construction.
 */
static nir_def *
g17p_udiv_imm(nir_builder *b, nir_def *numerator, uint32_t divisor)
{
   assert(divisor != 0);

   if (util_is_power_of_two_or_zero(divisor))
      return nir_ushr_imm(b, numerator, util_logbase2(divisor));

   nir_def *remainder = numerator;
   nir_def *quotient = nir_imm_int(b, 0);

   for (int shift = __builtin_clz(divisor); shift >= 0; --shift) {
      const uint32_t shifted_divisor = divisor << shift;
      nir_def *ge = nir_uge(b, remainder, nir_imm_int(b, shifted_divisor));
      remainder = nir_bcsel(
         b, ge, nir_isub(b, remainder, nir_imm_int(b, shifted_divisor)),
         remainder);
      quotient = nir_ior(
         b, quotient,
         nir_bcsel(b, ge, nir_imm_int(b, UINT32_C(1) << shift),
                   nir_imm_int(b, 0)));
   }

   return quotient;
}

static bool
is_rgb10_a2(const struct util_format_description *desc)
{
   return desc->channel[0].shift == 0 && desc->channel[0].size == 10 &&
          desc->channel[1].shift == 10 && desc->channel[1].size == 10 &&
          desc->channel[2].shift == 20 && desc->channel[2].size == 10 &&
          desc->channel[3].shift == 30 && desc->channel[3].size == 2;
}

enum pipe_format
agx_vbo_internal_format(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   /* RGB10A2 formats are native for UNORM and unpacked otherwise */
   if (is_rgb10_a2(desc)) {
      if (desc->is_unorm)
         return PIPE_FORMAT_R10G10B10A2_UNORM;
      else
         return PIPE_FORMAT_R32_UINT;
   }

   /* R11G11B10F is native and special */
   if (format == PIPE_FORMAT_R11G11B10_FLOAT)
      return format;

   /* No other non-array formats handled */
   if (!desc->is_array)
      return PIPE_FORMAT_NONE;

   /* Otherwise look at one (any) channel */
   int idx = util_format_get_first_non_void_channel(format);
   if (idx < 0)
      return PIPE_FORMAT_NONE;

   /* We only handle RGB formats (we could do SRGB if we wanted though?) */
   if ((desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB) ||
       (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN))
      return PIPE_FORMAT_NONE;

   /* We have native 8-bit and 16-bit normalized formats */
   struct util_format_channel_description chan = desc->channel[idx];

   if (chan.normalized) {
      if (chan.size == 8)
         return desc->is_unorm ? PIPE_FORMAT_R8_UNORM : PIPE_FORMAT_R8_SNORM;
      else if (chan.size == 16)
         return desc->is_unorm ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R16_SNORM;
   }

   /* Otherwise map to the corresponding integer format */
   switch (chan.size) {
   case 64:
      /* Single-slot 64-bit formats (R64*, R64G64*) are fetched as pairs of
       * 32-bit words; dual-slot formats (R64G64B64*, R64G64B64A64*) consume
       * two vertex input locations and are not supported here.
       */
      return desc->nr_channels <= 2 ? PIPE_FORMAT_R32_UINT : PIPE_FORMAT_NONE;
   case 32:
      return PIPE_FORMAT_R32_UINT;
   case 16:
      return PIPE_FORMAT_R16_UINT;
   case 8:
      return PIPE_FORMAT_R8_UINT;
   default:
      return PIPE_FORMAT_NONE;
   }
}

bool
agx_vbo_format_is_raw_64bit(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   if (!desc || !desc->is_array ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       desc->layout != UTIL_FORMAT_LAYOUT_PLAIN)
      return false;

   int idx = util_format_get_first_non_void_channel(format);
   return idx >= 0 && desc->channel[idx].size == 64 && desc->nr_channels <= 2;
}

bool
agx_vbo_supports_format(enum pipe_format format)
{
   /* Gallium/GL may feed a 32-bit float input from a 64-bit format, which
    * needs u_vbuf conversion rather than raw 64-bit word loads.
    */
   return agx_vbo_internal_format(format) != PIPE_FORMAT_NONE &&
          !agx_vbo_format_is_raw_64bit(format);
}

/*
 * How G17P converts a vertex format. G17P has no fixed-function vertex fetch
 * and its LDDEV carries only an element width (8/16/32 bits), never a format.
 * Apple's G17P vertex programs (metal-nt -arch applegpu_g17p, one pipeline per
 * MTLVertexFormat) convert with a native ALU instruction straight after the
 * load, and only fall back to integer shifts and masks where no such
 * instruction exists:
 *
 *   8/16-bit UNORM/SNORM   LDDEV + `normflt` (two lanes per instruction)
 *   R10G10B10A2_UNORM,     LDDEV W32 + `unpack` (all lanes in one instruction)
 *   R11G11B10_FLOAT
 *   16-bit FLOAT/SINT/     LDDEV W16; the consumer reads the 16-bit half with
 *   UINT/[SU]SCALED        its own widening source (f16->f32, sext, zext,
 *                          int->float)
 *   8-bit integer/scaled,  shifts and masks (same as the software path)
 *   other 10:10:10:2
 *
 * On a G17P-class GPU (M5 Pro, applegpu_g17s), Apple's fetch of every code of
 * every lane of these formats is exact: correctly rounded c / (2^b - 1), SNORM
 * clamped to -1, exact half/11-bit float and integer values. The software
 * unpack computes u2f32(c) * fl(1 / (2^b - 1)) after lower_fdiv and is up to
 * 1 ULP off for some codes, so the native conversion is also the exact one.
 */
enum g17p_fetch {
   G17P_FETCH_SOFTWARE = 0,
   G17P_FETCH_NORMALIZED,
   G17P_FETCH_PACKED,
   G17P_FETCH_HALVES,
};

static enum g17p_fetch
g17p_fetch_class(const struct util_format_description *desc, int chan)
{
   if (is_rgb10_a2(desc))
      return desc->is_unorm ? G17P_FETCH_PACKED : G17P_FETCH_SOFTWARE;

   if (desc->format == PIPE_FORMAT_R11G11B10_FLOAT)
      return G17P_FETCH_PACKED;

   if (!desc->is_array || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return G17P_FETCH_SOFTWARE;

   const struct util_format_channel_description *c = &desc->channel[chan];
   if (c->type != UTIL_FORMAT_TYPE_UNSIGNED &&
       c->type != UTIL_FORMAT_TYPE_SIGNED && c->type != UTIL_FORMAT_TYPE_FLOAT)
      return G17P_FETCH_SOFTWARE;

   if (c->normalized && (c->size == 8 || c->size == 16))
      return G17P_FETCH_NORMALIZED;

   if (c->size == 16)
      return G17P_FETCH_HALVES;

   return G17P_FETCH_SOFTWARE;
}

/* Convert one 16-bit lane with the widening conversion its format needs. */
static nir_def *
g17p_convert_half(nir_builder *b, nir_def *half,
                  const struct util_format_channel_description *c,
                  unsigned bit_size)
{
   if (c->type == UTIL_FORMAT_TYPE_FLOAT)
      return nir_f2fN(b, half, bit_size);

   const bool is_signed = c->type == UTIL_FORMAT_TYPE_SIGNED;
   if (c->pure_integer)
      return is_signed ? nir_i2iN(b, half, bit_size)
                       : nir_u2uN(b, half, bit_size);

   return is_signed ? nir_i2fN(b, half, bit_size)
                    : nir_u2fN(b, half, bit_size);
}

static nir_def *
apply_swizzle_channel(nir_builder *b, nir_def *vec, unsigned swizzle,
                      bool is_int)
{
   switch (swizzle) {
   case PIPE_SWIZZLE_X:
      return nir_channel(b, vec, 0);
   case PIPE_SWIZZLE_Y:
      return nir_channel(b, vec, 1);
   case PIPE_SWIZZLE_Z:
      return nir_channel(b, vec, 2);
   case PIPE_SWIZZLE_W:
      return nir_channel(b, vec, 3);
   case PIPE_SWIZZLE_0:
      return nir_imm_intN_t(b, 0, vec->bit_size);
   case PIPE_SWIZZLE_1:
      return is_int ? nir_imm_intN_t(b, 1, vec->bit_size)
                    : nir_imm_floatN_t(b, 1.0, vec->bit_size);
   default:
      UNREACHABLE("Invalid swizzle channel");
   }
}

/*
 * Finalize a single-slot 64-bit vertex attribute load (R64*, R64G64*).
 * `raw` holds 2 or 4 little-endian 32-bit words already zeroed when OOB.
 * After nir_lower_io_lower_64bit_to_32 (and in the dynamic VS prolog),
 * load_input requests raw 32-bit halves; otherwise, pack 64-bit lanes.
 */
static nir_def *
finish_64bit_vbo_load(nir_builder *b, nir_intrinsic_instr *intr,
                      const struct util_format_description *desc, bool is_int,
                      nir_def *raw)
{
   assert(raw->bit_size == 32);
   assert(raw->num_components == desc->nr_channels * 2);
   assert(desc->nr_channels >= 1 && desc->nr_channels <= 2);

   nir_def *channels[4] = {NULL};

   if (intr->def.bit_size == 32) {
      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         unsigned c = nir_intrinsic_component(intr) + i;
         channels[i] =
            c < raw->num_components ? nir_channel(b, raw, c) : nir_imm_int(b, 0);
      }
   } else {
      assert(intr->def.bit_size == 64);
      nir_def *lanes[2];
      for (unsigned j = 0; j < desc->nr_channels; ++j) {
         lanes[j] = nir_pack_64_2x32_split(b, nir_channel(b, raw, 2 * j),
                                           nir_channel(b, raw, 2 * j + 1));
      }
      nir_def *vec64 = nir_vec(b, lanes, desc->nr_channels);

      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         unsigned c = nir_intrinsic_component(intr) + i;
         channels[i] =
            apply_swizzle_channel(b, vec64, desc->swizzle[c], is_int);
      }
   }

   return nir_vec(b, channels, intr->def.num_components);
}

/*
 * Fetch an attribute whose address or stride is not a multiple of the element
 * its format is loaded with (agx_velem_key::unaligned). The format's bytes are
 * loaded into words with byte loads, which have no alignment, and unpacked
 * like a native raw fetch. Exactly the attribute's bytes are loaded, so the
 * fetch stays within the binding where the aligned one would.
 */
static nir_def *
fetch_unaligned(nir_builder *b, const struct ctx *ctx,
                nir_intrinsic_instr *intr, const struct agx_velem_key *attrib,
                nir_def *base, nir_def *el, nir_def *oob)
{
   const enum pipe_format format = attrib->format;
   const unsigned size_B = util_format_get_blocksize(format);
   assert(!ctx->dynamic_strides && "unaligned attributes have a static stride");
   assert(size_B <= 16);

   /* The index is not clamped where soft fault zeroes a bad load, but a byte
    * load is not the load soft fault was relied on for: clamp it here too. */
   if (ctx->rs.level >= AGX_ROBUSTNESS_GL)
      el = nir_bcsel(b, oob, nir_imm_int(b, 0), el);

   nir_def *offset_B = nir_imul_imm(b, el, attrib->stride);
   nir_def *words[4];
   for (unsigned w = 0; w < DIV_ROUND_UP(size_B, 4); ++w) {
      const unsigned bytes = MIN2(size_B - 4 * w, 4);
      nir_def *at = nir_iadd_imm(b, offset_B, 4 * w);

      if (ctx->native_raw) {
         /* One packed W8 load of the word's bytes (agx_emit_load()). */
         words[w] = nir_load_constant_agx(
            b, 1, 32, base, at, .format = PIPE_FORMAT_R8_UINT,
            .base = bytes << AGX_NIR_MEMORY_PACKED_COUNT_SHIFT);
      } else {
         words[w] = nir_imm_int(b, 0);
         for (unsigned i = 0; i < bytes; ++i) {
            nir_def *byte =
               nir_load_constant_agx(b, 1, 32, base, nir_iadd_imm(b, at, i),
                                     .format = PIPE_FORMAT_R8_UINT);
            words[w] = nir_ior(b, words[w], nir_ishl_imm(b, byte, 8 * i));
         }
      }
   }

   nir_def *raw = nir_vec(b, words, DIV_ROUND_UP(size_B, 4));
   if (ctx->rs.level >= AGX_ROBUSTNESS_D3D)
      raw = nir_bcsel(b, oob, nir_imm_zero(b, raw->num_components, 32), raw);

   const bool is_int = util_format_is_pure_integer(format);
   const struct util_format_description *desc = util_format_description(format);
   int chan = util_format_get_first_non_void_channel(format);
   if (chan >= 0 && desc->channel[chan].size == 64)
      return finish_64bit_vbo_load(b, intr, desc, is_int, raw);

   const bool is_signed = util_format_is_pure_sint(format);
   nir_def *rgba = nir_format_unpack_rgba(b, raw, format);
   rgba = is_int ? (is_signed ? nir_i2iN(b, rgba, intr->def.bit_size)
                              : nir_u2uN(b, rgba, intr->def.bit_size))
                 : nir_f2fN(b, rgba, intr->def.bit_size);

   unsigned components[4] = {0};
   for (unsigned i = 0; i < intr->def.num_components; ++i)
      components[i] = nir_intrinsic_component(intr) + i;
   return nir_swizzle(b, rgba, components, intr->def.num_components);
}

static bool
pass(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct ctx *ctx = data;
   const struct agx_velem_key *attribs = ctx->attribs;
   b->cursor = nir_instr_remove(&intr->instr);

   nir_src *offset_src = nir_get_io_offset_src(intr);
   assert(nir_src_is_const(*offset_src) && "no attribute indirects");
   unsigned index = nir_intrinsic_base(intr) + nir_src_as_uint(*offset_src);

   /* Slots are compacted to the attributes the shader reads, so the caller
    * must have refused any shader reading more than AGX_MAX_ATTRIBS of them
    * (hk_compile_shader does). Reading attribs[] past that was the Fallout:
    * New Vegas new-game crash: DXVK's 18-attribute fixed-function vertex
    * shader fetched a garbage key from the stack here.
    */
   assert(index < AGX_MAX_ATTRIBS && "attribute slot beyond key capacity");

   struct agx_velem_key attrib = attribs[index];
   uint32_t stride = attrib.stride;

   const struct util_format_description *desc =
      util_format_description(attrib.format);
   int chan = util_format_get_first_non_void_channel(attrib.format);
   assert(chan >= 0);

   bool is_float = desc->channel[chan].type == UTIL_FORMAT_TYPE_FLOAT;
   bool is_unsigned = desc->channel[chan].type == UTIL_FORMAT_TYPE_UNSIGNED;
   bool is_signed = desc->channel[chan].type == UTIL_FORMAT_TYPE_SIGNED;
   bool is_fixed = desc->channel[chan].type == UTIL_FORMAT_TYPE_FIXED;
   bool is_int = util_format_is_pure_integer(attrib.format);

   assert((is_float ^ is_unsigned ^ is_signed ^ is_fixed) && "Invalid format");
   (void)is_float;

   enum pipe_format interchange_format = agx_vbo_internal_format(attrib.format);
   assert(interchange_format != PIPE_FORMAT_NONE);

   const bool is_64 = desc->channel[chan].size == 64;
   unsigned interchange_align = util_format_get_blocksize(interchange_format);
   unsigned interchange_comps = util_format_get_nr_components(attrib.format);
   if (is_64)
      interchange_comps *= 2;

   /* In the hardware, uint formats zero-extend and float formats convert.
    * However, non-uint formats using a uint interchange format shouldn't be
    * zero extended.
    */
   unsigned interchange_register_size =
      is_64 || (util_format_is_pure_uint(interchange_format) &&
                !util_format_is_pure_uint(attrib.format))
         ? (interchange_align * 8)
         : intr->def.bit_size;

   /* Non-UNORM R10G10B10A2 loaded as a scalar and unpacked */
   if (interchange_format == PIPE_FORMAT_R32_UINT && !desc->is_array)
      interchange_comps = 1;

   /* Calculate the element to fetch the vertex for. Divide the instance ID by
    * the divisor for per-instance data. Divisor=0 specifies per-vertex data.
    */
   nir_def *el;
   if (attrib.instanced) {
      if (attrib.divisor > 0) {
         nir_def *instance_id = nir_load_instance_id(b);
         el = ctx->native_raw
                 ? g17p_udiv_imm(b, instance_id, attrib.divisor)
                 : nir_udiv_imm(b, instance_id, attrib.divisor);
      } else {
         el = nir_imm_int(b, 0);
      }

      el = nir_iadd(b, el, nir_load_base_instance(b));

      BITSET_SET(b->shader->info.system_values_read,
                 SYSTEM_VALUE_BASE_INSTANCE);
   } else {
      el = nir_load_vertex_id(b);
   }

   /* VBO bases are per-attribute, otherwise they're per-buffer. This allows
    * memory sinks to work properly with robustness, allows folding
    * the src_offset into the VBO base to save an add in the shader, and reduces
    * the size of the vertex fetch key. That last piece allows reusing a linked
    * VS with both separate and interleaved attributes.
    */
   nir_def *buf_handle = nir_imm_int(b, index);

   /* Robustness is handled at the ID level */
   nir_def *bounds = nir_load_attrib_clamp_agx(b, buf_handle);
   nir_def *oob = nir_ult(b, bounds, el);

   /* Native vec3/vec4 fetches use the explicit zero-result path already used
    * for scalar and vec2 fetches rather than redirecting base to 0x0, so
    * zeroing an invalid attribute never depends on soft-fault zero fill.
    * When soft faults are enabled, the OOB load itself is still fault-safe,
    * so the element index need not be clamped before stride multiplication;
    * leaving it unclamped also lets same-binding attributes share el * stride.
    */
   const bool can_soft_fault = ctx->rs.soft_fault;
   const bool rs_address_fixup =
      interchange_comps > 2 && can_soft_fault && !ctx->native_raw;

   /* We clamp to handle GL robustness. This should be optimized further.
    * However, with the fix up after the load for D3D robustness, we don't need
    * this clamp if we can ignore the fault.
    */
   if (ctx->rs.level >= AGX_ROBUSTNESS_GL &&
       !(ctx->rs.level >= AGX_ROBUSTNESS_D3D && can_soft_fault)) {

      el = nir_bcsel(b, oob, nir_imm_int(b, 0), el);
   }

   nir_def *base = nir_load_vbo_base_agx(b, buf_handle);

   if (attrib.unaligned) {
      nir_def_rewrite_uses(
         &intr->def, fetch_unaligned(b, ctx, intr, &attrib, base, el, oob));
      return true;
   }

   assert((stride % interchange_align) == 0 && "must be aligned");

   unsigned stride_el = stride / interchange_align;
   unsigned shift = 0;

   /* Try to use the small shift on the load itself when possible. This can save
    * an instruction. Shifts are only available for regular interchange formats,
    * i.e. the set of formats that support masking.
    */
   if ((stride_el == 2 || stride_el == 4) &&
       ail_isa_format_supports_mask((enum ail_isa_format)interchange_format)) {

      shift = util_logbase2(stride_el);
      stride_el = 1;
   }

   nir_def *stride_el_def = nir_imm_int(b, stride_el);
   if (ctx->dynamic_strides) {
      assert(stride_el == 0);
      unsigned stride_slot = index;
      if (attrib.has_binding) {
         for (unsigned prev = 0; prev < index; ++prev) {
            const struct agx_velem_key *p = &attribs[prev];
            if (!p->has_binding || p->binding != attrib.binding ||
                p->unaligned || !p->format)
               continue;
            enum pipe_format p_ifmt = agx_vbo_internal_format(p->format);
            if (p_ifmt != PIPE_FORMAT_NONE &&
                util_format_get_blocksize(p_ifmt) == interchange_align) {
               stride_slot = prev;
               break;
            }
         }
      }
      stride_el_def =
         nir_load_vbo_stride_agx(b, nir_imm_int(b, stride_slot));
   }

   nir_def *stride_offset_el = nir_imul(b, el, stride_el_def);

   /* Fixing up the address is expected to be profitable for vec3 and above, as
    * it requires 2 instructions. It is implemented with a 64GiB carveout at the
    * bottom of memory, using soft fault to return zeroes.
    */
   if (ctx->rs.level >= AGX_ROBUSTNESS_D3D && rs_address_fixup) {
      base = nir_bcsel(b, oob, nir_imm_int64(b, 0), base);
   }


   /* G17P formats with a native conversion (g17p_fetch_class above). The
    * load keeps the software path's element size and index, so the address
    * math is unchanged; only the conversion after it differs.
    */
   const enum g17p_fetch fetch =
      ctx->native_raw ? g17p_fetch_class(desc, chan) : G17P_FETCH_SOFTWARE;
   if (fetch != G17P_FETCH_SOFTWARE) {
      const unsigned count = util_format_get_nr_components(attrib.format);
      nir_def *value;

      if (fetch == G17P_FETCH_HALVES) {
         /* One W16 LDDEV of every lane into consecutive halves, exactly the
          * load the software path emits; each half is then read directly by
          * its widening conversion. */
         nir_def *raw = nir_load_constant_agx(
            b, DIV_ROUND_UP(count, 2), 32, base, stride_offset_el,
            .format = PIPE_FORMAT_R16_UINT,
            .base = shift | (count << AGX_NIR_MEMORY_PACKED_COUNT_SHIFT));
         if (ctx->rs.level >= AGX_ROBUSTNESS_D3D && !rs_address_fixup)
            raw = nir_bcsel(b, oob, nir_imm_zero(b, raw->num_components, 32),
                            raw);

         nir_def *lanes[4];
         for (unsigned c = 0; c < count; ++c) {
            nir_def *word = nir_channel(b, raw, c / 2);
            nir_def *half = (c & 1) ? nir_unpack_32_2x16_split_y(b, word)
                                    : nir_unpack_32_2x16_split_x(b, word);
            lanes[c] = g17p_convert_half(b, half, &desc->channel[c],
                                         intr->def.bit_size);
         }
         value = nir_vec(b, lanes, count);
      } else {
         /* A load in the normalized or packed format itself: the backend
          * emits the raw-width LDDEV followed by `normflt` or `unpack`
          * (agx_emit_load). Every such conversion maps 0 to 0.0, so the
          * robustness select may follow it. */
         const enum pipe_format load_format =
            agx_vbo_internal_format(attrib.format);
         const unsigned load_count =
            fetch == G17P_FETCH_PACKED
               ? (load_format == PIPE_FORMAT_R11G11B10_FLOAT ? 3 : 4)
               : count;
         value = nir_load_constant_agx(b, load_count, 32, base,
                                       stride_offset_el, .format = load_format,
                                       .base = shift);
         if (ctx->rs.level >= AGX_ROBUSTNESS_D3D && !rs_address_fixup)
            value = nir_bcsel(b, oob, nir_imm_zero(b, load_count, 32), value);
         value = nir_f2fN(b, value, intr->def.bit_size);
      }

      nir_def *channels[4] = {NULL};
      for (unsigned i = 0; i < intr->num_components; ++i) {
         unsigned c = nir_intrinsic_component(intr) + i;
         channels[i] =
            apply_swizzle_channel(b, value, desc->swizzle[c], is_int);
      }

      nir_def_rewrite_uses(&intr->def,
                           nir_vec(b, channels, intr->num_components));
      return true;
   }

   /* Native G17P LDDEV returns packed raw bytes/halves. Keep one word for
    * RGBA8 even at byte-aligned base/stride (Apple packed_uchar4 stride5,
    * offset1 witness), then perform Vulkan format conversion explicitly for
    * the formats without a native conversion (8-bit integer and scaled
    * channels, non-UNORM 10:10:10:2). */
   if (ctx->native_raw && (!desc->is_array || desc->channel[chan].size < 32)) {
      const unsigned bits = desc->is_array ? desc->channel[chan].size : 32;
      const unsigned count = desc->is_array ? desc->nr_channels : 1;
      assert((bits == 8 || bits == 16 || bits == 32) && count <= 4);
      enum pipe_format raw_format = bits == 8 ? PIPE_FORMAT_R8_UINT :
                                    bits == 16 ? PIPE_FORMAT_R16_UINT :
                                                 PIPE_FORMAT_R32_UINT;
      nir_def *raw = nir_load_constant_agx(
         b, DIV_ROUND_UP(bits * count, 32), 32, base, stride_offset_el,
         .format = raw_format,
         .base = shift | (count << AGX_NIR_MEMORY_PACKED_COUNT_SHIFT));
      if (ctx->rs.level >= AGX_ROBUSTNESS_D3D && !rs_address_fixup)
         raw = nir_bcsel(b, oob, nir_imm_zero(b, raw->num_components, 32), raw);

      nir_def *rgba = nir_format_unpack_rgba(b, raw, attrib.format);
      rgba = is_int ? (is_signed ? nir_i2iN(b, rgba, intr->def.bit_size)
                                 : nir_u2uN(b, rgba, intr->def.bit_size))
                    : nir_f2fN(b, rgba, intr->def.bit_size);
      unsigned components[4];
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         components[i] = nir_intrinsic_component(intr) + i;
      nir_def_rewrite_uses(&intr->def,
                          nir_swizzle(b, rgba, components,
                                      intr->def.num_components));
      return true;
   }

   /* Load the raw vector */
   nir_def *memory = nir_load_constant_agx(
      b, interchange_comps, interchange_register_size, base, stride_offset_el,
      .format = interchange_format, .base = shift);

   /* For scalar loads, it's faster to fix up the output than the address. */
   if (ctx->rs.level >= AGX_ROBUSTNESS_D3D && !rs_address_fixup) {
      nir_def *zero = nir_imm_zero(b, memory->num_components, memory->bit_size);
      memory = nir_bcsel(b, oob, zero, memory);
   }

   if (is_64) {
      nir_def_rewrite_uses(
         &intr->def, finish_64bit_vbo_load(b, intr, desc, is_int, memory));
      return true;
   }

   unsigned dest_size = intr->def.bit_size;

   /* Unpack but do not convert non-native non-array formats */
   if (is_rgb10_a2(desc) && interchange_format == PIPE_FORMAT_R32_UINT) {
      unsigned bits[] = {10, 10, 10, 2};

      if (is_signed)
         memory = nir_format_unpack_sint(b, memory, bits, 4);
      else
         memory = nir_format_unpack_uint(b, memory, bits, 4);
   }

   if (desc->channel[chan].normalized) {
      /* 8/16-bit normalized formats are native, others converted here */
      if (is_rgb10_a2(desc) && is_signed) {
         unsigned bits[] = {10, 10, 10, 2};
         memory = nir_format_snorm_to_float(b, memory, bits);
      } else if (desc->channel[chan].size == 32) {
         assert(desc->is_array && "no non-array 32-bit norm formats");
         unsigned bits[] = {32, 32, 32, 32};

         if (is_signed)
            memory = nir_format_snorm_to_float(b, memory, bits);
         else
            memory = nir_format_unorm_to_float(b, memory, bits);
      }
   } else if (desc->channel[chan].pure_integer) {
      /* Zero-extension is native, may need to sign extend */
      if (is_signed)
         memory = nir_i2iN(b, memory, dest_size);
   } else {
      if (is_unsigned)
         memory = nir_u2fN(b, memory, dest_size);
      else if (is_signed || is_fixed)
         memory = nir_i2fN(b, memory, dest_size);
      else
         memory = nir_f2fN(b, memory, dest_size);

      /* 16.16 fixed-point weirdo GL formats need to be scaled */
      if (is_fixed) {
         assert(desc->is_array && desc->channel[chan].size == 32);
         assert(dest_size == 32 && "overflow if smaller");
         memory = nir_fmul_imm(b, memory, 1.0 / 65536.0);
      }
   }

   /* We now have a properly formatted vector of the components in memory. Apply
    * the format swizzle forwards to trim/pad/reorder as needed.
    */
   nir_def *channels[4] = {NULL};

   for (unsigned i = 0; i < intr->num_components; ++i) {
      unsigned c = nir_intrinsic_component(intr) + i;
      channels[i] = apply_swizzle_channel(b, memory, desc->swizzle[c], is_int);
   }

   nir_def *logical = nir_vec(b, channels, intr->num_components);
   nir_def_rewrite_uses(&intr->def, logical);
   return true;
}

struct vbo_coalesce_item {
   nir_intrinsic_instr *intr;
   unsigned index;
   uint16_t offset;
   uint8_t size_B;
   uint8_t format;
   uint8_t binding;
   uint16_t stride;
   uint32_t divisor;
   bool instanced;
};

static bool
vbo_attrib_coalesce_eligible(const struct agx_velem_key *a, uint8_t *size_out)
{
   if (!a->has_binding || !a->has_offset || a->unaligned ||
       a->stride < 4 || (a->stride & 3u) != 0)
      return false;

   enum pipe_format fmt = a->format;
   if (agx_vbo_internal_format(fmt) == PIPE_FORMAT_NONE ||
       agx_vbo_format_is_raw_64bit(fmt))
      return false;

   const struct util_format_description *desc = util_format_description(fmt);
   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return false;

   int chan = util_format_get_first_non_void_channel(fmt);
   if (chan < 0)
      return false;

   if (desc->channel[chan].type == UTIL_FORMAT_TYPE_FIXED)
      return false;
   if (desc->channel[chan].normalized && desc->channel[chan].size == 32)
      return false;

   unsigned size_B = util_format_get_blocksize(fmt);
   if (size_B == 0 || size_B > 16 || (uint32_t)a->offset + size_B > a->stride)
      return false;

   /* Require either 4-byte alignment or containment within a single 32-bit word
    * so unpacking never crosses a 32-bit word boundary at a sub-word offset.
    */
   if ((a->offset & 3u) != 0 &&
       (a->offset / 4u) != ((a->offset + size_B - 1u) / 4u))
      return false;

   *size_out = (uint8_t)size_B;
   return true;
}

static int
vbo_item_cmp(const void *a_, const void *b_)
{
   const struct vbo_coalesce_item *a = a_;
   const struct vbo_coalesce_item *b = b_;
   if (a->binding != b->binding)
      return (int)a->binding - (int)b->binding;
   if (a->stride != b->stride)
      return (int)a->stride - (int)b->stride;
   if (a->instanced != b->instanced)
      return (int)a->instanced - (int)b->instanced;
   if (a->divisor != b->divisor)
      return a->divisor < b->divisor ? -1 : 1;
   if (a->offset != b->offset)
      return (int)a->offset - (int)b->offset;
   return (int)a->index - (int)b->index;
}

static nir_def *
unpack_coalesced_attrib(nir_builder *b, nir_intrinsic_instr *intr,
                        enum pipe_format fmt, uint32_t rel_off, uint8_t size_B,
                        nir_def *chunk_vec)
{
   const struct util_format_description *desc = util_format_description(fmt);
   int chan = util_format_get_first_non_void_channel(fmt);
   const bool is_int = util_format_is_pure_integer(fmt);
   const bool is_signed = util_format_is_pure_sint(fmt);
   const unsigned w0 = rel_off / 4u;
   const unsigned sub = rel_off & 3u;

   assert(nir_intrinsic_component(intr) + intr->def.num_components <= 4);

   /* Direct 32-bit array formats need zero bit unpacking. */
   if (sub == 0 && desc->is_array && desc->channel[chan].size == 32 &&
       !desc->channel[chan].normalized) {
      nir_def *mem_chans[4] = {NULL};
      for (unsigned c = 0; c < desc->nr_channels; ++c)
         mem_chans[c] = nir_channel(b, chunk_vec, w0 + c);
      nir_def *mem = nir_vec(b, mem_chans, desc->nr_channels);
      unsigned dest_size = intr->def.bit_size;
      if (is_int) {
         mem = is_signed ? nir_i2iN(b, mem, dest_size)
                         : nir_u2uN(b, mem, dest_size);
      } else if (desc->channel[chan].type == UTIL_FORMAT_TYPE_UNSIGNED) {
         mem = nir_u2fN(b, mem, dest_size);
      } else if (desc->channel[chan].type == UTIL_FORMAT_TYPE_SIGNED) {
         mem = nir_i2fN(b, mem, dest_size);
      } else {
         mem = nir_f2fN(b, mem, dest_size);
      }
      nir_def *out_chans[4] = {NULL};
      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         unsigned c = nir_intrinsic_component(intr) + i;
         out_chans[i] = apply_swizzle_channel(b, mem, desc->swizzle[c], is_int);
      }
      return nir_vec(b, out_chans, intr->def.num_components);
   }

   nir_def *raw;
   if (sub == 0) {
      unsigned n_w = DIV_ROUND_UP(size_B, 4u);
      nir_def *w[4] = {NULL};
      for (unsigned i = 0; i < n_w; ++i)
         w[i] = nir_channel(b, chunk_vec, w0 + i);
      raw = nir_vec(b, w, n_w);
   } else {
      raw = nir_ushr_imm(b, nir_channel(b, chunk_vec, w0), 8u * sub);
   }

   nir_def *rgba = nir_format_unpack_rgba(b, raw, fmt);
   rgba = is_int ? (is_signed ? nir_i2iN(b, rgba, intr->def.bit_size)
                              : nir_u2uN(b, rgba, intr->def.bit_size))
                 : nir_f2fN(b, rgba, intr->def.bit_size);
   unsigned comps[4] = {0};
   for (unsigned i = 0; i < intr->def.num_components; ++i)
      comps[i] = nir_intrinsic_component(intr) + i;
   return nir_swizzle(b, rgba, comps, intr->def.num_components);
}

static bool
coalesce_interleaved_vbos_in_block(nir_builder *b, nir_block *block,
                                   const struct ctx *ctx)
{
   if (!ctx->native_raw || ctx->dynamic_strides ||
       ctx->rs.level > AGX_ROBUSTNESS_GL)
      return false;

   struct vbo_coalesce_item items[AGX_MAX_ATTRIBS * 4];
   unsigned count = 0;

   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_input)
         continue;
      if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
         continue;
      nir_src *offset_src = nir_get_io_offset_src(intr);
      if (!nir_src_is_const(*offset_src))
         continue;
      unsigned index = nir_intrinsic_base(intr) + nir_src_as_uint(*offset_src);
      if (index >= AGX_MAX_ATTRIBS || count >= ARRAY_SIZE(items))
         continue;

      const struct agx_velem_key *a = &ctx->attribs[index];
      uint8_t size_B = 0;
      if (!vbo_attrib_coalesce_eligible(a, &size_B))
         continue;

      items[count++] = (struct vbo_coalesce_item){
         .intr = intr,
         .index = index,
         .offset = a->offset,
         .size_B = size_B,
         .format = a->format,
         .binding = a->binding,
         .stride = a->stride,
         .divisor = a->divisor,
         .instanced = a->instanced,
      };
   }

   if (count < 2)
      return false;

   qsort(items, count, sizeof(items[0]), vbo_item_cmp);

   bool progress = false;
   unsigned g_start = 0;
   while (g_start < count) {
      unsigned g_end = g_start + 1;
      while (g_end < count &&
             items[g_end].binding == items[g_start].binding &&
             items[g_end].stride == items[g_start].stride &&
             items[g_end].instanced == items[g_start].instanced &&
             items[g_end].divisor == items[g_start].divisor)
         g_end++;

      if (g_end - g_start < 2) {
         g_start = g_end;
         continue;
      }

      /* Plan 32-bit-aligned chunks up to 16 bytes (one R32_UINTx4 load) first
       * so we know the exact group anchor and max-end attribute.
       */
      struct {
         unsigned start_idx;
         unsigned end_idx;
         uint32_t off;
         uint32_t end_B;
      } chunks[AGX_MAX_ATTRIBS];
      unsigned num_chunks = 0;

      unsigned c_start = g_start;
      while (c_start < g_end && num_chunks < ARRAY_SIZE(chunks)) {
         if ((items[c_start].offset & 3u) != 0) {
            c_start++;
            continue;
         }

         const uint32_t chunk_off = items[c_start].offset;
         uint32_t max_end = chunk_off + items[c_start].size_B;
         unsigned best_end_idx = c_start;
         uint32_t best_chunk_end = 0;
         uint32_t seen_mask = 1u << items[c_start].index;

         if ((max_end & 3u) == 0)
            best_chunk_end = max_end;

         unsigned j = c_start + 1;
         while (j < g_end) {
            uint32_t cand_end =
               MAX2(max_end, (uint32_t)items[j].offset + items[j].size_B);
            if (cand_end - chunk_off > 16u)
               break;
            max_end = cand_end;
            seen_mask |= 1u << items[j].index;
            if ((max_end & 3u) == 0 && util_bitcount(seen_mask) >= 2) {
               best_end_idx = j;
               best_chunk_end = max_end;
            }
            j++;
         }

         if (best_chunk_end == 0 || best_end_idx == c_start) {
            c_start++;
            continue;
         }

         chunks[num_chunks].start_idx = c_start;
         chunks[num_chunks].end_idx = best_end_idx;
         chunks[num_chunks].off = chunk_off;
         chunks[num_chunks].end_B = best_chunk_end;
         num_chunks++;
         c_start = best_end_idx + 1;
      }

      if (num_chunks == 0) {
         g_start = g_end;
         continue;
      }

      /* Find the attribute across all committed chunks with the largest
       * (offset + size_B) for exact GL robustness clamping and base validation.
       */
      unsigned anchor_item = chunks[0].start_idx;
      unsigned max_end_item = chunks[0].start_idx;
      uint32_t group_max_end =
         items[max_end_item].offset + items[max_end_item].size_B;
      for (unsigned ci = 0; ci < num_chunks; ++ci) {
         for (unsigned k = chunks[ci].start_idx; k <= chunks[ci].end_idx; ++k) {
            uint32_t end_k = items[k].offset + items[k].size_B;
            if (end_k > group_max_end) {
               group_max_end = end_k;
               max_end_item = k;
            }
         }
      }

      const uint16_t stride = items[g_start].stride;
      const uint32_t stride_words = stride / 4u;
      const uint32_t group_base_off = chunks[0].off;

      /* Place shared base/index/clamp at the top of the block so they strictly
       * dominate every participating load_input regardless of slot order.
       */
      b->cursor = nir_before_block_after_phis(block);

      nir_def *group_base =
         nir_load_vbo_base_agx(b, nir_imm_int(b, items[anchor_item].index));
      nir_def *group_el;
      if (items[g_start].instanced) {
         if (items[g_start].divisor > 0) {
            nir_def *instance_id = nir_load_instance_id(b);
            group_el = items[g_start].divisor > 1
                          ? g17p_udiv_imm(b, instance_id,
                                          items[g_start].divisor)
                          : instance_id;
         } else {
            group_el = nir_imm_int(b, 0);
         }
         group_el = nir_iadd(b, group_el, nir_load_base_instance(b));
         BITSET_SET(b->shader->info.system_values_read,
                    SYSTEM_VALUE_BASE_INSTANCE);
      } else {
         group_el = nir_load_vertex_id(b);
      }

      /* Caller invariant for coalescing: all attributes sharing a binding key
       * reside in the same contiguous backing buffer with identical stride and
       * identical attrib_clamp counts (enforced by
       * agx_populate_velem_coalesce_keys() matching agx_calculate_vbo_clamp()),
       * so when in-bounds attrib_base[k] == group_base + (offset[k] - group_base_off)
       * and every attribute in the group shares the exact same valid index range. Verify hi_base == group_base + delta to catch
       * undersized buffers where max_end_item clamped to AGX_ZERO_PAGE_ADDRESS
       * (or any base mismatch), and fall back to AGX_ZERO_PAGE_ADDRESS with
       * vertex 0: every chunk ends at <= stride <= 65532 < AGX_ZERO_PAGE_SIZE,
       * so every chunk read stays strictly inside the 64 KiB zero page.
       */
      if (ctx->rs.level >= AGX_ROBUSTNESS_GL) {
         STATIC_ASSERT(UINT16_MAX < AGX_ZERO_PAGE_SIZE);
         nir_def *max_idx = nir_load_attrib_clamp_agx(
            b, nir_imm_int(b, items[max_end_item].index));
         nir_def *oob = nir_ult(b, max_idx, group_el);
         if (items[max_end_item].index != items[anchor_item].index) {
            nir_def *hi_base = nir_load_vbo_base_agx(
               b, nir_imm_int(b, items[max_end_item].index));
            uint64_t delta = items[max_end_item].offset - group_base_off;
            nir_def *aligned_ok =
               nir_ieq(b, hi_base, nir_iadd_imm(b, group_base, delta));
            group_base = nir_bcsel(b, aligned_ok, group_base,
                                   nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
            oob = nir_ior(b, oob, nir_inot(b, aligned_ok));
         }
         group_el = nir_bcsel(b, oob, nir_imm_int(b, 0), group_el);
      }

      nir_def *group_word_idx = NULL;

      for (unsigned ci = 0; ci < num_chunks; ++ci) {
         const unsigned n_words = (chunks[ci].end_B - chunks[ci].off) / 4u;
         assert(n_words >= 1 && n_words <= 4);

         /* Emit each chunk load immediately before its earliest participating
          * load_input so it dominates every consumer in the chunk.
          */
         nir_intrinsic_instr *first_intr = items[chunks[ci].start_idx].intr;
         for (unsigned k = chunks[ci].start_idx + 1; k <= chunks[ci].end_idx;
              ++k) {
            if (items[k].intr->instr.index < first_intr->instr.index)
               first_intr = items[k].intr;
         }

         uint32_t rel_words = (chunks[ci].off - group_base_off) / 4u;
         nir_def *offset_el;
         unsigned shift = 0;
         if (num_chunks == 1 && rel_words == 0 &&
             (stride_words == 2u || stride_words == 4u)) {
            shift = util_logbase2(stride_words);
            offset_el = group_el;
         } else {
            if (!group_word_idx) {
               b->cursor = nir_after_def(group_el);
               group_word_idx = nir_imul_imm(b, group_el, stride_words);
            }
            b->cursor = nir_before_instr(&first_intr->instr);
            offset_el = rel_words ? nir_iadd_imm(b, group_word_idx, rel_words)
                                  : group_word_idx;
         }

         b->cursor = nir_before_instr(&first_intr->instr);
         nir_def *loaded = nir_load_constant_agx(
            b, n_words, 32, group_base, offset_el,
            .format = PIPE_FORMAT_R32_UINT, .base = shift);

         for (unsigned k = chunks[ci].start_idx; k <= chunks[ci].end_idx; ++k) {
            b->cursor = nir_before_instr(&items[k].intr->instr);
            nir_def *val = unpack_coalesced_attrib(
               b, items[k].intr, items[k].format,
               items[k].offset - chunks[ci].off, items[k].size_B, loaded);
            nir_def_rewrite_uses(&items[k].intr->def, val);
            nir_instr_remove(&items[k].intr->instr);
         }

         progress = true;
      }

      g_start = g_end;
   }

   return progress;
}

static bool
lower_vbo(nir_shader *shader, const struct agx_velem_key *attribs,
          struct agx_robustness robustness, bool dynamic_strides, bool native_raw)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   /* To implement null vertex buffer descriptors, we need either soft fault or
    * GL robustness with a vertex buffer at 0x0.
    */
   if (!robustness.soft_fault) {
      robustness.level = MAX2(robustness.level, AGX_ROBUSTNESS_GL);
   }

   struct ctx ctx = {
      .attribs = attribs,
      .rs = robustness,
      .dynamic_strides = dynamic_strides,
      .native_raw = native_raw,
   };

   bool progress = false;
   if (ctx.native_raw && !ctx.dynamic_strides &&
       ctx.rs.level <= AGX_ROBUSTNESS_GL) {
      nir_foreach_function_impl(impl, shader) {
         nir_metadata_require(impl, nir_metadata_instr_index);
         nir_builder b = nir_builder_create(impl);
         bool impl_progress = false;
         nir_foreach_block(block, impl) {
            impl_progress |= coalesce_interleaved_vbos_in_block(&b, block, &ctx);
         }
         if (impl_progress) {
            nir_progress(true, impl, nir_metadata_control_flow);
            progress = true;
         }
      }
   }

   progress |= nir_shader_intrinsics_pass(shader, pass, nir_metadata_control_flow,
                                          &ctx);
   return progress;
}

bool
agx_nir_lower_vbo(nir_shader *shader, const struct agx_velem_key *attribs,
                  struct agx_robustness robustness, bool dynamic_strides)
{
   return lower_vbo(shader, attribs, robustness, dynamic_strides, false);
}

/* Lower vertex inputs using raw device loads. Callers that populate
 * has_binding / has_offset to enable interleaved VBO coalescing MUST ensure
 * every attribute sharing a binding key resides in the same backing buffer
 * with identical stride and identical agx_calculate_vbo_clamp() counts.
 */
bool
agx_nir_lower_vbo_raw(nir_shader *shader, const struct agx_velem_key *attribs,
                      struct agx_robustness robustness, bool dynamic_strides)
{
   return lower_vbo(shader, attribs, robustness, dynamic_strides, true);
}
