/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "hk_shader.h"

/*
 * Direct3D 11/12 texture addressing converts normalized coordinates to
 * fixed-point integers where NaN maps to 0 (D3D11.3 Functional Specification
 * §3.2.3.1 / §7.18), so CLAMP_TO_EDGE / MIRROR_CLAMP_TO_EDGE sample texel 0
 * (0.0) on a NaN coordinate.
 *
 * Apple AGX hardware evaluates float clamp such that NaN falls through to the
 * upper edge (1.0 / texel N-1). For a 3D color-grading LUT sampled after
 * sharpening + LinearToPQ (log2 of slightly negative HDR values on silhouette
 * edges), NaN coordinates sample LUT(1,1,1) = pure white instead of black.
 *
 * Under hk_d3d_nan_texcoord (enabled for DXVK|vkd3d), sanitize floating-point
 * spatial texture coordinates that may be NaN using:
 *
 *    bcsel(fisnan(c), 0.0, c)
 *
 * This maps NaN -> 0.0 while preserving every finite and +-Inf coordinate
 * bit-for-bit (preserving REPEAT, MIRRORED_REPEAT, CLAMP_TO_EDGE on +-Inf,
 * and negative coordinates).
 *
 * A per-function (NaN, +Inf, -Inf) dataflow analysis skips coordinates that
 * cannot be NaN: interpolated UVs, uniforms, fsat and clamps. It tracks every
 * vector component on its own, through ALU instructions and phis, so a finite
 * component is not checked because another one of its vector may be NaN.
 *
 * Inputs and uniforms are assumed to hold finite values, and arithmetic on
 * finite values is assumed not to overflow.
 */

enum {
   NF_NAN = 1u << 0,
   NF_POS_INF = 1u << 1,
   NF_NEG_INF = 1u << 2,
   NF_ALL = NF_NAN | NF_POS_INF | NF_NEG_INF,
};

static uint8_t
float_nf_state(double v)
{
   if (isnan(v))
      return NF_NAN;
   if (isinf(v))
      return signbit(v) ? NF_NEG_INF : NF_POS_INF;
   return 0;
}

/* What each component of each SSA def may hold. */
struct nf_state {
   uint8_t *comp;   /* NF_* bits, for all components of all defs */
   uint32_t *first; /* def index -> its first component in comp */
};

static uint8_t *
def_nf_state(const struct nf_state *state, const nir_def *def)
{
   return &state->comp[state->first[def->index]];
}

static uint8_t
src_nf_state(const nir_src *src, unsigned comp, const struct nf_state *state)
{
   return def_nf_state(state, src->ssa)[comp];
}

static uint8_t
load_const_nf_state(const nir_load_const_instr *lc, unsigned comp)
{
   if (lc->def.bit_size != 16 && lc->def.bit_size != 32 &&
       lc->def.bit_size != 64)
      return 0;

   return float_nf_state(
      nir_const_value_as_float(lc->value[comp], lc->def.bit_size));
}

/* The state of the source components that component comp of the result reads:
 * one for a per-component source, all of them for a sized one (fdot). */
static uint8_t
alu_src_nf_state(const nir_alu_instr *alu, unsigned src, unsigned comp,
                 const struct nf_state *state)
{
   const uint8_t *def = def_nf_state(state, alu->src[src].src.ssa);
   const unsigned size = nir_op_infos[alu->op].input_sizes[src];
   if (size == 0)
      return def[alu->src[src].swizzle[comp]];

   uint8_t s = 0;
   for (unsigned c = 0; c < size; c++)
      s |= def[alu->src[src].swizzle[c]];
   return s;
}

static uint8_t
alu_srcs_nf_union(const nir_alu_instr *alu, unsigned comp,
                  const struct nf_state *state, unsigned first_src)
{
   uint8_t s = 0;
   for (unsigned i = first_src; i < nir_op_infos[alu->op].num_inputs; i++)
      s |= alu_src_nf_state(alu, i, comp, state);
   return s;
}

/* NIR fmin/fmax lower to IEEE minNum/maxNum on AGX: if either operand is
 * non-NaN, the result is never NaN, and clamping both sides with finite
 * bounds eliminates both NaN and +-Inf. NIR only promises that for an
 * instruction with nir_fp_preserve_nan, see preserve_clamped_nan(). */
static uint8_t
fmax_nf_state(uint8_t a, uint8_t b)
{
   uint8_t out = (a & b) & NF_NAN;
   out |= (a | b) & NF_POS_INF;
   if (((a & NF_NEG_INF) && (b & (NF_NEG_INF | NF_NAN))) ||
       ((b & NF_NEG_INF) && (a & (NF_NEG_INF | NF_NAN))))
      out |= NF_NEG_INF;
   return out;
}

static uint8_t
fmin_nf_state(uint8_t a, uint8_t b)
{
   uint8_t out = (a & b) & NF_NAN;
   out |= (a | b) & NF_NEG_INF;
   if (((a & NF_POS_INF) && (b & (NF_POS_INF | NF_NAN))) ||
       ((b & NF_POS_INF) && (a & (NF_POS_INF | NF_NAN))))
      out |= NF_POS_INF;
   return out;
}

static uint8_t
alu_nf_state(const nir_alu_instr *alu, unsigned comp,
             const struct nf_state *state)
{
   if (nir_op_is_vec(alu->op))
      return src_nf_state(&alu->src[comp].src, alu->src[comp].swizzle[0], state);

   switch (alu->op) {
   /* Always produces a finite float (on AGX, fsat(NaN) == 0.0 and
    * fsat(+-Inf) == 0.0 / 1.0). */
   case nir_op_fsat:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_i2f64:
   case nir_op_u2f64:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_b2f64:
   /* Integer / boolean results. */
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
      return 0;

   /* Operations that can produce NaN or +-Inf from finite inputs. */
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_fpow:
   case nir_op_fmod:
   case nir_op_frem:
   case nir_op_fsin:
   case nir_op_fcos:
      return NF_ALL;

   case nir_op_fmax:
   case nir_op_fmax_agx:
      return fmax_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           alu_src_nf_state(alu, 1, comp, state));

   case nir_op_fmin:
   case nir_op_fmin_agx:
      return fmin_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           alu_src_nf_state(alu, 1, comp, state));

   case nir_op_fclamp_pos:
      return fmax_nf_state(alu_src_nf_state(alu, 0, comp, state), 0);

   case nir_op_fabs: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      return (s & NF_NAN) | ((s & (NF_POS_INF | NF_NEG_INF)) ? NF_POS_INF : 0);
   }

   case nir_op_fneg: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      return (s & NF_NAN) | ((s & NF_POS_INF) ? NF_NEG_INF : 0) |
             ((s & NF_NEG_INF) ? NF_POS_INF : 0);
   }

   /* Selects propagate only from their value operands, not the condition. */
   case nir_op_bcsel:
   case nir_op_fcsel:
   case nir_op_fcsel_gt:
   case nir_op_fcsel_ge:
      return alu_srcs_nf_union(alu, comp, state, 1);

   /* Component-wise passthrough / rounding preserves exact non-finite kinds. */
   case nir_op_mov:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_f2f64:
      return alu_srcs_nf_union(alu, comp, state, 0);

   /* Arithmetic stays finite on finite inputs (normal UV scale/bias math),
    * but any +-Inf input can produce NaN (Inf - Inf, 0 * Inf, ffract(Inf)). */
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_ffract:
   case nir_op_fsign:
   case nir_op_flrp:
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
   case nir_op_fdot5:
   case nir_op_fdot8:
   case nir_op_fdot16:
   case nir_op_fdot2_replicated:
   case nir_op_fdot3_replicated:
   case nir_op_fdot4_replicated:
      return alu_srcs_nf_union(alu, comp, state, 0) ? NF_ALL : 0;

   default:
      /* Bitcasts, unpacks, and other integer-to-bit ops may produce arbitrary
       * bit patterns including NaN if reinterpreted as float. */
      return NF_ALL;
   }
}

static uint8_t
intrinsic_nf_state(const nir_intrinsic_instr *intr, unsigned comp,
                   const struct nf_state *state)
{
   switch (intr->intrinsic) {
   /* Standard rasterizer inputs, UBO/constant/preamble loads, and system
    * values used for normal UV computation. */
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_z:
   case nir_intrinsic_load_frag_coord_w:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_kernel_input:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_primitive_id:
      return 0;

   /* Derivatives and reductions can turn +-Inf into NaN (Inf - Inf). */
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return src_nf_state(&intr->src[0], comp, state) ? NF_ALL : 0;

   /* Pure lane moves preserve exact non-finite kinds from src[0]. */
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
      return src_nf_state(&intr->src[0], comp, state);

   default:
      /* SSBO, global, shared, scratch, image, and local-pixel loads may
       * contain arbitrary floats including NaN. */
      return NF_ALL;
   }
}

static uint8_t
instr_nf_state(const nir_instr *instr, unsigned comp,
               const struct nf_state *state)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return load_const_nf_state(nir_instr_as_load_const(instr), comp);
   case nir_instr_type_alu:
      return alu_nf_state(nir_instr_as_alu(instr), comp, state);
   case nir_instr_type_intrinsic:
      return intrinsic_nf_state(nir_instr_as_intrinsic(instr), comp, state);
   case nir_instr_type_tex:
      return NF_ALL;
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      uint8_t s = 0;
      nir_foreach_phi_src(src, phi)
         s |= src_nf_state(&src->src, comp, state);
      return s;
   }
   case nir_instr_type_undef:
      return NF_ALL;
   default:
      return 0;
   }
}

/* Without nir_fp_preserve_nan the result of a clamp is undefined for a NaN
 * operand, and nir_opt_algebraic may drop it: fmax(fsqrt(x), 0.0) becomes
 * fsqrt(x). The analysis counts on the clamp to remove the NaN, so make it a
 * requirement, which takes no instruction, unlike checking the coordinate. */
static bool
preserve_clamped_nan(nir_alu_instr *alu, const struct nf_state *state)
{
   switch (alu->op) {
   case nir_op_fsat:
   case nir_op_fclamp_pos:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      break;
   default:
      return false;
   }

   if (nir_alu_instr_is_nan_preserve(alu))
      return false;

   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (alu_srcs_nf_union(alu, c, state, 0) & NF_NAN) {
         alu->fp_math_ctrl |= nir_fp_preserve_nan;
         return true;
      }
   }

   return false;
}

static bool
tex_needs_coord_check(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
   case nir_texop_lod:
   case nir_texop_tex_prefetch:
      break;
   default:
      return false;
   }

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_BUF:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return false;
   default:
      return true;
   }
}

static bool
lower_impl(nir_function_impl *impl)
{
   nir_index_ssa_defs(impl);

   bool has_candidate_tex = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             tex_needs_coord_check(nir_instr_as_tex(instr))) {
            has_candidate_tex = true;
            break;
         }
      }
      if (has_candidate_tex)
         break;
   }

   if (!has_candidate_tex)
      return nir_no_progress(impl);

   struct nf_state state = {
      .first = malloc(impl->ssa_alloc * sizeof(*state.first)),
   };
   unsigned num_comps = 0;
   if (state.first) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def) {
               state.first[def->index] = num_comps;
               num_comps += def->num_components;
            }
         }
      }
      state.comp = calloc(num_comps, sizeof(*state.comp));
   }
   if (!state.comp) {
      free(state.first);
      return nir_no_progress(impl);
   }

   /* States only gain bits, so this ends, loop phis included. */
   bool changed;
   do {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;

            uint8_t *comps = def_nf_state(&state, def);
            for (unsigned c = 0; c < def->num_components; c++) {
               if (comps[c] == NF_ALL)
                  continue;

               const uint8_t next = comps[c] | instr_nf_state(instr, c, &state);
               changed |= next != comps[c];
               comps[c] = next;
            }
         }
      }
   } while (changed);

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            /* The checks this loop inserts are never visited: they go before
             * the current instruction. */
            progress |= preserve_clamped_nan(nir_instr_as_alu(instr), &state);
            continue;
         }

         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (!tex_needs_coord_check(tex))
            continue;

         int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (coord_idx < 0)
            continue;

         nir_def *coord = tex->src[coord_idx].src.ssa;
         if (coord->bit_size != 16 && coord->bit_size != 32)
            continue;

         /* nir_texop_lod (OpImageQueryLod) never carries an array layer
          * component in nir_tex_src_coord; every coord component is spatial. */
         const bool has_array_coord =
            tex->is_array && tex->op != nir_texop_lod;
         unsigned spatial_comps =
            tex->coord_components - (has_array_coord ? 1 : 0);
         if (!spatial_comps || spatial_comps > coord->num_components)
            continue;

         uint32_t sanitize_mask = 0;
         for (unsigned i = 0; i < spatial_comps; i++) {
            if (def_nf_state(&state, coord)[i] & NF_NAN)
               sanitize_mask |= BITFIELD_BIT(i);
         }

         if (!sanitize_mask)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *zero = nir_imm_floatN_t(&b, 0.0, coord->bit_size);
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < coord->num_components; i++) {
            nir_def *c = nir_channel(&b, coord, i);
            if (sanitize_mask & BITFIELD_BIT(i))
               c = nir_bcsel(&b, nir_fisnan(&b, c), zero, c);
            comps[i] = c;
         }

         nir_def *new_coord = nir_vec(&b, comps, coord->num_components);
         nir_src_rewrite(&tex->src[coord_idx].src, new_coord);
         progress = true;
      }
   }

   free(state.comp);
   free(state.first);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
hk_nir_lower_d3d_nan_texcoord(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      progress |= lower_impl(impl);
   }
   return progress;
}
