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
 * and negative coordinates). A lightweight per-function (NaN, +Inf, -Inf)
 * dataflow pass skips standard interpolated-UV / UBO / fsat / clamped
 * coordinates so normal 2D and finite-clamped 3D LUT lookups incur zero extra
 * instructions while still sanitizing unclamped or Inf-to-NaN chains.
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

static uint8_t
load_const_nf_state(const nir_load_const_instr *lc)
{
   if (lc->def.bit_size != 16 && lc->def.bit_size != 32 &&
       lc->def.bit_size != 64)
      return 0;

   uint8_t s = 0;
   for (unsigned i = 0; i < lc->def.num_components; i++)
      s |= float_nf_state(nir_const_value_as_float(lc->value[i], lc->def.bit_size));
   return s;
}

static uint8_t
scalar_nf_state(nir_def *def, unsigned comp, const uint8_t *state)
{
   nir_scalar s = nir_scalar_resolved(def, comp);
   if (nir_def_instr(s.def)->type == nir_instr_type_load_const) {
      if (s.def->bit_size != 16 && s.def->bit_size != 32 &&
          s.def->bit_size != 64)
         return 0;
      return float_nf_state(nir_scalar_as_float(s));
   }
   return state[s.def->index];
}

static uint8_t
alu_src_nf_state(const nir_alu_instr *alu, unsigned src_idx,
                 const uint8_t *state)
{
   const unsigned comps = nir_ssa_alu_instr_src_components(alu, src_idx);
   uint8_t s = 0;
   for (unsigned c = 0; c < comps; c++) {
      s |= scalar_nf_state(alu->src[src_idx].src.ssa,
                           alu->src[src_idx].swizzle[c], state);
   }
   return s;
}

static uint8_t
alu_srcs_nf_union(const nir_alu_instr *alu, const uint8_t *state,
                  unsigned first_src)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   uint8_t s = 0;
   for (unsigned i = first_src; i < info->num_inputs; i++)
      s |= alu_src_nf_state(alu, i, state);
   return s;
}

/* NIR fmin/fmax lower to IEEE minNum/maxNum on AGX: if either operand is
 * non-NaN, the result is never NaN, and clamping both sides with finite
 * bounds eliminates both NaN and +-Inf. */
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
alu_nf_state(const nir_alu_instr *alu, const uint8_t *state)
{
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
      return fmax_nf_state(alu_src_nf_state(alu, 0, state),
                           alu_src_nf_state(alu, 1, state));

   case nir_op_fmin:
   case nir_op_fmin_agx:
      return fmin_nf_state(alu_src_nf_state(alu, 0, state),
                           alu_src_nf_state(alu, 1, state));

   case nir_op_fclamp_pos:
      return fmax_nf_state(alu_src_nf_state(alu, 0, state), 0);

   case nir_op_fabs: {
      const uint8_t s = alu_src_nf_state(alu, 0, state);
      return (s & NF_NAN) | ((s & (NF_POS_INF | NF_NEG_INF)) ? NF_POS_INF : 0);
   }

   case nir_op_fneg: {
      const uint8_t s = alu_src_nf_state(alu, 0, state);
      return (s & NF_NAN) | ((s & NF_POS_INF) ? NF_NEG_INF : 0) |
             ((s & NF_NEG_INF) ? NF_POS_INF : 0);
   }

   /* Selects propagate only from their value operands, not the condition. */
   case nir_op_bcsel:
   case nir_op_fcsel:
   case nir_op_fcsel_gt:
   case nir_op_fcsel_ge:
      return alu_srcs_nf_union(alu, state, 1);

   /* Component-wise passthrough / rounding preserves exact non-finite kinds. */
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_vec5:
   case nir_op_vec8:
   case nir_op_vec16:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_f2f64:
      return alu_srcs_nf_union(alu, state, 0);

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
      return alu_srcs_nf_union(alu, state, 0) ? NF_ALL : 0;

   default:
      /* Bitcasts, unpacks, and other integer-to-bit ops may produce arbitrary
       * bit patterns including NaN if reinterpreted as float. */
      return NF_ALL;
   }
}

static uint8_t
intrinsic_nf_state(const nir_intrinsic_instr *intr, const uint8_t *state)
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
      return state[intr->src[0].ssa->index] ? NF_ALL : 0;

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
      return state[intr->src[0].ssa->index];

   default:
      /* SSBO, global, shared, scratch, image, and local-pixel loads may
       * contain arbitrary floats including NaN. */
      return NF_ALL;
   }
}

static uint8_t
instr_nf_state(const nir_instr *instr, const uint8_t *state)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return load_const_nf_state(nir_instr_as_load_const(instr));
   case nir_instr_type_alu:
      return alu_nf_state(nir_instr_as_alu(instr), state);
   case nir_instr_type_intrinsic:
      return intrinsic_nf_state(nir_instr_as_intrinsic(instr), state);
   case nir_instr_type_tex:
      return NF_ALL;
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      uint8_t s = 0;
      nir_foreach_phi_src(src, phi)
         s |= state[src->src.ssa->index];
      return s;
   }
   case nir_instr_type_undef:
      return NF_ALL;
   default:
      return 0;
   }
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

   uint8_t *state = calloc(impl->ssa_alloc, sizeof(*state));
   if (!state)
      return nir_no_progress(impl);

   bool changed;
   do {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || state[def->index] == NF_ALL)
               continue;

            const uint8_t next =
               state[def->index] | instr_nf_state(instr, state);
            if (next != state[def->index]) {
               state[def->index] = next;
               changed = true;
            }
         }
      }
   } while (changed);

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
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
            if (scalar_nf_state(coord, i, state) & NF_NAN)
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

   free(state);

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
