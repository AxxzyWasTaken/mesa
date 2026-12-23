/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The 64-byte ray packet the M5 intersector reads for one invocation, built
 * from a ray query's parameters (hk_nir_m5_rt_packet.c).
 *
 * Words, relative to the packet start:
 *   0..3   origin x, direction x, origin y, direction y
 *   4..7   origin z, direction z, ray maximum, control word
 *   8..11  watertight setup word, zero, tmin, zero
 *   12..15 zero
 *
 * Control word:
 *   0..1   opacity mode: 0 per-geometry (with bit 14), 1 force opaque, 2 force
 *          callback / non-opaque queue mode
 *   2..3   shear axis kx, 4..5 shear axis ky
 *   8..9   triangle facing cull: 1 back, 2 front
 *   10     commit opaque triangles
 *   11     first-hit stop (stops traversal on the first hardware-committed
 *          opaque hit while continuing past Stage-B non-opaque callbacks)
 *   14     per-geometry opacity (set only when bits 0..1 are 0; must be clear
 *          when FORCE_CALLBACK is set so hardware does not bypass callbacks on
 *          VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR instances)
 *   18..25 cull mask
 * Setup word: 16..17 major axis kz, 18..31 a conservative error bound, the
 * upper bits (17..30) of a nonnegative binary32 rounded up.
 */
#pragma once

#include "nir_builder.h"

#define HK_M5_RT_PACKET_B     64u
#define HK_M5_RT_PACKET_WORDS 16u

#define HK_M5_RT_CTRL_FORCE_OPAQUE    (1u << 0)
#define HK_M5_RT_CTRL_FORCE_CALLBACK  (2u << 0)
#define HK_M5_RT_CTRL_KX_SHIFT        2u
#define HK_M5_RT_CTRL_KY_SHIFT        4u
#define HK_M5_RT_CTRL_CULL_SHIFT      8u
#define HK_M5_RT_CTRL_COMMIT_OPAQUE   (1u << 10)
#define HK_M5_RT_CTRL_FIRST_HIT       (1u << 11)
#define HK_M5_RT_CTRL_GEOMETRY_OPAQUE (1u << 14)
#define HK_M5_RT_CTRL_MASK_SHIFT      18u

#define HK_M5_RT_SETUP_KZ_SHIFT    16u
#define HK_M5_RT_SETUP_BOUND_SHIFT 18u

struct hk_m5_rt_flag_bits {
   uint32_t ones;
   uint32_t zeros;
};

struct hk_m5_rt_ray {
   nir_def *origin;    /* vec3 */
   nir_def *direction; /* vec3 */
   nir_def *tmin;
   nir_def *tmax;
   nir_def *flags;     /* SpvRayFlags */
   nir_def *cull_mask;
   nir_def *root_min;  /* vec3, the acceleration structure's root bounds */
   nir_def *root_max;
};

/* Analyze statically proven one/zero bits of a ray_flags SSA value through
 * constants, bitwise ops, shifts by constants, selects, and additions. */
struct hk_m5_rt_flag_bits hk_m5_rt_analyze_flags(nir_scalar flags);

/* True when every path through flags eliminates non-opaque triangles
 * (Opaque, CullNoOpaque, or SkipTriangles, with NoOpaque proven clear). */
bool hk_m5_rt_no_nonopaque_triangles(nir_scalar flags);

/* Derive the native ray-query flags for a TraceRay site, refining *has_isec
 * and *has_ahit when ray flags statically exclude those stages, and report
 * in *out_drain_only whether rq_proceed can never yield a candidate (so the
 * caller can emit a drain-only `while (rq_proceed(q)) {}` loop). */
nir_def *hk_m5_rt_trace_ray_query_flags(nir_builder *b, nir_def *flags,
                                        bool pipeline_skip_aabbs,
                                        bool pipeline_skip_triangles,
                                        bool *has_isec, bool *has_ahit,
                                        bool promote_opaque,
                                        bool *out_drain_only);

/* The query flags of a TraceRay whose candidates run no shader.  If it runs no
 * closest-hit shader either, because the flags say so or because there is none,
 * nobody can tell the hits apart, and the query may stop at the first. */
nir_def *hk_m5_rt_any_hit_query_flags(nir_builder *b, nir_def *flags,
                                      nir_def *query_flags,
                                      bool no_closest_hit);

/* The ray maximum the intersector is given: a zero or positive subnormal
 * maximum admits no candidate on the hardware, so it becomes the smallest
 * normal binary32. Other values pass unchanged. */
nir_def *hk_m5_rt_admit_tmax(nir_builder *b, nir_def *tmax);

/* Control word encoding hardware opacity, facing-cull, and FIRST_HIT flags
 * directly when the ray allows hardware opaque commits, and switching to
 * FORCE_CALLBACK (with GEOMETRY_OPAQUE clear) when NoOpaque, CullOpaque,
 * or SkipTriangles requires full Stage-B evaluation. When known is non-NULL,
 * statically proven flag bits fold out dynamic branches. */
nir_def *hk_m5_rt_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                          nir_def *direction,
                          const struct hk_m5_rt_flag_bits *known);

/* Control word routing surviving leaves to our Stage-B callbacks while
 * hardware applies cull_mask and mutually-exclusive triangle facing cull. */
nir_def *hk_m5_rt_callback_control(nir_builder *b, nir_def *flags,
                                   nir_def *cull_mask, nir_def *direction);

/* The watertight setup word: major axis and error bound. */
nir_def *hk_m5_rt_setup(nir_builder *b, const struct hk_m5_rt_ray *ray);

/* Build the ray control word and return the major axis kz so a caller that
 * defers root-bounds loads can pass kz into hk_m5_rt_setup_with_kz() without
 * recomputing shear axes. */
nir_def *hk_m5_rt_control_with_kz(nir_builder *b, nir_def *flags,
                                  nir_def *cull_mask, nir_def *direction,
                                  const struct hk_m5_rt_flag_bits *known,
                                  bool force_callback, bool enable_first_hit,
                                  nir_def **out_kz);

/* Build the watertight setup word using a precomputed major axis kz. */
nir_def *hk_m5_rt_setup_with_kz(nir_builder *b, const struct hk_m5_rt_ray *ray,
                                nir_def *kz);

/* Build both the ray control word and the watertight setup word while
 * computing the direction's shear axes (kx, ky, kz) only once. */
void hk_m5_rt_control_and_setup(nir_builder *b, const struct hk_m5_rt_ray *ray,
                                const struct hk_m5_rt_flag_bits *known,
                                bool force_callback, bool enable_first_hit,
                                nir_def **out_control, nir_def **out_setup);

/* Encode a nonnegative binary32 bound into the setup word's 14-bit field,
 * rounding up. */
nir_def *hk_m5_rt_encode_bound(nir_builder *b, nir_def *bound);
