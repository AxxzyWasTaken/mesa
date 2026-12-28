/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_agx3c_rt.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "aurora/compiler/agx3_transcode.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "drm-uapi/asahi_drm.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "hk_device.h"
#include "hk_nir_agx3c_rt_packet.h"

static_assert(HK_M5_RT_POOL_B % 0x4000 == 0, "the pool is a multiple of 16 KiB");
static_assert((HK_M5_RT_FIRST_BLOCK + HK_M5_RT_BLOCKS) * HK_M5_RT_BLOCK_B <=
                 HK_M5_RT_POOL_B,
              "the table blocks fit the pool");
static_assert(HK_M5_RT_BLOCKS > 0 && HK_M5_RT_BLOCKS < (1u << 18),
              "the block count fits its 18-bit field");
static_assert(HK_M5_RT_TRI_SLOT >= HK_M5_RT_TRI_SLOT_BASE &&
                 HK_M5_RT_TRI_SLOT < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT &&
                 HK_M5_RT_AABB_SLOT >= HK_M5_RT_AABB_SLOT_BASE &&
                 HK_M5_RT_AABB_SLOT < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT &&
                 HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT <= HK_M5_RT_SLOTS,
              "triangle, AABB, and serial slots fit the table");

static_assert(0u - SpvRayFlagsCullBackFacingTrianglesKHRMask > 0xff800000u &&
                 0u - SpvRayFlagsCullFrontFacingTrianglesKHRMask > 0xff800000u,
              "a negated face-cull flag is a NaN");

#define HK_M5_RT_SCS_STATE_B 0x8000u
#define HK_M5_RT_SCS_PAGE_B  4096u

/* BLAS / TLAS record layout constants (bvh/agx3_m5_legacy_leaf.comp). */
#define M5_TRI_MARKER_OPAQUE        0x8u
#define M5_TRI_GEOMETRY_MASK        0xffffffu
#define M5_PRIM_INDEX_MASK          0x3fffffffu
#define M5_PRIM_ROTATION_SHIFT      30u
#define M5_AABB_GEOMETRY_MASK       0x3fffffffu
#define M5_AABB_OPAQUE              (1u << 31)
#define M5_INST_FLAGS_B             8u
#define M5_INST_FACING_CULL_DISABLE (1u << 0)
#define M5_INST_FLIP_FACING         (1u << 1)
#define M5_INST_FORCE_OPAQUE        (1u << 2)
#define M5_INST_FORCE_NO_OPAQUE     (1u << 3)
#define M5_BOX_EPSILON              (1.0f / (1 << 20))

bool
hk_m5_rt_supported(const struct agx_device *dev)
{
   if (!dev || !agx_compute_ray_query(dev))
      return false;

   if (agx_chip_g17_m5(dev->chip))
      return agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX3C &&
             (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES);

   if (agx_chip_is_agx3d(dev->chip))
      return agx_g18_compute_resources(dev) && agx_g18_compute_ray_query(dev);

   return false;
}

static nir_def *
rt_scs_load(nir_builder *b, unsigned n, nir_def *addr)
{
   return nir_load_scs_indexed_agx(b, n, 32, addr, nir_imm_int(b, 0),
                                   .base = 0, .component = 4);
}

static void
rt_scs_store(nir_builder *b, nir_def *val, nir_def *addr)
{
   nir_store_scs_indexed_agx(b, val, addr, nir_imm_int(b, 0),
                             .base = 0, .component = 4);
}

static nir_def *
rt_s3_base(nir_builder *b, nir_def *tid)
{
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 6), 0x8000u);
}

static nir_def *
rt_s6_base(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   if (rt->split_scs)
      return nir_iadd_imm(b, nir_ishl_imm(b, tid, 4), HK_M5_RT_G18_S6_BASE_B);
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 3), rt->driver_end);
}

/* Load the s6 slots of a ray: one 64-bit instance pointer, or two on split-SCS
 * hardware. The address depends only on the ray index. */
static nir_def *
rt_load_s6(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   return rt_scs_load(b, rt->split_scs ? 4 : 2, rt_s6_base(b, tid, rt));
}

/* Select the 64-bit instance pointer for the active leaf. On split-SCS hardware
 * (AGX3D / G18G), hardware alternates between two 8-byte slots in s6[tid]
 * whenever a callback commits via action 0 (freezing the committed slot and
 * writing subsequent instances to the other slot with bit 48 set on slot 1). */
static nir_def *
rt_select_inst_ptr(nir_builder *b, nir_def *s6_all, nir_def *old_status,
                   const struct hk_m5_rt *rt, nir_def **active_slot1_out)
{
   if (rt->split_scs) {
      nir_def *saved_slot1 =
         nir_test_mask(b, old_status, HK_M5_RT_S10_S6_SAVED_SLOT1);
      nir_def *s6_0_nz = nir_ine_imm(
         b, nir_ior(b, nir_channel(b, s6_all, 0), nir_channel(b, s6_all, 1)),
         0);
      nir_def *s6_1_nz = nir_ine_imm(
         b, nir_ior(b, nir_channel(b, s6_all, 2), nir_channel(b, s6_all, 3)),
         0);
      nir_def *use_slot1 =
         nir_bcsel(b, saved_slot1, nir_inot(b, s6_0_nz), s6_1_nz);
      if (active_slot1_out)
         *active_slot1_out = use_slot1;
      nir_def *inst_lo = nir_bcsel(b, use_slot1, nir_channel(b, s6_all, 2),
                                   nir_channel(b, s6_all, 0));
      nir_def *inst_hi = nir_iand_imm(
         b,
         nir_bcsel(b, use_slot1, nir_channel(b, s6_all, 3),
                   nir_channel(b, s6_all, 1)),
         HK_M5_RT_S10_INST_HI_MASK);
      return nir_vec2(b, inst_lo, inst_hi);
   }
   if (active_slot1_out)
      *active_slot1_out = nir_imm_false(b);
   return s6_all;
}

static void
rt_load_ray(nir_builder *b, nir_def *tid, nir_def *has_inst,
            const struct hk_m5_rt *rt, nir_def **org_out, nir_def **dir_out)
{
   if (rt->split_scs) {
      nir_def *b_ray = nir_iadd(
         b, nir_ishl_imm(b, tid, 6),
         nir_bcsel(b, has_inst,
                   nir_imm_int(b, HK_M5_RT_G18_B_BASE_B +
                                     HK_M5_RT_G18_B_OBJ_OFF_B),
                   nir_imm_int(b, HK_M5_RT_G18_B_BASE_B)));
      nir_def *r0 = rt_scs_load(b, 4, b_ray);
      nir_def *r1 = rt_scs_load(b, 4, nir_iadd_imm(b, b_ray, 16));
      *org_out = nir_vec3(b, nir_channel(b, r0, 0), nir_channel(b, r0, 2),
                          nir_channel(b, r1, 0));
      *dir_out = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                          nir_channel(b, r1, 1));
      return;
   }
   nir_def *s3_ray = rt_s3_base(b, tid);
   nir_def *r0 = rt_scs_load(b, 4, nir_iadd_imm(b, s3_ray, 0x20));
   nir_def *r1 = rt_scs_load(b, 4, nir_iadd_imm(b, s3_ray, 0x30));
   *org_out = nir_vec3(b, nir_channel(b, r0, 1), nir_channel(b, r0, 3),
                       nir_channel(b, r1, 1));
   *dir_out = nir_vec3(b, nir_channel(b, r0, 2), nir_channel(b, r1, 0),
                       nir_channel(b, r1, 2));
}

static nir_def *
rt_s10_warp_base(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   return nir_iadd_imm(
      b, nir_ishl_imm(b, nir_iand_imm(b, tid, ~31u),
                      hk_m5_rt_s10_stride_shift(rt)),
      rt->stacks_end);
}

static nir_def *
rt_s10_hdr_addr(nir_builder *b, nir_def *warp_base, nir_def *lane)
{
   return nir_iadd(b, warp_base, nir_ishl_imm(b, lane, 4));
}

static nir_def *
rt_s10_comm_addr(nir_builder *b, nir_def *warp_base, nir_def *lane)
{
   return nir_iadd_imm(b, nir_iadd(b, warp_base, nir_ishl_imm(b, lane, 5)),
                       HK_M5_RT_S10_COMMITTED_B);
}

static nir_def *
rt_s10_cand_addr(nir_builder *b, nir_def *warp_base, nir_def *lane, nir_def *slot)
{
   nir_def *off = nir_iadd(b, nir_ishl_imm(b, slot, 10), nir_ishl_imm(b, lane, 5));
   return nir_iadd_imm(b, nir_iadd(b, warp_base, off), HK_M5_RT_S10_CANDS_B);
}

/* Whether a leaf is opaque to this ray. Ray flags override the instance flags,
 * which override the geometry (geom_opaque is any nonzero value when that is
 * opaque), and at each level the opaque bit wins over the non-opaque one. The
 * bits are selected as they are and tested once. */
static nir_def *
rt_effective_opaque(nir_builder *b, nir_def *ray_flags, nir_def *iflags,
                    nir_def *geom_opaque)
{
   const uint32_t ray_any = SpvRayFlagsOpaqueKHRMask | SpvRayFlagsNoOpaqueKHRMask;
   const uint32_t inst_any = M5_INST_FORCE_OPAQUE | M5_INST_FORCE_NO_OPAQUE;
   nir_def *opaque =
      nir_bcsel(b, nir_test_mask(b, iflags, inst_any),
                nir_iand_imm(b, iflags, M5_INST_FORCE_OPAQUE), geom_opaque);
   opaque =
      nir_bcsel(b, nir_test_mask(b, ray_flags, ray_any),
                nir_iand_imm(b, ray_flags, SpvRayFlagsOpaqueKHRMask), opaque);
   return nir_ine_imm(b, opaque, 0);
}

/* Whether the ray culls leaves of this opacity. */
static nir_def *
rt_opacity_culled(nir_builder *b, nir_def *ray_flags, nir_def *opaque)
{
   nir_def *cull = nir_bcsel(b, opaque,
                             nir_imm_int(b, SpvRayFlagsCullOpaqueKHRMask),
                             nir_imm_int(b, SpvRayFlagsCullNoOpaqueKHRMask));
   return nir_ine_imm(b, nir_iand(b, ray_flags, cull), 0);
}

static nir_def *
rt_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y,
                  nir_def *v1_x, nir_def *v1_y)
{
   nir_def *x = nir_fsub(b, v1_x, v0_x);
   nir_def *y = nir_fsub(b, v1_y, v0_y);
   return nir_ior(b, nir_flt_imm(b, x, 0.0f),
                  nir_iand(b, nir_feq_imm(b, x, 0.0f), nir_flt_imm(b, y, 0.0f)));
}

static nir_def *
rt_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   nir_def *e0 = nir_fsub(b, v1_x, v0_x);
   nir_def *e1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0f), nir_fgt_imm(b, e1, 0.0f));
}

/* Watertight ownership of a hit on an edge or vertex, matching
 * hk_nir_lower_m5_ray_queries.c, for vertices sheared relative to the ray
 * origin. swapped restores the x and y order the ownership rules are stated
 * in, so neighbours that see a shared edge from any side agree on it. A
 * triangle seen edge-on has all three edge functions zero and is no hit. */
static nir_def *
rt_owns_sheared_tri_tie(nir_builder *b, nir_def *sa, nir_def *sb, nir_def *sc,
                        nir_def *swapped, nir_def *u, nir_def *vv, nir_def *w)
{
   nir_def *edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *edge_b = nir_feq_imm(b, vv, 0.0f);
   nir_def *edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *ax = nir_channel(b, sa, 0), *ay = nir_channel(b, sa, 1);
   nir_def *bx = nir_channel(b, sb, 0), *by = nir_channel(b, sb, 1);
   nir_def *cx = nir_channel(b, sc, 0), *cy = nir_channel(b, sc, 1);
   nir_def *tax = nir_bcsel(b, swapped, ay, ax);
   nir_def *tay = nir_bcsel(b, swapped, ax, ay);
   nir_def *tbx = nir_bcsel(b, swapped, by, bx);
   nir_def *tby = nir_bcsel(b, swapped, bx, by);
   nir_def *tcx = nir_bcsel(b, swapped, cy, cx);
   nir_def *tcy = nir_bcsel(b, swapped, cx, cy);
   nir_def *own_edge = nir_ior(
      b,
      nir_ior(b, nir_iand(b, edge_a, rt_intersect_edge(b, tbx, tby, tcx, tcy)),
              nir_iand(b, edge_b, rt_intersect_edge(b, tcx, tcy, tax, tay))),
      nir_iand(b, edge_c, rt_intersect_edge(b, tax, tay, tbx, tby)));
   nir_def *vert_a = nir_iand(b, edge_b, edge_c);
   nir_def *vert_b = nir_iand(b, edge_a, edge_c);
   nir_def *vert_c = nir_iand(b, edge_a, edge_b);
   nir_def *own_vertex = nir_ior(
      b,
      nir_ior(b, nir_iand(b, vert_a, rt_intersect_vertex(b, tax, tbx, tcx)),
              nir_iand(b, vert_b, rt_intersect_vertex(b, tbx, tcx, tax))),
      nir_iand(b, vert_c, rt_intersect_vertex(b, tcx, tax, tbx)));
   nir_def *is_vertex = nir_ior(b, nir_ior(b, vert_a, vert_b), vert_c);
   nir_def *edge_on = nir_iand(b, vert_a, edge_a);
   return nir_iand(b, nir_iand(b, own_edge, nir_inot(b, edge_on)),
                   nir_ior(b, nir_inot(b, is_vertex), own_vertex));
}

/* One triangle of a leaf. Everything but hit is meaningful only in lanes
 * where hit is set. */
struct rt_tri_hit {
   nir_def *hit;
   nir_def *positive; /* the edge functions are >= 0 rather than <= 0 */
   nir_def *t, *b1, *b2;
};

/* Edge function of the sheared vertices p and q. Apart from the sign of a zero,
 * rt_edge(q, p) is exactly -rt_edge(p, q). Fused arithmetic would break that
 * and open the edge two triangles share. */
static nir_def *
rt_edge(nir_builder *b, nir_def *p, nir_def *q)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *e = nir_fsub(
      b, nir_fmul(b, nir_channel(b, p, 0), nir_channel(b, q, 1)),
      nir_fmul(b, nir_channel(b, p, 1), nir_channel(b, q, 0)));
   b->fp_math_ctrl = fp_math_ctrl;
   return e;
}

/* Watertight edge test of the triangle sa, sb, sc with the edge functions u,
 * vv, w opposite them. ge_bound and le_bound are 0 for a winding to accept and
 * NaN for one to cull, which no edge function compares against.
 *
 * The minimum and maximum ignore a NaN edge function when another is a
 * number. Such a triangle may pass here, but its t is NaN, so
 * rt_tri_distance() rejects it. */
static struct rt_tri_hit
rt_tri_coverage(nir_builder *b, nir_def *sa, nir_def *sb, nir_def *sc,
                nir_def *u, nir_def *vv, nir_def *w, nir_def *swapped,
                nir_def *ge_bound, nir_def *le_bound)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |=
      nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf;

   nir_def *lo = nir_fmin(b, nir_fmin(b, u, vv), w);
   nir_def *hi = nir_fmax(b, nir_fmax(b, u, vv), w);
   nir_def *positive = nir_fge_imm(b, lo, 0.0f);
   nir_def *hit =
      nir_ior(b, nir_fge(b, lo, ge_bound), nir_fge(b, le_bound, hi));

   /* With no edge function of the other sign, the one closest to zero is zero
    * exactly when the ray meets an edge or a vertex. Mixed signs pick the
    * positive maximum, so a miss does not enter the rare path. */
   nir_def *closest = nir_bcsel(b, positive, lo, hi);
   nir_if *tie_if = nir_push_if(b, nir_feq_imm(b, closest, 0.0f));
   tie_if->control = nir_selection_control_dont_flatten;
   nir_def *owned = nir_iand(
      b, hit, rt_owns_sheared_tri_tie(b, sa, sb, sc, swapped, u, vv, w));
   nir_pop_if(b, NULL);
   hit = nir_if_phi(b, owned, hit);

   b->fp_math_ctrl = fp_math_ctrl;
   return (struct rt_tri_hit){.hit = hit, .positive = positive};
}

/* Distance and barycentrics of a covered triangle, and whether tmin <= t <=
 * tmax. A NaN t (or a NaN bound) fails the comparisons. */
static void
rt_tri_distance(nir_builder *b, struct rt_tri_hit *hit, nir_def *sa,
                nir_def *sb, nir_def *sc, nir_def *u, nir_def *vv, nir_def *w,
                nir_def *tmin, nir_def *tmax)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |=
      nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf;

   nir_def *t_num = nir_fadd(
      b,
      nir_fadd(b, nir_fmul(b, u, nir_channel(b, sa, 2)),
               nir_fmul(b, vv, nir_channel(b, sb, 2))),
      nir_fmul(b, w, nir_channel(b, sc, 2)));
   nir_def *inv_det = nir_frcp(b, nir_fadd(b, u, nir_fadd(b, vv, w)));
   hit->t = nir_fmul(b, t_num, inv_det);
   hit->b1 = nir_fmul(b, vv, inv_det);
   hit->b2 = nir_fmul(b, w, inv_det);
   hit->hit = nir_iand(
      b, hit->hit,
      nir_iand(b, nir_fge(b, hit->t, tmin), nir_fge(b, tmax, hit->t)));

   b->fp_math_ctrl = fp_math_ctrl;
}

static nir_def *
rt_rotate_bary(nir_builder *b, nir_def *rot, nir_def *b1, nir_def *b2)
{
   nir_def *b0 = nir_fsub(b, nir_fsub_imm(b, 1.0f, b1), b2);
   nir_def *rot1 = nir_ieq_imm(b, rot, 1);
   nir_def *rot2 = nir_ieq_imm(b, rot, 2);
   nir_def *u = nir_bcsel(b, rot2, b2, nir_bcsel(b, rot1, b0, b1));
   nir_def *v = nir_bcsel(b, rot2, b0, nir_bcsel(b, rot1, b1, b2));
   return nir_vec2(b, u, v);
}

/* Write the 32-byte s10 record of a triangle hit, committed or candidate.
 * flags holds HK_M5_RT_CAND_FRONTFACE and HK_M5_RT_S10_LEAF_TRI_B. */
static void
rt_store_tri_record(nir_builder *b, nir_def *at, nir_def *leaf_va,
                    nir_def *inst_w, nir_def *geom_word, nir_def *prim_word,
                    nir_def *flags, nir_def *t, nir_def *b1, nir_def *b2)
{
   nir_def *bary = rt_rotate_bary(
      b, nir_ushr_imm(b, prim_word, M5_PRIM_ROTATION_SHIFT), b1, b2);
   rt_scs_store(b,
                nir_vec4(b, t, nir_channel(b, bary, 0), nir_channel(b, bary, 1),
                         nir_iand_imm(b, prim_word, M5_PRIM_INDEX_MASK)),
                at);

   nir_def *leaf_lo = nir_iand_imm(b, nir_unpack_64_2x32_split_x(b, leaf_va),
                                   HK_M5_RT_S10_LEAF_LO_MASK);
   nir_def *leaf_hi = nir_unpack_64_2x32_split_y(b, leaf_va);
   nir_def *inst_hi_tagged =
      nir_ior(b,
              nir_iand_imm(b, nir_channel(b, inst_w, 1),
                           HK_M5_RT_S10_INST_HI_MASK),
              nir_ishl_imm(b, leaf_hi, HK_M5_RT_S10_LEAF_HI_SHIFT));
   rt_scs_store(b,
                nir_vec4(b, nir_iand_imm(b, geom_word, M5_TRI_GEOMETRY_MASK),
                         nir_ior(b, leaf_lo, flags), nir_channel(b, inst_w, 0),
                         inst_hi_tagged),
                nir_iadd_imm(b, at, 16));
}

/* Watertight shear basis of a ray (Woop et al. 2013). z is the major axis of
 * the direction. The two minor axes are taken in the order that needs the
 * fewest selects, which is a cyclic permutation of (x, y, z) only when
 * x_over_y == xy_over_z. The other two cases exchange x and y, so every edge
 * function comes out exactly negated: the products are the same and rounding
 * to nearest is symmetric. swapped folds that exchange into the sign of the
 * major direction component, which is all that observes it. */
struct rt_shear {
   nir_def *x_over_y;  /* |dx| >= |dy| */
   nir_def *xy_over_z; /* max(|dx|, |dy|) >= |dz| */
   nir_def *sx, *sy, *sz;
   nir_def *swapped; /* (z component < 0) ^ (x and y exchanged) */
};

/* Permute v to (minor, minor, major) with four selects. */
static nir_def *
rt_shear_permute(nir_builder *b, const struct rt_shear *s, nir_def *v)
{
   nir_def *v0 = nir_channel(b, v, 0);
   nir_def *v1 = nir_channel(b, v, 1);
   nir_def *v2 = nir_channel(b, v, 2);
   nir_def *larger = nir_bcsel(b, s->x_over_y, v0, v1);
   nir_def *smaller = nir_bcsel(b, s->x_over_y, v1, v0);
   return nir_vec3(b, smaller, nir_bcsel(b, s->xy_over_z, v2, larger),
                   nir_bcsel(b, s->xy_over_z, larger, v2));
}

static struct rt_shear
rt_shear_basis(nir_builder *b, nir_def *dir)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *abs_dir = nir_fabs(b, dir);
   nir_def *ax = nir_channel(b, abs_dir, 0);
   nir_def *ay = nir_channel(b, abs_dir, 1);
   nir_def *az = nir_channel(b, abs_dir, 2);
   struct rt_shear s = {
      .x_over_y = nir_fge(b, ax, ay),
      .xy_over_z = nir_fge(b, nir_fmax(b, ax, ay), az),
   };
   nir_def *d = rt_shear_permute(b, &s, dir);
   nir_def *dz = nir_channel(b, d, 2);
   s.sz = nir_frcp(b, dz);
   s.sx = nir_fmul(b, nir_channel(b, d, 0), s.sz);
   s.sy = nir_fmul(b, nir_channel(b, d, 1), s.sz);
   s.swapped = nir_ixor(b, nir_flt_imm(b, dz, 0.0f),
                        nir_ixor(b, s.x_over_y, s.xy_over_z));
   b->fp_math_ctrl = fp_math_ctrl;
   return s;
}

/* Sheared x and y, and the vertex's distance along the major axis in units of
 * t, which both triangles of a leaf use for the vertices they share. */
static nir_def *
rt_shear_vertex(nir_builder *b, const struct rt_shear *s, nir_def *v,
                nir_def *org)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *p = rt_shear_permute(b, s, nir_fsub(b, v, org));
   nir_def *pz = nir_channel(b, p, 2);
   nir_def *res =
      nir_vec3(b, nir_ffma(b, nir_fneg(b, s->sx), pz, nir_channel(b, p, 0)),
               nir_ffma(b, nir_fneg(b, s->sy), pz, nir_channel(b, p, 1)),
               nir_fmul(b, s->sz, pz));
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

/* Decode offset_in_ray == 0 from s1_base + 0x00..0x3f (for callbacks whose
 * control word may dispatch multiple lanes per ray, such as the nop fallback). */
static nir_def *
rt_load_is_leader(nir_builder *b, nir_def *s1_base, nir_def *slane)
{
   nir_def *lm_addr =
      nir_iadd(b, s1_base, nir_iand_imm(b, nir_ishl_imm(b, slane, 1), ~3u));
   nir_def *lm_word = rt_scs_load(b, 1, lm_addr);
   nir_def *lm_shift = nir_ishl_imm(b, nir_iand_imm(b, slane, 1), 4);
   nir_def *off = nir_iand_imm(b, nir_ushr_imm(b, nir_ushr(b, lm_word, lm_shift), 8), 0xffu);
   return nir_ieq_imm(b, off, 0);
}

/* Stage-B exit contract:
 * 1. Barrier so all s1 input reads across the clique complete before
 *    return_token[0..31] overwrites s1_base + 0x00..0x7f.
 * 2. Leader lanes (offset_in_ray == 0) write their 32-bit return_token to
 *    s1_base + 4 * slane:
 *    - AGX3C (M5): [11:0] ray_id, [12] instance_level_lsb, [14:13] action.
 *    - AGX3D (M6, split_scs): [1:0] action directly.
 *    Action encoding: 0=cont+reload tmax (and freeze s6 slot on split_scs),
 *    1=cont, 2=early terminate, 3=suspend.
 * 3. SCS publish barrier (17 09 00 06 00 00) immediately before stop. */
static void
rt_emit_return_token(nir_builder *b, const struct hk_m5_rt *rt,
                     nir_def *s1_base, nir_def *slane, nir_def *raw_sr58,
                     nir_def *is_leader, nir_def *run_early_term,
                     nir_def *run_suspend, nir_def *run_has_op)
{
   nir_rt_scs_barrier_agx(b);

   nir_push_if(b, is_leader);
   {
      /* Select action * 64 on AGX3C: with the remaining factor of 128, both the
       * selected values and the multiplier are 8-bit immediates, and the whole
       * token is one multiply-add. */
      const uint32_t unit = rt->split_scs ? 1 : 64;
      nir_def *act = nir_bcsel(
         b, run_early_term, nir_imm_int(b, 2 * unit),
         nir_bcsel(b, run_suspend, nir_imm_int(b, 3 * unit),
                   nir_bcsel(b, run_has_op, nir_imm_int(b, 0),
                             nir_imm_int(b, unit))));
      nir_def *tok = rt->split_scs
                        ? act
                        : nir_imadshl_agx(b, act, nir_imm_int(b, 8192 / unit),
                                          nir_iand_imm(b, raw_sr58, 0x1fffu),
                                          nir_imm_int(b, 0));
      rt_scs_store(b, tok, nir_iadd(b, s1_base, nir_ishl_imm(b, slane, 2)));
   }
   nir_pop_if(b, NULL);

   nir_rt_scs_barrier_agx(b);
}

/* Stage-B triangle intersection callback (IFT slot 50).
 * With HK_M5_RT_TRI_CTRL max_parallel_leaves_log2 = 0, each active lane in a
 * wave belongs to a distinct ray (at most one leaf / two triangles per ray per
 * wave), so no cross-lane reduction or lane-map decode is needed. */
nir_shader *
hk_m5_rt_build_tri_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_tri_cb");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   /* Read the instance pointer first. The scheduler keeps SCS reads in order,
    * so it overlaps the leaf address and header reads, and the instance flags
    * load below issues with the leaf loads instead of one SCS round after them.
    * Every leaf visit waits for those flags before its first triangle test. */
   nir_def *s6 = rt_load_s6(&b, tid, rt);

   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *s1_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_hi = nir_iand_imm(&b, s1_c4, 0xffffu);
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, s1_c4, 16), 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr = rt_scs_load(&b, 4, s10_hdr);
   nir_def *old_committed_t = nir_channel(&b, hdr, 0);
   nir_def *old_status = nir_channel(&b, hdr, 1);
   nir_def *ray_flags = nir_channel(&b, hdr, 2);
   nir_def *tmin = nir_channel(&b, hdr, 3);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask),
      nir_iand(&b, old_cv, term_first));

   nir_variable *has_op_v = nir_local_variable_create(b.impl, glsl_bool_type(), "has_op");
   nir_variable *op_t_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_t");
   nir_variable *status_v = nir_local_variable_create(b.impl, glsl_uint_type(), "status");
   nir_variable *active_slot1_v =
      rt->split_scs ? nir_local_variable_create(b.impl, glsl_bool_type(),
                                                "active_slot1")
                    : NULL;

   nir_store_var(&b, has_op_v, nir_imm_false(&b), 1);
   nir_store_var(&b, op_t_v, old_committed_t, 1);
   nir_store_var(&b, status_v, old_status, 1);
   if (active_slot1_v)
      nir_store_var(&b, active_slot1_v,
                    nir_test_mask(&b, old_status, HK_M5_RT_S10_S6_SAVED_SLOT1),
                    1);

   const enum gl_access_qualifier ro_access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   const uint32_t max_cands = hk_m5_rt_s10_max_cands(rt);
   const uint32_t suspend_thresh = hk_m5_rt_s10_suspend_thresh(rt);

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      /* Issue all four 16-byte loads of the 64-byte leaf cache line up front
       * (without ACCESS_CAN_REORDER so AIR does not sink them past the opacity
       * branch) alongside the instance flags so latency overlaps the
       * shear-basis setup. */
      nir_def *d[16];
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }

      nir_def *active_slot1 = NULL;
      nir_def *inst_w =
         rt_select_inst_ptr(&b, s6, old_status, rt, &active_slot1);
      if (active_slot1_v)
         nir_store_var(&b, active_slot1_v, active_slot1, 1);
      nir_def *inst_va = nir_pack_64_2x32(&b, inst_w);
      nir_def *has_inst = nir_ine_imm(&b, inst_va, 0);
      nir_def *iflags_addr = nir_bcsel(
         &b, has_inst, nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
         nir_iadd_imm(&b, leaf_va, 8));
      nir_def *raw_iflags = nir_load_global(&b, 1, 32, iflags_addr,
                                            .align_mul = 4, .access = ro_access);

      /* Hoist s3 ray + shear-basis setup ahead of opacity_cull so its ALU & rcp
       * execute in the latency shadow of the global leaf + iflags loads. */
      nir_def *org, *dir;
      rt_load_ray(&b, tid, has_inst, rt, &org, &dir);

      const struct rt_shear shear = rt_shear_basis(&b, dir);

      nir_def *iflags = nir_bcsel(&b, has_inst, raw_iflags, nir_imm_int(&b, 0));
      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_iand_imm(&b, d[0], M5_TRI_MARKER_OPAQUE));

      nir_push_if(&b, nir_inot(&b, rt_opacity_culled(&b, ray_flags, opaque)));
      {
         nir_def *v0 = nir_vec3(&b, d[1], d[5], d[9]);
         nir_def *v1 = nir_vec3(&b, d[2], d[6], d[10]);
         nir_def *v2 = nir_vec3(&b, d[3], d[7], d[11]);
         nir_def *v3 = nir_vec3(&b, d[4], d[8], d[12]);
         nir_def *sv0 = rt_shear_vertex(&b, &shear, v0, org);
         nir_def *sv1 = rt_shear_vertex(&b, &shear, v1, org);
         nir_def *sv2 = rt_shear_vertex(&b, &shear, v2, org);
         nir_def *sv3 = rt_shear_vertex(&b, &shear, v3, org);

         /* A negated face-cull flag is a NaN, so masking and negating it gives
          * the bound rt_tri_coverage() takes: 0 or NaN. */
         nir_def *cull_flags =
            nir_bcsel(&b, nir_test_mask(&b, iflags, M5_INST_FACING_CULL_DISABLE),
                      nir_imm_int(&b, 0), ray_flags);
         nir_def *flip = nir_ixor(&b, nir_test_mask(&b, iflags, M5_INST_FLIP_FACING),
                                  shear.swapped);
         nir_def *cull_back =
            nir_imm_int(&b, SpvRayFlagsCullBackFacingTrianglesKHRMask);
         nir_def *cull_front =
            nir_imm_int(&b, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
         nir_def *positive_bound = nir_ineg(
            &b, nir_iand(&b, cull_flags, nir_bcsel(&b, flip, cull_back, cull_front)));
         nir_def *negative_bound = nir_ineg(
            &b, nir_iand(&b, cull_flags, nir_bcsel(&b, flip, cull_front, cull_back)));

         nir_def *u_a = rt_edge(&b, sv2, sv1);
         nir_def *v_a = rt_edge(&b, sv0, sv2);
         nir_def *w_a = rt_edge(&b, sv1, sv0);
         struct rt_tri_hit hit_a =
            rt_tri_coverage(&b, sv0, sv1, sv2, u_a, v_a, w_a, shear.swapped,
                            positive_bound, negative_bound);

         /* A hit may tie the ray's own tmax but must be closer than a committed
          * hit. A committed t is at least tmin and so never negative: the float
          * before it is its bits minus one, and zero gives a NaN that nothing
          * passes. */
         nir_def *tmax = nir_isub(
            &b, old_committed_t,
            nir_ubitfield_extract_imm(&b, old_status,
                                      ffs(HK_M5_RT_S10_COMMITTED) - 1, 1));
         rt_tri_distance(&b, &hit_a, sv0, sv1, sv2, u_a, v_a, w_a, tmin, tmax);
         nir_def *flags_a = nir_bcsel(&b, nir_ixor(&b, hit_a.positive, flip),
                                      nir_imm_int(&b, HK_M5_RT_CAND_FRONTFACE),
                                      nir_imm_int(&b, 0));
         nir_def *commit_a = nir_iand(&b, hit_a.hit, opaque);

         nir_def *word_a = d[14], *word_b = d[15];
         nir_def *no_hit = nir_imm_false(&b);
         nir_def *no_value = nir_undef(&b, 1, 32);
         struct rt_tri_hit hit_b;
         nir_def *flags_b;
         nir_if *b_if = nir_push_if(
            &b, nir_iand(&b, nir_ine(&b, word_a, word_b),
                         nir_inot(&b, nir_iand(&b, term_first, commit_a))));
         b_if->control = nir_selection_control_dont_flatten;
         {
            /* Triangle B is sv2, sv1, sv3. Taking its edges in the opposite
             * order reuses u_a as is and negates all three edge functions, so
             * the two windings trade places. t and the barycentrics do not
             * change, as both the numerators and the determinant negate. */
            nir_def *u_b = rt_edge(&b, sv1, sv3);
            nir_def *v_b = rt_edge(&b, sv3, sv2);
            hit_b = rt_tri_coverage(&b, sv2, sv1, sv3, u_b, v_b, u_a,
                                    shear.swapped, negative_bound,
                                    positive_bound);
            nir_def *tmax_b = nir_bcsel(&b, commit_a,
                                        nir_iadd_imm(&b, hit_a.t, -1), tmax);
            rt_tri_distance(&b, &hit_b, sv2, sv1, sv3, u_b, v_b, u_a, tmin,
                            tmax_b);
            flags_b = nir_bcsel(
               &b, nir_ixor(&b, hit_b.positive, flip),
               nir_imm_int(&b, HK_M5_RT_S10_LEAF_TRI_B),
               nir_imm_int(&b, HK_M5_RT_S10_LEAF_TRI_B | HK_M5_RT_CAND_FRONTFACE));
         }
         nir_pop_if(&b, NULL);
         hit_b.hit = nir_if_phi(&b, hit_b.hit, no_hit);
         hit_b.t = nir_if_phi(&b, hit_b.t, no_value);
         hit_b.b1 = nir_if_phi(&b, hit_b.b1, no_value);
         hit_b.b2 = nir_if_phi(&b, hit_b.b2, no_value);
         flags_b = nir_if_phi(&b, flags_b, no_value);

         /* Opacity is a property of the leaf: either its closest hit commits,
          * or every hit becomes a candidate. Keep the two apart, so that a wave
          * can jump over the one no lane needs. */
         nir_def *any_hit = nir_ior(&b, hit_a.hit, hit_b.hit);
         nir_push_if(&b, nir_iand(&b, any_hit, nir_inot(&b, opaque)));
         {
            nir_def *slot_a =
               nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
            nir_def *slot_b = nir_iadd(&b, slot_a, nir_b2i32(&b, hit_a.hit));
            nir_def *total = nir_iadd(&b, slot_b, nir_b2i32(&b, hit_b.hit));
            nir_push_if(&b, nir_iand(&b, hit_a.hit,
                                     nir_ult_imm(&b, slot_a, max_cands)));
            {
               rt_store_tri_record(
                  &b, rt_s10_cand_addr(&b, s10_warp, s10_lane, slot_a), leaf_va,
                  inst_w, d[13], word_a, flags_a, hit_a.t, hit_a.b1, hit_a.b2);
            }
            nir_pop_if(&b, NULL);
            nir_push_if(&b, nir_iand(&b, hit_b.hit,
                                     nir_ult_imm(&b, slot_b, max_cands)));
            {
               rt_store_tri_record(
                  &b, rt_s10_cand_addr(&b, s10_warp, s10_lane, slot_b), leaf_va,
                  inst_w, d[13], word_b, flags_b, hit_b.t, hit_b.b1, hit_b.b2);
            }
            nir_pop_if(&b, NULL);

            nir_def *st = nir_ior(
               &b, nir_iand_imm(&b, old_status, ~HK_M5_RT_S10_CAND_MASK),
               nir_umin_imm(&b, total, max_cands));
            st = nir_bcsel(&b, nir_ugt_imm(&b, total, max_cands),
                           nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
            nir_store_var(&b, status_v, st, 1);
         }
         nir_pop_if(&b, NULL);

         /* tmax_b already made triangle B's hit the closer one. */
         nir_def *has_op = nir_iand(&b, any_hit, opaque);
         nir_def *op_t = nir_bcsel(&b, hit_b.hit, hit_b.t, hit_a.t);
         nir_store_var(&b, has_op_v, has_op, 1);
         nir_store_var(&b, op_t_v, nir_bcsel(&b, has_op, op_t, old_committed_t), 1);

         /* Shaders read this record after traversal ends, and copy a candidate
          * they accept into it. Preserve prior hits across suspends unless this
          * callback replaces them. Visibility rays consume only status, and
          * end here. */
         nir_def *vis_fast = nir_iand(
            &b, nir_test_mask(&b, nir_load_var(&b, status_v),
                              HK_M5_RT_S10_VISIBILITY_ONLY),
            term_first);
         nir_push_if(&b, nir_iand(&b, has_op, nir_inot(&b, vis_fast)));
         {
            rt_store_tri_record(
               &b, rt_s10_comm_addr(&b, s10_warp, s10_lane), leaf_va, inst_w,
               d[13], nir_bcsel(&b, hit_b.hit, word_b, word_a),
               nir_bcsel(&b, hit_b.hit, flags_b, flags_a), op_t,
               nir_bcsel(&b, hit_b.hit, hit_b.b1, hit_a.b1),
               nir_bcsel(&b, hit_b.hit, hit_b.b2, hit_a.b2));
            nir_def *admit_at =
               rt->split_scs ? nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 4),
                                            HK_M5_RT_G18_A_TMAX_B)
                             : nir_iadd_imm(&b, rt_s3_base(&b, tid), 0x18);
            rt_scs_store(&b, hk_m5_rt_admit_tmax(&b, op_t), admit_at);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *has_op = nir_load_var(&b, has_op_v);
   nir_def *op_t = nir_load_var(&b, op_t_v);
   nir_def *status = nir_load_var(&b, status_v);
   nir_def *run_early = nir_iand(&b, nir_ior(&b, old_cv, has_op), term_first);
   nir_def *cand_cnt = nir_iand_imm(&b, status, HK_M5_RT_S10_CAND_MASK);
   nir_def *susp = nir_iand(
      &b, nir_inot(&b, run_early),
      nir_ior(&b, force_suspend,
              nir_ugt_imm(&b, cand_cnt, suspend_thresh)));

   /* With a zero threshold every candidate suspends, so new candidates need no
    * test of their own. */
   nir_def *changed = nir_ior(&b, has_op, susp);
   if (suspend_thresh > 0)
      changed = nir_ior(&b, changed, nir_ine(&b, status, old_status));
   nir_push_if(&b, changed);
   {
      nir_def *st = nir_bcsel(
         &b, has_op,
         nir_ior_imm(&b, status,
                     HK_M5_RT_S10_COMMITTED | HK_M5_RT_S10_NEW_COMMITTED),
         status);
      st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
      if (rt->split_scs) {
         nir_def *did_rel =
            nir_iand(&b, has_op,
                     nir_inot(&b, nir_ior(&b, run_early, susp)));
         nir_def *saved_slot1 =
            nir_test_mask(&b, status, HK_M5_RT_S10_S6_SAVED_SLOT1);
         nir_def *active_slot1 = nir_load_var(&b, active_slot1_v);
         nir_def *new_slot1 = nir_bcsel(&b, did_rel, active_slot1, saved_slot1);
         st = nir_bcsel(&b, new_slot1,
                        nir_ior_imm(&b, st, HK_M5_RT_S10_S6_SAVED_SLOT1),
                        nir_iand_imm(&b, st, ~HK_M5_RT_S10_S6_SAVED_SLOT1));
         nir_push_if(&b, nir_iand(&b, did_rel,
                                  nir_ixor(&b, active_slot1, saved_slot1)));
         {
            nir_def *clear_addr = nir_iadd(
               &b, rt_s6_base(&b, tid, rt),
               nir_bcsel(&b, active_slot1, nir_imm_int(&b, 0u),
                         nir_imm_int(&b, 8u)));
            rt_scs_store(&b, nir_imm_ivec2(&b, 0, 0), clear_addr);
         }
         nir_pop_if(&b, NULL);
      }
      /* op_t is the old value unless this callback committed a hit. */
      rt_scs_store(&b, nir_vec2(&b, op_t, st), s10_hdr);
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, rt, s1_base, slane, raw_sr58, nir_imm_true(&b),
                        run_early, susp, has_op);
   return b.shader;
}

/* Stage-B AABB intersection callback (IFT slot 560).
 * With HK_M5_RT_AABB_CTRL max_parallel_leaves_log2 = 0, each active lane in a
 * wave belongs to a distinct ray (at most one AABB leaf per ray per wave). */
nir_shader *
hk_m5_rt_build_aabb_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_aabb_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *s1_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_hi = nir_iand_imm(&b, s1_c4, 0xffffu);
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, s1_c4, 16), 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr = rt_scs_load(&b, 4, s10_hdr);
   nir_def *old_committed_t = nir_channel(&b, hdr, 0);
   nir_def *old_status = nir_channel(&b, hdr, 1);
   nir_def *ray_flags = nir_channel(&b, hdr, 2);
   nir_def *tmin = nir_channel(&b, hdr, 3);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *old_cnt = nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *run_early = nir_iand(&b, old_cv, term_first);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipAABBsKHRMask), run_early);

   const uint32_t max_cands = hk_m5_rt_s10_max_cands(rt);
   const uint32_t suspend_thresh = hk_m5_rt_s10_suspend_thresh(rt);

   nir_variable *hit_v = nir_local_variable_create(b.impl, glsl_bool_type(), "hit");
   nir_store_var(&b, hit_v, nir_imm_false(&b), 1);

   const enum gl_access_qualifier ro_access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      nir_def *d[12];
      for (unsigned q = 0; q < 3; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16, .access = ro_access);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }
      nir_def *lo = nir_vec3(&b, d[1], d[2], d[3]);
      nir_def *hi = nir_vec3(&b, d[4], d[5], d[6]);
      nir_def *geom_word = d[7];

      nir_def *inst_w = rt_select_inst_ptr(&b, rt_load_s6(&b, tid, rt),
                                           old_status, rt, NULL);
      nir_def *inst_va = nir_pack_64_2x32(&b, inst_w);
      nir_def *has_inst = nir_ine_imm(&b, inst_va, 0);
      nir_def *zero_iflags = nir_imm_int(&b, 0);
      nir_def *iflags = zero_iflags;
      nir_push_if(&b, has_inst);
      {
         iflags = nir_load_global(&b, 1, 32,
                                  nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
                                  .align_mul = 4, .access = ro_access);
      }
      nir_pop_if(&b, NULL);
      iflags = nir_if_phi(&b, iflags, zero_iflags);

      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_iand_imm(&b, geom_word, M5_AABB_OPAQUE));

      nir_push_if(&b, nir_inot(&b, rt_opacity_culled(&b, ray_flags, opaque)));
      {
         nir_def *org, *dir;
         rt_load_ray(&b, tid, has_inst, rt, &org, &dir);

         nir_def *inv = nir_frcp(&b, dir);
         nir_def *t0 = nir_fmul(&b, nir_fsub(&b, lo, org), inv);
         nir_def *t1 = nir_fmul(&b, nir_fsub(&b, hi, org), inv);
         nir_def *tn3 = nir_fmin(&b, t0, t1);
         nir_def *tf3 = nir_fmax(&b, t0, t1);
         nir_def *still = nir_feq_imm(&b, dir, 0.0f);
         nir_def *in_slab = nir_iand(&b, nir_fge(&b, org, lo), nir_fge(&b, hi, org));
         nir_def *big = nir_imm_vec3(&b, FLT_MAX, FLT_MAX, FLT_MAX);
         nir_def *nbig = nir_fneg(&b, big);
         tn3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, nbig, big), tn3);
         tf3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, big, nbig), tf3);
         nir_def *tn = nir_fmax(&b, nir_fmax(&b, nir_channel(&b, tn3, 0),
                                             nir_channel(&b, tn3, 1)),
                                nir_channel(&b, tn3, 2));
         nir_def *tf = nir_fmin(&b, nir_fmin(&b, nir_channel(&b, tf3, 0),
                                             nir_channel(&b, tf3, 1)),
                                nir_channel(&b, tf3, 2));
         tn = nir_fsub(&b, tn, nir_fmul_imm(&b, nir_fabs(&b, tn), M5_BOX_EPSILON));
         tf = nir_fadd(&b, tf, nir_fmul_imm(&b, nir_fabs(&b, tf), M5_BOX_EPSILON));
         nir_def *box_hit = nir_iand(
            &b, nir_fge(&b, tf, tn),
            nir_iand(&b, nir_fge(&b, tf, tmin), nir_fge(&b, old_committed_t, tn)));

         nir_push_if(&b, box_hit);
         {
            nir_store_var(&b, hit_v, nir_imm_true(&b), 1);
            nir_push_if(&b, nir_ult_imm(&b, old_cnt, max_cands));
            {
               nir_def *c_at =
                  rt_s10_cand_addr(&b, s10_warp, s10_lane, old_cnt);
               nir_def *prim = nir_iand_imm(&b, d[8], M5_PRIM_INDEX_MASK);
               nir_def *geom = nir_iand_imm(&b, geom_word, M5_AABB_GEOMETRY_MASK);
               nir_def *cf = nir_bcsel(
                  &b, opaque,
                  nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB | HK_M5_RT_CAND_OPAQUE),
                  nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB));
               rt_scs_store(&b,
                            nir_vec4(&b, tn, nir_imm_float(&b, 0.0f),
                                     nir_imm_float(&b, 0.0f), prim),
                            c_at);
               rt_scs_store(&b,
                            nir_vec4(&b, geom, cf, nir_channel(&b, inst_w, 0),
                                     nir_channel(&b, inst_w, 1)),
                            nir_iadd_imm(&b, c_at, 16));
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *hit = nir_load_var(&b, hit_v);
   nir_def *total = nir_iadd(&b, old_cnt, nir_b2i32(&b, hit));
   nir_def *susp = nir_iand(
      &b, nir_inot(&b, run_early),
      nir_ior(&b, force_suspend,
              nir_ugt_imm(&b, total, suspend_thresh)));

   nir_push_if(&b, nir_ior(&b, hit, susp));
   {
      nir_def *new_cnt = nir_umin(&b, total, nir_imm_int(&b, max_cands));
      nir_def *st = nir_ior(
         &b, nir_iand_imm(&b, old_status, ~HK_M5_RT_S10_CAND_MASK), new_cnt);
      st = nir_bcsel(&b, nir_ugt_imm(&b, total, max_cands),
                     nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
      st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
      rt_scs_store(&b, st, nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, rt, s1_base, slane, raw_sr58, nir_imm_true(&b),
                        run_early, susp, nir_imm_false(&b));
   return b.shader;
}

nir_shader *
hk_m5_rt_build_nop_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_nop_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *batch = nir_u2u32(&b, nir_load_scs_batch_index_agx(&b));
   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));
   nir_def *s1_base = nir_ishl_imm(&b, batch, 9);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   nir_def *is_leader = rt_load_is_leader(&b, s1_base, slane);
   nir_def *meta_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, meta_c4, 16), 0);

   nir_push_if(&b, nir_iand(&b, is_leader, force_suspend));
   {
      nir_def *st = rt_scs_load(&b, 1, nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
      rt_scs_store(&b, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED),
                   nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, rt, s1_base, slane, raw_sr58, is_leader,
                        nir_imm_false(&b), force_suspend, nir_imm_false(&b));
   return b.shader;
}

#define HK_M5_RT_VA_LIMIT (UINT64_C(1) << 48)

static bool
hk_m5_rt_va_span_ok(uint64_t addr, uint64_t len, uint64_t align)
{
   return addr != 0 && len != 0 &&
          (align <= 1u || (addr & (align - 1u)) == 0) &&
          len <= HK_M5_RT_VA_LIMIT &&
          addr <= HK_M5_RT_VA_LIMIT - len;
}

static bool
hk_m5_rt_bo_va_ok(const struct agx_bo *bo, uint64_t required, uint64_t align)
{
   return bo && bo->va && bo->size >= required &&
          bo->va->size_B >= required &&
          hk_m5_rt_va_span_ok(bo->va->addr, required, align);
}

static bool
hk_m5_rt_code_reserve(const struct hk_m5_rt *rt, uint32_t size,
                      uint32_t *at_out, uint8_t **map_out, uint64_t *va_out)
{
   if (!rt || !rt->code || !rt->code->va || size == 0)
      return false;

   const uint64_t code_limit =
      MIN3((uint64_t)HK_M5_RT_CODE_B, (uint64_t)rt->code->size,
           rt->code->va->size_B);
   if (rt->code_used > code_limit ||
       rt->code_used > UINT32_MAX - (HK_M5_RT_CODE_ALIGN - 1u))
      return false;

   const uint32_t at = ALIGN_POT(rt->code_used, HK_M5_RT_CODE_ALIGN);
   if (at > code_limit || size > code_limit - at)
      return false;
   if (!hk_m5_rt_va_span_ok(rt->code->va->addr, (uint64_t)at + size,
                            HK_M5_RT_CODE_ALIGN))
      return false;

   uint8_t *map = agx_bo_map(rt->code);
   if (!map)
      return false;

   *at_out = at;
   *map_out = map;
   *va_out = rt->code->va->addr + at;
   return true;
}

bool
hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                        struct hk_m5_rt_program *out)
{
   if (!dev || !nir || !out)
      return false;

   struct hk_m5_rt *rt = &dev->m5_rt;
   if (!rt->code || !rt->code->va || !agx_bo_map(rt->code))
      return false;

   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   agx_preprocess_nir(nir);
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      mesa_loge("M5 RT intersection program compile failed (%s)",
                nir->info.name ? nir->info.name : "?");
      return false;
   }

   if (part.info.rodata.size_16) {
      mesa_loge("M5 RT intersection program has unexpected rodata (%s: %u halfs)",
                nir->info.name ? nir->info.name : "?",
                part.info.rodata.size_16);
      free(part.binary);
      return false;
   }

   const uint32_t size = part.info.main_size;
   const uint32_t main_off = part.info.main_offset;
   uint32_t at = 0;
   uint8_t *code_map = NULL;
   uint64_t code_va = 0;
   bool ok = part.binary && size && part.info.nr_gprs &&
             part.info.nr_gprs <= 256u &&
             main_off <= part.info.binary_size &&
             size <= part.info.binary_size - main_off &&
             hk_m5_rt_code_reserve(rt, size, &at, &code_map, &code_va);
   if (ok) {
      memcpy(code_map + at, (const uint8_t *)part.binary + main_off, size);
      rt->code_used = at + size;
      *out = (struct hk_m5_rt_program){
         .va = code_va,
         .size = size,
         .nr_gprs = part.info.nr_gprs,
         .staging_known = part.info.agx3_staging_known,
         .staging_halfs = part.info.agx3_staging_halfs,
      };
   }
   free(part.binary);
   return ok;
}

uint64_t
hk_m5_rt_upload_entry(struct hk_device *dev, const struct hk_m5_rt_program *body)
{
   if (!dev || !body || !body->size || !body->nr_gprs ||
       body->nr_gprs > 256u ||
       !hk_m5_rt_va_span_ok(body->va, body->size, 1u))
      return 0;

   struct hk_m5_rt *rt = &dev->m5_rt;
   uint32_t at = 0;
   uint8_t *code_map = NULL;
   uint64_t program_va = 0;
   if (!hk_m5_rt_code_reserve(rt, 1u, &at, &code_map, &program_va))
      return 0;

   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_va,
      .shader_va = body->va,
      .shader_binary_size = body->size,
      .nr_gprs = body->nr_gprs,
      .compiler_d_valid = body->staging_known,
      .compiler_d = body->staging_halfs * 2,
      .usc_clusters = dev->dev.params.num_clusters_total,
   };
   struct agx3_g17p_graphics_program program;
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      if (!agx3_g18g_compute_program_generate(&desc, &program) || !program.length)
         return 0;
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, program.length),
             program.bytes, program.length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = body->nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      const bool ok = agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) &&
                      code.size <= sizeof(program.bytes);
      if (ok) {
         memcpy(program.bytes, code.data, code.size);
         program.length = code.size;
      }
      util_dynarray_fini(&code);
      if (!ok) {
         mesa_loge("G18G RT intersection Ioto not re-encoded: %s at +0x%x",
                   why ? why : "too long", at);
         return 0;
      }
   } else if (!agx3_g17g_compute_program_generate(dev->dev.chip, &desc,
                                                  &program) ||
              !program.length) {
      return 0;
   }
   if (!hk_m5_rt_code_reserve(rt, program.length, &at, &code_map, &program_va))
      return 0;
   memcpy(code_map + at, program.bytes, program.length);
   rt->code_used = at + program.length;
   return program_va;
}

static bool
hk_m5_rt_init_table(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct hk_m5_rt_program tri_body, aabb_body, nop_body;

   nir_shader *tri_nir = hk_m5_rt_build_tri_program(rt);
   bool ok = hk_m5_rt_upload_program(dev, tri_nir, &tri_body);
   ralloc_free(tri_nir);
   if (!ok)
      return false;

   nir_shader *aabb_nir = hk_m5_rt_build_aabb_program(rt);
   ok = hk_m5_rt_upload_program(dev, aabb_nir, &aabb_body);
   ralloc_free(aabb_nir);
   if (!ok)
      return false;

   nir_shader *nop_nir = hk_m5_rt_build_nop_program(rt);
   ok = hk_m5_rt_upload_program(dev, nop_nir, &nop_body);
   ralloc_free(nop_nir);
   if (!ok)
      return false;

   const uint64_t tri_entry = hk_m5_rt_upload_entry(dev, &tri_body);
   const uint64_t aabb_entry = hk_m5_rt_upload_entry(dev, &aabb_body);
   const uint64_t nop_entry = hk_m5_rt_upload_entry(dev, &nop_body);
   if (!tri_entry || !aabb_entry || !nop_entry)
      return false;

   uint64_t *table = (uint64_t *)((uint8_t *)agx_bo_map(rt->pool) +
                                  HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   const unsigned slots = rt->table_blocks * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B);
   for (unsigned s = 0; s < slots; ++s) {
      if (s >= HK_M5_RT_TRI_SLOT_BASE &&
          s < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT) {
         table[2 * s] = tri_entry;
         table[2 * s + 1] = HK_M5_RT_TRI_CTRL;
      } else if (s >= HK_M5_RT_AABB_SLOT_BASE &&
                 s < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT) {
         table[2 * s] = aabb_entry;
         table[2 * s + 1] = HK_M5_RT_AABB_CTRL;
      } else if (s >= HK_M5_RT_NONLEAF_SLOT_BASE &&
                 s < HK_M5_RT_NONLEAF_SLOT_BASE + HK_M5_RT_NONLEAF_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NONLEAF_CTRL;
      } else if (s >= HK_M5_RT_SERIAL_SLOT_BASE &&
                 s < HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_SERIAL_CTRL;
      } else {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NOP_CTRL;
      }
   }

   rt->default_program = nop_entry;
   rt->default_control = HK_M5_RT_DEFAULT_CTRL;
   return true;
}

VkResult
hk_m5_rt_init(struct hk_device *dev)
{
   if (!dev)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct hk_m5_rt *rt = &dev->m5_rt;
   memset(rt, 0, sizeof(*rt));
   if (!hk_m5_rt_supported(&dev->dev))
      return VK_SUCCESS;

   /* Ray tracing pipelines on M5 require the native intersector; silently
    * leaving rt->enabled false would fall back to legacy BVH traversal
    * against M5-format structures. */
   const VkResult fail_result = dev->vk.enabled_features.rayTracingPipeline
                                   ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                                   : VK_SUCCESS;

   hk_m5_rt_s10_config_for_thresh(HK_M5_RT_S10_SUSPEND_THRESH,
                                  &rt->s10_stride_shift, &rt->s10_max_cands,
                                  &rt->s10_suspend_thresh);

   rt->layout = (struct hk_m5_rt_layout){
      .cliques = HK_M5_RT_SHIPPED_CLIQUES,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = 1u << rt->s10_stride_shift,
   };
   rt->scs_layout = hk_m5_rt_pack_layout(&rt->layout);
   uint32_t total_B;
   if (!hk_m5_rt_layout_ends(rt->scs_layout, &rt->stacks_end, &rt->driver_end,
                             &total_B)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   /* The auxiliary allocation is a per-USC page count on top of the
    * layout's pages; the kernel allots at least 8. Take the fixed state
    * (sections 1 and 2) and the level records (section 6). */
   const uint32_t level_B =
      rt->layout.cliques * 256 * (rt->layout.levels + (rt->layout.levels > 1));
   rt->user_start = rt->driver_end + level_B;
   rt->auxiliary_pages =
      DIV_ROUND_UP(HK_M5_RT_SCS_STATE_B + level_B, HK_M5_RT_SCS_PAGE_B);

   rt->pool_B = HK_M5_RT_POOL_B;
   rt->pool = agx_bo_create(&dev->dev, rt->pool_B, rt->pool_B,
                            AGX_BO_WRITEBACK, "M5 intersection table");
   enum agx_bo_flags code_flags = AGX_BO_EXEC | AGX_BO_LOW_VA;
   rt->code = agx_bo_create(&dev->dev, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN,
                            code_flags, "M5 intersection programs");
   rt->as_table_uniform =
      agx_bo_create(&dev->dev, 4096, 4096, AGX_BO_WRITEBACK,
                    "M5 RT AS table uniform");
   if (!hk_m5_rt_bo_va_ok(rt->pool, rt->pool_B, HK_M5_RT_POOL_B) ||
       !hk_m5_rt_bo_va_ok(rt->code, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN) ||
       !hk_m5_rt_bo_va_ok(rt->as_table_uniform, 4096u, 4096u) ||
       !agx_bo_map(rt->pool) || !agx_bo_map(rt->code) ||
       !agx_bo_map(rt->as_table_uniform)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   memset(agx_bo_map(rt->pool), 0, rt->pool_B);
   memset(agx_bo_map(rt->code), 0, HK_M5_RT_CODE_B);
   memset(agx_bo_map(rt->as_table_uniform), 0, 4096);
   uint64_t *u = (uint64_t *)agx_bo_map(rt->as_table_uniform);
   u[0] = rt->as_table_uniform->va->addr + 64u;
   u[1] = rt->as_table_uniform->va->addr + 128u + 48u;
   if (dev->m5_as_table_va)
      u[2] = dev->m5_as_table_va->addr;
   rt->split_scs = agx_chip_is_agx3d(dev->dev.chip);
   rt->table_blocks = HK_M5_RT_BLOCKS;
   if (!hk_m5_rt_init_table(dev) ||
       agx_bo_sync_for_device(rt->as_table_uniform, 0, 4096) ||
       agx_bo_sync_for_device(rt->pool, 0, rt->pool_B)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   rt->enabled = true;
   return VK_SUCCESS;
}

void
hk_m5_rt_finish(struct hk_device *dev)
{
   if (!dev)
      return;

   struct hk_m5_rt *rt = &dev->m5_rt;
   agx_bo_unreference(&dev->dev, rt->pool);
   agx_bo_unreference(&dev->dev, rt->code);
   agx_bo_unreference(&dev->dev, rt->as_table_uniform);
   memset(rt, 0, sizeof(*rt));
}

void
hk_m5_rt_fill_compute(const struct hk_device *dev,
                      struct drm_asahi_cmd_compute_with_prior *cmd)
{
   if (!dev || !cmd)
      return;

   const struct hk_m5_rt *rt = &dev->m5_rt;
   if (!rt->enabled || !rt->pool || !rt->pool->va)
      return;

   cmd->scs_layout = rt->scs_layout;
   cmd->cdm_auxiliary_allocation = rt->auxiliary_pages;
   cmd->intersection_pool = rt->pool->va->addr;
   cmd->intersection_pool_bytes = rt->pool_B;
   cmd->intersection_first = HK_M5_RT_FIRST_BLOCK;
   cmd->intersection_count = rt->table_blocks;
   cmd->intersection_default_program = rt->default_program;
   cmd->intersection_default_control = rt->default_control;
}
