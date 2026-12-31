/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Cache redundant 2D texelFetch (txf) stencils across a compute workgroup
 * into threadgroup memory.
 *
 * Image-processing, upscaling, denoising, and sharpening compute shaders
 * commonly launch a 2D or 1D workgroup (for example 8x8, 16x16, or 64x1
 * remapped to a 16x16 tile) in which every invocation issues a 2D txf stencil
 * (such as a 3x3, 4x4, 5x5, or 7x7 footprint, or 4x 5-tap crosses) from the
 * same workgroup-uniform 2D texture. Adjacent invocations repeatedly fetch the
 * same texels:
 *   - 3x3 on 8x8: 64*9 = 576 fetches vs 10*10 = 100 unique texels (5.8x)
 *   - 4x4 on 8x8: 64*16 = 1024 fetches vs 11*11 = 121 unique texels (8.5x)
 *   - 5x5 on 8x8: 64*25 = 1600 fetches vs 12*12 = 144 unique texels (11.1x)
 *   - 4x5-tap cross on 16x16 (64 threads): 1280 vs 18*18 = 324 texels (4.0x)
 *
 * This pass runs in agx_optimize_nir() ahead of compute shared-memory
 * vectorization, element-index lowering, and subgroup lowering, and handles
 * two general cases without any chip/board gates:
 *
 * 1. Static local-affine tiles:
 *    All taps decompose into `uniform_origin + local_expr(lid) + const_off`
 *    (with optional matching workgroup-uniform clamp). The tile dimensions are
 *    known at compile time, multiple textures sharing the same tile geometry
 *    batch into a single cooperative load + single workgroup barrier, consumer
 *    clamps become dead code, and constant tap offsets fold directly into
 *    hardware shared-load immediate offsets.
 *
 * 2. Dynamic bounding-box tiles:
 *    When a >= 8-tap 2D txf stencil uses scaled, jittered, or reprojected
 *    coordinates (for example motion-vector history reprojection or upscaler
 *    low-res input color fetches), the pass hoists the pure coordinate math to
 *    uniform control flow, reduces the workgroup 2D coordinate bounding box via
 *    subgroup imin/imax + a tiny per-subgroup shared reduction, and when the
 *    bounding box fits inside the shared-memory tile budget, cooperatively
 *    fills the tile once and serves all stencil taps from threadgroup memory.
 *
 * Disjoint sequential phases reuse the same threadgroup-memory scratch buffer
 * (inserting a workgroup barrier before overwriting prior phase data) so total
 * shared_size stays within the occupancy-friendly budget.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define MIN_WG_SIZE          32u
#define MAX_WG_SIZE          256u
#define MIN_STATIC_TAPS      5u
#define MIN_DYNAMIC_TAPS     8u
#define MAX_GROUP_TAPS       64u
#define MAX_UNIQUE_AXIS_COORDS 8u
#define MAX_AFFINE_TERMS     4u
#define MAX_LOCAL_TERMS      3u
#define MAX_DYN_DIM          24u
#define DYN_MAX_FP_PER_TEX   24u
#define MAX_TOTAL_SHARED_B   16384u
#define UNROLL_MAX_ITERS     3u

enum wg_state {
   WG_UNKNOWN = 0,
   WG_VISITING = 1,
   WG_YES = 2,
   WG_NO = 3,
};

struct wg_ctx {
   uint8_t *memo;
   unsigned n_defs;
};

static bool scalar_is_wg_uniform(nir_def *def, unsigned comp,
                                 struct wg_ctx *ctx);

static bool
def_all_comps_wg_uniform(nir_def *def, struct wg_ctx *ctx)
{
   if (!def || def->num_components > 4)
      return false;
   for (unsigned c = 0; c < def->num_components; c++) {
      if (!scalar_is_wg_uniform(def, c, ctx))
         return false;
   }
   return true;
}

static bool
scalar_is_wg_uniform(nir_def *def, unsigned comp, struct wg_ctx *ctx)
{
   if (!def || comp >= 4 || def->index >= ctx->n_defs)
      return false;

   uint8_t *slot = &ctx->memo[def->index * 4 + comp];
   if (*slot == WG_YES)
      return true;
   if (*slot == WG_NO || *slot == WG_VISITING)
      return false;

   *slot = WG_VISITING;

   nir_instr *instr = nir_def_instr(def);
   bool ok = false;

   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec(alu->op)) {
         if (comp < nir_op_infos[alu->op].num_inputs) {
            ok = scalar_is_wg_uniform(alu->src[comp].src.ssa,
                                      alu->src[comp].swizzle[0], ctx);
         }
      } else if (nir_op_infos[alu->op].output_size == 0) {
         ok = true;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (!scalar_is_wg_uniform(alu->src[i].src.ssa,
                                      alu->src[i].swizzle[comp], ctx)) {
               ok = false;
               break;
            }
         }
      } else {
         ok = true;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            unsigned n = nir_ssa_alu_instr_src_components(alu, i);
            for (unsigned j = 0; j < n; j++) {
               if (!scalar_is_wg_uniform(alu->src[i].src.ssa,
                                         alu->src[i].swizzle[j], ctx)) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               break;
         }
      }
      break;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_work_dim:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_preamble:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 0);
         ok = true;
         break;

      case nir_intrinsic_load_vbo_base_agx:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_load_texture_handle_agx:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
         ok = true;
         for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
              i++) {
            if (!def_all_comps_wg_uniform(intr->src[i].ssa, ctx)) {
               ok = false;
               break;
            }
         }
         break;

      default:
         ok = false;
         break;
      }
      break;
   }

   default:
      ok = false;
      break;
   }

   *slot = ok ? WG_YES : WG_NO;
   return ok;
}

static bool
scalar_equal(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);
   return a.def == b.def && a.comp == b.comp;
}

static bool
cf_node_has_early_exit(nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt)
               return true;
         } else if (instr->type == nir_instr_type_call ||
                    instr->type == nir_instr_type_cmat_call) {
            return true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_terminate ||
                op == nir_intrinsic_terminate_if ||
                op == nir_intrinsic_demote || op == nir_intrinsic_demote_if)
               return true;
         }
      }
      return false;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      return false;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body) {
         if (cf_node_has_early_exit(child))
            return true;
      }
      return false;
   }
   default:
      return true;
   }
}

/* Returns true if an instruction may alias a sampled texture read or act as a
 * memory/execution barrier across which a txf must not be hoisted.
 * `writeonly restrict` storage image stores cannot alias read-only sampled
 * textures (SAMPLED_IMAGE) in SPIR-V/Vulkan. */
static bool
instr_blocks_tex_hoist(nir_instr *instr, bool *is_wg_barrier)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
          (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared)) {
         if (is_wg_barrier)
            *is_wg_barrier = true;
      }
      return true;

   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_global_atomic_agx:
   case nir_intrinsic_global_atomic_swap_agx:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_store_block_agx:
   case nir_intrinsic_image_deref_store_block_agx:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_image_heap_store_block_agx:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      return true;

   case nir_intrinsic_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_bindless_image_store: {
      enum gl_access_qualifier acc = nir_intrinsic_access(intr);
      if ((acc & (ACCESS_RESTRICT | ACCESS_NON_READABLE)) ==
          (ACCESS_RESTRICT | ACCESS_NON_READABLE))
         return false;
      return true;
   }

   default:
      return false;
   }
}

static bool
cf_node_blocks_tex_hoist(nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr_blocks_tex_hoist(instr, NULL))
            return true;
         /* Don't hoist across shared memory writes/reads in an intervening
          * if-block, since our scratch tile allocation stays disjoint from
          * pre-existing shared_size, but an intervening barrier would also
          * catch above. Still keep intervening ifs simple. */
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_store_shared ||
                op == nir_intrinsic_shared_atomic ||
                op == nir_intrinsic_shared_atomic_swap)
               return true;
         }
      }
      return false;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (cf_node_blocks_tex_hoist(child))
            return true;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (cf_node_blocks_tex_hoist(child))
            return true;
      }
      return false;
   }
   default:
      return true;
   }
}

/* ---- Texture key & 2D txf extraction ---- */

struct txf_info {
   nir_tex_instr *tex;
   nir_scalar cx;
   nir_scalar cy;
   nir_scalar cz;
   bool has_cz;
   bool is_backend1;
   bool has_lod;
   nir_scalar lod;
   /* Up to 4 descriptor sources for matching */
   unsigned num_desc;
   nir_tex_src_type desc_type[4];
   nir_scalar desc_val[4];
};

static bool
tex_src_is_descriptor(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_texture_deref:
   case nir_tex_src_texture_offset:
   case nir_tex_src_texture_handle:
      return true;
   default:
      return false;
   }
}

static bool
extract_txf_info(nir_tex_instr *tex, struct wg_ctx *wg_ctx,
                 struct txf_info *out)
{
   memset(out, 0, sizeof(*out));
   if (tex->op != nir_texop_txf || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_sparse || tex->is_shadow ||
       tex->def.bit_size != 32 || tex->def.num_components > 4)
      return false;

   int coord_idx = -1;
   bool is_b1 = false;
   int lod_idx = -1;

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      nir_tex_src_type t = tex->src[i].src_type;
      nir_def *ssa = tex->src[i].src.ssa;
      if (t == nir_tex_src_backend1) {
         coord_idx = i;
         is_b1 = true;
      } else if (t == nir_tex_src_coord) {
         coord_idx = i;
         is_b1 = false;
      } else if (t == nir_tex_src_lod) {
         lod_idx = i;
      } else if (tex_src_is_descriptor(t)) {
         if (out->num_desc >= 4 || ssa->num_components != 1 ||
             !scalar_is_wg_uniform(ssa, 0, wg_ctx))
            return false;
         out->desc_type[out->num_desc] = t;
         out->desc_val[out->num_desc] = nir_scalar_resolved(ssa, 0);
         out->num_desc++;
      } else {
         /* Reject offset, min_lod, ms_index, backend2, etc. */
         return false;
      }
   }

   if (coord_idx < 0)
      return false;

   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (coord->bit_size != 32)
      return false;

   if (is_b1) {
      if (coord->num_components != 2 && coord->num_components != 3)
         return false;
      out->cx = nir_scalar_resolved(coord, 0);
      out->cy = nir_scalar_resolved(coord, 1);
      if (coord->num_components == 3) {
         out->has_cz = true;
         out->cz = nir_scalar_resolved(coord, 2);
         if (!scalar_is_wg_uniform(out->cz.def, out->cz.comp, wg_ctx))
            return false;
      }
   } else {
      unsigned expected = tex->is_array ? 3u : 2u;
      if (coord->num_components != expected)
         return false;
      out->cx = nir_scalar_resolved(coord, 0);
      out->cy = nir_scalar_resolved(coord, 1);
      if (tex->is_array) {
         out->has_cz = true;
         out->cz = nir_scalar_resolved(coord, 2);
         if (!scalar_is_wg_uniform(out->cz.def, out->cz.comp, wg_ctx))
            return false;
      }
   }

   if (lod_idx >= 0) {
      nir_def *lod = tex->src[lod_idx].src.ssa;
      if (lod->num_components != 1 || !scalar_is_wg_uniform(lod, 0, wg_ctx))
         return false;
      out->has_lod = true;
      out->lod = nir_scalar_resolved(lod, 0);
   }

   out->tex = tex;
   out->is_backend1 = is_b1;
   return true;
}

static bool
txf_same_texture(const struct txf_info *a, const struct txf_info *b)
{
   if (a->is_backend1 != b->is_backend1 || a->has_cz != b->has_cz ||
       a->has_lod != b->has_lod || a->num_desc != b->num_desc)
      return false;
   if (a->tex->texture_index != b->tex->texture_index ||
       a->tex->is_array != b->tex->is_array ||
       a->tex->dest_type != b->tex->dest_type ||
       a->tex->backend_flags != b->tex->backend_flags ||
       a->tex->def.num_components != b->tex->def.num_components)
      return false;
   if (a->has_cz && !scalar_equal(a->cz, b->cz))
      return false;
   if (a->has_lod && !scalar_equal(a->lod, b->lod))
      return false;
   for (unsigned i = 0; i < a->num_desc; i++) {
      if (a->desc_type[i] != b->desc_type[i] ||
          !scalar_equal(a->desc_val[i], b->desc_val[i]))
         return false;
   }
   return true;
}

/* ---- Clamp peeling ---- */

enum clamp_kind {
   CLAMP_NONE = 0,
   CLAMP_MIN_MAX = 1, /* imin(imax(x, lo), hi) */
   CLAMP_MAX_MIN = 2, /* imax(imin(x, hi), lo) */
};

struct peeled_coord {
   nir_scalar inner;
   enum clamp_kind kind;
   nir_scalar lo;
   nir_scalar hi;
};

static struct peeled_coord
peel_clamp(nir_scalar s, struct wg_ctx *wg_ctx)
{
   struct peeled_coord out = { .inner = s, .kind = CLAMP_NONE };

   if (!nir_scalar_is_alu(s))
      return out;

   nir_op outer_op = nir_scalar_alu_op(s);
   if (outer_op != nir_op_imin && outer_op != nir_op_imax)
      return out;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);

   nir_scalar bound_outer, mid;
   if (scalar_is_wg_uniform(b.def, b.comp, wg_ctx) && nir_scalar_is_alu(a)) {
      bound_outer = b;
      mid = a;
   } else if (scalar_is_wg_uniform(a.def, a.comp, wg_ctx) &&
              nir_scalar_is_alu(b)) {
      bound_outer = a;
      mid = b;
   } else {
      return out;
   }

   nir_op inner_op = nir_scalar_alu_op(mid);
   if ((outer_op == nir_op_imin && inner_op != nir_op_imax) ||
       (outer_op == nir_op_imax && inner_op != nir_op_imin))
      return out;

   nir_scalar ma = nir_scalar_chase_alu_src(mid, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mid, 1);

   nir_scalar bound_inner, inner;
   if (scalar_is_wg_uniform(mb.def, mb.comp, wg_ctx)) {
      bound_inner = mb;
      inner = ma;
   } else if (scalar_is_wg_uniform(ma.def, ma.comp, wg_ctx)) {
      bound_inner = ma;
      inner = mb;
   } else {
      return out;
   }

   out.inner = inner;
   if (outer_op == nir_op_imin) {
      out.kind = CLAMP_MIN_MAX;
      out.lo = bound_inner;
      out.hi = bound_outer;
   } else {
      out.kind = CLAMP_MAX_MIN;
      out.hi = bound_inner;
      out.lo = bound_outer;
   }
   return out;
}

static bool
clamp_equal(const struct peeled_coord *a, const struct peeled_coord *b)
{
   if (a->kind != b->kind)
      return false;
   if (a->kind == CLAMP_NONE)
      return true;
   return scalar_equal(a->lo, b->lo) && scalar_equal(a->hi, b->hi);
}

static nir_def *
apply_clamp(nir_builder *b, nir_def *v, const struct peeled_coord *c)
{
   if (c->kind == CLAMP_NONE)
      return v;
   nir_def *lo = nir_channel(b, c->lo.def, c->lo.comp);
   nir_def *hi = nir_channel(b, c->hi.def, c->hi.comp);
   if (c->kind == CLAMP_MIN_MAX)
      return nir_imin(b, nir_imax(b, v, lo), hi);
   return nir_imax(b, nir_imin(b, v, hi), lo);
}

/* ---- Static local-affine decomposition ---- */

enum u_term_kind {
   U_TERM_SCALAR = 0,
   U_TERM_GID_BASE_X = 1,
   U_TERM_GID_BASE_Y = 2,
};

struct u_term {
   enum u_term_kind kind;
   nir_scalar scalar;
   uint8_t shift;
   bool neg;
};

struct local_term {
   nir_scalar scalar;
   uint8_t shift;
};

struct local_affine {
   unsigned num_u;
   struct u_term u[MAX_AFFINE_TERMS];
   unsigned num_l;
   struct local_term l[MAX_LOCAL_TERMS];
   int32_t const_off;
   int32_t l_min;
   int32_t l_max;
   uint32_t known_zero_mask; /* bits provably 0 in the full expression */
   uint32_t local_possible_ones; /* bits that may be 1 in local part (no const_off) */
};

static uint32_t
mask_for_max(uint32_t max_val)
{
   if (max_val == 0)
      return 0;
   unsigned bits = 32 - __builtin_clz(max_val);
   return bits >= 32 ? 0xffffffffu : ((1u << bits) - 1u);
}

static uint32_t
uniform_known_zeros(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return ~nir_scalar_as_uint(s);
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_ishl) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned sv = nir_scalar_as_uint(sh) & 31u;
            if (sv > 0)
               return (1u << sv) - 1u;
         }
      } else if (op == nir_op_imadshl_agx) {
         /* (src0 * src1) + (src2 << src3) */
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
         bool prod_zero = (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0) ||
                          (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0);
         if (prod_zero && nir_scalar_is_const(sh)) {
            unsigned sv = nir_scalar_as_uint(sh) & 31u;
            if (sv > 0)
               return (1u << sv) - 1u;
         }
      } else if (op == nir_op_iand) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         return uniform_known_zeros(a) | uniform_known_zeros(b);
      }
   }
   return 0;
}

static bool
merge_affine_add(struct local_affine *dst, const struct local_affine *a,
                 const struct local_affine *b)
{
   if (a->num_u + b->num_u > MAX_AFFINE_TERMS ||
       a->num_l + b->num_l > MAX_LOCAL_TERMS)
      return false;

   int64_t off = (int64_t)a->const_off + (int64_t)b->const_off;
   int64_t lmin = (int64_t)a->l_min + (int64_t)b->l_min;
   int64_t lmax = (int64_t)a->l_max + (int64_t)b->l_max;
   if (off < -4096 || off > 4096 || lmin < 0 || lmax > 1024)
      return false;

   *dst = *a;
   for (unsigned i = 0; i < b->num_u; i++)
      dst->u[dst->num_u++] = b->u[i];
   for (unsigned i = 0; i < b->num_l; i++)
      dst->l[dst->num_l++] = b->l[i];
   dst->const_off = (int32_t)off;
   dst->l_min = (int32_t)lmin;
   dst->l_max = (int32_t)lmax;
   /* Conservative possible-ones for disjointness checks */
   uint32_t a_ones = ~a->known_zero_mask;
   uint32_t b_ones = ~b->known_zero_mask;
   if ((a_ones & b_ones) == 0)
      dst->known_zero_mask = ~(a_ones | b_ones);
   else
      dst->known_zero_mask = 0;
   if ((a->local_possible_ones & b->local_possible_ones) == 0)
      dst->local_possible_ones = a->local_possible_ones | b->local_possible_ones;
   else
      dst->local_possible_ones = mask_for_max((uint32_t)lmax);
   return true;
}

/* Analyze a pure local_invocation_id bit-manipulation expression. */
static bool
analyze_pure_local_range(nir_scalar s, unsigned wx, unsigned wy,
                         uint32_t *min_out, uint32_t *max_out,
                         uint32_t *ones_out, unsigned depth)
{
   if (depth > 8)
      return false;

   if (nir_scalar_is_const(s)) {
      uint32_t v = nir_scalar_as_uint(s);
      *min_out = v;
      *max_out = v;
      *ones_out = v;
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
         unsigned lim = (s.comp == 0) ? wx : (s.comp == 1 ? wy : 1u);
         *min_out = 0;
         *max_out = lim > 0 ? lim - 1u : 0;
         *ones_out = mask_for_max(*max_out);
         return true;
      }
      return false;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return analyze_pure_local_range(nir_scalar_chase_alu_src(s, 0), wx, wy,
                                      min_out, max_out, ones_out, depth + 1);

   case nir_op_iand: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      uint32_t amin, amax, aones, bmin, bmax, bones;
      if (!analyze_pure_local_range(a, wx, wy, &amin, &amax, &aones,
                                    depth + 1) ||
          !analyze_pure_local_range(b, wx, wy, &bmin, &bmax, &bones, depth + 1))
         return false;
      *min_out = 0;
      *ones_out = aones & bones;
      *max_out = MIN2(MIN2(amax, bmax), *ones_out);
      return true;
   }

   case nir_op_ushr: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned sv = nir_scalar_as_uint(sh) & 31u;
      uint32_t amin, amax, aones;
      if (!analyze_pure_local_range(a, wx, wy, &amin, &amax, &aones, depth + 1))
         return false;
      *min_out = amin >> sv;
      *max_out = amax >> sv;
      *ones_out = aones >> sv;
      return true;
   }

   case nir_op_ishl: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned sv = nir_scalar_as_uint(sh) & 31u;
      uint32_t amin, amax, aones;
      if (!analyze_pure_local_range(a, wx, wy, &amin, &amax, &aones, depth + 1))
         return false;
      if (sv >= 16 || amax > 1024)
         return false;
      *min_out = amin << sv;
      *max_out = amax << sv;
      *ones_out = aones << sv;
      return true;
   }

   case nir_op_ubfe:
   case nir_op_ubitfield_extract: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar off = nir_scalar_chase_alu_src(s, 1);
      nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(off) || !nir_scalar_is_const(bits))
         return false;
      unsigned ov = nir_scalar_as_uint(off);
      unsigned bv = nir_scalar_as_uint(bits);
      if (ov >= 32 || bv == 0 || bv > 10)
         return false;
      uint32_t amin, amax, aones;
      if (!analyze_pure_local_range(a, wx, wy, &amin, &amax, &aones, depth + 1))
         return false;
      uint32_t mask = (1u << bv) - 1u;
      *ones_out = (aones >> ov) & mask;
      *min_out = 0;
      *max_out = MIN2(amax >> ov, *ones_out);
      return true;
   }

   case nir_op_ior: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      uint32_t amin, amax, aones, bmin, bmax, bones;
      if (!analyze_pure_local_range(a, wx, wy, &amin, &amax, &aones,
                                    depth + 1) ||
          !analyze_pure_local_range(b, wx, wy, &bmin, &bmax, &bones, depth + 1))
         return false;
      if ((aones & bones) != 0)
         return false;
      *min_out = amin + bmin;
      *max_out = amax + bmax;
      *ones_out = aones | bones;
      return true;
   }

   default:
      return false;
   }
}

static bool
analyze_local_affine(nir_scalar s, unsigned wx, unsigned wy,
                     struct wg_ctx *wg_ctx, struct local_affine *out,
                     unsigned depth)
{
   memset(out, 0, sizeof(*out));
   if (depth > 10)
      return false;

   if (nir_scalar_is_const(s)) {
      int32_t v = (int32_t)nir_scalar_as_int(s);
      if (v < -4096 || v > 4096) {
         /* Treat large constants as uniform terms so bit-disjointness holds. */
         out->num_u = 1;
         out->u[0].kind = U_TERM_SCALAR;
         out->u[0].scalar = s;
         out->known_zero_mask = ~(uint32_t)v;
         return true;
      }
      out->const_off = v;
      out->known_zero_mask = ~(uint32_t)v;
      return true;
   }

   if (scalar_is_wg_uniform(s.def, s.comp, wg_ctx)) {
      out->num_u = 1;
      out->u[0].kind = U_TERM_SCALAR;
      out->u[0].scalar = s;
      out->known_zero_mask = uniform_known_zeros(s);
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_global_invocation_id &&
          (s.comp == 0 || s.comp == 1)) {
         unsigned lim = (s.comp == 0) ? wx : wy;
         out->num_u = 1;
         out->u[0].kind =
            (s.comp == 0) ? U_TERM_GID_BASE_X : U_TERM_GID_BASE_Y;
         out->num_l = 1;
         out->l[0].scalar = s; /* replaced by lid.{x,y} when building */
         out->l[0].shift = 0;
         out->l_min = 0;
         out->l_max = (int32_t)(lim - 1u);
         out->local_possible_ones = mask_for_max(lim - 1u);
         out->known_zero_mask = 0;
         return true;
      }
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id &&
          (s.comp == 0 || s.comp == 1)) {
         unsigned lim = (s.comp == 0) ? wx : wy;
         out->num_l = 1;
         out->l[0].scalar = s;
         out->l[0].shift = 0;
         out->l_min = 0;
         out->l_max = (int32_t)(lim - 1u);
         out->local_possible_ones = mask_for_max(lim - 1u);
         out->known_zero_mask = ~out->local_possible_ones;
         return true;
      }
      return false;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return analyze_local_affine(nir_scalar_chase_alu_src(s, 0), wx, wy,
                                  wg_ctx, out, depth + 1);

   case nir_op_iadd: {
      struct local_affine a, b;
      if (!analyze_local_affine(nir_scalar_chase_alu_src(s, 0), wx, wy, wg_ctx,
                                &a, depth + 1) ||
          !analyze_local_affine(nir_scalar_chase_alu_src(s, 1), wx, wy, wg_ctx,
                                &b, depth + 1))
         return false;
      return merge_affine_add(out, &a, &b);
   }

   case nir_op_isub: {
      nir_scalar sa = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sb = nir_scalar_chase_alu_src(s, 1);
      struct local_affine a;
      if (!analyze_local_affine(sa, wx, wy, wg_ctx, &a, depth + 1))
         return false;
      if (nir_scalar_is_const(sb)) {
         int32_t v = (int32_t)nir_scalar_as_int(sb);
         int64_t off = (int64_t)a.const_off - (int64_t)v;
         if (v < -4096 || v > 4096 || off < -4096 || off > 4096)
            return false;
         *out = a;
         out->const_off = (int32_t)off;
         out->known_zero_mask = 0;
         return true;
      }
      if (scalar_is_wg_uniform(sb.def, sb.comp, wg_ctx) &&
          a.num_u < MAX_AFFINE_TERMS) {
         *out = a;
         out->u[out->num_u].kind = U_TERM_SCALAR;
         out->u[out->num_u].scalar = sb;
         out->u[out->num_u].shift = 0;
         out->u[out->num_u].neg = true;
         out->num_u++;
         out->known_zero_mask = 0;
         return true;
      }
      return false;
   }

   case nir_op_imadshl_agx: {
      /* (src0 * src1) + (src2 << src3) */
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      nir_scalar ssh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(ssh))
         return false;
      unsigned sv = nir_scalar_as_uint(ssh) & 31u;

      struct local_affine a;
      memset(&a, 0, sizeof(a));
      if ((nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0) ||
          (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)) {
         a.known_zero_mask = 0xffffffffu;
      } else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 1) {
         if (!analyze_local_affine(s1, wx, wy, wg_ctx, &a, depth + 1))
            return false;
      } else if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 1) {
         if (!analyze_local_affine(s0, wx, wy, wg_ctx, &a, depth + 1))
            return false;
      } else {
         return false;
      }

      struct local_affine b;
      memset(&b, 0, sizeof(b));
      if (scalar_is_wg_uniform(s2.def, s2.comp, wg_ctx)) {
         b.num_u = 1;
         b.u[0].kind = U_TERM_SCALAR;
         b.u[0].scalar = s2;
         b.u[0].shift = (uint8_t)sv;
         b.known_zero_mask = sv > 0 ? ((1u << sv) - 1u) : 0;
      } else {
         uint32_t lmin, lmax, lones;
         if (sv >= 10 || !analyze_pure_local_range(s2, wx, wy, &lmin, &lmax,
                                                   &lones, depth + 1))
            return false;
         if ((lmax << sv) > 1024)
            return false;
         b.num_l = 1;
         b.l[0].scalar = s2;
         b.l[0].shift = (uint8_t)sv;
         b.l_min = (int32_t)(lmin << sv);
         b.l_max = (int32_t)(lmax << sv);
         b.local_possible_ones = lones << sv;
         b.known_zero_mask = ~b.local_possible_ones;
      }
      return merge_affine_add(out, &a, &b);
   }

   case nir_op_ior: {
      /* Disjoint-bit OR is exact integer addition. */
      struct local_affine a, b;
      if (!analyze_local_affine(nir_scalar_chase_alu_src(s, 0), wx, wy, wg_ctx,
                                &a, depth + 1) ||
          !analyze_local_affine(nir_scalar_chase_alu_src(s, 1), wx, wy, wg_ctx,
                                &b, depth + 1))
         return false;
      uint32_t a_ones = ~a.known_zero_mask;
      uint32_t b_ones = ~b.known_zero_mask;
      if ((a_ones & b_ones) != 0)
         return false;
      return merge_affine_add(out, &a, &b);
   }

   default: {
      /* Pure local_invocation_id bitfield/shift/mask expression. */
      uint32_t lmin, lmax, lones;
      if (!analyze_pure_local_range(s, wx, wy, &lmin, &lmax, &lones, depth + 1))
         return false;
      if (lmax > 1024)
         return false;
      out->num_l = 1;
      out->l[0].scalar = s;
      out->l[0].shift = 0;
      out->l_min = (int32_t)lmin;
      out->l_max = (int32_t)lmax;
      out->local_possible_ones = lones;
      out->known_zero_mask = ~lones;
      return true;
   }
   }
}

static int
u_term_cmp(const void *pa, const void *pb)
{
   const struct u_term *a = (const struct u_term *)pa;
   const struct u_term *b = (const struct u_term *)pb;
   if (a->kind != b->kind)
      return (int)a->kind - (int)b->kind;
   if (a->neg != b->neg)
      return (int)a->neg - (int)b->neg;
   if (a->shift != b->shift)
      return (int)a->shift - (int)b->shift;
   if (a->kind == U_TERM_SCALAR) {
      if (a->scalar.def->index != b->scalar.def->index)
         return a->scalar.def->index < b->scalar.def->index ? -1 : 1;
      if (a->scalar.comp != b->scalar.comp)
         return (int)a->scalar.comp - (int)b->scalar.comp;
   }
   return 0;
}

static void
canonicalize_u_terms(struct local_affine *la)
{
   if (la->num_u > 1)
      qsort(la->u, la->num_u, sizeof(la->u[0]), u_term_cmp);
}

static bool
u_terms_equal(const struct local_affine *a, const struct local_affine *b)
{
   if (a->num_u != b->num_u)
      return false;
   for (unsigned i = 0; i < a->num_u; i++) {
      if (a->u[i].kind != b->u[i].kind || a->u[i].shift != b->u[i].shift ||
          a->u[i].neg != b->u[i].neg)
         return false;
      if (a->u[i].kind == U_TERM_SCALAR &&
          !scalar_equal(a->u[i].scalar, b->u[i].scalar))
         return false;
   }
   return true;
}

static nir_def *
build_u_origin(nir_builder *b, const struct local_affine *la, unsigned wx,
               unsigned wy)
{
   nir_def *acc = NULL;
   for (unsigned i = 0; i < la->num_u; i++) {
      nir_def *v;
      if (la->u[i].kind == U_TERM_GID_BASE_X) {
         BITSET_SET(b->shader->info.system_values_read,
                    SYSTEM_VALUE_WORKGROUP_ID);
         nir_def *wg = nir_channel(b, nir_load_workgroup_id(b), 0);
         v = util_is_power_of_two_nonzero(wx)
                ? nir_ishl_imm(b, wg, ffs(wx) - 1)
                : nir_imul_imm(b, wg, wx);
      } else if (la->u[i].kind == U_TERM_GID_BASE_Y) {
         BITSET_SET(b->shader->info.system_values_read,
                    SYSTEM_VALUE_WORKGROUP_ID);
         nir_def *wg = nir_channel(b, nir_load_workgroup_id(b), 1);
         v = util_is_power_of_two_nonzero(wy)
                ? nir_ishl_imm(b, wg, ffs(wy) - 1)
                : nir_imul_imm(b, wg, wy);
      } else {
         v = nir_channel(b, la->u[i].scalar.def, la->u[i].scalar.comp);
         if (la->u[i].shift)
            v = nir_ishl_imm(b, v, la->u[i].shift);
      }
      if (!acc)
         acc = la->u[i].neg ? nir_ineg(b, v) : v;
      else
         acc = la->u[i].neg ? nir_isub(b, acc, v) : nir_iadd(b, acc, v);
   }
   return acc ? acc : nir_imm_int(b, 0);
}

static nir_def *
build_local_expr(nir_builder *b, const struct local_affine *la, nir_def *lid)
{
   nir_def *acc = NULL;
   for (unsigned i = 0; i < la->num_l; i++) {
      nir_scalar s = la->l[i].scalar;
      nir_def *v;
      nir_instr *instr = nir_def_instr(s.def);
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_global_invocation_id) {
         v = nir_channel(b, lid, s.comp);
      } else {
         v = nir_channel(b, s.def, s.comp);
      }
      if (la->l[i].shift)
         v = nir_ishl_imm(b, v, la->l[i].shift);
      acc = acc ? nir_iadd(b, acc, v) : v;
   }
   return acc ? acc : nir_imm_int(b, 0);
}

/* ---- Shared-memory & barrier helpers ---- */

static nir_def *
make_shared_offset(nir_builder *b, unsigned base_bytes, nir_def *elem_idx)
{
   if (b->shader->info.shared_element_index_agx) {
      nir_def *elem = nir_iadd_imm(b, elem_idx, base_bytes / 4u);
      return nir_u2u16(b, elem);
   }
   return nir_iadd_imm(b, nir_ishl_imm(b, elem_idx, 2), base_bytes);
}

static nir_def *
make_shared_const_offset(nir_builder *b, unsigned base_bytes, unsigned elem_idx)
{
   if (b->shader->info.shared_element_index_agx)
      return nir_imm_intN_t(b, base_bytes / 4u + elem_idx, 16);
   return nir_imm_int(b, base_bytes + elem_idx * 4u);
}

static void
emit_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   b->shader->info.uses_control_barrier = true;
}

static nir_def *
compute_linear_lid(nir_builder *b, nir_def *lid, unsigned wx)
{
   nir_def *lx = nir_channel(b, lid, 0);
   nir_def *ly = nir_channel(b, lid, 1);
   if (b->shader->info.workgroup_size[1] == 1)
      return lx;
   if (wx == 1)
      return ly;
   if (util_is_power_of_two_nonzero(wx))
      return nir_iadd(b, lx, nir_ishl_imm(b, ly, ffs(wx) - 1));
   return nir_iadd(b, lx, nir_imul_imm(b, ly, wx));
}

static nir_def *
scale_elem_idx(nir_builder *b, nir_def *idx, unsigned stride)
{
   if (stride == 1)
      return idx;
   if (util_is_power_of_two_nonzero(stride))
      return nir_ishl_imm(b, idx, ffs(stride) - 1);
   return nir_imul_imm(b, idx, stride);
}

static nir_def *
emit_cloned_txf_2d(nir_builder *b, const struct txf_info *tmpl_info,
                   nir_def *x, nir_def *y)
{
   nir_tex_instr *tmpl = tmpl_info->tex;
   nir_tex_instr *ntex = nir_tex_instr_create(b->shader, tmpl->num_srcs);
   ntex->op = tmpl->op;
   ntex->sampler_dim = tmpl->sampler_dim;
   ntex->is_array = tmpl->is_array;
   ntex->is_shadow = tmpl->is_shadow;
   ntex->is_sparse = tmpl->is_sparse;
   ntex->is_new_style_shadow = tmpl->is_new_style_shadow;
   ntex->dest_type = tmpl->dest_type;
   ntex->coord_components = tmpl->coord_components;
   ntex->texture_index = tmpl->texture_index;
   ntex->sampler_index = tmpl->sampler_index;
   ntex->backend_flags = tmpl->backend_flags;

   for (unsigned i = 0; i < tmpl->num_srcs; i++) {
      ntex->src[i].src_type = tmpl->src[i].src_type;
      if (tmpl->src[i].src_type == nir_tex_src_backend1) {
         nir_def *coord;
         if (tmpl_info->has_cz) {
            nir_def *cz =
               nir_channel(b, tmpl_info->cz.def, tmpl_info->cz.comp);
            coord = nir_vec3(b, x, y, cz);
         } else {
            coord = nir_vec2(b, x, y);
         }
         ntex->src[i].src = nir_src_for_ssa(coord);
      } else if (tmpl->src[i].src_type == nir_tex_src_coord) {
         nir_def *coord;
         if (tmpl_info->has_cz) {
            nir_def *cz =
               nir_channel(b, tmpl_info->cz.def, tmpl_info->cz.comp);
            coord = nir_vec3(b, x, y, cz);
         } else {
            coord = nir_vec2(b, x, y);
         }
         ntex->src[i].src = nir_src_for_ssa(coord);
      } else {
         ntex->src[i].src = nir_src_for_ssa(tmpl->src[i].src.ssa);
      }
   }

   nir_def_init(&ntex->instr, &ntex->def, tmpl->def.num_components,
                tmpl->def.bit_size);
   nir_builder_instr_insert(b, &ntex->instr);
   return &ntex->def;
}

static void
store_packed_texel(nir_builder *b, unsigned base_bytes, nir_def *texel_idx,
                   nir_def *val, unsigned used_mask, unsigned used_comps)
{
   nir_def *packed_comps[4];
   unsigned k = 0;
   for (unsigned c = 0; c < 4; c++) {
      if (used_mask & (1u << c))
         packed_comps[k++] = nir_channel(b, val, c);
   }
   nir_def *packed =
      used_comps == 1 ? packed_comps[0] : nir_vec(b, packed_comps, used_comps);
   nir_def *elem = scale_elem_idx(b, texel_idx, used_comps);
   unsigned align = used_comps == 4 ? 16 : (used_comps == 2 ? 8 : 4);
   nir_store_shared(b, packed, make_shared_offset(b, base_bytes, elem),
                    .write_mask = BITFIELD_MASK(used_comps),
                    .align_mul = align);
}

static nir_def *
load_unpacked_texel_elem(nir_builder *b, unsigned base_bytes, nir_def *elem,
                         unsigned used_mask, unsigned used_comps,
                         unsigned orig_comps, struct set *tile_loads)
{
   unsigned align = used_comps == 4 ? 16 : (used_comps == 2 ? 8 : 4);
   nir_def *loaded =
      nir_load_shared(b, used_comps, 32, make_shared_offset(b, base_bytes, elem),
                      .align_mul = align);
   if (tile_loads)
      _mesa_set_add(tile_loads, nir_def_instr(loaded));

   if (used_comps == orig_comps && used_mask == BITFIELD_MASK(orig_comps))
      return loaded;

   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *out[4];
   unsigned k = 0;
   for (unsigned c = 0; c < orig_comps; c++) {
      if (used_mask & (1u << c))
         out[c] = nir_channel(b, loaded, k++);
      else
         out[c] = undef;
   }
   return orig_comps == 1 ? out[0] : nir_vec(b, out, orig_comps);
}

static nir_def *
load_unpacked_texel(nir_builder *b, unsigned base_bytes, nir_def *texel_idx,
                    unsigned used_mask, unsigned used_comps,
                    unsigned orig_comps, struct set *tile_loads)
{
   return load_unpacked_texel_elem(b, base_bytes,
                                   scale_elem_idx(b, texel_idx, used_comps),
                                   used_mask, used_comps, orig_comps,
                                   tile_loads);
}

/* ---- Pure backward slice hoisting for dynamic bbox ---- */

static bool
instr_is_pure_hoistable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_alu:
      return true;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_work_dim:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 0);
         return true;

      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 1);
         return nir_src_is_const(intr->src[0]) ||
                (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) != 0;

      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_load_texture_handle_agx:
      case nir_intrinsic_load_vbo_base_agx:
         assert(nir_intrinsic_infos[intr->intrinsic].num_srcs == 1);
         return nir_src_is_const(intr->src[0]);

      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
         return (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) != 0;

      default:
         return false;
      }
   }

   default:
      return false;
   }
}

/* Collect all instructions in `from_block` (at or after `min_index` if
 * `check_after`) needed to evaluate `def`, verifying they are all pure and
 * that any external dependency dominates `target_block`. */
struct slice_collect_ctx {
   nir_block *from_block;
   nir_block *target_block;
   uint8_t *mark; /* indexed by def->index: 0=unseen, 1=marked */
   unsigned n_defs;
   bool ok;
   bool check_after;
   unsigned after_index;
};

static nir_block *
cursor_dominance_block(nir_cursor target)
{
   switch (target.option) {
   case nir_cursor_before_block:
   case nir_cursor_after_block:
      return target.block;
   case nir_cursor_before_instr:
   case nir_cursor_after_instr:
      return target.instr->block;
   default:
      return NULL;
   }
}

static bool
collect_slice_src_cb(nir_src *src, void *state)
{
   struct slice_collect_ctx *ctx = (struct slice_collect_ctx *)state;
   nir_def *def = src->ssa;
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != ctx->from_block) {
      if (!ctx->target_block ||
          !nir_block_dominates(instr->block, ctx->target_block)) {
         ctx->ok = false;
         return false;
      }
      return true;
   }
   if (ctx->check_after && instr->index < ctx->after_index)
      return true;
   if (def->index >= ctx->n_defs) {
      ctx->ok = false;
      return false;
   }
   if (ctx->mark[def->index])
      return true;
   if (!instr_is_pure_hoistable(instr)) {
      ctx->ok = false;
      return false;
   }
   ctx->mark[def->index] = 1;
   nir_foreach_src(instr, collect_slice_src_cb, ctx);
   return ctx->ok;
}

static bool
collect_slice_for_def(nir_def *def, struct slice_collect_ctx *ctx)
{
   nir_src tmp = nir_src_for_ssa(def);
   return collect_slice_src_cb(&tmp, ctx);
}

static bool
hoist_pure_slice_to(nir_block *from_block, nir_cursor target,
                    const struct txf_info *taps, unsigned num_taps,
                    bool check_after, unsigned after_index, unsigned n_defs)
{
   uint8_t *mark = calloc(n_defs, sizeof(uint8_t));
   if (!mark)
      return false;

   struct slice_collect_ctx ctx = {
      .from_block = from_block,
      .target_block = cursor_dominance_block(target),
      .mark = mark,
      .n_defs = n_defs,
      .ok = true,
      .check_after = check_after,
      .after_index = after_index,
   };

   for (unsigned i = 0; i < num_taps && ctx.ok; i++) {
      for (unsigned s = 0; s < taps[i].tex->num_srcs && ctx.ok; s++)
         collect_slice_for_def(taps[i].tex->src[s].src.ssa, &ctx);
   }

   if (!ctx.ok) {
      free(mark);
      return false;
   }

   /* Collect marked instructions in original block order, then move them. */
   struct util_dynarray to_move = UTIL_DYNARRAY_INIT;
   nir_foreach_instr(instr, from_block) {
      nir_def *def = nir_instr_def(instr);
      if (def && def->index < n_defs && mark[def->index])
         util_dynarray_append(&to_move, instr);
   }
   util_dynarray_foreach(&to_move, nir_instr *, p)
      nir_instr_move(target, *p);

   util_dynarray_fini(&to_move);
   free(mark);
   return true;
}

/* ---- Scratch shared-memory allocator state across phases ---- */

struct tile_state {
   nir_shader *shader;
   unsigned wx;
   unsigned wy;
   unsigned wg_size;
   unsigned num_sg;
   unsigned orig_shared;
   unsigned meta_base;
   unsigned meta_bytes;
   unsigned tile_base;
   unsigned peak_tile_bytes;
   bool meta_allocated;
   bool meta_dirty;
   bool tile_dirty;
   bool progress;
   struct set *tile_loads;
};

static bool
cf_node_has_tracked_load(nir_cf_node *node, const struct set *tile_loads)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (_mesa_set_search(tile_loads, instr))
            return true;
      }
      return false;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (cf_node_has_tracked_load(child, tile_loads))
            return true;
      }
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
         if (cf_node_has_tracked_load(child, tile_loads))
            return true;
      }
      return false;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body) {
         if (cf_node_has_tracked_load(child, tile_loads))
            return true;
      }
      return false;
   }
   default:
      return false;
   }
}

/* Returns true if any previously emitted tile load_shared executes at or after
 * `cursor` (meaning the scratch tile buffer is still live across `cursor` and
 * must not be overwritten). */
static bool
has_live_tile_load_after(const struct tile_state *st, nir_cursor cursor)
{
   if (!st->tile_loads || st->tile_loads->entries == 0)
      return false;

   nir_block *blk = cursor_dominance_block(cursor);
   if (!blk)
      return true;

   if (cursor.option == nir_cursor_before_instr) {
      nir_foreach_instr(instr, blk) {
         if (instr->index >= cursor.instr->index &&
             _mesa_set_search(st->tile_loads, instr))
            return true;
      }
   } else if (cursor.option == nir_cursor_before_block) {
      nir_foreach_instr(instr, blk) {
         if (_mesa_set_search(st->tile_loads, instr))
            return true;
      }
   }

   for (nir_cf_node *n = nir_cf_node_next(&blk->cf_node); n;
        n = nir_cf_node_next(n)) {
      if (cf_node_has_tracked_load(n, st->tile_loads))
         return true;
   }
   return false;
}

static unsigned
phase_tile_budget_bytes(const struct tile_state *st, unsigned num_taps,
                        bool is_dynamic)
{
   /* Preserve 1024 threads/core (32 * wg_size bytes/WG) for moderate stencils.
    * For high-leverage stencils (>= 12 taps):
    * - Dynamic 4x4 stencils cap at 2560 B on 8x8 WGs (12 WGs = 768 threads/core,
    *   fitting up to 13x12 vec4 tiles without dropping to 512 threads/core).
    * - Static stencils (e.g. 18x18 RCAS) allow up to 4096 B. */
   unsigned occ_budget = 32u * st->wg_size;
   unsigned budget = occ_budget;
   if (num_taps >= 12u)
      budget = MAX2(occ_budget, is_dynamic ? 2560u : 4096u);

   unsigned meta_reserve =
      st->num_sg > 1 ? align(st->num_sg * 16u, 16u) : 0u;
   if (st->orig_shared + meta_reserve >= MAX_TOTAL_SHARED_B)
      return 0;
   unsigned avail = MAX_TOTAL_SHARED_B - st->orig_shared - meta_reserve;
   if (is_dynamic) {
      /* Keep total threadgroup memory (including pre-existing shared_size)
       * within the occupancy budget for speculative dynamic tiles. */
      if (st->orig_shared + meta_reserve >= budget)
         return 0;
      budget -= st->orig_shared + meta_reserve;
      return MIN2(budget, avail);
   }
   if (budget > meta_reserve)
      budget -= meta_reserve;
   return MIN2(budget, avail);
}

static void
ensure_meta_allocated(struct tile_state *st)
{
   if (st->meta_allocated || st->num_sg <= 1)
      return;
   st->meta_allocated = true;
   st->meta_base = st->orig_shared;
   st->meta_bytes = align(st->num_sg * 16u, 16u);
   st->tile_base = st->meta_base + st->meta_bytes;
}

static void
prepare_meta_write(struct tile_state *st, nir_builder *b)
{
   if (st->meta_dirty) {
      emit_shared_barrier(b);
      st->meta_dirty = false;
      st->tile_dirty = false;
   }
}

static void
prepare_tile_write(struct tile_state *st, nir_builder *b)
{
   if (st->tile_dirty) {
      emit_shared_barrier(b);
      st->tile_dirty = false;
      st->meta_dirty = false;
   }
}

/* Emit workgroup-wide `any(cond)` in uniform CF using ballot + meta_base. */
static nir_def *
emit_wg_any(struct tile_state *st, nir_builder *b, nir_def *cond)
{
   nir_def *any_sg = nir_ine_imm(b, nir_ballot(b, 1, 32, cond), 0);
   if (st->num_sg == 1)
      return any_sg;

   ensure_meta_allocated(st);
   prepare_meta_write(st, b);

   BITSET_SET(st->shader->info.system_values_read,
              SYSTEM_VALUE_SUBGROUP_INVOCATION);
   BITSET_SET(st->shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID);

   nir_push_if(b, nir_ieq_imm(b, nir_load_subgroup_invocation(b), 0));
   nir_def *sg_id = nir_load_subgroup_id(b);
   nir_store_shared(b, nir_b2i32(b, any_sg),
                    make_shared_offset(b, st->meta_base, sg_id),
                    .write_mask = 1, .align_mul = 4);
   nir_pop_if(b, NULL);

   emit_shared_barrier(b);
   st->tile_dirty = false;

   nir_def *any_bits = NULL;
   for (unsigned first = 0; first < st->num_sg; first += 4) {
      const unsigned comps = MIN2(st->num_sg - first, 4u);
      nir_def *flags = nir_load_shared(
         b, comps, 32, make_shared_const_offset(b, st->meta_base, first),
         .access = ACCESS_CAN_SPECULATE, .align_mul = 4);
      for (unsigned c = 0; c < comps; c++) {
         nir_def *f = nir_channel(b, flags, c);
         any_bits = any_bits ? nir_ior(b, any_bits, f) : f;
      }
   }
   st->meta_dirty = true;
   return nir_ine_imm(b, any_bits, 0);
}

/* ---- Static tile group analysis & codegen ---- */

struct static_tap {
   struct txf_info info;
   struct peeled_coord px;
   struct peeled_coord py;
   struct local_affine ax;
   struct local_affine ay;
};

struct static_group {
   unsigned count;
   struct static_tap taps[MAX_GROUP_TAPS];
   unsigned used_mask;
   unsigned used_comps;
   int32_t tile_min_x, tile_max_x;
   int32_t tile_min_y, tile_max_y;
   unsigned tile_w, tile_h, tile_texels;
   unsigned tile_bytes;
   unsigned shared_off; /* relative to st->tile_base */
   bool batched;
};

static bool
analyze_static_group(const struct tile_state *st, struct wg_ctx *wg_ctx,
                     const struct txf_info *raw_taps, unsigned num_raw,
                     struct static_group *out)
{
   memset(out, 0, sizeof(*out));
   if (num_raw < MIN_STATIC_TAPS || num_raw > MAX_GROUP_TAPS)
      return false;

   /* Find the largest subset matching the same clamp + uniform origin (handles
    * shaders that have 1 unclamped center fetch plus a clamped 3x3 stencil). */
   struct static_tap *parsed = calloc(num_raw, sizeof(*parsed));
   if (!parsed)
      return false;
   bool valid[MAX_GROUP_TAPS];
   bool result = false;
   for (unsigned i = 0; i < num_raw; i++) {
      parsed[i].info = raw_taps[i];
      parsed[i].px = peel_clamp(raw_taps[i].cx, wg_ctx);
      parsed[i].py = peel_clamp(raw_taps[i].cy, wg_ctx);
      valid[i] =
         analyze_local_affine(parsed[i].px.inner, st->wx, st->wy, wg_ctx,
                              &parsed[i].ax, 0) &&
         analyze_local_affine(parsed[i].py.inner, st->wx, st->wy, wg_ctx,
                              &parsed[i].ay, 0);
      if (valid[i]) {
         canonicalize_u_terms(&parsed[i].ax);
         canonicalize_u_terms(&parsed[i].ay);
      }
   }

   unsigned best_seed = UINT_MAX;
   unsigned best_cnt = 0;
   for (unsigned i = 0; i < num_raw; i++) {
      if (!valid[i])
         continue;
      unsigned cnt = 0;
      for (unsigned j = 0; j < num_raw; j++) {
         if (!valid[j])
            continue;
         if (clamp_equal(&parsed[i].px, &parsed[j].px) &&
             clamp_equal(&parsed[i].py, &parsed[j].py) &&
             u_terms_equal(&parsed[i].ax, &parsed[j].ax) &&
             u_terms_equal(&parsed[i].ay, &parsed[j].ay))
            cnt++;
      }
      if (cnt > best_cnt) {
         best_cnt = cnt;
         best_seed = i;
      }
   }

   if (best_cnt < MIN_STATIC_TAPS || best_seed == UINT_MAX)
      goto out;

   int32_t min_x = INT32_MAX, max_x = INT32_MIN;
   int32_t min_y = INT32_MAX, max_y = INT32_MIN;
   unsigned used_mask = 0;

   for (unsigned j = 0; j < num_raw; j++) {
      if (!valid[j])
         continue;
      if (!clamp_equal(&parsed[best_seed].px, &parsed[j].px) ||
          !clamp_equal(&parsed[best_seed].py, &parsed[j].py) ||
          !u_terms_equal(&parsed[best_seed].ax, &parsed[j].ax) ||
          !u_terms_equal(&parsed[best_seed].ay, &parsed[j].ay))
         continue;
      out->taps[out->count++] = parsed[j];
      int32_t lo_x = parsed[j].ax.l_min + parsed[j].ax.const_off;
      int32_t hi_x = parsed[j].ax.l_max + parsed[j].ax.const_off;
      int32_t lo_y = parsed[j].ay.l_min + parsed[j].ay.const_off;
      int32_t hi_y = parsed[j].ay.l_max + parsed[j].ay.const_off;
      if (lo_x < min_x)
         min_x = lo_x;
      if (hi_x > max_x)
         max_x = hi_x;
      if (lo_y < min_y)
         min_y = lo_y;
      if (hi_y > max_y)
         max_y = hi_y;
      used_mask |= nir_def_components_read(&parsed[j].info.tex->def);
   }

   if (used_mask == 0 || min_x > max_x || min_y > max_y)
      goto out;

   unsigned tw = (unsigned)(max_x - min_x + 1);
   unsigned th = (unsigned)(max_y - min_y + 1);
   if (tw > 32 || th > 32)
      goto out;

   unsigned texels = tw * th;
   /* Profitability: require at least 2x fewer txf ops and >= 3 saved per lane. */
   if (texels * 2u > out->count * st->wg_size)
      goto out;
   unsigned load_iters = DIV_ROUND_UP(texels, st->wg_size);
   if (out->count < load_iters + 3u)
      goto out;

   unsigned used_comps = util_bitcount(used_mask);
   unsigned bytes = align(texels * used_comps * 4u, 16u);
   if (bytes > phase_tile_budget_bytes(st, out->count, false))
      goto out;

   out->used_mask = used_mask;
   out->used_comps = used_comps;
   out->tile_min_x = min_x;
   out->tile_max_x = max_x;
   out->tile_min_y = min_y;
   out->tile_max_y = max_y;
   out->tile_w = tw;
   out->tile_h = th;
   out->tile_texels = texels;
   out->tile_bytes = bytes;
   result = true;

out:
   free(parsed);
   return result;
}

static bool
static_groups_same_grid(const struct static_group *a,
                        const struct static_group *b)
{
   return a->tile_min_x == b->tile_min_x && a->tile_max_x == b->tile_max_x &&
          a->tile_min_y == b->tile_min_y && a->tile_max_y == b->tile_max_y &&
          clamp_equal(&a->taps[0].px, &b->taps[0].px) &&
          clamp_equal(&a->taps[0].py, &b->taps[0].py) &&
          u_terms_equal(&a->taps[0].ax, &b->taps[0].ax) &&
          u_terms_equal(&a->taps[0].ay, &b->taps[0].ay);
}

static void
emit_static_fill_texel(nir_builder *b, struct static_group **batch,
                       unsigned batch_cnt, unsigned tile_base, nir_def *orig_x,
                       nir_def *orig_y, nir_def *idx)
{
   const struct static_group *g0 = batch[0];
   nir_def *iy;
   if (util_is_power_of_two_nonzero(g0->tile_w)) {
      iy = nir_ushr_imm(b, idx, ffs(g0->tile_w) - 1);
   } else {
      /* Exact for all 0 <= idx < 1024 and 1 <= tile_w <= 32. */
      unsigned magic = (65536u + g0->tile_w - 1u) / g0->tile_w;
      iy = nir_ushr_imm(b, nir_imul_imm(b, idx, magic), 16);
   }
   nir_def *ix = nir_isub(b, idx, nir_imul_imm(b, iy, g0->tile_w));
   nir_def *fx =
      apply_clamp(b, nir_iadd(b, orig_x, ix), &g0->taps[0].px);
   nir_def *fy =
      apply_clamp(b, nir_iadd(b, orig_y, iy), &g0->taps[0].py);

   for (unsigned bi = 0; bi < batch_cnt; bi++) {
      struct static_group *g = batch[bi];
      nir_def *val = emit_cloned_txf_2d(b, &g->taps[0].info, fx, fy);
      store_packed_texel(b, tile_base + g->shared_off, idx, val, g->used_mask,
                         g->used_comps);
   }
}

static bool
hoist_static_batch_inputs(nir_block *from_block, nir_cursor target,
                          struct static_group **batch, unsigned batch_cnt,
                          bool check_after, unsigned after_index,
                          unsigned n_defs)
{
   uint8_t *mark = calloc(n_defs, sizeof(uint8_t));
   if (!mark)
      return false;

   struct slice_collect_ctx ctx = {
      .from_block = from_block,
      .target_block = cursor_dominance_block(target),
      .mark = mark,
      .n_defs = n_defs,
      .ok = true,
      .check_after = check_after,
      .after_index = after_index,
   };

   const struct static_group *g0 = batch[0];
   for (unsigned i = 0; i < g0->taps[0].ax.num_u && ctx.ok; i++) {
      if (g0->taps[0].ax.u[i].kind == U_TERM_SCALAR)
         collect_slice_for_def(g0->taps[0].ax.u[i].scalar.def, &ctx);
   }
   for (unsigned i = 0; i < g0->taps[0].ay.num_u && ctx.ok; i++) {
      if (g0->taps[0].ay.u[i].kind == U_TERM_SCALAR)
         collect_slice_for_def(g0->taps[0].ay.u[i].scalar.def, &ctx);
   }
   if (g0->taps[0].px.kind != CLAMP_NONE && ctx.ok) {
      collect_slice_for_def(g0->taps[0].px.lo.def, &ctx);
      collect_slice_for_def(g0->taps[0].px.hi.def, &ctx);
   }
   if (g0->taps[0].py.kind != CLAMP_NONE && ctx.ok) {
      collect_slice_for_def(g0->taps[0].py.lo.def, &ctx);
      collect_slice_for_def(g0->taps[0].py.hi.def, &ctx);
   }
   for (unsigned bi = 0; bi < batch_cnt && ctx.ok; bi++) {
      const struct txf_info *ti = &batch[bi]->taps[0].info;
      if (ti->has_cz)
         collect_slice_for_def(ti->cz.def, &ctx);
      if (ti->has_lod)
         collect_slice_for_def(ti->lod.def, &ctx);
      for (unsigned d = 0; d < ti->num_desc && ctx.ok; d++)
         collect_slice_for_def(ti->desc_val[d].def, &ctx);
   }

   if (!ctx.ok) {
      free(mark);
      return false;
   }

   struct util_dynarray to_move = UTIL_DYNARRAY_INIT;
   nir_foreach_instr(instr, from_block) {
      nir_def *def = nir_instr_def(instr);
      if (def && def->index < n_defs && mark[def->index])
         util_dynarray_append(&to_move, instr);
   }
   util_dynarray_foreach(&to_move, nir_instr *, p)
      nir_instr_move(target, *p);

   util_dynarray_fini(&to_move);
   free(mark);
   return true;
}

static bool
emit_static_batch(struct tile_state *st, nir_block *consumer_block,
                  nir_cursor fill_cursor, nir_def *guard_cond,
                  bool guard_uniform, struct static_group **batch,
                  unsigned batch_cnt, unsigned total_bytes, unsigned n_defs)
{
   if (has_live_tile_load_after(st, fill_cursor))
      return false;

   /* Hoist any uniform origin / clamp / descriptor defs from consumer_block to
    * `fill_cursor` so they strictly dominate the cooperative fill. */
   const bool hoisting_out_of_if = (guard_cond != NULL);
   assert(hoisting_out_of_if ||
          (fill_cursor.option == nir_cursor_before_instr &&
           fill_cursor.instr->block == consumer_block));
   unsigned after_idx = 0;
   if (!hoisting_out_of_if && fill_cursor.option == nir_cursor_before_instr)
      after_idx = fill_cursor.instr->index;
   if (!hoist_static_batch_inputs(consumer_block, fill_cursor, batch, batch_cnt,
                                  !hoisting_out_of_if, after_idx, n_defs))
      return false;

   nir_builder b = nir_builder_at(fill_cursor);

   nir_def *wg_cond = NULL;
   if (guard_cond) {
      if (guard_uniform)
         wg_cond = guard_cond;
      else
         wg_cond = emit_wg_any(st, &b, guard_cond);
   }

   if (wg_cond)
      nir_push_if(&b, wg_cond);

   prepare_tile_write(st, &b);

   BITSET_SET(st->shader->info.system_values_read,
              SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lid_lin = compute_linear_lid(&b, lid, st->wx);

   const struct static_group *g0 = batch[0];
   nir_def *orig_x = nir_iadd_imm(
      &b, build_u_origin(&b, &g0->taps[0].ax, st->wx, st->wy), g0->tile_min_x);
   nir_def *orig_y = nir_iadd_imm(
      &b, build_u_origin(&b, &g0->taps[0].ay, st->wx, st->wy), g0->tile_min_y);

   const unsigned texels = g0->tile_texels;
   const unsigned iters = DIV_ROUND_UP(texels, st->wg_size);

   if (iters <= UNROLL_MAX_ITERS) {
      for (unsigned it = 0; it < iters; it++) {
         unsigned base = it * st->wg_size;
         nir_def *idx = base == 0 ? lid_lin : nir_iadd_imm(&b, lid_lin, base);
         if (base + st->wg_size <= texels) {
            emit_static_fill_texel(&b, batch, batch_cnt, st->tile_base, orig_x,
                                   orig_y, idx);
         } else {
            nir_push_if(&b, nir_ult_imm(&b, lid_lin, texels - base));
            emit_static_fill_texel(&b, batch, batch_cnt, st->tile_base, orig_x,
                                   orig_y, idx);
            nir_pop_if(&b, NULL);
         }
      }
   } else {
      /* Compact cooperative fill loop for larger tiles (e.g. 18x18 on 64t). */
      nir_variable *idx_var = nir_local_variable_create(
         b.impl, glsl_uint_type(), "tex_tile_idx");
      nir_store_var(&b, idx_var, lid_lin, 1);
      nir_push_loop(&b);
      nir_def *cur_idx = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge_imm(&b, cur_idx, texels));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      emit_static_fill_texel(&b, batch, batch_cnt, st->tile_base, orig_x,
                             orig_y, cur_idx);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_idx, st->wg_size), 1);
      nir_pop_loop(&b, NULL);
   }

   emit_shared_barrier(&b);
   if (wg_cond)
      nir_pop_if(&b, NULL);

   /* Rewrite every tap in every batched group to read from shared memory. */
   for (unsigned bi = 0; bi < batch_cnt; bi++) {
      struct static_group *g = batch[bi];
      for (unsigned t = 0; t < g->count; t++) {
         struct static_tap *tap = &g->taps[t];
         nir_builder tb = nir_builder_at(nir_before_instr(&tap->info.tex->instr));
         nir_def *tlid = nir_load_local_invocation_id(&tb);
         nir_def *lx = build_local_expr(&tb, &tap->ax, tlid);
         nir_def *ly = build_local_expr(&tb, &tap->ay, tlid);
         int32_t dx = tap->ax.const_off - g->tile_min_x;
         int32_t dy = tap->ay.const_off - g->tile_min_y;
         int32_t const_texel = dx + dy * (int32_t)g->tile_w;
         nir_def *base_texel =
            nir_iadd(&tb, lx, nir_imul_imm(&tb, ly, g->tile_w));
         nir_def *texel_idx =
            const_texel == 0 ? base_texel
                             : nir_iadd_imm(&tb, base_texel, const_texel);
         nir_def *val =
            load_unpacked_texel(&tb, st->tile_base + g->shared_off, texel_idx,
                                g->used_mask, g->used_comps,
                                tap->info.tex->def.num_components,
                                st->tile_loads);
         nir_def_rewrite_uses(&tap->info.tex->def, val);
         nir_instr_remove(&tap->info.tex->instr);
      }
   }

   if (total_bytes > st->peak_tile_bytes)
      st->peak_tile_bytes = total_bytes;
   st->tile_dirty = true;
   st->progress = true;
   return true;
}

/* ---- Dynamic bounding-box tile analysis & codegen ---- */

static uint32_t
scalar_known_zeros(nir_scalar s, unsigned wx, unsigned wy, unsigned depth)
{
   if (depth > 10 || s.def->bit_size != 32)
      return 0;

   if (nir_scalar_is_const(s))
      return ~nir_scalar_as_uint(s);

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
         unsigned lim = (s.comp == 0) ? wx : (s.comp == 1 ? wy : 1u);
         return ~mask_for_max(lim > 0 ? lim - 1u : 0);
      }
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
         unsigned lim = wx * wy;
         return ~mask_for_max(lim > 0 ? lim - 1u : 0);
      }
      return 0;
   }

   if (!nir_scalar_is_alu(s))
      return 0;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy,
                                depth + 1);

   case nir_op_iand:
      return scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy,
                                depth + 1) |
             scalar_known_zeros(nir_scalar_chase_alu_src(s, 1), wx, wy,
                                depth + 1);

   case nir_op_ior:
      return scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy,
                                depth + 1) &
             scalar_known_zeros(nir_scalar_chase_alu_src(s, 1), wx, wy,
                                depth + 1);

   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      unsigned sv = nir_scalar_as_uint(sh) & 31u;
      uint32_t z =
         scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy, depth + 1);
      return sv > 0 ? ((z << sv) | ((1u << sv) - 1u)) : z;
   }

   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      unsigned sv = nir_scalar_as_uint(sh) & 31u;
      uint32_t z =
         scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy, depth + 1);
      return sv > 0 ? ((z >> sv) | (~0u << (32u - sv))) : z;
   }

   case nir_op_ubfe:
   case nir_op_ubitfield_extract: {
      nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(bits))
         return 0;
      unsigned bv = nir_scalar_as_uint(bits);
      if (bv == 0)
         return 0xffffffffu;
      if (bv >= 32)
         return 0;
      uint32_t mask = (1u << bv) - 1u;
      nir_scalar off = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(off)) {
         unsigned ov = nir_scalar_as_uint(off);
         if (ov >= 32)
            return 0xffffffffu;
         uint32_t a_ones = ~scalar_known_zeros(
            nir_scalar_chase_alu_src(s, 0), wx, wy, depth + 1);
         return ~((a_ones >> ov) & mask);
      }
      return ~mask;
   }

   case nir_op_iadd: {
      uint32_t za =
         scalar_known_zeros(nir_scalar_chase_alu_src(s, 0), wx, wy, depth + 1);
      uint32_t zb =
         scalar_known_zeros(nir_scalar_chase_alu_src(s, 1), wx, wy, depth + 1);
      if ((~za & ~zb) == 0)
         return za & zb;
      return 0;
   }

   case nir_op_imadshl_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      nir_scalar ssh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(ssh))
         return 0;
      unsigned sv = nir_scalar_as_uint(ssh) & 31u;
      uint32_t z2 = scalar_known_zeros(s2, wx, wy, depth + 1);
      z2 = sv > 0 ? ((z2 << sv) | ((1u << sv) - 1u)) : z2;
      if ((nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0) ||
          (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0))
         return z2;
      nir_scalar other;
      if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 1)
         other = s1;
      else if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 1)
         other = s0;
      else
         return 0;
      uint32_t z0 = scalar_known_zeros(other, wx, wy, depth + 1);
      if ((~z0 & ~z2) == 0)
         return z0 & z2;
      return 0;
   }

   default:
      return 0;
   }
}

static void
peel_const_offset(nir_scalar s, unsigned wx, unsigned wy, nir_scalar *base_out,
                  int64_t *off_out)
{
   int64_t off = 0;
   for (unsigned step = 0; step < 6; step++) {
      if (s.def->bit_size != 32 || !nir_scalar_is_alu(s))
         break;
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_mov) {
         s = nir_scalar_chase_alu_src(s, 0);
      } else if (op == nir_op_iadd) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(b)) {
            int32_t v = (int32_t)nir_scalar_as_int(b);
            if (v < -4096 || v > 4096)
               break;
            off += v;
            s = a;
         } else if (nir_scalar_is_const(a)) {
            int32_t v = (int32_t)nir_scalar_as_int(a);
            if (v < -4096 || v > 4096)
               break;
            off += v;
            s = b;
         } else {
            break;
         }
      } else if (op == nir_op_isub) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(b))
            break;
         int32_t v = (int32_t)nir_scalar_as_int(b);
         if (v < -4096 || v > 4096)
            break;
         off -= v;
         s = a;
      } else if (op == nir_op_ior) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(b)) {
            uint32_t v = nir_scalar_as_uint(b);
            if (v > 4096 || (v & ~scalar_known_zeros(a, wx, wy, 0)) != 0)
               break;
            off += (int64_t)v;
            s = a;
         } else if (nir_scalar_is_const(a)) {
            uint32_t v = nir_scalar_as_uint(a);
            if (v > 4096 || (v & ~scalar_known_zeros(b, wx, wy, 0)) != 0)
               break;
            off += (int64_t)v;
            s = b;
         } else {
            break;
         }
      } else {
         break;
      }
   }
   *base_out = s;
   *off_out = off;
}

/* Reject dynamic bounding-box tiling when compile-time coordinate analysis
 * already proves the 1D span exceeds MAX_DYN_DIM (e.g. SPD 64x64 downsamplers
 * fetching x and x | 32 in a single invocation, where runtime `use_tile` would
 * fail on interior workgroups and pay pure reduction/barrier overhead). */
static bool
dynamic_axis_span_exceeds_limit(const struct tile_state *st,
                                struct wg_ctx *wg_ctx,
                                const nir_scalar *coords, unsigned count)
{
   struct peeled_coord peeled[MAX_UNIQUE_AXIS_COORDS];
   bool same_clamp = true;
   for (unsigned k = 0; k < count; k++) {
      peeled[k] = peel_clamp(coords[k], wg_ctx);
      if (k > 0 && !clamp_equal(&peeled[0], &peeled[k]))
         same_clamp = false;
   }

   if (same_clamp && peeled[0].kind != CLAMP_NONE &&
       nir_scalar_is_const(peeled[0].lo) && nir_scalar_is_const(peeled[0].hi)) {
      int64_t lo = nir_scalar_as_int(peeled[0].lo);
      int64_t hi = nir_scalar_as_int(peeled[0].hi);
      if (hi - lo < (int64_t)MAX_DYN_DIM)
         return false;
   }

   nir_scalar bases[MAX_UNIQUE_AXIS_COORDS];
   int64_t offs[MAX_UNIQUE_AXIS_COORDS];
   for (unsigned k = 0; k < count; k++) {
      nir_scalar inner = same_clamp ? peeled[k].inner : coords[k];
      peel_const_offset(inner, st->wx, st->wy, &bases[k], &offs[k]);
   }

   for (unsigned a = 0; a < count; a++) {
      for (unsigned b = a + 1; b < count; b++) {
         if (scalar_equal(bases[a], bases[b]) &&
             llabs(offs[a] - offs[b]) >= (int64_t)MAX_DYN_DIM)
            return true;
      }
   }

   /* Also catch unclamped local-affine axes whose workgroup-wide span already
    * exceeds MAX_DYN_DIM. */
   if (same_clamp && peeled[0].kind == CLAMP_NONE) {
      struct local_affine aff[MAX_UNIQUE_AXIS_COORDS];
      bool all_affine = true;
      int32_t min_v = INT32_MAX, max_v = INT32_MIN;
      for (unsigned k = 0; k < count; k++) {
         if (!analyze_local_affine(coords[k], st->wx, st->wy, wg_ctx, &aff[k],
                                   0)) {
            all_affine = false;
            break;
         }
         canonicalize_u_terms(&aff[k]);
         if (k > 0 && !u_terms_equal(&aff[0], &aff[k])) {
            all_affine = false;
            break;
         }
         int32_t lo = aff[k].l_min + aff[k].const_off;
         int32_t hi = aff[k].l_max + aff[k].const_off;
         if (lo < min_v)
            min_v = lo;
         if (hi > max_v)
            max_v = hi;
      }
      if (all_affine && min_v <= max_v &&
          (int64_t)max_v - (int64_t)min_v + 1 > (int64_t)MAX_DYN_DIM)
         return true;
   }

   return false;
}

static unsigned
alu_fp_work_weight(const nir_alu_instr *alu)
{
   unsigned read_mask = nir_def_components_read(&alu->def);
   if (read_mask == 0)
      return 0;

   unsigned comps = util_bitcount(read_mask);

   switch (alu->op) {
   /* Free source/destination modifiers on AGX. */
   case nir_op_fabs:
   case nir_op_fneg:
   case nir_op_fsat:
      return 0;

   /* Unlowered trig expands to Cody-Waite range reduction + SFU. */
   case nir_op_fsin:
   case nir_op_fcos:
      return 16u * comps;

   /* Unlowered divide lowers to frcp + fmul. */
   case nir_op_fdiv:
   case nir_op_frem:
      return 5u * comps;

   /* 1/4-rate SFU / transcendental ops. */
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_fpow:
   case nir_op_fsin_agx:
   case nir_op_fsinc_agx3:
      return 4u * comps;

   /* Vector dot products produce a scalar from N multiplies/adds. */
   case nir_op_fdot2:
   case nir_op_fdot2_replicated:
      return 2u;
   case nir_op_fdot3:
   case nir_op_fdot3_replicated:
      return 3u;
   case nir_op_fdot4:
   case nir_op_fdot4_replicated:
      return 4u;

   /* AGX float min/max carry tuint32 operand types in nir_op_infos. */
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      return comps;

   default: {
      if (nir_op_is_vec_or_mov(alu->op) || nir_op_is_selection(alu->op))
         return 0;
      const nir_op_info *info = &nir_op_infos[alu->op];
      if (nir_alu_type_get_base_type(info->output_type) == nir_type_float)
         return comps;
      if (info->num_inputs > 0 &&
          nir_alu_type_get_base_type(info->input_types[0]) == nir_type_float)
         return comps;
      return 0;
   }
   }
}

struct fp_tex_cost {
   uint64_t fp_work;
   uint64_t tex_ops;
   bool contains_consumer;
   bool has_tile_load;
};

static struct fp_tex_cost
cf_list_fp_tex_cost(struct exec_list *list, const struct tile_state *st,
                    struct wg_ctx *wg_ctx, const nir_block *consumer_block,
                    const nir_def *guard_cond)
{
   struct fp_tex_cost res = { 0 };

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         if (block == consumer_block)
            res.contains_consumer = true;

         nir_foreach_instr(instr, block) {
            if (st->tile_loads && _mesa_set_search(st->tile_loads, instr))
               res.has_tile_load = true;

            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (!def_all_comps_wg_uniform(&alu->def, wg_ctx))
                  res.fp_work += alu_fp_work_weight(alu);
            } else if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (!nir_tex_instr_is_query(tex))
                  res.tex_ops++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_image_load:
               case nir_intrinsic_image_deref_load:
               case nir_intrinsic_bindless_image_load:
               case nir_intrinsic_image_heap_load:
                  res.tex_ops++;
                  break;
               default:
                  break;
               }
            }
         }
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         struct fp_tex_cost t = cf_list_fp_tex_cost(
            &nif->then_list, st, wg_ctx, consumer_block, guard_cond);
         struct fp_tex_cost e = cf_list_fp_tex_cost(
            &nif->else_list, st, wg_ctx, consumer_block, guard_cond);

         res.contains_consumer |= t.contains_consumer || e.contains_consumer;
         res.has_tile_load |= t.has_tile_load || e.has_tile_load;

         if (t.contains_consumer) {
            res.fp_work += t.fp_work;
            res.tex_ops += t.tex_ops;
         } else if (e.contains_consumer) {
            res.fp_work += e.fp_work;
            res.tex_ops += e.tex_ops;
         } else if (t.has_tile_load && !e.has_tile_load) {
            /* Prior dynamic tile fast-path vs cold fallback else: count the
             * hot tiled path only. */
            res.fp_work += t.fp_work;
            res.tex_ops += t.tex_ops;
         } else if (guard_cond && nif->condition.ssa == guard_cond) {
            res.fp_work += t.fp_work;
            res.tex_ops += t.tex_ops;
         } else if (e.fp_work == 0 && e.tex_ops == 0) {
            res.fp_work += t.fp_work;
            res.tex_ops += t.tex_ops;
         } else if (t.fp_work == 0 && t.tex_ops == 0) {
            res.fp_work += e.fp_work;
            res.tex_ops += e.tex_ops;
         } else {
            res.fp_work += (t.fp_work + e.fp_work + 1u) / 2u;
            res.tex_ops += (t.tex_ops + e.tex_ops + 1u) / 2u;
         }
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         struct fp_tex_cost l = cf_list_fp_tex_cost(
            &loop->body, st, wg_ctx, consumer_block, guard_cond);
         res.contains_consumer |= l.contains_consumer;
         res.has_tile_load |= l.has_tile_load;
         res.fp_work += l.fp_work;
         res.tex_ops += l.tex_ops;
         break;
      }

      default:
         break;
      }
   }

   return res;
}

/* Dynamic bounding-box tiling adds subgroup reductions, shared-memory
 * occupancy pressure, workgroup barriers, cooperative fill-loop divmod ALU,
 * and chunked fallback control flow. On shaders that are already heavily
 * FP/SFU-bound across their execution path (e.g. Lanczos/sinc upscalers),
 * texture latency is already hidden under the FP/SFU pipe, so dynamic tiling
 * adds pure critical-path overhead regardless of descriptor binding. */
static bool
shader_is_fp_bound_for_dynamic_tile(const struct tile_state *st,
                                    struct wg_ctx *wg_ctx,
                                    const nir_block *consumer_block,
                                    const nir_def *guard_cond)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(st->shader);
   struct fp_tex_cost cost =
      cf_list_fp_tex_cost(&impl->body, st, wg_ctx, consumer_block, guard_cond);
   return cost.tex_ops > 0 && cost.fp_work >= DYN_MAX_FP_PER_TEX * cost.tex_ops;
}

static bool
try_dynamic_group(struct tile_state *st, struct wg_ctx *wg_ctx,
                  nir_block *consumer_block, nir_cursor fill_cursor,
                  nir_def *guard_cond, bool guard_uniform,
                  const struct txf_info *taps, unsigned num_taps,
                  unsigned n_defs)
{
   if (num_taps < MIN_DYNAMIC_TAPS || num_taps > MAX_GROUP_TAPS)
      return false;

   /* Collect unique X and Y coordinate scalars across the group. */
   nir_scalar uniq_x[MAX_UNIQUE_AXIS_COORDS];
   nir_scalar uniq_y[MAX_UNIQUE_AXIS_COORDS];
   unsigned nx = 0, ny = 0;
   unsigned tap_xi[MAX_GROUP_TAPS], tap_yi[MAX_GROUP_TAPS];
   unsigned used_mask = 0;

   for (unsigned i = 0; i < num_taps; i++) {
      if (taps[i].tex->instr.block != consumer_block)
         return false;

      unsigned xi = UINT_MAX;
      for (unsigned k = 0; k < nx; k++) {
         if (scalar_equal(uniq_x[k], taps[i].cx)) {
            xi = k;
            break;
         }
      }
      if (xi == UINT_MAX) {
         if (nx >= MAX_UNIQUE_AXIS_COORDS)
            return false;
         xi = nx;
         uniq_x[nx++] = taps[i].cx;
      }

      unsigned yi = UINT_MAX;
      for (unsigned k = 0; k < ny; k++) {
         if (scalar_equal(uniq_y[k], taps[i].cy)) {
            yi = k;
            break;
         }
      }
      if (yi == UINT_MAX) {
         if (ny >= MAX_UNIQUE_AXIS_COORDS)
            return false;
         yi = ny;
         uniq_y[ny++] = taps[i].cy;
      }

      tap_xi[i] = xi;
      tap_yi[i] = yi;
      used_mask |= nir_def_components_read(&taps[i].tex->def);
   }

   if (used_mask == 0 || nx < 2 || ny < 2)
      return false;

   if (dynamic_axis_span_exceeds_limit(st, wg_ctx, uniq_x, nx) ||
       dynamic_axis_span_exceeds_limit(st, wg_ctx, uniq_y, ny))
      return false;

   unsigned used_comps = util_bitcount(used_mask);
   unsigned budget = phase_tile_budget_bytes(st, num_taps, true);
   unsigned elem_bytes = used_comps * 4u;
   unsigned max_cap = budget / elem_bytes;
   /* Never allow a dynamic tile whose fill does > 50% of the original txfs. */
   unsigned profit_cap = (num_taps * st->wg_size) / 2u;
   unsigned tile_cap = MIN2(max_cap, profit_cap);
   /* Cap dynamic tile size so 6-op exact fp32 divmod is guaranteed exact
    * (idx < 512, tile_w <= 24) and shared usage stays tight. */
   tile_cap = MIN2(tile_cap, 256u);
   /* Need at least an (wx+2)*(wy+2) or 10x10-class tile to be worthwhile. */
   if (tile_cap < 64u)
      return false;
   unsigned tile_bytes = align(tile_cap * elem_bytes, 16u);

   if (shader_is_fp_bound_for_dynamic_tile(st, wg_ctx, consumer_block,
                                           guard_cond))
      return false;

   /* A cross-subgroup bounding box needs a shared reduction and a
    * workgroup barrier before the fill. If the block already has at least
    * half as many samples as taps (the fill's fetch budget), prefer keeping
    * indexed fetches schedulable alongside those samples. Leave bindless
    * fetches alone. They also address the descriptor heap, so coalescing
    * them can still pay off. All taps in the group use the same descriptor.
    */
   if (st->num_sg > 1 &&
       nir_tex_instr_src_index(taps[0].tex, nir_tex_src_texture_offset) >= 0) {
      unsigned samples = 0;
      nir_foreach_instr(instr, consumer_block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (nir_tex_instr_need_sampler(tex) && !nir_tex_instr_is_query(tex))
            samples++;
      }

      if (2 * samples >= num_taps)
         return false;
   }

   /* Verify no tap in the group depends on another tap in the group, and hoist
    * the pure coordinate/descriptor slice to `fill_cursor`. */
   nir_tex_instr *first_tex = taps[0].tex;
   for (unsigned i = 1; i < num_taps; i++) {
      if (taps[i].tex->instr.index < first_tex->instr.index)
         first_tex = taps[i].tex;
   }

   const bool hoisting_out_of_if = (guard_cond != NULL);
   nir_cursor effective_cursor =
      hoisting_out_of_if ? fill_cursor : nir_before_instr(&first_tex->instr);
   if (has_live_tile_load_after(st, effective_cursor))
      return false;
   if (!hoist_pure_slice_to(consumer_block, effective_cursor, taps, num_taps,
                            !hoisting_out_of_if, first_tex->instr.index,
                            n_defs))
      return false;

   /* Build dynamic bounding box + cooperative fill at `fill_cursor` (or right
    * before `first_tex` if top-level). */
   nir_builder b = nir_builder_at(
      hoisting_out_of_if ? fill_cursor : nir_before_instr(&first_tex->instr));

   nir_def *ux_def[MAX_UNIQUE_AXIS_COORDS];
   nir_def *uy_def[MAX_UNIQUE_AXIS_COORDS];
   for (unsigned k = 0; k < nx; k++)
      ux_def[k] = nir_channel(&b, uniq_x[k].def, uniq_x[k].comp);
   for (unsigned k = 0; k < ny; k++)
      uy_def[k] = nir_channel(&b, uniq_y[k].def, uniq_y[k].comp);

   nir_def *lane_min_x = ux_def[0], *lane_max_x = ux_def[0];
   for (unsigned k = 1; k < nx; k++) {
      lane_min_x = nir_imin(&b, lane_min_x, ux_def[k]);
      lane_max_x = nir_imax(&b, lane_max_x, ux_def[k]);
   }
   nir_def *lane_min_y = uy_def[0], *lane_max_y = uy_def[0];
   for (unsigned k = 1; k < ny; k++) {
      lane_min_y = nir_imin(&b, lane_min_y, uy_def[k]);
      lane_max_y = nir_imax(&b, lane_max_y, uy_def[k]);
   }

   if (guard_cond && !guard_uniform) {
      nir_def *imax_val = nir_imm_int(&b, INT32_MAX);
      nir_def *imin_val = nir_imm_int(&b, INT32_MIN);
      lane_min_x = nir_bcsel(&b, guard_cond, lane_min_x, imax_val);
      lane_max_x = nir_bcsel(&b, guard_cond, lane_max_x, imin_val);
      lane_min_y = nir_bcsel(&b, guard_cond, lane_min_y, imax_val);
      lane_max_y = nir_bcsel(&b, guard_cond, lane_max_y, imin_val);
   }

   nir_def *sg_min_x = nir_reduce(&b, lane_min_x, .reduction_op = nir_op_imin);
   nir_def *sg_max_x = nir_reduce(&b, lane_max_x, .reduction_op = nir_op_imax);
   nir_def *sg_min_y = nir_reduce(&b, lane_min_y, .reduction_op = nir_op_imin);
   nir_def *sg_max_y = nir_reduce(&b, lane_max_y, .reduction_op = nir_op_imax);

   nir_def *wg_min_x, *wg_max_x, *wg_min_y, *wg_max_y;
   if (st->num_sg == 1) {
      wg_min_x = sg_min_x;
      wg_max_x = sg_max_x;
      wg_min_y = sg_min_y;
      wg_max_y = sg_max_y;
   } else {
      ensure_meta_allocated(st);
      prepare_meta_write(st, &b);

      BITSET_SET(st->shader->info.system_values_read,
                 SYSTEM_VALUE_SUBGROUP_INVOCATION);
      BITSET_SET(st->shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID);

      nir_push_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
      nir_def *sg_id = nir_load_subgroup_id(&b);
      nir_def *bbox_vec =
         nir_vec4(&b, sg_min_x, sg_max_x, sg_min_y, sg_max_y);
      nir_store_shared(&b, bbox_vec,
                       make_shared_offset(&b, st->meta_base,
                                          nir_ishl_imm(&b, sg_id, 2)),
                       .write_mask = 0xf, .align_mul = 16);
      nir_pop_if(&b, NULL);

      emit_shared_barrier(&b);
      st->tile_dirty = false;

      wg_min_x = wg_max_x = wg_min_y = wg_max_y = NULL;
      for (unsigned sg = 0; sg < st->num_sg; sg++) {
         nir_def *v = nir_load_shared(
            &b, 4, 32, make_shared_const_offset(&b, st->meta_base, sg * 4u),
            .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
         nir_def *c0 = nir_channel(&b, v, 0);
         nir_def *c1 = nir_channel(&b, v, 1);
         nir_def *c2 = nir_channel(&b, v, 2);
         nir_def *c3 = nir_channel(&b, v, 3);
         if (sg == 0) {
            wg_min_x = c0;
            wg_max_x = c1;
            wg_min_y = c2;
            wg_max_y = c3;
         } else {
            wg_min_x = nir_imin(&b, wg_min_x, c0);
            wg_max_x = nir_imax(&b, wg_max_x, c1);
            wg_min_y = nir_imin(&b, wg_min_y, c2);
            wg_max_y = nir_imax(&b, wg_max_y, c3);
         }
      }
      st->meta_dirty = true;
   }

   /* Overflow-safe signed bounds & unsigned span check. */
   nir_def *span_x = nir_isub(&b, wg_max_x, wg_min_x);
   nir_def *span_y = nir_isub(&b, wg_max_y, wg_min_y);
   nir_def *ok_x =
      nir_iand(&b, nir_ige(&b, wg_max_x, wg_min_x),
               nir_ult_imm(&b, span_x, MAX_DYN_DIM));
   nir_def *ok_y =
      nir_iand(&b, nir_ige(&b, wg_max_y, wg_min_y),
               nir_ult_imm(&b, span_y, MAX_DYN_DIM));
   nir_def *tile_w = nir_iadd_imm(&b, span_x, 1);
   nir_def *tile_h = nir_iadd_imm(&b, span_y, 1);
   nir_def *tile_texels = nir_imul(&b, tile_w, tile_h);
   nir_def *fits = nir_iand(&b, nir_iand(&b, ok_x, ok_y),
                            nir_ule_imm(&b, tile_texels, tile_cap));
   if (guard_cond && guard_uniform)
      fits = nir_iand(&b, fits, guard_cond);

   /* Cooperative 1D fill loop using biased fp32-rcp divmod: bit-exact for all
    * 0 <= idx < 512 and 1 <= tile_w <= 32 even under +/-8 ULP frcp error. */
   nir_push_if(&b, fits);
   prepare_tile_write(st, &b);
   BITSET_SET(st->shader->info.system_values_read,
              SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lid_lin = compute_linear_lid(&b, lid, st->wx);
   nir_def *inv_w =
      nir_fmul_imm(&b, nir_frcp(&b, nir_u2f32(&b, tile_w)),
                   1.0f + 1.0f / 65536.0f);

   nir_variable *idx_var = nir_local_variable_create(
      b.impl, glsl_uint_type(), "dyn_tex_tile_idx");
   nir_store_var(&b, idx_var, lid_lin, 1);

   nir_push_loop(&b);
   nir_def *cur_idx = nir_load_var(&b, idx_var);
   nir_push_if(&b, nir_uge(&b, cur_idx, tile_texels));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *iy =
      nir_f2u32(&b, nir_fmul(&b, nir_u2f32(&b, cur_idx), inv_w));
   nir_def *ix = nir_isub(&b, cur_idx, nir_imul(&b, iy, tile_w));

   nir_def *fx = nir_iadd(&b, wg_min_x, ix);
   nir_def *fy = nir_iadd(&b, wg_min_y, iy);
   nir_def *fetched = emit_cloned_txf_2d(&b, &taps[0], fx, fy);
   store_packed_texel(&b, st->tile_base, cur_idx, fetched, used_mask,
                      used_comps);

   nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_idx, st->wg_size), 1);
   nir_pop_loop(&b, NULL);

   emit_shared_barrier(&b);
   nir_pop_if(&b, NULL);

   /* When `guard_cond == NULL`, emitting the cooperative fill `if (fits)`
    * before `first_tex` split `consumer_block`, moving `first_tex` and all
    * subsequent consumer instructions into the post-if block at `b.cursor`. */
   nir_block *after_fill_block =
      hoisting_out_of_if ? consumer_block : nir_cursor_current_block(b.cursor);

   /* Sink each tap's `if (fits) { load_shared } else { original_txf }` down
    * toward its first use inside `after_fill_block`, grouped into small
    * use-ordered chunks (typically one stencil row per chunk). This avoids
    * pinning all N wide vector taps live across a single merge phi (e.g.
    * 16 vec4 = 128 halves) without duplicating any consumer ALU/tex code. */
   nir_instr *place_instr[MAX_GROUP_TAPS];
   unsigned place_idx[MAX_GROUP_TAPS];

   /* Find the first memory/barrier instruction after `first_tex` that blocks
    * sinking a read-only txf past it. */
   nir_instr *sink_bar = NULL;
   unsigned sink_bar_idx = UINT_MAX;
   nir_foreach_instr(instr, after_fill_block) {
      if (instr->index <= first_tex->instr.index)
         continue;
      if (instr_blocks_tex_hoist(instr, NULL)) {
         sink_bar = instr;
         sink_bar_idx = instr->index;
         break;
      }
   }

   for (unsigned i = 0; i < num_taps; i++) {
      nir_instr *best = sink_bar;
      unsigned best_idx = sink_bar_idx;
      nir_foreach_use(src, &taps[i].tex->def) {
         nir_instr *u = nir_src_use_instr(src);
         if (u->block == after_fill_block && u->index < best_idx) {
            best = u;
            best_idx = u->index;
         }
      }
      place_instr[i] = best;
      place_idx[i] = best_idx;
   }

   /* Sort taps by (place_idx, tap_yi, tap_xi, original index). */
   unsigned order[MAX_GROUP_TAPS];
   for (unsigned i = 0; i < num_taps; i++)
      order[i] = i;
   for (unsigned i = 1; i < num_taps; i++) {
      unsigned key = order[i];
      unsigned j = i;
      while (j > 0) {
         unsigned prev = order[j - 1];
         bool less = false;
         if (place_idx[key] != place_idx[prev])
            less = place_idx[key] < place_idx[prev];
         else if (tap_yi[key] != tap_yi[prev])
            less = tap_yi[key] < tap_yi[prev];
         else if (tap_xi[key] != tap_xi[prev])
            less = tap_xi[key] < tap_xi[prev];
         else
            less = key < prev;
         if (!less)
            break;
         order[j] = prev;
         j--;
      }
      order[j] = key;
   }

   const unsigned max_chunk = MIN2(nx, 4u);
   nir_block *tail_block = after_fill_block;
   unsigned pos = 0;
   while (pos < num_taps) {
      unsigned end = pos + 1;
      unsigned first_t = order[pos];
      while (end < num_taps && (end - pos) < max_chunk) {
         unsigned cand = order[end];
         /* Keep taps in the same row together, or taps whose uses sit close
          * together; split when crossing rows across distant consumers so
          * earlier rows die before later rows materialize. */
         bool same_row = (tap_yi[cand] == tap_yi[first_t]);
         bool close_use =
            (place_idx[cand] == place_idx[first_t]) ||
            (place_idx[cand] != UINT_MAX && place_idx[first_t] != UINT_MAX &&
             place_idx[cand] - place_idx[first_t] <= 24u);
         if (!same_row && !close_use)
            break;
         end++;
      }

      nir_cursor chunk_cur =
         place_instr[first_t]
            ? nir_before_instr(place_instr[first_t])
            : nir_after_block_before_jump(tail_block);
      nir_builder cb = nir_builder_at(chunk_cur);
      nir_if *use_tile_if = nir_push_if(&cb, fits);

      nir_def *row_elem[MAX_UNIQUE_AXIS_COORDS] = { 0 };
      nir_def *tile_vals[MAX_GROUP_TAPS];
      const unsigned tile_base_words = st->tile_base / 4u;

      for (unsigned k = pos; k < end; k++) {
         unsigned ti = order[k];
         unsigned xi = tap_xi[ti];
         unsigned yi = tap_yi[ti];
         if (!row_elem[yi]) {
            /* Pre-scale the per-row base into 32-bit word units so each tap
             * folds into a single shifted iadd / imad instruction:
             *   elem = (((uy - wg_min_y) * tile_w - wg_min_x) * used_comps
             *           + tile_base_words) + ux * used_comps */
            nir_def *row_t = nir_isub(
               &cb, nir_imul(&cb, nir_isub(&cb, uy_def[yi], wg_min_y), tile_w),
               wg_min_x);
            nir_def *scaled = scale_elem_idx(&cb, row_t, used_comps);
            row_elem[yi] =
               tile_base_words ? nir_iadd_imm(&cb, scaled, tile_base_words)
                               : scaled;
         }
         nir_def *elem =
            nir_iadd(&cb, row_elem[yi],
                     scale_elem_idx(&cb, ux_def[xi], used_comps));
         tile_vals[k] = load_unpacked_texel_elem(
            &cb, 0, elem, used_mask, used_comps,
            taps[ti].tex->def.num_components, st->tile_loads);
      }

      nir_push_else(&cb, use_tile_if);
      nir_block *else_blk = nir_cursor_current_block(cb.cursor);
      for (unsigned k = pos; k < end; k++)
         nir_instr_move(nir_after_block(else_blk), &taps[order[k]].tex->instr);
      nir_pop_if(&cb, use_tile_if);
      tail_block = nir_cf_node_as_block(nir_cf_node_next(&use_tile_if->cf_node));

      for (unsigned k = pos; k < end; k++) {
         unsigned ti = order[k];
         nir_def *merged =
            nir_if_phi(&cb, tile_vals[k], &taps[ti].tex->def);
         nir_def_rewrite_uses(&taps[ti].tex->def, merged);
         nir_phi_instr *phi = nir_def_as_phi(merged);
         nir_phi_src *else_src = nir_phi_get_src_from_block(phi, else_blk);
         nir_src_rewrite(&else_src->src, &taps[ti].tex->def);
      }

      pos = end;
   }

   if (tile_bytes > st->peak_tile_bytes)
      st->peak_tile_bytes = tile_bytes;
   st->tile_dirty = true;
   st->progress = true;
   return true;
}

/* ---- Segment processing ---- */

struct tex_bucket {
   unsigned count;
   struct txf_info taps[MAX_GROUP_TAPS];
   bool consumed;
};

static bool
process_txf_list(struct tile_state *st, struct wg_ctx *wg_ctx,
                 nir_block *consumer_block, nir_cursor fill_cursor,
                 nir_def *guard_cond, bool guard_uniform,
                 struct txf_info *all_txfs, unsigned num_txfs, unsigned n_defs)
{
   if (num_txfs < MIN_STATIC_TAPS)
      return false;

   /* Partition eligible txf ops by identical texture descriptor/format. */
   struct tex_bucket *buckets = calloc(num_txfs, sizeof(*buckets));
   if (!buckets)
      return false;
   unsigned num_buckets = 0;

   for (unsigned i = 0; i < num_txfs; i++) {
      unsigned bi = UINT_MAX;
      for (unsigned k = 0; k < num_buckets; k++) {
         if (txf_same_texture(&buckets[k].taps[0], &all_txfs[i])) {
            bi = k;
            break;
         }
      }
      if (bi == UINT_MAX)
         bi = num_buckets++;
      if (buckets[bi].count < MAX_GROUP_TAPS)
         buckets[bi].taps[buckets[bi].count++] = all_txfs[i];
   }

   /* First try static local-affine analysis on every bucket so matching grids
    * batch into a single cooperative fill + single barrier. */
   struct static_group *sgroups = calloc(num_buckets, sizeof(*sgroups));
   bool *is_static = calloc(num_buckets, sizeof(bool));
   if (!sgroups || !is_static) {
      free(buckets);
      free(sgroups);
      free(is_static);
      return false;
   }

   for (unsigned k = 0; k < num_buckets; k++) {
      is_static[k] = analyze_static_group(st, wg_ctx, buckets[k].taps,
                                          buckets[k].count, &sgroups[k]);
   }

   bool any_progress = false;

   /* Emit static groups (batching sibling groups with identical tile grids). */
   for (unsigned k = 0; k < num_buckets; k++) {
      if (!is_static[k] || sgroups[k].batched)
         continue;

      struct static_group *batch[8];
      unsigned batch_cnt = 0;
      unsigned total_bytes = 0;
      unsigned total_taps = sgroups[k].count;
      unsigned budget = phase_tile_budget_bytes(st, total_taps, false);

      sgroups[k].shared_off = 0;
      sgroups[k].batched = true;
      batch[batch_cnt++] = &sgroups[k];
      total_bytes = sgroups[k].tile_bytes;

      for (unsigned j = k + 1; j < num_buckets && batch_cnt < 8; j++) {
         if (!is_static[j] || sgroups[j].batched)
            continue;
         if (!static_groups_same_grid(&sgroups[k], &sgroups[j]))
            continue;
         unsigned next_budget =
            phase_tile_budget_bytes(st, total_taps + sgroups[j].count, false);
         unsigned candidate_bytes = total_bytes + sgroups[j].tile_bytes;
         if (candidate_bytes <= MAX2(budget, next_budget)) {
            sgroups[j].shared_off = total_bytes;
            sgroups[j].batched = true;
            batch[batch_cnt++] = &sgroups[j];
            total_bytes = candidate_bytes;
            total_taps += sgroups[j].count;
            budget = MAX2(budget, next_budget);
         }
      }

      /* For top-level segments, emit the fill right before the earliest tap in
       * the batch (never nir_before_block, which could precede an in-block
       * store/fence/barrier) so all uniform origin terms dominate it. */
      nir_cursor cur = fill_cursor;
      nir_block *batch_block = consumer_block;
      if (!guard_cond) {
         nir_tex_instr *earliest = batch[0]->taps[0].info.tex;
         for (unsigned bi = 0; bi < batch_cnt; bi++) {
            for (unsigned t = 0; t < batch[bi]->count; t++) {
               nir_tex_instr *tx = batch[bi]->taps[t].info.tex;
               if (tx->instr.block == earliest->instr.block &&
                   tx->instr.index < earliest->instr.index)
                  earliest = tx;
               else if (tx->instr.block->index < earliest->instr.block->index)
                  earliest = tx;
            }
         }
         cur = nir_before_instr(&earliest->instr);
         batch_block = earliest->instr.block;
      }

      if (emit_static_batch(st, batch_block, cur, guard_cond, guard_uniform,
                            batch, batch_cnt, total_bytes, n_defs)) {
         buckets[k].consumed = true;
         for (unsigned bi = 1; bi < batch_cnt; bi++) {
            for (unsigned j = k + 1; j < num_buckets; j++) {
               if (&sgroups[j] == batch[bi])
                  buckets[j].consumed = true;
            }
         }
         any_progress = true;
         break;
      }
   }

   /* Try dynamic bounding-box tiling on remaining unconsumed buckets (only one
    * dynamic transform per pass iteration since dynamic rewrites split the
    * consumer block into an if/else). */
   if (!any_progress) {
      for (unsigned k = 0; k < num_buckets; k++) {
         if (buckets[k].consumed || buckets[k].count < MIN_DYNAMIC_TAPS)
            continue;
         nir_block *dyn_block =
            guard_cond ? consumer_block : buckets[k].taps[0].tex->instr.block;
         if (try_dynamic_group(st, wg_ctx, dyn_block, fill_cursor, guard_cond,
                               guard_uniform, buckets[k].taps, buckets[k].count,
                               n_defs)) {
            any_progress = true;
            break;
         }
      }
   }

   free(buckets);
   free(sgroups);
   free(is_static);
   return any_progress;
}

static void
note_shared_access_in_cf(struct tile_state *st, nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
             (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared)) {
            /* Note: only clear dirty on top-level barriers; conservative inside
             * nested CF. */
         } else if (intr->intrinsic == nir_intrinsic_load_shared ||
                    intr->intrinsic == nir_intrinsic_store_shared) {
            st->tile_dirty = true;
            st->meta_dirty = true;
         }
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         note_shared_access_in_cf(st, child);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         note_shared_access_in_cf(st, child);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body)
         note_shared_access_in_cf(st, child);
      break;
   }
   default:
      break;
   }
}

static bool
shader_has_candidate_2d_txf(nir_function_impl *impl)
{
   unsigned count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op == nir_texop_txf &&
             tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_sparse &&
             !tex->is_shadow && tex->def.bit_size == 32 &&
             tex->def.num_components <= 4) {
            if (++count >= MIN_STATIC_TAPS)
               return true;
         }
      }
   }
   return false;
}

static nir_cursor
top_txfs_fill_cursor(const struct util_dynarray *top_txfs)
{
   const struct txf_info *first =
      util_dynarray_element(top_txfs, struct txf_info, 0);
   return nir_before_instr(&first->tex->instr);
}

static bool
run_one_pass(struct tile_state *st, nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_instr_index |
                                 nir_metadata_dominance);
   const unsigned n_defs = impl->ssa_alloc;
   if (n_defs == 0)
      return false;

   uint8_t *memo = calloc(n_defs * 4u, sizeof(uint8_t));
   if (!memo)
      return false;

   struct wg_ctx wg_ctx = { .memo = memo, .n_defs = n_defs };

   /* Recompute scratch-shared dirty state freshly from the IR as we walk top-
    * level CF from the start of the shader so multi-phase passes never miss a
    * WAR barrier before reusing scratch shared memory. */
   st->tile_dirty = false;
   st->meta_dirty = false;

   /* Collect top-level CF nodes so modifying CF does not invalidate traversal. */
   struct util_dynarray nodes = UTIL_DYNARRAY_INIT;
   foreach_list_typed(nir_cf_node, node, node, &impl->body)
      util_dynarray_append(&nodes, node);

   struct util_dynarray top_txfs = UTIL_DYNARRAY_INIT;
   nir_block *top_first_block = NULL;
   bool pass_progress = false;

   unsigned num_nodes = util_dynarray_num_elements(&nodes, nir_cf_node *);
   nir_cf_node **node_arr = (nir_cf_node **)nodes.data;

   for (unsigned ni = 0; ni < num_nodes && !pass_progress; ni++) {
      nir_cf_node *node = node_arr[ni];
      if (cf_node_has_early_exit(node))
         break;

      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         if (!top_first_block)
            top_first_block = block;

         nir_foreach_instr(instr, block) {
            bool is_wg_bar = false;
            if (instr_blocks_tex_hoist(instr, &is_wg_bar)) {
               unsigned cnt =
                  util_dynarray_num_elements(&top_txfs, struct txf_info);
               if (cnt >= MIN_STATIC_TAPS) {
                  pass_progress = process_txf_list(
                     st, &wg_ctx, top_first_block,
                     top_txfs_fill_cursor(&top_txfs), NULL, true,
                     (struct txf_info *)top_txfs.data, cnt, n_defs);
                  if (pass_progress)
                     break;
               }
               util_dynarray_clear(&top_txfs);
               top_first_block = block;
               if (is_wg_bar) {
                  st->tile_dirty = false;
                  st->meta_dirty = false;
               }
               continue;
            }
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_load_shared ||
                   op == nir_intrinsic_store_shared) {
                  st->tile_dirty = true;
                  st->meta_dirty = true;
               }
            }
            if (instr->type == nir_instr_type_tex) {
               struct txf_info info;
               if (extract_txf_info(nir_instr_as_tex(instr), &wg_ctx, &info)) {
                  if (util_dynarray_num_elements(&top_txfs, struct txf_info) ==
                      0)
                     top_first_block = block;
                  util_dynarray_append(&top_txfs, info);
               }
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         /* Check whether this top-level `if` is a pure/writeonly-restrict
          * output guard that a top-level sampled-texture stencil can safely
          * span across (e.g. RCAS writing 4 quadrants). */
         bool can_span = !cf_node_blocks_tex_hoist(node);

         /* Also inspect the first block of `nif->then_list` for an if-guarded
          * stencil (e.g. motion-gated 3x3 or reprojection-gated 4x4). */
         nir_block *then_first = nir_if_first_then_block(nif);
         struct util_dynarray if_txfs = UTIL_DYNARRAY_INIT;
         nir_foreach_instr(instr, then_first) {
            if (instr_blocks_tex_hoist(instr, NULL))
               break;
            if (instr->type == nir_instr_type_tex) {
               struct txf_info info;
               if (extract_txf_info(nir_instr_as_tex(instr), &wg_ctx, &info))
                  util_dynarray_append(&if_txfs, info);
            }
         }

         unsigned if_cnt =
            util_dynarray_num_elements(&if_txfs, struct txf_info);
         if (if_cnt >= MIN_STATIC_TAPS) {
            /* Flush any pending top-level txfs before touching `nif`. */
            unsigned top_cnt =
               util_dynarray_num_elements(&top_txfs, struct txf_info);
            if (top_cnt >= MIN_STATIC_TAPS) {
               pass_progress = process_txf_list(
                  st, &wg_ctx, top_first_block,
                  top_txfs_fill_cursor(&top_txfs), NULL, true,
                  (struct txf_info *)top_txfs.data, top_cnt, n_defs);
            }
            util_dynarray_clear(&top_txfs);
            top_first_block = NULL;

            if (!pass_progress) {
               nir_def *cond = nif->condition.ssa;
               bool cond_uniform =
                  scalar_is_wg_uniform(cond, 0, &wg_ctx);
               pass_progress = process_txf_list(
                  st, &wg_ctx, then_first, nir_before_cf_node(&nif->cf_node),
                  cond, cond_uniform, (struct txf_info *)if_txfs.data, if_cnt,
                  n_defs);
            }
         } else if (!can_span) {
            unsigned top_cnt =
               util_dynarray_num_elements(&top_txfs, struct txf_info);
            if (top_cnt >= MIN_STATIC_TAPS) {
               pass_progress = process_txf_list(
                  st, &wg_ctx, top_first_block,
                  top_txfs_fill_cursor(&top_txfs), NULL, true,
                  (struct txf_info *)top_txfs.data, top_cnt, n_defs);
            }
            util_dynarray_clear(&top_txfs);
            top_first_block = NULL;
         }

         util_dynarray_fini(&if_txfs);
         if (!pass_progress)
            note_shared_access_in_cf(st, node);
      } else {
         /* Loop or other CF node: flush pending top-level txfs and stop
          * spanning across it. */
         unsigned top_cnt =
            util_dynarray_num_elements(&top_txfs, struct txf_info);
         if (top_cnt >= MIN_STATIC_TAPS) {
            pass_progress = process_txf_list(
               st, &wg_ctx, top_first_block, top_txfs_fill_cursor(&top_txfs),
               NULL, true, (struct txf_info *)top_txfs.data, top_cnt, n_defs);
         }
         util_dynarray_clear(&top_txfs);
         top_first_block = NULL;
         if (!pass_progress)
            note_shared_access_in_cf(st, node);
      }
   }

   if (!pass_progress) {
      unsigned top_cnt =
         util_dynarray_num_elements(&top_txfs, struct txf_info);
      if (top_cnt >= MIN_STATIC_TAPS && top_first_block) {
         pass_progress = process_txf_list(
            st, &wg_ctx, top_first_block, top_txfs_fill_cursor(&top_txfs),
            NULL, true, (struct txf_info *)top_txfs.data, top_cnt, n_defs);
      }
   }

   util_dynarray_fini(&top_txfs);
   util_dynarray_fini(&nodes);
   free(memo);
   return pass_progress;
}

bool
agx_nir_opt_workgroup_tex_tile(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable || shader->info.internal ||
       shader->info.shared_element_index_agx)
      return false;

   /* An imageblock lives in threadgroup memory. The launch does not support
    * other threadgroup memory next to it. */
   if (shader->info.cs.image_block_size_per_thread_agx)
      return false;

   const unsigned wx = shader->info.workgroup_size[0];
   const unsigned wy = shader->info.workgroup_size[1];
   const unsigned wz = shader->info.workgroup_size[2];
   if (wx == 0 || wy == 0 || wz != 1)
      return false;

   const unsigned wg_size = wx * wy;
   if (wg_size < MIN_WG_SIZE || wg_size > MAX_WG_SIZE)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl || !shader_has_candidate_2d_txf(impl))
      return false;

   struct tile_state st = {
      .shader = shader,
      .wx = wx,
      .wy = wy,
      .wg_size = wg_size,
      .num_sg = DIV_ROUND_UP(wg_size, 32u),
      .orig_shared = align(shader->info.shared_size, 16u),
      .tile_loads = _mesa_pointer_set_create(NULL),
   };
   st.meta_base = st.orig_shared;
   /* Reserve meta slot offset up front when num_sg > 1 only on demand; if a
    * static-only shader never needs meta, tile_base starts at orig_shared.
    * To keep earlier static phases non-overlapping if a later phase allocates
    * meta, reserve meta_bytes up front whenever num_sg > 1? Only 32 B for 8x8,
    * zero hazard! */
   if (st.num_sg > 1) {
      st.meta_bytes = align(st.num_sg * 16u, 16u);
      st.tile_base = st.orig_shared + st.meta_bytes;
   } else {
      st.tile_base = st.orig_shared;
   }

   /* Run up to 8 phases (handles multi-stencil shaders like reconstruct's 3
    * phases and accumulate's 2 phases with clean metadata rebuild between). */
   bool any = false;
   for (unsigned iter = 0; iter < 8; iter++) {
      if (!run_one_pass(&st, impl))
         break;
      any = true;
      nir_progress(true, impl, nir_metadata_none);
      /* Lower any local loop variables introduced by cooperative fill loops
       * into SSA immediately so subsequent passes see clean SSA + metadata. */
      nir_lower_vars_to_ssa(shader);
      nir_progress(true, impl, nir_metadata_none);
   }

   if (any) {
      unsigned final_shared = align(st.tile_base + st.peak_tile_bytes, 16u);
      if (final_shared > shader->info.shared_size)
         shader->info.shared_size = final_shared;
   }

   _mesa_set_destroy(st.tile_loads, NULL);
   return nir_progress(any, impl, nir_metadata_none);
}
