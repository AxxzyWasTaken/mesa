/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Batch consecutive guarded texelFetch (txf) operations into overlapped
 * multi-fetch bursts.
 *
 * Bilateral denoisers and multi-tap screen-space filters commonly compute
 * per-tap coordinates and weights unconditionally, then accumulate each tap
 * behind a divergent weight guard:
 *
 *    anchor = txf(tex, center_coord, lod)   // dominating unconditional txf
 *    ...
 *    if (any_weight > eps) {                // optional outer guard
 *       if (w0 > eps) { t0 = txf(tex, c0, lod); acc = f(acc, t0, w0); }
 *       if (w1 > eps) { t1 = txf(tex, c1, lod); acc = f(acc, t1, w1); }
 *       if (w2 > eps) { t2 = txf(tex, c2, lod); acc = f(acc, t2, w2); }
 *    }
 *
 * Because every control-flow boundary drains outstanding texture scoreboard
 * slots, each guarded 1-txf if stalls for a full memory round trip even when
 * the tap coordinates and conditions are completely independent.
 *
 * When each guarded txf targets a uniform, non-sparse, non-MSAA texture
 * descriptor already accessed by a dominating unconditional txf (the anchor),
 * hoisting a pressure-budgeted batch of independent txfs ahead of the if chain
 * lets the hardware overlap all taps in one memory round trip. Disabled lanes
 * select the dominating anchor's coordinate/lod via bcsel so they always issue
 * an in-bounds, L1-cached fetch rather than probing arbitrary or cold memory.
 */

#include <math.h>
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/bitset.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#define AGX_BATCH_GUARDED_TXF_MAX_BATCH_TEX       4u
#define AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX 8u
#define AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS     4u
#define AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF      2u
#define AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU      2u
#define AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS     32u
#define AGX_BATCH_GUARDED_TXF_MAX_HOIST_ALU       16u
#define AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS        16u
#define AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_STEPS   8u
#define AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_ALU     6u
#define AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_PHI     8u
/* Floor for small shaders that sit comfortably inside the top occupancy tier
 * (1024 threads/core = 104 half-registers). */
#define AGX_BATCH_GUARDED_TXF_SMALL_PEAK_FLOOR    104u
/* Maximum cross-block live-out growth allowed above max_block_out once a
 * shader is already past the 104-half top occupancy tier. */
#define AGX_BATCH_GUARDED_TXF_HIGH_REG_SLACK      16u

struct bool_cond {
   nir_def *def;
   bool inv;
};

static struct bool_cond
normalize_cond(nir_def *c)
{
   bool inv = false;
   while (c->bit_size == 1 && c->num_components == 1) {
      nir_instr *instr = nir_def_instr(c);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov && alu->src[0].swizzle[0] == 0 &&
          alu->src[0].src.ssa->num_components == 1) {
         c = alu->src[0].src.ssa;
      } else if (alu->op == nir_op_inot && alu->src[0].swizzle[0] == 0 &&
                 alu->src[0].src.ssa->num_components == 1) {
         c = alu->src[0].src.ssa;
         inv = !inv;
      } else {
         break;
      }
   }
   return (struct bool_cond){.def = c, .inv = inv};
}

static struct bool_cond
bool_cond_flip(struct bool_cond c)
{
   c.inv = !c.inv;
   return c;
}

static bool
const_comp_equal(nir_const_value a, nir_const_value b, unsigned bit_size)
{
   if (bit_size == 1)
      return a.b == b.b;
   const uint64_t mask = BITFIELD64_MASK(bit_size);
   return (a.u64 & mask) == (b.u64 & mask);
}

static bool
load_consts_equal(const nir_load_const_instr *a, const nir_load_const_instr *b)
{
   if (a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size)
      return false;
   for (unsigned i = 0; i < a->def.num_components; ++i) {
      if (!const_comp_equal(a->value[i], b->value[i], a->def.bit_size))
         return false;
   }
   return true;
}

static bool
scalar_const_equal(nir_scalar a, nir_scalar b);

static bool
defs_same_or_equal_const(const nir_def *a, const nir_def *b)
{
   if (a == b)
      return true;
   if (a->num_components != b->num_components || a->bit_size != b->bit_size)
      return false;
   const nir_instr *ia = nir_def_instr(a);
   const nir_instr *ib = nir_def_instr(b);
   if (ia->type == nir_instr_type_load_const &&
       ib->type == nir_instr_type_load_const) {
      return load_consts_equal(nir_instr_as_load_const(ia),
                               nir_instr_as_load_const(ib));
   }
   /* Preamble uniform loads are read-only in main, so identical (base, class,
    * width) loads in sibling guarded arms denote the same uniform value. */
   if (ia->type == nir_instr_type_intrinsic &&
       ib->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *ina = nir_instr_as_intrinsic(ia);
      const nir_intrinsic_instr *inb = nir_instr_as_intrinsic(ib);
      return ina->intrinsic == nir_intrinsic_load_preamble &&
             inb->intrinsic == nir_intrinsic_load_preamble &&
             nir_intrinsic_base(ina) == nir_intrinsic_base(inb) &&
             nir_intrinsic_preamble_class(ina) ==
                nir_intrinsic_preamble_class(inb);
   }
   /* Two separate vecN/mov builders over identical scalar channels denote the
    * same runtime coordinate/value (e.g. a dominating anchor's vec3(x, y, 0)
    * vs a sibling step's rebuilt vec3(x, y, 0)). */
   if (ia->type == nir_instr_type_alu && ib->type == nir_instr_type_alu &&
       nir_op_is_vec_or_mov(nir_instr_as_alu(ia)->op) &&
       nir_op_is_vec_or_mov(nir_instr_as_alu(ib)->op)) {
      for (unsigned c = 0; c < a->num_components; ++c) {
         nir_scalar sa = nir_scalar_resolved((nir_def *)a, c);
         nir_scalar sb = nir_scalar_resolved((nir_def *)b, c);
         if (!nir_scalar_equal(sa, sb) && !scalar_const_equal(sa, sb))
            return false;
      }
      return true;
   }
   return false;
}

enum cmp_domain {
   CMP_DOM_INT_EQ,
   CMP_DOM_SINT,
   CMP_DOM_UINT,
   CMP_DOM_FLOAT,
};

enum cmp_rel {
   CMP_EQ,
   CMP_NE,
   CMP_LT,
   CMP_LE,
   CMP_GT,
   CMP_GE,
};

struct cmp_pred {
   enum cmp_domain dom;
   enum cmp_rel rel;
   bool true_on_nan;
};

static bool
classify_cmp_op(nir_op op, bool swapped, bool inv, unsigned bit_size,
                struct cmp_pred *out)
{
   switch (op) {
   case nir_op_ieq:
      out->dom = CMP_DOM_INT_EQ;
      out->rel = inv ? CMP_NE : CMP_EQ;
      out->true_on_nan = false;
      return true;
   case nir_op_ine:
      out->dom = CMP_DOM_INT_EQ;
      out->rel = inv ? CMP_EQ : CMP_NE;
      out->true_on_nan = false;
      return true;
   case nir_op_ilt:
      out->dom = CMP_DOM_SINT;
      out->rel = swapped ? (inv ? CMP_LE : CMP_GT) : (inv ? CMP_GE : CMP_LT);
      out->true_on_nan = false;
      return true;
   case nir_op_ige:
      out->dom = CMP_DOM_SINT;
      out->rel = swapped ? (inv ? CMP_GT : CMP_LE) : (inv ? CMP_LT : CMP_GE);
      out->true_on_nan = false;
      return true;
   case nir_op_ult:
      out->dom = CMP_DOM_UINT;
      out->rel = swapped ? (inv ? CMP_LE : CMP_GT) : (inv ? CMP_GE : CMP_LT);
      out->true_on_nan = false;
      return true;
   case nir_op_uge:
      out->dom = CMP_DOM_UINT;
      out->rel = swapped ? (inv ? CMP_GT : CMP_LE) : (inv ? CMP_LT : CMP_GE);
      out->true_on_nan = false;
      return true;
   case nir_op_feq:
      if (bit_size != 16 && bit_size != 32 && bit_size != 64)
         return false;
      out->dom = CMP_DOM_FLOAT;
      out->rel = inv ? CMP_NE : CMP_EQ;
      out->true_on_nan = inv;
      return true;
   case nir_op_fneu:
      if (bit_size != 16 && bit_size != 32 && bit_size != 64)
         return false;
      out->dom = CMP_DOM_FLOAT;
      out->rel = inv ? CMP_EQ : CMP_NE;
      out->true_on_nan = !inv;
      return true;
   case nir_op_flt:
      if (bit_size != 16 && bit_size != 32 && bit_size != 64)
         return false;
      out->dom = CMP_DOM_FLOAT;
      out->rel = swapped ? (inv ? CMP_LE : CMP_GT) : (inv ? CMP_GE : CMP_LT);
      out->true_on_nan = inv;
      return true;
   case nir_op_fge:
      if (bit_size != 16 && bit_size != 32 && bit_size != 64)
         return false;
      out->dom = CMP_DOM_FLOAT;
      out->rel = swapped ? (inv ? CMP_GT : CMP_LE) : (inv ? CMP_LT : CMP_GE);
      out->true_on_nan = inv;
      return true;
   default:
      return false;
   }
}

/* Return true when (x <ra> ka) and (x <rb> kb) have no common non-NaN solution,
 * where cmp is -1 if ka < kb, 0 if ka == kb, +1 if ka > kb. */
static bool
cmp_rels_disjoint(enum cmp_rel ra, enum cmp_rel rb, int cmp)
{
   if (ra > rb) {
      enum cmp_rel tmp = ra;
      ra = rb;
      rb = tmp;
      cmp = -cmp;
   }

   switch (ra) {
   case CMP_EQ:
      switch (rb) {
      case CMP_EQ:
         return cmp != 0;
      case CMP_NE:
         return cmp == 0;
      case CMP_LT:
         return cmp >= 0;
      case CMP_LE:
         return cmp > 0;
      case CMP_GT:
         return cmp <= 0;
      case CMP_GE:
         return cmp < 0;
      }
      return false;
   case CMP_LT:
      return (rb == CMP_GT || rb == CMP_GE) && cmp <= 0;
   case CMP_LE:
      if (rb == CMP_GT)
         return cmp <= 0;
      if (rb == CMP_GE)
         return cmp < 0;
      return false;
   default:
      return false;
   }
}

static bool
extract_cmp_val_const(const nir_alu_instr *alu, nir_scalar *val_out,
                      nir_scalar *imm_out, bool *swapped_out)
{
   if (alu->def.num_components != 1 || nir_op_infos[alu->op].num_inputs != 2)
      return false;

   nir_scalar s0 =
      nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar s1 =
      nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
      *val_out = s0;
      *imm_out = s1;
      *swapped_out = false;
      return true;
   }
   if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
      *val_out = s1;
      *imm_out = s0;
      *swapped_out = true;
      return true;
   }
   return false;
}

/* Return true when two normalized step conditions can never both be true for
 * the same lane (e.g. `c` vs `!c`, `mode == 0` vs `mode == 1`, disjoint range
 * splits like `x < K1` vs `x >= K2` with `K1 <= K2`, or disjoint var-vs-var
 * splits like `a < b` vs `a >= b`). Batching mutually exclusive branches would
 * issue extra fetches with zero overlap benefit. */
static bool
conds_are_mutually_exclusive(struct bool_cond a, struct bool_cond b)
{
   if (a.def == b.def && a.inv != b.inv)
      return true;

   const nir_instr *ia = nir_def_instr(a.def);
   const nir_instr *ib = nir_def_instr(b.def);
   if (ia->type != nir_instr_type_alu || ib->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *aa = nir_instr_as_alu(ia);
   const nir_alu_instr *ab = nir_instr_as_alu(ib);
   if (aa->def.num_components != 1 || ab->def.num_components != 1 ||
       nir_op_infos[aa->op].num_inputs != 2 ||
       nir_op_infos[ab->op].num_inputs != 2)
      return false;

   nir_scalar va, vb, ka, kb;
   bool swa = false, swb = false;
   if (extract_cmp_val_const(aa, &va, &ka, &swa) &&
       extract_cmp_val_const(ab, &vb, &kb, &swb)) {
      if (!nir_scalar_equal(va, vb) || ka.def->bit_size != kb.def->bit_size)
         return false;

      struct cmp_pred pa, pb;
      if (!classify_cmp_op(aa->op, swa, a.inv, ka.def->bit_size, &pa) ||
          !classify_cmp_op(ab->op, swb, b.inv, kb.def->bit_size, &pb))
         return false;

      int cmp = 0;
      if (pa.dom == CMP_DOM_FLOAT || pb.dom == CMP_DOM_FLOAT) {
         if (pa.dom != CMP_DOM_FLOAT || pb.dom != CMP_DOM_FLOAT)
            return false;
         if (pa.true_on_nan && pb.true_on_nan)
            return false;
         const double da = nir_scalar_as_float(ka);
         const double db = nir_scalar_as_float(kb);
         if (isnan(da) || isnan(db))
            return false;
         cmp = (da < db) ? -1 : ((da > db) ? 1 : 0);
      } else if (pa.dom == CMP_DOM_SINT || pb.dom == CMP_DOM_SINT) {
         if (pa.dom == CMP_DOM_UINT || pb.dom == CMP_DOM_UINT)
            return false;
         const int64_t iva = nir_scalar_as_int(ka);
         const int64_t ivb = nir_scalar_as_int(kb);
         cmp = (iva < ivb) ? -1 : ((iva > ivb) ? 1 : 0);
      } else {
         const uint64_t uva = nir_scalar_as_uint(ka);
         const uint64_t uvb = nir_scalar_as_uint(kb);
         cmp = (uva < uvb) ? -1 : ((uva > uvb) ? 1 : 0);
      }

      return cmp_rels_disjoint(pa.rel, pb.rel, cmp);
   }

   /* Variable-vs-variable comparison on identical scalar operands (e.g.
    * `a < b` vs `a >= b` or `a < b` vs `b < a`). */
   nir_scalar a0 =
      nir_scalar_resolved(aa->src[0].src.ssa, aa->src[0].swizzle[0]);
   nir_scalar a1 =
      nir_scalar_resolved(aa->src[1].src.ssa, aa->src[1].swizzle[0]);
   nir_scalar b0 =
      nir_scalar_resolved(ab->src[0].src.ssa, ab->src[0].swizzle[0]);
   nir_scalar b1 =
      nir_scalar_resolved(ab->src[1].src.ssa, ab->src[1].swizzle[0]);
   if (a0.def->bit_size != b0.def->bit_size ||
       a0.def->bit_size != a1.def->bit_size ||
       b0.def->bit_size != b1.def->bit_size)
      return false;

   bool var_swapped = false;
   if (nir_scalar_equal(a0, b0) && nir_scalar_equal(a1, b1)) {
      var_swapped = false;
   } else if (nir_scalar_equal(a0, b1) && nir_scalar_equal(a1, b0)) {
      var_swapped = true;
   } else {
      return false;
   }

   struct cmp_pred pa, pb;
   if (!classify_cmp_op(aa->op, false, a.inv, a0.def->bit_size, &pa) ||
       !classify_cmp_op(ab->op, var_swapped, b.inv, b0.def->bit_size, &pb))
      return false;

   if (pa.dom == CMP_DOM_FLOAT || pb.dom == CMP_DOM_FLOAT) {
      if (pa.dom != CMP_DOM_FLOAT || pb.dom != CMP_DOM_FLOAT)
         return false;
      if (pa.true_on_nan && pb.true_on_nan)
         return false;
   } else if ((pa.dom == CMP_DOM_SINT && pb.dom == CMP_DOM_UINT) ||
              (pa.dom == CMP_DOM_UINT && pb.dom == CMP_DOM_SINT)) {
      return false;
   }

   return cmp_rels_disjoint(pa.rel, pb.rel, 0);
}

static bool
alu_is_hoistable_common_sfu(const nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size < 16)
      return false;
   switch (alu->op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
      return true;
   default:
      return false;
   }
}

static bool
scalar_const_equal(nir_scalar a, nir_scalar b)
{
   if (!nir_scalar_is_const(a) || !nir_scalar_is_const(b) ||
       a.def->bit_size != b.def->bit_size)
      return false;
   const nir_load_const_instr *la = nir_instr_as_load_const(nir_def_instr(a.def));
   const nir_load_const_instr *lb = nir_instr_as_load_const(nir_def_instr(b.def));
   return const_comp_equal(la->value[a.comp], lb->value[b.comp], a.def->bit_size);
}

static bool
unary_alus_match(const nir_alu_instr *a, const nir_alu_instr *b)
{
   if (a->op != b->op || a->fp_math_ctrl != b->fp_math_ctrl ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size)
      return false;
   nir_scalar sa = nir_scalar_resolved(a->src[0].src.ssa, a->src[0].swizzle[0]);
   nir_scalar sb = nir_scalar_resolved(b->src[0].src.ssa, b->src[0].swizzle[0]);
   return nir_scalar_equal(sa, sb) || scalar_const_equal(sa, sb);
}

static nir_def *
build_scalar_clean_bcsel(nir_builder *b, nir_def *cond, nir_def *a, nir_def *c)
{
   if (defs_same_or_equal_const(a, c))
      return a;

   if (a->num_components == 1)
      return nir_bcsel(b, cond, a, c);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < a->num_components; ++i) {
      nir_scalar sa = nir_scalar_resolved(a, i);
      nir_scalar sc = nir_scalar_resolved(c, i);
      if (nir_scalar_equal(sa, sc) || scalar_const_equal(sa, sc)) {
         comps[i] = (sa.def->num_components == 1 && sa.comp == 0)
                       ? sa.def
                       : nir_channel(b, sa.def, sa.comp);
      } else {
         nir_def *da = (sa.def->num_components == 1 && sa.comp == 0)
                          ? sa.def
                          : nir_channel(b, sa.def, sa.comp);
         nir_def *dc = (sc.def->num_components == 1 && sc.comp == 0)
                          ? sc.def
                          : nir_channel(b, sc.def, sc.comp);
         comps[i] = nir_bcsel(b, cond, da, dc);
      }
   }
   return nir_vec(b, comps, a->num_components);
}

static bool
cf_list_is_single_block(struct exec_list *list, nir_block **block_out)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (node->type != nir_cf_node_block)
      return false;
   *block_out = nir_cf_node_as_block(node);
   return true;
}

static bool
alu_is_trap_free(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static bool
alu_is_cheap_for_flatten(const nir_alu_instr *alu)
{
   if (!alu_is_trap_free(alu))
      return false;

   switch (alu->op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fpow:
   case nir_op_fdiv:
   case nir_op_fmod:
   case nir_op_frem:
      return false;
   default:
      return true;
   }
}

static bool
instr_is_pure_side_effect_free(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   default:
      return false;
   }
}

static bool
instr_is_hoistable_pure(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu:
      return alu_is_trap_free(nir_instr_as_alu(instr));
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   default:
      return false;
   }
}

static bool
tex_src_is_descriptor(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
   case nir_tex_src_texture_offset:
   case nir_tex_src_sampler_offset:
   case nir_tex_src_texture_handle:
   case nir_tex_src_sampler_handle:
      return true;
   default:
      return false;
   }
}

static bool
tex_src_can_vary(const nir_tex_instr *tex, nir_tex_src_type type,
                 bool has_runtime_backend2)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_backend1:
      return true;
   case nir_tex_src_lod:
      /* Never turn a packed uniform level word or a constant lod paired with a
       * runtime backend2 into a dynamic bcsel. */
      return !(tex->backend_flags & AGX_TEXTURE_FLAG_LEVEL_WORD) &&
             !has_runtime_backend2;
   default:
      return false;
   }
}

static bool
tex_is_safe_txf(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txf || tex->is_sparse ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
       tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->texture_2_non_uniform || tex->sampler_2_non_uniform ||
       nir_tex_instr_has_implicit_derivative(tex) ||
       tex->num_srcs > AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS)
      return false;

   for (unsigned s = 0; s < tex->num_srcs; ++s) {
      if (tex_src_is_descriptor(tex->src[s].src_type) &&
          nir_src_is_divergent(&tex->src[s].src))
         return false;
   }

   return true;
}

static bool
txf_matches_anchor(const nir_tex_instr *cand, const nir_tex_instr *anchor,
                   unsigned *anchor_src_map)
{
   if (cand == anchor ||
       cand->op != anchor->op ||
       cand->sampler_dim != anchor->sampler_dim ||
       cand->is_array != anchor->is_array ||
       cand->is_shadow != anchor->is_shadow ||
       cand->is_new_style_shadow != anchor->is_new_style_shadow ||
       cand->is_gather_implicit_lod != anchor->is_gather_implicit_lod ||
       cand->array_is_lowered_cube != anchor->array_is_lowered_cube ||
       cand->component != anchor->component ||
       cand->coord_components != anchor->coord_components ||
       cand->dest_type != anchor->dest_type ||
       cand->texture_index != anchor->texture_index ||
       cand->sampler_index != anchor->sampler_index ||
       cand->texture_array_size != anchor->texture_array_size ||
       cand->backend_flags != anchor->backend_flags ||
       cand->skip_helpers != anchor->skip_helpers ||
       cand->embedded_sampler != anchor->embedded_sampler ||
       cand->embedded_sampler_2 != anchor->embedded_sampler_2 ||
       cand->input_attachment_index != anchor->input_attachment_index ||
       cand->input_attachment_depth != anchor->input_attachment_depth ||
       cand->input_attachment_stencil != anchor->input_attachment_stencil ||
       cand->num_srcs != anchor->num_srcs)
      return false;

   if (memcmp(cand->tg4_offsets, anchor->tg4_offsets,
              sizeof(cand->tg4_offsets)) != 0)
      return false;

   const int b2_idx = nir_tex_instr_src_index(cand, nir_tex_src_backend2);
   const bool has_runtime_backend2 =
      b2_idx >= 0 &&
      nir_def_instr(cand->src[b2_idx].src.ssa)->type != nir_instr_type_load_const;

   bool used[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS] = {false};
   for (unsigned s1 = 0; s1 < cand->num_srcs; ++s1) {
      const nir_tex_src_type st = cand->src[s1].src_type;
      const nir_def *d1 = cand->src[s1].src.ssa;
      int match = -1;

      for (unsigned s2 = 0; s2 < anchor->num_srcs; ++s2) {
         if (used[s2] || anchor->src[s2].src_type != st)
            continue;
         const nir_def *d2 = anchor->src[s2].src.ssa;
         if (d1->num_components != d2->num_components ||
             d1->bit_size != d2->bit_size)
            continue;
         if (!tex_src_can_vary(cand, st, has_runtime_backend2) &&
             !defs_same_or_equal_const(d1, d2))
            continue;
         match = (int)s2;
         break;
      }
      if (match < 0)
         return false;
      used[match] = true;
      if (anchor_src_map)
         anchor_src_map[s1] = (unsigned)match;
   }

   return true;
}

static bool
def_is_zero_cost_scalar(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_preamble);
}

/* Estimate half-registers held by a NIR SSA def. Unlike raw power-of-two
 * rounding, count only non-constant/non-uniform scalar channels of vecN
 * coordinate builders so vec3(x, y, 0) is charged 4 halves rather than 8. */
static unsigned
def_halves(nir_def *def)
{
   if (def_is_zero_cost_scalar(def))
      return 0;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec_or_mov(alu->op) && def->num_components > 1) {
         unsigned active = 0;
         for (unsigned c = 0; c < def->num_components; ++c) {
            nir_scalar sc = nir_scalar_resolved(def, c);
            if (!def_is_zero_cost_scalar(sc.def))
               active++;
         }
         return active * DIV_ROUND_UP(def->bit_size, 16);
      }
   }

   if (instr->type == nir_instr_type_tex) {
      unsigned comps = util_bitcount(nir_def_components_read(def));
      if (comps == 0)
         return 0;
      return util_next_power_of_two(comps * DIV_ROUND_UP(def->bit_size, 16));
   }

   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

struct live_walk {
   BITSET_WORD *live;
   unsigned halves;
};

static bool
walk_src_cb(nir_src *src, void *state)
{
   struct live_walk *w = state;
   nir_def *def = src->ssa;
   if (!BITSET_TEST(w->live, def->index)) {
      BITSET_SET(w->live, def->index);
      w->halves += def_halves(def);
   }
   return true;
}

struct batch_state {
   void *mem_ctx;
   nir_shader *shader;
   nir_function_impl *impl;
   bool allow_multi_self;
   struct set *created_guards;
   struct set *hoisted_tex;

   struct util_dynarray anchors; /* nir_tex_instr * */

   /* Pressure estimates indexed by block->index. */
   unsigned *block_out;
   unsigned *block_peak;
   unsigned max_block_out;
   unsigned shader_peak;
};

static void
estimate_pressure(struct batch_state *st)
{
   nir_function_impl *impl = st->impl;
   st->block_out = rzalloc_array(st->mem_ctx, unsigned, impl->num_blocks);
   st->block_peak = rzalloc_array(st->mem_ctx, unsigned, impl->num_blocks);
   st->max_block_out = 0;
   st->shader_peak = 0;

   nir_def **defs = rzalloc_array(st->mem_ctx, nir_def *, impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   const unsigned words = BITSET_WORDS(impl->ssa_alloc);
   struct live_walk walk = {
      .live = ralloc_array(st->mem_ctx, BITSET_WORD, words),
   };

   nir_foreach_block(block, impl) {
      memset(walk.live, 0, words * sizeof(BITSET_WORD));
      walk.halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (defs[i]) {
            BITSET_SET(walk.live, i);
            walk.halves += def_halves(defs[i]);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         walk_src_cb(&nif->condition, &walk);

      st->block_out[block->index] = walk.halves;
      st->max_block_out = MAX2(st->max_block_out, walk.halves);
      unsigned peak = walk.halves;

      nir_foreach_instr_reverse(instr, block) {
         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, walk_src_cb, &walk);
         peak = MAX2(peak, walk.halves);

         nir_def *def = nir_instr_def(instr);
         if (def && BITSET_TEST(walk.live, def->index)) {
            BITSET_CLEAR(walk.live, def->index);
            walk.halves -= def_halves(def);
         }
      }

      st->block_peak[block->index] = peak;
      st->shader_peak = MAX2(st->shader_peak, peak);
   }

   ralloc_free(walk.live);
   ralloc_free(defs);
}

static nir_tex_instr *
find_best_anchor(const struct batch_state *st, const nir_tex_instr *cand,
                 nir_block *hoist_blk, unsigned *anchor_src_map)
{
   nir_tex_instr *best = NULL;
   unsigned best_map[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];

   util_dynarray_foreach(&st->anchors, nir_tex_instr *, ap) {
      nir_tex_instr *a = *ap;
      if (a == cand || _mesa_set_search(st->hoisted_tex, a))
         continue;
      nir_block *ab = a->instr.block;
      if (nir_block_is_unreachable(ab) || !nir_block_dominates(ab, hoist_blk))
         continue;
      unsigned tmp_map[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
      if (!txf_matches_anchor(cand, a, tmp_map))
         continue;

      /* Prefer the closest dominating anchor so its texel is hottest in L1 and
       * its coordinates are most likely already live. */
      if (!best || ab->dom_pre_index > best->instr.block->dom_pre_index) {
         best = a;
         memcpy(best_map, tmp_map, sizeof(best_map));
      }
   }

   if (best && anchor_src_map)
      memcpy(anchor_src_map, best_map, sizeof(best_map));
   return best;
}

struct chain_step {
   nir_if *nif;
   nir_block *body_blk;
   nir_block *other_blk;
   nir_block *mid_blk;
   struct bool_cond eff_cond;
   bool body_is_then;
   unsigned num_tex;
   nir_tex_instr *tex[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF];
   nir_tex_instr *anchor[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF];
   unsigned anchor_src_map[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                          [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
   unsigned tex_halves;
   unsigned body_peak;
};

static bool
match_guarded_if(const struct batch_state *st, nir_if *nif,
                 nir_block *hoist_blk, bool in_tight_outer_if,
                 struct chain_step *out)
{
   if (_mesa_set_search(st->created_guards, nif))
      return false;

   if (!nir_src_is_divergent(&nif->condition))
      return false;

   nir_block *tb = NULL, *eb = NULL;
   if (!cf_list_is_single_block(&nif->then_list, &tb) ||
       !cf_list_is_single_block(&nif->else_list, &eb))
      return false;

   if (nir_block_ends_in_jump(tb) || nir_block_ends_in_jump(eb))
      return false;

   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;
   nir_block *mid = nir_cf_node_as_block(next);

   const unsigned max_tex_per_if =
      st->allow_multi_self ? AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF : 1u;
   unsigned t_tex = 0, e_tex = 0;
   bool t_ok = true, e_ok = true;
   nir_tex_instr *t_arr[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF];
   nir_tex_instr *e_arr[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF];

   nir_foreach_instr(instr, tb) {
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (t_tex >= max_tex_per_if || !tex_is_safe_txf(tex)) {
            t_ok = false;
            break;
         }
         t_arr[t_tex++] = tex;
      } else if (!instr_is_pure_side_effect_free(instr)) {
         t_ok = false;
         break;
      }
   }

   nir_foreach_instr(instr, eb) {
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (e_tex >= max_tex_per_if || !tex_is_safe_txf(tex)) {
            e_ok = false;
            break;
         }
         e_arr[e_tex++] = tex;
      } else if (!instr_is_pure_side_effect_free(instr)) {
         e_ok = false;
         break;
      }
   }

   if (!t_ok || !e_ok || (t_tex == 0) == (e_tex == 0))
      return false;

   nir_block *body_blk = t_tex > 0 ? tb : eb;
   nir_block *other_blk = t_tex > 0 ? eb : tb;
   unsigned num_tex = t_tex > 0 ? t_tex : e_tex;
   nir_tex_instr **tex_arr = t_tex > 0 ? t_arr : e_arr;

   memset(out, 0, sizeof(*out));
   out->nif = nif;
   out->body_blk = body_blk;
   out->other_blk = other_blk;
   out->mid_blk = mid;
   out->body_is_then = t_tex > 0;
   out->eff_cond = out->body_is_then
                      ? normalize_cond(nif->condition.ssa)
                      : bool_cond_flip(normalize_cond(nif->condition.ssa));
   out->num_tex = num_tex;
   out->body_peak = MAX2(st->block_peak[tb->index], st->block_peak[eb->index]);

   bool has_anchored = false;
   for (unsigned i = 0; i < num_tex; ++i) {
      nir_tex_instr *anchor =
         find_best_anchor(st, tex_arr[i], hoist_blk, out->anchor_src_map[i]);
      if (anchor)
         has_anchored = true;
      out->tex[i] = tex_arr[i];
      out->anchor[i] = anchor;
      out->tex_halves += def_halves(&tex_arr[i]->def);
   }

   /* Require either a dominating unconditional anchor on at least one txf in
    * this step, or (on AGX3 where multi-txf/self-anchored bursts are enabled)
    * a tight outer divergent guard around the chain. */
   if (!has_anchored && !(in_tight_outer_if && st->allow_multi_self))
      return false;

   return true;
}

/* Verify that every self-anchored (anchor == NULL) txf in steps[0..len-1]
 * has a unique matching txf (same uniform descriptor, dim, format, flags) in
 * EVERY step r in [0..len-1]. When wrapped in `if (c_0 | ... | c_{len-1})`,
 * every active lane is then guaranteed to satisfy some c_r == true and thus
 * has a proven-in-bounds, L1-resident fallback coordinate for that descriptor. */
static bool
chunk_self_anchors_valid(const struct chain_step *steps, unsigned len,
                         bool *has_self_anchor_out)
{
   bool any_self = false;
   for (unsigned j = 0; j < len; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t) {
         if (steps[j].anchor[t])
            continue;
         any_self = true;
         const nir_tex_instr *cand = steps[j].tex[t];

         /* Ensure this step itself does not have two identical unanchored
          * descriptors (keeps 1-to-1 self-anchor grouping unambiguous). */
         for (unsigned t2 = t + 1; t2 < steps[j].num_tex; ++t2) {
            if (!steps[j].anchor[t2] &&
                txf_matches_anchor(steps[j].tex[t2], cand, NULL))
               return false;
         }

         for (unsigned r = 0; r < len; ++r) {
            if (r == j)
               continue;
            unsigned matches = 0;
            for (unsigned tr = 0; tr < steps[r].num_tex; ++tr) {
               if (!steps[r].anchor[tr] &&
                   txf_matches_anchor(steps[r].tex[tr], cand, NULL))
                  matches++;
            }
            if (matches != 1)
               return false;
         }
      }
   }

   if (has_self_anchor_out)
      *has_self_anchor_out = any_self;
   return true;
}

struct common_sfu_group {
   nir_alu_instr *alus[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS];
};

static bool
instr_in_dynarray(const struct util_dynarray *arr, const nir_instr *needle);

/* Find up to AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU unary scalar SFU instructions
 * whose source dominates `hoist_blk` and which appear identically in EVERY step
 * of steps[0..len-1] (excluding instructions already in `hoist_order` so we
 * never move a hoisted coord/cond dependency past its user). Hoisting one copy
 * into `if (c_0 | ... | c_{len-1})` is zero-speculation (every active lane
 * would have executed at least one step) and hides SFU latency behind the
 * batched texture burst. */
static unsigned
collect_common_sfu_for_chunk(nir_block *hoist_blk,
                             const struct chain_step *steps, unsigned len,
                             const struct util_dynarray *hoist_order,
                             struct common_sfu_group *out)
{
   if (len < 2 || len > AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS)
      return 0;

   unsigned count = 0;
   nir_foreach_instr(instr, steps[0].body_blk) {
      if (count >= AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;
      if (hoist_order && instr_in_dynarray(hoist_order, instr))
         continue;
      nir_alu_instr *a0 = nir_instr_as_alu(instr);
      if (!alu_is_hoistable_common_sfu(a0))
         continue;
      if (a0->src[0].src.ssa->bit_size != a0->def.bit_size)
         continue;
      if (!nir_block_dominates(nir_def_block(a0->src[0].src.ssa), hoist_blk))
         continue;

      /* Skip if already matched as a duplicate inside steps[0].body_blk. */
      bool dup = false;
      for (unsigned prev = 0; prev < count; ++prev) {
         if (unary_alus_match(out[prev].alus[0], a0)) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;

      struct common_sfu_group grp;
      memset(&grp, 0, sizeof(grp));
      grp.alus[0] = a0;

      bool all_matched = true;
      for (unsigned j = 1; j < len; ++j) {
         nir_alu_instr *found = NULL;
         nir_foreach_instr(ji, steps[j].body_blk) {
            if (ji->type != nir_instr_type_alu)
               continue;
            if (hoist_order && instr_in_dynarray(hoist_order, ji))
               continue;
            nir_alu_instr *aj = nir_instr_as_alu(ji);
            if (unary_alus_match(a0, aj)) {
               found = aj;
               break;
            }
         }
         if (!found) {
            all_matched = false;
            break;
         }
         grp.alus[j] = found;
      }

      if (all_matched)
         out[count++] = grp;
   }

   return count;
}

static bool
mid_block_is_side_effect_free(nir_block *mid)
{
   if (nir_block_ends_in_jump(mid))
      return false;
   nir_foreach_instr(instr, mid) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (!instr_is_pure_side_effect_free(instr))
         return false;
   }
   return true;
}

struct hoist_collect_ctx {
   nir_block *hoist_blk;
   const struct chain_step *steps;
   unsigned cur_step;
   struct set *visited;
   struct util_dynarray *order; /* nir_instr * in topological order */
   unsigned added;
   bool failed;
};

static bool
block_is_prior_mid(const struct hoist_collect_ctx *ctx, nir_block *blk)
{
   for (unsigned k = 0; k < ctx->cur_step; ++k) {
      if (ctx->steps[k].mid_blk == blk)
         return true;
   }
   return false;
}

static bool collect_def_deps(nir_def *def, bool allow_cur_body,
                             struct hoist_collect_ctx *ctx);

struct collect_src_arg {
   struct hoist_collect_ctx *ctx;
   bool allow_cur_body;
};

static bool
collect_src_cb(nir_src *src, void *state)
{
   struct collect_src_arg *arg = state;
   if (!collect_def_deps(src->ssa, arg->allow_cur_body, arg->ctx))
      return false;
   return true;
}

static bool
collect_def_deps(nir_def *def, bool allow_cur_body,
                 struct hoist_collect_ctx *ctx)
{
   if (ctx->failed)
      return false;

   nir_instr *instr = nir_def_instr(def);
   nir_block *blk = instr->block;

   /* Already dominates the hoist point: no movement needed. */
   if (nir_block_dominates(blk, ctx->hoist_blk))
      return true;

   if (_mesa_set_search(ctx->visited, instr))
      return true;

   const bool in_body = allow_cur_body && blk == ctx->steps[ctx->cur_step].body_blk;
   const bool in_mid = block_is_prior_mid(ctx, blk);
   if (!in_body && !in_mid) {
      ctx->failed = true;
      return false;
   }

   if (!instr_is_hoistable_pure(instr)) {
      ctx->failed = true;
      return false;
   }

   if (ctx->added >= AGX_BATCH_GUARDED_TXF_MAX_HOIST_ALU) {
      ctx->failed = true;
      return false;
   }
   ctx->added++;

   struct collect_src_arg arg = {
      .ctx = ctx,
      .allow_cur_body = in_body,
   };
   if (!nir_foreach_src(instr, collect_src_cb, &arg)) {
      ctx->failed = true;
      return false;
   }

   _mesa_set_add(ctx->visited, instr);
   util_dynarray_append(ctx->order, instr);
   return true;
}

/* Verify that step `cur_step` can be hoisted to `hoist_blk` without violating
 * SSA/data dependencies, and append any required condition/coord prep
 * instructions to `hoist_order`. */
static bool
collect_step_hoist_instrs(const struct chain_step *steps, unsigned cur_step,
                          nir_block *hoist_blk, struct set *hoist_set,
                          struct util_dynarray *hoist_order)
{
   struct hoist_collect_ctx ctx = {
      .hoist_blk = hoist_blk,
      .steps = steps,
      .cur_step = cur_step,
      .visited = hoist_set,
      .order = hoist_order,
      .added = 0,
      .failed = false,
   };

   /* Condition of if_j must be available at hoist_blk (for anchor bcsel and
    * optional outer guard). */
   if (!collect_def_deps(steps[cur_step].nif->condition.ssa, false, &ctx))
      return false;

   /* All sources of every txf in body_j must be available at hoist_blk. */
   for (unsigned t = 0; t < steps[cur_step].num_tex; ++t) {
      nir_tex_instr *tex = steps[cur_step].tex[t];
      for (unsigned s = 0; s < tex->num_srcs; ++s) {
         if (!collect_def_deps(tex->src[s].src.ssa, true, &ctx))
            return false;
      }
   }

   return !ctx.failed;
}

static bool
block_in_steps_range(const struct chain_step *steps, unsigned count,
                     nir_block *blk)
{
   for (unsigned i = 0; i < count; ++i) {
      if (blk == steps[i].body_blk || blk == steps[i].other_blk ||
          blk == steps[i].mid_blk)
         return true;
   }
   return false;
}

/* Check whether a pre-dominating def `d` becomes dead right at `hoist_blk`
 * once `hoisted_instrs` (all hoisted prep + txf instructions of steps[0..m-1])
 * move into `hoist_blk`. */
static bool
pre_def_freed_by_batch(nir_def *d, nir_block *hoist_blk,
                       const struct chain_step *steps, unsigned m,
                       const struct set *hoisted_instrs)
{
   if (def_halves(d) == 0)
      return false;
   if (!nir_block_dominates(nir_def_block(d), hoist_blk))
      return false;

   /* If still live after the batch's last merge block, it is not freed. */
   nir_block *last_mid = steps[m - 1].mid_blk;
   if (u_sparse_bitset_test(&last_mid->live_out, d->index))
      return false;

   /* Must actually be live out of hoist_blk (otherwise it wasn't counted in
    * block_out[hoist_blk] to begin with). */
   if (!u_sparse_bitset_test(&hoist_blk->live_out, d->index))
      return false;

   /* Every use inside the batch [steps[0..m-1]] must belong to hoisted_instrs
    * (not to post-txf body ALU, conditions kept on ifs, or merge phis), and no
    * use outside the batch may remain after hoist_blk. */
   nir_foreach_use_including_if(use, d) {
      if (nir_src_is_if(use)) {
         nir_if *uif = nir_src_use_if(use);
         nir_block *pred = nir_cf_node_as_block(nir_cf_node_prev(&uif->cf_node));
         if (pred == hoist_blk || !nir_block_dominates(pred, hoist_blk))
            return false;
         continue;
      }
      nir_instr *ui = nir_src_use_instr(use);
      if (_mesa_set_search(hoisted_instrs, ui))
         continue;
      if (block_in_steps_range(steps, m, ui->block))
         return false;
      /* Uses strictly before or inside hoist_blk are fine. */
      if (!nir_block_dominates(ui->block, hoist_blk))
         return false;
   }

   return true;
}

struct freed_scan_ctx {
   nir_block *hoist_blk;
   const struct chain_step *steps;
   unsigned m;
   const struct set *hoisted_instrs;
   struct set *checked;
   unsigned freed_halves;
};

static bool
scan_freed_src_cb(nir_src *src, void *state)
{
   struct freed_scan_ctx *ctx = state;
   nir_def *d = src->ssa;
   if (_mesa_set_search(ctx->checked, d))
      return true;
   _mesa_set_add(ctx->checked, d);

   if (pre_def_freed_by_batch(d, ctx->hoist_blk, ctx->steps, ctx->m,
                              ctx->hoisted_instrs))
      ctx->freed_halves += def_halves(d);
   return true;
}

/* Estimate whether hoisting steps[0..m-1] (plus optional extra_sfu_halves for
 * common hoisted SFUs) into hoist_blk stays within the shader's register
 * pressure budget without pushing into a lower occupancy tier or causing
 * spills. */
static bool
batch_fits_pressure_budget(const struct batch_state *st, nir_block *hoist_blk,
                           const struct chain_step *steps, unsigned m,
                           const struct util_dynarray *hoist_order,
                           unsigned extra_sfu_halves)
{
   void *tmp = ralloc_context(NULL);
   struct set *hoisted_instrs = _mesa_pointer_set_create(tmp);
   struct set *checked_defs = _mesa_pointer_set_create(tmp);

   util_dynarray_foreach(hoist_order, nir_instr *, ip) {
      _mesa_set_add(hoisted_instrs, *ip);
   }
   for (unsigned j = 0; j < m; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t)
         _mesa_set_add(hoisted_instrs, &steps[j].tex[t]->instr);
   }

   struct freed_scan_ctx fctx = {
      .hoist_blk = hoist_blk,
      .steps = steps,
      .m = m,
      .hoisted_instrs = hoisted_instrs,
      .checked = checked_defs,
      .freed_halves = 0,
   };

   util_dynarray_foreach(hoist_order, nir_instr *, ip) {
      nir_foreach_src(*ip, scan_freed_src_cb, &fctx);
   }
   for (unsigned j = 0; j < m; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t)
         nir_foreach_src(&steps[j].tex[t]->instr, scan_freed_src_cb, &fctx);
   }

   /* Account for hoisted prep defs in hoist_order that survive past the
    * batched txfs (step conditions, post-txf body ALU, phis, or later blocks),
    * self-anchor fallback + fold-peak body-computed coordinates, and anchor
    * varying scalar channels not already live at hoist_blk. Resolving vecN
    * channels matches build_scalar_clean_bcsel(). */
   unsigned extra_fixed = 0;
   unsigned self_fold_coord_halves = 0;
   struct set *counted_surviving = _mesa_pointer_set_create(tmp);
   struct set *counted_self_coords = _mesa_pointer_set_create(tmp);
   struct set *counted_anchor_defs = _mesa_pointer_set_create(tmp);

   util_dynarray_foreach(hoist_order, nir_instr *, ip) {
      nir_instr *hi = *ip;
      nir_def *d = nir_instr_def(hi);
      if (!d || def_halves(d) == 0 || _mesa_set_search(counted_surviving, d))
         continue;
      bool survives = false;
      nir_foreach_use_including_if(use, d) {
         if (nir_src_is_if(use) ||
             !_mesa_set_search(hoisted_instrs, nir_src_use_instr(use))) {
            survives = true;
            break;
         }
      }
      if (survives) {
         _mesa_set_add(counted_surviving, d);
         extra_fixed += def_halves(d);
      }
   }

   for (unsigned j = 0; j < m; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t) {
         const nir_tex_instr *cand = steps[j].tex[t];
         const nir_tex_instr *anch = steps[j].anchor[t];
         const int b2_idx = nir_tex_instr_src_index(cand, nir_tex_src_backend2);
         const bool has_runtime_b2 =
            b2_idx >= 0 && nir_def_instr(cand->src[b2_idx].src.ssa)->type !=
                              nir_instr_type_load_const;
         if (!anch) {
            /* Charge body-computed varying coords that must all be live
             * simultaneously at the self-anchor fold before txfs retire. */
            for (unsigned s = 0; s < cand->num_srcs; ++s) {
               if (!tex_src_can_vary(cand, cand->src[s].src_type,
                                     has_runtime_b2))
                  continue;
               nir_def *ds = cand->src[s].src.ssa;
               for (unsigned c = 0; c < ds->num_components; ++c) {
                  nir_scalar sc = nir_scalar_resolved(ds, c);
                  if (def_is_zero_cost_scalar(sc.def) ||
                      u_sparse_bitset_test(&hoist_blk->live_out,
                                           sc.def->index) ||
                      _mesa_set_search(counted_surviving, sc.def) ||
                      _mesa_set_search(counted_self_coords, sc.def))
                     continue;
                  _mesa_set_add(counted_self_coords, sc.def);
                  self_fold_coord_halves += DIV_ROUND_UP(sc.def->bit_size, 16);
               }
            }

            /* Self-anchored fallback selects among already-hoisted step coords,
             * holding one fallback register per varying scalar component across
             * the burst (counted once on j == 0). */
            if (j == 0) {
               for (unsigned s = 0; s < cand->num_srcs; ++s) {
                  if (!tex_src_can_vary(cand, cand->src[s].src_type,
                                        has_runtime_b2))
                     continue;
                  nir_def *d0 = cand->src[s].src.ssa;
                  unsigned varying_comps = 0;
                  for (unsigned c = 0; c < d0->num_components; ++c) {
                     nir_scalar s0 = nir_scalar_resolved(d0, c);
                     bool differs = false;
                     for (unsigned r = 1; r < m && !differs; ++r) {
                        for (unsigned tr = 0; tr < steps[r].num_tex; ++tr) {
                           if (steps[r].anchor[tr])
                              continue;
                           unsigned map_r[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
                           if (!txf_matches_anchor(steps[r].tex[tr], cand,
                                                   map_r))
                              continue;
                           for (unsigned sr = 0;
                                sr < steps[r].tex[tr]->num_srcs; ++sr) {
                              if (map_r[sr] != s)
                                 continue;
                              nir_scalar sc = nir_scalar_resolved(
                                 steps[r].tex[tr]->src[sr].src.ssa, c);
                              if (!nir_scalar_equal(s0, sc) &&
                                  !scalar_const_equal(s0, sc))
                                 differs = true;
                              break;
                           }
                           break;
                        }
                     }
                     if (differs)
                        varying_comps++;
                  }
                  extra_fixed += varying_comps * DIV_ROUND_UP(d0->bit_size, 16);
               }
            }
            continue;
         }
         for (unsigned s = 0; s < cand->num_srcs; ++s) {
            if (!tex_src_can_vary(cand, cand->src[s].src_type, has_runtime_b2))
               continue;
            nir_def *cd = cand->src[s].src.ssa;
            nir_def *ad = anch->src[steps[j].anchor_src_map[t][s]].src.ssa;
            if (defs_same_or_equal_const(cd, ad))
               continue;
            if (ad->num_components == 1) {
               if (!def_is_zero_cost_scalar(ad) &&
                   !u_sparse_bitset_test(&hoist_blk->live_out, ad->index) &&
                   !_mesa_set_search(counted_anchor_defs, ad)) {
                  _mesa_set_add(counted_anchor_defs, ad);
                  extra_fixed += DIV_ROUND_UP(ad->bit_size, 16);
               }
            } else {
               for (unsigned c = 0; c < ad->num_components; ++c) {
                  nir_scalar sc = nir_scalar_resolved(cd, c);
                  nir_scalar sa = nir_scalar_resolved(ad, c);
                  if (nir_scalar_equal(sc, sa) || scalar_const_equal(sc, sa) ||
                      def_is_zero_cost_scalar(sa.def))
                     continue;
                  if (!u_sparse_bitset_test(&hoist_blk->live_out,
                                            sa.def->index) &&
                      !_mesa_set_search(counted_anchor_defs, sa.def)) {
                     _mesa_set_add(counted_anchor_defs, sa.def);
                     extra_fixed += DIV_ROUND_UP(sa.def->bit_size, 16);
                  }
               }
            }
         }
      }
   }

   unsigned total_tex_halves = 0;
   for (unsigned j = 0; j < m; ++j)
      total_tex_halves += steps[j].tex_halves;

   const unsigned base_live = st->block_out[hoist_blk->index];
   const unsigned peak_budget =
      MAX2(st->shader_peak, AGX_BATCH_GUARDED_TXF_SMALL_PEAK_FLOOR);
   /* Shaders already above the 104-half top occupancy tier sit close to
    * narrower 8-16 half register cliffs; bound cross-block live-out growth
    * above max_block_out so hoisting does not push RA down an occupancy tier. */
   const unsigned budget =
      st->max_block_out > AGX_BATCH_GUARDED_TXF_SMALL_PEAK_FLOOR
         ? MIN2(peak_budget,
                st->max_block_out + AGX_BATCH_GUARDED_TXF_HIGH_REG_SLACK)
         : peak_budget;

   /* Peak at the self-anchor fold (before txfs retire) when body-computed
    * coordinates from all m steps are live simultaneously. */
   const unsigned fold_peak_live =
      base_live + self_fold_coord_halves + extra_fixed;

   /* Peak right after issuing all m hoisted txfs at the end of hoist_blk. */
   unsigned after_hoist_live =
      base_live + total_tex_halves + extra_fixed + extra_sfu_halves;
   if (after_hoist_live > fctx.freed_halves)
      after_hoist_live -= fctx.freed_halves;
   else
      after_hoist_live = 0;

   bool fits = (self_fold_coord_halves == 0 || fold_peak_live <= budget) &&
               after_hoist_live <= budget;

   /* Peak while executing each body_j with the remaining later txfs and any
    * surviving hoisted prep defs from later steps still live. */
   if (fits) {
      unsigned remaining_tex = total_tex_halves;
      for (unsigned j = 0; j < m; ++j) {
         remaining_tex -= steps[j].tex_halves;
         unsigned surviving_later = 0;
         util_dynarray_foreach(hoist_order, nir_instr *, ip) {
            nir_instr *hi = *ip;
            nir_def *d = nir_instr_def(hi);
            if (!d || d->bit_size == 1 || !_mesa_set_search(counted_surviving, d))
               continue;
            bool from_later = false;
            for (unsigned k = j; k < m; ++k) {
               if ((k > j && hi->block == steps[k].body_blk) ||
                   hi->block == steps[k].mid_blk) {
                  from_later = true;
                  break;
               }
            }
            if (from_later)
               surviving_later += def_halves(d);
         }
         /* Approximate freed portion proportional to remaining steps. */
         const unsigned freed_remaining =
            (fctx.freed_halves * (m - 1 - j)) / m;
         unsigned body_live = steps[j].body_peak + remaining_tex +
                              surviving_later + extra_sfu_halves;
         if (body_live > freed_remaining)
            body_live -= freed_remaining;
         else
            body_live = 0;
         if (body_live > budget) {
            fits = false;
            break;
         }
      }
   }

   ralloc_free(tmp);
   return fits;
}

/* Check whether an anchored txf in a guarded burst can safely share the
 * already-materialized safe varying sources of sibling self-anchored group `g`
 * (avoiding duplicate bcsel + coord staging when both textures sample the same
 * tap coordinates). Every step r in [0..m-1] must prove that group `g`'s
 * varying source tuple is in-bounds for `anch`'s descriptor whenever c_r is
 * true (either it matches `anch`'s dominating unconditional source tuple, or
 * step r itself issues a matching txf on `anch`'s descriptor at that exact
 * tuple). */
static bool
anchored_tex_can_share_self_group(
   const struct chain_step *steps, unsigned m, unsigned cur_j, unsigned cur_t,
   unsigned g,
   nir_def *const orig_srcs[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                           [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                           [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS],
   const unsigned self_match_idx[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                                [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF],
   const unsigned self_src_map[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                              [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                              [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS],
   nir_def *const self_fallback[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                               [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS],
   int *tex_to_ref_src_out)
{
   const nir_tex_instr *tex = steps[cur_j].tex[cur_t];
   const nir_tex_instr *anch = steps[cur_j].anchor[cur_t];
   const nir_tex_instr *ref = steps[0].tex[g];
   const unsigned self_j_t = self_match_idx[cur_j][g];

   const int b2_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   const bool has_runtime_b2 =
      b2_idx >= 0 &&
      nir_def_instr(tex->src[b2_idx].src.ssa)->type != nir_instr_type_load_const;

   bool any_varying = false;
   for (unsigned s = 0; s < tex->num_srcs; ++s) {
      tex_to_ref_src_out[s] = -1;
      if (!tex_src_can_vary(tex, tex->src[s].src_type, has_runtime_b2))
         continue;
      const nir_def *orig_s = orig_srcs[cur_j][cur_t][s];
      const nir_def *anch_s =
         anch->src[steps[cur_j].anchor_src_map[cur_t][s]].src.ssa;
      if (defs_same_or_equal_const(orig_s, anch_s))
         continue;

      any_varying = true;
      int mapped = -1;
      for (unsigned s_ref = 0; s_ref < ref->num_srcs; ++s_ref) {
         if (!self_fallback[g][s_ref])
            continue;
         if (ref->src[s_ref].src_type != tex->src[s].src_type)
            continue;
         unsigned s_self_j = self_src_map[cur_j][g][s_ref];
         if (defs_same_or_equal_const(orig_s, orig_srcs[cur_j][self_j_t][s_self_j])) {
            mapped = (int)s_ref;
            break;
         }
      }
      if (mapped < 0)
         return false;
      tex_to_ref_src_out[s] = mapped;
   }

   if (!any_varying)
      return false;

   /* Verify that for every step r in [0..m-1], the mapped tuple of group g's
    * pristine original sources in step r is simultaneously in-bounds for
    * `anch`'s descriptor. */
   for (unsigned r = 0; r < m; ++r) {
      const unsigned self_r_t = self_match_idx[r][g];

      /* Case 1: every mapped source in step r equals `anch`'s dominating src. */
      bool all_match_anchor = true;
      for (unsigned s = 0; s < tex->num_srcs; ++s) {
         if (tex_to_ref_src_out[s] < 0)
            continue;
         unsigned s_self_r = self_src_map[r][g][tex_to_ref_src_out[s]];
         const nir_def *anch_s =
            anch->src[steps[cur_j].anchor_src_map[cur_t][s]].src.ssa;
         if (!defs_same_or_equal_const(orig_srcs[r][self_r_t][s_self_r],
                                       anch_s)) {
            all_match_anchor = false;
            break;
         }
      }
      if (all_match_anchor)
         continue;

      /* Case 2: step r itself issues a txf matching `anch` at that exact tuple. */
      bool found_step_match = false;
      for (unsigned tr = 0; tr < steps[r].num_tex; ++tr) {
         const nir_tex_instr *tex_r = steps[r].tex[tr];
         unsigned map_r[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
         if (!txf_matches_anchor(tex_r, anch, map_r))
            continue;

         bool tuple_ok = true;
         for (unsigned s = 0; s < tex->num_srcs; ++s) {
            if (!tex_src_can_vary(tex, tex->src[s].src_type, has_runtime_b2))
               continue;
            unsigned anch_idx = steps[cur_j].anchor_src_map[cur_t][s];
            const nir_def *expected_src;
            if (tex_to_ref_src_out[s] >= 0) {
               unsigned s_self_r = self_src_map[r][g][tex_to_ref_src_out[s]];
               expected_src = orig_srcs[r][self_r_t][s_self_r];
            } else {
               /* Unmapped varying source stays at orig_srcs[cur_j][cur_t][s]
                * (equal to anchor's source); require tex_r to use the exact
                * same source so the full (coord, lod, ...) tuple is proven
                * simultaneously in-bounds. */
               expected_src = orig_srcs[cur_j][cur_t][s];
            }

            bool src_ok = false;
            for (unsigned sr = 0; sr < tex_r->num_srcs; ++sr) {
               if (map_r[sr] == anch_idx) {
                  src_ok = defs_same_or_equal_const(orig_srcs[r][tr][sr],
                                                    expected_src);
                  break;
               }
            }
            if (!src_ok) {
               tuple_ok = false;
               break;
            }
         }
         if (tuple_ok) {
            found_step_match = true;
            break;
         }
      }
      if (!found_step_match)
         return false;
   }

   return true;
}

static bool
block_inside_cf_node(nir_block *blk, const nir_cf_node *target)
{
   for (nir_cf_node *n = &blk->cf_node; n != NULL; n = n->parent) {
      if (n == target)
         return true;
   }
   return false;
}

struct wrap_phi_info {
   nir_phi_instr *phi;
   nir_def *init_val;
};

/* Check whether steps[0..m-1] can be moved inside `guard_if = if (c_0 | ... |
 * c_{m-1})` right after the hoisted txfs/SFUs. Wrapping the entire chunk avoids
 * undef-initialized txf/SFU merge phis (and their `else` mov_imm #0 copies) and
 * skips all m inner step ifs on all-false lanes. Checked while dominance
 * metadata is pristine. */
static bool
chunk_collect_wrap_phis(nir_block *hoist_blk, const struct chain_step *steps,
                        unsigned m, const struct util_dynarray *hoist_order,
                        struct util_dynarray *esc_out)
{
   void *tmp = ralloc_context(NULL);
   struct util_dynarray resolved;
   util_dynarray_init(&resolved, tmp);

   for (unsigned j = 0; j < m; ++j) {
      if (!exec_list_is_empty(&steps[j].other_blk->instr_list))
         goto fail;

      if (j + 1 < m) {
         nir_foreach_instr(instr, steps[j].mid_blk) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (!instr_in_dynarray(hoist_order, instr))
               goto fail;
         }
      }

      nir_foreach_phi(phi, steps[j].mid_blk) {
         if (phi->def.num_components != 1)
            goto fail;

         nir_def *src_other = NULL;
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->pred == steps[j].other_blk) {
               src_other = psrc->src.ssa;
               break;
            }
         }
         if (!src_other)
            goto fail;

         /* Resolve all-false init value across earlier phis in this chunk. */
         nir_def *init = src_other;
         util_dynarray_foreach(&resolved, struct wrap_phi_info, rp) {
            if (&rp->phi->def == src_other) {
               init = rp->init_val;
               break;
            }
         }

         nir_instr *init_instr = nir_def_instr(init);
         if (!nir_block_dominates(init_instr->block, hoist_blk) &&
             !instr_in_dynarray(hoist_order, init_instr))
            goto fail;

         struct wrap_phi_info info = {.phi = phi, .init_val = init};
         util_dynarray_append(&resolved, info);

         /* Record any phi that has a use outside the extracted slice
          * [steps[0].nif .. steps[m-1].mid_blk phis]. */
         bool escapes = false;
         nir_foreach_use_including_if(use, &phi->def) {
            if (nir_src_is_if(use)) {
               escapes = true;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block == steps[m - 1].mid_blk) {
               if (ui->type != nir_instr_type_phi) {
                  escapes = true;
                  break;
               }
            } else if (!block_in_steps_range(steps, m, ui->block)) {
               escapes = true;
               break;
            }
         }
         if (escapes)
            util_dynarray_append(esc_out, info);
      }
   }

   ralloc_free(tmp);
   return true;

fail:
   ralloc_free(tmp);
   util_dynarray_clear(esc_out);
   return false;
}

static nir_if *
apply_batch(struct batch_state *st, nir_block *hoist_blk,
            const struct chain_step *steps, unsigned m,
            const struct util_dynarray *hoist_order, bool wrap_in_guard,
            bool wrap_steps_in_guard, const struct util_dynarray *wrap_esc_phis,
            const struct common_sfu_group *common_sfus, unsigned num_common_sfus,
            nir_def **eff_conds_out)
{
   nir_shader *shader = st->shader;
   /* 1. Move pure condition/coord prep instructions to end of hoist_blk,
    *    dropping conditional no-wrap flags. */
   nir_cursor hoist_cur = nir_after_block(hoist_blk);
   util_dynarray_foreach(hoist_order, nir_instr *, ip) {
      nir_instr *instr = *ip;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         alu->no_signed_wrap = false;
         alu->no_unsigned_wrap = false;
      }
      nir_instr_move(hoist_cur, instr);
   }

   nir_builder b = nir_builder_at(nir_after_block(hoist_blk));

   /* Materialize effective boolean condition for each step directly from the
    * live nif->condition source (in case an earlier flattened chunk rewrote a
    * condition phi). */
   assert(m >= 2);
   nir_def *eff_conds[AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS] = {NULL};
   for (unsigned j = 0; j < m; ++j) {
      struct bool_cond eff = normalize_cond(steps[j].nif->condition.ssa);
      if (!steps[j].body_is_then)
         eff = bool_cond_flip(eff);
      eff_conds[j] = eff.inv ? nir_inot(&b, eff.def) : eff.def;
      if (eff_conds_out)
         eff_conds_out[j] = eff_conds[j];
   }

   nir_if *guard_if = NULL;
   if (wrap_in_guard) {
      nir_def *any = eff_conds[0];
      for (unsigned j = 1; j < m; ++j) {
         if (eff_conds[j] != any)
            any = nir_ior(&b, any, eff_conds[j]);
      }
      guard_if = nir_push_if(&b, any);
   }

   /* Snapshot original txf sources before any rewrite so self-anchor fallbacks
    * and cross-descriptor coordinate sharing always see pristine inputs. */
   assert(m <= AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS);
   nir_def *orig_srcs[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                     [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                     [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
   memset(orig_srcs, 0, sizeof(orig_srcs));
   for (unsigned j = 0; j < m; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t) {
         const nir_tex_instr *tex = steps[j].tex[t];
         for (unsigned s = 0; s < tex->num_srcs; ++s)
            orig_srcs[j][t][s] = tex->src[s].src.ssa;
      }
   }

   /* Pre-build guaranteed-in-bounds fallback sources for self-anchored txf
    * groups inside `if (c_0 | ... | c_{m-1})`. Because every active lane has
    * at least one step r with c_r == true and every step executes a matching
    * txf, folding `bcsel(c_r, src_r, fallback)` from r = m-2 down to 0 picks
    * a coordinate already fetched by that lane in this exact burst. */
   nir_def *self_fallback[AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                         [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
   nir_def *self_safe[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                     [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                     [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
   unsigned self_match_idx[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                          [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF];
   unsigned self_src_map[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS]
                        [AGX_BATCH_GUARDED_TXF_MAX_TEX_PER_IF]
                        [AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
   memset(self_fallback, 0, sizeof(self_fallback));
   memset(self_safe, 0, sizeof(self_safe));
   memset(self_match_idx, 0, sizeof(self_match_idx));
   memset(self_src_map, 0, sizeof(self_src_map));

   for (unsigned t0 = 0; t0 < steps[0].num_tex; ++t0) {
      if (steps[0].anchor[t0])
         continue;
      assert(wrap_in_guard);
      nir_tex_instr *ref = steps[0].tex[t0];
      self_match_idx[0][t0] = t0;
      for (unsigned s = 0; s < ref->num_srcs; ++s)
         self_src_map[0][t0][s] = s;

      for (unsigned r = 1; r < m; ++r) {
         bool matched = false;
         for (unsigned tr = 0; tr < steps[r].num_tex; ++tr) {
            if (steps[r].anchor[tr])
               continue;
            unsigned map_r[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
            if (txf_matches_anchor(steps[r].tex[tr], ref, map_r)) {
               self_match_idx[r][t0] = tr;
               /* Invert map_r (tr_src -> ref_src) into ref_src -> tr_src. */
               for (unsigned s = 0; s < steps[r].tex[tr]->num_srcs; ++s)
                  self_src_map[r][t0][map_r[s]] = s;
               matched = true;
               break;
            }
         }
         if (!matched)
            UNREACHABLE("self-anchor mismatch");
      }

      const int b2_idx = nir_tex_instr_src_index(ref, nir_tex_src_backend2);
      const bool has_runtime_b2 =
         b2_idx >= 0 && nir_def_instr(ref->src[b2_idx].src.ssa)->type !=
                           nir_instr_type_load_const;

      for (unsigned s = 0; s < ref->num_srcs; ++s) {
         if (!tex_src_can_vary(ref, ref->src[s].src_type, has_runtime_b2))
            continue;
         nir_def *fb =
            orig_srcs[m - 1][self_match_idx[m - 1][t0]]
                     [self_src_map[m - 1][t0][s]];
         for (unsigned r = m - 1; r-- > 0;) {
            nir_def *sr =
               orig_srcs[r][self_match_idx[r][t0]][self_src_map[r][t0][s]];
            fb = build_scalar_clean_bcsel(&b, eff_conds[r], sr, fb);
         }
         self_fallback[t0][s] = fb;
      }
   }

   /* 2. Emit anchor-guarded (or self-anchored fallback) bcsels and move each
    *    txf back-to-back. */
   nir_tex_instr *moved_tex[AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX];
   unsigned total_moved = 0;

   for (unsigned j = 0; j < m; ++j) {
      /* Materialize safe sources for step j's self-anchored groups once so
       * any sibling anchored txf sampling the same tap tuple shares them. */
      for (unsigned g = 0; g < steps[0].num_tex; ++g) {
         if (steps[0].anchor[g])
            continue;
         const nir_tex_instr *ref = steps[0].tex[g];
         const unsigned self_j_t = self_match_idx[j][g];
         for (unsigned s_ref = 0; s_ref < ref->num_srcs; ++s_ref) {
            nir_def *fb = self_fallback[g][s_ref];
            if (!fb)
               continue;
            unsigned s_cur = self_src_map[j][g][s_ref];
            nir_def *orig_src = orig_srcs[j][self_j_t][s_cur];
            if (j == 0) {
               /* For j == 0, `c_0 ? orig_0 : (c_0 ? orig_0 : ...)` == `fb`. */
               self_safe[j][g][s_ref] = fb;
            } else if (m == 2) {
               /* Inside `if (c_0 | c_1)`, `!c_1` implies `c_0`. */
               nir_def *s0 = orig_srcs[0][g][s_ref];
               self_safe[j][g][s_ref] =
                  build_scalar_clean_bcsel(&b, eff_conds[j], orig_src, s0);
            } else {
               self_safe[j][g][s_ref] =
                  build_scalar_clean_bcsel(&b, eff_conds[j], orig_src, fb);
            }
         }
      }

      for (unsigned t = 0; t < steps[j].num_tex; ++t) {
         nir_tex_instr *tex = steps[j].tex[t];
         const nir_tex_instr *anch = steps[j].anchor[t];
         const int b2_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
         const bool has_runtime_b2 =
            b2_idx >= 0 && nir_def_instr(tex->src[b2_idx].src.ssa)->type !=
                              nir_instr_type_load_const;

         if (anch) {
            /* If this guarded burst also contains a self-anchored group whose
             * varying tuple is proven in-bounds for `anch` across every step,
             * share its already-selected safe source to avoid duplicate bcsels
             * and coordinate staging. */
            int share_g = -1;
            int share_map[AGX_BATCH_GUARDED_TXF_MAX_TEX_SRCS];
            if (wrap_in_guard) {
               for (unsigned g = 0; g < steps[0].num_tex; ++g) {
                  if (steps[0].anchor[g])
                     continue;
                  if (anchored_tex_can_share_self_group(
                         steps, m, j, t, g, orig_srcs, self_match_idx,
                         self_src_map, self_fallback, share_map)) {
                     share_g = (int)g;
                     break;
                  }
               }
            }

            for (unsigned s = 0; s < tex->num_srcs; ++s) {
               if (!tex_src_can_vary(tex, tex->src[s].src_type, has_runtime_b2))
                  continue;
               nir_def *orig_src = tex->src[s].src.ssa;
               nir_def *anch_src =
                  anch->src[steps[j].anchor_src_map[t][s]].src.ssa;
               if (defs_same_or_equal_const(orig_src, anch_src))
                  continue;

               nir_def *safe =
                  (share_g >= 0 && share_map[s] >= 0)
                     ? self_safe[j][share_g][share_map[s]]
                     : build_scalar_clean_bcsel(&b, eff_conds[j], orig_src,
                                                anch_src);
               nir_src_rewrite(&tex->src[s].src, safe);
            }
         } else {
            /* Locate this self-anchored txf's group index in steps[0]. */
            unsigned g = 0;
            bool found_g = false;
            for (unsigned t0 = 0; t0 < steps[0].num_tex; ++t0) {
               if (!steps[0].anchor[t0] && self_match_idx[j][t0] == t) {
                  g = t0;
                  found_g = true;
                  break;
               }
            }
            if (!found_g)
               UNREACHABLE("self-anchor group missing");
            const nir_tex_instr *ref = steps[0].tex[g];
            for (unsigned s_ref = 0; s_ref < ref->num_srcs; ++s_ref) {
               if (!self_safe[j][g][s_ref])
                  continue;
               unsigned s_cur = self_src_map[j][g][s_ref];
               nir_src_rewrite(&tex->src[s_cur].src, self_safe[j][g][s_ref]);
            }
         }

         nir_instr_move(b.cursor, &tex->instr);
         b.cursor = nir_after_instr(&tex->instr);
         _mesa_set_add(st->hoisted_tex, tex);
         assert(total_moved < ARRAY_SIZE(moved_tex));
         moved_tex[total_moved++] = tex;
      }
   }

   /* Hoist common unary scalar SFUs inside guard_if right after the txfs so
    * SFU latency overlaps with the in-flight texture burst. */
   nir_alu_instr *moved_sfus[AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU];
   unsigned nr_moved_sfus = 0;
   if (wrap_in_guard && common_sfus && num_common_sfus > 0) {
      for (unsigned si = 0; si < num_common_sfus; ++si) {
         nir_alu_instr *s0 = common_sfus[si].alus[0];
         s0->no_signed_wrap = false;
         s0->no_unsigned_wrap = false;
         nir_instr_move(b.cursor, &s0->instr);
         b.cursor = nir_after_instr(&s0->instr);
         moved_sfus[nr_moved_sfus++] = s0;
      }
   }

   if (wrap_in_guard) {
      nir_pop_if(&b, guard_if);

      if (wrap_steps_in_guard) {
         /* Rewrite duplicate common SFUs directly to s0 (which dominates all
          * steps[0..m-1] once extracted inside guard_if->then_list), then move
          * [steps[0].nif .. steps[m-1].mid_blk phis] into guard_if->then_list
          * and merge only the escaping step phis using their true pre-chunk
          * all-false init values (zero undef mov_imm #0 instructions). */
         for (unsigned si = 0; si < nr_moved_sfus; ++si) {
            nir_alu_instr *s0 = moved_sfus[si];
            for (unsigned j = 1; j < m; ++j) {
               nir_alu_instr *sj = common_sfus[si].alus[j];
               nir_def_rewrite_uses(&sj->def, &s0->def);
               nir_instr_remove(&sj->instr);
            }
         }

         nir_cf_list chain;
         nir_cf_extract(&chain, nir_before_cf_node(&steps[0].nif->cf_node),
                        nir_after_phis(steps[m - 1].mid_blk));
         nir_cf_reinsert(&chain, nir_after_cf_list(&guard_if->then_list));

         nir_block *outer_then_last = nir_if_last_then_block(guard_if);
         nir_block *outer_else = nir_if_first_else_block(guard_if);
         nir_block *outer_merge =
            nir_cf_node_as_block(nir_cf_node_next(&guard_if->cf_node));

         if (wrap_esc_phis) {
            util_dynarray_foreach(wrap_esc_phis, struct wrap_phi_info, ep) {
               nir_phi_instr *old_phi = ep->phi;
               nir_phi_instr *new_phi = nir_phi_instr_create(shader);
               nir_def_init(&new_phi->instr, &new_phi->def,
                            old_phi->def.num_components, old_phi->def.bit_size);
               nir_phi_instr_add_src(new_phi, outer_then_last, &old_phi->def);
               nir_phi_instr_add_src(new_phi, outer_else, ep->init_val);
               nir_instr_insert(nir_before_block(outer_merge), &new_phi->instr);

               nir_foreach_use_including_if_safe(use, &old_phi->def) {
                  if (!nir_src_is_if(use) &&
                      nir_src_use_instr(use) == &new_phi->instr)
                     continue;
                  nir_block *ub = nir_src_get_block(use);
                  if (block_inside_cf_node(ub, &guard_if->cf_node))
                     continue;
                  nir_src_rewrite(use, &new_phi->def);
               }
            }
         }
         return guard_if;
      }

      /* Wire hoisted txf defs through scalar phis (else arm takes undef; lanes
       * with !any never execute any step's body). Keep all phis scalar and at
       * the top of the merge block before any nir_vec reconstruction, since
       * this pass runs after nir_lower_all_phis_to_scalar(). */
      nir_block *then_blk = nir_if_last_then_block(guard_if);
      nir_block *else_blk = nir_if_last_else_block(guard_if);
      nir_builder tb = nir_builder_at(nir_after_block(then_blk));
      nir_builder eb = nir_builder_at(nir_after_block(else_blk));

      nir_component_mask_t read_masks[AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX];
      nir_phi_instr *phis[AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX]
                         [NIR_MAX_VEC_COMPONENTS];
      memset(phis, 0, sizeof(phis));

      /* 1. Create all scalar phis (inserted at top of merge_blk after adding
       *    sources so NIR use lists stay consistent). */
      nir_block *merge_blk = nir_cursor_current_block(b.cursor);
      for (unsigned i = 0; i < total_moved; ++i) {
         nir_tex_instr *tex = moved_tex[i];
         const unsigned nc = tex->def.num_components;
         const unsigned bs = tex->def.bit_size;
         read_masks[i] =
            nc == 1 ? 1u : nir_def_components_read(&tex->def);
         for (unsigned c = 0; c < nc; ++c) {
            if (!(read_masks[i] & BITFIELD_BIT(c)))
               continue;
            nir_phi_instr *phi = nir_phi_instr_create(shader);
            nir_def_init(&phi->instr, &phi->def, 1, bs);
            phis[i][c] = phi;
         }
      }

      /* 2. Rewrite original uses to either the scalar phi (1-comp) or a
       *    reconstructed vec (multi-comp), then emit channel extractions inside
       *    then_blk, populate phi sources, and insert phis at top of merge_blk. */
      for (unsigned i = 0; i < total_moved; ++i) {
         nir_tex_instr *tex = moved_tex[i];
         const unsigned nc = tex->def.num_components;
         const unsigned bs = tex->def.bit_size;
         if (nc == 1) {
            nir_phi_instr *phi = phis[i][0];
            if (!phi)
               continue;
            nir_def_rewrite_uses(&tex->def, &phi->def);
            nir_phi_instr_add_src(phi, then_blk, &tex->def);
            nir_phi_instr_add_src(phi, else_blk, nir_undef(&eb, 1, bs));
            nir_instr_insert(nir_before_block(merge_blk), &phi->instr);
         } else {
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < nc; ++c) {
               comps[c] = phis[i][c] ? &phis[i][c]->def : nir_undef(&b, 1, bs);
            }
            nir_def *vec = nir_vec(&b, comps, nc);
            nir_def_rewrite_uses(&tex->def, vec);
            for (unsigned c = 0; c < nc; ++c) {
               if (!phis[i][c])
                  continue;
               nir_def *ch = nir_channel(&tb, &tex->def, c);
               nir_phi_instr_add_src(phis[i][c], then_blk, ch);
               nir_phi_instr_add_src(phis[i][c], else_blk,
                                     nir_undef(&eb, 1, bs));
               nir_instr_insert(nir_before_block(merge_blk), &phis[i][c]->instr);
            }
         }
      }

      /* 3. Wire scalar phis for hoisted common SFUs and remove duplicate
       *    copies from steps[1..m-1]. */
      for (unsigned si = 0; si < nr_moved_sfus; ++si) {
         nir_alu_instr *s0 = moved_sfus[si];
         nir_phi_instr *phi = nir_phi_instr_create(shader);
         nir_def_init(&phi->instr, &phi->def, 1, s0->def.bit_size);
         nir_def_rewrite_uses(&s0->def, &phi->def);
         for (unsigned j = 1; j < m; ++j) {
            nir_alu_instr *sj = common_sfus[si].alus[j];
            nir_def_rewrite_uses(&sj->def, &phi->def);
            nir_instr_remove(&sj->instr);
         }
         nir_phi_instr_add_src(phi, then_blk, &s0->def);
         nir_phi_instr_add_src(phi, else_blk,
                               nir_undef(&eb, 1, s0->def.bit_size));
         nir_instr_insert(nir_before_block(merge_blk), &phi->instr);
      }
   }

   return guard_if;
}

/* Check whether a step's remaining non-tex body is a tiny pure accumulate
 * eligible for flattening once its txf is batched. */
static bool
step_can_flatten_pre_hoist(const struct chain_step *step)
{
   if (step->nif->control == nir_selection_control_dont_flatten)
      return false;

   if (!exec_list_is_empty(&step->other_blk->instr_list))
      return false;

   unsigned alu_count = 0;
   nir_foreach_instr(instr, step->body_blk) {
      if (instr->type == nir_instr_type_tex ||
          instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef) {
         continue;
      } else if (instr->type == nir_instr_type_alu) {
         if (!alu_is_cheap_for_flatten(nir_instr_as_alu(instr)))
            return false;
         if (++alu_count > AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_ALU)
            return false;
      } else {
         return false;
      }
   }

   unsigned phi_count = 0;
   nir_foreach_phi(phi, step->mid_blk) {
      if (phi->def.num_components > 1)
         return false;
      if (++phi_count > AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_PHI)
         return false;
   }

   return true;
}

static bool
instr_in_dynarray(const struct util_dynarray *arr, const nir_instr *needle)
{
   util_dynarray_foreach(arr, nir_instr *, ip) {
      if (*ip == needle)
         return true;
   }
   return false;
}

static bool
def_is_prior_chunk_phi(const nir_def *def, const struct chain_step *steps,
                       unsigned cur_j)
{
   const nir_instr *di = nir_def_instr(def);
   if (di->type != nir_instr_type_phi)
      return false;
   for (unsigned k = 0; k < cur_j; ++k) {
      if (di->block == steps[k].mid_blk)
         return true;
   }
   return false;
}

struct chunk_flat_src_check {
   nir_block *cur_hoist;
   const struct chain_step *steps;
   unsigned cur_j;
   const struct util_dynarray *hoist_order;
   bool ok;
};

static bool
chunk_flat_body_src_cb(nir_src *src, void *state)
{
   struct chunk_flat_src_check *ctx = state;
   nir_def *d = src->ssa;
   nir_instr *di = nir_def_instr(d);
   if (nir_block_dominates(di->block, ctx->cur_hoist) ||
       di->block == ctx->steps[ctx->cur_j].body_blk ||
       def_is_prior_chunk_phi(d, ctx->steps, ctx->cur_j) ||
       instr_in_dynarray(ctx->hoist_order, di))
      return true;
   ctx->ok = false;
   return false;
}

/* Verify that steps[0..take-1] can be safely emitted as a self-contained
 * guarded flattened chunk `if (c0 | ... | c_{take-1}) { txfs; body+bcsels; }`
 * with scalar merge phis. Checked while dominance metadata is pristine. */
static bool
chunk_can_flatten_guarded(nir_block *cur_hoist, const struct chain_step *steps,
                          unsigned take, const struct util_dynarray *hoist_order)
{
   for (unsigned j = 0; j < take; ++j) {
      if (!step_can_flatten_pre_hoist(&steps[j]))
         return false;

      if (j + 1 < take) {
         nir_foreach_instr(instr, steps[j].mid_blk) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (!instr_in_dynarray(hoist_order, instr))
               return false;
         }
      }

      struct chunk_flat_src_check chk = {
         .cur_hoist = cur_hoist,
         .steps = steps,
         .cur_j = j,
         .hoist_order = hoist_order,
         .ok = true,
      };
      nir_foreach_instr(instr, steps[j].body_blk) {
         if (instr->type == nir_instr_type_tex)
            continue;
         nir_foreach_src(instr, chunk_flat_body_src_cb, &chk);
         if (!chk.ok)
            return false;
      }

      nir_foreach_phi(phi, steps[j].mid_blk) {
         nir_def *src_body = NULL;
         nir_def *src_other = NULL;
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->pred == steps[j].body_blk)
               src_body = psrc->src.ssa;
            else if (psrc->pred == steps[j].other_blk)
               src_other = psrc->src.ssa;
         }
         if (!src_body || !src_other)
            return false;

         nir_instr *bi = nir_def_instr(src_body);
         if (!(nir_block_dominates(bi->block, cur_hoist) ||
               bi->block == steps[j].body_blk ||
               def_is_prior_chunk_phi(src_body, steps, j) ||
               instr_in_dynarray(hoist_order, bi)))
            return false;

         nir_instr *oi = nir_def_instr(src_other);
         if (!(nir_block_dominates(oi->block, cur_hoist) ||
               def_is_prior_chunk_phi(src_other, steps, j) ||
               instr_in_dynarray(hoist_order, oi)))
            return false;
      }
   }

   return true;
}

/* Emit a subsequent flattened chunk inside its own `if (c0 | ... | c_{take-1})`
 * guard so adjacent flattened 4-txf chunks never coalesce into an 8-txf block,
 * zero txfs stay live across any CF boundary, and lanes with all chunk weights
 * disabled skip the entire chunk dynamically. */
static ATTRIBUTE_NOINLINE nir_if *
apply_guarded_flattened_chunk(struct batch_state *st, nir_block *cur_hoist,
                              const struct chain_step *steps, unsigned take,
                              const struct util_dynarray *hoist_order)
{
   nir_shader *shader = st->shader;

   /* 1. Move pure condition/coord prep instructions to end of cur_hoist. */
   nir_cursor hoist_cur = nir_after_block(cur_hoist);
   util_dynarray_foreach(hoist_order, nir_instr *, ip) {
      nir_instr *instr = *ip;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         alu->no_signed_wrap = false;
         alu->no_unsigned_wrap = false;
      }
      nir_instr_move(hoist_cur, instr);
   }

   nir_builder b = nir_builder_at(nir_after_block(cur_hoist));

   /* 2. Materialize live effective conditions and outer OR guard. */
   assert(take <= AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS);
   nir_def *eff_conds[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS];
   for (unsigned j = 0; j < take; ++j) {
      struct bool_cond eff = normalize_cond(steps[j].nif->condition.ssa);
      if (!steps[j].body_is_then)
         eff = bool_cond_flip(eff);
      eff_conds[j] = eff.inv ? nir_inot(&b, eff.def) : eff.def;
   }

   nir_def *any = eff_conds[0];
   for (unsigned j = 1; j < take; ++j) {
      if (eff_conds[j] != any)
         any = nir_ior(&b, any, eff_conds[j]);
   }

   nir_if *sub_if = nir_push_if(&b, any);
   _mesa_set_add(st->created_guards, sub_if);

   /* 3. Inside sub_if->then_list, emit anchor-guarded bcsels and move chunk
    *    txfs back-to-back. */
   for (unsigned j = 0; j < take; ++j) {
      for (unsigned t = 0; t < steps[j].num_tex; ++t) {
         nir_tex_instr *tex = steps[j].tex[t];
         const nir_tex_instr *anch = steps[j].anchor[t];
         const int b2_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
         const bool has_runtime_b2 =
            b2_idx >= 0 && nir_def_instr(tex->src[b2_idx].src.ssa)->type !=
                              nir_instr_type_load_const;

         for (unsigned s = 0; s < tex->num_srcs; ++s) {
            if (!tex_src_can_vary(tex, tex->src[s].src_type, has_runtime_b2))
               continue;
            nir_def *orig_src = tex->src[s].src.ssa;
            nir_def *anch_src = anch->src[steps[j].anchor_src_map[t][s]].src.ssa;
            if (defs_same_or_equal_const(orig_src, anch_src))
               continue;

            nir_def *safe =
               build_scalar_clean_bcsel(&b, eff_conds[j], orig_src, anch_src);
            nir_src_rewrite(&tex->src[s].src, safe);
         }

         nir_instr_move(b.cursor, &tex->instr);
         b.cursor = nir_after_instr(&tex->instr);
         _mesa_set_add(st->hoisted_tex, tex);
      }
   }

   /* 4. Flatten each step's pure accumulate body and merge phis inside
    *    sub_if->then_list, tracking the pre-chunk value for the else path. */
   struct sel_out {
      nir_def *sel;
      nir_def *else_val;
   } sels[AGX_BATCH_GUARDED_TXF_MAX_BATCH_TEX *
          AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_PHI];
   unsigned num_sels = 0;

   for (unsigned j = 0; j < take; ++j) {
      nir_foreach_instr_safe(instr, steps[j].body_blk) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            alu->no_signed_wrap = false;
            alu->no_unsigned_wrap = false;
         }
         nir_instr_move(b.cursor, instr);
         b.cursor = nir_after_instr(instr);
      }

      nir_foreach_phi_safe(phi, steps[j].mid_blk) {
         nir_def *src_body = NULL;
         nir_def *src_other = NULL;
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->pred == steps[j].body_blk)
               src_body = psrc->src.ssa;
            else if (psrc->pred == steps[j].other_blk)
               src_other = psrc->src.ssa;
         }
         assert(src_body && src_other);

         nir_def *sel = nir_bcsel(&b, eff_conds[j], src_body, src_other);
         nir_def *else_val = src_other;
         for (unsigned s = 0; s < num_sels; ++s) {
            if (sels[s].sel == src_other) {
               else_val = sels[s].else_val;
               break;
            }
         }
         assert(num_sels < ARRAY_SIZE(sels));
         sels[num_sels++] = (struct sel_out){.sel = sel, .else_val = else_val};

         nir_def_rewrite_uses(&phi->def, sel);
         nir_instr_remove(&phi->instr);
      }
   }

   nir_pop_if(&b, sub_if);
   nir_block *then_blk = nir_if_last_then_block(sub_if);
   nir_block *else_blk = nir_if_last_else_block(sub_if);

   /* 5. Remove the now-empty step ifs; stitch_blocks merges their mid blocks
    *    into sub_if's merge block. */
   for (unsigned j = 0; j < take; ++j)
      nir_cf_node_remove(&steps[j].nif->cf_node);

   nir_block *merge_blk =
      nir_cf_node_as_block(nir_cf_node_next(&sub_if->cf_node));

   /* 6. Insert scalar merge phis for any flattened accumulator that escapes
    *    sub_if->then_list. */
   for (unsigned s = 0; s < num_sels; ++s) {
      nir_def *sel = sels[s].sel;
      bool has_outside_use = false;
      nir_foreach_use_including_if(use, sel) {
         if (nir_src_is_if(use) || nir_src_use_instr(use)->block != then_blk) {
            has_outside_use = true;
            break;
         }
      }
      if (!has_outside_use)
         continue;

      nir_phi_instr *out_phi = nir_phi_instr_create(shader);
      nir_def_init(&out_phi->instr, &out_phi->def, 1, sel->bit_size);

      nir_foreach_use_including_if_safe(use, sel) {
         if (nir_src_is_if(use) || nir_src_use_instr(use)->block != then_blk)
            nir_src_rewrite(use, &out_phi->def);
      }

      nir_phi_instr_add_src(out_phi, then_blk, sel);
      nir_phi_instr_add_src(out_phi, else_blk, sels[s].else_val);
      nir_instr_insert(nir_before_block(merge_blk), &out_phi->instr);
   }

   return sub_if;
}

/* After hoisting all txfs out of a tight-outer-guarded step, flatten its
 * remaining if into straight-line ALU + bcsels when the body is a tiny pure
 * accumulate (e.g. 4 ffma + 1 fadd). Removing the trivial control-flow walls
 * lets the backend scheduler interleave texture retirement with accumulation
 * instead of pinning every batched fetch across multiple inner basic blocks. */
static bool
try_flatten_step_if(const struct chain_step *step, nir_def *eff_cond)
{
   nir_if *nif = step->nif;
   if (nif->control == nir_selection_control_dont_flatten)
      return false;

   if (!exec_list_is_empty(&step->other_blk->instr_list))
      return false;

   unsigned alu_count = 0;
   nir_foreach_instr(instr, step->body_blk) {
      if (instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef) {
         continue;
      } else if (instr->type == nir_instr_type_alu) {
         if (!alu_is_cheap_for_flatten(nir_instr_as_alu(instr)))
            return false;
         if (++alu_count > AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_ALU)
            return false;
      } else {
         return false;
      }
   }

   unsigned phi_count = 0;
   nir_foreach_phi(phi, step->mid_blk) {
      if (phi->def.num_components > 1)
         return false;
      if (++phi_count > AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_PHI)
         return false;
   }

   /* Move body instructions before the if, clearing conditional wrap flags. */
   nir_cursor before_if = nir_before_cf_node(&nif->cf_node);
   nir_foreach_instr_safe(instr, step->body_blk) {
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         alu->no_signed_wrap = false;
         alu->no_unsigned_wrap = false;
      }
      nir_instr_move(before_if, instr);
   }

   /* Rewrite merge phis to bcsels using the hoisted effective condition. */
   nir_builder b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
   nir_foreach_phi_safe(phi, step->mid_blk) {
      nir_def *src_body = NULL;
      nir_def *src_other = NULL;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == step->body_blk)
            src_body = psrc->src.ssa;
         else if (psrc->pred == step->other_blk)
            src_other = psrc->src.ssa;
      }
      assert(src_body && src_other);
      nir_def *sel = nir_bcsel(&b, eff_cond, src_body, src_other);
      nir_def_rewrite_uses(&phi->def, sel);
      nir_instr_remove(&phi->instr);
   }

   nir_cf_node_remove(&nif->cf_node);
   return true;
}

static bool
block_is_tight_chain_pure(const struct batch_state *st, nir_block *blk,
                          bool allow_phis)
{
   if (nir_block_ends_in_jump(blk))
      return false;
   nir_foreach_instr(instr, blk) {
      if (allow_phis && instr->type == nir_instr_type_phi)
         continue;
      if (instr->type == nir_instr_type_tex &&
          _mesa_set_search(st->hoisted_tex, nir_instr_as_tex(instr)))
         continue;
      if (!instr_is_pure_side_effect_free(instr))
         return false;
   }
   return true;
}

static bool
block_has_hoisted_tex(const struct batch_state *st, nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_tex &&
          _mesa_set_search(st->hoisted_tex, nir_instr_as_tex(instr)))
         return true;
   }
   return false;
}

static bool
step_self_anchors_match(const struct chain_step *a, const struct chain_step *b)
{
   unsigned a_unanch = 0, b_unanch = 0;
   for (unsigned t = 0; t < a->num_tex; ++t) {
      if (!a->anchor[t])
         a_unanch++;
   }
   for (unsigned t = 0; t < b->num_tex; ++t) {
      if (!b->anchor[t])
         b_unanch++;
   }
   if (a_unanch != b_unanch)
      return false;

   for (unsigned t = 0; t < a->num_tex; ++t) {
      if (a->anchor[t])
         continue;
      unsigned matches = 0;
      for (unsigned tb = 0; tb < b->num_tex; ++tb) {
         if (!b->anchor[tb] && txf_matches_anchor(b->tex[tb], a->tex[t], NULL))
            matches++;
      }
      if (matches != 1)
         return false;
   }
   return true;
}

static bool
can_start_valid_pair(const struct batch_state *st,
                     const struct chain_step *steps, unsigned n_steps,
                     unsigned start, bool in_tight_outer_if)
{
   if (start == 0 || start + 1 >= n_steps)
      return false;

   nir_block *cur_hoist = steps[start - 1].mid_blk;
   struct chain_step pair[2] = {steps[start], steps[start + 1]};

   const unsigned max_tex =
      (pair[0].num_tex > 1 || pair[1].num_tex > 1)
         ? AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX
         : AGX_BATCH_GUARDED_TXF_MAX_BATCH_TEX;
   if (pair[0].num_tex + pair[1].num_tex > max_tex)
      return false;

   if (conds_are_mutually_exclusive(pair[0].eff_cond, pair[1].eff_cond))
      return false;

   for (unsigned k = 0; k < 2; ++k) {
      bool has_anchored = false;
      for (unsigned t = 0; t < pair[k].num_tex; ++t) {
         pair[k].anchor[t] = find_best_anchor(st, pair[k].tex[t], cur_hoist,
                                              pair[k].anchor_src_map[t]);
         if (pair[k].anchor[t])
            has_anchored = true;
      }
      if (!has_anchored && !(in_tight_outer_if && st->allow_multi_self))
         return false;
   }

   if (!chunk_self_anchors_valid(pair, 2, NULL))
      return false;

   void *tmp = ralloc_context(NULL);
   struct set *hoist_set = _mesa_pointer_set_create(tmp);
   struct util_dynarray hoist_order;
   util_dynarray_init(&hoist_order, tmp);

   bool ok =
      collect_step_hoist_instrs(pair, 0, cur_hoist, hoist_set, &hoist_order) &&
      collect_step_hoist_instrs(pair, 1, cur_hoist, hoist_set, &hoist_order) &&
      batch_fits_pressure_budget(st, cur_hoist, pair, 2, &hoist_order, 0);

   ralloc_free(tmp);
   return ok;
}

/* Return true if `arm` consists exclusively of a pure entry block followed by
 * >= 2 consecutive guarded txf ifs (plus any guard ifs or hoisted txfs already
 * created by an earlier iteration of this pass), matching the tight
 * outer-guard shape produced by agx_nir_opt_guard_chains. */
static bool
cf_list_is_tight_guarded_chain(const struct batch_state *st,
                               struct exec_list *arm)
{
   unsigned num_ifs = 0;
   bool first_block = true;
   foreach_list_typed(nir_cf_node, node, node, arm) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (!block_is_tight_chain_pure(st, blk, !first_block))
            return false;
         first_block = false;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (_mesa_set_search(st->created_guards, nif))
            continue;
         nir_block *tb = NULL, *eb = NULL;
         if (!cf_list_is_single_block(&nif->then_list, &tb) ||
             !cf_list_is_single_block(&nif->else_list, &eb))
            return false;
         num_ifs++;
      } else {
         return false;
      }
   }
   return num_ifs >= 2;
}

static bool
process_cf_list(struct batch_state *st, struct exec_list *cf_list,
                bool in_tight_outer_if, bool *cfg_changed_out)
{
   bool progress = false;

   for (nir_cf_node *node = exec_node_data(nir_cf_node,
                                           exec_list_get_head(cf_list), node);
        node != NULL;) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= process_cf_list(st, &loop->body, false, cfg_changed_out);
         if (*cfg_changed_out)
            return progress;
         progress |=
            process_cf_list(st, &loop->continue_list, false, cfg_changed_out);
         if (*cfg_changed_out)
            return progress;
         node = nir_cf_node_next(node);
         continue;
      }

      if (node->type != nir_cf_node_if) {
         node = nir_cf_node_next(node);
         continue;
      }

      nir_if *first_if = nir_cf_node_as_if(node);
      nir_cf_node *prev_node = nir_cf_node_prev(node);
      nir_block *hoist_blk = (prev_node && prev_node->type == nir_cf_node_block)
                                ? nir_cf_node_as_block(prev_node)
                                : NULL;

      /* First try to match a chain of consecutive guarded txf ifs starting at
       * `first_if`. Keep large scratch arrays off the recursive stack frame. */
      void *chain_tmp = NULL;
      struct chain_step *steps = NULL;
      unsigned n_steps = 0;

      if (hoist_blk && !nir_block_ends_in_jump(hoist_blk)) {
         struct chain_step first_step;
         if (match_guarded_if(st, first_if, hoist_blk, in_tight_outer_if,
                              &first_step)) {
            nir_block *mid0 = first_step.mid_blk;
            nir_cf_node *cur = mid_block_is_side_effect_free(mid0)
                                  ? nir_cf_node_next(&mid0->cf_node)
                                  : NULL;
            if (cur && cur->type == nir_cf_node_if) {
               chain_tmp = ralloc_context(NULL);
               if (chain_tmp)
                  steps = ralloc_array(chain_tmp, struct chain_step,
                                       AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS);
               if (steps) {
                  steps[n_steps++] = first_step;
                  while (cur && cur->type == nir_cf_node_if &&
                         n_steps < AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS) {
                     nir_if *cif = nir_cf_node_as_if(cur);
                     if (!match_guarded_if(st, cif, hoist_blk,
                                           in_tight_outer_if,
                                           &steps[n_steps]))
                        break;
                     n_steps++;
                     nir_block *mid = steps[n_steps - 1].mid_blk;
                     if (!mid_block_is_side_effect_free(mid))
                        break;
                     cur = nir_cf_node_next(&mid->cf_node);
                  }
               }
            }
         }
      }

      if (n_steps >= 2) {
         /* Phase 1: Plan pressure-budgeted chunks over the pristine CFG so
          * dominance, liveness, and anchor selection stay exact across all
          * chunks before any IR mutation or flattening. */
         struct chunk_plan {
            unsigned pos;
            unsigned take;
            struct util_dynarray hoist_order;
            bool can_flatten_inline;
            bool can_flatten_guarded;
            bool has_self_anchor;
            bool can_wrap_steps;
            struct util_dynarray wrap_esc_phis;
            struct common_sfu_group common_sfus[AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU];
            unsigned num_common_sfus;
         };
         struct chunk_plan *chunks = ralloc_array(
            chain_tmp, struct chunk_plan, AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS);
         if (!chunks) {
            ralloc_free(chain_tmp);
            return progress;
         }
         unsigned num_chunks = 0;

         unsigned pos = 0;
         while (pos + 1 < n_steps) {
            nir_block *cur_hoist = pos == 0 ? hoist_blk : steps[pos - 1].mid_blk;
            const unsigned remaining = n_steps - pos;

            void *tmp = ralloc_context(chain_tmp);
            struct set *hoist_set = _mesa_pointer_set_create(tmp);
            struct util_dynarray hoist_order;
            util_dynarray_init(&hoist_order, chain_tmp);

            unsigned max_fit = 0;
            unsigned tex_accum = 0;
            bool chunk_multi_tex = false;
            unsigned fit_order_len[AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS + 1];
            fit_order_len[0] = 0;

            for (unsigned k = 0; k < remaining; ++k) {
               if (k >= AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS)
                  break;
               if (steps[pos + k].num_tex > 1)
                  chunk_multi_tex = true;
               const unsigned max_tex =
                  chunk_multi_tex ? AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX
                                  : AGX_BATCH_GUARDED_TXF_MAX_BATCH_TEX;
               if (tex_accum + steps[pos + k].num_tex > max_tex)
                  break;

               /* Refuse to batch mutually exclusive steps (e.g. `c` vs `!c`,
                * `mode == 0` vs `mode == 1`, or disjoint range/order splits)
                * that never overlap on a lane. */
               if (k > 0) {
                  bool any_mutex = false;
                  for (unsigned p = 0; p < k; ++p) {
                     if (conds_are_mutually_exclusive(
                            steps[pos + p].eff_cond, steps[pos + k].eff_cond)) {
                        any_mutex = true;
                        break;
                     }
                  }
                  if (any_mutex)
                     break;
               }

               /* Re-match anchors relative to cur_hoist when pos > 0. */
               if (pos > 0) {
                  bool has_anchored = false;
                  for (unsigned t = 0; t < steps[pos + k].num_tex; ++t) {
                     steps[pos + k].anchor[t] = find_best_anchor(
                        st, steps[pos + k].tex[t], cur_hoist,
                        steps[pos + k].anchor_src_map[t]);
                     if (steps[pos + k].anchor[t])
                        has_anchored = true;
                  }
                  if (!has_anchored && !(in_tight_outer_if && st->allow_multi_self))
                     break;
               }

               if (!collect_step_hoist_instrs(&steps[pos], k, cur_hoist,
                                              hoist_set, &hoist_order))
                  break;

               tex_accum += steps[pos + k].num_tex;
               fit_order_len[k + 1] =
                  util_dynarray_num_elements(&hoist_order, nir_instr *);

               if (k + 1 >= 2) {
                  if (!chunk_self_anchors_valid(&steps[pos], k + 1, NULL))
                     break;
                  if (!batch_fits_pressure_budget(st, cur_hoist, &steps[pos],
                                                  k + 1, &hoist_order, 0))
                     break;
               }

               max_fit = k + 1;
            }

            ralloc_free(tmp);

            if (max_fit < 2) {
               pos++;
               continue;
            }

            /* Even chunking: bound balancing to the compatible run starting at
             * pos so trailing incompatible steps (e.g. unanchored or mutually
             * exclusive steps) never shrink an existing burst, and only take a
             * smaller balanced chunk when the leftover can actually form a
             * valid >=2-step batch. */
            unsigned compat_remaining = max_fit;
            while (compat_remaining < remaining) {
               const struct chain_step *next_s = &steps[pos + compat_remaining];
               if (!step_self_anchors_match(&steps[pos], next_s))
                  break;
               if (conds_are_mutually_exclusive(
                      steps[pos + compat_remaining - 1].eff_cond,
                      next_s->eff_cond))
                  break;
               compat_remaining++;
            }

            unsigned take = max_fit;
            if (max_fit < compat_remaining) {
               unsigned rounds = DIV_ROUND_UP(compat_remaining, max_fit);
               unsigned balanced = DIV_ROUND_UP(compat_remaining, rounds);
               if (balanced >= 2 && balanced < max_fit &&
                   chunk_self_anchors_valid(&steps[pos], balanced, NULL) &&
                   can_start_valid_pair(st, steps, n_steps, pos + balanced,
                                        in_tight_outer_if))
                  take = balanced;
            }

            bool has_self_anchor = false;
            if (!chunk_self_anchors_valid(&steps[pos], take, &has_self_anchor)) {
               pos++;
               continue;
            }

            hoist_order.size = fit_order_len[take] * sizeof(nir_instr *);

            bool inline_flat = !has_self_anchor;
            for (unsigned j = 0; j < take && inline_flat; ++j) {
               if (steps[pos + j].num_tex > 1 ||
                   !step_can_flatten_pre_hoist(&steps[pos + j])) {
                  inline_flat = false;
                  break;
               }
            }
            bool guarded_flat =
               inline_flat &&
               chunk_can_flatten_guarded(cur_hoist, &steps[pos], take,
                                         &hoist_order);

            struct chunk_plan plan = {
               .pos = pos,
               .take = take,
               .hoist_order = hoist_order,
               .can_flatten_inline = inline_flat,
               .can_flatten_guarded = guarded_flat,
               .has_self_anchor = has_self_anchor,
               .can_wrap_steps = false,
               .num_common_sfus = 0,
            };
            util_dynarray_init(&plan.wrap_esc_phis, chain_tmp);
            if (!in_tight_outer_if || has_self_anchor) {
               plan.can_wrap_steps = chunk_collect_wrap_phis(
                  cur_hoist, &steps[pos], take, &hoist_order,
                  &plan.wrap_esc_phis);
               if (st->allow_multi_self) {
                  struct common_sfu_group
                     cand_sfus[AGX_BATCH_GUARDED_TXF_MAX_COMMON_SFU];
                  unsigned n_sfu = collect_common_sfu_for_chunk(
                     cur_hoist, &steps[pos], take, &hoist_order, cand_sfus);
                  unsigned sfu_halves = 0;
                  for (unsigned si = 0; si < n_sfu; ++si) {
                     unsigned h = def_halves(&cand_sfus[si].alus[0]->def);
                     if (!batch_fits_pressure_budget(st, cur_hoist, &steps[pos],
                                                     take, &hoist_order,
                                                     sfu_halves + h))
                        break;
                     plan.common_sfus[plan.num_common_sfus++] = cand_sfus[si];
                     sfu_halves += h;
                  }
               }
            }
            chunks[num_chunks++] = plan;

            if (!in_tight_outer_if)
               break;

            pos += take;
         }

         nir_cf_node *after_chain =
            nir_cf_node_next(&steps[n_steps - 1].mid_blk->cf_node);

         if (num_chunks > 0) {
            if (!in_tight_outer_if) {
               nir_block *c0_hoist = chunks[0].pos == 0
                                        ? hoist_blk
                                        : steps[chunks[0].pos - 1].mid_blk;
               nir_if *guard_if = apply_batch(
                  st, c0_hoist, &steps[chunks[0].pos], chunks[0].take,
                  &chunks[0].hoist_order, true, chunks[0].can_wrap_steps,
                  &chunks[0].wrap_esc_phis, chunks[0].common_sfus,
                  chunks[0].num_common_sfus, NULL);
               if (guard_if)
                  _mesa_set_add(st->created_guards, guard_if);
               ralloc_free(chain_tmp);
               *cfg_changed_out = true;
               return true;
            }

            /* For tight outer-guarded single-texture anchored runs of bounded
             * length, flatten tiny pure-accumulate steps so the scheduler can
             * interleave texture retirement with accumulation without inner CF
             * walls. Decide flattening per contiguous anchored 1-txf run so an
             * adjacent self-anchored or multi-txf chunk never disables
             * flattening for an independent anchored run, and wrap any
             * subsequent chunk after a flattened chunk in its own `if (any)`
             * guard so adjacent 4-txf chunks never coalesce into an 8-txf
             * block. */
            bool can_flatten_chunk[AGX_BATCH_GUARDED_TXF_MAX_CHAIN_STEPS] = {
               false};
            for (unsigned c = 0; c < num_chunks; ++c) {
               if (chunks[c].has_self_anchor)
                  continue;
               bool all_anch1 = true;
               for (unsigned j = 0; j < chunks[c].take; ++j) {
                  const struct chain_step *s = &steps[chunks[c].pos + j];
                  if (s->num_tex != 1 || !s->anchor[0]) {
                     all_anch1 = false;
                     break;
                  }
               }
               if (!all_anch1)
                  continue;

               unsigned span_lo = chunks[c].pos;
               while (span_lo > 0 && steps[span_lo - 1].num_tex == 1 &&
                      steps[span_lo - 1].anchor[0] != NULL)
                  span_lo--;
               unsigned span_hi = chunks[c].pos + chunks[c].take;
               while (span_hi < n_steps && steps[span_hi].num_tex == 1 &&
                      steps[span_hi].anchor[0] != NULL)
                  span_hi++;

               if (span_hi - span_lo > AGX_BATCH_GUARDED_TXF_MAX_FLATTEN_STEPS)
                  continue;

               nir_tex_instr *common_anchor = steps[span_lo].anchor[0];
               bool single_anchor = true;
               for (unsigned s = span_lo + 1; s < span_hi; ++s) {
                  if (steps[s].anchor[0] != common_anchor) {
                     single_anchor = false;
                     break;
                  }
               }
               can_flatten_chunk[c] = single_anchor;
            }

            bool prev_flattened =
               chunks[0].pos == 0 && block_has_hoisted_tex(st, hoist_blk);
            bool cfg_mutated = false;

            for (unsigned c = 0; c < num_chunks; ++c) {
               if (c > 0 &&
                   chunks[c].pos != chunks[c - 1].pos + chunks[c - 1].take)
                  prev_flattened = false;

               /* If an earlier chunk mutated the CFG (e.g. flattened its step
                * phis), stop before a self-anchored chunk so its wrap_esc_phis
                * and dominance are re-planned cleanly on the next iteration. */
               if (cfg_mutated && chunks[c].has_self_anchor)
                  break;

               const unsigned cpos = chunks[c].pos;
               const unsigned ctake = chunks[c].take;
               nir_block *cur_hoist = nir_cf_node_as_block(
                  nir_cf_node_prev(&steps[cpos].nif->cf_node));

               if (prev_flattened && can_flatten_chunk[c] &&
                   chunks[c].can_flatten_guarded) {
                  apply_guarded_flattened_chunk(st, cur_hoist, &steps[cpos],
                                                ctake, &chunks[c].hoist_order);
                  cfg_mutated = true;
                  prev_flattened = false;
               } else if (prev_flattened || chunks[c].has_self_anchor) {
                  /* Isolate this chunk in its own `if (c_0 | ... | c_{k-1})`
                   * guard so self-anchored fallback coords are guaranteed
                   * in-bounds for every active lane (and flattened chunks
                   * never coalesce into an oversized burst). When wrapping the
                   * whole chunk moves step phis into guard_if, return early so
                   * subsequent chunks re-plan against pristine dominance. */
                  const bool wrap_steps =
                     chunks[c].has_self_anchor && chunks[c].can_wrap_steps;
                  nir_if *guard_if = apply_batch(
                     st, cur_hoist, &steps[cpos], ctake,
                     &chunks[c].hoist_order, true, wrap_steps,
                     &chunks[c].wrap_esc_phis, chunks[c].common_sfus,
                     chunks[c].num_common_sfus, NULL);
                  if (guard_if)
                     _mesa_set_add(st->created_guards, guard_if);
                  cfg_mutated = true;
                  prev_flattened = false;
                  if (wrap_steps)
                     break;
               } else {
                  nir_def *eff_conds[AGX_BATCH_GUARDED_TXF_MAX_BATCH_STEPS];
                  apply_batch(st, cur_hoist, &steps[cpos], ctake,
                              &chunks[c].hoist_order, false, false, NULL, NULL,
                              0, eff_conds);
                  if (can_flatten_chunk[c] && chunks[c].can_flatten_inline) {
                     bool flat_all = true;
                     for (unsigned j = 0; j < ctake; ++j) {
                        if (try_flatten_step_if(&steps[cpos + j],
                                                eff_conds[j]))
                           cfg_mutated = true;
                        else
                           flat_all = false;
                     }
                     prev_flattened = flat_all;
                  } else {
                     prev_flattened = false;
                  }
               }
            }

            progress = true;
            ralloc_free(chain_tmp);
            if (cfg_mutated) {
               *cfg_changed_out = true;
               return true;
            }
            node = after_chain;
            continue;
         }

         ralloc_free(chain_tmp);
         node = after_chain;
         continue;
      }
      ralloc_free(chain_tmp);

      /* Otherwise recurse into first_if's arms, noting whether first_if is a
       * tight single-sided divergent outer guard around a guarded txf chain. */
      nir_block *empty_blk = NULL;
      bool then_tight = false, else_tight = false;
      if (nir_src_is_divergent(&first_if->condition)) {
         if (cf_list_is_single_block(&first_if->else_list, &empty_blk) &&
             exec_list_is_empty(&empty_blk->instr_list) &&
             cf_list_is_tight_guarded_chain(st, &first_if->then_list)) {
            then_tight = true;
         } else if (cf_list_is_single_block(&first_if->then_list, &empty_blk) &&
                    exec_list_is_empty(&empty_blk->instr_list) &&
                    cf_list_is_tight_guarded_chain(st, &first_if->else_list)) {
            else_tight = true;
         }
      }

      progress |= process_cf_list(st, &first_if->then_list, then_tight,
                                  cfg_changed_out);
      if (*cfg_changed_out)
         return progress;
      progress |= process_cf_list(st, &first_if->else_list, else_tight,
                                  cfg_changed_out);
      if (*cfg_changed_out)
         return progress;

      node = nir_cf_node_next(node);
   }

   return progress;
}

/* An unrolled filter may update several independent accumulators per tap:
 *
 *    if (a) x += txf(...);  if (b) y += txf(...);
 *    if (a) x += txf(...);  if (b) y += txf(...);
 *
 * Every arm waits for its fetch before control flow reconverges. Group the
 * terms of each reduction under its original uniform condition. Unlike the
 * divergent batches above this neither speculates a fetch nor needs an
 * unconditional anchor.
 */
static bool
uniform_txf_step(nir_if *nif)
{
   nir_block *body, *other;
   if (nir_src_is_divergent(&nif->condition) ||
       !cf_list_is_single_block(&nif->then_list, &body) ||
       !cf_list_is_single_block(&nif->else_list, &other) ||
       !exec_list_is_empty(&other->instr_list))
      return false;

   bool found = false;
   nir_foreach_instr(instr, body) {
      if (instr->type == nir_instr_type_tex) {
         if (found || !tex_is_safe_txf(nir_instr_as_tex(instr)))
            return false;
         found = true;
      } else if (!instr_is_hoistable_pure(instr)) {
         return false;
      }
   }
   return found;
}

/* Sinking the first if together with its phis is safe when all its results
 * feed only the matching if. nir_src_get_block places a phi source on its
 * incoming edge, including the unchanged accumulator in the empty arm.
 */
static bool
reduction_feeds_only(nir_block *merge, nir_if *next)
{
   bool found = false;
   nir_foreach_phi(phi, merge) {
      nir_foreach_use_including_if(use, &phi->def) {
         nir_block *block = nir_src_get_block(use);
         if (block != nir_if_first_then_block(next) &&
             block != nir_if_first_else_block(next))
            return false;
         found = true;
      }
   }
   return found;
}

static bool
group_uniform_txf(nir_function_impl *impl)
{
   struct move {
      nir_if *from, *to;
   };
   struct util_dynarray moves;
   util_dynarray_init(&moves, NULL);

   nir_foreach_block(block, impl) {
      nir_if *first = nir_block_get_following_if(block);
      if (!first || !uniform_txf_step(first))
         continue;

      nir_block *merge = nir_cf_node_cf_tree_next(&first->cf_node);
      nir_block *mid = merge;
      /* Bound the search across interleaved outputs. Only cross other
       * single-fetch arms and pure code, never a write, barrier or jump.
       */
      for (unsigned i = 0; i < AGX_BATCH_GUARDED_TXF_MAX_MULTI_BATCH_TEX; ++i) {
         nir_if *next = nir_block_get_following_if(mid);
         if (!next || !uniform_txf_step(next))
            break;

         bool pure = true;
         nir_foreach_instr(instr, mid) {
            if (instr->type != nir_instr_type_phi &&
                !instr_is_hoistable_pure(instr)) {
               pure = false;
               break;
            }
         }
         if (!pure)
            break;

         if (nir_srcs_equal(first->condition, next->condition)) {
            if (i && reduction_feeds_only(merge, next)) {
               struct move move = {first, next};
               util_dynarray_append(&moves, move);
            }
            break;
         }
         mid = nir_cf_node_cf_tree_next(&next->cf_node);
      }
   }

   /* Move the last pair first, so each earlier step lands immediately
    * before the entire suffix of its reduction. NIR's adjacent-if merge
    * then forwards the corresponding then/else values through the phis.
    */
   bool progress = moves.size != 0;
   util_dynarray_foreach_reverse(&moves, struct move, move) {
      nir_cf_list list;
      nir_cf_extract(&list, nir_before_cf_node(&move->from->cf_node),
                     nir_after_cf_node_and_phis(&move->from->cf_node));
      nir_cf_reinsert(&list, nir_before_cf_node(&move->to->cf_node));
   }
   util_dynarray_fini(&moves);
   return progress;
}

static bool
batch_guarded_txf_impl(nir_shader *shader, nir_function_impl *impl,
                       bool allow_multi_self, bool *grouped)
{
   if (impl->function->is_preamble)
      return false;

   /* Fast early-out before computing dominance/liveness: need at least 2
    * if-guarded blocks containing a txf instruction. */
   unsigned guarded_txf_blocks = 0;
   nir_foreach_block(block, impl) {
      if (block->cf_node.parent->type != nir_cf_node_if)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             nir_instr_as_tex(instr)->op == nir_texop_txf) {
            guarded_txf_blocks++;
            break;
         }
      }
      if (guarded_txf_blocks >= 2)
         break;
   }
   if (guarded_txf_blocks < 2)
      return false;

   if (!(impl->valid_metadata & nir_metadata_divergence))
      nir_divergence_analysis(shader);

   void *guard_ctx = ralloc_context(NULL);
   struct set *created_guards = _mesa_pointer_set_create(guard_ctx);
   struct set *hoisted_tex = _mesa_pointer_set_create(guard_ctx);

   bool progress = false;
   for (unsigned iter = 0; iter < 16; ++iter) {
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_block_index |
                                    nir_metadata_live_defs);

      void *mem_ctx = ralloc_context(NULL);
      struct batch_state st = {
         .mem_ctx = mem_ctx,
         .shader = shader,
         .impl = impl,
         .allow_multi_self = allow_multi_self,
         .created_guards = created_guards,
         .hoisted_tex = hoisted_tex,
      };
      util_dynarray_init(&st.anchors, mem_ctx);

      nir_foreach_block(block, impl) {
         if (nir_block_is_unreachable(block))
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex_is_safe_txf(tex))
                  util_dynarray_append(&st.anchors, tex);
            }
         }
      }

      const unsigned min_anchors = allow_multi_self ? 2u : 3u;
      if (util_dynarray_num_elements(&st.anchors, nir_tex_instr *) <
          min_anchors) {
         ralloc_free(mem_ctx);
         break;
      }

      estimate_pressure(&st);

      bool cfg_changed = false;
      bool iter_progress =
         process_cf_list(&st, &impl->body, false, &cfg_changed);
      ralloc_free(mem_ctx);

      if (!iter_progress)
         break;

      progress = true;
      if (cfg_changed) {
         nir_progress(true, impl, nir_metadata_none);
         nir_divergence_analysis(shader);
      } else {
         break;
      }
   }

   ralloc_free(guard_ctx);

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      if (progress) {
         nir_progress(true, impl, nir_metadata_none);
         nir_metadata_require(impl, nir_metadata_divergence);
      }
      if (group_uniform_txf(impl)) {
         *grouped = true;
         progress = true;
      }
   }
   return progress;
}

bool
agx_nir_opt_batch_guarded_txf(nir_shader *nir, bool allow_multi_self)
{
   bool progress = false, grouped = false;
   nir_foreach_function_impl(impl, nir) {
      const bool impl_progress =
         batch_guarded_txf_impl(nir, impl, allow_multi_self, &grouped);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }
   if (grouped) {
      nir_opt_if_merge(nir);
      nir_opt_dce(nir);
   }
   return progress;
}
