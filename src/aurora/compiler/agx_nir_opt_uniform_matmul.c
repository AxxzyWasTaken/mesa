/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

/*
 * Reassociate chains of uniform-weighted 32-bit float affine transforms
 * (such as chained 4x4 uniform matrix-vector multiplies M4 * M3 * M2 * M1 * v
 * in vertex shaders) into a single uniform-coefficient affine transform over
 * the underlying divergent basis vector (<= 4 scalars).
 *
 * The combined matrix coefficients are 100% preamble-movable uniform
 * expressions, so agx_nir_opt_preamble() immediately hoists the matrix
 * composition into the constant program (executed once per draw) while
 * collapsing e.g. 63 per-vertex FMA/FMUL ops down to 12.
 *
 * Only transforms ops with alu->fp_math_ctrl == nir_fp_fast_math, preserving
 * exact/invariant/precise and NaN/Inf/signed-zero-preserving arithmetic.
 */

#define MAX_BASIS 8
#define MAX_UEXPR 8192

enum uexpr_kind {
   UEXPR_ZERO = 0,
   UEXPR_ONE = 1,
   UEXPR_NEG_ONE = 2,
   UEXPR_DEF,
   UEXPR_NEG,
   UEXPR_ADD,
   UEXPR_MUL,
   UEXPR_FMA,
};

struct uexpr {
   enum uexpr_kind kind;
   nir_scalar def;
   int32_t a, b, c;
   uint16_t cost;
   nir_def *emitted;
};

struct aff_entry {
   bool valid;
   uint8_t nbasis;
   nir_scalar basis[MAX_BASIS];
   int32_t coeff[MAX_BASIS];
   int32_t bias;
};

struct umm_ctx {
   struct uexpr *pool;
   uint32_t nr_uexpr;
   bool overflow;
   struct hash_table *pm_cache;
};

static bool
is_preamble_movable(nir_def *def, struct hash_table *cache, unsigned depth)
{
   struct hash_entry *he = _mesa_hash_table_search(cache, def);
   if (he)
      return (uintptr_t)he->data != 0;

   if (depth == 0)
      return false;

   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)0);

   bool ok = false;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      ok = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!is_preamble_movable(alu->src[i].src.ssa, cache, depth - 1)) {
            ok = false;
            break;
         }
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_bindless_image_size: {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         ok = true;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!is_preamble_movable(intr->src[i].ssa, cache, depth - 1)) {
               ok = false;
               break;
            }
         }
         break;
      }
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

   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)(ok ? 1 : 0));
   return ok;
}

static int32_t
uexpr_alloc(struct umm_ctx *ctx, struct uexpr e)
{
   if (ctx->nr_uexpr >= MAX_UEXPR) {
      ctx->overflow = true;
      return -1;
   }
   int32_t id = (int32_t)ctx->nr_uexpr++;
   ctx->pool[id] = e;
   return id;
}

static int32_t
uexpr_def(struct umm_ctx *ctx, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float f = nir_scalar_as_float(s);
      if (f == 0.0f)
         return UEXPR_ZERO;
      if (f == 1.0f)
         return UEXPR_ONE;
      if (f == -1.0f)
         return UEXPR_NEG_ONE;
   }
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_DEF,
      .def = s,
      .cost = 0,
   });
}

static int32_t
uexpr_neg(struct umm_ctx *ctx, int32_t a)
{
   if (a < 0)
      return -1;
   if (a == UEXPR_ZERO)
      return UEXPR_ZERO;
   if (a == UEXPR_ONE)
      return UEXPR_NEG_ONE;
   if (a == UEXPR_NEG_ONE)
      return UEXPR_ONE;
   if (ctx->pool[a].kind == UEXPR_NEG)
      return ctx->pool[a].a;
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_NEG,
      .a = a,
      .cost = ctx->pool[a].cost + 1,
   });
}

static int32_t
uexpr_mul(struct umm_ctx *ctx, int32_t a, int32_t b)
{
   if (a < 0 || b < 0)
      return -1;
   if (a == UEXPR_ZERO || b == UEXPR_ZERO)
      return UEXPR_ZERO;
   if (a == UEXPR_ONE)
      return b;
   if (b == UEXPR_ONE)
      return a;
   if (a == UEXPR_NEG_ONE)
      return uexpr_neg(ctx, b);
   if (b == UEXPR_NEG_ONE)
      return uexpr_neg(ctx, a);
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_MUL,
      .a = a,
      .b = b,
      .cost = ctx->pool[a].cost + ctx->pool[b].cost + 1,
   });
}

static int32_t
uexpr_add(struct umm_ctx *ctx, int32_t a, int32_t b)
{
   if (a < 0 || b < 0)
      return -1;
   if (a == UEXPR_ZERO)
      return b;
   if (b == UEXPR_ZERO)
      return a;
   /* Collapse add(mul(x, y), z) into fma(x, y, z) to keep preamble tight. */
   if (ctx->pool[a].kind == UEXPR_MUL) {
      return uexpr_alloc(ctx, (struct uexpr){
         .kind = UEXPR_FMA,
         .a = ctx->pool[a].a,
         .b = ctx->pool[a].b,
         .c = b,
         .cost = ctx->pool[a].cost + ctx->pool[b].cost,
      });
   }
   if (ctx->pool[b].kind == UEXPR_MUL) {
      return uexpr_alloc(ctx, (struct uexpr){
         .kind = UEXPR_FMA,
         .a = ctx->pool[b].a,
         .b = ctx->pool[b].b,
         .c = a,
         .cost = ctx->pool[a].cost + ctx->pool[b].cost,
      });
   }
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_ADD,
      .a = a,
      .b = b,
      .cost = ctx->pool[a].cost + ctx->pool[b].cost + 1,
   });
}

static nir_def *
uexpr_emit(struct umm_ctx *ctx, nir_builder *b, int32_t id)
{
   assert(id >= 0 && (uint32_t)id < ctx->nr_uexpr);
   struct uexpr *e = &ctx->pool[id];
   if (e->emitted)
      return e->emitted;

   nir_def *res = NULL;
   switch (e->kind) {
   case UEXPR_ZERO:
      res = nir_imm_float(b, 0.0f);
      break;
   case UEXPR_ONE:
      res = nir_imm_float(b, 1.0f);
      break;
   case UEXPR_NEG_ONE:
      res = nir_imm_float(b, -1.0f);
      break;
   case UEXPR_DEF:
      res = nir_channel(b, e->def.def, e->def.comp);
      break;
   case UEXPR_NEG:
      res = nir_fneg(b, uexpr_emit(ctx, b, e->a));
      break;
   case UEXPR_ADD:
      res = nir_fadd(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b));
      break;
   case UEXPR_MUL:
      res = nir_fmul(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b));
      break;
   case UEXPR_FMA:
      res = nir_ffma(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b),
                     uexpr_emit(ctx, b, e->c));
      break;
   }
   e->emitted = res;
   return res;
}

static unsigned
uexpr_count_dag_ops(const struct umm_ctx *ctx, int32_t id, bool *seen)
{
   if (id < 3 || seen[id])
      return 0;
   seen[id] = true;
   const struct uexpr *e = &ctx->pool[id];
   switch (e->kind) {
   case UEXPR_DEF:
      return 0;
   case UEXPR_NEG:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen);
   case UEXPR_ADD:
   case UEXPR_MUL:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen) +
             uexpr_count_dag_ops(ctx, e->b, seen);
   case UEXPR_FMA:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen) +
             uexpr_count_dag_ops(ctx, e->b, seen) +
             uexpr_count_dag_ops(ctx, e->c, seen);
   default:
      return 0;
   }
}

static bool
scalar_lt(nir_scalar a, nir_scalar b)
{
   if (a.def->index != b.def->index)
      return a.def->index < b.def->index;
   return a.comp < b.comp;
}

static bool
aff_from_scalar(struct umm_ctx *ctx, const struct aff_entry *table,
                unsigned ssa_alloc, nir_scalar raw, struct aff_entry *out)
{
   nir_scalar s = nir_scalar_chase_movs(raw);
   if (!s.def || s.def->bit_size != 32)
      return false;

   if (s.def->num_components == 1 && s.def->index < ssa_alloc &&
       table[s.def->index].valid) {
      *out = table[s.def->index];
      return true;
   }

   if (is_preamble_movable(s.def, ctx->pm_cache, 16)) {
      int32_t u = uexpr_def(ctx, s);
      if (u < 0)
         return false;
      *out = (struct aff_entry){
         .valid = true,
         .nbasis = 0,
         .bias = u,
      };
      return true;
   }

   *out = (struct aff_entry){
      .valid = true,
      .nbasis = 1,
      .basis = {s},
      .coeff = {UEXPR_ONE},
      .bias = UEXPR_ZERO,
   };
   return true;
}

static bool
aff_scale(struct umm_ctx *ctx, const struct aff_entry *in, int32_t u,
          struct aff_entry *out)
{
   if (u < 0)
      return false;
   if (u == UEXPR_ZERO) {
      *out = (struct aff_entry){
         .valid = true,
         .nbasis = 0,
         .bias = UEXPR_ZERO,
      };
      return true;
   }

   *out = (struct aff_entry){
      .valid = true,
      .nbasis = 0,
      .bias = uexpr_mul(ctx, in->bias, u),
   };
   if (out->bias < 0)
      return false;

   for (unsigned i = 0; i < in->nbasis; ++i) {
      int32_t c = uexpr_mul(ctx, in->coeff[i], u);
      if (c < 0)
         return false;
      if (c != UEXPR_ZERO) {
         out->basis[out->nbasis] = in->basis[i];
         out->coeff[out->nbasis] = c;
         out->nbasis++;
      }
   }
   return true;
}

static bool
aff_add(struct umm_ctx *ctx, const struct aff_entry *a,
        const struct aff_entry *b, struct aff_entry *out)
{
   *out = (struct aff_entry){
      .valid = true,
      .nbasis = 0,
      .bias = uexpr_add(ctx, a->bias, b->bias),
   };
   if (out->bias < 0)
      return false;

   unsigned ia = 0, ib = 0;
   while (ia < a->nbasis || ib < b->nbasis) {
      nir_scalar key;
      int32_t c;
      if (ib == b->nbasis ||
          (ia < a->nbasis && scalar_lt(a->basis[ia], b->basis[ib]))) {
         key = a->basis[ia];
         c = a->coeff[ia++];
      } else if (ia == a->nbasis || scalar_lt(b->basis[ib], a->basis[ia])) {
         key = b->basis[ib];
         c = b->coeff[ib++];
      } else {
         key = a->basis[ia];
         c = uexpr_add(ctx, a->coeff[ia++], b->coeff[ib++]);
         if (c < 0)
            return false;
      }
      if (c == UEXPR_ZERO)
         continue;
      if (out->nbasis >= MAX_BASIS)
         return false;
      out->basis[out->nbasis] = key;
      out->coeff[out->nbasis] = c;
      out->nbasis++;
   }
   return true;
}

static unsigned
uf_find(unsigned *uf, unsigned x)
{
   while (uf[x] != x) {
      uf[x] = uf[uf[x]];
      x = uf[x];
   }
   return x;
}

static void
uf_union(unsigned *uf, unsigned a, unsigned b)
{
   a = uf_find(uf, a);
   b = uf_find(uf, b);
   if (a != b)
      uf[b] = a;
}

static unsigned
aff_eval_ops(const struct aff_entry *e)
{
   if (e->nbasis == 0)
      return 0;
   return e->nbasis;
}

/* True when a multi-basis affine node is consumed more than once AND every
 * one of its underlying basis scalars is used strictly once in the shader
 * (so no other expression can ever share or cancel any basis term). Keeping
 * such a node as an opaque single basis variable avoids replicating its terms
 * across every consumer row and preserves compact 3D/4D matrix chains
 * (e.g. M2 * (M1 * (local_pos + 16 * chunk_offset))). */
static bool
aff_is_private_multiuse_leaf(const nir_alu_instr *alu,
                             const struct aff_entry *e)
{
   if (e->nbasis < 2)
      return false;

   unsigned uses = 0;
   nir_foreach_use_including_if(u, &alu->def) {
      if (++uses >= 2)
         break;
   }
   if (uses < 2)
      return false;

   for (unsigned i = 0; i < e->nbasis; ++i) {
      nir_def *bdef = e->basis[i].def;
      if (bdef->num_components != 1)
         return false;
      if (!list_is_singular(&bdef->uses))
         return false;
   }
   return true;
}

static bool
block_has_candidate_fp32_alu(const nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;
      if (alu->op == nir_op_fneg || alu->op == nir_op_fadd ||
          alu->op == nir_op_fmul || alu->op == nir_op_ffma)
         return true;
   }
   return false;
}

static bool
opt_block(nir_block *block, unsigned ssa_alloc, struct hash_table *pm_cache,
          bool preserve_scalar_dma, struct uexpr *pool,
          struct aff_entry *table, int32_t *node_id,
          struct util_dynarray *nodes)
{
   struct umm_ctx ctx = {
      .pool = pool,
      .nr_uexpr = 3,
      .pm_cache = pm_cache,
   };

   util_dynarray_clear(nodes);

   /* Pass 1: build affine forms for single-component fast-math fp32 ALUs. */
   nir_foreach_instr(instr, block) {
      if (ctx.overflow)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;

      if (is_preamble_movable(&alu->def, pm_cache, 16))
         continue;

      struct aff_entry res = {0};
      bool ok = false;

      if (alu->op == nir_op_fneg) {
         struct aff_entry a;
         if (aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(
                                nir_get_scalar(&alu->def, 0), 0), &a) &&
             a.nbasis > 0) {
            ok = aff_scale(&ctx, &a, UEXPR_NEG_ONE, &res);
         }
      } else if (alu->op == nir_op_fadd) {
         struct aff_entry a, b;
         nir_scalar s = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 0), &a) &&
             aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 1), &b) &&
             (a.nbasis > 0 || b.nbasis > 0)) {
            ok = aff_add(&ctx, &a, &b, &res);
         }
      } else if (alu->op == nir_op_fmul) {
         struct aff_entry a, b;
         nir_scalar s = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 0), &a) &&
             aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 1), &b)) {
            if (a.nbasis == 0 && b.nbasis > 0)
               ok = aff_scale(&ctx, &b, a.bias, &res);
            else if (b.nbasis == 0 && a.nbasis > 0)
               ok = aff_scale(&ctx, &a, b.bias, &res);
         }
      } else if (alu->op == nir_op_ffma) {
         struct aff_entry a, b, c;
         nir_scalar s = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 0), &a) &&
             aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 1), &b) &&
             aff_from_scalar(&ctx, table, ssa_alloc,
                             nir_scalar_chase_alu_src(s, 2), &c)) {
            struct aff_entry prod;
            if (a.nbasis == 0 && b.nbasis > 0 &&
                aff_scale(&ctx, &b, a.bias, &prod)) {
               ok = aff_add(&ctx, &prod, &c, &res);
            } else if (b.nbasis == 0 && a.nbasis > 0 &&
                       aff_scale(&ctx, &a, b.bias, &prod)) {
               ok = aff_add(&ctx, &prod, &c, &res);
            } else if (a.nbasis == 0 && b.nbasis == 0 && c.nbasis > 0) {
               int32_t p_u = uexpr_mul(&ctx, a.bias, b.bias);
               if (p_u >= 0) {
                  prod = (struct aff_entry){
                     .valid = true,
                                 .nbasis = 0,
                     .bias = p_u,
                  };
                  ok = aff_add(&ctx, &prod, &c, &res);
               }
            }
         }
      }

      if (ok && res.nbasis > 0 && !aff_is_private_multiuse_leaf(alu, &res)) {
         /* Guard against pathological coefficient blowup. */
         uint32_t max_cost = ctx.pool[res.bias].cost;
         for (unsigned i = 0; i < res.nbasis; ++i)
            max_cost = MAX2(max_cost, ctx.pool[res.coeff[i]].cost);
         if (max_cost <= 4096) {
            table[alu->def.index] = res;
            node_id[alu->def.index] =
               (int32_t)util_dynarray_num_elements(nodes, nir_alu_instr *);
            util_dynarray_append(nodes, alu);
         }
      }
   }

   const unsigned nr_nodes = util_dynarray_num_elements(nodes, nir_alu_instr *);
   bool progress = false;
   if (nr_nodes < 6 || ctx.overflow)
      goto cleanup;

   /* Pass 2: group matched divergent affine nodes into weakly connected
    * components (edges between matched nodes in this block). */
   unsigned *uf = malloc(nr_nodes * sizeof(*uf));
   bool *is_sink = calloc(nr_nodes, sizeof(*is_sink));
   if (!uf || !is_sink) {
      free(is_sink);
      free(uf);
      goto cleanup;
   }
   for (unsigned i = 0; i < nr_nodes; ++i)
      uf[i] = i;

   nir_alu_instr **arr = util_dynarray_begin(nodes);
   for (unsigned i = 0; i < nr_nodes; ++i) {
      nir_alu_instr *alu = arr[i];
      nir_scalar s = nir_get_scalar(&alu->def, 0);
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned k = 0; k < nsrcs; ++k) {
         nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, k));
         if (src.def->num_components == 1 && src.def->index < ssa_alloc &&
             node_id[src.def->index] >= 0) {
            uf_union(uf, i, (unsigned)node_id[src.def->index]);
         }
      }

      /* A node is a sink if any of its uses is outside the matched set. */
      nir_foreach_use_including_if(u, &alu->def) {
         if (nir_src_is_if(u)) {
            is_sink[i] = true;
            break;
         }
         nir_instr *ui = nir_src_use_instr(u);
         nir_def *udef = nir_instr_def(ui);
         if (!udef || udef->index >= ssa_alloc || node_id[udef->index] < 0) {
            is_sink[i] = true;
            break;
         }
      }
   }

   /* Pass 3: evaluate each component for strict divergent ALU savings. */
   bool *visited = calloc(nr_nodes, sizeof(*visited));
   bool *emit_sink = calloc(nr_nodes, sizeof(*emit_sink));
   if (!visited || !emit_sink) {
      free(emit_sink);
      free(visited);
      free(is_sink);
      free(uf);
      goto cleanup;
   }

   for (unsigned i = 0; i < nr_nodes; ++i) {
      unsigned root = uf_find(uf, i);
      if (visited[root])
         continue;
      visited[root] = true;

      unsigned old_ops = 0;
      unsigned new_ops = 0;
      unsigned nr_sinks = 0;
      unsigned max_nbasis = 0;

      for (unsigned j = 0; j < nr_nodes; ++j) {
         if (uf_find(uf, j) != root)
            continue;
         old_ops++;
         if (is_sink[j]) {
            const struct aff_entry *e = &table[arr[j]->def.index];
            nr_sinks++;
            max_nbasis = MAX2(max_nbasis, e->nbasis);
            new_ops += aff_eval_ops(e);
         }
      }

      /* Require a multi-component divergent basis (nbasis >= 2) so scalar
       * single-input chains keep pure forwarding preambles (e.g. G17P uniform
       * DMA promotion) while 2D/3D/4D affine matrix chains collapse. */
      if (nr_sinks == 0 || nr_sinks > 16 ||
          (preserve_scalar_dma && max_nbasis < 2) ||
          old_ops < new_ops + 4)
         continue;

      /* Count exact unique uniform DAG ops emitted into the preamble (shared
       * intermediate matrix products are only emitted once) and the distinct
       * synthesized uniform outputs handed from the preamble to the main
       * shader. Skip components that synthesize more than 2x as many brand-new
       * preamble uniform scalars as divergent ALU ops they eliminate: when the
       * uniform file is tight or saturated, unhoisted or high-uniform
       * coefficients spill back into main-shader ALU/copies and bloat code. */
      bool *seen = calloc(ctx.nr_uexpr, sizeof(*seen));
      bool *seen_out = calloc(ctx.nr_uexpr, sizeof(*seen_out));
      if (!seen || !seen_out) {
         free(seen_out);
         free(seen);
         continue;
      }
      unsigned dag_uexpr_ops = 0;
      unsigned new_uexpr_outputs = 0;
      for (unsigned j = 0; j < nr_nodes; ++j) {
         if (uf_find(uf, j) != root || !is_sink[j])
            continue;
         const struct aff_entry *e = &table[arr[j]->def.index];
         dag_uexpr_ops += uexpr_count_dag_ops(&ctx, e->bias, seen);
         if (e->bias >= 3 && ctx.pool[e->bias].kind != UEXPR_DEF &&
             !seen_out[e->bias]) {
            seen_out[e->bias] = true;
            new_uexpr_outputs++;
         }
         for (unsigned b = 0; b < e->nbasis; ++b) {
            int32_t cid = e->coeff[b];
            dag_uexpr_ops += uexpr_count_dag_ops(&ctx, cid, seen);
            if (cid >= 3 && ctx.pool[cid].kind != UEXPR_DEF && !seen_out[cid]) {
               seen_out[cid] = true;
               new_uexpr_outputs++;
            }
         }
      }
      free(seen_out);
      free(seen);
      if (dag_uexpr_ops > 512 ||
          (new_uexpr_outputs > 24u &&
           new_uexpr_outputs > 2u * (old_ops - new_ops)))
         continue;

      for (unsigned j = 0; j < nr_nodes; ++j) {
         if (uf_find(uf, j) == root && is_sink[j])
            emit_sink[j] = true;
      }
   }

   /* Pass 4: emit all winning sinks in a single strict forward program-order
    * sweep across the block so lazily emitted uexprs always dominate later
    * sinks even when shared across multiple components. */
   for (unsigned j = 0; j < nr_nodes; ++j) {
      if (!emit_sink[j])
         continue;

      nir_alu_instr *alu = arr[j];
      const struct aff_entry *e = &table[alu->def.index];
      nir_builder b = nir_builder_at(nir_before_instr(&alu->instr));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *acc = NULL;
      if (e->bias != UEXPR_ZERO)
         acc = uexpr_emit(&ctx, &b, e->bias);

      for (unsigned k = 0; k < e->nbasis; ++k) {
         nir_def *v = nir_channel(&b, e->basis[k].def, e->basis[k].comp);
         int32_t cid = e->coeff[k];
         if (!acc) {
            if (cid == UEXPR_ONE)
               acc = v;
            else if (cid == UEXPR_NEG_ONE)
               acc = nir_fneg(&b, v);
            else
               acc = nir_fmul(&b, uexpr_emit(&ctx, &b, cid), v);
         } else {
            if (cid == UEXPR_ONE)
               acc = nir_fadd(&b, v, acc);
            else if (cid == UEXPR_NEG_ONE)
               acc = nir_fadd(&b, nir_fneg(&b, v), acc);
            else
               acc = nir_ffma(&b, uexpr_emit(&ctx, &b, cid), v, acc);
         }
      }

      assert(acc != NULL);
      nir_def_rewrite_uses(&alu->def, acc);
      progress = true;
   }

   free(emit_sink);
   free(visited);
   free(is_sink);
   free(uf);

cleanup:
   /* Clear only the entries written for this block so multi-block shaders stay
    * O(instructions) instead of O(blocks * ssa_alloc). */
   util_dynarray_foreach(nodes, nir_alu_instr *, alup) {
      const unsigned idx = (*alup)->def.index;
      table[idx].valid = false;
      node_id[idx] = -1;
   }
   pool[UEXPR_ZERO].emitted = NULL;
   pool[UEXPR_ONE].emitted = NULL;
   pool[UEXPR_NEG_ONE].emitted = NULL;
   if (ctx.nr_uexpr > 3)
      memset(pool + 3, 0, (ctx.nr_uexpr - 3) * sizeof(*pool));
   return progress;
}

bool
agx_nir_opt_uniform_matmul(nir_shader *shader, bool preserve_scalar_dma)
{
   struct hash_table *pm_cache = NULL;
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      unsigned ssa_alloc = 0;
      bool impl_progress = false;

      struct uexpr *pool = NULL;
      struct aff_entry *table = NULL;
      int32_t *node_id = NULL;
      struct util_dynarray nodes = UTIL_DYNARRAY_INIT;

      nir_foreach_block(block, impl) {
         if (!block_has_candidate_fp32_alu(block))
            continue;

         if (!pool) {
            nir_index_ssa_defs(impl);
            ssa_alloc = impl->ssa_alloc;
            if (!pm_cache)
               pm_cache = _mesa_pointer_hash_table_create(NULL);
            pool = calloc(MAX_UEXPR, sizeof(*pool));
            table = calloc(ssa_alloc, sizeof(*table));
            node_id = malloc(ssa_alloc * sizeof(*node_id));
            if (!pool || !table || !node_id) {
               free(node_id);
               free(table);
               free(pool);
               pool = NULL;
               table = NULL;
               node_id = NULL;
               break;
            }
            pool[UEXPR_ZERO].kind = UEXPR_ZERO;
            pool[UEXPR_ONE].kind = UEXPR_ONE;
            pool[UEXPR_NEG_ONE].kind = UEXPR_NEG_ONE;
            memset(node_id, -1, ssa_alloc * sizeof(*node_id));
         }

         impl_progress |= opt_block(block, ssa_alloc, pm_cache,
                                    preserve_scalar_dma, pool, table, node_id,
                                    &nodes);
      }

      util_dynarray_fini(&nodes);
      free(node_id);
      free(table);
      free(pool);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   if (pm_cache)
      _mesa_hash_table_destroy(pm_cache, NULL);
   return progress;
}
