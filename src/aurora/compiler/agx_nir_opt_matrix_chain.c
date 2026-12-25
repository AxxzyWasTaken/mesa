/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

/*
 * Reorder matrix chains so vectors are transformed one matrix at a time.
 *
 * Instanced vertex shaders commonly fetch a model matrix M per instance, form
 * the product U * M with a uniform view-projection U, and use that product for
 * a single vector:
 *
 *    P = (U * M) * v           4x4x4 + 4x4 = 80 multiply-adds
 *    P = U * (M * v)           4x4   + 4x4 = 32 multiply-adds
 *
 * U * M depends on the instance so it cannot move to the preamble. In sums of
 * products, a row of P is
 *
 *    P_i = sum_j (sum_k U_ik M_kj) v_j = sum_k U_ik (sum_j M_kj v_j)
 *
 * where x_k = sum_j M_kj v_j does not depend on the row. The pass looks for
 * that shape in scalars, so it does not care whether the frontend produced
 * vectors, dot products or scalar chains, nor which operand is transposed. The
 * factors U_ik are the ones that recur in several columns of one row. Two
 * things make the inner sums x_k cheap: at least two rows share them, or they
 * are uniform (U2 * (U1 * x) = (U2 * U1) * x, computed in the preamble).
 * Blending bone matrices has the same shape with neither property and is left
 * alone.
 *
 * Precision. (U * M) * v adds up the two translations once per instance, while
 * M * v rounds every vertex at the magnitude of its world position. Far from
 * the origin, that would make vertices jitter where the original does not. So
 * the translation column stays composed,
 *
 *    P = U * (M_linear * v) + (U * M_translation) * v_w
 *
 * unless its elements are sums themselves: an application that adds a camera
 * offset to the translation before using the matrix already works in small
 * coordinates, and its sum is never split.
 *
 * Invariance. Position must come out the same in every shader that computes it
 * the same way. A single row does not tell whether it is worth it: with a
 * uniform vector u, a row of T * (V * u) looks like one of (U * M) * v, but no
 * other row shares its inner sums. So the rows next to it have a say. For a
 * scalar that position is computed from, only such rows and such uses count,
 * because they are in every shader with the same position. Whatever a shader
 * does for its other outputs never matters, nor do SSA indices or where the
 * blocks of other outputs split the code, and the terms keep their evaluation
 * order. Rows of other outputs may look at the ones of position, not the other
 * way around.
 *
 * Variables hide which scalars those are, so rows that reach position through
 * one wait for nir_lower_vars_to_ssa(). Other outputs marked invariant keep
 * their math, except for what they have in common with position.
 *
 * The pass has to run before nir_propagate_invariant() and
 * agx_nir_preserve_position_order() mark these instructions, and before linking
 * can remove anything. It never touches NoContraction arithmetic, which is
 * already exact by then.
 *
 * The price is that a product which stays alive for another reason is not
 * noticed: such a vector costs more than before.
 *
 * Other stages are free to look at the users. There, a product that stays alive
 * is no gain, and agx_nir_opt_uniform_matmul() composes uniform matrices later,
 * when it knows how many uniforms are left.
 */

#define MAX_OUTER   12
#define MAX_INNER   8
#define MAX_FACTORS 8

/* Multiply-adds a group of rows has to save */
#define MIN_SAVED 4

/* a * b, or just a if b.def is NULL */
struct mc_term {
   nir_scalar a, b;

   /* Channels the operands were read from, before looking through copies */
   uint8_t channel_a, channel_b;
};

struct mc_sum {
   unsigned count;
   struct mc_term terms[MAX_OUTER];
};

/* One element of an inner sum: matrix element times vector element. Either is
 * NULL if it is one. */
struct mc_inner {
   unsigned count;
   struct mc_term terms[MAX_OUTER];

   /* First node of the control flow list that computes this sum */
   nir_cf_node *list;
   bool uniform;

   /* Number of rows using this sum, how many of them are rows of position, and
    * the last one counted */
   unsigned rows, position_rows;
   uint32_t last_row;

   /* Next inner sum with the same hash, or -1 */
   int32_t next;

   nir_def *def;
};

struct mc_match {
   nir_scalar root;
   uint32_t row;

   /* Position is computed from this row */
   bool position;

   unsigned nr_factors;
   nir_scalar factors[MAX_FACTORS];
   int32_t inner[MAX_FACTORS];

   /* Products of the row that stay as they are */
   struct mc_sum rest;

   /* Composed translation, summed on its own before it is added */
   struct mc_sum translation;

   /* Matrix elements this row stops using, with their instruction count */
   unsigned nr_removed;
   nir_scalar removed[MAX_OUTER];
   uint8_t removed_ops[MAX_OUTER];

   unsigned ops_before;
};

enum {
   MC_VARYING = BITFIELD_BIT(0),
   MC_UNIFORM = BITFIELD_BIT(1),

   /* Part of the outer sum of a row that may be rewritten */
   MC_OUTER = BITFIELD_BIT(2),
};

/* What a scalar is used for */
enum mc_use {
   /* Position is computed from it, without any variable in between */
   MC_POSITION,

   /* Position may be computed from it, through a variable that can hold other
    * values too, or another invariant output is */
   MC_KEEP,

   MC_NUM_USES,
};

struct mc_ctx {
   nir_function_impl *impl;

   /* The stage computes positions */
   bool position;

   uint8_t *flags;

   /* Components with each use, by SSA index. NULL without a position. */
   nir_component_mask_t *uses[MC_NUM_USES];

   /* Variables read to compute position or another invariant output */
   struct set *kept_vars;

   struct util_dynarray matches;
   struct util_dynarray inners;
   struct hash_table_u64 *inner_ht;

   /* Rewritten scalars, by key */
   struct hash_table_u64 *remap;
};

static inline uint64_t
scalar_key(nir_scalar s)
{
   if (!s.def)
      return BITFIELD64_BIT(62);

   /* Constants are not uniqued this early, so compare them by value */
   if (nir_scalar_is_const(s))
      return BITFIELD64_BIT(63) | nir_scalar_as_uint(s);

   return ((uint64_t)s.def->index << 4) | s.comp;
}

static inline bool
scalar_same(nir_scalar a, nir_scalar b)
{
   return scalar_key(a) == scalar_key(b);
}

static inline bool
is_float_const(nir_scalar s, float f)
{
   return s.def && nir_scalar_is_const(s) && nir_scalar_as_float(s) == f;
}

static bool
is_sum_op(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_ffma || op == nir_op_ffma_weak ||
          op == nir_op_fdot2 || op == nir_op_fdot3 || op == nir_op_fdot4;
}

/* The instruction computing s if we are free to reorder it */
static nir_alu_instr *
as_free_alu(nir_scalar s)
{
   if (!s.def || s.def->bit_size != 32 || !nir_scalar_is_alu(s))
      return NULL;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   return alu->fp_math_ctrl == nir_fp_fast_math ? alu : NULL;
}

static bool
is_free_sum(nir_scalar s)
{
   nir_alu_instr *alu = as_free_alu(s);
   return alu && is_sum_op(alu->op);
}

static bool
sum_push_channels(struct mc_sum *sum, unsigned max, nir_scalar a, nir_scalar b,
                  uint8_t channel_a, uint8_t channel_b)
{
   /* Keep "times one" implicit. Zero contributes nothing. */
   if (is_float_const(a, 0.0f) || is_float_const(b, 0.0f))
      return true;

   if (b.def && is_float_const(a, 1.0f)) {
      a = b;
      channel_a = channel_b;
      b = (nir_scalar){0};
   } else if (is_float_const(b, 1.0f)) {
      b = (nir_scalar){0};
   }

   if (sum->count >= max)
      return false;

   sum->terms[sum->count++] = (struct mc_term){a, b, channel_a, channel_b};
   return true;
}

static bool
sum_push(struct mc_sum *sum, unsigned max, nir_scalar a, nir_scalar b)
{
   return sum_push_channels(sum, max, a, b, 0, 0);
}

static bool
sum_push_product(struct mc_sum *sum, unsigned max, nir_scalar s)
{
   const nir_alu_instr *alu = nir_def_as_alu(s.def);

   return sum_push_channels(sum, max, nir_scalar_chase_alu_src(s, 0),
                            nir_scalar_chase_alu_src(s, 1),
                            alu->src[0].swizzle[s.comp],
                            alu->src[1].swizzle[s.comp]);
}

/* Append the terms of s in the order they are evaluated */
static bool
sum_collect(struct mc_sum *sum, unsigned max, nir_scalar s, unsigned depth)
{
   nir_alu_instr *alu = depth ? as_free_alu(s) : NULL;

   if (alu) {
      switch (alu->op) {
      case nir_op_fadd:
         return sum_collect(sum, max, nir_scalar_chase_alu_src(s, 0),
                            depth - 1) &&
                sum_collect(sum, max, nir_scalar_chase_alu_src(s, 1),
                            depth - 1);

      case nir_op_ffma:
      case nir_op_ffma_weak:
         return sum_collect(sum, max, nir_scalar_chase_alu_src(s, 2),
                            depth - 1) &&
                sum_push_product(sum, max, s);

      case nir_op_fmul:
         return sum_push_product(sum, max, s);

      case nir_op_fdot2:
      case nir_op_fdot3:
      case nir_op_fdot4:
         for (unsigned i = 0; i < nir_op_infos[alu->op].input_sizes[0]; ++i) {
            if (!sum_push_channels(sum, max,
                                   nir_scalar_resolved(alu->src[0].src.ssa,
                                                       alu->src[0].swizzle[i]),
                                   nir_scalar_resolved(alu->src[1].src.ssa,
                                                       alu->src[1].swizzle[i]),
                                   alu->src[0].swizzle[i],
                                   alu->src[1].swizzle[i]))
               return false;
         }
         return true;

      default:
         break;
      }
   }

   return sum_push(sum, max, s, (nir_scalar){0});
}

static unsigned
sum_ops(const struct mc_sum *sum)
{
   unsigned singles = 0;
   for (unsigned i = 0; i < sum->count; ++i)
      singles += !sum->terms[i].b.def;

   /* Every product is a multiply-add. The first single term is an addend. */
   return sum->count - MIN2(singles, 1);
}

static bool
is_varying_intrinsic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_vertex_id_zero_base:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_invocation_id:
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_tess_coord_xy:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_global_invocation_index:
      return true;

   case nir_intrinsic_load_deref: {
      nir_variable *var = nir_intrinsic_get_var(intr, 0);
      if (!var)
         return false;
      if (var->data.mode == nir_var_shader_in)
         return true;
      if (var->data.mode != nir_var_system_value)
         return false;

      switch (var->data.location) {
      case SYSTEM_VALUE_VERTEX_ID:
      case SYSTEM_VALUE_VERTEX_ID_ZERO_BASE:
      case SYSTEM_VALUE_INSTANCE_ID:
      case SYSTEM_VALUE_INSTANCE_INDEX:
      case SYSTEM_VALUE_PRIMITIVE_ID:
      case SYSTEM_VALUE_INVOCATION_ID:
      case SYSTEM_VALUE_TESS_COORD:
      case SYSTEM_VALUE_FRAG_COORD:
      case SYSTEM_VALUE_LOCAL_INVOCATION_ID:
      case SYSTEM_VALUE_LOCAL_INVOCATION_INDEX:
      case SYSTEM_VALUE_GLOBAL_INVOCATION_ID:
      case SYSTEM_VALUE_GLOBAL_INVOCATION_INDEX:
         return true;
      default:
         return false;
      }
   }

   default:
      return false;
   }
}

/* Loads the preamble can do if their sources are uniform */
static bool
is_uniform_intrinsic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;

   case nir_intrinsic_load_deref: {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      return nir_deref_mode_must_be(deref, nir_var_mem_ubo |
                                              nir_var_mem_push_const |
                                              nir_var_mem_constant);
   }

   default:
      return false;
   }
}

struct mc_src_state {
   const uint8_t *flags;
   uint8_t any, all;
};

static bool
gather_src(nir_src *src, void *data)
{
   struct mc_src_state *state = data;
   uint8_t flags = state->flags[src->ssa->index];
   state->any |= flags;
   state->all &= flags;
   return true;
}

/*
 * A value is varying if it is known to depend on the invocation, and uniform
 * if the preamble can compute it for sure. In between, assume whatever keeps
 * the shader as it is.
 */
static void
gather_flags(struct mc_ctx *ctx)
{
   nir_foreach_block(block, ctx->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         struct mc_src_state state = {.flags = ctx->flags, .all = MC_UNIFORM};
         nir_foreach_src(instr, gather_src, &state);

         bool varying = state.any & MC_VARYING;
         bool uniform = state.all & MC_UNIFORM;

         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_alu:
         case nir_instr_type_deref:
            break;

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            varying |= is_varying_intrinsic(intr);
            uniform &= is_uniform_intrinsic(intr);
            break;
         }

         case nir_instr_type_phi: {
            nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
            if (prev && prev->type == nir_cf_node_if) {
               nir_def *cond = nir_cf_node_as_if(prev)->condition.ssa;
               varying |= ctx->flags[cond->index] & MC_VARYING;
            }
            uniform = false;
            break;
         }

         default:
            uniform = false;
            break;
         }

         ctx->flags[def->index] = (varying ? MC_VARYING : 0) |
                                  (uniform && !varying ? MC_UNIFORM : 0);
      }
   }
}

static nir_loop *
innermost_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }

   return NULL;
}

/* Channels of a source that some components of the result are computed from */
static nir_component_mask_t
alu_src_channels(const nir_alu_instr *alu, unsigned src,
                 nir_component_mask_t comps)
{
   const uint8_t *swizzle = alu->src[src].swizzle;
   const unsigned size = nir_op_infos[alu->op].input_sizes[src];
   nir_component_mask_t channels = 0;

   if (nir_op_is_vec(alu->op))
      return comps & BITFIELD_BIT(src) ? BITFIELD_BIT(swizzle[0]) : 0;

   for (unsigned c = 0; c < (size ? size : alu->def.num_components); ++c) {
      if (size ? comps != 0 : comps & BITFIELD_BIT(c))
         channels |= BITFIELD_BIT(swizzle[c]);
   }

   return channels;
}

/* Components of the result with a use. For instructions without a result, it
 * tells whether they store a value with that use. */
static nir_component_mask_t
instr_uses(const struct mc_ctx *ctx, nir_instr *instr, enum mc_use use)
{
   nir_def *def = nir_instr_def(instr);
   if (def)
      return ctx->uses[use][def->index];
   if (instr->type != nir_instr_type_intrinsic)
      return 0;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_deref &&
       intr->intrinsic != nir_intrinsic_copy_deref)
      return 0;

   /* Without a variable, this is memory that others can write as well. What
    * position reads from there is an input. */
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var)
      return 0;

   bool used;
   if (use == MC_POSITION) {
      used = var->data.mode == nir_var_shader_out &&
             var->data.location == VARYING_SLOT_POS;
   } else {
      used = var->data.invariant || _mesa_set_search(ctx->kept_vars, var);
   }

   return used ? (nir_component_mask_t)~0 : 0;
}

struct mc_trace {
   struct mc_ctx *ctx;
   enum mc_use use;
   bool progress;
};

static void
trace_def(struct mc_trace *trace, nir_def *def, nir_component_mask_t comps)
{
   nir_component_mask_t *uses = &trace->ctx->uses[trace->use][def->index];
   trace->progress |= (comps & ~*uses) != 0;
   *uses |= comps;
}

static bool
trace_src(nir_src *src, void *data)
{
   trace_def(data, src->ssa, nir_component_mask(src->ssa->num_components));
   return true;
}

/* Conditions between a node and one of its parents, or all if that is NULL */
static void
trace_conditions(struct mc_trace *trace, nir_cf_node *node,
                 const nir_cf_node *parent)
{
   for (nir_cf_node *n = node->parent; n != parent; n = n->parent) {
      if (n->type == nir_cf_node_if)
         trace_def(trace, nir_cf_node_as_if(n)->condition.ssa, 1);
   }
}

/* Everything that decides whether, and how often, a block runs */
static void
trace_control(struct mc_trace *trace, nir_block *block)
{
   trace_conditions(trace, &block->cf_node, NULL);

   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type != nir_cf_node_loop)
         continue;

      nir_foreach_block_in_cf_node(jump, n) {
         if (nir_block_ends_in_jump(jump) &&
             innermost_loop(jump) == nir_cf_node_as_loop(n))
            trace_conditions(trace, &jump->cf_node, n);
      }
   }
}

static void
trace_instr(struct mc_trace *trace, nir_instr *instr,
            nir_component_mask_t comps)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         trace_def(trace, alu->src[i].src.ssa, alu_src_channels(alu, i, comps));
      return;
   }

   if (instr->type == nir_instr_type_phi) {
      nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
         trace_def(trace, src->src.ssa, comps);
         trace_control(trace, src->pred);
      }
      return;
   }

   nir_intrinsic_instr *intr = instr->type == nir_instr_type_intrinsic
                                  ? nir_instr_as_intrinsic(instr)
                                  : NULL;
   if (intr && intr->intrinsic == nir_intrinsic_store_deref) {
      trace_src(&intr->src[0], trace);
      trace_def(trace, intr->src[1].ssa, nir_intrinsic_write_mask(intr));
      return;
   }

   nir_foreach_src(instr, trace_src, trace);
   if (!intr)
      return;

   nir_variable *var = NULL;
   if (intr->intrinsic == nir_intrinsic_load_deref)
      var = nir_intrinsic_get_var(intr, 0);
   else if (intr->intrinsic == nir_intrinsic_copy_deref)
      var = nir_intrinsic_get_var(intr, 1);

   if (var && !_mesa_set_search(trace->ctx->kept_vars, var)) {
      _mesa_set_add(trace->ctx->kept_vars, var);
      trace->progress = true;
   }
}

/* Find out what position is computed from. Going backwards finds all of it at
 * once, except for what comes around in a loop. */
static void
gather_uses(struct mc_ctx *ctx)
{
   struct mc_trace trace = {.ctx = ctx};

   do {
      trace.progress = false;

      nir_foreach_block_reverse(block, ctx->impl) {
         bool used[MC_NUM_USES] = {false};

         nir_foreach_instr_reverse(instr, block) {
            for (trace.use = 0; trace.use < MC_NUM_USES; ++trace.use) {
               nir_component_mask_t comps = instr_uses(ctx, instr, trace.use);
               if (!comps)
                  continue;

               trace_instr(&trace, instr, comps);
               used[trace.use] = true;
            }
         }

         for (trace.use = 0; trace.use < MC_NUM_USES; ++trace.use) {
            if (used[trace.use])
               trace_control(&trace, block);
         }
      }
   } while (trace.progress);
}

static bool
has_use(const struct mc_ctx *ctx, nir_scalar s, enum mc_use use)
{
   return ctx->uses[use] &&
          (ctx->uses[use][s.def->index] & BITFIELD_BIT(s.comp));
}

static bool
has_flag(const struct mc_ctx *ctx, nir_scalar s, uint8_t flag)
{
   return !s.def ? flag == MC_UNIFORM : ctx->flags[s.def->index] & flag;
}

static bool
in_same_loop(nir_scalar a, nir_scalar b)
{
   nir_block *x = nir_def_instr(a.def)->block;
   nir_block *y = nir_def_instr(b.def)->block;

   return x == y || innermost_loop(x) == innermost_loop(y);
}

static int
find_factor(const nir_scalar *factors, unsigned count, nir_scalar s)
{
   for (unsigned i = 0; i < count; ++i) {
      if (s.def && scalar_same(factors[i], s))
         return i;
   }

   return -1;
}

struct mc_row {
   nir_scalar root;
   struct mc_sum outer;

   /* Expansion of either operand of each outer term, empty if there is none */
   struct mc_sum expand[MAX_OUTER][2];
};

static bool
sum_has_factor(const struct mc_sum *sum, nir_scalar s)
{
   for (unsigned i = 0; i < sum->count; ++i) {
      if (scalar_same(sum->terms[i].a, s) ||
          (sum->terms[i].b.def && scalar_same(sum->terms[i].b, s)))
         return true;
   }

   return false;
}

/* Collect the factors of an expansion recurring in other terms of the row */
static unsigned
common_factors(const struct mc_row *row, unsigned term, unsigned side,
               nir_scalar *factors)
{
   const struct mc_sum *seed = &row->expand[term][side];
   unsigned count = 0;

   for (unsigned i = 0; i < seed->count; ++i) {
      for (unsigned s = 0; s < 2; ++s) {
         nir_scalar f = s ? seed->terms[i].b : seed->terms[i].a;
         if (!f.def || nir_scalar_is_const(f) ||
             find_factor(factors, count, f) >= 0)
            continue;

         bool recurs = false;
         for (unsigned t = 0; t < row->outer.count && !recurs; ++t) {
            recurs = t != term && (sum_has_factor(&row->expand[t][0], f) ||
                                   sum_has_factor(&row->expand[t][1], f));
         }

         if (!recurs)
            continue;
         if (count == MAX_FACTORS)
            return 0;

         factors[count++] = f;
      }
   }

   return count;
}

/* Whether every product of the sum has exactly one of the factors */
static bool
sum_factors(const struct mc_sum *sum, const nir_scalar *factors, unsigned count)
{
   unsigned found = 0;

   for (unsigned i = 0; i < sum->count; ++i) {
      bool a = find_factor(factors, count, sum->terms[i].a) >= 0;
      bool b = find_factor(factors, count, sum->terms[i].b) >= 0;

      if ((a && b) || (!a && !b && sum->terms[i].b.def))
         return false;

      found += a || b;
   }

   return found > 0;
}

/* A value plus something that is the same for all invocations, such as the
 * position of the camera. Blending matrices gives sums too, but not these. */
static bool
is_offset(const struct mc_ctx *ctx, nir_scalar s)
{
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   return (op == nir_op_fadd || op == nir_op_fsub) &&
          !(has_flag(ctx, nir_scalar_chase_alu_src(s, 0), MC_VARYING) &&
            has_flag(ctx, nir_scalar_chase_alu_src(s, 1), MC_VARYING));
}

/* Whether the application rebased the column, which makes it a translation */
static bool
is_rebased(const struct mc_ctx *ctx, const struct mc_sum *column,
           const nir_scalar *factors, unsigned count)
{
   unsigned offsets = 0;
   for (unsigned i = 0; i < column->count; ++i) {
      bool a = find_factor(factors, count, column->terms[i].a) >= 0;
      offsets += is_offset(ctx, a ? column->terms[i].b : column->terms[i].a);
   }

   return offsets >= 2;
}

/* The outer term whose translation has to stay composed, or -1 if none has */
static int
find_translation(const struct mc_ctx *ctx, const struct mc_row *row,
                 const int8_t *sides, const nir_scalar *factors, unsigned count)
{
   unsigned columns = 0, channels = 0;
   int first = -1, last = -1, w = -1, one = -1;

   for (unsigned t = 0; t < row->outer.count; ++t) {
      if (sides[t] < 0)
         continue;
      if (is_rebased(ctx, &row->expand[t][sides[t]], factors, count))
         return -1;

      const struct mc_term *term = &row->outer.terms[t];
      nir_scalar v = sides[t] ? term->a : term->b;
      unsigned channel = sides[t] ? term->channel_a : term->channel_b;
      if (!v.def || nir_scalar_is_const(v))
         one = t;

      channels |= BITFIELD_BIT(channel);
      if (channel == 3)
         w = t;

      if (first < 0)
         first = t;

      last = t;
      columns++;
   }

   if (one >= 0)
      return one;
   if (columns < 4)
      return -1;
   if (channels == 0xf)
      return w;

   /* The elements have been loaded one by one, so go by the order. Products of
    * SPIR-V matrices compute whole columns, and spirv_to_nir() starts at the
    * last one. Scalar chains and dot products start at the first. */
   nir_alu_instr *root = nir_def_as_alu(row->root.def);
   return root->def.num_components > 1 ? first : last;
}

/* Whether factoring the row multiplies two uniform matrices */
static bool
composes_uniforms(const struct mc_ctx *ctx, const struct mc_row *row,
                  const int8_t *sides, const nir_scalar *factors,
                  unsigned count)
{
   for (unsigned t = 0; t < row->outer.count; ++t) {
      if (sides[t] < 0)
         continue;

      const struct mc_term *term = &row->outer.terms[t];
      const struct mc_sum *e = &row->expand[t][sides[t]];
      if (!has_flag(ctx, sides[t] ? term->a : term->b, MC_UNIFORM))
         return false;

      for (unsigned i = 0; i < e->count; ++i) {
         bool a = find_factor(factors, count, e->terms[i].a) >= 0;
         if (!has_flag(ctx, a ? e->terms[i].b : e->terms[i].a, MC_UNIFORM))
            return false;
      }
   }

   return true;
}

/* Blocks of a control flow list run together, and each dominates the ones after
 * it. So they can share sums, however often others split the list. */
static nir_cf_node *
first_in_list(nir_cf_node *node)
{
   for (nir_cf_node *prev; (prev = nir_cf_node_prev(node));)
      node = prev;

   return node;
}

static int32_t
get_inner(struct mc_ctx *ctx, const struct mc_sum *sum, nir_cf_node *list,
          uint32_t row, bool position)
{
   uint64_t hash = (uintptr_t)list;
   bool uniform = ctx->position;
   for (unsigned i = 0; i < sum->count; ++i) {
      hash = (hash ^ scalar_key(sum->terms[i].a)) * 0x9e3779b97f4a7c15ull;
      hash = ((hash >> 29) ^ scalar_key(sum->terms[i].b)) *
             0xbf58476d1ce4e5b9ull;
      uniform &= has_flag(ctx, sum->terms[i].a, MC_UNIFORM) &&
                 has_flag(ctx, sum->terms[i].b, MC_UNIFORM);
   }
   hash ^= hash >> 32;

   /* The table holds the index plus one */
   uintptr_t head = (uintptr_t)_mesa_hash_table_u64_search(ctx->inner_ht, hash);

   for (int32_t i = (int32_t)head - 1; i >= 0;) {
      struct mc_inner *it =
         util_dynarray_element(&ctx->inners, struct mc_inner, i);
      bool same = it->count == sum->count && it->list == list;
      for (unsigned t = 0; t < sum->count && same; ++t) {
         same = scalar_same(it->terms[t].a, sum->terms[t].a) &&
                scalar_same(it->terms[t].b, sum->terms[t].b);
      }

      if (same) {
         if (it->last_row != row) {
            it->last_row = row;
            it->rows++;
            it->position_rows += position;
         }
         return i;
      }

      i = it->next;
   }

   struct mc_inner inner = {
      .count = sum->count,
      .list = list,
      .uniform = uniform,
      .rows = 1,
      .position_rows = position,
      .last_row = row,
      .next = (int32_t)head - 1,
   };
   memcpy(inner.terms, sum->terms, sum->count * sizeof(sum->terms[0]));

   int32_t id = util_dynarray_num_elements(&ctx->inners, struct mc_inner);
   util_dynarray_append(&ctx->inners, inner);
   _mesa_hash_table_u64_insert(ctx->inner_ht, hash, (void *)(uintptr_t)(id + 1));
   return id;
}

/* Rewrite the row around the given factors */
static bool
match_factors(struct mc_ctx *ctx, const struct mc_row *row, uint32_t row_index,
              const nir_scalar *factors, unsigned count)
{
   struct mc_match m = {
      .root = row->root,
      .row = row_index,
      .position = has_use(ctx, row->root, MC_POSITION),
      .nr_factors = count,
      .ops_before = sum_ops(&row->outer),
   };
   struct mc_sum inner[MAX_FACTORS] = {0};
   int8_t sides[MAX_OUTER];
   unsigned columns = 0;

   for (unsigned t = 0; t < row->outer.count; ++t) {
      sides[t] = -1;
      for (unsigned s = 0; s < 2 && sides[t] < 0; ++s) {
         if (row->expand[t][s].count &&
             sum_factors(&row->expand[t][s], factors, count))
            sides[t] = s;
      }
      columns += sides[t] >= 0;
   }

   if (columns < 2)
      return false;

   /* Products with a factor outside of the expansions are a translation: the
    * vector element is one and has been folded. */
   struct mc_sum direct = {0};
   for (unsigned t = 0; t < row->outer.count; ++t) {
      const struct mc_term *term = &row->outer.terms[t];
      if (sides[t] >= 0)
         continue;

      bool a = find_factor(factors, count, term->a) >= 0;
      bool b = find_factor(factors, count, term->b) >= 0;
      if (a && b)
         return false;

      if (a || b) {
         direct.terms[direct.count++] =
            a ? *term : (struct mc_term){term->b, term->a};
      } else {
         m.rest.terms[m.rest.count++] = *term;
      }
   }

   /* Decide what to do with the translation. The preamble multiplies uniform
    * matrices once per draw, which rounds all vertices alike. */
   if (composes_uniforms(ctx, row, sides, factors, count)) {
      /* Nothing to protect */
   } else if (direct.count) {
      if (!is_rebased(ctx, &direct, factors, count)) {
         m.translation = direct;
         direct.count = 0;
      }
   } else {
      int t = find_translation(ctx, row, sides, factors, count);
      if (t >= 0) {
         m.rest.terms[m.rest.count++] = row->outer.terms[t];
         sides[t] = -1;
         if (--columns < 2)
            return false;
      }
   }

   for (unsigned t = 0; t < row->outer.count; ++t) {
      if (sides[t] < 0)
         continue;

      const struct mc_term *term = &row->outer.terms[t];
      const struct mc_sum *e = &row->expand[t][sides[t]];
      nir_scalar v = sides[t] ? term->a : term->b;

      m.removed[m.nr_removed] = sides[t] ? term->b : term->a;
      m.removed_ops[m.nr_removed++] = sum_ops(e);

      for (unsigned i = 0; i < e->count; ++i) {
         int f = find_factor(factors, count, e->terms[i].a);
         nir_scalar other = e->terms[i].b;
         if (f < 0) {
            f = find_factor(factors, count, e->terms[i].b);
            other = e->terms[i].a;
         }

         if (f >= 0) {
            if (!sum_push(&inner[f], MAX_OUTER,
                          other.def ? other : v,
                          other.def ? v : (nir_scalar){0}))
               return false;

            /* One times one */
            if (!other.def && !v.def)
               return false;
         } else if (!sum_push(&m.rest, MAX_OUTER, e->terms[i].a, v)) {
            return false;
         }
      }
   }

   for (unsigned i = 0; i < direct.count; ++i) {
      int f = find_factor(factors, count, direct.terms[i].a);

      /* The factor on its own means a matrix element of one */
      if (!direct.terms[i].b.def) {
         if (!sum_push(&m.rest, MAX_OUTER, direct.terms[i].a, (nir_scalar){0}))
            return false;
      } else if (!sum_push(&inner[f], MAX_OUTER, direct.terms[i].b,
                           (nir_scalar){0})) {
         return false;
      }
   }

   nir_cf_node *list =
      first_in_list(&nir_def_instr(row->root.def)->block->cf_node);
   for (unsigned f = 0; f < count; ++f) {
      m.factors[f] = factors[f];
      m.inner[f] = inner[f].count
                      ? get_inner(ctx, &inner[f], list, row_index, m.position)
                      : -1;
   }

   util_dynarray_append(&ctx->matches, m);
   return true;
}

static void
match_row(struct mc_ctx *ctx, nir_scalar root, uint32_t row_index)
{
   struct mc_row row;
   row.root = root;
   row.outer.count = 0;
   if (!sum_collect(&row.outer, MAX_OUTER, root, MAX_OUTER) ||
       row.outer.count < 2)
      return;

   unsigned expanded = 0;
   for (unsigned t = 0; t < row.outer.count; ++t) {
      const struct mc_term *term = &row.outer.terms[t];

      for (unsigned s = 0; s < 2; ++s) {
         nir_scalar e = s ? term->b : term->a;
         row.expand[t][s].count = 0;

         /* Uniform matrix elements are free already. If they are computed
          * outside of a loop, do not repeat that work inside. */
         if (!is_free_sum(e) || !has_flag(ctx, e, MC_VARYING) ||
             !in_same_loop(e, root))
            continue;

         if (!sum_collect(&row.expand[t][s], MAX_INNER, e, MAX_INNER))
            row.expand[t][s].count = 0;

         expanded += row.expand[t][s].count > 0;
      }
   }

   if (expanded < 2)
      return;

   /* Both operands can be sums, so there may be several ways to factor a row.
    * Remember all, we choose once we know which inner sums are shared. */
   nir_scalar tried[4][MAX_FACTORS];
   unsigned tried_count[4];
   unsigned nr_tried = 0;

   for (unsigned t = 0; t < row.outer.count; ++t) {
      for (unsigned s = 0; s < 2; ++s) {
         if (!row.expand[t][s].count)
            continue;

         nir_scalar factors[MAX_FACTORS];
         unsigned count = common_factors(&row, t, s, factors);
         if (!count)
            continue;

         bool dup = false;
         for (unsigned i = 0; i < nr_tried && !dup; ++i) {
            dup = tried_count[i] >= count;
            for (unsigned f = 0; f < count && dup; ++f)
               dup = find_factor(tried[i], tried_count[i], factors[f]) >= 0;
         }

         if (dup)
            continue;
         if (nr_tried == ARRAY_SIZE(tried))
            return;

         memcpy(tried[nr_tried], factors, sizeof(factors));
         tried_count[nr_tried++] = count;
         match_factors(ctx, &row, row_index, factors, count);
      }
   }
}

/* A partial sum is part of the row it ends up in, not a row of its own. If
 * position is computed from it, only position gets to tell: rewriting it for
 * another output would change position too. The next step can still do that
 * once position has been rewritten and does not use the sum anymore. */
static bool
is_row(const struct mc_ctx *ctx, nir_scalar s)
{
   const bool position = has_use(ctx, s, MC_POSITION);

   nir_foreach_use_including_if(use, s.def) {
      if (nir_src_is_if(use))
         return true;

      nir_instr *instr = nir_src_use_instr(use);
      nir_component_mask_t comps = position
                                      ? instr_uses(ctx, instr, MC_POSITION)
                                      : (nir_component_mask_t)~0;

      if (instr->type != nir_instr_type_alu) {
         if (instr->type == nir_instr_type_phi)
            comps &= BITFIELD_BIT(s.comp);
         if (comps)
            return true;
         continue;
      }

      /* The components of the result that are computed from s */
      nir_alu_instr *user = nir_instr_as_alu(instr);
      const unsigned src = container_of(use, nir_alu_src, src) - user->src;
      for (unsigned c = 0; c < user->def.num_components; ++c) {
         if (!(alu_src_channels(user, src, BITFIELD_BIT(c)) &
               BITFIELD_BIT(s.comp)))
            comps &= ~BITFIELD_BIT(c);
      }
      comps &= nir_component_mask(user->def.num_components);
      if (!comps)
         continue;

      /* sum_collect() does not see copies. Rewriting a part of a vector leaves
       * some behind, which must not make a difference. */
      if (nir_op_is_vec_or_mov(user->op)) {
         u_foreach_bit(c, comps) {
            if (is_row(ctx, nir_get_scalar(&user->def, c)))
               return true;
         }
         continue;
      }

      bool addend = user->op == nir_op_fadd ||
                    ((user->op == nir_op_ffma || user->op == nir_op_ffma_weak) &&
                     use == &user->src[2].src);

      if (!addend || user->fp_math_ctrl != nir_fp_fast_math)
         return true;
   }

   return false;
}

static struct mc_inner *
match_inner(struct mc_ctx *ctx, const struct mc_match *m, unsigned f)
{
   return m->inner[f] < 0 ? NULL
                          : util_dynarray_element(&ctx->inners, struct mc_inner,
                                                  m->inner[f]);
}

/* How many of the inner sums are cheap, or -1 if some are not */
static int
match_score(struct mc_ctx *ctx, const struct mc_match *m)
{
   int score = 0;

   for (unsigned f = 0; f < m->nr_factors; ++f) {
      const struct mc_inner *inner = match_inner(ctx, m, f);
      if (!inner)
         continue;
      if (!inner->uniform &&
          (m->position ? inner->position_rows : inner->rows) < 2)
         return -1;

      /* U * (M * v) has the same shape as (U * M) * v, with the vector as the
       * recurring factor. If several vectors go through both matrices, they
       * even share the sums. Undoing that order only pays off for many vectors,
       * which position does not get to know, so take uniform factors only. */
      if (ctx->position && !inner->uniform &&
          !has_flag(ctx, m->factors[f], MC_UNIFORM))
         return -1;

      score += inner->uniform ? 2 : 1;
   }

   return score;
}

static unsigned
inner_ops(const struct mc_inner *inner)
{
   if (inner->uniform)
      return 0;

   struct mc_sum sum = {.count = inner->count};
   memcpy(sum.terms, inner->terms, inner->count * sizeof(sum.terms[0]));
   return sum_ops(&sum);
}

/* Mark what sum_collect() went through to get the terms of a row */
static void
mark_outer(struct mc_ctx *ctx, nir_scalar s, unsigned depth)
{
   nir_alu_instr *alu = depth ? as_free_alu(s) : NULL;
   if (!alu || (!is_sum_op(alu->op) && alu->op != nir_op_fmul))
      return;

   ctx->flags[s.def->index] |= MC_OUTER;

   if (alu->op == nir_op_fadd) {
      mark_outer(ctx, nir_scalar_chase_alu_src(s, 0), depth - 1);
      mark_outer(ctx, nir_scalar_chase_alu_src(s, 1), depth - 1);
   } else if (alu->op == nir_op_ffma || alu->op == nir_op_ffma_weak) {
      mark_outer(ctx, nir_scalar_chase_alu_src(s, 2), depth - 1);
   }
}

/* Whether nothing needs the matrix element once the rows are rewritten */
static bool
is_removable(const struct mc_ctx *ctx, nir_def *def)
{
   /* Position does not get to know */
   if (ctx->position)
      return true;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (ctx->flags[alu->def.index] & MC_OUTER)
         continue;
      if ((alu->op != nir_op_mov && !nir_op_is_vec(alu->op)) ||
          !is_removable(ctx, &alu->def))
         return false;
   }

   return true;
}

static unsigned
find_root(unsigned *parent, unsigned x)
{
   while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
   }

   return x;
}

static nir_def *
emit_scalar(struct mc_ctx *ctx, nir_builder *b, nir_scalar s)
{
   if (!nir_scalar_is_const(s)) {
      nir_def *def = _mesa_hash_table_u64_search(ctx->remap, scalar_key(s));
      if (def)
         return def;
   }

   return nir_mov_scalar(b, s);
}

/* Weak multiply-adds are what SPIR-V matrix products use: either fused or
 * unfused, but the same everywhere once they are marked invariant. */
static nir_def *
emit_terms(struct mc_ctx *ctx, nir_builder *b, const struct mc_term *terms,
           unsigned count, nir_def *acc)
{
   for (unsigned i = 0; i < count; ++i) {
      if (!terms[i].b.def) {
         nir_def *a = emit_scalar(ctx, b, terms[i].a);
         acc = acc ? nir_fadd(b, acc, a) : a;
      }
   }

   for (unsigned i = 0; i < count; ++i) {
      if (terms[i].b.def) {
         nir_def *x = emit_scalar(ctx, b, terms[i].a);
         nir_def *y = emit_scalar(ctx, b, terms[i].b);
         acc = acc ? nir_ffma_weak(b, x, y, acc) : nir_fmul(b, x, y);
      }
   }

   return acc;
}

static nir_def *
emit_match(struct mc_ctx *ctx, nir_builder *b, const struct mc_match *m)
{
   nir_def *acc = NULL;

   /* Sum the translation on its own, it is where large values cancel out */
   acc = emit_terms(ctx, b, m->translation.terms, m->translation.count, acc);

   acc = emit_terms(ctx, b, m->rest.terms, m->rest.count, acc);

   for (unsigned f = m->nr_factors; f-- > 0;) {
      struct mc_inner *inner = match_inner(ctx, m, f);
      if (!inner)
         continue;

      if (!inner->def)
         inner->def = emit_terms(ctx, b, inner->terms, inner->count, NULL);

      nir_def *factor = emit_scalar(ctx, b, m->factors[f]);
      acc = acc ? nir_ffma_weak(b, factor, inner->def, acc)
                : nir_fmul(b, factor, inner->def);
   }

   return acc;
}

static bool
rewrite_matches(struct mc_ctx *ctx)
{
   struct mc_match *matches = util_dynarray_begin(&ctx->matches);
   unsigned count = util_dynarray_num_elements(&ctx->matches, struct mc_match);
   bool progress = false;

   /* Matches of a row are consecutive, keep the best one. Sums that only a
    * discarded match uses still count as shared, but only if the rows agree on
    * the discarded match as well, so they agree on discarding it. */
   unsigned nr = 0;
   for (unsigned i = 0; i < count;) {
      unsigned row = matches[i].row, best = i;
      int best_score = -1;
      for (; i < count && matches[i].row == row; ++i) {
         int score = match_score(ctx, &matches[i]);
         if (score > best_score) {
            best_score = score;
            best = i;
         }
      }

      if (best_score > 0)
         matches[nr++] = matches[best];
   }

   if (!nr)
      return false;

   unsigned inners = util_dynarray_num_elements(&ctx->inners, struct mc_inner);
   unsigned *parent = malloc(nr * sizeof(*parent));
   int *saved = calloc(nr, sizeof(*saved));
   /* First row with an inner sum: of other outputs, and of position */
   int32_t (*owner)[2] = malloc(inners * sizeof(*owner));
   struct hash_table_u64 *removed = _mesa_hash_table_u64_create(NULL);
   if (!parent || !saved || !owner)
      goto out;

   /* Rows of a product share their inner sums. Decide for all at once, but
    * keep the rows of position to themselves. */
   memset(owner, -1, inners * sizeof(*owner));
   for (unsigned i = 0; i < nr; ++i) {
      mark_outer(ctx, matches[i].root, MAX_OUTER);
      parent[i] = i;
      for (unsigned f = 0; f < matches[i].nr_factors; ++f) {
         int32_t x = matches[i].inner[f];
         if (x < 0)
            continue;

         int32_t *first = &owner[x][matches[i].position];
         if (*first < 0)
            *first = i;
         else
            parent[find_root(parent, i)] = find_root(parent, *first);
      }

      /* An element is only gone once all rows using it are rewritten. Position
       * does not get to know about rows outside of its group. */
      for (unsigned q = 0; q < matches[i].nr_removed && !ctx->position; ++q) {
         uint64_t key = scalar_key(matches[i].removed[q]);
         uintptr_t first =
            (uintptr_t)_mesa_hash_table_u64_search(removed, key);

         if (first)
            parent[find_root(parent, i)] = find_root(parent, first - 1);
         else
            _mesa_hash_table_u64_insert(removed, key,
                                        (void *)(uintptr_t)(i + 1));
      }
   }

   /* Position decides first. The others get the sums that it computes for free */
   for (unsigned n = 0; n < 2 * nr; ++n) {
      const unsigned i = n % nr;
      const struct mc_match *m = &matches[i];
      if (m->position != (n < nr))
         continue;

      int *save = &saved[find_root(parent, i)];
      unsigned factors = 0;

      for (unsigned f = 0; f < m->nr_factors; ++f) {
         int32_t x = m->inner[f];
         if (x < 0)
            continue;

         factors++;
         if (owner[x][m->position] != (int32_t)i)
            continue;

         const int32_t position = m->position ? -1 : owner[x][true];
         if (position < 0 || saved[find_root(parent, position)] < MIN_SAVED)
            *save -= inner_ops(match_inner(ctx, m, f));
      }

      /* Count an element once per group, however many rows and vectors use it.
       * Scalar keys of instructions leave the upper bits to the group. */
      for (unsigned q = 0; q < m->nr_removed; ++q) {
         uint64_t key = scalar_key(m->removed[q]) |
                        ((uint64_t)(find_root(parent, i) + 1) << 36);

         if (_mesa_hash_table_u64_search(removed, key) ||
             !is_removable(ctx, m->removed[q].def))
            continue;

         _mesa_hash_table_u64_insert(removed, key, (void *)(uintptr_t)1);
         *save += m->removed_ops[q];
      }

      *save += m->ops_before;
      *save -= factors + sum_ops(&m->rest) + sum_ops(&m->translation);

      /* Adding the translation to products is free, but not to other addends */
      if (m->translation.count && m->rest.count)
         *save -= sum_ops(&m->rest) < m->rest.count;
   }

   nir_builder b = nir_builder_create(ctx->impl);
   for (unsigned i = 0; i < nr;) {
      nir_def *old = matches[i].root.def;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {NULL};
      bool any = false;

      b.cursor = nir_after_instr(nir_def_instr(old));
      b.fp_math_ctrl = nir_fp_fast_math;

      for (; i < nr && matches[i].root.def == old; ++i) {
         if (saved[find_root(parent, i)] < MIN_SAVED)
            continue;

         nir_def *def = emit_match(ctx, &b, &matches[i]);
         comps[matches[i].root.comp] = def;
         any = true;
      }

      if (!any)
         continue;

      /* Later matches refer to the scalars they were built from */
      for (unsigned c = 0; c < old->num_components; ++c) {
         if (comps[c]) {
            _mesa_hash_table_u64_insert(
               ctx->remap, scalar_key(nir_get_scalar(old, c)), comps[c]);
         } else {
            comps[c] = nir_channel(&b, old, c);
         }
      }

      nir_def *vec = old->num_components == 1
                        ? comps[0]
                        : nir_vec(&b, comps, old->num_components);
      nir_def_rewrite_uses_after(old, vec);
      progress = true;
   }

out:
   _mesa_hash_table_u64_destroy(removed);
   free(owner);
   free(saved);
   free(parent);
   return progress;
}

/* Only sums can be rows. Skipping shaders with few products as well would let
 * other outputs decide about position. */
static bool
has_free_sum(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def && is_free_sum(nir_get_scalar(def, 0)))
            return true;
      }
   }

   return false;
}

static bool
opt_impl(nir_function_impl *impl)
{
   if (!has_free_sum(impl))
      return nir_no_progress(impl);

   nir_index_ssa_defs(impl);

   const mesa_shader_stage stage = impl->function->shader->info.stage;
   struct mc_ctx ctx = {
      .impl = impl,
      .position = stage <= MESA_SHADER_GEOMETRY || stage == MESA_SHADER_MESH,
      .flags = calloc(impl->ssa_alloc, 1),
      .matches = UTIL_DYNARRAY_INIT,
      .inners = UTIL_DYNARRAY_INIT,
   };
   for (unsigned u = 0; u < MC_NUM_USES && ctx.position; ++u)
      ctx.uses[u] = calloc(impl->ssa_alloc, sizeof(*ctx.uses[u]));

   bool progress = false;
   if (!ctx.flags || (ctx.position && (!ctx.uses[0] || !ctx.uses[1])))
      goto out;

   ctx.inner_ht = _mesa_hash_table_u64_create(NULL);
   ctx.remap = _mesa_hash_table_u64_create(NULL);
   gather_flags(&ctx);

   if (ctx.position) {
      ctx.kept_vars = _mesa_pointer_set_create(NULL);
      gather_uses(&ctx);
   }

   uint32_t row = 1;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_sum_op(alu->op) || alu->def.bit_size != 32 ||
             alu->fp_math_ctrl != nir_fp_fast_math ||
             !(ctx.flags[alu->def.index] & MC_VARYING))
            continue;

         for (unsigned c = 0; c < alu->def.num_components; ++c) {
            nir_scalar s = nir_get_scalar(&alu->def, c);
            if (has_use(&ctx, s, MC_KEEP) && !has_use(&ctx, s, MC_POSITION))
               continue;

            if (is_row(&ctx, s))
               match_row(&ctx, s, row++);
         }
      }
   }

   progress = rewrite_matches(&ctx);

   _mesa_set_destroy(ctx.kept_vars, NULL);
   _mesa_hash_table_u64_destroy(ctx.remap);
   _mesa_hash_table_u64_destroy(ctx.inner_ht);
   util_dynarray_fini(&ctx.inners);
   util_dynarray_fini(&ctx.matches);

out:
   for (unsigned u = 0; u < MC_NUM_USES; ++u)
      free(ctx.uses[u]);
   free(ctx.flags);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_matrix_chain(nir_shader *shader)
{
   bool progress = false;

   /* Hull shaders put whole patches through one product, for which it is cheap.
    * Telling requires a look at all users, but these may compute positions. */
   if (shader->info.stage == MESA_SHADER_TESS_CTRL)
      return false;

   nir_foreach_function_impl(impl, shader) {
      /* Every matrix of a longer chain takes a step. Each step removes work,
       * the bound only limits compile time. */
      for (unsigned i = 0; i < 4; ++i) {
         if (!opt_impl(impl))
            break;

         /* The old products would otherwise count as users */
         nir_opt_dce_impl(impl);
         progress = true;
      }
   }

   return progress;
}
