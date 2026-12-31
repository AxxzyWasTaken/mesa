/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Free registers in loops by computing values again after them.
 *
 * Large lighting shaders read a G-buffer, run a light loop, and then combine
 * the result with values that the loop does not need. Sinking moves what only
 * the end of the shader reads. It cannot help if the beginning reads it as well,
 * or if it comes from a texture with other readers. On AGX2 the registers of
 * the most demanding point set the thread count of the whole shader, so values
 * that wait for the loop to end make the loop slower.
 *
 * What is a pure function of its sources may be computed a second time, whole
 * ifs included. What to keep in registers and what to compute again is a minimum
 * cut of the expression graph: a value costs its registers if it is kept and
 * nothing if the loops hold it anyway. A texture read or load costs `load_cost`
 * registers if the loops need it too, so that it runs twice.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

#define INF 100000

struct edge {
   uint32_t to;
   int cap;
   uint32_t next;
};

struct use {
   nir_src *src;
   nir_def *def;
};

struct remat {
   nir_block *pre, *after;
   unsigned first, last; /* blocks of the loops and of what is between them */
   bool memory_writes, kills;

   uint8_t *held;    /* by index: the loops read it */
   uint8_t *want;    /* read after the loops */
   uint8_t *inside;  /* the loops need it, maybe through other values */
   uint8_t *need;    /* to be computed again */
   uint8_t *s_side;
   nir_def **copy;

   uint32_t *head;
   struct util_dynarray edges;
};

static void
add_edge(struct remat *r, unsigned a, unsigned b, int cap)
{
   struct edge e = {b, cap, r->head[a]};
   r->head[a] = util_dynarray_num_elements(&r->edges, struct edge);
   util_dynarray_append(&r->edges, e);
   struct edge back = {a, 0, r->head[b]};
   r->head[b] = util_dynarray_num_elements(&r->edges, struct edge);
   util_dynarray_append(&r->edges, back);
}

static unsigned
halves(const nir_def *def)
{
   return def->bit_size == 1 ? def->num_components
                             : DIV_ROUND_UP(def->num_components * def->bit_size, 16);
}

enum kind {
   KIND_FREE,  /* takes no register worth keeping it for */
   KIND_ALU,
   KIND_LOAD,
   KIND_PHI,   /* of an if that can be computed again */
   KIND_FIXED, /* can only be kept */
};

static bool cf_list_is_pure(const struct remat *r, struct exec_list *list);

/* The if that a phi merges */
static nir_if *
phi_if(nir_instr *instr)
{
   nir_cf_node *prev = nir_cf_node_prev(&instr->block->cf_node);
   return prev && prev->type == nir_cf_node_if ? nir_cf_node_as_if(prev) : NULL;
}

static enum kind
classify(const struct remat *r, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return KIND_FREE;

   case nir_instr_type_alu:
      return KIND_ALU;

   case nir_instr_type_phi: {
      nir_if *nif = phi_if(instr);
      return nif && cf_list_is_pure(r, &nif->then_list) &&
                   cf_list_is_pure(r, &nif->else_list)
                ? KIND_PHI
                : KIND_FIXED;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (r->memory_writes || tex->is_sparse || nir_tex_instr_is_query(tex))
         return KIND_FIXED;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
         return KIND_FIXED;
      if (nir_tex_instr_has_implicit_derivative(tex) && r->kills)
         return KIND_FIXED;
      return KIND_LOAD;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_coefficients_agx:
         return KIND_FREE;
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
         return r->kills ? KIND_FIXED : KIND_ALU;
      default:
         break;
      }
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      if (info->has_dest && nir_intrinsic_has_access(intr) &&
          !(info->flags & (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP)) &&
          nir_intrinsic_can_reorder(intr) && !r->memory_writes)
         return KIND_LOAD;
      return KIND_FIXED;
   }

   default:
      return KIND_FIXED;
   }
}

/* What the blocks before the insertion point do. This looks at the code itself,
 * as the flags in shader_info may be older than the last lowering. */
static void
scan_side_effects(struct remat *r, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (block->index > r->last)
         break;

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            const nir_jump_type type = nir_instr_as_jump(instr)->type;
            r->kills |= type == nir_jump_return || type == nir_jump_halt;
         } else if (instr->type == nir_instr_type_call) {
            r->memory_writes = r->kills = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_demote_samples:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_sample_mask_agx:
               r->kills = true;
               break;
            default:
               /* Stores, atomics and barriers of any kind of memory */
               r->memory_writes |=
                  !(nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic]
                       .flags & NIR_INTRINSIC_CAN_ELIMINATE);
               break;
            }
         }
      }
   }
}

static bool
cf_list_is_pure(const struct remat *r, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return false;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_is_pure(r, &nif->then_list) ||
             !cf_list_is_pure(r, &nif->else_list))
            return false;
         continue;
      }
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type != nir_instr_type_phi && classify(r, instr) == KIND_FIXED)
            return false;
      }
   }
   return true;
}

static bool
add_src_edge(nir_src *src, void *data)
{
   struct remat *r = ((void **)data)[0];
   nir_def *def = ((void **)data)[1];
   add_edge(r, 2 * src->ssa->index + 1, 2 * def->index, INF);
   return true;
}

/* Maximum flow from s to t. Gives up beyond limit, or without memory, and
 * returns false. */
static bool
max_flow(struct remat *r, void *ctx, unsigned n, unsigned s, unsigned t,
         int limit)
{
   uint32_t *via = ralloc_array(ctx, uint32_t, n);
   uint32_t *queue = ralloc_array(ctx, uint32_t, n);
   if (!via || !queue)
      return false;

   for (int total = 0; total <= limit;) {
      memset(via, 0xff, n * sizeof(*via));
      unsigned qh = 0, qt = 0;
      queue[qt++] = s;
      via[s] = UINT32_MAX - 1;
      struct edge *edges = util_dynarray_begin(&r->edges);
      while (qh < qt && via[t] == UINT32_MAX) {
         unsigned u = queue[qh++];
         for (uint32_t e = r->head[u]; e != UINT32_MAX; e = edges[e].next) {
            if (edges[e].cap > 0 && via[edges[e].to] == UINT32_MAX) {
               via[edges[e].to] = e;
               queue[qt++] = edges[e].to;
            }
         }
      }
      if (via[t] == UINT32_MAX) {
         for (unsigned i = 0; i < n; ++i)
            r->s_side[i] = via[i] != UINT32_MAX;
         return true;
      }

      int f = INF;
      for (unsigned v = t; v != s; v = edges[via[v] ^ 1].to)
         f = MIN2(f, edges[via[v]].cap);
      for (unsigned v = t; v != s; v = edges[via[v] ^ 1].to) {
         edges[via[v]].cap -= f;
         edges[via[v] ^ 1].cap += f;
      }
      total += f;
   }

   return false;
}

static unsigned
use_block_index(nir_src *use)
{
   if (nir_src_is_if(use))
      return nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(use)->cf_node))->index;
   nir_instr *ui = nir_src_use_instr(use);
   if (ui->type == nir_instr_type_phi)
      return list_entry(use, nir_phi_src, src)->pred->index;
   return ui->block->index;
}

struct need_work {
   struct remat *r;
   struct util_dynarray stack;
};

static void
push_need(struct need_work *w, nir_def *def)
{
   struct remat *r = w->r;
   if (r->need[def->index] || r->held[def->index] || r->s_side[2 * def->index])
      return;

   r->need[def->index] = true;
   util_dynarray_append(&w->stack, def);
}

static bool
push_need_src(nir_src *src, void *data)
{
   push_need(data, src->ssa);
   return true;
}

static void
mark_need(struct need_work *w, nir_def *def)
{
   push_need(w, def);

   while (util_dynarray_num_elements(&w->stack, nir_def *)) {
      nir_instr *instr = nir_def_instr(util_dynarray_pop(&w->stack, nir_def *));
      nir_foreach_src(instr, push_need_src, w);
      if (instr->type == nir_instr_type_phi)
         push_need(w, phi_if(instr)->condition.ssa);
   }
}

static bool
rewrite_src(nir_src *src, void *data)
{
   struct remat *r = data;
   nir_def *c = r->copy[src->ssa->index];
   if (c)
      nir_src_rewrite(src, c);
   return true;
}

static nir_def *
mapped(const struct remat *r, nir_def *def)
{
   return r->copy[def->index] ? r->copy[def->index] : def;
}

static void
copy_cf_list(struct remat *r, nir_builder *b, struct exec_list *list)
{
   nir_if *copied = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         break;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool any = false;
         nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(node)))
            any |= r->need[phi->def.index];

         copied = any ? nif : NULL;
         if (any) {
            nir_if *c = nir_push_if(b, mapped(r, nif->condition.ssa));
            c->control = nif->control;
            copy_cf_list(r, b, &nif->then_list);
            nir_push_else(b, c);
            copy_cf_list(r, b, &nif->else_list);
            nir_pop_if(b, c);
         }
         continue;
      }

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !r->need[def->index])
            continue;

         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_block *t = nir_if_last_then_block(copied);
            nir_block *e = nir_if_last_else_block(copied);
            r->copy[def->index] =
               nir_if_phi(b, mapped(r, nir_phi_get_src_from_block(phi, t)->src.ssa),
                          mapped(r, nir_phi_get_src_from_block(phi, e)->src.ssa));
         } else {
            nir_instr *clone = nir_instr_clone(b->shader, instr);
            nir_builder_instr_insert(b, clone);
            nir_foreach_src(clone, rewrite_src, r);
            r->copy[def->index] = nir_instr_def(clone);
         }
      }

      if (nir_cf_node_as_block(node) == r->pre)
         break;
   }
}

static bool
run_impl(nir_function_impl *impl, unsigned load_cost, unsigned min_gain)
{
   nir_loop *first = NULL, *last = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         last = nir_cf_node_as_loop(node);
         first = first ? first : last;
      }
   }
   if (!first)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
   nir_index_ssa_defs(impl);

   struct remat r = {
      .pre = nir_cf_node_as_block(nir_cf_node_prev(&first->cf_node)),
      .after = nir_cf_node_as_block(nir_cf_node_next(&last->cf_node)),
      .edges = UTIL_DYNARRAY_INIT,
   };
   r.first = r.pre->index + 1;
   r.last = r.after->index - 1;
   const nir_shader *nir = impl->function->shader;
   r.memory_writes = nir->info.writes_memory;
   r.kills = nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_discard;
   scan_side_effects(&r, impl);

   const unsigned defs = impl->ssa_alloc, s = 2 * defs, t = s + 1, n = t + 1;
   void *ctx = ralloc_context(NULL);
   r.held = rzalloc_array(ctx, uint8_t, defs);
   r.want = rzalloc_array(ctx, uint8_t, defs);
   r.inside = rzalloc_array(ctx, uint8_t, defs);
   r.need = rzalloc_array(ctx, uint8_t, defs);
   r.s_side = rzalloc_array(ctx, uint8_t, n);
   r.copy = rzalloc_array(ctx, nir_def *, defs);
   r.head = ralloc_array(ctx, uint32_t, n);
   if (!r.held || !r.want || !r.inside || !r.need || !r.s_side || !r.copy ||
       !r.head) {
      ralloc_free(ctx);
      return false;
   }
   memset(r.head, 0xff, n * sizeof(uint32_t));

   struct util_dynarray uses = UTIL_DYNARRAY_INIT;
   unsigned now = 0;

   nir_foreach_block_reverse(block, impl) {
      if (block->index >= r.first)
         continue;

      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         const unsigned i = def->index;
         nir_foreach_use_including_if(use, def) {
            const unsigned b = use_block_index(use);
            if (b > r.last) {
               r.want[i] = true;
               struct use u = {use, def};
               util_dynarray_append(&uses, u);
            } else if (b >= r.first) {
               r.held[i] = r.inside[i] = true;
            } else if (nir_src_is_if(use)) {
               /* Conservative: assume that something in the if stays */
               r.inside[i] = true;
            } else {
               nir_def *ud = nir_instr_def(nir_src_use_instr(use));
               r.inside[i] |= !ud || r.inside[ud->index];
            }
         }

         /* copy_cf_list() reaches an if only through the phis after it. What an
          * arm hands over in another way, because the other arm returns, stays. */
         const bool dominates = nir_block_dominates(block, r.pre);
         const bool in_if = block->cf_node.parent->type != nir_cf_node_function;
         const enum kind kind =
            dominates && in_if ? KIND_FIXED : classify(&r, instr);
         if (r.want[i] && !r.held[i] && kind != KIND_FREE)
            now += halves(def);

         add_edge(&r, 2 * i, 2 * i + 1,
                  r.held[i] ? 0 : (dominates ? halves(def) : INF));
         if (r.want[i])
            add_edge(&r, 2 * i + 1, t, INF);

         if (kind == KIND_FIXED) {
            add_edge(&r, s, 2 * i, INF);
         } else {
            if (kind == KIND_LOAD && r.inside[i])
               add_edge(&r, s, 2 * i, load_cost);
            void *state[2] = {&r, def};
            nir_foreach_src(instr, add_src_edge, state);
            if (kind == KIND_PHI)
               add_edge(&r, 2 * phi_if(instr)->condition.ssa->index + 1, 2 * i, INF);
         }
      }
   }

   const bool progress =
      now >= min_gain && now < INF && max_flow(&r, ctx, n, s, t, now - min_gain);

   if (progress) {
      struct need_work w = {&r, UTIL_DYNARRAY_INIT};
      util_dynarray_foreach(&uses, struct use, u)
         mark_need(&w, u->def);
      util_dynarray_fini(&w.stack);

      nir_builder b = nir_builder_at(nir_after_phis(r.after));
      copy_cf_list(&r, &b, &impl->body);

      util_dynarray_foreach(&uses, struct use, u) {
         if (r.copy[u->def->index])
            nir_src_rewrite(u->src, r.copy[u->def->index]);
      }
   }

   util_dynarray_fini(&uses);
   util_dynarray_fini(&r.edges);
   ralloc_free(ctx);
   return progress;
}

bool
agx_nir_opt_remat_past_loops(nir_shader *nir, unsigned load_cost, unsigned min_gain)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble)
         continue;
      progress |= nir_progress(run_impl(impl, load_cost, min_gain), impl, nir_metadata_none);
   }
   return progress;
}
