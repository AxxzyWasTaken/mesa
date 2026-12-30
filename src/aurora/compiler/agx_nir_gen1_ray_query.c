#include "agx_nir_gen1_ray_query.h"
#include "agx_nir.h"
#include "agx_nir_ray_query.h"
#include "agx_nir_rq_loops.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/spirv/spirv.h"
#include "util/hash_table.h"
#include "util/bitset.h"
#include "util/list.h"
#include "util/u_dynarray.h"
#include "util/bitscan.h"
#include "util/u_debug.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct gen1_rq_state {
   const struct agx_gen1_ray_query_layout *layout;
   nir_variable *flags;
   nir_variable *query;
   nir_variable *as, *origin, *direction, *tmin, *tmax, *mask, *active;
   nir_variable *result[4], *candidate[4], *started, *cursor, *refills, *ctrl;
   nir_variable *committed_type, *committed_t;
   nir_variable *reported;
   nir_intrinsic_instr *fused_proceed;
   nir_if *fused_valid_if;
   nir_def *fused_cand_index;
   unsigned hw_fields;
   unsigned cand_fields;
   unsigned committed_cand_fields;
   unsigned num_inits;
   uint32_t common_flags; /* Bits set by every initializer of this variable. */
   bool uses_candidates;
   bool proceed_observable;
   bool observes_aabbs; /* The shader can tell if an AABB is a candidate. */
   bool ignores_aabbs;  /* Drop AABB candidates: skipped or not observed. */
   bool no_candidates;
   bool needs_candidates;
   bool all_inits_eager;
   bool eager_launch;
   unsigned committed_uv_loads;
   unsigned committed_node_loads;
   unsigned committed_dist_loads;
   unsigned committed_leaf_loads;
   bool exclusive_scs;
   bool exclusive_committed_scs;
   bool exclusive_committed_payload_scs;
   bool committed_needs_hit_words;
   bool committed_needs_front_face;
   bool committed_in_scs;
   bool cand_in_scs;
   bool defer_committed_uv;
   bool defer_committed_node;
   bool defer_committed_dist;
   bool defer_committed_leaf;
   bool dynamic_index; /* An element of this query array is not constant. */
   bool overwritten;   /* Another launch may come between launch and proceed. */
   bool committed_overwritten; /* Another launch may overwrite committed SCS state. */
   bool restart;       /* See gen1_rq_next_in_order(). */
   unsigned first_slot;
};

/* Return true when `rq_initialize(var)` is unconditionally and immediately
 * followed by `rq_proceed(var)` (either in the same block or as the first
 * side-effecting instruction in the header of the immediately following loop),
 * with no intervening `rq_terminate`, `rq_load`, or other side effects. */
static bool
gen1_init_immediately_followed_by_proceed(nir_intrinsic_instr *init,
                                          nir_variable *var)
{
   nir_block *b = init->instr.block;
   for (nir_instr *i = nir_instr_next(&init->instr); i; i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               return true;
         }
      }
      if (!agx_nir_rq_instr_is_pure(i, var))
         return false;
   }
   nir_cf_node *next = nir_cf_node_next(&b->cf_node);
   if (!next || next->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(next);
   if (nir_loop_has_continue_construct(loop) &&
       !nir_cf_list_is_empty_block(&loop->continue_list))
      return false;

   nir_block *hdr = nir_loop_first_block(loop);
   nir_foreach_instr(i, hdr) {
      if (i->type == nir_instr_type_phi)
         continue;
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               return true;
         }
      }
      if (!agx_nir_rq_instr_is_pure(i, var))
         return false;
   }
   return false;
}

static bool
gen1_cf_node_inside(const nir_cf_node *node, const nir_cf_node *ancestor)
{
   for (const nir_cf_node *cur = node; cur; cur = cur->parent) {
      if (cur == ancestor)
         return true;
   }
   return false;
}

static bool
gen1_src_inside_cf_node(const nir_src *src, const nir_cf_node *ancestor)
{
   const nir_cf_node *node = nir_src_is_if(src)
      ? &nir_src_use_if(src)->cf_node
      : &nir_src_use_instr(src)->block->cf_node;
   return gen1_cf_node_inside(node, ancestor);
}

static bool
gen1_def_used_outside_cf_node(const nir_def *def, const nir_cf_node *ancestor)
{
   nir_foreach_use_including_if(src, def) {
      if (!gen1_src_inside_cf_node(src, ancestor))
         return true;
   }
   return false;
}

static bool
gen1_block_is_single_break(const struct exec_list *cf_list)
{
   if (!exec_list_is_singular(cf_list))
      return false;
   nir_cf_node *n =
      exec_node_data(nir_cf_node, exec_list_get_head_const(cf_list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *blk = nir_cf_node_as_block(n);
   if (!exec_list_is_singular(&blk->instr_list))
      return false;
   nir_instr *j = nir_block_first_instr(blk);
   return j->type == nir_instr_type_jump &&
          nir_instr_as_jump(j)->type == nir_jump_break;
}

/* Match a canonical `while (rq_proceed(var)) { ... }` loop immediately
 * following `init` (after optional pure instructions in `init`'s block) whose
 * false branch exits immediately via `break` with no side effects and whose
 * post-loop PHIs (if any) have a known 0-iteration value, so the entire loop
 * can be guarded by `if (active)` or fused with candidate traversal. */
static nir_loop *
gen1_rq_proceed_loop_after_init(nir_intrinsic_instr *init, nir_variable *var,
                                nir_intrinsic_instr **proceed_out)
{
   nir_block *preheader = init->instr.block;
   for (nir_instr *i = nir_instr_next(&init->instr); i; i = nir_instr_next(i)) {
      if (!agx_nir_rq_instr_is_pure(i, var))
         return NULL;
   }
   nir_cf_node *next = nir_cf_node_next(&preheader->cf_node);
   if (!next || next->type != nir_cf_node_loop)
      return NULL;
   nir_loop *loop = nir_cf_node_as_loop(next);
   if (nir_loop_has_continue_construct(loop))
      return NULL;

   nir_cf_node *after_node = nir_cf_node_next(&loop->cf_node);
   if (!after_node || after_node->type != nir_cf_node_block)
      return NULL;
   nir_block *after_loop = nir_cf_node_as_block(after_node);

   nir_block *hdr = nir_loop_first_block(loop);
   if (nir_block_ends_in_jump(hdr))
      return NULL;

   nir_intrinsic_instr *proceed = NULL;
   nir_foreach_instr(i, hdr) {
      if (i->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(i);
         if (!nir_phi_get_src_from_block(phi, preheader))
            return NULL;
         continue;
      }
      nir_def *def = nir_instr_def(i);
      if (def && gen1_def_used_outside_cf_node(def, &loop->cf_node))
         return NULL;
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var) {
               if (proceed)
                  return NULL;
               proceed = intr;
               continue;
            }
         }
      }
      if (!agx_nir_rq_instr_is_pure(i, var))
         return NULL;
   }
   if (!proceed)
      return NULL;

   nir_cf_node *if_node = nir_cf_node_next(&hdr->cf_node);
   if (!if_node || if_node->type != nir_cf_node_if)
      return NULL;
   nir_if *nif = nir_cf_node_as_if(if_node);
   nir_def *cond = nif->condition.ssa;
   bool invert = false;
   if (cond != &proceed->def) {
      nir_instr *ci = nir_def_instr(cond);
      if (ci->block != hdr || ci->type != nir_instr_type_alu)
         return NULL;
      nir_alu_instr *alu = nir_instr_as_alu(ci);
      if (alu->op == nir_op_inot && alu->src[0].src.ssa == &proceed->def) {
         invert = true;
      } else if ((alu->op == nir_op_ieq || alu->op == nir_op_ine) &&
                 ((alu->src[0].src.ssa == &proceed->def &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) == 0) ||
                  (alu->src[1].src.ssa == &proceed->def &&
                   nir_src_is_const(alu->src[0].src) &&
                   nir_src_as_uint(alu->src[0].src) == 0))) {
         invert = (alu->op == nir_op_ieq);
      } else {
         return NULL;
      }
   }

   const struct exec_list *exit_list = invert ? &nif->then_list : &nif->else_list;
   if (!gen1_block_is_single_break(exit_list))
      return NULL;
   nir_block *exit_blk = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head_const(exit_list), node));

   /* Allow post-loop PHIs (e.g. from loops with an iteration-cap early break)
    * when every predecessor is inside `loop` and the header-break (`exit_blk`)
    * value is either a header PHI with a `preheader` source or defined outside
    * `loop`, giving an exact 0-iteration value for the `if (active)` else arm. */
   nir_foreach_phi(phi, after_loop) {
      nir_phi_src *exit_src = nir_phi_get_src_from_block(phi, exit_blk);
      if (!exit_src)
         return NULL;
      nir_def *edef = exit_src->src.ssa;
      nir_instr *einstr = nir_def_instr(edef);
      if (einstr->type == nir_instr_type_phi && einstr->block == hdr) {
         if (!nir_phi_get_src_from_block(nir_instr_as_phi(einstr), preheader))
            return NULL;
      } else if (gen1_cf_node_inside(&einstr->block->cf_node, &loop->cf_node)) {
         return NULL;
      }
      nir_foreach_phi_src(src, phi) {
         if (!gen1_cf_node_inside(&src->pred->cf_node, &loop->cf_node))
            return NULL;
      }
   }

   if (proceed_out)
      *proceed_out = proceed;
   return loop;
}

struct gen1_rq_hdr_phi {
   nir_phi_instr *phi;
   nir_def *pre_val;
};

struct gen1_rq_after_phi_src {
   nir_block *pred;
   nir_def *val;
};

struct gen1_rq_after_phi {
   nir_def *placeholder;
   nir_def *pre_val;
   unsigned num_components;
   unsigned bit_size;
   struct util_dynarray srcs;
};

/* Wrap `loop` in `if (active) { active = true; loop }`, repairing any loop
 * header PHIs and post-loop PHIs used outside `loop` with `nir_if_phi`.
 * Opaque warps skip the entire proceed loop in one branch and NIR folds
 * `if (active)` inside the loop whenever the loop body cannot deactivate
 * `active`. */
static void
gen1_rq_guard_proceed_loop(nir_builder *b, nir_loop *loop,
                           nir_deref_instr *active)
{
   nir_block *preheader =
      nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *hdr = nir_loop_first_block(loop);
   nir_block *after_loop =
      nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   nir_if *hdr_if = nir_cf_node_as_if(nir_cf_node_next(&hdr->cf_node));
   nir_block *exit_blk = gen1_block_is_single_break(&hdr_if->then_list)
      ? nir_if_first_then_block(hdr_if)
      : nir_if_first_else_block(hdr_if);

   struct util_dynarray after_phis = UTIL_DYNARRAY_INIT;
   nir_foreach_phi_safe(phi, after_loop) {
      nir_phi_src *exit_src = nir_phi_get_src_from_block(phi, exit_blk);
      assert(exit_src != NULL);
      nir_def *edef = exit_src->src.ssa;
      nir_instr *einstr = nir_def_instr(edef);
      nir_def *pre_val = edef;
      if (einstr->type == nir_instr_type_phi && einstr->block == hdr) {
         nir_phi_src *ps =
            nir_phi_get_src_from_block(nir_instr_as_phi(einstr), preheader);
         assert(ps != NULL);
         pre_val = ps->src.ssa;
      }
      b->cursor = nir_after_block_before_jump(preheader);
      nir_def *placeholder =
         nir_undef(b, phi->def.num_components, phi->def.bit_size);
      struct gen1_rq_after_phi entry = {
         .placeholder = placeholder,
         .pre_val = pre_val,
         .num_components = phi->def.num_components,
         .bit_size = phi->def.bit_size,
         .srcs = UTIL_DYNARRAY_INIT,
      };
      nir_foreach_phi_src(src, phi) {
         struct gen1_rq_after_phi_src ps = {
            .pred = src->pred,
            .val = src->src.ssa,
         };
         util_dynarray_append(&entry.srcs, ps);
      }
      nir_def_rewrite_uses(&phi->def, placeholder);
      nir_instr_remove(&phi->instr);
      util_dynarray_append(&after_phis, entry);
   }

   struct util_dynarray ext_phis = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, hdr) {
      if (!gen1_def_used_outside_cf_node(&phi->def, &loop->cf_node))
         continue;
      nir_phi_src *pre_src = nir_phi_get_src_from_block(phi, preheader);
      assert(pre_src != NULL);
      struct gen1_rq_hdr_phi entry = {
         .phi = phi,
         .pre_val = pre_src->src.ssa,
      };
      util_dynarray_append(&ext_phis, entry);
   }

   nir_cf_list extracted;
   b->cursor = nir_cf_extract(&extracted, nir_before_cf_node(&loop->cf_node),
                              nir_after_cf_node(&loop->cf_node));
   nir_if *guard = nir_push_if(b, nir_load_deref(b, active));
   nir_store_deref(b, active, nir_imm_true(b), 1);
   nir_cf_reinsert(&extracted, b->cursor);

   nir_block *then_after = nir_if_last_then_block(guard);
   struct util_dynarray inner_defs = UTIL_DYNARRAY_INIT;
   util_dynarray_foreach(&after_phis, struct gen1_rq_after_phi, entry) {
      nir_phi_instr *inner = nir_phi_instr_create(b->shader);
      nir_def_init(&inner->instr, &inner->def, entry->num_components,
                   entry->bit_size);
      util_dynarray_foreach(&entry->srcs, struct gen1_rq_after_phi_src, ps) {
         nir_phi_instr_add_src(inner, ps->pred, ps->val);
      }
      nir_instr_insert(nir_before_block(then_after), &inner->instr);
      nir_def *idef = &inner->def;
      util_dynarray_append(&inner_defs, idef);
   }
   nir_pop_if(b, guard);

   for (unsigned i = 0;
        i < util_dynarray_num_elements(&after_phis, struct gen1_rq_after_phi);
        ++i) {
      struct gen1_rq_after_phi *entry =
         util_dynarray_element(&after_phis, struct gen1_rq_after_phi, i);
      nir_def *idef = *util_dynarray_element(&inner_defs, nir_def *, i);
      nir_def *merged = nir_if_phi(b, idef, entry->pre_val);
      nir_def_rewrite_uses(entry->placeholder, merged);
      nir_instr_remove(nir_def_instr(entry->placeholder));
      util_dynarray_fini(&entry->srcs);
   }
   util_dynarray_fini(&inner_defs);
   util_dynarray_fini(&after_phis);

   util_dynarray_foreach(&ext_phis, struct gen1_rq_hdr_phi, entry) {
      nir_def *merged = nir_if_phi(b, &entry->phi->def, entry->pre_val);
      nir_instr *merged_instr = nir_def_instr(merged);
      nir_foreach_use_including_if_safe(src, &entry->phi->def) {
         if (!nir_src_is_if(src) && nir_src_use_instr(src) == merged_instr)
            continue;
         if (gen1_src_inside_cf_node(src, &guard->cf_node))
            continue;
         nir_src_rewrite(src, merged);
      }
   }
   util_dynarray_fini(&ext_phis);
}

static bool gen1_cf_list_has_direct_continue(struct exec_list *cf_list);

static const struct glsl_type *
gen1_rq_glsl_type_for_def(const nir_def *def)
{
   if (def->num_components < 1 || def->num_components > 4)
      return NULL;

   enum glsl_base_type base;
   switch (def->bit_size) {
   case 1:
      base = GLSL_TYPE_BOOL;
      break;
   case 8:
      base = GLSL_TYPE_UINT8;
      break;
   case 16:
      base = GLSL_TYPE_UINT16;
      break;
   case 32:
      base = GLSL_TYPE_UINT;
      break;
   case 64:
      base = GLSL_TYPE_UINT64;
      break;
   default:
      return NULL;
   }
   return glsl_vector_type(base, def->num_components);
}

static bool
gen1_rq_match_proceed_if(nir_if *nif, nir_block *prev_blk,
                         nir_intrinsic_instr **proceed_out,
                         nir_alu_instr **cond_alu_out,
                         bool *invert_out, nir_variable **var_out)
{
   nir_def *cond = nif->condition.ssa;
   nir_instr *ci = nir_def_instr(cond);
   if (ci->block != prev_blk)
      return false;

   nir_intrinsic_instr *proceed = NULL;
   nir_alu_instr *cond_alu = NULL;
   bool invert = false;

   if (ci->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ci);
      if (intr->intrinsic != nir_intrinsic_rq_proceed)
         return false;
      if (!list_is_singular(&intr->def.uses))
         return false;
      proceed = intr;
   } else if (ci->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(ci);
      if (!list_is_singular(&alu->def.uses))
         return false;
      nir_def *pdef = NULL;
      if (alu->op == nir_op_inot) {
         pdef = alu->src[0].src.ssa;
         invert = true;
      } else if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
         if (nir_src_is_const(alu->src[1].src) &&
             nir_src_as_uint(alu->src[1].src) == 0) {
            pdef = alu->src[0].src.ssa;
            invert = (alu->op == nir_op_ieq);
         } else if (nir_src_is_const(alu->src[0].src) &&
                    nir_src_as_uint(alu->src[0].src) == 0) {
            pdef = alu->src[1].src.ssa;
            invert = (alu->op == nir_op_ieq);
         }
      }
      if (!pdef)
         return false;
      nir_instr *pi = nir_def_instr(pdef);
      if (pi->block != prev_blk || pi->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(pi);
      if (intr->intrinsic != nir_intrinsic_rq_proceed ||
          !list_is_singular(&intr->def.uses))
         return false;
      proceed = intr;
      cond_alu = alu;
   } else {
      return false;
   }

   nir_deref_instr *deref = nir_src_as_deref(proceed->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_var ||
       !deref->var->data.ray_query)
      return false;

   for (nir_instr *i = nir_instr_next(&proceed->instr); i;
        i = nir_instr_next(i)) {
      if (cond_alu && i == &cond_alu->instr)
         continue;
      if (!agx_nir_rq_instr_is_pure(i, deref->var))
         return false;
   }

   *proceed_out = proceed;
   *cond_alu_out = cond_alu;
   *invert_out = invert;
   *var_out = deref->var;
   return true;
}

static bool
gen1_rq_instr_is_pure_value(const nir_instr *instr)
{
   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          instr->type == nir_instr_type_deref ||
          instr->type == nir_instr_type_alu;
}

static bool
gen1_rq_block_is_pure_break(const struct exec_list *cf_list,
                            nir_block **blk_out)
{
   if (!exec_list_is_singular(cf_list))
      return false;
   nir_cf_node *n =
      exec_node_data(nir_cf_node, exec_list_get_head_const(cf_list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *blk = nir_cf_node_as_block(n);
   nir_instr *last = nir_block_last_instr(blk);
   if (!last || last->type != nir_instr_type_jump ||
       nir_instr_as_jump(last)->type != nir_jump_break)
      return false;
   nir_foreach_instr(instr, blk) {
      if (instr == last)
         break;
      if (!gen1_rq_instr_is_pure_value(instr))
         return false;
   }
   if (blk_out)
      *blk_out = blk;
   return true;
}

static bool
gen1_rq_block_is_empty_list(const struct exec_list *cf_list)
{
   if (!exec_list_is_singular(cf_list))
      return false;
   nir_cf_node *n =
      exec_node_data(nir_cf_node, exec_list_get_head_const(cf_list), node);
   return n->type == nir_cf_node_block &&
          exec_list_is_empty(&nir_cf_node_as_block(n)->instr_list);
}

struct gen1_rq_unpeel_hdr_phi {
   nir_phi_instr *phi;
   nir_variable *var;
   nir_variable *out_var;
   nir_def *pre_val;
   nir_def *in_val;
};

struct gen1_rq_unpeel_exit_phi {
   nir_phi_instr *phi;
   nir_variable *var;
};

struct gen1_rq_unpeel_ext_def {
   nir_def *def;
   nir_variable *var;
};

/* Un-rotate DXC/LLVM loop-rotated ray-query loops of the form:
 *
 *    if (rq_proceed(q)) {
 *       do {
 *          body();
 *       } while (rq_proceed(q));
 *       post();
 *    } else {
 *       else_body();
 *    }
 *
 * back into a canonical single-proceed `while (rq_proceed(q))` loop:
 *
 *    bool ran = false;
 *    while (rq_proceed(q)) {
 *       ran = true;
 *       body();
 *    }
 *    if (ran) {
 *       post();
 *    } else {
 *       else_body();
 *    }
 *
 * Folding the peeled head `rq_proceed` back into the loop header halves
 * candidate/refill loop codegen and lets `gen1_rq_proceed_loop_after_init`
 * guard the loop with `if (active)` and fuse the outer/inner proceed loops. */
static bool
gen1_rq_try_unpeel_if(nir_function_impl *impl, nir_if *outer_if)
{
   nir_cf_node *prev_node = nir_cf_node_prev(&outer_if->cf_node);
   if (!prev_node || prev_node->type != nir_cf_node_block)
      return false;
   nir_block *outer_pre_blk = nir_cf_node_as_block(prev_node);
   if (nir_block_ends_in_jump(outer_pre_blk))
      return false;

   nir_intrinsic_instr *p0 = NULL;
   nir_alu_instr *cond0_alu = NULL;
   bool outer_invert = false;
   nir_variable *var = NULL;
   if (!gen1_rq_match_proceed_if(outer_if, outer_pre_blk, &p0, &cond0_alu,
                                 &outer_invert, &var))
      return false;

   struct exec_list *then_list =
      outer_invert ? &outer_if->else_list : &outer_if->then_list;
   nir_cf_node *first_then =
      exec_node_data(nir_cf_node, exec_list_get_head(then_list), node);
   if (!first_then || first_then->type != nir_cf_node_block)
      return false;
   nir_block *pre_blk = nir_cf_node_as_block(first_then);

   nir_foreach_instr(instr, pre_blk) {
      if (!gen1_rq_instr_is_pure_value(instr))
         return false;
   }

   nir_cf_node *loop_node = nir_cf_node_next(&pre_blk->cf_node);
   if (!loop_node || loop_node->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(loop_node);
   if (nir_loop_has_continue_construct(loop) ||
       gen1_cf_list_has_direct_continue(&loop->body))
      return false;

   nir_cf_node *after_node = nir_cf_node_next(&loop->cf_node);
   if (!after_node || after_node->type != nir_cf_node_block)
      return false;
   nir_block *after_loop_blk = nir_cf_node_as_block(after_node);

   nir_block *tail_blk = nir_loop_last_block(loop);
   if (!exec_list_is_empty(&tail_blk->instr_list))
      return false;
   nir_cf_node *latch_if_node = nir_cf_node_prev(&tail_blk->cf_node);
   if (!latch_if_node || latch_if_node->type != nir_cf_node_if)
      return false;
   nir_if *latch_if = nir_cf_node_as_if(latch_if_node);
   nir_cf_node *latch_pre_node = nir_cf_node_prev(&latch_if->cf_node);
   if (!latch_pre_node || latch_pre_node->type != nir_cf_node_block)
      return false;
   nir_block *latch_pre_blk = nir_cf_node_as_block(latch_pre_node);
   if (nir_block_ends_in_jump(latch_pre_blk))
      return false;

   nir_intrinsic_instr *p1 = NULL;
   nir_alu_instr *cond1_alu = NULL;
   bool latch_invert = false;
   nir_variable *var1 = NULL;
   if (!gen1_rq_match_proceed_if(latch_if, latch_pre_blk, &p1, &cond1_alu,
                                 &latch_invert, &var1) ||
       var1 != var)
      return false;

   struct exec_list *cont_list =
      latch_invert ? &latch_if->else_list : &latch_if->then_list;
   struct exec_list *break_list =
      latch_invert ? &latch_if->then_list : &latch_if->else_list;
   nir_block *latch_break_blk = NULL;
   if (!gen1_rq_block_is_empty_list(cont_list) ||
       !gen1_rq_block_is_pure_break(break_list, &latch_break_blk))
      return false;

   nir_block *hdr_blk = nir_loop_first_block(loop);
   nir_foreach_phi(phi, hdr_blk) {
      if (!gen1_rq_glsl_type_for_def(&phi->def) ||
          exec_list_length(&phi->srcs) != 2 ||
          !nir_phi_get_src_from_block(phi, pre_blk) ||
          !nir_phi_get_src_from_block(phi, tail_blk))
         return false;
   }

   nir_foreach_phi(phi, after_loop_blk) {
      if (!gen1_rq_glsl_type_for_def(&phi->def))
         return false;
      nir_foreach_phi_src(src, phi) {
         if (!gen1_cf_node_inside(&src->pred->cf_node, &loop->cf_node))
            return false;
      }
   }

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (block == hdr_blk && instr->type == nir_instr_type_phi)
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def || !gen1_def_used_outside_cf_node(def, &loop->cf_node))
            continue;
         if (instr->type == nir_instr_type_deref ||
             !gen1_rq_glsl_type_for_def(def))
            return false;
      }
   }

   struct exec_list *else_list =
      outer_invert ? &outer_if->then_list : &outer_if->else_list;
   nir_cf_node *after_outer_node = nir_cf_node_next(&outer_if->cf_node);
   nir_block *after_outer_blk =
      (after_outer_node && after_outer_node->type == nir_cf_node_block)
         ? nir_cf_node_as_block(after_outer_node)
         : NULL;
   bool after_outer_has_phi = after_outer_blk &&
      nir_block_first_instr(after_outer_blk) &&
      nir_block_first_instr(after_outer_blk)->type == nir_instr_type_phi;
   bool need_ran =
      !exec_list_is_empty(&after_loop_blk->instr_list) ||
      nir_cf_node_next(&after_loop_blk->cf_node) != NULL ||
      !gen1_rq_block_is_empty_list(else_list) ||
      after_outer_has_phi;

   nir_builder b = nir_builder_create(impl);

   nir_foreach_instr_safe(instr, pre_blk) {
      nir_instr_move(nir_before_cf_node(&outer_if->cf_node), instr);
   }
   nir_foreach_instr_safe(instr, latch_break_blk) {
      if (instr->type == nir_instr_type_jump)
         continue;
      nir_instr_move(nir_after_block(latch_pre_blk), instr);
   }

   nir_variable *ran = NULL;
   if (need_ran) {
      b.cursor = nir_before_cf_node(&outer_if->cf_node);
      ran = nir_local_variable_create(impl, glsl_bool_type(), "rq_unpeel_ran");
      nir_store_var(&b, ran, nir_imm_false(&b), 1);
   }

   struct util_dynarray hdr_phis = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, hdr_blk) {
      const struct glsl_type *type = gen1_rq_glsl_type_for_def(&phi->def);
      nir_phi_src *pre_src = nir_phi_get_src_from_block(phi, pre_blk);
      bool used_outside_non_exit_phi = false;
      nir_foreach_use_including_if(use, &phi->def) {
         if (gen1_src_inside_cf_node(use, &loop->cf_node))
            continue;
         if (!nir_src_is_if(use)) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_phi && ui->block == after_loop_blk)
               continue;
         }
         used_outside_non_exit_phi = true;
         break;
      }
      nir_variable *v =
         nir_local_variable_create(impl, type, "rq_unpeel_hdr");
      nir_variable *v_out = used_outside_non_exit_phi
         ? nir_local_variable_create(impl, type, "rq_unpeel_hdr_out")
         : NULL;
      struct gen1_rq_unpeel_hdr_phi entry = {
         .phi = phi,
         .var = v,
         .out_var = v_out,
         .pre_val = pre_src->src.ssa,
      };
      util_dynarray_append(&hdr_phis, entry);
   }

   b.cursor = nir_before_cf_node(&outer_if->cf_node);
   util_dynarray_foreach(&hdr_phis, struct gen1_rq_unpeel_hdr_phi, entry) {
      unsigned mask = nir_component_mask(entry->phi->def.num_components);
      nir_store_var(&b, entry->var, entry->pre_val, mask);
      if (entry->out_var) {
         nir_store_var(&b, entry->out_var,
                       nir_undef(&b, entry->phi->def.num_components,
                                 entry->phi->def.bit_size),
                       mask);
      }
   }

   b.cursor = nir_after_phis(hdr_blk);
   util_dynarray_foreach(&hdr_phis, struct gen1_rq_unpeel_hdr_phi, entry) {
      entry->in_val = nir_load_var(&b, entry->var);
      if (entry->out_var) {
         nir_store_var(&b, entry->out_var, entry->in_val,
                       nir_component_mask(entry->phi->def.num_components));
      }
   }

   util_dynarray_foreach(&hdr_phis, struct gen1_rq_unpeel_hdr_phi, entry) {
      nir_foreach_use_including_if_safe(use, &entry->phi->def) {
         if (gen1_src_inside_cf_node(use, &loop->cf_node)) {
            nir_src_rewrite(use, entry->in_val);
         } else if (!nir_src_is_if(use)) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_phi && ui->block == after_loop_blk)
               nir_src_rewrite(use, entry->in_val);
         }
      }
   }

   b.cursor = nir_after_block(latch_pre_blk);
   util_dynarray_foreach(&hdr_phis, struct gen1_rq_unpeel_hdr_phi, entry) {
      nir_phi_src *back_src = nir_phi_get_src_from_block(entry->phi, tail_blk);
      nir_store_var(&b, entry->var, back_src->src.ssa,
                    nir_component_mask(entry->phi->def.num_components));
   }

   struct util_dynarray exit_phis = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, after_loop_blk) {
      const struct glsl_type *type = gen1_rq_glsl_type_for_def(&phi->def);
      nir_variable *v =
         nir_local_variable_create(impl, type, "rq_unpeel_exit");
      struct gen1_rq_unpeel_exit_phi entry = {
         .phi = phi,
         .var = v,
      };
      util_dynarray_append(&exit_phis, entry);
   }

   b.cursor = nir_before_cf_node(&outer_if->cf_node);
   util_dynarray_foreach(&exit_phis, struct gen1_rq_unpeel_exit_phi, entry) {
      unsigned mask = nir_component_mask(entry->phi->def.num_components);
      nir_store_var(&b, entry->var,
                    nir_undef(&b, entry->phi->def.num_components,
                              entry->phi->def.bit_size),
                    mask);
   }

   util_dynarray_foreach(&exit_phis, struct gen1_rq_unpeel_exit_phi, entry) {
      unsigned mask = nir_component_mask(entry->phi->def.num_components);
      nir_foreach_phi_src(src, entry->phi) {
         if (src->pred == latch_break_blk)
            b.cursor = nir_after_block(latch_pre_blk);
         else
            b.cursor = nir_after_block_before_jump(src->pred);
         nir_store_var(&b, entry->var, src->src.ssa, mask);
      }
   }

   b.cursor = nir_after_phis(after_loop_blk);
   util_dynarray_foreach(&exit_phis, struct gen1_rq_unpeel_exit_phi, entry) {
      nir_def *ev = nir_load_var(&b, entry->var);
      nir_def_rewrite_uses(&entry->phi->def, ev);
   }
   util_dynarray_foreach(&exit_phis, struct gen1_rq_unpeel_exit_phi, entry) {
      nir_instr_remove(&entry->phi->instr);
   }
   util_dynarray_fini(&exit_phis);

   b.cursor = nir_before_block(after_loop_blk);
   util_dynarray_foreach(&hdr_phis, struct gen1_rq_unpeel_hdr_phi, entry) {
      if (entry->out_var) {
         nir_def *ov = nir_load_var(&b, entry->out_var);
         nir_def_rewrite_uses(&entry->phi->def, ov);
      }
      nir_instr_remove(&entry->phi->instr);
   }
   util_dynarray_fini(&hdr_phis);

   struct util_dynarray ext_defs = UTIL_DYNARRAY_INIT;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !gen1_def_used_outside_cf_node(def, &loop->cf_node))
            continue;
         const struct glsl_type *type = gen1_rq_glsl_type_for_def(def);
         nir_variable *v =
            nir_local_variable_create(impl, type, "rq_unpeel_ext");
         struct gen1_rq_unpeel_ext_def entry = {
            .def = def,
            .var = v,
         };
         util_dynarray_append(&ext_defs, entry);
      }
   }

   b.cursor = nir_before_cf_node(&outer_if->cf_node);
   util_dynarray_foreach(&ext_defs, struct gen1_rq_unpeel_ext_def, entry) {
      unsigned mask = nir_component_mask(entry->def->num_components);
      nir_store_var(&b, entry->var,
                    nir_undef(&b, entry->def->num_components,
                              entry->def->bit_size),
                    mask);
   }

   util_dynarray_foreach(&ext_defs, struct gen1_rq_unpeel_ext_def, entry) {
      nir_instr *di = nir_def_instr(entry->def);
      b.cursor = (di->type == nir_instr_type_phi)
         ? nir_after_phis(di->block)
         : nir_after_instr(di);
      nir_store_var(&b, entry->var, entry->def,
                    nir_component_mask(entry->def->num_components));
   }

   b.cursor = nir_before_block(after_loop_blk);
   util_dynarray_foreach(&ext_defs, struct gen1_rq_unpeel_ext_def, entry) {
      nir_def *dv = nir_load_var(&b, entry->var);
      nir_foreach_use_including_if_safe(use, entry->def) {
         if (!gen1_src_inside_cf_node(use, &loop->cf_node))
            nir_src_rewrite(use, dv);
      }
   }
   util_dynarray_fini(&ext_defs);

   nir_cf_node_remove(&latch_if->cf_node);
   if (cond1_alu)
      nir_instr_remove(&cond1_alu->instr);
   nir_instr_remove(&p1->instr);

   b.cursor = nir_before_block(nir_loop_first_block(loop));
   nir_deref_instr *q_deref = nir_build_deref_var(&b, var);
   nir_def *p = nir_rq_proceed(&b, 1, &q_deref->def);
   nir_break_if(&b, nir_inot(&b, p));
   if (ran)
      nir_store_var(&b, ran, nir_imm_true(&b), 1);

   nir_cf_list loop_cf;
   nir_cf_extract(&loop_cf, nir_before_cf_node(&loop->cf_node),
                  nir_after_cf_node(&loop->cf_node));
   nir_cf_reinsert(&loop_cf, nir_before_cf_node(&outer_if->cf_node));

   if (ran) {
      b.cursor = nir_before_cf_node(&outer_if->cf_node);
      nir_def *ran_val = nir_load_var(&b, ran);
      nir_src_rewrite(&outer_if->condition,
                      outer_invert ? nir_inot(&b, ran_val) : ran_val);
   } else {
      nir_cf_node_remove(&outer_if->cf_node);
   }
   if (cond0_alu)
      nir_instr_remove(&cond0_alu->instr);
   nir_instr_remove(&p0->instr);

   return true;
}

static bool
gen1_rq_unpeel_cf_list(nir_function_impl *impl, struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= gen1_rq_unpeel_cf_list(impl, &nif->then_list);
         progress |= gen1_rq_unpeel_cf_list(impl, &nif->else_list);
         progress |= gen1_rq_try_unpeel_if(impl, nif);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= gen1_rq_unpeel_cf_list(impl, &loop->body);
         if (nir_loop_has_continue_construct(loop))
            progress |= gen1_rq_unpeel_cf_list(impl, &loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

static bool
gen1_rq_unpeel_proceed_loops(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = gen1_rq_unpeel_cf_list(impl, &impl->body);
   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, shader, nir_opt_dead_cf);
      NIR_PASS(_, shader, nir_opt_dce);
   }
   return progress;
}

static const struct glsl_type *
gen1_rq_field_type(const struct glsl_type *query, const struct glsl_type *field)
{
   if (!glsl_type_is_array(query))
      return field;
   return glsl_array_type(gen1_rq_field_type(glsl_get_array_element(query), field),
                          glsl_get_length(query), 0);
}

static nir_deref_instr *
gen1_rq_field_deref(nir_builder *b, nir_deref_instr *query, nir_variable *field)
{
   if (query->deref_type == nir_deref_type_var)
      return nir_build_deref_var(b, field);
   assert(query->deref_type == nir_deref_type_array);
   return nir_build_deref_follower(b,
      gen1_rq_field_deref(b, nir_deref_instr_parent(query), field), query);
}

nir_def *
agx_nir_gen1_load_tri_vertex(nir_builder *b, nir_def *leaf_tag, unsigned column)
{
   assert(column < 3);
   nir_def *leaf_va = nir_iand_imm(b, leaf_tag, ~UINT64_C(0x3f));
   nir_def *is_b =
      nir_ine_imm(b, nir_iand_imm(b, nir_u2u32(b, leaf_tag), 1), 0);
   nir_def *zero = nir_imm_zero(b, 3, 32);
   nir_def *res;
   nir_push_if(b, nir_ine_imm(b, leaf_va, 0));
   {
      nir_def *word_off =
         nir_bcsel(b, is_b, nir_imm_int64(b, 60), nir_imm_int64(b, 56));
      nir_def *word = nir_load_global_constant(
         b, 1, 32, nir_iadd(b, leaf_va, word_off), .align_mul = 4);
      nir_def *rot = nir_ushr_imm(b, word, 30);
      /* Invert the vertex rotation recorded by agx3_leaf.comp: original
       * vertex `column` lives at slot = (column + 3 - rot) % 3 within
       * (sa, sb, sc). */
      static const uint8_t slot_lut[3][3] = {
         {0, 2, 1},
         {1, 0, 2},
         {2, 1, 0},
      };
      nir_def *rot1 = nir_ieq_imm(b, rot, 1);
      nir_def *rot2 = nir_ieq_imm(b, rot, 2);
      nir_def *slot = nir_bcsel(
         b, rot2, nir_imm_int(b, slot_lut[column][2]),
         nir_bcsel(b, rot1, nir_imm_int(b, slot_lut[column][1]),
                   nir_imm_int(b, slot_lut[column][0])));
      /* Triangle A = (v0, v1, v2); Triangle B = (v2, v1, v3). */
      nir_def *vidx_b = nir_bcsel(
         b, nir_ieq_imm(b, slot, 0), nir_imm_int(b, 2),
         nir_bcsel(b, nir_ieq_imm(b, slot, 1), nir_imm_int(b, 1),
                   nir_imm_int(b, 3)));
      nir_def *vidx = nir_bcsel(b, is_b, vidx_b, slot);
      nir_def *base = nir_iadd(b, leaf_va, nir_u2u64(b, nir_ishl_imm(b, vidx, 2)));
      nir_def *x = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, base, 4),
                                            .align_mul = 4);
      nir_def *y = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, base, 20),
                                            .align_mul = 4);
      nir_def *z = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, base, 36),
                                            .align_mul = 4);
      res = nir_vec3(b, x, y, z);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, res, zero);
}

static nir_def *
gen1_rq_cand_leaf_tag_from(nir_builder *b, nir_def *addr, nir_def *flags,
                           nir_def *paired)
{
   nir_def *leaf_va =
      nir_iand_imm(b, nir_iadd_imm(b, addr, -4), ~UINT64_C(0x3f));
   nir_def *tri_b =
      nir_u2u64(b, nir_iand_imm(b, nir_ushr_imm(b, flags, 10), 1));
   return nir_bcsel(b, paired, nir_ior(b, leaf_va, tri_b),
                    nir_imm_int64(b, 0));
}

static bool
gen1_rq_supported_load(const nir_intrinsic_instr *intr, bool position_fetch)
{
   switch (nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return position_fetch && nir_intrinsic_committed(intr) &&
             nir_intrinsic_column(intr) < 3;
   case nir_ray_query_value_flags:
   case nir_ray_query_value_tmin:
   case nir_ray_query_value_world_ray_origin:
   case nir_ray_query_value_world_ray_direction:
      return true;
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_ray_direction:
      return nir_intrinsic_committed(intr);
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return nir_intrinsic_committed(intr) &&
             nir_intrinsic_column(intr) < 4;
   case nir_ray_query_value_intersection_type:
   case nir_ray_query_value_intersection_t:
   case nir_ray_query_value_intersection_primitive_index:
   case nir_ray_query_value_intersection_geometry_index:
   case nir_ray_query_value_intersection_front_face:
   case nir_ray_query_value_intersection_barycentrics:
      return nir_intrinsic_committed(intr);
   default:
      return false;
   }
}

static bool
gen1_candidate_supported_load(const nir_intrinsic_instr *intr, bool position_fetch)
{
   switch(nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return position_fetch && nir_intrinsic_column(intr) < 3;
   case nir_ray_query_value_intersection_type:
   case nir_ray_query_value_intersection_t:
   case nir_ray_query_value_intersection_primitive_index:
   case nir_ray_query_value_intersection_geometry_index:
   case nir_ray_query_value_intersection_front_face:
   case nir_ray_query_value_intersection_barycentrics:
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_ray_direction:
      return true;
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return nir_intrinsic_column(intr) < 4;
   default:return false;
   }
}

enum gen1_rq_cand_fields {
   GEN1_RQ_CAND_GEO    = 1 << 0, /* geometry_index / aabb_opaque */
   GEN1_RQ_CAND_PRIM   = 1 << 1, /* primitive_index */
   GEN1_RQ_CAND_NODE   = 1 << 2, /* candidate instance pointer (SCS 9152) */
   GEN1_RQ_CAND_UV     = 1 << 3, /* candidate/committed barycentrics (SCS 1928) */
   GEN1_RQ_CAND_OPAQUE = 1 << 4, /* marker (addr - 4) + iflags (node + 8) */
   GEN1_RQ_CAND_LEAF   = 1 << 5, /* candidate/committed leaf tag (SCS 1920) */
};

static unsigned
gen1_rq_cand_fields(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_rq_load)
      return 0;
   switch (nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_intersection_geometry_index:
      return GEN1_RQ_CAND_GEO;
   case nir_ray_query_value_intersection_primitive_index:
      return GEN1_RQ_CAND_PRIM;
   case nir_ray_query_value_intersection_barycentrics:
      return GEN1_RQ_CAND_UV;
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return GEN1_RQ_CAND_LEAF;
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return GEN1_RQ_CAND_NODE;
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return GEN1_RQ_CAND_GEO | GEN1_RQ_CAND_NODE | GEN1_RQ_CAND_OPAQUE;
   default:
      return 0;
   }
}

static void
gen1_candidate_packet(nir_builder *b, nir_def *query, nir_def *lane,
                      const struct agx_gen1_ray_candidate *c, nir_def *paired,
                      nir_def *aabb, nir_def *distance, nir_def *flags,
                      unsigned cand_fields, nir_def *packet[4],
                      nir_def **opaque, nir_def **instance_flags)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *geo = (cand_fields & GEN1_RQ_CAND_GEO) ?
      nir_load_global_constant(b, 1, 32, nir_iadd(b, c->compressed_address,
         nir_u2u64(b, nir_bcsel(b, paired, nir_imm_int(b, 48),
            nir_bcsel(b, aabb, nir_imm_int(b, 24), nir_imm_int(b, 12))))),
         .align_mul = 4) : zero;
   nir_def *prim = zero;
   if (cand_fields & GEN1_RQ_CAND_PRIM) {
      nir_def *primoff = nir_bcsel(b, paired, nir_iadd_imm(b, nir_ishl_imm(b,
         nir_iand_imm(b, nir_ushr_imm(b, c->flags, 10), 1), 2), 52),
         nir_imm_int(b, 28));
      prim = nir_load_global_constant(b, 1, 32,
         nir_iadd(b, c->compressed_address, nir_u2u64(b, primoff)),
         .align_mul = 4);
   }
   nir_def *node = (cand_fields & GEN1_RQ_CAND_NODE) ?
      agx_nir_gen1_candidate_instance_pointer(b, query, lane) :
      nir_imm_int64(b, 0);
   if (cand_fields & GEN1_RQ_CAND_OPAQUE) {
      nir_def *marker = nir_load_global_constant(b, 1, 32,
         nir_iadd_imm(b, c->compressed_address, -4), .align_mul = 4);
      nir_def *iflags = nir_load_global_constant(b, 1, 32,
         nir_iadd_imm(b, node, 8), .align_mul = 4);
      *instance_flags = iflags;
      nir_def *op = nir_bcsel(b, nir_test_mask(b, iflags, 8), nir_imm_false(b),
         nir_bcsel(b, aabb, nir_test_mask(b, geo, 0x80000000),
                   nir_ieq_imm(b, nir_iand_imm(b, marker, 31), 8)));
      op = nir_ior(b, op, nir_test_mask(b, iflags, 4));
      *opaque = nir_bcsel(b, nir_test_mask(b, flags, 2), nir_imm_false(b),
                          nir_ior(b, op, nir_test_mask(b, flags, 1)));
   } else {
      *instance_flags = zero;
      *opaque = nir_imm_false(b);
   }
   /* Shared native instance records keep world-to-object at16 and a
    * relative pointer to object-to-world/SBT metadata at104. Retain the
    * candidate's instance pointer when application code commits it.
    * Instance ID and custom index are loaded lazily from node+96 at rq_load
    * to save two live GPRs across candidate loops. */
   packet[0] = nir_vec4(b, nir_unpack_64_2x32_split_x(b, node),
      nir_unpack_64_2x32_split_y(b, node), nir_b2i32(b, *opaque), zero);
   /* AABB queue records carry their entry distance in union word0,
    * not the triangle distance at+16. Native intersection_query.next uses
    * that entry value when pruning a candidate against a committed hit. */
   packet[1] = nir_vec4(b, zero, zero, distance, zero);
   packet[2] = nir_vec4(b,
      nir_ior(b, nir_iand_imm(b, prim, 0x3fffffff),
              nir_bcsel(b, aabb, nir_imm_int(b, 0x80000000),
                        nir_imm_int(b, 0x40000000))),
      nir_ior(b, nir_iand_imm(b, geo, 0xffffff),
              nir_ishl_imm(b, nir_iand_imm(b, c->flags, 1u << 8), 23)),
      zero, zero);
   nir_def *leaf_tag = (cand_fields & GEN1_RQ_CAND_LEAF) ?
      gen1_rq_cand_leaf_tag_from(b, c->compressed_address, c->flags, paired) :
      nir_imm_int64(b, 0);
   packet[3] = nir_vec4(b, nir_channel(b, c->barycentrics, 0),
                        nir_channel(b, c->barycentrics, 1),
                        nir_unpack_64_2x32_split_x(b, leaf_tag),
                        nir_unpack_64_2x32_split_y(b, leaf_tag));
}

/* Ray flags under which hardware never commits a triangle: NoOpaque queues
 * every triangle, CullOpaque culls opaque triangles in hardware, and
 * SkipTriangles skips all triangles in hardware. Facing culls, CullNoOpaque,
 * and TerminateOnFirstHit are handled directly in hardware alongside opaque
 * commits. */
#define GEN1_RQ_NO_HW_COMMIT_FLAGS                                               (SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask |                   SpvRayFlagsSkipTrianglesKHRMask)

/* Query control words written to query+0:
 *  - bits [6:1]:   0x21 (0x0142) candidate 304 B/thread, 0x11 (0x0122) compact
 *                  88 B/thread Profile 1.
 *  - bits [15:14], [12:11]: opacity override: 0 = geometry/instance decides,
 *                  0x4800 = Opaque (force opaque), 0x9000 = NoOpaque (queue).
 *  - bits [18:17]: opacity cull: 0x20000 = CullOpaque, 0x40000 = CullNoOpaque.
 *  - bit 30:       0x40000000 = SkipTriangles.
 *
 * When both CullOpaque and CullNoOpaque are set simultaneously, bits [18:17]
 * cannot encode both; candidate mode falls back to GEN1_RQ_CONTROL_QUEUE
 * (0x9142) and software culls all candidates, while compact mode forces
 * NoOpaque + SkipTriangles so nothing commits.
 *
 * Bit 8 is set and bit 9 is clear in every control word. The triangle program
 * relies on that: it always stores the barycentrics of a hit, and has no store
 * for bit 9. */
#define GEN1_RQ_CONTROL_QUEUE                 0x9142u
#define GEN1_RQ_CONTROL_COMMIT_OPAQUE         0x0142u
#define GEN1_RQ_CONTROL_COMMIT_ALL            0x4942u
#define GEN1_RQ_COMPACT_CONTROL_COMMIT_OPAQUE 0x0122u
#define GEN1_RQ_CONTROL_FORCE_OPAQUE          0x4800u
#define GEN1_RQ_CONTROL_FORCE_NO_OPAQUE       0x9000u
#define GEN1_RQ_CONTROL_CULL_OPAQUE           (1u << 17)
#define GEN1_RQ_CONTROL_CULL_NO_OPAQUE        (2u << 17)
#define GEN1_RQ_CONTROL_SKIP_TRIANGLES        (1u << 30)

#define GEN1_RQ_FLAG_PHI_MAX_DEPTH 16

struct gen1_rq_flag_bits {
   uint32_t ones;
   uint32_t zeros;
};

static struct gen1_rq_flag_bits
gen1_common_flag_bits(struct gen1_rq_flag_bits a, struct gen1_rq_flag_bits b)
{
   return (struct gen1_rq_flag_bits){a.ones & b.ones, a.zeros & b.zeros};
}

static struct gen1_rq_flag_bits
gen1_analyze_flags_rec(nir_scalar flags, unsigned *budget,
                       nir_phi_instr *visited[GEN1_RQ_FLAG_PHI_MAX_DEPTH],
                       unsigned visited_count)
{
   if (!flags.def || !*budget)
      return (struct gen1_rq_flag_bits){0};
   flags = nir_scalar_chase_movs(flags);
   if (!flags.def || flags.def->bit_size != 32 ||
       flags.comp >= flags.def->num_components)
      return (struct gen1_rq_flag_bits){0};
   --(*budget);

   if (nir_scalar_is_const(flags)) {
      uint32_t v = nir_scalar_as_uint(flags);
      return (struct gen1_rq_flag_bits){v, ~v};
   }

   nir_instr *instr = nir_def_instr(flags.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned i = 0; i < visited_count; ++i) {
         if (visited[i] == phi)
            return (struct gen1_rq_flag_bits){0};
      }
      if (visited_count >= GEN1_RQ_FLAG_PHI_MAX_DEPTH ||
          exec_list_is_empty(&phi->srcs))
         return (struct gen1_rq_flag_bits){0};
      visited[visited_count] = phi;
      struct gen1_rq_flag_bits acc = {0};
      bool first = true;
      nir_foreach_phi_src(src, phi) {
         struct gen1_rq_flag_bits s = gen1_analyze_flags_rec(
            nir_get_scalar(src->src.ssa, flags.comp), budget, visited,
            visited_count + 1);
         if (first) {
            acc = s;
            first = false;
         } else {
            acc = gen1_common_flag_bits(acc, s);
         }
         if (!acc.ones && !acc.zeros)
            return acc;
      }
      return acc;
   }

   if (!nir_scalar_is_alu(flags))
      return (struct gen1_rq_flag_bits){0};

   switch (nir_scalar_alu_op(flags)) {
   case nir_op_iand: {
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      struct gen1_rq_flag_bits b = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 1), budget, visited, visited_count);
      return (struct gen1_rq_flag_bits){a.ones & b.ones, a.zeros | b.zeros};
   }
   case nir_op_ior: {
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      struct gen1_rq_flag_bits b = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 1), budget, visited, visited_count);
      return (struct gen1_rq_flag_bits){a.ones | b.ones, a.zeros & b.zeros};
   }
   case nir_op_bcsel: {
      struct gen1_rq_flag_bits t = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 1), budget, visited, visited_count);
      struct gen1_rq_flag_bits f = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 2), budget, visited, visited_count);
      return gen1_common_flag_bits(t, f);
   }
   case nir_op_ixor: {
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      struct gen1_rq_flag_bits b = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 1), budget, visited, visited_count);
      return (struct gen1_rq_flag_bits){
         (a.ones & b.zeros) | (a.zeros & b.ones),
         (a.ones & b.ones) | (a.zeros & b.zeros),
      };
   }
   case nir_op_inot: {
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      return (struct gen1_rq_flag_bits){a.zeros, a.ones};
   }
   case nir_op_b2i32: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 0));
      if (s0.def && nir_scalar_is_const(s0)) {
         uint32_t v = nir_scalar_as_bool(s0) ? 1u : 0u;
         return (struct gen1_rq_flag_bits){v, ~v};
      }
      return (struct gen1_rq_flag_bits){0, ~1u};
   }
   case nir_op_u2u32: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 0));
      if (!s0.def)
         return (struct gen1_rq_flag_bits){0};
      if (s0.def->bit_size == 32)
         return gen1_analyze_flags_rec(s0, budget, visited, visited_count);
      if (s0.def->bit_size < 32) {
         const uint32_t mask = BITFIELD_MASK(s0.def->bit_size);
         if (nir_scalar_is_const(s0)) {
            uint32_t v = (uint32_t)nir_scalar_as_uint(s0) & mask;
            return (struct gen1_rq_flag_bits){v, ~v};
         }
         return (struct gen1_rq_flag_bits){0, ~mask};
      }
      if (nir_scalar_is_const(s0)) {
         uint32_t v = (uint32_t)nir_scalar_as_uint(s0);
         return (struct gen1_rq_flag_bits){v, ~v};
      }
      return (struct gen1_rq_flag_bits){0};
   }
   case nir_op_extract_u8:
   case nir_op_extract_u16: {
      const bool is_u8 = nir_scalar_alu_op(flags) == nir_op_extract_u8;
      const uint32_t mask = is_u8 ? 0xffu : 0xffffu;
      const unsigned shift_mul = is_u8 ? 8u : 16u;
      const unsigned max_idx = is_u8 ? 4u : 2u;
      nir_scalar idx_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 1));
      nir_scalar src0 = nir_scalar_chase_alu_src(flags, 0);
      if (idx_s.def && nir_scalar_is_const(idx_s) && src0.def &&
          src0.def->bit_size == 32) {
         const uint64_t idx = nir_scalar_as_uint(idx_s);
         if (idx < max_idx) {
            const unsigned sh = (unsigned)idx * shift_mul;
            struct gen1_rq_flag_bits a =
               gen1_analyze_flags_rec(src0, budget, visited, visited_count);
            return (struct gen1_rq_flag_bits){
               (a.ones >> sh) & mask,
               ((a.zeros >> sh) & mask) | ~mask,
            };
         }
      }
      return (struct gen1_rq_flag_bits){0, ~mask};
   }
   case nir_op_ubitfield_extract: {
      nir_scalar bits_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 2));
      if (!bits_s.def || !nir_scalar_is_const(bits_s))
         return (struct gen1_rq_flag_bits){0};
      const int64_t width = nir_scalar_as_int(bits_s);
      if (width == 0)
         return (struct gen1_rq_flag_bits){0, UINT32_MAX};
      if (width < 0 || width > 32)
         return (struct gen1_rq_flag_bits){0};
      const uint32_t mask = BITFIELD_MASK((unsigned)width);
      nir_scalar off_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 1));
      if (off_s.def && nir_scalar_is_const(off_s)) {
         const int64_t off = nir_scalar_as_int(off_s);
         if (off < 0 || off + width > 32)
            return (struct gen1_rq_flag_bits){0};
         struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
            nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
         return (struct gen1_rq_flag_bits){
            (a.ones >> (unsigned)off) & mask,
            ((a.zeros >> (unsigned)off) & mask) | ~mask,
         };
      }
      return (struct gen1_rq_flag_bits){0, ~mask};
   }
   case nir_op_ishl:
   case nir_op_ushr: {
      nir_scalar shift =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 1));
      if (!shift.def || !nir_scalar_is_const(shift))
         return (struct gen1_rq_flag_bits){0};
      const unsigned n = nir_scalar_as_uint(shift) & 31;
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      if (nir_scalar_alu_op(flags) == nir_op_ishl)
         return (struct gen1_rq_flag_bits){a.ones << n,
                                           (a.zeros << n) | BITFIELD_MASK(n)};
      return (struct gen1_rq_flag_bits){a.ones >> n,
                                        (a.zeros >> n) | ~(UINT32_MAX >> n)};
   }
   case nir_op_iadd: {
      struct gen1_rq_flag_bits a = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 0), budget, visited, visited_count);
      struct gen1_rq_flag_bits b = gen1_analyze_flags_rec(
         nir_scalar_chase_alu_src(flags, 1), budget, visited, visited_count);
      const uint32_t maybe = ~a.zeros | ~b.zeros;
      if (!maybe)
         return (struct gen1_rq_flag_bits){0, UINT32_MAX};
      const unsigned top = util_last_bit(maybe);
      const unsigned low = ffs(maybe) - 1;
      const uint32_t zeros = BITFIELD_MASK(low) |
                             (top < 32 ? ~BITFIELD_MASK(top + 1) : 0);
      return (struct gen1_rq_flag_bits){0, zeros};
   }
   default:
      return (struct gen1_rq_flag_bits){0};
   }
}

static struct gen1_rq_flag_bits
gen1_analyze_flags(nir_scalar flags)
{
   unsigned budget = 64;
   nir_phi_instr *visited[GEN1_RQ_FLAG_PHI_MAX_DEPTH] = {0};
   return gen1_analyze_flags_rec(flags, &budget, visited, 0);
}

static bool
gen1_no_nonopaque_rec(nir_scalar flags, uint32_t elim_mask,
                      bool no_opaque_cleared, unsigned *budget,
                      nir_phi_instr *visited[GEN1_RQ_FLAG_PHI_MAX_DEPTH],
                      unsigned visited_count)
{
   if (!flags.def || !*budget)
      return false;
   flags = nir_scalar_chase_movs(flags);
   if (!flags.def || flags.def->bit_size != 32 ||
       flags.comp >= flags.def->num_components)
      return false;
   --(*budget);

   struct gen1_rq_flag_bits bits = gen1_analyze_flags(flags);
   if ((no_opaque_cleared || (bits.zeros & SpvRayFlagsNoOpaqueKHRMask)) &&
       (bits.ones & elim_mask))
      return true;

   nir_instr *instr = nir_def_instr(flags.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned i = 0; i < visited_count; ++i) {
         if (visited[i] == phi)
            return false;
      }
      if (visited_count >= GEN1_RQ_FLAG_PHI_MAX_DEPTH ||
          exec_list_is_empty(&phi->srcs))
         return false;
      visited[visited_count] = phi;
      nir_foreach_phi_src(src, phi) {
         if (!gen1_no_nonopaque_rec(nir_get_scalar(src->src.ssa, flags.comp),
                                    elim_mask, no_opaque_cleared, budget,
                                    visited, visited_count + 1))
            return false;
      }
      return true;
   }

   if (!nir_scalar_is_alu(flags))
      return false;

   switch (nir_scalar_alu_op(flags)) {
   case nir_op_bcsel:
      return gen1_no_nonopaque_rec(nir_scalar_chase_alu_src(flags, 1),
                                   elim_mask, no_opaque_cleared, budget,
                                   visited, visited_count) &&
             gen1_no_nonopaque_rec(nir_scalar_chase_alu_src(flags, 2),
                                   elim_mask, no_opaque_cleared, budget,
                                   visited, visited_count);
   case nir_op_ior: {
      nir_scalar s0 = nir_scalar_chase_alu_src(flags, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(flags, 1);
      if (!no_opaque_cleared) {
         struct gen1_rq_flag_bits a = gen1_analyze_flags(s0);
         struct gen1_rq_flag_bits b = gen1_analyze_flags(s1);
         if (!((a.zeros & b.zeros) & SpvRayFlagsNoOpaqueKHRMask))
            return false;
      }
      return gen1_no_nonopaque_rec(s0, elim_mask, no_opaque_cleared, budget,
                                   visited, visited_count) ||
             gen1_no_nonopaque_rec(s1, elim_mask, no_opaque_cleared, budget,
                                   visited, visited_count);
   }
   case nir_op_iand: {
      nir_scalar s0 = nir_scalar_chase_alu_src(flags, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(flags, 1);
      struct gen1_rq_flag_bits a = gen1_analyze_flags(s0);
      struct gen1_rq_flag_bits b = gen1_analyze_flags(s1);
      if (!no_opaque_cleared &&
          !((a.zeros | b.zeros) & SpvRayFlagsNoOpaqueKHRMask))
         return false;
      if ((a.ones & b.ones) & elim_mask)
         return true;
      const uint32_t m0 = elim_mask & b.ones;
      if (m0 && gen1_no_nonopaque_rec(s0, m0, true, budget, visited,
                                      visited_count))
         return true;
      const uint32_t m1 = elim_mask & a.ones;
      return m1 && gen1_no_nonopaque_rec(s1, m1, true, budget, visited,
                                         visited_count);
   }
   case nir_op_u2u32: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 0));
      if (s0.def && s0.def->bit_size == 32)
         return gen1_no_nonopaque_rec(s0, elim_mask, no_opaque_cleared, budget,
                                      visited, visited_count);
      return false;
   }
   case nir_op_extract_u16: {
      nir_scalar idx_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 1));
      nir_scalar src0 = nir_scalar_chase_alu_src(flags, 0);
      if (idx_s.def && nir_scalar_is_const(idx_s) &&
          nir_scalar_as_uint(idx_s) == 0 && src0.def &&
          src0.def->bit_size == 32)
         return gen1_no_nonopaque_rec(src0, elim_mask, no_opaque_cleared,
                                      budget, visited, visited_count);
      return false;
   }
   case nir_op_ubitfield_extract: {
      nir_scalar off_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 1));
      nir_scalar bits_s =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(flags, 2));
      if (!off_s.def || !nir_scalar_is_const(off_s) || !bits_s.def ||
          !nir_scalar_is_const(bits_s))
         return false;
      const int64_t off = nir_scalar_as_int(off_s);
      const int64_t width = nir_scalar_as_int(bits_s);
      if (off != 0 || width <= 0 || width > 32)
         return false;
      const uint32_t mask = BITFIELD_MASK((unsigned)width);
      const uint32_t next_elim = elim_mask & mask;
      if (!next_elim)
         return false;
      return gen1_no_nonopaque_rec(
         nir_scalar_chase_alu_src(flags, 0), next_elim,
         no_opaque_cleared || !(mask & SpvRayFlagsNoOpaqueKHRMask), budget,
         visited, visited_count);
   }
   default:
      return false;
   }
}

static bool
gen1_no_nonopaque_triangles(nir_scalar flags)
{
   const uint32_t elim = SpvRayFlagsOpaqueKHRMask |
                         SpvRayFlagsCullNoOpaqueKHRMask |
                         SpvRayFlagsSkipTrianglesKHRMask;
   unsigned budget = 32;
   nir_phi_instr *visited[GEN1_RQ_FLAG_PHI_MAX_DEPTH] = {0};
   return gen1_no_nonopaque_rec(flags, elim, false, &budget, visited, 0);
}

/* Return true when hardware traversal with these ray flags can never produce a
 * candidate (neither an AABB nor a non-opaque triangle) and never takes the
 * dual-opacity-cull software fallback. */
static bool
gen1_no_candidates_possible(nir_src src)
{
   nir_scalar s = nir_get_scalar(src.ssa, 0);
   struct gen1_rq_flag_bits bits = gen1_analyze_flags(s);
   const uint32_t op_cull =
      SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask;
   if (!(bits.ones & SpvRayFlagsSkipAABBsKHRMask) ||
       !(bits.zeros & op_cull))
      return false;
   return gen1_no_nonopaque_triangles(s);
}

/* What the initializers of a ray query say about its candidates. */
struct gen1_rq_candidate_types {
   bool initialized;
   bool unknown; /* An array, or used other than by a ray query operation. */
   bool triangles, aabbs;
   bool any_candidates;
};

static void
gen1_gather_candidate_types(nir_deref_instr *deref,
                            struct gen1_rq_candidate_types *t)
{
   nir_foreach_use_including_if(src, &deref->def) {
      nir_intrinsic_instr *intr = NULL;
      if (!nir_src_is_if(src) &&
          nir_src_use_instr(src)->type == nir_instr_type_intrinsic)
         intr = nir_instr_as_intrinsic(nir_src_use_instr(src));
      if (!intr || !nir_intrinsic_is_ray_query(intr->intrinsic) ||
          src != &intr->src[0]) {
         t->unknown = true;
         continue;
      }
      if (intr->intrinsic != nir_intrinsic_rq_initialize)
         continue;
      nir_scalar flags = nir_get_scalar(intr->src[2].ssa, 0);
      t->initialized = true;
      t->triangles |= !gen1_no_nonopaque_triangles(flags);
      t->aabbs |=
         !(gen1_analyze_flags(flags).ones & SpvRayFlagsSkipAABBsKHRMask);
      t->any_candidates |= !gen1_no_candidates_possible(intr->src[2]);
   }
}

static bool
gen1_fold_candidate_type(nir_builder *b, nir_intrinsic_instr *intr, void *types)
{
   if (intr->intrinsic == nir_intrinsic_rq_proceed) {
      if (intr->def.bit_size != 1 || nir_def_is_unused(&intr->def) ||
          agx_nir_rq_proceed_loop_is_empty(intr))
         return false;
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!deref || deref->deref_type != nir_deref_type_var)
         return false;
      struct hash_entry *entry = _mesa_hash_table_search(types, deref->var);
      const struct gen1_rq_candidate_types *t = entry ? entry->data : NULL;
      if (!t || !t->initialized || t->unknown || t->any_candidates)
         return false;
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_rewrite_uses(&intr->def, nir_imm_false(b));
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_rq_load ||
       nir_intrinsic_committed(intr) ||
       nir_intrinsic_ray_query_value(intr) !=
          nir_ray_query_value_intersection_type)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;
   struct hash_entry *entry = _mesa_hash_table_search(types, deref->var);
   const struct gen1_rq_candidate_types *t = entry ? entry->data : NULL;
   if (!t || !t->initialized || t->unknown || (t->triangles && t->aabbs))
      return false;

   /* A query left with neither type has no candidate to ask about. */
   const unsigned type = t->triangles
      ? SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR
      : SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionAABBKHR;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, type, intr->def.bit_size));
   return true;
}

/* Hardware commits, culls or skips every triangle if the ray flags leave no
 * non-opaque one, and SkipAABBs leaves no AABB. Replace the type of a candidate
 * where all initializers of a query rule out the other type, and drop the code
 * that this makes unreachable. A Proceed loop that ends up empty does not need
 * the candidate layout. */
bool
agx_nir_opt_gen1_candidate_type(nir_shader *shader)
{
   struct hash_table *types = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var ||
                !deref->var->data.ray_query)
               continue;
            struct hash_entry *entry =
               _mesa_hash_table_search(types, deref->var);
            if (!entry) {
               entry = _mesa_hash_table_insert(types, deref->var,
                  rzalloc(types, struct gen1_rq_candidate_types));
            }
            gen1_gather_candidate_types(deref, entry->data);
         }
      }
   }

   bool folded = false;
   NIR_PASS(folded, shader, nir_shader_intrinsics_pass,
            gen1_fold_candidate_type, nir_metadata_control_flow, types);
   _mesa_hash_table_destroy(types, NULL);
   if (!folded)
      return false;

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_copy_prop);
      NIR_PASS(progress, shader, nir_opt_remove_phis);
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_dead_cf);
      NIR_PASS(progress, shader, nir_opt_dce);
      NIR_PASS(progress, shader, nir_opt_ray_queries);
   } while (progress);
   NIR_PASS(_, shader, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
   return true;
}

static nir_def *
gen1_rq_load_scs_ptr48(nir_builder *b, nir_def *query, nir_def *lane,
                       unsigned base)
{
   nir_def *at = nir_imul_imm(b, lane, 3);
   nir_def *half = nir_load_scs_indexed_agx(b, 3, 16, query, at,
                                            .base = base, .component = 1);
   return nir_pack_64_2x32_split(b,
      nir_pack_32_2x16(b, nir_channels(b, half, 0x3)),
      nir_u2u32(b, nir_channel(b, half, 2)));
}

/* Two per-thread payload runs sit 0x20000 bytes apart in SCS: world-space rays
 * at 0x8000 (payload_uniform) and level-1 object-space rays at 0x28000. */
#define GEN1_RQ_LEVEL_PAYLOADS       0x28000
#define GEN1_RQ_LEVEL_PAYLOAD_STRIDE 0x20000

static void
gen1_rq_store_scs_ptr48_raw(nir_builder *b, nir_def *query, nir_def *lane,
                            unsigned base, nir_def *half3)
{
   nir_def *at = nir_imul_imm(b, lane, 3);
   nir_store_scs_indexed_agx(b, half3, query, at, .base = base, .component = 1);
}

static void
gen1_rq_store_scs_ptr48(nir_builder *b, nir_def *query, nir_def *lane,
                        unsigned base, nir_def *ptr64)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, ptr64);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, ptr64);
   nir_def *lo16 = nir_unpack_32_2x16(b, lo);
   nir_def *half3 = nir_vec3(b, nir_channel(b, lo16, 0),
                             nir_channel(b, lo16, 1), nir_u2u16(b, hi));
   gen1_rq_store_scs_ptr48_raw(b, query, lane, base, half3);
}

static nir_def *
gen1_rq_committed_instance_pointer(nir_builder *b, nir_def *query, nir_def *lane)
{
   return gen1_rq_load_scs_ptr48(b, query, lane, 8960);
}

static unsigned
gen1_rq_savebase_uniform(const struct agx_gen1_ray_query_layout *layout)
{
   return layout->savebase_uniform
             ? layout->savebase_uniform
             : (layout->candidates ? 116u : 122u);
}

static unsigned
gen1_rq_request_uniform(const struct agx_gen1_ray_query_layout *layout)
{
   return layout->request_uniform
             ? layout->request_uniform
             : (layout->candidates ? 12u : 112u);
}

static unsigned
gen1_rq_intersect_context_uniform(const struct agx_gen1_ray_query_layout *layout)
{
   return layout->intersect_context_uniform
             ? layout->intersect_context_uniform
             : (layout->candidates ? 123u : 126u);
}

static nir_def *
gen1_rq_refill_with_control(nir_builder *b, nir_def *query, nir_def *lane,
                            nir_def *id, nir_def *best_distance,
                            nir_def *control, bool sync_level1,
                            unsigned payload_uniform, unsigned status_uniform)
{
   nir_store_scs_indexed_agx(b, nir_iand_imm(b, control, ~0x1e00001u),
      query, lane, .base = 1792, .component = 2);
   nir_def *payload_base = nir_load_preamble(b, 1, 64, .base = payload_uniform);
   nir_def *ray_off = nir_ishl_imm(b, id, 5);
   if (sync_level1) {
      /* Sync level-1 payload + 24 (+0x20000) before world payload + 24 so a
       * mid-instance resume sees software-tightened best_distance and never
       * overwrites SCS committed state at t >= best_distance (triangle leaves
       * test strict '<' against level-1 + 24). */
      nir_store_scs_uniform_agx(b, best_distance, payload_base,
         nir_iadd_imm(b, ray_off, GEN1_RQ_LEVEL_PAYLOAD_STRIDE),
         .base = 24, .format = PIPE_FORMAT_R32_UINT, .component = 0);
   }
   nir_store_scs_uniform_agx(b, best_distance, payload_base, ray_off,
      .base = 24, .format = PIPE_FORMAT_R32_UINT, .component = 0);
   nir_continue_ray_gen1_agx(b, id, .base = 1);
   return agx_nir_gen1_wait_traversal(b, query, lane, status_uniform);
}

static nir_def *
gen1_rq_hw_commits(nir_builder *b, nir_deref_instr *flags)
{
   return nir_inot(b, nir_test_mask(b, nir_load_deref(b, flags),
                                    GEN1_RQ_NO_HW_COMMIT_FLAGS));
}

static nir_def *
gen1_rq_control(nir_builder *b, nir_def *ray_flags, bool compact)
{
   const uint32_t base = compact ? GEN1_RQ_COMPACT_CONTROL_COMMIT_OPAQUE
                                 : GEN1_RQ_CONTROL_COMMIT_OPAQUE;
   nir_def *no_opaque = nir_test_mask(b, ray_flags, SpvRayFlagsNoOpaqueKHRMask);
   nir_def *opaque = nir_test_mask(b, ray_flags, SpvRayFlagsOpaqueKHRMask);
   nir_def *cull_opaque =
      nir_test_mask(b, ray_flags, SpvRayFlagsCullOpaqueKHRMask);
   nir_def *cull_no_opaque =
      nir_test_mask(b, ray_flags, SpvRayFlagsCullNoOpaqueKHRMask);
   nir_def *dual_op_cull = nir_iand(b, cull_opaque, cull_no_opaque);
   nir_def *skip_tri =
      nir_test_mask(b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask);

   nir_def *ctrl = nir_bcsel(b, no_opaque,
      nir_imm_int(b, base | GEN1_RQ_CONTROL_FORCE_NO_OPAQUE),
      nir_bcsel(b, opaque,
         nir_imm_int(b, base | GEN1_RQ_CONTROL_FORCE_OPAQUE),
         nir_imm_int(b, base)));
   nir_def *op_cull_bits = nir_bcsel(b, cull_no_opaque,
      nir_imm_int(b, GEN1_RQ_CONTROL_CULL_NO_OPAQUE),
      nir_bcsel(b, cull_opaque,
         nir_imm_int(b, GEN1_RQ_CONTROL_CULL_OPAQUE),
         nir_imm_int(b, 0)));
   ctrl = nir_ior(b, ctrl, op_cull_bits);
   ctrl = nir_bcsel(b, skip_tri,
      nir_ior_imm(b, ctrl, GEN1_RQ_CONTROL_SKIP_TRIANGLES), ctrl);
   const uint32_t dual_fallback = compact
      ? (base | GEN1_RQ_CONTROL_FORCE_NO_OPAQUE | GEN1_RQ_CONTROL_SKIP_TRIANGLES)
      : GEN1_RQ_CONTROL_QUEUE;
   return nir_bcsel(b, dual_op_cull, nir_imm_int(b, dual_fallback), ctrl);
}

/* Committed values beyond the hit words that a merged hardware commit has to
 * look up, so the merge skips what the shader never reads. */
enum gen1_rq_hw_fields {
   GEN1_RQ_HW_NODE = 1 << 0,     /* the instance node pointer */
   GEN1_RQ_HW_DISTANCE = 1 << 1, /* committed hit distance (intersection_t) */
   GEN1_RQ_HW_UV = 1 << 2,       /* barycentrics */
   GEN1_RQ_HW_LEAF = 1 << 3,     /* committed leaf tag (leaf_va | tri_b) */
};

static unsigned
gen1_rq_hw_fields(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_rq_load || !nir_intrinsic_committed(intr))
      return 0;
   switch (nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_intersection_t:
      return GEN1_RQ_HW_DISTANCE;
   case nir_ray_query_value_intersection_barycentrics:
      return GEN1_RQ_HW_UV;
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return GEN1_RQ_HW_LEAF;
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return GEN1_RQ_HW_NODE;
   default:
      return 0;
   }
}

/* Ray core word bit 16 enables hardware TerminateOnFirstHit (opaque hit exits
 * immediately with traversal action 0x4000). Disabled when NoOpaque or both
 * opacity culls are set so software/cull semantics match Vulkan. */
static nir_def *
gen1_rq_flag16(nir_builder *b, nir_def *ray_flags)
{
   nir_def *no_opaque =
      nir_test_mask(b, ray_flags, SpvRayFlagsNoOpaqueKHRMask);
   nir_def *dual_op_cull = nir_ieq_imm(b,
      nir_iand_imm(b, ray_flags,
                   SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask),
      SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask);
   return nir_iand(b,
      nir_test_mask(b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      nir_inot(b, nir_ior(b, no_opaque, dual_op_cull)));
}

/* Native Gen1 triangle intersection writes the committed hit distance to the
 * level-1 payload (+0x20000) and relies on the instance-pop clique (190/140)
 * to copy tmax back to the world payload. When flag16 fires, traversal exits
 * directly from the triangle leaf (action 0x4000) without running the pop
 * clique, leaving world tmax at the initial ray tmax while level-1 tmax holds
 * the hit distance. Guard with `hit` so misses still read world tmax. */
static nir_def *
gen1_rq_hw_commit_distance(nir_builder *b, nir_def *base, nir_def *ray_off,
                           nir_def *ray_flags, nir_def *hit)
{
   nir_def *use_level1 = nir_iand(b, hit, gen1_rq_flag16(b, ray_flags));
   nir_def *dist_off = nir_bcsel(b, use_level1,
      nir_iadd_imm(b, ray_off, GEN1_RQ_LEVEL_PAYLOAD_STRIDE), ray_off);
   return nir_load_scs_uniform_agx(b, 1, 32, base, dist_off, .base = 24,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .component = 0);
}

/* In candidate mode, whenever hardware has committed a hit (scs[256] >> 30 != 0),
 * level-1 payload + 24 (+0x20000) holds the committed hit distance even when
 * traversal exited via flag16 or suspended mid-instance before the instance-pop
 * clique copied it back to world payload + 24. */
static nir_def *
gen1_rq_level1_distance(nir_builder *b, nir_def *id, unsigned payload_uniform)
{
   nir_def *base = nir_load_preamble(b, 1, 64, .base = payload_uniform);
   nir_def *dist_off = nir_iadd_imm(b, nir_ishl_imm(b, id, 5),
                                    GEN1_RQ_LEVEL_PAYLOAD_STRIDE);
   return nir_load_scs_uniform_agx(b, 1, 32, base, dist_off, .base = 24,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .component = 0);
}

static nir_def *
gen1_rq_load_best_t(nir_builder *b, nir_deref_instr *result[4],
                    nir_deref_instr *committed_t, bool committed_in_scs)
{
   return committed_in_scs
      ? nir_load_deref(b, committed_t)
      : nir_channel(b, nir_load_deref(b, result[1]), 2);
}

/* After each trace or refill, take the hardware's committed hit when it is
 * closer than the committed one (or within the initial tmax before any hit is
 * committed), so candidate pruning and confirmation compare against the
 * closest hit so far. Traversal clears query word 256 first, so a hit tag
 * there is this query's. With TerminateOnFirstHit the merged hit ends the
 * query, as a software commit of an opaque triangle does.
 *
 * With `hw_only` the shader commits no hits of its own. Take what hardware has
 * committed even at the same distance as before: it replaced the earlier hit in
 * SCS, where deferred loads look for the rest of it.
 *
 * With `committed_in_scs` the hit payload (hit words 256, barycentrics 512,
 * instance pointer 8960) stays in SCS and only `committed_t` and
 * `committed_type` live in registers across the proceed loop. */
static void
gen1_rq_merge_hw_commit(nir_builder *b, nir_def *id, nir_def *query,
                        nir_def *lane, nir_deref_instr *flags,
                        nir_deref_instr *active,
                        nir_deref_instr *result[4],
                        nir_deref_instr *committed_type,
                        nir_deref_instr *committed_t,
                        bool committed_in_scs, unsigned fields,
                        bool skip_distance, bool initial_launch,
                        bool hw_only, bool term_always,
                        unsigned payload_uniform)
{
   nir_push_if(b, gen1_rq_hw_commits(b, flags));
   nir_def *hit = nir_load_scs_indexed_agx(b, committed_in_scs ? 1 : 2, 32,
                                           query, lane, .base = 256,
                                           .component = 3);
   nir_def *hit_w0 = committed_in_scs ? hit : nir_channel(b, hit, 0);
   nir_def *has_hit = nir_ine_imm(b, nir_ushr_imm(b, hit_w0, 30), 0);
   nir_push_if(b, has_hit);
   nir_def *ray_flags = nir_load_deref(b, flags);
   nir_def *term = term_always
      ? nir_imm_true(b)
      : nir_test_mask(b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *distance = nir_imm_int(b, 0);
   if (!skip_distance) {
      if (initial_launch) {
         /* On initial launch no hit is committed yet and hardware already
          * bounds hits to [tmin, tmax]. Skip the committed/best comparison,
          * and when intersection_t is unread skip loading SCS distance on
          * TerminateOnFirstHit since no candidates or refills can follow. */
         if (fields & GEN1_RQ_HW_DISTANCE) {
            distance = gen1_rq_level1_distance(b, id, payload_uniform);
         } else if (!term_always) {
            nir_def *zero_dist = nir_imm_int(b, 0);
            nir_push_if(b, nir_inot(b, term));
            nir_def *loaded_dist = gen1_rq_level1_distance(b, id, payload_uniform);
            nir_pop_if(b, NULL);
            distance = nir_if_phi(b, loaded_dist, zero_dist);
         }
      } else {
         distance = gen1_rq_level1_distance(b, id, payload_uniform);
         nir_def *best = gen1_rq_load_best_t(b, result, committed_t,
                                             committed_in_scs);
         nir_def *closer = nir_fge(b, best, distance);
         if (!hw_only) {
            nir_def *committed = committed_in_scs
               ? nir_ine_imm(b, nir_load_deref(b, committed_type), 0)
               : nir_ine_imm(b, nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result[2]), 0), 30), 0);
            closer = nir_bcsel(b, committed, nir_flt(b, distance, best), closer);
         }
         nir_push_if(b, closer);
      }
   }
   if (committed_in_scs) {
      nir_store_deref(b, committed_type, nir_imm_intN_t(b, 1, 16), 1);
      if (!skip_distance)
         nir_store_deref(b, committed_t, distance, 1);
   } else {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *node = (fields & GEN1_RQ_HW_NODE) ?
         gen1_rq_committed_instance_pointer(b, query, lane) : nir_imm_int64(b, 0);
      nir_def *uv = (fields & GEN1_RQ_HW_UV) ?
         nir_load_scs_indexed_agx(b, 2, 32, query, lane, .base = 512, .component = 3) : nir_imm_ivec2(b, 0, 0);
      nir_def *leaf = (fields & GEN1_RQ_HW_LEAF) ?
         nir_load_scs_indexed_agx(b, 2, 32, query, lane, .base = 1024, .component = 3) : nir_imm_ivec2(b, 0, 0);
      /* The same packets a software commit of this hit would store. */
      nir_store_deref(b, result[0], nir_vec4(b, nir_unpack_64_2x32_split_x(b, node),
                                             nir_unpack_64_2x32_split_y(b, node),
                                             nir_imm_int(b, 1), zero), 15);
      if (!skip_distance)
         nir_store_deref(b, result[1], nir_vec4(b, zero, zero, distance, zero), 15);
      nir_store_deref(b, result[2], nir_vec4(b, nir_channel(b, hit, 0), nir_channel(b, hit, 1),
                                             zero, zero), 15);
      nir_store_deref(b, result[3], nir_vec4(b, nir_channel(b, uv, 0), nir_channel(b, uv, 1),
                                             nir_channel(b, leaf, 0), nir_channel(b, leaf, 1)), 15);
   }
   if (term_always) {
      nir_store_deref(b, active, nir_imm_false(b), 1);
   } else {
      nir_push_if(b, term);
      nir_store_deref(b, active, nir_imm_false(b), 1);
      nir_pop_if(b, NULL);
   }
   if (!skip_distance && !initial_launch)
      nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static void
gen1_rq_scs_query_lane_stride(nir_builder *b, nir_def **out_query,
                              nir_def **out_lane, unsigned stride)
{
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *lane = nir_iand_imm(b, id, 31);
   *out_lane = lane;
   *out_query =
      nir_iadd_imm(b, nir_imul_imm(b, nir_ushr_imm(b, id, 5), stride), 0x2f8000);
}

static void
gen1_rq_scs_query_lane(nir_builder *b, nir_def **out_query, nir_def **out_lane)
{
   gen1_rq_scs_query_lane_stride(b, out_query, out_lane, 304 * 32);
}

static nir_def *
gen1_rq_load_deferred_committed_node(nir_builder *b,
                                     const struct agx_gen1_ray_query_layout *layout,
                                     nir_deref_instr *result2)
{
   nir_def *miss = nir_imm_int64(b, 0);
   nir_def *has_hit = nir_ine_imm(b,
      nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result2), 0), 30), 0);
   nir_push_if(b, has_hit);
   nir_def *query, *lane;
   gen1_rq_scs_query_lane_stride(b, &query, &lane,
                                 layout->candidates ? 304 * 32 : 0xb00);
   nir_def *node = gen1_rq_load_scs_ptr48(b, query, lane,
                                          layout->candidates ? 8960 : 2432);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, node, miss);
}

static nir_def *
gen1_rq_load_deferred_committed_uv(nir_builder *b,
                                   const struct agx_gen1_ray_query_layout *layout,
                                   nir_deref_instr *result2)
{
   nir_def *miss = nir_imm_ivec2(b, 0, 0);
   nir_def *has_hit = nir_ine_imm(b,
      nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result2), 0), 30), 0);
   nir_push_if(b, has_hit);
   nir_def *query, *lane;
   gen1_rq_scs_query_lane_stride(b, &query, &lane,
                                 layout->candidates ? 304 * 32 : 0xb00);
   nir_def *uv = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                          .base = 512, .component = 3);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, uv, miss);
}

static nir_def *
gen1_rq_load_deferred_committed_leaf_tag(nir_builder *b,
                                         const struct agx_gen1_ray_query_layout *layout,
                                         nir_deref_instr *result2)
{
   nir_def *miss = nir_imm_int64(b, 0);
   nir_def *has_hit = nir_ine_imm(b,
      nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result2), 0), 30), 0);
   nir_push_if(b, has_hit);
   nir_def *query, *lane;
   gen1_rq_scs_query_lane_stride(b, &query, &lane,
                                 layout->candidates ? 304 * 32 : 0xb00);
   nir_def *leaf = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                            .base = 1024, .component = 3);
   nir_def *tag = nir_pack_64_2x32(b, leaf);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, tag, miss);
}

static nir_def *
gen1_rq_load_deferred_committed_dist(nir_builder *b,
                                     const struct agx_gen1_ray_query_layout *layout,
                                     nir_deref_instr *flags,
                                     nir_deref_instr *result1,
                                     nir_deref_instr *result2)
{
   nir_def *has_hit = nir_ine_imm(b,
      nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result2), 0), 30), 0);
   nir_push_if(b, has_hit);
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *base = nir_load_preamble(b, 1, 64, .base = layout->payload_uniform);
   nir_def *dist = gen1_rq_hw_commit_distance(b, base, nir_ishl_imm(b, id, 5),
                                              nir_load_deref(b, flags),
                                              nir_imm_true(b));
   nir_push_else(b, NULL);
   nir_def *miss = nir_channel(b, nir_load_deref(b, result1), 2);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, dist, miss);
}

static nir_def *
gen1_rq_cand_index(nir_builder *b, nir_deref_instr *cursor,
                   const struct gen1_rq_state *state, const nir_instr *site)
{
   if (state->fused_valid_if && state->fused_cand_index && site &&
       gen1_cf_node_inside(&site->block->cf_node,
                           &state->fused_valid_if->cf_node))
      return state->fused_cand_index;
   return nir_usub_sat(b, nir_u2u32(b, nir_load_deref(b, cursor)),
                       nir_imm_int(b, 1));
}

static void
gen1_rq_cand_addr(nir_builder *b, nir_deref_instr *cursor,
                  const struct gen1_rq_state *state, const nir_instr *site,
                  nir_def **query_out, nir_def **lane_out,
                  nir_def **offset_out)
{
   gen1_rq_scs_query_lane(b, query_out, lane_out);
   if (offset_out) {
      nir_def *idx = gen1_rq_cand_index(b, cursor, state, site);
      *offset_out = nir_iadd(b, nir_imul_imm(b, *lane_out, 200),
                             nir_imul_imm(b, idx, 20));
   }
}

static nir_def *
gen1_rq_cand_tri_t(nir_builder *b, nir_deref_instr *cursor,
                   const struct gen1_rq_state *state, const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   return nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                   .base = 1936, .component = 0);
}

static nir_def *
gen1_rq_cand_t(nir_builder *b, nir_deref_instr *cursor,
               const struct gen1_rq_state *state, const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *tri_t = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                             .base = 1936, .component = 0);
   if (state->ignores_aabbs)
      return tri_t;
   nir_def *w1 = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                          .base = 1924, .component = 0);
   nir_def *is_box = nir_ieq_imm(b, nir_iand_imm(b, nir_ushr_imm(b, w1, 27), 7), 5);
   nir_def *box_t = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                             .base = 1928, .component = 0);
   return nir_bcsel(b, is_box, box_t, tri_t);
}

static nir_def *
gen1_rq_cand_type(nir_builder *b, nir_deref_instr *cursor,
                  const struct gen1_rq_state *state, const nir_instr *site)
{
   if (state->ignores_aabbs)
      return nir_imm_int(b, 0);
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *w1 = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                          .base = 1924, .component = 0);
   nir_def *is_box = nir_ieq_imm(b, nir_iand_imm(b, nir_ushr_imm(b, w1, 27), 7), 5);
   return nir_b2i32(b, is_box);
}

static nir_def *
gen1_rq_cand_front_face(nir_builder *b, nir_deref_instr *cursor,
                        const struct gen1_rq_state *state,
                        const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *w1 = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
                                          .base = 1924, .component = 0);
   return nir_test_mask(b, w1, 1u << 24);
}

static nir_def *
gen1_rq_cand_uv(nir_builder *b, nir_deref_instr *cursor,
                const struct gen1_rq_state *state, const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   return nir_load_scs_indexed_agx(b, 2, 32, offset, query,
                                   .base = 1928, .component = 0);
}

static nir_def *
gen1_rq_cand_prim(nir_builder *b, nir_deref_instr *cursor,
                  const struct gen1_rq_state *state, const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *prefix = nir_load_scs_indexed_agx(b, 2, 32, offset, query,
                                              .base = 1920, .component = 0);
   nir_def *addr = nir_iand_imm(b, nir_pack_64_2x32(b, prefix),
                                UINT64_C(0xffffffffffff));
   nir_def *cflags = nir_ushr_imm(b, nir_channel(b, prefix, 1), 16);
   nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, cflags, 11), 7);
   nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
   nir_def *primoff = nir_bcsel(b, paired,
      nir_iadd_imm(b, nir_ishl_imm(b,
         nir_iand_imm(b, nir_ushr_imm(b, cflags, 10), 1), 2), 52),
      nir_imm_int(b, 28));
   nir_def *prim = nir_load_global_constant(b, 1, 32,
      nir_iadd(b, addr, nir_u2u64(b, primoff)), .align_mul = 4);
   return nir_iand_imm(b, prim, 0x3fffffff);
}

static nir_def *
gen1_rq_cand_geo(nir_builder *b, nir_deref_instr *cursor,
                 const struct gen1_rq_state *state, const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *prefix = nir_load_scs_indexed_agx(b, 2, 32, offset, query,
                                              .base = 1920, .component = 0);
   nir_def *addr = nir_iand_imm(b, nir_pack_64_2x32(b, prefix),
                                UINT64_C(0xffffffffffff));
   nir_def *cflags = nir_ushr_imm(b, nir_channel(b, prefix, 1), 16);
   nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, cflags, 11), 7);
   nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
   nir_def *geo_off;
   if (state->ignores_aabbs) {
      geo_off = nir_bcsel(b, paired, nir_imm_int(b, 48), nir_imm_int(b, 12));
   } else {
      nir_def *aabb = nir_ieq_imm(b, leaf_type, 5);
      geo_off = nir_bcsel(b, paired, nir_imm_int(b, 48),
                          nir_bcsel(b, aabb, nir_imm_int(b, 24), nir_imm_int(b, 12)));
   }
   nir_def *geo = nir_load_global_constant(b, 1, 32,
                                           nir_iadd(b, addr, nir_u2u64(b, geo_off)),
                                           .align_mul = 4);
   return nir_iand_imm(b, geo, 0xffffff);
}

static nir_def *
gen1_rq_cand_leaf_tag(nir_builder *b, nir_deref_instr *cursor,
                      const struct gen1_rq_state *state,
                      const nir_instr *site)
{
   nir_def *query, *lane, *offset;
   gen1_rq_cand_addr(b, cursor, state, site, &query, &lane, &offset);
   nir_def *prefix = nir_load_scs_indexed_agx(b, 2, 32, offset, query,
                                              .base = 1920, .component = 0);
   nir_def *addr = nir_iand_imm(b, nir_pack_64_2x32(b, prefix),
                                UINT64_C(0xffffffffffff));
   nir_def *cflags = nir_ushr_imm(b, nir_channel(b, prefix, 1), 16);
   nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, cflags, 11), 7);
   nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
   return gen1_rq_cand_leaf_tag_from(b, addr, cflags, paired);
}

static nir_def *
gen1_rq_cand_node(nir_builder *b)
{
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);
   return agx_nir_gen1_candidate_instance_pointer(b, query, lane);
}

static nir_def *
gen1_rq_committed_scs_hit_word(nir_builder *b, nir_deref_instr *committed_type,
                               const struct gen1_rq_state *state,
                               bool want_word1)
{
   nir_def *miss = nir_imm_int(b, 0);
   nir_push_if(b, nir_ine_imm(b, nir_load_deref(b, committed_type), 0));
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);
   const bool need_w0 = (state->committed_cand_fields & GEN1_RQ_CAND_PRIM) != 0;
   const bool need_w1 = (state->committed_cand_fields & GEN1_RQ_CAND_GEO) != 0 ||
                        state->committed_needs_front_face;
   nir_def *word;
   if (need_w0 && need_w1) {
      nir_def *pair = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                               .base = 256, .component = 3);
      word = nir_channel(b, pair, want_word1 ? 1 : 0);
   } else {
      word = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
                                      .base = want_word1 ? 260 : 256,
                                      .component = 3);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, word, miss);
}

static nir_def *
gen1_rq_committed_scs_uv(nir_builder *b, nir_deref_instr *committed_type)
{
   nir_def *miss = nir_imm_ivec2(b, 0, 0);
   nir_push_if(b, nir_ine_imm(b, nir_load_deref(b, committed_type), 0));
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);
   nir_def *uv = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                          .base = 512, .component = 3);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, uv, miss);
}

static nir_def *
gen1_rq_committed_scs_leaf_tag(nir_builder *b, nir_deref_instr *committed_type,
                               const struct gen1_rq_state *state)
{
   nir_def *miss = nir_imm_int64(b, 0);
   nir_def *type = nir_load_deref(b, committed_type);
   nir_def *is_tri = state->ignores_aabbs
      ? nir_ine_imm(b, type, 0)
      : nir_ieq_imm(b, type, 1);
   nir_push_if(b, is_tri);
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);
   nir_def *leaf = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                            .base = 1024, .component = 3);
   nir_def *tag = nir_pack_64_2x32(b, leaf);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, tag, miss);
}

static nir_def *
gen1_rq_committed_scs_node(nir_builder *b, nir_deref_instr *committed_type)
{
   nir_def *miss = nir_imm_int64(b, 0);
   nir_push_if(b, nir_ine_imm(b, nir_load_deref(b, committed_type), 0));
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);
   nir_def *node = gen1_rq_committed_instance_pointer(b, query, lane);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, node, miss);
}

static void
gen1_emit_candidate_step(nir_builder *b, nir_def *id, nir_def *query,
                         nir_def *lane, nir_deref_instr *active,
                         nir_deref_instr *cursor, nir_deref_instr *flags,
                         nir_deref_instr *minimum, nir_deref_instr *result[4],
                         nir_deref_instr *committed_type,
                         nir_deref_instr *committed_t,
                         nir_deref_instr *candidate[4],
                         nir_deref_instr *refills, nir_deref_instr *ctrl_deref,
                         nir_variable *more, nir_cf_list *body1_cf,
                         nir_cf_list *body2_cf, bool has_body2,
                         struct gen1_rq_state *state)
{
   const bool triangles_only = state->ignores_aabbs;
   nir_def *c_raw = nir_load_deref(b, cursor);
   nir_def *index = nir_u2u32(b, c_raw);
   nir_def *control = nir_load_deref(b, ctrl_deref);
   nir_def *count = nir_iand_imm(b, nir_ushr_imm(b, control, 21), 15);
   nir_if *has_cand_if = nir_push_if(b, nir_ult(b, index, count));
   nir_store_deref(b, cursor, nir_iadd_imm(b, c_raw, 1), 1);
   nir_def *ray_flags = nir_load_deref(b, flags);
   nir_def *dual_op_cull = nir_ieq_imm(b,
      nir_iand_imm(b, ray_flags,
                   SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask),
      SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask);
   nir_def *best = gen1_rq_load_best_t(b, result, committed_t,
                                       state->committed_in_scs);
   if (triangles_only) {
      /* The ray skips all boxes or the shader ignores them, so only triangles
       * can pass. Load the triangle distance (1936) first and reject
       * behind-best / below-tmin candidates before touching prefix (1920/1924)
       * or barycentrics (1928). */
      nir_def *offset = nir_iadd(b, nir_imul_imm(b, lane, 200),
                                    nir_imul_imm(b, index, 20));
      nir_def *distance = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
         .base = 1936, .component = 0);
      nir_def *interval = nir_iand(b,
         nir_fge(b, distance, nir_load_deref(b, minimum)),
         nir_fge(b, best, distance));
      nir_def *skip_tri = nir_ior(b, dual_op_cull,
         nir_test_mask(b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask));
      nir_if *interval_if = nir_push_if(b, nir_iand(b, interval, nir_inot(b, skip_tri)));
      if (state->cand_in_scs) {
         /* Only word1 (1924) is needed to reject hardware-queued AABBs; all
          * other candidate fields are loaded lazily from SCS at rq_load /
          * confirm sites without keeping candidate[0..3] live in registers. */
         nir_def *w1 = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
            .base = 1924, .component = 0);
         nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, w1, 27), 7);
         nir_def *is_box = nir_ieq_imm(b, leaf_type, 5);
         nir_if *valid_if = nir_push_if(b, nir_inot(b, is_box));
         if (more) {
            nir_store_var(b, more, nir_imm_true(b), 1);
         } else {
            state->fused_valid_if = valid_if;
            state->fused_cand_index = index;
            b->cursor = nir_cf_reinsert(body1_cf, b->cursor);
            if (has_body2)
               b->cursor = nir_cf_reinsert(body2_cf, b->cursor);
         }
         nir_pop_if(b, valid_if);
      } else {
         struct agx_gen1_ray_candidate c = { .distance = distance };
         if (state->cand_fields & GEN1_RQ_CAND_UV) {
            nir_def *quad = nir_load_scs_indexed_agx(b, 4, 32, offset, query,
               .base = 1920, .component = 0);
            c.compressed_address = nir_iand_imm(b,
               nir_pack_64_2x32(b, nir_channels(b, quad, 0x3)),
               UINT64_C(0xffffffffffff));
            c.flags = nir_ushr_imm(b, nir_channel(b, quad, 1), 16);
            c.barycentrics = nir_channels(b, quad, 0xc);
         } else {
            nir_def *prefix = nir_load_scs_indexed_agx(b, 2, 32, offset, query,
               .base = 1920, .component = 0);
            c.compressed_address = nir_iand_imm(b, nir_pack_64_2x32(b, prefix),
               UINT64_C(0xffffffffffff));
            c.flags = nir_ushr_imm(b, nir_channel(b, prefix, 1), 16);
            c.barycentrics = nir_imm_ivec2(b, 0, 0);
         }
         nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, c.flags, 11), 7);
         nir_def *is_box = nir_ieq_imm(b, leaf_type, 5);
         /* Hardware queues boxes all the same: reject them by the actual type. */
         nir_if *valid_if = nir_push_if(b, nir_inot(b, is_box));
         nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
         nir_def *packet[4], *opaque, *instance_flags;
         gen1_candidate_packet(b, query, lane, &c, paired, nir_imm_false(b),
                               distance, ray_flags, state->cand_fields, packet,
                               &opaque, &instance_flags);
         for (unsigned i = 0; i < 4; i++)
            nir_store_deref(b, candidate[i], packet[i], 15);
         if (more) {
            nir_store_var(b, more, nir_imm_true(b), 1);
         } else {
            b->cursor = nir_cf_reinsert(body1_cf, b->cursor);
            if (has_body2)
               b->cursor = nir_cf_reinsert(body2_cf, b->cursor);
         }
         nir_pop_if(b, valid_if);
      }
      nir_pop_if(b, interval_if);
   } else {
      struct agx_gen1_ray_candidate c = agx_nir_gen1_load_candidate(b, query, lane, index);
      nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, c.flags, 11), 7);
      nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
      nir_def *is_box = nir_ieq_imm(b, leaf_type, 5);
      nir_def *skip = nir_ior(b, dual_op_cull, nir_bcsel(b, is_box,
         nir_test_mask(b, ray_flags, SpvRayFlagsSkipAABBsKHRMask),
         nir_test_mask(b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask)));
      nir_def *aabb = is_box;
      nir_def *distance =
         nir_bcsel(b, aabb, nir_channel(b, c.barycentrics, 0), c.distance);
      /* Native box testing already establishes overlap with the initial ray
       * interval. Its entry may lie before tmin while its exit lies after it. */
      nir_def *interval = nir_iand(b, nir_ior(b, aabb,
         nir_fge(b, distance, nir_load_deref(b, minimum))), nir_fge(b, best, distance));
      nir_if *valid_if = nir_push_if(b, nir_iand(b, interval, nir_inot(b, skip)));
      /* Hardware handles opaque triangle commits, facing culls, single opacity
       * culls, and SkipTriangles directly. Any surviving candidate here is
       * guaranteed to be an unculled non-opaque triangle or procedural AABB. */
      if (!state->cand_in_scs) {
         nir_def *packet[4], *opaque, *instance_flags;
         gen1_candidate_packet(b, query, lane, &c, paired, aabb, distance, ray_flags,
                               state->cand_fields, packet, &opaque, &instance_flags);
         for (unsigned i = 0; i < 4; i++)
            nir_store_deref(b, candidate[i], packet[i], 15);
      }
      if (more) {
         nir_store_var(b, more, nir_imm_true(b), 1);
      } else {
         if (state->cand_in_scs) {
            state->fused_valid_if = valid_if;
            state->fused_cand_index = index;
         }
         b->cursor = nir_cf_reinsert(body1_cf, b->cursor);
         if (has_body2)
            b->cursor = nir_cf_reinsert(body2_cf, b->cursor);
      }
      nir_pop_if(b, valid_if);
   }
   nir_push_else(b, has_cand_if);
   nir_def *refill = nir_iadd_imm(b, nir_load_deref(b, refills), 1);
   nir_store_deref(b, refills, refill, 1);
   nir_if *done_if = nir_push_if(b, nir_ior(b, nir_ieq_imm(b, nir_iand_imm(b, control, 1), 0),
      nir_ugt_imm(b, refill, AGX_GEN1_CANDIDATE_REFILL_BOUND)));
   nir_store_deref(b, active, nir_imm_false(b), 1);
   nir_push_else(b, done_if);
   nir_def *completed = gen1_rq_refill_with_control(
      b, query, lane, id,
      gen1_rq_load_best_t(b, result, committed_t, state->committed_in_scs),
      control, true, state->layout->payload_uniform,
      state->layout->status_uniform);
   nir_store_deref(b, active, completed, 1);
   gen1_rq_merge_hw_commit(b, id, query, lane, flags, active, result,
                           committed_type, committed_t, state->committed_in_scs,
                           state->hw_fields, false, false, false,
                           (state->common_flags & SpvRayFlagsTerminateOnFirstHitKHRMask) != 0,
                           state->layout->payload_uniform);
   nir_if *refill_active_if = nir_push_if(b, nir_load_deref(b, active));
   nir_def *new_ctrl = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
                                                .base = 1792, .component = 2);
   nir_store_deref(b, ctrl_deref, new_ctrl, 1);
   /* Retiring the SCS control load here (before the loop footer break_if)
    * avoids a loop-carried scoreboard drain on every candidate iteration and
    * exits immediately when refill finished with neither candidates nor
    * pending traversal. */
   nir_store_deref(b, active,
      nir_ine_imm(b, nir_iand_imm(b, new_ctrl, 0x01e00001u), 0), 1);
   nir_store_deref(b, cursor, nir_imm_intN_t(b, 0, 16), 1);
   nir_pop_if(b, refill_active_if);
   nir_pop_if(b, done_if);
   nir_pop_if(b, has_cand_if);
   /* Funnel all candidate-loop exits into one bottom-of-loop break so the
    * AGX3 backend sees a single n=1 footer instead of nested n=2/n=3 breaks. */
   if (more) {
      nir_break_if(b, nir_ior(b, nir_load_var(b, more),
                              nir_inot(b, nir_load_deref(b, active))));
   } else {
      nir_break_if(b, nir_inot(b, nir_load_deref(b, active)));
   }
}

static void
gen1_candidate_next(nir_builder *b, nir_deref_instr *active,
                    nir_deref_instr *cursor, nir_deref_instr *flags,
                    nir_deref_instr *minimum, nir_deref_instr *result[4],
                    nir_deref_instr *committed_type,
                    nir_deref_instr *committed_t,
                    nir_deref_instr *candidate[4], nir_deref_instr *refills,
                    nir_variable *more, struct gen1_rq_state *state)
{
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *lane = nir_iand_imm(b, id, 31);
   nir_def *query = nir_iadd_imm(
      b, nir_imul_imm(b, nir_ushr_imm(b, id, 5), 304 * 32), 0x2f8000);
   /* Cache the SCS control word across iterations of this proceed call so
    * rejected candidates and refills skip redundant load_scs(1792) without
    * adding a live register across the caller's any-hit / intersection body. */
   nir_variable *ctrl_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rq_ctrl");
   nir_deref_instr *ctrl_deref = nir_build_deref_var(b, ctrl_var);
   nir_store_deref(b, ctrl_deref,
      nir_load_scs_indexed_agx(b, 1, 32, query, lane, .base = 1792, .component = 2), 1);
   nir_push_loop(b);
   gen1_emit_candidate_step(b, id, query, lane, active, cursor, flags, minimum,
                            result, committed_type, committed_t, candidate,
                            refills, ctrl_deref, more, NULL, NULL, false, state);
   nir_pop_loop(b, NULL);
}

/* Four words that identify a candidate of a ray and sort by distance: the
 * distance as an ordered integer, the leaf address with the triangle of a pair
 * in its low bit (leaves are word aligned), and the instance pointer. */
static nir_def *
gen1_candidate_key(nir_builder *b, const struct agx_gen1_ray_candidate *c,
                   nir_def *paired, nir_def *distance, nir_def *node)
{
   nir_def *ordered = nir_ixor(b, distance,
      nir_ior_imm(b, nir_ishr_imm(b, distance, 31), 0x80000000));
   nir_def *second = nir_iand(b, nir_b2i32(b, paired),
                              nir_ushr_imm(b, c->flags, 10));
   nir_def *leaf = c->compressed_address;
   return nir_vec4(b, ordered,
      nir_ior(b, nir_unpack_64_2x32_split_x(b, leaf), second),
      nir_ior(b, nir_unpack_64_2x32_split_y(b, leaf),
              nir_ishl_imm(b, nir_unpack_64_2x32_split_y(b, node), 16)),
      nir_unpack_64_2x32_split_x(b, node));
}

static nir_def *
gen1_candidate_key_less(nir_builder *b, nir_def *x, nir_def *y)
{
   nir_def *less = nir_imm_false(b);
   for (unsigned i = 4; i-- > 0;) {
      nir_def *xi = nir_channel(b, x, i), *yi = nir_channel(b, y, i);
      less = nir_ior(b, nir_ult(b, xi, yi),
                     nir_iand(b, nir_ieq(b, xi, yi), less));
   }
   return less;
}

/* Finish the traversal a restarted query just launched and return its next
 * candidate, the one with the lowest key above the last one it returned.
 *
 * All queries of a thread traverse in the same SCS storage. The candidate queue
 * and the control word are only a part of it: a suspended traversal, which is
 * one with more candidates than the queue holds or with candidates in a second
 * instance, also has its stack there. So a query whose traversal another launch
 * may overwrite does not leave anything in the SCS for its next Proceed. It
 * launches again instead, up to the closest hit so far, and runs to the end.
 * Hardware may find the candidates in a different order then, because the closest
 * hit prunes the traversal, but the keys do not depend on that. */
static void
gen1_rq_next_in_order(nir_builder *b, const struct gen1_rq_state *state,
                      nir_deref_instr *active, nir_deref_instr *flags,
                      nir_deref_instr *minimum, nir_deref_instr *result[4],
                      nir_deref_instr *candidate[4], nir_deref_instr *refills,
                      nir_deref_instr *reported, nir_variable *more)
{
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *query, *lane;
   gen1_rq_scs_query_lane(b, &query, &lane);

   nir_variable *next =
      nir_local_variable_create(b->impl, glsl_uvec4_type(), "rq_next");
   nir_variable *index_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rq_index");
   nir_store_var(b, next, nir_imm_ivec4(b, ~0, ~0, ~0, ~0), 15);
   nir_store_deref(b, refills, nir_imm_int(b, 0), 1);

   nir_def *ray_flags = nir_load_deref(b, flags);
   nir_def *last = nir_load_deref(b, reported);

   nir_push_loop(b);
   nir_def *control = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
                                               .base = 1792, .component = 2);
   nir_def *count = nir_iand_imm(b, nir_ushr_imm(b, control, 21), 15);
   /* Every candidate of a queue is in the same instance. */
   nir_def *node = agx_nir_gen1_candidate_instance_pointer(b, query, lane);
   nir_def *best = nir_channel(b, nir_load_deref(b, result[1]), 2);

   nir_store_var(b, index_var, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *index = nir_load_var(b, index_var);
      nir_break_if(b, nir_uge(b, index, count));
      nir_store_var(b, index_var, nir_iadd_imm(b, index, 1), 1);

      /* The same tests as in gen1_emit_candidate_step(). */
      struct agx_gen1_ray_candidate c =
         agx_nir_gen1_load_candidate(b, query, lane, index);
      nir_def *leaf_type = nir_iand_imm(b, nir_ushr_imm(b, c.flags, 11), 7);
      nir_def *paired = nir_ieq_imm(b, leaf_type, 1);
      nir_def *aabb = nir_ieq_imm(b, leaf_type, 5);
      nir_def *distance =
         nir_bcsel(b, aabb, nir_channel(b, c.barycentrics, 0), c.distance);
      const uint32_t cull_both =
         SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask;
      nir_def *skip = nir_ior(b,
         nir_ieq_imm(b, nir_iand_imm(b, ray_flags, cull_both), cull_both),
         nir_bcsel(b, aabb,
            nir_test_mask(b, ray_flags, SpvRayFlagsSkipAABBsKHRMask),
            nir_test_mask(b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask)));
      nir_def *interval = nir_iand(b,
         nir_ior(b, aabb, nir_fge(b, distance, nir_load_deref(b, minimum))),
         nir_fge(b, best, distance));

      nir_def *key = gen1_candidate_key(b, &c, paired, distance, node);
      nir_def *in_order = nir_iand(b,
         gen1_candidate_key_less(b, last, key),
         gen1_candidate_key_less(b, key, nir_load_var(b, next)));
      nir_push_if(b, nir_iand(b, nir_iand(b, interval, nir_inot(b, skip)),
                              in_order));
      nir_def *packet[4], *opaque, *instance_flags;
      gen1_candidate_packet(b, query, lane, &c, paired, aabb, distance,
                            ray_flags, state->cand_fields, packet, &opaque,
                            &instance_flags);
      for (unsigned i = 0; i < 4; i++)
         nir_store_deref(b, candidate[i], packet[i], 15);
      nir_store_var(b, next, key, 15);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   nir_def *refill = nir_iadd_imm(b, nir_load_deref(b, refills), 1);
   nir_store_deref(b, refills, refill, 1);
   nir_break_if(b, nir_ior(b,
      nir_ieq_imm(b, nir_iand_imm(b, control, 1), 0),
      nir_ugt_imm(b, refill, AGX_GEN1_CANDIDATE_REFILL_BOUND)));
   nir_def *completed = gen1_rq_refill_with_control(
      b, query, lane, id, best, control, true,
      state->layout->payload_uniform, state->layout->status_uniform);
   nir_store_deref(b, active, completed, 1);
   gen1_rq_merge_hw_commit(b, id, query, lane, flags, active, result,
                           NULL, NULL, false, state->hw_fields, false, false,
                           false,
                           (state->common_flags &
                            SpvRayFlagsTerminateOnFirstHitKHRMask) != 0,
                           state->layout->payload_uniform);
   nir_break_if(b, nir_inot(b, nir_load_deref(b, active)));
   nir_pop_loop(b, NULL);

   /* A refill may have committed a hit in front of the candidate. The other
    * candidates are not closer, so the query is finished then. */
   nir_def *key = nir_load_var(b, next);
   nir_def *found = nir_iand(b,
      nir_iand(b, nir_load_deref(b, active),
               nir_ine_imm(b, nir_channel(b, key, 0), UINT32_MAX)),
      nir_iand(b,
         nir_uge(b, nir_imm_int(b, AGX_GEN1_CANDIDATE_REFILL_BOUND),
                 nir_load_deref(b, refills)),
         nir_fge(b, nir_channel(b, nir_load_deref(b, result[1]), 2),
                 nir_channel(b, nir_load_deref(b, candidate[1]), 2))));
   nir_store_deref(b, active, found, 1);
   nir_store_deref(b, reported, key, 15);
   nir_store_var(b, more, found, 1);
}

static bool
gen1_cf_list_has_direct_continue(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_instr *last = nir_block_last_instr(block);
         if (last && last->type == nir_instr_type_jump &&
             nir_instr_as_jump(last)->type == nir_jump_continue)
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (gen1_cf_list_has_direct_continue(&nif->then_list) ||
             gen1_cf_list_has_direct_continue(&nif->else_list))
            return true;
      }
   }
   return false;
}

struct gen1_rq_demoted_phi {
   nir_phi_instr *phi;
   nir_variable *var;
   bool used_outside;
};

/* Fuse a canonical `while (rq_proceed(q)) { body(); }` loop immediately
 * following an eager `rq_initialize(q)` into a single candidate/refill loop
 * guarded by `if (active)`. This eliminates the inner candidate loop, the
 * `rq_more` flag, dead `candidate[0..3]` loop PHIs, redundant per-iteration
 * SCS control loads (`0x700`), and repeated `load_scs_thread_index_agx`
 * addressing. */
static bool
gen1_rq_fuse_proceed_loop(nir_builder *b, nir_loop *loop,
                          nir_intrinsic_instr *proceed,
                          nir_deref_instr *active, nir_deref_instr *cursor,
                          nir_deref_instr *flags, nir_deref_instr *minimum,
                          nir_deref_instr *result[4],
                          nir_deref_instr *committed_type,
                          nir_deref_instr *committed_t,
                          nir_deref_instr *candidate[4],
                          nir_deref_instr *refills,
                          nir_deref_instr *ctrl_deref,
                          struct gen1_rq_state *state)
{
   /* With maximal reconvergence the outer proceed loop invocations must stay
    * together across iterations; fusing with candidate rejection/refill could
    * separate them. */
   if (b->shader->info.maximally_reconverges)
      return false;

   nir_block *hdr = nir_loop_first_block(loop);
   nir_if *nif = nir_cf_node_as_if(nir_cf_node_next(&hdr->cf_node));
   nir_def *cond = nif->condition.ssa;
   nir_alu_instr *cond_alu = NULL;
   bool invert = false;

   if (cond == &proceed->def) {
      nir_foreach_use_including_if(src, &proceed->def) {
         if (!nir_src_is_if(src) || nir_src_use_if(src) != nif)
            return false;
      }
   } else {
      cond_alu = nir_instr_as_alu(nir_def_instr(cond));
      invert = (cond_alu->op == nir_op_inot || cond_alu->op == nir_op_ieq);
      nir_foreach_use_including_if(src, &proceed->def) {
         if (nir_src_is_if(src) || nir_src_use_instr(src) != &cond_alu->instr)
            return false;
      }
      nir_foreach_use_including_if(src, &cond_alu->def) {
         if (!nir_src_is_if(src) || nir_src_use_if(src) != nif)
            return false;
      }
   }

   /* Reject if any header or post-loop PHI cannot be demoted to a GLSL local
    * variable. */
   nir_foreach_phi(phi, hdr) {
      if (!gen1_rq_glsl_type_for_def(&phi->def))
         return false;
   }
   nir_block *preheader =
      nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *after_loop =
      nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   nir_foreach_phi(phi, after_loop) {
      if (!gen1_rq_glsl_type_for_def(&phi->def))
         return false;
   }

   struct exec_list *cont_list = invert ? &nif->else_list : &nif->then_list;
   nir_block *body1_last =
      invert ? nir_if_last_else_block(nif) : nir_if_last_then_block(nif);
   nir_cf_node *after_if = nir_cf_node_next(&nif->cf_node);
   const bool body2_empty =
      after_if && nir_cf_node_is_last(after_if) &&
      after_if->type == nir_cf_node_block &&
      exec_list_is_empty(&nir_cf_node_as_block(after_if)->instr_list);
   if (nir_block_ends_in_jump(body1_last) && !body2_empty)
      return false;

   /* Do not fuse if another ray query launches or proceeds inside this loop
    * (would clobber SCS state), or if the body contains heavy memory traffic
    * (texture/image ops, global stores/atomics, or multiple global/SSBO loads):
    * fusing interleaves high-latency memory fetches with candidate rejects and
    * HW continue_ray refills across divergent warp lanes. */
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr == &proceed->instr)
            continue;
         if (instr->type == nir_instr_type_tex)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_rq_initialize:
         case nir_intrinsic_rq_proceed:
         case nir_intrinsic_intersect_ray_gen1_agx:
         case nir_intrinsic_image_load:
         case nir_intrinsic_image_sparse_load:
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_bindless_image_sparse_load:
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_bindless_image_atomic:
         case nir_intrinsic_bindless_image_atomic_swap:
         case nir_intrinsic_image_deref_load:
         case nir_intrinsic_image_deref_sparse_load:
         case nir_intrinsic_image_deref_store:
         case nir_intrinsic_image_deref_atomic:
         case nir_intrinsic_image_deref_atomic_swap:
         case nir_intrinsic_image_heap_load:
         case nir_intrinsic_image_heap_sparse_load:
         case nir_intrinsic_image_heap_store:
         case nir_intrinsic_image_heap_atomic:
         case nir_intrinsic_image_heap_atomic_swap:
         case nir_intrinsic_load_global:
         case nir_intrinsic_load_global_bounded:
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_load_global_constant_bounded:
         case nir_intrinsic_load_global_constant_offset:
         case nir_intrinsic_load_global_offset:
         case nir_intrinsic_load_global_predicated_agx:
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_store_global:
         case nir_intrinsic_store_global_bounded:
         case nir_intrinsic_store_global_offset:
         case nir_intrinsic_store_ssbo:
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap:
         case nir_intrinsic_global_atomic_agx:
         case nir_intrinsic_global_atomic_swap_agx:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
            return false;
         default:
            break;
         }
      }
   }

   const bool has_continue = gen1_cf_list_has_direct_continue(&loop->body);

   /* Demote post-loop PHIs to local variables before deleting `nif` and
    * wrapping `loop` in `if (active)` so the rewritten break edges keep valid
    * SSA. Any header PHI referenced by an inside-loop store is rewritten below
    * when loop header PHIs are demoted. */
   nir_block *exit_blk =
      invert ? nir_if_first_then_block(nif) : nir_if_first_else_block(nif);
   struct util_dynarray after_demoted = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, after_loop) {
      nir_variable *var = nir_local_variable_create(
         b->impl, gen1_rq_glsl_type_for_def(&phi->def), "rq_loop_exit_phi");
      struct gen1_rq_demoted_phi entry = {
         .phi = phi,
         .var = var,
      };
      util_dynarray_append(&after_demoted, entry);
   }
   util_dynarray_foreach(&after_demoted, struct gen1_rq_demoted_phi, entry) {
      nir_phi_instr *phi = entry->phi;
      const unsigned mask = nir_component_mask(phi->def.num_components);
      nir_phi_src *exit_src = nir_phi_get_src_from_block(phi, exit_blk);
      assert(exit_src != NULL);
      nir_def *edef = exit_src->src.ssa;
      nir_instr *einstr = nir_def_instr(edef);
      if (einstr->type == nir_instr_type_phi && einstr->block == hdr) {
         nir_phi_instr *hphi = nir_instr_as_phi(einstr);
         nir_foreach_phi_src(hsrc, hphi) {
            b->cursor = nir_after_block_before_jump(hsrc->pred);
            nir_store_var(b, entry->var, hsrc->src.ssa, mask);
         }
      } else {
         b->cursor = nir_after_block_before_jump(preheader);
         nir_store_var(b, entry->var, edef, mask);
      }
      nir_foreach_phi_src(src, phi) {
         if (src->pred == exit_blk)
            continue;
         b->cursor = nir_after_block_before_jump(src->pred);
         nir_store_var(b, entry->var, src->src.ssa, mask);
      }
   }
   b->cursor = nir_after_phis(after_loop);
   util_dynarray_foreach(&after_demoted, struct gen1_rq_demoted_phi, entry) {
      nir_def *out_val = nir_load_var(b, entry->var);
      nir_def_rewrite_uses(&entry->phi->def, out_val);
   }
   util_dynarray_foreach(&after_demoted, struct gen1_rq_demoted_phi, entry) {
      nir_instr_remove(&entry->phi->instr);
   }
   util_dynarray_fini(&after_demoted);

   /* Demote loop header PHIs to local variables in two passes so cyclic PHIs
    * preserve exact parallel-copy semantics across refill and body edges. */
   struct util_dynarray demoted = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, hdr) {
      enum glsl_base_type base;
      switch (phi->def.bit_size) {
      case 1:  base = GLSL_TYPE_BOOL; break;
      case 8:  base = GLSL_TYPE_UINT8; break;
      case 16: base = GLSL_TYPE_UINT16; break;
      case 32: base = GLSL_TYPE_UINT; break;
      case 64: base = GLSL_TYPE_UINT64; break;
      default: UNREACHABLE("checked above");
      }
      nir_variable *var = nir_local_variable_create(
         b->impl, glsl_vector_type(base, phi->def.num_components), "rq_loop_phi");
      struct gen1_rq_demoted_phi entry = {
         .phi = phi,
         .var = var,
         .used_outside = gen1_def_used_outside_cf_node(&phi->def, &loop->cf_node),
      };
      util_dynarray_append(&demoted, entry);
   }
   util_dynarray_foreach(&demoted, struct gen1_rq_demoted_phi, entry) {
      nir_phi_instr *phi = entry->phi;
      nir_foreach_phi_src(src, phi) {
         b->cursor = nir_after_block_before_jump(src->pred);
         nir_store_var(b, entry->var, src->src.ssa,
                       nir_component_mask(phi->def.num_components));
      }
   }
   util_dynarray_foreach(&demoted, struct gen1_rq_demoted_phi, entry) {
      nir_phi_instr *phi = entry->phi;
      b->cursor = nir_after_phis(hdr);
      nir_def *in_val = nir_load_var(b, entry->var);
      nir_foreach_use_including_if_safe(use, &phi->def) {
         if (!gen1_src_inside_cf_node(use, &loop->cf_node))
            continue;
         nir_src_rewrite(use, in_val);
      }
   }

   /* Re-evaluate whether the tail after `nif` is empty AFTER PHI demotion,
    * because demoting header PHIs for `if (proceed) { body } else { break }`
    * inserts `rq_loop_phi` stores into `after_if`. Extracting before checking
    * would leave those stores behind to merge into `hdr` ahead of `body1_cf`. */
   const bool has_body2 =
      !(after_if && nir_cf_node_is_last(after_if) &&
        after_if->type == nir_cf_node_block &&
        exec_list_is_empty(&nir_cf_node_as_block(after_if)->instr_list));

   /* Extract the loop body before removing `if (!proceed) break`. */
   nir_cf_list body1_cf, body2_cf;
   nir_cf_extract(&body1_cf, nir_before_cf_list(cont_list),
                  nir_after_cf_list(cont_list));
   if (has_body2) {
      nir_cf_extract(&body2_cf, nir_after_cf_node(&nif->cf_node),
                     nir_after_cf_list(&loop->body));
   }
   nir_cf_node_remove(&nif->cf_node);
   if (cond_alu)
      nir_instr_remove(&cond_alu->instr);
   nir_instr_remove(&proceed->instr);

   /* Wrap the loop in `if (active)`. Keep SCS thread addressing local to the
    * loop step so `id`/`lane`/`query` are not kept live across the user body. */
   nir_cf_list loop_cf;
   b->cursor = nir_cf_extract(&loop_cf, nir_before_cf_node(&loop->cf_node),
                              nir_after_cf_node(&loop->cf_node));
   nir_if *guard = nir_push_if(b, nir_load_deref(b, active));
   nir_store_deref(b, active, nir_imm_true(b), 1);
   nir_cf_reinsert(&loop_cf, b->cursor);
   nir_pop_if(b, guard);

   /* Repair any outside-loop uses of demoted header PHIs after `guard`, then
    * remove the old PHI instructions. */
   util_dynarray_foreach(&demoted, struct gen1_rq_demoted_phi, entry) {
      if (entry->used_outside) {
         nir_def *out_val = nir_load_var(b, entry->var);
         nir_def_rewrite_uses(&entry->phi->def, out_val);
      }
      nir_instr_remove(&entry->phi->instr);
   }
   util_dynarray_fini(&demoted);

   /* Emit the single fused candidate/refill step directly inside `loop`. */
   hdr = nir_loop_first_block(loop);
   b->cursor = nir_after_block(hdr);
   if (has_continue)
      nir_break_if(b, nir_inot(b, nir_load_deref(b, active)));
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *lane = nir_iand_imm(b, id, 31);
   nir_def *query = nir_iadd_imm(
      b, nir_imul_imm(b, nir_ushr_imm(b, id, 5), 304 * 32), 0x2f8000);
   gen1_emit_candidate_step(b, id, query, lane, active, cursor, flags, minimum,
                            result, committed_type, committed_t, candidate,
                            refills, ctrl_deref, NULL, &body1_cf, &body2_cf,
                            has_body2, state);

   state->fused_proceed = proceed;
   return true;
}

static bool
gen1_block_has_uncond_rq_init(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_terminate ||
          intr->intrinsic == nir_intrinsic_terminate_if ||
          intr->intrinsic == nir_intrinsic_demote ||
          intr->intrinsic == nir_intrinsic_demote_if)
         return false;
      if (intr->intrinsic == nir_intrinsic_rq_initialize)
         return true;
   }
   return false;
}

static bool
gen1_if_guards_nonzero_as_init(nir_cf_node *node, nir_def *common_as_def)
{
   if (!node || node->type != nir_cf_node_if || !common_as_def)
      return false;
   nir_if *nif = nir_cf_node_as_if(node);
   nir_instr *ci = nir_def_instr(nif->condition.ssa);
   if (ci->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (alu->op != nir_op_ine && alu->op != nir_op_ieq)
      return false;
   bool match =
      (alu->src[0].src.ssa == common_as_def &&
       nir_src_is_const(alu->src[1].src) &&
       nir_src_as_uint(alu->src[1].src) == 0) ||
      (alu->src[1].src.ssa == common_as_def &&
       nir_src_is_const(alu->src[0].src) &&
       nir_src_as_uint(alu->src[0].src) == 0);
   if (!match)
      return false;
   nir_block *taken = (alu->op == nir_op_ine)
      ? nir_if_first_then_block(nif)
      : nir_if_first_else_block(nif);
   return gen1_block_has_uncond_rq_init(taken);
}

static bool
gen1_rq_has_ray_query_vars(const nir_shader *shader,
                           const nir_function_impl *impl)
{
   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.ray_query)
         return true;
   }
   nir_foreach_variable_in_shader(var, shader) {
      if (var->data.ray_query)
         return true;
   }
   return false;
}

struct gen1_rq_alias_var {
   nir_variable *orig_var;
   nir_variable *rep_var;
   uint32_t parent;
   uint32_t store_count;
   uint32_t adj_size;
   struct list_head dst_copies;
   struct list_head adj;
};

struct gen1_rq_alias_copy_end {
   struct list_head link;
   uint32_t copy_idx;
};

struct gen1_rq_alias_copy {
   nir_intrinsic_instr *store;
   uint32_t dst_id;
   uint32_t src_id;
   bool queued;
   bool removed;
   struct list_head dst_link;
   struct gen1_rq_alias_copy_end ends[2];
};

static uint32_t
gen1_rq_alias_find(struct gen1_rq_alias_var *vars, uint32_t id)
{
   uint32_t root = id;
   while (vars[root].parent != root)
      root = vars[root].parent;
   while (vars[id].parent != root) {
      uint32_t next = vars[id].parent;
      vars[id].parent = root;
      id = next;
   }
   return root;
}

static int
gen1_rq_alias_lookup_var(const struct gen1_rq_alias_var *vars,
                         uint32_t num_vars,
                         struct hash_table *var_map,
                         nir_variable *var)
{
   if (var_map) {
      struct hash_entry *entry = _mesa_hash_table_search(var_map, var);
      return entry ? (int)((uintptr_t)entry->data - 1) : -1;
   }
   for (uint32_t i = 0; i < num_vars; ++i) {
      if (vars[i].orig_var == var)
         return (int)i;
   }
   return -1;
}

static uint32_t
gen1_rq_alias_get_var(struct util_dynarray *vars_arr,
                      struct hash_table **var_map,
                      nir_variable *var)
{
   uint32_t num_vars =
      util_dynarray_num_elements(vars_arr, struct gen1_rq_alias_var);
   struct gen1_rq_alias_var *vars = vars_arr->data;

   int existing = gen1_rq_alias_lookup_var(vars, num_vars, *var_map, var);
   if (existing >= 0)
      return (uint32_t)existing;

   if (!*var_map && num_vars >= 8) {
      *var_map = _mesa_pointer_hash_table_create(NULL);
      for (uint32_t i = 0; i < num_vars; ++i) {
         _mesa_hash_table_insert(*var_map, vars[i].orig_var,
                                 (void *)(uintptr_t)(i + 1));
      }
   }

   uint32_t id = num_vars;
   struct gen1_rq_alias_var entry = {
      .orig_var = var,
      .rep_var = var,
      .parent = id,
   };
   util_dynarray_append(vars_arr, entry);
   if (*var_map) {
      _mesa_hash_table_insert(*var_map, var, (void *)(uintptr_t)(id + 1));
   }
   return id;
}

static bool
gen1_rq_alias_copies(nir_function_impl *impl)
{
   if (!gen1_rq_has_ray_query_vars(impl->function->shader, impl))
      return false;

   struct util_dynarray vars_arr = UTIL_DYNARRAY_INIT;
   struct util_dynarray copies_arr = UTIL_DYNARRAY_INIT;
   struct hash_table *var_map = NULL;

   /* Pass 1: count all store_deref / copy_deref writes to ray_query variables
    * and collect candidate ray_query-to-ray_query var copy stores. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *s = nir_instr_as_intrinsic(instr);
         if (s->intrinsic != nir_intrinsic_store_deref &&
             s->intrinsic != nir_intrinsic_copy_deref)
            continue;
         nir_deref_instr *dst = nir_src_as_deref(s->src[0]);
         nir_variable *dst_var = dst ? nir_deref_instr_get_variable(dst) : NULL;
         if (!dst_var || !dst_var->data.ray_query)
            continue;

         uint32_t dst_id = gen1_rq_alias_get_var(&vars_arr, &var_map, dst_var);
         util_dynarray_element(&vars_arr, struct gen1_rq_alias_var, dst_id)
            ->store_count++;

         if (s->intrinsic != nir_intrinsic_store_deref ||
             dst->deref_type != nir_deref_type_var)
            continue;
         nir_intrinsic_instr *load = nir_src_as_intrinsic(s->src[1]);
         if (!load || load->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *src = nir_src_as_deref(load->src[0]);
         if (!src || src->deref_type != nir_deref_type_var ||
             !src->var->data.ray_query)
            continue;

         uint32_t src_id = gen1_rq_alias_get_var(&vars_arr, &var_map, src->var);
         struct gen1_rq_alias_copy copy = {
            .store = s,
            .dst_id = dst_id,
            .src_id = src_id,
         };
         util_dynarray_append(&copies_arr, copy);
      }
   }

   uint32_t num_copies =
      util_dynarray_num_elements(&copies_arr, struct gen1_rq_alias_copy);
   if (num_copies == 0) {
      util_dynarray_fini(&copies_arr);
      util_dynarray_fini(&vars_arr);
      if (var_map)
         _mesa_hash_table_destroy(var_map, NULL);
      return false;
   }

   uint32_t num_vars =
      util_dynarray_num_elements(&vars_arr, struct gen1_rq_alias_var);
   struct gen1_rq_alias_var *vars = vars_arr.data;
   struct gen1_rq_alias_copy *copies = copies_arr.data;

   for (uint32_t i = 0; i < num_vars; ++i) {
      list_inithead(&vars[i].dst_copies);
      list_inithead(&vars[i].adj);
   }

   uint32_t ready_stack[64];
   uint32_t *ready = num_copies <= ARRAY_SIZE(ready_stack)
      ? ready_stack : malloc(num_copies * sizeof(*ready));
   uint32_t q_head = 0, q_tail = 0;

   for (uint32_t i = 0; i < num_copies; ++i) {
      struct gen1_rq_alias_copy *c = &copies[i];
      list_addtail(&c->dst_link, &vars[c->dst_id].dst_copies);
      if (c->dst_id == c->src_id) {
         c->queued = true;
         ready[q_tail++] = i;
      } else {
         c->ends[0].copy_idx = i;
         c->ends[1].copy_idx = i;
         list_addtail(&c->ends[0].link, &vars[c->dst_id].adj);
         list_addtail(&c->ends[1].link, &vars[c->src_id].adj);
         vars[c->dst_id].adj_size++;
         vars[c->src_id].adj_size++;
         if (vars[c->dst_id].store_count == 1 &&
             vars[c->dst_id].rep_var->data.mode == nir_var_function_temp) {
            c->queued = true;
            ready[q_tail++] = i;
         }
      }
   }

   /* Worklist fixpoint: union-find with small-to-large adjacency merging. */
   bool progress = false;
   bool any_aliased = false;
   while (q_head < q_tail) {
      uint32_t idx = ready[q_head++];
      struct gen1_rq_alias_copy *c = &copies[idx];
      if (c->removed)
         continue;

      uint32_t u = gen1_rq_alias_find(vars, c->dst_id);
      uint32_t w = gen1_rq_alias_find(vars, c->src_id);

      if (u == w) {
         c->removed = true;
         list_del(&c->dst_link);
         nir_instr_remove(&c->store->instr);
         progress = true;

         assert(vars[u].store_count > 0);
         vars[u].store_count--;
         if (vars[u].store_count == 1 &&
             vars[u].rep_var->data.mode == nir_var_function_temp &&
             !list_is_empty(&vars[u].dst_copies)) {
            struct gen1_rq_alias_copy *only = list_first_entry(
               &vars[u].dst_copies, struct gen1_rq_alias_copy, dst_link);
            if (!only->queued) {
               only->queued = true;
               assert(q_tail < num_copies);
               ready[q_tail++] = (uint32_t)(only - copies);
            }
         }
         continue;
      }

      if (vars[u].store_count != 1 ||
          vars[u].rep_var->data.mode != nir_var_function_temp)
         continue;

      c->removed = true;
      list_del(&c->dst_link);
      assert(list_is_empty(&vars[u].dst_copies));
      nir_instr_remove(&c->store->instr);
      progress = true;
      any_aliased = true;

      /* Alias class u -> class w: w's representative variable and store_count
       * survive regardless of which class is smaller for adjacency merging. */
      nir_variable *surviving_var = vars[w].rep_var;
      uint32_t surviving_stores = vars[w].store_count;

      uint32_t small = vars[u].adj_size <= vars[w].adj_size ? u : w;
      uint32_t large = (small == u) ? w : u;

      vars[small].parent = large;
      vars[large].rep_var = surviving_var;
      vars[large].store_count = surviving_stores;
      vars[large].adj_size += vars[small].adj_size;

      if (large != w) {
         assert(list_is_empty(&vars[large].dst_copies));
         list_replace(&vars[w].dst_copies, &vars[large].dst_copies);
         list_inithead(&vars[w].dst_copies);
      }

      list_for_each_entry_safe(struct gen1_rq_alias_copy_end, end,
                               &vars[small].adj, link) {
         list_del(&end->link);
         struct gen1_rq_alias_copy *other = &copies[end->copy_idx];
         if (other->removed)
            continue;
         if (gen1_rq_alias_find(vars, other->dst_id) ==
             gen1_rq_alias_find(vars, other->src_id)) {
            if (!other->queued) {
               other->queued = true;
               assert(q_tail < num_copies);
               ready[q_tail++] = end->copy_idx;
            }
         } else {
            list_addtail(&end->link, &vars[large].adj);
         }
      }
   }

   /* Pass 2: rewrite all deref_var instructions in a single linear walk. */
   if (any_aliased) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || !d->var->data.ray_query)
               continue;
            int id = gen1_rq_alias_lookup_var(vars, num_vars, var_map, d->var);
            if (id < 0)
               continue;
            nir_variable *target =
               vars[gen1_rq_alias_find(vars, (uint32_t)id)].rep_var;
            if (target != d->var) {
               d->var = target;
               d->modes = target->data.mode;
            }
         }
      }
   }

   if (ready != ready_stack)
      free(ready);
   util_dynarray_fini(&copies_arr);
   util_dynarray_fini(&vars_arr);
   if (var_map)
      _mesa_hash_table_destroy(var_map, NULL);

   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

/* A candidate-layout compute kernel ends with destination-less SCS loads over
 * storage its warp used: once per thread that launched a query, after
 * everything else the kernel does, between a traversal barrier of the scope
 * used ahead of a launch and one of the scope a traversal program ends with.
 * Every such lane issues every load. A row is what a warp reaches with four
 * words a lane: 512 bytes. The generated traversal programs end with the same
 * kind of load.
 *
 * The loads name the per-thread storage a query of the warp used, in this
 * order: the payload records the kernel stored to itself, the warp's records
 * in the two other per-thread areas below the query blocks
 * (GEN1_RQ_LEVEL_PAYLOADS and GEN1_RQ_THREAD_RECORDS), and the warp's query
 * block as far as its last instance pointer.
 *
 * Without them every ray query costs a fixed amount more on the GPU, the same
 * for cheap and for expensive rays. d86a2a9965d ("agx: end G17P ray-query
 * compute kernels with the SCS sweep") measured it on the Neo (G17P) with
 * gpubench rt.rays at queue depth 1, GPU time per dispatch with these loads
 * against without them: 262,144 coherent rays 541 us against 710, 1,048,576
 * coherent rays 1,919 us against 3,013, 262,144 incoherent rays 816 us
 * against 1,033. The kernel's own storage alone (payload records and query
 * block) gave 580, 2,027 and 880 us. What the access does to the storage it
 * names is not established beyond that measurement.
 */

/* The candidate layout: the warps' query blocks from this offset on. */
#define GEN1_RQ_QUERY_BLOCKS      0x2f8000

/* Both candidate (304 B/thread) and compact (88 B/thread) query blocks end
 * with a six-byte current-instance pointer per lane. */
#define GEN1_RQ_QUERY_USED_BYTES         (9152 + 32 * 6)
#define GEN1_RQ_COMPACT_QUERY_USED_BYTES (2624 + 32 * 6)
#define GEN1_RQ_SWEEP_ROW_BYTES          (32 * 16)
/* Two more per-thread areas of the SCS, below the query blocks. The payload
 * section holds two runs of payload records 0x20000 apart, thirty-two bytes a
 * thread each; the kernel stores to the first and this is the second. The
 * section behind it starts with sixteen bytes a thread. */
#define GEN1_RQ_LEVEL_PAYLOAD_BYTES  32
#define GEN1_RQ_THREAD_RECORDS       0x48000
#define GEN1_RQ_THREAD_RECORD_BYTES  16
/* Loads of the sweep: payload records 2, the two areas 2 + 1, the query
 * block 19. */
#define GEN1_RQ_SWEEP_LOADS      24

struct gen1_rq_touch {
   nir_def *base;
   uint16_t offset;
   uint8_t words, shift;
};

struct gen1_rq_sweep_state {
   nir_def *lane;
   unsigned count;
   struct gen1_rq_touch touch[GEN1_RQ_SWEEP_LOADS];
};

static void
gen1_rq_sweep_add(struct gen1_rq_sweep_state *s, nir_def *base,
                  unsigned offset, unsigned words, unsigned shift)
{
   assert(s->count < ARRAY_SIZE(s->touch));
   s->touch[s->count++] = (struct gen1_rq_touch){
      .base = base, .offset = offset, .words = words, .shift = shift,
   };
}

/* Cover `bytes` of a warp's own storage from `base`: whole rows, then a
 * remainder of one word a lane. */
static void
gen1_rq_sweep_rows(struct gen1_rq_sweep_state *s, nir_def *base, unsigned bytes)
{
   const unsigned rows = bytes / GEN1_RQ_SWEEP_ROW_BYTES;
   const unsigned rest = bytes % GEN1_RQ_SWEEP_ROW_BYTES;
   assert(rest % (32 * 4) == 0);

   for (unsigned i = 0; i < rows; ++i)
      gen1_rq_sweep_add(s, base, GEN1_RQ_SWEEP_ROW_BYTES * i, 4, 4);
   for (unsigned off = GEN1_RQ_SWEEP_ROW_BYTES * rows; off < bytes;
        off += 32 * 4)
      gen1_rq_sweep_add(s, base, off, 1, 2);
}

static void
gen1_rq_scs_sweep(nir_builder *b,
                  const struct agx_gen1_ray_query_layout *layout)
{
   struct gen1_rq_sweep_state s = {0};
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *warp = nir_ushr_imm(b, id, 5);
   /* The warp's first thread: per-thread records start there. */
   nir_def *first = nir_iand_imm(b, id, ~31u);
   s.lane = nir_iand_imm(b, id, 31);

   /* Payload records, thirty-two bytes a thread. */
   nir_def *payload = nir_iadd(b,
      nir_load_preamble(b, 1, 32, .base = layout->payload_uniform),
      nir_ishl_imm(b, first, 5));
   gen1_rq_sweep_rows(&s, payload, 32 * 32);

   gen1_rq_sweep_rows(&s,
      nir_iadd_imm(b, nir_imul_imm(b, first, GEN1_RQ_LEVEL_PAYLOAD_BYTES),
                   GEN1_RQ_LEVEL_PAYLOADS),
      32 * GEN1_RQ_LEVEL_PAYLOAD_BYTES);
   gen1_rq_sweep_rows(&s,
      nir_iadd_imm(b, nir_imul_imm(b, first, GEN1_RQ_THREAD_RECORD_BYTES),
                   GEN1_RQ_THREAD_RECORDS),
      32 * GEN1_RQ_THREAD_RECORD_BYTES);

   const unsigned query_stride = layout->candidates ? 304u * 32u : 88u * 32u;
   const unsigned query_used =
      layout->candidates ? GEN1_RQ_QUERY_USED_BYTES
                         : GEN1_RQ_COMPACT_QUERY_USED_BYTES;
   gen1_rq_sweep_rows(&s,
      nir_iadd_imm(b, nir_imul_imm(b, warp, query_stride),
                   GEN1_RQ_QUERY_BLOCKS),
      query_used);

   for (unsigned i = 0; i < s.count; ++i) {
      const struct gen1_rq_touch *t = &s.touch[i];
      const unsigned flags = AGX_NIR_SCS_TOUCH |
         (i == 0 ? AGX_NIR_SCS_TOUCH_FENCE_BEFORE : 0) |
         (i + 1 == s.count ? AGX_NIR_SCS_TOUCH_FENCE_AFTER : 0);
      nir_load_scs_indexed_agx(b, t->words, 32, t->base, s.lane,
                               .base = t->offset, .component = t->shift,
                               .flags = flags);
   }
}

static nir_def *
gen1_rq_strip_zero_preserving_cast(nir_def *d)
{
   while (nir_def_instr(d)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
      if (alu->def.num_components != 1 ||
          alu->src[0].src.ssa->num_components != 1 ||
          alu->src[0].swizzle[0] != 0)
         break;
      switch (alu->op) {
      case nir_op_u2u16:
      case nir_op_u2u32:
      case nir_op_u2u64:
      case nir_op_i2i16:
      case nir_op_i2i32:
      case nir_op_i2i64:
         d = alu->src[0].src.ssa;
         continue;
      default:
         return d;
      }
   }
   return d;
}

static bool
gen1_rq_parse_zero_cond(nir_def *cond, nir_def **out_x, bool *out_then_nz,
                        bool *out_else_nz, bool *out_exact_zero,
                        bool *out_exact_pol)
{
   bool invert = false;
   while (nir_def_instr(cond)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(cond));
      if (alu->op == nir_op_inot && alu->def.num_components == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          alu->src[0].swizzle[0] == 0) {
         invert = !invert;
         cond = alu->src[0].src.ssa;
         continue;
      }
      break;
   }
   if (nir_def_instr(cond)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(cond));
   if (alu->def.num_components != 1)
      return false;

   nir_def *x = NULL;
   bool then_nz = false, else_nz = false;
   bool exact_zero = false, exact_pol = false;

   if (alu->op == nir_op_ine || alu->op == nir_op_ieq) {
      int var_idx = -1;
      uint64_t c = 0;
      nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (nir_scalar_is_const(s1)) {
         var_idx = 0;
         c = nir_scalar_as_uint(s1);
      } else if (nir_scalar_is_const(s0)) {
         var_idx = 1;
         c = nir_scalar_as_uint(s0);
      } else {
         return false;
      }
      if (alu->src[var_idx].src.ssa->num_components != 1 ||
          alu->src[var_idx].swizzle[0] != 0)
         return false;
      x = gen1_rq_strip_zero_preserving_cast(alu->src[var_idx].src.ssa);
      if (alu->op == nir_op_ine && c == 0) {
         then_nz = true;
         exact_zero = true;
         exact_pol = true;
      } else if (alu->op == nir_op_ieq && c == 0) {
         else_nz = true;
         exact_zero = true;
         exact_pol = false;
      } else if (alu->op == nir_op_ieq && c != 0) {
         then_nz = true;
      } else {
         return false;
      }
   } else if (alu->op == nir_op_ult || alu->op == nir_op_uge ||
              alu->op == nir_op_ilt || alu->op == nir_op_ige) {
      nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if ((alu->op == nir_op_ult || alu->op == nir_op_ilt) &&
          nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0 &&
          alu->src[1].src.ssa->num_components == 1 &&
          alu->src[1].swizzle[0] == 0) {
         x = gen1_rq_strip_zero_preserving_cast(alu->src[1].src.ssa);
         then_nz = true;
      } else if (alu->op == nir_op_ult &&
                 nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 1 &&
                 alu->src[0].src.ssa->num_components == 1 &&
                 alu->src[0].swizzle[0] == 0) {
         x = gen1_rq_strip_zero_preserving_cast(alu->src[0].src.ssa);
         else_nz = true;
      } else if ((alu->op == nir_op_uge || alu->op == nir_op_ige) &&
                 nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 1 &&
                 alu->src[0].src.ssa->num_components == 1 &&
                 alu->src[0].swizzle[0] == 0) {
         x = gen1_rq_strip_zero_preserving_cast(alu->src[0].src.ssa);
         then_nz = true;
      } else {
         return false;
      }
   } else {
      return false;
   }

   if (invert) {
      bool tmp = then_nz;
      then_nz = else_nz;
      else_nz = tmp;
      exact_pol = !exact_pol;
   }
   *out_x = x;
   *out_then_nz = then_nz;
   *out_else_nz = else_nz;
   *out_exact_zero = exact_zero;
   *out_exact_pol = exact_pol;
   return true;
}

static bool
gen1_rq_def_in_list(const struct util_dynarray *arr, const nir_def *d)
{
   util_dynarray_foreach(arr, nir_def *, elem) {
      if (*elem == d)
         return true;
   }
   return false;
}

/* Fold redundant inner `if (x != 0)` / `if (x == 0)` guards (such as the
 * miss-safety guards around committed_in_scs loads) when an enclosing branch
 * or early-exit already proved `x != 0`. */
static bool
gen1_rq_fold_nonzero_cf_list(nir_builder *b, struct exec_list *cf_list,
                             struct util_dynarray *nonzero)
{
   bool progress = false;
   const size_t saved = nonzero->size;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_def *x = NULL;
         bool then_nz = false, else_nz = false;
         bool exact_zero = false, exact_pol = false;
         bool parsed = gen1_rq_parse_zero_cond(nif->condition.ssa, &x,
                                               &then_nz, &else_nz,
                                               &exact_zero, &exact_pol);
         if (parsed && exact_zero && gen1_rq_def_in_list(nonzero, x)) {
            b->cursor = nir_before_cf_node(&nif->cf_node);
            nir_src_rewrite(&nif->condition, nir_imm_bool(b, exact_pol));
            progress = true;
            progress |= gen1_rq_fold_nonzero_cf_list(b, &nif->then_list, nonzero);
            progress |= gen1_rq_fold_nonzero_cf_list(b, &nif->else_list, nonzero);
         } else {
            const size_t before_then = nonzero->size;
            if (parsed && then_nz && !gen1_rq_def_in_list(nonzero, x))
               util_dynarray_append(nonzero, x);
            progress |= gen1_rq_fold_nonzero_cf_list(b, &nif->then_list, nonzero);
            nonzero->size = before_then;

            if (parsed && else_nz && !gen1_rq_def_in_list(nonzero, x))
               util_dynarray_append(nonzero, x);
            progress |= gen1_rq_fold_nonzero_cf_list(b, &nif->else_list, nonzero);
            nonzero->size = before_then;

            if (parsed && !gen1_rq_def_in_list(nonzero, x)) {
               if ((then_nz && nir_block_ends_in_jump(nir_if_last_else_block(nif))) ||
                   (else_nz && nir_block_ends_in_jump(nir_if_last_then_block(nif))))
                  util_dynarray_append(nonzero, x);
            }
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= gen1_rq_fold_nonzero_cf_list(b, &loop->body, nonzero);
         if (nir_loop_has_continue_construct(loop))
            progress |= gen1_rq_fold_nonzero_cf_list(b, &loop->continue_list, nonzero);
      }
   }
   nonzero->size = saved;
   return progress;
}

static bool
gen1_rq_fold_redundant_nonzero_guards(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      struct util_dynarray nonzero = UTIL_DYNARRAY_INIT;
      bool impl_progress =
         gen1_rq_fold_nonzero_cf_list(&b, &impl->body, &nonzero);
      util_dynarray_fini(&nonzero);
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

static bool
gen1_rq_scs_load_eligible(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
       nir_intrinsic_flags(intr) != 0)
      return false;
   const unsigned base = nir_intrinsic_base(intr);
   const unsigned comp = nir_intrinsic_component(intr);
   switch (base) {
   case 1792:
      return comp == 2 && intr->def.bit_size == 32 &&
             intr->def.num_components == 1;
   case 1920:
   case 1924:
   case 1928:
   case 1936:
      return comp == 0 && intr->def.bit_size == 32;
   case 9152:
   case 8960:
      return comp == 1 && intr->def.bit_size == 16 &&
             intr->def.num_components == 3;
   case 256:
   case 260:
   case 512:
   case 1024:
      return comp == 3 && intr->def.bit_size == 32;
   default:
      return false;
   }
}

static bool
gen1_rq_instr_kills_all_scs(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex || instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_has_image_dim(intr))
      return true;
   switch (intr->intrinsic) {
   case nir_intrinsic_intersect_ray_gen1_agx:
   case nir_intrinsic_continue_ray_gen1_agx:
   case nir_intrinsic_store_scs_agx:
   case nir_intrinsic_store_scs_base_agx:
   case nir_intrinsic_store_scs_uniform_agx:
   case nir_intrinsic_barrier:
      return true;
   default:
      return false;
   }
}

struct gen1_scs_avail {
   nir_intrinsic_instr *entries[32];
   unsigned count;
   bool unreachable;
};

static bool
gen1_scs_avail_contains(const struct gen1_scs_avail *a,
                        const nir_intrinsic_instr *e)
{
   for (unsigned i = 0; i < a->count; ++i) {
      if (a->entries[i] == e)
         return true;
   }
   return false;
}

static void
gen1_scs_avail_kill_range(struct gen1_scs_avail *a, unsigned s_base,
                          unsigned s_bytes)
{
   const unsigned s_end = s_base + s_bytes;
   unsigned out = 0;
   for (unsigned i = 0; i < a->count; ++i) {
      nir_intrinsic_instr *e = a->entries[i];
      const unsigned e_base = nir_intrinsic_base(e);
      const unsigned e_bytes = e->def.num_components * (e->def.bit_size / 8);
      if (e_base < s_end && s_base < e_base + e_bytes)
         continue;
      a->entries[out++] = e;
   }
   a->count = out;
}

/* Lightweight dominance-local reuse of Gen1 ray-query SCS loads (1920/1924/
 * 1928/1936/9152/256/260/512/8960). Never crosses loops, ray launches/refills,
 * aliasing SCS stores, or texture/image instructions so live ranges are never
 * extended across high-latency sampling in alpha-test loops. */
static bool
gen1_rq_reuse_scs_cf_list(nir_builder *b, struct exec_list *cf_list,
                          struct gen1_scs_avail *avail)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (avail->unreachable)
         break;
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr_safe(instr, block) {
            if (gen1_rq_instr_kills_all_scs(instr)) {
               avail->count = 0;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx) {
               const unsigned s_base = nir_intrinsic_base(intr);
               const unsigned s_comp = nir_intrinsic_component(intr);
               const unsigned s_bits = intr->src[0].ssa->bit_size;
               const unsigned s_comps = intr->num_components;
               const bool known_rq_store =
                  (s_base == 0 && s_comp == 3 && s_bits == 32 && s_comps <= 2) ||
                  (s_base == 1792 && s_comp == 2 && s_bits == 32 && s_comps == 1) ||
                  ((s_base == 256 || s_base == 512 || s_base == 1024) &&
                   s_comp == 3 && s_bits == 32 && s_comps <= 2) ||
                  (s_base == 8960 && s_comp == 1 && s_bits == 16 && s_comps == 3);
               if (known_rq_store)
                  gen1_scs_avail_kill_range(avail, s_base, s_comps * (s_bits / 8));
               else
                  avail->count = 0;
               continue;
            }
            if (!gen1_rq_scs_load_eligible(intr))
               continue;
            const unsigned l_base = nir_intrinsic_base(intr);
            const unsigned l_comp = nir_intrinsic_component(intr);
            const unsigned l_bits = intr->def.bit_size;
            const unsigned l_elem = l_bits / 8;
            const unsigned l_comps = intr->def.num_components;
            const unsigned l_end = l_base + l_comps * l_elem;

            nir_intrinsic_instr *match = NULL;
            for (unsigned i = 0; i < avail->count; ++i) {
               nir_intrinsic_instr *e = avail->entries[i];
               if (e->src[0].ssa != intr->src[0].ssa ||
                   e->src[1].ssa != intr->src[1].ssa ||
                   nir_intrinsic_component(e) != l_comp ||
                   e->def.bit_size != l_bits)
                  continue;
               const unsigned e_base = nir_intrinsic_base(e);
               const unsigned e_end = e_base + e->def.num_components * l_elem;
               if (l_base >= e_base && l_end <= e_end &&
                   ((l_base - e_base) % l_elem) == 0) {
                  match = e;
                  if (l_base == e_base && l_comps == e->def.num_components)
                     break;
               }
            }
            if (match) {
               const unsigned first = (l_base - nir_intrinsic_base(match)) / l_elem;
               nir_def *rep = &match->def;
               if (first != 0 || l_comps != match->def.num_components) {
                  b->cursor = nir_before_instr(&intr->instr);
                  rep = nir_channels(b, rep, BITFIELD_RANGE(first, l_comps));
               }
               nir_def_rewrite_uses(&intr->def, rep);
               nir_instr_remove(&intr->instr);
               progress = true;
            } else if (avail->count < ARRAY_SIZE(avail->entries)) {
               avail->entries[avail->count++] = intr;
            }
         }
         if (nir_block_ends_in_jump(block)) {
            avail->count = 0;
            avail->unreachable = true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         struct gen1_scs_avail pre = *avail;
         struct gen1_scs_avail then_avail = pre;
         struct gen1_scs_avail else_avail = pre;
         progress |= gen1_rq_reuse_scs_cf_list(b, &nif->then_list, &then_avail);
         progress |= gen1_rq_reuse_scs_cf_list(b, &nif->else_list, &else_avail);

         const bool then_jumps =
            nir_block_ends_in_jump(nir_if_last_then_block(nif));
         const bool else_jumps =
            nir_block_ends_in_jump(nir_if_last_else_block(nif));
         const bool then_reaches = !then_jumps && !then_avail.unreachable;
         const bool else_reaches = !else_jumps && !else_avail.unreachable;
         if (then_reaches && else_jumps) {
            *avail = then_avail;
         } else if (else_reaches && then_jumps) {
            *avail = else_avail;
         } else if (!then_reaches && !else_reaches) {
            avail->count = 0;
            avail->unreachable = true;
         } else {
            avail->count = 0;
            avail->unreachable = false;
            for (unsigned i = 0; i < pre.count; ++i) {
               nir_intrinsic_instr *e = pre.entries[i];
               if ((!then_reaches || gen1_scs_avail_contains(&then_avail, e)) &&
                   (!else_reaches || gen1_scs_avail_contains(&else_avail, e)))
                  avail->entries[avail->count++] = e;
            }
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         struct gen1_scs_avail body_avail = {0};
         progress |= gen1_rq_reuse_scs_cf_list(b, &loop->body, &body_avail);
         if (nir_loop_has_continue_construct(loop)) {
            struct gen1_scs_avail cont_avail = {0};
            progress |= gen1_rq_reuse_scs_cf_list(b, &loop->continue_list,
                                                  &cont_avail);
         }
         avail->count = 0;
      }
   }
   return progress;
}

static bool
agx_nir_reuse_gen1_scs_loads(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      struct gen1_scs_avail avail = {0};
      bool impl_progress = gen1_rq_reuse_scs_cf_list(&b, &impl->body, &avail);
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

bool
agx_nir_dce_unused_scs_loads(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx &&
                intr->intrinsic != nir_intrinsic_load_scs_uniform_agx)
               continue;
            if (nir_intrinsic_flags(intr) != 0 ||
                !nir_def_is_unused(&intr->def))
               continue;
            nir_instr_remove(instr);
            impl_progress = true;
         }
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}

/* Return true when every ray query in `shader` can run in the compact
 * 88 B/thread Profile 1 SCS layout without a candidate queue or refill loop.
 * A non-draining Proceed on a query is safe only if every initializer of that
 * query rules out candidates. Candidate reads and confirm/generate still
 * require the candidate layout. */
struct gen1_compact_query_info {
   const nir_variable *var;
   bool initialized;
   bool proceed_observable;
   bool all_no_candidates;
};

static bool
gen1_rq_deref_has_non_rq_use(nir_deref_instr *deref)
{
   nir_foreach_use_including_if(src, &deref->def) {
      if (nir_src_is_if(src))
         return true;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_deref) {
         nir_deref_instr *child = nir_instr_as_deref(use);
         if (child->deref_type != nir_deref_type_array ||
             gen1_rq_deref_has_non_rq_use(child))
            return true;
         continue;
      }
      if (use->type != nir_instr_type_intrinsic)
         return true;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(use);
      if (!nir_intrinsic_is_ray_query(intr->intrinsic) || src != &intr->src[0])
         return true;
   }
   return false;
}

bool
agx3b_nir_ray_query_can_use_compact_scs(const nir_shader *shader,
                                        bool position_fetch)
{
   if (!shader)
      return false;

   const nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl || !gen1_rq_has_ray_query_vars(shader, impl))
      return false;

   bool initialized = false, proceed_observable = false;
   bool all_no_candidates = true;
   bool has_alias = false;
   struct gen1_compact_query_info queries[16];
   unsigned num_queries = 0;

   nir_foreach_function(f, shader) {
      if (!f->impl)
         continue;
      nir_foreach_block(block, f->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type == nir_deref_type_var &&
                   deref->var->data.ray_query &&
                   gen1_rq_deref_has_non_rq_use(deref))
                  has_alias = true;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (f->impl != impl || !deref)
               return false;
            nir_deref_instr *root = deref;
            while (root->deref_type == nir_deref_type_array)
               root = nir_deref_instr_parent(root);
            if (root->deref_type != nir_deref_type_var ||
                !root->var->data.ray_query)
               return false;

            struct gen1_compact_query_info *q = NULL;
            if (!has_alias) {
               for (unsigned i = 0; i < num_queries; ++i) {
                  if (queries[i].var == root->var) {
                     q = &queries[i];
                     break;
                  }
               }
               if (!q) {
                  if (num_queries < ARRAY_SIZE(queries)) {
                     q = &queries[num_queries++];
                     *q = (struct gen1_compact_query_info){
                        .var = root->var,
                        .all_no_candidates = true,
                     };
                  } else {
                     has_alias = true;
                  }
               }
            }

            switch (intr->intrinsic) {
            case nir_intrinsic_rq_initialize:
               if (intr->src[1].ssa->bit_size != 64)
                  return false;
               initialized = true;
               if (q)
                  q->initialized = true;
               if (!gen1_no_candidates_possible(intr->src[2])) {
                  all_no_candidates = false;
                  if (q)
                     q->all_no_candidates = false;
               }
               break;
            case nir_intrinsic_rq_proceed:
               if (!agx_nir_rq_proceed_loop_is_empty(intr)) {
                  proceed_observable = true;
                  if (q)
                     q->proceed_observable = true;
               }
               break;
            case nir_intrinsic_rq_load:
               if (!nir_intrinsic_committed(intr) ||
                   !gen1_rq_supported_load(intr, position_fetch))
                  return false;
               break;
            case nir_intrinsic_rq_terminate:
               break;
            case nir_intrinsic_rq_confirm_intersection:
            case nir_intrinsic_rq_generate_intersection:
            default:
               return false;
            }
         }
      }
   }
   if (!initialized)
      return false;
   if (has_alias)
      return !proceed_observable || all_no_candidates;
   for (unsigned i = 0; i < num_queries; ++i) {
      if (queries[i].proceed_observable &&
          (!queries[i].initialized || !queries[i].all_no_candidates))
         return false;
   }
   return true;
}

struct gen1_rq_op {
   nir_intrinsic_instr *intr;
   unsigned query_idx;
};

static unsigned
gen1_rq_find_or_add_query(struct util_dynarray *queries,
                          struct hash_table **query_map,
                          nir_variable *var)
{
   unsigned num_queries =
      util_dynarray_num_elements(queries, struct gen1_rq_state);
   struct gen1_rq_state *states = queries->data;

   if (*query_map) {
      struct hash_entry *entry = _mesa_hash_table_search(*query_map, var);
      if (entry)
         return (unsigned)((uintptr_t)entry->data - 1);
   } else {
      for (unsigned i = 0; i < num_queries; ++i) {
         if (states[i].query == var)
            return i;
      }
      if (num_queries >= 8) {
         *query_map = _mesa_pointer_hash_table_create(NULL);
         for (unsigned i = 0; i < num_queries; ++i) {
            _mesa_hash_table_insert(*query_map, states[i].query,
                                    (void *)(uintptr_t)(i + 1));
         }
      }
   }

   unsigned idx = num_queries;
   struct gen1_rq_state state = {
      .query = var,
      .no_candidates = true,
      .all_inits_eager = true,
      .common_flags = UINT32_MAX,
   };
   util_dynarray_append(queries, state);
   if (*query_map) {
      _mesa_hash_table_insert(*query_map, var, (void *)(uintptr_t)(idx + 1));
   }
   return idx;
}

/* The element of a query array that `deref` names, or -1 if that is not known.
 * A query that is not in an array is element 0. */
static int
gen1_rq_element(nir_deref_instr *deref)
{
   unsigned element = 0, stride = 1;
   while (deref->deref_type == nir_deref_type_array) {
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      const unsigned length = glsl_get_length(parent->type);
      if (!nir_src_is_const(deref->arr.index) ||
          nir_src_as_uint(deref->arr.index) >= length)
         return -1;
      element += nir_src_as_uint(deref->arr.index) * stride;
      stride *= length;
      deref = parent;
   }
   return element;
}

/* Find the queries that may proceed with a traversal after another query of the
 * thread launched one, as in a query inside another one's proceed loop or two
 * that take turns. Queries that run one after the other are not among them, as
 * rq_initialize starts over.
 *
 * Forward dataflow with four bits per query: `launched` and `lost` track active
 * traversal state (cleared on `rq_initialize` and `rq_terminate`), while
 * `committed_launched` and `committed_lost` track committed SCS payload state
 * (cleared only on `rq_initialize`, since `rq_terminate` leaves a committed hit
 * in SCS and a subsequent no-op `rq_proceed` does not restore it). Elements of
 * an array count as queries of their own if all indices are constant. Otherwise
 * the array has one set of bits, and any two launches may be of different
 * elements. */
static void
gen1_rq_find_overwritten(nir_function_impl *impl, struct util_dynarray *queries,
                         const struct util_dynarray *ops)
{
   struct gen1_rq_state *states = queries->data;
   const struct gen1_rq_op *op = ops->data;
   const unsigned num_ops = util_dynarray_num_elements(ops, struct gen1_rq_op);

   for (unsigned i = 0; i < num_ops; ++i) {
      if (gen1_rq_element(nir_src_as_deref(op[i].intr->src[0])) < 0)
         states[op[i].query_idx].dynamic_index = true;
   }
   unsigned num_slots = 0;
   bool dynamic = false;
   util_dynarray_foreach(queries, struct gen1_rq_state, state) {
      state->first_slot = num_slots;
      num_slots += !state->dynamic_index && glsl_type_is_array(state->query->type)
         ? glsl_get_aoa_size(state->query->type) : 1;
      dynamic |= state->dynamic_index;
   }
   if (num_slots < 2 && !dynamic)
      return;

   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned words = BITSET_WORDS(num_slots);
   BITSET_WORD *in =
      rzalloc_array(NULL, BITSET_WORD, (impl->num_blocks + 1) * 4 * words);
   BITSET_WORD *launched = in + impl->num_blocks * 4 * words;
   BITSET_WORD *lost = launched + words;
   BITSET_WORD *committed_launched = lost + words;
   BITSET_WORD *committed_lost = committed_launched + words;
   bool changed;
   do {
      changed = false;
      unsigned next_op = 0;
      nir_foreach_block(block, impl) {
         memcpy(launched, in + block->index * 4 * words,
                4 * words * sizeof(BITSET_WORD));
         /* The operations are in block order. */
         for (; next_op < num_ops && op[next_op].intr->instr.block == block;
              ++next_op) {
            nir_intrinsic_instr *intr = op[next_op].intr;
            struct gen1_rq_state *state = &states[op[next_op].query_idx];
            const bool one = !state->dynamic_index;
            const unsigned slot = state->first_slot +
               (one ? gen1_rq_element(nir_src_as_deref(intr->src[0])) : 0);
            const bool init = intr->intrinsic == nir_intrinsic_rq_initialize;
            const bool proceed = intr->intrinsic == nir_intrinsic_rq_proceed;
            const bool committed_load =
               intr->intrinsic == nir_intrinsic_rq_load &&
               nir_intrinsic_committed(intr);

            if (proceed && BITSET_TEST(lost, slot))
               state->overwritten = true;
            if ((proceed || committed_load) && BITSET_TEST(committed_lost, slot))
               state->committed_overwritten = true;
            /* A query that is terminated or starts over needs no active
             * traversal state. */
            if (one && (init || intr->intrinsic == nir_intrinsic_rq_terminate)) {
               BITSET_CLEAR(launched, slot);
               BITSET_CLEAR(lost, slot);
            }
            /* Terminating a query preserves its committed hit, so committed
             * SCS ownership resets only on a new initialize. */
            if (one && init) {
               BITSET_CLEAR(committed_launched, slot);
               BITSET_CLEAR(committed_lost, slot);
            }
            if (proceed || (init && state->all_inits_eager)) {
               const bool was_lost = BITSET_TEST(lost, slot);
               for (unsigned w = 0; w < words; ++w)
                  lost[w] |= launched[w];
               if (one && !was_lost)
                  BITSET_CLEAR(lost, slot);
               BITSET_SET(launched, slot);

               const bool was_committed_lost =
                  BITSET_TEST(committed_lost, slot);
               for (unsigned w = 0; w < words; ++w)
                  committed_lost[w] |= committed_launched[w];
               if (one && !was_committed_lost)
                  BITSET_CLEAR(committed_lost, slot);
               BITSET_SET(committed_launched, slot);
            }
         }
         for (unsigned s = 0; s < 2; ++s) {
            nir_block *succ = block->successors[s];
            if (!succ || succ == impl->end_block)
               continue;
            BITSET_WORD *succ_in = in + succ->index * 4 * words;
            for (unsigned w = 0; w < 4 * words; ++w) {
               changed |= (launched[w] & ~succ_in[w]) != 0;
               succ_in[w] |= launched[w];
            }
         }
      }
   } while (changed);
   ralloc_free(in);
}

/* Emit the dispatch/warp-uniform SCS setup (context header 0x6000..0x6068 and
 * constant warp save-area words 256..288) once under a single subgroup leader check.
 * Either hoisted once before all launches sharing a dominating non-zero AS, or
 * emitted lazily inside `if (valid_bounds)` on a thread's first launch. */
/* Emit an AGX-native subgroup leader check instead of nir_intrinsic_elect.
 * GS and TES defer ray-query lowering until after agx_preprocess_nir*(), when
 * agx_nir_lower_subgroups_for_target() has already run, so leaving a generic
 * nir_intrinsic_elect would reach agx_emit_intrinsic() unlowered.
 */
static nir_def *
gen1_rq_elect(nir_builder *b)
{
   return nir_ieq_imm(b, nir_load_active_subgroup_invocation_agx(b, 16), 0);
}

static void
gen1_rq_emit_warp_init(nir_builder *b,
                       const struct agx_gen1_ray_query_layout *layout,
                       bool fragment)
{
   nir_push_if(b, gen1_rq_elect(b));
   if (layout->context_uniform) {
      nir_def *context =
         nir_load_preamble(b, 1, 64, .base = layout->context_uniform);
      for (unsigned i = 0; i < 6; i++) {
         nir_def *header = nir_load_global(b, 4, 32,
            nir_iadd_imm(b, context, 16 * i), .align_mul = 16);
         if (i == 3 && !fragment && layout->dispatch_group_count_offset) {
            nir_def *groups_ptr = nir_load_global_constant(b, 1, 64,
               nir_iadd_imm(b, nir_load_root_agx(b),
                  layout->dispatch_group_count_offset),
               .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
            nir_def *groups = nir_load_global_constant(b, 3, 32,
               groups_ptr, .align_mul = 4,
               .access = ACCESS_CAN_SPECULATE);
            nir_def *global = nir_imul(b,
               groups, nir_imm_ivec3(b,
                  b->shader->info.workgroup_size[0],
                  b->shader->info.workgroup_size[1],
                  b->shader->info.workgroup_size[2]));
            header = nir_vec4(b, nir_channel(b, header, 0),
               nir_channel(b, header, 1), nir_channel(b, global, 1),
               nir_channel(b, global, 2));
         }
         nir_store_scs_agx(b, header, .base = 0x6000 + 16 * i);
      }
      nir_store_scs_agx(b, nir_load_global(b, fragment ? 4 : 2, 32,
         nir_iadd_imm(b, context, 104), .align_mul = 8), .base = 0x6068);
   }
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *savebase =
      nir_load_preamble(b, 1, 64, .base = gen1_rq_savebase_uniform(layout));
   nir_def *saveindex = nir_imul_imm(b, nir_ushr_imm(b, id, 5), 12);
   nir_store_scs_uniform_agx(b, nir_imm_ivec4(b, 0, 0, 0, 0), savebase, saveindex,
      .base = 256, .format = PIPE_FORMAT_R32_UINT, .component = 2);
   nir_store_scs_uniform_agx(b, nir_imm_ivec4(b, 0, 0, 0, 0),
      savebase, saveindex, .base = 272, .format = PIPE_FORMAT_R32_UINT, .component = 2);
   nir_store_scs_uniform_agx(b, nir_imm_ivec2(b, 0, 0),
      savebase, saveindex, .base = 288, .format = PIPE_FORMAT_R32_UINT, .component = 2);
   nir_pop_if(b, NULL);
}

/* gen1_rq_emit_warp_init() copies the query context to the SCS. That of a
 * render ends in four dwords there, that of a compute kernel in two. */
static bool
gen1_rq_trim_context(nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_scs_agx ||
       nir_intrinsic_base(intr) != 0x6068 || intr->num_components <= 2)
      return false;

   /* Do not load the other two either. */
   nir_def *context = intr->src[0].ssa;
   nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(context);
   if (load && load->intrinsic == nir_intrinsic_load_global &&
       list_is_singular(&context->uses))
      load->num_components = context->num_components = 2;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_trim_vector(b, context, 2));
   intr->num_components = 2;
   return true;
}

bool
agx_nir_gen1_ray_query_for_kernel(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader, gen1_rq_trim_context,
                                     nir_metadata_control_flow, NULL);
}

struct gen1_rq_hoisted_as {
   bool valid;
   nir_def *selector;
   nir_def *lo;
   nir_def *hi;
   nir_def *valid_bounds;
};

/* Load the invariant AS header (selector, root bounds, and bounds validity)
 * once when all launches share a dominating AS and at least one launch is
 * guaranteed to execute without speculative dereference. */
static void
gen1_rq_load_as_header(nir_builder *b,
                       const struct agx_gen1_ray_query_layout *layout,
                       nir_def *address, nir_def **out_selector,
                       nir_def **out_lo, nir_def **out_hi,
                       nir_def **out_valid_bounds)
{
   nir_def *selector = nir_load_preamble(b, 1, 64, .base = layout->bvh_uniform);
   if (layout->as_table_uniform) {
      selector = nir_u2u64(b, nir_load_global_constant(b, 1, 32,
         nir_iadd_imm(b, address, 176), .align_mul = 4));
   }
   nir_def *b0 = nir_load_global_constant(
      b, 4, 32, nir_iadd_imm(b, address, 0x50), .align_mul = 16);
   nir_def *b1 = nir_load_global_constant(
      b, 2, 32, nir_iadd_imm(b, address, 0x60), .align_mul = 16);
   nir_def *lo = nir_channels(b, b0, 0x7);
   nir_def *hi = nir_vec3(b, nir_channel(b, b0, 3),
                          nir_channel(b, b1, 0), nir_channel(b, b1, 1));
   /* An empty structure has NaN bounds. nir_fisnan() preserves NaN, where
    * nir_opt_algebraic folds a plain self-comparison to a constant. */
   nir_def *valid_bounds = nir_inot(b, nir_ior(b,
      nir_bany(b, nir_fisnan(b, lo)), nir_bany(b, nir_fisnan(b, hi))));
   if (layout->as_table_uniform)
      valid_bounds = nir_iand(b, valid_bounds,
                              nir_ine_imm(b, selector, 0));
   *out_selector = selector;
   *out_lo = lo;
   *out_hi = hi;
   *out_valid_bounds = valid_bounds;
}

/* Emit a single hardware traversal launch (context setup, AS selector,
 * bounds check, warp save-area setup, ray core words, intersect_ray_gen1,
 * and hardware commit merge). Called either eagerly at `rq_initialize`
 * (when `state->eager_launch` is true) or lazily inside `rq_proceed`. */
static void
gen1_rq_emit_launch(nir_builder *b,
                    const struct agx_gen1_ray_query_layout *layout,
                    bool fragment,
                    bool warp_init_hoisted,
                    const struct gen1_rq_hoisted_as *hoisted_as,
                    struct gen1_rq_state *state,
                    nir_variable *launched,
                    nir_def *address,
                    nir_def *ray_flags,
                    nir_def *ray_mask,
                    nir_def *ray_origin,
                    nir_def *ray_tmin,
                    nir_def *ray_direction,
                    nir_def *ray_tmax,
                    nir_deref_instr *flags,
                    nir_deref_instr *active,
                    nir_deref_instr *started,
                    nir_deref_instr *refills,
                    nir_deref_instr *result[4],
                    nir_deref_instr *committed_type,
                    nir_deref_instr *committed_t,
                    nir_deref_instr *ctrl_deref)
{
   nir_def *selector, *lo, *hi, *valid_bounds;
   if (hoisted_as && hoisted_as->valid) {
      selector = hoisted_as->selector;
      lo = hoisted_as->lo;
      hi = hoisted_as->hi;
      valid_bounds = hoisted_as->valid_bounds;
   } else {
      gen1_rq_load_as_header(b, layout, address, &selector, &lo, &hi,
                             &valid_bounds);
   }
   nir_push_if(b, valid_bounds);
   nir_def *first_launch = NULL;
   if (launched) {
      if (!warp_init_hoisted)
         first_launch = nir_inot(b, nir_load_var(b, launched));
      nir_store_var(b, launched, nir_imm_true(b), 1);
   }
   if (!warp_init_hoisted) {
      if (first_launch)
         nir_push_if(b, first_launch);
      gen1_rq_emit_warp_init(b, layout, fragment);
      if (first_launch)
         nir_pop_if(b, NULL);
   }
   nir_def *base = nir_load_preamble(b, 1, 64, .base = layout->payload_uniform);
   nir_def *id = nir_load_scs_thread_index_agx(b);
   nir_def *index = nir_ishl_imm(b, id, 5);
   nir_def *lane = nir_iand_imm(b, id, 31);
   nir_def *query = nir_iadd_imm(b,
      nir_imul_imm(b, nir_ushr_imm(b, id, 5),
         layout->candidates ? 304 * 32 : 0xb00),
      0x2f8000);
   nir_def *savebase =
      nir_load_preamble(b, 1, 64, .base = gen1_rq_savebase_uniform(layout));
   nir_def *saveindex = nir_imul_imm(b, nir_ushr_imm(b, id, 5), 12);
   nir_def *cull_mode = nir_iand_imm(b, nir_ushr_imm(b, ray_flags, 4), 3);
   nir_def *flag16 = gen1_rq_flag16(b, ray_flags);
   nir_def *words[2];
   agx_nir_gen1_ray_core_words(b, ray_origin, ray_direction, ray_tmax, lo, hi,
                               cull_mode, flag16, words);
   for (unsigned i = 0; i < 2; i++)
      nir_store_scs_uniform_agx(b, words[i], base, index,
         .base = 16 * i, .format = PIPE_FORMAT_R32_UINT, .component = 0);
   nir_def *query_control =
      gen1_rq_control(b, ray_flags, !layout->candidates);
   if (layout->candidates && !state->needs_candidates) {
      /* Nobody looks at a candidate of this query. Unless the ray has an
       * opacity flag of its own, let hardware cull non-opaque triangles instead
       * of filling the queue with them. */
      const uint32_t opacity_flags =
         SpvRayFlagsOpaqueKHRMask | SpvRayFlagsNoOpaqueKHRMask |
         SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask;
      query_control = nir_bcsel(b,
         nir_test_mask(b, ray_flags, opacity_flags), query_control,
         nir_ior_imm(b, query_control, GEN1_RQ_CONTROL_CULL_NO_OPAQUE));
   }
   nir_store_scs_indexed_agx(b, nir_vec2(b, query_control, ray_tmin),
      query, lane, .base = 0, .component = 3);
   nir_store_scs_indexed_agx(b, nir_imm_ivec2(b, 0, 0), query, lane,
      .base = 256, .component = 3);
   nir_store_scs_indexed_agx(b, nir_vec2(b,
      nir_iand_imm(b, ray_mask, 255), nir_imm_int(b, 0)),
      query, lane, .base = layout->candidates ? 8320 : 1792, .component = 3);
   /* Native Gen1 publishes {0,1} to the saved warp context before launch. */
   nir_push_if(b, gen1_rq_elect(b));
   nir_store_scs_uniform_agx(b, nir_imm_ivec2(b, 0, 1), savebase, saveindex,
      .base = 256, .format = PIPE_FORMAT_R32_UINT, .component = 2);
   nir_pop_if(b, NULL);
   if (layout->candidates)
      nir_store_scs_indexed_agx(b, nir_imm_int(b, 8), query, lane,
                                .base = 1792, .component = 2);
   nir_def *completed = agx_nir_gen1_trace_opaque_with_status(b, selector,
      nir_load_preamble(b, 1, 64, .base = gen1_rq_request_uniform(layout)),
      query, lane, nir_iadd_imm(b, id, layout->launch_header),
      gen1_rq_intersect_context_uniform(layout), layout->status_uniform);
   if (layout->candidates) {
      if (started)
         nir_store_deref(b, started, nir_imm_true(b), 1);
      nir_store_deref(b, active, completed, 1);
      const unsigned eager_hw_fields = state->hw_fields &
         ~((state->defer_committed_uv ? GEN1_RQ_HW_UV : 0) |
           (state->defer_committed_node ? GEN1_RQ_HW_NODE : 0) |
           (state->defer_committed_dist ? GEN1_RQ_HW_DISTANCE : 0) |
           (state->defer_committed_leaf ? GEN1_RQ_HW_LEAF : 0));
      const bool skip_distance =
         !(eager_hw_fields & GEN1_RQ_HW_DISTANCE) &&
         !state->needs_candidates && state->no_candidates;
      gen1_rq_merge_hw_commit(b, id, query, lane, flags, active, result,
                              committed_type, committed_t,
                              state->committed_in_scs, eager_hw_fields,
                              skip_distance, !state->restart,
                              !state->needs_candidates,
                              (state->common_flags & SpvRayFlagsTerminateOnFirstHitKHRMask) != 0,
                              layout->payload_uniform);
      if (state->needs_candidates) {
         if (state->eager_launch) {
            /* Opaque fast-path bypass: if hardware finished with zero queued
             * candidates (bits [24:21]) and did not suspend (bit 0), deactivate
             * the query before entering the proceed loop so opaque warps skip
             * gen1_candidate_next completely. */
            nir_push_if(b, nir_load_deref(b, active));
            nir_def *ctrl = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
                                                     .base = 1792, .component = 2);
            if (ctrl_deref)
               nir_store_deref(b, ctrl_deref, ctrl, 1);
            nir_store_deref(b, active,
               nir_ine_imm(b, nir_iand_imm(b, ctrl, 0x01e00001u), 0), 1);
            nir_pop_if(b, NULL);
         }
      } else {
         /* No candidate is ever exposed to the shader. If hardware suspended
          * traversal (e.g. on an ignored AABB or unconfirmed non-opaque
          * triangle), refill until traversal completes or TerminateOnFirstHit
          * ends the query. Ray flags that leave no candidate do not prevent
          * this: hardware queues AABBs in spite of SkipAABBs. */
         nir_push_if(b, nir_load_deref(b, active));
         nir_push_loop(b);
         nir_def *control = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
                                                     .base = 1792, .component = 2);
         nir_def *refill = nir_iadd_imm(b, nir_load_deref(b, refills), 1);
         nir_store_deref(b, refills, refill, 1);
         nir_break_if(b, nir_ior(b,
            nir_ieq_imm(b, nir_iand_imm(b, control, 1), 0),
            nir_ugt_imm(b, refill, AGX_GEN1_CANDIDATE_REFILL_BOUND)));
         if (skip_distance) {
            /* The ray is suspended, so the distance that the launch skipped is
             * needed after all: it is the tmax of the refill. Only hardware
             * commits hits of this query, and a hit with TerminateOnFirstHit
             * does not get here, so the world tmax is the committed distance,
             * or still the tmax of the ray. */
            nir_def *zero = nir_imm_int(b, 0);
            nir_def *distance = gen1_rq_hw_commit_distance(b,
               nir_load_preamble(b, 1, 64, .base = layout->payload_uniform),
               nir_ishl_imm(b, id, 5), ray_flags, nir_imm_false(b));
            nir_store_deref(b, result[1],
                            nir_vec4(b, zero, zero, distance, zero), 15);
         }
         nir_def *refill_ok = gen1_rq_refill_with_control(
            b, query, lane, id,
            nir_channel(b, nir_load_deref(b, result[1]), 2), control, false,
            layout->payload_uniform, layout->status_uniform);
         nir_store_deref(b, active, refill_ok, 1);
         gen1_rq_merge_hw_commit(b, id, query, lane, flags, active, result,
                                 NULL, NULL, false, eager_hw_fields, false,
                                 false, true,
                                 (state->common_flags & SpvRayFlagsTerminateOnFirstHitKHRMask) != 0,
                                 layout->payload_uniform);
         nir_break_if(b, nir_inot(b, nir_load_deref(b, active)));
         nir_pop_loop(b, NULL);
         nir_pop_if(b, NULL);
         nir_store_deref(b, active, nir_imm_false(b), 1);
      }
   } else {
      nir_push_if(b, completed);
      nir_def *hit_words = nir_load_scs_indexed_agx(b, 2, 32, query, lane,
         .base = 256, .component = 3);
      nir_def *hit = nir_ine_imm(b,
         nir_ushr_imm(b, nir_channel(b, hit_words, 0), 30), 0);
      nir_push_if(b, hit);
      nir_def *zero = nir_imm_int(b, 0);
      const bool eager_dist = (state->hw_fields & GEN1_RQ_HW_DISTANCE) &&
                              !state->defer_committed_dist;
      const bool eager_uv = (state->hw_fields & GEN1_RQ_HW_UV) &&
                            !state->defer_committed_uv;
      const bool eager_node = (state->hw_fields & GEN1_RQ_HW_NODE) &&
                              !state->defer_committed_node;
      const bool eager_leaf = (state->hw_fields & GEN1_RQ_HW_LEAF) &&
                              !state->defer_committed_leaf;
      nir_def *distance = eager_dist
         ? gen1_rq_hw_commit_distance(b, base, index, ray_flags,
                                      nir_imm_true(b))
         : zero;
      nir_def *uv = eager_uv
         ? nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                    .base = 512, .component = 3)
         : nir_imm_ivec2(b, 0, 0);
      nir_def *leaf = eager_leaf
         ? nir_load_scs_indexed_agx(b, 2, 32, query, lane,
                                    .base = 1024, .component = 3)
         : nir_imm_ivec2(b, 0, 0);
      nir_def *pointer = eager_node
         ? gen1_rq_load_scs_ptr48(b, query, lane, 2432)
         : nir_imm_int64(b, 0);
      nir_store_deref(b, result[0], nir_vec4(b,
         nir_unpack_64_2x32_split_x(b, pointer),
         nir_unpack_64_2x32_split_y(b, pointer),
         nir_imm_int(b, 1), zero), 15);
      if (eager_dist)
         nir_store_deref(b, result[1], nir_vec4(b, zero, zero, distance, zero), 15);
      nir_store_deref(b, result[2], nir_vec4(b,
         nir_channel(b, hit_words, 0), nir_channel(b, hit_words, 1),
         zero, zero), 15);
      nir_store_deref(b, result[3], nir_vec4(b,
         nir_channel(b, uv, 0), nir_channel(b, uv, 1),
         nir_channel(b, leaf, 0), nir_channel(b, leaf, 1)), 15);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      nir_store_deref(b, active, nir_imm_false(b), 1);
   }
   nir_push_else(b, NULL);
   nir_store_deref(b, active, nir_imm_false(b), 1);
   nir_pop_if(b, NULL);
}

static bool
gen1_rq_reads_committed_scs_payload(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_rq_load || !nir_intrinsic_committed(intr))
      return false;
   switch (nir_intrinsic_ray_query_value(intr)) {
   case nir_ray_query_value_intersection_primitive_index:
   case nir_ray_query_value_intersection_geometry_index:
   case nir_ray_query_value_intersection_front_face:
   case nir_ray_query_value_intersection_barycentrics:
   case nir_ray_query_value_intersection_triangle_vertex_positions:
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
      return true;
   default:
      return false;
   }
}

static nir_def *
gen1_rq_load_node(nir_builder *b,
                  const struct agx_gen1_ray_query_layout *layout,
                  const struct gen1_rq_state *state, bool is_cand,
                  nir_deref_instr *result[4],
                  nir_deref_instr *committed_type)
{
   if (is_cand && state->cand_in_scs)
      return gen1_rq_cand_node(b);
   if (!is_cand && state->committed_in_scs)
      return gen1_rq_committed_scs_node(b, committed_type);
   if (!is_cand && state->defer_committed_node)
      return gen1_rq_load_deferred_committed_node(b, layout, result[2]);
   return nir_pack_64_2x32(b, nir_channels(b, nir_load_deref(b, result[0]), 3));
}

static nir_def *
gen1_rq_load_leaf_tag(nir_builder *b,
                      const struct agx_gen1_ray_query_layout *layout,
                      const struct gen1_rq_state *state, bool is_cand,
                      nir_deref_instr *cursor,
                      nir_deref_instr *result[4],
                      nir_deref_instr *committed_type,
                      const nir_instr *site)
{
   if (is_cand) {
      if (state->cand_in_scs)
         return gen1_rq_cand_leaf_tag(b, cursor, state, site);
      return nir_pack_64_2x32(b, nir_channels(b, nir_load_deref(b, result[3]), 0xc));
   }
   if (state->committed_in_scs)
      return gen1_rq_committed_scs_leaf_tag(b, committed_type, state);
   if (state->defer_committed_leaf)
      return gen1_rq_load_deferred_committed_leaf_tag(b, layout, result[2]);
   nir_def *is_tri = nir_ieq_imm(b,
      nir_ushr_imm(b, nir_channel(b, nir_load_deref(b, result[2]), 0), 30), 1);
   nir_def *tag = nir_pack_64_2x32(b,
      nir_channels(b, nir_load_deref(b, result[3]), 0xc));
   return nir_bcsel(b, is_tri, tag, nir_imm_int64(b, 0));
}

bool
agx_nir_lower_gen1_ray_query(nir_shader *shader,
                           const struct agx_gen1_ray_query_layout *layout)
{
   const bool fragment = layout &&
      ((layout->fragment_shader && shader->info.stage == MESA_SHADER_FRAGMENT) ||
       (layout->graphics_stage && (shader->info.stage == MESA_SHADER_VERTEX ||
                                   shader->info.stage == MESA_SHADER_TESS_EVAL)));
   const bool kernel = layout && layout->compute_kernel && !fragment &&
      (shader->info.stage == MESA_SHADER_VERTEX ||
       shader->info.stage == MESA_SHADER_TESS_CTRL ||
       shader->info.stage == MESA_SHADER_TESS_EVAL ||
       shader->info.stage == MESA_SHADER_GEOMETRY ||
       shader->info.stage == MESA_SHADER_TASK ||
       shader->info.stage == MESA_SHADER_MESH);
   if (!layout || (!fragment && !kernel && shader->info.stage != MESA_SHADER_COMPUTE) ||
       (!fragment && !kernel && (shader->info.workgroup_size_variable ||
        !shader->info.workgroup_size[0] || !shader->info.workgroup_size[1] ||
        !shader->info.workgroup_size[2])) || layout->payload_uniform > 508 ||
       (layout->payload_uniform & 1) || layout->bvh_uniform > 508 ||
       (layout->bvh_uniform & 1) || layout->status_uniform > 510 ||
       (layout->status_uniform & 1) || layout->context_uniform > 508 ||
       (layout->context_uniform & 1) || layout->as_table_uniform > 508 ||
       (layout->as_table_uniform & 1) || layout->savebase_uniform > 508 ||
       (layout->savebase_uniform & 1) || layout->request_uniform > 508 ||
       (layout->request_uniform & 1) || layout->intersect_context_uniform > 511 ||
       (!!layout->context_uniform != !!layout->as_table_uniform))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl || !gen1_rq_has_ray_query_vars(shader, impl))
      return false;

   gen1_rq_alias_copies(impl);
   struct util_dynarray queries = UTIL_DYNARRAY_INIT;
   struct util_dynarray ops = UTIL_DYNARRAY_INIT;
   struct hash_table *query_map = NULL;
#define GEN1_RQ_UNSUPPORTED() goto unsupported
   nir_foreach_function(f, shader) {
      if (!f->impl)
         continue;
      nir_foreach_block(block, f->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (f->impl != impl || !deref)
               GEN1_RQ_UNSUPPORTED();
            nir_deref_instr *root = deref;
            while (root->deref_type == nir_deref_type_array)
               root = nir_deref_instr_parent(root);
            if (root->deref_type != nir_deref_type_var ||
                !root->var->data.ray_query)
               GEN1_RQ_UNSUPPORTED();
            unsigned query_idx =
               gen1_rq_find_or_add_query(&queries, &query_map, root->var);
            switch (intr->intrinsic) {
            case nir_intrinsic_rq_initialize:
               if (intr->src[1].ssa->bit_size != 64)
                  GEN1_RQ_UNSUPPORTED();
               break;
            case nir_intrinsic_rq_load:
               if (!gen1_rq_supported_load(intr, layout->position_fetch) &&
                   !(layout->candidates && gen1_candidate_supported_load(intr, layout->position_fetch)))
                  GEN1_RQ_UNSUPPORTED();
               break;
            case nir_intrinsic_rq_generate_intersection:
            case nir_intrinsic_rq_confirm_intersection:
               if (!layout->candidates) GEN1_RQ_UNSUPPORTED();
               break;
            case nir_intrinsic_rq_proceed:
            case nir_intrinsic_rq_terminate:
               break;
            default:
               GEN1_RQ_UNSUPPORTED();
            }
            struct gen1_rq_op op = { .intr = intr, .query_idx = query_idx };
            util_dynarray_append(&ops, op);
         }
      }
   }
   if (!util_dynarray_num_elements(&queries, struct gen1_rq_state))
      GEN1_RQ_UNSUPPORTED();

   /* Once all ray-query intrinsics in this shader are validated for Gen1
    * lowering, un-rotate DXC/LLVM peeled proceed loops back into canonical
    * `while (rq_proceed(q))` loops and refresh the op list so analysis,
    * eager-launch detection, `if (active)` guarding, and proceed-loop fusion
    * see the single-proceed form. */
   if (gen1_rq_unpeel_proceed_loops(shader)) {
      util_dynarray_clear(&ops);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *root = nir_src_as_deref(intr->src[0]);
            while (root->deref_type == nir_deref_type_array)
               root = nir_deref_instr_parent(root);
            unsigned query_idx =
               gen1_rq_find_or_add_query(&queries, &query_map, root->var);
            struct gen1_rq_op op = { .intr = intr, .query_idx = query_idx };
            util_dynarray_append(&ops, op);
         }
      }
   }

   if (query_map) {
      _mesa_hash_table_destroy(query_map, NULL);
      query_map = NULL;
   }

   struct gen1_rq_state *queries_data = queries.data;
   util_dynarray_foreach(&ops, struct gen1_rq_op, op) {
      nir_intrinsic_instr *intr = op->intr;
      struct gen1_rq_state *state = &queries_data[op->query_idx];
      unsigned hf = gen1_rq_hw_fields(intr);
      state->hw_fields |= hf;
      unsigned cf = gen1_rq_cand_fields(intr);
      state->cand_fields |= cf;
      if (intr->intrinsic == nir_intrinsic_rq_load) {
         if (nir_intrinsic_committed(intr)) {
            state->committed_cand_fields |= cf;
            if (hf & GEN1_RQ_HW_UV)
               state->committed_uv_loads++;
            if (hf & GEN1_RQ_HW_NODE)
               state->committed_node_loads++;
            if (hf & GEN1_RQ_HW_DISTANCE)
               state->committed_dist_loads++;
            if (hf & GEN1_RQ_HW_LEAF)
               state->committed_leaf_loads++;
            switch (nir_intrinsic_ray_query_value(intr)) {
            case nir_ray_query_value_intersection_primitive_index:
            case nir_ray_query_value_intersection_geometry_index:
               state->committed_needs_hit_words = true;
               break;
            case nir_ray_query_value_intersection_front_face:
               state->committed_needs_hit_words = true;
               state->committed_needs_front_face = true;
               break;
            default:
               break;
            }
         }
      }
      switch (intr->intrinsic) {
      case nir_intrinsic_rq_initialize: {
         struct gen1_rq_flag_bits bits =
            gen1_analyze_flags(nir_get_scalar(intr->src[2].ssa, 0));
         state->common_flags &= bits.ones;
         if (!gen1_no_candidates_possible(intr->src[2]))
            state->no_candidates = false;
         state->num_inits++;
         if (glsl_type_is_array(state->query->type) ||
             !gen1_init_immediately_followed_by_proceed(intr, state->query))
            state->all_inits_eager = false;
         break;
      }
      case nir_intrinsic_rq_confirm_intersection:
         state->uses_candidates = true;
         break;
      case nir_intrinsic_rq_generate_intersection:
         state->uses_candidates = true;
         state->observes_aabbs = true;
         break;
      case nir_intrinsic_rq_load:
         if (!nir_intrinsic_committed(intr))
            state->uses_candidates = true;
         if (cf & GEN1_RQ_CAND_OPAQUE)
            state->observes_aabbs = true;
         break;
      case nir_intrinsic_rq_proceed:
         if (!agx_nir_rq_proceed_loop_is_empty(intr)) {
            state->proceed_observable = true;
            if (glsl_type_is_array(state->query->type) ||
                !agx_nir_rq_proceed_loop_is_triangle_only(intr))
               state->observes_aabbs = true;
         }
         break;
      default:
         break;
      }
   }

   gen1_rq_find_overwritten(impl, &queries, &ops);

   /* Prove per-query SCS exclusivity via forward dataflow over basic blocks so
    * candidate instance pointers (SCS 9152) and BVH leaf geometry indices (SCS
    * 1920) can be loaded lazily at rq_load / confirm / generate sites instead
    * of eagerly in gen1_candidate_next. */
   const unsigned num_queries =
      util_dynarray_num_elements(&queries, struct gen1_rq_state);
   util_dynarray_foreach(&queries, struct gen1_rq_state, state) {
      bool scalar = !glsl_type_is_array(state->query->type);
      state->exclusive_scs = scalar;
      state->exclusive_committed_scs = scalar;
      state->exclusive_committed_payload_scs = scalar;
   }

   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned num_blocks = impl->num_blocks;
   int *in_owner = ralloc_array(NULL, int, num_blocks);
   int *blk_start = ralloc_array(NULL, int, num_blocks);
   int *blk_end = ralloc_array(NULL, int, num_blocks);
   const int OWNER_UNDEF = -2;
   const int OWNER_CLOBBERED = -1;
   for (unsigned i = 0; i < num_blocks; ++i) {
      in_owner[i] = OWNER_UNDEF;
      blk_start[i] = -1;
      blk_end[i] = -1;
   }
   unsigned op_count = util_dynarray_num_elements(&ops, struct gen1_rq_op);
   struct gen1_rq_op *ops_data = ops.data;
   for (unsigned oi = 0; oi < op_count; ++oi) {
      unsigned bi = ops_data[oi].intr->instr.block->index;
      if (blk_start[bi] < 0)
         blk_start[bi] = (int)oi;
      blk_end[bi] = (int)oi + 1;
   }
   in_owner[nir_start_block(impl)->index] = OWNER_CLOBBERED;
   bool changed = true;
   while (changed) {
      changed = false;
      nir_foreach_block(block, impl) {
         unsigned bi = block->index;
         int cur = in_owner[bi];
         if (cur == OWNER_UNDEF)
            continue;
         if (blk_start[bi] >= 0) {
            for (int oi = blk_start[bi]; oi < blk_end[bi]; ++oi) {
               nir_intrinsic_instr *intr = ops_data[oi].intr;
               if (intr->instr.block != block)
                  continue;
               unsigned qi = ops_data[oi].query_idx;
               if (intr->intrinsic == nir_intrinsic_rq_initialize ||
                   intr->intrinsic == nir_intrinsic_rq_proceed) {
                  cur = glsl_type_is_array(queries_data[qi].query->type)
                     ? OWNER_CLOBBERED : (int)qi;
               }
            }
         }
         for (unsigned s = 0; s < 2; ++s) {
            nir_block *succ = block->successors[s];
            if (!succ || succ == impl->end_block)
               continue;
            unsigned si = succ->index;
            int next = in_owner[si];
            int merged = (next == OWNER_UNDEF) ? cur
               : (next == cur) ? cur : OWNER_CLOBBERED;
            if (merged != next) {
               in_owner[si] = merged;
               changed = true;
            }
         }
      }
   }
   nir_foreach_block(block, impl) {
      unsigned bi = block->index;
      int cur = in_owner[bi];
      if (blk_start[bi] < 0)
         continue;
      for (int oi = blk_start[bi]; oi < blk_end[bi]; ++oi) {
         nir_intrinsic_instr *intr = ops_data[oi].intr;
         if (intr->instr.block != block)
            continue;
         unsigned qi = ops_data[oi].query_idx;
         if (intr->intrinsic == nir_intrinsic_rq_initialize ||
             intr->intrinsic == nir_intrinsic_rq_proceed) {
            cur = glsl_type_is_array(queries_data[qi].query->type)
               ? OWNER_CLOBBERED : (int)qi;
         } else if (intr->intrinsic == nir_intrinsic_rq_confirm_intersection ||
                    intr->intrinsic == nir_intrinsic_rq_generate_intersection ||
                    (intr->intrinsic == nir_intrinsic_rq_load &&
                     !nir_intrinsic_committed(intr))) {
            if (cur != (int)qi)
               queries_data[qi].exclusive_scs = false;
         } else if (intr->intrinsic == nir_intrinsic_rq_load &&
                    nir_intrinsic_committed(intr)) {
            if (gen1_rq_reads_committed_scs_payload(intr) && cur != (int)qi)
               queries_data[qi].exclusive_committed_payload_scs = false;
            if (gen1_rq_hw_fields(intr)) {
               /* Also avoid deferring into a loop that does not re-init qi. */
               bool clobbered = (cur != (int)qi);
               if (!clobbered) {
                  for (nir_cf_node *n = intr->instr.block->cf_node.parent;
                       n && n->type != nir_cf_node_function; n = n->parent) {
                     if (n->type == nir_cf_node_loop) {
                        nir_block *hdr = nir_loop_first_block(nir_cf_node_as_loop(n));
                        if (in_owner[hdr->index] == (int)qi) {
                           clobbered = true;
                           break;
                        }
                     }
                  }
               }
               if (clobbered)
                  queries_data[qi].exclusive_committed_scs = false;
            }
         }
      }
   }
   ralloc_free(in_owner);
   ralloc_free(blk_start);
   ralloc_free(blk_end);
   (void)num_queries;

   util_dynarray_foreach(&queries, struct gen1_rq_state, state) {
      state->needs_candidates = layout->candidates &&
         (state->uses_candidates ||
          (state->proceed_observable && !state->no_candidates));
      state->restart = state->needs_candidates && state->overwritten;
      state->ignores_aabbs =
         (state->common_flags & SpvRayFlagsSkipAABBsKHRMask) ||
         !state->observes_aabbs;
      state->committed_in_scs = layout->candidates && state->needs_candidates &&
         state->exclusive_committed_payload_scs && state->exclusive_scs &&
         !state->overwritten && !state->committed_overwritten &&
         !state->restart;
      state->cand_in_scs = state->needs_candidates && !state->restart &&
         state->exclusive_scs && !(state->cand_fields & GEN1_RQ_CAND_OPAQUE);
      /* Without candidates only hardware commits hits, and SCS keeps the last
       * one across refills, unless another query overwrote SCS in between. */
      const bool can_defer_committed =
         state->exclusive_committed_scs && !state->overwritten &&
         !state->committed_overwritten &&
         (!layout->candidates || (!state->needs_candidates && state->no_candidates));
      state->defer_committed_uv = can_defer_committed &&
         state->committed_uv_loads == 1;
      state->defer_committed_node = can_defer_committed &&
         state->committed_node_loads == 1;
      state->defer_committed_dist = can_defer_committed &&
         state->committed_dist_loads == 1;
      state->defer_committed_leaf = can_defer_committed &&
         state->committed_leaf_loads == 1;
      state->layout = layout;
      state->eager_launch = state->num_inits > 0 && state->all_inits_eager &&
         !state->restart;
      state->flags = nir_local_variable_create(impl,
         gen1_rq_field_type(state->query->type, glsl_uint_type()), "rq_flags");
      if (!state->eager_launch) {
         state->as =
            nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_uint64_t_type()), "rq_as");
         state->tmax =
            nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_float_type()), "rq_tmax");
         state->mask =
            nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_uint_type()), "rq_mask");
      }
      state->origin = nir_local_variable_create(
         impl, gen1_rq_field_type(state->query->type,
            glsl_vector_type(GLSL_TYPE_FLOAT, 3)), "rq_origin");
      state->direction = nir_local_variable_create(
         impl, gen1_rq_field_type(state->query->type,
            glsl_vector_type(GLSL_TYPE_FLOAT, 3)), "rq_direction");
      state->tmin =
         nir_local_variable_create(impl,
            gen1_rq_field_type(state->query->type, glsl_float_type()), "rq_tmin");
      state->active =
         nir_local_variable_create(impl,
            gen1_rq_field_type(state->query->type, glsl_bool_type()), "rq_active");
      state->refills = nir_local_variable_create(impl,
         gen1_rq_field_type(state->query->type, glsl_uint_type()), "rq_refills");
      if (state->needs_candidates) {
         if (state->restart) {
            state->reported = nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_uvec4_type()), "rq_reported");
         } else if (!state->eager_launch) {
            state->started = nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_bool_type()), "rq_started");
         }
         state->cursor = nir_local_variable_create(impl,
            gen1_rq_field_type(state->query->type, glsl_uint16_t_type()), "rq_cursor");
         if (state->eager_launch) {
            state->ctrl = nir_local_variable_create(impl,
               gen1_rq_field_type(state->query->type, glsl_uint_type()), "rq_ctrl");
         }
         if (!state->cand_in_scs) {
            for (unsigned i = 0; i < 4; ++i)
               state->candidate[i] = nir_local_variable_create(impl,
                  gen1_rq_field_type(state->query->type, glsl_uvec4_type()), "rq_candidate");
         }
      }
      if (state->committed_in_scs) {
         state->committed_type = nir_local_variable_create(impl,
            gen1_rq_field_type(state->query->type, glsl_uint16_t_type()), "rq_committed_type");
         state->committed_t = nir_local_variable_create(impl,
            gen1_rq_field_type(state->query->type, glsl_float_type()), "rq_committed_t");
      } else {
         for (unsigned i = 0; i < 4; ++i)
            state->result[i] =
               nir_local_variable_create(impl,
                  gen1_rq_field_type(state->query->type, glsl_uvec4_type()), "rq_packet");
      }
   }

   bool launches = false;
   bool warp_init_hoisted = false;
   struct gen1_rq_hoisted_as hoisted_as = {0};

   nir_builder b = nir_builder_create(impl);

   /* Hoist the warp-uniform SCS init (0x6000..0x6068 + savebase 256..288) once
    * when launches sit inside a loop or occur at multiple sites. When all
    * launches share one dominating AS, also hoist its root-bounds header load;
    * when a shader traces multiple dominating ASes (e.g. near + far TLAS),
    * still hoist the AS-independent warp init guarded by `(as0 | as1 | ...) != 0`
    * so null-AS shaders emit zero SCS writes. */
   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_dominance_lca);
   nir_index_instrs(impl);
   nir_def *common_as_def = NULL;
   uint64_t common_as_const = 0;
   bool has_init = false;
   bool common_as_seen = false;
   bool common_as_is_const = false;
   bool common_as_ok = true;
   nir_def *distinct_as[8];
   unsigned num_distinct_as = 0;
   bool distinct_as_ok = true;
   bool any_nonzero_const_as = false;
   unsigned num_launch_ops = 0;
   nir_block *lca = NULL;
   util_dynarray_foreach(&ops, struct gen1_rq_op, op) {
      nir_intrinsic_instr *intr = op->intr;
      const struct gen1_rq_state *state = &queries_data[op->query_idx];
      if (intr->intrinsic == nir_intrinsic_rq_initialize) {
         has_init = true;
         bool is_const = nir_src_is_const(intr->src[1]);
         uint64_t cval = is_const ? nir_src_as_uint(intr->src[1]) : 0;
         if (is_const && cval == 0) {
            common_as_ok = false;
         } else {
            if (is_const) {
               any_nonzero_const_as = true;
            } else {
               nir_def *as_def = intr->src[1].ssa;
               bool found = false;
               for (unsigned i = 0; i < num_distinct_as; ++i) {
                  if (distinct_as[i] == as_def) {
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  if (num_distinct_as < ARRAY_SIZE(distinct_as))
                     distinct_as[num_distinct_as++] = as_def;
                  else
                     distinct_as_ok = false;
               }
            }
            if (!common_as_seen) {
               common_as_seen = true;
               common_as_is_const = is_const;
               common_as_const = cval;
               common_as_def = intr->src[1].ssa;
            } else if (common_as_is_const != is_const ||
                       (is_const ? (cval != common_as_const)
                                 : (intr->src[1].ssa != common_as_def))) {
               common_as_ok = false;
            }
         }
      }
      const bool is_launch = state->eager_launch
         ? (intr->intrinsic == nir_intrinsic_rq_initialize)
         : (intr->intrinsic == nir_intrinsic_rq_proceed);
      if (is_launch) {
         num_launch_ops++;
         lca = lca ? nir_dominance_lca(lca, intr->instr.block) : intr->instr.block;
      }
   }

   if (has_init && num_launch_ops > 0 && lca) {
      nir_loop *outermost_loop = NULL;
      for (nir_cf_node *n = lca->cf_node.parent; n; n = n->parent) {
         if (n->type == nir_cf_node_loop)
            outermost_loop = nir_cf_node_as_loop(n);
      }

      if (outermost_loop || num_launch_ops >= 2) {
         nir_block *hoist_block = NULL;
         nir_intrinsic_instr *first_launch_in_lca = NULL;
         nir_cursor hoist_cursor = {0};
         bool have_cursor = false;

         if (outermost_loop) {
            nir_cf_node *prev = nir_cf_node_prev(&outermost_loop->cf_node);
            if (prev && prev->type == nir_cf_node_block) {
               hoist_block = nir_cf_node_as_block(prev);
               if (!nir_block_ends_in_jump(hoist_block)) {
                  hoist_cursor = nir_before_cf_node(&outermost_loop->cf_node);
                  have_cursor = true;
               }
            }
         } else {
            util_dynarray_foreach(&ops, struct gen1_rq_op, op) {
               const struct gen1_rq_state *state = &queries_data[op->query_idx];
               const bool is_launch = state->eager_launch
                  ? (op->intr->intrinsic == nir_intrinsic_rq_initialize)
                  : (op->intr->intrinsic == nir_intrinsic_rq_proceed);
               if (is_launch && op->intr->instr.block == lca &&
                   (!first_launch_in_lca ||
                    op->intr->instr.index < first_launch_in_lca->instr.index)) {
                  first_launch_in_lca = op->intr;
               }
            }
            hoist_block = lca;
            if (first_launch_in_lca) {
               hoist_cursor = nir_before_instr(&first_launch_in_lca->instr);
               have_cursor = true;
            } else if (!nir_block_ends_in_jump(lca)) {
               hoist_cursor = nir_after_block_before_jump(lca);
               have_cursor = true;
            }
         }

         if (have_cursor && common_as_ok && common_as_seen) {
            bool as_dominates = common_as_is_const;
            if (!as_dominates) {
               nir_instr *as_instr = nir_def_instr(common_as_def);
               nir_block *as_block = as_instr->block;
               if (as_block != hoist_block) {
                  as_dominates = nir_block_dominates(as_block, hoist_block);
               } else if (!first_launch_in_lca ||
                          as_instr->index < first_launch_in_lca->instr.index) {
                  as_dominates = true;
               }
            }

            if (as_dominates) {
               bool launch_unconditional = false;
               if (!outermost_loop) {
                  if (first_launch_in_lca &&
                      first_launch_in_lca->intrinsic ==
                         nir_intrinsic_rq_initialize) {
                     launch_unconditional = true;
                  } else if (!first_launch_in_lca && !common_as_is_const) {
                     launch_unconditional = gen1_if_guards_nonzero_as_init(
                        nir_cf_node_next(&lca->cf_node), common_as_def);
                  }
               } else {
                  nir_block *hdr = nir_loop_first_block(outermost_loop);
                  bool hdr_may_exit = nir_block_ends_in_jump(hdr);
                  nir_foreach_instr(instr, hdr) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic == nir_intrinsic_terminate ||
                         intr->intrinsic == nir_intrinsic_terminate_if ||
                         intr->intrinsic == nir_intrinsic_demote ||
                         intr->intrinsic == nir_intrinsic_demote_if) {
                        hdr_may_exit = true;
                        break;
                     }
                     if (intr->intrinsic == nir_intrinsic_rq_initialize) {
                        launch_unconditional = true;
                        break;
                     }
                  }
                  if (!launch_unconditional && !hdr_may_exit &&
                      !common_as_is_const) {
                     launch_unconditional = gen1_if_guards_nonzero_as_init(
                        nir_cf_node_next(&hdr->cf_node), common_as_def);
                  }
               }

               b.cursor = hoist_cursor;
               nir_def *h_sel = NULL, *h_lo = NULL, *h_hi = NULL, *h_vb = NULL;
               nir_def *e_sel = NULL, *e_lo = NULL, *e_hi = NULL, *e_vb = NULL;
               if (!common_as_is_const)
                  nir_push_if(&b, nir_ine_imm(&b, common_as_def, 0));
               gen1_rq_emit_warp_init(&b, layout, fragment);
               if (launch_unconditional) {
                  nir_def *addr = common_as_is_const
                     ? nir_imm_int64(&b, common_as_const)
                     : common_as_def;
                  gen1_rq_load_as_header(&b, layout, addr, &h_sel, &h_lo,
                                         &h_hi, &h_vb);
               }
               if (!common_as_is_const) {
                  if (launch_unconditional) {
                     nir_push_else(&b, NULL);
                     e_sel = nir_imm_int64(&b, 0);
                     e_lo = nir_imm_vec3(&b, 0, 0, 0);
                     e_hi = nir_imm_vec3(&b, 0, 0, 0);
                     e_vb = nir_imm_false(&b);
                  }
                  nir_pop_if(&b, NULL);
                  if (launch_unconditional) {
                     h_sel = nir_if_phi(&b, h_sel, e_sel);
                     h_lo = nir_if_phi(&b, h_lo, e_lo);
                     h_hi = nir_if_phi(&b, h_hi, e_hi);
                     h_vb = nir_if_phi(&b, h_vb, e_vb);
                  }
               }
               if (launch_unconditional) {
                  hoisted_as = (struct gen1_rq_hoisted_as){
                     .valid = true,
                     .selector = h_sel,
                     .lo = h_lo,
                     .hi = h_hi,
                     .valid_bounds = h_vb,
                  };
               }
               warp_init_hoisted = true;
            }
         } else if (have_cursor &&
                    (any_nonzero_const_as ||
                     (distinct_as_ok && num_distinct_as > 0))) {
            bool all_dominate = true;
            if (!any_nonzero_const_as) {
               for (unsigned i = 0; i < num_distinct_as; ++i) {
                  nir_instr *as_instr = nir_def_instr(distinct_as[i]);
                  nir_block *as_block = as_instr->block;
                  bool dom = false;
                  if (as_block != hoist_block) {
                     dom = nir_block_dominates(as_block, hoist_block);
                  } else if (!first_launch_in_lca ||
                             as_instr->index < first_launch_in_lca->instr.index) {
                     dom = true;
                  }
                  if (!dom) {
                     all_dominate = false;
                     break;
                  }
               }
            }
            if (any_nonzero_const_as || all_dominate) {
               b.cursor = hoist_cursor;
               if (!any_nonzero_const_as) {
                  nir_def *any_as = distinct_as[0];
                  for (unsigned i = 1; i < num_distinct_as; ++i)
                     any_as = nir_ior(&b, any_as, distinct_as[i]);
                  nir_push_if(&b, nir_ine_imm(&b, any_as, 0));
               }
               gen1_rq_emit_warp_init(&b, layout, fragment);
               if (!any_nonzero_const_as)
                  nir_pop_if(&b, NULL);
               warp_init_hoisted = true;
            }
         }
      }
   }

   /* A compute kernel may launch several queries in a thread, or none, so
    * each of its threads keeps track of whether it has launched one.
    *
    * What a launch needs that is the same for the whole dispatch is stored
    * ahead of a thread's first launch only: the query context and the
    * constant words of the warp's save area. A later query of the thread
    * finds them in place and stores just its own ray and query words, ten
    * SCS stores fewer than the first.
    *
    * A thread that launched nothing ends without the sweep documented above
    * gen1_rq_scs_sweep(): it used none of the storage the sweep names. */
   const bool compute_sweep = shader->info.stage == MESA_SHADER_COMPUTE;
   nir_variable *launched = NULL;
   if (compute_sweep) {
      launched = nir_local_variable_create(impl, glsl_bool_type(),
                                           "rq_launched");
      b.cursor = nir_before_impl(impl);
      nir_store_var(&b, launched, nir_imm_false(&b), 1);
   }
   util_dynarray_foreach(&ops, struct gen1_rq_op, op) {
      nir_intrinsic_instr *intr = op->intr;
      struct gen1_rq_state *state = &queries_data[op->query_idx];
      if (intr == state->fused_proceed)
         continue;
      b.cursor = nir_before_instr(&intr->instr);
      nir_deref_instr *query = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *flags = gen1_rq_field_deref(&b, query, state->flags);
      nir_deref_instr *as = state->as
         ? gen1_rq_field_deref(&b, query, state->as) : NULL;
      nir_deref_instr *origin = gen1_rq_field_deref(&b, query, state->origin);
      nir_deref_instr *direction = gen1_rq_field_deref(&b, query, state->direction);
      nir_deref_instr *tmin = gen1_rq_field_deref(&b, query, state->tmin);
      nir_deref_instr *tmax = state->tmax
         ? gen1_rq_field_deref(&b, query, state->tmax) : NULL;
      nir_deref_instr *mask = state->mask
         ? gen1_rq_field_deref(&b, query, state->mask) : NULL;
      nir_deref_instr *active = gen1_rq_field_deref(&b, query, state->active);
      nir_deref_instr *result[4] = {NULL};
      nir_deref_instr *committed_type = NULL, *committed_t = NULL;
      if (state->committed_in_scs) {
         committed_type = gen1_rq_field_deref(&b, query, state->committed_type);
         committed_t = gen1_rq_field_deref(&b, query, state->committed_t);
      } else {
         for (unsigned i = 0; i < 4; ++i)
            result[i] = gen1_rq_field_deref(&b, query, state->result[i]);
      }
      nir_deref_instr *started = state->started
         ? gen1_rq_field_deref(&b, query, state->started) : NULL;
      nir_deref_instr *cursor = state->cursor
         ? gen1_rq_field_deref(&b, query, state->cursor) : NULL;
      nir_deref_instr *ctrl = state->ctrl
         ? gen1_rq_field_deref(&b, query, state->ctrl) : NULL;
      nir_deref_instr *refills = gen1_rq_field_deref(&b, query, state->refills);
      nir_deref_instr *reported = state->reported
         ? gen1_rq_field_deref(&b, query, state->reported) : NULL;
      nir_deref_instr *candidate[4] = {NULL};
      if (state->needs_candidates && !state->cand_in_scs) {
         for (unsigned i = 0; i < 4; i++)
            candidate[i] = gen1_rq_field_deref(&b, query, state->candidate[i]);
      }
      nir_def *value = NULL;
      switch (intr->intrinsic) {
      case nir_intrinsic_rq_initialize:
         state->fused_proceed = NULL;
         state->fused_valid_if = NULL;
         state->fused_cand_index = NULL;
         if (state->needs_candidates) {
            if (started)
               nir_store_deref(&b, started, nir_imm_false(&b), 1);
            if (reported)
               nir_store_deref(&b, reported, nir_imm_ivec4(&b, 0, 0, 0, 0), 15);
            nir_store_deref(&b, cursor, nir_imm_intN_t(&b, 0, 16), 1);
            if (ctrl)
               nir_store_deref(&b, ctrl, nir_undef(&b, 1, 32), 1);
         }
         nir_store_deref(&b, refills, nir_imm_int(&b, 0), 1);
         nir_store_deref(&b, flags, intr->src[2].ssa, 1);
         if (as)
            nir_store_deref(&b, as, intr->src[1].ssa, 1);
         nir_store_deref(&b, origin, intr->src[4].ssa, 7);
         nir_store_deref(&b, direction, intr->src[6].ssa, 7);
         nir_store_deref(&b, tmin, intr->src[5].ssa, 1);
         if (tmax)
            nir_store_deref(&b, tmax, intr->src[7].ssa, 1);
         if (mask)
            nir_store_deref(&b, mask, intr->src[3].ssa, 1);
         nir_def *init_active = nir_ine_imm(&b, intr->src[1].ssa, 0);
         nir_store_deref(&b, active, init_active, 1);
         if (state->committed_in_scs) {
            nir_store_deref(&b, committed_type, nir_imm_intN_t(&b, 0, 16), 1);
            nir_store_deref(&b, committed_t, intr->src[7].ssa, 1);
         } else {
            for (unsigned i = 0; i < 4; ++i)
               nir_store_deref(&b, result[i], nir_imm_ivec4(&b, 0, 0, 0, 0), 15);
            /* Committed distance is initialized to tmax before traversal. */
            nir_store_deref(&b, result[1],
                          nir_vec4(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                   intr->src[7].ssa, nir_imm_int(&b, 0)),
                          15);
         }
         /* Candidate state is undefined before Proceed returns true; killing it
          * here prevents sequential queries sharing a variable from carrying
          * dead candidate PHIs across queries and enclosing loops. */
         if (state->needs_candidates && !state->cand_in_scs) {
            for (unsigned i = 0; i < 4; ++i)
               nir_store_deref(&b, candidate[i], nir_undef(&b, 4, 32), 15);
         }
         if (state->eager_launch) {
            launches = true;
            nir_push_if(&b, init_active);
            gen1_rq_emit_launch(&b, layout, fragment, warp_init_hoisted,
                                &hoisted_as, state, launched,
                                intr->src[1].ssa, intr->src[2].ssa,
                                intr->src[3].ssa, intr->src[4].ssa,
                                intr->src[5].ssa, intr->src[6].ssa,
                                intr->src[7].ssa, flags, active, started,
                                refills, result, committed_type, committed_t,
                                ctrl);
            nir_pop_if(&b, NULL);
            if (state->needs_candidates) {
               nir_intrinsic_instr *proceed = NULL;
               nir_loop *loop =
                  gen1_rq_proceed_loop_after_init(intr, state->query, &proceed);
               if (loop) {
                  if (!state->exclusive_scs ||
                      glsl_type_is_array(state->query->type) || !ctrl ||
                      !gen1_rq_fuse_proceed_loop(&b, loop, proceed, active,
                                                 cursor, flags, tmin, result,
                                                 committed_type, committed_t,
                                                 candidate, refills, ctrl,
                                                 state)) {
                     gen1_rq_guard_proceed_loop(&b, loop, active);
                  }
               }
            }
         }
         break;
      case nir_intrinsic_rq_proceed: {
         if (state->eager_launch) {
            if (state->needs_candidates) {
               nir_variable *more =
                  nir_local_variable_create(impl, glsl_bool_type(), "rq_more");
               nir_store_var(&b, more, nir_imm_false(&b), 1);
               if (!state->cand_in_scs) {
                  for (unsigned i = 0; i < 4; ++i)
                     nir_store_deref(&b, candidate[i], nir_undef(&b, 4, 32), 15);
               }
               nir_push_if(&b, nir_load_deref(&b, active));
               gen1_candidate_next(&b, active, cursor, flags, tmin, result,
                                   committed_type, committed_t, candidate,
                                   refills, more, state);
               nir_pop_if(&b, NULL);
               value = nir_load_var(&b, more);
            } else {
               value = nir_imm_false(&b);
            }
            break;
         }
         launches = true;
         nir_variable *more = NULL;
         if (state->needs_candidates) {
            more = nir_local_variable_create(impl, glsl_bool_type(), "rq_more");
            nir_store_var(&b, more, nir_imm_false(&b), 1);
            if (!state->cand_in_scs) {
               for (unsigned i = 0; i < 4; ++i)
                  nir_store_deref(&b, candidate[i], nir_undef(&b, 4, 32), 15);
            }
         }
         nir_push_if(&b, nir_load_deref(&b, active));
         if (started)
            nir_push_if(&b, nir_inot(&b, nir_load_deref(&b, started)));
         /* The committed distance is the ray's tmax until there is a hit. */
         gen1_rq_emit_launch(&b, layout, fragment, warp_init_hoisted,
                             &hoisted_as, state, launched,
                             nir_load_deref(&b, as),
                             nir_load_deref(&b, flags), nir_load_deref(&b, mask),
                             nir_load_deref(&b, origin), nir_load_deref(&b, tmin),
                             nir_load_deref(&b, direction),
                             state->restart
                                ? nir_channel(&b, nir_load_deref(&b, result[1]), 2)
                                : nir_load_deref(&b, tmax),
                             flags, active, started, refills, result,
                             committed_type, committed_t, NULL);
         if (state->restart) {
            nir_push_if(&b, nir_load_deref(&b, active));
            gen1_rq_next_in_order(&b, state, active, flags, tmin, result,
                                  candidate, refills, reported, more);
            nir_pop_if(&b, NULL);
         } else if (state->needs_candidates) {
            nir_pop_if(&b, NULL);
            nir_push_if(&b, nir_load_deref(&b, active));
            gen1_candidate_next(&b, active, cursor, flags, tmin, result,
                                committed_type, committed_t, candidate, refills,
                                more, state);
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
         /* Opaque traversal consumes the whole query, with no candidate for
          * application code to confirm. Subsequent proceed calls are inert. */
         value = state->needs_candidates ? nir_load_var(&b, more)
                                         : nir_imm_false(&b);
         break;
      }
      case nir_intrinsic_rq_generate_intersection: {
         nir_def *distance = intr->src[1].ssa;
         nir_def *best = gen1_rq_load_best_t(&b, result, committed_t,
                                             state->committed_in_scs);
         nir_push_if(&b, nir_iand(&b,
            nir_fge(&b, distance, nir_load_deref(&b, tmin)),
            nir_fge(&b, best, distance)));
         if (state->committed_in_scs) {
            nir_store_deref(&b, committed_t, distance, 1);
            nir_store_deref(&b, committed_type, nir_imm_intN_t(&b, 2, 16), 1);
            if (state->committed_needs_hit_words ||
                (state->hw_fields & (GEN1_RQ_HW_UV | GEN1_RQ_HW_NODE | GEN1_RQ_HW_LEAF))) {
               nir_def *q, *l;
               gen1_rq_scs_query_lane(&b, &q, &l);
               if (state->committed_needs_hit_words) {
                  if (state->cand_in_scs) {
                     nir_def *zero = nir_imm_int(&b, 0);
                     nir_def *prim = (state->committed_cand_fields & GEN1_RQ_CAND_PRIM)
                        ? gen1_rq_cand_prim(&b, cursor, state, &intr->instr)
                        : zero;
                     nir_def *geo = (state->committed_cand_fields & GEN1_RQ_CAND_GEO)
                        ? gen1_rq_cand_geo(&b, cursor, state, &intr->instr)
                        : zero;
                     nir_store_scs_indexed_agx(&b,
                        nir_vec2(&b, nir_ior_imm(&b, prim, 0x80000000), geo),
                        q, l, .base = 256, .component = 3);
                  } else {
                     nir_def *p2 = nir_load_deref(&b, candidate[2]);
                     nir_store_scs_indexed_agx(&b, nir_channels(&b, p2, 0x3),
                                               q, l, .base = 256, .component = 3);
                  }
               }
               if (state->hw_fields & GEN1_RQ_HW_UV) {
                  nir_store_scs_indexed_agx(&b, nir_imm_ivec2(&b, 0, 0),
                                            q, l, .base = 512, .component = 3);
               }
               if (state->hw_fields & GEN1_RQ_HW_LEAF) {
                  nir_store_scs_indexed_agx(&b, nir_imm_ivec2(&b, 0, 0),
                                            q, l, .base = 1024, .component = 3);
               }
               if (state->hw_fields & GEN1_RQ_HW_NODE) {
                  if (state->cand_in_scs) {
                     nir_def *at = nir_imul_imm(&b, l, 3);
                     nir_def *half = nir_load_scs_indexed_agx(&b, 3, 16, q, at,
                        .base = 9152, .component = 1);
                     nir_store_scs_indexed_agx(&b, half, q, at,
                        .base = 8960, .component = 1);
                  } else {
                     nir_def *node = nir_pack_64_2x32(&b,
                        nir_channels(&b, nir_load_deref(&b, candidate[0]), 0x3));
                     gen1_rq_store_scs_ptr48(&b, q, l, 8960, node);
                  }
               }
            }
         } else if (state->cand_in_scs) {
            nir_def *zero = nir_imm_int(&b, 0);
            nir_def *node = (state->hw_fields & GEN1_RQ_HW_NODE)
               ? gen1_rq_cand_node(&b) : nir_imm_int64(&b, 0);
            nir_def *prim = (state->committed_cand_fields & GEN1_RQ_CAND_PRIM)
               ? gen1_rq_cand_prim(&b, cursor, state, &intr->instr) : zero;
            nir_def *geo = (state->committed_cand_fields & GEN1_RQ_CAND_GEO)
               ? gen1_rq_cand_geo(&b, cursor, state, &intr->instr) : zero;
            nir_store_deref(&b, result[0], nir_vec4(&b,
               nir_unpack_64_2x32_split_x(&b, node),
               nir_unpack_64_2x32_split_y(&b, node), zero, zero), 15);
            nir_store_deref(&b, result[1],
               nir_vec4(&b, zero, zero, distance, zero), 15);
            nir_store_deref(&b, result[2], nir_vec4(&b,
               nir_ior_imm(&b, prim, 0x80000000), geo, zero, zero), 15);
            nir_store_deref(&b, result[3], nir_imm_ivec4(&b, 0, 0, 0, 0), 15);
         } else {
            for (unsigned i = 0; i < 3; i++)
               nir_store_deref(&b, result[i], nir_load_deref(&b, candidate[i]), 15);
            nir_def *packet = nir_load_deref(&b, result[1]);
            nir_store_deref(&b, result[1], nir_vec4(&b,
               nir_channel(&b, packet, 0), nir_channel(&b, packet, 1),
               distance, nir_channel(&b, packet, 3)), 15);
            nir_store_deref(&b, result[3], nir_imm_ivec4(&b, 0, 0, 0, 0), 15);
         }
         nir_push_if(&b, nir_test_mask(&b, nir_load_deref(&b, flags), 4));
         nir_store_deref(&b, active, nir_imm_false(&b), 1);
         nir_pop_if(&b, NULL);
         nir_pop_if(&b, NULL);
         break;
      }
      case nir_intrinsic_rq_confirm_intersection: {
         const bool skip_cand_t =
            state->committed_in_scs && state->num_inits > 0 &&
            (state->common_flags & SpvRayFlagsTerminateOnFirstHitKHRMask) != 0 &&
            !(state->hw_fields & GEN1_RQ_HW_DISTANCE);
         nir_def *cand_t = skip_cand_t
            ? NULL
            : state->cand_in_scs
               ? gen1_rq_cand_tri_t(&b, cursor, state, &intr->instr)
               : nir_channel(&b, nir_load_deref(&b, candidate[1]), 2);
         if (state->committed_in_scs) {
            if (!skip_cand_t)
               nir_store_deref(&b, committed_t, cand_t, 1);
            nir_store_deref(&b, committed_type, nir_imm_intN_t(&b, 1, 16), 1);
            if (state->committed_needs_hit_words ||
                (state->hw_fields & (GEN1_RQ_HW_UV | GEN1_RQ_HW_NODE | GEN1_RQ_HW_LEAF))) {
               nir_def *q, *l;
               gen1_rq_scs_query_lane(&b, &q, &l);
               if (state->committed_needs_hit_words) {
                  if (state->cand_in_scs) {
                     nir_def *zero = nir_imm_int(&b, 0);
                     nir_def *prim = (state->committed_cand_fields & GEN1_RQ_CAND_PRIM)
                        ? gen1_rq_cand_prim(&b, cursor, state, &intr->instr)
                        : zero;
                     nir_def *geo = (state->committed_cand_fields & GEN1_RQ_CAND_GEO)
                        ? gen1_rq_cand_geo(&b, cursor, state, &intr->instr)
                        : zero;
                     nir_def *ff = state->committed_needs_front_face
                        ? nir_bcsel(&b,
                             gen1_rq_cand_front_face(&b, cursor, state, &intr->instr),
                             nir_imm_int(&b, 0x80000000), zero)
                        : zero;
                     nir_store_scs_indexed_agx(&b,
                        nir_vec2(&b, nir_ior_imm(&b, prim, 0x40000000),
                                 nir_ior(&b, geo, ff)),
                        q, l, .base = 256, .component = 3);
                  } else {
                     nir_def *p2 = nir_load_deref(&b, candidate[2]);
                     nir_store_scs_indexed_agx(&b, nir_channels(&b, p2, 0x3),
                                               q, l, .base = 256, .component = 3);
                  }
               }
               if (state->hw_fields & GEN1_RQ_HW_UV) {
                  nir_def *uv = state->cand_in_scs
                     ? gen1_rq_cand_uv(&b, cursor, state, &intr->instr)
                     : nir_channels(&b, nir_load_deref(&b, candidate[3]), 0x3);
                  nir_store_scs_indexed_agx(&b, uv, q, l,
                                            .base = 512, .component = 3);
               }
               if (state->hw_fields & GEN1_RQ_HW_LEAF) {
                  nir_def *leaf = state->cand_in_scs
                     ? nir_unpack_64_2x32(&b, gen1_rq_cand_leaf_tag(&b, cursor, state, &intr->instr))
                     : nir_channels(&b, nir_load_deref(&b, candidate[3]), 0xc);
                  nir_store_scs_indexed_agx(&b, leaf, q, l,
                                            .base = 1024, .component = 3);
               }
               if (state->hw_fields & GEN1_RQ_HW_NODE) {
                  if (state->cand_in_scs) {
                     nir_def *at = nir_imul_imm(&b, l, 3);
                     nir_def *half = nir_load_scs_indexed_agx(&b, 3, 16, q, at,
                        .base = 9152, .component = 1);
                     nir_store_scs_indexed_agx(&b, half, q, at,
                        .base = 8960, .component = 1);
                  } else {
                     nir_def *node = nir_pack_64_2x32(&b,
                        nir_channels(&b, nir_load_deref(&b, candidate[0]), 0x3));
                     gen1_rq_store_scs_ptr48(&b, q, l, 8960, node);
                  }
               }
            }
         } else if (state->cand_in_scs) {
            nir_def *zero = nir_imm_int(&b, 0);
            nir_def *node = (state->hw_fields & GEN1_RQ_HW_NODE)
               ? gen1_rq_cand_node(&b) : nir_imm_int64(&b, 0);
            nir_def *prim = (state->committed_cand_fields & GEN1_RQ_CAND_PRIM)
               ? gen1_rq_cand_prim(&b, cursor, state, &intr->instr) : zero;
            nir_def *geo = (state->committed_cand_fields & GEN1_RQ_CAND_GEO)
               ? gen1_rq_cand_geo(&b, cursor, state, &intr->instr) : zero;
            nir_def *ff = state->committed_needs_front_face
               ? nir_bcsel(&b,
                    gen1_rq_cand_front_face(&b, cursor, state, &intr->instr),
                    nir_imm_int(&b, 0x80000000), zero)
               : zero;
            nir_def *uv = (state->hw_fields & GEN1_RQ_HW_UV)
               ? gen1_rq_cand_uv(&b, cursor, state, &intr->instr)
               : nir_imm_ivec2(&b, 0, 0);
            nir_def *leaf = (state->hw_fields & GEN1_RQ_HW_LEAF)
               ? nir_unpack_64_2x32(&b, gen1_rq_cand_leaf_tag(&b, cursor, state, &intr->instr))
               : nir_imm_ivec2(&b, 0, 0);
            nir_store_deref(&b, result[0], nir_vec4(&b,
               nir_unpack_64_2x32_split_x(&b, node),
               nir_unpack_64_2x32_split_y(&b, node), zero, zero), 15);
            nir_store_deref(&b, result[1],
               nir_vec4(&b, zero, zero, cand_t, zero), 15);
            nir_store_deref(&b, result[2], nir_vec4(&b,
               nir_ior_imm(&b, prim, 0x40000000),
               nir_ior(&b, geo, ff), zero, zero), 15);
            nir_store_deref(&b, result[3], nir_vec4(&b,
               nir_channel(&b, uv, 0), nir_channel(&b, uv, 1),
               nir_channel(&b, leaf, 0), nir_channel(&b, leaf, 1)), 15);
         } else {
            for (unsigned i = 0; i < 4; i++)
               nir_store_deref(&b, result[i], nir_load_deref(&b, candidate[i]), 15);
         }
         nir_push_if(&b, nir_test_mask(&b, nir_load_deref(&b, flags), 4));
         nir_store_deref(&b, active, nir_imm_false(&b), 1);
         nir_pop_if(&b, NULL);
         break;
      }
      case nir_intrinsic_rq_terminate:
         nir_store_deref(&b, active, nir_imm_false(&b), 1);
         break;
      case nir_intrinsic_rq_load: {
         const bool is_cand = layout->candidates && !nir_intrinsic_committed(intr);
         if (is_cand && !state->cand_in_scs)
            for (unsigned i = 0; i < 4; i++)
               result[i] = candidate[i];
         switch (nir_intrinsic_ray_query_value(intr)) {
         case nir_ray_query_value_flags:
            value = nir_load_deref(&b, flags);
            break;
         case nir_ray_query_value_tmin:
            value = nir_load_deref(&b, tmin);
            break;
         case nir_ray_query_value_world_ray_origin:
            value = nir_load_deref(&b, origin);
            break;
         case nir_ray_query_value_world_ray_direction:
            value = nir_load_deref(&b, direction);
            break;
         case nir_ray_query_value_intersection_type:
            if (is_cand) {
               value = state->cand_in_scs
                  ? gen1_rq_cand_type(&b, cursor, state, &intr->instr)
                  : nir_iadd_imm(&b, nir_ushr_imm(&b,
                       nir_channel(&b, nir_load_deref(&b, result[2]), 0), 30), -1);
            } else {
               value = state->committed_in_scs
                  ? nir_u2u32(&b, nir_load_deref(&b, committed_type))
                  : nir_ushr_imm(&b,
                       nir_channel(&b, nir_load_deref(&b, result[2]), 0), 30);
            }
            break;
         case nir_ray_query_value_intersection_candidate_aabb_opaque:
            assert(!state->cand_in_scs);
            value = nir_ine_imm(&b, nir_channel(&b, nir_load_deref(&b, result[0]), 2), 0);
            break;
         case nir_ray_query_value_intersection_t:
            if (is_cand) {
               value = state->cand_in_scs
                  ? gen1_rq_cand_t(&b, cursor, state, &intr->instr)
                  : nir_channel(&b, nir_load_deref(&b, result[1]), 2);
            } else if (state->committed_in_scs) {
               value = nir_load_deref(&b, committed_t);
            } else if (state->defer_committed_dist) {
               value = gen1_rq_load_deferred_committed_dist(&b, layout, flags,
                                                            result[1], result[2]);
            } else {
               value = nir_channel(&b, nir_load_deref(&b, result[1]), 2);
            }
            break;
         case nir_ray_query_value_intersection_primitive_index:
            if (is_cand && state->cand_in_scs) {
               value = gen1_rq_cand_prim(&b, cursor, state, &intr->instr);
            } else if (!is_cand && state->committed_in_scs) {
               value = nir_iand_imm(&b,
                  gen1_rq_committed_scs_hit_word(&b, committed_type, state, false),
                  0x3fffffff);
            } else {
               value = nir_iand_imm(
                  &b, nir_channel(&b, nir_load_deref(&b, result[2]), 0), 0x3fffffff);
            }
            break;
         case nir_ray_query_value_intersection_geometry_index:
            if (is_cand && state->cand_in_scs) {
               value = gen1_rq_cand_geo(&b, cursor, state, &intr->instr);
            } else if (!is_cand && state->committed_in_scs) {
               value = nir_iand_imm(&b,
                  gen1_rq_committed_scs_hit_word(&b, committed_type, state, true),
                  0xffffff);
            } else {
               value = nir_iand_imm(
                  &b, nir_channel(&b, nir_load_deref(&b, result[2]), 1), 0xffffff);
            }
            break;
         /* Gen1 agx.is_triangle_front_facing_intersection_result reads
          * the signed second committed-hit word from payload segment7. */
         case nir_ray_query_value_intersection_front_face:
            if (is_cand && state->cand_in_scs) {
               value = gen1_rq_cand_front_face(&b, cursor, state, &intr->instr);
            } else if (!is_cand && state->committed_in_scs) {
               value = nir_ilt_imm(&b,
                  gen1_rq_committed_scs_hit_word(&b, committed_type, state, true), 0);
            } else {
               value = nir_ilt_imm(&b,
                  nir_channel(&b, nir_load_deref(&b, result[2]), 1), 0);
            }
            break;
         case nir_ray_query_value_intersection_triangle_vertex_positions: {
            nir_def *leaf_tag =
               gen1_rq_load_leaf_tag(&b, layout, state, is_cand, cursor,
                                     result, committed_type, &intr->instr);
            value = agx_nir_gen1_load_tri_vertex(&b, leaf_tag,
                                                 nir_intrinsic_column(intr));
            break;
         }
         case nir_ray_query_value_intersection_instance_sbt_index:
         case nir_ray_query_value_intersection_object_ray_direction:
         case nir_ray_query_value_intersection_object_ray_origin:
         case nir_ray_query_value_intersection_object_to_world:
         case nir_ray_query_value_intersection_world_to_object: {
            nir_def *node = gen1_rq_load_node(&b, layout, state, is_cand,
                                              result, committed_type);
            const nir_ray_query_value field = nir_intrinsic_ray_query_value(intr);
            if (field == nir_ray_query_value_intersection_instance_sbt_index) {
               value = nir_iand_imm(&b, nir_load_global_constant(&b, 1, 32,
                  nir_iadd_imm(&b, node, 112), .align_mul = 4), 0xffffff);
            } else if (field == nir_ray_query_value_intersection_object_to_world) {
               nir_def *relative = nir_load_global_constant(&b, 1, 64,
                  nir_iadd_imm(&b, node, 104), .align_mul = 8);
               nir_def *transform = nir_iadd(&b, node, relative);
               value = nir_load_global_constant(&b, 3, 32,
                  nir_iadd_imm(&b, transform, 12 * nir_intrinsic_column(intr)),
                  .align_mul = 4);
            } else if (field == nir_ray_query_value_intersection_world_to_object) {
               value = nir_load_global_constant(&b, 3, 32,
                  nir_iadd_imm(&b, node, 16 + 12 * nir_intrinsic_column(intr)),
                  .align_mul = 4);
            } else {
               /* Native node stores four packed vec3 columns of world-to-
                * object at 16 (16-byte aligned). Load as aligned vec4 chunks
                * (2x vec4 + 1 scalar for direction; 3x vec4 for origin). */
               const bool is_origin =
                  field == nir_ray_query_value_intersection_object_ray_origin;
               nir_def *ray = nir_load_deref(&b, is_origin ? origin : direction);
               nir_def *w0 = nir_load_global_constant(&b, 4, 32,
                  nir_iadd_imm(&b, node, 16), .align_mul = 16);
               nir_def *w1 = nir_load_global_constant(&b, 4, 32,
                  nir_iadd_imm(&b, node, 32), .align_mul = 16);
               nir_def *column[4];
               column[0] = nir_vec3(&b, nir_channel(&b, w0, 0),
                                    nir_channel(&b, w0, 1), nir_channel(&b, w0, 2));
               column[1] = nir_vec3(&b, nir_channel(&b, w0, 3),
                                    nir_channel(&b, w1, 0), nir_channel(&b, w1, 1));
               if (is_origin) {
                  nir_def *w2 = nir_load_global_constant(&b, 4, 32,
                     nir_iadd_imm(&b, node, 48), .align_mul = 16);
                  column[2] = nir_vec3(&b, nir_channel(&b, w1, 2),
                                       nir_channel(&b, w1, 3), nir_channel(&b, w2, 0));
                  column[3] = nir_vec3(&b, nir_channel(&b, w2, 1),
                                       nir_channel(&b, w2, 2), nir_channel(&b, w2, 3));
               } else {
                  nir_def *w2 = nir_load_global_constant(&b, 1, 32,
                     nir_iadd_imm(&b, node, 48), .align_mul = 16);
                  column[2] = nir_vec3(&b, nir_channel(&b, w1, 2),
                                       nir_channel(&b, w1, 3), w2);
                  column[3] = NULL;
               }
               nir_def *component[3];
               for (unsigned r = 0; r < 3; ++r) {
                  component[r] = is_origin ? nir_channel(&b, column[3], r)
                                           : nir_imm_float(&b, 0);
                  for (unsigned c = 0; c < 3; ++c)
                     component[r] = nir_ffma(&b, nir_channel(&b, ray, c),
                        nir_channel(&b, column[c], r), component[r]);
               }
               value = nir_vec3(&b, component[0], component[1], component[2]);
            }
            break;
         }
         case nir_ray_query_value_intersection_instance_id:
         case nir_ray_query_value_intersection_instance_custom_index: {
            const bool is_custom =
               nir_intrinsic_ray_query_value(intr) ==
               nir_ray_query_value_intersection_instance_custom_index;
            nir_def *node = gen1_rq_load_node(&b, layout, state, is_cand,
                                              result, committed_type);
            nir_def *miss = nir_imm_int(&b, 0);
            nir_push_if(&b, nir_ine_imm(&b, node, 0));
            nir_def *loaded = nir_load_global_constant(&b, 1, 32,
               nir_iadd_imm(&b, node, is_custom ? 96 : 100), .align_mul = 4);
            if (is_custom)
               loaded = nir_iand_imm(&b, loaded, 0xffffff);
            nir_pop_if(&b, NULL);
            value = nir_if_phi(&b, loaded, miss);
            break;
         }
         case nir_ray_query_value_intersection_instance_address:
            value = gen1_rq_load_node(&b, layout, state, is_cand,
                                      result, committed_type);
            break;
         case nir_ray_query_value_intersection_barycentrics:
            if (is_cand && state->cand_in_scs) {
               value = gen1_rq_cand_uv(&b, cursor, state, &intr->instr);
            } else if (!is_cand && state->committed_in_scs) {
               value = gen1_rq_committed_scs_uv(&b, committed_type);
            } else if (!is_cand && state->defer_committed_uv) {
               value = gen1_rq_load_deferred_committed_uv(&b, layout, result[2]);
            } else {
               value = nir_channels(&b, nir_load_deref(&b, result[3]), 3);
            }
            break;
         default:
            UNREACHABLE("preflighted Gen1 query load");
         }
         break;
      }
      default:
         UNREACHABLE("preflighted Gen1 query operation");
      }
      if (value)
         nir_def_rewrite_uses(&intr->def, value);
      nir_instr_remove(&intr->instr);
   }
   /* Returns are lowered by now, so every thread reaches the end of the
    * entrypoint, whether or not it launched a ray. */
   if (launched && launches) {
      b.cursor = nir_after_block_before_jump(nir_impl_last_block(impl));
      nir_push_if(&b, nir_load_var(&b, launched));
      gen1_rq_scs_sweep(&b, layout);
      nir_pop_if(&b, NULL);
   }
   util_dynarray_fini(&ops);
   util_dynarray_foreach(&queries, struct gen1_rq_state, state)
      state->query->data.ray_query = false;
   util_dynarray_fini(&queries);
   shader->info.ray_queries = 0;
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, shader, nir_lower_vars_to_ssa);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_copy_prop);
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_undef);
      NIR_PASS(progress, shader, nir_opt_remove_phis);
      bool folded_guards = false;
      NIR_PASS(folded_guards, shader, gen1_rq_fold_redundant_nonzero_guards);
      if (folded_guards) {
         progress = true;
         NIR_PASS(progress, shader, nir_opt_dead_cf);
      }
      NIR_PASS(progress, shader, nir_opt_cse);
      NIR_PASS(progress, shader, agx_nir_reuse_gen1_scs_loads);
      NIR_PASS(progress, shader, nir_opt_dce);
      NIR_PASS(progress, shader, agx_nir_dce_unused_scs_loads);
   } while (progress);
   NIR_PASS(_, shader, nir_remove_dead_variables,
            nir_var_shader_temp | nir_var_function_temp, NULL);
   return true;
unsupported:
#undef GEN1_RQ_UNSUPPORTED
   if (query_map)
      _mesa_hash_table_destroy(query_map, NULL);
   util_dynarray_fini(&ops);
   util_dynarray_fini(&queries);
   return false;
}

bool
agx_nir_lower_gen1_ray_query_late(nir_shader *shader,
                                  const struct agx_gen1_ray_query_layout *layout)
{
   if (!agx_nir_lower_gen1_ray_query(shader, layout))
      return false;

   /* These queries exist on AGX3B only, so scratch takes whole words. */
   if (agx_nir_lower_indexed_temps(shader, true)) {
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, shader, nir_opt_dce);
      NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp,
               NULL);
   }
   return true;
}

struct agx_gen1_ray_candidate
agx_nir_gen1_load_candidate(nir_builder *b, nir_def *query,
                           nir_def *lane, nir_def *index)
{
   /* The native G17P compiler uses byte offsets in selector0, with the
    * query in slot A and lane/cursor offset in slot B. */
   nir_def *offset = nir_iadd(b, nir_imul_imm(b, lane, 200),
                                nir_imul_imm(b, index, 20));
   nir_def *quad = nir_load_scs_indexed_agx(b, 4, 32, offset, query,
      .base=1920, .component=0);
   return (struct agx_gen1_ray_candidate){
      .compressed_address = nir_iand_imm(b,
         nir_pack_64_2x32(b, nir_channels(b, quad, 0x3)),
         UINT64_C(0xffffffffffff)),
      .flags = nir_ushr_imm(b, nir_channel(b, quad, 1), 16),
      .barycentrics = nir_channels(b, quad, 0xc),
      .distance = nir_load_scs_indexed_agx(b, 1, 32, offset, query,
         .base=1936, .component=0),
   };
}

nir_def *
agx_nir_gen1_candidate_instance_pointer(nir_builder *b, nir_def *query,
                                        nir_def *lane)
{
   return gen1_rq_load_scs_ptr48(b, query, lane, 9152);
}

nir_def *
agx_nir_gen1_refill_candidate_queue(nir_builder *b, nir_def *query,
                                   nir_def *lane, nir_def *id,
                                   nir_def *best_distance)
{
   nir_def *control = nir_load_scs_indexed_agx(b, 1, 32, query, lane,
      .base = 1792, .component = 2);
   return gen1_rq_refill_with_control(b, query, lane, id, best_distance, control,
                                      true, 118u, 128u);
}
