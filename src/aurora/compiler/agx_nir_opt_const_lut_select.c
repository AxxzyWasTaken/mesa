/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/macros.h"

/*
 * Compact single-index constant-LUT decision trees (both single-block bcsel /
 * b2f / b2i trees and structured if/else->phi trees lowered from small
 * read-only constant tables) into branchless bit-plane lookups.
 *
 * For a tree mapping an integer index `idx` to P <= 8 distinct constant bit
 * patterns over a domain of size N <= 64 (either an affine function of a
 * provably bounded base in [0, N-1], or an exact clamped span [lo, hi] where
 * the tree is constant outside [lo, hi]):
 *
 *   - Emit ceil(log2(P)) bit-planes tested against `1 << s` (using 16-bit
 *     masks when N <= 16 to halve GPR and uniform pressure, 32-bit for
 *     16 < N <= 32, and two 32-bit words when 32 < N <= 64) and a P-1 bcsel
 *     mux over the palette.
 *   - Exploit don't-care entries on non-power-of-two palettes (e.g. P = 3)
 *     and bit-plane polarity inversion to replace bitmasks with single-bit
 *     index tests `(s & (1 << b))` or 8-bit inline immediates (`<= 0xff`)
 *     whenever possible.
 *   - For affine bounded indices (e.g. `3 * (x & 15) + c` or `9 * face + c`),
 *     evaluate the tree directly on the small base index, eliminating both
 *     the affine stride arithmetic and clamping, and letting CSE share
 *     `1 << base` across sibling lookups.
 *   - All leaf values are represented as exact raw bit patterns (preserving
 *     IEEE-754 -0.0 and NaN payloads through unary fneg/fabs wrappers).
 */

#define MAX_LUT_ENTRIES  64u
#define MAX_LUT_PALETTE  8u
#define MAX_TREE_NODES   384u
#define MAX_TREE_DEPTH   28u
#define MAX_CLAMP_SPAN   512u

enum lut_cmp_kind {
   LUT_CMP_SLT,
   LUT_CMP_SGE,
   LUT_CMP_ULT,
   LUT_CMP_UGE,
   LUT_CMP_EQ,
   LUT_CMP_NE,
};

enum lut_node_kind {
   LUT_NODE_CONST,
   LUT_NODE_CMP,
   LUT_NODE_UNARY,
   LUT_NODE_BOOL_NOT,
   LUT_NODE_BOOL_BINOP,
   LUT_NODE_B2X,
   LUT_NODE_SELECT,
};

struct lut_node {
   enum lut_node_kind kind;
   union {
      uint64_t const_val;
      struct {
         enum lut_cmp_kind cmp;
         uint64_t imm;
      } cmp;
      struct {
         nir_op op;
         int child;
      } unary;
      struct {
         nir_op op;
         int a;
         int b;
      } binop;
      struct {
         uint64_t true_val;
         int child;
      } b2x;
      struct {
         int cond;
         int then_node;
         int else_node;
      } sel;
   };
};

struct lut_memo_entry {
   nir_scalar key;
   int node_id;
   unsigned tree_uses;
   bool counts_as_op;
};

struct lut_tree {
   nir_scalar idx;
   unsigned idx_bits;
   unsigned dst_bits;
   bool has_signed;
   bool has_unsigned;
   unsigned num_nodes;
   unsigned num_ifs;
   unsigned num_pure_ifs;
   unsigned num_bcsels;
   unsigned num_b2x;
   struct lut_node nodes[MAX_TREE_NODES];

   unsigned num_memo;
   struct lut_memo_entry memo[MAX_TREE_NODES];
};

static inline uint64_t
bit_mask_u64(unsigned bits)
{
   return bits >= 64 ? UINT64_MAX : ((UINT64_C(1) << bits) - 1u);
}

static inline int64_t
sign_extend_u64(uint64_t v, unsigned bits)
{
   v &= bit_mask_u64(bits);
   if (bits < 64 && (v & (UINT64_C(1) << (bits - 1))))
      v |= ~bit_mask_u64(bits);
   return (int64_t)v;
}

static bool
cf_list_is_pure_alu(const struct exec_list *list, unsigned depth)
{
   if (depth > 8)
      return false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            switch (instr->type) {
            case nir_instr_type_alu:
            case nir_instr_type_load_const:
            case nir_instr_type_undef:
            case nir_instr_type_phi:
               break;
            default:
               return false;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_is_pure_alu(&nif->then_list, depth + 1) ||
             !cf_list_is_pure_alu(&nif->else_list, depth + 1))
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

static bool
is_sole_live_phi(nir_block *blk, nir_phi_instr *target)
{
   nir_foreach_phi(phi, blk) {
      if (phi != target && !list_is_empty(&phi->def.uses))
         return false;
   }
   return true;
}

static int
lookup_memo(struct lut_tree *tree, nir_scalar key)
{
   for (unsigned i = 0; i < tree->num_memo; i++) {
      if (nir_scalar_equal(tree->memo[i].key, key)) {
         tree->memo[i].tree_uses++;
         return tree->memo[i].node_id;
      }
   }
   return -1;
}

static void
insert_memo(struct lut_tree *tree, nir_scalar key, int node_id,
            bool counts_as_op)
{
   if (tree->num_memo < ARRAY_SIZE(tree->memo)) {
      tree->memo[tree->num_memo++] = (struct lut_memo_entry){
         .key = key,
         .node_id = node_id,
         .tree_uses = 1,
         .counts_as_op = counts_as_op,
      };
   }
}

static int
collect_bool_node(nir_scalar val, struct lut_tree *tree, unsigned depth)
{
   if (depth > MAX_TREE_DEPTH || tree->num_nodes >= MAX_TREE_NODES)
      return -1;

   if (val.def->bit_size != 1)
      return -1;

   if (nir_scalar_is_const(val)) {
      int id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_CONST,
         .const_val = nir_scalar_as_uint(val) & 1u,
      };
      return id;
   }

   int cached = lookup_memo(tree, val);
   if (cached >= 0)
      return cached;

   nir_instr *instr = nir_def_instr(val.def);
   int id = -1;
   bool counts_as_op = false;

   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.num_components != 1)
         return -1;

      nir_block *blk = instr->block;
      nir_cf_node *prev = nir_cf_node_prev(&blk->cf_node);
      if (!prev || prev->type != nir_cf_node_if)
         return -1;

      nir_if *nif = nir_cf_node_as_if(prev);
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
         return -1;

      nir_def *then_def = NULL;
      nir_def *else_def = NULL;
      unsigned nsrcs = 0;
      nir_foreach_phi_src(src, phi) {
         nsrcs++;
         if (src->pred == then_last)
            then_def = src->src.ssa;
         else if (src->pred == else_last)
            else_def = src->src.ssa;
         else
            return -1;
      }
      if (nsrcs != 2 || !then_def || !else_def)
         return -1;

      int c_node =
         collect_bool_node(nir_get_scalar(nif->condition.ssa, 0), tree,
                           depth + 1);
      if (c_node < 0)
         return -1;
      int t_node = collect_bool_node(nir_get_scalar(then_def, 0), tree, depth + 1);
      if (t_node < 0)
         return -1;
      int e_node = collect_bool_node(nir_get_scalar(else_def, 0), tree, depth + 1);
      if (e_node < 0 || tree->num_nodes >= MAX_TREE_NODES)
         return -1;

      tree->num_ifs++;
      if (is_sole_live_phi(blk, phi) &&
          cf_list_is_pure_alu(&nif->then_list, 0) &&
          cf_list_is_pure_alu(&nif->else_list, 0))
         tree->num_pure_ifs++;

      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_SELECT,
         .sel = { .cond = c_node, .then_node = t_node, .else_node = e_node },
      };
      counts_as_op = true;
      if (depth > 0)
         insert_memo(tree, val, id, counts_as_op);
      return id;
   }

   if (instr->type != nir_instr_type_alu)
      return -1;

   nir_alu_instr *alu = nir_instr_as_alu(instr);

   switch (alu->op) {
   case nir_op_mov:
      return collect_bool_node(nir_scalar_chase_alu_src(val, 0), tree, depth + 1);

   case nir_op_inot: {
      int child =
         collect_bool_node(nir_scalar_chase_alu_src(val, 0), tree, depth + 1);
      if (child < 0 || tree->num_nodes >= MAX_TREE_NODES)
         return -1;
      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_BOOL_NOT,
         .unary = { .op = nir_op_inot, .child = child },
      };
      counts_as_op = false;
      break;
   }

   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor: {
      int a =
         collect_bool_node(nir_scalar_chase_alu_src(val, 0), tree, depth + 1);
      if (a < 0)
         return -1;
      int b =
         collect_bool_node(nir_scalar_chase_alu_src(val, 1), tree, depth + 1);
      if (b < 0 || tree->num_nodes >= MAX_TREE_NODES)
         return -1;
      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_BOOL_BINOP,
         .binop = { .op = alu->op, .a = a, .b = b },
      };
      /* Boolean logic ops do not fuse into icmpsel on AGX. */
      counts_as_op = true;
      break;
   }

   case nir_op_bcsel: {
      int c =
         collect_bool_node(nir_scalar_chase_alu_src(val, 0), tree, depth + 1);
      if (c < 0)
         return -1;
      int t =
         collect_bool_node(nir_scalar_chase_alu_src(val, 1), tree, depth + 1);
      if (t < 0)
         return -1;
      int e =
         collect_bool_node(nir_scalar_chase_alu_src(val, 2), tree, depth + 1);
      if (e < 0 || tree->num_nodes >= MAX_TREE_NODES)
         return -1;
      tree->num_bcsels++;
      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_SELECT,
         .sel = { .cond = c, .then_node = t, .else_node = e },
      };
      counts_as_op = true;
      break;
   }

   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine: {
      enum lut_cmp_kind kind;
      switch (alu->op) {
      case nir_op_ilt: kind = LUT_CMP_SLT; break;
      case nir_op_ige: kind = LUT_CMP_SGE; break;
      case nir_op_ult: kind = LUT_CMP_ULT; break;
      case nir_op_uge: kind = LUT_CMP_UGE; break;
      case nir_op_ieq: kind = LUT_CMP_EQ;  break;
      case nir_op_ine: kind = LUT_CMP_NE;  break;
      default:
         UNREACHABLE("invalid cmp");
      }

      nir_scalar s0 = nir_scalar_chase_alu_src(val, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(val, 1);
      bool c0 = nir_scalar_is_const(s0);
      bool c1 = nir_scalar_is_const(s1);
      if (c0 == c1)
         return -1;

      nir_scalar idx_cand = c1 ? s0 : s1;
      nir_scalar imm_sc = c1 ? s1 : s0;
      bool swapped_cmp = c0;

      unsigned bits = idx_cand.def->bit_size;
      if (bits != 8 && bits != 16 && bits != 32)
         return -1;

      uint64_t mask = bit_mask_u64(bits);
      uint64_t imm = nir_scalar_as_uint(imm_sc) & mask;

      if (swapped_cmp) {
         /* Canonicalize `imm OP idx` to `idx OP' imm'`. */
         switch (kind) {
         case LUT_CMP_SLT: {
            int64_t s = sign_extend_u64(imm, bits);
            int64_t smax = (INT64_C(1) << (bits - 1)) - 1;
            if (s == smax)
               return -1;
            kind = LUT_CMP_SGE;
            imm = (uint64_t)(s + 1) & mask;
            break;
         }
         case LUT_CMP_SGE: {
            int64_t s = sign_extend_u64(imm, bits);
            int64_t smax = (INT64_C(1) << (bits - 1)) - 1;
            if (s == smax)
               return -1;
            kind = LUT_CMP_SLT;
            imm = (uint64_t)(s + 1) & mask;
            break;
         }
         case LUT_CMP_ULT:
            if (imm == mask)
               return -1;
            kind = LUT_CMP_UGE;
            imm = (imm + 1u) & mask;
            break;
         case LUT_CMP_UGE:
            if (imm == mask)
               return -1;
            kind = LUT_CMP_ULT;
            imm = (imm + 1u) & mask;
            break;
         case LUT_CMP_EQ:
         case LUT_CMP_NE:
            break;
         }
      }

      if (tree->idx.def == NULL) {
         tree->idx = idx_cand;
         tree->idx_bits = bits;
      } else if (!nir_scalar_equal(tree->idx, idx_cand)) {
         return -1;
      }

      if (kind == LUT_CMP_SLT || kind == LUT_CMP_SGE)
         tree->has_signed = true;
      else if (kind == LUT_CMP_ULT || kind == LUT_CMP_UGE)
         tree->has_unsigned = true;

      if (tree->has_signed && tree->has_unsigned)
         return -1;

      if (tree->num_nodes >= MAX_TREE_NODES)
         return -1;

      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_CMP,
         .cmp = { .cmp = kind, .imm = imm },
      };
      /* Integer compares against small constants fuse into AGX icmpsel. */
      counts_as_op = false;
      break;
   }

   default:
      return -1;
   }

   if (depth > 0)
      insert_memo(tree, val, id, counts_as_op);
   return id;
}

static int
collect_lut_node(nir_scalar val, struct lut_tree *tree, unsigned depth)
{
   if (depth > MAX_TREE_DEPTH || tree->num_nodes >= MAX_TREE_NODES)
      return -1;

   if (val.def->bit_size != tree->dst_bits)
      return -1;

   if (nir_scalar_is_const(val)) {
      int id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_CONST,
         .const_val = nir_scalar_as_uint(val) & bit_mask_u64(tree->dst_bits),
      };
      return id;
   }

   int cached = lookup_memo(tree, val);
   if (cached >= 0)
      return cached;

   nir_instr *instr = nir_def_instr(val.def);
   int id = -1;
   bool counts_as_op = true;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      switch (alu->op) {
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_ineg:
      case nir_op_inot: {
         if ((alu->op == nir_op_fneg || alu->op == nir_op_fabs) &&
             tree->dst_bits != 16 && tree->dst_bits != 32)
            return -1;

         nir_scalar inner = nir_scalar_chase_alu_src(val, 0);
         int child = collect_lut_node(inner, tree, depth + 1);
         if (child < 0 || tree->num_nodes >= MAX_TREE_NODES)
            return -1;

         id = (int)tree->num_nodes++;
         tree->nodes[id] = (struct lut_node){
            .kind = LUT_NODE_UNARY,
            .unary = { .op = alu->op, .child = child },
         };
         counts_as_op = (alu->op != nir_op_mov);
         break;
      }

      case nir_op_b2f32:
      case nir_op_b2f16:
      case nir_op_b2i32:
      case nir_op_b2i16:
      case nir_op_b2i8: {
         uint64_t true_val = 1u;
         if (alu->op == nir_op_b2f32)
            true_val = 0x3f800000u;
         else if (alu->op == nir_op_b2f16)
            true_val = 0x3c00u;

         nir_scalar cond_sc = nir_scalar_chase_alu_src(val, 0);
         int c_node = collect_bool_node(cond_sc, tree, depth + 1);
         if (c_node < 0 || tree->num_nodes >= MAX_TREE_NODES)
            return -1;

         tree->num_b2x++;
         id = (int)tree->num_nodes++;
         tree->nodes[id] = (struct lut_node){
            .kind = LUT_NODE_B2X,
            .b2x = { .true_val = true_val, .child = c_node },
         };
         counts_as_op = true;
         break;
      }

      case nir_op_bcsel: {
         nir_scalar cond_sc = nir_scalar_chase_alu_src(val, 0);
         int c_node = collect_bool_node(cond_sc, tree, depth + 1);
         if (c_node < 0)
            return -1;

         nir_scalar then_sc = nir_scalar_chase_alu_src(val, 1);
         nir_scalar else_sc = nir_scalar_chase_alu_src(val, 2);
         int t_node = collect_lut_node(then_sc, tree, depth + 1);
         if (t_node < 0)
            return -1;
         int e_node = collect_lut_node(else_sc, tree, depth + 1);
         if (e_node < 0 || tree->num_nodes >= MAX_TREE_NODES)
            return -1;

         tree->num_bcsels++;
         id = (int)tree->num_nodes++;
         tree->nodes[id] = (struct lut_node){
            .kind = LUT_NODE_SELECT,
            .sel = {
               .cond = c_node,
               .then_node = t_node,
               .else_node = e_node,
            },
         };
         counts_as_op = true;
         break;
      }

      default:
         return -1;
      }
   } else if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.num_components != 1)
         return -1;

      nir_block *blk = instr->block;
      nir_cf_node *prev = nir_cf_node_prev(&blk->cf_node);
      if (!prev || prev->type != nir_cf_node_if)
         return -1;

      nir_if *nif = nir_cf_node_as_if(prev);
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
         return -1;

      nir_def *then_def = NULL;
      nir_def *else_def = NULL;
      unsigned nsrcs = 0;
      nir_foreach_phi_src(src, phi) {
         nsrcs++;
         if (src->pred == then_last)
            then_def = src->src.ssa;
         else if (src->pred == else_last)
            else_def = src->src.ssa;
         else
            return -1;
      }
      if (nsrcs != 2 || !then_def || !else_def)
         return -1;

      int c_node =
         collect_bool_node(nir_get_scalar(nif->condition.ssa, 0), tree,
                           depth + 1);
      if (c_node < 0)
         return -1;

      int t_node = collect_lut_node(nir_get_scalar(then_def, 0), tree, depth + 1);
      if (t_node < 0)
         return -1;
      int e_node = collect_lut_node(nir_get_scalar(else_def, 0), tree, depth + 1);
      if (e_node < 0 || tree->num_nodes >= MAX_TREE_NODES)
         return -1;

      tree->num_ifs++;
      if (is_sole_live_phi(blk, phi) &&
          cf_list_is_pure_alu(&nif->then_list, 0) &&
          cf_list_is_pure_alu(&nif->else_list, 0))
         tree->num_pure_ifs++;

      id = (int)tree->num_nodes++;
      tree->nodes[id] = (struct lut_node){
         .kind = LUT_NODE_SELECT,
         .sel = {
            .cond = c_node,
            .then_node = t_node,
            .else_node = e_node,
         },
      };
      counts_as_op = true;
   } else {
      return -1;
   }

   if (depth > 0)
      insert_memo(tree, val, id, counts_as_op);

   return id;
}

static uint64_t
eval_one_node(const struct lut_tree *tree, const uint64_t *vals, int node_id,
              uint64_t x_raw)
{
   const struct lut_node *n = &tree->nodes[node_id];
   switch (n->kind) {
   case LUT_NODE_CONST:
      return n->const_val;

   case LUT_NODE_CMP: {
      uint64_t x = x_raw & bit_mask_u64(tree->idx_bits);
      switch (n->cmp.cmp) {
      case LUT_CMP_SLT:
         return sign_extend_u64(x, tree->idx_bits) <
                sign_extend_u64(n->cmp.imm, tree->idx_bits);
      case LUT_CMP_SGE:
         return sign_extend_u64(x, tree->idx_bits) >=
                sign_extend_u64(n->cmp.imm, tree->idx_bits);
      case LUT_CMP_ULT:
         return x < n->cmp.imm;
      case LUT_CMP_UGE:
         return x >= n->cmp.imm;
      case LUT_CMP_EQ:
         return x == n->cmp.imm;
      case LUT_CMP_NE:
         return x != n->cmp.imm;
      }
      UNREACHABLE("invalid lut_cmp_kind");
   }

   case LUT_NODE_UNARY: {
      assert(n->unary.child >= 0 && n->unary.child < node_id);
      uint64_t v = vals[n->unary.child];
      uint64_t mask = bit_mask_u64(tree->dst_bits);
      switch (n->unary.op) {
      case nir_op_mov:
         return v;
      case nir_op_fneg:
         return (v ^ (UINT64_C(1) << (tree->dst_bits - 1))) & mask;
      case nir_op_fabs:
         return (v & ~(UINT64_C(1) << (tree->dst_bits - 1))) & mask;
      case nir_op_ineg:
         return (UINT64_C(0) - v) & mask;
      case nir_op_inot:
         return (~v) & mask;
      default:
         UNREACHABLE("invalid lut unary op");
      }
   }

   case LUT_NODE_BOOL_NOT:
      assert(n->unary.child >= 0 && n->unary.child < node_id);
      return (vals[n->unary.child] & 1u) ^ 1u;

   case LUT_NODE_BOOL_BINOP: {
      assert(n->binop.a >= 0 && n->binop.a < node_id);
      assert(n->binop.b >= 0 && n->binop.b < node_id);
      uint64_t a = vals[n->binop.a] & 1u;
      uint64_t b = vals[n->binop.b] & 1u;
      switch (n->binop.op) {
      case nir_op_iand: return a & b;
      case nir_op_ior:  return a | b;
      case nir_op_ixor: return a ^ b;
      default:
         UNREACHABLE("invalid lut bool binop");
      }
   }

   case LUT_NODE_B2X: {
      assert(n->b2x.child >= 0 && n->b2x.child < node_id);
      uint64_t c = vals[n->b2x.child] & 1u;
      return c ? n->b2x.true_val : 0u;
   }

   case LUT_NODE_SELECT: {
      assert(n->sel.cond >= 0 && n->sel.cond < node_id);
      assert(n->sel.then_node >= 0 && n->sel.then_node < node_id);
      assert(n->sel.else_node >= 0 && n->sel.else_node < node_id);
      uint64_t c = vals[n->sel.cond] & 1u;
      return vals[c ? n->sel.then_node : n->sel.else_node];
   }
   }
   UNREACHABLE("invalid lut_node_kind");
}

static uint64_t
eval_lut_node(const struct lut_tree *tree, int node_id, uint64_t x_raw)
{
   assert(node_id >= 0 && (unsigned)node_id < tree->num_nodes);
   uint64_t vals[MAX_TREE_NODES];

   for (int i = 0; i <= node_id; i++)
      vals[i] = eval_one_node(tree, vals, i, x_raw);

   return vals[node_id];
}

/* Prove `s` is an integer strictly within [0, *max_out] with *max_out < 64. */
static bool
prove_uint_range(nir_scalar s, uint32_t *max_out, unsigned depth)
{
   if (depth > 8)
      return false;

   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v >= MAX_LUT_ENTRIES)
         return false;
      *max_out = (uint32_t)v;
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_subgroup_invocation) {
         nir_shader *sh =
            nir_cf_node_get_function(&instr->block->cf_node)->function->shader;
         unsigned sg = sh->info.max_subgroup_size;
         if (sg > 0 && sg <= MAX_LUT_ENTRIES) {
            *max_out = sg - 1u;
            return true;
         }
      }
      return false;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_u2u32:
   case nir_op_u2u16:
   case nir_op_i2i32:
   case nir_op_i2i16: {
      uint32_t inner_max = 0;
      nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
      if (!prove_uint_range(inner, &inner_max, depth + 1))
         return false;
      if (inner.def->bit_size < 8)
         return false;
      *max_out = inner_max;
      return true;
   }

   case nir_op_iand: {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c)) {
            uint64_t mask = nir_scalar_as_uint(c);
            if (mask < MAX_LUT_ENTRIES) {
               *max_out = (uint32_t)mask;
               return true;
            }
         }
      }
      return false;
   }

   case nir_op_umin: {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c)) {
            uint64_t hi = nir_scalar_as_uint(c);
            if (hi < MAX_LUT_ENTRIES) {
               *max_out = (uint32_t)hi;
               return true;
            }
         }
      }
      return false;
   }

   case nir_op_umod: {
      nir_scalar c = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(c)) {
         uint64_t m = nir_scalar_as_uint(c);
         if (m > 0 && m <= MAX_LUT_ENTRIES) {
            *max_out = (uint32_t)(m - 1u);
            return true;
         }
      }
      return false;
   }

   case nir_op_ubitfield_extract: {
      nir_scalar bits_sc = nir_scalar_chase_alu_src(s, 2);
      if (nir_scalar_is_const(bits_sc)) {
         uint64_t w = nir_scalar_as_uint(bits_sc);
         if (w > 0 && w <= 6) {
            *max_out = (1u << w) - 1u;
            return true;
         }
      }
      return false;
   }

   case nir_op_ushr: {
      nir_scalar sh_sc = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh_sc)) {
         unsigned bits = s.def->bit_size;
         uint64_t sh = nir_scalar_as_uint(sh_sc) & (bits - 1u);
         if (bits > sh && bits - sh <= 6) {
            *max_out = (1u << (bits - sh)) - 1u;
            return true;
         }
      }
      return false;
   }

   case nir_op_bcsel: {
      uint32_t m1 = 0, m2 = 0;
      if (!prove_uint_range(nir_scalar_chase_alu_src(s, 1), &m1, depth + 1))
         return false;
      if (!prove_uint_range(nir_scalar_chase_alu_src(s, 2), &m2, depth + 1))
         return false;
      *max_out = MAX2(m1, m2);
      return true;
   }

   case nir_op_imin:
   case nir_op_imax: {
      bool saw_lo = false, saw_hi = false;
      int64_t lo = 0, hi = 0;
      nir_scalar cur = s;
      for (unsigned k = 0; k < 2; k++) {
         if (nir_scalar_is_const(cur))
            break;
         nir_instr *ci = nir_def_instr(cur.def);
         if (ci->type != nir_instr_type_alu)
            break;
         nir_alu_instr *ca = nir_instr_as_alu(ci);
         if (ca->op != nir_op_imin && ca->op != nir_op_imax)
            break;
         nir_scalar a0 = nir_scalar_chase_alu_src(cur, 0);
         nir_scalar a1 = nir_scalar_chase_alu_src(cur, 1);
         if (nir_scalar_is_const(a0) == nir_scalar_is_const(a1))
            break;
         nir_scalar cs = nir_scalar_is_const(a0) ? a0 : a1;
         nir_scalar vs = nir_scalar_is_const(a0) ? a1 : a0;
         int64_t cv = sign_extend_u64(nir_scalar_as_uint(cs), cur.def->bit_size);
         if (ca->op == nir_op_imax) {
            saw_lo = true;
            lo = cv;
         } else {
            saw_hi = true;
            hi = cv;
         }
         cur = vs;
      }
      if (saw_lo && saw_hi && lo >= 0 && hi >= lo &&
          hi < (int64_t)MAX_LUT_ENTRIES) {
         *max_out = (uint32_t)hi;
         return true;
      }
      return false;
   }

   default:
      return false;
   }
}

/* Peel one affine step `cur == step_mul * next + step_add` (mod 2^bits). */
static bool
peel_affine_step(nir_scalar cur, unsigned bits, nir_scalar *next_out,
                 uint64_t *step_mul_out, uint64_t *step_add_out)
{
   if (nir_scalar_is_const(cur) || cur.def->bit_size != bits)
      return false;

   nir_instr *instr = nir_def_instr(cur.def);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   uint64_t mask = bit_mask_u64(bits);

   switch (alu->op) {
   case nir_op_mov:
      *next_out = nir_scalar_chase_alu_src(cur, 0);
      *step_mul_out = 1;
      *step_add_out = 0;
      return true;

   case nir_op_iadd: {
      nir_scalar s0 = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
      if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
         *next_out = s1;
         *step_mul_out = 1;
         *step_add_out = nir_scalar_as_uint(s0) & mask;
         return true;
      }
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         *next_out = s0;
         *step_mul_out = 1;
         *step_add_out = nir_scalar_as_uint(s1) & mask;
         return true;
      }
      if (nir_scalar_equal(s0, s1)) {
         *next_out = s0;
         *step_mul_out = 2;
         *step_add_out = 0;
         return true;
      }
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar a = i == 0 ? s0 : s1;
         nir_scalar b = i == 0 ? s1 : s0;
         if (!nir_scalar_is_const(b) &&
             nir_def_instr(b.def)->type == nir_instr_type_alu &&
             nir_instr_as_alu(nir_def_instr(b.def))->op == nir_op_ishl) {
            nir_scalar x = nir_scalar_chase_alu_src(b, 0);
            nir_scalar sh = nir_scalar_chase_alu_src(b, 1);
            if (nir_scalar_equal(a, x) && nir_scalar_is_const(sh)) {
               unsigned shift = (unsigned)(nir_scalar_as_uint(sh) & (bits - 1u));
               *next_out = a;
               *step_mul_out = (1u + (UINT64_C(1) << shift)) & mask;
               *step_add_out = 0;
               return true;
            }
         }
      }
      return false;
   }

   case nir_op_isub: {
      nir_scalar s0 = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         *next_out = s0;
         *step_mul_out = 1;
         *step_add_out = (UINT64_C(0) - nir_scalar_as_uint(s1)) & mask;
         return true;
      }
      if (!nir_scalar_is_const(s0) &&
          nir_def_instr(s0.def)->type == nir_instr_type_alu &&
          nir_instr_as_alu(nir_def_instr(s0.def))->op == nir_op_ishl) {
         nir_scalar x = nir_scalar_chase_alu_src(s0, 0);
         nir_scalar sh = nir_scalar_chase_alu_src(s0, 1);
         if (nir_scalar_equal(x, s1) && nir_scalar_is_const(sh)) {
            unsigned shift = (unsigned)(nir_scalar_as_uint(sh) & (bits - 1u));
            *next_out = s1;
            *step_mul_out = ((UINT64_C(1) << shift) - 1u) & mask;
            *step_add_out = 0;
            return true;
         }
      }
      return false;
   }

   case nir_op_imul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
      if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
         *next_out = s1;
         *step_mul_out = nir_scalar_as_uint(s0) & mask;
         *step_add_out = 0;
         return true;
      }
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         *next_out = s0;
         *step_mul_out = nir_scalar_as_uint(s1) & mask;
         *step_add_out = 0;
         return true;
      }
      return false;
   }

   case nir_op_ishl: {
      nir_scalar s0 = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         unsigned shift = (unsigned)(nir_scalar_as_uint(s1) & (bits - 1u));
         *next_out = s0;
         *step_mul_out = (UINT64_C(1) << shift) & mask;
         *step_add_out = 0;
         return true;
      }
      return false;
   }

   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(cur, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(cur, 2);
      nir_scalar s3 = nir_scalar_chase_alu_src(cur, 3);
      if (!nir_scalar_is_const(s3))
         return false;
      unsigned shift = (unsigned)(nir_scalar_as_uint(s3) & (bits - 1u));
      uint64_t sh_scale = (UINT64_C(1) << shift) & mask;
      bool sub = (alu->op == nir_op_imsubshl_agx);

      bool c0 = nir_scalar_is_const(s0);
      bool c1 = nir_scalar_is_const(s1);
      bool c2 = nir_scalar_is_const(s2);

      if (c0 && c1 && !c2) {
         uint64_t prod = (nir_scalar_as_uint(s0) * nir_scalar_as_uint(s1)) & mask;
         *next_out = s2;
         *step_mul_out = sub ? (UINT64_C(0) - sh_scale) & mask : sh_scale;
         *step_add_out = prod;
         return true;
      }
      if ((c0 != c1) && c2) {
         nir_scalar x = c0 ? s1 : s0;
         uint64_t m = nir_scalar_as_uint(c0 ? s0 : s1) & mask;
         uint64_t add = (nir_scalar_as_uint(s2) * sh_scale) & mask;
         *next_out = x;
         *step_mul_out = m;
         *step_add_out = sub ? (UINT64_C(0) - add) & mask : add;
         return true;
      }
      if ((c0 != c1) && !c2) {
         nir_scalar x = c0 ? s1 : s0;
         uint64_t m = nir_scalar_as_uint(c0 ? s0 : s1) & mask;
         if (nir_scalar_equal(x, s2)) {
            *next_out = x;
            *step_mul_out = sub ? ((m - sh_scale) & mask)
                                : ((m + sh_scale) & mask);
            *step_add_out = 0;
            return true;
         }
      }
      return false;
   }

   default:
      return false;
   }
}

static bool
find_bounded_affine_base(nir_scalar idx, unsigned idx_bits,
                         nir_block *root_block, nir_scalar *base_out,
                         uint64_t *stride_out, uint64_t *offset_out,
                         uint32_t *max_out)
{
   uint64_t mask = bit_mask_u64(idx_bits);
   uint64_t mul = 1;
   uint64_t add = 0;
   nir_scalar cur = idx;

   bool found = false;
   uint32_t best_max = MAX_LUT_ENTRIES;

   for (unsigned step = 0; step <= 6; step++) {
      uint32_t cur_max = 0;
      if (prove_uint_range(cur, &cur_max, 0) &&
          nir_block_dominates(nir_def_block(cur.def), root_block) &&
          cur_max < best_max) {
         found = true;
         best_max = cur_max;
         *base_out = cur;
         *stride_out = mul;
         *offset_out = add;
         *max_out = cur_max;
      }

      nir_scalar next;
      uint64_t sm = 0, sa = 0;
      if (!peel_affine_step(cur, idx_bits, &next, &sm, &sa))
         break;

      add = (add + ((mul * sa) & mask)) & mask;
      mul = (mul * sm) & mask;
      cur = next;
   }

   return found;
}

static bool
compute_unbounded_domain(const struct lut_tree *tree, int root_id,
                         bool *is_signed_out, int64_t *lo_out,
                         int64_t *hi_out)
{
   bool is_signed = tree->has_signed;
   *is_signed_out = is_signed;

   if (is_signed) {
      int64_t min_v = -(INT64_C(1) << (tree->idx_bits - 1));
      int64_t max_v = (INT64_C(1) << (tree->idx_bits - 1)) - 1;
      bool any = false;
      int64_t lo = 0, hi = 0;

      for (unsigned i = 0; i < tree->num_nodes; i++) {
         const struct lut_node *n = &tree->nodes[i];
         if (n->kind != LUT_NODE_CMP)
            continue;
         int64_t c = sign_extend_u64(n->cmp.imm, tree->idx_bits);
         int64_t c_lo, c_hi;
         if (n->cmp.cmp == LUT_CMP_EQ || n->cmp.cmp == LUT_CMP_NE) {
            if (c == min_v || c == max_v)
               return false;
            c_lo = c - 1;
            c_hi = c + 1;
         } else {
            if (c == min_v)
               return false;
            c_lo = c - 1;
            c_hi = c;
         }
         if (!any) {
            lo = c_lo;
            hi = c_hi;
            any = true;
         } else {
            lo = MIN2(lo, c_lo);
            hi = MAX2(hi, c_hi);
         }
      }

      if (!any || hi < lo || (uint64_t)(hi - lo) >= MAX_CLAMP_SPAN)
         return false;

      uint64_t mask = bit_mask_u64(tree->idx_bits);
      while (lo < hi &&
             eval_lut_node(tree, root_id, (uint64_t)lo & mask) ==
             eval_lut_node(tree, root_id, (uint64_t)(lo + 1) & mask)) {
         lo++;
      }
      while (hi > lo &&
             eval_lut_node(tree, root_id, (uint64_t)hi & mask) ==
             eval_lut_node(tree, root_id, (uint64_t)(hi - 1) & mask)) {
         hi--;
      }

      uint64_t span = (uint64_t)(hi - lo) + 1u;
      if (span > MAX_LUT_ENTRIES)
         return false;

      /* Keep the smallest bit-plane width bucket (<=16, <=32, <=64) when
       * extending lo down to 0 to save an offset subtraction. */
      if (lo > 0 && ((hi < 16) ||
                     (span > 16 && hi < 32) ||
                     (span > 32 && hi < 64)))
         lo = 0;

      *lo_out = lo;
      *hi_out = hi;
      return true;
   } else {
      uint64_t max_v = bit_mask_u64(tree->idx_bits);
      bool any = false;
      uint64_t lo = 0, hi = 0;

      for (unsigned i = 0; i < tree->num_nodes; i++) {
         const struct lut_node *n = &tree->nodes[i];
         if (n->kind != LUT_NODE_CMP)
            continue;
         uint64_t c = n->cmp.imm & max_v;
         uint64_t c_lo, c_hi;
         if (n->cmp.cmp == LUT_CMP_EQ || n->cmp.cmp == LUT_CMP_NE) {
            if (c == max_v)
               return false;
            c_lo = c > 0 ? c - 1u : 0u;
            c_hi = c + 1u;
         } else {
            if (c == 0)
               return false;
            c_lo = c - 1u;
            c_hi = c;
         }
         if (!any) {
            lo = c_lo;
            hi = c_hi;
            any = true;
         } else {
            lo = MIN2(lo, c_lo);
            hi = MAX2(hi, c_hi);
         }
      }

      if (!any || hi < lo || (hi - lo) >= MAX_CLAMP_SPAN)
         return false;

      while (lo < hi &&
             eval_lut_node(tree, root_id, lo) ==
             eval_lut_node(tree, root_id, lo + 1u)) {
         lo++;
      }
      while (hi > lo &&
             eval_lut_node(tree, root_id, hi) ==
             eval_lut_node(tree, root_id, hi - 1u)) {
         hi--;
      }

      uint64_t span = (hi - lo) + 1u;
      if (span > MAX_LUT_ENTRIES || hi > INT32_MAX)
         return false;

      if (lo > 0 && ((hi < 16) ||
                     (span > 16 && hi < 32) ||
                     (span > 32 && hi < 64)))
         lo = 0;

      *lo_out = (int64_t)lo;
      *hi_out = (int64_t)hi;
      return true;
   }
}

static unsigned
count_total_uses(const nir_def *def)
{
   unsigned n = 0;
   nir_foreach_use_including_if(use, def) {
      (void)use;
      n++;
   }
   return n;
}

enum plane_kind {
   PLANE_CONST_FALSE,
   PLANE_CONST_TRUE,
   PLANE_INDEX_BIT,
   PLANE_MASK,
};

struct plane_plan {
   enum plane_kind kind;
   bool invert;
   unsigned bit_idx;
   uint64_t mask;
   unsigned op_cost;
   unsigned wide_masks;
};

static struct plane_plan
plan_bit_plane(uint64_t req1, uint64_t dc, unsigned table_len)
{
   uint64_t valid = bit_mask_u64(table_len);
   uint64_t must_care = valid & ~dc;
   req1 &= must_care;

   if (req1 == 0) {
      return (struct plane_plan){ .kind = PLANE_CONST_FALSE };
   }
   if (req1 == must_care) {
      return (struct plane_plan){ .kind = PLANE_CONST_TRUE };
   }

   /* Check if a single index bit test `(s & (1 << b)) !=/== 0` satisfies the
    * plane (zero `1 << s` shift, zero bitmask constant, zero uniform halves). */
   for (unsigned b = 0; b < 6 && (1u << b) < table_len; b++) {
      uint64_t pat = 0;
      for (unsigned k = 0; k < table_len; k++) {
         if ((k >> b) & 1u)
            pat |= (UINT64_C(1) << k);
      }
      if ((pat & must_care) == req1) {
         return (struct plane_plan){
            .kind = PLANE_INDEX_BIT,
            .invert = false,
            .bit_idx = b,
            .op_cost = 1,
            .wide_masks = 0,
         };
      }
      if (((~pat & valid) & must_care) == req1) {
         return (struct plane_plan){
            .kind = PLANE_INDEX_BIT,
            .invert = true,
            .bit_idx = b,
            .op_cost = 1,
            .wide_masks = 0,
         };
      }
   }

   bool two_words = table_len > 32;
   uint64_t inv_min = (~(req1 | dc)) & valid;

   /* Prefer an 8-bit inline immediate (0 uniform halves, 0 mov_imm). */
   if (req1 <= 0xffu) {
      return (struct plane_plan){
         .kind = PLANE_MASK,
         .invert = false,
         .mask = req1,
         .op_cost = 1,
         .wide_masks = 0,
      };
   }
   if (inv_min <= 0xffu) {
      return (struct plane_plan){
         .kind = PLANE_MASK,
         .invert = true,
         .mask = inv_min,
         .op_cost = 1,
         .wide_masks = 0,
      };
   }

   /* For two-word tables, try equalizing low and high 32-bit halves using
    * don't-care bits to eliminate the word-select bcsel and one constant. */
   if (two_words) {
      uint32_t lo1 = (uint32_t)req1;
      uint32_t hi1 = (uint32_t)(req1 >> 32);
      uint32_t lo_dc = (uint32_t)dc;
      uint32_t hi_dc = (uint32_t)(dc >> 32);
      uint32_t lo_care = ~lo_dc;
      uint32_t hi_care = (uint32_t)(valid >> 32) & ~hi_dc;
      if (((lo1 ^ hi1) & lo_care & hi_care) == 0) {
         uint32_t common = (lo1 & lo_care) | (hi1 & hi_care);
         uint64_t m64 = ((uint64_t)common << 32) | common;
         unsigned wide = common > 0xffu ? 1u : 0u;
         return (struct plane_plan){
            .kind = PLANE_MASK,
            .invert = false,
            .mask = m64,
            .op_cost = 1u + wide,
            .wide_masks = wide,
         };
      }
   }

   uint32_t lo_m = (uint32_t)req1;
   uint32_t hi_m = (uint32_t)(req1 >> 32);
   bool split_words = two_words && (lo_m != hi_m);
   unsigned wide = (lo_m > 0xffu ? 1u : 0u) +
                   (split_words && hi_m > 0xffu ? 1u : 0u);
   return (struct plane_plan){
      .kind = PLANE_MASK,
      .invert = false,
      .mask = req1,
      .op_cost = 1u + (split_words ? 1u : 0u) + wide,
      .wide_masks = wide,
   };
}

static void
build_plans_for_palette(const uint64_t *table, unsigned table_len,
                        const uint64_t *palette, unsigned num_palette,
                        unsigned num_planes, struct plane_plan plans[3],
                        bool *need_bit_out, unsigned *total_cost_out,
                        unsigned *total_wide_out)
{
   uint64_t req1[3] = {0, 0, 0};
   uint64_t dc[3] = {0, 0, 0};

   /* Determine which bit positions are don't-cares in emit_bitplane_mux:
    * for a mux of `count` entries, any entry whose high branch has size 1
    * (i.e. `p_idx == 2` when `count == 3`, or `p_idx == 4` when `count == 5`,
    * etc.) does not inspect the lower select bits. */
   uint8_t dc_bits[MAX_LUT_PALETTE] = {0};
   if (num_palette == 3) {
      dc_bits[2] = 0x1; /* bit 0 is don't-care when bit 1 == 1 */
   } else if (num_palette == 5) {
      dc_bits[4] = 0x3; /* bits 0,1 are don't-care when bit 2 == 1 */
   } else if (num_palette == 6) {
      dc_bits[4] = 0x2; /* bit 1 is don't-care when bit 2 == 1 */
      dc_bits[5] = 0x2;
   } else if (num_palette == 7) {
      dc_bits[6] = 0x1; /* bit 0 is don't-care when bits 2,1 == 1,1 */
   }

   for (unsigned k = 0; k < table_len; k++) {
      unsigned p_idx = 0;
      for (unsigned p = 0; p < num_palette; p++) {
         if (palette[p] == table[k]) {
            p_idx = p;
            break;
         }
      }
      uint64_t kbit = UINT64_C(1) << k;
      for (unsigned j = 0; j < num_planes; j++) {
         if ((dc_bits[p_idx] >> j) & 1u)
            dc[j] |= kbit;
         else if ((p_idx >> j) & 1u)
            req1[j] |= kbit;
      }
   }

   bool need_bit = false;
   unsigned cost = 0;
   unsigned wide = 0;
   for (unsigned j = 0; j < num_planes; j++) {
      plans[j] = plan_bit_plane(req1[j], dc[j], table_len);
      if (plans[j].kind == PLANE_MASK)
         need_bit = true;
      cost += plans[j].op_cost;
      wide += plans[j].wide_masks;
   }

   *need_bit_out = need_bit;
   *total_cost_out = cost;
   *total_wide_out = wide;
}

static nir_def *
emit_bitplane_mux(nir_builder *b, nir_def *const *conds,
                  nir_def *const *vals, unsigned count)
{
   if (count == 1)
      return vals[0];

   unsigned bit = util_logbase2_ceil(count) - 1u;
   unsigned half = 1u << bit;
   nir_def *lo = emit_bitplane_mux(b, conds, vals, half);
   nir_def *hi = emit_bitplane_mux(b, conds, vals + half, count - half);
   return nir_bcsel(b, conds[bit], hi, lo);
}

static bool
try_compact_lut_root(nir_builder *b, nir_instr *root_instr, nir_def *root_def)
{
   /* Skip 1-bit boolean roots (e.g. switch-case if-guards `x == c1 || ...`):
    * downstream CF passes (agx_nir_opt_tail_merge_if, agx_nir_opt_factor_switch)
    * match explicit equality chains on the switch key to fold mutually
    * exclusive arms, and individual `ieq` leaves are typically reused inside
    * the guarded switch body. Value-producing LUTs built on boolean trees
    * (`b2f`/`b2i`/`bcsel`/`phi` of width 8/16/32) are still compacted at their
    * outer value root. */
   unsigned dst_bits = root_def->bit_size;
   if (root_def->num_components != 1 ||
       (dst_bits != 8 && dst_bits != 16 && dst_bits != 32))
      return false;

   if (list_is_empty(&root_def->uses))
      return false;

   struct lut_tree tree = {
      .dst_bits = dst_bits,
   };

   int root_id = collect_lut_node(nir_get_scalar(root_def, 0), &tree, 0);
   if (root_id < 0 || tree.idx.def == NULL)
      return false;

   /* Require genuine multi-branch LUT structure (never touch a 1-if scalar
    * phi or tiny 2-select mux). */
   if (tree.num_bcsels + tree.num_b2x < 3 && tree.num_pure_ifs < 2)
      return false;

   nir_block *root_block = root_instr->block;
   if (!nir_block_dominates(nir_def_block(tree.idx.def), root_block))
      return false;

   /* Resolve domain: prefer affine bounded-base fast path, else exact clamp. */
   uint64_t table[MAX_LUT_ENTRIES];
   unsigned table_len = 0;
   bool use_affine = false;
   nir_scalar affine_base = {0};
   uint64_t affine_stride = 0, affine_offset = 0;
   uint32_t affine_max = 0;
   bool clamp_signed = false;
   int64_t clamp_lo = 0, clamp_hi = 0;

   if (find_bounded_affine_base(tree.idx, tree.idx_bits, root_block,
                                &affine_base, &affine_stride, &affine_offset,
                                &affine_max)) {
      use_affine = true;
      table_len = affine_max + 1u;
      uint64_t idx_mask = bit_mask_u64(tree.idx_bits);
      for (unsigned k = 0; k < table_len; k++) {
         uint64_t x_raw =
            (affine_stride * (uint64_t)k + affine_offset) & idx_mask;
         table[k] = eval_lut_node(&tree, root_id, x_raw);
      }
   } else {
      if (!compute_unbounded_domain(&tree, root_id, &clamp_signed, &clamp_lo,
                                    &clamp_hi))
         return false;
      table_len = (unsigned)(clamp_hi - clamp_lo + 1);
      uint64_t idx_mask = bit_mask_u64(tree.idx_bits);
      for (unsigned k = 0; k < table_len; k++) {
         uint64_t x_raw = (uint64_t)(clamp_lo + (int64_t)k) & idx_mask;
         table[k] = eval_lut_node(&tree, root_id, x_raw);
      }
   }

   /* Build canonical sorted palette (puts 0x0 at index 0 for free inline imm). */
   uint64_t palette[MAX_LUT_PALETTE];
   unsigned num_palette = 0;
   for (unsigned k = 0; k < table_len; k++) {
      bool exists = false;
      for (unsigned p = 0; p < num_palette; p++) {
         if (palette[p] == table[k]) {
            exists = true;
            break;
         }
      }
      if (!exists) {
         if (num_palette >= MAX_LUT_PALETTE)
            return false;
         palette[num_palette++] = table[k];
      }
   }

   /* Tiny 2- or 3-entry domains are cheaper as direct compares than bitmasks. */
   if (num_palette > 1 && table_len < 4)
      return false;

   for (unsigned i = 1; i < num_palette; i++) {
      uint64_t v = palette[i];
      unsigned j = i;
      while (j > 0 && palette[j - 1] > v) {
         palette[j] = palette[j - 1];
         j--;
      }
      palette[j] = v;
   }

   /* Count dead value-producing AGX instructions (compares fuse into icmpsel,
    * so only value selects, b2x, unary ops, boolean logic ops, and truly
    * eliminable sole-phi ifs count). */
   unsigned orig_cost = 1u + tree.num_pure_ifs * 5u;
   for (unsigned i = 0; i < tree.num_memo; i++) {
      if (tree.memo[i].counts_as_op &&
          tree.memo[i].key.def->num_components == 1 &&
          tree.memo[i].tree_uses >= count_total_uses(tree.memo[i].key.def)) {
         orig_cost++;
      }
   }

   unsigned num_planes = num_palette > 1 ? util_logbase2_ceil(num_palette) : 0;
   struct plane_plan best_plans[3];
   memset(best_plans, 0, sizeof(best_plans));
   bool best_need_bit = false;
   unsigned best_plane_cost = 0;
   unsigned best_wide = 0;

   if (num_palette > 1) {
      build_plans_for_palette(table, table_len, palette, num_palette,
                              num_planes, best_plans, &best_need_bit,
                              &best_plane_cost, &best_wide);

      /* For P = 3, the choice of which value occupies palette[2] determines
       * which entries are don't-cares on bit-plane 0. Test the 3 assignments
       * and pick the one minimizing instruction + wide-mask uniform cost. */
      if (num_palette == 3) {
         uint64_t base_pal[3] = { palette[0], palette[1], palette[2] };
         unsigned best_score =
            (best_need_bit ? 1u : 0u) + best_plane_cost * 4u + best_wide * 4u;
         for (unsigned hi = 0; hi < 3; hi++) {
            uint64_t cand[3];
            unsigned ci = 0;
            for (unsigned p = 0; p < 3; p++) {
               if (p != hi)
                  cand[ci++] = base_pal[p];
            }
            cand[2] = base_pal[hi];

            struct plane_plan cplans[3];
            bool cneed = false;
            unsigned ccost = 0, cwide = 0;
            build_plans_for_palette(table, table_len, cand, 3, 2, cplans,
                                    &cneed, &ccost, &cwide);
            unsigned score = (cneed ? 1u : 0u) + ccost * 4u + cwide * 4u;
            if (score < best_score) {
               best_score = score;
               memcpy(palette, cand, sizeof(cand));
               memcpy(best_plans, cplans, sizeof(cplans));
               best_need_bit = cneed;
               best_plane_cost = ccost;
               best_wide = cwide;
            }
         }
      }
   }

   bool two_words = table_len > 32;
   unsigned new_cost = 0;
   if (num_palette > 1) {
      if (!use_affine) {
         if (clamp_signed)
            new_cost += 2;
         else
            new_cost += (clamp_lo > 0 ? 2 : 1);
         if (clamp_lo != 0)
            new_cost += 1;
      }
      if (best_need_bit)
         new_cost += two_words ? 3 : 1;
      new_cost += best_plane_cost;
      new_cost += num_palette - 1u;
   }

   if (tree.num_pure_ifs == 0 &&
       new_cost + 2u + best_wide > orig_cost)
      return false;
   if (tree.num_pure_ifs > 0 && new_cost >= orig_cost)
      return false;

   /* Emit replacement at a dominance-safe cursor. */
   if (root_instr->type == nir_instr_type_phi)
      b->cursor = nir_after_phis(root_block);
   else
      b->cursor = nir_before_instr(root_instr);

   nir_def *replacement = NULL;
   if (num_palette == 1) {
      replacement = nir_imm_intN_t(b, palette[0], dst_bits);
   } else {
      nir_def *s32 = NULL;
      if (use_affine) {
         nir_def *base_sc = nir_channel(b, affine_base.def, affine_base.comp);
         s32 = base_sc->bit_size == 32 ? base_sc : nir_u2u32(b, base_sc);
      } else {
         nir_def *idx_sc = nir_channel(b, tree.idx.def, tree.idx.comp);
         if (clamp_signed) {
            nir_def *w = idx_sc->bit_size == 32 ? idx_sc : nir_i2i32(b, idx_sc);
            nir_def *cl =
               nir_imin(b, nir_imax(b, w, nir_imm_int(b, (int32_t)clamp_lo)),
                        nir_imm_int(b, (int32_t)clamp_hi));
            s32 = clamp_lo != 0
                     ? nir_iadd_imm(b, cl,
                                    (uint32_t)(UINT64_C(0) - (uint64_t)clamp_lo))
                     : cl;
         } else {
            nir_def *w = idx_sc->bit_size == 32 ? idx_sc : nir_u2u32(b, idx_sc);
            nir_def *cl = clamp_lo > 0
                             ? nir_umax(b, w, nir_imm_int(b, (uint32_t)clamp_lo))
                             : w;
            cl = nir_umin(b, cl, nir_imm_int(b, (uint32_t)clamp_hi));
            s32 = clamp_lo != 0
                     ? nir_iadd_imm(b, cl,
                                    (uint32_t)(UINT64_C(0) - (uint64_t)clamp_lo))
                     : cl;
         }
      }

      /* Use 16-bit bit-planes when N <= 16 so bitmasks take 1 uniform half
       * (or 0 for <= 0xff) and `1 << s` takes 1 GPR half instead of 2. */
      const bool use_16bit = table_len <= 16;
      nir_def *hi_word = NULL;
      nir_def *bit = NULL;
      if (best_need_bit) {
         if (use_16bit) {
            /* NIR requires ishl shift count (src1) to be 32-bit. */
            bit = nir_ishl(b, nir_imm_intN_t(b, 1u, 16), s32);
         } else {
            hi_word =
               two_words ? nir_uge(b, s32, nir_imm_int(b, 32u)) : NULL;
            nir_def *sh_amt = two_words ? nir_iand_imm(b, s32, 31u) : s32;
            bit = nir_ishl(b, nir_imm_int(b, 1u), sh_amt);
         }
      }

      nir_def *conds[3] = {NULL, NULL, NULL};
      for (unsigned j = 0; j < num_planes; j++) {
         const struct plane_plan *pl = &best_plans[j];
         switch (pl->kind) {
         case PLANE_CONST_FALSE:
            conds[j] = nir_imm_false(b);
            break;
         case PLANE_CONST_TRUE:
            conds[j] = nir_imm_true(b);
            break;
         case PLANE_INDEX_BIT: {
            nir_def *masked = nir_iand_imm(b, s32, 1u << pl->bit_idx);
            conds[j] = pl->invert ? nir_ieq_imm(b, masked, 0u)
                                  : nir_ine_imm(b, masked, 0u);
            break;
         }
         case PLANE_MASK: {
            nir_def *masked = NULL;
            if (use_16bit) {
               nir_def *word = nir_imm_intN_t(b, pl->mask & 0xffffu, 16);
               masked = nir_iand(b, word, bit);
            } else {
               uint32_t lo_m = (uint32_t)pl->mask;
               uint32_t hi_m = (uint32_t)(pl->mask >> 32);
               nir_def *word = (!two_words || lo_m == hi_m)
                                  ? nir_imm_int(b, lo_m)
                                  : nir_bcsel(b, hi_word, nir_imm_int(b, hi_m),
                                              nir_imm_int(b, lo_m));
               masked = nir_iand(b, word, bit);
            }
            conds[j] = pl->invert ? nir_ieq_imm(b, masked, 0u)
                                  : nir_ine_imm(b, masked, 0u);
            break;
         }
         }
      }

      nir_def *pal_defs[MAX_LUT_PALETTE];
      for (unsigned p = 0; p < num_palette; p++)
         pal_defs[p] = nir_imm_intN_t(b, palette[p], dst_bits);
      replacement = emit_bitplane_mux(b, conds, pal_defs, num_palette);
   }

   nir_def_rewrite_uses(root_def, replacement);
   return true;
}

static bool
opt_const_lut_select_impl(nir_function_impl *impl)
{
   bool progress = false;
   nir_metadata_require(impl, nir_metadata_dominance);

   nir_builder b = nir_builder_create(impl);

   /* Walk blocks and instructions in reverse order so maximal outer LUT roots
    * (including post-if phis) are rewritten before their internal child
    * selects, leaving dead internal children to be skipped in O(1). */
   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         nir_def *def = NULL;
         if (instr->type == nir_instr_type_phi) {
            def = &nir_instr_as_phi(instr)->def;
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_bcsel:
            case nir_op_b2f32:
            case nir_op_b2f16:
            case nir_op_b2i32:
            case nir_op_b2i16:
            case nir_op_b2i8:
            case nir_op_fneg:
            case nir_op_fabs:
            case nir_op_ineg:
            case nir_op_inot:
               def = &alu->def;
               break;
            default:
               continue;
            }
         } else {
            continue;
         }

         if (try_compact_lut_root(&b, instr, def))
            progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_const_lut_select(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      progress |= opt_const_lut_select_impl(impl);
   }
   return progress;
}
