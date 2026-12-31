/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_math.h"

/*
 * Narrow 32-bit phis (including nested phi chains and loop-carried phi SCCs)
 * and 32-bit bcsels whose inputs come from widening conversions:
 *
 *   - f2f32 (16 -> 32)
 *   - u2u32 (8 or 16 -> 32)
 *   - i2i32 (8 or 16 -> 32)
 *
 * alongside undefs or bit-exact narrow constants, pushing a single widening
 * conversion after the merge/select.
 *
 * Unlike nir_opt_phi_precision(), this pass:
 *   1. Runs late on AGX3, after nir_lower_pack() expands unpack_half_2x16 into
 *      f2f32(unpack_32_2x16_split_{x,y}) and after agx_nir_opt_16bit_tex_returns()
 *      introduces f2f32(tex16) merges.
 *   2. Handles undef arms, u2u32/i2i32, bcsel, and multi-phi SCCs (nested and
 *      loop-carried phis).
 *   3. Preserves the strictest fp_math_ctrl across merged f2f32 arms and
 *      rejects FP16 subnormals and NaNs when narrowing constants so the
 *      transformation is bit-exact under both DenormPreserve and
 *      DenormFlushToZero as well as RTNE and RTZ.
 *   4. Enforces strict profitability gates:
 *      - Never sinks a standalone widening conversion into a deeper loop or
 *        loop header unless every external consumer folds natively into FALU.
 *      - Rejects widening arms or intermediate phis with unfoldable external
 *        uses so conversions are never duplicated and dual 16+32-bit liveness
 *        is never created.
 *      - Propagates constant/undef arms transitively across phi chains and
 *        rejects single-widening-arm constant/undef merges with unfoldable
 *        external uses.
 *      - Never narrows a constant-arm bcsel (preserving inline 32-bit select
 *        immediates / minifloats).
 */

enum widen_state {
   WIDEN_UNKNOWN = 0,
   WIDEN_VALID = 1,
   WIDEN_INVALID = 2,
};

struct phi_cand {
   nir_phi_instr *phi;
   enum widen_state state;
   nir_op op;
   uint8_t src_bit_size;
   uint8_t fp_math_ctrl;
   bool has_const_or_undef;
   bool loop_carried;
   nir_phi_instr *new_phi;
   nir_def *new_widen;
};

static void
compute_block_loop_depths_list(struct exec_list *cf_list, unsigned depth,
                               unsigned *depths)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         depths[block->index] = depth;
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         compute_block_loop_depths_list(&nif->then_list, depth, depths);
         compute_block_loop_depths_list(&nif->else_list, depth, depths);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         compute_block_loop_depths_list(&loop->body, depth + 1, depths);
         if (nir_loop_has_continue_construct(loop))
            compute_block_loop_depths_list(&loop->continue_list, depth + 1,
                                           depths);
         break;
      }
      default:
         UNREACHABLE("unexpected cf_node type");
      }
   }
}

static bool
is_loop_header_block(const nir_block *block)
{
   const nir_cf_node *parent = block->cf_node.parent;
   if (!parent || parent->type != nir_cf_node_loop)
      return false;

   const nir_loop *loop = nir_cf_node_as_loop(parent);
   return nir_loop_first_block((nir_loop *)loop) == block;
}

static bool
is_supported_widen_alu(const nir_alu_instr *alu, bool allow_float,
                       nir_op *out_op, uint8_t *out_src_bits)
{
   if (alu->def.bit_size != 32 || alu->def.num_components > 4)
      return false;

   const unsigned src_bits = nir_src_bit_size(alu->src[0].src);

   switch (alu->op) {
   case nir_op_f2f32:
      if (!allow_float || src_bits != 16)
         return false;
      break;
   case nir_op_u2u32:
   case nir_op_i2i32:
      if (src_bits != 8 && src_bits != 16)
         return false;
      /* Pixel coordinates have a free 32-bit native special register on AGX3;
       * do not rewrite u2u32(load_pixel_coord) across phis. Look through
       * channel-extract movs since load_pixel_coord returns a u16vec2. */
      if (alu->op == nir_op_u2u32 && src_bits == 16) {
         const nir_instr *src_instr = nir_def_instr(alu->src[0].src.ssa);
         if (src_instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(src_instr)->op == nir_op_mov)
            src_instr = nir_def_instr(nir_instr_as_alu(src_instr)->src[0].src.ssa);
         if (src_instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(src_instr)->intrinsic ==
                nir_intrinsic_load_pixel_coord)
            return false;
      }
      break;
   default:
      return false;
   }

   *out_op = alu->op;
   *out_src_bits = (uint8_t)src_bits;
   return true;
}

static bool
const_comp_fits_narrow(const nir_load_const_instr *lc, unsigned comp, nir_op op,
                       uint8_t src_bit_size)
{
   assert(lc->def.bit_size == 32);
   assert(comp < lc->def.num_components);

   switch (op) {
   case nir_op_f2f32: {
      assert(src_bit_size == 16);
      const uint32_t u = lc->value[comp].u32;
      const uint16_t h = _mesa_float_to_half(lc->value[comp].f32);
      const unsigned exp = (h >> 10) & 0x1fu;
      const unsigned mant = h & 0x3ffu;
      /* Reject NaNs (payload preservation) and FP16 subnormals (which would
       * flush to zero under DenormFlushToZero(16)). +0.0, -0.0, +/-Inf, and
       * normal finite FP16 values round-trip bit-exactly in every mode. */
      if (exp == 0x1fu && mant != 0)
         return false;
      if (exp == 0 && mant != 0)
         return false;
      if (fui(_mesa_half_to_float(h)) != u)
         return false;
      return true;
   }
   case nir_op_u2u32: {
      const uint32_t max_val = (1u << src_bit_size) - 1u;
      return lc->value[comp].u32 <= max_val;
   }
   case nir_op_i2i32: {
      const int32_t v = lc->value[comp].i32;
      const int32_t narrowed =
         src_bit_size == 8 ? (int32_t)(int8_t)v : (int32_t)(int16_t)v;
      return v == narrowed;
   }
   default:
      return false;
   }
}

static bool
const_fits_narrow(const nir_load_const_instr *lc, nir_op op,
                  uint8_t src_bit_size)
{
   for (unsigned i = 0; i < lc->def.num_components; ++i) {
      if (!const_comp_fits_narrow(lc, i, op, src_bit_size))
         return false;
   }
   return true;
}

static nir_const_value
narrow_const_value(const nir_load_const_instr *lc, unsigned comp, nir_op op,
                   uint8_t src_bit_size)
{
   switch (op) {
   case nir_op_f2f32:
      return nir_const_value_for_raw_uint(
         _mesa_float_to_half(lc->value[comp].f32), 16);
   case nir_op_u2u32:
      return nir_const_value_for_uint(lc->value[comp].u32, src_bit_size);
   case nir_op_i2i32:
      return nir_const_value_for_int(lc->value[comp].i32, src_bit_size);
   default:
      UNREACHABLE("unexpected widening op");
   }
}

static nir_def *
build_narrow_const(nir_builder *b, const nir_load_const_instr *lc, nir_op op,
                   uint8_t src_bit_size)
{
   nir_const_value vals[4];
   memset(vals, 0, sizeof(vals));

   for (unsigned i = 0; i < lc->def.num_components; ++i)
      vals[i] = narrow_const_value(lc, i, op, src_bit_size);

   return nir_build_imm(b, lc->def.num_components, src_bit_size, vals);
}

static nir_def *
extract_narrow_src(nir_builder *b, nir_alu_instr *widen)
{
   nir_def *src = widen->src[0].src.ssa;
   const unsigned num_comp = widen->def.num_components;

   bool identity = (src->num_components == num_comp);
   for (unsigned i = 0; identity && i < num_comp; ++i) {
      if (widen->src[0].swizzle[i] != i)
         identity = false;
   }

   if (identity)
      return src;

   b->cursor = nir_before_instr(&widen->instr);
   return nir_mov_alu(b, widen->src[0], num_comp);
}

/* Conservatively true only when AGX3B, AGX3C, and AGX3D backend optimizers all
 * natively fold a scalar f2f32(f16_gpr) into this consumer without leaving a
 * standalone widening or dual-width liveness behind.
 *
 * Mirrors agx_optimizer_fmov() restrictions:
 *   - RoundingModeRTZ(32) lowers fp32 FALU later, preventing direct folding.
 *   - Both operands half (fmul(h, h) / fadd(h1, h2)) is refused on AGX3B /
 *     AGX3C / AGX3D.
 *   - Float modifiers (fneg / fabs) or constants on sibling operands can block
 *     mixed-width FALU folding on AGX3B and AGX3D. */
static bool
is_foldable_f2f32_use(const nir_src *use, bool rtz32,
                      const struct phi_cand *cands, const int *def_to_cand,
                      unsigned ssa_alloc)
{
   if (rtz32 || nir_src_is_if(use))
      return false;

   const nir_instr *ui = nir_src_use_instr(use);
   if (ui->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(ui);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
      break;
   default:
      return false;
   }

   const unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
   const nir_def *self_def = use->ssa;
   unsigned self_matches = 0;

   for (unsigned s = 0; s < num_srcs; ++s) {
      const nir_def *sdef = alu->src[s].src.ssa;
      if (&alu->src[s].src == use) {
         self_matches++;
         continue;
      }
      /* Reject self-uses like fmul(x, x) or fadd(x, x): two half operands. */
      if (sdef == self_def)
         return false;

      const nir_instr *si = nir_def_instr(sdef);
      if (si->type == nir_instr_type_load_const ||
          si->type == nir_instr_type_undef)
         return false;

      if (si->type == nir_instr_type_alu) {
         const nir_alu_instr *salu = nir_instr_as_alu(si);
         if (salu->op == nir_op_f2f32 || salu->op == nir_op_fneg ||
             salu->op == nir_op_fabs)
            return false;
      } else if (si->type == nir_instr_type_phi && cands && def_to_cand) {
         const nir_phi_instr *sphi = nir_instr_as_phi(si);
         if (sphi->def.index < ssa_alloc) {
            int idx = def_to_cand[sphi->def.index];
            if (idx >= 0 && cands[idx].state == WIDEN_VALID &&
                cands[idx].op == nir_op_f2f32)
               return false;
         }
      }
   }

   return self_matches == 1;
}

static bool
is_valid_cand_phi_use(const nir_src *use, nir_op op, uint8_t src_bits,
                      const struct phi_cand *cands, const int *def_to_cand,
                      unsigned ssa_alloc)
{
   if (nir_src_is_if(use) || !cands || !def_to_cand)
      return false;

   const nir_instr *ui = nir_src_use_instr(use);
   if (ui->type != nir_instr_type_phi)
      return false;

   const nir_phi_instr *uphi = nir_instr_as_phi(ui);
   if (uphi->def.index >= ssa_alloc)
      return false;

   int idx = def_to_cand[uphi->def.index];
   return idx >= 0 && cands[idx].state == WIDEN_VALID &&
          cands[idx].op == op && cands[idx].src_bit_size == src_bits;
}

/* True if all uses of `def` (either a widening ALU arm or an intermediate
 * candidate phi) are either `self_instr`, compatible valid candidate phis, or
 * (for f2f32) strictly foldable FALU ops. Prevents duplicating conversions or
 * keeping both narrow and wide copies live simultaneously. */
static bool
def_uses_allow_narrowing(const nir_def *def, nir_op op, uint8_t src_bits,
                         bool rtz32, const struct phi_cand *cands,
                         const int *def_to_cand, unsigned ssa_alloc,
                         const nir_instr *self_instr)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      if (nir_src_use_instr(use) == self_instr)
         continue;

      if (is_valid_cand_phi_use(use, op, src_bits, cands, def_to_cand,
                                ssa_alloc))
         continue;

      if (op == nir_op_f2f32 &&
          is_foldable_f2f32_use(use, rtz32, cands, def_to_cand, ssa_alloc))
         continue;

      return false;
   }

   return true;
}

/* True if `phi` has at least one external (non-valid-candidate-phi) use that
 * is NOT guaranteed to fold away the post-phi widening conversion. */
static bool
phi_has_unfoldable_external_use(const struct phi_cand *c, bool rtz32,
                                const struct phi_cand *cands,
                                const int *def_to_cand, unsigned ssa_alloc)
{
   nir_foreach_use_including_if(use, &c->phi->def) {
      if (is_valid_cand_phi_use(use, c->op, c->src_bit_size, cands, def_to_cand,
                                ssa_alloc))
         continue;
      if (c->op == nir_op_f2f32 &&
          is_foldable_f2f32_use(use, rtz32, cands, def_to_cand, ssa_alloc))
         continue;
      return true;
   }

   return false;
}

static bool
unify_cand(struct phi_cand *c, nir_op op, uint8_t src_bits)
{
   if (c->state == WIDEN_INVALID)
      return false;

   if (c->state == WIDEN_UNKNOWN) {
      c->state = WIDEN_VALID;
      c->op = op;
      c->src_bit_size = src_bits;
      return true;
   }

   if (c->op != op || c->src_bit_size != src_bits) {
      c->state = WIDEN_INVALID;
      return true;
   }

   return false;
}

/* Narrow 32-bit bcsel(cond, a, b) when arms are compatible widening ops
 * (or one widening op + undef — never a constant arm, which could lose an
 * inline 32-bit minifloat/immediate on AGX3B/AGX3C), no arm has unfoldable
 * external uses, and narrowing does not sink a standalone conversion into a
 * deeper loop. */
static bool
narrow_widening_bcsels_impl(nir_function_impl *impl, bool allow_float,
                            bool rtz32, const unsigned *block_loop_depth)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      const unsigned bcsel_depth = block_loop_depth[block->index];

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 ||
             alu->def.num_components != 1)
            continue;

         nir_op op = nir_num_opcodes;
         uint8_t src_bits = 0;
         uint8_t fp_ctrl = 0;
         unsigned widen_arms = 0;
         bool ok = true;
         bool sinks_into_loop = false;

         for (unsigned s = 1; s <= 2; ++s) {
            nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
            if (si->type == nir_instr_type_undef)
               continue;
            if (si->type != nir_instr_type_alu) {
               /* Reject constants and non-widening ops on bcsel arms. */
               ok = false;
               break;
            }

            nir_alu_instr *salu = nir_instr_as_alu(si);
            nir_op sop;
            uint8_t sbits;
            if (!is_supported_widen_alu(salu, allow_float, &sop, &sbits)) {
               ok = false;
               break;
            }

            if (op == nir_num_opcodes) {
               op = sop;
               src_bits = sbits;
            } else if (op != sop || src_bits != sbits) {
               ok = false;
               break;
            }

            if (sop == nir_op_f2f32)
               fp_ctrl |= salu->fp_math_ctrl;
            if (bcsel_depth > block_loop_depth[si->block->index])
               sinks_into_loop = true;
            widen_arms++;
         }

         if (!ok || widen_arms == 0)
            continue;

         /* Check arm use foldability so we never duplicate a widening or
          * create dual-width liveness. */
         for (unsigned s = 1; s <= 2; ++s) {
            nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
            if (si->type == nir_instr_type_alu) {
               nir_alu_instr *salu = nir_instr_as_alu(si);
               if (!def_uses_allow_narrowing(&salu->def, op, src_bits, rtz32,
                                             NULL, NULL, 0, &alu->instr)) {
                  ok = false;
                  break;
               }
            }
         }
         if (!ok)
            continue;

         /* Never sink a standalone conversion into a deeper loop, and for a
          * single-widening-arm + undef bcsel only narrow when all uses fold so
          * an undef path cannot execute a standalone conversion. */
         if (sinks_into_loop || widen_arms < 2) {
            bool all_uses_fold = (op == nir_op_f2f32);
            if (all_uses_fold) {
               nir_foreach_use_including_if(use, &alu->def) {
                  if (!is_foldable_f2f32_use(use, rtz32, NULL, NULL, 0)) {
                     all_uses_fold = false;
                     break;
                  }
               }
            }
            if (!all_uses_fold)
               continue;
         }

         nir_def *narrow_arms[2];
         for (unsigned s = 1; s <= 2; ++s) {
            nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
            if (si->type == nir_instr_type_undef) {
               b.cursor = nir_before_instr(&alu->instr);
               narrow_arms[s - 1] = nir_undef(&b, 1, src_bits);
            } else {
               nir_alu_instr *salu = nir_instr_as_alu(si);
               const uint8_t comp = alu->src[s].swizzle[0];
               nir_def *inner = salu->src[0].src.ssa;
               const uint8_t inner_comp = salu->src[0].swizzle[comp];
               if (inner->num_components == 1 && inner_comp == 0) {
                  narrow_arms[s - 1] = inner;
               } else {
                  b.cursor = nir_before_instr(&salu->instr);
                  narrow_arms[s - 1] = nir_channel(&b, inner, inner_comp);
               }
            }
         }

         b.cursor = nir_before_instr(&alu->instr);
         nir_def *cond =
            nir_channel(&b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_def *sel = nir_bcsel(&b, cond, narrow_arms[0], narrow_arms[1]);
         nir_def *widened = nir_build_alu1(&b, op, sel);
         if (op == nir_op_f2f32) {
            nir_alu_instr *walu = nir_def_as_alu(widened);
            walu->fp_math_ctrl = nir_op_valid_fp_math_ctrl(walu->op, fp_ctrl);
         }

         nir_def_replace(&alu->def, widened);
         progress = true;
      }
   }

   return progress;
}

static bool
narrow_widening_phis_impl(nir_function_impl *impl, bool allow_float, bool rtz32,
                          const unsigned *block_loop_depth)
{
   unsigned num_phis = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (phi->def.bit_size == 32 && phi->def.num_components <= 4)
            num_phis++;
      }
   }

   if (num_phis == 0)
      return false;

   nir_index_ssa_defs(impl);
   const unsigned ssa_alloc = impl->ssa_alloc;

   void *mem_ctx = ralloc_context(NULL);
   if (!mem_ctx)
      return false;

   struct phi_cand *cands = rzalloc_array(mem_ctx, struct phi_cand, num_phis);
   int *def_to_cand = ralloc_array(mem_ctx, int, ssa_alloc);
   if (!cands || !def_to_cand) {
      ralloc_free(mem_ctx);
      return false;
   }

   for (unsigned i = 0; i < ssa_alloc; ++i)
      def_to_cand[i] = -1;

   unsigned k = 0;
   nir_foreach_block(block, impl) {
      const bool hdr = is_loop_header_block(block);
      nir_foreach_phi(phi, block) {
         if (phi->def.bit_size != 32 || phi->def.num_components > 4)
            continue;
         cands[k].phi = phi;
         cands[k].state = WIDEN_UNKNOWN;
         cands[k].loop_carried = hdr;
         def_to_cand[phi->def.index] = (int)k;
         k++;
      }
   }

   /* Step 1: Optimistic dataflow to find all 32-bit phis (and phi SCCs) whose
    * incoming values are compatible widening ops, undefs, or constants. Also
    * propagate has_const_or_undef and loop_carried (staying inside the same or
    * deeper loop, clearing on loop exits) to fixed point. */
   bool changed;
   do {
      changed = false;
      for (unsigned i = 0; i < num_phis; ++i) {
         struct phi_cand *c = &cands[i];
         if (c->state == WIDEN_INVALID)
            continue;

         const unsigned phi_depth = block_loop_depth[c->phi->instr.block->index];

         nir_foreach_phi_src(psrc, c->phi) {
            nir_instr *si = nir_def_instr(psrc->src.ssa);
            if (si->type == nir_instr_type_undef ||
                si->type == nir_instr_type_load_const) {
               if (!c->has_const_or_undef) {
                  c->has_const_or_undef = true;
                  changed = true;
               }
               continue;
            }
            if (si->type == nir_instr_type_phi) {
               nir_phi_instr *sphi = nir_instr_as_phi(si);
               if (sphi == c->phi)
                  continue;
               int sidx = sphi->def.index < ssa_alloc
                             ? def_to_cand[sphi->def.index]
                             : -1;
               if (sidx < 0 || cands[sidx].state == WIDEN_INVALID) {
                  c->state = WIDEN_INVALID;
                  changed = true;
                  break;
               }
               if (cands[sidx].has_const_or_undef && !c->has_const_or_undef) {
                  c->has_const_or_undef = true;
                  changed = true;
               }
               const unsigned sdepth =
                  block_loop_depth[sphi->instr.block->index];
               if (!c->loop_carried &&
                   (phi_depth > sdepth ||
                    (cands[sidx].loop_carried && phi_depth >= sdepth))) {
                  c->loop_carried = true;
                  changed = true;
               }
               if (cands[sidx].state == WIDEN_VALID) {
                  changed |=
                     unify_cand(c, cands[sidx].op, cands[sidx].src_bit_size);
                  if (c->state == WIDEN_INVALID)
                     break;
               }
               continue;
            }
            if (si->type == nir_instr_type_alu) {
               nir_op op;
               uint8_t src_bits;
               if (is_supported_widen_alu(nir_instr_as_alu(si), allow_float,
                                          &op, &src_bits)) {
                  if (!c->loop_carried &&
                      phi_depth > block_loop_depth[si->block->index]) {
                     c->loop_carried = true;
                     changed = true;
                  }
                  changed |= unify_cand(c, op, src_bits);
                  if (c->state == WIDEN_INVALID)
                     break;
                  continue;
               }
            }

            c->state = WIDEN_INVALID;
            changed = true;
            break;
         }
      }
   } while (changed);

   /* Any phi still UNKNOWN came from a cycle/tree of only constants/undefs. */
   for (unsigned i = 0; i < num_phis; ++i) {
      if (cands[i].state != WIDEN_VALID)
         cands[i].state = WIDEN_INVALID;
   }

   /* Step 2: Validate constant round-trip soundness, loop-depth safety, and
    * profitability (no non-foldable external uses on arms or intermediate phis,
    * and no standalone post-phi widening introduced on constant/undef paths),
    * propagating invalidation across phi edges to fixed point. */
   do {
      changed = false;
      for (unsigned i = 0; i < num_phis; ++i) {
         struct phi_cand *c = &cands[i];
         if (c->state != WIDEN_VALID)
            continue;

         const unsigned phi_depth = block_loop_depth[c->phi->instr.block->index];
         const bool phi_is_loop_hdr =
            is_loop_header_block(c->phi->instr.block);
         bool ok = true;
         bool has_any_widen_or_valid_phi = false;
         bool sinks_into_loop = phi_is_loop_hdr;
         unsigned widen_arms = 0;

         nir_foreach_phi_src(psrc, c->phi) {
            nir_instr *si = nir_def_instr(psrc->src.ssa);
            if (si->type == nir_instr_type_undef)
               continue;
            if (si->type == nir_instr_type_load_const) {
               if (!const_fits_narrow(nir_instr_as_load_const(si), c->op,
                                      c->src_bit_size)) {
                  ok = false;
                  break;
               }
               continue;
            }
            if (si->type == nir_instr_type_phi) {
               nir_phi_instr *sphi = nir_instr_as_phi(si);
               if (sphi == c->phi)
                  continue;
               int sidx = def_to_cand[sphi->def.index];
               if (sidx < 0 || cands[sidx].state != WIDEN_VALID ||
                   cands[sidx].op != c->op ||
                   cands[sidx].src_bit_size != c->src_bit_size) {
                  ok = false;
                  break;
               }
               /* Intermediate candidate phi feeding `c` must not also have
                * unfoldable external uses (otherwise both narrow and wide
                * copies stay live and conversions are duplicated). */
               if (!def_uses_allow_narrowing(&sphi->def, c->op, c->src_bit_size,
                                             rtz32, cands, def_to_cand,
                                             ssa_alloc, &c->phi->instr)) {
                  ok = false;
                  break;
               }
               if (phi_depth > block_loop_depth[sphi->instr.block->index])
                  sinks_into_loop = true;
               has_any_widen_or_valid_phi = true;
               widen_arms++;
               continue;
            }
            assert(si->type == nir_instr_type_alu);
            nir_alu_instr *alu = nir_instr_as_alu(si);
            if (!def_uses_allow_narrowing(&alu->def, c->op, c->src_bit_size,
                                          rtz32, cands, def_to_cand, ssa_alloc,
                                          &c->phi->instr)) {
               ok = false;
               break;
            }
            if (phi_depth > block_loop_depth[alu->instr.block->index])
               sinks_into_loop = true;
            has_any_widen_or_valid_phi = true;
            widen_arms++;
         }

         if (ok) {
            const bool unfoldable_ext = phi_has_unfoldable_external_use(
               c, rtz32, cands, def_to_cand, ssa_alloc);

            /* Never move a standalone widening into a loop header, deeper loop
             * than an arm, or any in-loop phi chained off a loop-carried header
             * phi unless every external use folds natively. */
            if ((sinks_into_loop || c->loop_carried) && unfoldable_ext)
               ok = false;

            /* For phis with direct or transitive constant/undef arms, avoid
             * running a standalone post-phi widening on a path that did not
             * previously widen unless at least two arms widen. */
            if (ok && c->has_const_or_undef && unfoldable_ext &&
                widen_arms < 2)
               ok = false;
         }

         if (!ok || !has_any_widen_or_valid_phi) {
            c->state = WIDEN_INVALID;
            changed = true;
         }
      }
   } while (changed);

   /* Propagate strictest fp_math_ctrl across valid f2f32 phi SCCs. */
   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID || c->op != nir_op_f2f32)
         continue;
      nir_foreach_phi_src(psrc, c->phi) {
         nir_instr *si = nir_def_instr(psrc->src.ssa);
         if (si->type == nir_instr_type_alu)
            c->fp_math_ctrl |= nir_instr_as_alu(si)->fp_math_ctrl;
      }
   }
   do {
      changed = false;
      for (unsigned i = 0; i < num_phis; ++i) {
         struct phi_cand *c = &cands[i];
         if (c->state != WIDEN_VALID || c->op != nir_op_f2f32)
            continue;
         nir_foreach_phi_src(psrc, c->phi) {
            nir_instr *si = nir_def_instr(psrc->src.ssa);
            if (si->type == nir_instr_type_phi) {
               int sidx = def_to_cand[nir_instr_as_phi(si)->def.index];
               if (sidx >= 0 &&
                   (c->fp_math_ctrl | cands[sidx].fp_math_ctrl) !=
                      c->fp_math_ctrl) {
                  c->fp_math_ctrl |= cands[sidx].fp_math_ctrl;
                  changed = true;
               }
            }
         }
      }
   } while (changed);

   /* Step 3: Rewrite all surviving valid phis. */
   unsigned valid_count = 0;
   for (unsigned i = 0; i < num_phis; ++i) {
      if (cands[i].state == WIDEN_VALID)
         valid_count++;
   }

   if (valid_count == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   nir_builder b = nir_builder_create(impl);

   /* Create narrow replacement phis first (uninserted so nir_phi_instr_add_src
    * sources are registered cleanly on insertion) so cyclic references between
    * phis in an SCC resolve immediately. */
   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID)
         continue;

      nir_phi_instr *new_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&new_phi->instr, &new_phi->def, c->phi->def.num_components,
                   c->src_bit_size);
      c->new_phi = new_phi;
   }

   /* Populate incoming sources of each narrow phi before insertion. */
   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID)
         continue;

      nir_foreach_phi_src(psrc, c->phi) {
         nir_instr *si = nir_def_instr(psrc->src.ssa);
         nir_def *narrow_src = NULL;

         if (si->type == nir_instr_type_phi) {
            int sidx = def_to_cand[nir_instr_as_phi(si)->def.index];
            assert(sidx >= 0 && cands[sidx].new_phi != NULL);
            narrow_src = &cands[sidx].new_phi->def;
         } else if (si->type == nir_instr_type_undef) {
            b.cursor = nir_before_instr(si);
            narrow_src =
               nir_undef(&b, c->phi->def.num_components, c->src_bit_size);
         } else if (si->type == nir_instr_type_load_const) {
            b.cursor = nir_before_instr(si);
            narrow_src = build_narrow_const(&b, nir_instr_as_load_const(si),
                                            c->op, c->src_bit_size);
         } else {
            assert(si->type == nir_instr_type_alu);
            narrow_src = extract_narrow_src(&b, nir_instr_as_alu(si));
         }

         nir_phi_instr_add_src(c->new_phi, psrc->pred, narrow_src);
      }
   }

   /* Insert the populated narrow phis and emit post-phi widening ops. */
   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID)
         continue;

      b.cursor = nir_after_instr(&c->phi->instr);
      nir_builder_instr_insert(&b, &c->new_phi->instr);

      b.cursor = nir_after_phis(c->phi->instr.block);
      nir_def *widened = nir_build_alu1(&b, c->op, &c->new_phi->def);
      if (c->op == nir_op_f2f32) {
         nir_alu_instr *walu = nir_def_as_alu(widened);
         walu->fp_math_ctrl =
            nir_op_valid_fp_math_ctrl(walu->op, c->fp_math_ctrl);
      }
      c->new_widen = widened;
   }

   /* Rewrite remaining uses of old phis to their new post-phi widening ops,
    * then remove the old phis and any unused post-phi widenings (for
    * intermediate phis whose only consumers were other narrowed phis). */
   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID)
         continue;
      nir_def_rewrite_uses(&c->phi->def, c->new_widen);
   }

   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID)
         continue;
      nir_instr_remove(&c->phi->instr);
   }

   for (unsigned i = 0; i < num_phis; ++i) {
      struct phi_cand *c = &cands[i];
      if (c->state != WIDEN_VALID || !c->new_widen)
         continue;
      if (nir_def_is_unused(c->new_widen))
         nir_instr_remove(nir_def_instr(c->new_widen));
   }

   ralloc_free(mem_ctx);
   return true;
}

bool
agx_nir_opt_narrow_widening_phis(nir_shader *shader, bool allow_float)
{
   const bool rtz32 =
      nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode, 32);
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_block_index);
      unsigned *block_loop_depth =
         rzalloc_array(NULL, unsigned, impl->num_blocks);
      if (!block_loop_depth) {
         nir_no_progress(impl);
         continue;
      }
      compute_block_loop_depths_list(&impl->body, 0, block_loop_depth);

      /* Narrow bcsels first so a narrowed bcsel feeding a merge phi can also
       * participate in phi narrowing in the same pass. */
      bool impl_progress = narrow_widening_bcsels_impl(
         impl, allow_float, rtz32, block_loop_depth);
      impl_progress |=
         narrow_widening_phis_impl(impl, allow_float, rtz32, block_loop_depth);

      ralloc_free(block_loop_depth);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
