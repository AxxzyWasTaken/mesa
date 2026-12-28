/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"

/*
 * Overlap consecutive texture samples in AGX3 fragment and compute shaders by:
 *
 * 1. Pulling exact `f2f16*` conversions of guarded 32-bit texture results out
 *    of `if` arms across merge phis whose fallback arm is a lossless FP16
 *    constant (+0.0, -0.0, or normal finite value), undef, or matching
 *    conversion. When float-controls preserve FP16 denorms and prevent
 *    narrowing texture returns to FP16, the trailing `f2f16` inside the `then`
 *    arm otherwise forces a full texture latency stall before the arm can exit.
 *
 * 2. On compute shaders, hoisting independent unconditional texture fetches
 *    (and their bounded pure coordinate slices) across intervening
 *    side-effect-free `if`s inside the same CF list so they overlap with
 *    earlier textures without speculating any lane.
 *
 * 3. Sinking pure-ALU consumers of texture results across consecutive
 *    side-effect-free guarded texture `if`s inside the same CF list, bounded
 *    by both a per-window sample-count / result-size budget and per-block live
 *    register pressure so we overlap independent texture fetches across AGX3
 *    scoreboard slots without raising peak register pressure or inducing
 *    spills.
 *
 * 4. On compute shaders, splitting adjacent pairs of independent guarded
 *    texture `if`s (flat or single-level nested) into fetch-only `if`s
 *    followed by consumer `if`s under identical lane predicates, with
 *    scalarized read-channel merge phis and greedy cut-shrinking to stay
 *    within the live-register ceiling.
 */

#define AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS  12u
#define AGX_NIR_FRAG_SAMPLE_SINK_HALVES   48u
#define AGX_NIR_FRAG_SAMPLE_MIN_CEILING   80u
#define AGX_NIR_FRAG_SAMPLE_MAX_CEILING   120u
#define AGX_NIR_FRAG_SAMPLE_RA_HEADROOM   16u
#define AGX_NIR_HOIST_MAX_SLICE_OPS       32u
#define AGX_NIR_HOIST_MAX_COORD_ALU       16u
#define AGX_NIR_HOIST_MAX_TEXS            8u
#define AGX_NIR_HOIST_MIN_ALU             8u
#define AGX_NIR_SPLIT_MAX_TEXS            4u
#define AGX_NIR_SPLIT_MIN_USE_ALU         8u
#define AGX_NIR_SPLIT_MAX_MID_ALU         16u
#define AGX_NIR_SPLIT_MAX_CARRIED         16u
#define AGX_NIR_SPLIT_MAX_ITERS           8u

#define FRAG_SAMPLE_DEPENDENT 1u
#define SPLIT_IN_FETCH        2u
#define SPLIT_TEX_DEP         4u

static inline unsigned
def_halves(const nir_def *def)
{
   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

static inline unsigned
used_def_halves(const nir_def *def)
{
   nir_component_mask_t mask = nir_def_components_read(def);
   unsigned comps = util_bitcount(mask);
   return comps * DIV_ROUND_UP(def->bit_size, 16);
}

static bool
def_uses_gpr(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return false;
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_preamble)
      return false;
   return true;
}

static bool
instr_blocks_tex_sink(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
   case nir_instr_type_tex:
      return false;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      if (!(flags & NIR_INTRINSIC_CAN_ELIMINATE))
         return true;
      switch (intr->intrinsic) {
      case nir_intrinsic_barrier:
      case nir_intrinsic_intersect_ray_agx:
      case nir_intrinsic_continue_ray_agx:
      case nir_intrinsic_enter_query_agx:
      case nir_intrinsic_intersect_ray_gen1_agx:
      case nir_intrinsic_continue_ray_gen1_agx:
      case nir_intrinsic_rt_scs_barrier_agx:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
         return true;
      default:
         return false;
      }
   }
   default:
      return true;
   }
}

static bool
block_blocks_tex_sink(const nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr_blocks_tex_sink(instr))
         return true;
   }
   return false;
}

/* A flat single-level `if` containing at least one texture instruction and no
 * side effects, barriers, discards, or control-flow exits. */
static bool
is_crossable_tex_if(nir_if *nif, bool check_reachable)
{
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   if (check_reachable &&
       (nir_block_is_unreachable(then_blk) ||
        nir_block_is_unreachable(else_blk)))
      return false;

   bool has_tex = false;
   nir_foreach_instr(instr, then_blk) {
      if (instr_blocks_tex_sink(instr))
         return false;
      if (instr->type == nir_instr_type_tex)
         has_tex = true;
   }
   nir_foreach_instr(instr, else_blk) {
      if (instr_blocks_tex_sink(instr))
         return false;
      if (instr->type == nir_instr_type_tex)
         has_tex = true;
   }

   return has_tex;
}

static bool
is_f2f16_op(nir_op op)
{
   return op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz;
}

/* True iff converting FP16 `h` -> FP32 -> FP16 produces the exact bit pattern
 * `h` under every IEEE-754 rounding mode and denorm mode (preserve or FTZ). */
static bool
is_exact_roundtrip_f16(uint16_t h)
{
   const unsigned exp = (h >> 10) & 0x1fu;
   const unsigned mant = h & 0x3ffu;
   if (exp == 0x1fu)
      return false; /* NaN / Inf */
   if (exp == 0 && mant != 0)
      return false; /* Subnormal: could flush under FTZ */
   return true;     /* +0.0, -0.0, or normal finite FP16 */
}

struct f2f16_phi_cand {
   nir_alu_instr *conv;
   nir_alu_instr *other_conv;
   nir_phi_instr *phi;
   nir_def *tex_src;
   uint8_t tex_swiz;
   bool other_is_const;
   bool other_is_undef;
   uint16_t const_h;
};

static bool
match_f2f16_phi_use(nir_alu_instr *conv, nir_block *arm_blk,
                    nir_block *other_blk, nir_block *merge,
                    struct f2f16_phi_cand *out)
{
   if (!is_f2f16_op(conv->op) || conv->def.bit_size != 16 ||
       conv->def.num_components != 1 || conv->src[0].src.ssa->bit_size != 32)
      return false;

   if (!list_is_singular(&conv->def.uses) || nir_def_used_by_if(&conv->def))
      return false;

   nir_src *use = list_first_entry(&conv->def.uses, nir_src, use_link);
   nir_instr *use_instr = nir_src_use_instr(use);
   if (use_instr->type != nir_instr_type_phi || use_instr->block != merge)
      return false;

   nir_phi_instr *phi = nir_instr_as_phi(use_instr);
   if (phi->def.bit_size != 16 || phi->def.num_components != 1)
      return false;

   nir_def *arm_val = NULL;
   nir_def *other_val = NULL;
   unsigned nsrcs = 0;
   nir_foreach_phi_src(psrc, phi) {
      nsrcs++;
      if (psrc->pred == arm_blk)
         arm_val = psrc->src.ssa;
      else if (psrc->pred == other_blk)
         other_val = psrc->src.ssa;
   }
   if (nsrcs != 2 || arm_val != &conv->def || !other_val)
      return false;

   memset(out, 0, sizeof(*out));
   out->conv = conv;
   out->phi = phi;
   out->tex_src = conv->src[0].src.ssa;
   out->tex_swiz = conv->src[0].swizzle[0];

   nir_instr *other_instr = nir_def_instr(other_val);
   if (other_instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(other_instr);
      uint16_t h = lc->value[0].u16;
      if (!is_exact_roundtrip_f16(h))
         return false;
      out->other_is_const = true;
      out->const_h = h;
      return true;
   }

   if (other_instr->type == nir_instr_type_undef) {
      out->other_is_undef = true;
      return true;
   }

   if (other_instr->type == nir_instr_type_alu &&
       other_instr->block == other_blk) {
      nir_alu_instr *oconv = nir_instr_as_alu(other_instr);
      if (oconv->op == conv->op &&
          oconv->fp_math_ctrl == conv->fp_math_ctrl &&
          oconv->src[0].src.ssa->bit_size == 32 &&
          list_is_singular(&oconv->def.uses) &&
          !nir_def_used_by_if(&oconv->def)) {
         out->other_conv = oconv;
         return true;
      }
   }

   return false;
}

static bool
sink_tex_f2f16_in_if(nir_function_impl *impl, nir_if *nif,
                     const unsigned *block_live, unsigned ceiling)
{
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   if (!merge || nir_block_is_unreachable(merge))
      return false;

   bool progress = false;
   nir_block *arms[2] = {then_blk, else_blk};
   for (unsigned a = 0; a < 2; ++a) {
      nir_block *arm_blk = arms[a];
      nir_block *other_blk = arms[1 - a];
      if (block_live[arm_blk->index] >= ceiling)
         continue;

      nir_tex_instr *texs[16];
      unsigned nr_tex = 0;
      nir_foreach_instr(instr, arm_blk) {
         if (instr->type == nir_instr_type_tex && nr_tex < ARRAY_SIZE(texs))
            texs[nr_tex++] = nir_instr_as_tex(instr);
      }

      for (unsigned t = 0; t < nr_tex; ++t) {
         nir_tex_instr *tex = texs[t];
         if (tex->def.bit_size != 32 || nir_def_used_by_if(&tex->def))
            continue;

         /* Every use of `tex` inside `arm_blk` must be either a matching
          * `f2f16* -> phi(merge)` or a pure scalar channel `mov` feeding one.
          * If any other instruction in `arm_blk` consumes `tex`, `arm_blk`
          * already waits for `tex` internally. */
         struct f2f16_phi_cand cands[8];
         unsigned nr_cands = 0;
         bool ok = true;

         nir_foreach_use(use, &tex->def) {
            nir_instr *u = nir_src_use_instr(use);
            if (u->block != arm_blk) {
               if (u->type == nir_instr_type_phi && u->block == merge)
                  continue;
               ok = false;
               break;
            }
            if (u->type != nir_instr_type_alu) {
               ok = false;
               break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(u);
            if (alu->op == nir_op_mov && alu->def.num_components == 1) {
               /* Pure scalar extract feeding either merge phi or f2f16->phi. */
               if (nir_def_used_by_if(&alu->def)) {
                  ok = false;
                  break;
               }
               nir_foreach_use(mu, &alu->def) {
                  nir_instr *mui = nir_src_use_instr(mu);
                  if (mui->type == nir_instr_type_phi && mui->block == merge)
                     continue;
                  if (mui->type == nir_instr_type_alu &&
                      mui->block == arm_blk && nr_cands < ARRAY_SIZE(cands) &&
                      match_f2f16_phi_use(nir_instr_as_alu(mui), arm_blk,
                                          other_blk, merge,
                                          &cands[nr_cands])) {
                     cands[nr_cands].tex_src = &tex->def;
                     cands[nr_cands].tex_swiz = alu->src[0].swizzle[0];
                     nr_cands++;
                  } else {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
            } else if (nr_cands < ARRAY_SIZE(cands) &&
                       match_f2f16_phi_use(alu, arm_blk, other_blk, merge,
                                           &cands[nr_cands])) {
               nr_cands++;
            } else {
               ok = false;
               break;
            }
         }

         if (!ok || nr_cands == 0)
            continue;

         /* Widening each converted channel from 16-bit to 32-bit adds +1 half
          * across the merge point until `f2f16` runs. */
         if (block_live[arm_blk->index] + nr_cands > ceiling)
            continue;

         for (unsigned c = 0; c < nr_cands; ++c) {
            struct f2f16_phi_cand *cd = &cands[c];
            nir_builder b = nir_builder_create(impl);

            /* Produce scalar 32-bit value in arm_blk (coalesced by RA). */
            b.cursor = nir_before_instr(&cd->conv->instr);
            nir_def *arm_f32 = cd->tex_src->num_components == 1
                                  ? cd->tex_src
                                  : nir_channel(&b, cd->tex_src, cd->tex_swiz);

            /* Produce matching 32-bit value for other_blk. */
            nir_def *other_f32 = NULL;
            if (cd->other_is_const) {
               b.cursor = nir_before_cf_node(&nif->cf_node);
               other_f32 = nir_imm_float(&b, _mesa_half_to_float(cd->const_h));
            } else if (cd->other_is_undef) {
               b.cursor = nir_before_cf_node(&nif->cf_node);
               other_f32 = nir_undef(&b, 1, 32);
            } else {
               b.cursor = nir_before_instr(&cd->other_conv->instr);
               nir_def *osrc = cd->other_conv->src[0].src.ssa;
               other_f32 =
                  osrc->num_components == 1
                     ? osrc
                     : nir_channel(&b, osrc, cd->other_conv->src[0].swizzle[0]);
            }

            nir_phi_instr *phi32 = nir_phi_instr_create(impl->function->shader);
            nir_def_init(&phi32->instr, &phi32->def, 1, 32);
            nir_phi_instr_add_src(phi32, arm_blk, arm_f32);
            nir_phi_instr_add_src(phi32, other_blk, other_f32);
            nir_instr_insert(nir_before_instr(&cd->phi->instr), &phi32->instr);

            b.cursor = nir_after_phis(merge);
            nir_alu_instr *new_conv =
               nir_alu_instr_create(impl->function->shader, cd->conv->op);
            new_conv->fp_math_ctrl = cd->conv->fp_math_ctrl;
            new_conv->src[0].src = nir_src_for_ssa(&phi32->def);
            nir_def_init(&new_conv->instr, &new_conv->def, 1, 16);
            nir_builder_instr_insert(&b, &new_conv->instr);

            nir_def_rewrite_uses(&cd->phi->def, &new_conv->def);
            nir_instr_remove(&cd->phi->instr);
            nir_instr_remove(&cd->conv->instr);
            if (cd->other_conv)
               nir_instr_remove(&cd->other_conv->instr);
            progress = true;
         }
      }
   }

   return progress;
}

static bool
src_is_independent(nir_src *src, void *data)
{
   return (nir_def_instr(src->ssa)->pass_flags & FRAG_SAMPLE_DEPENDENT) == 0;
}

static unsigned
live_def_halves_in_set(const nir_def *def, struct u_sparse_bitset *live)
{
   if (!def_uses_gpr(def))
      return 0;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec(alu->op)) {
         /* Vector pack ops are zero-cost aliases of their scalar components in
          * AGX. Only charge components whose GPR source is not already live in
          * the same set (and not a constant/preamble). */
         const nir_component_mask_t read_mask = nir_def_components_read(def);
         const unsigned comp_h = DIV_ROUND_UP(def->bit_size, 16);
         const nir_def *seen_defs[NIR_MAX_VEC_COMPONENTS];
         uint8_t seen_swiz[NIR_MAX_VEC_COMPONENTS];
         unsigned nr_seen = 0;
         unsigned halves = 0;
         for (unsigned c = 0; c < def->num_components; ++c) {
            if (!(read_mask & BITFIELD_BIT(c)))
               continue;
            const nir_def *sd = alu->src[c].src.ssa;
            const uint8_t sw = alu->src[c].swizzle[0];
            if (!def_uses_gpr(sd) || u_sparse_bitset_test(live, sd->index))
               continue;
            bool dup = false;
            for (unsigned k = 0; k < nr_seen; ++k) {
               if (seen_defs[k] == sd && seen_swiz[k] == sw) {
                  dup = true;
                  break;
               }
            }
            if (!dup && nr_seen < ARRAY_SIZE(seen_defs)) {
               seen_defs[nr_seen] = sd;
               seen_swiz[nr_seen] = sw;
               nr_seen++;
               halves += comp_h;
            }
         }
         return halves;
      }
   }

   return used_def_halves(def);
}

struct block_live_scan {
   uint32_t *gen;
   uint32_t cur_gen;
   unsigned cur_h;
};

static void
add_live_def_halves(struct block_live_scan *s, const nir_def *def,
                    unsigned depth)
{
   if (!def || !def_uses_gpr(def))
      return;

   const nir_instr *instr = nir_def_instr(def);
   if (depth < 4 && instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_is_vec(alu->op)) {
         const nir_component_mask_t read_mask = nir_def_components_read(def);
         for (unsigned c = 0; c < def->num_components; ++c) {
            if (read_mask & BITFIELD_BIT(c))
               add_live_def_halves(s, alu->src[c].src.ssa, depth + 1);
         }
         return;
      }
   }

   if (s->gen[def->index] != s->cur_gen) {
      s->gen[def->index] = s->cur_gen;
      s->cur_h += used_def_halves(def);
   }
}

static bool
add_live_src_halves(nir_src *src, void *data)
{
   add_live_def_halves(data, src->ssa, 0);
   return true;
}

/* Compute per-block live GPR half-register counts and SSA def table.
 * When `exact_live` is set (compute shaders), also sweep each block backwards
 * so intra-block live peaks (e.g. multiple concurrent texture results consumed
 * inside a single block) are reflected in `block_live[b]` and the returned
 * shader peak. */
static unsigned
compute_block_live_halves(nir_function_impl *impl, const nir_def **defs,
                          unsigned *block_live, bool exact_live)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   uint32_t *scan_gen =
      exact_live ? rzalloc_array(defs, uint32_t, impl->ssa_alloc) : NULL;
   uint32_t next_gen = 0;

   unsigned peak = 0;
   nir_foreach_block(block, impl) {
      unsigned in_h = 0, out_h = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, idx) {
         if (idx < impl->ssa_alloc && defs[idx]) {
            if (exact_live)
               in_h += live_def_halves_in_set(defs[idx], &block->live_in);
            else if (def_uses_gpr(defs[idx]))
               in_h += def_halves(defs[idx]);
         }
      }
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, idx) {
         if (idx < impl->ssa_alloc && defs[idx]) {
            if (exact_live)
               out_h += live_def_halves_in_set(defs[idx], &block->live_out);
            else if (def_uses_gpr(defs[idx]))
               out_h += def_halves(defs[idx]);
         }
      }
      unsigned h = MAX2(in_h, out_h);

      if (exact_live) {
         struct block_live_scan scan = {
            .gen = scan_gen,
            .cur_gen = ++next_gen,
            .cur_h = 0,
         };
         U_SPARSE_BITSET_FOREACH_SET(&block->live_out, idx) {
            if (idx < impl->ssa_alloc && defs[idx])
               add_live_def_halves(&scan, defs[idx], 0);
         }
         nir_if *nif = nir_block_get_following_if(block);
         if (nif)
            add_live_def_halves(&scan, nif->condition.ssa, 0);
         if (scan.cur_h > h)
            h = scan.cur_h;

         nir_foreach_instr_reverse(instr, block) {
            if (instr->type == nir_instr_type_phi)
               break;
            if (instr->type == nir_instr_type_alu &&
                nir_op_is_vec(nir_instr_as_alu(instr)->op))
               continue;

            nir_def *def = nir_instr_def(instr);
            if (def && def_uses_gpr(def)) {
               const unsigned dh = used_def_halves(def);
               if (scan.gen[def->index] == scan.cur_gen) {
                  if (scan.cur_h > h)
                     h = scan.cur_h;
                  scan.gen[def->index] = 0;
                  scan.cur_h -= dh;
               } else if (scan.cur_h + dh > h) {
                  h = scan.cur_h + dh;
               }
            }
            nir_foreach_src(instr, add_live_src_halves, &scan);
            if (scan.cur_h > h)
               h = scan.cur_h;
         }
      }

      block_live[block->index] = h;
      if (h > peak)
         peak = h;
   }
   return peak;
}

static unsigned
compute_def_live_end_in_window(const nir_def *def, nir_block *win_end)
{
   if (u_sparse_bitset_test(&win_end->live_out, def->index))
      return win_end->index;

   unsigned max_idx = nir_def_instr(def)->block->index;
   nir_foreach_use_including_if(use, def) {
      nir_block *ub = nir_src_get_block(use);
      if (ub->index > max_idx)
         max_idx = ub->index;
   }
   return MIN2(max_idx, win_end->index);
}

/* Sink pure-ALU texture consumers across a contiguous window of guarded
 * texture `if`s: top_blocks[0], ifs[0], top_blocks[1], ..., ifs[nr_ifs-1],
 * top_blocks[nr_ifs]. */
static bool
sink_tex_window(nir_function_impl *impl, nir_block **top_blocks,
                nir_if **ifs, unsigned nr_ifs, unsigned *block_live,
                unsigned *def_live_end, unsigned *def_live_gen,
                unsigned *live_gen, unsigned ceiling)
{
   assert(nr_ifs >= 2);
   nir_block *win_start = top_blocks[0];
   nir_block *win_end = top_blocks[nr_ifs];

   /* Reset pass_flags inside the window. */
   for (unsigned i = 0; i <= nr_ifs; ++i) {
      nir_foreach_instr(instr, top_blocks[i])
         instr->pass_flags = 0;
      if (i < nr_ifs) {
         nir_foreach_instr(instr, nir_if_first_then_block(ifs[i]))
            instr->pass_flags = 0;
         nir_foreach_instr(instr, nir_if_first_else_block(ifs[i]))
            instr->pass_flags = 0;
      }
   }

   /* Mark textures inside the window. For compute shaders, prioritize guarded
    * `ifs[0..nr_ifs-2]` and `top_blocks[1..nr_ifs-1]` over `top_blocks[0]` and
    * charge only read channels so a large batch in `top_blocks[0]` cannot
    * starve guarded textures. */
   const bool is_compute =
      impl->function->shader->info.stage == MESA_SHADER_COMPUTE;
   unsigned budget = AGX_NIR_FRAG_SAMPLE_SINK_HALVES;
   bool any_marked = false;
   if (is_compute) {
      for (unsigned pass = 0; pass < 2; ++pass) {
         for (unsigned i = 0; i < nr_ifs; ++i) {
            nir_block *scan[3] = {
               (pass == 0 && i > 0) ||
                     (pass == 1 && i == 0 &&
                      !block_blocks_tex_sink(top_blocks[0]))
                  ? top_blocks[i]
                  : NULL,
               (pass == 0 && i + 1 < nr_ifs) ? nir_if_first_then_block(ifs[i])
                                             : NULL,
               (pass == 0 && i + 1 < nr_ifs) ? nir_if_first_else_block(ifs[i])
                                             : NULL,
            };
            for (unsigned s = 0; s < 3; ++s) {
               if (!scan[s])
                  continue;
               nir_foreach_instr(instr, scan[s]) {
                  if (instr->type != nir_instr_type_tex)
                     continue;
                  const unsigned halves =
                     used_def_halves(&nir_instr_as_tex(instr)->def);
                  if (halves == 0 || halves > budget)
                     continue;
                  budget -= halves;
                  instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
                  any_marked = true;
               }
            }
         }
      }
   } else {
      for (unsigned i = 0; i < nr_ifs; ++i) {
         nir_block *scan[3] = {
            (i == 0 && block_blocks_tex_sink(top_blocks[0])) ? NULL
                                                             : top_blocks[i],
            i + 1 < nr_ifs ? nir_if_first_then_block(ifs[i]) : NULL,
            i + 1 < nr_ifs ? nir_if_first_else_block(ifs[i]) : NULL,
         };
         for (unsigned s = 0; s < 3; ++s) {
            if (!scan[s])
               continue;
            nir_foreach_instr(instr, scan[s]) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               const unsigned halves =
                  def_halves(&nir_instr_as_tex(instr)->def);
               if (halves > budget)
                  continue;
               budget -= halves;
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
               any_marked = true;
            }
         }
      }
   }

   if (!any_marked)
      return false;

   /* Propagate FRAG_SAMPLE_DEPENDENT through phis and pure ALU in forward
    * topological order across the window (DAG, single pass suffices!). */
   for (unsigned i = 0; i < nr_ifs; ++i) {
      nir_block *arm_blks[2] = {
         nir_if_first_then_block(ifs[i]),
         nir_if_first_else_block(ifs[i]),
      };
      for (unsigned a = 0; a < 2; ++a) {
         nir_foreach_instr(instr, arm_blks[a]) {
            if (instr->pass_flags & FRAG_SAMPLE_DEPENDENT)
               continue;
            if (instr->type == nir_instr_type_alu &&
                !nir_foreach_src(instr, src_is_independent, NULL))
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
         }
      }
      if (i + 1 < nr_ifs) {
         nir_foreach_instr(instr, top_blocks[i + 1]) {
            if (instr->pass_flags & FRAG_SAMPLE_DEPENDENT)
               continue;
            if ((instr->type == nir_instr_type_alu ||
                 instr->type == nir_instr_type_phi) &&
                !nir_foreach_src(instr, src_is_independent, NULL))
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
         }
      }
   }

   /* Lazily initialize def_live_end for defs referenced inside this window. */
   const unsigned gen = ++(*live_gen);
   for (unsigned i = 1; i < nr_ifs; ++i) {
      nir_foreach_instr(instr, top_blocks[i]) {
         if (instr->type != nir_instr_type_alu ||
             !(instr->pass_flags & FRAG_SAMPLE_DEPENDENT))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (def_live_gen[alu->def.index] != gen) {
            def_live_gen[alu->def.index] = gen;
            def_live_end[alu->def.index] =
               compute_def_live_end_in_window(&alu->def, win_end);
         }
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (def_uses_gpr(sd) && def_live_gen[sd->index] != gen) {
               def_live_gen[sd->index] = gen;
               def_live_end[sd->index] =
                  compute_def_live_end_in_window(sd, win_end);
            }
         }
      }
   }

   /* Consumers first: walk top_blocks[nr_ifs-1 .. 1] and instructions in
    * reverse so producers follow sunk consumers in one pass. */
   bool progress = false;
   for (unsigned i = nr_ifs - 1; i >= 1; --i) {
      nir_block *from = top_blocks[i];
      nir_foreach_instr_reverse_safe(instr, from) {
         if (instr->type != nir_instr_type_alu ||
             !(instr->pass_flags & FRAG_SAMPLE_DEPENDENT))
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         nir_block *lca = NULL;
         bool has_unreachable = false;
         nir_foreach_use_including_if(use, &alu->def) {
            nir_block *ub = nir_src_get_block(use);
            if (nir_block_is_unreachable(ub)) {
               has_unreachable = true;
               break;
            }
            lca = nir_dominance_lca(lca, ub);
         }
         if (has_unreachable || !lca)
            continue;

         /* Find the latest top_blocks[t] (i < t <= nr_ifs) that dominates lca. */
         unsigned max_t = 0;
         for (unsigned t = nr_ifs; t > i; --t) {
            if (nir_block_dominates(top_blocks[t], lca)) {
               max_t = t;
               break;
            }
         }
         if (!max_t)
            continue;

         /* Deduplicate GPR sources of `alu`. */
         const nir_def *gpr_srcs[NIR_MAX_VEC_COMPONENTS];
         unsigned nr_gpr_srcs = 0;
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (!def_uses_gpr(sd))
               continue;
            bool dup = false;
            for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
               if (gpr_srcs[k] == sd) {
                  dup = true;
                  break;
               }
            }
            if (!dup && nr_gpr_srcs < ARRAY_SIZE(gpr_srcs))
               gpr_srcs[nr_gpr_srcs++] = sd;
         }

         const unsigned def_h = def_uses_gpr(&alu->def) ? def_halves(&alu->def) : 0;

         /* Pick the furthest target top_blocks[t] (down from max_t to i+1)
          * that keeps every intermediate block within `ceiling`. */
         unsigned chosen_t = 0;
         for (unsigned t = max_t; t > i; --t) {
            nir_block *to = top_blocks[t];
            bool fits = true;
            for (unsigned b = from->index + 1; b < to->index; ++b) {
               int new_live = (int)block_live[b] - (int)def_h;
               for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
                  if (b > def_live_end[gpr_srcs[k]->index])
                     new_live += (int)def_halves(gpr_srcs[k]);
               }
               if (new_live > (int)ceiling) {
                  fits = false;
                  break;
               }
            }
            if (fits) {
               chosen_t = t;
               break;
            }
         }

         if (!chosen_t)
            continue;

         nir_block *to = top_blocks[chosen_t];
         assert(nir_block_dominates(from, to));

         /* Update exact per-block live counts and source live ends. */
         for (unsigned b = from->index + 1; b < to->index; ++b) {
            int new_live = (int)block_live[b] - (int)def_h;
            for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
               if (b > def_live_end[gpr_srcs[k]->index])
                  new_live += (int)def_halves(gpr_srcs[k]);
            }
            block_live[b] = new_live > 0 ? (unsigned)new_live : 0u;
         }
         for (unsigned k = 0; k < nr_gpr_srcs; ++k) {
            if (to->index > def_live_end[gpr_srcs[k]->index])
               def_live_end[gpr_srcs[k]->index] = to->index;
         }

         nir_instr_remove(instr);
         nir_instr_insert(nir_after_phis(to), instr);
         progress = true;
      }
   }

   (void)win_start;
   return progress;
}

static bool
collect_and_sink_f2f16_in_list(nir_function_impl *impl, struct exec_list *list,
                               const unsigned *block_live, unsigned ceiling)
{
   bool progress = false;

   /* Recurse into nested CF lists first. */
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= collect_and_sink_f2f16_in_list(impl, &nif->then_list,
                                                    block_live, ceiling);
         progress |= collect_and_sink_f2f16_in_list(impl, &nif->else_list,
                                                    block_live, ceiling);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop))
            progress |= collect_and_sink_f2f16_in_list(impl, &loop->body,
                                                       block_live, ceiling);
      }
   }

   /* Pull `f2f16` out of crossable texture `if`s that belong to a run of >= 2
    * consecutive crossable texture `if`s (every `if` before the last one in
    * each run can overlap with a following texture `if`). */
   struct util_dynarray run = {0};
   util_dynarray_init(&run, NULL);

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (block_blocks_tex_sink(blk)) {
            unsigned n = util_dynarray_num_elements(&run, nir_if *);
            if (n >= 2) {
               nir_if **arr = run.data;
               for (unsigned i = 0; i + 1 < n; ++i)
                  progress |= sink_tex_f2f16_in_if(impl, arr[i], block_live,
                                                   ceiling);
            }
            util_dynarray_clear(&run);
         }
      } else if (node->type == nir_cf_node_if &&
                 is_crossable_tex_if(nir_cf_node_as_if(node), true)) {
         nir_if *nif = nir_cf_node_as_if(node);
         util_dynarray_append(&run, nif);
      } else {
         unsigned n = util_dynarray_num_elements(&run, nir_if *);
         if (n >= 2) {
            nir_if **arr = run.data;
            for (unsigned i = 0; i + 1 < n; ++i)
               progress |=
                  sink_tex_f2f16_in_if(impl, arr[i], block_live, ceiling);
         }
         util_dynarray_clear(&run);
      }
   }

   unsigned n = util_dynarray_num_elements(&run, nir_if *);
   if (n >= 2) {
      nir_if **arr = run.data;
      for (unsigned i = 0; i + 1 < n; ++i)
         progress |= sink_tex_f2f16_in_if(impl, arr[i], block_live, ceiling);
   }

   util_dynarray_fini(&run);
   return progress;
}

static bool
sink_runs_in_list(nir_function_impl *impl, struct exec_list *list,
                  unsigned *block_live, unsigned *def_live_end,
                  unsigned *def_live_gen, unsigned *live_gen, unsigned ceiling)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= sink_runs_in_list(impl, &nif->then_list, block_live,
                                       def_live_end, def_live_gen, live_gen,
                                       ceiling);
         progress |= sink_runs_in_list(impl, &nif->else_list, block_live,
                                       def_live_end, def_live_gen, live_gen,
                                       ceiling);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop))
            progress |= sink_runs_in_list(impl, &loop->body, block_live,
                                          def_live_end, def_live_gen, live_gen,
                                          ceiling);
      }
   }

   nir_if *win_ifs[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS];
   nir_block *win_blocks[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS + 1];
   unsigned nr_ifs = 0;
   nir_block *last_block = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (nr_ifs > 0)
            win_blocks[nr_ifs] = blk;
         if (block_blocks_tex_sink(blk)) {
            if (nr_ifs >= 2)
               progress |=
                  sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                                  def_live_end, def_live_gen, live_gen,
                                  ceiling);
            nr_ifs = 0;
         } else if (nr_ifs == AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS) {
            progress |=
               sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                               def_live_end, def_live_gen, live_gen, ceiling);
            nr_ifs = 0;
         }
         last_block = blk;
      } else if (node->type == nir_cf_node_if && last_block &&
                 is_crossable_tex_if(nir_cf_node_as_if(node), true)) {
         if (nr_ifs == 0)
            win_blocks[0] = last_block;
         win_ifs[nr_ifs++] = nir_cf_node_as_if(node);
      } else {
         if (nr_ifs >= 2)
            progress |=
               sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                               def_live_end, def_live_gen, live_gen, ceiling);
         nr_ifs = 0;
         last_block = NULL;
      }
   }

   if (nr_ifs >= 2)
      progress |= sink_tex_window(impl, win_blocks, win_ifs, nr_ifs, block_live,
                                  def_live_end, def_live_gen, live_gen,
                                  ceiling);

   return progress;
}

static bool
is_side_effect_free_cf_list(struct exec_list *list, bool check_reachable);

static bool
is_side_effect_free_if(nir_if *nif, bool check_reachable)
{
   return is_side_effect_free_cf_list(&nif->then_list, check_reachable) &&
          is_side_effect_free_cf_list(&nif->else_list, check_reachable);
}

static bool
is_side_effect_free_cf_list(struct exec_list *list, bool check_reachable)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (check_reachable && nir_block_is_unreachable(blk))
            return false;
         if (block_blocks_tex_sink(blk))
            return false;
      } else if (node->type == nir_cf_node_if) {
         if (!is_side_effect_free_if(nir_cf_node_as_if(node), check_reachable))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

static void
cf_list_tex_and_alu_stats(struct exec_list *list, bool *has_tex,
                          unsigned *alu_count)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex)
               *has_tex = true;
            else if (instr->type == nir_instr_type_alu)
               (*alu_count)++;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         cf_list_tex_and_alu_stats(&nif->then_list, has_tex, alu_count);
         cf_list_tex_and_alu_stats(&nif->else_list, has_tex, alu_count);
      }
   }
}

static bool
instr_is_pure_coord_op(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
      case nir_intrinsic_hk_border_sampler_agx:
         return true;
      case nir_intrinsic_load_constant_agx:
         return (nir_intrinsic_access(intr) &
                 (ACCESS_COHERENT | ACCESS_VOLATILE)) == 0;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

struct hoist_slice_ctx {
   nir_block *target;
   nir_instr *ops[AGX_NIR_HOIST_MAX_SLICE_OPS];
   unsigned nr_ops;
   unsigned nr_alu;
   bool ok;
};

static bool
collect_hoist_slice_src(nir_src *src, void *data)
{
   struct hoist_slice_ctx *ctx = data;
   if (!ctx->ok)
      return false;

   nir_instr *def_instr = nir_def_instr(src->ssa);
   nir_block *db = def_instr->block;

   if (db == ctx->target) {
      if (def_instr->pass_flags & FRAG_SAMPLE_DEPENDENT) {
         ctx->ok = false;
         return false;
      }
      return true;
   }

   if (nir_block_dominates(db, ctx->target))
      return true;

   for (unsigned k = 0; k < ctx->nr_ops; ++k) {
      if (ctx->ops[k] == def_instr)
         return true;
   }

   if (!instr_is_pure_coord_op(def_instr) ||
       ctx->nr_ops >= AGX_NIR_HOIST_MAX_SLICE_OPS) {
      ctx->ok = false;
      return false;
   }

   if (!nir_foreach_src(def_instr, collect_hoist_slice_src, ctx)) {
      ctx->ok = false;
      return false;
   }

   if (ctx->nr_ops >= AGX_NIR_HOIST_MAX_SLICE_OPS) {
      ctx->ok = false;
      return false;
   }
   if (def_instr->type == nir_instr_type_alu) {
      if (ctx->nr_alu >= AGX_NIR_HOIST_MAX_COORD_ALU) {
         ctx->ok = false;
         return false;
      }
      ctx->nr_alu++;
   }
   ctx->ops[ctx->nr_ops++] = def_instr;
   return true;
}

static bool
op_has_external_use(const nir_instr *op, const struct hoist_slice_ctx *ctx,
                    const nir_tex_instr *tex)
{
   const nir_def *def = nir_instr_def((nir_instr *)op);
   if (!def || !def_uses_gpr(def))
      return false;
   if (nir_def_used_by_if(def))
      return true;
   nir_foreach_use(use, def) {
      nir_instr *ui = nir_src_use_instr(use);
      if (ui == &tex->instr)
         continue;
      bool in_slice = false;
      for (unsigned k = 0; k < ctx->nr_ops; ++k) {
         if (ctx->ops[k] == ui) {
            in_slice = true;
            break;
         }
      }
      if (!in_slice)
         return true;
   }
   return false;
}

/* Hoist independent unconditional texture fetches from `top_blocks[1..nr_ifs]`
 * across intervening side-effect-free `if`s into earlier `top_blocks[t]` so
 * they overlap with earlier textures and hide fetch latency behind the
 * intervening `if` ALU without speculating any lane. */
static bool
hoist_uncond_tex_window(nir_block **top_blocks, nir_if **ifs, unsigned nr_ifs,
                        unsigned *block_live, unsigned ceiling)
{
   assert(nr_ifs >= 1);

   bool block_has_tail_tex[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS + 1] = {false};
   unsigned block_alu[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS + 1] = {0};
   bool if_has_tex[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS] = {false};
   unsigned if_alu[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS] = {0};

   /* Mark instructions in each candidate target block that depend on a texture
    * in that same block (after any blocking instruction in `top_blocks[0]`),
    * and record tail texture / ALU stats across the window. */
   for (unsigned i = 0; i < nr_ifs; ++i) {
      bool tail_tex = false;
      nir_foreach_instr(instr, top_blocks[i]) {
         instr->pass_flags = 0;
         if (instr_blocks_tex_sink(instr)) {
            tail_tex = false;
            continue;
         }
         if (instr->type == nir_instr_type_tex) {
            instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
            tail_tex = true;
         } else if (instr->type == nir_instr_type_alu) {
            block_alu[i]++;
            if (!nir_foreach_src(instr, src_is_independent, NULL))
               instr->pass_flags = FRAG_SAMPLE_DEPENDENT;
         }
      }
      block_has_tail_tex[i] = tail_tex;
      cf_list_tex_and_alu_stats(&ifs[i]->then_list, &if_has_tex[i], &if_alu[i]);
      cf_list_tex_and_alu_stats(&ifs[i]->else_list, &if_has_tex[i], &if_alu[i]);
   }

   unsigned hoisted_texs = 0;
   unsigned hoisted_halves = 0;
   bool progress = false;

   for (unsigned i = 1; i <= nr_ifs; ++i) {
      nir_block *from = top_blocks[i];
      if (nir_block_is_unreachable(from))
         continue;

      nir_foreach_instr_safe(instr, from) {
         if (instr_blocks_tex_sink(instr))
            break;
         if (instr->type != nir_instr_type_tex)
            continue;
         if (hoisted_texs >= AGX_NIR_HOIST_MAX_TEXS)
            break;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         const unsigned tex_h = used_def_halves(&tex->def);
         if (tex_h == 0 ||
             hoisted_halves + tex_h > AGX_NIR_FRAG_SAMPLE_SINK_HALVES)
            continue;

         for (unsigned t = 0; t < i; ++t) {
            nir_block *target = top_blocks[t];
            if (nir_block_is_unreachable(target) ||
                nir_block_ends_in_jump(target))
               continue;

            bool overlap_tex = block_has_tail_tex[t];
            unsigned crossed_alu = 0;
            for (unsigned j = t; j < i; ++j) {
               overlap_tex |= if_has_tex[j];
               crossed_alu += if_alu[j];
               if (j > t)
                  crossed_alu += block_alu[j];
            }
            if (!overlap_tex && crossed_alu < AGX_NIR_HOIST_MIN_ALU)
               continue;

            struct hoist_slice_ctx ctx = {
               .target = target,
               .nr_ops = 0,
               .ok = true,
            };
            if (!nir_foreach_src(&tex->instr, collect_hoist_slice_src, &ctx) ||
                !ctx.ok)
               continue;

            bool ext_use[AGX_NIR_HOIST_MAX_SLICE_OPS] = {false};
            unsigned ext_h[AGX_NIR_HOIST_MAX_SLICE_OPS] = {0};
            unsigned ext_end[AGX_NIR_HOIST_MAX_SLICE_OPS] = {0};
            for (unsigned k = 0; k < ctx.nr_ops; ++k) {
               if (op_has_external_use(ctx.ops[k], &ctx, tex)) {
                  ext_use[k] = true;
                  ext_h[k] = used_def_halves(nir_instr_def(ctx.ops[k]));
                  ext_end[k] = ctx.ops[k]->block->index;
               }
            }

            bool fits = true;
            for (unsigned b = target->index; b < from->index; ++b) {
               unsigned add = tex_h;
               for (unsigned k = 0; k < ctx.nr_ops; ++k) {
                  if (ext_use[k] && b < ext_end[k])
                     add += ext_h[k];
               }
               if (block_live[b] + add > ceiling) {
                  fits = false;
                  break;
               }
            }
            if (!fits)
               continue;

            for (unsigned b = target->index; b < from->index; ++b) {
               unsigned add = tex_h;
               for (unsigned k = 0; k < ctx.nr_ops; ++k) {
                  if (ext_use[k] && b < ext_end[k])
                     add += ext_h[k];
               }
               block_live[b] += add;
            }

            for (unsigned k = 0; k < ctx.nr_ops; ++k) {
               nir_instr_remove(ctx.ops[k]);
               nir_instr_insert(nir_after_block(target), ctx.ops[k]);
               ctx.ops[k]->pass_flags = 0;
            }
            nir_instr_remove(&tex->instr);
            nir_instr_insert(nir_after_block(target), &tex->instr);
            tex->instr.pass_flags = FRAG_SAMPLE_DEPENDENT;

            block_has_tail_tex[t] = true;
            hoisted_texs++;
            hoisted_halves += tex_h;
            progress = true;
            break;
         }
      }
   }

   return progress;
}

static bool
hoist_uncond_tex_in_list(nir_function_impl *impl, struct exec_list *list,
                         unsigned *block_live, unsigned ceiling)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            hoist_uncond_tex_in_list(impl, &nif->then_list, block_live, ceiling);
         progress |=
            hoist_uncond_tex_in_list(impl, &nif->else_list, block_live, ceiling);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop))
            progress |=
               hoist_uncond_tex_in_list(impl, &loop->body, block_live, ceiling);
      }
   }

   nir_if *win_ifs[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS];
   nir_block *win_blocks[AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS + 1];
   unsigned nr_ifs = 0;
   nir_block *last_block = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (nr_ifs > 0)
            win_blocks[nr_ifs] = blk;
         if (block_blocks_tex_sink(blk)) {
            if (nr_ifs >= 1)
               progress |= hoist_uncond_tex_window(win_blocks, win_ifs, nr_ifs,
                                                   block_live, ceiling);
            nr_ifs = 0;
         } else if (nr_ifs == AGX_NIR_FRAG_SAMPLE_SINK_MAX_IFS) {
            progress |= hoist_uncond_tex_window(win_blocks, win_ifs, nr_ifs,
                                                block_live, ceiling);
            nr_ifs = 0;
         }
         last_block = blk;
      } else if (node->type == nir_cf_node_if && last_block &&
                 is_side_effect_free_if(nir_cf_node_as_if(node), true)) {
         if (nr_ifs == 0)
            win_blocks[0] = last_block;
         win_ifs[nr_ifs++] = nir_cf_node_as_if(node);
      } else {
         if (nr_ifs >= 1)
            progress |= hoist_uncond_tex_window(win_blocks, win_ifs, nr_ifs,
                                                block_live, ceiling);
         nr_ifs = 0;
         last_block = NULL;
      }
   }

   if (nr_ifs >= 1)
      progress |= hoist_uncond_tex_window(win_blocks, win_ifs, nr_ifs,
                                          block_live, ceiling);

   return progress;
}

static unsigned
block_live_in_halves(nir_block *block, const nir_def **defs, unsigned ssa_alloc)
{
   unsigned in_h = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, idx) {
      if (idx < ssa_alloc && defs[idx])
         in_h += live_def_halves_in_set(defs[idx], &block->live_in);
   }
   return in_h;
}

static bool
if_has_empty_else(nir_if *nif)
{
   if (nif->else_list.head_sentinel.next != nif->else_list.tail_sentinel.prev)
      return false;
   nir_block *eb = nir_if_first_else_block(nif);
   if (nir_block_is_unreachable(eb) || nir_block_ends_in_jump(eb))
      return false;
   return exec_list_is_empty(&eb->instr_list);
}

static bool
if_has_single_sef_then(nir_if *nif, nir_block **out_then)
{
   if (nif->then_list.head_sentinel.next != nif->then_list.tail_sentinel.prev)
      return false;
   nir_block *tb = nir_if_first_then_block(nif);
   if (nir_block_is_unreachable(tb) || nir_block_ends_in_jump(tb) ||
       block_blocks_tex_sink(tb))
      return false;
   *out_then = tb;
   return true;
}

struct split_check_ctx {
   nir_block *blk;
   nir_block *forbidden_blk;
   nir_block *mid_blk;
   bool ok;
};

static bool
src_not_from_mid_or_nif1(nir_src *src, void *data)
{
   struct split_check_ctx *ctx = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->forbidden_blk) {
      ctx->ok = false;
      return false;
   }
   if (di->block == ctx->mid_blk && di->type == nir_instr_type_phi) {
      ctx->ok = false;
      return false;
   }
   if (di->block == ctx->mid_blk && (di->pass_flags & FRAG_SAMPLE_DEPENDENT)) {
      ctx->ok = false;
      return false;
   }
   return true;
}

static bool
mark_fetch_slice_src(nir_src *src, void *data)
{
   struct split_check_ctx *ctx = data;
   if (!ctx->ok)
      return false;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->blk) {
      if (di->type == nir_instr_type_tex || !instr_is_pure_coord_op(di)) {
         ctx->ok = false;
         return false;
      }
      di->pass_flags |= SPLIT_IN_FETCH;
      return true;
   }
   return src_not_from_mid_or_nif1(src, ctx);
}

static bool
src_is_in_fetch_or_outside(nir_src *src, void *data)
{
   nir_block *blk = data;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block != blk)
      return true;
   return (di->pass_flags & SPLIT_IN_FETCH) &&
          !(di->pass_flags & SPLIT_TEX_DEP);
}

static bool
src_not_mid_phi(nir_src *src, void *mid_blk)
{
   nir_instr *di = nir_def_instr(src->ssa);
   return di->type != nir_instr_type_phi || di->block != mid_blk;
}

static bool
def_only_external_use_is(const nir_def *def, nir_block *blk,
                         const nir_instr *target1, const nir_instr *target2)
{
   if (nir_def_used_by_if(def))
      return false;
   nir_foreach_use(use, def) {
      nir_instr *ui = nir_src_use_instr(use);
      if (ui == target1 || ui == target2)
         continue;
      if (ui->block == blk && (ui->pass_flags & SPLIT_IN_FETCH))
         continue;
      return false;
   }
   return true;
}

struct split_partition {
   nir_def *carried[AGX_NIR_SPLIT_MAX_CARRIED];
   unsigned nr_carried;
   unsigned carried_h;
   unsigned nr_tex;
   unsigned use_alu;
   bool use_reads_tex;
};

static bool
partition_tex_block(nir_block *blk, nir_block *forbidden_blk,
                    nir_block *mid_blk, struct split_partition *out)
{
   memset(out, 0, sizeof(*out));

   unsigned nr_tex = 0;
   nir_foreach_instr(instr, blk) {
      instr->pass_flags = 0;
      if (instr->type == nir_instr_type_tex) {
         instr->pass_flags = SPLIT_IN_FETCH | SPLIT_TEX_DEP;
         nr_tex++;
      }
   }
   if (nr_tex == 0 || nr_tex > AGX_NIR_SPLIT_MAX_TEXS)
      return false;

   /* Backward dependency slice of all textures in `blk`. */
   struct split_check_ctx ctx = {
      .blk = blk,
      .forbidden_blk = forbidden_blk,
      .mid_blk = mid_blk,
      .ok = true,
   };
   nir_foreach_instr_reverse(instr, blk) {
      if (!(instr->pass_flags & SPLIT_IN_FETCH))
         continue;
      if (!nir_foreach_src(instr, mark_fetch_slice_src, &ctx) || !ctx.ok)
         return false;
   }

   /* Propagate SPLIT_TEX_DEP inside fetch (must stay empty beyond texs) and
    * check whether non-fetch ops actually consume a texture in `blk`. */
   nir_foreach_instr(instr, blk) {
      if (instr->pass_flags & SPLIT_IN_FETCH)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            nir_instr *di = nir_def_instr(alu->src[s].src.ssa);
            if (di->block == blk && (di->pass_flags & SPLIT_TEX_DEP)) {
               instr->pass_flags |= SPLIT_TEX_DEP;
               out->use_reads_tex = true;
               break;
            }
         }
      }
   }

   /* Greedy 1- and 2-op cut shrinking: pull pure non-tex-dependent ALU (such
    * as `frac(x) = x - floor(x)`) into `fetch` when doing so strictly reduces
    * the GPR half-register cut carried from `fetch` to `use`. */
   bool shrunk = true;
   while (shrunk) {
      shrunk = false;
      nir_foreach_instr(instr, blk) {
         if ((instr->pass_flags & (SPLIT_IN_FETCH | SPLIT_TEX_DEP)) ||
             instr->type != nir_instr_type_alu)
            continue;
         if (!nir_foreach_src(instr, src_is_in_fetch_or_outside, blk))
            continue;
         if (mid_blk && !nir_foreach_src(instr, src_not_mid_phi, mid_blk))
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         const unsigned out_h = used_def_halves(&alu->def);
         unsigned killed_h = 0;
         const nir_def *seen[NIR_MAX_VEC_COMPONENTS];
         unsigned nr_seen = 0;
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (!def_uses_gpr(sd) || nir_def_instr(sd)->block != blk)
               continue;
            bool dup = false;
            for (unsigned k = 0; k < nr_seen; ++k) {
               if (seen[k] == sd) {
                  dup = true;
                  break;
               }
            }
            if (dup || nr_seen >= ARRAY_SIZE(seen))
               continue;
            seen[nr_seen++] = sd;
            if (def_only_external_use_is(sd, blk, instr, NULL))
               killed_h += used_def_halves(sd);
         }

         if (out_h < killed_h) {
            instr->pass_flags |= SPLIT_IN_FETCH;
            shrunk = true;
            continue;
         }

         /* Check 2-op chain (e.g. `fneg(floor)` -> `fadd(x, fneg)`). */
         if (out_h <= killed_h && !nir_def_used_by_if(&alu->def) &&
             list_is_singular(&alu->def.uses)) {
            nir_src *only_use =
               list_first_entry(&alu->def.uses, nir_src, use_link);
            nir_instr *u2 = nir_src_use_instr(only_use);
            if (u2->block == blk && u2->type == nir_instr_type_alu &&
                !(u2->pass_flags & (SPLIT_IN_FETCH | SPLIT_TEX_DEP))) {
               nir_alu_instr *alu2 = nir_instr_as_alu(u2);
               bool u2_ready =
                  !mid_blk || nir_foreach_src(u2, src_not_mid_phi, mid_blk);
               for (unsigned s = 0;
                    u2_ready && s < nir_op_infos[alu2->op].num_inputs; ++s) {
                  nir_instr *di = nir_def_instr(alu2->src[s].src.ssa);
                  if (di == instr || di->block != blk)
                     continue;
                  if (!(di->pass_flags & SPLIT_IN_FETCH) ||
                      (di->pass_flags & SPLIT_TEX_DEP)) {
                     u2_ready = false;
                     break;
                  }
               }
               if (u2_ready) {
                  unsigned killed2_h = 0;
                  const nir_def *seen2[NIR_MAX_VEC_COMPONENTS * 2];
                  unsigned nr_seen2 = 0;
                  nir_alu_instr *pair[2] = {alu, alu2};
                  for (unsigned p = 0; p < 2; ++p) {
                     for (unsigned s = 0;
                          s < nir_op_infos[pair[p]->op].num_inputs; ++s) {
                        const nir_def *sd = pair[p]->src[s].src.ssa;
                        if (nir_def_instr(sd) == instr || !def_uses_gpr(sd) ||
                            nir_def_instr(sd)->block != blk)
                           continue;
                        bool dup = false;
                        for (unsigned k = 0; k < nr_seen2; ++k) {
                           if (seen2[k] == sd) {
                              dup = true;
                              break;
                           }
                        }
                        if (dup || nr_seen2 >= ARRAY_SIZE(seen2))
                           continue;
                        seen2[nr_seen2++] = sd;
                        if (def_only_external_use_is(sd, blk, instr, u2))
                           killed2_h += used_def_halves(sd);
                     }
                  }
                  if (used_def_halves(&alu2->def) < killed2_h) {
                     instr->pass_flags |= SPLIT_IN_FETCH;
                     u2->pass_flags |= SPLIT_IN_FETCH;
                     shrunk = true;
                  }
               }
            }
         }
      }
   }

   /* Collect carried GPR defs (defs in `fetch` used outside `fetch`) and count
    * non-fetch ALU ops. */
   nir_foreach_instr(instr, blk) {
      if (!(instr->pass_flags & SPLIT_IN_FETCH)) {
         if (instr->type == nir_instr_type_alu)
            out->use_alu++;
         continue;
      }
      nir_def *def = nir_instr_def(instr);
      if (!def || !def_uses_gpr(def))
         continue;

      bool used_outside = nir_def_used_by_if(def);
      if (!used_outside) {
         nir_foreach_use(use, def) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block != blk || !(ui->pass_flags & SPLIT_IN_FETCH)) {
               used_outside = true;
               break;
            }
         }
      }
      if (used_outside) {
         if (out->nr_carried >= AGX_NIR_SPLIT_MAX_CARRIED)
            return false;
         out->carried[out->nr_carried++] = def;
         out->carried_h += used_def_halves(def);
      }
   }

   out->nr_tex = nr_tex;
   return true;
}

static bool
instr_is_zero_src_hoistable(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_preamble)
      return true;
   return false;
}

static void
hoist_zero_src_shared_defs(nir_block *blk, bool only_fetch,
                           nir_cf_node *before_node)
{
   nir_foreach_instr_safe(instr, blk) {
      if (only_fetch && !(instr->pass_flags & SPLIT_IN_FETCH))
         continue;
      if (!instr_is_zero_src_hoistable(instr))
         continue;
      nir_def *def = nir_instr_def(instr);
      bool used_outside = nir_def_used_by_if(def);
      if (!used_outside) {
         nir_foreach_use(use, def) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block != blk ||
                (only_fetch && !(ui->pass_flags & SPLIT_IN_FETCH))) {
               used_outside = true;
               break;
            }
         }
      }
      if (used_outside) {
         nir_instr_remove(instr);
         nir_instr_insert(nir_before_cf_node(before_node), instr);
      }
   }
}

static void
rewrite_external_uses_single(nir_def *d, nir_def *replacement,
                             nir_block *inside_blk, nir_instr *phi_instr)
{
   nir_foreach_use_including_if_safe(use, d) {
      if (!nir_src_is_if(use)) {
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == inside_blk || ui == phi_instr)
            continue;
      }
      nir_src_rewrite(use, replacement);
   }
}

static void
thread_carried_single_if(nir_builder *b, nir_builder *ub,
                         nir_block *fetch_then, nir_def **carried,
                         unsigned nr_carried)
{
   nir_def *repacked[AGX_NIR_SPLIT_MAX_CARRIED];
   nir_instr *single_phi[AGX_NIR_SPLIT_MAX_CARRIED] = {NULL};
   nir_def *chans[AGX_NIR_SPLIT_MAX_CARRIED][NIR_MAX_VEC_COMPONENTS];

   nir_builder fb = nir_builder_at(nir_after_block(fetch_then));
   nir_block *merge_blk = nir_cursor_current_block(b->cursor);

   /* Pass 1: emit all scalar phis at the top of `merge_blk`. */
   b->cursor = nir_before_block(merge_blk);
   for (unsigned i = 0; i < nr_carried; ++i) {
      nir_def *d = carried[i];
      if (d->num_components == 1) {
         nir_def *u = nir_undef(ub, 1, d->bit_size);
         nir_def *p = nir_if_phi(b, d, u);
         repacked[i] = p;
         single_phi[i] = nir_def_instr(p);
      } else {
         nir_component_mask_t read_mask = nir_def_components_read(d);
         nir_def *u1 = nir_undef(ub, 1, d->bit_size);
         for (unsigned c = 0; c < d->num_components; ++c) {
            if (read_mask & BITFIELD_BIT(c)) {
               nir_def *ch = nir_channel(&fb, d, c);
               chans[i][c] = nir_if_phi(b, ch, u1);
            } else {
               chans[i][c] = u1;
            }
         }
      }
   }

   /* Pass 2: repack multi-component values after all phis. */
   b->cursor = nir_after_phis(merge_blk);
   for (unsigned i = 0; i < nr_carried; ++i) {
      nir_def *d = carried[i];
      if (d->num_components > 1)
         repacked[i] = nir_vec(b, chans[i], d->num_components);
   }

   for (unsigned i = 0; i < nr_carried; ++i) {
      rewrite_external_uses_single(carried[i], repacked[i], fetch_then,
                                   single_phi[i]);
   }
   b->cursor = nir_after_block(merge_blk);
}

static void
thread_carried_nested_if(nir_builder *b, nir_builder *ub, nir_if *fetch2_if,
                         nir_block *fetch2_pre, nir_if *fetch2_inner,
                         nir_block *fetch2_inner_then, nir_def **carried2,
                         unsigned nr_carried2, nir_def **carried_pre,
                         unsigned nr_carried_pre)
{
   nir_builder fb = nir_builder_at(nir_after_block(fetch2_inner_then));
   nir_component_mask_t masks[AGX_NIR_SPLIT_MAX_CARRIED];
   nir_def *inner_ch[AGX_NIR_SPLIT_MAX_CARRIED][NIR_MAX_VEC_COMPONENTS] = {
      {NULL}};
   nir_instr *inner_scalar_phi[AGX_NIR_SPLIT_MAX_CARRIED] = {NULL};

   /* Inner phis (all strictly 1-component scalar). */
   nir_block *inner_merge = nir_cursor_current_block(b->cursor);
   b->cursor = nir_before_block(inner_merge);
   for (unsigned i = 0; i < nr_carried2; ++i) {
      nir_def *d = carried2[i];
      if (d->num_components == 1) {
         masks[i] = 1;
         nir_def *u = nir_undef(ub, 1, d->bit_size);
         inner_ch[i][0] = nir_if_phi(b, d, u);
         inner_scalar_phi[i] = nir_def_instr(inner_ch[i][0]);
      } else {
         masks[i] = nir_def_components_read(d);
         nir_def *u1 = nir_undef(ub, 1, d->bit_size);
         for (unsigned c = 0; c < d->num_components; ++c) {
            if (masks[i] & BITFIELD_BIT(c)) {
               nir_def *ch = nir_channel(&fb, d, c);
               inner_ch[i][c] = nir_if_phi(b, ch, u1);
            }
         }
      }
   }

   nir_push_else(b, fetch2_if);
   nir_pop_if(b, fetch2_if);

   nir_block *outer_merge = nir_cursor_current_block(b->cursor);
   nir_def *repacked2[AGX_NIR_SPLIT_MAX_CARRIED];
   nir_def *outer_ch2[AGX_NIR_SPLIT_MAX_CARRIED][NIR_MAX_VEC_COMPONENTS];
   nir_def *repacked_pre[AGX_NIR_SPLIT_MAX_CARRIED];
   nir_def *outer_ch_pre[AGX_NIR_SPLIT_MAX_CARRIED][NIR_MAX_VEC_COMPONENTS];
   nir_instr *pre_scalar_phi[AGX_NIR_SPLIT_MAX_CARRIED] = {NULL};

   /* Pass 1: emit all outer scalar phis (for both `carried2` and
    * `carried_pre`) at the top of `outer_merge`. */
   b->cursor = nir_before_block(outer_merge);
   for (unsigned i = 0; i < nr_carried2; ++i) {
      nir_def *d = carried2[i];
      if (d->num_components == 1) {
         nir_def *u = nir_undef(ub, 1, d->bit_size);
         repacked2[i] = nir_if_phi(b, inner_ch[i][0], u);
      } else {
         nir_def *u1 = nir_undef(ub, 1, d->bit_size);
         for (unsigned c = 0; c < d->num_components; ++c) {
            if (masks[i] & BITFIELD_BIT(c))
               outer_ch2[i][c] = nir_if_phi(b, inner_ch[i][c], u1);
            else
               outer_ch2[i][c] = u1;
         }
      }
   }

   nir_builder pb = nir_builder_at(nir_after_block(fetch2_pre));
   for (unsigned i = 0; i < nr_carried_pre; ++i) {
      nir_def *d = carried_pre[i];
      if (d->num_components == 1) {
         nir_def *u = nir_undef(ub, 1, d->bit_size);
         repacked_pre[i] = nir_if_phi(b, d, u);
         pre_scalar_phi[i] = nir_def_instr(repacked_pre[i]);
      } else {
         nir_component_mask_t rmask = nir_def_components_read(d);
         nir_def *u1 = nir_undef(ub, 1, d->bit_size);
         for (unsigned c = 0; c < d->num_components; ++c) {
            if (rmask & BITFIELD_BIT(c)) {
               nir_def *ch = nir_channel(&pb, d, c);
               outer_ch_pre[i][c] = nir_if_phi(b, ch, u1);
            } else {
               outer_ch_pre[i][c] = u1;
            }
         }
      }
   }

   /* Pass 2: emit all multi-component repacks after all phis. */
   b->cursor = nir_after_phis(outer_merge);
   for (unsigned i = 0; i < nr_carried2; ++i) {
      if (carried2[i]->num_components > 1)
         repacked2[i] = nir_vec(b, outer_ch2[i], carried2[i]->num_components);
   }
   for (unsigned i = 0; i < nr_carried_pre; ++i) {
      if (carried_pre[i]->num_components > 1)
         repacked_pre[i] =
            nir_vec(b, outer_ch_pre[i], carried_pre[i]->num_components);
   }

   for (unsigned i = 0; i < nr_carried2; ++i) {
      rewrite_external_uses_single(carried2[i], repacked2[i], fetch2_inner_then,
                                   inner_scalar_phi[i]);
   }

   for (unsigned i = 0; i < nr_carried_pre; ++i) {
      nir_def *d = carried_pre[i];
      nir_foreach_use_including_if_safe(use, d) {
         if (nir_src_is_if(use)) {
            if (nir_src_use_if(use) == fetch2_inner)
               continue;
         } else {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block == fetch2_pre || ui->block == fetch2_inner_then ||
                ui == pre_scalar_phi[i])
               continue;
         }
         nir_src_rewrite(use, repacked_pre[i]);
      }
   }
   b->cursor = nir_after_block(outer_merge);
}

static bool
try_split_guarded_tex_pair(nir_function_impl *impl, nir_if *nif1,
                           nir_block *mid_blk, nir_if *nif2,
                           const nir_def **defs, unsigned ceiling)
{
   if (!if_has_empty_else(nif1) || !if_has_empty_else(nif2))
      return false;

   nir_block *then1 = NULL;
   if (!if_has_single_sef_then(nif1, &then1))
      return false;

   if (nir_block_is_unreachable(mid_blk) || nir_block_ends_in_jump(mid_blk) ||
       block_blocks_tex_sink(mid_blk))
      return false;

   /* Validate `mid_blk`: must have >= 1 merge phi and only pure independent
    * non-phi ops (<= AGX_NIR_SPLIT_MAX_MID_ALU ALU ops). */
   unsigned nr_mid_phis = 0;
   unsigned mid_alu = 0;
   struct split_check_ctx mid_ctx = {
      .blk = NULL,
      .forbidden_blk = then1,
      .mid_blk = mid_blk,
      .ok = true,
   };
   nir_foreach_instr(instr, mid_blk) {
      instr->pass_flags = 0;
      if (instr->type == nir_instr_type_phi) {
         nr_mid_phis++;
         continue;
      }
      if (!instr_is_pure_coord_op(instr))
         return false;
      if (!nir_foreach_src(instr, src_not_from_mid_or_nif1, &mid_ctx) ||
          !mid_ctx.ok)
         return false;
      if (instr->type == nir_instr_type_alu) {
         mid_alu++;
         if (mid_alu > AGX_NIR_SPLIT_MAX_MID_ALU)
            return false;
      }
   }
   if (nr_mid_phis == 0)
      return false;

   /* `nif2->condition` must be independent of `nif1` / `mid_blk` phis. */
   if (!src_not_from_mid_or_nif1(&nif2->condition, &mid_ctx))
      return false;

   /* Match `nif2`: either Shape A (flat single-block `then2`) or Shape B
    * (1-level nested `[pre_blk, inner_if { then2 }, post_blk]`). */
   nir_block *pre_blk = NULL;
   nir_if *inner_if = NULL;
   nir_block *then2 = NULL;
   bool is_nested = false;

   if (if_has_single_sef_then(nif2, &then2)) {
      is_nested = false;
   } else {
      nir_cf_node *n0 =
         exec_node_data(nir_cf_node, exec_list_get_head(&nif2->then_list), node);
      nir_cf_node *n1 = n0 ? nir_cf_node_next(n0) : NULL;
      nir_cf_node *n2 = n1 ? nir_cf_node_next(n1) : NULL;
      if (!n0 || !n1 || !n2 || nir_cf_node_next(n2) != NULL ||
          n0->type != nir_cf_node_block || n1->type != nir_cf_node_if ||
          n2->type != nir_cf_node_block)
         return false;

      pre_blk = nir_cf_node_as_block(n0);
      inner_if = nir_cf_node_as_if(n1);
      nir_block *post_blk = nir_cf_node_as_block(n2);

      if (nir_block_is_unreachable(pre_blk) || nir_block_ends_in_jump(pre_blk) ||
          block_blocks_tex_sink(pre_blk) ||
          nir_block_is_unreachable(post_blk) ||
          nir_block_ends_in_jump(post_blk) || block_blocks_tex_sink(post_blk))
         return false;

      if (!if_has_empty_else(inner_if) ||
          !if_has_single_sef_then(inner_if, &then2))
         return false;

      unsigned pre_alu = 0;
      nir_foreach_instr(instr, pre_blk) {
         if (!instr_is_pure_coord_op(instr))
            return false;
         if (!nir_foreach_src(instr, src_not_from_mid_or_nif1, &mid_ctx) ||
             !mid_ctx.ok)
            return false;
         if (instr->type == nir_instr_type_alu) {
            pre_alu++;
            if (pre_alu > AGX_NIR_SPLIT_MAX_MID_ALU)
               return false;
         }
      }
      if (!src_not_from_mid_or_nif1(&inner_if->condition, &mid_ctx))
         return false;

      is_nested = true;
   }

   /* Partition `then1` and `then2` into fetch and consumer slices. */
   struct split_partition part1, part2;
   if (!partition_tex_block(then1, NULL, NULL, &part1))
      return false;
   if (part1.use_alu < AGX_NIR_SPLIT_MIN_USE_ALU || !part1.use_reads_tex)
      return false;

   if (!partition_tex_block(then2, then1, mid_blk, &part2))
      return false;

   /* Collect `pre_blk` GPR defs (Shape B) that escape into `inner_if->condition`,
    * `use2`, `post_blk`, or `after_blk`. */
   nir_def *carried_pre[AGX_NIR_SPLIT_MAX_CARRIED];
   unsigned nr_carried_pre = 0;
   unsigned carried_pre_h = 0;
   if (is_nested) {
      nir_foreach_instr(instr, pre_blk) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !def_uses_gpr(def))
            continue;
         bool used_after_fetch2 = false;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               /* `inner_if->condition` will also be read in `use2_if`. */
               used_after_fetch2 = true;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block == pre_blk)
               continue;
            if (ui->block == then2 && (ui->pass_flags & SPLIT_IN_FETCH))
               continue;
            used_after_fetch2 = true;
            break;
         }
         if (used_after_fetch2) {
            if (nr_carried_pre >= AGX_NIR_SPLIT_MAX_CARRIED)
               return false;
            carried_pre[nr_carried_pre++] = def;
            carried_pre_h += used_def_halves(def);
         }
      }
   }

   /* Exact live-register pressure check before modifying CFG. */
   const unsigned live_in1 = block_live_in_halves(then1, defs, impl->ssa_alloc);
   const unsigned live_in2 = block_live_in_halves(then2, defs, impl->ssa_alloc);

   unsigned mid_phis_in_then2_h = 0;
   nir_foreach_phi(phi, mid_blk) {
      if (u_sparse_bitset_test(&then2->live_in, phi->def.index))
         mid_phis_in_then2_h += used_def_halves(&phi->def);
   }

   /* GPR defs killed inside `fetch2` (used in `fetch2`, live into `then2`,
    * neither live out of `then2` nor used in `use2`). */
   unsigned killed_in_fetch2_h = 0;
   const nir_def *killed_seen[32];
   unsigned nr_killed_seen = 0;
   nir_foreach_instr(instr, then2) {
      if (!(instr->pass_flags & SPLIT_IN_FETCH))
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
            const nir_def *sd = alu->src[s].src.ssa;
            if (!def_uses_gpr(sd) || nir_def_instr(sd)->block == then2 ||
                !u_sparse_bitset_test(&then2->live_in, sd->index) ||
                u_sparse_bitset_test(&then2->live_out, sd->index))
               continue;
            bool dup = false;
            for (unsigned k = 0; k < nr_killed_seen; ++k) {
               if (killed_seen[k] == sd) {
                  dup = true;
                  break;
               }
            }
            if (dup || nr_killed_seen >= ARRAY_SIZE(killed_seen))
               continue;
            bool used_in_use2 = false;
            nir_foreach_use(use, sd) {
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->block == then2 && !(ui->pass_flags & SPLIT_IN_FETCH)) {
                  used_in_use2 = true;
                  break;
               }
            }
            if (!used_in_use2) {
               killed_seen[nr_killed_seen++] = sd;
               killed_in_fetch2_h += used_def_halves(sd);
            }
         }
      }
   }

   const unsigned base_then2 =
      live_in2 > mid_phis_in_then2_h ? live_in2 - mid_phis_in_then2_h : 0u;
   const unsigned live_after_fetch1 = live_in1 + part1.carried_h;
   const unsigned live_at_fetch2 = base_then2 + part1.carried_h;
   const unsigned live_after_fetch2 =
      (live_at_fetch2 > killed_in_fetch2_h ? live_at_fetch2 - killed_in_fetch2_h
                                           : 0u) +
      part2.carried_h + carried_pre_h;

   /* `live_after_fetch2` already includes `part1.carried_h` (immediately
    * consumed at the start of `use1`), so allow up to `ceiling + RA_HEADROOM`
    * (capped at `MAX_CEILING`) at that boundary while keeping `fetch2` entry
    * strictly within `ceiling`. */
   const unsigned split_boundary_cap =
      MIN2(ceiling + AGX_NIR_FRAG_SAMPLE_RA_HEADROOM,
           AGX_NIR_FRAG_SAMPLE_MAX_CEILING);
   if (live_after_fetch1 > ceiling || live_at_fetch2 > ceiling ||
       live_after_fetch2 > split_boundary_cap)
      return false;

   /* --- Rewrite CFG cleanly (zero speculation, exact lane masks) --- */

   /* Hoist zero-source shared defs before `nif1` so they never need phis. */
   hoist_zero_src_shared_defs(then1, true, &nif1->cf_node);
   if (is_nested)
      hoist_zero_src_shared_defs(pre_blk, false, &nif1->cf_node);
   hoist_zero_src_shared_defs(then2, true, &nif1->cf_node);

   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_cf_node(&nif1->cf_node);

   /* Anchor builder for undef fallbacks strictly dominating `fetch1_if`. */
   nir_builder ub = nir_builder_create(impl);

   /* 1. Emit `fetch1_if` before `nif1`. */
   nir_if *fetch1_if = nir_push_if(&b, nif1->condition.ssa);
   ub.cursor = nir_before_cf_node(&fetch1_if->cf_node);
   nir_block *fetch1_then = nir_cursor_current_block(b.cursor);
   nir_foreach_instr_safe(instr, then1) {
      if (instr->pass_flags & SPLIT_IN_FETCH) {
         nir_instr_remove(instr);
         nir_instr_insert(nir_after_block(fetch1_then), instr);
      }
   }
   nir_push_else(&b, fetch1_if);
   nir_pop_if(&b, fetch1_if);

   thread_carried_single_if(&b, &ub, fetch1_then, part1.carried,
                            part1.nr_carried);

   /* 2. Move independent non-phi instructions of `mid_blk` after `fetch1_if`. */
   nir_foreach_instr_safe(instr, mid_blk) {
      if (instr->type == nir_instr_type_phi)
         continue;
      nir_instr_remove(instr);
      nir_builder_instr_insert(&b, instr);
   }

   /* 3. Emit `fetch2_if` after `mid_blk`'s independent ops (still before `nif1`). */
   if (!is_nested) {
      nir_if *fetch2_if = nir_push_if(&b, nif2->condition.ssa);
      nir_block *fetch2_then = nir_cursor_current_block(b.cursor);
      nir_foreach_instr_safe(instr, then2) {
         if (instr->pass_flags & SPLIT_IN_FETCH) {
            nir_instr_remove(instr);
            nir_instr_insert(nir_after_block(fetch2_then), instr);
         }
      }
      nir_push_else(&b, fetch2_if);
      nir_pop_if(&b, fetch2_if);

      thread_carried_single_if(&b, &ub, fetch2_then, part2.carried,
                               part2.nr_carried);
   } else {
      nir_if *fetch2_if = nir_push_if(&b, nif2->condition.ssa);
      nir_block *fetch2_pre = nir_cursor_current_block(b.cursor);
      nir_foreach_instr_safe(instr, pre_blk) {
         nir_instr_remove(instr);
         nir_instr_insert(nir_after_block(fetch2_pre), instr);
      }
      b.cursor = nir_after_block(fetch2_pre);

      nir_if *fetch2_inner = nir_push_if(&b, inner_if->condition.ssa);
      nir_block *fetch2_inner_then = nir_cursor_current_block(b.cursor);
      nir_foreach_instr_safe(instr, then2) {
         if (instr->pass_flags & SPLIT_IN_FETCH) {
            nir_instr_remove(instr);
            nir_instr_insert(nir_after_block(fetch2_inner_then), instr);
         }
      }
      nir_push_else(&b, fetch2_inner);
      nir_pop_if(&b, fetch2_inner);

      thread_carried_nested_if(&b, &ub, fetch2_if, fetch2_pre, fetch2_inner,
                               fetch2_inner_then, part2.carried,
                               part2.nr_carried, carried_pre, nr_carried_pre);
   }

   return true;
}

/* Find and split one pair of guarded texture `if`s inside `list` (or nested
 * CF). Returns true on the first split so the caller refreshes exact metadata
 * before scanning for another pair. */
static bool
split_one_guarded_tex_pair_in_list(nir_function_impl *impl,
                                   struct exec_list *list, const nir_def **defs,
                                   unsigned ceiling)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (split_one_guarded_tex_pair_in_list(impl, &nif->then_list, defs,
                                                ceiling) ||
             split_one_guarded_tex_pair_in_list(impl, &nif->else_list, defs,
                                                ceiling))
            return true;

         nir_cf_node *mid = nir_cf_node_next(node);
         nir_cf_node *next = mid ? nir_cf_node_next(mid) : NULL;
         if (mid && next && mid->type == nir_cf_node_block &&
             next->type == nir_cf_node_if) {
            if (try_split_guarded_tex_pair(impl, nif, nir_cf_node_as_block(mid),
                                           nir_cf_node_as_if(next), defs,
                                           ceiling))
               return true;
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop) &&
             split_one_guarded_tex_pair_in_list(impl, &loop->body, defs,
                                                ceiling))
            return true;
      }
   }
   return false;
}

static bool
cf_list_has_candidate(struct exec_list *list, bool allow_cross_if_hoist)
{
   bool has_sef_if = false;
   bool has_block_tex = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         if (allow_cross_if_hoist && !has_block_tex) {
            nir_block *blk = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, blk) {
               if (instr->type == nir_instr_type_tex) {
                  has_block_tex = true;
                  break;
               }
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (is_crossable_tex_if(nif, false) ||
             cf_list_has_candidate(&nif->then_list, allow_cross_if_hoist) ||
             cf_list_has_candidate(&nif->else_list, allow_cross_if_hoist))
            return true;
         if (allow_cross_if_hoist && is_side_effect_free_if(nif, false))
            has_sef_if = true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!nir_loop_has_continue_construct(loop) &&
             cf_list_has_candidate(&loop->body, allow_cross_if_hoist))
            return true;
      }
   }
   return allow_cross_if_hoist && has_sef_if && has_block_tex;
}

bool
agx_nir_opt_sink_frag_sample_uses(nir_shader *shader)
{
   const bool is_compute = shader->info.stage == MESA_SHADER_COMPUTE;
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_candidate(&impl->body, is_compute)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_live_defs);

      void *mem_ctx = ralloc_context(NULL);
      const nir_def **defs =
         rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
      unsigned *block_live =
         rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
      const unsigned peak_live =
         compute_block_live_halves(impl, defs, block_live, is_compute);
      if (is_compute && peak_live > AGX_NIR_FRAG_SAMPLE_MAX_CEILING) {
         ralloc_free(mem_ctx);
         continue;
      }
      const unsigned peak_with_headroom =
         peak_live > AGX_NIR_FRAG_SAMPLE_RA_HEADROOM
            ? peak_live - AGX_NIR_FRAG_SAMPLE_RA_HEADROOM
            : 0u;
      const unsigned ceiling =
         MIN2(MAX2(peak_with_headroom, AGX_NIR_FRAG_SAMPLE_MIN_CEILING),
              AGX_NIR_FRAG_SAMPLE_MAX_CEILING);

      bool f2f16_progress =
         collect_and_sink_f2f16_in_list(impl, &impl->body, block_live, ceiling);
      if (f2f16_progress) {
         (void)nir_progress(true, impl, nir_metadata_control_flow);
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance |
                                       nir_metadata_dominance_lca |
                                       nir_metadata_live_defs);
         ralloc_free(mem_ctx);
         mem_ctx = ralloc_context(NULL);
         defs = rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
         block_live = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
         (void)compute_block_live_halves(impl, defs, block_live, is_compute);
      }

      bool hoist_progress =
         is_compute
            ? hoist_uncond_tex_in_list(impl, &impl->body, block_live, ceiling)
            : false;
      if (hoist_progress) {
         (void)nir_progress(true, impl, nir_metadata_control_flow);
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance |
                                       nir_metadata_dominance_lca |
                                       nir_metadata_live_defs);
         ralloc_free(mem_ctx);
         mem_ctx = ralloc_context(NULL);
         defs = rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
         block_live = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
         (void)compute_block_live_halves(impl, defs, block_live, is_compute);
      }

      unsigned *def_live_end =
         ralloc_array(mem_ctx, unsigned, impl->ssa_alloc);
      unsigned *def_live_gen =
         rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc);
      unsigned live_gen = 0;

      bool sink_progress =
         sink_runs_in_list(impl, &impl->body, block_live, def_live_end,
                           def_live_gen, &live_gen, ceiling);

      bool split_progress = false;
      if (is_compute) {
         bool need_split_refresh = sink_progress;
         for (unsigned iter = 0; iter < AGX_NIR_SPLIT_MAX_ITERS; ++iter) {
            if (need_split_refresh) {
               (void)nir_progress(true, impl,
                                  iter > 0 ? nir_metadata_none
                                           : nir_metadata_control_flow);
               nir_metadata_require(impl, nir_metadata_block_index |
                                             nir_metadata_dominance |
                                             nir_metadata_dominance_lca |
                                             nir_metadata_live_defs);
               ralloc_free(mem_ctx);
               mem_ctx = ralloc_context(NULL);
               defs = rzalloc_array(mem_ctx, const nir_def *, impl->ssa_alloc);
               block_live = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
               (void)compute_block_live_halves(impl, defs, block_live,
                                               is_compute);
               need_split_refresh = false;
            }
            if (!split_one_guarded_tex_pair_in_list(impl, &impl->body, defs,
                                                    ceiling))
               break;
            split_progress = true;
            need_split_refresh = true;
         }
      }

      ralloc_free(mem_ctx);

      progress |= nir_progress(
         f2f16_progress || hoist_progress || sink_progress || split_progress,
         impl, split_progress ? nir_metadata_none : nir_metadata_control_flow);
   }

   return progress;
}
