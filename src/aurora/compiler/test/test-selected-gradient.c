/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_test_check.h"

enum variant {
   Normal,
   Coarse,
   SwappedAxes,
   SharedFirst,
   SharedLast,
   SharedMost,
   MultiUseSameBlock,
   MultiUseSplitIf,
   VaryingConsumer,
   ConsumerInLoop,
   MixedMath,
   NegativeZero,
   VaryingIf,
   VaryingPick,
   OtherAxis,
   MixedDerivatives,
   NonzeroSeed,
   EscapingPhi,
   Discard,
   EarlyAndLateSampleMask,
   InterveningSampleMask,
   UnloweredDemote,
   Short,
};

static void
check_chain(enum variant v, bool expect)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "selected gradient");
   b.shader->info.fs.uses_discard =
      v == Discard || v == EarlyAndLateSampleMask ||
      v == InterveningSampleMask || v == UnloweredDemote;
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *varying = nir_ine_imm(&b, lane, 0);
   nir_def *x = nir_u2f32(&b, lane);
   nir_def *seed = nir_imm_float(&b, v == NonzeroSeed    ? 1.0f
                                     : v == NegativeZero ? -0.0f
                                                         : 0.0f);
   if (v == EarlyAndLateSampleMask)
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                          nir_imm_intN_t(&b, 0xff, 16));

   nir_def *g = seed;
   const unsigned n = v == Short ? 2 : 8;
   nir_def *coords[8], *picks[8];

   for (unsigned i = 0; i < n; ++i) {
      nir_def *enabled =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4 * i), 0);
      nir_push_if(&b, i == 2 && v == VaryingIf ? varying : enabled);
      nir_def *coord = coords[i] = nir_fmul_imm(&b, x, i + 1.0f);
      nir_def *other = i == 2 && v == OtherAxis ? x : coord;
      bool coarse = v == Coarse || (i == 3 && v == MixedDerivatives);
      nir_def *dx = coarse ? nir_ddx_coarse(&b, coord) : nir_ddx(&b, coord);
      nir_def *dy = coarse ? nir_ddy_coarse(&b, other) : nir_ddy(&b, other);
      if ((!i && v == SharedFirst) || (i == n - 1 && v == SharedLast) ||
          (i < n - 1 && v == SharedMost))
         nir_store_preamble(&b, dx, .base = 48);
      nir_def *ax = nir_fabs(&b, dx);
      nir_def *ay = nir_fabs(&b, dy);
      nir_def *footprint = v == SwappedAxes ? nir_fmin_agx(&b, ay, ax)
                                            : nir_fmin_agx(&b, ax, ay);
      if (i == 3 && v == MixedMath)
         nir_def_as_alu(footprint)->fp_math_ctrl ^= nir_fp_preserve_nan;
      if (i || coarse) {
         picks[i] =
            i == 2 && v == VaryingPick
               ? varying
               : nir_ine_imm(
                    &b, nir_load_preamble(&b, 1, 32, .base = 4 * i + 2), 0);
         footprint = i & 1 ? nir_bcsel(&b, picks[i], g, footprint)
                           : nir_bcsel(&b, picks[i], footprint, g);
      }
      nir_pop_if(&b, NULL);
      g = nir_if_phi(&b, footprint, g);
      if (i == 3 && v == EscapingPhi)
         nir_store_preamble(&b, g, .base = 50);
   }

   if (v == InterveningSampleMask)
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16),
                          nir_imm_intN_t(&b, 0, 16));

   if (v == VaryingConsumer) {
      nir_push_if(&b, varying);
      nir_store_preamble(&b, g, .base = 52);
      nir_pop_if(&b, NULL);
   } else if (v == ConsumerInLoop) {
      nir_push_loop(&b);
      nir_store_preamble(&b, g, .base = 52);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   } else if (v == MultiUseSameBlock) {
      nir_store_preamble(&b, nir_fadd(&b, g, nir_quad_swap_horizontal(&b, g)),
                         .base = 52);
   } else if (v == MultiUseSplitIf) {
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 40), 0);
      nir_push_if(&b, cond);
      nir_store_preamble(&b, nir_quad_swap_horizontal(&b, g), .base = 52);
      nir_push_else(&b, NULL);
      nir_store_preamble(&b, nir_read_invocation(&b, g, nir_imm_int(&b, 0)),
                         .base = 54);
      nir_pop_if(&b, NULL);
   } else {
      nir_store_preamble(&b, g, .base = 52);
   }

   if (v == EarlyAndLateSampleMask)
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0, 16),
                          nir_imm_intN_t(&b, 0, 16));
   if (v == UnloweredDemote)
      nir_demote_if(&b, varying);

   nir_validate_shader(b.shader, "before gradient sinking");
   CHECK(agx_nir_opt_selected_gradient(b.shader) == expect);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after gradient sinking");
   unsigned pairs = 0, derivs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_fmin_agx)
            pairs++;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_ddx ||
             intr->intrinsic == nir_intrinsic_ddy ||
             intr->intrinsic == nir_intrinsic_ddx_coarse ||
             intr->intrinsic == nir_intrinsic_ddy_coarse) {
            derivs++;
            if (expect && intr->src[0].ssa != coords[0])
               CHECK(intr->src[0].ssa == g);
         }
      }
   }
   CHECK(pairs == (expect ? 1u : n));
   CHECK(derivs == (expect ? (v == SharedFirst ? 3u : 2u) : 2 * n));
   if (expect) {
      for (unsigned i = n; i-- > 0;) {
         nir_phi_instr *phi = nir_def_as_phi(g);
         nir_if *branch =
            nir_cf_node_as_if(nir_cf_node_prev(&phi->instr.block->cf_node));
         nir_def *update =
            nir_phi_get_src_from_block(phi, nir_if_last_then_block(branch))
               ->src.ssa;
         g = nir_phi_get_src_from_block(phi, nir_if_last_else_block(branch))
                ->src.ssa;
         if (i || v == Coarse) {
            nir_alu_instr *sel = nir_def_as_alu(update);
            CHECK(sel->op == nir_op_bcsel);
            CHECK(sel->src[0].src.ssa == picks[i]);
            CHECK(sel->src[1 + (i & 1)].src.ssa == coords[i]);
            CHECK(sel->src[2 - (i & 1)].src.ssa == g);
         } else {
            CHECK(update == coords[i]);
         }
      }
      CHECK(g == seed);
   }
   ralloc_free(b.shader);
}

static void
check_loop_chain(bool divergent_exit, bool expect)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "selected gradient loop");
   b.shader->info.fs.uses_discard = true;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *varying = nir_ine_imm(&b, lane, 0);
   nir_def *x = nir_u2f32(&b, lane);
   nir_def *seed = nir_imm_float(&b, 0.0f);
   nir_def *iter0 = nir_imm_int(&b, 0);
   nir_block *pre_loop = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_phi_instr *g_hdr = nir_phi_instr_create(b.shader);
   nir_def_init(&g_hdr->instr, &g_hdr->def, 1, 32);
   nir_phi_instr_add_src(g_hdr, pre_loop, seed);

   nir_phi_instr *iter_hdr = nir_phi_instr_create(b.shader);
   nir_def_init(&iter_hdr->instr, &iter_hdr->def, 1, 32);
   nir_phi_instr_add_src(iter_hdr, pre_loop, iter0);

   nir_def *g = &g_hdr->def;
   const unsigned n = 6;
   for (unsigned i = 0; i < n; ++i) {
      nir_def *enabled =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4 * i), 0);
      nir_push_if(&b, enabled);
      nir_def *coord = nir_fmul_imm(&b, x, i + 1.0f);
      nir_def *dx = nir_ddx(&b, coord);
      nir_def *dy = nir_ddy(&b, coord);
      nir_def *fp = nir_fmin_agx(&b, nir_fabs(&b, dx), nir_fabs(&b, dy));
      nir_def *pick =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4 * i + 2), 0);
      fp = nir_bcsel(&b, pick, fp, g);
      nir_pop_if(&b, NULL);
      g = nir_if_phi(&b, fp, g);
   }

   nir_def *next_iter = nir_iadd_imm(&b, &iter_hdr->def, 1);
   nir_def *done = divergent_exit ? varying : nir_uge_imm(&b, next_iter, 3);
   nir_push_if(&b, done);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_block *backedge = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(g_hdr, backedge, g);
   nir_phi_instr_add_src(iter_hdr, backedge, next_iter);
   nir_pop_loop(&b, loop);

   nir_cursor saved = b.cursor;
   b.cursor = nir_before_block(hdr);
   nir_builder_instr_insert(&b, &g_hdr->instr);
   nir_builder_instr_insert(&b, &iter_hdr->instr);
   b.cursor = saved;

   /* Multi-use convergent consumer outside the loop. */
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 40), 0);
   nir_push_if(&b, cond);
   nir_store_preamble(&b, nir_quad_swap_horizontal(&b, g), .base = 52);
   nir_push_else(&b, NULL);
   nir_store_preamble(&b, nir_read_invocation(&b, g, nir_imm_int(&b, 0)),
                      .base = 54);
   nir_pop_if(&b, NULL);
   nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0, 16),
                       nir_imm_intN_t(&b, 0, 16));

   nir_validate_shader(b.shader, "before loop gradient sinking");
   CHECK(agx_nir_opt_selected_gradient(b.shader) == expect);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after loop gradient sinking");

   unsigned derivs = 0, derivs_in_loop = 0;
   nir_foreach_block(block, b.impl) {
      bool in_loop = block->cf_node.parent == &loop->cf_node ||
                     (block->cf_node.parent->type == nir_cf_node_if &&
                      block->cf_node.parent->parent == &loop->cf_node);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_ddx ||
             intr->intrinsic == nir_intrinsic_ddy) {
            derivs++;
            if (in_loop)
               derivs_in_loop++;
         }
      }
   }
   CHECK(derivs == (expect ? 2u : 2 * n));
   CHECK(derivs_in_loop == (expect ? 0u : 2 * n));
   (void)hdr;
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_chain(Normal, true);
   check_chain(Coarse, true);
   check_chain(SwappedAxes, true);
   check_chain(SharedFirst, true);
   check_chain(SharedLast, false);
   check_chain(SharedMost, false);
   check_chain(MultiUseSameBlock, true);
   check_chain(MultiUseSplitIf, true);
   check_chain(VaryingConsumer, false);
   check_chain(ConsumerInLoop, false);
   check_chain(MixedMath, false);
   check_chain(NegativeZero, false);
   check_chain(VaryingIf, false);
   check_chain(VaryingPick, false);
   check_chain(OtherAxis, false);
   check_chain(MixedDerivatives, false);
   check_chain(NonzeroSeed, false);
   check_chain(EscapingPhi, false);
   check_chain(Discard, false);
   check_chain(EarlyAndLateSampleMask, true);
   check_chain(InterveningSampleMask, false);
   check_chain(UnloweredDemote, false);
   check_chain(Short, false);
   check_loop_chain(false, true);
   check_loop_chain(true, false);
   glsl_type_singleton_decref();
   return 0;
}
