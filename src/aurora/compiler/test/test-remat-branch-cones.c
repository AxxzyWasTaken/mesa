/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "util/sparse_bitset.h"
#include "compiler/glsl_types.h"
#include "agx_compile.h"
#include "agx_nir.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned
count_live_in_divergent(nir_function_impl *impl, nir_block *blk)
{
   nir_metadata_require(impl, nir_metadata_live_defs);
   nir_def **defs = calloc(impl->ssa_alloc, sizeof(nir_def *));
   CHECK(defs != NULL);
   nir_foreach_block(b, impl) {
      nir_foreach_instr(instr, b) {
         nir_def *d = nir_instr_def(instr);
         if (d && d->index < impl->ssa_alloc)
            defs[d->index] = d;
      }
   }
   unsigned cnt = 0;
   unsigned idx;
   U_SPARSE_BITSET_FOREACH_SET(&blk->live_in, idx) {
      if (idx < impl->ssa_alloc && defs[idx] && defs[idx]->divergent)
         cnt++;
   }
   free(defs);
   return cnt;
}

static unsigned
count_op(nir_shader *shader, nir_op op)
{
   unsigned cnt = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(b, impl) {
         nir_foreach_instr(instr, b) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               cnt++;
         }
      }
   }
   return cnt;
}

static void
build_rotated_offsets(nir_builder *b, nir_def *cos0, nir_def *sin0,
                      nir_def *radius, nir_def **dx, nir_def **dy, unsigned n)
{
   for (unsigned k = 0; k < n; ++k) {
      float ang = 0.785398f * (float)(k + 1);
      float c = cosf(ang);
      float s = sinf(ang);
      float r = 0.125f * (float)(k + 1);

      nir_def *rk = nir_fmul_imm(b, radius, r);
      nir_def *rx = nir_ffma(b, cos0, nir_imm_float(b, c), nir_fneg(b, nir_fmul_imm(b, sin0, s)));
      nir_def *ry = nir_ffma(b, sin0, nir_imm_float(b, c), nir_fmul_imm(b, cos0, s));
      dx[k] = nir_fmul(b, rx, rk);
      dy[k] = nir_fmul(b, ry, rk);
      nir_def_as_alu(dx[k])->fp_math_ctrl = nir_fp_exact;
   }
}

static void
test_vogel_offset_fanout_then(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "vogel_then");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[8], *dy[8];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 8);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 8; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_in = zero;
   for (unsigned k = 0; k < 8; ++k)
      sum_in = nir_fadd(&b, sum_in, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, nif);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, sum_in, zero));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "before vogel_then");

   nir_block *then_blk = nir_if_first_then_block(nif);
   const unsigned live_before = count_live_in_divergent(b.impl, then_blk);
   CHECK(live_before >= 16);

   const unsigned cos_before = count_op(b.shader, nir_op_fcos);
   const unsigned sin_before = count_op(b.shader, nir_op_fsin);

   CHECK(agx_nir_opt_remat_branch_cones(b.shader));
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after vogel_then");

   const unsigned live_after = count_live_in_divergent(b.impl, then_blk);
   /* 16 derived offsets replaced by 3 shared roots (cos0, sin0, radius) + sum_pre. */
   CHECK(live_after <= live_before - 12);
   /* SFU roots (fcos/fsin) must NOT be cloned. */
   CHECK(count_op(b.shader, nir_op_fcos) == cos_before);
   CHECK(count_op(b.shader, nir_op_fsin) == sin_before);

   /* Verify exact flag preserved on cloned dx[k] multiplies inside then_blk. */
   unsigned exact_fmuls_in_then = 0;
   nir_foreach_instr(instr, then_blk) {
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fmul && (alu->fp_math_ctrl & nir_fp_exact))
            exact_fmuls_in_then++;
      }
   }
   CHECK(exact_fmuls_in_then == 8);

   ralloc_free(b.shader);
}

static void
test_else_branch_remat(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "vogel_else");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[6], *dy[6];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 6);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_push_else(&b, nif);
   nir_def *sum_else = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_else = nir_fadd(&b, sum_else, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, nif);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, zero, sum_else));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   nir_block *else_blk = nir_if_first_else_block(nif);
   const unsigned live_before = count_live_in_divergent(b.impl, else_blk);
   CHECK(agx_nir_opt_remat_branch_cones(b.shader));
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after vogel_else");
   const unsigned live_after = count_live_in_divergent(b.impl, else_blk);
   CHECK(live_after <= live_before - 8);

   ralloc_free(b.shader);
}

static void
test_nested_subblock_placement(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "nested");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *c1 = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);
   nir_def *c2 = nir_flt_imm(&b, angle, 2.0f);

   nir_def *dx[6], *dy[6];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 6);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_if *outer = nir_push_if(&b, c1);
   nir_if *inner = nir_push_if(&b, c2);
   nir_def *sum_in = zero;
   for (unsigned k = 0; k < 6; ++k)
      sum_in = nir_fadd(&b, sum_in, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, inner);
   nir_def *outer_v = nir_if_phi(&b, sum_in, zero);
   nir_pop_if(&b, outer);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, outer_v, zero));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   CHECK(agx_nir_opt_remat_branch_cones(b.shader));
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after nested");

   ralloc_free(b.shader);
}

static void
test_skip_live_out_after_if(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "live_out");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[6], *dy[6];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 6);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_in = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_in = nir_fadd(&b, sum_in, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, nif);

   /* Every dx/dy is STILL used after the if -> cannot kill live range. */
   nir_def *sum_post = nir_if_phi(&b, sum_in, sum_pre);
   for (unsigned k = 0; k < 6; ++k)
      sum_post = nir_fadd(&b, sum_post, nir_fadd(&b, dx[k], dy[k]));
   nir_store_global(&b, sum_post, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   CHECK(!agx_nir_opt_remat_branch_cones(b.shader));
   nir_validate_shader(b.shader, "after live_out");

   ralloc_free(b.shader);
}

static void
test_skip_used_in_other_branch(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "other_branch");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[6], *dy[6];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 6);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_t = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_t = nir_fadd(&b, sum_t, nir_fadd(&b, dx[k], dy[k]));
   nir_push_else(&b, nif);
   nir_def *sum_e = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_e = nir_fadd(&b, sum_e, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, nif);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, sum_t, sum_e));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   CHECK(!agx_nir_opt_remat_branch_cones(b.shader));
   nir_validate_shader(b.shader, "after other_branch");

   ralloc_free(b.shader);
}

static void
test_skip_cross_loop_remat(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "cross_loop");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[6], *dy[6];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 6);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_loop *loop = nir_push_loop(&b);
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_in = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 6; ++k)
      sum_in = nir_fadd(&b, sum_in, nir_fadd(&b, dx[k], dy[k]));
   nir_store_global(&b, nir_fadd(&b, sum_pre, sum_in), nir_imm_int64(&b, 0x1000));
   nir_pop_if(&b, nif);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   /* Must not sink/rematerialize loop-invariant offsets into a loop body. */
   CHECK(!agx_nir_opt_remat_branch_cones(b.shader));
   nir_validate_shader(b.shader, "after cross_loop");

   ralloc_free(b.shader);
}

static void
test_skip_unprofitable_unique_leaves(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "unprofitable");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *vals[4];
   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *a = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, nir_u2u64(&b, nir_channel(&b, gid, 0)), k * 16));
      nir_def *c = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, nir_u2u64(&b, nir_channel(&b, gid, 1)), k * 16 + 8));
      vals[k] = nir_fadd(&b, a, c);
      sum_pre = nir_fadd(&b, sum_pre, vals[k]);
   }

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_in = zero;
   for (unsigned k = 0; k < 4; ++k)
      sum_in = nir_fadd(&b, sum_in, vals[k]);
   nir_pop_if(&b, nif);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, sum_in, zero));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   nir_divergence_analysis(b.shader);
   /* 4 outputs (8h) need 8 unique leaves (16h) -> must not rematerialize. */
   CHECK(!agx_nir_opt_remat_branch_cones(b.shader));
   nir_validate_shader(b.shader, "after unprofitable");

   ralloc_free(b.shader);
}

static void
test_nir_pass_with_preamble_and_stale_metadata(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                     "preamble_and_stale_md");

   /* Attach a real preamble function to ensure skipping func->is_preamble
    * properly reports nir_no_progress() under NIR_PASS validation. */
   nir_function *pre = nir_function_create(b.shader, "preamble");
   pre->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre);
   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_store_global(&pb, nir_imm_float(&pb, 1.0f), nir_imm_int64(&pb, 0x2000));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *angle = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *cos0 = nir_fcos(&b, angle);
   nir_def *sin0 = nir_fsin(&b, angle);
   nir_def *radius = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 1)), 0.5f);
   nir_def *cond = nir_flt_imm(&b, nir_u2f32(&b, nir_channel(&b, gid, 2)), 1.0f);

   nir_def *dx[8], *dy[8];
   build_rotated_offsets(&b, cos0, sin0, radius, dx, dy, 8);

   nir_def *sum_pre = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 8; ++k)
      sum_pre = nir_fadd(&b, sum_pre, nir_fadd(&b, dx[k], dy[k]));

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *sum_in = zero;
   for (unsigned k = 0; k < 8; ++k)
      sum_in = nir_fadd(&b, sum_in, nir_fadd(&b, dx[k], dy[k]));
   nir_pop_if(&b, nif);

   nir_def *res = nir_fadd(&b, sum_pre, nir_if_phi(&b, sum_in, zero));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   /* Deliberately invalidate all metadata (including block_index and
    * divergence) and zero num_blocks to mimic NIR_DEBUG=invalidate_metadata. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_progress(true, impl, nir_metadata_none);
      impl->num_blocks = 0;
   }

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_remat_branch_cones);
   CHECK(progress);
   nir_foreach_function_impl(impl, b.shader) {
      CHECK(!(impl->valid_metadata & nir_metadata_not_properly_reset));
   }
   nir_validate_shader(b.shader, "after preamble_and_stale_md");

   ralloc_free(b.shader);
}
int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_vogel_offset_fanout_then();
   test_else_branch_remat();
   test_nested_subblock_placement();
   test_skip_live_out_after_if();
   test_skip_used_in_other_branch();
   test_skip_cross_loop_remat();
   test_skip_unprofitable_unique_leaves();
   test_nir_pass_with_preamble_and_stale_metadata();
   glsl_type_singleton_decref();
   puts("PASS agx_nir_remat_branch_cones");
   return 0;
}
