/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_subsume_dom_ubo_bounds():
 *  - folds dominated constant-record CBV bounds checks proven by a preamble
 *    or main-program zero-page-guarded load_constant_agx nonzero guard
 *  - preserves ACCESS_CAN_SPECULATE on soft-fault targets and clears it on
 *    non-soft-fault targets for subsumed loads
 *  - handles inverted guards (hdr == 0 -> else branch) and direct ult guards
 *  - safely ignores vector if-conditions and skips vertex shaders
 */

#include "agx_nir.h"
#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_ult_ops(const nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ult)
            n++;
      }
   }
   return n;
}

static nir_def *
emit_zero_page_ubo_load(nir_builder *b, nir_def *desc, uint32_t rec,
                        unsigned access, nir_intrinsic_instr **out_load)
{
   nir_def *zero_lo = nir_imm_int(b, (uint32_t)AGX_ZERO_PAGE_ADDRESS);
   nir_def *zero_hi = nir_imm_int(b, (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32));
   nir_def *in_bounds = nir_ult(b, nir_imm_int(b, rec), nir_channel(b, desc, 2));
   nir_def *lo = nir_bcsel(b, in_bounds, nir_channel(b, desc, 0), zero_lo);
   nir_def *hi = nir_bcsel(b, in_bounds, nir_channel(b, desc, 1), zero_hi);
   nir_def *base = nir_pack_64_2x32_split(b, lo, hi);
   nir_def *val = nir_load_constant_agx(
      b, 1, 32, base, nir_imm_int(b, rec),
      .format = PIPE_FORMAT_R32_UINT, .access = access);
   if (out_load)
      *out_load = nir_instr_as_intrinsic(nir_def_instr(val));
   return val;
}

static void
test_dom_ubo_preamble_proving_load(bool soft_fault)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL,
      soft_fault ? "dom_ubo_pre_sf" : "dom_ubo_pre_nosf");

   /* Build a @preamble that loads desc and proves record 200 via zero-page
    * guarded load_constant_agx, storing the result to preamble slot 20. */
   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   b.impl->preamble = pre_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *pre_root = nir_load_preamble(&pb, 1, 64, .base = 0);
   nir_def *pre_desc = nir_load_constant_agx(
      &pb, 4, 32, pre_root, nir_imm_int(&pb, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
   nir_def *pre_hdr = emit_zero_page_ubo_load(
      &pb, pre_desc, 200u,
      ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
   nir_store_preamble(&pb, pre_hdr, .base = 20,
                      .preamble_class = nir_preamble_class_general);

   /* Main loads the structurally equivalent descriptor, branches on hdr != 0,
    * and loads record 64 (subsumed) and record 250 (not subsumed). */
   nir_def *hdr = nir_load_preamble(&b, 1, 32, .base = 20,
                                    .preamble_class = nir_preamble_class_general);
   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

   nir_intrinsic_instr *load_subsumed = NULL;
   nir_intrinsic_instr *load_higher = NULL;
   nir_push_if(&b, nir_ine_imm(&b, hdr, 0));
   {
      nir_def *v0 = emit_zero_page_ubo_load(
         &b, desc, 64u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, &load_subsumed);
      nir_def *v1 = emit_zero_page_ubo_load(
         &b, desc, 250u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, &load_higher);
      nir_store_global(&b, nir_iadd(&b, v0, v1),
                       nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before dom_ubo preamble test");
   CHECK(count_ult_ops(b.shader) == 2);

   CHECK(agx_nir_subsume_dom_ubo_bounds(b.shader, soft_fault));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after dom_ubo preamble test");

   /* Record 64 collapsed; record 250 (> 200) must remain guarded. */
   CHECK(count_ult_ops(b.shader) == 1);
   /* Soft-fault keeps ACCESS_CAN_SPECULATE; non-soft-fault clears it. */
   CHECK(((nir_intrinsic_access(load_subsumed) & ACCESS_CAN_SPECULATE) != 0) ==
         soft_fault);
   /* Unsubsumed load retains its original ACCESS_CAN_SPECULATE. */
   CHECK((nir_intrinsic_access(load_higher) & ACCESS_CAN_SPECULATE) != 0);

   ralloc_free(b.shader);
}

static void
test_dom_ubo_inverted_and_direct_guards(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dom_ubo_inverted_direct");

   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 32u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
   nir_def *other_desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 96u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

   nir_def *hdr = emit_zero_page_ubo_load(
      &b, desc, 120u,
      ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);

   /* if (hdr == 0) -> then branch proves NOTHING; else branch proves 120 < z. */
   nir_push_if(&b, nir_ieq_imm(&b, hdr, 0));
   {
      nir_def *v_then = emit_zero_page_ubo_load(
         &b, desc, 16u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&b, v_then, nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v_else = emit_zero_page_ubo_load(
         &b, desc, 16u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_def *v_other = emit_zero_page_ubo_load(
         &b, other_desc, 16u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&b, nir_iadd(&b, v_else, v_other),
                       nir_imm_int64(&b, 0x4000000004ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   /* Direct guard: if (ult(80, other_desc.z)) subsumes rec 40 on other_desc. */
   nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 80u),
                           nir_channel(&b, other_desc, 2)));
   {
      nir_def *v_dir = emit_zero_page_ubo_load(
         &b, other_desc, 40u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&b, v_dir, nir_imm_int64(&b, 0x4000000008ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before inverted/direct dom_ubo");
   /* 1 hdr + 1 v_then + 1 v_else + 1 v_other + 1 direct if + 1 v_dir = 6 */
   CHECK(count_ult_ops(b.shader) == 6);

   CHECK(agx_nir_subsume_dom_ubo_bounds(b.shader, true));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after inverted/direct dom_ubo");

   /* v_else and v_dir folded (2 removed); hdr, v_then, v_other, direct if remain. */
   CHECK(count_ult_ops(b.shader) == 4);

   ralloc_free(b.shader);
}

static void
test_dom_ubo_vector_cond_and_vertex_skip(void)
{
   /* Non-scalar 2-input ALU op (ball_fequal2) as if-condition must not crash
    * nir_scalar_chase_alu_src. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "dom_ubo_vec_cond");
   nir_def *a = nir_load_preamble(&b, 2, 32, .base = 0);
   nir_def *c = nir_load_preamble(&b, 2, 32, .base = 4);
   nir_def *eq2 = nir_ball_fequal2(&b, a, c);
   nir_push_if(&b, eq2);
   {
      nir_store_global(&b, nir_channel(&b, a, 0),
                       nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before vec_cond dom_ubo");
   CHECK(!agx_nir_subsume_dom_ubo_bounds(b.shader, true));
   nir_validate_shader(b.shader, "after vec_cond dom_ubo");
   ralloc_free(b.shader);

   /* Vertex shaders must be skipped. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, NULL, "dom_ubo_vs_skip");
   nir_def *root = nir_load_preamble(&vb, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &vb, 4, 32, root, nir_imm_int(&vb, 32u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
   nir_push_if(&vb, nir_ult(&vb, nir_imm_int(&vb, 80u),
                            nir_channel(&vb, desc, 2)));
   {
      nir_def *v = emit_zero_page_ubo_load(
         &vb, desc, 40u,
         ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&vb, v, nir_imm_int64(&vb, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&vb, NULL);
   CHECK(!agx_nir_subsume_dom_ubo_bounds(vb.shader, true));
   ralloc_free(vb.shader);
}

static void
test_dom_ubo_iand_chained_clears_speculate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "dom_ubo_iand_nosf");

   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
   nir_def *extra_cond = nir_ine_imm(
      &b, nir_load_preamble(&b, 1, 32, .base = 12,
                            .preamble_class = nir_preamble_class_general),
      0);

   nir_def *hdr = emit_zero_page_ubo_load(
      &b, desc, 200u, ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);

   nir_intrinsic_instr *load_chained = NULL;
   nir_push_if(&b, nir_ine_imm(&b, hdr, 0));
   {
      nir_def *zero_lo = nir_imm_int(&b, (uint32_t)AGX_ZERO_PAGE_ADDRESS);
      nir_def *zero_hi = nir_imm_int(&b, (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32));
      nir_def *in_bounds = nir_ult(&b, nir_imm_int(&b, 64u),
                                   nir_channel(&b, desc, 2));
      nir_def *chained = nir_iand(&b, in_bounds, extra_cond);
      nir_def *lo = nir_bcsel(&b, chained, nir_channel(&b, desc, 0), zero_lo);
      nir_def *hi = nir_bcsel(&b, chained, nir_channel(&b, desc, 1), zero_hi);
      nir_def *base = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *val = nir_load_constant_agx(
         &b, 1, 32, base, nir_imm_int(&b, 64u),
         .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      load_chained = nir_instr_as_intrinsic(nir_def_instr(val));
      nir_store_global(&b, val, nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before dom_ubo iand test");
   CHECK(count_ult_ops(b.shader) == 2);

   CHECK(agx_nir_subsume_dom_ubo_bounds(b.shader, false));
   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after dom_ubo iand test");

   /* Subsumed ult folded and ACCESS_CAN_SPECULATE cleared across iand chain. */
   CHECK(count_ult_ops(b.shader) == 1);
   CHECK((nir_intrinsic_access(load_chained) & ACCESS_CAN_SPECULATE) == 0);

   ralloc_free(b.shader);
}

static void
test_dom_ubo_preamble_partial_overwrite(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "dom_ubo_pre_partial_overwrite");

   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   b.impl->preamble = pre_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *pre_root = nir_load_preamble(&pb, 1, 64, .base = 0);
   nir_def *pre_desc = nir_load_constant_agx(
      &pb, 4, 32, pre_root, nir_imm_int(&pb, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
   nir_def *pre_hdr = emit_zero_page_ubo_load(
      &pb, pre_desc, 200u,
      ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
   /* 32-bit write occupies half-slots [20, 22), then 16-bit write at 21
    * partially overwrites the upper half. */
   nir_store_preamble(&pb, pre_hdr, .base = 20,
                      .preamble_class = nir_preamble_class_general);
   nir_store_preamble(&pb, nir_imm_intN_t(&pb, 1, 16), .base = 21,
                      .preamble_class = nir_preamble_class_general);

   nir_def *hdr = nir_load_preamble(&b, 1, 32, .base = 20,
                                    .preamble_class = nir_preamble_class_general);
   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

   nir_push_if(&b, nir_ine_imm(&b, hdr, 0));
   {
      nir_def *v0 = emit_zero_page_ubo_load(
         &b, desc, 64u, ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&b, v0, nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before dom_ubo partial overwrite");
   CHECK(!agx_nir_subsume_dom_ubo_bounds(b.shader, true));
   CHECK(count_ult_ops(b.shader) == 1);
   nir_validate_shader(b.shader, "after dom_ubo partial overwrite");

   ralloc_free(b.shader);
}

static void
test_dom_ubo_signed_negative_index_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "dom_ubo_sign_extend_neg");

   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_constant_agx(
      &b, 4, 32, root, nir_imm_int(&b, 64u),
      .format = PIPE_FORMAT_R32_UINT,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

   nir_def *zero_lo = nir_imm_int(&b, (uint32_t)AGX_ZERO_PAGE_ADDRESS);
   nir_def *zero_hi = nir_imm_int(&b, (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32));
   nir_def *in_bounds = nir_ult(&b, nir_imm_int(&b, 200u),
                                nir_channel(&b, desc, 2));
   nir_def *lo = nir_bcsel(&b, in_bounds, nir_channel(&b, desc, 0), zero_lo);
   nir_def *hi = nir_bcsel(&b, in_bounds, nir_channel(&b, desc, 1), zero_hi);
   nir_def *base = nir_pack_64_2x32_split(&b, lo, hi);
   /* 16-bit 0xff00 with sign_extend = true is -256, not in the zero page. */
   nir_def *hdr = nir_load_constant_agx(
      &b, 1, 32, base, nir_imm_intN_t(&b, 0xff00, 16),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = true,
      .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

   nir_push_if(&b, nir_ine_imm(&b, hdr, 0));
   {
      nir_def *v0 = emit_zero_page_ubo_load(
         &b, desc, 64u, ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, NULL);
      nir_store_global(&b, v0, nir_imm_int64(&b, 0x4000000000ull),
                       .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before dom_ubo sign_extend neg");
   CHECK(!agx_nir_subsume_dom_ubo_bounds(b.shader, true));
   CHECK(count_ult_ops(b.shader) == 2);
   nir_validate_shader(b.shader, "after dom_ubo sign_extend neg");

   ralloc_free(b.shader);
}

static void
test_dom_ubo_clear_speculate_non_constant_and_if_use(void)
{
   /* (i) Non-load_constant_agx access-bearing load (load_agx) must also have
    * ACCESS_CAN_SPECULATE cleared under !soft_fault. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "dom_ubo_clear_spec_load_agx");

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, root, nir_imm_int(&b, 64u),
         .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

      nir_intrinsic_instr *load_agx_intr = NULL;
      nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 200u),
                              nir_channel(&b, desc, 2)));
      {
         nir_def *zero_lo = nir_imm_int(&b, (uint32_t)AGX_ZERO_PAGE_ADDRESS);
         nir_def *zero_hi = nir_imm_int(&b, (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32));
         nir_def *in_bounds = nir_ult(&b, nir_imm_int(&b, 64u),
                                      nir_channel(&b, desc, 2));
         nir_def *lo = nir_bcsel(&b, in_bounds, nir_channel(&b, desc, 0), zero_lo);
         nir_def *hi = nir_bcsel(&b, in_bounds, nir_channel(&b, desc, 1), zero_hi);
         nir_def *base = nir_pack_64_2x32_split(&b, lo, hi);
         nir_def *val = nir_load_agx(
            &b, 1, 32, base, nir_imm_int(&b, 64u),
            .format = PIPE_FORMAT_R32_UINT,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                      ACCESS_CAN_SPECULATE);
         load_agx_intr = nir_instr_as_intrinsic(nir_def_instr(val));
         nir_store_global(&b, val, nir_imm_int64(&b, 0x4000000000ull),
                          .write_mask = 0x1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before dom_ubo load_agx clear_spec");
      CHECK(agx_nir_subsume_dom_ubo_bounds(b.shader, false));
      nir_opt_constant_folding(b.shader);
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after dom_ubo load_agx clear_spec");
      CHECK(count_ult_ops(b.shader) == 1);
      CHECK((nir_intrinsic_access(load_agx_intr) & ACCESS_CAN_SPECULATE) == 0);
      ralloc_free(b.shader);
   }

   /* (ii) Comparison feeding a nir_if condition under !soft_fault must fail
    * closed and not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "dom_ubo_if_use_nosf");

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_constant_agx(
         &b, 4, 32, root, nir_imm_int(&b, 64u),
         .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

      nir_intrinsic_instr *inner_load = NULL;
      nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 200u),
                              nir_channel(&b, desc, 2)));
      {
         nir_def *inner_cmp = nir_ult(&b, nir_imm_int(&b, 64u),
                                      nir_channel(&b, desc, 2));
         nir_push_if(&b, inner_cmp);
         {
            nir_def *base = nir_pack_64_2x32_split(
               &b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));
            nir_def *val = nir_load_constant_agx(
               &b, 1, 32, base, nir_imm_int(&b, 64u),
               .format = PIPE_FORMAT_R32_UINT,
               .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
            inner_load = nir_instr_as_intrinsic(nir_def_instr(val));
            nir_store_global(&b, val, nir_imm_int64(&b, 0x4000000000ull),
                             .write_mask = 0x1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before dom_ubo if_use nosf");
      CHECK(!agx_nir_subsume_dom_ubo_bounds(b.shader, false));
      CHECK(count_ult_ops(b.shader) == 2);
      CHECK((nir_intrinsic_access(inner_load) & ACCESS_CAN_SPECULATE) != 0);
      nir_validate_shader(b.shader, "after dom_ubo if_use nosf");
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_dom_ubo_preamble_proving_load(true);
   test_dom_ubo_preamble_proving_load(false);
   test_dom_ubo_inverted_and_direct_guards();
   test_dom_ubo_vector_cond_and_vertex_skip();
   test_dom_ubo_iand_chained_clears_speculate();
   test_dom_ubo_preamble_partial_overwrite();
   test_dom_ubo_signed_negative_index_rejected();
   test_dom_ubo_clear_speculate_non_constant_and_if_use();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "agx_nir_subsume_dom_ubo_bounds: %u failure(s)\n",
              failures);
      return EXIT_FAILURE;
   }
   printf("agx_nir_subsume_dom_ubo_bounds: all tests passed\n");
   return EXIT_SUCCESS;
}
