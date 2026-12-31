/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Check the surviving operands as well as the number of selects. Swizzles,
 * overlapping guards and escapes can all make the wrong arm look cheaper.
 */

#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifndef NDEBUG
#include <sys/wait.h>
#include <unistd.h>
#endif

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
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
test_nested_intra_block_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_nested");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *sum = nir_iadd(&b, inner, x);
   nir_def *outer = nir_bcsel(&b, cond, x, sum);

   nir_intrinsic_instr *store = nir_store_agx(
      &b, outer, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "nested");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(store->src[0].ssa == outer);
   CHECK(nir_def_as_alu(outer)->src[1].src.ssa == x);
   CHECK(nir_def_as_alu(outer)->src[2].src.ssa == sum);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == z);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == x);

   ralloc_free(b.shader);
}

static void
test_boolean_implication(nir_op op, bool value, bool const_then)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_implication");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *c1 = nir_ine_imm(&b, x, 0);
   nir_def *c2 = nir_ine_imm(&b, y, 0);

   /* Observe the sum only when guard == value. A constant arm with the
    * opposite value forces the other arm to be selected.
    */
   nir_def *guard;
   if (op == nir_op_bcsel) {
      nir_def *k = nir_imm_bool(&b, !value);
      guard = const_then ? nir_bcsel(&b, c1, k, c2) : nir_bcsel(&b, c1, c2, k);
   } else {
      guard = nir_build_alu2(&b, op, c1, c2);
   }

   nir_def *lhs = nir_bcsel(&b, c1, x, z);
   nir_def *rhs = nir_bcsel(&b, nir_inot(&b, c2), y, lhs);
   nir_def *sum = nir_iadd(&b, lhs, rhs);
   nir_def *outer =
      value ? nir_bcsel(&b, guard, sum, x) : nir_bcsel(&b, guard, x, sum);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, outer, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "implication");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == (op == nir_op_bcsel ? 2 : 1));
   CHECK(store->src[0].ssa == outer);
   CHECK(nir_def_as_alu(outer)->src[value ? 1 : 2].src.ssa == sum);
   bool c1_value = op == nir_op_bcsel ? !const_then : value;
   nir_def *expected = c1_value ? x : z;
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == expected);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == (value ? expected : y));

   ralloc_free(b.shader);
}

static void
test_enclosing_if_guard(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_if");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_intrinsic_instr *then_store, *else_store;
   nir_push_if(&b, cond);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      then_store = nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      else_store = nir_store_agx(&b, sel, base, nir_imm_int(&b, 1),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "if_guard");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(then_store->src[0].ssa == y);
   CHECK(else_store->src[0].ssa == z);

   ralloc_free(b.shader);
}

static void
test_escape(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_safety");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, inner, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, inner, x);
   nir_def *outer = nir_bcsel(&b, cond, x, sum);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 1),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "escape");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(store->src[0].ssa == inner);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == inner);

   ralloc_free(b.shader);
}

static void
test_mixed_uses(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_mixed_uses");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *guarded = nir_bcsel(&b, cond, inner, x);
   nir_def *sum = nir_iadd(&b, guarded, inner);
   nir_store_agx(&b, sum, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   /* The unguarded ALU use must remove cond from the intersection. */
   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "mixed uses");
   CHECK(nir_def_as_alu(guarded)->src[1].src.ssa == inner);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == inner);
   ralloc_free(b.shader);
}

static void
test_else_loop_subgroup(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_else_loop");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *other = nir_ine_imm(&b, y, 0);

   nir_push_if(&b, cond);
   nir_push_else(&b, NULL);
   nir_push_loop(&b);
   /* The enclosing guard holds in the producing lane. A guard on the
    * consumer of a subgroup read cannot be propagated to that lane.
    */
   nir_def *known = nir_bcsel(&b, cond, y, z);
   nir_def *unknown = nir_bcsel(&b, other, x, y);
   nir_def *first = nir_read_first_invocation(&b, known);
   nir_def *second = nir_read_first_invocation(&b, unknown);
   nir_def *outer = nir_bcsel(&b, other, first, second);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "else loop subgroup");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(nir_def_as_intrinsic(first)->src[0].ssa == z);
   CHECK(nir_def_as_intrinsic(second)->src[0].ssa == unknown);
   ralloc_free(b.shader);
}

static void
test_swizzled_arm(bool constant, bool shared)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_swizzle");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 0), 0);
   nir_def *arm =
      constant ? nir_imm_ivec3(&b, 3, 5, 7) : nir_iadd_imm(&b, gid, 1);
   nir_def *inner = nir_bcsel(&b, cond, arm, gid);
   nir_alu_src *selected = &nir_def_as_alu(inner)->src[1];
   selected->swizzle[0] = 1;
   selected->swizzle[1] = 2;
   selected->swizzle[2] = 0;
   nir_def *sum = nir_iadd(&b, inner, gid);
   nir_alu_src *use = &nir_def_as_alu(sum)->src[0];
   use->swizzle[0] = 2;
   use->swizzle[1] = 1;
   use->swizzle[2] = 0;
   nir_def *outer = nir_bcsel(&b, cond, sum, gid);
   nir_store_agx(&b, nir_channel(&b, outer, 0), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *extra = NULL;
   if (shared) {
      extra = nir_channel(&b, inner, 1);
      nir_store_agx(&b, extra, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   }

   /* The selected arm is yzx, read as zyx. Deleting the select must
    * compose these to xzy. If another use keeps it live, only the
    * constant arm can bypass it here.
    */
   bool rewrite = !shared || constant;
   nir_validate_shader(b.shader, "before swizzle");
   CHECK(agx_nir_opt_bcsel_guard(b.shader) == rewrite);
   nir_validate_shader(b.shader, "after swizzle");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == (shared ? 2 : 1));
   CHECK(use->src.ssa == (rewrite ? arm : inner));
   CHECK(use->swizzle[0] == (rewrite ? 0 : 2));
   CHECK(use->swizzle[1] == (rewrite ? 2 : 1));
   CHECK(use->swizzle[2] == (rewrite ? 1 : 0));
   if (shared) {
      CHECK(nir_def_as_alu(extra)->src[0].src.ssa == inner);
      CHECK(nir_def_as_alu(extra)->src[0].swizzle[0] == 1);
   }
   ralloc_free(b.shader);
}

static void
test_swizzled_store(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_store");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 0), 0);
   nir_push_if(&b, cond);
   nir_def *sel = nir_bcsel(&b, cond, gid, nir_imm_ivec3(&b, 1, 2, 3));
   nir_alu_src *arm = &nir_def_as_alu(sel)->src[1];
   arm->swizzle[0] = 2;
   arm->swizzle[1] = 0;
   arm->swizzle[2] = 1;
   nir_intrinsic_instr *store = nir_store_agx(
      &b, sel, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* A store cannot carry an ALU swizzle. Keep the original component
    * order at the store by materializing it before the removed select.
    */
   nir_validate_shader(b.shader, "before swizzled store");
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "after swizzled store");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   nir_alu_instr *mov = nir_def_as_alu(store->src[0].ssa);
   CHECK(mov->op == nir_op_mov);
   CHECK(mov->src[0].src.ssa == gid);
   CHECK(mov->src[0].swizzle[0] == 2);
   CHECK(mov->src[0].swizzle[1] == 0);
   CHECK(mov->src[0].swizzle[2] == 1);
   ralloc_free(b.shader);
}

static void
test_conflicting_facts(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_conflict");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));
   nir_def *inner = nir_bcsel(&b, cond, nir_imm_int(&b, 1), nir_imm_int(&b, 2));
   nir_def *outer = nir_bcsel(&b, never, inner, x);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "conflicting facts");
   CHECK(nir_def_as_alu(outer)->src[1].src.ssa == inner);
   ralloc_free(b.shader);
}

static void
test_identical_arms_bcsel_guard(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_identical_arms");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *sel = nir_bcsel(&b, cond, u, u);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, sel, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "identical arms");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(store->src[0].ssa == u);
   ralloc_free(b.shader);
}

static void
test_trivial_bcsel_clears_non_uniform(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "trivial_bcsel_non_uniform");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_off = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, coord, 0), 0);

   /* Identical-arm bcsel makes the handle artificially divergent. */
   nir_def *sel_off = nir_bcsel(&b, cond, h_off, h_off);
   nir_def *tex_h = nir_load_constant_agx(&b, 1, 32, base, sel_off);
   nir_def *samp_h = nir_load_constant_agx(&b, 1, 32, base,
                                           nir_iadd_imm(&b, sel_off, 4));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_non_uniform = true;
   tex->sampler_non_uniform = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_u2f32(&b, coord));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_agx(&b, &tex->def, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   CHECK(agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cleared non_uniform");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(!tex->texture_non_uniform);
   CHECK(!tex->sampler_non_uniform);
   CHECK(!tex_h->divergent);
   CHECK(!samp_h->divergent);
   ralloc_free(b.shader);
}

static void
test_divergent_handle_keeps_non_uniform(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "divergent_keeps_non_uniform");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h0 = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h1 = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, coord, 0), 0);

   nir_def *sel_h = nir_bcsel(&b, cond, h0, h1);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_non_uniform = true;
   tex->sampler_non_uniform = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_u2f32(&b, coord));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, sel_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_agx(&b, &tex->def, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   /* sampler_non_uniform has no divergent sampler handle so it clears,
    * while genuinely divergent texture_non_uniform must remain set. */
   CHECK(agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   nir_validate_shader(b.shader, "keeps texture_non_uniform");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(tex->texture_non_uniform);
   CHECK(!tex->sampler_non_uniform);
   /* Re-running is a no-op once sampler_non_uniform has cleared. */
   CHECK(!agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   ralloc_free(b.shader);
}

static nir_def *
build_6elem_lut(nir_builder *b, nir_def *idx)
{
   nir_def *c2 = nir_ilt_imm(b, idx, 2);
   nir_def *s0 = nir_bcsel(b, c2, nir_imm_float(b, 0.25f),
                           nir_imm_float(b, -0.25f));
   nir_def *c4 = nir_ilt_imm(b, idx, 4);
   nir_def *s1 = nir_bcsel(b, c4, nir_imm_float(b, -0.25f),
                           nir_imm_float(b, -0.125f));
   nir_def *c6 = nir_ilt_imm(b, idx, 6);
   nir_def *s2 = nir_bcsel(b, c6, nir_imm_float(b, -0.375f),
                           nir_imm_float(b, 0.375f));
   nir_def *c5 = nir_ilt_imm(b, idx, 5);
   nir_def *s3 = nir_bcsel(b, c5, s1, s2);
   nir_def *c3 = nir_ilt_imm(b, idx, 3);
   return nir_bcsel(b, c3, s0, s3);
}

static void
test_aligned_cmp_even_odd_lut_tree(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "aligned_cmp_lut");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 4);

   /* Matches lowered vec2[] LUT indexing: even = (0 * 1) + (idx << 1),
    * odd = even + 1. */
   nir_def *even =
      nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1), idx,
                      nir_imm_int(&b, 1));
   nir_def *odd = nir_iadd_imm(&b, even, 1);

   nir_def *vx = build_6elem_lut(&b, even);
   nir_def *vy = build_6elem_lut(&b, odd);
   nir_store_agx(&b, nir_vec2(&b, vx, vy), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32_FLOAT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 10);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 10);

   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_lut");

   /* Even tree: c3==c4 and c5==c6 collapse s1 & s2 -> 3 bcsels, 3 ilts.
    * Odd tree: c2==c3 and c4==c5 collapse s0 & s1 -> 3 bcsels, 3 ilts. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 6);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 6);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_stride4_and_overflow_guards(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_stride4");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_load_subgroup_invocation(&b);
   nir_def *m4 = nir_ishl_imm(&b, idx, 2);

   /* m4 < 1, m4 < 2, m4 < 3 all canonicalize to m4 < 4. */
   nir_def *a = nir_ilt_imm(&b, m4, 1);
   nir_def *c = nir_ilt_imm(&b, m4, 3);
   /* Impossible equality: (m4 & 3) == 0 != 2 -> false. */
   nir_def *eq = nir_ieq_imm(&b, m4, 2);
   /* LHS const: 3 < m4 -> 0 < m4. */
   nir_def *lhs = nir_ilt(&b, nir_imm_int(&b, 3), m4);
   /* Overflow guard: m4 < INT32_MAX must not wrap to INT32_MIN. */
   nir_def *ovf = nir_ilt_imm(&b, m4, INT32_MAX);

   nir_def *res = nir_iand(&b, nir_ior(&b, a, c),
                           nir_iand(&b, nir_inot(&b, eq),
                                    nir_iand(&b, lhs, ovf)));
   nir_store_agx(&b, nir_b2i32(&b, res), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_stride4");

   /* eq folded away; a and c CSEd into one ilt(m4, 4); lhs became ilt(0, m4);
    * ovf stayed ilt(m4, INT32_MAX). */
   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 3);
   CHECK(nir_src_as_int(nir_def_as_alu(lhs)->src[0].src) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(ovf)->src[1].src) == INT32_MAX);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_compound_boolean_queries(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_compound_bool");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *ca = nir_ine_imm(&b, x, 0);
   nir_def *cb = nir_ine_imm(&b, y, 0);

   nir_intrinsic_instr *st_or, *st_and_not, *st_and, *st_xor;
   nir_push_if(&b, ca);
   {
      nir_def *s_or = nir_bcsel(&b, nir_ior(&b, ca, cb), x, y);
      st_or = nir_store_agx(&b, s_or, base, nir_imm_int(&b, 0),
                            .format = PIPE_FORMAT_R32_UINT);

      nir_def *s_an = nir_bcsel(&b, nir_iand(&b, nir_inot(&b, ca), cb), x, y);
      st_and_not = nir_store_agx(&b, s_an, base, nir_imm_int(&b, 1),
                                 .format = PIPE_FORMAT_R32_UINT);

      nir_push_if(&b, cb);
      {
         nir_def *s_and = nir_bcsel(&b, nir_iand(&b, ca, cb), x, z);
         st_and = nir_store_agx(&b, s_and, base, nir_imm_int(&b, 2),
                                .format = PIPE_FORMAT_R32_UINT);
         nir_def *s_xor = nir_bcsel(&b, nir_ixor(&b, ca, cb), x, z);
         st_xor = nir_store_agx(&b, s_xor, base, nir_imm_int(&b, 3),
                                .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "compound_bool");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(st_or->src[0].ssa == x);
   CHECK(st_and_not->src[0].ssa == y);
   CHECK(st_and->src[0].ssa == x);
   CHECK(st_xor->src[0].ssa == z);
   ralloc_free(b.shader);
}

static void
test_comparison_implication_int_and_float_nan_safety(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cmp_impl");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *fx = nir_u2f32(&b, x);
   nir_def *fy = nir_u2f32(&b, y);

   nir_intrinsic_instr *st_ige, *st_ieq, *st_ine, *st_swap_ige, *st_ult;
   nir_push_if(&b, nir_ilt(&b, x, y));
   {
      st_ige = nir_store_agx(&b, nir_bcsel(&b, nir_ige(&b, x, y), x, z), base,
                             nir_imm_int(&b, 0),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ieq = nir_store_agx(&b, nir_bcsel(&b, nir_ieq(&b, x, y), x, z), base,
                             nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ine = nir_store_agx(&b, nir_bcsel(&b, nir_ine(&b, x, y), x, z), base,
                             nir_imm_int(&b, 2),
                             .format = PIPE_FORMAT_R32_UINT);
      st_swap_ige = nir_store_agx(&b, nir_bcsel(&b, nir_ige(&b, y, x), x, z),
                                  base, nir_imm_int(&b, 3),
                                  .format = PIPE_FORMAT_R32_UINT);
      /* Signed ilt must NOT imply unsigned ult. */
      st_ult = nir_store_agx(&b, nir_bcsel(&b, nir_ult(&b, x, y), x, z), base,
                             nir_imm_int(&b, 4),
                             .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_intrinsic_instr *st_fge_t, *st_fge_swap, *st_fneu_t, *st_fge_nan;
   nir_push_if(&b, nir_flt(&b, fx, fy));
   {
      st_fge_t = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fx, fy), x, z),
                               base, nir_imm_int(&b, 5),
                               .format = PIPE_FORMAT_R32_UINT);
      st_fge_swap = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fy, fx), x, z),
                                  base, nir_imm_int(&b, 6),
                                  .format = PIPE_FORMAT_R32_UINT);
      st_fneu_t = nir_store_agx(&b, nir_bcsel(&b, nir_fneu(&b, fx, fy), x, z),
                                base, nir_imm_int(&b, 7),
                                .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* flt == false must NOT prove fge == true (both are false on NaN). */
      st_fge_nan = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fx, fy), x, z),
                                 base, nir_imm_int(&b, 8),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 9);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cmp_implication");

   /* Only st_ult and st_fge_nan survive (2 bcsels). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(st_ige->src[0].ssa == z);
   CHECK(st_ieq->src[0].ssa == z);
   CHECK(st_ine->src[0].ssa == x);
   CHECK(st_swap_ige->src[0].ssa == x);
   CHECK(nir_def_is_alu(st_ult->src[0].ssa) &&
         nir_def_as_alu(st_ult->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_fge_t->src[0].ssa == z);
   CHECK(st_fge_swap->src[0].ssa == x);
   CHECK(st_fneu_t->src[0].ssa == x);
   CHECK(nir_def_is_alu(st_fge_nan->src[0].ssa) &&
         nir_def_as_alu(st_fge_nan->src[0].ssa)->op == nir_op_bcsel);
   ralloc_free(b.shader);
}

static void
test_cross_block_zero_pressure_bypass(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cross_block");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *sel = nir_bcsel(&b, cond, zero, x);
   nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_def *sum = NULL;
   nir_push_if(&b, cond);
   {
      sum = nir_iadd(&b, sel, y);
      nir_store_agx(&b, sum, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "cross_block_bypass");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == zero);
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_16_and_64bit_and_swizzle(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_16_64_swz");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);

   /* 16-bit stride-4 alignment + signed overflow guard at INT16_MAX. */
   nir_def *m4_16 = nir_ishl_imm(&b, nir_u2u16(&b, nir_channel(&b, gid, 0)), 2);
   nir_def *lt16 = nir_ilt(&b, m4_16, nir_imm_intN_t(&b, 3, 16));
   nir_def *eq16 = nir_ieq(&b, m4_16, nir_imm_intN_t(&b, 2, 16));
   nir_def *ovf16 = nir_ilt(&b, m4_16, nir_imm_intN_t(&b, INT16_MAX, 16));

   /* 64-bit stride-8 alignment + unsigned overflow guard at UINT64_MAX. */
   nir_def *m8_64 = nir_ishl_imm(&b, nir_u2u64(&b, nir_channel(&b, gid, 0)), 3);
   nir_def *lt64 = nir_ult(&b, m8_64, nir_imm_int64(&b, 5));
   nir_def *eq64 = nir_ieq(&b, m8_64, nir_imm_int64(&b, 4));
   nir_def *ovf64 = nir_ult(&b, m8_64, nir_imm_intN_t(&b, UINT64_MAX, 64));

   /* Non-zero vector swizzle component: (gid << 2).y < 3 -> < 4. */
   nir_def *v4 = nir_ishl_imm(&b, gid, 2);
   nir_def *lt_swz =
      nir_ult(&b, nir_channel(&b, v4, 1), nir_imm_int(&b, 3));

   nir_def *all =
      nir_iand(&b, nir_iand(&b, lt16, nir_iand(&b, nir_inot(&b, eq16), ovf16)),
               nir_iand(&b, nir_iand(&b, lt64, nir_iand(&b, nir_inot(&b, eq64), ovf64)),
                        lt_swz));
   nir_store_agx(&b, nir_b2i32(&b, all), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_opt_copy_prop(b.shader);
   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_16_64_swz");

   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(lt16)->src[1].src) == 4);
   CHECK(nir_src_as_int(nir_def_as_alu(ovf16)->src[1].src) == INT16_MAX);
   CHECK(nir_src_as_uint(nir_def_as_alu(lt64)->src[1].src) == 8);
   CHECK(nir_src_as_uint(nir_def_as_alu(ovf64)->src[1].src) == UINT64_MAX);
   CHECK(nir_src_as_uint(nir_def_as_alu(lt_swz)->src[1].src) == 4);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_rich_known_mod(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_rich_mod");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);

   /* (4*x + 1) * 3 == 3 (mod 4) */
   nir_def *mul_odd =
      nir_amul(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, x, 2), 1),
               nir_imm_int(&b, 3));
   nir_def *c_mul = nir_ilt_imm(&b, mul_odd, 2);

   /* (x << 2) & 0xff == 0 (mod 4) */
   nir_def *masked = nir_iand_imm(&b, nir_ishl_imm(&b, x, 2), 0xff);
   nir_def *c_and = nir_ult_imm(&b, masked, 3);

   /* x | 1 == 1 (mod 2) even for unknown x */
   nir_def *odd_or = nir_ior_imm(&b, x, 1);
   nir_def *c_or = nir_ieq_imm(&b, odd_or, 0);

   /* bcsel(cond, 4*x, 4*y + 2) == 0 (mod 2) */
   nir_def *sel_even =
      nir_bcsel(&b, nir_ine_imm(&b, x, 0), nir_ishl_imm(&b, x, 2),
                nir_iadd_imm(&b, nir_ishl_imm(&b, y, 2), 2));
   nir_def *c_sel = nir_ieq_imm(&b, sel_even, 3);

   /* u2u32(ishl16(x16, 2)) == 0 (mod 4) */
   nir_def *casted = nir_u2u32(&b, nir_ishl_imm(&b, nir_u2u16(&b, x), 2));
   nir_def *c_cast = nir_ult_imm(&b, casted, 1);

   /* ushr((x << 3) | 4, 2) == 1 (mod 2) */
   nir_def *shr_odd =
      nir_ushr_imm(&b, nir_ior_imm(&b, nir_ishl_imm(&b, x, 3), 4), 2);
   nir_def *c_shr = nir_ieq_imm(&b, shr_odd, 0);

   nir_def *res =
      nir_iand(&b, nir_iand(&b, c_mul, c_and),
               nir_iand(&b, nir_iand(&b, nir_inot(&b, c_or), nir_inot(&b, c_sel)),
                        nir_iand(&b, c_cast, nir_inot(&b, c_shr))));
   nir_store_agx(&b, nir_b2i32(&b, res), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_opt_copy_prop(b.shader);
   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_rich_mod");

   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(c_mul)->src[1].src) == 3);
   CHECK(nir_src_as_uint(nir_def_as_alu(c_and)->src[1].src) == 4);
   CHECK(nir_src_as_uint(nir_def_as_alu(c_cast)->src[1].src) == 4);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_const_bound_int_implications(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_const_int");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *a = nir_channel(&b, gid, 1);
   nir_def *c = nir_channel(&b, gid, 2);

   nir_intrinsic_instr *st_ult8, *st_eq5, *st_ne5, *st_gt3, *st_ult2, *st_ilt8;
   nir_push_if(&b, nir_ult_imm(&b, x, 4));
   {
      st_ult8 = nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 8), a, c),
                              base, nir_imm_int(&b, 0),
                              .format = PIPE_FORMAT_R32_UINT);
      st_eq5 = nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 5), a, c),
                             base, nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ne5 = nir_store_agx(&b, nir_bcsel(&b, nir_ine_imm(&b, x, 5), a, c),
                             base, nir_imm_int(&b, 2),
                             .format = PIPE_FORMAT_R32_UINT);
      /* Discrete boundary: x < 4 => !(3 < x). */
      st_gt3 = nir_store_agx(&b,
                             nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, 3), x),
                                       a, c),
                             base, nir_imm_int(&b, 3),
                             .format = PIPE_FORMAT_R32_UINT);
      /* Unknown: x < 4 does not determine x < 2. */
      st_ult2 = nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 2), a, c),
                              base, nir_imm_int(&b, 4),
                              .format = PIPE_FORMAT_R32_UINT);
      /* Unsigned fact must not imply signed comparison. */
      st_ilt8 = nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 8), a, c),
                              base, nir_imm_int(&b, 5),
                              .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Unsigned endpoint clamping: x != 0 => x >= 1 and !(x < 1),
    * but NOT signed !(x < 1). */
   nir_intrinsic_instr *st_ne0_ult1, *st_ne0_uge1, *st_ne0_ilt1;
   nir_push_if(&b, nir_ine_imm(&b, x, 0));
   {
      st_ne0_ult1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 6), .format = PIPE_FORMAT_R32_UINT);
      st_ne0_uge1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_uge_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 7), .format = PIPE_FORMAT_R32_UINT);
      st_ne0_ilt1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 8), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Signed range pinch: x >= 3 && x < 4 => x == 3. */
   nir_intrinsic_instr *st_pinch_eq3, *st_pinch_eq4;
   nir_push_if(&b, nir_ige_imm(&b, x, 3));
   {
      nir_push_if(&b, nir_ilt_imm(&b, x, 4));
      {
         st_pinch_eq3 =
            nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 3), a, c), base,
                          nir_imm_int(&b, 9), .format = PIPE_FORMAT_R32_UINT);
         st_pinch_eq4 =
            nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 4), a, c), base,
                          nir_imm_int(&b, 10), .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Intra-block cascaded equality select: bcsel(x == 0, bcsel(x == 1, a, c), a). */
   nir_def *inner_eq1 = nir_bcsel(&b, nir_ieq_imm(&b, x, 1), a, c);
   nir_def *outer_eq0 = nir_bcsel(&b, nir_ieq_imm(&b, x, 0), inner_eq1, a);
   nir_intrinsic_instr *st_cascade =
      nir_store_agx(&b, outer_eq0, base, nir_imm_int(&b, 11),
                    .format = PIPE_FORMAT_R32_UINT);

   /* Signed negative bound: x < -1 => x < 0 and !(x == 0). */
   nir_intrinsic_instr *st_neg_ilt0, *st_neg_eq0;
   nir_push_if(&b, nir_ilt_imm(&b, x, -1));
   {
      st_neg_ilt0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 0), a, c), base,
                       nir_imm_int(&b, 12), .format = PIPE_FORMAT_R32_UINT);
      st_neg_eq0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 0), a, c), base,
                       nir_imm_int(&b, 13), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 15);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "const_bound_int");

   /* Surviving bcsels: st_ult2, st_ilt8, st_ne0_ilt1, and outer_eq0 (4). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(st_ult8->src[0].ssa == a);
   CHECK(st_eq5->src[0].ssa == c);
   CHECK(st_ne5->src[0].ssa == a);
   CHECK(st_gt3->src[0].ssa == c);
   CHECK(nir_def_is_alu(st_ult2->src[0].ssa) &&
         nir_def_as_alu(st_ult2->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_ilt8->src[0].ssa) &&
         nir_def_as_alu(st_ilt8->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_ne0_ult1->src[0].ssa == c);
   CHECK(st_ne0_uge1->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_ne0_ilt1->src[0].ssa) &&
         nir_def_as_alu(st_ne0_ilt1->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_pinch_eq3->src[0].ssa == a);
   CHECK(st_pinch_eq4->src[0].ssa == c);
   CHECK(nir_def_is_alu(st_cascade->src[0].ssa) &&
         nir_def_as_alu(st_cascade->src[0].ssa)->op == nir_op_bcsel &&
         nir_def_as_alu(st_cascade->src[0].ssa)->src[1].src.ssa == c);
   CHECK(st_neg_ilt0->src[0].ssa == a);
   CHECK(st_neg_eq0->src[0].ssa == c);
   ralloc_free(b.shader);
}

static void
test_const_bound_float_implications_nan_safe(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_const_float");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *fx = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *a = nir_channel(&b, gid, 1);
   nir_def *c = nir_channel(&b, gid, 2);

   nir_intrinsic_instr *st_lt1, *st_ge1, *st_ne1, *st_lt025, *st_nan_q;
   nir_intrinsic_instr *st_else_lt025, *st_else_ne025, *st_else_ge025;
   nir_push_if(&b, nir_flt_imm(&b, fx, 0.5f));
   {
      st_lt1 = nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 1.0f), a, c),
                             base, nir_imm_int(&b, 0),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ge1 = nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, 1.0f), a, c),
                             base, nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ne1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fneu_imm(&b, fx, 1.0f), a, c),
                       base, nir_imm_int(&b, 2),
                       .format = PIPE_FORMAT_R32_UINT);
      /* Unknown: fx < 0.5 does not determine fx < 0.25. */
      st_lt025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 3),
                       .format = PIPE_FORMAT_R32_UINT);
      /* NaN constant query must be skipped cleanly. */
      st_nan_q =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, NAN), a, c), base,
                       nir_imm_int(&b, 4), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* !(fx < 0.5): fx may be NaN or >= 0.5.
       * fx < 0.25 is FALSE even for NaN; fx != 0.25 is TRUE even for NaN;
       * fx >= 0.25 MUST NOT fold (false for NaN, true for >= 0.5). */
      st_else_lt025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 5),
                       .format = PIPE_FORMAT_R32_UINT);
      st_else_ne025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fneu_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 6),
                       .format = PIPE_FORMAT_R32_UINT);
      st_else_ge025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 7),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Signed zero equality: fx < -0.0 implies fx < +0.0. */
   nir_intrinsic_instr *st_negzero;
   nir_push_if(&b, nir_flt_imm(&b, fx, -0.0f));
   {
      st_negzero =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 8), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Subnormal float constants under hardware FTZ flush to 0.0f:
    * fge(fx, subnorm) must NOT prove !feq(fx, 0.0f), and
    * feq(fx, 0.0f) must NOT prove flt(fx, subnorm). */
   nir_def *subnorm32 = nir_imm_int(&b, 0x00000001u);
   nir_intrinsic_instr *st_subnorm_fact, *st_subnorm_query, *st_subnorm16;
   nir_push_if(&b, nir_fge(&b, fx, subnorm32));
   {
      st_subnorm_fact =
         nir_store_agx(&b, nir_bcsel(&b, nir_feq_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 9), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_feq_imm(&b, fx, 0.0f));
   {
      st_subnorm_query =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt(&b, fx, subnorm32), a, c),
                       base, nir_imm_int(&b, 10),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_def *hx = nir_f2f16(&b, fx);
   nir_def *subnorm16 = nir_imm_intN_t(&b, 0x0001u, 16);
   nir_push_if(&b, nir_fge(&b, hx, subnorm16));
   {
      st_subnorm16 =
         nir_store_agx(&b, nir_bcsel(&b, nir_feq_imm(&b, hx, 0.0f), a, c), base,
                       nir_imm_int(&b, 11), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 12);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "const_bound_float");

   /* Surviving bcsels: st_lt025, st_nan_q, st_else_ge025, and the 3 subnormal
    * FTZ guards (6). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 6);
   CHECK(st_lt1->src[0].ssa == a);
   CHECK(st_ge1->src[0].ssa == c);
   CHECK(st_ne1->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_lt025->src[0].ssa) &&
         nir_def_as_alu(st_lt025->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_nan_q->src[0].ssa) &&
         nir_def_as_alu(st_nan_q->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_else_lt025->src[0].ssa == c);
   CHECK(st_else_ne025->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_else_ge025->src[0].ssa) &&
         nir_def_as_alu(st_else_ge025->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_negzero->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_subnorm_fact->src[0].ssa) &&
         nir_def_as_alu(st_subnorm_fact->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_subnorm_query->src[0].ssa) &&
         nir_def_as_alu(st_subnorm_query->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_subnorm16->src[0].ssa) &&
         nir_def_as_alu(st_subnorm16->src[0].ssa)->op == nir_op_bcsel);
   ralloc_free(b.shader);
}

static void
test_bcsel_guard_no_bcsel_fast_out(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_no_bcsel");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_store_agx(&b, nir_iadd_imm(&b, x, 1), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   ralloc_free(b.shader);
}

static void
test_pool_growth_over_32_distinct_guards(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_pool_growth");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);

   const unsigned count = 48;
   nir_def *mids[48];
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *cond = nir_ine_imm(&b, x, (int)(i + 1));
      nir_def *inner = nir_bcsel(&b, cond, y, z);
      mids[i] = nir_iadd(&b, inner, x);
      nir_def *outer = nir_bcsel(&b, cond, mids[i], z);
      acc = nir_ixor(&b, acc, outer);
   }
   nir_store_agx(&b, acc, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == count * 2);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "pool_growth");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == count);
   for (unsigned i = 0; i < count; ++i)
      CHECK(nir_def_as_alu(mids[i])->src[0].src.ssa == y);
   ralloc_free(b.shader);
}

static void
test_alu_chain_guard_id_sharing(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_chain_share");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   /* Single-use ALU chain propagating guard ID across 16 steps without
    * allocating distinct pool slots. */
   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *step0 = nir_iadd(&b, inner, x);
   nir_def *cur = step0;
   for (unsigned i = 1; i < 16; ++i) {
      if ((i & 1u) == 0)
         cur = nir_iadd(&b, cur, x);
      else
         cur = nir_ixor(&b, cur, cur);
   }
   nir_def *outer = nir_bcsel(&b, cond, cur, z);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   /* Chain with an intermediate escape: inner_esc must NOT fold because its
    * guard collapses to cf_guards in O(1). */
   nir_def *inner_esc = nir_bcsel(&b, cond, y, z);
   nir_def *step_esc = nir_iadd(&b, inner_esc, x);
   nir_store_agx(&b, step_esc, base, nir_imm_int(&b, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *outer_esc = nir_bcsel(&b, cond, nir_iadd(&b, step_esc, y), z);
   nir_store_agx(&b, outer_esc, base, nir_imm_int(&b, 2),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "chain_share");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 3);
   CHECK(nir_def_as_alu(step0)->src[0].src.ssa == y);
   CHECK(nir_def_as_alu(step_esc)->src[0].src.ssa == inner_esc);
   ralloc_free(b.shader);
}

static void
test_large_block_span_heap_fallback(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_heap_span");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);

   nir_def *c_lt4 = nir_ult_imm(&b, x, 4);
   nir_def *c_lt8 = nir_ult_imm(&b, x, 8);
   nir_def *early_inner = nir_bcsel(&b, c_lt8, y, z);
   nir_def *early_outer = nir_bcsel(&b, c_lt4, early_inner, z);

   /* Push SSA span well past stack_guard_id[2048] and stack_ssa_defs[1024]. */
   nir_def *acc = early_outer;
   for (unsigned i = 0; i < 2200; ++i)
      acc = nir_iadd_imm(&b, acc, 1);

   nir_def *late_cond = nir_ine_imm(&b, y, 0);
   nir_def *late_inner = nir_bcsel(&b, late_cond, acc, z);
   nir_def *late_sum = nir_iadd(&b, late_inner, x);
   nir_def *late_outer = nir_bcsel(&b, late_cond, late_sum, z);
   nir_store_agx(&b, late_outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "heap_span");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(nir_def_as_alu(early_outer)->src[1].src.ssa == y);
   CHECK(nir_def_as_alu(late_sum)->src[0].src.ssa == acc);
   ralloc_free(b.shader);
}

static void
test_conflicting_and_non_conflicting_merge(void)
{
   /* Subcase 1 & 2: conflicting use merged with valid guarded use in both
    * orders must retain the valid guard and fold inner. */
   for (unsigned order = 0; order < 2; ++order) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_conflict_merge");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u_conflict, *u_valid;
      if (order == 0) {
         u_conflict = nir_bcsel(&b, never, inner, x);
         u_valid = nir_bcsel(&b, cond, inner, z);
      } else {
         u_valid = nir_bcsel(&b, cond, inner, z);
         u_conflict = nir_bcsel(&b, never, inner, x);
      }
      nir_store_agx(&b, nir_iadd(&b, u_conflict, u_valid), base,
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "conflict_merge");
      CHECK(nir_def_as_alu(u_conflict)->src[1].src.ssa == y);
      CHECK(nir_def_as_alu(u_valid)->src[1].src.ssa == y);
      ralloc_free(b.shader);
   }

   /* Subcase 3: conflicting use + unguarded ALU use -> collapses to cf_guards,
    * must NOT fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_conflict_unguarded");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u_conflict = nir_bcsel(&b, never, inner, x);
      nir_def *u_plain = nir_iadd(&b, inner, z);
      nir_store_agx(&b, nir_iadd(&b, u_conflict, u_plain), base,
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "conflict_unguarded");
      CHECK(nir_def_as_alu(u_plain)->src[0].src.ssa == inner);
      ralloc_free(b.shader);
   }

   /* Subcase 4: two conflicting uses stay conflicting and must NOT fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_two_conflicts");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never1 = nir_iand(&b, cond, nir_inot(&b, cond));
      nir_def *never2 = nir_iand(&b, nir_inot(&b, cond), cond);

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u1 = nir_bcsel(&b, never1, inner, x);
      nir_def *u2 = nir_bcsel(&b, never2, inner, z);
      nir_store_agx(&b, nir_iadd(&b, u1, u2), base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);

      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "two_conflicts");
      CHECK(nir_def_as_alu(u1)->src[1].src.ssa == inner);
      CHECK(nir_def_as_alu(u2)->src[1].src.ssa == inner);
      ralloc_free(b.shader);
   }

   /* Subcase 5: conflicting enclosing cf_guards must not fold guarded bcsel,
    * while still folding identical-arm bcsel. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cf_conflict");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);

      nir_intrinsic_instr *st_guarded = NULL, *st_ident = NULL;
      nir_push_if(&b, cond);
      {
         nir_push_if(&b, cond);
         nir_push_else(&b, NULL);
         {
            nir_def *s_guarded = nir_bcsel(&b, cond, y, z);
            nir_def *s_ident = nir_bcsel(&b, cond, y, y);
            st_guarded = nir_store_agx(&b, s_guarded, base, nir_imm_int(&b, 0),
                                       .format = PIPE_FORMAT_R32_UINT);
            st_ident = nir_store_agx(&b, s_ident, base, nir_imm_int(&b, 1),
                                     .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cf_conflict");
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
      CHECK(nir_def_is_alu(st_guarded->src[0].ssa) &&
            nir_def_as_alu(st_guarded->src[0].ssa)->op == nir_op_bcsel);
      CHECK(st_ident->src[0].ssa == y);
      ralloc_free(b.shader);
   }
}

static void
test_lazy_ssa_defs_after_bcsel_removal(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_lazy_ssa_defs");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *c0 = nir_ine_imm(&b, y, 0);
   nir_def *b0 = nir_ine_imm(&b, z, 0);

   /* Block 1 removes 1-bit bcsels before ssa_defs is lazily built. */
   nir_push_if(&b, c0);
   {
      nir_def *ident1 = nir_bcsel(&b, c0, b0, b0);
      nir_def *raw1 = nir_bcsel(&b, c0, ident1, nir_imm_bool(&b, false));
      nir_store_agx(&b, nir_b2i32(&b, raw1), base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Block 2 triggers lazy ssa_defs via comparison implication, then removes
    * another 1-bit bcsel and runs a second comparison implication query. */
   nir_intrinsic_instr *st_cmp1 = NULL, *st_cmp2 = NULL;
   nir_push_if(&b, nir_ult_imm(&b, x, 4));
   {
      nir_def *s1 = nir_bcsel(&b, nir_ult_imm(&b, x, 8), y, z);
      st_cmp1 = nir_store_agx(&b, s1, base, nir_imm_int(&b, 1),
                              .format = PIPE_FORMAT_R32_UINT);

      nir_def *ident2 = nir_bcsel(&b, c0, b0, b0);
      nir_store_agx(&b, nir_b2i32(&b, ident2), base, nir_imm_int(&b, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_def *s2 = nir_bcsel(&b, nir_uge_imm(&b, x, 8), y, z);
      st_cmp2 = nir_store_agx(&b, s2, base, nir_imm_int(&b, 3),
                              .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 5);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "lazy_ssa_defs");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(st_cmp1->src[0].ssa == y);
   CHECK(st_cmp2->src[0].ssa == z);
   ralloc_free(b.shader);
}

static void
test_guarded_bool_and_cmp_folding(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_bool_and_cmp");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *e = nir_ine_imm(&b, y, 7);

   /* Wrap condition in nir_op_mov to verify agx_bcsel_guard_add chases mov. */
   nir_def *c_lt4 = nir_mov(&b, nir_ult_imm(&b, x, 4));

   nir_intrinsic_instr *st_lt8, *st_and, *st_or, *st_xor, *st_eq, *st_ne;
   nir_intrinsic_instr *st_lt2, *st_and2, *st_ieq32;
   nir_push_if(&b, c_lt4);
   {
      /* No bcsel in this shader: guarded 1-bit ALUs must still simplify. */
      st_lt8 = nir_store_agx(&b, nir_b2i32(&b, nir_ult_imm(&b, x, 8)), base,
                             nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
      st_and = nir_store_agx(&b, nir_b2i32(&b, nir_iand(&b, nir_ult_imm(&b, x, 8), e)),
                             base, nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_or = nir_store_agx(&b, nir_b2i32(&b, nir_ior(&b, nir_uge_imm(&b, x, 8), e)),
                            base, nir_imm_int(&b, 2),
                            .format = PIPE_FORMAT_R32_UINT);
      st_xor = nir_store_agx(&b, nir_b2i32(&b, nir_ixor(&b, nir_ult_imm(&b, x, 8), e)),
                             base, nir_imm_int(&b, 3),
                             .format = PIPE_FORMAT_R32_UINT);
      st_eq = nir_store_agx(&b, nir_b2i32(&b, nir_ieq(&b, nir_ult_imm(&b, x, 8), e)),
                            base, nir_imm_int(&b, 4),
                            .format = PIPE_FORMAT_R32_UINT);
      st_ne = nir_store_agx(&b, nir_b2i32(&b, nir_ine(&b, nir_uge_imm(&b, x, 8), e)),
                            base, nir_imm_int(&b, 5),
                            .format = PIPE_FORMAT_R32_UINT);

      /* Negatives: unproven bound, unproven iand, and 32-bit ieq. */
      nir_def *c_lt2 = nir_ult_imm(&b, x, 2);
      st_lt2 = nir_store_agx(&b, nir_b2i32(&b, c_lt2), base, nir_imm_int(&b, 6),
                             .format = PIPE_FORMAT_R32_UINT);
      st_and2 = nir_store_agx(&b, nir_b2i32(&b, nir_iand(&b, c_lt2, e)), base,
                              nir_imm_int(&b, 7),
                              .format = PIPE_FORMAT_R32_UINT);
      st_ieq32 = nir_store_agx(&b, nir_b2i32(&b, nir_ieq(&b, y, z)), base,
                               nir_imm_int(&b, 8),
                               .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "guarded_bool_and_cmp");

   nir_alu_instr *a_lt8 = nir_def_as_alu(st_lt8->src[0].ssa);
   CHECK(nir_src_is_const(a_lt8->src[0].src) &&
         nir_src_as_bool(a_lt8->src[0].src));
   CHECK(nir_def_as_alu(st_and->src[0].ssa)->src[0].src.ssa == e);
   CHECK(nir_def_as_alu(st_or->src[0].ssa)->src[0].src.ssa == e);
   nir_alu_instr *xor_res =
      nir_def_as_alu(nir_def_as_alu(st_xor->src[0].ssa)->src[0].src.ssa);
   CHECK(xor_res->op == nir_op_inot && xor_res->src[0].src.ssa == e);
   CHECK(nir_def_as_alu(st_eq->src[0].ssa)->src[0].src.ssa == e);
   CHECK(nir_def_as_alu(st_ne->src[0].ssa)->src[0].src.ssa == e);

   CHECK(nir_def_as_alu(nir_def_as_alu(st_lt2->src[0].ssa)->src[0].src.ssa)->op ==
         nir_op_ult);
   CHECK(nir_def_as_alu(nir_def_as_alu(st_and2->src[0].ssa)->src[0].src.ssa)->op ==
         nir_op_iand);
   CHECK(nir_def_as_alu(nir_def_as_alu(st_ieq32->src[0].ssa)->src[0].src.ssa)->op ==
         nir_op_ieq);
   ralloc_free(b.shader);
}

static void
test_float_abs_and_neg_bound_implications(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_float_abs_neg");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *fx = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *a = nir_channel(&b, gid, 1);
   nir_def *c = nir_channel(&b, gid, 2);
   nir_def *ax = nir_fabs(&b, fx);
   nir_def *nx = nir_fneg(&b, fx);

   nir_intrinsic_instr *st_abs_lt1, *st_abs_ge_m05, *st_abs_lt_m05;
   nir_intrinsic_instr *st_else_eq0, *st_else_ne0, *st_else_lt0;
   nir_push_if(&b, nir_flt_imm(&b, ax, 0.5f));
   {
      st_abs_lt1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 1.0f), a, c), base,
                       nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
      st_abs_ge_m05 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, -0.5f), a, c),
                       base, nir_imm_int(&b, 1),
                       .format = PIPE_FORMAT_R32_UINT);
      st_abs_lt_m05 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, -0.5f), a, c),
                       base, nir_imm_int(&b, 2),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* !(|x| < 0.5): x is NaN or |x| >= 0.5 -> x == 0 is false, x != 0 is true,
       * x < 0 is unknown. */
      st_else_eq0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_feq_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 3), .format = PIPE_FORMAT_R32_UINT);
      st_else_ne0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fneu_imm(&b, fx, 0.0f), a, c),
                       base, nir_imm_int(&b, 4),
                       .format = PIPE_FORMAT_R32_UINT);
      st_else_lt0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 5), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* x -> |x| and fneg canonicalization (including NaN-safe else branch). */
   nir_intrinsic_instr *st_gt1_abs_lt05, *st_gt1_abs_ge1, *st_gt1_neg, *st_gt1_nabs;
   nir_intrinsic_instr *st_lt1_abs_lt2, *st_ge1_abs_lt05, *st_ge1_abs_ge05;
   nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 1.0f), fx));
   {
      st_gt1_abs_lt05 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, ax, 0.5f), a, c), base,
                       nir_imm_int(&b, 6), .format = PIPE_FORMAT_R32_UINT);
      st_gt1_abs_ge1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, ax, 1.0f), a, c), base,
                       nir_imm_int(&b, 7), .format = PIPE_FORMAT_R32_UINT);
      st_gt1_neg =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, nx, -0.5f), a, c),
                       base, nir_imm_int(&b, 8),
                       .format = PIPE_FORMAT_R32_UINT);
      st_gt1_nabs =
         nir_store_agx(&b,
                       nir_bcsel(&b, nir_flt_imm(&b, nir_fneg(&b, ax), -0.5f),
                                 a, c),
                       base, nir_imm_int(&b, 9),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_flt_imm(&b, fx, 1.0f));
   {
      /* Negative: x < 1.0 does not bound |x| (x may be -10.0). */
      st_lt1_abs_lt2 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, ax, 2.0f), a, c), base,
                       nir_imm_int(&b, 10), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* !(x < 1.0): x >= 1.0 or NaN -> |x| < 0.5 is false even for NaN,
       * while |x| >= 0.5 must NOT fold because NaN makes it false. */
      st_ge1_abs_lt05 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, ax, 0.5f), a, c), base,
                       nir_imm_int(&b, 11), .format = PIPE_FORMAT_R32_UINT);
      st_ge1_abs_ge05 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, ax, 0.5f), a, c), base,
                       nir_imm_int(&b, 12), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Negative-bound fact: x < -2.0 => 1.0 < |x|; -x < -1.0 => x >= 0.5. */
   nir_intrinsic_instr *st_ltm2_abs, *st_neg_fact;
   nir_push_if(&b, nir_flt_imm(&b, fx, -2.0f));
   {
      st_ltm2_abs =
         nir_store_agx(&b,
                       nir_bcsel(&b, nir_flt(&b, nir_imm_float(&b, 1.0f), ax),
                                 a, c),
                       base, nir_imm_int(&b, 13),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_flt_imm(&b, nx, -1.0f));
   {
      st_neg_fact =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, 0.5f), a, c), base,
                       nir_imm_int(&b, 14), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "float_abs_neg");

   CHECK(st_abs_lt1->src[0].ssa == a);
   CHECK(st_abs_ge_m05->src[0].ssa == a);
   CHECK(st_abs_lt_m05->src[0].ssa == c);
   CHECK(st_else_eq0->src[0].ssa == c);
   CHECK(st_else_ne0->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_else_lt0->src[0].ssa) &&
         nir_def_as_alu(st_else_lt0->src[0].ssa)->op == nir_op_bcsel);

   CHECK(st_gt1_abs_lt05->src[0].ssa == c);
   CHECK(st_gt1_abs_ge1->src[0].ssa == a);
   CHECK(st_gt1_neg->src[0].ssa == a);
   CHECK(st_gt1_nabs->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_lt1_abs_lt2->src[0].ssa) &&
         nir_def_as_alu(st_lt1_abs_lt2->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_ge1_abs_lt05->src[0].ssa == c);
   CHECK(nir_def_is_alu(st_ge1_abs_ge05->src[0].ssa) &&
         nir_def_as_alu(st_ge1_abs_ge05->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_ltm2_abs->src[0].ssa == a);
   CHECK(st_neg_fact->src[0].ssa == a);
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_phi_loop_iv_and_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "aligned_cmp_phi");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);

   /* 1. Acyclic merge phi: both arms are 0 mod 4. */
   nir_push_if(&b, nir_ine_imm(&b, x, 0));
   nir_def *even_t = nir_ishl_imm(&b, x, 2);
   nir_block *then_blk = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, NULL);
   nir_def *even_e = nir_iadd_imm(&b, nir_ishl_imm(&b, y, 2), 4);
   nir_block *else_blk = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, NULL);

   nir_block *merge_blk = nir_cursor_current_block(b.cursor);
   nir_phi_instr *mphi = nir_phi_instr_create(b.shader);
   nir_def_init(&mphi->instr, &mphi->def, 1, 32);
   nir_phi_instr_add_src(mphi, then_blk, even_t);
   nir_phi_instr_add_src(mphi, else_blk, even_e);
   nir_instr_insert(nir_before_block(merge_blk), &mphi->instr);
   b.cursor = nir_after_phis(merge_blk);
   nir_intrinsic_instr *st_merge =
      nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, &mphi->def, 2)), base,
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   /* 2. Loop IV phis:
    *   - iv4 = phi(0, iv4 + 4)      -> 0 mod 4 (positive)
    *   - iv_sub = phi(1, iv_sub - 2)-> 1 mod 2 (positive)
    *   - iv_odd = phi(0, iv_odd + 3)-> no invariant parity (negative)
    *   - iv_rsub = phi(1, 4 - iv_rsub) -> reversed sub alternates 1/3 (negative)
    */
   nir_def *c0 = nir_imm_int(&b, 0);
   nir_def *c1 = nir_imm_int(&b, 1);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *iv4 = nir_phi_instr_create(b.shader);
   nir_def_init(&iv4->instr, &iv4->def, 1, 32);
   nir_phi_instr *iv_sub = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_sub->instr, &iv_sub->def, 1, 32);
   nir_phi_instr *iv_odd = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_odd->instr, &iv_odd->def, 1, 32);
   nir_phi_instr *iv_rsub = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_rsub->instr, &iv_rsub->def, 1, 32);

   b.cursor = nir_before_block(hdr);

   nir_intrinsic_instr *st_iv4_eq =
      nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, &iv4->def, 1)), base,
                    nir_imm_int(&b, 1), .format = PIPE_FORMAT_R32_UINT);
   nir_def *c_iv4_lt = nir_ilt_imm(&b, &iv4->def, 5);
   nir_store_agx(&b, nir_b2i32(&b, c_iv4_lt), base, nir_imm_int(&b, 2),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_sub_eq =
      nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, &iv_sub->def, 2)), base,
                    nir_imm_int(&b, 3), .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_odd_eq =
      nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, &iv_odd->def, 1)), base,
                    nir_imm_int(&b, 4), .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_rsub_eq =
      nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, &iv_rsub->def, 3)), base,
                    nir_imm_int(&b, 5), .format = PIPE_FORMAT_R32_UINT);

   nir_def *n_iv4 = nir_iadd_imm(&b, &iv4->def, 4);
   nir_def *n_sub = nir_isub(&b, &iv_sub->def, nir_imm_int(&b, 2));
   nir_def *n_odd = nir_iadd_imm(&b, &iv_odd->def, 3);
   nir_def *n_rsub = nir_isub(&b, nir_imm_int(&b, 4), &iv_rsub->def);

   nir_push_if(&b, nir_uge_imm(&b, n_iv4, 64));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_block *latch = nir_cursor_current_block(b.cursor);

   nir_phi_instr_add_src(iv4, pre, c0);
   nir_phi_instr_add_src(iv4, latch, n_iv4);
   nir_phi_instr_add_src(iv_sub, pre, c1);
   nir_phi_instr_add_src(iv_sub, latch, n_sub);
   nir_phi_instr_add_src(iv_odd, pre, c0);
   nir_phi_instr_add_src(iv_odd, latch, n_odd);
   nir_phi_instr_add_src(iv_rsub, pre, c1);
   nir_phi_instr_add_src(iv_rsub, latch, n_rsub);
   nir_instr_insert(nir_before_block(hdr), &iv4->instr);
   nir_instr_insert(nir_before_block(hdr), &iv_sub->instr);
   nir_instr_insert(nir_before_block(hdr), &iv_odd->instr);
   nir_instr_insert(nir_before_block(hdr), &iv_rsub->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "aligned_cmp_phi before");
   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_phi after");

   nir_alu_instr *m_b2i = nir_def_as_alu(st_merge->src[0].ssa);
   CHECK(nir_src_is_const(m_b2i->src[0].src) &&
         !nir_src_as_bool(m_b2i->src[0].src));
   nir_alu_instr *iv4_b2i = nir_def_as_alu(st_iv4_eq->src[0].ssa);
   CHECK(nir_src_is_const(iv4_b2i->src[0].src) &&
         !nir_src_as_bool(iv4_b2i->src[0].src));
   CHECK(nir_src_as_int(nir_def_as_alu(c_iv4_lt)->src[1].src) == 8);
   nir_alu_instr *sub_b2i = nir_def_as_alu(st_sub_eq->src[0].ssa);
   CHECK(nir_src_is_const(sub_b2i->src[0].src) &&
         !nir_src_as_bool(sub_b2i->src[0].src));
   CHECK(nir_def_as_alu(nir_def_as_alu(st_odd_eq->src[0].ssa)->src[0].src.ssa)->op ==
         nir_op_ieq);
   CHECK(nir_def_as_alu(nir_def_as_alu(st_rsub_eq->src[0].ssa)->src[0].src.ssa)->op ==
         nir_op_ieq);
   ralloc_free(b.shader);
}

static void
test_cross_block_disj_nested_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cross_block_disj");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *cond_a = nir_ine_imm(&b, x, 0);
   nir_def *cond_b = nir_ine_imm(&b, y, 0);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *u[32];
   nir_def *sel[32];
   nir_def *inner_multi = NULL;

   for (unsigned i = 0; i < 32; i++) {
      u[i] = nir_load_preamble(&b, 1, 32, .base = 4 + i * 2);
      if (i == 0) {
         inner_multi = nir_bcsel(&b, cond_b, u[i], zero);
         sel[i] = nir_bcsel(&b, cond_a, u[i], inner_multi);
      } else if (i & 1) {
         nir_def *inner = nir_bcsel(&b, cond_a, u[i], zero);
         sel[i] = nir_bcsel(&b, cond_b, u[i], inner);
      } else {
         nir_def *inner = nir_bcsel(&b, cond_b, u[i], zero);
         sel[i] = nir_bcsel(&b, cond_a, u[i], inner);
      }
   }

   /* Swizzled vec2 arm consumed inside the same dominating disjunctive if. */
   nir_def *uvec = nir_load_preamble(&b, 2, 32, .base = 80);
   nir_def *swz_in =
      nir_bcsel(&b, cond_b, nir_channel(&b, uvec, 1), zero);
   nir_def *swz_sel =
      nir_bcsel(&b, cond_a, nir_channel(&b, uvec, 1), swz_in);

   nir_def *guard = nir_bcsel(&b, cond_a, nir_imm_true(&b), cond_b);
   nir_intrinsic_instr *stores[32];
   nir_intrinsic_instr *swz_store = NULL;
   nir_intrinsic_instr *phi_store = NULL;
   nir_intrinsic_instr *if_cond_store = NULL;

   nir_push_if(&b, guard);
   {
      for (unsigned i = 0; i < 32; i++) {
         stores[i] = nir_store_agx(&b, sel[i], base, nir_imm_int(&b, i),
                                   .format = PIPE_FORMAT_R32_UINT);
      }
      /* Extra use of sel[0] (and nested if condition use of sel[1] != 0) plus
       * a phi inside the guarded region. */
      swz_store = nir_store_agx(&b, swz_sel, base, nir_imm_int(&b, 32),
                                .format = PIPE_FORMAT_R32_UINT);

      nir_def *branch_cond = nir_ine_imm(&b, sel[1], 0);
      nir_push_if(&b, branch_cond);
      nir_block *t_blk = nir_cursor_current_block(b.cursor);
      nir_def *t_val = nir_iadd_imm(&b, sel[0], 1);
      nir_push_else(&b, NULL);
      nir_block *f_blk = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, NULL);

      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, t_blk, t_val);
      nir_phi_instr_add_src(phi, f_blk, sel[2]);
      nir_builder_instr_insert(&b, &phi->instr);
      phi_store = nir_store_agx(&b, &phi->def, base, nir_imm_int(&b, 33),
                                .format = PIPE_FORMAT_R32_UINT);
      if_cond_store =
         nir_store_agx(&b, nir_b2i32(&b, branch_cond), base,
                       nir_imm_int(&b, 34), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 67);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cross_block_disj");

   /* Only the 1-bit disjunctive guard bcsel(cond_a, true, cond_b) survives. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   for (unsigned i = 0; i < 32; i++)
      CHECK(stores[i]->src[0].ssa == u[i]);

   nir_alu_instr *swz_alu = nir_def_as_alu(swz_store->src[0].ssa);
   CHECK(swz_alu->op == nir_op_mov);
   CHECK(swz_alu->src[0].src.ssa == uvec);
   CHECK(swz_alu->src[0].swizzle[0] == 1);

   nir_phi_instr *res_phi = nir_def_as_phi(phi_store->src[0].ssa);
   bool saw_u2 = false;
   nir_foreach_phi_src(psrc, res_phi) {
      if (psrc->src.ssa == u[2])
         saw_u2 = true;
   }
   CHECK(saw_u2);
   nir_alu_instr *bc_alu =
      nir_def_as_alu(nir_def_as_alu(if_cond_store->src[0].ssa)->src[0].src.ssa);
   CHECK(bc_alu->src[0].src.ssa == u[1]);

   ralloc_free(b.shader);
}

static void
test_subsumed_outer_select_and_stale_guard_id(void)
{
   /* Part A: if-converted subsumed outer select s2 = bcsel(a, body, s1) where
    * s1 = bcsel(b, body, fallback) and a => b. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_subsumed_outer");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *u2 = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *fallback = nir_load_preamble(&b, 1, 32, .base = 8);

      nir_def *v = nir_iand_imm(&b, x, 0xf);
      nir_def *is_6 = nir_ieq_imm(&b, v, 6);
      nir_def *is_567 = nir_ult_imm(&b, nir_iadd_imm(&b, v, -5), 3);

      /* Inside body: (x & 0xc) == 4 holds for all v in [5, 7]. */
      nir_def *body =
         nir_bcsel(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xc), 4), u1, u2);
      nir_def *s1 = nir_bcsel(&b, is_567, body, fallback);
      nir_def *s2 = nir_bcsel(&b, is_6, body, s1);

      nir_intrinsic_instr *store = nir_store_agx(
         &b, s2, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      /* Already at fixed point: s2 collapsed to s1 and s1 bypassed body -> u1
       * in a single pass. */
      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "subsumed_outer");

      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
      CHECK(store->src[0].ssa == s1);
      CHECK(nir_def_as_alu(s1)->src[1].src.ssa == u1);
      CHECK(nir_def_as_alu(s1)->src[2].src.ssa == fallback);

      ralloc_free(b.shader);
   }

   /* Part B: stale guard_id soundness regression that directly exercises
    * guard_ids_stale in Pass 2 after Pass 1 collapses outer -> f.
    *
    * cond = (x == 1), p = (y != 0), q = (z != 0).
    * a_cond = cond || p, b_cond = p || q (both escape so guard_id == 0).
    * e = bcsel(a_cond, true, b_cond)  // cond || p || q
    * f = bcsel(e, a, fb)
    * outer = bcsel(cond, a, f)
    *
    * Pass 1 visits e under g = {cond=false}: a_cond is unknown, and even under
    * {cond=false, a_cond=false} (which gives p=false), b_cond = q is still
    * unknown, so e survives untouched into Pass 2. Pass 1 then collapses
    * outer -> f (since cond=true => a_cond=true => e=true => f==a) and sets
    * guard_ids_stale = true.
    *
    * In Pass 2, using e's stale pre-collapse guard {cond=false} with
    * b_cond=false (which adds p=false, q=false) proves a_cond = (cond || p) =
    * false and misfolds e -> b_cond (returning fb instead of a when cond=true,
    * p=false, q=false!). With guard_ids_stale, Pass 2 falls back to cf_guards
    * and keeps e intact.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_stale_guard_id_pass2");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *a = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *fb = nir_load_preamble(&b, 1, 32, .base = 6);

      nir_def *cond = nir_ieq_imm(&b, x, 1);
      nir_def *p = nir_ine_imm(&b, y, 0);
      nir_def *q = nir_ine_imm(&b, z, 0);
      nir_def *a_cond = nir_ior(&b, cond, p);
      nir_def *b_cond = nir_ior(&b, p, q);
      /* Escape a_cond and b_cond so Pass 1 keeps their guard_id at cf_guards. */
      nir_store_agx(&b, nir_b2i32(&b, a_cond), base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_store_agx(&b, nir_b2i32(&b, b_cond), base, nir_imm_int(&b, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_def *e = nir_bcsel(&b, a_cond, nir_imm_true(&b), b_cond);
      nir_def *f = nir_bcsel(&b, e, a, fb);
      nir_def *outer = nir_bcsel(&b, cond, a, f);

      nir_intrinsic_instr *store = nir_store_agx(
         &b, outer, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "stale_guard_id_pass2");

      /* outer must collapse to f, and e must remain bcsel(a_cond, true, b_cond)
       * rather than misfolding to b_cond under stale {cond=false}. */
      CHECK(store->src[0].ssa == f);
      CHECK(nir_def_as_alu(f)->src[0].src.ssa == e);
      CHECK(nir_def_as_alu(e)->op == nir_op_bcsel);
      CHECK(nir_def_as_alu(e)->src[0].src.ssa == a_cond);
      CHECK(nir_src_is_const(nir_def_as_alu(e)->src[1].src) &&
            nir_src_as_bool(nir_def_as_alu(e)->src[1].src));
      CHECK(nir_def_as_alu(e)->src[2].src.ssa == b_cond);
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);

      ralloc_free(b.shader);
   }

   /* Part C: live-range safety in agx_bcsel_resolve_under_guards. When
    * outer = bcsel(a, s1, s2) has both s1 and s2 surviving (multi-use) and
    * resolving through them reaches a deeper arm `deep` that is NOT a direct
    * source of outer, folding is allowed ONLY if `deep` is zero-pressure
    * (load_preamble / load_const), never for a divergent value whose live
    * range would be extended past s1/s2. */
   for (unsigned zero_pressure = 0; zero_pressure < 2; zero_pressure++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_resolved_arm_safe");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);

      nir_def *a = nir_ine_imm(&b, x, 0);
      nir_def *c1 = nir_ult_imm(&b, y, 4);
      nir_def *c2 = nir_ult_imm(&b, z, 4);

      nir_def *deep = zero_pressure ? nir_load_preamble(&b, 1, 32, .base = 4)
                                    : nir_iadd(&b, x, y);
      nir_def *s1 = nir_bcsel(&b, c1, deep, x);
      nir_def *s2 = nir_bcsel(&b, c2, deep, y);
      nir_def *outer = nir_bcsel(&b, a, s1, s2);

      /* Extra uses outside the guard keep s1 and s2 alive. */
      nir_store_agx(&b, s1, base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_store_agx(&b, s2, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_intrinsic_instr *st_outer;
      nir_push_if(&b, nir_iand(&b, c1, c2));
      st_outer = nir_store_agx(&b, outer, base, nir_imm_int(&b, 2),
                               .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      bool progress = agx_nir_opt_bcsel_guard(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "resolved_arm_safe");

      if (zero_pressure) {
         CHECK(progress);
         CHECK(st_outer->src[0].ssa == deep);
         CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
      } else {
         CHECK(!progress);
         CHECK(st_outer->src[0].ssa == outer);
         CHECK(count_alu_op(b.shader, nir_op_bcsel) == 3);
      }

      ralloc_free(b.shader);
   }
}

static void
test_bitmask_and_shifted_unsigned_range_implications(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_bitmask_shifted");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *v = nir_channel(&b, gid, 1);
   nir_def *x_low4 = nir_iand_imm(&b, x, 0xf);

   /* 1. Disjunctive bitmask facts: (x & 0xe) == 2 || (x & 0xf) == 6
    * Both imply bit3 == 0 and bit1 == 1 => (x & 0xa) == 2 and (x & 0xf) != 13. */
   nir_def *m_disj = nir_ior(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xe), 2),
                             nir_ieq_imm(&b, x_low4, 6));
   nir_intrinsic_instr *st_disj_eq;
   nir_intrinsic_instr *st_disj_ne;
   nir_push_if(&b, m_disj);
   st_disj_eq = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xa), 2)), base,
      nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   st_disj_ne = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, x_low4, 13)), base,
      nir_imm_int(&b, 1), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 2. Shifted unsigned range on masked value: ult((x & 0xf) - 5, 3) => [5,7]
    * Implies (x & 0xc) == 4, (x & 0xe) != 2, x_low4 != 4, ult(x_low4, 8),
    * uge(x_low4, 5), while x_low4 == 6 stays live. */
   nir_def *in_567 = nir_ult_imm(&b, nir_iadd_imm(&b, x_low4, -5), 3);
   nir_intrinsic_instr *st_s_mask_eq;
   nir_intrinsic_instr *st_s_mask_ne;
   nir_intrinsic_instr *st_s_eq4;
   nir_intrinsic_instr *st_s_lt8;
   nir_intrinsic_instr *st_s_ge5;
   nir_intrinsic_instr *st_s_eq6;
   nir_push_if(&b, in_567);
   st_s_mask_eq = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xc), 4)), base,
      nir_imm_int(&b, 2), .format = PIPE_FORMAT_R32_UINT);
   st_s_mask_ne = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xe), 2)), base,
      nir_imm_int(&b, 3), .format = PIPE_FORMAT_R32_UINT);
   st_s_eq4 = nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, x_low4, 4)), base,
                            nir_imm_int(&b, 4), .format = PIPE_FORMAT_R32_UINT);
   st_s_lt8 = nir_store_agx(&b, nir_b2i32(&b, nir_ult_imm(&b, x_low4, 8)), base,
                            nir_imm_int(&b, 5), .format = PIPE_FORMAT_R32_UINT);
   st_s_ge5 = nir_store_agx(&b, nir_b2i32(&b, nir_uge_imm(&b, x_low4, 5)), base,
                            nir_imm_int(&b, 6), .format = PIPE_FORMAT_R32_UINT);
   st_s_eq6 = nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, x_low4, 6)), base,
                            nir_imm_int(&b, 7), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 3. Masked lower bound clamped to mask: uge(x & 0xf, 12) => [12, 15]
    * Implies (x & 0xc) == 12. */
   nir_intrinsic_instr *st_ge12_mask;
   nir_push_if(&b, nir_uge_imm(&b, x_low4, 12));
   st_ge12_mask = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xc), 12)), base,
      nir_imm_int(&b, 8), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 4. Negated shifted unsigned range: !ult(v - 5, 3) => v != 6. */
   nir_intrinsic_instr *st_neg_shift;
   nir_push_if(&b, nir_inot(&b, nir_ult_imm(&b, nir_iadd_imm(&b, v, -5), 3)));
   st_neg_shift = nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, v, 6)), base,
                                nir_imm_int(&b, 9),
                                .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 5. Plain facts into shifted unsigned query. */
   nir_intrinsic_instr *st_eq6_to_shift;
   nir_push_if(&b, nir_ieq_imm(&b, v, 6));
   st_eq6_to_shift = nir_store_agx(
      &b, nir_b2i32(&b, nir_ult_imm(&b, nir_iadd_imm(&b, v, -5), 3)), base,
      nir_imm_int(&b, 10), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   nir_intrinsic_instr *st_lt5_to_shift;
   nir_push_if(&b, nir_ult_imm(&b, v, 5));
   st_lt5_to_shift = nir_store_agx(
      &b, nir_b2i32(&b, nir_ult_imm(&b, nir_iadd_imm(&b, v, -5), 3)), base,
      nir_imm_int(&b, 11), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitmask_shifted");

   nir_alu_instr *a;
   a = nir_def_as_alu(st_disj_eq->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_disj_ne->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && !nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_mask_eq->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_mask_ne->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && !nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_eq4->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && !nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_lt8->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_ge5->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_s_eq6->src[0].ssa);
   CHECK(!nir_src_is_const(a->src[0].src));
   a = nir_def_as_alu(st_ge12_mask->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_neg_shift->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && !nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_eq6_to_shift->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && nir_src_as_bool(a->src[0].src));
   a = nir_def_as_alu(st_lt5_to_shift->src[0].ssa);
   CHECK(nir_src_is_const(a->src[0].src) && !nir_src_as_bool(a->src[0].src));

   ralloc_free(b.shader);
}

static void
test_two_var_unsigned_ordering_implications(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_two_var_unsigned");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *y = nir_channel(&b, gid, 0);
   nir_def *h = nir_channel(&b, gid, 1);

   nir_intrinsic_instr *st_h_ne0, *st_h_ge1, *st_h_eq0, *st_y_ne_max;
   nir_push_if(&b, nir_ult(&b, y, h));
   st_h_ne0 = nir_store_agx(&b, nir_b2i32(&b, nir_ine_imm(&b, h, 0)), base,
                            nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   st_h_ge1 = nir_store_agx(&b, nir_b2i32(&b, nir_uge_imm(&b, h, 1)), base,
                            nir_imm_int(&b, 1), .format = PIPE_FORMAT_R32_UINT);
   st_h_eq0 = nir_store_agx(&b, nir_b2i32(&b, nir_ieq_imm(&b, h, 0)), base,
                            nir_imm_int(&b, 2), .format = PIPE_FORMAT_R32_UINT);
   st_y_ne_max =
      nir_store_agx(&b, nir_b2i32(&b, nir_ine_imm(&b, y, UINT32_MAX)), base,
                    nir_imm_int(&b, 3), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   nir_intrinsic_instr *st_rev_ult, *st_rev_uge;
   nir_push_if(&b, nir_ieq_imm(&b, h, 0));
   st_rev_ult = nir_store_agx(&b, nir_b2i32(&b, nir_ult(&b, y, h)), base,
                              nir_imm_int(&b, 4),
                              .format = PIPE_FORMAT_R32_UINT);
   st_rev_uge = nir_store_agx(&b, nir_b2i32(&b, nir_uge(&b, y, h)), base,
                              nir_imm_int(&b, 5),
                              .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   nir_intrinsic_instr *st_max_ult, *st_max_uge;
   nir_push_if(&b, nir_ieq_imm(&b, y, UINT32_MAX));
   st_max_ult = nir_store_agx(&b, nir_b2i32(&b, nir_ult(&b, y, h)), base,
                              nir_imm_int(&b, 6),
                              .format = PIPE_FORMAT_R32_UINT);
   st_max_uge = nir_store_agx(&b, nir_b2i32(&b, nir_uge(&b, y, h)), base,
                              nir_imm_int(&b, 7),
                              .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "two_var_unsigned");

   CHECK(nir_src_is_const(nir_def_as_alu(st_h_ne0->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_h_ne0->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_h_ge1->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_h_ge1->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_h_eq0->src[0].ssa)->src[0].src) &&
         !nir_src_as_bool(nir_def_as_alu(st_h_eq0->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_y_ne_max->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_y_ne_max->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_rev_ult->src[0].ssa)->src[0].src) &&
         !nir_src_as_bool(nir_def_as_alu(st_rev_ult->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_rev_uge->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_rev_uge->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_max_ult->src[0].ssa)->src[0].src) &&
         !nir_src_as_bool(nir_def_as_alu(st_max_ult->src[0].ssa)->src[0].src));
   CHECK(nir_src_is_const(nir_def_as_alu(st_max_uge->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_max_uge->src[0].ssa)->src[0].src));

   ralloc_free(b.shader);
}

static void
test_pass2_const_arm_bcsel_implication_ladder(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_pass2_ladder");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);

   /* 8-deep monotonic OR ladder: bcsel(ult(0,x), true, bcsel(ult(1,x), true, ...))
    * Collapses to ult(0, x) with zero bcsels and zero inots. */
   nir_def *c0 = nir_ult(&b, nir_imm_int(&b, 0), x);
   nir_def *chain = nir_ult(&b, nir_imm_int(&b, 7), x);
   for (int k = 6; k >= 1; k--) {
      nir_def *ck = nir_ult(&b, nir_imm_int(&b, k), x);
      chain = nir_bcsel(&b, ck, nir_imm_true(&b), chain);
   }
   chain = nir_bcsel(&b, c0, nir_imm_true(&b), chain);

   /* AND forms & tautology across all 4 const-arm 1-bit bcsel shapes. */
   nir_def *c_strong = nir_ult_imm(&b, x, 4);
   nir_def *c_weak = nir_ult_imm(&b, x, 8);
   nir_def *and1 = nir_bcsel(&b, c_strong, c_weak, nir_imm_false(&b));
   nir_def *and2 = nir_bcsel(&b, c_weak, c_strong, nir_imm_false(&b));
   nir_def *or1 = nir_bcsel(&b, c_strong, nir_imm_true(&b), c_weak);
   nir_def *taut =
      nir_bcsel(&b, c_strong, nir_imm_true(&b), nir_inot(&b, c_strong));
   nir_def *and_neg_a = nir_bcsel(&b, nir_inot(&b, c_strong), nir_imm_false(&b),
                                  c_weak); /* c_strong && c_weak == c_strong */

   nir_intrinsic_instr *st_chain =
      nir_store_agx(&b, nir_b2i32(&b, chain), base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_and1 =
      nir_store_agx(&b, nir_b2i32(&b, and1), base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_and2 =
      nir_store_agx(&b, nir_b2i32(&b, and2), base, nir_imm_int(&b, 2),
                    .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_or1 =
      nir_store_agx(&b, nir_b2i32(&b, or1), base, nir_imm_int(&b, 3),
                    .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_taut =
      nir_store_agx(&b, nir_b2i32(&b, taut), base, nir_imm_int(&b, 4),
                    .format = PIPE_FORMAT_R32_UINT);
   nir_intrinsic_instr *st_and_neg_a =
      nir_store_agx(&b, nir_b2i32(&b, and_neg_a), base, nir_imm_int(&b, 5),
                    .format = PIPE_FORMAT_R32_UINT);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "pass2_ladder");

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(count_alu_op(b.shader, nir_op_inot) == 0);
   CHECK(nir_def_as_alu(st_chain->src[0].ssa)->src[0].src.ssa == c0);
   CHECK(nir_def_as_alu(st_and1->src[0].ssa)->src[0].src.ssa == c_strong);
   CHECK(nir_def_as_alu(st_and2->src[0].ssa)->src[0].src.ssa == c_strong);
   CHECK(nir_def_as_alu(st_or1->src[0].ssa)->src[0].src.ssa == c_weak);
   CHECK(nir_src_is_const(nir_def_as_alu(st_taut->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_taut->src[0].ssa)->src[0].src));
   CHECK(nir_def_as_alu(st_and_neg_a->src[0].ssa)->src[0].src.ssa == c_strong);

   ralloc_free(b.shader);
}

static void
test_pass1_known_bool_input_subst(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_pass1_bool_subst");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);

   /* outer_cond defined outside if, consumed by ALU inside stronger if. */
   nir_def *outer_cond = nir_ult_imm(&b, x, 8);
   nir_intrinsic_instr *st;

   nir_push_if(&b, nir_ult_imm(&b, x, 4));
   nir_def *sum = nir_iadd(&b, nir_b2i32(&b, outer_cond), y);
   st = nir_store_agx(&b, sum, base, nir_imm_int(&b, 0),
                      .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "pass1_bool_subst");

   nir_alu_instr *sum_alu = nir_def_as_alu(st->src[0].ssa);
   nir_alu_instr *b2i = nir_def_as_alu(sum_alu->src[0].src.ssa);
   CHECK(nir_src_is_const(b2i->src[0].src) &&
         nir_src_as_bool(b2i->src[0].src));

   ralloc_free(b.shader);
}

static void
test_cross_block_lane_local_safety(void)
{
   /* Fragment shader: ddx and implicit-LOD tex must block cross-block guard
    * propagation, whereas explicit-LOD txl is lane-local and may fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "bcsel_frag_lane_local");

      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *x = nir_f2u32(&b, nir_channel(&b, pos, 0));
      nir_def *a = nir_channel(&b, pos, 1);
      nir_def *fb = nir_channel(&b, pos, 2);
      nir_def *c = nir_ine_imm(&b, x, 0);

      nir_def *s_ddx = nir_bcsel(&b, c, a, fb);
      nir_def *s_tex = nir_bcsel(&b, c, a, fb);
      nir_def *s_txl = nir_bcsel(&b, c, a, fb);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_intrinsic_instr *st_ddx, *st_tex, *st_txl;
      nir_push_if(&b, c);
      {
         nir_def *dx = nir_ddx(&b, s_ddx);
         st_ddx = nir_store_agx(&b, dx, base, nir_imm_int(&b, 0),
                                .format = PIPE_FORMAT_R32_FLOAT);

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_vec2(&b, s_tex, fb));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         st_tex = nir_store_agx(&b, nir_channel(&b, &tex->def, 0), base,
                                nir_imm_int(&b, 1),
                                .format = PIPE_FORMAT_R32_FLOAT);

         nir_tex_instr *txl = nir_tex_instr_create(b.shader, 2);
         txl->op = nir_texop_txl;
         txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
         txl->dest_type = nir_type_float32;
         txl->coord_components = 2;
         txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_vec2(&b, s_txl, fb));
         txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         nir_def_init(&txl->instr, &txl->def, 4, 32);
         nir_builder_instr_insert(&b, &txl->instr);
         st_txl = nir_store_agx(&b, nir_channel(&b, &txl->def, 0), base,
                                nir_imm_int(&b, 2),
                                .format = PIPE_FORMAT_R32_FLOAT);
      }
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "frag_lane_local");

      /* s_ddx and s_tex MUST remain (2 bcsels); s_txl folds to a! */
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
      nir_intrinsic_instr *ddx_intr = nir_def_as_intrinsic(st_ddx->src[0].ssa);
      CHECK(ddx_intr->src[0].ssa == s_ddx);
      nir_tex_instr *tex_res =
         nir_def_as_tex(nir_def_as_alu(st_tex->src[0].ssa)->src[0].src.ssa);
      CHECK(nir_def_as_alu(tex_res->src[0].src.ssa)->src[0].src.ssa == s_tex);
      nir_tex_instr *txl_res =
         nir_def_as_tex(nir_def_as_alu(st_txl->src[0].ssa)->src[0].src.ssa);
      CHECK(nir_def_as_alu(txl_res->src[0].src.ssa)->src[0].src.ssa == a);

      ralloc_free(b.shader);
   }

   /* Compute shader: subgroup/quad/tileblock intrinsics, outside escape, and
    * loop-carried phi from preheader must all block cross-block folding. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_cs_lane_local");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *c = nir_ine_imm(&b, x, 0);

      nir_def *s_shuf = nir_bcsel(&b, c, y, z);
      nir_def *s_read = nir_bcsel(&b, c, y, z);
      nir_def *s_quad = nir_bcsel(&b, c, y, z);
      nir_def *s_blk = nir_bcsel(&b, c, y, z);
      nir_def *s_esc = nir_bcsel(&b, c, y, z);
      nir_def *s_phi = nir_bcsel(&b, c, y, z);

      nir_push_if(&b, c);
      {
         nir_store_agx(&b, nir_shuffle(&b, s_shuf, nir_imm_int(&b, 0)), base,
                       nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, nir_read_invocation(&b, s_read, nir_imm_int(&b, 0)),
                       base, nir_imm_int(&b, 1),
                       .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, nir_quad_swap_horizontal(&b, s_quad), base,
                       nir_imm_int(&b, 2), .format = PIPE_FORMAT_R32_UINT);
         nir_image_store_block_agx(
            &b, nir_imm_intN_t(&b, 0, 16), s_blk, nir_vec2(&b, x, y),
            .format = PIPE_FORMAT_R32_UINT, .image_dim = GLSL_SAMPLER_DIM_2D,
            .explicit_coord = true);
         nir_store_agx(&b, s_esc, base, nir_imm_int(&b, 3),
                       .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);

      /* Outside escape for s_esc. */
      nir_store_agx(&b, s_esc, base, nir_imm_int(&b, 4),
                    .format = PIPE_FORMAT_R32_UINT);

      /* Loop-carried phi: preheader edge is OUTSIDE if (c)! */
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_cursor_current_block(b.cursor);
      nir_phi_instr *lphi = nir_phi_instr_create(b.shader);
      nir_def_init(&lphi->instr, &lphi->def, 1, 32);
      nir_def *next_val = nir_iadd_imm(&b, &lphi->def, 1);
      nir_push_if(&b, c);
      nir_store_agx(&b, &lphi->def, base, nir_imm_int(&b, 5),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);
      nir_push_if(&b, nir_uge_imm(&b, next_val, 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(lphi, pre, s_phi);
      nir_phi_instr_add_src(lphi, latch, next_val);
      nir_instr_insert(nir_before_block(hdr), &lphi->instr);
      nir_pop_loop(&b, loop);

      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "cs_lane_local");
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 6);

      ralloc_free(b.shader);
   }
}

static void
test_signed_wrap_bitmask_unsat_soundness(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_soundness_neg");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *x_low4 = nir_iand_imm(&b, x, 0xf);

   /* 1. Signed ilt(x, y) MUST NOT imply y != 0 (x = -1, y = 0). */
   nir_intrinsic_instr *st_signed;
   nir_push_if(&b, nir_ilt(&b, x, y));
   st_signed = nir_store_agx(&b, nir_b2i32(&b, nir_ine_imm(&b, y, 0)), base,
                             nir_imm_int(&b, 0),
                             .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 2. Wrapping shifted unsigned range: ult(x + 16, 32) covers [0xfffffff0..]
    * U [0..15]; MUST NOT imply ult(x, 32). */
   nir_intrinsic_instr *st_wrap1;
   nir_push_if(&b, nir_ult_imm(&b, nir_iadd_imm(&b, x, 16), 32));
   st_wrap1 = nir_store_agx(&b, nir_b2i32(&b, nir_ult_imm(&b, x, 32)), base,
                            nir_imm_int(&b, 1), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 3. Overflowing shifted range: ult(x - 16, 0xfffffff8u) wraps past UMAX
    * (x = 0 => (0 - 16) = 0xfffffff0u < 0xfffffff8u, yet !(x >= 16)). */
   nir_intrinsic_instr *st_wrap2;
   nir_push_if(&b, nir_ult_imm(&b, nir_iadd_imm(&b, x, -16), 0xfffffff8u));
   st_wrap2 = nir_store_agx(&b, nir_b2i32(&b, nir_uge_imm(&b, x, 16)), base,
                            nir_imm_int(&b, 2), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 4. Bitmask inequality: (x & 0xf) != 6 MUST NOT imply (x & 0xc) != 4. */
   nir_intrinsic_instr *st_mask_ne;
   nir_push_if(&b, nir_ine_imm(&b, x_low4, 6));
   st_mask_ne = nir_store_agx(
      &b, nir_b2i32(&b, nir_ine_imm(&b, nir_iand_imm(&b, x, 0xc), 4)), base,
      nir_imm_int(&b, 3), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 5. Contradictory masked bound uge(x & 0xf, 20): lo > mf MUST NOT fold. */
   nir_intrinsic_instr *st_mask_unsat;
   nir_push_if(&b, nir_uge_imm(&b, x_low4, 20));
   st_mask_unsat = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 0xc), 4)), base,
      nir_imm_int(&b, 4), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* 6. Unsatisfiable disjunction (x == 5) && (x == 6 || x == 7): live == 0
    * MUST NOT vacuously fold unrelated x == 99 to true. */
   nir_intrinsic_instr *st_disj_unsat;
   nir_push_if(&b, nir_ieq_imm(&b, x, 5));
   nir_push_if(&b, nir_ior(&b, nir_ieq_imm(&b, x, 6), nir_ieq_imm(&b, x, 7)));
   st_disj_unsat = nir_store_agx(
      &b, nir_b2i32(&b, nir_ieq_imm(&b, x, 99)), base, nir_imm_int(&b, 5),
      .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   agx_nir_opt_bcsel_guard(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "soundness_neg");

   CHECK(!nir_src_is_const(nir_def_as_alu(st_signed->src[0].ssa)->src[0].src));
   CHECK(!nir_src_is_const(nir_def_as_alu(st_wrap1->src[0].ssa)->src[0].src));
   CHECK(!nir_src_is_const(nir_def_as_alu(st_wrap2->src[0].ssa)->src[0].src));
   CHECK(!nir_src_is_const(nir_def_as_alu(st_mask_ne->src[0].ssa)->src[0].src));
   CHECK(!nir_src_is_const(
      nir_def_as_alu(st_mask_unsat->src[0].ssa)->src[0].src));
   /* Note: under x == 5 alone, x == 99 IS provably false, never vacuously true! */
   nir_alu_instr *du = nir_def_as_alu(st_disj_unsat->src[0].ssa);
   CHECK(!nir_src_is_const(du->src[0].src) || !nir_src_as_bool(du->src[0].src));

   ralloc_free(b.shader);
}

static void
test_disj_cutoff_and_unmatched_adversarial(void)
{
   /* Test both sides of AGX_BCSEL_DISJ_TERMS_MAX (4): 4-term disjunction
    * folds completely; 5-term cleanly hits cutoff without miscompiling. */
   for (unsigned nterms = 4; nterms <= 5; nterms++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_disj_cutoff");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *c[5];
      for (unsigned i = 0; i < nterms; i++)
         c[i] = nir_ieq_imm(&b, x, i + 1);

      nir_def *sel = nir_imm_int(&b, 0);
      nir_def *guard = c[nterms - 1];
      for (int i = (int)nterms - 1; i >= 0; i--) {
         sel = nir_bcsel(&b, c[i], u, sel);
         if (i < (int)nterms - 1)
            guard = nir_ior(&b, c[i], guard);
      }

      nir_intrinsic_instr *st;
      nir_push_if(&b, guard);
      st = nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                         .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      bool progress = agx_nir_opt_bcsel_guard(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "disj_cutoff");

      if (nterms == 4) {
         CHECK(progress);
         CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
         CHECK(st->src[0].ssa == u);
      } else {
         CHECK(!progress);
         CHECK(count_alu_op(b.shader, nir_op_bcsel) == 5);
         CHECK(st->src[0].ssa == sel);
      }

      ralloc_free(b.shader);
   }

   /* Adversarial unmatched contrasting workload: large entry block with 256
    * unmatched selects feeding 16 sequential ifs (each guarded by an unrelated
    * 4-term disjunction) inside an outer if. Verify zero rewrites and measure
    * cold pass latency. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_unmatched_adv");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);

      nir_def *sels[256];
      for (unsigned i = 0; i < 256; i++) {
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = 4 + (i & 31) * 2);
         nir_def *uy = nir_ieq_imm(&b, y, i + 1000);
         sels[i] = nir_bcsel(&b, uy, u, nir_imm_int(&b, 0));
      }

      nir_push_if(&b, nir_ine_imm(&b, z, 0));
      for (unsigned k = 0; k < 16; k++) {
         nir_def *g0 = nir_ieq_imm(&b, x, k * 4 + 1);
         nir_def *g1 = nir_ieq_imm(&b, x, k * 4 + 2);
         nir_def *g2 = nir_ieq_imm(&b, x, k * 4 + 3);
         nir_def *g3 = nir_ieq_imm(&b, x, k * 4 + 4);
         nir_def *guard = nir_ior(&b, nir_ior(&b, g0, g1), nir_ior(&b, g2, g3));
         nir_push_if(&b, guard);
         for (unsigned j = 0; j < 16; j++) {
            unsigned idx = k * 16 + j;
            nir_store_agx(&b, sels[idx], base, nir_imm_int(&b, idx),
                          .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      bool progress = agx_nir_opt_bcsel_guard(b.shader);
      clock_gettime(CLOCK_MONOTONIC, &t1);
      double elapsed_ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                          (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
      fprintf(stdout,
              "unmatched_adv (256 selects x 16 seq disj ifs): %.3f ms\n",
              elapsed_ms);

      CHECK(!progress);
      nir_validate_shader(b.shader, "unmatched_adv");
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 256);

      ralloc_free(b.shader);
   }

   /* Worst-case nested resolve_nested stress: 256 chained selects
    * bcsel(iand(a_i, b_i), x_i, prev) under 4 nested 4-term disjunctions.
    * Exercises agx_bcsel_resolve_nested on every select with zero matches. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_nested_unmatched_adv");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);

      nir_def *cur = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 256; i++) {
         nir_def *ai = nir_ieq_imm(&b, y, i + 500);
         nir_def *bi = nir_ieq_imm(&b, z, i + 900);
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = 4 + (i & 31) * 2);
         cur = nir_bcsel(&b, nir_iand(&b, ai, bi), u, cur);
      }

      for (unsigned d = 0; d < 4; d++) {
         nir_def *xd = nir_iand_imm(&b, nir_ushr_imm(&b, x, d * 4), 0xf);
         nir_def *g0 = nir_ieq_imm(&b, xd, 1);
         nir_def *g1 = nir_ieq_imm(&b, xd, 2);
         nir_def *g2 = nir_ieq_imm(&b, xd, 3);
         nir_def *g3 = nir_ieq_imm(&b, xd, 4);
         nir_def *guard = nir_ior(&b, nir_ior(&b, g0, g1), nir_ior(&b, g2, g3));
         nir_push_if(&b, guard);
      }
      nir_store_agx(&b, cur, base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
      for (unsigned d = 0; d < 4; d++)
         nir_pop_if(&b, NULL);

      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      bool progress = agx_nir_opt_bcsel_guard(b.shader);
      clock_gettime(CLOCK_MONOTONIC, &t1);
      double elapsed_ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                          (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
      fprintf(stdout,
              "nested_unmatched_adv (256 chained iand selects x 4 disj ifs): %.3f ms\n",
              elapsed_ms);

      CHECK(!progress);
      nir_validate_shader(b.shader, "nested_unmatched_adv");
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 256);

      ralloc_free(b.shader);
   }
}

static void
test_bitwidths_and_loop_positive(void)
{
   /* 8-, 16-, and 64-bit integer comparisons, bitmasks, two-var unsigned
    * ordering, and shifted unsigned ranges near wrap boundaries. */
   static const unsigned widths[] = { 8, 16, 64 };
   for (unsigned w = 0; w < ARRAY_SIZE(widths); w++) {
      const unsigned bits = widths[w];
      const uint64_t umax =
         (bits == 64) ? UINT64_MAX : ((1ull << bits) - 1ull);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_bitwidths");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_u2uN(&b, nir_channel(&b, gid, 0), bits);
      nir_def *y = nir_u2uN(&b, nir_channel(&b, gid, 1), bits);

      /* 1. Two-var unsigned ordering ult(x, y) => y != 0 && x != umax. */
      nir_intrinsic_instr *st_y_ne0, *st_x_ne_max;
      nir_push_if(&b, nir_ult(&b, x, y));
      st_y_ne0 = nir_store_agx(
         &b, nir_b2i32(&b, nir_ine(&b, y, nir_imm_intN_t(&b, 0, bits))), base,
         nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
      st_x_ne_max = nir_store_agx(
         &b, nir_b2i32(&b, nir_ine(&b, x, nir_imm_intN_t(&b, umax, bits))),
         base, nir_imm_int(&b, 1), .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* 2. Non-wrapping shifted unsigned range right up to umax:
       * ult(x - (umax - 3), 4) covers [umax - 3, umax] (no wrap) =>
       * uge(x, umax - 3) is true and ult(x, umax - 3) is false. */
      nir_def *lo = nir_imm_intN_t(&b, umax - 3, bits);
      nir_def *neg_lo = nir_imm_intN_t(&b, (uint64_t)0 - (umax - 3), bits);
      nir_def *in_top4 =
         nir_ult(&b, nir_iadd(&b, x, neg_lo), nir_imm_intN_t(&b, 4, bits));
      nir_intrinsic_instr *st_top_ge, *st_top_lt;
      nir_push_if(&b, in_top4);
      st_top_ge = nir_store_agx(&b, nir_b2i32(&b, nir_uge(&b, x, lo)), base,
                                nir_imm_int(&b, 2),
                                .format = PIPE_FORMAT_R32_UINT);
      st_top_lt = nir_store_agx(&b, nir_b2i32(&b, nir_ult(&b, x, lo)), base,
                                nir_imm_int(&b, 3),
                                .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* 3. Wrapping shifted unsigned range by 1 past umax:
       * ult(x - (umax - 3), 5) covers [umax - 3, umax] U {0} -> MUST NOT
       * imply uge(x, umax - 3)! */
      nir_def *wrap_top5 =
         nir_ult(&b, nir_iadd(&b, x, neg_lo), nir_imm_intN_t(&b, 5, bits));
      nir_intrinsic_instr *st_wrap_ge;
      nir_push_if(&b, wrap_top5);
      st_wrap_ge = nir_store_agx(&b, nir_b2i32(&b, nir_uge(&b, x, lo)), base,
                                 nir_imm_int(&b, 4),
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      /* 4. Bitmask interval at this width: uge(x & 0xf, 12) => (x & 0xc) == 12. */
      nir_def *x_low4 = nir_iand(&b, x, nir_imm_intN_t(&b, 0xf, bits));
      nir_intrinsic_instr *st_mask;
      nir_push_if(&b, nir_uge(&b, x_low4, nir_imm_intN_t(&b, 12, bits)));
      st_mask = nir_store_agx(
         &b,
         nir_b2i32(&b, nir_ieq(&b,
                               nir_iand(&b, x, nir_imm_intN_t(&b, 0xc, bits)),
                               nir_imm_intN_t(&b, 12, bits))),
         base, nir_imm_int(&b, 5), .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bitwidths");

      CHECK(nir_src_is_const(nir_def_as_alu(st_y_ne0->src[0].ssa)->src[0].src) &&
            nir_src_as_bool(nir_def_as_alu(st_y_ne0->src[0].ssa)->src[0].src));
      CHECK(
         nir_src_is_const(nir_def_as_alu(st_x_ne_max->src[0].ssa)->src[0].src) &&
         nir_src_as_bool(nir_def_as_alu(st_x_ne_max->src[0].ssa)->src[0].src));
      CHECK(nir_src_is_const(nir_def_as_alu(st_top_ge->src[0].ssa)->src[0].src) &&
            nir_src_as_bool(nir_def_as_alu(st_top_ge->src[0].ssa)->src[0].src));
      CHECK(nir_src_is_const(nir_def_as_alu(st_top_lt->src[0].ssa)->src[0].src) &&
            !nir_src_as_bool(nir_def_as_alu(st_top_lt->src[0].ssa)->src[0].src));
      CHECK(
         !nir_src_is_const(nir_def_as_alu(st_wrap_ge->src[0].ssa)->src[0].src));
      CHECK(nir_src_is_const(nir_def_as_alu(st_mask->src[0].ssa)->src[0].src) &&
            nir_src_as_bool(nir_def_as_alu(st_mask->src[0].ssa)->src[0].src));

      ralloc_free(b.shader);
   }

   /* Positive loop tests:
    * 1) Def + guard inside loop body (cross-block if inside loop).
    * 2) Latch phi source guarded by an if inside the loop.
    * 3) Def guarded by an enclosing if used after a loop nested inside it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_loop_positive");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *u2 = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *c_outer = nir_ine_imm(&b, x, 0);

      nir_intrinsic_instr *st_inner, *st_after;
      nir_phi_instr *lphi;
      nir_def *sel_outer = nir_bcsel(&b, c_outer, u1, u2);

      nir_push_if(&b, c_outer);
      {
         nir_def *init_zero = nir_imm_int(&b, 0);
         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);
         nir_block *hdr = nir_cursor_current_block(b.cursor);

         lphi = nir_phi_instr_create(b.shader);
         nir_def_init(&lphi->instr, &lphi->def, 1, 32);

         nir_def *iv = &lphi->def;
         nir_def *c_inner = nir_ult_imm(&b, iv, 4);
         nir_def *sel_inner = nir_bcsel(&b, c_inner, u1, u2);
         nir_def *sel_latch = nir_bcsel(&b, c_outer, nir_iadd_imm(&b, iv, 1),
                                        init_zero);

         nir_push_if(&b, c_inner);
         st_inner = nir_store_agx(&b, sel_inner, base, nir_imm_int(&b, 0),
                                  .format = PIPE_FORMAT_R32_UINT);
         nir_pop_if(&b, NULL);

         nir_push_if(&b, nir_uge_imm(&b, iv, 8));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_block *latch = nir_cursor_current_block(b.cursor);
         nir_phi_instr_add_src(lphi, pre, init_zero);
         nir_phi_instr_add_src(lphi, latch, sel_latch);
         nir_instr_insert(nir_before_block(hdr), &lphi->instr);
         nir_pop_loop(&b, loop);

         /* Use after the loop, still dominated by outer if (c_outer). */
         st_after = nir_store_agx(&b, sel_outer, base, nir_imm_int(&b, 1),
                                  .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "loop_positive");

      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
      CHECK(st_inner->src[0].ssa == u1);
      CHECK(st_after->src[0].ssa == u1);
      bool saw_iadd_latch = false;
      nir_foreach_phi_src(psrc, lphi) {
         if (nir_def_is_alu(psrc->src.ssa) &&
             nir_def_as_alu(psrc->src.ssa)->op == nir_op_iadd)
            saw_iadd_latch = true;
      }
      CHECK(saw_iadd_latch);

      ralloc_free(b.shader);
   }
}

static nir_shader *
build_post_ra_shader(enum agx_chip chip, bool contrasting)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      contrasting ? "bcsel_post_ra_contrasting" : "bcsel_post_ra_disj");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *id64 = nir_u2u64(&b, id);
   nir_def *in_addr = nir_iadd(&b, base, nir_ishl_imm(&b, id64, 4));
   nir_def *in4 = nir_load_global(&b, 4, 32, in_addr, .align_mul = 16);

   nir_def *cond_a = nir_ine_imm(&b, nir_channel(&b, in4, 0), 0);
   nir_def *cond_b = nir_ine_imm(&b, nir_channel(&b, in4, 1), 0);
   nir_def *cond_c = nir_ine_imm(&b, nir_channel(&b, in4, 2), 0);
   nir_def *d0 = nir_channel(&b, in4, 3);
   nir_def *out_addr =
      nir_iadd(&b, nir_iadd_imm(&b, base, 65536), nir_ishl_imm(&b, id64, 2));

   if (!contrasting) {
      /* Winning workload: 32 uniform preamble values selected via
       * bcsel(ult(x - 1, 2), u_i, 0) before if (bcsel(x == 1, true, x == 2)).
       * Standard NIR passes (nir_opt_if / nir_opt_algebraic / nir_opt_cse)
       * cannot equate the shifted unsigned range with the disjunctive guard;
       * only agx_nir_opt_bcsel_guard folds all 32 selects back to uniform
       * load_preamble values. */
      nir_def *x = nir_channel(&b, in4, 0);
      nir_def *is_1 = nir_ieq_imm(&b, x, 1);
      nir_def *is_2 = nir_ieq_imm(&b, x, 2);
      nir_def *in_12 = nir_ult_imm(&b, nir_iadd_imm(&b, x, -1), 2);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *sel[32];
      for (unsigned i = 0; i < 32; i++) {
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = 8 + i * 2);
         sel[i] = nir_bcsel(&b, in_12, u, zero);
      }

      nir_def *guard = nir_bcsel(&b, is_1, nir_imm_true(&b), is_2);

      nir_push_if(&b, guard);
      {
         /* Use all 32 selects simultaneously in two passes inside the if so
          * live-across-if register pressure stays high unless selects fold. */
         nir_def *sum0 = d0;
         nir_def *sum1 = d0;
         for (unsigned i = 0; i < 32; i++) {
            sum0 = nir_fadd(&b, sum0, nir_fmul(&b, sel[i], d0));
         }
         for (unsigned i = 0; i < 32; i++) {
            sum1 = nir_fadd(&b, sum1, nir_fmul(&b, sel[31 - i], sum0));
         }
         nir_store_global(&b, sum1, out_addr, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
   } else {
      /* Contrasting workload: 32 unmatched disjunctive selects plus 8
       * multi-use nested selects with divergent deep arms. The pass must make
       * zero rewrites and cause zero post-RA register or code-size regression. */
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *sel[32];
      for (unsigned i = 0; i < 32; i++) {
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = 8 + i * 2);
         nir_def *inner = nir_bcsel(&b, cond_b, u, zero);
         sel[i] = nir_bcsel(&b, cond_a, u, inner);
      }

      nir_def *deep_s1[8], *deep_s2[8], *deep_outer[8];
      for (unsigned i = 0; i < 8; i++) {
         nir_def *dv =
            nir_fadd(&b, d0, nir_imm_float(&b, (float)(i + 1) * 0.25f));
         deep_s1[i] = nir_bcsel(&b, cond_a, dv, zero);
         deep_s2[i] = nir_bcsel(&b, cond_b, dv, d0);
         deep_outer[i] = nir_bcsel(&b, cond_c, deep_s1[i], deep_s2[i]);
      }

      /* Guard does not imply cond_a || cond_b for sel[], and deep_s1/deep_s2
       * survive via outside uses so deep_outer[] must not extend dv. */
      nir_def *keep = zero;
      for (unsigned i = 0; i < 8; i++)
         keep = nir_fadd(&b, keep, nir_fadd(&b, deep_s1[i], deep_s2[i]));

      nir_def *guard = nir_bcsel(&b, cond_c, nir_imm_true(&b),
                                 nir_ine_imm(&b, nir_f2u32(&b, d0), 7));
      nir_push_if(&b, guard);
      {
         nir_def *sum = keep;
         for (unsigned i = 0; i < 32; i++)
            sum = nir_fadd(&b, sum, nir_fmul(&b, sel[i], d0));
         nir_push_if(&b, nir_iand(&b, cond_a, cond_b));
         for (unsigned i = 0; i < 8; i++)
            sum = nir_fadd(&b, sum, deep_outer[i]);
         nir_store_global(&b, sum, out_addr, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }

   if (chip == AGX_CHIP_G18G)
      agx_preprocess_nir_g18g(b.shader);
   else if (agx_chip_g17_m5(chip))
      agx_preprocess_nir_m5_chip(b.shader, chip);
   else if (agx_chip_agx3_path(chip))
      agx_preprocess_nir_native(b.shader, chip);
   else
      agx_preprocess_nir(b.shader);

   return b.shader;
}

static bool
compile_preprocessed_shader(nir_shader *s, enum agx_chip chip,
                            struct agx_shader_info *out_info)
{
   struct agx_shader_key key = {
      .reserved_preamble = 80,
      .no_preamble = true,
   };
   agx_device_key_set_target(&key.dev, chip);

   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(s, &key, &part) && part.binary;
   if (ok)
      *out_info = part.info;
   free(part.binary);
   return ok;
}

#ifndef NDEBUG
/* Isolate agx_nir_opt_bcsel_guard on identical NIR by forking before the
 * parent has initialized should_skip_nir()'s process-wide static cache. */
static bool
compile_shader_forked(enum agx_chip chip, bool contrasting, bool skip_pass,
                      struct agx_shader_info *out_info)
{
   int fds[2];
   if (pipe(fds) != 0)
      return false;

   fflush(stdout);
   fflush(stderr);
   pid_t pid = fork();
   if (pid < 0) {
      close(fds[0]);
      close(fds[1]);
      return false;
   }
   if (pid == 0) {
      close(fds[0]);
      if (skip_pass)
         setenv("NIR_SKIP", "agx_nir_opt_bcsel_guard", 1);
      else
         unsetenv("NIR_SKIP");

      nir_shader *s = build_post_ra_shader(chip, contrasting);
      struct agx_shader_info info = {0};
      bool ok = compile_preprocessed_shader(s, chip, &info);
      ralloc_free(s);
      if (ok) {
         ssize_t n = write(fds[1], &info, sizeof(info));
         ok = (n == (ssize_t)sizeof(info));
      }
      close(fds[1]);
      _exit(ok ? 0 : 1);
   }

   close(fds[1]);
   ssize_t got = 0;
   uint8_t *dst = (uint8_t *)out_info;
   while (got < (ssize_t)sizeof(*out_info)) {
      ssize_t n = read(fds[0], dst + got, sizeof(*out_info) - (size_t)got);
      if (n <= 0)
         break;
      got += n;
   }
   close(fds[0]);

   int status = 0;
   waitpid(pid, &status, 0);
   return WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
          got == (ssize_t)sizeof(*out_info);
}
#endif

static void
test_post_ra_multichip_occupancy_and_regs(void)
{
   /* AGX3 chips run agx_nir_opt_bcsel_guard unconditionally in
    * agx_compile_shader_nir (AGX2 gates it behind agx_nir_opt_aligned_cmp). */
   static const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G16G,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };

#ifndef NDEBUG
   /* Run forked NIR_SKIP isolation FIRST while parent should_skip_nir() cache
    * is untouched. Compares pass ON vs pass OFF on the exact identical NIR for
    * both the winning workload and the contrasting worst-case workload. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); c++) {
      struct agx_shader_info opt = {0}, base = {0};
      bool ok_opt = compile_shader_forked(chips[c], false, false, &opt);
      bool ok_base = compile_shader_forked(chips[c], false, true, &base);
      CHECK(ok_opt && ok_base);
      if (ok_opt && ok_base) {
         fprintf(stdout,
                 "post-RA win  [%s]: opt %u gprs / %u B vs skip %u gprs / %u B\n",
                 agx_chip_name(chips[c]), opt.nr_gprs, opt.binary_size,
                 base.nr_gprs, base.binary_size);
         CHECK(opt.scratch_size == 0);
         CHECK(opt.agx3_spectpr_scratch_size == 0);
         /* Folding all 32 uniform selects out of divergent GPRs must strictly
          * reduce both register footprint and emitted code size on every chip. */
         CHECK(opt.nr_gprs < base.nr_gprs);
         CHECK(opt.binary_size < base.binary_size);
      }

      struct agx_shader_info c_opt = {0}, c_base = {0};
      bool ok_c_opt = compile_shader_forked(chips[c], true, false, &c_opt);
      bool ok_c_base = compile_shader_forked(chips[c], true, true, &c_base);
      CHECK(ok_c_opt && ok_c_base);
      if (ok_c_opt && ok_c_base) {
         fprintf(stdout,
                 "post-RA adv  [%s]: opt %u gprs / %u B vs skip %u gprs / %u B\n",
                 agx_chip_name(chips[c]), c_opt.nr_gprs, c_opt.binary_size,
                 c_base.nr_gprs, c_base.binary_size);
         CHECK(c_opt.scratch_size == 0);
         CHECK(c_opt.agx3_spectpr_scratch_size == 0);
         /* Contrasting shader must not regress registers or code size. */
         CHECK(c_opt.nr_gprs == c_base.nr_gprs);
         CHECK(c_opt.binary_size == c_base.binary_size);
      }
   }
#else
   /* Release builds compile out NIR_SKIP; verify direct pass behavior on the
    * preprocessed NIR plus zero-spill post-RA compilation across all chips. */
   for (unsigned c = 0; c < ARRAY_SIZE(chips); c++) {
      nir_shader *win_nir = build_post_ra_shader(chips[c], false);
      nir_shader *win_check = nir_shader_clone(NULL, win_nir);
      CHECK(count_alu_op(win_check, nir_op_bcsel) >= 32);
      CHECK(agx_nir_opt_bcsel_guard(win_check));
      nir_opt_dce(win_check);
      CHECK(count_alu_op(win_check, nir_op_bcsel) <= 1);
      ralloc_free(win_check);

      struct agx_shader_info opt = {0};
      CHECK(compile_preprocessed_shader(win_nir, chips[c], &opt));
      ralloc_free(win_nir);
      CHECK(opt.scratch_size == 0);
      CHECK(opt.agx3_spectpr_scratch_size == 0);
      CHECK(opt.nr_gprs <= 32);

      nir_shader *adv_nir = build_post_ra_shader(chips[c], true);
      nir_shader *adv_check = nir_shader_clone(NULL, adv_nir);
      CHECK(!agx_nir_opt_bcsel_guard(adv_check));
      ralloc_free(adv_check);

      struct agx_shader_info adv = {0};
      CHECK(compile_preprocessed_shader(adv_nir, chips[c], &adv));
      ralloc_free(adv_nir);
      CHECK(adv.scratch_size == 0);
      CHECK(adv.agx3_spectpr_scratch_size == 0);
   }
#endif
}

int
main(void)
{
   test_nested_intra_block_chain();
   test_boolean_implication(nir_op_iand, true, false);
   test_boolean_implication(nir_op_ior, false, false);
   test_boolean_implication(nir_op_bcsel, true, false);
   test_boolean_implication(nir_op_bcsel, true, true);
   test_boolean_implication(nir_op_bcsel, false, false);
   test_boolean_implication(nir_op_bcsel, false, true);
   test_enclosing_if_guard();
   test_escape();
   test_mixed_uses();
   test_else_loop_subgroup();
   test_swizzled_arm(true, false);
   test_swizzled_arm(false, false);
   test_swizzled_arm(true, true);
   test_swizzled_arm(false, true);
   test_swizzled_store();
   test_conflicting_facts();
   test_identical_arms_bcsel_guard();
   test_trivial_bcsel_clears_non_uniform();
   test_divergent_handle_keeps_non_uniform();
   test_aligned_cmp_even_odd_lut_tree();
   test_aligned_cmp_stride4_and_overflow_guards();
   test_compound_boolean_queries();
   test_comparison_implication_int_and_float_nan_safety();
   test_cross_block_zero_pressure_bypass();
   test_aligned_cmp_16_and_64bit_and_swizzle();
   test_aligned_cmp_rich_known_mod();
   test_const_bound_int_implications();
   test_const_bound_float_implications_nan_safe();
   test_bcsel_guard_no_bcsel_fast_out();
   test_pool_growth_over_32_distinct_guards();
   test_alu_chain_guard_id_sharing();
   test_large_block_span_heap_fallback();
   test_conflicting_and_non_conflicting_merge();
   test_lazy_ssa_defs_after_bcsel_removal();
   test_guarded_bool_and_cmp_folding();
   test_float_abs_and_neg_bound_implications();
   test_aligned_cmp_phi_loop_iv_and_merge();
   test_cross_block_disj_nested_chain();
   test_subsumed_outer_select_and_stale_guard_id();
   test_bitmask_and_shifted_unsigned_range_implications();
   test_two_var_unsigned_ordering_implications();
   test_pass2_const_arm_bcsel_implication_ladder();
   test_pass1_known_bool_input_subst();
   test_cross_block_lane_local_safety();
   test_signed_wrap_bitmask_unsat_soundness();
   test_disj_cutoff_and_unmatched_adversarial();
   test_bitwidths_and_loop_positive();
   test_post_ra_multichip_occupancy_and_regs();
   if (failures) {
      fprintf(stderr, "test-opt-bcsel-guard: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
