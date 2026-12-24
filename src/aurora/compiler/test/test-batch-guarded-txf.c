/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for agx_nir_opt_batch_guarded_txf().
 */

#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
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

static nir_def *
emit_txf2d_ex(nir_builder *b, nir_def *coord3, nir_def *tex_off, nir_def *lod,
              nir_def *backend2, enum glsl_sampler_dim dim, bool is_sparse,
              bool tex_non_uniform, uint32_t backend_flags)
{
   unsigned nsrcs = 3 + (backend2 ? 1 : 0);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, nsrcs);
   tex->op = (dim == GLSL_SAMPLER_DIM_MS) ? nir_texop_txf_ms : nir_texop_txf;
   tex->sampler_dim = dim;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_sparse = is_sparse;
   tex->texture_non_uniform = tex_non_uniform;
   tex->backend_flags = backend_flags;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(
      (dim == GLSL_SAMPLER_DIM_MS) ? nir_tex_src_ms_index : nir_tex_src_lod,
      lod ? lod : nir_imm_int(b, 0));
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord3);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
   if (backend2)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend2, backend2);

   nir_def_init(&tex->instr, &tex->def, is_sparse ? 5 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
emit_txf2d(nir_builder *b, nir_def *coord3, nir_def *tex_off)
{
   return emit_txf2d_ex(b, coord3, tex_off, NULL, NULL, GLSL_SAMPLER_DIM_2D,
                        false, false, 0);
}

static unsigned
count_tex_in_shader(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
      }
   }
   return n;
}

static unsigned
max_tex_in_any_block(const nir_shader *s)
{
   unsigned best = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         unsigned n = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
         if (n > best)
            best = n;
      }
   }
   return best;
}

static unsigned
count_single_tex_blocks_in_cf_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         unsigned t = 0;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex)
               t++;
         }
         if (t == 1)
            n++;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_single_tex_blocks_in_cf_list(&nif->then_list);
         n += count_single_tex_blocks_in_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_single_tex_blocks_in_cf_list(&loop->body);
         n += count_single_tex_blocks_in_cf_list(&loop->continue_list);
      }
   }
   return n;
}

static unsigned
count_ifs_in_cf_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_ifs_in_cf_list(&nif->then_list) +
              count_ifs_in_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_cf_list(&loop->body) +
              count_ifs_in_cf_list(&loop->continue_list);
      }
   }
   return n;
}

static unsigned
count_bcsels_in_block(nir_block *block)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_bcsel)
         n++;
   }
   return n;
}

static bool
all_phis_are_scalar(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (phi->def.num_components != 1)
               return false;
         }
      }
   }
   return true;
}

static void
cleanup_test_nir(nir_shader *s)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);
}

static nir_phi_instr *
add_scalar_if_phi(nir_shader *shader, nir_block *b_then, nir_def *v_then,
                  nir_block *b_else, nir_def *v_else, nir_builder *b)
{
   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, v_then->bit_size);
   nir_phi_instr_add_src(phi, b_then, v_then);
   nir_phi_instr_add_src(phi, b_else, v_else);
   nir_builder_instr_insert(b, &phi->instr);
   return phi;
}

/* Test 1: Tight divergent outer guard around 5 guarded 1-txf ifs with an
 * expensive body (fexp2, not flattenable) and sunk flt conditions in mid
 * blocks. Must split 5 -> 3 + 2, skip shared .z=0 in anchor bcsels (2 bcsels
 * per tap), keep all 5 inner ifs, and be idempotent. */
static void
test_tight_outer_5tap_heavy_body_sunk_conds(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_5tap_heavy");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor_coord = nir_vec3(&b, x, y, zero);
   nir_def *anchor = emit_txf2d(&b, anchor_coord, h);

   nir_def *coords[5];
   nir_def *weights[5];
   nir_def *any_w = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 5; ++i) {
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *cy = nir_iadd_imm(&b, y, (int)(i + 2));
      coords[i] = nir_vec3(&b, cx, cy, zero);
      weights[i] = nir_u2f32(&b, nir_iadd(&b, cx, cy));
      any_w = nir_fmax(&b, any_w, weights[i]);
   }

   nir_def *acc[4];
   for (unsigned k = 0; k < 4; ++k)
      acc[k] = nir_channel(&b, anchor, k);

   nir_def *outer_cond = nir_flt(&b, nir_imm_float(&b, 0.0001f), any_w);
   nir_if *outer = nir_push_if(&b, outer_cond);

   nir_def *cur[4] = {acc[0], acc[1], acc[2], acc[3]};
   for (unsigned i = 0; i < 5; ++i) {
      /* Compute each step's condition in the preceding mid block (sunk). */
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0001f), weights[i]);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *t = emit_txf2d(&b, coords[i], h);
      nir_def *ew = nir_fexp2(&b, weights[i]);
      nir_def *next[4];
      for (unsigned k = 0; k < 4; ++k)
         next[k] = nir_ffma(&b, nir_channel(&b, t, k), ew, cur[k]);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      for (unsigned k = 0; k < 4; ++k) {
         nir_phi_instr *p =
            add_scalar_if_phi(b.shader, tb, next[k], eb, cur[k], &b);
         cur[k] = &p->def;
      }
   }

   nir_block *outer_tb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *outer_eb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *out_ch[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_phi_instr *p =
         add_scalar_if_phi(b.shader, outer_tb, cur[k], outer_eb, acc[k], &b);
      out_ch[k] = &p->def;
   }
   nir_store_agx(&b, nir_vec(&b, out_ch, 4), base, zero,
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   nir_validate_shader(b.shader, "before 5tap heavy");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after 5tap heavy");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 6);
   CHECK(max_tex_in_any_block(b.shader) == 3);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   /* All 5 inner ifs remain unflattened because of fexp2. */
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 5);
   /* Entry block of outer->then_list holds 3 hoisted txfs with 2 scalar bcsels
    * each (skipping identical .z = 0). */
   nir_block *entry = nir_if_first_then_block(outer);
   CHECK(count_bcsels_in_block(entry) == 6);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

/* Test 2: Tight divergent outer guard around 8 guarded 1-txf ifs with tiny
 * pure accumulate bodies (4 ffma + 1 fadd) sharing one anchor. Must split
 * 8 -> 4 + 4: Chunk 0 flattened into entry block (4 txfs), Chunk 1 flattened
 * inside its own `if (any_4_7)` guard (4 txfs) with strictly scalar merge phis,
 * so max txfs per block stays <= 4 and zero 1-txf blocks remain inside outer. */
static void
test_tight_outer_8tap_tiny_body_guarded_flatten(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_8tap_flat");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor_coord = nir_vec3(&b, x, y, zero);
   nir_def *anchor = emit_txf2d(&b, anchor_coord, h);

   nir_def *coords[8];
   nir_def *weights[8];
   nir_def *any_w = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *cy = nir_iadd_imm(&b, y, (int)(i + 3));
      coords[i] = nir_vec3(&b, cx, cy, zero);
      weights[i] = nir_u2f32(&b, nir_iadd(&b, cx, cy));
      any_w = nir_fmax(&b, any_w, weights[i]);
   }

   nir_def *acc[5];
   for (unsigned k = 0; k < 4; ++k)
      acc[k] = nir_channel(&b, anchor, k);
   acc[4] = nir_imm_float(&b, 1.0f);

   nir_if *outer =
      nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0001f), any_w));

   nir_def *cur[5] = {acc[0], acc[1], acc[2], acc[3], acc[4]};
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0001f), weights[i]);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *t = emit_txf2d(&b, coords[i], h);
      nir_def *next[5];
      for (unsigned k = 0; k < 4; ++k)
         next[k] = nir_ffma(&b, nir_channel(&b, t, k), weights[i], cur[k]);
      next[4] = nir_fadd(&b, cur[4], weights[i]);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      for (unsigned k = 0; k < 5; ++k) {
         nir_phi_instr *p =
            add_scalar_if_phi(b.shader, tb, next[k], eb, cur[k], &b);
         cur[k] = &p->def;
      }
   }

   nir_block *outer_tb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *outer_eb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *out_phi[4];
   nir_def *out_w =
      &add_scalar_if_phi(b.shader, outer_tb, cur[4], outer_eb, acc[4], &b)->def;
   for (unsigned k = 0; k < 4; ++k) {
      out_phi[k] =
         &add_scalar_if_phi(b.shader, outer_tb, cur[k], outer_eb, acc[k], &b)->def;
   }
   nir_def *out_ch[4];
   for (unsigned k = 0; k < 4; ++k)
      out_ch[k] = nir_fadd(&b, out_phi[k], out_w);
   nir_store_agx(&b, nir_vec(&b, out_ch, 4), base, zero,
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   cleanup_test_nir(b.shader);
   nir_validate_shader(b.shader, "before 8tap flat");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after 8tap flat");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 9);
   /* Chunk 0 (4 txfs) and Chunk 1 (4 txfs inside sub_if) must never coalesce
    * into an 8-txf block. */
   CHECK(max_tex_in_any_block(b.shader) == 4);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   /* Exactly 1 inner if remains inside outer: the sub_if guarding Chunk 1. */
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 1);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

/* Test 3: Alternating 2-texture tiny-body chain inside tight outer guard.
 * Must batch all 4 txfs matching each texture to its own dominating anchor,
 * and must NOT flatten (multi-anchor chain). */
static void
test_tight_outer_alternating_two_textures_no_flatten(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_two_tex");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h1 = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h2 = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *c0 = nir_vec3(&b, x, y, zero);
   nir_def *a1 = emit_txf2d(&b, c0, h1);
   nir_def *a2 = emit_txf2d(&b, c0, h2);

   nir_def *coords[4];
   nir_def *weights[4];
   nir_def *any_w = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      coords[i] = nir_vec3(&b, cx, y, zero);
      weights[i] = nir_u2f32(&b, cx);
      any_w = nir_fmax(&b, any_w, weights[i]);
   }

   nir_def *init1 = nir_channel(&b, a1, 0);
   nir_def *init2 = nir_channel(&b, a2, 0);

   nir_if *outer =
      nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0001f), any_w));

   nir_def *cur1 = init1;
   nir_def *cur2 = init2;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0001f), weights[i]);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *t = emit_txf2d(&b, coords[i], (i & 1) ? h2 : h1);
      nir_def *n1 = (i & 1) ? cur1 : nir_ffma(&b, nir_channel(&b, t, 0), weights[i], cur1);
      nir_def *n2 = (i & 1) ? nir_ffma(&b, nir_channel(&b, t, 0), weights[i], cur2) : cur2;
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      if (i & 1)
         cur2 = &add_scalar_if_phi(b.shader, tb, n2, eb, cur2, &b)->def;
      else
         cur1 = &add_scalar_if_phi(b.shader, tb, n1, eb, cur1, &b)->def;
   }

   nir_block *outer_tb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *outer_eb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *r1 =
      &add_scalar_if_phi(b.shader, outer_tb, cur1, outer_eb, init1, &b)->def;
   nir_def *r2 =
      &add_scalar_if_phi(b.shader, outer_tb, cur2, outer_eb, init2, &b)->def;
   nir_store_agx(&b, nir_fadd(&b, r1, r2), base, zero,
                 .format = PIPE_FORMAT_R32_FLOAT);

   cleanup_test_nir(b.shader);
   nir_validate_shader(b.shader, "before two tex");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after two tex");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 6);
   CHECK(max_tex_in_any_block(b.shader) == 4);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   /* Alternating 2-texture chain must stay guarded (not flattened). */
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 4);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

/* Test 4: Flat chain (no outer guard) and uniform outer guard both wrap
 * hoisted txfs in a new divergent `if (c0 | c1 | c2)` with strictly scalar
 * merge phis and remain idempotent. */
static void
test_guard_wrap_scalar_phis(bool uniform_outer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_wrap");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *uflag = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *acc[4];
   for (unsigned k = 0; k < 4; ++k)
      acc[k] = nir_channel(&b, anchor, k);

   nir_if *outer = NULL;
   if (uniform_outer)
      outer = nir_push_if(&b, nir_ine_imm(&b, uflag, 0));

   nir_def *cur[4] = {acc[0], acc[1], acc[2], acc[3]};
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *w = nir_u2f32(&b, cx);
      nir_if *nif = nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), w));
      nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx, y, zero), h);
      nir_def *next[4];
      for (unsigned k = 0; k < 4; ++k)
         next[k] = nir_ffma(&b, nir_channel(&b, t, k), w, cur[k]);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      for (unsigned k = 0; k < 4; ++k)
         cur[k] = &add_scalar_if_phi(b.shader, tb, next[k], eb, cur[k], &b)->def;
   }

   if (uniform_outer) {
      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);
      for (unsigned k = 0; k < 4; ++k)
         cur[k] = &add_scalar_if_phi(b.shader, otb, cur[k], oeb, acc[k], &b)->def;
   }

   nir_store_agx(&b, nir_vec(&b, cur, 4), base, zero,
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   nir_validate_shader(b.shader, "before wrap");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after wrap");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 4);
   CHECK(max_tex_in_any_block(b.shader) == 3);
   /* 3 original inner ifs + 1 newly created guard if (+ 1 uniform outer). */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   CHECK(count_ifs_in_cf_list(&impl->body) == (uniform_outer ? 5u : 4u));
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

/* Test 5: Inverted polarity (txf bodies live in else arm). */
static void
test_else_arm_inverted_polarity(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_else_arm");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *acc = nir_channel(&b, anchor, 0);
   nir_def *w0 = nir_u2f32(&b, nir_iadd_imm(&b, x, 1));
   nir_def *w1 = nir_u2f32(&b, nir_iadd_imm(&b, x, 2));

   nir_if *outer = nir_push_if(
      &b, nir_flt(&b, nir_imm_float(&b, 0.0f), nir_fmax(&b, w0, w1)));

   nir_def *cur = acc;
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *w = i == 0 ? w0 : w1;
      nir_if *nif = nir_push_if(&b, nir_fge(&b, nir_imm_float(&b, 0.0f), w));
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_def *t =
         emit_txf2d(&b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
      nir_def *next = nir_ffma(&b, nir_channel(&b, t, 0), w, cur);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, cur, eb, next, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *res = &add_scalar_if_phi(b.shader, otb, cur, oeb, acc, &b)->def;
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before else arm");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after else arm");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 3);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

enum neg_kind {
   NEG_NO_ANCHOR,
   NEG_SIBLING_ANCHOR,
   NEG_SPARSE,
   NEG_MSAA,
   NEG_NON_UNIFORM,
   NEG_DIVERGENT_DESC,
   NEG_DATA_DEP_COORD,
   NEG_DATA_DEP_COND,
   NEG_SIDE_EFFECT_BODY,
   NEG_BARRIER_MID,
   NEG_TRAPPING_PREP,
   NEG_UNIFORM_INNER_IF,
   NEG_LEVEL_WORD_VARYING_LOD,
   NEG_RUNTIME_B2_VARYING_LOD,
};

/* Tests 6-12: Negative safety invariants — every one must refuse to transform. */
static void
test_negative_case(enum neg_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_neg");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *desc = (kind == NEG_DIVERGENT_DESC) ? x : h;
   enum glsl_sampler_dim dim =
      (kind == NEG_MSAA) ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
   bool sparse = (kind == NEG_SPARSE);
   bool non_uniform = (kind == NEG_NON_UNIFORM);
   uint32_t bflags =
      (kind == NEG_LEVEL_WORD_VARYING_LOD) ? AGX_TEXTURE_FLAG_LEVEL_WORD : 0;
   nir_def *b2 = (kind == NEG_RUNTIME_B2_VARYING_LOD) ? x : NULL;

   nir_def *acc = nir_imm_float(&b, 0.0f);
   if (kind == NEG_SIBLING_ANCHOR) {
      nir_if *sib = nir_push_if(&b, nir_ine_imm(&b, x, 0));
      nir_def *a = emit_txf2d_ex(&b, nir_vec3(&b, x, y, zero), desc, zero, b2,
                                 dim, sparse, non_uniform, bflags);
      nir_def *av = nir_channel(&b, a, 0);
      nir_block *stb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, sib);
      nir_block *seb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, sib);
      acc = &add_scalar_if_phi(b.shader, stb, av, seb, acc, &b)->def;
   } else if (kind != NEG_NO_ANCHOR) {
      nir_def *a = emit_txf2d_ex(&b, nir_vec3(&b, x, y, zero), desc, zero, b2,
                                 dim, sparse, non_uniform, bflags);
      acc = nir_channel(&b, a, 0);
   }

   nir_def *cur = acc;
   for (unsigned i = 0; i < 2; ++i) {
      if (i == 1 && kind == NEG_BARRIER_MID) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }

      nir_def *cond;
      if (kind == NEG_UNIFORM_INNER_IF) {
         cond = nir_ine_imm(&b, i == 0 ? u0 : u1, 0);
      } else if (kind == NEG_DATA_DEP_COND && i == 1) {
         cond = nir_flt(&b, nir_imm_float(&b, 0.0f), cur);
      } else {
         cond = nir_ine_imm(&b, nir_iadd_imm(&b, x, (int)(i + 1)), 0);
      }

      nir_if *nif = nir_push_if(&b, cond);
      nir_def *cx;
      if (kind == NEG_DATA_DEP_COORD && i == 1) {
         cx = nir_f2i32(&b, cur);
      } else if (kind == NEG_TRAPPING_PREP && i == 1) {
         cx = nir_idiv(&b, x, y);
      } else {
         cx = nir_iadd_imm(&b, x, (int)(i + 1));
      }

      nir_def *lod =
         ((kind == NEG_LEVEL_WORD_VARYING_LOD ||
           kind == NEG_RUNTIME_B2_VARYING_LOD) &&
          i == 1)
            ? nir_imm_int(&b, 1)
            : zero;

      nir_def *t = emit_txf2d_ex(&b, nir_vec3(&b, cx, y, zero), desc, lod, b2,
                                 dim, sparse, non_uniform, bflags);
      nir_def *next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
      if (kind == NEG_SIDE_EFFECT_BODY && i == 1) {
         nir_store_agx(&b, next, base, zero, .format = PIPE_FORMAT_R32_FLOAT);
      }
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before neg");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after neg");

   CHECK(!progress);
   ralloc_free(b.shader);
}

/* Test 13: nir_selection_control_dont_flatten batches txfs but leaves inner
 * ifs unflattened. */
static void
test_dont_flatten_batches_without_flattening(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_dont_flatten");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *acc = nir_channel(&b, anchor, 0);
   nir_def *w0 = nir_u2f32(&b, nir_iadd_imm(&b, x, 1));
   nir_def *w1 = nir_u2f32(&b, nir_iadd_imm(&b, x, 2));

   nir_if *outer = nir_push_if(
      &b, nir_flt(&b, nir_imm_float(&b, 0.0f), nir_fmax(&b, w0, w1)));

   nir_def *cur = acc;
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *w = i == 0 ? w0 : w1;
      nir_if *nif = nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), w));
      nif->control = nir_selection_control_dont_flatten;
      nir_def *t =
         emit_txf2d(&b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
      nir_def *next = nir_ffma(&b, nir_channel(&b, t, 0), w, cur);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *res = &add_scalar_if_phi(b.shader, otb, cur, oeb, acc, &b)->def;
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before dont_flatten");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after dont_flatten");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 2);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader));

   ralloc_free(b.shader);
}

/* Test 14: High live-across-block register pressure bounds batch size cleanly
 * when live-out exceeds the 104-half top occupancy tier. */
static void
test_pressure_budget_bounds_batch(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_pressure");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);

   /* Pin 56 32-bit values (112 halves > 104) live across the entire chain. */
   nir_def *pinned[56];
   for (unsigned i = 0; i < 56; ++i)
      pinned[i] = nir_iadd_imm(&b, x, (int)(i + 100));

   /* Keep cx[i] live after the chain and build vec3 coords inside each if body
    * so batching cannot free pre-chain live-out values. */
   nir_def *cx[4];
   nir_def *w[4];
   nir_def *any_w = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      cx[i] = nir_iadd_imm(&b, x, (int)(i + 1));
      w[i] = nir_u2f32(&b, cx[i]);
      any_w = nir_fmax(&b, any_w, w[i]);
   }

   nir_def *init[4];
   for (unsigned k = 0; k < 4; ++k)
      init[k] = nir_channel(&b, anchor, k);

   nir_if *outer =
      nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), any_w));

   nir_def *cur[4] = {init[0], init[1], init[2], init[3]};

   for (unsigned i = 0; i < 4; ++i) {
      nir_if *nif = nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), w[i]));
      nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx[i], y, zero), h);
      nir_def *ew = nir_fexp2(&b, w[i]);
      nir_def *next[4];
      for (unsigned k = 0; k < 4; ++k)
         next[k] = nir_ffma(&b, nir_channel(&b, t, k), ew, cur[k]);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      for (unsigned k = 0; k < 4; ++k)
         cur[k] = &add_scalar_if_phi(b.shader, tb, next[k], eb, cur[k], &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *merged[4];
   for (unsigned k = 0; k < 4; ++k) {
      merged[k] =
         &add_scalar_if_phi(b.shader, otb, cur[k], oeb, init[k], &b)->def;
   }

   nir_def *sum_i = zero;
   for (unsigned i = 0; i < 56; ++i)
      sum_i = nir_iadd(&b, sum_i, pinned[i]);
   for (unsigned i = 0; i < 4; ++i)
      sum_i = nir_iadd(&b, sum_i, cx[i]);

   nir_def *out[4];
   nir_def *extra = nir_u2f32(&b, sum_i);
   for (unsigned k = 0; k < 4; ++k)
      out[k] = nir_fadd(&b, merged[k], extra);
   nir_store_agx(&b, nir_vec(&b, out, 4), base, zero,
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   cleanup_test_nir(b.shader);
   nir_validate_shader(b.shader, "before pressure");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader);
   nir_validate_shader(b.shader, "after pressure");

   /* With 4 vec4 txfs (32 halves) exceeding the 16-half high-reg slack above
    * max_block_out (> 104), the budget caps batching at <= 2 txfs per burst. */
   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) <= 2);

   ralloc_free(b.shader);
}

/* Test 15: End-to-end compile across G15S (soft_fault), G17S, G17P, and G18G
 * verifying full codegen, zero spills, and non-zero sample overlap gain. */
static void
test_e2e_compile_all_chips(void)
{
   const struct {
      enum agx_chip chip;
      bool soft_fault;
      bool tracks_ovl;
   } targets[] = {
      {AGX_CHIP_G15S, true, true},
      {AGX_CHIP_G17S, false, true},
      {AGX_CHIP_G17P, false, true},
      {AGX_CHIP_G18G, false, false},
   };

   for (unsigned ti = 0; ti < ARRAY_SIZE(targets); ++ti) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_e2e");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.flrp_lowered = true;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anchor = emit_txf2d(&b, nir_vec2(&b, x, y), h);

      nir_def *coords[8];
      nir_def *weights[8];
      nir_def *any_cond = nir_imm_false(&b);
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
         nir_def *cy = nir_iadd_imm(&b, y, (int)(i + 2));
         coords[i] = nir_vec2(&b, cx, cy);
         weights[i] = nir_u2f32(&b, nir_iadd(&b, cx, cy));
         any_cond =
            nir_ior(&b, any_cond,
                    nir_flt(&b, nir_imm_float(&b, 0.0001f), weights[i]));
      }

      nir_def *acc[4];
      for (unsigned k = 0; k < 4; ++k)
         acc[k] = nir_channel(&b, anchor, k);

      nir_if *outer = nir_push_if(&b, any_cond);

      nir_def *cur[4] = {acc[0], acc[1], acc[2], acc[3]};
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0001f), weights[i]);
         nir_if *nif = nir_push_if(&b, cond);
         nir_def *t = emit_txf2d(&b, coords[i], h);
         nir_def *next[4];
         for (unsigned k = 0; k < 4; ++k)
            next[k] = nir_ffma(&b, nir_channel(&b, t, k), weights[i], cur[k]);
         nir_block *tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_block *eb = nir_cursor_current_block(b.cursor);
         nir_pop_if(&b, nif);
         for (unsigned k = 0; k < 4; ++k)
            cur[k] =
               &add_scalar_if_phi(b.shader, tb, next[k], eb, cur[k], &b)->def;
      }

      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);

      nir_def *out[4];
      for (unsigned k = 0; k < 4; ++k)
         out[k] = &add_scalar_if_phi(b.shader, otb, cur[k], oeb, acc[k], &b)->def;

      nir_store_agx(&b, nir_vec(&b, out, 4), base, zero,
                    .format = PIPE_FORMAT_R32_UINT);
      cleanup_test_nir(b.shader);

      struct agx_shader_key key = {0};
      agx_device_key_set_target(&key.dev, targets[ti].chip);
      key.dev.soft_fault = targets[ti].soft_fault;
      key.reserved_preamble = 24;
      key.has_scratch = true;
      key.optional_spills = true;
      key.promote_constants = true;
      key.promote_textures = true;
      key.checked_offsets = true;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir_postopt(b.shader, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(part.info.stats.spills == 0);
      if (targets[ti].tracks_ovl)
         CHECK(part.info.nonloop_sample_overlaps >= 12);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_tight_outer_5tap_heavy_body_sunk_conds();
   test_tight_outer_8tap_tiny_body_guarded_flatten();
   test_tight_outer_alternating_two_textures_no_flatten();
   test_guard_wrap_scalar_phis(false);
   test_guard_wrap_scalar_phis(true);
   test_else_arm_inverted_polarity();

   test_negative_case(NEG_NO_ANCHOR);
   test_negative_case(NEG_SIBLING_ANCHOR);
   test_negative_case(NEG_SPARSE);
   test_negative_case(NEG_MSAA);
   test_negative_case(NEG_NON_UNIFORM);
   test_negative_case(NEG_DIVERGENT_DESC);
   test_negative_case(NEG_DATA_DEP_COORD);
   test_negative_case(NEG_DATA_DEP_COND);
   test_negative_case(NEG_SIDE_EFFECT_BODY);
   test_negative_case(NEG_BARRIER_MID);
   test_negative_case(NEG_TRAPPING_PREP);
   test_negative_case(NEG_UNIFORM_INNER_IF);
   test_negative_case(NEG_LEVEL_WORD_VARYING_LOD);
   test_negative_case(NEG_RUNTIME_B2_VARYING_LOD);

   test_dont_flatten_batches_without_flattening();
   test_pressure_budget_bounds_batch();
   test_e2e_compile_all_chips();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "test-batch-guarded-txf: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
