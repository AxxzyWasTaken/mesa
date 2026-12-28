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

static unsigned
count_alu_op_in_shader(const nir_shader *s, nir_op op)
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

static unsigned
count_undef_phi_srcs(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(psrc, phi) {
               if (nir_def_instr(psrc->src.ssa)->type == nir_instr_type_undef)
                  n++;
            }
         }
      }
   }
   return n;
}

static unsigned
max_bcsels_in_multi_tex_block(const nir_shader *s)
{
   unsigned best = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         unsigned t = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               t++;
         }
         if (t >= 2) {
            unsigned bc = count_bcsels_in_block(block);
            if (bc > best)
               best = bc;
         }
      }
   }
   return best;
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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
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
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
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
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after two tex");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 6);
   CHECK(max_tex_in_any_block(b.shader) == 4);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   /* Alternating 2-texture chain must stay guarded (not flattened). */
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 4);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after wrap");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 4);
   CHECK(max_tex_in_any_block(b.shader) == 3);
   /* 3 original inner ifs + 1 newly created guard if (+ 1 uniform outer). */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   CHECK(count_ifs_in_cf_list(&impl->body) == (uniform_outer ? 5u : 4u));
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after else arm");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 3);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after dont_flatten");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   CHECK(count_ifs_in_cf_list(&outer->then_list) == 2);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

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
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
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

/* Test 16: NMS GTAO spatial denoiser pattern — multi-txf per-if (depth + AO),
 * self-anchored uniform AO texture loaded via separate per-arm load_preamble
 * intrinsics, center tap (step 4) reusing anchored center coord, and 8x
 * duplicate frcp(center_depth). Verifies:
 *  - Chunk 0 batches 4 steps (8 txfs) and Chunk 1 batches 4 steps (7 txfs),
 *  - Shared coordinate reuse eliminates duplicate bcsels on BOTH chunks
 *    (<= 6 bcsels per 4-step burst block),
 *  - Duplicate frcp drops from 8 -> 2 (zero-speculation inside chunk guards),
 *  - Whole-chunk wrapping produces zero undef-initialized phi sources,
 *  - Strictly scalar phis and full idempotence. */
static void
test_multi_txf_per_if_self_anchor_and_common_sfu(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_gtao_denoise");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_depth = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *center_depth_tex = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_depth);
   nir_def *center_depth = nir_channel(&b, center_depth_tex, 0);

   nir_def *cx[8];
   nir_def *conds[8];
   nir_def *any_c = nir_imm_false(&b);
   for (unsigned i = 0; i < 8; ++i) {
      int off = (int)i - 4; /* -4, -3, -2, -1, 0, +1, +2, +3 */
      cx[i] = (off == 0) ? x : nir_iadd_imm(&b, x, off);
      conds[i] = nir_ige(&b, cx[i], zero);
      any_c = nir_ior(&b, any_c, conds[i]);
   }

   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_def *one_f = nir_imm_float(&b, 1.0f);
   nir_if *outer = nir_push_if(&b, any_c);

   nir_def *acc_ao = zero_f;
   nir_def *acc_w = zero_f;
   for (unsigned i = 0; i < 8; ++i) {
      nir_if *nif = nir_push_if(&b, conds[i]);
      /* Rebuild vec3 inside each step (matching real NMS NIR) and use a fresh
       * load_preamble(base=6) for AO in each arm. */
      nir_def *coord = nir_vec3(&b, cx[i], y, zero);
      nir_def *d_val = center_depth;
      if (i != 4) {
         nir_def *dt = emit_txf2d(&b, coord, h_depth);
         d_val = nir_channel(&b, dt, 0);
      }
      nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *at = emit_txf2d(&b, coord, h_ao);
      nir_def *inv_cd = nir_frcp(&b, center_depth);
      nir_def *diff = nir_ffma(&b, nir_fneg(&b, d_val), inv_cd, one_f);
      nir_def *w = nir_fexp2(&b, nir_fneg(&b, nir_fmul(&b, diff, diff)));
      nir_def *n_ao = nir_ffma(&b, nir_channel(&b, at, 0), w, acc_ao);
      nir_def *n_w = nir_fadd(&b, acc_w, w);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      acc_ao = &add_scalar_if_phi(b.shader, tb, n_ao, eb, acc_ao, &b)->def;
      acc_w = &add_scalar_if_phi(b.shader, tb, n_w, eb, acc_w, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *out_ao =
      &add_scalar_if_phi(b.shader, otb, acc_ao, oeb, zero_f, &b)->def;
   nir_def *out_w =
      &add_scalar_if_phi(b.shader, otb, acc_w, oeb, one_f, &b)->def;
   nir_store_agx(&b, nir_fadd(&b, out_ao, out_w), base, zero,
                 .format = PIPE_FORMAT_R32_FLOAT);

   cleanup_test_nir(b.shader);
   CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 8);
   nir_validate_shader(b.shader, "before gtao multi-txf");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after gtao multi-txf");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 16);
   CHECK(max_tex_in_any_block(b.shader) == 8);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 2);
   /* Shared-coordinate reuse: <= 6 bcsels in both Chunk 0 (8 txfs) and
    * Chunk 1 (7 txfs), instead of 9-10 when anchored depth duplicates them. */
   CHECK(max_bcsels_in_multi_tex_block(b.shader) <= 6);
   CHECK(count_undef_phi_srcs(b.shader) == 0);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

   ralloc_free(b.shader);
}

/* Test 17: 2-step self-anchored chain inside a tight outer guard with NO
 * external anchor (total 2 txfs). Verifies the 2-txf early-out, direct
 * `c1 ? x1 : x0` fallback (2 bcsels total), zero undef phis, and idempotence. */
static void
test_self_anchor_2step_tight_outer_no_external_anchor(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_2step_self");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_def *c0 = nir_ine_imm(&b, x, 0);
   nir_def *c1 = nir_ine_imm(&b, y, 0);
   nir_if *outer = nir_push_if(&b, nir_ior(&b, c0, c1));

   nir_def *acc = zero_f;
   for (unsigned i = 0; i < 2; ++i) {
      nir_if *nif = nir_push_if(&b, i == 0 ? c0 : c1);
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx, y, zero), h);
      nir_def *next = nir_fadd(&b, acc, nir_channel(&b, t, 0));
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      acc = &add_scalar_if_phi(b.shader, tb, next, eb, acc, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *res =
      &add_scalar_if_phi(b.shader, otb, acc, oeb, zero_f, &b)->def;
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before 2step self");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after 2step self");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 2);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(max_bcsels_in_multi_tex_block(b.shader) == 2);
   CHECK(count_undef_phi_srcs(b.shader) == 0);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));

   ralloc_free(b.shader);
}

enum self_neg_kind {
   SELF_NEG_PREAMBLE_CLASS_MISMATCH,
   SELF_NEG_PARTIAL_STEP_UNPROVEN_OOB,
   SELF_NEG_FLAT_NO_OUTER_GUARD,
   SELF_NEG_DIVERGENT_DESC,
   SELF_NEG_DUP_UNANCHORED_IN_SAME_IF,
};

/* Test 18: Negative safety invariants for self-anchored txfs (OOB/unproven
 * coords, divergent descriptors, preamble_class mismatch, duplicate unanchored
 * descriptors in one step, flat unguarded unanchored chains). */
static void
test_self_anchor_negative_case(enum self_neg_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_self_neg");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_depth = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   if (kind == SELF_NEG_PARTIAL_STEP_UNPROVEN_OOB) {
      nir_def *a = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_depth);
      acc = nir_channel(&b, a, 0);
   }

   nir_def *c0 = nir_ine_imm(&b, x, 0);
   nir_def *c1 = nir_ine_imm(&b, y, 0);
   nir_if *outer = NULL;
   if (kind != SELF_NEG_FLAT_NO_OUTER_GUARD)
      outer = nir_push_if(&b, nir_ior(&b, c0, c1));

   nir_def *cur = acc;
   for (unsigned i = 0; i < 2; ++i) {
      nir_if *nif = nir_push_if(&b, i == 0 ? c0 : c1);
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *coord = nir_vec3(&b, cx, y, zero);
      nir_def *next = cur;

      if (kind == SELF_NEG_PREAMBLE_CLASS_MISMATCH) {
         nir_def *h_ao =
            nir_load_preamble(&b, 1, 32, .base = 6, .preamble_class = i);
         nir_def *t = emit_txf2d(&b, coord, h_ao);
         next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
      } else if (kind == SELF_NEG_PARTIAL_STEP_UNPROVEN_OOB) {
         nir_def *td = emit_txf2d(&b, coord, h_depth);
         next = nir_fadd(&b, cur, nir_channel(&b, td, 0));
         if (i == 0) {
            nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
            nir_def *ta = emit_txf2d(&b, coord, h_ao);
            next = nir_fadd(&b, next, nir_channel(&b, ta, 0));
         }
      } else if (kind == SELF_NEG_DIVERGENT_DESC) {
         nir_def *t = emit_txf2d(&b, coord, x);
         next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
      } else if (kind == SELF_NEG_DUP_UNANCHORED_IN_SAME_IF) {
         nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *t1 = emit_txf2d(&b, coord, h_ao);
         nir_def *t2 =
            emit_txf2d(&b, nir_vec3(&b, nir_iadd_imm(&b, cx, 5), y, zero), h_ao);
         next = nir_fadd(&b, cur,
                         nir_fadd(&b, nir_channel(&b, t1, 0),
                                  nir_channel(&b, t2, 0)));
      } else {
         nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *t = emit_txf2d(&b, coord, h_ao);
         next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
      }

      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   if (outer) {
      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);
      cur = &add_scalar_if_phi(b.shader, otb, cur, oeb, acc, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before self neg");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after self neg");

   CHECK(!progress);
   ralloc_free(b.shader);
}

enum mutex_kind {
   MUTEX_C_VS_NOT_C,
   MUTEX_IEQ_DISTINCT,
   MUTEX_FLT_VS_FGE,
   MUTEX_FLT_SWAPPED,
   MUTEX_INVERTED_INE_ELSE,
   MUTEX_ALLOW_VEC_DIFF_COMP,
   MUTEX_ALLOW_FEQ_POS_NEG_ZERO,
   MUTEX_SWIZZLED_VEC_SAME_COMP,
   MUTEX_SWIZZLED_VEC_DIFF_COMP,
   MUTEX_RANGE_FLT_FGE_GAP,
   MUTEX_RANGE_ILT_SWAPPED_GAP,
   MUTEX_ALLOW_RANGE_OVERLAP,
   MUTEX_MIXED_POLARITY_NAN_SAFE,
   MUTEX_ALLOW_BOTH_ELSE_NAN,
   MUTEX_VAR_FLT_VS_FGE,
   MUTEX_VAR_FLT_SWAPPED,
   MUTEX_B1_IEQ_SAFE_NO_UB,
   MUTEX_ALLOW_B1_INE_SAME,
   MUTEX_ALLOW_B1_IAND_NO_UB,
};

static nir_def *
emit_swizzled_ieq_imm(nir_builder *b, nir_def *vec, unsigned comp, uint32_t imm)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_ieq);
   nir_def_init(&alu->instr, &alu->def, 1, 1);
   alu->src[0].src = nir_src_for_ssa(vec);
   alu->src[0].swizzle[0] = comp;
   alu->src[1].src = nir_src_for_ssa(nir_imm_int(b, (int)imm));
   alu->src[1].swizzle[0] = 0;
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

/* Test 19: Adversarial contrasting-workload test for mutual-exclusion
 * filtering: mutually exclusive branches (0 overlap benefit, pure extra fetch
 * cost) must be refused, including swizzled vectors, range splits, NaN-safe
 * mixed polarity, var-vs-var orderings, and 1-bit comparisons (no UB), while
 * overlapping / NaN-unsafe / distinct-channel cases still batch. */
static void
test_mutual_exclusion_case(enum mutex_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_mutex");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *xf = nir_u2f32(&b, x);
   nir_def *yf = nir_u2f32(&b, y);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *cur = nir_channel(&b, anchor, 0);

   nir_def *conds[2];
   bool in_else[2] = {false, false};
   bool expect_batch = false;

   switch (kind) {
   case MUTEX_C_VS_NOT_C: {
      nir_def *c = nir_ine_imm(&b, x, 0);
      conds[0] = c;
      conds[1] = nir_inot(&b, c);
      break;
   }
   case MUTEX_IEQ_DISTINCT:
      conds[0] = nir_ieq_imm(&b, x, 0);
      conds[1] = nir_ieq_imm(&b, x, 1);
      break;
   case MUTEX_FLT_VS_FGE:
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.5f));
      conds[1] = nir_fge(&b, xf, nir_imm_float(&b, 0.5f));
      break;
   case MUTEX_FLT_SWAPPED:
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.5f));
      conds[1] = nir_flt(&b, nir_imm_float(&b, 0.5f), xf);
      break;
   case MUTEX_INVERTED_INE_ELSE:
      conds[0] = nir_ine_imm(&b, x, 0);
      conds[1] = nir_ine_imm(&b, x, 1);
      in_else[0] = true;
      in_else[1] = true;
      break;
   case MUTEX_ALLOW_VEC_DIFF_COMP:
      conds[0] = nir_ieq_imm(&b, nir_channel(&b, gid, 0), 0);
      conds[1] = nir_ieq_imm(&b, nir_channel(&b, gid, 1), 1);
      expect_batch = true;
      break;
   case MUTEX_ALLOW_FEQ_POS_NEG_ZERO:
      conds[0] = nir_feq(&b, xf, nir_imm_float(&b, 0.0f));
      conds[1] = nir_feq(&b, xf, nir_imm_float(&b, -0.0f));
      expect_batch = true;
      break;
   case MUTEX_SWIZZLED_VEC_SAME_COMP:
      conds[0] = emit_swizzled_ieq_imm(&b, gid, 0, 0);
      conds[1] = emit_swizzled_ieq_imm(&b, gid, 0, 1);
      break;
   case MUTEX_SWIZZLED_VEC_DIFF_COMP:
      conds[0] = emit_swizzled_ieq_imm(&b, gid, 0, 0);
      conds[1] = emit_swizzled_ieq_imm(&b, gid, 1, 1);
      expect_batch = true;
      break;
   case MUTEX_RANGE_FLT_FGE_GAP:
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.25f));
      conds[1] = nir_fge(&b, xf, nir_imm_float(&b, 0.75f));
      break;
   case MUTEX_RANGE_ILT_SWAPPED_GAP:
      conds[0] = nir_ilt_imm(&b, x, 0);
      conds[1] = nir_ilt(&b, nir_imm_int(&b, 2), x);
      break;
   case MUTEX_ALLOW_RANGE_OVERLAP:
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.75f));
      conds[1] = nir_fge(&b, xf, nir_imm_float(&b, 0.25f));
      expect_batch = true;
      break;
   case MUTEX_MIXED_POLARITY_NAN_SAFE:
      /* `xf < 0.25` (false on NaN) vs `!(xf < 0.75)` (else arm). */
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.25f));
      conds[1] = nir_flt(&b, xf, nir_imm_float(&b, 0.75f));
      in_else[1] = true;
      break;
   case MUTEX_ALLOW_BOTH_ELSE_NAN:
      /* `!(xf < 0.25)` && `!(xf >= 0.75)` are both true on NaN. */
      conds[0] = nir_flt(&b, xf, nir_imm_float(&b, 0.25f));
      conds[1] = nir_fge(&b, xf, nir_imm_float(&b, 0.75f));
      in_else[0] = true;
      in_else[1] = true;
      expect_batch = true;
      break;
   case MUTEX_VAR_FLT_VS_FGE:
      conds[0] = nir_flt(&b, xf, yf);
      conds[1] = nir_fge(&b, xf, yf);
      break;
   case MUTEX_VAR_FLT_SWAPPED:
      conds[0] = nir_flt(&b, xf, yf);
      conds[1] = nir_flt(&b, yf, xf);
      break;
   case MUTEX_B1_IEQ_SAFE_NO_UB: {
      nir_def *b1 = nir_ine_imm(&b, x, 0);
      conds[0] = nir_ieq(&b, b1, nir_imm_true(&b));
      conds[1] = nir_ieq(&b, b1, nir_imm_false(&b));
      break;
   }
   case MUTEX_ALLOW_B1_INE_SAME: {
      nir_def *b1 = nir_ine_imm(&b, x, 0);
      conds[0] = nir_ine(&b, b1, nir_imm_false(&b));
      conds[1] = nir_ine(&b, b1, nir_imm_false(&b));
      expect_batch = true;
      break;
   }
   case MUTEX_ALLOW_B1_IAND_NO_UB: {
      nir_def *b1 = nir_ine_imm(&b, x, 0);
      conds[0] = nir_iand(&b, b1, nir_imm_true(&b));
      conds[1] = nir_iand(&b, b1, nir_imm_true(&b));
      expect_batch = true;
      break;
   }
   }

   for (unsigned i = 0; i < 2; ++i) {
      nir_if *nif = nir_push_if(&b, conds[i]);
      nir_block *tb = NULL, *eb = NULL;
      nir_def *v_then = cur, *v_else = cur;
      if (!in_else[i]) {
         nir_def *t = emit_txf2d(
            &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
         v_then = nir_fadd(&b, cur, nir_channel(&b, t, 0));
         tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         eb = nir_cursor_current_block(b.cursor);
      } else {
         tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_def *t = emit_txf2d(
            &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
         v_else = nir_fadd(&b, cur, nir_channel(&b, t, 0));
         eb = nir_cursor_current_block(b.cursor);
      }
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, v_then, eb, v_else, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before mutex");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after mutex");

   CHECK(progress == expect_batch);
   if (expect_batch)
      CHECK(max_tex_in_any_block(b.shader) == 2);
   ralloc_free(b.shader);
}

enum sfu_case_kind {
   SFU_FP_CTRL_MISMATCH,
   SFU_PARTIAL_NO_SPECULATE,
   SFU_FEEDS_HOISTED_COORD,
   SFU_NON_DOM_SOURCE,
   SFU_TRAPPING_IDIV_NOT_HOISTED,
};

/* Test 20: Zero-speculation common unary SFU hoisting safety — preserves
 * fp_math_ctrl (NaN/Inf/signed-zero), refuses partial speculation, never moves
 * an SFU already in hoist_order past its txf user, refuses non-dominating
 * sources, and never hoists trapping integer division. */
static void
test_common_sfu_safety_case(enum sfu_case_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_sfu_safety");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *a0 = nir_channel(&b, anchor, 0);
   nir_def *cur = a0;

   for (unsigned i = 0; i < 2; ++i) {
      nir_def *cond = nir_ine_imm(&b, nir_iadd_imm(&b, x, (int)(i + 1)), 0);
      nir_if *nif = nir_push_if(&b, cond);

      nir_def *cx;
      nir_def *extra = nir_imm_float(&b, 1.0f);
      if (kind == SFU_FEEDS_HOISTED_COORD) {
         /* frcp computes the texture coord AND is identical in both steps, so
          * it lands in hoist_order: collect_common_sfu must NOT re-move it
          * after the txf! */
         nir_def *r = nir_frcp(&b, a0);
         cx = nir_iadd_imm(&b, nir_f2i32(&b, r), (int)(i + 1));
         extra = r;
      } else {
         cx = nir_iadd_imm(&b, x, (int)(i + 1));
      }

      nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx, y, zero), h);
      nir_def *tv = nir_channel(&b, t, 0);

      if (kind == SFU_FP_CTRL_MISMATCH) {
         nir_def *r = nir_frcp(&b, a0);
         nir_alu_instr *ralu = nir_instr_as_alu(nir_def_instr(r));
         ralu->fp_math_ctrl = (i == 0) ? nir_fp_preserve_nan : 0;
         extra = r;
      } else if (kind == SFU_PARTIAL_NO_SPECULATE) {
         if (i == 0)
            extra = nir_frcp(&b, a0);
      } else if (kind == SFU_NON_DOM_SOURCE) {
         extra = nir_frcp(&b, tv);
      } else if (kind == SFU_TRAPPING_IDIV_NOT_HOISTED) {
         extra = nir_u2f32(&b, nir_idiv(&b, x, y));
      }

      nir_def *next = nir_ffma(&b, tv, extra, cur);
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before sfu safety");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after sfu safety");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   if (kind == SFU_FP_CTRL_MISMATCH)
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 2);
   else if (kind == SFU_PARTIAL_NO_SPECULATE)
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 1);
   else if (kind == SFU_NON_DOM_SOURCE)
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 2);
   else if (kind == SFU_TRAPPING_IDIV_NOT_HOISTED)
      CHECK(count_alu_op_in_shader(b.shader, nir_op_idiv) == 2);
   else if (kind == SFU_FEEDS_HOISTED_COORD)
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 2);

   ralloc_free(b.shader);
}

/* Test 21: Non-vacuous adversarial high-register-pressure contrasting tests —
 * (a) >104 pinned halves with 4-step x 2-txf vec4 self-anchored chain must
 *     refuse over-batching (!progress, all 4 ifs and 4 frcps intact);
 * (b) borderline high pressure where a 2-step x 2-txf batch (12 tex + 2 fb =
 *     14 halves) + 1st common SFU (frcp, +2 = 16 <= 16 slack) fits, while the
 *     2nd common SFU (frsq, +2 = 18 > 16 slack) is capped, and G17P e2e
 *     compile keeps 0 spills and no occupancy drop vs baseline. */
static void
test_adversarial_high_pressure_multi_txf_and_sfu_cap(void)
{
   /* Part (a): over-budget 4-step x 2-txf vec4 chain must refuse batching. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_hi_press_refuse");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h_d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_d);
      nir_def *a0 = nir_channel(&b, anchor, 0);

      nir_def *pinned[56];
      for (unsigned i = 0; i < 56; ++i)
         pinned[i] = nir_iadd_imm(&b, x, (int)(i + 100));

      nir_def *cx[4];
      nir_def *cond[4];
      nir_def *any_c = nir_imm_false(&b);
      for (unsigned i = 0; i < 4; ++i) {
         cx[i] = nir_iadd_imm(&b, x, (int)(i + 1));
         cond[i] = nir_ine_imm(&b, cx[i], 0);
         any_c = nir_ior(&b, any_c, cond[i]);
      }

      nir_def *init[4] = {
         nir_channel(&b, anchor, 0),
         nir_channel(&b, anchor, 1),
         nir_channel(&b, anchor, 2),
         nir_channel(&b, anchor, 3),
      };
      nir_if *outer = nir_push_if(&b, any_c);
      nir_def *cur[4] = {init[0], init[1], init[2], init[3]};
      for (unsigned i = 0; i < 4; ++i) {
         nir_if *nif = nir_push_if(&b, cond[i]);
         nir_def *coord = nir_vec3(&b, cx[i], y, zero);
         nir_def *td = emit_txf2d(&b, coord, h_d);
         nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *ta = emit_txf2d(&b, coord, h_ao);
         nir_def *r1 = nir_frcp(&b, a0);
         nir_def *r2 = nir_frsq(&b, a0);
         nir_def *next[4];
         for (unsigned k = 0; k < 4; ++k) {
            next[k] = nir_ffma(&b, nir_channel(&b, td, k), r1,
                               nir_ffma(&b, nir_channel(&b, ta, k), r2, cur[k]));
         }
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
      for (unsigned k = 0; k < 4; ++k)
         merged[k] =
            &add_scalar_if_phi(b.shader, otb, cur[k], oeb, init[k], &b)->def;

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
      nir_validate_shader(b.shader, "before hi-pressure refuse");
      bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
      nir_validate_shader(b.shader, "after hi-pressure refuse");

      CHECK(!progress);
      CHECK(count_ifs_in_cf_list(&outer->then_list) == 4);
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 4);
      ralloc_free(b.shader);
   }

   /* Part (b): borderline high pressure exercises the SFU cap (1st SFU hoisted,
    * 2nd SFU capped by +16-half high-reg slack) and G17P e2e compile keeps 0
    * spills and does not drop occupancy. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_hi_press_sfu_cap");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.flrp_lowered = true;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h_d = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anchor = emit_txf2d(&b, nir_vec2(&b, x, y), h_d);
      nir_def *a0 = nir_channel(&b, anchor, 0);

      /* Pin 54 32-bit values (>104 halves live across hoist_blk and chain). */
      nir_def *pinned[54];
      for (unsigned i = 0; i < 54; ++i)
         pinned[i] = nir_iadd_imm(&b, x, (int)(i + 100));

      /* Establish shader_peak = max_block_out + 12 via a local 6-reg spike so
       * budget = max_block_out + 12: 2-step x 2-txf (1-ch td + 1-ch ta = 8
       * tex + 2 fb = 10 halves) + 1st SFU (frcp, +2 = 12) fits, while the 2nd
       * SFU (frsq, +2 = 14 > 12) is capped. */
      nir_def *cx[2];
      nir_def *cond[2];
      for (unsigned i = 0; i < 2; ++i) {
         cx[i] = nir_iadd_imm(&b, x, (int)(i + 1));
         cond[i] = nir_ine_imm(&b, cx[i], 0);
      }

      nir_if *outer = nir_push_if(&b, nir_ior(&b, cond[0], cond[1]));
      nir_def *cur0 = a0;
      for (unsigned i = 0; i < 2; ++i) {
         nir_if *nif = nir_push_if(&b, cond[i]);
         nir_def *coord = nir_vec2(&b, cx[i], y);
         nir_def *td = emit_txf2d(&b, coord, h_d);
         nir_def *h_ao = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *ta = emit_txf2d(&b, coord, h_ao);
         nir_def *r1 = nir_frcp(&b, a0);
         nir_def *r2 = nir_frsq(&b, a0);
         nir_def *n0 = nir_ffma(&b, nir_channel(&b, td, 0), r1,
                                nir_ffma(&b, nir_channel(&b, ta, 0), r2, cur0));
         nir_block *tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_block *eb = nir_cursor_current_block(b.cursor);
         nir_pop_if(&b, nif);
         cur0 = &add_scalar_if_phi(b.shader, tb, n0, eb, cur0, &b)->def;
      }

      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);

      nir_def *m0 = &add_scalar_if_phi(b.shader, otb, cur0, oeb, a0, &b)->def;

      /* Keep a 9-val temporary spike (18 halves) in the exit block while all
       * pinned values and cx[0..1] are still live so budget = 138:
       * 2-step batch (body_live = 135) + 1st SFU (frcp, +2 = 137 <= 138) fits,
       * while the 2nd SFU (frsq, +2 = 139 > 138) is capped. */
      nir_def *sp[9];
      for (unsigned i = 0; i < 9; ++i)
         sp[i] = nir_iadd_imm(&b, y, (int)(i + 200));
      nir_def *sum_i = zero;
      for (unsigned i = 0; i < 54; ++i)
         sum_i = nir_iadd(&b, sum_i, pinned[i]);
      for (unsigned i = 0; i < 2; ++i)
         sum_i = nir_iadd(&b, sum_i, cx[i]);
      for (unsigned i = 0; i < 9; ++i)
         sum_i = nir_iadd(&b, sum_i, sp[i]);

      nir_def *out = nir_fadd(&b, m0, nir_u2f32(&b, sum_i));
      nir_store_agx(&b, out, base, zero, .format = PIPE_FORMAT_R32_UINT);
      cleanup_test_nir(b.shader);

      nir_shader *e2e_clone = nir_shader_clone(NULL, b.shader);

      nir_validate_shader(b.shader, "before hi-pressure sfu cap");
      bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
      nir_validate_shader(b.shader, "after hi-pressure sfu cap");

      CHECK(progress);
      CHECK(max_tex_in_any_block(b.shader) == 4);
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 1);
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frsq) == 2);
      CHECK(count_undef_phi_srcs(b.shader) == 0);

      struct agx_shader_key key = {0};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
      key.reserved_preamble = 24;
      key.has_scratch = true;
      key.optional_spills = true;
      key.promote_constants = true;
      key.promote_textures = true;
      key.checked_offsets = true;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir_postopt(e2e_clone, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(part.info.stats.spills == 0);
      CHECK(part.info.nr_gprs <= 104);
      free(part.binary);
      ralloc_free(e2e_clone);
      ralloc_free(b.shader);
   }
}

/* Test 22: End-to-end compile of the 2-txf-per-if self-anchored + common-SFU
 * GTAO denoise shape across G15S (soft_fault), G16G, G17P (M4 Max), G17C (M5
 * Max), and G18G verifying zero spills, max occupancy (1024 threads), and
 * overlap gain. */
static void
test_e2e_compile_multi_txf_gtao_all_chips(void)
{
   const struct {
      enum agx_chip chip;
      bool soft_fault;
      bool tracks_ovl;
   } targets[] = {
      {AGX_CHIP_G15S, true, true},
      {AGX_CHIP_G16G, false, true},
      {AGX_CHIP_G17P, false, true},
      {AGX_CHIP_G17C, false, true},
      {AGX_CHIP_G18G, false, false},
   };

   for (unsigned ti = 0; ti < ARRAY_SIZE(targets); ++ti) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_gtao_e2e");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.flrp_lowered = true;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h_d = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anchor = emit_txf2d(&b, nir_vec2(&b, x, y), h_d);
      nir_def *cd = nir_channel(&b, anchor, 0);

      nir_def *cx[8];
      nir_def *cond[8];
      nir_def *any_c = nir_imm_false(&b);
      for (unsigned i = 0; i < 8; ++i) {
         int off = (int)i - 4;
         cx[i] = (off == 0) ? x : nir_iadd_imm(&b, x, off);
         cond[i] = nir_ige(&b, cx[i], zero);
         any_c = nir_ior(&b, any_c, cond[i]);
      }

      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_def *one_f = nir_imm_float(&b, 1.0f);
      nir_if *outer = nir_push_if(&b, any_c);
      nir_def *acc_ao = zero_f;
      nir_def *acc_w = zero_f;
      for (unsigned i = 0; i < 8; ++i) {
         nir_if *nif = nir_push_if(&b, cond[i]);
         nir_def *coord = nir_vec2(&b, cx[i], y);
         nir_def *dv = cd;
         if (i != 4) {
            nir_def *dt = emit_txf2d(&b, coord, h_d);
            dv = nir_channel(&b, dt, 0);
         }
         nir_def *h_ao = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *at = emit_txf2d(&b, coord, h_ao);
         nir_def *inv_cd = nir_frcp(&b, cd);
         nir_def *diff = nir_ffma(&b, nir_fneg(&b, dv), inv_cd, one_f);
         nir_def *w = nir_fexp2(&b, nir_fneg(&b, nir_fmul(&b, diff, diff)));
         nir_def *n_ao = nir_ffma(&b, nir_channel(&b, at, 0), w, acc_ao);
         nir_def *n_w = nir_fadd(&b, acc_w, w);
         nir_block *tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_block *eb = nir_cursor_current_block(b.cursor);
         nir_pop_if(&b, nif);
         acc_ao = &add_scalar_if_phi(b.shader, tb, n_ao, eb, acc_ao, &b)->def;
         acc_w = &add_scalar_if_phi(b.shader, tb, n_w, eb, acc_w, &b)->def;
      }

      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);

      nir_def *out_ao =
         &add_scalar_if_phi(b.shader, otb, acc_ao, oeb, zero_f, &b)->def;
      nir_def *out_w =
         &add_scalar_if_phi(b.shader, otb, acc_w, oeb, one_f, &b)->def;
      nir_store_agx(&b, nir_fadd(&b, out_ao, out_w), base, zero,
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
      CHECK(part.info.nr_gprs <= 104);
      if (targets[ti].tracks_ovl)
         CHECK(part.info.nonloop_sample_overlaps >= 13);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Evaluate a 1-bit boolean NIR DAG over `cond_defs[0..m-1]` under `mask`. */
static bool
eval_bool_dag(nir_scalar s, nir_def *const *cond_defs, unsigned m,
              uint32_t mask, bool *out)
{
   for (unsigned r = 0; r < m; ++r) {
      if (s.def == cond_defs[r] && s.comp == 0) {
         *out = ((mask >> r) & 1u) != 0;
         return true;
      }
   }
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_uint(s) != 0;
      return true;
   }
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   bool v0 = false, v1 = false;
   switch (alu->op) {
   case nir_op_mov:
      return eval_bool_dag(
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[s.comp]),
         cond_defs, m, mask, out);
   case nir_op_inot:
      if (!eval_bool_dag(
             nir_scalar_resolved(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[s.comp]),
             cond_defs, m, mask, &v0))
         return false;
      *out = !v0;
      return true;
   case nir_op_ior:
      if (!eval_bool_dag(
             nir_scalar_resolved(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[s.comp]),
             cond_defs, m, mask, &v0) ||
          !eval_bool_dag(
             nir_scalar_resolved(alu->src[1].src.ssa,
                                 alu->src[1].swizzle[s.comp]),
             cond_defs, m, mask, &v1))
         return false;
      *out = v0 || v1;
      return true;
   case nir_op_iand:
      if (!eval_bool_dag(
             nir_scalar_resolved(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[s.comp]),
             cond_defs, m, mask, &v0) ||
          !eval_bool_dag(
             nir_scalar_resolved(alu->src[1].src.ssa,
                                 alu->src[1].swizzle[s.comp]),
             cond_defs, m, mask, &v1))
         return false;
      *out = v0 && v1;
      return true;
   default:
      return false;
   }
}

/* Evaluate a scalar select (bcsel/mov/vec) DAG over `sym_defs[0..n_sym-1]`
 * under boolean assignment `mask` for `cond_defs[0..m-1]`. */
static int
eval_scalar_select_dag(nir_scalar s, nir_def *const *cond_defs, unsigned m,
                       uint32_t mask, nir_def *const *sym_defs, unsigned n_sym)
{
   for (unsigned k = 0; k < n_sym; ++k) {
      nir_scalar sym = nir_scalar_resolved(sym_defs[k], 0);
      if (nir_scalar_equal(s, sym))
         return (int)k;
      if (nir_scalar_is_const(s) && nir_scalar_is_const(sym) &&
          s.def->bit_size == sym.def->bit_size &&
          nir_scalar_as_uint(s) == nir_scalar_as_uint(sym))
         return (int)k;
   }
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type != nir_instr_type_alu)
      return -1;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_bcsel) {
      bool cval = false;
      if (!eval_bool_dag(
             nir_scalar_resolved(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[s.comp]),
             cond_defs, m, mask, &cval))
         return -1;
      unsigned idx = cval ? 1u : 2u;
      return eval_scalar_select_dag(
         nir_scalar_resolved(alu->src[idx].src.ssa,
                             alu->src[idx].swizzle[s.comp]),
         cond_defs, m, mask, sym_defs, n_sym);
   }
   return -1;
}

/* Test 23: Exhaustive semantic verification of self-anchored coordinate
 * selection across all 2^m - 1 active lane masks for m = 2, 3, 4 in both
 * then-arm and else-arm (inverted polarity) configurations. */
static void
test_semantic_self_anchor_coord_selection(unsigned m, bool body_in_else)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_sem_select");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *cx[4];
   nir_def *raw_conds[4];
   nir_def *any_c = nir_imm_false(&b);
   for (unsigned i = 0; i < m; ++i) {
      cx[i] = nir_iadd_imm(&b, x, (int)(i + 1));
      /* When body_in_else is true, raw_conds[i] is true iff step i is SKIPPED;
       * active predicate is !raw_conds[i]. */
      raw_conds[i] =
         body_in_else ? nir_ieq_imm(&b, cx[i], 0) : nir_ine_imm(&b, cx[i], 0);
      nir_def *act = body_in_else ? nir_inot(&b, raw_conds[i]) : raw_conds[i];
      any_c = nir_ior(&b, any_c, act);
   }

   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_if *outer = nir_push_if(&b, any_c);

   nir_tex_instr *step_tex[4] = {NULL};
   nir_def *acc = zero_f;
   for (unsigned i = 0; i < m; ++i) {
      nir_if *nif = nir_push_if(&b, raw_conds[i]);
      nir_block *tb = NULL, *eb = NULL;
      nir_def *vt = acc, *ve = acc;
      if (!body_in_else) {
         nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx[i], y, zero), h);
         step_tex[i] = nir_instr_as_tex(nir_def_instr(t));
         vt = nir_fadd(&b, acc, nir_channel(&b, t, 0));
         tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         eb = nir_cursor_current_block(b.cursor);
      } else {
         tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx[i], y, zero), h);
         step_tex[i] = nir_instr_as_tex(nir_def_instr(t));
         ve = nir_fadd(&b, acc, nir_channel(&b, t, 0));
         eb = nir_cursor_current_block(b.cursor);
      }
      nir_pop_if(&b, nif);
      acc = &add_scalar_if_phi(b.shader, tb, vt, eb, ve, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *res = &add_scalar_if_phi(b.shader, otb, acc, oeb, zero_f, &b)->def;
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before sem select");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after sem select");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == m);
   CHECK(count_undef_phi_srcs(b.shader) == 0);

   /* Exhaustively evaluate every active lane mask in [1 .. (1 << m) - 1]. */
   const uint32_t all_bits = (1u << m) - 1u;
   for (uint32_t active_mask = 1u; active_mask <= all_bits; ++active_mask) {
      /* raw_mask encodes raw_conds[i]: inverted when body_in_else. */
      uint32_t raw_mask = body_in_else ? (active_mask ^ all_bits) : active_mask;
      for (unsigned j = 0; j < m; ++j) {
         int b1_idx = nir_tex_instr_src_index(step_tex[j], nir_tex_src_backend1);
         CHECK(b1_idx >= 0);
         nir_scalar sx =
            nir_scalar_resolved(step_tex[j]->src[b1_idx].src.ssa, 0);
         int picked =
            eval_scalar_select_dag(sx, raw_conds, m, raw_mask, cx, m);
         CHECK(picked >= 0 && picked < (int)m);
         if ((active_mask >> j) & 1u) {
            /* Active lane j must fetch its exact own coordinate cx[j]. */
            CHECK(picked == (int)j);
         } else {
            /* Inactive lane j must fall back to some active step's coord. */
            CHECK(((active_mask >> picked) & 1u) != 0);
         }
      }
   }

   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

enum r1_lod_mode {
   R1_MIXED_LOD_STEP1_DIFFERS,
   R1_MIXED_LOD_ANCHOR_DIFFERS,
   R1_SAME_LOD_SHARED_ALLOWED,
};

/* Test 24 (R1 regression): Mixed-LOD unmapped source check in
 * anchored_tex_can_share_self_group(). Both mixed-LOD directions must refuse
 * cross-group coordinate sharing so no unproven (coord_r, lod_j) tuple is
 * ever issued, while same-LOD pairs still share coords cleanly. */
static void
test_r1_mixed_lod_share_self_group(enum r1_lod_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_r1_mixed_lod");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_depth = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *lod2 = nir_imm_int(&b, 2);

   nir_def *anch_lod = (mode == R1_MIXED_LOD_ANCHOR_DIFFERS) ? zero : lod2;
   nir_def *anch = emit_txf2d_ex(&b, nir_vec3(&b, x, y, zero), h_depth,
                                 anch_lod, NULL, GLSL_SAMPLER_DIM_2D, false,
                                 false, 0);
   nir_def *acc = nir_channel(&b, anch, 0);

   nir_def *cx[2] = {nir_iadd_imm(&b, x, 1), nir_iadd_imm(&b, x, 2)};
   nir_def *cond[2] = {nir_ine_imm(&b, cx[0], 0), nir_ine_imm(&b, cx[1], 0)};
   nir_if *outer = nir_push_if(&b, nir_ior(&b, cond[0], cond[1]));

   nir_tex_instr *depth_tex[2] = {NULL, NULL};
   nir_def *cur = acc;
   for (unsigned i = 0; i < 2; ++i) {
      nir_if *nif = nir_push_if(&b, cond[i]);
      nir_def *coord = nir_vec3(&b, cx[i], y, zero);
      nir_def *d_lod;
      if (mode == R1_MIXED_LOD_STEP1_DIFFERS)
         d_lod = (i == 0) ? lod2 : zero;
      else
         d_lod = lod2;
      nir_def *dt = emit_txf2d_ex(&b, coord, h_depth, d_lod, NULL,
                                  GLSL_SAMPLER_DIM_2D, false, false, 0);
      depth_tex[i] = nir_instr_as_tex(nir_def_instr(dt));

      nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *at = emit_txf2d_ex(&b, coord, h_ao, zero, NULL,
                                  GLSL_SAMPLER_DIM_2D, false, false, 0);
      nir_def *next =
         nir_fadd(&b, cur,
                  nir_fadd(&b, nir_channel(&b, dt, 0), nir_channel(&b, at, 0)));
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

   nir_validate_shader(b.shader, "before r1 mixed lod");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after r1 mixed lod");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 4);

   /* Evaluate depth_tex[0]'s (coord.x, lod) under mask (!c0 && c1) = 0b10. */
   nir_def *coord_syms[3] = {x, cx[0], cx[1]};
   nir_def *lod_syms[2] = {zero, lod2};
   int b1_idx = nir_tex_instr_src_index(depth_tex[0], nir_tex_src_backend1);
   int lod_idx = nir_tex_instr_src_index(depth_tex[0], nir_tex_src_lod);
   CHECK(b1_idx >= 0 && lod_idx >= 0);

   int picked_x = eval_scalar_select_dag(
      nir_scalar_resolved(depth_tex[0]->src[b1_idx].src.ssa, 0), cond, 2, 0x2u,
      coord_syms, 3);
   int picked_lod = eval_scalar_select_dag(
      nir_scalar_resolved(depth_tex[0]->src[lod_idx].src.ssa, 0), cond, 2, 0x2u,
      lod_syms, 2);

   if (mode == R1_MIXED_LOD_STEP1_DIFFERS) {
      /* Must NOT pick unproven (cx[1], lod=2); must fall back to anchor (x, 2). */
      CHECK(picked_x == 0);
      CHECK(picked_lod == 1);
   } else if (mode == R1_MIXED_LOD_ANCHOR_DIFFERS) {
      /* Must fall back to anchor (x, lod=0), never unproven (cx[1], lod=0). */
      CHECK(picked_x == 0);
      CHECK(picked_lod == 0);
   } else {
      /* Same-LOD control: shares AO's self_safe coord -> (cx[1], lod=2). */
      CHECK(picked_x == 2);
      CHECK(picked_lod == 1);
      CHECK(max_bcsels_in_multi_tex_block(b.shader) <= 2);
   }

   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

enum r2_tail_kind {
   R2_TIGHT_TRAILING_UNANCHORED,
   R2_FLAT_TRAILING_MIXED_2TXF,
   R2_TIGHT_TRAILING_DATA_DEP,
};

/* Test 25 (R2 regression): A trailing incompatible step (unanchored, mixed
 * 2-txf, or data-dependent) must NOT shrink a preceding 4-txf anchored burst
 * down to 3 + 1 + 1. */
static void
test_r2_trailing_incompatible_preserves_4tap_burst(enum r2_tail_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_r2_tail");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_a = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h_b = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anch_a = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_a);
   nir_def *acc = nir_channel(&b, anch_a, 0);

   nir_def *cond[5];
   nir_def *any_c = nir_imm_false(&b);
   for (unsigned i = 0; i < 5; ++i) {
      cond[i] = nir_ine_imm(&b, nir_iadd_imm(&b, x, (int)(i + 1)), 0);
      any_c = nir_ior(&b, any_c, cond[i]);
   }

   nir_if *outer = NULL;
   if (kind != R2_FLAT_TRAILING_MIXED_2TXF)
      outer = nir_push_if(&b, any_c);

   nir_def *cur = acc;
   for (unsigned i = 0; i < 5; ++i) {
      nir_if *nif = nir_push_if(&b, cond[i]);
      nir_def *cx = (i == 4 && kind == R2_TIGHT_TRAILING_DATA_DEP)
                       ? nir_f2i32(&b, cur)
                       : nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *coord = nir_vec3(&b, cx, y, zero);
      nir_def *next = cur;
      if (i < 4 || kind == R2_TIGHT_TRAILING_DATA_DEP) {
         nir_def *t = emit_txf2d(&b, coord, h_a);
         next = nir_fadd(&b, cur, nir_fexp2(&b, nir_channel(&b, t, 0)));
      } else if (kind == R2_TIGHT_TRAILING_UNANCHORED) {
         nir_def *t = emit_txf2d(&b, coord, h_b);
         next = nir_fadd(&b, cur, nir_fexp2(&b, nir_channel(&b, t, 0)));
      } else {
         nir_def *ta = emit_txf2d(&b, coord, h_a);
         nir_def *tb = emit_txf2d(&b, coord, h_b);
         next = nir_fadd(&b, cur,
                         nir_fadd(&b, nir_channel(&b, ta, 0),
                                  nir_channel(&b, tb, 0)));
      }
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   if (outer) {
      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);
      cur = &add_scalar_if_phi(b.shader, otb, cur, oeb, acc, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before r2 tail");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after r2 tail");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 4);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

/* Test 26 (R3 regression): Per-chunk flattening — tiny anchored A steps
 * followed by tiny unanchored B steps inside a tight outer guard must still
 * flatten A (4 inline, or 8 as 4 inline + 4 guarded-flattened) while batching
 * B in its own self-anchored guard_if with zero undef phis. */
static void
test_r3_per_chunk_flattening(unsigned n_anch_a, unsigned n_self_b)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_r3_flatten");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_a = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h_b = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anch_a = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_a);
   nir_def *acc = nir_channel(&b, anch_a, 0);

   const unsigned total = n_anch_a + n_self_b;
   nir_def *cond[12];
   nir_def *any_c = nir_imm_false(&b);
   for (unsigned i = 0; i < total; ++i) {
      cond[i] = nir_ine_imm(&b, nir_iadd_imm(&b, x, (int)(i + 1)), 0);
      any_c = nir_ior(&b, any_c, cond[i]);
   }

   nir_if *outer = nir_push_if(&b, any_c);
   nir_def *cur = acc;
   for (unsigned i = 0; i < total; ++i) {
      nir_if *nif = nir_push_if(&b, cond[i]);
      nir_def *cx = nir_iadd_imm(&b, x, (int)(i + 1));
      nir_def *t =
         emit_txf2d(&b, nir_vec3(&b, cx, y, zero), i < n_anch_a ? h_a : h_b);
      nir_def *next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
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

   cleanup_test_nir(b.shader);
   nir_validate_shader(b.shader, "before r3 flatten");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after r3 flatten");

   CHECK(progress);
   CHECK(count_tex_in_shader(b.shader) == 1u + total);
   CHECK(max_tex_in_any_block(b.shader) == 4);
   CHECK(count_single_tex_blocks_in_cf_list(&outer->then_list) == 0);
   /* A (4 -> 0 ifs; 8 -> 1 sub_if) + B (1 guard_if + n_self_b inner ifs). */
   unsigned expected_ifs = (n_anch_a > 4 ? 1u : 0u) + 1u + n_self_b;
   CHECK(count_ifs_in_cf_list(&outer->then_list) == expected_ifs);
   CHECK(count_undef_phi_srcs(b.shader) == 0);
   CHECK(all_phis_are_scalar(b.shader));
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

/* Test 27 (R4 pairwise mutex): `A, mode == 0, mode == 1, mode == 2` must stop
 * before `mode == 1` (batching only `[A, mode == 0]`) instead of over-fetching
 * all 4 steps. */
static void
test_mutex_mixed_prefix_stops_batch(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_mutex_prefix");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *cur = nir_channel(&b, anchor, 0);

   nir_def *conds[4] = {
      nir_ine_imm(&b, y, 0),
      nir_ieq_imm(&b, x, 0),
      nir_ieq_imm(&b, x, 1),
      nir_ieq_imm(&b, x, 2),
   };

   for (unsigned i = 0; i < 4; ++i) {
      nir_if *nif = nir_push_if(&b, conds[i]);
      nir_def *t = emit_txf2d(
         &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
      nir_def *next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
   }

   nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before mutex prefix");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after mutex prefix");

   CHECK(progress);
   CHECK(max_tex_in_any_block(b.shader) == 2);
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

/* Test 28 (REAL-5 regression): Surviving hoist_order defs (computed inside
 * step body, feeding both hoisted txf coord and post-txf body ALU) must be
 * counted against the high-register pressure budget. */
static void
test_real5_surviving_hoist_order_pressure(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_real5_hoist_press");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *anchor = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
   nir_def *a0 = nir_channel(&b, anchor, 0);

   /* Pin 56 32-bit values (112 halves > 104 top-occupancy floor). */
   nir_def *pinned[56];
   for (unsigned i = 0; i < 56; ++i)
      pinned[i] = nir_iadd_imm(&b, x, (int)(i + 100));

   nir_def *cond[2] = {
      nir_ine_imm(&b, nir_iadd_imm(&b, x, 1), 0),
      nir_ine_imm(&b, nir_iadd_imm(&b, x, 2), 0),
   };
   nir_if *outer = nir_push_if(&b, nir_ior(&b, cond[0], cond[1]));
   nir_def *cur = a0;

   for (unsigned i = 0; i < 2; ++i) {
      nir_if *nif = nir_push_if(&b, cond[i]);
      /* 4 body-computed 32-bit values (8 halves/step = 16 halves across both
       * steps) that feed both the txf coord and post-txf ALU, so all 8 land
       * in hoist_order and survive past the hoisted txfs (+ 4 tex halves = 20
       * > 16 slack). */
      nir_def *p0 = nir_iadd_imm(&b, x, (int)(i * 10 + 1));
      nir_def *p1 = nir_iadd_imm(&b, y, (int)(i * 10 + 2));
      nir_def *p2 = nir_iadd(&b, p0, p1);
      nir_def *p3 = nir_ixor(&b, p0, p1);
      nir_def *cx = nir_iadd(&b, p2, p3);
      nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx, y, zero), h);
      nir_def *post = nir_iadd(&b, nir_iadd(&b, p0, p1), nir_iadd(&b, p2, p3));
      nir_def *next =
         nir_fadd(&b, cur,
                  nir_fadd(&b, nir_channel(&b, t, 0), nir_u2f32(&b, post)));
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

   nir_def *m = &add_scalar_if_phi(b.shader, otb, cur, oeb, a0, &b)->def;
   nir_def *sum_i = zero;
   for (unsigned i = 0; i < 56; ++i)
      sum_i = nir_iadd(&b, sum_i, pinned[i]);
   nir_store_agx(&b, nir_fadd(&b, m, nir_u2f32(&b, sum_i)), base, zero,
                 .format = PIPE_FORMAT_R32_FLOAT);

   cleanup_test_nir(b.shader);
   nir_validate_shader(b.shader, "before real5");
   bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
   nir_validate_shader(b.shader, "after real5");

   CHECK(!progress);
   ralloc_free(b.shader);
}

/* Test 29: Non-wrapped self-anchor fallback with common SFU scalar phis
 * (when chunk_collect_wrap_phis fails due to non-empty other_blk), plus
 * self-anchored chain inside a nir_loop with loop-back escaping phis. */
static void
test_non_wrapped_self_anchor_sfu_and_loop_chain(void)
{
   /* Part (a): non-empty other_blk forces non-wrapped self-anchor + SFU phi. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_nonwrap_sfu");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *xf = nir_u2f32(&b, x);

      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_def *c0 = nir_ine_imm(&b, x, 0);
      nir_def *c1 = nir_ine_imm(&b, y, 0);
      nir_if *outer = nir_push_if(&b, nir_ior(&b, c0, c1));

      nir_def *acc = zero_f;
      for (unsigned i = 0; i < 2; ++i) {
         nir_if *nif = nir_push_if(&b, i == 0 ? c0 : c1);
         nir_def *t = emit_txf2d(
            &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
         nir_def *inv = nir_frcp(&b, xf);
         nir_def *vt = nir_ffma(&b, nir_channel(&b, t, 0), inv, acc);
         nir_block *tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         /* Non-empty pure else arm causes chunk_collect_wrap_phis to fail. */
         nir_def *ve =
            (i == 0) ? nir_fadd_imm(&b, acc, 0.5f) : acc;
         nir_block *eb = nir_cursor_current_block(b.cursor);
         nir_pop_if(&b, nif);
         acc = &add_scalar_if_phi(b.shader, tb, vt, eb, ve, &b)->def;
      }

      nir_block *otb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, outer);
      nir_block *oeb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, outer);

      nir_def *res =
         &add_scalar_if_phi(b.shader, otb, acc, oeb, zero_f, &b)->def;
      nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

      nir_validate_shader(b.shader, "before nonwrap sfu");
      bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
      nir_validate_shader(b.shader, "after nonwrap sfu");

      CHECK(progress);
      CHECK(max_tex_in_any_block(b.shader) == 2);
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 1);
      CHECK(all_phis_are_scalar(b.shader));
      CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Part (b): self-anchored chain inside a nir_loop with loop-back phi. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_loop_chain");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);

      nir_block *pre_blk = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr_blk = nir_loop_first_block(loop);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr_add_src(i_phi, pre_blk, zero);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre_blk, zero_f);

      nir_def *c0 = nir_ine_imm(&b, nir_iadd(&b, x, &i_phi->def), 0);
      nir_def *c1 = nir_ine_imm(&b, nir_iadd(&b, y, &i_phi->def), 0);
      nir_if *outer = nir_push_if(&b, nir_ior(&b, c0, c1));

      nir_def *cur = &acc_phi->def;
      for (unsigned k = 0; k < 2; ++k) {
         nir_if *nif = nir_push_if(&b, k == 0 ? c0 : c1);
         nir_def *cx = nir_iadd_imm(&b, nir_iadd(&b, x, &i_phi->def), (int)k);
         nir_def *t = emit_txf2d(&b, nir_vec3(&b, cx, y, zero), h);
         nir_def *next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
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

      nir_def *loop_acc =
         &add_scalar_if_phi(b.shader, otb, cur, oeb, &acc_phi->def, &b)->def;
      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

      nir_if *brk_if = nir_push_if(&b, nir_ige_imm(&b, i_next, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, brk_if);

      nir_block *latch_blk = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(i_phi, latch_blk, i_next);
      nir_phi_instr_add_src(acc_phi, latch_blk, loop_acc);
      nir_instr_insert(nir_before_block(hdr_blk), &i_phi->instr);
      nir_instr_insert(nir_before_block(hdr_blk), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_agx(&b, loop_acc, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

      nir_validate_shader(b.shader, "before loop chain");
      bool progress = agx_nir_opt_batch_guarded_txf(b.shader, true);
      nir_validate_shader(b.shader, "after loop chain");

      CHECK(progress);
      CHECK(max_tex_in_any_block(b.shader) == 2);
      CHECK(count_undef_phi_srcs(b.shader) == 0);
      CHECK(all_phis_are_scalar(b.shader));
      CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
      ralloc_free(b.shader);
   }
}

/* Test 30 (Adversarial contrasting workload — one-hot unprovable bitmask):
 * 4-step x 2-txf self-anchored tight-outer-guarded chain with non-provably-
 * exclusive `(flags & (1 << i)) != 0` guards compiled e2e on M4 Max (G17P),
 * verifying zero spills and full 1024-thread occupancy (no occupancy cliff). */
static void
test_adversarial_one_hot_bitmask_g17p_e2e(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_onehot_g17p");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.flrp_lowered = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_d = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *flags = nir_ixor(&b, x, y);

   nir_def *cond[4];
   nir_def *any_c = nir_imm_false(&b);
   for (unsigned i = 0; i < 4; ++i) {
      cond[i] = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1 << i), 0);
      any_c = nir_ior(&b, any_c, cond[i]);
   }

   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_if *outer = nir_push_if(&b, any_c);
   nir_def *acc = zero_f;
   for (unsigned i = 0; i < 4; ++i) {
      nir_if *nif = nir_push_if(&b, cond[i]);
      nir_def *coord = nir_vec2(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y);
      nir_def *td = emit_txf2d(&b, coord, h_d);
      nir_def *h_ao = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *ta = emit_txf2d(&b, coord, h_ao);
      nir_def *next =
         nir_fadd(&b, acc,
                  nir_fadd(&b, nir_channel(&b, td, 0), nir_channel(&b, ta, 0)));
      nir_block *tb = nir_cursor_current_block(b.cursor);
      nir_push_else(&b, nif);
      nir_block *eb = nir_cursor_current_block(b.cursor);
      nir_pop_if(&b, nif);
      acc = &add_scalar_if_phi(b.shader, tb, next, eb, acc, &b)->def;
   }

   nir_block *otb = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);
   nir_block *oeb = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_def *res = &add_scalar_if_phi(b.shader, otb, acc, oeb, zero_f, &b)->def;
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_UINT);
   cleanup_test_nir(b.shader);

   struct agx_shader_key key = {0};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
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
   CHECK(part.info.nr_gprs <= 104);
   free(part.binary);
   ralloc_free(b.shader);
}

/* Test 31 (AGX2 gating): With allow_multi_self = false (AGX2 / G13G, G14G),
 * 2-txf self-anchored chains must be refused (avoiding AGX2 ALU/GPR
 * regressions) while 1-txf anchored chains continue to batch cleanly. */
static void
test_agx2_gates_multi_txf_and_self_anchor(void)
{
   /* Part (a): 2-txf self-anchored chain refused when allow_multi_self=false. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_agx2_gate_refuse");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h_d = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anch = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h_d);
      nir_def *acc = nir_channel(&b, anch, 0);
      nir_def *c0 = nir_ine_imm(&b, x, 0);
      nir_def *c1 = nir_ine_imm(&b, y, 0);
      nir_if *outer = nir_push_if(&b, nir_ior(&b, c0, c1));

      nir_def *cur = acc;
      for (unsigned i = 0; i < 2; ++i) {
         nir_if *nif = nir_push_if(&b, i == 0 ? c0 : c1);
         nir_def *coord = nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero);
         nir_def *td = emit_txf2d(&b, coord, h_d);
         nir_def *h_ao = nir_load_preamble(&b, 1, 32, .base = 6);
         nir_def *ta = emit_txf2d(&b, coord, h_ao);
         nir_def *next =
            nir_fadd(&b, cur,
                     nir_fadd(&b, nir_channel(&b, td, 0),
                              nir_channel(&b, ta, 0)));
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

      nir_validate_shader(b.shader, "before agx2 gate refuse");
      CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, false));
      nir_validate_shader(b.shader, "after agx2 gate refuse");
      ralloc_free(b.shader);
   }

   /* Part (b): 1-txf anchored chain still batches when allow_multi_self=false. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_agx2_gate_allow1");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anch = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
      nir_def *acc = nir_channel(&b, anch, 0);
      nir_def *c0 = nir_ine_imm(&b, x, 0);
      nir_def *c1 = nir_ine_imm(&b, y, 0);
      nir_if *outer = nir_push_if(&b, nir_ior(&b, c0, c1));

      nir_def *cur = acc;
      for (unsigned i = 0; i < 2; ++i) {
         nir_if *nif = nir_push_if(&b, i == 0 ? c0 : c1);
         nir_def *t = emit_txf2d(
            &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
         nir_def *next = nir_fadd(&b, cur, nir_channel(&b, t, 0));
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

      nir_validate_shader(b.shader, "before agx2 gate allow1");
      CHECK(agx_nir_opt_batch_guarded_txf(b.shader, false));
      nir_validate_shader(b.shader, "after agx2 gate allow1");
      CHECK(max_tex_in_any_block(b.shader) == 2);
      CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, false));
      ralloc_free(b.shader);
   }

   /* Part (c): flat (no outer guard) 1-txf anchored chain with
    * allow_multi_self=false exercises step wrapping in AGX2 mode (zero undef
    * phi srcs, scalar phis, idempotent) and leaves common SFUs unhoisted. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "batch_txf_agx2_flat_wrap");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_def *anch = emit_txf2d(&b, nir_vec3(&b, x, y, zero), h);
      nir_def *a0 = nir_channel(&b, anch, 0);
      nir_def *cur = a0;
      for (unsigned i = 0; i < 2; ++i) {
         nir_def *cond = nir_ine_imm(&b, nir_iadd_imm(&b, x, (int)(i + 1)), 0);
         nir_if *nif = nir_push_if(&b, cond);
         nir_def *t = emit_txf2d(
            &b, nir_vec3(&b, nir_iadd_imm(&b, x, (int)(i + 1)), y, zero), h);
         nir_def *inv = nir_frcp(&b, a0);
         nir_def *next = nir_ffma(&b, nir_channel(&b, t, 0), inv, cur);
         nir_block *tb = nir_cursor_current_block(b.cursor);
         nir_push_else(&b, nif);
         nir_block *eb = nir_cursor_current_block(b.cursor);
         nir_pop_if(&b, nif);
         cur = &add_scalar_if_phi(b.shader, tb, next, eb, cur, &b)->def;
      }

      nir_store_agx(&b, cur, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

      nir_validate_shader(b.shader, "before agx2 flat wrap");
      CHECK(agx_nir_opt_batch_guarded_txf(b.shader, false));
      nir_validate_shader(b.shader, "after agx2 flat wrap");
      CHECK(max_tex_in_any_block(b.shader) == 2);
      CHECK(count_undef_phi_srcs(b.shader) == 0);
      CHECK(count_alu_op_in_shader(b.shader, nir_op_frcp) == 2);
      CHECK(all_phis_are_scalar(b.shader));
      CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, false));
      ralloc_free(b.shader);
   }
}

enum uniform_chain_case {
   UNIFORM_INTERLEAVED,
   UNIFORM_CROSS_USE,
   UNIFORM_ESCAPE,
   UNIFORM_DIVERGENT_MIDDLE,
   UNIFORM_FENCE,
   UNIFORM_STORE,
};

static void
test_uniform_chain(enum uniform_chain_case kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "interleaved_txf");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *enable[2], *init[2], *acc[2];
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 2; ++i) {
      enable[i] =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6 + 2 * i), 0);
      init[i] = acc[i] = nir_imm_float(&b, i + 1);
   }

   if (kind == UNIFORM_DIVERGENT_MIDDLE)
      enable[1] = nir_ine_imm(&b, x, 0);

   const bool fuse = kind == UNIFORM_INTERLEAVED;
   nir_def *terms[18], *first = NULL;
   const unsigned n = fuse ? ARRAY_SIZE(terms) : 3;
   for (unsigned i = 0; i < n; ++i) {
      unsigned k = i % 2;
      if (i == 1 && kind == UNIFORM_FENCE)
         nir_fence_pbe_to_tex_agx(&b);

      nir_if *nif = nir_push_if(&b, enable[k]);
      nir_def *coord = nir_vec3(&b, x, nir_imm_int(&b, i), zero);
      nir_def *sample = nir_channel(&b, emit_txf2d(&b, coord, h), 0);
      if (i == 1 && kind == UNIFORM_STORE)
         nir_store_agx(&b, sample, base, zero, .format = PIPE_FORMAT_R32_FLOAT);
      nir_def *prev = (i == 1 && kind == UNIFORM_CROSS_USE) ? acc[0] : acc[k];
      terms[i] = nir_fadd(&b, prev, sample);
      nir_pop_if(&b, nif);
      acc[k] = nir_if_phi(&b, terms[i], acc[k]);
      if (i == 0)
         first = acc[k];
   }
   nir_def *sum = nir_fadd(&b, acc[0], acc[1]);
   if (kind == UNIFORM_ESCAPE)
      sum = nir_fadd(&b, first, sum);
   nir_store_agx(&b, sum, base, zero, .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before interleaved txf");
   CHECK(agx_nir_opt_batch_guarded_txf(b.shader, true) == fuse);
   nir_validate_shader(b.shader, "after interleaved txf");
   nir_validate_ssa_dominance(b.shader, "after interleaved txf");
   CHECK(count_tex_in_shader(b.shader) == n);
   CHECK(count_ifs_in_cf_list(&nir_shader_get_entrypoint(b.shader)->body) ==
         (fuse ? 2 : n));
   CHECK(max_tex_in_any_block(b.shader) == (fuse ? n / 2 : 1));
   if (fuse) {
      for (unsigned i = 0; i < n; ++i) {
         nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(terms[i]));
         CHECK(add->src[0].src.ssa == (i < 2 ? init[i] : terms[i - 2]));
         nir_if *guard = nir_cf_node_as_if(add->instr.block->cf_node.parent);
         CHECK(guard->condition.ssa == enable[i % 2]);
         if (i >= n - 2) {
            nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(acc[i % 2]));
            CHECK(
               nir_phi_get_src_from_block(phi, nir_if_first_else_block(guard))
                  ->src.ssa == init[i % 2]);
         }
      }
   }
   CHECK(!agx_nir_opt_batch_guarded_txf(b.shader, true));
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_uniform_chain(UNIFORM_INTERLEAVED);
   test_uniform_chain(UNIFORM_CROSS_USE);
   test_uniform_chain(UNIFORM_ESCAPE);
   test_uniform_chain(UNIFORM_DIVERGENT_MIDDLE);
   test_uniform_chain(UNIFORM_FENCE);
   test_uniform_chain(UNIFORM_STORE);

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

   test_multi_txf_per_if_self_anchor_and_common_sfu();
   test_self_anchor_2step_tight_outer_no_external_anchor();
   test_self_anchor_negative_case(SELF_NEG_PREAMBLE_CLASS_MISMATCH);
   test_self_anchor_negative_case(SELF_NEG_PARTIAL_STEP_UNPROVEN_OOB);
   test_self_anchor_negative_case(SELF_NEG_FLAT_NO_OUTER_GUARD);
   test_self_anchor_negative_case(SELF_NEG_DIVERGENT_DESC);
   test_self_anchor_negative_case(SELF_NEG_DUP_UNANCHORED_IN_SAME_IF);
   test_mutual_exclusion_case(MUTEX_C_VS_NOT_C);
   test_mutual_exclusion_case(MUTEX_IEQ_DISTINCT);
   test_mutual_exclusion_case(MUTEX_FLT_VS_FGE);
   test_mutual_exclusion_case(MUTEX_FLT_SWAPPED);
   test_mutual_exclusion_case(MUTEX_INVERTED_INE_ELSE);
   test_mutual_exclusion_case(MUTEX_ALLOW_VEC_DIFF_COMP);
   test_mutual_exclusion_case(MUTEX_ALLOW_FEQ_POS_NEG_ZERO);
   test_mutual_exclusion_case(MUTEX_SWIZZLED_VEC_SAME_COMP);
   test_mutual_exclusion_case(MUTEX_SWIZZLED_VEC_DIFF_COMP);
   test_mutual_exclusion_case(MUTEX_RANGE_FLT_FGE_GAP);
   test_mutual_exclusion_case(MUTEX_RANGE_ILT_SWAPPED_GAP);
   test_mutual_exclusion_case(MUTEX_ALLOW_RANGE_OVERLAP);
   test_mutual_exclusion_case(MUTEX_MIXED_POLARITY_NAN_SAFE);
   test_mutual_exclusion_case(MUTEX_ALLOW_BOTH_ELSE_NAN);
   test_mutual_exclusion_case(MUTEX_VAR_FLT_VS_FGE);
   test_mutual_exclusion_case(MUTEX_VAR_FLT_SWAPPED);
   test_mutual_exclusion_case(MUTEX_B1_IEQ_SAFE_NO_UB);
   test_mutual_exclusion_case(MUTEX_ALLOW_B1_INE_SAME);
   test_mutual_exclusion_case(MUTEX_ALLOW_B1_IAND_NO_UB);
   test_common_sfu_safety_case(SFU_FP_CTRL_MISMATCH);
   test_common_sfu_safety_case(SFU_PARTIAL_NO_SPECULATE);
   test_common_sfu_safety_case(SFU_FEEDS_HOISTED_COORD);
   test_common_sfu_safety_case(SFU_NON_DOM_SOURCE);
   test_common_sfu_safety_case(SFU_TRAPPING_IDIV_NOT_HOISTED);
   test_adversarial_high_pressure_multi_txf_and_sfu_cap();
   test_e2e_compile_multi_txf_gtao_all_chips();
   test_semantic_self_anchor_coord_selection(2, false);
   test_semantic_self_anchor_coord_selection(3, false);
   test_semantic_self_anchor_coord_selection(4, false);
   test_semantic_self_anchor_coord_selection(2, true);
   test_semantic_self_anchor_coord_selection(3, true);
   test_semantic_self_anchor_coord_selection(4, true);
   test_r1_mixed_lod_share_self_group(R1_MIXED_LOD_STEP1_DIFFERS);
   test_r1_mixed_lod_share_self_group(R1_MIXED_LOD_ANCHOR_DIFFERS);
   test_r1_mixed_lod_share_self_group(R1_SAME_LOD_SHARED_ALLOWED);
   test_r2_trailing_incompatible_preserves_4tap_burst(R2_TIGHT_TRAILING_UNANCHORED);
   test_r2_trailing_incompatible_preserves_4tap_burst(R2_FLAT_TRAILING_MIXED_2TXF);
   test_r2_trailing_incompatible_preserves_4tap_burst(R2_TIGHT_TRAILING_DATA_DEP);
   test_r3_per_chunk_flattening(4, 4);
   test_r3_per_chunk_flattening(8, 2);
   test_mutex_mixed_prefix_stops_batch();
   test_real5_surviving_hoist_order_pressure();
   test_non_wrapped_self_anchor_sfu_and_loop_chain();
   test_adversarial_one_hot_bitmask_g17p_e2e();
   test_agx2_gates_multi_txf_and_self_anchor();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "test-batch-guarded-txf: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
