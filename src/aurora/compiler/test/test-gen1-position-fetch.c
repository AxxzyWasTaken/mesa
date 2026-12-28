/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify Gen1 native 64B BVH-leaf triangle vertex position decode across
 * unpaired leaves, all paired quad edge/rotation permutations, the null
 * leaf_va guard, and ray-query lowering (compact, candidate confirm/generate,
 * and multi-query fallback).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%d: %s\n", __LINE__, #x);                            \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct vec3_bits {
   uint32_t c[3];
};

static uint32_t
f32_bits(float v)
{
   uint32_t u;
   memcpy(&u, &v, sizeof(u));
   return u;
}

static struct vec3_bits
make_v(float x, float y, float z)
{
   return (struct vec3_bits){{f32_bits(x), f32_bits(y), f32_bits(z)}};
}

/* Pack a 64B Gen1 triangle leaf record matching agx3_leaf.comp:725-728. */
static void
pack_gen1_leaf(uint32_t leaf[16], const struct vec3_bits p[4], uint32_t prim0,
               uint32_t prim1)
{
   leaf[0] = 0x41u;
   leaf[1] = p[0].c[0];
   leaf[2] = p[1].c[0];
   leaf[3] = p[2].c[0];
   leaf[4] = p[3].c[0];
   leaf[5] = p[0].c[1];
   leaf[6] = p[1].c[1];
   leaf[7] = p[2].c[1];
   leaf[8] = p[3].c[1];
   leaf[9] = p[0].c[2];
   leaf[10] = p[1].c[2];
   leaf[11] = p[2].c[2];
   leaf[12] = p[3].c[2];
   leaf[13] = 0x1234u;
   leaf[14] = prim0;
   leaf[15] = prim1;
}

static void
eval_tri_vertex(const uint32_t leaf[16], uint64_t leaf_va, uint64_t leaf_tag,
                unsigned col, unsigned expected_reads,
                struct vec3_bits expected)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "gen1_leaf_tri_vertex");
   nir_def *pos = agx_nir_gen1_load_tri_vertex(
      &b, nir_imm_int64(&b, leaf_tag), col);
   nir_store_global(&b, pos, nir_imm_int64(&b, 0), .align_mul = 4,
                    .write_mask = 0x7);
   nir_validate_shader(b.shader, "gen1_load_tri_vertex");

   unsigned reads = 0;
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if ((i->intrinsic != nir_intrinsic_load_global &&
                 i->intrinsic != nir_intrinsic_load_global_constant) ||
                !nir_src_is_const(i->src[0]))
               continue;
            const uint64_t at = nir_src_as_uint(i->src[0]);
            CHECK(i->def.num_components == 1 && i->def.bit_size == 32);
            CHECK(leaf_va != 0);
            CHECK(at >= leaf_va && at + 4 <= leaf_va + 64 && (at & 3) == 0);
            const uint32_t value = leaf[(at - leaf_va) / 4];
            nir_builder f = nir_builder_at(nir_before_instr(instr));
            nir_def_rewrite_uses(&i->def, nir_imm_int(&f, value));
            nir_instr_remove(instr);
            ++reads;
            progress = true;
         }
      }
   } while (progress);

   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
         if (i->intrinsic == nir_intrinsic_store_global) {
            CHECK(store == NULL);
            store = i;
         }
      }
   }
   CHECK(store != NULL);
   CHECK(reads == expected_reads);
   CHECK(nir_src_is_const(store->src[0]));
   for (unsigned c = 0; c < 3; ++c)
      CHECK((uint32_t)nir_src_comp_as_uint(store->src[0], c) == expected.c[c]);

   ralloc_free(b.shader);
}

/* Round-trip agx3_leaf.comp's arrange_pair() against agx_nir_gen1_load_tri_vertex()
 * for all 9 (ea, eb) shared-edge permutations, both triangles, and all 3 columns. */
static void
check_paired_leaves(void)
{
   const uint64_t leaf_va = 0x10009000040ull;
   const struct vec3_bits q[4] = {
      make_v(1.25f, -2.5f, 3.75f),
      make_v(-4.5f, 5.125f, -6.25f),
      make_v(7.75f, 8.5f, 9.0f),
      make_v(-10.125f, 11.25f, -12.5f),
   };

   for (unsigned ea = 0; ea < 3; ++ea) {
      for (unsigned eb = 0; eb < 3; ++eb) {
         /* Construct triangles a and b sharing edge ea of a with opposite
          * edge eb of b: a[ea] == b[(eb + 1) % 3], a[(ea + 1) % 3] == b[eb]. */
         struct vec3_bits a[3], b_tri[3];
         a[(ea + 2) % 3] = q[0];
         a[ea] = q[1];
         a[(ea + 1) % 3] = q[2];
         b_tri[eb] = q[2];
         b_tri[(eb + 1) % 3] = q[1];
         b_tri[(eb + 2) % 3] = q[3];

         /* Mirror agx3_leaf.comp:arrange_pair() verbatim. */
         struct vec3_bits p[4];
         p[0] = a[(ea + 2) % 3];
         p[1] = a[ea];
         p[2] = a[(ea + 1) % 3];
         p[3] = b_tri[(eb + 2) % 3];
         const uint32_t prim0 = 0x11111u | (((ea + 2) % 3) << 30);
         const uint32_t prim1 = 0x22222u | (eb << 30);

         uint32_t leaf[16];
         pack_gen1_leaf(leaf, p, prim0, prim1);

         for (unsigned col = 0; col < 3; ++col) {
            eval_tri_vertex(leaf, leaf_va, leaf_va, col, 4, a[col]);
            eval_tri_vertex(leaf, leaf_va, leaf_va | 1ull, col, 4, b_tri[col]);
         }
      }
   }

   /* Unpaired leaf: p[3] = p[2], rotation = 0. */
   const struct vec3_bits single[4] = {q[0], q[1], q[2], q[2]};
   uint32_t single_leaf[16];
   pack_gen1_leaf(single_leaf, single, 0x33333u, 0x33333u);
   for (unsigned col = 0; col < 3; ++col)
      eval_tri_vertex(single_leaf, leaf_va, leaf_va, col, 4, single[col]);

   /* Null leaf_va guard: zero global loads and zero vector for both tri_b bits. */
   const struct vec3_bits zero = {{0, 0, 0}};
   for (unsigned col = 0; col < 3; ++col) {
      eval_tri_vertex(single_leaf, 0, 0ull, col, 0, zero);
      eval_tri_vertex(single_leaf, 0, 1ull, col, 0, zero);
   }
}

static void
check_rq_lowering(bool compact, bool multi_query)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "gen1_position_fetch_rq");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_def *flags = nir_imm_int(&b, compact ? 0x101u : 0u);
   nir_def *mask = nir_imm_int(&b, 0xff);
   nir_def *origin = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *dir = nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f);
   nir_def *tmin = nir_imm_float(&b, 0.001f);
   nir_def *tmax = nir_imm_float(&b, 100.0f);

   nir_rq_initialize(&b, &qd->def, as, flags, mask, origin, tmin, dir, tmax);
   nir_def *cand_acc = nir_imm_zero(&b, 3, 32);
   nir_variable *cand_var = nir_local_variable_create(
      b.impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "cand_acc");
   nir_store_var(&b, cand_var, cand_acc, 0x7);

   nir_push_loop(&b);
   nir_def *more = nir_rq_proceed(&b, 1, &qd->def);
   nir_push_if(&b, nir_inot(&b, more));
   nir_jump(&b, nir_jump_break);
   nir_push_else(&b, NULL);
   if (!compact) {
      nir_def *ctype = nir_rq_load(&b, 1, 32, &qd->def, .committed = false,
         .ray_query_value = nir_ray_query_value_intersection_type);
      nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
      nir_def *cpos = nir_rq_load(&b, 3, 32, &qd->def, .committed = false,
         .column = 1,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions);
      nir_store_var(&b, cand_var, cpos, 0x7);
      nir_rq_confirm_intersection(&b, &qd->def);
      nir_push_else(&b, NULL);
      nir_rq_generate_intersection(&b, &qd->def, nir_imm_float(&b, 2.5f));
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);

   if (multi_query) {
      nir_variable *q2 = nir_local_variable_create(b.impl, glsl_uint_type(), "rq2");
      q2->data.ray_query = true;
      nir_deref_instr *q2d = nir_build_deref_var(&b, q2);
      nir_rq_initialize(&b, &q2d->def, as, nir_imm_int(&b, 0x101u), mask,
                        origin, tmin, dir, tmax);
      (void)nir_rq_proceed(&b, 1, &q2d->def);
      nir_def *p2 = nir_rq_load(&b, 3, 32, &q2d->def, .committed = true,
         .column = 0,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions);
      nir_store_global(&b, p2, nir_imm_int64(&b, 0x200000140ull),
                       .align_mul = 4, .write_mask = 0x7);
   }

   nir_def *sum = nir_load_var(&b, cand_var);
   for (unsigned col = 0; col < 3; ++col) {
      nir_def *p = nir_rq_load(&b, 3, 32, &qd->def, .committed = true,
         .column = col,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions);
      sum = nir_fadd(&b, sum, p);
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000100ull),
                    .align_mul = 4, .write_mask = 0x7);
   nir_validate_shader(b.shader, "gen1_position_fetch_rq_before");

   if (compact && !multi_query)
      CHECK(agx3b_nir_ray_query_can_use_compact_scs(b.shader, true));

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 124,
      .bvh_uniform = 96,
      .status_uniform = 130,
      .candidates = !compact,
      .launch_header = 0x110000,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .position_fetch = true,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   nir_validate_shader(b.shader, "gen1_position_fetch_rq_after");

   unsigned load_leaf_1024 = 0, store_leaf_1024 = 0, load_inst_2432 = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 64) {
                  for (unsigned c = 0; c < lc->def.num_components; ++c)
                     CHECK(lc->value[c].u64 != 0x10040000000ull);
               }
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
               if (nir_intrinsic_base(intr) == 1024) {
                  CHECK(intr->def.num_components == 2);
                  CHECK(nir_intrinsic_component(intr) == 3);
                  ++load_leaf_1024;
               } else if (nir_intrinsic_base(intr) == 2432) {
                  ++load_inst_2432;
               }
            } else if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                       nir_intrinsic_base(intr) == 1024) {
               ++store_leaf_1024;
            }
         }
      }
   }

   CHECK(load_leaf_1024 >= 1);
   CHECK(load_inst_2432 == 0);
   if (!compact && !multi_query) {
      /* Candidate confirm and procedural generate both update SCS 1024. */
      CHECK(store_leaf_1024 >= 2);
   }

   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_paired_leaves();
   check_rq_lowering(true, false);
   check_rq_lowering(false, false);
   check_rq_lowering(false, true);
   glsl_type_singleton_decref();
   puts("PASS: Gen1 native 64B BVH-leaf vertex decode and ray-query lowering");
}
