/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

static void
check(bool fragment, bool null)
{
   nir_builder b = nir_builder_init_simple_shader(
      fragment ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE, &agx_nir_options,
      "null AS must not touch native traversal context");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;
   nir_variable *q =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   q->data.ray_query = true;
   nir_def *deref = &nir_build_deref_var(&b, q)->def;
   nir_def *as = nir_load_preamble(&b, 1, 64, .base = 200);
   nir_rq_initialize(&b, deref, as, nir_imm_int(&b, 0), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 9));
   nir_def *more = nir_rq_proceed(&b, 1, deref);
   nir_push_if(&b, more);
   nir_rq_terminate(&b, deref);
   nir_pop_if(&b, NULL);
   nir_store_global(&b, nir_iadd_imm(&b, nir_b2i32(&b, more), 1),
                    nir_imm_int64(&b, 0x10008000000ull), .align_mul = 4);
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .instance_traversal = true,
      .candidates = true,
      .fragment_shader = fragment,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   if (null) {
      nir_builder fix = nir_builder_at(nir_before_instr(nir_def_instr(as)));
      nir_def_rewrite_uses(as, nir_imm_int64(&fix, 0));
   }
   bool progress;
   do {
      progress = nir_lower_vars_to_ssa(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   unsigned native = 0, scs = 0, stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
         native += i->intrinsic == nir_intrinsic_intersect_ray_gen1_agx;
         scs += i->intrinsic == nir_intrinsic_store_scs_agx;
         if (i->intrinsic == nir_intrinsic_store_global &&
             nir_src_is_const(i->src[1]) &&
             nir_src_as_uint(i->src[1]) == 0x10008000000ull) {
            ++stores;
            if (null)
               CHECK(nir_src_is_const(i->src[0]) &&
                     nir_src_as_uint(i->src[0]) == 1);
         }
      }
   }
   CHECK(stores == 1);
   CHECK(null ? native == 0 && scs == 0 : native > 0 && scs > 0);
   nir_validate_shader(b.shader, "null AS lowering");
   ralloc_free(b.shader);
}
static void
optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = nir_lower_alu_to_scalar(nir, NULL, NULL);
      progress |= nir_lower_vars_to_ssa(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_fp_math_ctrl(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_opt_cse(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
}

static unsigned
count_launches(nir_function_impl *impl)
{
   unsigned launches = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         launches += instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic ==
                        nir_intrinsic_intersect_ray_gen1_agx;
      }
   }
   return launches;
}

/* An empty structure has NaN root bounds, and one without a native slot has 0
 * for its slot. A launch must skip both. Optimize the lowered query first, then
 * make root bound `nan` (0 to 5, or none for 6) NaN and set the slot: the checks
 * have to be there still for the launch to go away. */
static void
check_as_header(unsigned nan, unsigned slot)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "empty AS bounds");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;
   nir_variable *q =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "query");
   q->data.ray_query = true;
   nir_def *deref = &nir_build_deref_var(&b, q)->def;
   nir_rq_initialize(&b, deref, nir_load_preamble(&b, 1, 64, .base = 200),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 9));
   nir_def *more = nir_rq_proceed(&b, 1, deref);
   nir_store_global(&b, nir_b2i32(&b, more), nir_imm_int64(&b, 0x10008000000ull),
                    .align_mul = 4);
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .instance_traversal = true,
      .candidates = true,
      .launch_header = 0x210000,
   };
   CHECK(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   optimize(b.shader);
   CHECK(count_launches(b.impl) == 1);

   /* The slot is the only scalar constant load. The bounds are the only vector
    * ones: lower.xyz, upper.x in the first and upper.yz in the second. */
   unsigned bound = 0, slots = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_global_constant)
            continue;
         nir_builder at = nir_builder_at(nir_before_instr(instr));
         if (load->def.num_components == 1) {
            nir_def_replace(&load->def, nir_imm_int(&at, slot));
            ++slots;
            continue;
         }
         CHECK(load->def.num_components == (bound ? 2 : 4));
         nir_const_value v[4];
         for (unsigned c = 0; c < load->def.num_components; ++c, ++bound)
            v[c] = nir_const_value_for_float(bound == nan ? NAN : bound, 32);
         nir_def_replace(&load->def,
                         nir_build_imm(&at, load->def.num_components, 32, v));
      }
   }
   CHECK(bound == 6 && slots == 1);
   optimize(b.shader);
   CHECK(count_launches(b.impl) == (nan == 6 && slot ? 1 : 0));
   nir_validate_shader(b.shader, "NaN bounds");
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check(false, false);
   check(false, true);
   check(true, false);
   check(true, true);
   for (unsigned nan = 0; nan <= 6; ++nan)
      check_as_header(nan, 1);
   check_as_header(6, 0);
   glsl_type_singleton_decref();
   puts("PASS: a NaN root bound or slot 0 skips the launch after optimization (8 controls)");
   puts(
      "PASS: null descriptors skip native context and traversal; application store remains 1 (4 controls)");
}
