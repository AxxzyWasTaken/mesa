/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

/* Counts read_invocation in the block that holds the shader's final store. */
static unsigned
read_invocations_in_store_block(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_block *store_block = NULL;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_global)
            store_block = block;
      }
   }
   EXPECT_NE(store_block, nullptr);
   if (!store_block)
      return 0;

   unsigned count = 0;
   nir_foreach_instr(instr, store_block) {
      count += instr->type == nir_instr_type_intrinsic &&
               nir_instr_as_intrinsic(instr)->intrinsic ==
                  nir_intrinsic_read_invocation;
   }
   return count;
}

/* nir_lower_subgroups lowers subgroup_partition_nv to a waterfall loop: each
 * subset of equal values takes a ballot inside the loop and leaves it with
 * that ballot. After the loop the ballot differs between subsets, so a shuffle
 * indexed by it must stay a per-invocation shuffle. A ballot taken in the
 * shuffle's own block is still subgroup-uniform there.
 */
TEST(ShuffleUniformIndex, BallotLeavingWaterfallLoopIsNotUniform)
{
   for (unsigned target = 0; target < 3; ++target) {
      SCOPED_TRACE(target);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "partition ballot shuffle");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *key = nir_umod_imm(&b, lane, 3);
      nir_def *data = nir_iadd_imm(&b, nir_imul_imm(&b, lane, 7), 1);

      nir_def *partition = NULL;
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *first = nir_read_first_invocation(&b, key);
         nir_push_if(&b, nir_ieq(&b, key, first));
         {
            partition = nir_ballot(&b, 1, 32, nir_imm_true(&b));
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);

      nir_def *active = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *top = nir_ufind_msb(&b, nir_iand(&b, active, partition));
      nir_def *per_subset = nir_shuffle(&b, data, top);
      nir_def *last_active = nir_shuffle(&b, data, nir_ufind_msb(&b, active));
      nir_store_global(&b, nir_iadd(&b, per_subset, last_active),
                       nir_imm_int64(&b, 0x1000));

      switch (target) {
      case 0:
         agx_nir_lower_subgroups(b.shader);
         break;
      case 1:
         agx_nir_lower_subgroups_g17p(b.shader);
         break;
      default:
         agx_nir_lower_subgroups_m5(b.shader, true, true);
         break;
      }
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "partition ballot shuffle");

      unsigned shuffles = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            shuffles += instr->type == nir_instr_type_intrinsic &&
                        nir_instr_as_intrinsic(instr)->intrinsic ==
                           nir_intrinsic_shuffle;
         }
      }
      EXPECT_EQ(shuffles, 0u);

      /* The per-subset shuffle reads each lane of its quad (4), the uniform
       * one reads the last active lane once (1). Folding the per-subset
       * shuffle into a single read_invocation would leave 2.
       */
      EXPECT_EQ(read_invocations_in_store_block(b.shader), 5u);
      ralloc_free(b.shader);
   }
}

/* A nonmatching lane must retry the same node without observable effects.
 * Inspect the record index since generic lowering may also remove the
 * read_first_invocation, replacing it with other subgroup operations.
 */
TEST(IndependentWalk, RecordIndex)
{
   enum variant {
      Plain, NestedIf, ZeroEntry, Volatile, Mutable, SkipChanges,
      ExtraRead, ExtraExit, OutsideIndex, CrossLane, VisibleStore, Internal
   };
   for (auto v : {Plain, NestedIf, ZeroEntry, Volatile, Mutable, SkipChanges,
                  ExtraRead, ExtraExit, OutsideIndex, CrossLane, VisibleStore, Internal}) {
      SCOPED_TRACE(int(v));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "record index");
      b.shader->info.internal = v == Internal;
      b.shader->info.workgroup_size[0] = 32;
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *base = nir_imm_int(&b, 0);
      nir_def *init = nir_imm_int(&b, v == ZeroEntry ? 0 : 1);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, pre, init);
      nir_block *header = nir_cursor_current_block(b.cursor);
      nir_def *key = nir_ixor(&b, lane, &phi->def);
      nir_def *pick = nir_read_first_invocation(&b, key);
      nir_def *cond = nir_ieq(&b, key, pick);
      nir_def *skip = v == SkipChanges ? lane : &phi->def;
      nir_deref_instr *ptr = nir_build_deref_cast(
         &b, base, nir_var_mem_ssbo, glsl_uint_type(), 4);
      nir_deref_instr *index = NULL;
      if (v == OutsideIndex)
         index = nir_build_deref_ptr_as_array(&b, ptr, pick);
      nir_if *guard = nir_push_if(&b, cond);
      if (!index)
         index = nir_build_deref_ptr_as_array(&b, ptr, pick);
      unsigned access = v == Mutable ? 0 : ACCESS_NON_WRITEABLE;
      if (v == Volatile)
         access |= ACCESS_VOLATILE;
      nir_def *step = nir_load_deref_with_access(
         &b, index, (enum gl_access_qualifier)access);
      if (v == CrossLane)
         step = nir_read_first_invocation(&b, step);
      if (v == ExtraRead)
         step = nir_ixor(&b, step, pick);
      if (v == VisibleStore)
         nir_store_deref(&b, ptr, step, 1);
      if (v == ExtraExit)
         nir_break_if(&b, nir_ieq_imm(&b, step, 1));
      if (v == NestedIf) {
         nir_if *nested = nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
         nir_def *alt = nir_iand_imm(&b, step, 3);
         nir_pop_if(&b, nested);
         step = nir_if_phi(&b, alt, step);
      }
      nir_pop_if(&b, guard);
      nir_def *next = nir_if_phi(&b, step, skip);
      nir_break_if(&b, nir_ieq_imm(&b, next, 0));
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(header), &phi->instr);
      nir_pop_loop(&b, loop);
      nir_validate_shader(b.shader, "before record walk");
      NIR_PASS(_, b.shader, agx_nir_lower_subgroups_for_target, false, true, false);
      nir_validate_shader(b.shader, "after record walk");
      EXPECT_EQ(index->arr.index.ssa == key, v == Plain || v == NestedIf);
      ralloc_free(b.shader);
   }
}
