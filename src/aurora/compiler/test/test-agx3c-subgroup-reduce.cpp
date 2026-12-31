/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static struct agx_shader_key
agx3c_key(bool emit_agx3d = false)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   if (emit_agx3d)
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
agx3b_key(enum agx_chip chip)
{
   struct agx_shader_key key = {};
   key.dev.chip = chip;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   return key;
}

static bool
display_is(const char *display, const char *name)
{
   if (!display)
      return false;
   size_t len = strlen(name);
   if (strncmp(display, name, len) != 0)
      return false;
   return display[len] == '\0' || display[len] == ' ';
}

static unsigned
count_intr(const nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static void
emit_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* Build a tree reduction over wg invocations (power of 2: 16, 32, or 64) for a
 * vec2 fadd array (at byte 0) and a scalar iadd array (at byte wg * 8). */
static nir_builder
build_tree_reduction(unsigned wg, bool read_intermediate, bool dynamic_reader,
                     bool all_lanes_read_slot0, bool divergent_guard,
                     bool exact_fadd = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tree-reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = wg * 12;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *dyn_idx = nir_load_preamble(&b, 1, 32, .base = 8);

   nir_def *v = nir_load_global(&b, 3, 32,
                                nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                                .align_mul = 4);
   nir_def *vf = nir_vec2(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1));
   nir_def *vi = nir_channel(&b, v, 2);

   if (divergent_guard)
      nir_push_if(&b, nir_ine_imm(&b, tid, 31));

   nir_def *f_off = nir_ishl_imm(&b, tid, 3);
   nir_def *i_off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), wg * 8);
   nir_store_shared(&b, vf, f_off, .base = 0, .write_mask = 0x3, .align_mul = 8);
   nir_store_shared(&b, vi, i_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);

   for (unsigned stride = wg / 2; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                    : nir_ult_imm(&b, tid, stride);
      nir_push_if(&b, cond);
      nir_def *f_lo_off = (stride == 1) ? nir_imm_int(&b, 0) : f_off;
      nir_def *f_hi_off = (stride == 1) ? nir_imm_int(&b, 8)
                                        : nir_iadd_imm(&b, f_off, stride * 8);
      nir_def *flo = nir_load_shared(&b, 2, 32, f_lo_off, .base = 0, .align_mul = 8);
      nir_def *fhi = nir_load_shared(&b, 2, 32, f_hi_off, .base = 0, .align_mul = 8);
      b.fp_math_ctrl = exact_fadd ? nir_fp_exact : 0;
      nir_def *fx = nir_fadd(&b, nir_channel(&b, flo, 0), nir_channel(&b, fhi, 0));
      nir_def *fy = nir_fadd(&b, nir_channel(&b, flo, 1), nir_channel(&b, fhi, 1));
      b.fp_math_ctrl = 0;
      nir_store_shared(&b, nir_vec2(&b, fx, fy), f_lo_off, .base = 0,
                       .write_mask = 0x3, .align_mul = 8);

      nir_def *i_lo_off = (stride == 1) ? nir_imm_int(&b, wg * 8) : i_off;
      nir_def *i_hi_off = (stride == 1) ? nir_imm_int(&b, wg * 8 + 4)
                                        : nir_iadd_imm(&b, i_off, stride * 4);
      nir_def *ilo = nir_load_shared(&b, 1, 32, i_lo_off, .base = 0, .align_mul = 4);
      nir_def *ihi = nir_load_shared(&b, 1, 32, i_hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, ilo, ihi), i_lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
   }

   if (all_lanes_read_slot0) {
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                       .align_mul = 4);
   } else {
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      if (read_intermediate) {
         nir_def *mid = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8 + 4),
                                        .base = 0, .align_mul = 4);
         ri = nir_iadd(&b, ri, mid);
      }
      if (dynamic_reader) {
         nir_def *dyn = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, dyn_idx, 2),
                                        .base = 0, .align_mul = 4);
         ri = nir_iadd(&b, ri, dyn);
      }
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }

   if (divergent_guard)
      nir_pop_if(&b, NULL);

   return b;
}

TEST(Agx3cSubgroupReduce, Wg32FullEliminationAndExactFloatButterfly)
{
   nir_builder b = build_tree_reduction(32, false, false, false, false, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg32 tree reduce");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 0u);
   EXPECT_EQ(b.shader->info.shared_size, 0u);
   /* 2 float channels * 5 butterfly steps = 10 shuffle_xor, 1 integer reduce. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);

   /* Verify exact fp_math_ctrl was preserved on every fadd. */
   unsigned fadd_exact = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fadd) {
               EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl, nir_fp_exact);
               fadd_exact++;
            }
         }
      }
   }
   EXPECT_EQ(fadd_exact, 10u);
   ralloc_free(b.shader);

   /* End-to-end AGX3C compile verification. */
   nir_builder e2e = build_tree_reduction(32, false, false, false, false, false);
   agx_preprocess_nir_m5(e2e.shader);
   struct agx_shader_key key = agx3c_key(false);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
   EXPECT_EQ(part.info.local_size, 0u);
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(e2e.shader);
}

TEST(Agx3cSubgroupReduce, Wg64KeepsCrossSubgroupStepLowersSubgroup0Tail)
{
   nir_builder b = build_tree_reduction(64, false, false, false, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 tree reduce");

   /* Initial stores (2) + stride=32 loads (4) remain; all stride=16..1 shared
    * ops and the 6 subgroup barriers vanish. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 4u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* End-to-end AGX3C compile verification. */
   nir_builder e2e = build_tree_reduction(64, false, false, false, false, false);
   agx_preprocess_nir_m5(e2e.shader);
   struct agx_shader_key key = agx3c_key(false);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(e2e.shader);
}

TEST(Agx3cSubgroupReduce, Wg16PartialSubgroup)
{
   nir_builder b = build_tree_reduction(16, false, false, false, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg16 tree reduce");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 8u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, AllLanesReadSlot0PreservesSlot0StoreAndBarrier)
{
   nir_builder b = build_tree_reduction(32, false, false, true, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "all lanes read slot 0");

   /* Intermediate steps removed; slot-0 stores (2) + trailing barrier (1) +
    * post-reduction reads (2) remain. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, Vec3SlotZeroStoreWithAllLaneReaders)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "vec3-tree-reduce");
   b.shader->info.workgroup_size[0] = 2;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 28;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *byte_offset = nir_imul_imm(&b, tid, 12);
   nir_def *in = nir_load_global(&b, 3, 32, nir_u2u64(&b, byte_offset),
                                 .align_mul = 4);
   nir_store_shared(&b, in, nir_iadd_imm(&b, byte_offset, 4),
                    .write_mask = 0x7, .align_mul = 4);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *lo = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 4), .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 16), .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 4),
                    .write_mask = 0x7, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_def *result = nir_load_shared(&b, 3, 32, nir_imm_int(&b, 4), .align_mul = 4);
   nir_store_global(&b, result, nir_u2u64(&b, byte_offset), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "vec3 slot zero read by all lanes");
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeNonDeadIntermediateSlotRefused)
{
   nir_builder b = build_tree_reduction(32, true, false, false, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_GT(count_intr(b.shader, nir_intrinsic_load_shared), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeDynamicSharedReaderRefused)
{
   nir_builder b = build_tree_reduction(32, false, true, false, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeDivergentEnclosingIfRefused)
{
   nir_builder b = build_tree_reduction(32, false, false, false, true, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, NegativeCrossSubgroupOnlyStepRefused)
{
   /* Only a stride=32 step (cross-subgroup) with no intra-subgroup tail must
    * never be lowered to intra-subgroup shuffle. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cross-sg-only");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *off = nir_ishl_imm(&b, tid, 2);
   nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, 128), .base = 0, .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);
   nir_def *out = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
   nir_store_global(&b, out, nir_load_preamble(&b, 1, 64, .base = 0), .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   ralloc_free(b.shader);
}

static nir_builder
build_single_lane_prologue(unsigned wg, unsigned alu_chain_len, bool leak_mid)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "single-lane-prologue");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *acc = x;
   nir_def *leaked = NULL;
   for (unsigned i = 0; i < alu_chain_len; i++) {
      acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));
      if (i == alu_chain_len / 2)
         leaked = acc;
   }

   nir_def *is0 = nir_ieq_imm(&b, tid, 0);
   nir_def *sel = nir_bcsel(&b, is0, acc, nir_imm_float(&b, 0.0f));
   if (leak_mid)
      sel = nir_fadd(&b, sel, leaked);

   nir_store_global(&b, sel, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                    .align_mul = 4);
   return b;
}

TEST(Agx3cSubgroupReduce, SinkSingleLanePrologueWg64AndNotWg32)
{
   /* wg=64 with 16 private ALU ops -> sunk into if (tid == 0). */
   nir_builder b64 = build_single_lane_prologue(64, 16, false);
   EXPECT_TRUE(agx_nir_opt_sink_single_lane_select(b64.shader));
   nir_validate_shader(b64.shader, "sink wg64");
   bool found_if = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(b64.shader);
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if)
         found_if = true;
   }
   EXPECT_TRUE(found_if);
   ralloc_free(b64.shader);

   /* wg=32 (single subgroup): must NOT wrap in if. */
   nir_builder b32 = build_single_lane_prologue(32, 16, false);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b32.shader));
   ralloc_free(b32.shader);

   /* Short cone (< threshold): must NOT wrap in if. */
   nir_builder bshort = build_single_lane_prologue(64, 4, false);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(bshort.shader));
   ralloc_free(bshort.shader);

   /* Leaked intermediate value reduces private cone below threshold: must NOT sink. */
   nir_builder bleaked = build_single_lane_prologue(64, 16, true);
   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(bleaked.shader));
   ralloc_free(bleaked.shader);
}

TEST(Agx3cSubgroupReduce, Wg16ProdBound32RefusesStride16Step)
{
   /* wg=16 with guarded if (tid < 32) producer and stride=16..1: slots 16..31
    * are not backed by active lanes, so matching prod_bound=32 with stride=16
    * would either shuffle from nonexistent lanes 16..31 or drop slots 16..31
    * via nir_reduce. The pass must refuse prod_bound=32 (keeping the stride=16
    * shared loads of s[tid] and s[tid+16] and pre-fill/producer stores and
    * barriers) and may only lower the valid 16-lane stride=8..1 tail. */
   for (bool is_float : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         is_float ? "wg16-guard32-stride16-f32" : "wg16-guard32-stride16-i32");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 32 * 4;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      /* Pre-fill upper half slots 16..31 from lanes 0..15. */
      nir_def *upper_val = is_float ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);
      nir_store_shared(&b, upper_val, nir_iadd_imm(&b, off, 64),
                       .base = 0, .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_def *lower_val = is_float ? nir_u2f32(&b, tid) : tid;
      nir_store_shared(&b, lower_val, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
         nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                         : nir_iadd_imm(&b, off, stride * 4);
         nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
         nir_def *sum = is_float ? nir_fadd(&b, lo, hi) : nir_iadd(&b, lo, hi);
         nir_store_shared(&b, sum, lo_off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg16 guard32 keeps stride16");

      /* Stride=16 loads (s[tid], s[tid+16]), pre-fill + tid<32 stores, and
       * both barriers before stride=16 must all remain intact. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 2u);

      if (is_float) {
         /* Only 4 butterfly steps (masks 8, 4, 2, 1), never mask 16. */
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 4u);
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_shuffle_xor) {
                     ASSERT_TRUE(nir_src_is_const(intr->src[1]));
                     EXPECT_LT(nir_src_as_uint(intr->src[1]), 16u);
                  }
               }
            }
         }
      } else {
         /* Integer tail reduces the stride=16 sum (load_shared + load_shared),
          * not raw tid, so slots 16..31 are preserved. */
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_reduce) {
                     nir_instr *src_instr = nir_def_instr(intr->src[0].ssa);
                     ASSERT_EQ(src_instr->type, nir_instr_type_alu);
                     EXPECT_EQ(nir_instr_as_alu(src_instr)->op, nir_op_iadd);
                  }
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

static nir_builder
build_uniform_if_wrapped_reduction(bool reader_in_else, bool with_trailing_barrier)
{
   const unsigned wg = 32;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      reader_in_else ? "uniform-if-else-reader" : "uniform-if-merge-reader");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = wg * 12;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *uflag = nir_load_preamble(&b, 1, 32, .base = 8);

   nir_def *v = nir_load_global(&b, 3, 32,
                                nir_iadd(&b, in_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 12))),
                                .align_mul = 4);
   nir_def *vf = nir_vec2(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1));
   nir_def *vi = nir_channel(&b, v, 2);

   /* Initialize slot 0 before the uniform branch so the else/skip path reads
    * a well-defined value. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_store_shared(&b, vf, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x3, .align_mul = 8);
   nir_store_shared(&b, vi, nir_imm_int(&b, wg * 8), .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ine_imm(&b, uflag, 0));
   {
      nir_def *f_off = nir_ishl_imm(&b, tid, 3);
      nir_def *i_off = nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), wg * 8);
      nir_store_shared(&b, vf, f_off, .base = 0, .write_mask = 0x3, .align_mul = 8);
      nir_store_shared(&b, vi, i_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      for (unsigned stride = wg / 2; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_def *f_lo_off = (stride == 1) ? nir_imm_int(&b, 0) : f_off;
         nir_def *f_hi_off = (stride == 1) ? nir_imm_int(&b, 8)
                                           : nir_iadd_imm(&b, f_off, stride * 8);
         nir_def *flo = nir_load_shared(&b, 2, 32, f_lo_off, .base = 0, .align_mul = 8);
         nir_def *fhi = nir_load_shared(&b, 2, 32, f_hi_off, .base = 0, .align_mul = 8);
         nir_def *fx = nir_fadd(&b, nir_channel(&b, flo, 0), nir_channel(&b, fhi, 0));
         nir_def *fy = nir_fadd(&b, nir_channel(&b, flo, 1), nir_channel(&b, fhi, 1));
         nir_store_shared(&b, nir_vec2(&b, fx, fy), f_lo_off, .base = 0,
                          .write_mask = 0x3, .align_mul = 8);

         nir_def *i_lo_off = (stride == 1) ? nir_imm_int(&b, wg * 8) : i_off;
         nir_def *i_hi_off = (stride == 1) ? nir_imm_int(&b, wg * 8 + 4)
                                           : nir_iadd_imm(&b, i_off, stride * 4);
         nir_def *ilo = nir_load_shared(&b, 1, 32, i_lo_off, .base = 0, .align_mul = 4);
         nir_def *ihi = nir_load_shared(&b, 1, 32, i_hi_off, .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, ilo, ihi), i_lo_off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         if (stride > 1 || with_trailing_barrier)
            emit_shared_barrier(&b);
      }
   }
   if (reader_in_else) {
      nir_push_else(&b, NULL);
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   if (!reader_in_else) {
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *rf = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 8);
      nir_def *ri = nir_load_shared(&b, 1, 32, nir_imm_int(&b, wg * 8), .base = 0, .align_mul = 4);
      nir_def *res = nir_vec3(&b, nir_channel(&b, rf, 0), nir_channel(&b, rf, 1), ri);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }

   return b;
}

TEST(Agx3cSubgroupReduce, UniformIfWrappedReductionElseBranchReader)
{
   /* With a trailing barrier: lowers the then-branch reduction via slot-0
    * stores without rewriting the non-dominated else-branch loads to SSA. */
   nir_builder b = build_uniform_if_wrapped_reduction(true, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "uniform if else reader");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* Without a trailing barrier: slot-0 store cannot be safely emitted before
    * a trailing barrier, so the reduction must be refused with valid SSA. */
   nir_builder nb = build_uniform_if_wrapped_reduction(true, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(nb.shader));
   nir_validate_shader(nb.shader, "uniform if else reader no barrier");
   ralloc_free(nb.shader);
}

TEST(Agx3cSubgroupReduce, UniformIfWrappedReductionPostMergeReader)
{
   /* With a trailing barrier: lowers the then-branch reduction and stores
    * slot 0 before the trailing barrier; post-merge tid==0 reader stays a
    * shared load (not rewritten to non-dominating then-branch SSA). */
   nir_builder b = build_uniform_if_wrapped_reduction(false, true);
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "uniform if post-merge reader");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   ralloc_free(b.shader);

   /* Without a trailing barrier: must be refused with valid SSA. */
   nir_builder nb = build_uniform_if_wrapped_reduction(false, false);
   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(nb.shader));
   nir_validate_shader(nb.shader, "uniform if post-merge reader no barrier");
   ralloc_free(nb.shader);
}

TEST(Agx3cSubgroupReduce, Wg64DisjointSharedNoTrailingBarrierPreservesWgBarrier)
{
   /* wg=64, no trailing barrier after stride=1. Subgroup 1 writes disjoint
    * shared array X before the producer and lane 0 reads X[32] after the final
    * step. Deleting all workgroup step barriers would introduce a race; the
    * pass must keep a workgroup-scope shared barrier (or refuse). */
   const unsigned wg = 64;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-disjoint-shared-no-trailing-bar");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   /* Array A (32 * 4 = 128 bytes at offset 0), disjoint array X (64 * 4 = 256 bytes at offset 256). */
   b.shader->info.shared_size = 512;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   /* Disjoint shared write by all 64 lanes (including subgroup 1) before producer. */
   nir_store_shared(&b, nir_iadd_imm(&b, tid, 100), nir_iadd_imm(&b, off, 256),
                    .base = 0, .write_mask = 0x1, .align_mul = 4);

   /* Subgroup-0 reduction on A[0..31], with WG barriers between steps and NO trailing barrier. */
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   for (unsigned stride = 16; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                    : nir_ult_imm(&b, tid, stride);
      nir_push_if(&b, cond);
      nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
      nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                      : nir_iadd_imm(&b, off, stride * 4);
      nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      if (stride > 1)
         emit_shared_barrier(&b);
   }

   /* Lane 0 reads A[0] and subgroup 1's disjoint X[32] after the final step. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *ra = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
   nir_def *rx = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 256 + 32 * 4),
                                 .base = 0, .align_mul = 4);
   nir_store_global(&b, nir_iadd(&b, ra, rx), out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 disjoint shared barrier preservation");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);

   /* Must preserve at least one workgroup-scope shared barrier. */
   unsigned wg_shared_bars = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP &&
                nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
                (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
               wg_shared_bars++;
         }
      }
   }
   EXPECT_EQ(wg_shared_bars, 1u);
   ralloc_free(b.shader);
}

TEST(AGX3SubgroupShuffleXor, FoldsConstantXorShuffle32And16OnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shuffle-xor-fold");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *val32 = nir_load_global(&b, 1, 32, out_addr, .align_mul = 4);
   nir_def *val16 = nir_u2u16(&b, val32);
   nir_def *peer32 =
      nir_shuffle(&b, val32, nir_ixor(&b, lane, nir_imm_int(&b, 16)));
   nir_def *peer16 =
      nir_shuffle(&b, val16, nir_ixor(&b, lane, nir_imm_int(&b, 8)));
   nir_def *sum = nir_iadd(&b, peer32, nir_u2u32(&b, peer16));
   nir_store_global(&b, sum, out_addr, .align_mul = 4);

   nir_shader *lowered = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_lower_subgroups_g17p(lowered));
   NIR_PASS(_, lowered, nir_opt_dce);
   nir_validate_shader(lowered, "agx3b shuffle xor fold");
   EXPECT_EQ(count_intr(lowered, nir_intrinsic_shuffle_xor), 2u);
   EXPECT_EQ(count_intr(lowered, nir_intrinsic_read_invocation), 0u);
   ralloc_free(lowered);

   /* Verify full end-to-end compile and binary packing across AGX3B, AGX3C,
    * and G18G targets. */
   const enum agx_chip targets[] = {
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      nir_shader *s = nir_shader_clone(NULL, b.shader);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, targets[t]);
      key.reserved_preamble = 24;
      struct agx_shader_part out = {};
      EXPECT_TRUE(agx_compile_shader_nir(s, &key, &out));
      EXPECT_NE(out.binary, nullptr);
      free(out.binary);
      ralloc_free(s);
   }

   ralloc_free(b.shader);
}

/* Once the pass drops `count & 31`, copy propagation hands the shift the half
 * the count was widened from. Every target has to encode the result. */
TEST(AGX3SubgroupShuffleXor, ShiftsByStrippedHalfCountsCompile)
{
   for (unsigned chip = 0; chip < AGX_CHIP_UNKNOWN; ++chip) {
      for (nir_op op : {nir_op_ushr, nir_op_ishl, nir_op_ishr}) {
         for (bool sysval : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "half-shift-count");
            b.shader->info.internal = false;
            b.shader->info.io_lowered = true;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;

            nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
            nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
            nir_def *count =
               sysval ? nir_load_local_invocation_index(&b)
                      : nir_u2u32(&b, nir_iand_imm(
                           &b, nir_load_global(&b, 1, 16, addr, .align_mul = 4),
                           15));
            nir_def *res = nir_build_alu2(&b, op, val, count);
            nir_store_global(&b, res, addr, .align_mul = 4);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, (enum agx_chip)chip);
            key.reserved_preamble = 24;
            struct agx_shader_part out = {};
            EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out))
               << agx_chip_infos[chip].name << " " << nir_op_infos[op].name
               << (sysval ? " local index" : " ushort");
            EXPECT_NE(out.binary, nullptr);

            free(out.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(AGX3SubgroupShuffleXor, StripsRedundantLateShiftMask)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late-shift-mask");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   /* Shift count = (lane & 7) << 2 is provably in [0, 28] <= 31. */
   nir_def *sh = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 7), 2);
   nir_def *res = nir_ushr(&b, val, sh);
   nir_store_global(&b, res, addr, .align_mul = 4);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16G;
   key.reserved_preamble = 24;
   struct agx_shader_part out = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
   EXPECT_NE(out.binary, nullptr);

   /* Late algebraic lowering adds iand(sh, 31), which redundant shift mask
    * elimination removes because upper_bound((lane & 7) << 2) == 28 <= 31. */
   unsigned iand_31 = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iand)
               continue;
            for (unsigned c = 0; c < 2; ++c) {
               nir_scalar s = nir_scalar_resolved(alu->src[c].src.ssa,
                                                  alu->src[c].swizzle[0]);
               if (nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 31)
                  iand_31++;
            }
         }
      }
   }
   EXPECT_EQ(iand_31, 0u);

   free(out.binary);
   ralloc_free(b.shader);
}

/* Every implementation numbers its SSA defs from zero and the range cache is
 * keyed by index, so a bound proven in the main shader must not answer for the
 * def with the same index in the preamble. AGX shifts by 32 and up give zero,
 * so dropping the mask of an unbounded shift count changes the result. */
TEST(AGX3SubgroupShuffleXor, ShiftMaskRangesStayInTheirImpl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late-shift-mask-two-impls");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *bounded = nir_load_local_invocation_index(&b);
   nir_intrinsic_instr *main = nir_store_global(
      &b, nir_iand_imm(&b, bounded, 31), nir_imm_int64(&b, 0), .align_mul = 4);

   nir_builder p =
      nir_builder_at(nir_after_impl(nir_shader_get_preamble(b.shader)));
   nir_def *unbounded = agx_test_load_preamble(&p, 1, 32, 0);
   nir_intrinsic_instr *preamble =
      agx_test_store_preamble(&p, nir_iand_imm(&p, unbounded, 31), 2);
   ASSERT_EQ(bounded->index, unbounded->index);

   EXPECT_TRUE(agx_nir_opt_redundant_shift_masks(b.shader));
   nir_validate_shader(b.shader, "late-shift-mask-two-impls result");

   /* The main shader's mask is redundant, the preamble's is not. */
   EXPECT_EQ(nir_scalar_chase_movs(nir_get_scalar(main->src[0].ssa, 0)).def,
             bounded);
   nir_scalar count =
      nir_scalar_chase_movs(nir_get_scalar(preamble->src[0].ssa, 0));
   EXPECT_NE(count.def, unbounded);
   ASSERT_TRUE(nir_scalar_is_alu(count));
   EXPECT_EQ(nir_scalar_alu_op(count), nir_op_iand);
   ralloc_free(b.shader);
}

/* llama.cpp's conv2d with a 2x1 kernel: a shuffled value becomes constant only
 * after the last nir_opt_uniform_subgroup(), so a shuffle of a constant reaches
 * instruction selection. Use a 64-bit shift-mask lowered by nir_lower_int64
 * after nir_opt_uniform_subgroup() so nir_opt_uub() does not fold it early. */
TEST(AGX3SubgroupShuffle, LateConstantDataCompiles)
{
   const enum agx_chip targets[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      SCOPED_TRACE(t);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "late-constant-shuffle");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *x = nir_load_subgroup_invocation(&b);
      nir_def *lane = nir_load_global(
         &b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, x, 2))),
         .align_mul = 4);
      nir_def *shifted = nir_u2u32(
         &b, nir_ushr_imm(&b, nir_iand_imm(&b, nir_u2u64(&b, x), 1), 1));
      nir_def *sum = nir_iadd(&b, nir_shuffle(&b, shifted, lane), x);
      nir_store_global(
         &b, sum, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, x, 2))),
         .align_mul = 4);

      agx_preprocess_nir_native(b.shader, targets[t]);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, targets[t]);
      key.reserved_preamble = 24;
      struct agx_shader_part out = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
      EXPECT_NE(out.binary, nullptr);

      unsigned constant_shuffles = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               constant_shuffles +=
                  intr->intrinsic == nir_intrinsic_read_invocation &&
                  nir_src_is_const(intr->src[0]);
            }
         }
      }
      EXPECT_EQ(constant_shuffles, 4u);

      free(out.binary);
      ralloc_free(b.shader);
   }
}

/* nir_opt_uub() strips load_subgroup_invocation from
 * ((uniform_base & ~31) + load_subgroup_invocation) >> 5, making the derived
 * shared address subgroup-uniform so nir_opt_uniform_atomics() elects a single
 * lane for shared_atomic(xchg) and the subsequent shared load is convergent. */
TEST(AGX3SubgroupShuffle, UubUniformSharedAtomicXchg)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "uub-uniform-shared-xchg");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 8;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;

   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_iand_imm(&b, nir_read_first_invocation(&b, lid), ~31u);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *flat = nir_iadd(&b, base, lane);
   nir_def *half = nir_ushr_imm(&b, flat, 5);
   nir_def *bal = nir_ballot(&b, 1, 32, nir_ine_imm(&b, nir_iand_imm(&b, flat, 3), 0));
   nir_def *slot_off = nir_ishl_imm(&b, half, 2);
   nir_shared_atomic(&b, 32, slot_off, bal, .atomic_op = nir_atomic_op_xchg);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *pair_off = nir_ishl_imm(&b, nir_iand_imm(&b, half, ~1u), 2);
   nir_def *pair = nir_load_shared(&b, 2, 32, pair_off, .align_mul = 8);
   nir_def *res = nir_ior(&b, nir_channel(&b, pair, 0), nir_channel(&b, pair, 1));
   nir_store_global(
      &b, res, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, flat, 2))),
      .align_mul = 4);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   struct agx_shader_key key = agx3b_key(AGX_CHIP_G17P);
   key.reserved_preamble = 24;
   struct agx_shader_part out = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
   EXPECT_NE(out.binary, nullptr);

   bool saw_guarded_atomic = false;
   bool saw_convergent_load = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_shared_atomic) {
               /* Must be wrapped inside an `if` (nir_elect) by nir_opt_uniform_atomics. */
               for (nir_cf_node *cf = block->cf_node.parent; cf; cf = cf->parent) {
                  if (cf->type == nir_cf_node_if)
                     saw_guarded_atomic = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_shared) {
               if (!intr->def.divergent)
                  saw_convergent_load = true;
            }
         }
      }
   }
   EXPECT_TRUE(saw_guarded_atomic);
   EXPECT_TRUE(saw_convergent_load);

   free(out.binary);
   ralloc_free(b.shader);
}

TEST(AGX3SubgroupShuffle, G18GUniformAtomicsComputeElectsAndFragmentStaysDirect)
{
   for (unsigned is_frag = 0; is_frag < 2; ++is_frag) {
      SCOPED_TRACE(is_frag ? "fragment" : "compute");
      nir_builder b = nir_builder_init_simple_shader(
         is_frag ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE,
         &agx_nir_options,
         is_frag ? "g18g-uniform-atomic-frag" : "g18g-uniform-atomic-comp");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      if (!is_frag) {
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.max_subgroup_size = 32;
         b.shader->info.min_subgroup_size = 32;
      }

      nir_def *cnt_addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *old = nir_global_atomic(&b, 32, cnt_addr, nir_imm_int(&b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, old, 2));
      nir_store_global(&b, old, nir_iadd(&b, out_addr, off), .align_mul = 4);

      agx_preprocess_nir_native(b.shader, AGX_CHIP_G18G);
      struct agx_shader_key key = agx3c_key(true);
      key.reserved_preamble = 32;
      struct agx_shader_part out = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &out));
      EXPECT_NE(out.binary, nullptr);

      bool saw_atomic = false;
      bool saw_guarded_atomic = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_global_atomic ||
                   intr->intrinsic == nir_intrinsic_global_atomic_agx) {
                  saw_atomic = true;
                  for (nir_cf_node *cf = block->cf_node.parent; cf;
                       cf = cf->parent) {
                     if (cf->type == nir_cf_node_if)
                        saw_guarded_atomic = true;
                  }
               }
            }
         }
      }
      EXPECT_TRUE(saw_atomic);
      EXPECT_EQ(saw_guarded_atomic, !is_frag);

      free(out.binary);
      ralloc_free(b.shader);
   }
}

struct agx3b_decoded_counts {
   unsigned instrs;
   unsigned srediadd;
   unsigned simdbfly;
   unsigned cndst;
};

static agx3b_decoded_counts
decode_agx3b_main(const struct agx_shader_part *part)
{
   agx3b_decoded_counts c = {};
   const uint8_t *code =
      (const uint8_t *)part->binary + part->info.main_offset;
   size_t size = part->info.main_size;
   size_t off = 0;

   while (off < size) {
      const char *display = NULL;
      signed len = agx3b_instr_length(code + off, size - off, &display);
      EXPECT_GT(len, 0);
      if (len <= 0)
         break;
      if (display_is(display, "sRediadd"))
         c.srediadd++;
      else if (display_is(display, "simdbfly"))
         c.simdbfly++;
      else if (display_is(display, "cndst"))
         c.cndst++;
      off += (size_t)len;
      c.instrs++;
   }

   EXPECT_EQ(off, size);
   return c;
}

TEST(Agx3cSubgroupReduce, Agx3bWg32EndToEnd)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      nir_builder e2e =
         build_tree_reduction(32, false, false, false, false, false);
      agx_preprocess_nir_native(e2e.shader, chip);
      struct agx_shader_key key = agx3b_key(chip);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.local_size, 0u);
      EXPECT_GT(part.info.main_size, 0u);

      agx3b_decoded_counts c = decode_agx3b_main(&part);
      EXPECT_GT(c.instrs, 0u);
      EXPECT_EQ(c.srediadd, 1u);
      EXPECT_EQ(c.simdbfly, 10u);

      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

TEST(Agx3cSubgroupReduce, Agx3bWg64AndSingleLaneSinkEndToEnd)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G16G}) {
      /* wg=64 tree reduction keeps cross-subgroup step and lowers subgroup-0
       * tail to native AGX3B sRediadd + simdbfly. */
      nir_builder e2e =
         build_tree_reduction(64, false, false, false, false, false);
      agx_preprocess_nir_native(e2e.shader, chip);
      struct agx_shader_key key = agx3b_key(chip);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.main_size, 0u);

      agx3b_decoded_counts c = decode_agx3b_main(&part);
      EXPECT_GT(c.instrs, 0u);
      EXPECT_EQ(c.srediadd, 1u);
      EXPECT_EQ(c.simdbfly, 10u);

      free(part.binary);
      ralloc_free(e2e.shader);

      /* wg=64 single-lane select prologue sinks into if (tid == 0) (cndst). */
      nir_builder sink64 = build_single_lane_prologue(64, 16, false);
      agx_preprocess_nir_native(sink64.shader, chip);
      struct agx_shader_key skey = agx3b_key(chip);
      skey.no_preamble = true;
      struct agx_shader_part spart64 = {};
      ASSERT_TRUE(agx_compile_shader_nir(sink64.shader, &skey, &spart64));
      ASSERT_NE(spart64.binary, nullptr);
      EXPECT_GT(spart64.info.main_size, 0u);

      agx3b_decoded_counts c64 = decode_agx3b_main(&spart64);
      EXPECT_GT(c64.instrs, 0u);
      EXPECT_GT(c64.cndst, 0u);

      free(spart64.binary);
      ralloc_free(sink64.shader);

      /* wg=32 single-subgroup prologue stays branchless (no cndst). */
      nir_builder sink32 = build_single_lane_prologue(32, 16, false);
      agx_preprocess_nir_native(sink32.shader, chip);
      struct agx_shader_key skey32 = agx3b_key(chip);
      skey32.no_preamble = true;
      struct agx_shader_part spart32 = {};
      ASSERT_TRUE(agx_compile_shader_nir(sink32.shader, &skey32, &spart32));
      ASSERT_NE(spart32.binary, nullptr);
      EXPECT_GT(spart32.info.main_size, 0u);

      agx3b_decoded_counts c32 = decode_agx3b_main(&spart32);
      EXPECT_GT(c32.instrs, 0u);
      EXPECT_EQ(c32.cndst, 0u);

      free(spart32.binary);
      ralloc_free(sink32.shader);
   }
}

TEST(Agx3cSubgroupReduce, SpeculatableSharedAccessMatchesAndVolatileRejected)
{
   /* Real Vulkan compute shaders arrive with ACCESS_CAN_SPECULATE (set by
    * set_speculate()) and optionally ACCESS_CAN_REORDER on load/store_shared.
    * Verify those benign flags still match while VOLATILE/COHERENT reject. */
   auto tag_shared_access = [](nir_shader *s, enum gl_access_qualifier flags) {
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_shared ||
                   intr->intrinsic == nir_intrinsic_store_shared)
                  nir_intrinsic_set_access(intr, flags);
            }
         }
      }
   };

   nir_builder b_ok = build_tree_reduction(32, false, false, false, false, false);
   tag_shared_access(
      b_ok.shader,
      (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER));
   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b_ok.shader));
   NIR_PASS(_, b_ok.shader, nir_opt_dce);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_store_shared), 0u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b_ok.shader, nir_intrinsic_shuffle_xor), 10u);
   ralloc_free(b_ok.shader);

   for (enum gl_access_qualifier bad : {ACCESS_VOLATILE, ACCESS_COHERENT}) {
      nir_builder b_bad =
         build_tree_reduction(32, false, false, false, false, false);
      tag_shared_access(b_bad.shader, bad);
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b_bad.shader));
      ralloc_free(b_bad.shader);
   }
}

static void
emit_subgroup0_tree_steps(nir_builder *b, nir_def *tid, nir_def *off,
                          bool with_trailing_barrier)
{
   for (unsigned stride = 16; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(b, tid, 0)
                                    : nir_ult_imm(b, tid, stride);
      nir_push_if(b, cond);
      nir_def *lo_off = (stride == 1) ? nir_imm_int(b, 0) : off;
      nir_def *hi_off = (stride == 1) ? nir_imm_int(b, 4)
                                      : nir_iadd_imm(b, off, stride * 4);
      nir_def *lo = nir_load_shared(b, 1, 32, lo_off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(b, 1, 32, hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(b, nir_iadd(b, lo, hi), lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(b, NULL);
      if (stride > 1 || with_trailing_barrier)
         emit_shared_barrier(b);
   }
}

static nir_def *
emit_txf_2d(nir_builder *b, nir_def *coord)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return nir_channel(b, &tex->def, 0);
}

static bool
shader_contains_instr(const nir_shader *nir, const nir_instr *target)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr == target)
               return true;
         }
      }
   }
   return false;
}

TEST(Agx3cSubgroupReduce, Wg64TrailingBarrierAfterNonSharedOpInMergeBlockKept)
{
   /* A barrier in after_last_blk that follows a non-shared memory read/write
    * (including a sampled txf fetch) or another barrier is not the reduction's
    * trailing barrier and must not be deleted when the reduction lowers. */
   for (int mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-merge-block-bar");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, false);

      nir_def *extra = tid;
      if (mode == 0) {
         /* Global store -> WG barrier -> global load in after_last_blk. */
         nir_store_global(&b, tid, nir_iadd(&b, out_addr, nir_u2u64(&b, off)),
                          .align_mul = 4);
         emit_shared_barrier(&b);
         nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);
         extra = nir_load_global(
            &b, 1, 32, nir_iadd(&b, out_addr, nir_u2u64(&b, peer)),
            .align_mul = 4);
      } else if (mode == 1) {
         /* Storage image load -> WG barrier -> storage image store (WAR). */
         nir_def *handle = nir_imm_int(&b, 0);
         nir_def *peer_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), nir_ixor(&b, tid, nir_imm_int(&b, 32)),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_def *self_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), tid, nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0));
         extra = nir_channel(
            &b,
            nir_bindless_image_load(&b, 4, 32, handle, peer_coord,
                                    nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                    .image_dim = GLSL_SAMPLER_DIM_2D,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .dest_type = nir_type_uint32),
            0);
         emit_shared_barrier(&b);
         nir_bindless_image_store(&b, handle, self_coord, nir_imm_int(&b, 0),
                                  nir_vec4(&b, tid, tid, tid, tid),
                                  nir_imm_int(&b, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .format = PIPE_FORMAT_R32_UINT,
                                  .src_type = nir_type_uint32);
      } else if (mode == 2) {
         /* Memory-only barrier before WG barrier in after_last_blk. */
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
         emit_shared_barrier(&b);
      } else {
         /* Sampled txf fetch -> WG barrier -> aliasing storage image write. */
         nir_def *peer_coord2 =
            nir_vec2(&b, nir_imm_int(&b, 0), nir_ixor(&b, tid, nir_imm_int(&b, 32)));
         nir_def *self_coord =
            nir_vec4(&b, nir_imm_int(&b, 0), tid, nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0));
         extra = emit_txf_2d(&b, peer_coord2);
         emit_shared_barrier(&b);
         nir_bindless_image_store(&b, nir_imm_int(&b, 0), self_coord,
                                  nir_imm_int(&b, 0),
                                  nir_vec4(&b, tid, tid, tid, tid),
                                  nir_imm_int(&b, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .format = PIPE_FORMAT_R32_UINT,
                                  .src_type = nir_type_uint32);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, extra), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg64 merge block barrier kept");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u)
         << "mode=" << mode;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier),
                mode == 2 ? 2u : 1u)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, Wg64ReleaseAcquireFencesAroundReductionPreserveRendezvous)
{
   /* global store -> kept WG barrier -> global release fence -> subgroup-0
    * reduction with WG barriers -> global acquire fence -> peer load.
    * The earlier kept WG barrier runs BEFORE the release fence, so a WG
    * rendezvous must survive between the release and acquire fences. */
   for (bool single_step : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-rel-acq-reduction");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_store_global(&b, tid, nir_iadd(&b, addr, nir_u2u64(&b, off)),
                       .align_mul = 4);
      emit_shared_barrier(&b);
      nir_intrinsic_instr *rel = nir_barrier(
         &b, .execution_scope = SCOPE_NONE,
         .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_RELEASE,
         .memory_modes = nir_var_mem_ssbo);

      nir_push_if(&b, nir_ult_imm(&b, tid, single_step ? 2 : 32));
      nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      if (single_step) {
         nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
         nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                       .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                          .base = 0, .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      } else {
         emit_subgroup0_tree_steps(&b, tid, off, true);
      }

      nir_intrinsic_instr *acq = nir_barrier(
         &b, .execution_scope = SCOPE_NONE,
         .memory_scope = SCOPE_WORKGROUP,
         .memory_semantics = NIR_MEMORY_ACQUIRE,
         .memory_modes = nir_var_mem_ssbo);
      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);
      nir_def *loaded = nir_load_global(
         &b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, peer)), .align_mul = 4);
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, loaded), addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      bool changed = agx_nir_opt_shared_tree_reduce(b.shader);
      nir_validate_shader(b.shader, "wg64 release acquire fences");
      if (single_step)
         EXPECT_FALSE(changed);

      /* Verify at least one SCOPE_WORKGROUP barrier survives strictly between
       * rel and acq. */
      bool seen_rel = false, seen_wg_between = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr == &rel->instr)
                  seen_rel = true;
               else if (instr == &acq->instr)
                  seen_rel = false;
               else if (seen_rel && instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_barrier &&
                      nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
                     seen_wg_between = true;
               }
            }
         }
      }
      EXPECT_TRUE(seen_wg_between) << "single_step=" << single_step;
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, Wg64LeadingBarrierFollowedByNonWgBarrierPreserved)
{
   /* remove_dead_leading_shared_barrier() must keep scanning past a memory-only
    * (SCOPE_NONE) or subgroup-only (SCOPE_SUBGROUP) barrier in the same block,
    * and must not drop first_bar when an intervening non-shared memory fence
    * precedes a same-block SCOPE_WORKGROUP barrier.
    *
    * Here only a read (pre_reads=true, pre_writes=false) precedes first_bar and
    * the only non-shared write is in block 0 after the inner barrier, so the
    * generated nir_reduce in a later block (a read) cannot mask a missed write. */
   for (int mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-leading-nonwg-bar");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);
      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 32)), 2);

      /* Read (mode 3 uses sampled txf; modes 0..2 use global load) before first_bar. */
      nir_def *loaded = (mode == 3)
         ? emit_txf_2d(&b, nir_vec2(&b, nir_imm_int(&b, 0),
                                    nir_ixor(&b, tid, nir_imm_int(&b, 32))))
         : nir_load_global(&b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, peer)),
                           .align_mul = 4);

      nir_intrinsic_instr *first_bar =
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      nir_intrinsic_instr *second_bar = NULL;

      if (mode == 0) {
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
      } else if (mode == 1) {
         nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                     .memory_scope = SCOPE_SUBGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      } else if (mode == 2) {
         /* Immediately adjacent same-block SCOPE_WORKGROUP barrier subsumes first_bar. */
         second_bar = nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                                  .memory_scope = SCOPE_WORKGROUP,
                                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                                  .memory_modes = nir_var_mem_shared);
      } else {
         /* Intervening non-shared acquire fence before second WG barrier:
          * first_bar sits before the fence and must survive. */
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQUIRE,
                     .memory_modes = nir_var_image);
         second_bar = nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                                  .memory_scope = SCOPE_WORKGROUP,
                                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                                  .memory_modes = nir_var_mem_shared);
      }

      /* The shader's ONLY non-shared write is right here in block 0. */
      nir_store_global(&b, loaded, nir_iadd(&b, addr, nir_u2u64(&b, off)),
                       .align_mul = 4);

      /* Subgroup-0 reduction with no post-reduction global write. */
      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_store_shared(&b, loaded, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, true);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_shared(&b, res, nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg64 leading non-wg barrier");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u)
         << "mode=" << mode;

      if (mode == 2) {
         EXPECT_FALSE(shader_contains_instr(b.shader, &first_bar->instr));
         EXPECT_TRUE(shader_contains_instr(b.shader, &second_bar->instr));
      } else {
         EXPECT_TRUE(shader_contains_instr(b.shader, &first_bar->instr))
            << "mode=" << mode;
      }
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, TreeReduceSizedVectorConditionDoesNotAbort)
{
   /* A 2-input vector-reduction comparison like ball_iequal2 has num_inputs==2
    * and input_sizes=={2,2}, which aborts nir_scalar_chase_alu_src() unless
    * cond_exact_tid_lt() rejects non-scalar ops first. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tree-reduce-ball-iequal2");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *v = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ball_iequal2(
      &b, nir_vec2(&b, tid, v), nir_vec2(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1)));
   nir_push_if(&b, cond);
   nir_store_shared(&b, v, nir_imm_int(&b, 0), .base = 0, .write_mask = 0x1,
                    .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   nir_validate_shader(b.shader, "tree-reduce ball_iequal2");
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, SinkSelectSizedVectorConditionDoesNotAbort)
{
   /* Same bug in cond_exact_tid_eq() via agx_nir_opt_sink_single_lane_select(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-select-ball-iequal2");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *cond = nir_ball_iequal2(
      &b, nir_vec2(&b, tid, x), nir_vec2(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1)));
   nir_def *acc = x;
   for (unsigned k = 0; k < 14; ++k)
      acc = nir_iadd_imm(&b, nir_imul(&b, acc, x), k + 1);
   nir_def *sel = nir_bcsel(&b, cond, acc, nir_imm_int(&b, 0));
   nir_store_global(&b, sel, addr, .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b.shader));
   nir_validate_shader(b.shader, "sink-select ball_iequal2");
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, StepIfEscapingDefAndMergePhiRefused)
{
   /* Mode 0: an ALU value computed inside the final step `if (tid == 0)`
    * escapes into a merge-block phi.
    * Mode 1: the final step `if (tid == 0)` carries a merge-block phi selecting
    * between pre-existing constants (`did_reduce = true : false`).
    * Deleting the step `if` would silently collapse the phi to the else arm. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "step-if-escaping-phi");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *in_val = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *c_one = nir_imm_int(&b, 1);
      nir_def *c_zero = nir_imm_int(&b, 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_store_shared(&b, nir_iadd(&b, in_val, tid), off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 2; stride >>= 1) {
         nir_push_if(&b, nir_ult_imm(&b, tid, stride));
         nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, stride * 4),
                                       .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, lo, hi), off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      /* Final stride == 1 step with an escaping side value / merge phi. */
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                    .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_def *then_val = (mode == 0) ? nir_iadd_imm(&b, in_val, 7) : c_one;
      nir_pop_if(&b, NULL);
      nir_def *escaped = nir_if_phi(&b, then_val, c_zero);
      emit_shared_barrier(&b);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 0, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, res, escaped), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "step-if escaping phi");
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, JumpTerminatedProdBlockRefused)
{
   /* If `if (tid < 2)` ends in a jump (halt), `then_blk` is not a
    * predecessor of `merge_blk`; building an export phi from `then_blk`
    * produces invalid NIR and aborts nir_validate_shader(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "jump-terminated-prod-if");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *in_val = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   nir_push_if(&b, nir_ult_imm(&b, tid, 2));
   nir_store_shared(&b, nir_iadd(&b, in_val, tid), off, .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   nir_jump(&b, nir_jump_halt);
   nir_pop_if(&b, NULL);

   emit_shared_barrier(&b);
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *lo = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                 .base = 0, .align_mul = 4);
   nir_def *hi = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4),
                                 .base = 0, .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                  .base = 0, .align_mul = 4);
   nir_store_global(&b, res, out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   nir_validate_shader(b.shader, "jump-terminated prod if");
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, G18GFloatMinMaxUsesNativeReduce)
{
   for (nir_op op : {nir_op_fmin, nir_op_fmax}) {
      for (bool preserve32 : {false, true}) {
         SCOPED_TRACE(op == nir_op_fmin ? "fmin" : "fmax");
         SCOPED_TRACE(preserve32 ? "preserve32" : "default");
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "g18g-fminmax");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         if (preserve32) {
            b.shader->info.float_controls_execution_mode =
               FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
         }
         nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *x = nir_load_global(
            &b, 1, 32,
            nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
            .align_mul = 4);
         nir_def *r = nir_reduce(&b, x, .reduction_op = op);
         nir_store_global(
            &b, r,
            nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
            .align_mul = 4);

         agx_preprocess_nir_g18g(b.shader);
         struct agx_shader_key key = agx3c_key(true);
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         ASSERT_NE(part.binary, nullptr);

         /* Native 1-instruction sRedfmin/sRedfmax compiles much smaller than
          * the 5-stage shuffle-and-select tree kept under DenormPreserve 32. */
         if (!preserve32) {
            EXPECT_LT(part.info.stats.instrs, 20u);
         } else {
            EXPECT_GT(part.info.stats.instrs, 20u);
         }

         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(Agx3cSubgroupReduce, G18GNativeRelativeShuffles)
{
   const nir_intrinsic_op ops[] = {
      nir_intrinsic_shuffle_xor,
      nir_intrinsic_shuffle_up,
      nir_intrinsic_shuffle_down,
   };
   for (nir_intrinsic_op op : ops) {
      for (unsigned bits : {16u, 32u}) {
         if (bits == 16u && op != nir_intrinsic_shuffle_xor)
            continue;
         for (bool dynamic : {false, true}) {
            SCOPED_TRACE(op);
            SCOPED_TRACE(bits);
            SCOPED_TRACE(dynamic ? "dynamic" : "const");
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "g18g-rel-shuf");
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
            nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
            nir_def *x = nir_load_global(
               &b, 1, bits,
               nir_iadd(&b, in_addr,
                        nir_u2u64(&b, nir_ishl_imm(&b, tid, bits == 16 ? 1 : 2))),
               .align_mul = bits / 8);
            nir_def *delta = dynamic
                                ? nir_load_preamble(&b, 1, 32, .base = 8)
                                : nir_imm_int(&b, 4);
            nir_def *r = op == nir_intrinsic_shuffle_xor
                            ? nir_shuffle_xor(&b, x, delta)
                         : op == nir_intrinsic_shuffle_up
                            ? nir_shuffle_up(&b, x, delta)
                            : nir_shuffle_down(&b, x, delta);
            nir_store_global(
               &b, r,
               nir_iadd(&b, out_addr,
                        nir_u2u64(&b, nir_ishl_imm(&b, tid, bits == 16 ? 1 : 2))),
               .align_mul = bits / 8);

            agx_preprocess_nir_g18g(b.shader);
            struct agx_shader_key key = agx3c_key(true);
            key.no_preamble = true;
            struct agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
            ASSERT_NE(part.binary, nullptr);

            /* Constant-delta native relative shuffles emit a single simdbfly /
             * simdshftup / simdshftdn instead of the 4-broadcast select tree. */
            if (!dynamic) {
               EXPECT_LT(part.info.stats.instrs, 18u);
            } else {
               EXPECT_GT(part.info.stats.instrs, 18u);
            }

            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Agx3cSubgroupReduce, G18GNativeQuadOps)
{
   const nir_intrinsic_op ops[] = {
      nir_intrinsic_quad_broadcast,
      nir_intrinsic_quad_swap_horizontal,
      nir_intrinsic_quad_swap_vertical,
      nir_intrinsic_quad_swap_diagonal,
   };
   for (nir_intrinsic_op op : ops) {
      for (unsigned bits : {16u, 32u}) {
         for (bool dynamic : {false, true}) {
            if (dynamic && op != nir_intrinsic_quad_broadcast)
               continue;
            SCOPED_TRACE(op);
            SCOPED_TRACE(bits);
            SCOPED_TRACE(dynamic ? "dynamic" : "const");
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "g18g-quad");
            b.shader->info.workgroup_size[0] = 32;
            b.shader->info.workgroup_size[1] = 1;
            b.shader->info.workgroup_size[2] = 1;
            nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
            nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
            nir_def *x = nir_load_global(
               &b, 1, bits,
               nir_iadd(&b, in_addr,
                        nir_u2u64(&b, nir_ishl_imm(&b, tid, bits == 16 ? 1 : 2))),
               .align_mul = bits / 8);
            nir_def *r = NULL;
            if (op == nir_intrinsic_quad_broadcast) {
               nir_def *lane = dynamic
                                  ? nir_load_preamble(&b, 1, 32, .base = 8)
                                  : nir_imm_int(&b, 2);
               r = nir_quad_broadcast(&b, x, lane);
            } else if (op == nir_intrinsic_quad_swap_horizontal) {
               r = nir_quad_swap_horizontal(&b, x);
            } else if (op == nir_intrinsic_quad_swap_vertical) {
               r = nir_quad_swap_vertical(&b, x);
            } else {
               r = nir_quad_swap_diagonal(&b, x);
            }
            nir_store_global(
               &b, r,
               nir_iadd(&b, out_addr,
                        nir_u2u64(&b, nir_ishl_imm(&b, tid, bits == 16 ? 1 : 2))),
               .align_mul = bits / 8);

            agx_preprocess_nir_g18g(b.shader);
            struct agx_shader_key key = agx3c_key(true);
            key.no_preamble = true;
            struct agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
            ASSERT_NE(part.binary, nullptr);

            /* Native 1-instruction quadshfl/quadbfly compiles far smaller than
             * the multi-broadcast select tree fallback. */
            EXPECT_LT(part.info.stats.instrs, 18u);

            free(part.binary);
            ralloc_free(b.shader);
         }
      }
   }
}

TEST(Agx3cSubgroupReduce, G18GSharedTreeReduceEliminatesSharedMemory)
{
   for (unsigned wg : {32u, 64u}) {
      SCOPED_TRACE(wg);
      nir_builder e2e = build_tree_reduction(wg, false, false, false, false, false);
      agx_preprocess_nir_g18g(e2e.shader);
      struct agx_shader_key key = agx3c_key(true);
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      if (wg == 32u)
         EXPECT_EQ(part.info.local_size, 0u);
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

static void
emit_mem_only_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

TEST(Agx3cSubgroupReduce, Wg64FoldedFinalPairPackedIntAndMemOnlyBarriers)
{
   /* 8x8 workgroup: cross-subgroup stride-32 step followed by strides 16/8/4/2
    * separated by memory-only shared barriers (execution_scope=NONE), and the
    * final stride-1 pair folded directly into an if (tid == 0) consumer block
    * with a vec2 shared load and global store. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-folded-int-tail");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, in_addr, nir_u2u64(&b, off)),
                                  .align_mul = 4);
   nir_store_shared(&b, val, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);

   /* Stride 32 cross-subgroup step: kept as producer. */
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_def *lo32 = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
   nir_def *hi32 = nir_load_shared(&b, 1, 32, off, .base = 128, .align_mul = 4);
   nir_store_shared(&b, nir_iadd(&b, hi32, lo32), off, .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_mem_only_shared_barrier(&b);

   /* Strides 16, 8, 4, 2 separated by memory-only barriers. */
   for (unsigned stride = 16; stride >= 2; stride >>= 1) {
      nir_push_if(&b, nir_ult_imm(&b, tid, stride));
      nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, off, .base = (int)(stride * 4),
                                    .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, hi, lo), off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      if (stride > 2)
         emit_mem_only_shared_barrier(&b);
      else
         emit_shared_barrier(&b);
   }

   /* Final stride-1 pair consumed directly in tid == 0 block. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *pair = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .align_mul = 4);
   nir_def *sum = nir_iadd(&b, nir_channel(&b, pair, 1), nir_channel(&b, pair, 0));
   nir_store_global(&b, sum, out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_shader *e2e_nir = nir_shader_clone(NULL, b.shader);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 folded int tail");

   /* Only initial store (1) and stride-32 loads (2) survive; all 4 mem-only
    * barriers and stride 16..1 shared traffic are eliminated. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
   /* Leading WG barrier survives; trailing WG barrier may survive for non-shared ordering. */
   EXPECT_LE(count_intr(b.shader, nir_intrinsic_barrier), 2u);
   ralloc_free(b.shader);

   agx_preprocess_nir_m5(e2e_nir);
   struct agx_shader_key key = agx3c_key(false);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(e2e_nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(e2e_nir);
}

TEST(Agx3cSubgroupReduce, Wg64FoldedFinalPairDualFminAgxAndAdjacentAtomicWord)
{
   /* Mirrors 8x8 depth extrema: unrelated atomic word 0 plus two 64-word
    * float arrays at words 1 and 65, fmin_agx with preserve:inf,nan,
    * memory-only intermediate barriers, and a vec3 load spanning word 0 and
    * array0[0..1] alongside a vec2 load of array1[0..1]. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-folded-fmin-agx");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 516;
   b.shader->info.shared_element_index_agx = true;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_store_shared(&b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 0, 16),
                    .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_shared_barrier(&b);

   nir_def *v = nir_load_global(
      &b, 2, 32, nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 3))),
      .align_mul = 4);
   nir_shared_atomic(&b, 32, nir_imm_intN_t(&b, 0, 16), nir_channel(&b, v, 0),
                     .base = 0, .atomic_op = nir_atomic_op_umax);

   nir_def *idx0 = nir_u2u16(&b, nir_iadd_imm(&b, tid, 1));
   nir_def *idx1 = nir_u2u16(&b, nir_iadd_imm(&b, tid, 65));
   nir_store_shared(&b, nir_channel(&b, v, 0), idx0, .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   nir_store_shared(&b, nir_channel(&b, v, 1), idx1, .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);

   const unsigned ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;

   /* Stride 32 cross-subgroup step. */
   nir_push_if(&b, nir_ult_imm(&b, tid, 32));
   nir_def *hi0 = nir_load_shared(&b, 1, 32, idx0, .base = 128, .align_mul = 4);
   nir_def *hi1 = nir_load_shared(&b, 1, 32, idx1, .base = 128, .align_mul = 4);
   nir_def *lo0 = nir_load_shared(&b, 1, 32, idx0, .base = 0, .align_mul = 4);
   nir_def *lo1 = nir_load_shared(&b, 1, 32, idx1, .base = 0, .align_mul = 4);
   b.fp_math_ctrl = ctrl;
   nir_def *m0 = nir_fmin_agx(&b, lo0, hi0);
   nir_def *m1 = nir_fmin_agx(&b, lo1, hi1);
   b.fp_math_ctrl = 0;
   nir_store_shared(&b, m0, idx0, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_store_shared(&b, m1, idx1, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   emit_mem_only_shared_barrier(&b);

   for (unsigned stride = 16; stride >= 2; stride >>= 1) {
      nir_push_if(&b, nir_ult_imm(&b, tid, stride));
      nir_def *sh0 = nir_load_shared(&b, 1, 32, idx0, .base = (int)(stride * 4),
                                     .align_mul = 4);
      nir_def *sh1 = nir_load_shared(&b, 1, 32, idx1, .base = (int)(stride * 4),
                                     .align_mul = 4);
      nir_def *sl0 = nir_load_shared(&b, 1, 32, idx0, .base = 0, .align_mul = 4);
      nir_def *sl1 = nir_load_shared(&b, 1, 32, idx1, .base = 0, .align_mul = 4);
      b.fp_math_ctrl = ctrl;
      nir_def *r0 = nir_fmin_agx(&b, sl0, sh0);
      nir_def *r1 = nir_fmin_agx(&b, sl1, sh1);
      b.fp_math_ctrl = 0;
      nir_store_shared(&b, r0, idx0, .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_store_shared(&b, r1, idx1, .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      if (stride > 2)
         emit_mem_only_shared_barrier(&b);
      else
         emit_shared_barrier(&b);
   }

   /* Consumer spans unrelated word 0 + array0[0..1] in one vec3 load. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *w0_and_a0 = nir_load_shared(&b, 3, 32, nir_imm_intN_t(&b, 0, 16),
                                        .base = 0, .align_mul = 4);
   nir_def *a1 = nir_load_shared(&b, 2, 32, nir_imm_intN_t(&b, 65, 16),
                                 .base = 0, .align_mul = 4);
   b.fp_math_ctrl = ctrl;
   nir_def *fin0 = nir_fmin_agx(&b, nir_channel(&b, w0_and_a0, 1),
                                nir_channel(&b, w0_and_a0, 2));
   nir_def *fin1 = nir_fmin_agx(&b, nir_channel(&b, a1, 0),
                                nir_channel(&b, a1, 1));
   b.fp_math_ctrl = 0;
   nir_def *out = nir_vec3(&b, nir_channel(&b, w0_and_a0, 0), fin0, fin1);
   nir_store_global(&b, out, out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg64 folded dual fmin_agx");

   /* 2 arrays * 5 shuffle_xor butterfly steps = 10; 0 nir_reduce (float order
    * and NaN/Inf/-0.0 semantics preserved). */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 0u);
   /* Word 0 init store (1) + initial array stores (2) = 3 stores survive. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 3u);
   /* Stride-32 loads (4) + narrowed scalar word-0 load (1) = 5 loads survive. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 5u);
   /* Word 0 atomic survives. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shared_atomic), 1u);
   /* Two pre-reduction WG barriers + trailing WG barrier (for word 0) = 3;
    * all 4 mem-only intermediate barriers vanish. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 3u);

   /* Verify every emitted fmin_agx inside the shuffle tail kept preserve:inf,nan. */
   unsigned fmin_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fmin_agx) {
               EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl, ctrl);
               fmin_cnt++;
            }
         }
      }
   }
   /* 2 stride-32 fmin_agx + 10 butterfly fmin_agx = 12. */
   EXPECT_EQ(fmin_cnt, 12u);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, Wg64FoldedFinalPairNegativeChecks)
{
   /* Mode 0: extra reader of slot 0 outside the reduction ALU.
    * Mode 1: extra reader of intermediate slot 2.
    * Mode 2: reversed float operand order in final consumer.
    * Mode 3: mismatched fp_math_ctrl in final consumer. */
   for (unsigned mode = 0; mode < 4; mode++) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wg64-folded-neg");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 256;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_def *val = nir_load_global(&b, 1, 32,
                                     nir_iadd(&b, in_addr, nir_u2u64(&b, off)),
                                     .align_mul = 4);
      nir_store_shared(&b, val, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      emit_shared_barrier(&b);

      const unsigned ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_def *lo32 = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
      nir_def *hi32 = nir_load_shared(&b, 1, 32, off, .base = 128, .align_mul = 4);
      b.fp_math_ctrl = ctrl;
      nir_def *m32 = nir_fmin_agx(&b, lo32, hi32);
      b.fp_math_ctrl = 0;
      nir_store_shared(&b, m32, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_mem_only_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 2; stride >>= 1) {
         nir_push_if(&b, nir_ult_imm(&b, tid, stride));
         nir_def *lo = nir_load_shared(&b, 1, 32, off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, off, .base = (int)(stride * 4),
                                       .align_mul = 4);
         b.fp_math_ctrl = ctrl;
         nir_def *m = nir_fmin_agx(&b, lo, hi);
         b.fp_math_ctrl = 0;
         nir_store_shared(&b, m, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         if (stride > 2)
            emit_mem_only_shared_barrier(&b);
         else
            emit_shared_barrier(&b);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *pair = nir_load_shared(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 0, .align_mul = 4);
      b.fp_math_ctrl = (mode == 3) ? 0 : ctrl;
      nir_def *res =
         (mode == 2)
            ? nir_fmin_agx(&b, nir_channel(&b, pair, 1), nir_channel(&b, pair, 0))
            : nir_fmin_agx(&b, nir_channel(&b, pair, 0), nir_channel(&b, pair, 1));
      b.fp_math_ctrl = 0;
      if (mode == 0)
         res = nir_fadd(&b, res, nir_channel(&b, pair, 0));
      if (mode == 1) {
         nir_def *slot2 = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 8),
                                          .base = 0, .align_mul = 4);
         res = nir_fadd(&b, res, slot2);
      }
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "wg64 folded negative");
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, SharedElementIndexByteAddressedAtomicAliasesReduction)
{
   /* shared_element_index_agx only converts load_shared/store_shared to element
    * indices; shared_atomic remains byte-addressed. A 32-bit shared_atomic at
    * byte offset 64 aliases slot 16 of a 32-word reduction buffer [0, 128), so
    * the pass must not delete the reduction stores or barriers. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared-elem-idx-atomic-alias");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;
   b.shader->info.shared_element_index_agx = true;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *idx = nir_u2u16(&b, tid);

   nir_def *val = nir_load_global(
      &b, 1, 32, nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
      .align_mul = 4);
   /* Reduction array occupies bytes [128, 256) (slots 0..31 at base=128). */
   nir_store_shared(&b, val, idx, .base = 128, .write_mask = 0x1, .align_mul = 4);
   emit_shared_barrier(&b);

   for (unsigned stride = 16; stride >= 1; stride >>= 1) {
      nir_push_if(&b, nir_ult_imm(&b, tid, stride));
      nir_def *lo = nir_load_shared(&b, 1, 32, idx, .base = 128, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, idx, .base = 128 + (int)(stride * 4),
                                    .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), idx, .base = 128,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
   }

   /* Byte-addressed atomic at byte offset 132 (slot 1 inside [128, 136) for
    * every stride >= 1, whereas mistakenly scaling by 4 would place it at
    * byte offset 528, completely outside [128, 256)). */
   nir_def *atom = nir_shared_atomic(&b, 32, nir_imm_intN_t(&b, 132, 16), val,
                                     .base = 0, .atomic_op = nir_atomic_op_iadd);

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_intN_t(&b, 0, 16),
                                  .base = 128, .align_mul = 4);
   nir_store_global(&b, nir_iadd(&b, res, atom), out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   unsigned stores_before = count_intr(b.shader, nir_intrinsic_store_shared);
   unsigned barriers_before = count_intr(b.shader, nir_intrinsic_barrier);

   EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
   nir_validate_shader(b.shader, "shared elem idx atomic alias");
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), stores_before);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), barriers_before);
   ralloc_free(b.shader);
}

TEST(Agx3cSubgroupReduce, SinkInvertedSingleLaneSelectAndFastOuts)
{
   /* 1. Inverted polarity: bcsel(tid != 0, fallback, expensive_cone) must sink
    *    the private cone into if (!(tid != 0)) with then=cone, else=fallback. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "single-lane-inverted");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *acc = x;
      for (unsigned i = 0; i < 16; i++)
         acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));

      nir_def *not0 = nir_ine_imm(&b, tid, 0);
      nir_def *fallback = nir_imm_float(&b, 0.0f);
      nir_def *sel = nir_bcsel(&b, not0, fallback, acc);
      nir_store_global(
         &b, sel, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
         .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_sink_single_lane_select(b.shader));
      nir_validate_shader(b.shader, "sink inverted wg64");

      nir_if *nif = NULL;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      foreach_list_typed(nir_cf_node, n, node, &impl->body) {
         if (n->type == nir_cf_node_if)
            nif = nir_cf_node_as_if(n);
      }
      ASSERT_NE(nif, nullptr);

      /* Verify branch condition is !(tid != 0) and the cone moved into then. */
      nir_instr *ci = nir_def_instr(nif->condition.ssa);
      ASSERT_EQ(ci->type, nir_instr_type_alu);
      EXPECT_EQ(nir_instr_as_alu(ci)->op, nir_op_inot);
      EXPECT_EQ(nir_instr_as_alu(ci)->src[0].src.ssa, not0);

      unsigned ffma_in_then = 0;
      nir_foreach_instr(instr, nir_if_first_then_block(nif)) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ffma)
            ffma_in_then++;
      }
      EXPECT_EQ(ffma_in_then, 16u);

      /* Verify merge phi maps then -> acc and else -> fallback. */
      nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
      nir_phi_instr *phi = NULL;
      nir_foreach_phi(p, merge)
         phi = p;
      ASSERT_NE(phi, nullptr);
      nir_phi_src *ts = nir_phi_get_src_from_block(phi, nir_if_first_then_block(nif));
      nir_phi_src *es = nir_phi_get_src_from_block(phi, nir_if_first_else_block(nif));
      ASSERT_NE(ts, nullptr);
      ASSERT_NE(es, nullptr);
      EXPECT_EQ(ts->src.ssa, acc);
      EXPECT_EQ(es->src.ssa, fallback);
      ralloc_free(b.shader);
   }

   /* 2. Negative control: bcsel(tid != 0, expensive_cone, fallback) has the
    *    expensive cone on the ALL-OTHER-LANES arm, so it must NOT sink. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "single-lane-inverted-neg");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *acc = x;
      for (unsigned i = 0; i < 16; i++)
         acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));

      nir_def *sel =
         nir_bcsel(&b, nir_ine_imm(&b, tid, 0), acc, nir_imm_float(&b, 0.0f));
      nir_store_global(
         &b, sel, nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
         .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Fast-outs: compute shaders without shared-barrier/if or single-lane
    *    bcsel must skip nir_divergence_analysis() cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "subgroup-reduce-fastouts");
      b.shader->info.internal = false;
      b.shader->info.shared_size = 256;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *v = nir_load_global(
         &b, 1, 32, nir_iadd(&b, addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
         .align_mul = 4);
      nir_store_shared(&b, v, nir_u2u16(&b, tid), .write_mask = 0x1, .align_mul = 4);
      nir_store_global(&b, nir_iadd_imm(&b, v, 1), addr, .align_mul = 4);
      nir_validate_shader(b.shader, "before subgroup reduce fastouts");

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_sink_single_lane_select(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, WrappedReaderOfReducedSlotsRefused)
{
   /* Invocations 16 to 31 read slot tid - 16 through an offset that wraps. It
    * must not pass for an access far past the reduced slots. */
   for (bool wrapped : {false, true}) {
      SCOPED_TRACE(wrapped);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tree-reduce-wrapped-reader");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 128;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, tid, 2);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, true);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *total = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                       .align_mul = 4);
      nir_store_global(&b, total, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      if (wrapped) {
         nir_push_if(&b, nir_uge_imm(&b, tid, 16));
         nir_def *slot = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, -64),
                                         .base = 0, .align_mul = 4);
         nir_store_global(&b, slot, nir_iadd(&b, out_addr, nir_u2u64(&b, off)),
                          .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      nir_validate_shader(b.shader, "tree reduction with a wrapped reader");
      EXPECT_EQ(agx_nir_opt_shared_tree_reduce(b.shader), !wrapped);
      nir_validate_shader(b.shader, "after the tree reduction");
      ralloc_free(b.shader);
   }
}

/* Flat reductions: agx_nir_opt_shared_flat_reduce(). */

static constexpr uint64_t SIM_INPUT = UINT64_C(1) << 32;
static constexpr uint64_t SIM_OUTPUT = UINT64_C(2) << 32;

/* Runs a compute shader for every invocation of one workgroup. Subgroup 0 runs
 * up to each top-level workgroup barrier before subgroup 1 starts, so a load
 * that has lost its barrier reads the initial garbage. */
class workgroup_sim {
 public:
   workgroup_sim(nir_shader *shader, const std::vector<uint32_t> &in)
       : nir(shader), impl(nir_shader_get_entrypoint(shader)), input(in),
         shared(16384, 0xdeadbeef)
   {
      const uint16_t *wg = nir->info.workgroup_size;
      invocations = wg[0] * wg[1] * wg[2];
      output.resize(MAX2(16u, invocations * 4u));
      last_pred.resize(invocations, nullptr);
      nir_index_ssa_defs(impl);
      values.resize(impl->ssa_alloc);
   }

   std::vector<uint32_t> run()
   {
      struct step {
         nir_instr *instr;
         nir_if *nif;
      };
      std::vector<step> steps;
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if) {
            steps.push_back({nullptr, nir_cf_node_as_if(node)});
            continue;
         }
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            steps.push_back({instr, nullptr});
      }

      for (size_t begin = 0, end; begin < steps.size(); begin = end) {
         end = begin + 1;
         while (end < steps.size() && !is_rendezvous(steps[end - 1].instr))
            end++;
         for (unsigned first = 0; first < invocations; first += 32) {
            const uint32_t mask = BITFIELD_MASK(MIN2(invocations - first, 32));
            for (size_t i = begin; i < end; i++) {
               if (steps[i].nif)
                  exec_if(steps[i].nif, first, mask);
               else
                  exec(steps[i].instr, first, mask);
            }
         }
      }
      return output;
   }

 private:
   static bool is_rendezvous(const nir_instr *instr)
   {
      if (!instr || instr->type != nir_instr_type_intrinsic)
         return false;
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP;
   }

   nir_const_value &value(const nir_def *def, unsigned c, unsigned lane)
   {
      std::vector<nir_const_value> &v = values[def->index];
      if (v.empty())
         v.resize(def->num_components * invocations);
      return v[lane * def->num_components + c];
   }

   uint64_t read(const nir_src &src, unsigned c, unsigned lane)
   {
      return nir_const_value_as_uint(value(src.ssa, c, lane),
                                     src.ssa->bit_size);
   }

   void write(const nir_def *def, unsigned c, unsigned lane, uint64_t v)
   {
      value(def, c, lane) = nir_const_value_for_raw_uint(v, def->bit_size);
   }

   static uint32_t &word(std::vector<uint32_t> &memory, uint64_t byte)
   {
      EXPECT_EQ(byte % 4, 0u);
      EXPECT_LT(byte / 4, memory.size());
      return memory[(byte / 4) % memory.size()];
   }

   uint64_t shared_byte(const nir_intrinsic_instr *intr, const nir_src &index,
                        unsigned lane)
   {
      const unsigned unit = nir->info.shared_element_index_agx ? 4 : 1;
      return nir_intrinsic_base(intr) +
             uint64_t((uint16_t)read(index, 0, lane)) * unit;
   }

   void exec_list(struct exec_list *list, unsigned first, uint32_t mask)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            exec_if(nir_cf_node_as_if(node), first, mask);
            continue;
         }
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            EXPECT_FALSE(is_rendezvous(instr)) << "nested barrier";
            exec(instr, first, mask);
         }
      }
   }

   void exec_if(nir_if *nif, unsigned first, uint32_t mask)
   {
      uint32_t taken = 0;
      u_foreach_bit(l, mask) {
         if (read(nif->condition, 0, first + l))
            taken |= BITFIELD_BIT(l);
      }
      if (taken)
         exec_list(&nif->then_list, first, taken);
      if (mask & ~taken)
         exec_list(&nif->else_list, first, mask & ~taken);
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      u_foreach_bit(l, mask)
         last_pred[first + l] =
            (taken & BITFIELD_BIT(l)) ? then_last : else_last;
   }

   void exec(nir_instr *instr, unsigned first, uint32_t mask)
   {
      switch (instr->type) {
      case nir_instr_type_undef: {
         nir_undef_instr *u = nir_instr_as_undef(instr);
         u_foreach_bit(l, mask) {
            for (unsigned c = 0; c < u->def.num_components; c++)
               write(&u->def, c, first + l, 0);
         }
         break;
      }
      case nir_instr_type_phi: {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         u_foreach_bit(l, mask) {
            nir_foreach_phi_src(ps, phi) {
               if (ps->pred == last_pred[first + l]) {
                  for (unsigned c = 0; c < phi->def.num_components; c++)
                     value(&phi->def, c, first + l) =
                        value(ps->src.ssa, c, first + l);
                  break;
               }
            }
         }
         break;
      }
      case nir_instr_type_load_const: {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         u_foreach_bit(l, mask) {
            for (unsigned c = 0; c < lc->def.num_components; c++)
               value(&lc->def, c, first + l) = lc->value[c];
         }
         break;
      }
      case nir_instr_type_alu:
         u_foreach_bit(l, mask)
            exec_alu(nir_instr_as_alu(instr), first + l);
         break;
      case nir_instr_type_intrinsic:
         exec_intrinsic(nir_instr_as_intrinsic(instr), first, mask);
         break;
      default:
         ADD_FAILURE() << "unexpected instruction type " << instr->type;
      }
   }

   void exec_alu(const nir_alu_instr *alu, unsigned lane)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      unsigned bits =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS] = {};
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS] = {};
      for (unsigned i = 0; i < info->num_inputs; i++) {
         const nir_def *def = alu->src[i].src.ssa;
         if (!bits && !nir_alu_type_get_type_size(info->input_types[i]))
            bits = def->bit_size;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); c++)
            src[i][c] = value(def, alu->src[i].swizzle[c], lane);
         srcs[i] = src[i];
      }
      nir_const_value dst[NIR_MAX_VEC_COMPONENTS] = {};
      nir_eval_const_opcode(alu->op, dst, nullptr, alu->def.num_components,
                            bits ? bits : 32, srcs, 0);
      for (unsigned c = 0; c < alu->def.num_components; c++)
         value(&alu->def, c, lane) = dst[c];
   }

   void exec_intrinsic(nir_intrinsic_instr *intr, unsigned first, uint32_t mask)
   {
      if (intr->intrinsic == nir_intrinsic_reduce) {
         exec_reduce(intr, first, mask);
         return;
      }
      if (intr->intrinsic == nir_intrinsic_shuffle_xor) {
         u_foreach_bit(l, mask) {
            const unsigned src_lane =
               first + (l ^ (unsigned)read(intr->src[1], 0, first + l));
            for (unsigned c = 0; c < intr->def.num_components; c++)
               value(&intr->def, c, first + l) =
                  value(intr->src[0].ssa, c, src_lane);
         }
         return;
      }

      u_foreach_bit(l, mask) {
         const unsigned lane = first + l;
         switch (intr->intrinsic) {
         case nir_intrinsic_barrier:
            break;
         case nir_intrinsic_load_local_invocation_id: {
            const uint16_t *wg = nir->info.workgroup_size;
            write(&intr->def, 0, lane, lane % wg[0]);
            write(&intr->def, 1, lane, (lane / wg[0]) % wg[1]);
            write(&intr->def, 2, lane, lane / (wg[0] * wg[1]));
            break;
         }
         case nir_intrinsic_load_local_invocation_index:
            write(&intr->def, 0, lane, lane);
            break;
         case nir_intrinsic_load_subgroup_id:
            write(&intr->def, 0, lane, lane / 32);
            break;
         case nir_intrinsic_load_subgroup_invocation:
            write(&intr->def, 0, lane, lane % 32);
            break;
         case nir_intrinsic_load_preamble:
            write(&intr->def, 0, lane,
                  nir_intrinsic_base(intr) == 0 ? SIM_INPUT : SIM_OUTPUT);
            break;
         case nir_intrinsic_load_global:
            for (unsigned c = 0; c < intr->def.num_components; c++) {
               write(
                  &intr->def, c, lane,
                  word(input, read(intr->src[0], 0, lane) - SIM_INPUT + c * 4));
            }
            break;
         case nir_intrinsic_store_global:
            for (unsigned c = 0; c < intr->src[0].ssa->num_components; c++) {
               word(output, read(intr->src[1], 0, lane) - SIM_OUTPUT + c * 4) =
                  read(intr->src[0], c, lane);
            }
            break;
         case nir_intrinsic_load_shared:
            for (unsigned c = 0; c < intr->def.num_components; c++) {
               write(
                  &intr->def, c, lane,
                  word(shared, shared_byte(intr, intr->src[0], lane) + c * 4));
            }
            break;
         case nir_intrinsic_store_shared:
            for (unsigned c = 0; c < intr->src[0].ssa->num_components; c++) {
               word(shared, shared_byte(intr, intr->src[1], lane) + c * 4) =
                  read(intr->src[0], c, lane);
            }
            break;
         default:
            ADD_FAILURE() << "unexpected intrinsic "
                          << nir_intrinsic_infos[intr->intrinsic].name;
            return;
         }
      }
   }

   void exec_reduce(nir_intrinsic_instr *intr, unsigned first, uint32_t mask);

   nir_shader *nir;
   nir_function_impl *impl;
   std::vector<uint32_t> input, output, shared;
   std::vector<std::vector<nir_const_value>> values;
   std::vector<const nir_block *> last_pred;
   unsigned invocations;
};

static uint32_t
combine(nir_op op, uint32_t a, uint32_t b)
{
   switch (op) {
   case nir_op_iadd:
      return a + b;
   case nir_op_ixor:
      return a ^ b;
   case nir_op_iand:
      return a & b;
   case nir_op_ior:
      return a | b;
   case nir_op_imin:
      return (int32_t)a < (int32_t)b ? a : b;
   case nir_op_imax:
      return (int32_t)a > (int32_t)b ? a : b;
   case nir_op_umin:
      return a < b ? a : b;
   case nir_op_umax:
      return a > b ? a : b;
   default:
      ADD_FAILURE() << "unexpected reduction " << nir_op_infos[op].name;
      return 0;
   }
}

/* The value that leaves the other operand unchanged. */
static uint32_t
identity(nir_op op)
{
   switch (op) {
   case nir_op_iand:
   case nir_op_umin:
      return UINT32_MAX;
   case nir_op_imin:
      return INT32_MAX;
   case nir_op_imax:
      return (uint32_t)INT32_MIN;
   default:
      return 0;
   }
}

void
workgroup_sim::exec_reduce(nir_intrinsic_instr *intr, unsigned first,
                           uint32_t mask)
{
   const nir_op op = (nir_op)nir_intrinsic_reduction_op(intr);
   EXPECT_EQ(nir_intrinsic_cluster_size(intr), 0u);
   uint32_t total = identity(op);
   u_foreach_bit(l, mask)
      total = combine(op, total, read(intr->src[0], 0, first + l));
   u_foreach_bit(l, mask)
      write(&intr->def, 0, first + l, total);
}

static const nir_op flat_ops[] = {
   nir_op_iadd, nir_op_ixor, nir_op_iand, nir_op_ior,
   nir_op_imin, nir_op_imax, nir_op_umin, nir_op_umax,
};

static bool
is_idempotent(nir_op op)
{
   return op != nir_op_iadd && op != nir_op_ixor;
}

/* How the consumer reads the slot of its own invocation. */
enum flat_own_value {
   OWN_LOADED,      /* from shared memory, like the others */
   OWN_STORED,      /* the value it stored */
   OWN_LOADED_TWICE /* both, which only an idempotent operation allows */
};

/* Where the stored value comes from. */
enum flat_source {
   FROM_MEMORY,
   FROM_CONSTANT,
   FROM_UNIFORM,
};

struct flat_shape {
   unsigned wg[3] = {64, 1, 1};
   nir_op op = nir_op_iadd;
   unsigned lane = 0;     /* the consumer */
   unsigned base = 0;     /* first slot, in bytes */
   unsigned width = 1;    /* slots per load */
   bool elements = false; /* 16-bit element indices instead of byte offsets */
   enum flat_own_value own = OWN_LOADED;
   enum flat_source source = FROM_MEMORY;

   unsigned invocations() const
   {
      return wg[0] * wg[1] * wg[2];
   }
};

static nir_builder
flat_shader(const flat_shape &s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "flat-reduce");
   b.shader->info.internal = false;
   for (unsigned i = 0; i < 3; i++)
      b.shader->info.workgroup_size[i] = s.wg[i];
   b.shader->info.shared_element_index_agx = s.elements;
   b.shader->info.shared_size = s.base + s.invocations() * 4;
   return b;
}

static nir_def *
flat_input(nir_builder *b, unsigned first_word = 0)
{
   nir_def *word =
      nir_iadd_imm(b, nir_load_local_invocation_index(b), first_word);
   nir_def *in = nir_load_preamble(b, 1, 64, .base = 0);
   nir_def *addr = nir_iadd(b, in, nir_u2u64(b, nir_ishl_imm(b, word, 2)));
   return nir_load_global(b, 1, 32, addr, .align_mul = 4);
}

static nir_def *
flat_uniform(nir_builder *b)
{
   return nir_load_preamble(b, 1, 32, .base = 8);
}

static void
flat_output(nir_builder *b, unsigned word, nir_def *value)
{
   nir_def *out = nir_load_preamble(b, 1, 64, .base = 4);
   nir_store_global(b, value, nir_iadd_imm(b, out, word * 4), .align_mul = 4);
}

/* The shared address of slot tid + displacement. */
static nir_def *
flat_tid_index(nir_builder *b, const flat_shape &s, int displacement = 0)
{
   nir_def *tid = nir_load_local_invocation_index(b);
   if (s.elements)
      return nir_iadd_imm(b, nir_u2u16(b, tid), (int)s.base / 4 + displacement);
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 2),
                       (int)s.base + displacement * 4);
}

static nir_def *
flat_load_slots(nir_builder *b, const flat_shape &s, unsigned slot,
                unsigned width)
{
   nir_def *index = s.elements ? nir_imm_intN_t(b, s.base / 4 + slot, 16)
                               : nir_imm_int(b, s.base + slot * 4);
   return nir_load_shared(b, width, 32, index, .base = 0, .align_mul = 4);
}

static void
flat_store(nir_builder *b, const flat_shape &s, nir_def *value,
           enum gl_access_qualifier access = (enum gl_access_qualifier)0)
{
   nir_store_shared(b, value, flat_tid_index(b, s), .base = 0, .access = access,
                    .write_mask = 0x1, .align_mul = 4);
}

static nir_def *
flat_total(nir_builder *b, const flat_shape &s, nir_def *stored)
{
   nir_def *acc = s.own == OWN_LOADED_TWICE ? stored : NULL;
   for (unsigned i = 0; i < s.invocations(); i += s.width) {
      nir_def *slots = flat_load_slots(b, s, i, s.width);
      for (unsigned c = 0; c < s.width; c++) {
         nir_def *v = s.own == OWN_STORED && i + c == s.lane
                         ? stored
                         : nir_channel(b, slots, c);
         acc = acc ? nir_build_alu2(b, s.op, acc, v) : v;
      }
   }
   return acc;
}

static nir_shader *
build_flat_reduction(const flat_shape &s)
{
   nir_builder b = flat_shader(s);
   nir_def *value = s.source == FROM_MEMORY     ? flat_input(&b)
                    : s.source == FROM_CONSTANT ? nir_imm_int(&b, 3)
                                                : flat_uniform(&b);
   flat_store(&b, s, value);
   emit_shared_barrier(&b);
   nir_push_if(&b,
               nir_ieq_imm(&b, nir_load_local_invocation_index(&b), s.lane));
   flat_output(&b, 0, flat_total(&b, s, value));
   nir_pop_if(&b, NULL);
   nir_validate_shader(b.shader, "flat reduction");
   return b.shader;
}

/* Inputs for which every slot matters: arbitrary values, and one slot at a time
 * that differs from the identity. */
static std::vector<std::vector<uint32_t>>
flat_inputs(nir_op op, unsigned lane, unsigned n)
{
   std::vector<std::vector<uint32_t>> inputs(1, std::vector<uint32_t>(n));
   uint32_t seed = 0x9e3779b9;
   for (uint32_t &v : inputs[0]) {
      seed = seed * 1664525 + 1013904223;
      v = seed;
   }
   for (unsigned slot : {0u, lane, n / 2 - 1, n / 2, n - 1}) {
      inputs.emplace_back(n, identity(op));
      inputs.back()[slot] = 0x5a5a1234;
   }
   return inputs;
}

static void
expect_flat_reduction(const flat_shape &s)
{
   const unsigned n = s.invocations();
   SCOPED_TRACE(testing::Message()
                << nir_op_infos[s.op].name << ", " << n << " invocations, lane "
                << s.lane << ", base " << s.base << ", width " << s.width
                << ", own " << s.own << ", elements " << s.elements);

   nir_shader *before = build_flat_reduction(s);
   nir_shader *after = nir_shader_clone(NULL, before);
   EXPECT_TRUE(agx_nir_opt_shared_flat_reduce(after));
   nir_validate_shader(after, "flat reduction lowered");

   /* One subgroup needs no shared memory. Several store one value each. */
   const unsigned partials = n > 32 ? n / 32 : 0;
   EXPECT_EQ(count_intr(after, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(after, nir_intrinsic_store_shared), partials ? 1u : 0u);
   EXPECT_EQ(count_intr(after, nir_intrinsic_load_shared),
             DIV_ROUND_UP(partials, 4));
   EXPECT_EQ(count_intr(after, nir_intrinsic_barrier), partials ? 1u : 0u);
   EXPECT_EQ(after->info.shared_size, partials ? before->info.shared_size : 0u);
   EXPECT_FALSE(agx_nir_opt_shared_flat_reduce(after)) << "matched its output";

   for (const std::vector<uint32_t> &input : flat_inputs(s.op, s.lane, n)) {
      uint32_t expected = identity(s.op);
      for (uint32_t v : input)
         expected = combine(s.op, expected, v);
      EXPECT_EQ(workgroup_sim(before, input).run()[0], expected);
      EXPECT_EQ(workgroup_sim(after, input).run()[0], expected);
   }

   ralloc_free(before);
   ralloc_free(after);
}

TEST(AGXSharedFlatReduce, KeepsTheTotal)
{
   /* Partial, full, and several subgroups, not only powers of two. */
   const unsigned sizes[][3] = {
      {4, 1, 1}, {12, 1, 1}, {8, 4, 1}, {8, 8, 1}, {96, 1, 1}, {16, 16, 1},
   };
   for (const auto &wg : sizes) {
      for (nir_op op : flat_ops) {
         for (bool elements : {false, true}) {
            flat_shape s;
            memcpy(s.wg, wg, sizeof(s.wg));
            s.op = op;
            s.elements = elements;
            s.width = elements ? 4 : 1;
            for (unsigned lane : {0u, s.invocations() - 1}) {
               s.lane = lane;
               s.base = lane ? 64 : 0;
               for (enum flat_own_value own :
                    {OWN_LOADED, OWN_STORED, OWN_LOADED_TWICE}) {
                  if (own == OWN_LOADED_TWICE && !is_idempotent(op))
                     continue;
                  s.own = own;
                  expect_flat_reduction(s);
               }
            }
         }
      }
   }

   /* The largest workgroup. */
   flat_shape s;
   s.wg[0] = 1024;
   s.width = 4;
   s.elements = true;
   expect_flat_reduction(s);
}

TEST(AGXSharedFlatReduce, LowersEachArrayOfAShader)
{
   /* The partial results of the first array must not look like they might
    * overwrite the second. */
   for (unsigned n : {32u, 128u}) {
      for (bool elements : {false, true}) {
         SCOPED_TRACE(testing::Message() << n << ", elements " << elements);
         flat_shape sum, bits;
         sum.wg[0] = bits.wg[0] = n;
         sum.elements = bits.elements = elements;
         bits.op = nir_op_ior;
         bits.base = n * 4;

         nir_builder b = flat_shader(bits);
         nir_def *x = flat_input(&b), *y = flat_input(&b, n);
         flat_store(&b, sum, x);
         flat_store(&b, bits, y);
         emit_shared_barrier(&b);
         nir_push_if(&b,
                     nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
         flat_output(&b, 0, flat_total(&b, sum, x));
         flat_output(&b, 1, flat_total(&b, bits, y));
         nir_pop_if(&b, NULL);

         EXPECT_TRUE(agx_nir_opt_shared_flat_reduce(b.shader));
         nir_validate_shader(b.shader, "two flat reductions");
         const unsigned shared = n > 32 ? 2 : 0;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), shared);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), shared);

         std::vector<uint32_t> input(2 * n);
         uint32_t expected[2] = {0, 0};
         for (unsigned i = 0; i < n; i++) {
            input[i] = i * 0x01000193;
            input[n + i] = BITFIELD_BIT(i % 31);
            expected[0] += input[i];
            expected[1] |= input[n + i];
         }
         const std::vector<uint32_t> out = workgroup_sim(b.shader, input).run();
         EXPECT_EQ(out[0], expected[0]);
         EXPECT_EQ(out[1], expected[1]);
         ralloc_free(b.shader);
      }
   }
}

TEST(AGXSharedFlatReduce, KeepsTheBarrierOtherAccessesNeed)
{
   flat_shape s;
   s.wg[0] = 32;
   nir_builder b = flat_shader(s);
   b.shader->info.shared_size += 4;
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *value = flat_input(&b);

   /* Invocation 7 hands a value to invocation 0 through the word after the
    * slots. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 7));
   nir_store_shared(&b, value, nir_imm_int(&b, 128), .base = 0,
                    .write_mask = 0x1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   flat_store(&b, s, value);
   emit_shared_barrier(&b);
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   flat_output(&b, 0, flat_total(&b, s, value));
   flat_output(&b, 1, flat_load_slots(&b, s, 32, 1));
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_shared_flat_reduce(b.shader));
   nir_validate_shader(b.shader, "flat reduction beside other traffic");
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(b.shader->info.shared_size, 132u);

   std::vector<uint32_t> input(32);
   for (unsigned i = 0; i < 32; i++)
      input[i] = 100 + i;
   const std::vector<uint32_t> out = workgroup_sim(b.shader, input).run();
   EXPECT_EQ(out[0], 3200u + 496u);
   EXPECT_EQ(out[1], 107u);
   ralloc_free(b.shader);
}

TEST(AGXSharedFlatReduce, FollowsUniformBranchesAndInvertedConditions)
{
   for (bool inverted : {false, true}) {
      SCOPED_TRACE(inverted);
      flat_shape s;
      nir_builder b = flat_shader(s);
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ine_imm(&b, flat_uniform(&b), 0));
      nir_def *value = flat_input(&b);
      flat_store(&b, s, value);
      emit_shared_barrier(&b);
      if (inverted) {
         nir_push_if(&b, nir_ine_imm(&b, tid, 0));
         nir_push_else(&b, NULL);
      } else {
         nir_push_if(&b, nir_ult_imm(&b, tid, 1));
      }
      flat_output(&b, 0, flat_total(&b, s, value));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_flat_reduce(b.shader));
      nir_validate_shader(b.shader, "nested flat reduction");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      ralloc_free(b.shader);
   }
}

enum flat_refusal {
   REFUSE_NOTHING, /* the shader the others change in one way */
   REFUSE_REPEATED_SLOT,
   REFUSE_MISSING_SLOT,
   REFUSE_OTHER_VALUE,
   REFUSE_EXTRA_OPERAND,
   REFUSE_MIXED_OPS,
   REFUSE_FLOAT_OP,
   REFUSE_SLOT_USED_ELSEWHERE,
   REFUSE_PARTIAL_TOTAL_USED_ELSEWHERE,
   REFUSE_OTHER_WRITER,
   REFUSE_OTHER_READER,
   REFUSE_ATOMIC,
   REFUSE_UNKNOWN_READER,
   REFUSE_WRAPPED_BYTE_READER,
   REFUSE_WRAPPED_ELEMENT_READER,
   REFUSE_DIVERGENT_STORE,
   REFUSE_SEVERAL_CONSUMERS,
   REFUSE_LOOP,
   REFUSE_LATE_BARRIER,
   REFUSE_SUBGROUP_BARRIER,
   REFUSE_VOLATILE_STORE,
   REFUSE_PARTIAL_LAST_SUBGROUP,
   REFUSE_VARIABLE_SIZE,
   NUM_REFUSALS,
};

static nir_shader *
build_refused_flat_reduction(enum flat_refusal why)
{
   flat_shape s;
   s.elements = why == REFUSE_WRAPPED_ELEMENT_READER;
   s.op = why == REFUSE_FLOAT_OP ? nir_op_fadd : nir_op_iadd;
   if (why == REFUSE_PARTIAL_LAST_SUBGROUP)
      s.wg[0] = 48;

   nir_builder b = flat_shader(s);
   b.shader->info.workgroup_size_variable = why == REFUSE_VARIABLE_SIZE;
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *uniform = flat_uniform(&b);

   nir_loop *loop = why == REFUSE_LOOP ? nir_push_loop(&b) : NULL;
   if (why == REFUSE_DIVERGENT_STORE)
      nir_push_if(&b, nir_ine_imm(&b, tid, 63));

   nir_def *value = flat_input(&b);
   flat_store(&b, s, value,
              why == REFUSE_VOLATILE_STORE ? ACCESS_VOLATILE
                                           : (enum gl_access_qualifier)0);
   if (why == REFUSE_OTHER_WRITER) {
      nir_store_shared(&b, uniform, nir_imm_int(&b, 12), .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
   }
   if (why == REFUSE_SUBGROUP_BARRIER) {
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                  .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   } else if (why != REFUSE_LATE_BARRIER) {
      emit_shared_barrier(&b);
   }

   nir_push_if(&b, why == REFUSE_SEVERAL_CONSUMERS ? nir_ult_imm(&b, tid, 2)
                                                   : nir_ieq_imm(&b, tid, 0));
   nir_def *acc = why == REFUSE_EXTRA_OPERAND ? uniform : NULL;
   nir_def *elsewhere = NULL;
   for (unsigned i = 0; i < s.invocations(); i++) {
      if (why == REFUSE_MISSING_SLOT && i == 17)
         continue;
      nir_def *slot = why == REFUSE_OTHER_VALUE && i == 0
                         ? nir_iadd_imm(&b, value, 1)
                         : flat_load_slots(&b, s, i, 1);
      const nir_op op = why == REFUSE_MIXED_OPS && i == 40 ? nir_op_ixor : s.op;
      acc = acc ? nir_build_alu2(&b, op, acc, slot) : slot;
      if (why == REFUSE_SLOT_USED_ELSEWHERE && i == 5)
         elsewhere = slot;
      if (why == REFUSE_PARTIAL_TOTAL_USED_ELSEWHERE && i == 5)
         elsewhere = acc;
   }
   if (why == REFUSE_REPEATED_SLOT)
      acc = nir_iadd(&b, acc, value);
   if (elsewhere)
      flat_output(&b, 1, elsewhere);
   flat_output(&b, 0, acc);
   nir_pop_if(&b, NULL);

   switch (why) {
   case REFUSE_LATE_BARRIER:
      emit_shared_barrier(&b);
      break;
   case REFUSE_OTHER_READER:
      flat_output(&b, 2, flat_load_slots(&b, s, 3, 1));
      break;
   case REFUSE_ATOMIC:
      nir_shared_atomic(&b, 32, nir_imm_int(&b, 12), value, .base = 0,
                        .atomic_op = nir_atomic_op_iadd);
      break;
   case REFUSE_UNKNOWN_READER:
      flat_output(
         &b, 2, nir_load_shared(&b, 1, 32, uniform, .base = 0, .align_mul = 4));
      break;
   case REFUSE_WRAPPED_BYTE_READER:
   case REFUSE_WRAPPED_ELEMENT_READER:
      /* Reads slot tid - 16 with an offset that wraps. */
      nir_push_if(&b, nir_uge_imm(&b, tid, 16));
      flat_output(&b, 2,
                  nir_load_shared(&b, 1, 32, flat_tid_index(&b, s, -16),
                                  .base = 0, .align_mul = 4));
      nir_pop_if(&b, NULL);
      break;
   default:
      break;
   }

   if (why == REFUSE_DIVERGENT_STORE)
      nir_pop_if(&b, NULL);
   if (loop) {
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
   }
   nir_validate_shader(b.shader, "refused flat reduction");
   return b.shader;
}

TEST(AGXSharedFlatReduce, RefusesWhatItCannotReplace)
{
   for (unsigned why = 0; why < NUM_REFUSALS; why++) {
      SCOPED_TRACE(why);
      nir_shader *nir = build_refused_flat_reduction((enum flat_refusal)why);
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      const nir_intrinsic_op ops[] = {
         nir_intrinsic_load_shared,
         nir_intrinsic_store_shared,
         nir_intrinsic_barrier,
         nir_intrinsic_reduce,
      };
      unsigned before[ARRAY_SIZE(ops)];
      for (unsigned i = 0; i < ARRAY_SIZE(ops); i++)
         before[i] = count_intr(nir, ops[i]);

      nir_metadata_require(impl, nir_metadata_instr_index);
      EXPECT_EQ(agx_nir_opt_shared_flat_reduce(nir), why == REFUSE_NOTHING);
      nir_validate_shader(nir, "after refusing a flat reduction");

      if (why != REFUSE_NOTHING) {
         for (unsigned i = 0; i < ARRAY_SIZE(ops); i++)
            EXPECT_EQ(count_intr(nir, ops[i]), before[i]);
      }

      /* The pass numbers instructions for itself. It must not leave those
       * numbers behind as valid metadata. */
      nir_metadata_require(impl, nir_metadata_instr_index);
      unsigned next = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            EXPECT_GE(instr->index, next);
            next = instr->index + 1;
         }
      }
      ralloc_free(nir);
   }
}

/* Count the instructions of the main shader with this mnemonic. */
static unsigned
count_mnemonic(const struct agx_shader_part *part, enum agx_isa_encoding isa,
               const char *name)
{
   const auto length = isa == AGX_ISA_ENCODING_AGX2    ? agx2_instr_length
                       : isa == AGX_ISA_ENCODING_AGX3B ? agx3b_instr_length
                       : isa == AGX_ISA_ENCODING_AGX3C ? agx3c_instr_length
                                                       : agx3d_instr_length;
   const uint8_t *code = (const uint8_t *)part->binary + part->info.main_offset;
   unsigned count = 0;
   for (size_t off = 0; off < part->info.main_size;) {
      const char *display = NULL;
      const signed len =
         length(code + off, part->info.main_size - off, &display);
      EXPECT_GT(len, 0);
      if (len <= 0)
         break;
      count += display_is(display, name);
      off += len;
   }
   return count;
}

TEST(AGXSharedFlatReduce, CompilesOnEveryISA)
{
   const struct {
      nir_op op;
      enum flat_source source;
      const char *agx3;
   } reductions[] = {
      {nir_op_iadd, FROM_MEMORY, "sRediadd"},
      {nir_op_iadd, FROM_CONSTANT, "sRediadd"},
      {nir_op_iadd, FROM_UNIFORM, "sRediadd"},
      {nir_op_ixor, FROM_MEMORY, "sRedXOR"},
      {nir_op_iand, FROM_MEMORY, "sRedAND"},
      {nir_op_ior, FROM_MEMORY, "sRedOR"},
      {nir_op_imin, FROM_MEMORY, "sRedsmin"},
      {nir_op_imax, FROM_MEMORY, "sRedsmax"},
      {nir_op_umin, FROM_MEMORY, "sRedumin"},
      {nir_op_umax, FROM_MEMORY, "sRedumax"},
   };
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G14X, AGX_CHIP_G15S, AGX_CHIP_G16G,
         AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      const enum agx_isa_encoding isa = agx_chip_isa_encoding(chip);
      for (const auto &reduction : reductions) {
         for (unsigned rows : {4u, 8u}) {
            SCOPED_TRACE(testing::Message()
                         << "chip " << chip << ", "
                         << nir_op_infos[reduction.op].name << ", source "
                         << reduction.source << ", 8x" << rows);
            flat_shape s;
            s.wg[0] = 8;
            s.wg[1] = rows;
            s.op = reduction.op;
            s.source = reduction.source;
            nir_shader *nir = build_flat_reduction(s);
            if (isa == AGX_ISA_ENCODING_AGX2)
               agx_preprocess_nir(nir);
            else if (isa == AGX_ISA_ENCODING_AGX3B)
               agx_preprocess_nir_native(nir, chip);
            else if (isa == AGX_ISA_ENCODING_AGX3C)
               agx_preprocess_nir_m5_chip(nir, chip);
            else
               agx_preprocess_nir_g18g(nir);

            struct agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, chip);
            key.reserved_preamble = 16;
            key.no_preamble = true;
            struct agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
            ASSERT_NE(part.binary, nullptr);
            const char *mnemonic =
               isa == AGX_ISA_ENCODING_AGX2 ? "simd" : reduction.agx3;
            EXPECT_EQ(count_mnemonic(&part, isa, mnemonic), 1u);
            EXPECT_EQ(part.info.local_size, rows == 4 ? 0u : 256u);
            free(part.binary);
            ralloc_free(nir);
         }
      }
   }
}

static unsigned
count_var_deref_intr(const nir_shader *nir, nir_intrinsic_op op,
                     const nir_variable *var)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               n++;
         }
      }
   }
   return n;
}

TEST(Agx3cSubgroupReduce, SharedVar2DLinearizedMixedOpWithSeparateDynamicArray)
{
   /* 8x8x1 workgroup with linearized tid = lid.x + (lid.y << 3), separate
    * dynamically-indexed shared array g_other[64], mixed-op vec4 reduction
    * (fadd, fadd, fadd, fmin) on g_mover[32], trailing WG barrier, all lanes
    * reading g_mover[0], and pre/post non-shared memory traffic. */
   glsl_type_singleton_init_or_ref();
   for (bool with_deref_cast : {false, true}) {
      SCOPED_TRACE(with_deref_cast);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared-var-2d-mixed-op");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *other = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_float_type(), 64, 0), "g_other");
      nir_variable *mover = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_vec4_type(), 32, 0), "g_mover");

      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *tid = nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 1), 3),
                              nir_channel(&b, lid, 0));
      nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *dyn_idx = nir_load_preamble(&b, 1, 32, .base = 8);

      nir_def *v = nir_load_global(
         &b, 4, 32, nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 4))),
         .align_mul = 16);

      /* Separate shared array written before the reduction. */
      nir_deref_instr *other_w =
         nir_build_deref_array(&b, nir_build_deref_var(&b, other), tid);
      nir_store_deref(&b, other_w, nir_channel(&b, v, 0), 0x1);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_deref_instr *m_w =
         nir_build_deref_array(&b, nir_build_deref_var(&b, mover), tid);
      nir_store_deref(&b, m_w, v, 0xf);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_deref_instr *m_var = nir_build_deref_var(&b, mover);
         nir_deref_instr *d_hi = nir_build_deref_array(
            &b, m_var, nir_iadd_imm(&b, tid, stride));
         nir_deref_instr *d_lo = nir_build_deref_array(&b, m_var, tid);
         nir_def *hi = nir_load_deref(&b, d_hi);
         nir_def *lo = nir_load_deref(&b, d_lo);
         nir_def *rx = nir_fadd(&b, nir_channel(&b, lo, 0), nir_channel(&b, hi, 0));
         nir_def *ry = nir_fadd(&b, nir_channel(&b, lo, 1), nir_channel(&b, hi, 1));
         nir_def *rz = nir_fadd(&b, nir_channel(&b, lo, 2), nir_channel(&b, hi, 2));
         b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
         nir_def *rw = nir_fmin(&b, nir_channel(&b, lo, 3), nir_channel(&b, hi, 3));
         b.fp_math_ctrl = 0;
         nir_store_deref(&b, d_lo, nir_vec4(&b, rx, ry, rz, rw), 0xf);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      /* All 64 lanes read mover[0] and dynamically index g_other[dyn_idx]. */
      nir_deref_instr *m0 =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, mover), 0);
      nir_def *mv = nir_load_deref(&b, m0);
      nir_deref_instr *other_r =
         nir_build_deref_array(&b, nir_build_deref_var(&b, other), dyn_idx);
      if (with_deref_cast) {
         other_r = nir_build_deref_cast(&b, &other_r->def, nir_var_mem_shared,
                                        glsl_float_type(), 0);
      }
      nir_def *ov = nir_load_deref(&b, other_r);
      nir_def *out = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, mv, 0), ov),
                              nir_channel(&b, mv, 1), nir_channel(&b, mv, 2),
                              nir_channel(&b, mv, 3));
      nir_store_global(
         &b, out,
         nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 4))),
         .align_mul = 16);

      nir_validate_shader(b.shader, "before shared var tree reduce");
      EXPECT_EQ(agx_nir_opt_shared_var_tree_reduce(b.shader), !with_deref_cast);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "after shared var tree reduce");

      if (!with_deref_cast) {
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 20u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
         EXPECT_EQ(count_var_deref_intr(b.shader, nir_intrinsic_store_deref, mover),
                   1u);
         EXPECT_EQ(count_var_deref_intr(b.shader, nir_intrinsic_load_deref, mover),
                   1u);
      } else {
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 6u);
      }
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}

TEST(Agx3cSubgroupReduce, OneDOnZAxisAndTransposed2DRejected)
{
   for (bool transposed : {false, true}) {
      SCOPED_TRACE(transposed);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         transposed ? "transposed-2d-neg" : "one-d-z-pos");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = transposed ? 8 : 1;
      b.shader->info.workgroup_size[1] = transposed ? 8 : 1;
      b.shader->info.workgroup_size[2] = transposed ? 1 : 32;
      b.shader->info.shared_size = 256;

      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *tid = transposed
                        ? nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 3),
                                   nir_channel(&b, lid, 1))
                        : nir_channel(&b, lid, 2);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      if (transposed) {
         nir_push_if(&b, nir_ult_imm(&b, tid, 32));
         nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      } else {
         nir_store_shared(&b, tid, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
      }
      emit_shared_barrier(&b);
      emit_subgroup0_tree_steps(&b, tid, off, false);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *res = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                     .align_mul = 4);
      nir_store_global(&b, res, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before axis/transposed test");
      EXPECT_EQ(agx_nir_opt_shared_tree_reduce(b.shader), !transposed);
      nir_validate_shader(b.shader, "after axis/transposed test");
      if (!transposed)
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);
      else
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 0u);
      ralloc_free(b.shader);
   }
}

TEST(Agx3cSubgroupReduce, MultiSubgroupTreeCollapseBitExactAndBarrierReduction)
{
   for (unsigned wg : {128u, 256u, 512u, 1024u}) {
      SCOPED_TRACE(wg);
      std::vector<uint32_t> in(wg * 3);
      for (unsigned i = 0; i < wg; i++) {
         /* Non-associative IEEE-754 floats (large cancellations + tiny values)
          * to catch any change in pairwise reduction order. */
         float fx = (i % 7 == 0)   ? 1e16f
                    : (i % 7 == 3) ? -1e16f
                                   : ((float)((int)(i * 19u % 97u) - 48) * 0.125f);
         float fy = ((float)(i + 1) * 1.375f) * ((i & 1) ? -1.0f : 1.0f);
         uint32_t ux, uy;
         memcpy(&ux, &fx, sizeof(ux));
         memcpy(&uy, &fy, sizeof(uy));
         in[i * 3 + 0] = ux;
         in[i * 3 + 1] = uy;
         in[i * 3 + 2] = i * 2654435761u + 17u;
      }

      nir_builder b = build_tree_reduction(wg, false, false, false, false, true);
      const std::vector<uint32_t> ref = workgroup_sim(b.shader, in).run();

      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "multi-subgroup tree reduce");

      /* All log2(wg) + 1 barriers collapse to 1 cross-subgroup WG barrier. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      /* Two native integer reductions (per-subgroup + cross-subgroup). */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
      /* Vec2 float intra-subgroup tail = 2 * 5 = 10 shuffle_xor. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 10u);

      /* Every fadd preserves nir_fp_exact. */
      unsigned exact_fadds = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_fadd) {
               EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl, nir_fp_exact);
               exact_fadds++;
            }
         }
      }
      EXPECT_GT(exact_fadds, 10u);

      const std::vector<uint32_t> got = workgroup_sim(b.shader, in).run();
      EXPECT_EQ(got[0], ref[0]);
      EXPECT_EQ(got[1], ref[1]);
      EXPECT_EQ(got[2], ref[2]);
      ralloc_free(b.shader);
   }
}

static nir_builder
build_int_only_tree_reduction(unsigned wg, bool subgroup_only_bar,
                              bool use_prod_if, unsigned prod_bound)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "int-tree-reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = prod_bound * 4;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *v = nir_load_global(
      &b, 1, 32, nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
      .align_mul = 4);
   nir_def *off = nir_ishl_imm(&b, tid, 2);

   if (use_prod_if)
      nir_push_if(&b, nir_ult_imm(&b, tid, prod_bound));
   nir_store_shared(&b, v, off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   if (use_prod_if)
      nir_pop_if(&b, NULL);

   if (subgroup_only_bar) {
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                  .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   } else {
      emit_shared_barrier(&b);
   }

   for (unsigned stride = prod_bound / 2; stride >= 1; stride >>= 1) {
      nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                    : nir_ult_imm(&b, tid, stride);
      nir_push_if(&b, cond);
      nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
      nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                      : nir_iadd_imm(&b, off, stride * 4);
      nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
      nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), lo_off, .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);
   }

   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   nir_def *res =
      nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
   nir_store_global(&b, res, out_addr, .align_mul = 4);
   nir_pop_if(&b, NULL);
   return b;
}

TEST(Agx3cSubgroupReduce, MultiSubgroupIntOnlyCompactsSharedSizeAndCompilesAcrossISAs)
{
   std::vector<uint32_t> in(256);
   for (unsigned i = 0; i < 256; i++)
      in[i] = i * 37u + 13u;

   nir_builder b = build_int_only_tree_reduction(256, false, false, 256);
   const std::vector<uint32_t> ref = workgroup_sim(b.shader, in).run();

   EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "wg256 int hierarchical reduce");

   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_shared), 1u);
   /* 8 subgroups * 4 bytes = 32 bytes (down from 1024 bytes). */
   EXPECT_EQ(b.shader->info.shared_size, 32u);

   const std::vector<uint32_t> got = workgroup_sim(b.shader, in).run();
   EXPECT_EQ(got[0], ref[0]);
   ralloc_free(b.shader);

   /* End-to-end compile across AGX3B, AGX3C, and AGX3D. */
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_builder e2e = build_int_only_tree_reduction(256, false, false, 256);
      const enum agx_isa_encoding isa = agx_chip_isa_encoding(chip);
      if (isa == AGX_ISA_ENCODING_AGX3B)
         agx_preprocess_nir_native(e2e.shader, chip);
      else if (isa == AGX_ISA_ENCODING_AGX3C)
         agx_preprocess_nir_m5_chip(e2e.shader, chip);
      else
         agx_preprocess_nir_g18g(e2e.shader);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_LE(part.info.local_size, 32u);
      EXPECT_EQ(count_mnemonic(&part, isa, "sRediadd"), 2u);
      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

TEST(Agx3cSubgroupReduce, MultiSubgroupAllLanesSlot0ProdIfDerefAndNegativeSafety)
{
   /* All lanes read slot 0 (wg = 128): preserves slot-0 publish + trailing barrier. */
   {
      std::vector<uint32_t> in(128 * 3);
      for (unsigned i = 0; i < 128; i++) {
         float f = (float)(i + 1) * 0.5f;
         uint32_t u;
         memcpy(&u, &f, sizeof(u));
         in[i * 3 + 0] = u;
         in[i * 3 + 1] = u;
         in[i * 3 + 2] = i + 1;
      }
      nir_builder b = build_tree_reduction(128, false, false, true, false, true);
      const std::vector<uint32_t> ref = workgroup_sim(b.shader, in).run();
      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg128 all lanes slot 0");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 2u);
      const std::vector<uint32_t> got = workgroup_sim(b.shader, in).run();
      for (unsigned lane = 0; lane < 128; lane++) {
         EXPECT_EQ(got[lane * 3 + 0], ref[lane * 3 + 0]);
         EXPECT_EQ(got[lane * 3 + 1], ref[lane * 3 + 1]);
         EXPECT_EQ(got[lane * 3 + 2], ref[lane * 3 + 2]);
      }
      ralloc_free(b.shader);
   }

   /* prod_if (if (tid < 128) inside wg=256): collapses to 1 barrier + 2 reduces. */
   {
      std::vector<uint32_t> in(256);
      for (unsigned i = 0; i < 256; i++)
         in[i] = i * 11u + 3u;
      nir_builder b = build_int_only_tree_reduction(256, false, true, 128);
      const std::vector<uint32_t> ref = workgroup_sim(b.shader, in).run();
      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wg256 prod_if 128");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
      const std::vector<uint32_t> got = workgroup_sim(b.shader, in).run();
      EXPECT_EQ(got[0], ref[0]);
      ralloc_free(b.shader);
   }

   /* Negative: cross-subgroup step barrier with only SCOPE_SUBGROUP refuses
    * multi-subgroup collapse (only the intra-subgroup tid<32 tail can lower,
    * keeping the cross-subgroup barriers and 1 reduce instead of 2). */
   {
      nir_builder b = build_int_only_tree_reduction(128, true, false, 128);
      agx_nir_opt_shared_tree_reduce(b.shader);
      nir_validate_shader(b.shader, "subgroup-only barrier negative");
      EXPECT_GE(count_intr(b.shader, nir_intrinsic_barrier), 2u);
      EXPECT_LE(count_intr(b.shader, nir_intrinsic_reduce), 1u);
      ralloc_free(b.shader);
   }

   /* Negative: live intermediate slot read in wg=128 refused. */
   {
      nir_builder b = build_tree_reduction(128, true, false, false, false, false);
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
      ralloc_free(b.shader);
   }

   /* deref_mode (agx_nir_opt_shared_var_tree_reduce) on wg=128. */
   glsl_type_singleton_init_or_ref();
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shared-var-wg128");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *arr = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 128, 0), "s_sum");
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_deref_instr *w0 =
         nir_build_deref_array(&b, nir_build_deref_var(&b, arr), tid);
      nir_store_deref(&b, w0, nir_iadd_imm(&b, tid, 1), 0x1);
      emit_shared_barrier(&b);

      for (unsigned stride = 64; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_deref_instr *v = nir_build_deref_var(&b, arr);
         nir_deref_instr *d_lo = nir_build_deref_array(&b, v, tid);
         nir_deref_instr *d_hi =
            nir_build_deref_array(&b, v, nir_iadd_imm(&b, tid, stride));
         nir_store_deref(&b, d_lo,
                         nir_iadd(&b, nir_load_deref(&b, d_lo),
                                  nir_load_deref(&b, d_hi)),
                         0x1);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_deref_instr *d0 =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 0);
      nir_store_global(&b, nir_load_deref(&b, d0), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_shared_var_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "shared var wg128");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}

TEST(Agx3cSubgroupReduce, Agx2IntOnlyTreeReduce)
{
   /* 1. AGX2 integer-only mode lowers full-subgroup integer reductions
    *    (wg=32 and wg=256) using nir_intrinsic_reduce only (zero shuffle_xor)
    *    and compiles cleanly end-to-end on AGX2 (G13G) and AGX3D (G18G). */
   for (unsigned wg : {32u, 256u}) {
      nir_builder b = build_int_only_tree_reduction(wg, false, false, wg);
      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce_int(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "agx2 int-only tree reduce");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), wg == 32u ? 1u : 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), wg == 32u ? 0u : 1u);

      for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G18G}) {
         SCOPED_TRACE(chip);
         nir_shader *clone = nir_shader_clone(NULL, b.shader);
         if (chip == AGX_CHIP_G18G)
            agx_preprocess_nir_g18g(clone);
         else
            agx_preprocess_nir(clone);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.reserved_preamble = 16;
         key.has_scratch = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(clone, &key, &part));
         ASSERT_NE(part.binary, nullptr);
         EXPECT_EQ(part.info.ra_spill_ops, 0u);
         free(part.binary);
         ralloc_free(clone);
      }
      ralloc_free(b.shader);
   }

   /* 2. Negative: AGX2 integer-only mode refuses float reductions (wg=32 and
    *    wg=128) and partial-subgroup integer reductions (wg=32 with only
    *    tid < 16 active), never emitting nir_shuffle_xor. */
   for (unsigned wg : {32u, 128u}) {
      nir_builder b = build_tree_reduction(wg, false, false, false, false, false);
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce_int(b.shader));
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
      ralloc_free(b.shader);
   }
   {
      nir_builder b = build_int_only_tree_reduction(32, false, true, 16);
      EXPECT_FALSE(agx_nir_opt_shared_tree_reduce_int(b.shader));
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
      ralloc_free(b.shader);
   }

   /* 3. deref_mode integer-only mode (agx_nir_opt_shared_var_tree_reduce_int)
    *    lowers wg=128 integer reductions with zero shuffle_xor and refuses
    *    float reductions. */
   glsl_type_singleton_init_or_ref();
   for (bool is_float : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         is_float ? "agx2-shared-var-f32" : "agx2-shared-var-u32");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *arr = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(is_float ? glsl_float_type() : glsl_uint_type(), 128, 0),
         "s_val");
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_deref_instr *w0 =
         nir_build_deref_array(&b, nir_build_deref_var(&b, arr), tid);
      nir_def *init = is_float ? nir_u2f32(&b, tid) : nir_iadd_imm(&b, tid, 1);
      nir_store_deref(&b, w0, init, 0x1);
      emit_shared_barrier(&b);

      for (unsigned stride = 64; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_deref_instr *v = nir_build_deref_var(&b, arr);
         nir_deref_instr *d_lo = nir_build_deref_array(&b, v, tid);
         nir_deref_instr *d_hi =
            nir_build_deref_array(&b, v, nir_iadd_imm(&b, tid, stride));
         nir_def *lo = nir_load_deref(&b, d_lo);
         nir_def *hi = nir_load_deref(&b, d_hi);
         nir_store_deref(&b, d_lo,
                         is_float ? nir_fadd(&b, lo, hi) : nir_iadd(&b, lo, hi),
                         0x1);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_deref_instr *d0 =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, arr), 0);
      nir_store_global(&b, nir_load_deref(&b, d0), out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_EQ(agx_nir_opt_shared_var_tree_reduce_int(b.shader), !is_float);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 0u);
      if (!is_float) {
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_validate_shader(b.shader, "agx2 shared var u32 wg128");
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 2u);
      }
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}

/* Multi-block `prod_if` (`if (tid < 32)` containing nested control flow before
 * the tail shared store, as in GTAO_Main): collapses the 5-step shared tree
 * reduction in both `shared_var` (deref) mode and flat shared mode, preserves
 * bit-exact workgroup simulation across all 64 lanes, and compiles cleanly on
 * AGX3B (G16G) with zero spills. */
TEST(Agx3cSubgroupReduce, MultiBlockProdIfSharedVarAndBitExactTreeReduce)
{
   /* 1. Deref mode (`agx_nir_opt_shared_var_tree_reduce`) with separate
    *    dynamically-indexed shared array and nested `if` inside `prod_if`. */
   glsl_type_singleton_init_or_ref();
   {
      auto build_gtaomain_like = []() {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "multiblock-prod-if-var");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 8;
         b.shader->info.workgroup_size[1] = 8;
         b.shader->info.workgroup_size[2] = 1;

         nir_variable *other = nir_variable_create(
            b.shader, nir_var_mem_shared,
            glsl_array_type(glsl_float_type(), 64, 0), "g_other");
         nir_variable *mover = nir_variable_create(
            b.shader, nir_var_mem_shared,
            glsl_array_type(glsl_vec4_type(), 32, 0), "g_mover");

         nir_def *lid = nir_load_local_invocation_id(&b);
         nir_def *tid = nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 1), 3),
                                 nir_channel(&b, lid, 0));
         nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *dyn_idx = nir_load_preamble(&b, 1, 32, .base = 8);

         nir_def *v = nir_load_global(
            &b, 4, 32,
            nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 4))),
            .align_mul = 16);

         nir_deref_instr *other_w =
            nir_build_deref_array(&b, nir_build_deref_var(&b, other), tid);
         nir_store_deref(&b, other_w, nir_channel(&b, v, 0), 0x1);

         /* Multi-block `prod_if`: nested `if` computes per-lane value before
          * the tail block stores to `mover[tid]`. */
         nir_push_if(&b, nir_ult_imm(&b, tid, 32));
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0));
         nir_def *scaled = nir_fmul_imm(&b, v, 2.0);
         nir_push_else(&b, NULL);
         nir_def *shifted = nir_fadd_imm(&b, v, 0.5);
         nir_pop_if(&b, NULL);
         nir_def *sel = nir_if_phi(&b, scaled, shifted);
         nir_deref_instr *m_w =
            nir_build_deref_array(&b, nir_build_deref_var(&b, mover), tid);
         nir_store_deref(&b, m_w, sel, 0xf);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);

         for (unsigned stride = 16; stride >= 1; stride >>= 1) {
            nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                          : nir_ult_imm(&b, tid, stride);
            nir_push_if(&b, cond);
            nir_deref_instr *m_var = nir_build_deref_var(&b, mover);
            nir_deref_instr *d_hi = nir_build_deref_array(
               &b, m_var, nir_iadd_imm(&b, tid, stride));
            nir_deref_instr *d_lo = nir_build_deref_array(&b, m_var, tid);
            nir_def *hi = nir_load_deref(&b, d_hi);
            nir_def *lo = nir_load_deref(&b, d_lo);
            nir_def *rx = nir_fadd(&b, nir_channel(&b, lo, 0), nir_channel(&b, hi, 0));
            nir_def *ry = nir_fadd(&b, nir_channel(&b, lo, 1), nir_channel(&b, hi, 1));
            nir_def *rz = nir_fadd(&b, nir_channel(&b, lo, 2), nir_channel(&b, hi, 2));
            nir_def *rw = nir_fmin(&b, nir_channel(&b, lo, 3), nir_channel(&b, hi, 3));
            nir_store_deref(&b, d_lo, nir_vec4(&b, rx, ry, rz, rw), 0xf);
            nir_pop_if(&b, NULL);
            emit_shared_barrier(&b);
         }

         nir_deref_instr *m0 =
            nir_build_deref_array_imm(&b, nir_build_deref_var(&b, mover), 0);
         nir_def *mv = nir_load_deref(&b, m0);
         nir_deref_instr *other_r =
            nir_build_deref_array(&b, nir_build_deref_var(&b, other), dyn_idx);
         nir_def *ov = nir_load_deref(&b, other_r);
         nir_def *out = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, mv, 0), ov),
                                 nir_channel(&b, mv, 1), nir_channel(&b, mv, 2),
                                 nir_channel(&b, mv, 3));
         nir_store_global(
            &b, out,
            nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 4))),
            .align_mul = 16);
         return std::make_pair(b, mover);
      };

      auto [b, mover] = build_gtaomain_like();
      nir_validate_shader(b.shader, "before multiblock prod_if var");
      EXPECT_TRUE(agx_nir_opt_shared_var_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "after multiblock prod_if var");

      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_shuffle_xor), 20u);
      EXPECT_EQ(count_var_deref_intr(b.shader, nir_intrinsic_store_deref, mover),
                1u);
      EXPECT_EQ(count_var_deref_intr(b.shader, nir_intrinsic_load_deref, mover),
                1u);

      /* End-to-end AGX3B (G16G) compile verification. */
      NIR_PASS(_, b.shader, nir_lower_vars_to_explicit_types,
               nir_var_mem_shared, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
      agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);
      struct agx_shader_key key = agx3b_key(AGX_CHIP_G16G);
      key.has_scratch = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();

   /* 2. Flat shared mode (`agx_nir_opt_shared_tree_reduce`) with bit-exact
    *    64-lane workgroup simulation. */
   {
      std::vector<uint32_t> in(64);
      for (unsigned i = 0; i < 64; i++)
         in[i] = i * 29u + 7u;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "multiblock-prod-if-sim");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 32 * 4;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *v = nir_load_global(
         &b, 1, 32,
         nir_iadd(&b, in_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
         .align_mul = 4);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_push_if(&b, nir_ult_imm(&b, tid, 32));
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0));
      nir_def *odd_v = nir_iadd_imm(&b, v, 100);
      nir_push_else(&b, NULL);
      nir_def *even_v = nir_imul_imm(&b, v, 3);
      nir_pop_if(&b, NULL);
      nir_def *prod_v = nir_if_phi(&b, odd_v, even_v);
      nir_store_shared(&b, prod_v, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      for (unsigned stride = 16; stride >= 1; stride >>= 1) {
         nir_def *cond = (stride == 1) ? nir_ieq_imm(&b, tid, 0)
                                       : nir_ult_imm(&b, tid, stride);
         nir_push_if(&b, cond);
         nir_def *lo_off = (stride == 1) ? nir_imm_int(&b, 0) : off;
         nir_def *hi_off = (stride == 1) ? nir_imm_int(&b, 4)
                                         : nir_iadd_imm(&b, off, stride * 4);
         nir_def *lo = nir_load_shared(&b, 1, 32, lo_off, .base = 0, .align_mul = 4);
         nir_def *hi = nir_load_shared(&b, 1, 32, hi_off, .base = 0, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, lo, hi), lo_off, .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
         emit_shared_barrier(&b);
      }

      nir_def *r0 =
         nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
      nir_store_global(
         &b, r0,
         nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
         .align_mul = 4);

      const std::vector<uint32_t> ref = workgroup_sim(b.shader, in).run();
      EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "multiblock prod_if sim");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_barrier), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 1u);

      const std::vector<uint32_t> got = workgroup_sim(b.shader, in).run();
      for (unsigned lane = 0; lane < 64; lane++)
         EXPECT_EQ(got[lane], ref[lane]);
      ralloc_free(b.shader);
   }
}

/* Negative safety controls for multi-block `prod_if`: a benign multi-block
 * `if (tid < 2)` matches, whereas adding a barrier, an early halt jump, a
 * loop, or a non-tail shared access inside `prod_if->then_list` rejects. */
TEST(Agx3cSubgroupReduce, MultiBlockProdIfRejectsUnsafeControlFlowAndPrefixShared)
{
   enum case_kind {
      VALID_MULTIBLOCK,
      NEG_BARRIER,
      NEG_JUMP,
      NEG_PREFIX_SHARED,
      NEG_LOOP,
   };
   for (case_kind kind :
        {VALID_MULTIBLOCK, NEG_BARRIER, NEG_JUMP, NEG_PREFIX_SHARED, NEG_LOOP}) {
      SCOPED_TRACE(kind);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "multiblock-prod-if-neg");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64 * 4;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, tid, 2);

      nir_push_if(&b, nir_ult_imm(&b, tid, 2));
      nir_def *val = nir_iadd_imm(&b, tid, 1);
      if (kind == VALID_MULTIBLOCK) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0));
         nir_def *alt = nir_iadd_imm(&b, val, 7);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         val = nir_if_phi(&b, alt, val);
      } else if (kind == NEG_BARRIER) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0));
         emit_shared_barrier(&b);
         nir_pop_if(&b, NULL);
      } else if (kind == NEG_JUMP) {
         nir_push_if(&b, nir_ieq_imm(&b, tid, 1));
         nir_jump(&b, nir_jump_halt);
         nir_pop_if(&b, NULL);
      } else if (kind == NEG_PREFIX_SHARED) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0));
         nir_store_shared(&b, val, nir_iadd_imm(&b, off, 128), .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      } else if (kind == NEG_LOOP) {
         nir_loop *loop = nir_push_loop(&b);
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);
      }
      nir_store_shared(&b, val, off, .base = 0, .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      /* Single reduction step `tid == 0` so no inner sub-tree can match
       * independently when `prod_if` is rejected. */
      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *lo =
         nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
      nir_def *hi =
         nir_load_shared(&b, 1, 32, nir_imm_int(&b, 4), .base = 0, .align_mul = 4);
      nir_store_shared(&b, nir_iadd(&b, lo, hi), nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      emit_shared_barrier(&b);

      nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
      nir_def *r0 =
         nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .align_mul = 4);
      nir_store_global(&b, r0, out_addr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before multiblock prod_if neg");
      if (kind == VALID_MULTIBLOCK)
         EXPECT_TRUE(agx_nir_opt_shared_tree_reduce(b.shader));
      else
         EXPECT_FALSE(agx_nir_opt_shared_tree_reduce(b.shader));
      nir_validate_shader(b.shader, "after multiblock prod_if neg");
      ralloc_free(b.shader);
   }
}

} /* namespace */
