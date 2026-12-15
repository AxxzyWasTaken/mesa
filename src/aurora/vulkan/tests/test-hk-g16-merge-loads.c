/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct shader_counts {
   unsigned load_global;
   unsigned load_global_vec;
   unsigned load_global_max_comps;
   unsigned load_global_max_bits;
   unsigned load_global_speculate;
   unsigned load_global_const;
   unsigned load_global_const_max_comps;
   unsigned load_global_const_off;
   unsigned load_global_bounded;
   unsigned load_global_const_bounded;
   unsigned if_count;
};

static unsigned
count_ifs_in_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n++;
         n += count_ifs_in_list(&nif->then_list);
         n += count_ifs_in_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_list(&loop->body);
         n += count_ifs_in_list(&loop->continue_list);
      }
   }
   return n;
}

static struct shader_counts
count_ops(nir_shader *nir)
{
   struct shader_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      c.if_count += count_ifs_in_list(&impl->body);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global) {
               c.load_global++;
               if (intr->num_components > 1)
                  c.load_global_vec++;
               if (intr->num_components > c.load_global_max_comps)
                  c.load_global_max_comps = intr->num_components;
               if (intr->def.bit_size > c.load_global_max_bits)
                  c.load_global_max_bits = intr->def.bit_size;
               if (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)
                  c.load_global_speculate++;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               c.load_global_const++;
               if (intr->num_components > c.load_global_const_max_comps)
                  c.load_global_const_max_comps = intr->num_components;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant_offset) {
               c.load_global_const_off++;
            } else if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
               c.load_global_bounded++;
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
               c.load_global_const_bounded++;
            }
         }
      }
   }
   return c;
}

static nir_def *
make_input_u32(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 32,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 4);
}

static nir_def *
make_input_u64(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 64,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 8);
}

static void
store_at(nir_builder *b, uint64_t addr, nir_def *val)
{
   nir_store_global(b, val, nir_imm_int64(b, addr),
                    .align_mul = 4,
                    .write_mask = (1u << val->num_components) - 1);
}

static bool
run_g16_merge(nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT rob)
{
   bool merged = false;
   NIR_PASS(merged, nir, hk_nir_g16_merge_bounded_loads, rob, rob);
   return merged;
}

/* Regression: unbounded load_global at base + u2u64(x) and base + u2u64(x + 4)
 * with arbitrary 32-bit x must NOT merge because x = 0xfffffffc wraps the
 * second offset to 0, whereas a merged vec2 reads at base + 0x100000000. */
static void
test_unbounded_rejects_raw_global_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_raw_global_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *x = make_input_u32(&b, 8);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, x));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_raw_global_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Regression: unbounded load_global_constant_offset(base, x) and
 * load_global_constant_offset(base, x + 4) with arbitrary 32-bit x must NOT
 * merge without a no-wrap proof. */
static void
test_unbounded_rejects_constant_offset_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_const_off_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *x = make_input_u32(&b, 8);

   nir_def *l0 = nir_load_global_constant_offset(&b, 1, 32, base, x,
                                                 .align_mul = 4,
                                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_constant_offset(&b, 1, 32, base,
                                                 nir_iadd_imm(&b, x, 4),
                                                 .align_mul = 4,
                                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_const_off_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_const_off == 2);
   CHECK(c.load_global_const == 2); /* make_input_u64 + make_input_u32 only */
   ralloc_free(b.shader);
}

/* Regression: x = idx << 3 is 8-byte aligned, so x + 4 and x + 8 straddle the
 * 8-byte alignment boundary (at idx = 0x1fffffff, x = 0xfffffff8, x + 4 =
 * 0xfffffffc, x + 8 wraps to 0). Must NOT merge. */
static void
test_unbounded_rejects_straddling_aligned_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_straddle_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *x = nir_ishl_imm(&b, idx, 3);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4)));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 8)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_straddle_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Regression: constant offsets 0xfffffffc and 0 wrap 32-bit addition and must
 * stay separate. */
static void
test_unbounded_rejects_const_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_const_wrap");
   nir_def *base = make_input_u64(&b, 0);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_imm_int(&b, 0xfffffffcu)));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_imm_int(&b, 0u)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_const_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* Trimming at wrap boundary: with x = idx << 3 (8B-aligned) and three dwords
 * at x + 0, x + 4, x + 8, the first two stay within [x, x + 7] (cannot wrap)
 * and merge into a vec2, while x + 8 crosses the 8B boundary and stays scalar. */
static void
test_unbounded_trims_run_at_wrap_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_trim_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *x = nir_ishl_imm(&b, idx, 3);

   nir_def *l0 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, x)),
                                 .align_mul = 8, .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4))),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   nir_def *l2 = nir_load_global(&b, 1, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 8))),
                                 .align_mul = 8, .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec3(&b, l0, l1, l2));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_trim_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 2);
   ralloc_free(b.shader);
}

/* Positive unbounded case: 16B-aligned x = idx << 4 with 4 adjacent dwords at
 * x + 0..12 cannot wrap and merges into one vec4 load (both load_global and
 * load_global_constant_offset). */
static void
test_unbounded_merges_aligned_no_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_aligned_no_wrap");
   nir_def *base0 = make_input_u64(&b, 0);
   nir_def *base1 = make_input_u64(&b, 8);
   nir_def *idx = make_input_u32(&b, 16);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *g[4], *k[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_iadd_imm(&b, x, j * 4) : x;
      g[j] = nir_load_global(&b, 1, 32, nir_iadd(&b, base0, nir_u2u64(&b, off)),
                             .align_mul = j == 0 ? 16 : 4,
                             .access = ACCESS_CAN_REORDER);
      k[j] = nir_load_global_constant_offset(&b, 1, 32, base1, off,
                                             .align_mul = j == 0 ? 16 : 4,
                                             .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, g[0], g[1], g[2], g[3]));
   store_at(&b, 0x200000010ull, nir_vec4(&b, k[0], k[1], k[2], k[3]));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_aligned_no_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 4);
   CHECK(c.load_global_const_off == 0);
   CHECK(c.load_global_const == 4); /* 3 inputs + 1 merged vec4 */
   CHECK(c.load_global_const_max_comps == 4);
   ralloc_free(b.shader);
}

/* Positive unbounded case: non-power-of-two stride with explicit iadd.nuw
 * proves no unsigned wrap and still merges. */
static void
test_unbounded_merges_iadd_nuw(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_unbounded_nuw");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *row = nir_imul_imm(&b, idx, 12);

   nir_def *off0 = nir_iadd(&b, row, nir_imm_int(&b, 4));
   nir_def_as_alu(off0)->no_unsigned_wrap = true;
   nir_def *off1 = nir_iadd(&b, row, nir_imm_int(&b, 8));
   nir_def_as_alu(off1)->no_unsigned_wrap = true;

   nir_def *l0 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off1)),
                                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   nir_validate_shader(b.shader, "g16_unbounded_nuw");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 2);
   ralloc_free(b.shader);
}

/* 16-bit unbounded wrap boundary: with x = idx << 2 (4B-aligned), offsets x + 2
 * and x + 4 can wrap at x = 0xfffffffc and must stay scalar, while x + 0 and
 * x + 2 stay within [x, x + 3] and merge into a 2x16-bit load. */
static void
test_unbounded_16bit_wrap_boundary(void)
{
   /* Wrapping pair x + 2, x + 4: must NOT merge. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_16b_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, idx, 2);

      nir_def *l0 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 2))),
                                    .align_mul = 2, .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 4))),
                                    .align_mul = 4, .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

      CHECK(!run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      nir_validate_shader(b.shader, "g16_16b_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 2);
      CHECK(c.load_global_max_comps == 1);
      ralloc_free(b.shader);
   }

   /* Non-wrapping pair x + 0, x + 2: merges to 2x16-bit load. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_16b_nowrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, idx, 2);

      nir_def *l0 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, x)),
                                    .align_mul = 4, .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global(&b, 1, 16,
                                    nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 2))),
                                    .align_mul = 2, .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

      CHECK(run_g16_merge(b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      nir_validate_shader(b.shader, "g16_16b_nowrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 2);
      CHECK(c.load_global_max_bits == 16);
      ralloc_free(b.shader);
   }
}

/* Regression: bounded loads mixing uadd_sat(x, 12) with wrapping iadd(x, 16)
 * when x is only 16B-aligned must NOT merge under either DISABLED or ROBUST. */
static void
test_bounded_rejects_wrapping_iadd(void)
{
   const VkPipelineRobustnessBufferBehaviorEXT modes[] = {
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
   };
   for (unsigned m = 0; m < ARRAY_SIZE(modes); m++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_bounded_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_ishl_imm(&b, idx, 4);

      nir_def *off0 = nir_uadd_sat(&b, x, nir_imm_int(&b, 12));
      nir_def *off1 = nir_iadd_imm(&b, x, 16);
      nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base, off1, size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

      CHECK(!run_g16_merge(b.shader, modes[m]));
      nir_validate_shader(b.shader, "g16_bounded_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }
}

/* Positive bounded case: 16B-aligned uadd_sat structured-buffer loads under
 * robustBufferAccess2 with 4B minStorageBufferOffsetAlignment merge into one
 * 100% branchless 4x32-bit load (0 nir_ifs, preserving ACCESS_CAN_SPECULATE),
 * backed by the mapped read-only dev->zero_bo guard page on !soft_fault. */
static void
test_bounded_merges_aligned_uadd_sat_vec4(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_bounded_vec4");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *l[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
      l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                     .align_mul = j == 0 ? 16 : 4,
                                     .access = ACCESS_CAN_REORDER |
                                               ACCESS_CAN_SPECULATE);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

   CHECK(run_g16_merge(b.shader,
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_bounded_vec4");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global_vec == 1);
   CHECK(c.load_global == 1); /* 1 branchless vec4 load */
   CHECK(c.load_global_max_comps == 4);
   CHECK(c.if_count == 0);
   CHECK(c.load_global_speculate == 1);
   ralloc_free(b.shader);
}

/* Regression: a saturated uadd_sat nested under wrapping arithmetic (e.g.
 * iadd(uadd_sat(idx << 4, 16), 0x4000)) can saturate to UINT32_MAX and wrap to
 * 0x3fff (last byte of a 16 KiB page) while still satisfying x < bound.
 * g16_offset_aligned must NOT propagate the x < bound non-saturation guard
 * into nested wrapping arithmetic, so robust bounded loads stay scalar. */
static void
test_bounded_rejects_saturated_add_under_wrapping_arith(void)
{
   /* Case 1: iadd(uadd_sat(idx << 4, 16), 0x4000) -> 0x3fff on saturation. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_under_iadd");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *inner = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                    nir_imm_int(&b, 16));
      nir_def *x = nir_iadd_imm(&b, inner, 0x4000);

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(!run_g16_merge(b.shader,
                           VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_under_iadd");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 4);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* Case 2: isub(uadd_sat(idx << 4, 16), 16) -> 0xffffffef on saturation. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_under_isub");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *inner = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                    nir_imm_int(&b, 16));
      nir_def *x = nir_isub(&b, inner, nir_imm_int(&b, 16));

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(!run_g16_merge(b.shader,
                           VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_under_isub");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 4);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* Case 3 (positive control): top-level uadd_sat(idx << 4, 16) tested
    * directly by the bound cannot saturate when x < bound, so it still merges. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "g16_sat_top_level");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 4),
                                nir_imm_int(&b, 16));

      nir_def *l[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
         l[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = j == 0 ? 16 : 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

      CHECK(run_g16_merge(b.shader,
                          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
      nir_validate_shader(b.shader, "g16_sat_top_level");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_vec == 1);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 4);
      CHECK(c.if_count == 0);
      ralloc_free(b.shader);
   }
}

/* Bounded UBO loads have 64 B base alignment (HK_MIN_UBO_ALIGNMENT), so 16 B
 * aligned UBO loads remain 100% branchless (total_B <= 64). */
static void
test_bounded_ubo_stays_branchless_vec4(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_bounded_ubo_vec4");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *l[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
      l[j] = nir_load_global_constant_bounded(&b, 1, 32, base, off, size,
                                              .align_mul = j == 0 ? 16 : 4,
                                              .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, l[0], l[1], l[2], l[3]));

   CHECK(run_g16_merge(b.shader,
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_bounded_ubo_vec4");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_const_bounded == 0);
   CHECK(c.load_global_const == 4); /* 3 inputs + 1 branchless vec4 */
   CHECK(c.load_global_const_max_comps == 4);
   CHECK(c.if_count == 0);
   ralloc_free(b.shader);
}

/* 4 B total SSBO loads (2x16-bit at 4B-aligned offset) satisfy
 * total_B <= HK_MIN_SSBO_ALIGNMENT (4) and remain branchless. */
static void
test_bounded_ssbo_4b_stays_branchless(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_bounded_ssbo_4b");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 2);

   nir_def *l0 = nir_load_global_bounded(&b, 1, 16, base, x, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 16, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 2)),
                                         size, .align_mul = 2,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

   CHECK(run_g16_merge(b.shader,
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_bounded_ssbo_4b");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 2);
   CHECK(c.load_global_max_bits == 16);
   CHECK(c.if_count == 0);
   ralloc_free(b.shader);
}

/* Multiple 8 B / 16 B robust SSBO merge units in the same block must each emit
 * valid whole_valid + cold scalar-tail control flow without revisiting split
 * blocks or corrupting dominance. */
static void
test_bounded_ssbo_multiple_units_in_block(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_bounded_multi_ssbo");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 5);

   /* Emit the higher-offset 8B pair first, then the lower-offset 16B quad so
    * Phase 2's sorted merge order differs from instruction order. */
   nir_def *hi0 = nir_load_global_bounded(&b, 1, 32, base,
                                          nir_uadd_sat(&b, x, nir_imm_int(&b, 16)),
                                          size, .align_mul = 8,
                                          .access = ACCESS_CAN_REORDER);
   nir_def *hi1 = nir_load_global_bounded(&b, 1, 32, base,
                                          nir_uadd_sat(&b, x, nir_imm_int(&b, 20)),
                                          size, .align_mul = 4,
                                          .access = ACCESS_CAN_REORDER);
   nir_def *lo[4];
   for (unsigned j = 0; j < 4; j++) {
      nir_def *off = j ? nir_uadd_sat(&b, x, nir_imm_int(&b, j * 4)) : x;
      lo[j] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                      .align_mul = j == 0 ? 16 : 4,
                                      .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, lo[0], lo[1], lo[2], lo[3]));
   store_at(&b, 0x200000010ull, nir_vec2(&b, hi0, hi1));

   CHECK(run_g16_merge(b.shader,
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_bounded_multi_ssbo");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global_vec == 2); /* 1 vec4 + 1 vec2 */
   CHECK(c.load_global == 2);
   CHECK(c.if_count == 0);
   ralloc_free(b.shader);
}

/* End-to-end check: a vec4 constant-offset push-descriptor UBO load lowered
 * with robustBufferAccess2 and merged by hk_nir_g16_merge_bounded_loads() on
 * !soft_fault G17P must preserve ACCESS_CAN_SPECULATE and lower to hardware
 * AGX3_UNIFORM_DMA_BUFFER without a software preamble. */
static void
test_merged_push_ubo_vec4_lowers_to_uniform_dma(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "g16_push_ubo_dma");
   b.shader->info.io_lowered = true;

   nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *desc = nir_load_global_constant(
      &b, 4, 32, nir_iadd_imm(&b, root, 64),
      .align_mul = 16,
      .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_DESCRIPTOR_AGX);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *size = nir_channel(&b, desc, 2);

   nir_def *l[4];
   for (unsigned j = 0; j < 4; j++) {
      l[j] = nir_load_global_constant_bounded(
         &b, 1, 32, base, nir_imm_int(&b, 16 + j * 4), size,
         .align_mul = j == 0 ? 16 : 4,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   }
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out = nir_vec4(&b, nir_fadd(&b, l[0], nir_u2f32(&b, lid)),
                           l[1], l[2], l[3]);
   nir_store_global(&b, out,
                    nir_iadd(&b, nir_imm_int64(&b, 0x200000000ull),
                             nir_u2u64(&b, nir_ishl_imm(&b, lid, 4))),
                    .align_mul = 16);

   CHECK(run_g16_merge(
      b.shader,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT));
   nir_validate_shader(b.shader, "g16_push_ubo_dma");

   /* Merged bounded UBO load from ACCESS_BUFFER_DESCRIPTOR_AGX must carry
    * ACCESS_CAN_SPECULATE so preamble hoisting can move it out of branches. */
   unsigned speculated_consts = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                intr->num_components == 4 &&
                !(nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX) &&
                (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
               speculated_consts++;
         }
      }
   }
   CHECK(speculated_consts == 1);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {
      .dev = {
         .encoding = AGX_ISA_ENCODING_AGX3B,
         .chip = AGX_CHIP_G17P,
      },
      .reserved_preamble = 4,
      .agx3_native_cprog = true,
      .g17p_native_uniforms = true,
      .g17p_uniform_dma = true,
      .g17p_dma_root = 0,
      .g17p_dma_buffers_B = 64,
      .g17p_dma_buffer_count = 4,
   };

   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   CHECK(!part.info.has_preamble);
   CHECK(part.info.agx3_uniform_dma_count == 1);
   CHECK(part.info.agx3_uniform_dma[0].source == AGX3_UNIFORM_DMA_BUFFER);
   CHECK(part.info.agx3_uniform_dma[0].descriptor_B == 64);
   CHECK(part.info.agx3_uniform_dma[0].offset_B == 16);
   CHECK(part.info.agx3_uniform_dma[0].halfs == 8);
   free(part.binary);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_unbounded_rejects_raw_global_wrap();
   test_unbounded_rejects_constant_offset_wrap();
   test_unbounded_rejects_straddling_aligned_boundary();
   test_unbounded_rejects_const_wrap();
   test_unbounded_trims_run_at_wrap_boundary();
   test_unbounded_merges_aligned_no_wrap();
   test_unbounded_merges_iadd_nuw();
   test_unbounded_16bit_wrap_boundary();
   test_bounded_rejects_wrapping_iadd();
   test_bounded_merges_aligned_uadd_sat_vec4();
   test_bounded_rejects_saturated_add_under_wrapping_arith();
   test_bounded_ubo_stays_branchless_vec4();
   test_bounded_ssbo_4b_stays_branchless();
   test_bounded_ssbo_multiple_units_in_block();
   test_merged_push_ubo_vec4_lowers_to_uniform_dma();
   return 0;
}
