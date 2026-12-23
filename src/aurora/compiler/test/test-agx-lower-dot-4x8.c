/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* agx_nir_lower_dot_4x8() against NIR's own constant evaluation of each packed
 * 4x8 dot opcode, over every mix of edge bytes and random words. */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const nir_op ops[] = {
   nir_op_udot_4x8_uadd,     nir_op_sdot_4x8_iadd,     nir_op_sudot_4x8_iadd,
   nir_op_udot_4x8_uadd_sat, nir_op_sdot_4x8_iadd_sat, nir_op_sudot_4x8_iadd_sat,
};

static const uint8_t edge[] = {0x00, 0x01, 0x7f, 0x80, 0x81, 0xff};
static const uint32_t accs[] = {
   0, 1, 2, 0xffffffff, 0xfffffffe, 0x7fffffff, 0x7ffffffe, 0x80000000,
   0x80000001, 0xfffc07fc, 0x7ffefe00, 0x8000fe00, 0x00010000, 0xffff0200,
};

#define N_RANDOM 4096
#define N_B      24
#define N_CASES  (6 * 6 * 6 * 6 * N_B + N_RANDOM)

static uint32_t
xorshift(uint32_t *s)
{
   *s ^= *s << 13;
   *s ^= *s >> 17;
   *s ^= *s << 5;
   return *s;
}

static uint32_t
edge_word(unsigned i)
{
   return edge[i % 6] | edge[(i / 6) % 6] << 8 | edge[(i / 36) % 6] << 16 |
          (uint32_t)edge[(i / 216) % 6] << 24;
}

static uint32_t
reference(nir_op op, uint32_t x, uint32_t y, uint32_t z)
{
   nir_const_value v[3] = {{.u32 = x}, {.u32 = y}, {.u32 = z}}, r;
   nir_const_value *src[3] = {&v[0], &v[1], &v[2]};
   uint16_t poison = 0;
   nir_eval_const_opcode(op, &r, &poison, 1, 32, src, 0);
   return r.u32;
}

static unsigned
check(nir_op op, const uint32_t (*cases)[3], bool half_operands)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "dot_4x8");

   /* A loaded zero keeps the opcode from folding before it is lowered. */
   nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   for (unsigned i = 0; i < N_CASES; ++i) {
      nir_def *r = nir_build_alu(&b, op, nir_iadd_imm(&b, zero, cases[i][0]),
                                 nir_imm_int(&b, cases[i][1]),
                                 nir_imm_int(&b, cases[i][2]), NULL);
      nir_store_global(&b, r, nir_imm_int64(&b, 4 * i));
   }

   if (!agx_nir_lower_dot_4x8(b.shader, half_operands)) {
      fprintf(stderr, "FAIL: %s was not lowered\n", nir_op_infos[op].name);
      exit(1);
   }
   nir_validate_shader(b.shader, "after agx_nir_lower_dot_4x8");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_push_constant) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, 0));
         }
      }
   }
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   unsigned i = 0, bad = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_global)
            continue;
         nir_src *val = &nir_instr_as_intrinsic(instr)->src[0];
         if (!nir_src_is_const(*val)) {
            fprintf(stderr, "FAIL: %s (half_operands %d) did not fold\n",
                    nir_op_infos[op].name, half_operands);
            exit(1);
         }
         const uint32_t got = nir_src_as_uint(*val);
         const uint32_t want = reference(op, cases[i][0], cases[i][1], cases[i][2]);
         if (got != want && bad++ < 4)
            fprintf(stderr, "FAIL: %s(0x%08x, 0x%08x, 0x%08x) = 0x%08x, want 0x%08x (half_operands %d)\n",
                    nir_op_infos[op].name, cases[i][0], cases[i][1], cases[i][2],
                    got, want, half_operands);
         ++i;
      }
   }
   if (i != N_CASES) {
      fprintf(stderr, "FAIL: %u stores for %u cases\n", i, N_CASES);
      exit(1);
   }
   ralloc_free(b.shader);
   return bad;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   uint32_t (*cases)[3] = malloc(sizeof(*cases) * N_CASES);
   uint32_t seed = 0x2545f491;
   unsigned n = 0;
   for (unsigned a = 0; a < 6 * 6 * 6 * 6; ++a) {
      for (unsigned k = 0; k < N_B; ++k) {
         cases[n][0] = edge_word(a);
         cases[n][1] = edge_word((a * 7 + k * 211) % 1296);
         cases[n][2] = accs[(a + k) % ARRAY_SIZE(accs)];
         ++n;
      }
   }
   for (unsigned k = 0; k < N_RANDOM; ++k, ++n) {
      cases[n][0] = xorshift(&seed);
      cases[n][1] = xorshift(&seed);
      cases[n][2] = (k & 1) ? xorshift(&seed) : accs[k % ARRAY_SIZE(accs)];
   }

   unsigned bad = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      bad += check(ops[i], cases, true);
      bad += check(ops[i], cases, false);
   }

   free(cases);
   glsl_type_singleton_decref();
   return bad ? 1 : 0;
}
