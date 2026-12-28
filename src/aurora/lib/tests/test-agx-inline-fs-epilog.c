/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_abi.h"
#include "agx_compile.h"
#include "agx_linker.h"
#include "nir_builder.h"
#include "util/half_float.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* agx_nir_inline_fs_epilog(): an epilog appended to its main reads exactly
 * the values the main exported, and every shape the split link would hand
 * over differently is refused. */

#define COLOUR0     AGX_ABI_FOUT_COLOUR(0)
#define COLOUR_UNIF 32
#define TEST_EXPORT 64

static nir_builder
fs_builder(const char *name)
{
   return nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                         &agx_nir_options, "%s", name);
}

enum main_shape {
   MAIN_PLAIN,
   MAIN_EXPORT_IN_BRANCH,
   MAIN_READS_EXPORT,
   MAIN_OVERLAPPING_EXPORTS,
};

/* A main exporting `comps` 32-bit colour components loaded from uniforms. */
static nir_shader *
build_main(unsigned comps, enum main_shape shape)
{
   nir_builder b = fs_builder("main");
   nir_def *colour = nir_load_preamble(&b, comps, 32, .base = COLOUR_UNIF);

   if (shape == MAIN_READS_EXPORT) {
      nir_def *mask =
         nir_load_exported_agx(&b, 1, 16, .base = AGX_ABI_FIN_SAMPLE_MASK);
      nir_export_agx(&b, mask, .base = AGX_ABI_FOUT_SAMPLE_MASK);
   }

   if (shape == MAIN_EXPORT_IN_BRANCH) {
      nir_def *cond = nir_ieq_imm(&b, nir_load_preamble(&b, 1, 32, .base = 40),
                                  0);
      nir_if *nif = nir_push_if(&b, cond);
      nir_export_agx(&b, colour, .base = COLOUR0);
      nir_pop_if(&b, nif);
   } else {
      nir_export_agx(&b, colour, .base = COLOUR0);
   }

   if (shape == MAIN_OVERLAPPING_EXPORTS)
      nir_export_agx(&b, nir_channel(&b, colour, 0), .base = COLOUR0 + 2);

   return b.shader;
}

/* An epilog reading `comps` components of `bits` at half `base` and handing
 * them on in an export of its own, which the tests read back. */
static nir_shader *
build_epilog(unsigned base, unsigned comps, unsigned bits)
{
   nir_builder b = fs_builder("epilog");
   nir_def *value = nir_load_exported_agx(&b, comps, bits, .base = base);
   nir_export_agx(&b, value, .base = TEST_EXPORT);
   b.shader->info.fs.uses_fbfetch_output = true;
   return b.shader;
}

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
         }
      }
   }
   return n;
}

static nir_intrinsic_instr *
find_export(nir_shader *s, unsigned base)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_export_agx &&
                nir_intrinsic_base(intr) == base)
               return intr;
         }
      }
   }
   return NULL;
}

/* Whether component `c` of the test export is component `c` of the main's
 * colour uniform, or undefined. */
static bool
reads_main_colour(nir_intrinsic_instr *x, unsigned c, bool undefined)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(x->src[0].ssa, c));
   nir_instr *parent = nir_def_instr(s.def);

   if (undefined)
      return parent->type == nir_instr_type_undef;

   if (parent->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *load = nir_instr_as_intrinsic(parent);
   return load->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_base(load) == COLOUR_UNIF && s.comp == c;
}

static bool
inline_and_check(const char *name, unsigned main_comps, enum main_shape shape,
                 unsigned base, unsigned comps, unsigned bits,
                 bool expect_inlined)
{
   nir_shader *main_fs = build_main(main_comps, shape);
   nir_shader *epilog = build_epilog(base, comps, bits);
   bool ok = agx_nir_inline_fs_epilog(main_fs, epilog) == expect_inlined;

   if (ok && expect_inlined) {
      nir_validate_shader(main_fs, name);

      nir_intrinsic_instr *x = find_export(main_fs, TEST_EXPORT);
      ok = x && x->src[0].ssa->num_components == comps &&
           count_intrinsics(main_fs, nir_intrinsic_load_exported_agx) == 0 &&
           count_intrinsics(main_fs, nir_intrinsic_export_agx) == 1 &&
           main_fs->info.fs.uses_fbfetch_output;

      for (unsigned c = 0; ok && c < comps; ++c)
         ok = reads_main_colour(x, c, c >= main_comps);
   }

   if (!ok)
      fprintf(stderr, "%s failed\n", name);

   ralloc_free(main_fs);
   ralloc_free(epilog);
   return ok;
}

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
         }
      }
   }
   return n;
}

static void
store_fs_colour(nir_builder *b, nir_def *val)
{
   nir_store_output(b, val, nir_imm_int(b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .write_mask = (1u << val->num_components) - 1u,
                    .src_type = nir_type_float | val->bit_size);
}

static bool
check_unit_range_case(const char *name, nir_shader *s, bool expect)
{
   nir_validate_shader(s, name);
   bool got = agx_nir_fs_colour_outputs_unit_range(s);
   bool ok = (got == expect);
   if (!ok) {
      fprintf(stderr, "unit_range '%s' failed: got %d, expected %d\n", name,
              got, expect);
   }
   ralloc_free(s);
   return ok;
}

static bool
test_unit_range_analysis(void)
{
   bool ok = true;

   /* Positive: fsat(rgb) + exact 1.0 alpha. */
   {
      nir_builder b = fs_builder("ur_fsat_vec4");
      nir_def *u = nir_load_preamble(&b, 3, 32, .base = COLOUR_UNIF);
      nir_def *rgb = nir_fsat(&b, u);
      nir_def *rgba = nir_vec4(&b, nir_channel(&b, rgb, 0),
                               nir_channel(&b, rgb, 1),
                               nir_channel(&b, rgb, 2), nir_imm_float(&b, 1.0f));
      store_fs_colour(&b, rgba);
      ok &= check_unit_range_case("fsat rgb + 1.0 alpha", b.shader, true);
   }

   /* Positive: 1.0 - fsat(x), fsub, signed [-1,1] * 0.5 + 0.5, ffma, fabs. */
   {
      nir_builder b = fs_builder("ur_arith");
      nir_def *u = nir_load_preamble(&b, 4, 32, .base = COLOUR_UNIF);
      nir_def *s = nir_fsat(&b, u);
      nir_def *c0 = nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_channel(&b, s, 0));
      nir_def *n = nir_fsub(&b, nir_fmul_imm(&b, nir_channel(&b, s, 1), 2.0f),
                            nir_imm_float(&b, 1.0f));
      nir_def *c1 =
         nir_fadd(&b, nir_fmul_imm(&b, n, 0.5f), nir_imm_float(&b, 0.5f));
      nir_def *c2 =
         nir_ffma(&b, n, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 0.5f));
      nir_def *c3 = nir_fabs(&b, n);
      store_fs_colour(&b, nir_vec4(&b, c0, c1, c2, c3));
      ok &= check_unit_range_case("1-x, signed scale-bias, ffma, fabs",
                                  b.shader, true);
   }

   /* Positive: u2f32(u & 255) * (1.0f / 255.0f) and u2f16(u & 255) * f16(1/255). */
   {
      nir_builder b = fs_builder("ur_unorm8_f32");
      nir_def *raw = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      nir_def *u8 = nir_iand_imm(&b, raw, 0xff);
      nir_def *v = nir_fmul_imm(&b, nir_u2f32(&b, u8), 1.0f / 255.0f);
      store_fs_colour(&b, v);
      ok &= check_unit_range_case("u2f32(u8) * (1/255)", b.shader, true);
   }
   {
      nir_builder b = fs_builder("ur_unorm8_f16");
      nir_def *raw = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      nir_def *u8 = nir_iand_imm(&b, raw, 0xff);
      nir_def *v = nir_fmul(&b, nir_u2f16(&b, u8),
                            nir_imm_float16(&b, 1.0f / 255.0f));
      store_fs_colour(&b, v);
      ok &= check_unit_range_case("u2f16(u8) * f16(1/255)", b.shader, true);
   }

   /* Positive: clamp via fmin/fmax and fmin_agx/fmax_agx in either order. */
   {
      nir_builder b = fs_builder("ur_minmax_clamp");
      nir_def *u = nir_load_preamble(&b, 4, 32, .base = COLOUR_UNIF);
      nir_def *z = nir_imm_float(&b, 0.0f);
      nir_def *o = nir_imm_float(&b, 1.0f);
      nir_def *c0 = nir_fmin(&b, nir_fmax(&b, nir_channel(&b, u, 0), z), o);
      nir_def *c1 = nir_fmax(&b, nir_fmin(&b, nir_channel(&b, u, 1), o), z);
      nir_def *c2 =
         nir_fmin_agx(&b, nir_fmax_agx(&b, nir_channel(&b, u, 2), z), o);
      nir_def *c3 =
         nir_fmax_agx(&b, nir_fmin_agx(&b, nir_channel(&b, u, 3), o), z);
      store_fs_colour(&b, nir_vec4(&b, c0, c1, c2, c3));
      ok &= check_unit_range_case("fmin/fmax & agx clamp idioms", b.shader,
                                  true);
   }

   /* Positive: ffract of bounded input, b2f32, f2f16_rtne, f2f16_rtz. */
   {
      nir_builder b = fs_builder("ur_misc");
      nir_def *u = nir_load_preamble(&b, 4, 32, .base = COLOUR_UNIF);
      nir_def *c0 = nir_ffract(&b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, u, 0)), 4.0f));
      nir_def *c1 = nir_b2f32(&b, nir_ieq_imm(&b, nir_channel(&b, u, 1), 0));
      nir_def *c2 =
         nir_f2f32(&b, nir_f2f16_rtne(&b, nir_fsat(&b, nir_channel(&b, u, 2))));
      nir_def *c3 =
         nir_f2f32(&b, nir_f2f16_rtz(&b, nir_fsat(&b, nir_channel(&b, u, 3))));
      store_fs_colour(&b, nir_vec4(&b, c0, c1, c2, c3));
      ok &= check_unit_range_case("ffract(bounded), b2f32, f2f16_rtne/rtz",
                                  b.shader, true);
   }

   /* Negative: constants slightly outside [0, 1] and NaN/Inf. */
   {
      nir_builder b = fs_builder("ur_neg_hi");
      store_fs_colour(&b, nir_imm_float(&b, 1.0001f));
      ok &= check_unit_range_case("const > 1.0", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_lo");
      store_fs_colour(&b, nir_imm_float(&b, -0.001f));
      ok &= check_unit_range_case("const < 0.0", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_nan");
      store_fs_colour(&b, nir_imm_float(&b, NAN));
      ok &= check_unit_range_case("const NaN", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_inf");
      store_fs_colour(&b, nir_imm_float(&b, INFINITY));
      ok &= check_unit_range_case("const Inf", b.shader, false);
   }

   /* Negative: fp16 addition rounding strictly above 1.0. */
   {
      nir_builder b = fs_builder("ur_neg_f16_round");
      nir_def *a = nir_imm_float16(&b, 0.5f);
      nir_def *c = nir_imm_float16(&b, 0.5009765625f);
      store_fs_colour(&b, nir_fadd(&b, a, c));
      ok &= check_unit_range_case("f16 0.5 + 0.5009765625 > 1.0", b.shader,
                                  false);
   }

   /* Negative: backend fmul+fadd -> ffma fusion trap on 255*(1/255) + eps. */
   {
      nir_builder b = fs_builder("ur_neg_fma_trap");
      nir_def *raw = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      nir_def *u8 = nir_iand_imm(&b, raw, 0xff);
      nir_def *prod = nir_fmul_imm(&b, nir_u2f32(&b, u8), 1.0f / 255.0f);
      nir_def *v = nir_fadd_imm(&b, prod, 4.77e-8f);
      store_fs_colour(&b, v);
      ok &= check_unit_range_case("fma fusion trap 255*(1/255)+4.77e-8",
                                  b.shader, false);
   }

   /* Negative: half-bounded fmax/fmin, unbounded ffract, and fsqrt. */
   {
      nir_builder b = fs_builder("ur_neg_half_fmax");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      store_fs_colour(&b, nir_fmax(&b, u, nir_imm_float(&b, 0.0f)));
      ok &= check_unit_range_case("half-bounded fmax", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_half_fmin");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      store_fs_colour(&b, nir_fmin(&b, u, nir_imm_float(&b, 1.0f)));
      ok &= check_unit_range_case("half-bounded fmin", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_unbounded_ffract");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      store_fs_colour(&b, nir_ffract(&b, u));
      ok &= check_unit_range_case("unbounded ffract", b.shader, false);
   }
   {
      nir_builder b = fs_builder("ur_neg_fsqrt");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = COLOUR_UNIF);
      store_fs_colour(&b, nir_fsqrt(&b, nir_fsat(&b, u)));
      ok &= check_unit_range_case("fsqrt(fsat(x)) not assumed <= 1.0",
                                  b.shader, false);
   }

   return ok;
}

static nir_shader *
build_blend_epilog(enum agx_chip chip, bool size_32, bool loc0_w_1,
                   bool alpha_to_one, bool const_factor,
                   bool colour_unit_range)
{
   struct agx_fs_epilog_key key = {
      .link = {
         .loc_written = 1,
         .size_32 = size_32 ? 1 : 0,
         .loc0_w_1 = loc0_w_1,
      },
      .nr_samples = 1,
      .colour_unit_range = colour_unit_range ? 1 : 0,
   };
   for (unsigned i = 0; i < 8; ++i)
      key.remap[i] = -1;
   key.remap[0] = 0;
   key.rt_formats[0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   key.blend.alpha_to_one = alpha_to_one;
   key.blend.rt[0] = (struct agx_blend_rt_key){
      .colormask = 0xf,
      .mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD,
         const_factor ? PIPE_BLENDFACTOR_CONST_COLOR : PIPE_BLENDFACTOR_SRC_ALPHA,
         PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
         PIPE_BLENDFACTOR_INV_SRC_ALPHA),
   };
   agx_fs_epilog_apply_device_policy(chip, &key);

   nir_builder b = fs_builder("unit_range_epilog");
   agx_nir_fs_epilog(&b, &key);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "unit_range_epilog");
   return b.shader;
}

static bool
test_unit_range_epilog_elision(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G, /* AGX2 legacy epilog */
      AGX_CHIP_G16G, /* AGX3B native epilog */
      AGX_CHIP_G17G, /* AGX3C native epilog */
      AGX_CHIP_G18G, /* AGX3D native epilog */
   };
   bool ok = true;

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      /* Standard 32-bit colour export: drops UNORM blend source fsat. */
      nir_shader *off = build_blend_epilog(chips[i], true, false, false, false, false);
      nir_shader *on = build_blend_epilog(chips[i], true, false, false, false, true);
      unsigned fsat_off = count_alu_op(off, nir_op_fsat);
      unsigned fsat_on = count_alu_op(on, nir_op_fsat);
      if (!(fsat_off > 0 && fsat_on == 0)) {
         fprintf(stderr, "chip %u f32 blend elision failed: off=%u on=%u\n",
                 chips[i], fsat_off, fsat_on);
         ok = false;
      }
      ralloc_free(off);
      ralloc_free(on);

      /* 16-bit colour export with loc0_w_1 + alpha_to_one: still drops fsat. */
      off = build_blend_epilog(chips[i], false, true, true, false, false);
      on = build_blend_epilog(chips[i], false, true, true, false, true);
      fsat_off = count_alu_op(off, nir_op_fsat);
      fsat_on = count_alu_op(on, nir_op_fsat);
      if (!(fsat_off > 0 && fsat_on == 0)) {
         fprintf(stderr,
                 "chip %u f16+loc0_w_1+alpha_to_one elision failed: off=%u on=%u\n",
                 chips[i], fsat_off, fsat_on);
         ok = false;
      }
      ralloc_free(off);
      ralloc_free(on);

      /* Blend with CONST_COLOR: drops exported colour fsat, keeps blend-const fsat. */
      off = build_blend_epilog(chips[i], true, false, false, true, false);
      on = build_blend_epilog(chips[i], true, false, false, true, true);
      fsat_off = count_alu_op(off, nir_op_fsat);
      fsat_on = count_alu_op(on, nir_op_fsat);
      if (!(fsat_off >= 2 && fsat_on == fsat_off - 1)) {
         fprintf(stderr,
                 "chip %u const-color blend elision failed: off=%u on=%u\n",
                 chips[i], fsat_off, fsat_on);
         ok = false;
      }
      ralloc_free(off);
      ralloc_free(on);
   }

   return ok;
}

int
main(void)
{
   bool ok = true;

   /* The colours the main exported reach the epilog's reads unchanged. */
   ok &= inline_and_check("colour hand-over", 4, MAIN_PLAIN, COLOUR0, 4, 32,
                          true);

   /* A colour component the main never wrote is undefined, as in the API. */
   ok &= inline_and_check("unwritten colour component", 3, MAIN_PLAIN, COLOUR0,
                          4, 32, true);

   /* A register the split epilog would read from the hardware or the prolog
    * has no value to hand over. */
   ok &= inline_and_check("unexported sample mask", 4, MAIN_PLAIN,
                          AGX_ABI_FOUT_SAMPLE_MASK, 1, 16, false);

   /* A narrower read of an exported register is a different value. */
   ok &= inline_and_check("width mismatch", 4, MAIN_PLAIN, COLOUR0, 4, 16,
                          false);

   /* A main that reads exported registers must start its shader part. */
   ok &= inline_and_check("main reads exports", 4, MAIN_READS_EXPORT, COLOUR0,
                          4, 32, false);

   /* Exports must be in the main's last block and must not overlap. */
   ok &= inline_and_check("export in a branch", 4, MAIN_EXPORT_IN_BRANCH,
                          COLOUR0, 4, 32, false);
   ok &= inline_and_check("overlapping exports", 4, MAIN_OVERLAPPING_EXPORTS,
                          COLOUR0, 4, 32, false);

   ok &= test_unit_range_analysis();
   ok &= test_unit_range_epilog_elision();

   return ok ? 0 : 1;
}
