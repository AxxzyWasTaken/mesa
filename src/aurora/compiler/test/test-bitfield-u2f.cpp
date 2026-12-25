#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

static float
as_float(uint32_t u)
{
   float f;
   memcpy(&f, &u, 4);
   return f;
}

static uint32_t
as_uint(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

/* Evaluate a 32-bit scalar expression over the input, as bits. */
static uint32_t
evaluate(nir_scalar v, nir_def *input, uint32_t x)
{
   v = nir_scalar_chase_movs(v);
   if (v.def == input)
      return x;
   if (nir_scalar_is_const(v))
      return nir_scalar_as_uint(v);
   if (!nir_scalar_is_alu(v)) {
      ADD_FAILURE() << "unexpected instruction";
      return 0;
   }
   auto src = [&](unsigned i) {
      return evaluate(nir_scalar_chase_alu_src(v, i), input, x);
   };
   switch (nir_scalar_alu_op(v)) {
   case nir_op_iand: return src(0) & src(1);
   case nir_op_ior: return src(0) | src(1);
   case nir_op_ushr: return src(0) >> (src(1) & 31);
   case nir_op_u2u32: return src(0) & 0xffff; /* from the 16-bit input */
   case nir_op_ubitfield_extract:
      return (src(0) >> (src(1) & 31)) & ((1u << src(2)) - 1);
   case nir_op_ubfe: {
      const uint32_t width = src(2) & 31;
      return width ? (src(0) >> (src(1) & 31)) & ((1u << width) - 1) : 0;
   }
   case nir_op_u2f32: return as_uint((float)src(0));
   case nir_op_fadd: return as_uint(as_float(src(0)) + as_float(src(1)));
   case nir_op_fmul: return as_uint(as_float(src(0)) * as_float(src(1)));
   case nir_op_ffma:
      return as_uint(
         fmaf(as_float(src(0)), as_float(src(1)), as_float(src(2))));
   default: ADD_FAILURE() << "unexpected opcode"; return 0;
   }
}

static unsigned
count(nir_function_impl *impl, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
      }
   }
   return n;
}

static unsigned
count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s)
      n += count(impl, op);
   return n;
}

struct u2f_case {
   const char *name;
   std::function<nir_def *(nir_builder *, nir_def *)> build;
   std::function<float(uint32_t)> reference;
   bool lowered;
};

static void
check(const u2f_case &c, unsigned input_bits)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", c.name);
   nir_def *input = agx_test_load_preamble(&b, 1, input_bits, 0);
   nir_def *keep = nir_mov(&b, c.build(&b, input));
   EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE), c.lowered)
      << c.name;
   if (c.lowered) {
      EXPECT_EQ(count(b.shader, nir_op_u2f32), 0u) << c.name;
   }
   nir_validate_shader(b.shader, c.name);

   nir_scalar out = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
   auto test = [&](uint32_t x) {
      if (input_bits == 16)
         x &= 0xffff;
      EXPECT_EQ(evaluate(out, input, x), as_uint(c.reference(x)))
         << c.name << " x=" << std::hex << x;
   };
   for (uint32_t x = 0; x < 0x10000; ++x)
      test(x);
   uint32_t r = 0x98762341;
   for (unsigned i = 0; i < 20000; ++i) {
      r ^= r << 13; r ^= r >> 17; r ^= r << 5;
      test(r);
   }
   ralloc_free(b.shader);
}

TEST(BitfieldU2F, ExactForQ4Nibbles)
{
   const u2f_case cases[] = {
      {"ubfe+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 4, 4)), -8.0);
       }, [](uint32_t x) { return (float)((x >> 4) & 15) - 8.0f; }, true},
      {"ubfe high field", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 15, 8)), 0.5);
       }, [](uint32_t x) { return (float)((x >> 15) & 255) + 0.5f; }, true},
      {"ubfe without add", [](nir_builder *b, nir_def *x) {
          return nir_fmul_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 8, 4)), 3.0);
       }, [](uint32_t x) { return (float)((x >> 8) & 15) * 3.0f; }, true},
      {"iand+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 0xf)), -8.0);
       }, [](uint32_t x) { return (float)(x & 15) - 8.0f; }, true},
      {"iand without add", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_iand_imm(b, x, 0xf0));
       }, [](uint32_t x) { return (float)(x & 0xf0); }, true},
      {"wide mask stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_iand_imm(b, x, 0xffffff));
       }, [](uint32_t x) { return (float)(x & 0xffffff); }, false},
      {"field past the mantissa stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 16, 8));
       }, [](uint32_t x) { return (float)((x >> 16) & 255); }, false},
      {"inexact constant does not fold", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 0, 4)), 1e-10);
       }, [](uint32_t x) { return (float)(x & 15) + 1e-10f; }, true},
   };
   for (const u2f_case &c : cases)
      check(c, 32);
}

TEST(BitfieldU2F, ShiftOfAHalfIsAField)
{
   check({"ushr of u2u32", [](nir_builder *b, nir_def *x) {
             return nir_fadd_imm(b, nir_u2f32(b, nir_ushr_imm(b, nir_u2u32(b, x), 12)), -8.0);
          }, [](uint32_t x) { return (float)((x & 0xffff) >> 12) - 8.0f; }, true}, 16);
}

/* agx_nir_fuse_algebraic_late forms ubfe, which takes offset and width
 * modulo 32: a constant field below bit 23 is the same field. */
TEST(BitfieldU2F, FusedUbfeIsAField)
{
   const u2f_case cases[] = {
      {"ubfe+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 4))), -8.0);
       }, [](uint32_t x) { return (float)((x >> 4) & 15) - 8.0f; }, true},
      {"ubfe offset modulo 32", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 36), nir_imm_int(b, 4)));
       }, [](uint32_t x) { return (float)((x >> 4) & 15); }, true},
      {"ubfe of width 0 stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 0)));
       }, [](uint32_t x) { return 0.0f; }, false},
      {"ubfe past the mantissa stays", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 16), nir_imm_int(b, 8)));
       }, [](uint32_t x) { return (float)((x >> 16) & 255); }, false},
   };
   for (const u2f_case &c : cases)
      check(c, 32);
}

/* agx_nir_opt_m5_narrow_to_float leaves a masked or shifted half as a 16-bit
 * iand or ushr: zero-extended, it is a field too. */
TEST(BitfieldU2F, NarrowedHalfIsAField)
{
   const u2f_case cases[] = {
      {"iand16+fadd folds", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_iand_imm(b, x, 0xf)), -8.0);
       }, [](uint32_t x) { return (float)(x & 15) - 8.0f; }, true},
      {"ushr16 top nibble", [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(b, nir_u2f32(b, nir_ushr_imm(b, x, 12)), -8.0);
       }, [](uint32_t x) { return (float)((x & 0xffff) >> 12) - 8.0f; }, true},
      {"ushr16 wide field", [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ushr_imm(b, x, 4));
       }, [](uint32_t x) { return (float)((x & 0xffff) >> 4); }, true},
   };
   for (const u2f_case &c : cases)
      check(c, 16);
}

/* A unary source (here u2u32) is no field: it has no second source to read. */
TEST(BitfieldU2F, UnarySourceStays)
{
   check({"u2f32 of u2u32 stays", [](nir_builder *b, nir_def *x) {
             return nir_u2f32(b, nir_u2u32(b, x));
          }, [](uint32_t x) { return (float)(x & 0xffff); }, false}, 16);
}

/* NIR's ubitfield_extract reads offset and width as signed and gives poison
 * for negative or out-of-range ones, and does not mask the offset: only a
 * well-defined field below bit 23 is rewritten, and nothing wraps.
 */
TEST(BitfieldU2F, OnlyWellDefinedFields)
{
   const struct {
      uint32_t offset, width;
      bool lowered;
   } cases[] = {
      {19, 4, true},           /* ends at bit 23 */
      {20, 4, false},          /* past the mantissa */
      {0, 24, false},
      {1, 0xffffffff, false},  /* offset + width wraps to 0 */
      {0xfffffff0, 20, false}, /* offset + width wraps to 4 */
      {33, 4, false},          /* past the bit size, not offset & 31 */
      {0xffffffe0, 4, false},  /* negative offset, & 31 = 0 */
      {0, 0xffffffff, false},  /* negative width */
      {4, 0, false},
   };
   for (const auto &c : cases) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "ubfe");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_mov(&b, nir_u2f32(&b, nir_ubitfield_extract(&b, x,
                                                      nir_imm_int(&b, c.offset),
                                                      nir_imm_int(&b, c.width))));
      EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE),
                c.lowered)
         << "offset " << c.offset << " width " << c.width;
      nir_validate_shader(b.shader, "ubfe");
      ralloc_free(b.shader);
   }
}

/* Every implementation numbers its SSA defs from zero, and the range cache
 * is keyed by index. A bound proven in the entrypoint must not answer for the
 * def with the same index in the preamble, or u2f32(x >> 4) of an unbounded
 * x would lose bits 23 and up.
 */
TEST(BitfieldU2F, RangesStayInTheirImplementation)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "two");
   nir_def *bounded = nir_iand_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 0xff);
   nir_mov(&b, nir_u2f32(&b, nir_ushr_imm(&b, bounded, 4)));

   nir_function_impl *preamble = nir_shader_get_preamble(b.shader);
   nir_builder p = nir_builder_at(nir_after_impl(preamble));
   nir_def *unbounded =
      nir_iadd_imm(&p, agx_test_load_preamble(&p, 1, 32, 0), 0xff);
   nir_store_preamble(&p, nir_u2f32(&p, nir_ushr_imm(&p, unbounded, 4)), .base = 0);
   ASSERT_EQ(bounded->index, unbounded->index);

   EXPECT_TRUE(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE));
   EXPECT_EQ(count(nir_shader_get_entrypoint(b.shader), nir_op_u2f32), 0u);
   EXPECT_EQ(count(preamble, nir_op_u2f32), 1u);
   nir_validate_shader(b.shader, "two");
   ralloc_free(b.shader);
}

/* The pass runs on every generation: a compute shader dequantizing Q4_0
 * nibbles, float((q >> 4 * i) & 15) - 8, compiles on each encoding. */
TEST(BitfieldU2F, CompilesOnEachTarget)
{
   for (enum agx_chip chip :
        {AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G16S, AGX_CHIP_G17P,
         AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "q4");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *q = nir_load_global(&b, 1, 32, addr);
      nir_def *f[4];
      for (unsigned i = 0; i < 4; ++i) {
         f[i] = nir_fadd_imm(
            &b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, q, 4 * i, 4)),
            -8.0);
      }
      nir_store_global(&b, nir_vec(&b, f, 4), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip " << chip;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* When keep_u8_bytes is set (AGX3C non-G18G), byte-aligned 8-bit fields that
 * agx_emit_alu() converts natively stay as u2f32, while sub-byte (Q4 nibble),
 * unaligned, wrapped ubfe, and unshifted non-low-byte masks still lower. */
TEST(BitfieldU2F, KeepU8BytesForNativeByteConvert)
{
   const struct {
      const char *name;
      unsigned input_bits;
      nir_def *(*build)(nir_builder *, nir_def *);
      bool lowered_with_keep;
   } cases[] = {
      {"u32 byte 0 (iand 0xff)", 32,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff)); },
       false},
      {"u32 byte 1 (ubfe 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 8)));
       },
       false},
      {"u32 byte 1 (ubitfield_extract 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubitfield_extract_imm(b, x, 8, 8));
       },
       false},
      {"u32 byte 1 + fadd (ubfe 8, 8)", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_fadd_imm(
             b, nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 8))),
             -128.0);
       },
       false},
      {"u16 low byte (iand 0xff)", 16,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff)); },
       false},
      {"u16 high byte (ushr 8)", 16,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_ushr_imm(b, x, 8)); },
       false},
      {"u32 wrapped ubfe offset (40, 8) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 40), nir_imm_int(b, 8)));
       },
       true},
      {"u32 wrapped ubfe width (8, 40) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 8), nir_imm_int(b, 40)));
       },
       true},
      {"u32 nibble (ubfe 4, 4) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 4), nir_imm_int(b, 4)));
       },
       true},
      {"u32 unaligned 8-bit (ubfe 12, 8) still lowers", 32,
       [](nir_builder *b, nir_def *x) {
          return nir_u2f32(b, nir_ubfe(b, x, nir_imm_int(b, 12), nir_imm_int(b, 8)));
       },
       true},
      {"u32 unshifted 0xff00 mask still lowers", 32,
       [](nir_builder *b, nir_def *x) { return nir_u2f32(b, nir_iand_imm(b, x, 0xff00)); },
       true},
   };
   for (const auto &c : cases) {
      /* With AGX_KEEP_U8_NONE, every case lowers cleanly. */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options, "%s", c.name);
         nir_def *x = agx_test_load_preamble(&b, 1, c.input_bits, 0);
         nir_mov(&b, c.build(&b, x));
         EXPECT_TRUE(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE))
            << c.name;
         EXPECT_EQ(count(b.shader, nir_op_u2f32), 0u) << c.name;
         nir_validate_shader(b.shader, c.name);
         ralloc_free(b.shader);
      }
      /* With AGX_KEEP_U8_ALL, native byte extracts survive intact. */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options, "%s", c.name);
         nir_def *x = agx_test_load_preamble(&b, 1, c.input_bits, 0);
         nir_mov(&b, c.build(&b, x));
         EXPECT_EQ(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_ALL),
                   c.lowered_with_keep)
            << c.name;
         EXPECT_EQ(count(b.shader, nir_op_u2f32), c.lowered_with_keep ? 0u : 1u)
            << c.name;
         nir_validate_shader(b.shader, c.name);
         ralloc_free(b.shader);
      }
   }

   /* End-to-end compile of a packed Q8 4-byte unpack shader with a constant-add
    * consumer on every target. On AGX3C (G17C), bytes 0..3 stay out of the
    * mantissa-bias path and emit native normflt byte-pair conversions. */
   unsigned g17c_instrs = 0, g17p_instrs = 0;
   for (enum agx_chip chip :
        {AGX_CHIP_G14G, AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "q8");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *q = nir_load_global(&b, 1, 32, addr);
      nir_def *f[4];
      for (unsigned i = 0; i < 4; ++i) {
         f[i] = nir_fadd_imm(
            &b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, q, 8 * i, 8)),
            -128.0);
      }
      nir_store_global(&b, nir_vec(&b, f, 4), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << "chip " << chip;
      if (chip == AGX_CHIP_G17P)
         g17p_instrs = part.info.stats.instrs;
      if (chip == AGX_CHIP_G17C) {
         g17c_instrs = part.info.stats.instrs;
         EXPECT_EQ(part.info.stats.ic, 0u);
         const uint8_t *code = static_cast<const uint8_t *>(part.binary);
         unsigned normflt_count = 0;
         for (size_t off = 0; off < part.info.main_size;) {
            const char *display = nullptr;
            signed len = agx3c_instr_length(
               code + off, part.info.main_size - off, &display);
            ASSERT_GT(len, 0) << "at offset " << off;
            if (display && strncmp(display, "normflt", 7) == 0)
               normflt_count++;
            off += (size_t)len;
         }
         EXPECT_EQ(normflt_count, 2u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }
   EXPECT_GT(g17c_instrs, 0u);
   EXPECT_LT(g17c_instrs, g17p_instrs);
}

/* NIR's ubitfield_extract reads offset and width as signed and gives poison
 * for negative or out-of-range ones, and does not mask the offset: only a
 * well-defined field below bit 23 is rewritten, and nothing wraps.
 */

TEST(BitfieldU2F, BoundedUnsignedLayer)
{
   for (bool unpack : {false, true}) {
      for (bool swap : {false, true}) {
         for (unsigned bits : {16u, 32u}) {
            for (float limit : {65534.0f, 65535.0f}) {
               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "bounded unsigned layer");
               nir_def *x = agx_test_load_preamble(&b, 1, bits, 0);
               nir_def *f = nir_u2f32(&b, x);
               nir_def *bound = nir_imm_float(&b, limit);
               nir_def *clamp = swap ? nir_fmin_agx(&b, bound, f)
                                     : nir_fmin_agx(&b, f, bound);
               nir_def *u = nir_f2u32(&b, clamp);
               nir_def *layer = unpack ? nir_unpack_32_2x16_split_x(&b, u)
                                       : nir_u2u16(&b, u);
               nir_def *keep = nir_mov(&b, layer);
               agx_nir_fold_u16_layer(b.shader);
               nir_validate_shader(b.shader, "bounded unsigned layer");
               nir_scalar out = nir_scalar_chase_movs(nir_get_scalar(keep, 0));
               EXPECT_EQ(out.def == x, bits == 16 && limit == 65535.0f);
               if (bits == 32) {
                  ASSERT_TRUE(nir_scalar_is_alu(out));
                  nir_scalar wide = nir_scalar_chase_alu_src(out, 0);
                  ASSERT_TRUE(nir_scalar_is_alu(wide));
                  EXPECT_EQ(nir_scalar_alu_op(wide),
                            limit == 65535.0f ? nir_op_umin : nir_op_f2u32);
               }
               ralloc_free(b.shader);
            }
         }
      }
   }
}

/* A face or layer selected among float constants is selected as an integer,
 * unless a constant does not convert or something else reads the float.
 */
TEST(BitfieldU2F, SelectedLayer)
{
   for (float last : {0.0f, 5.0f, -1.0f, INFINITY, NAN}) {
      for (bool shared : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "selected layer");
         nir_def *x = agx_test_load_preamble(&b, 3, 32, 0);
         nir_def *zero = nir_imm_float(&b, 0);
         nir_def *inner =
            nir_bcsel(&b, nir_flt(&b, nir_channel(&b, x, 0), zero),
                      nir_imm_float(&b, 3), nir_imm_float(&b, last));
         nir_def *face = nir_bcsel(&b, nir_flt(&b, nir_channel(&b, x, 1), zero),
                                   nir_imm_float(&b, 1), inner);
         nir_def *layer = nir_f2u32(&b, face);
         nir_def *keep = nir_mov(&b, layer);
         if (shared)
            nir_mov(&b, nir_fadd(&b, inner, nir_channel(&b, x, 2)));

         const bool folds = last >= 0 && last <= 5 && !shared;
         EXPECT_EQ(agx_nir_fold_u16_layer(b.shader), folds);
         while (agx_nir_fold_u16_layer(b.shader))
            ;
         nir_opt_constant_folding(b.shader);
         nir_validate_shader(b.shader, "selected layer");

         nir_scalar out = nir_scalar_chase_movs(nir_get_scalar(keep, 0));
         ASSERT_TRUE(nir_scalar_is_alu(out));
         if (folds) {
            ASSERT_EQ(nir_scalar_alu_op(out), nir_op_bcsel);
            EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(out, 1)), 1u);
            out = nir_scalar_chase_alu_src(out, 2);
            ASSERT_EQ(nir_scalar_alu_op(out), nir_op_bcsel);
            EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(out, 1)), 3u);
            EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(out, 2)),
                      (unsigned)last);
         } else {
            EXPECT_EQ(nir_scalar_alu_op(out), nir_op_f2u32);
         }
         ralloc_free(b.shader);
      }
   }
}

/* Folding the converted constants must not leave a vector of constants, which
 * the backend does not emit.
 */
TEST(BitfieldU2F, IntegerLayerBesideConstantVector)
{
   for (bool agx3c : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "integer layer");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *out = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *index = nir_load_local_invocation_index(&b);
      nir_def *layer = nir_f2u32(
         &b, nir_fmin_agx(&b, nir_u2f32(&b, index), nir_imm_float(&b, 65535)));
      nir_store_global(&b, nir_imm_vec4(&b, 1, 2, 3, 4), out, .align_mul = 16);
      nir_store_global(&b, layer, nir_iadd_imm(&b, out, 16), .align_mul = 16);

      if (agx3c)
         agx_preprocess_nir_m5(b.shader);
      else
         agx_preprocess_nir_g17p(b.shader);

      agx_shader_key key = {};
      key.dev.encoding =
         agx3c ? AGX_ISA_ENCODING_AGX3C : AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = agx3c ? AGX_CHIP_G17S : AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 8;

      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* The ways a shader reaches byte i of a word */
static nir_def *
byte_of(nir_builder *b, nir_def *x, unsigned i, unsigned form)
{
   if (form == 0)
      return nir_ubitfield_extract_imm(b, x, 8 * i, 8);
   if (i == 3)
      return nir_ushr_imm(b, x, 24);
   if (form == 1)
      return nir_iand_imm(b, nir_ushr_imm(b, x, 8 * i), 0xff);
   nir_def *half = nir_extract_u16(b, x, nir_imm_int(b, i / 2));
   return i & 1 ? nir_ubfe_imm(b, x, 8 * i, 8) : nir_iand_imm(b, half, 0xff);
}

/* AGX3B keeps byte 2 and both bytes of a half. It lowers a lone byte 1, and a
 * lone byte 0 if a constant is added or the word was a float. Every set of
 * bytes, in every form. */
TEST(BitfieldU2F, KeepCheapBytes)
{
   for (unsigned form = 0; form < 3; ++form) {
      for (unsigned set = 0; set < 64; ++set) {
         SCOPED_TRACE(testing::Message() << "form " << form << " set " << set);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cheap bytes");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         /* The same bytes of another word don't count as neighbours. */
         nir_def *other = agx_test_load_preamble(&b, 1, 32, 2);
         const bool from_float = set & 32;
         if (from_float) {
            x = nir_f2i32(&b, x);
            other = nir_f2u32(&b, other);
         }
         const bool add = set & 16;
         unsigned kept = 0;
         for (unsigned i = 0; i < 4; ++i) {
            const bool in_x = set & (1u << i);
            const bool neighbour_in_x = set & (1u << (i ^ 1));
            nir_def *f = nir_u2f32(&b, byte_of(&b, in_x ? x : other, i, form));
            nir_mov(&b, add ? nir_fadd_imm(&b, f, 0.5) : f);
            kept += i >= 2 || in_x == neighbour_in_x ||
                    (i == 0 && !add && !from_float);
         }
         agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_CHEAP);
         EXPECT_EQ(count(b.shader, nir_op_u2f32), kept);
         nir_validate_shader(b.shader, "cheap bytes");
         ralloc_free(b.shader);
      }
   }
}

enum byte_source {
   WORD,
   CONVERTED_FLOAT,
   WIDENED_HALF,
   UNPACKED_HALF,
   SIGNED_HALF,
   EXTRACTED_FIELD,
   PACKED_HALVES,
};

/* Conversions in an AGX3B program that converts this set of bytes */
static void
count_agx3b_conversions(unsigned set, float add, enum byte_source source,
                        unsigned *int2flt, unsigned *normflt)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "bytes");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   const bool half = source == WIDENED_HALF || source == SIGNED_HALF ||
                     source == PACKED_HALVES;
   nir_def *q = nir_load_global(&b, 1, half ? 16 : 32, addr);
   if (source == CONVERTED_FLOAT)
      q = nir_f2i32(&b, q);
   else if (source == WIDENED_HALF)
      q = nir_u2u32(&b, q);
   else if (source == SIGNED_HALF)
      q = nir_i2i32(&b, q);
   else if (source == EXTRACTED_FIELD)
      q = nir_ubitfield_extract_imm(&b, q, 8, 16);
   else if (source == PACKED_HALVES)
      q = nir_pack_32_2x16_split(&b, q, nir_iadd_imm(&b, q, 1));
   for (unsigned i = 0; i < 4; ++i) {
      if (!(set & (1u << i)))
         continue;
      nir_def *byte =
         source < WIDENED_HALF ? nir_ubitfield_extract_imm(&b, q, 8 * i, 8)
         : i == 0              ? nir_iand_imm(&b, q, 0xff)
         : source == WIDENED_HALF
            ? nir_ushr_imm(&b, q, 8)
            : nir_ushr_imm(&b, nir_unpack_32_2x16_split_x(&b, q), 8);
      nir_def *f = nir_u2f32(&b, byte);
      if (add)
         f = nir_fadd_imm(&b, f, add);
      nir_store_global(&b, f, nir_iadd_imm(&b, addr, 16 + 4 * i),
                       .align_mul = 4);
   }
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   *int2flt = *normflt = 0;
   for (size_t off = 0; off < part.info.main_size;) {
      const char *display = nullptr;
      signed len =
         agx3b_instr_length(code + off, part.info.main_size - off, &display);
      ASSERT_GT(len, 0) << "at offset " << off;
      *int2flt += display && strncmp(display, "int2flt", 7) == 0;
      *normflt += display && strncmp(display, "normflt", 7) == 0;
      off += (size_t)len;
   }
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(BitfieldU2F, AGX3BConvertsOnlyCheapBytes)
{
   const struct {
      unsigned set;
      float add;
      enum byte_source source;
      unsigned int2flt, normflt;
   } cases[] = {
      {0x1, 0.0f, WORD, 1, 0},         /* alone */
      {0x1, 0.5f, WORD, 0, 0},         /* the add takes the bias */
      {0x1, 0.5f, WIDENED_HALF, 1, 0}, /* widening it costs more */
      {0x1, 0.5f, SIGNED_HALF, 1, 0},
      {0x1, 0.5f, PACKED_HALVES, 1, 0},
      {0x1, 0.0f, EXTRACTED_FIELD, 0, 0}, /* byte 1, extracted either way */
      {0x1, 0.0f, CONVERTED_FLOAT, 0, 0}, /* a second conversion would wait */
      {0x2, 0.0f, WORD, 0, 0},
      {0x4, 0.0f, WORD, 1, 0},
      {0x5, 0.0f, WORD, 2, 0}, /* two halves */
      {0x3, 0.0f, WORD, 0, 1}, /* pairs */
      {0xf, 0.0f, WORD, 0, 2},
      {0x3, 0.0f, WIDENED_HALF, 0,
       1}, /* a pair, one byte read before widening */
      {0x3, 0.0f, UNPACKED_HALF, 0,
       1}, /* a pair, one byte read from the word */
   };
   for (const auto &c : cases) {
      SCOPED_TRACE(testing::Message() << "bytes " << c.set << " add " << c.add
                                      << " source " << c.source);
      unsigned int2flt = ~0u, normflt = ~0u;
      count_agx3b_conversions(c.set, c.add, c.source, &int2flt, &normflt);
      EXPECT_EQ(int2flt, c.int2flt);
      EXPECT_EQ(normflt, c.normflt);
   }
}

/* A field converted, scaled and offset in a loop, as in a color conversion. The
 * loop pass must not distribute the bias when that rounds. */
TEST(BitfieldU2F, LoopReassociationStaysExact)
{
   const struct {
      const char *name;
      unsigned shift, bits;
      float k, c;
      bool separate_add; /* (v + c) * k instead of v * k + c */
      bool folds;        /* no fadd is left in the loop */
   } cases[] = {
      {"byte", 0, 8, 1.402f, -128.0f * 1.402f, false, false},
      {"byte, offset first", 0, 8, 1.402f, -128.0f, true, false},
      {"10 bits", 0, 10, 1.402f, -512.0f * 1.402f, false, false},
      {"byte 1", 8, 8, 1.402f, -128.0f * 1.402f, false, false},
      {"unorm", 0, 8, 1.0f / 255.0f, 0.0f, false, true},
      {"negative scale", 0, 8, -1.402f, 0.0f, false, true},
      {"tiled lighting", 0, 8, 1.0f / 256.0f, 0.5f / 256.0f, false, true},
      {"tiled lighting, offset first", 0, 8, 1.0f / 256.0f, 0.5f, true, true},
      {"rounded sum", 0, 8, 1.0f / 256.0f, 0.1f, true, false},
   };
   for (const auto &t : cases) {
      SCOPED_TRACE(t.name);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "loop");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(
         phi, nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node)), zero);
      nir_def *x = &phi->def;
      nir_def *v =
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, x, t.shift, t.bits));
      nir_def *res;
      if (t.separate_add)
         res = nir_fmul_imm(&b, nir_fadd_imm(&b, v, t.c), t.k);
      else if (t.c == 0)
         res = nir_fmul_imm(&b, v, t.k);
      else
         res = nir_ffma(&b, v, nir_imm_float(&b, t.k), nir_imm_float(&b, t.c));
      nir_intrinsic_instr *store =
         nir_store_agx(&b, res, base, x, .format = PIPE_FORMAT_R32_FLOAT);
      nir_def *next = nir_iadd_imm(&b, x, 1);
      nir_break_if(&b, nir_ige_imm(&b, next, 1 << 20));
      nir_phi_instr_add_src(phi, nir_loop_last_block(loop), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &phi->instr);
      nir_pop_loop(&b, loop);
      nir_validate_shader(b.shader, "before");

      EXPECT_TRUE(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE));
      agx_nir_reassociate_loop_invariant_fma(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(count(b.shader, nir_op_u2f32), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fadd), t.folds ? 0u : 1u);

      unsigned wrong = 0;
      for (uint32_t i = 0; i < (1u << t.bits); ++i) {
         const float f = (float)i;
         const float want =
            t.separate_add ? (f + t.c) * t.k : fmaf(f, t.k, t.c);
         const float got = as_float(evaluate(
            nir_get_scalar(store->src[0].ssa, 0), &phi->def, i << t.shift));
         wrong += got != want;
      }
      EXPECT_EQ(wrong, 0u);
      ralloc_free(b.shader);
   }
}

TEST(BitfieldU2F, NoOpAndHighShiftLazyRangeTable)
{
   /* Shaders without u2f32 or with shift >= 23 must cleanly no-op without
    * needing range-table allocation. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bitfield_u2f_noop");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *res = mode == 0 ? nir_iadd_imm(&b, x, 1)
                               : nir_u2f32(&b, nir_ushr_imm(&b, x, 24));
      nir_mov(&b, res);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_lower_bitfield_u2f(b.shader, AGX_KEEP_U8_NONE));
      EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);
      nir_validate_shader(b.shader, "bitfield_u2f noop");
      ralloc_free(b.shader);
   }
}
