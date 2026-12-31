/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_abi.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format_r11g11b10f.h"
#include "util/u_math.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
 fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static void
fold(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

/* Evaluate the produced addresses and bounds checks with an explicit load
 * model. This tests lowering semantics; it does not execute GPU instructions
 * or establish what a real soft fault returns. */
static void
check_fetch(enum pipe_format format, unsigned components, unsigned size_B,
             unsigned vertex, bool soft_fault, bool native, bool stride_in_base)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "robust vertex fetch");
   nir_def *value = nir_load_input(&b, components, 32, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = BITFIELD_MASK(components));
   const unsigned stride_B = 4 * components;
   struct agx_velem_key attrib = {
      .format = format,
      .stride = stride_in_base ? 0 : stride_B,
      .stride_in_base = stride_in_base,
   };
   struct agx_robustness rs = {
      .level = AGX_ROBUSTNESS_D3D, .soft_fault = soft_fault,
   };
   uint64_t address;
   uint32_t clamp = agx_calculate_vbo_clamp(0x10005000000ull, format,
      size_B, stride_B, 0, &address);
   if (stride_in_base)
      address |= (uint64_t)(stride_B / 4) << AGX_ABI_VBO_BASE_STRIDE_SHIFT;
   CHECK(native ? agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false) :
                  agx_nir_lower_vbo(b.shader, &attrib, rs, false));
   /* One read attribute uses a four-half pointer followed by a two-half
    * inclusive clamp. Exercise the texture and ray-query prefixes too. */
   const unsigned uniform_base = (native ? 8 : 0) + (soft_fault ? 168 : 0);
   CHECK(agx_nir_lower_non_monolithic_uniforms_at(b.shader, 1, uniform_base));
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_preamble:
            if (nir_intrinsic_base(intr) == uniform_base) {
               CHECK(intr->def.bit_size == 64);
               replacement = nir_imm_int64(&c, address);
            } else {
               CHECK(nir_intrinsic_base(intr) == uniform_base + 4);
               CHECK(intr->def.bit_size == 32);
               replacement = nir_imm_int(&c, clamp);
            }
            break;
         case nir_intrinsic_load_attrib_clamp_agx:
            replacement = nir_imm_int(&c, clamp); break;
         case nir_intrinsic_load_vbo_base_agx:
            replacement = nir_imm_int64(&c, address); break;
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex); break;
         default: break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         uint64_t offset = (uint64_t)index << (2 + nir_intrinsic_base(intr));
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *channels[4];
         for (unsigned i = 0; i < intr->def.num_components; ++i) {
            /* Emulate the zero page and the documented zero-fill soft-fault
             * contract; give live memory a unique value in every component. */
            /* This optional control deliberately violates soft-fault zero
             * fill to distinguish explicit masking from address redirection.
             * It is not a claim about the actual hardware's fault result. */
            const char *poison_env = getenv("AURORA_TEST_POISON_NATIVE_FAULT");
            if (!poison_env)
               poison_env = getenv("ASAHI_TEST_POISON_NATIVE_FAULT");
            bool poison = native && poison_env;
            bool zero = base == AGX_ZERO_PAGE_ADDRESS ||
                        (base == 0 && !poison);
            CHECK(zero || base == 0 || base == 0x10005000000ull);
            channels[i] = nir_imm_int(&c, zero ? 0 : 3 + offset + 4 * i);
         }
         nir_def_rewrite_uses(&intr->def,
            nir_vec(&c, channels, intr->def.num_components));
         nir_instr_remove(instr);
      }
   }
   fold(b.shader);
   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         bool in_bounds = (uint64_t)(vertex + 1) * stride_B <= size_B;
         for (unsigned i = 0; i < components; ++i)
            CHECK(nir_src_comp_as_uint(intr->src[0], i) ==
                  (in_bounds ? 3 + vertex * stride_B + 4 * i : 0));
         ++stores;
      }
   }
   CHECK(stores == 1);
   nir_validate_shader(b.shader, "robust fetch control");
   ralloc_free(b.shader);
}

static void
check_fetch_64(enum pipe_format format, unsigned load_comps, unsigned load_bits,
               unsigned size_B, unsigned vertex, bool soft_fault, bool native,
               bool unaligned)
{
   const unsigned format_words = util_format_get_blocksize(format) / 4;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "64-bit vertex fetch");
   nir_def *value = nir_load_input(&b, load_comps, load_bits, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = load_bits / 8, .write_mask = BITFIELD_MASK(load_comps));
   struct agx_velem_key attrib = {
      .format = format,
      .stride = util_format_get_blocksize(format) + (unaligned ? 1 : 0),
      .unaligned = unaligned,
   };
   struct agx_robustness rs = {
      .level = AGX_ROBUSTNESS_D3D, .soft_fault = soft_fault,
   };
   uint64_t address;
   uint32_t clamp = agx_calculate_vbo_clamp(0x10005000000ull, format,
      size_B, attrib.stride, 0, &address);
   CHECK(native ? agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false) :
                  agx_nir_lower_vbo(b.shader, &attrib, rs, false));
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_attrib_clamp_agx:
            replacement = nir_imm_int(&c, clamp); break;
         case nir_intrinsic_load_vbo_base_agx:
            replacement = nir_imm_int64(&c, address); break;
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex); break;
         default: break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(intr->def.bit_size == 32);
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         bool zero = base == AGX_ZERO_PAGE_ADDRESS || base == 0;
         CHECK(zero || base == 0x10005000000ull);
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         if (unaligned) {
            CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R8_UINT);
            CHECK(intr->def.num_components == 1);
            unsigned packed =
               nir_intrinsic_base(intr) >> AGX_NIR_MEMORY_PACKED_COUNT_SHIFT;
            uint32_t val = 0;
            if (!zero) {
               unsigned bytes = packed ? packed : 1;
               for (unsigned i = 0; i < bytes; ++i)
                  val |= ((uint32_t)((3 + index + i) & 0xffu)) << (8 * i);
            }
            nir_def_rewrite_uses(&intr->def, nir_imm_int(&c, val));
         } else {
            CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
            CHECK(intr->def.num_components == format_words);
            uint64_t offset = (uint64_t)index << (2 + nir_intrinsic_base(intr));
            nir_def *channels[4];
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               channels[i] = nir_imm_int(&c, zero ? 0 : 3 + offset + 4 * i);
            nir_def_rewrite_uses(&intr->def,
               nir_vec(&c, channels, intr->def.num_components));
         }
         nir_instr_remove(instr);
      }
   }
   fold(b.shader);
   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         bool in_bounds =
            (uint64_t)vertex * attrib.stride +
               util_format_get_blocksize(format) <= size_B;
         for (unsigned i = 0; i < load_comps; ++i) {
            if (load_bits == 32) {
               uint32_t expected = 0;
               if (in_bounds && i < format_words) {
                  uint32_t off = vertex * attrib.stride + 4 * i;
                  if (unaligned) {
                     for (unsigned b_i = 0; b_i < 4; ++b_i)
                        expected |= ((uint32_t)((3 + off + b_i) & 0xffu))
                                    << (8 * b_i);
                  } else {
                     expected = 3 + off;
                  }
               }
               CHECK(nir_src_comp_as_uint(intr->src[0], i) == expected);
            } else {
               uint64_t lo = 0, hi = 0;
               if (in_bounds) {
                  uint32_t off = vertex * attrib.stride + 8 * i;
                  if (unaligned) {
                     for (unsigned b_i = 0; b_i < 4; ++b_i) {
                        lo |= ((uint64_t)((3 + off + b_i) & 0xffu)) << (8 * b_i);
                        hi |= ((uint64_t)((3 + off + 4 + b_i) & 0xffu))
                              << (8 * b_i);
                     }
                  } else {
                     lo = 3 + off;
                     hi = 3 + off + 4;
                  }
               }
               CHECK(nir_src_comp_as_uint(intr->src[0], i) == (lo | (hi << 32)));
            }
         }
         ++stores;
      }
   }
   CHECK(stores == 1);
   nir_validate_shader(b.shader, "64-bit fetch control");
   ralloc_free(b.shader);
}

/* Verify OOB alpha=1.0 for 3-component normalized/packed/float formats and
 * alpha=0.0 for 4-component formats under native_raw + soft_fault, as well as
 * unclamped el + same-binding dynamic-stride sharing. */
static void
check_oob_alpha_and_binding_sharing(void)
{
   /* 1. OOB alpha behavior on 3-comp (missing alpha -> 1.0f) vs 4-comp (0.0f). */
   const struct {
      enum pipe_format fmt;
      bool alpha_one;
   } alpha_cases[] = {
      {PIPE_FORMAT_R32G32B32_FLOAT, true},
      {PIPE_FORMAT_R8G8B8_UNORM, true},
      {PIPE_FORMAT_R16G16B16_SNORM, true},
      {PIPE_FORMAT_R11G11B10_FLOAT, true},
      {PIPE_FORMAT_R32G32B32A32_FLOAT, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, false},
      {PIPE_FORMAT_R16G16B16A16_SNORM, false},
      {PIPE_FORMAT_R10G10B10A2_UNORM, false},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(alpha_cases); ++ci) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_oob_alpha");
      nir_def *value = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_float32);
      nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      struct agx_velem_key attrib = {
         .format = alpha_cases[ci].fmt,
         .stride = util_format_get_blocksize(alpha_cases[ci].fmt),
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false));

      /* Verify el is NOT clamped before imul (only result bcsel remains) and
       * force vertex_id=5 > clamp=1 (OOB) with non-zero dummy memory loads. */
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_imul) {
                  /* Neither source of imul may be a bcsel clamp. */
                  for (unsigned s = 0; s < 2; ++s) {
                     nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
                     CHECK(!(si->type == nir_instr_type_alu &&
                             nir_instr_as_alu(si)->op == nir_op_bcsel));
                  }
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               nir_builder c = nir_builder_at(nir_before_instr(instr));
               nir_def *rep = NULL;
               if (intr->intrinsic == nir_intrinsic_load_attrib_clamp_agx)
                  rep = nir_imm_int(&c, 1);
               else if (intr->intrinsic == nir_intrinsic_load_vbo_base_agx)
                  rep = nir_imm_int64(&c, 0x10005000000ull);
               else if (intr->intrinsic == nir_intrinsic_load_vertex_id)
                  rep = nir_imm_int(&c, 5);
               if (rep) {
                  nir_def_rewrite_uses(&intr->def, rep);
                  nir_instr_remove(instr);
               }
            }
         }
      }
      fold(b.shader);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_constant_agx)
               continue;
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            nir_def *ch[4];
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               ch[i] = nir_imm_int(&c, 0x3f000000u + i);
            nir_def_rewrite_uses(&intr->def,
                                 nir_vec(&c, ch, intr->def.num_components));
            nir_instr_remove(instr);
         }
      }
      fold(b.shader);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 3) ==
                  (alpha_cases[ci].alpha_one ? 0x3f800000u : 0u));
            ++stores;
         }
      }
      CHECK(stores == 1);
      nir_validate_shader(b.shader, "vbo_oob_alpha");
      ralloc_free(b.shader);
   }

   /* 2. Same-binding dynamic-stride sharing:
    *    - slots 0, 1, 2: R32G32B32A32_FLOAT (align 4) on binding 2 -> all share slot 0
    *    - slot 3: R16G16_FLOAT (align 2) on binding 2 -> must NOT share slot 0
    *    - slot 4: R32G32B32A32_FLOAT (align 4) on binding 3 -> must NOT share slot 0 */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_binding_stride_share");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_float32);
      nir_def *a4 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_float32);
      nir_def *sum = nir_fadd(&b, nir_fadd(&b, a0, a1), nir_fadd(&b, a2, a4));
      nir_def *out = nir_fadd(&b, nir_channel(&b, sum, 0), nir_channel(&b, a3, 0));
      nir_store_global(&b, out, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 1);

      struct agx_velem_key attribs[5] = {
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R16G16_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 3},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, true));
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "vbo_binding_stride_share");

      unsigned stride_loads = 0, imuls = 0;
      uint32_t seen_slots = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_vbo_stride_agx) {
                  stride_loads++;
                  seen_slots |= BITFIELD_BIT(nir_src_as_uint(intr->src[0]));
               }
            } else if (instr->type == nir_instr_type_alu &&
                       nir_instr_as_alu(instr)->op == nir_op_imul) {
               imuls++;
            }
         }
      }
      /* Slots 0, 1, 2 share slot 0; slot 3 (align 2) and slot 4 (binding 3) separate. */
      CHECK(stride_loads == 3);
      CHECK(imuls == 3);
      CHECK(seen_slots == (BITFIELD_BIT(0) | BITFIELD_BIT(3) | BITFIELD_BIT(4)));
      ralloc_free(b.shader);
   }
}


static void
unpack_hw_format_word(enum pipe_format fmt, uint32_t word, unsigned nr_comps,
                      float out[4])
{
   switch (fmt) {
   case PIPE_FORMAT_R8_UNORM:
      CHECK(nr_comps >= 1 && nr_comps <= 4);
      for (unsigned c = 0; c < nr_comps; ++c)
         out[c] = (float)((word >> (8u * c)) & 0xffu) / 255.0f;
      break;
   case PIPE_FORMAT_R8_SNORM:
      CHECK(nr_comps >= 1 && nr_comps <= 4);
      for (unsigned c = 0; c < nr_comps; ++c) {
         int8_t s = (int8_t)((word >> (8u * c)) & 0xffu);
         out[c] = fmaxf(-1.0f, (float)s / 127.0f);
      }
      break;
   case PIPE_FORMAT_R16_UNORM:
      CHECK(nr_comps >= 1 && nr_comps <= 2);
      for (unsigned c = 0; c < nr_comps; ++c)
         out[c] = (float)((word >> (16u * c)) & 0xffffu) / 65535.0f;
      break;
   case PIPE_FORMAT_R16_SNORM:
      CHECK(nr_comps >= 1 && nr_comps <= 2);
      for (unsigned c = 0; c < nr_comps; ++c) {
         int16_t s = (int16_t)((word >> (16u * c)) & 0xffffu);
         out[c] = fmaxf(-1.0f, (float)s / 32767.0f);
      }
      break;
   case PIPE_FORMAT_R10G10B10A2_UNORM: {
      CHECK(nr_comps >= 1 && nr_comps <= 4);
      float rgba[4] = {
         (float)(word & 0x3ffu) / 1023.0f,
         (float)((word >> 10u) & 0x3ffu) / 1023.0f,
         (float)((word >> 20u) & 0x3ffu) / 1023.0f,
         (float)((word >> 30u) & 0x3u) / 3.0f,
      };
      for (unsigned c = 0; c < nr_comps; ++c)
         out[c] = rgba[c];
      break;
   }
   case PIPE_FORMAT_R11G11B10_FLOAT: {
      CHECK(nr_comps >= 1 && nr_comps <= 3);
      float rgb[3];
      r11g11b10f_to_float3(word, rgb);
      for (unsigned c = 0; c < nr_comps; ++c)
         out[c] = rgb[c];
      break;
   }
   default:
      CHECK(!"unsupported unpack_format_agx format");
   }
}

static void
eval_unpack_format_agx(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_unpack_format_agx)
            continue;
         CHECK(intr->def.bit_size == 32);
         CHECK(nir_src_is_const(intr->src[0]));
         uint32_t word = nir_src_as_uint(intr->src[0]);
         float vals[4] = {0.0f};
         unpack_hw_format_word(nir_intrinsic_format(intr), word,
                               intr->def.num_components, vals);
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *chans[4] = {NULL};
         for (unsigned i = 0; i < intr->def.num_components; ++i)
            chans[i] = nir_imm_float(&c, vals[i]);
         nir_def_rewrite_uses(&intr->def,
                              nir_vec(&c, chans, intr->def.num_components));
         nir_instr_remove(instr);
      }
   }
}

static void
eval_coalesced_loads(nir_shader *shader, const uint64_t *bases,
                     const uint32_t *clamps, unsigned vertex,
                     const uint32_t *mem_words, uint64_t mem_base,
                     unsigned mem_num_words, bool expect_zero_page)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_vbo_base_agx: {
            unsigned slot = nir_src_as_uint(intr->src[0]);
            replacement = nir_imm_int64(&c, bases[slot]);
            break;
         }
         case nir_intrinsic_load_attrib_clamp_agx: {
            unsigned slot = nir_src_as_uint(intr->src[0]);
            replacement = nir_imm_int(&c, clamps[slot]);
            break;
         }
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex);
            break;
         default:
            break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold(shader);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         unsigned base_idx = nir_intrinsic_base(intr);
         int16_t disp = (int16_t)(base_idx >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         unsigned shift = base_idx & ~(AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                                       AGX_NIR_MEMORY_BYTE_OFFSET_MASK);
         int64_t byte_off_s = ((int64_t)index << (2u + shift)) + disp;
         CHECK(byte_off_s >= 0);
         uint64_t byte_off = (uint64_t)byte_off_s;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *chans[4] = {NULL};
         if (expect_zero_page)
            CHECK(base == AGX_ZERO_PAGE_ADDRESS);
         for (unsigned i = 0; i < intr->def.num_components; ++i) {
            if (base == AGX_ZERO_PAGE_ADDRESS) {
               CHECK(byte_off + 4 * i + 4 <= AGX_ZERO_PAGE_SIZE);
               chans[i] = nir_imm_int(&c, 0);
            } else {
               CHECK(base >= mem_base);
               uint64_t addr_off = (base - mem_base) + byte_off + 4 * i;
               CHECK((addr_off & 3u) == 0);
               uint64_t widx = addr_off / 4u;
               CHECK(widx < mem_num_words);
               chans[i] = nir_imm_int(&c, mem_words[widx]);
            }
         }
         nir_def_rewrite_uses(&intr->def,
                              nir_vec(&c, chans, intr->def.num_components));
         nir_instr_remove(instr);
      }
   }
   fold(shader);
   eval_unpack_format_agx(shader);
   fold(shader);
}

static void
fold_cf(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

static unsigned
count_cf_ifs(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_cf_ifs(&nif->then_list) + count_cf_ifs(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         n += count_cf_ifs(&nir_cf_node_as_loop(node)->body);
      }
   }
   return n;
}

static void
eval_vbo_shader(nir_shader *shader, const uint64_t *bases,
                const uint32_t *clamps, const uint32_t *strides,
                unsigned vertex, const uint8_t *mem_bytes, uint64_t mem_base,
                uint32_t mem_size_B, bool allow_soft_fault,
                unsigned *loads_exec_out, unsigned *oob_faults_out)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_vbo_base_agx: {
            unsigned slot = nir_src_as_uint(intr->src[0]);
            replacement = nir_imm_int64(&c, bases[slot]);
            break;
         }
         case nir_intrinsic_load_attrib_clamp_agx: {
            unsigned slot = nir_src_as_uint(intr->src[0]);
            replacement = nir_imm_int(&c, clamps[slot]);
            break;
         }
         case nir_intrinsic_load_vbo_stride_agx: {
            CHECK(strides != NULL);
            unsigned slot = nir_src_as_uint(intr->src[0]);
            replacement = nir_imm_int(&c, strides[slot]);
            break;
         }
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex);
            break;
         default:
            break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold_cf(shader);

   unsigned loads_exec = 0;
   unsigned oob_faults = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         loads_exec++;
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         enum pipe_format fmt = nir_intrinsic_format(intr);
         unsigned base_idx = nir_intrinsic_base(intr);
         int16_t disp = (int16_t)(base_idx >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         unsigned shift = base_idx & ~(AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                                       AGX_NIR_MEMORY_BYTE_OFFSET_MASK);
         unsigned packed = (base_idx & AGX_NIR_MEMORY_PACKED_COUNT_MASK) >>
                           AGX_NIR_MEMORY_PACKED_COUNT_SHIFT;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *chans[4] = {NULL};

         if (fmt == PIPE_FORMAT_R32_UINT) {
            CHECK(packed == 0);
            int64_t byte_off_s = ((int64_t)index << (2u + shift)) + disp;
            CHECK(byte_off_s >= 0);
            uint64_t byte_off = (uint64_t)byte_off_s;
            for (unsigned i = 0; i < intr->def.num_components; ++i) {
               uint32_t word = 0;
               if (base == 0) {
                  CHECK(allow_soft_fault);
                  oob_faults++;
               } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                  if (!allow_soft_fault)
                     CHECK(byte_off + 4u * i + 4u <= AGX_ZERO_PAGE_SIZE);
               } else {
                  CHECK(base >= mem_base);
                  uint64_t off = (base - mem_base) + byte_off + 4u * i;
                  CHECK(((base + byte_off + 4u * i) & 3u) == 0);
                  if (off + 4u <= mem_size_B) {
                     memcpy(&word, mem_bytes + off, 4u);
                  } else {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  }
               }
               chans[i] = nir_imm_int(&c, word);
            }
         } else if (fmt == PIPE_FORMAT_R16_UINT) {
            uint64_t byte_off = (uint64_t)index << (1u + shift);
            if (packed > 0) {
               CHECK(intr->def.bit_size == 32);
               CHECK(intr->def.num_components == DIV_ROUND_UP(packed, 2u));
               for (unsigned i = 0; i < intr->def.num_components; ++i) {
                  uint32_t word = 0;
                  for (unsigned h = 0; h < 2u; ++h) {
                     unsigned lane = 2u * i + h;
                     if (lane >= packed)
                        break;
                     uint16_t half = 0;
                     if (base == 0) {
                        CHECK(allow_soft_fault);
                        oob_faults++;
                     } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                        if (!allow_soft_fault)
                           CHECK(byte_off + 2u * lane + 2u <=
                                 AGX_ZERO_PAGE_SIZE);
                     } else {
                        CHECK(base >= mem_base);
                        uint64_t off =
                           (base - mem_base) + byte_off + 2u * lane;
                        CHECK(((base + byte_off + 2u * lane) & 1u) == 0);
                        if (off + 2u <= mem_size_B) {
                           memcpy(&half, mem_bytes + off, 2u);
                        } else {
                           CHECK(allow_soft_fault);
                           oob_faults++;
                        }
                     }
                     word |= (uint32_t)half << (16u * h);
                  }
                  chans[i] = nir_imm_int(&c, word);
               }
            } else {
               for (unsigned i = 0; i < intr->def.num_components; ++i) {
                  uint16_t half = 0;
                  if (base == 0) {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                     if (!allow_soft_fault)
                        CHECK(byte_off + 2u * i + 2u <= AGX_ZERO_PAGE_SIZE);
                  } else {
                     CHECK(base >= mem_base);
                     uint64_t off = (base - mem_base) + byte_off + 2u * i;
                     CHECK(((base + byte_off + 2u * i) & 1u) == 0);
                     if (off + 2u <= mem_size_B) {
                        memcpy(&half, mem_bytes + off, 2u);
                     } else {
                        CHECK(allow_soft_fault);
                        oob_faults++;
                     }
                  }
                  chans[i] = nir_imm_intN_t(&c, half, intr->def.bit_size);
               }
            }
         } else if (fmt == PIPE_FORMAT_R8_UINT) {
            CHECK(disp == 0);
            uint64_t byte_off = (uint64_t)index << shift;
            if (packed > 0) {
               CHECK(intr->def.bit_size == 32);
               CHECK(intr->def.num_components == 1);
               CHECK(packed <= 4u);
               uint32_t word = 0;
               for (unsigned i = 0; i < packed; ++i) {
                  uint8_t byte = 0;
                  if (base == 0) {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                     if (!allow_soft_fault)
                        CHECK(byte_off + i + 1u <= AGX_ZERO_PAGE_SIZE);
                  } else {
                     CHECK(base >= mem_base);
                     uint64_t off = (base - mem_base) + byte_off + i;
                     if (off + 1u <= mem_size_B) {
                        byte = mem_bytes[off];
                     } else {
                        CHECK(allow_soft_fault);
                        oob_faults++;
                     }
                  }
                  word |= (uint32_t)byte << (8u * i);
               }
               chans[0] = nir_imm_int(&c, word);
            } else {
               for (unsigned i = 0; i < intr->def.num_components; ++i) {
                  uint8_t byte = 0;
                  if (base == 0) {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                     if (!allow_soft_fault)
                        CHECK(byte_off + i + 1u <= AGX_ZERO_PAGE_SIZE);
                  } else {
                     CHECK(base >= mem_base);
                     uint64_t off = (base - mem_base) + byte_off + i;
                     if (off + 1u <= mem_size_B) {
                        byte = mem_bytes[off];
                     } else {
                        CHECK(allow_soft_fault);
                        oob_faults++;
                     }
                  }
                  chans[i] = nir_imm_intN_t(&c, byte, intr->def.bit_size);
               }
            }
         } else if (fmt == PIPE_FORMAT_R8_UNORM ||
                    fmt == PIPE_FORMAT_R8_SNORM) {
            CHECK(packed == 0);
            uint64_t byte_off = (uint64_t)index << shift;
            uint32_t word = 0;
            for (unsigned i = 0; i < intr->def.num_components; ++i) {
               uint8_t bv = 0;
               if (base == 0) {
                  CHECK(allow_soft_fault);
                  oob_faults++;
               } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                  if (!allow_soft_fault)
                     CHECK(byte_off + i + 1u <= AGX_ZERO_PAGE_SIZE);
               } else {
                  CHECK(base >= mem_base);
                  uint64_t off = (base - mem_base) + byte_off + i;
                  if (off + 1u <= mem_size_B) {
                     bv = mem_bytes[off];
                  } else {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  }
               }
               word |= (uint32_t)bv << (8u * i);
            }
            float vals[4] = {0.0f};
            unpack_hw_format_word(fmt, word, intr->def.num_components, vals);
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               chans[i] = nir_imm_float(&c, vals[i]);
         } else if (fmt == PIPE_FORMAT_R16_UNORM ||
                    fmt == PIPE_FORMAT_R16_SNORM) {
            CHECK(packed == 0);
            uint64_t byte_off = (uint64_t)index << (1u + shift);
            uint16_t halfs[4] = {0};
            for (unsigned i = 0; i < intr->def.num_components; ++i) {
               if (base == 0) {
                  CHECK(allow_soft_fault);
                  oob_faults++;
               } else if (base == AGX_ZERO_PAGE_ADDRESS) {
                  if (!allow_soft_fault)
                     CHECK(byte_off + 2u * i + 2u <= AGX_ZERO_PAGE_SIZE);
               } else {
                  CHECK(base >= mem_base);
                  uint64_t off = (base - mem_base) + byte_off + 2u * i;
                  CHECK(((base + byte_off + 2u * i) & 1u) == 0);
                  if (off + 2u <= mem_size_B) {
                     memcpy(&halfs[i], mem_bytes + off, 2u);
                  } else {
                     CHECK(allow_soft_fault);
                     oob_faults++;
                  }
               }
            }
            float vals[4] = {0.0f};
            uint32_t lo_w =
               (uint32_t)halfs[0] | ((uint32_t)halfs[1] << 16u);
            unpack_hw_format_word(fmt, lo_w,
                                  MIN2(intr->def.num_components, 2u), vals);
            if (intr->def.num_components > 2u) {
               uint32_t hi_w =
                  (uint32_t)halfs[2] | ((uint32_t)halfs[3] << 16u);
               unpack_hw_format_word(fmt, hi_w, intr->def.num_components - 2u,
                                     &vals[2]);
            }
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               chans[i] = nir_imm_float(&c, vals[i]);
         } else if (fmt == PIPE_FORMAT_R10G10B10A2_UNORM ||
                    fmt == PIPE_FORMAT_R11G11B10_FLOAT) {
            CHECK(packed == 0);
            uint64_t byte_off = (uint64_t)index << (2u + shift);
            uint32_t word = 0;
            if (base == 0) {
               CHECK(allow_soft_fault);
               oob_faults++;
            } else if (base == AGX_ZERO_PAGE_ADDRESS) {
               if (!allow_soft_fault)
                  CHECK(byte_off + 4u <= AGX_ZERO_PAGE_SIZE);
            } else {
               CHECK(base >= mem_base);
               uint64_t off = (base - mem_base) + byte_off;
               CHECK(((base + byte_off) & 3u) == 0);
               if (off + 4u <= mem_size_B) {
                  memcpy(&word, mem_bytes + off, 4u);
               } else {
                  CHECK(allow_soft_fault);
                  oob_faults++;
               }
            }
            float vals[4] = {0.0f};
            unpack_hw_format_word(fmt, word, intr->def.num_components, vals);
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               chans[i] = nir_imm_float(&c, vals[i]);
         } else {
            CHECK(!"unsupported load_constant_agx format in eval_vbo_shader");
         }

         nir_def_rewrite_uses(&intr->def,
                              nir_vec(&c, chans, intr->def.num_components));
         nir_instr_remove(instr);
      }
   }
   fold_cf(shader);
   eval_unpack_format_agx(shader);
   fold_cf(shader);
   if (loads_exec_out)
      *loads_exec_out = loads_exec;
   if (oob_faults_out)
      *oob_faults_out = oob_faults;
}

static void
check_interleaved_vbo_coalescing(void)
{
   /* 1. Sodium-style terrain VAO:
    *    r8g8b8a8_unorm@0 + r32g32_uint@4 + r16g16_uint@12 + r32_uint@16
    *    stride 36 (4-attribute minimal + 6-attribute 2-chunk variants).
    */
   for (unsigned gl_robust = 0; gl_robust < 2; ++gl_robust) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_sodium4");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1),
                                    nir_channel(&b, a2, 0),
                                    nir_iadd(&b, nir_channel(&b, a2, 1), a3)),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 16},
      };
      struct agx_robustness rs = {
         .level = gl_robust ? AGX_ROBUSTNESS_GL : AGX_ROBUSTNESS_DISABLED,
         .soft_fault = !gl_robust,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_sodium4");

      unsigned load_cnt = 0, chunk128_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               load_cnt++;
               if (nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT &&
                   intr->def.num_components == 4)
                  chunk128_cnt++;
            }
         }
      }
      /* Slots 0, 1, 2 coalesce into one 128-bit R32_UINT load; slot 3 stays 1 load. */
      CHECK(load_cnt == 2);
      CHECK(chunk128_cnt == 1);
      ralloc_free(b.shader);
   }

   /* 2. Full 6-attribute stride-36 interleaved VAO -> 2 x 128-bit R32_UINT loads
    *    and a single attrib_clamp on max_end_item (slot 5) under GL robustness,
    *    plus functional evaluation for in-bounds, OOB vertex, and undersized buffer.
    */
   for (unsigned mode = 0; mode < 4; ++mode) {
      /* mode 0: DISABLED (soft_fault=true), in-bounds vertex 1
       * mode 1: GL (soft_fault=false), in-bounds vertex 1
       * mode 2: GL (soft_fault=false), OOB vertex 9 -> clamped to vertex 0
       * mode 3: GL (soft_fault=false), undersized buffer (20B) -> zero page
       */
      const bool gl_robust = mode > 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_sodium6");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *a4 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_uint32);
      nir_def *a5 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 5, .dest_type = nir_type_uint32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1),
                                    nir_channel(&b, a2, 0),
                                    nir_channel(&b, a2, 1)),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, a3, nir_channel(&b, a4, 0),
                                    nir_channel(&b, a4, 1), a5),
                       nir_imm_int64(&b, 0x10004000020ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[6] = {
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 16},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 20},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 28},
      };
      struct agx_robustness rs = {
         .level = gl_robust ? AGX_ROBUSTNESS_GL : AGX_ROBUSTNESS_DISABLED,
         .soft_fault = !gl_robust,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_sodium6");

      unsigned load_cnt = 0, clamp_cnt = 0, clamp_slot = ~0u;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
               CHECK(intr->def.num_components == 4);
               load_cnt++;
            } else if (intr->intrinsic == nir_intrinsic_load_attrib_clamp_agx) {
               clamp_cnt++;
               clamp_slot = nir_src_as_uint(intr->src[0]);
            }
         }
      }
      CHECK(load_cnt == 2);
      CHECK(count_cf_ifs(&b.impl->body) == 0);
      CHECK(clamp_cnt == (gl_robust ? 1u : 0u));
      if (gl_robust)
         CHECK(clamp_slot == 5u);

      /* Two 36-byte vertices (18 uint32 words) */
      uint32_t mem[18] = {
         /* vertex 0 (words 0..8) */
         0xff804000u, 0x11111111u, 0x22222222u, 0x00020001u,
         0x33333333u, 0x44444444u, 0x55555555u, 0x66666666u, 0x77777777u,
         /* vertex 1 (words 9..17) */
         0xff00ff00u, 0xaaaa0001u, 0xbbbb0002u, 0x12345678u,
         0xcccc0003u, 0xdddd0004u, 0xeeee0005u, 0xffff0006u, 0x99999999u,
      };
      const uint64_t mem_base = 0x10005000000ull;
      const uint32_t buf_size = (mode == 3) ? 20u : sizeof(mem);
      uint64_t bases[6];
      uint32_t clamps[6];
      for (unsigned i = 0; i < 6; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             buf_size, attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      const unsigned vertex = (mode == 2) ? 9u : 1u;
      eval_coalesced_loads(b.shader, bases, clamps, vertex, mem, mem_base,
                           ARRAY_SIZE(mem), mode == 3);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            CHECK(nir_src_is_const(intr->src[0]));
            if (mode == 3) {
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(nir_src_comp_as_uint(intr->src[0], c) == 0u);
            } else {
               const unsigned v = (mode == 2) ? 0u : 1u;
               const uint32_t *vw = &mem[v * 9];
               if (dst == 0x10004000000ull) {
                  for (unsigned c = 0; c < 4; ++c) {
                     float got = nir_src_comp_as_float(intr->src[0], c);
                     float exp = (float)((vw[0] >> (8u * c)) & 0xffu) / 255.0f;
                     CHECK(fabsf(got - exp) < 1e-5f);
                  }
               } else if (dst == 0x10004000010ull) {
                  CHECK(nir_src_comp_as_uint(intr->src[0], 0) == vw[1]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], 1) == vw[2]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], 2) == (vw[3] & 0xffffu));
                  CHECK(nir_src_comp_as_uint(intr->src[0], 3) == (vw[3] >> 16u));
               } else if (dst == 0x10004000020ull) {
                  CHECK(nir_src_comp_as_uint(intr->src[0], 0) == vw[4]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], 1) == vw[5]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], 2) == vw[6]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], 3) == vw[7]);
               } else {
                  CHECK(!"unexpected store address");
               }
            }
            stores++;
         }
      }
      CHECK(stores == 3);
      ralloc_free(b.shader);
   }

   /* 3. Non-coalescing negative cases. */
   for (unsigned neg = 0; neg < 10; ++neg) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_neg");
      const nir_alu_type dst_type =
         neg == 5 ? nir_type_float32 : nir_type_uint32;
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = dst_type);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = dst_type);
      nir_store_global(&b, neg == 5 ? nir_fadd(&b, a0, a1)
                                    : nir_iadd(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 1);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      bool dynamic_strides = false;
      bool native_raw = true;

      switch (neg) {
      case 0: attribs[0].has_binding = false; attribs[1].has_binding = false; break;
      case 1: attribs[0].has_offset = false; attribs[1].has_offset = false; break;
      case 2: attribs[0].unaligned = true; break;
      case 3:
         attribs[0].stride_in_base = true;
         attribs[1].stride_in_base = true;
         attribs[0].stride = 0;
         attribs[1].stride = 0;
         break;
      case 4:
         attribs[0].format = PIPE_FORMAT_R16_UINT;
         attribs[1].format = PIPE_FORMAT_R16_UINT;
         attribs[0].stride = 6;
         attribs[1].stride = 6;
         attribs[1].offset = 2;
         break;
      case 5:
         /* AGX2 keeps normalized formats on fixed-function HW loads. */
         native_raw = false;
         attribs[0].format = PIPE_FORMAT_R8G8_UNORM;
         attribs[1].format = PIPE_FORMAT_R8G8_UNORM;
         attribs[1].offset = 2;
         break;
      case 6: attribs[1].binding = 1; break;
      case 7: attribs[1].stride = 12; break;
      case 8:
         attribs[0].instanced = true; attribs[0].divisor = 1;
         attribs[1].instanced = true; attribs[1].divisor = 2;
         break;
      case 9:
         attribs[1].instanced = true; attribs[1].divisor = 1;
         break;
      }

      CHECK(native_raw ? agx_nir_lower_vbo_raw(b.shader, attribs, rs, dynamic_strides)
                       : agx_nir_lower_vbo(b.shader, attribs, rs, dynamic_strides));
      nir_validate_shader(b.shader, "vbo_coalesce_neg");

      unsigned load_cnt = 0, r8_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx) {
               if (nir_intrinsic_format(nir_instr_as_intrinsic(instr)) ==
                   PIPE_FORMAT_R8_UINT)
                  r8_cnt++;
               load_cnt++;
            }
         }
      }
      /* Every disqualifying case keeps 2 separate loads (no coalescing). */
      CHECK(load_cnt == 2);
      if (neg == 2)
         CHECK(r8_cnt == 1);
      ralloc_free(b.shader);
   }

   /* 4. Sub-word aligned attributes packed inside one 32-bit word:
    *    r8g8_unorm@0 + r8g8_unorm@2 -> single 1-word R32_UINT load.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_subword");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R8G8_UNORM, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8_UNORM, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 2},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_subword");

      unsigned load_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
               CHECK(intr->def.num_components == 1);
               /* Single chunk with stride_words == 2 uses hardware shift=1. */
               CHECK(nir_intrinsic_base(intr) == 1);
               load_cnt++;
            }
         }
      }
      CHECK(load_cnt == 1);

      uint32_t mem[4] = {0x10203040u, 0x0u, 0xff80ff00u, 0x0u};
      const uint64_t mem_base = 0x10005000000ull;
      uint64_t bases[2];
      uint32_t clamps[2];
      for (unsigned i = 0; i < 2; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      eval_coalesced_loads(b.shader, bases, clamps, 1u, mem, mem_base,
                           ARRAY_SIZE(mem), false);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            const float exp[4] = {0.0f, 1.0f, 128.0f / 255.0f, 1.0f};
            for (unsigned c = 0; c < 4; ++c)
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) - exp[c]) <
                     1e-5f);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 5. Duplicate load_input intrinsics for the same attribute index with
    *    non-zero component offsets and mixed 16/32-bit destinations.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_split_loads");
      nir_def *a0_xy = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 0, .component = 0,
                                      .dest_type = nir_type_float32);
      nir_def *a0_zw = nir_load_input(&b, 2, 16, nir_imm_int(&b, 0),
                                      .base = 0, .component = 2,
                                      .dest_type = nir_type_float16);
      nir_def *a1_x = nir_load_input(&b, 1, 16, nir_imm_int(&b, 0),
                                     .base = 1, .component = 0,
                                     .dest_type = nir_type_uint16);
      nir_def *a1_y = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                     .base = 1, .component = 1,
                                     .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0_xy, 0),
                                    nir_channel(&b, a0_xy, 1),
                                    nir_f2f32(&b, nir_channel(&b, a0_zw, 0)),
                                    nir_f2f32(&b, nir_channel(&b, a0_zw, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec2(&b, nir_u2u32(&b, a1_x), a1_y),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0x3);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_split_loads");

      unsigned load_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx) {
               CHECK(nir_instr_as_intrinsic(instr)->def.num_components == 2);
               load_cnt++;
            }
         }
      }
      CHECK(load_cnt == 1);

      uint32_t mem[2] = {0xff00ff00u, 0xbeefcafeu};
      const uint64_t mem_base = 0x10005000000ull;
      uint64_t bases[2];
      uint32_t clamps[2];
      for (unsigned i = 0; i < 2; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), false);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            CHECK(nir_src_is_const(intr->src[0]));
            if (dst == 0x10004000000ull) {
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], 0) - 0.0f) < 1e-4f);
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], 1) - 1.0f) < 1e-4f);
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], 2) - 0.0f) < 1e-3f);
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], 3) - 1.0f) < 1e-3f);
            } else {
               CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0xcafeu);
               CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0xbeefu);
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* 6. Aliased-offset attributes (4B + 16B both at offset 0) with an 8-byte
    *    buffer under GL robustness: slot 0 fits in 8B while slot 1 clamps to
    *    AGX_ZERO_PAGE_ADDRESS; the coalesced 16B load must redirect to
    *    AGX_ZERO_PAGE_ADDRESS rather than reading past the 8-byte buffer.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_aliased_oob");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_iadd(&b, a1, a0),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32B32A32_UINT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_aliased_oob");

      uint32_t mem[2] = {0x12345678u, 0x9abcdef0u};
      const uint64_t mem_base = 0x10005000000ull;
      uint64_t bases[2];
      uint32_t clamps[2];
      for (unsigned i = 0; i < 2; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             8u, attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      CHECK(bases[0] == mem_base);
      CHECK(bases[1] == AGX_ZERO_PAGE_ADDRESS);
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), true);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            for (unsigned c = 0; c < 4; ++c)
               CHECK(nir_src_comp_as_uint(intr->src[0], c) == 0u);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 7. Instanced coalesced attributes must include base_instance (matching
    *    pass() for glDrawElementsInstancedBaseInstance).
    */
   for (unsigned div_case = 0; div_case < 2; ++div_case) {
      const uint32_t divisor = div_case ? 3u : 1u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_instanced_base");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .divisor = divisor,
          .instanced = true, .has_binding = true, .binding = 0,
          .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .divisor = divisor,
          .instanced = true, .has_binding = true, .binding = 0,
          .has_offset = true, .offset = 8},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_instanced_base");

      unsigned load_cnt = 0, inst_id_cnt = 0, base_inst_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx)
               load_cnt++;
            else if (intr->intrinsic == nir_intrinsic_load_instance_id)
               inst_id_cnt++;
            else if (intr->intrinsic == nir_intrinsic_load_base_instance)
               base_inst_cnt++;
         }
      }
      CHECK(load_cnt == 1);
      CHECK(inst_id_cnt == 1);
      CHECK(base_inst_cnt == 1);
      CHECK(BITSET_TEST(b.shader->info.system_values_read,
                        SYSTEM_VALUE_BASE_INSTANCE));
      ralloc_free(b.shader);
   }

   /* 8. Partial-last-vertex / mismatched-clamp buffer (e.g. 40-byte buffer with
    *    stride 36: slot 0 at offset 0 has clamp 1 while slot 1 at offset 4 has
    *    clamp 0; also 16 KiB BO with buffer_offset=12, stride=16: clamps 1023
    *    vs 1022). Attributes with mismatched clamps must not share a coalesce
    *    binding so vertex 1 reads strictly in-bounds slot 0 intact while
    *    clamping OOB slot 1 to vertex 0. Well-formed N*stride and tightly
    *    packed (N-1)*stride + max_end buffers yield identical clamps and
    *    continue to coalesce.
    */
   {
      const uint64_t mem_base = 0x10005000000ull;
      uint64_t page_b0, page_b1;
      uint32_t page_c0 = agx_calculate_vbo_clamp(
         mem_base + 12u, PIPE_FORMAT_R32_UINT, 16384u - 12u, 16u, 0u, &page_b0);
      uint32_t page_c1 = agx_calculate_vbo_clamp(
         mem_base + 12u, PIPE_FORMAT_R32_UINT, 16384u - 12u, 16u, 4u, &page_b1);
      CHECK(page_c0 == 1023u && page_c1 == 1022u);

      uint64_t bases[2];
      uint32_t clamps[2];
      clamps[0] = agx_calculate_vbo_clamp(mem_base, PIPE_FORMAT_R32_UINT,
                                          40u, 36u, 0u, &bases[0]);
      clamps[1] = agx_calculate_vbo_clamp(mem_base, PIPE_FORMAT_R32_UINT,
                                          40u, 36u, 4u, &bases[1]);
      CHECK(clamps[0] == 1u && clamps[1] == 0u);
      CHECK(bases[0] == mem_base && bases[1] == mem_base + 4u);

      /* Mismatched clamps => caller leaves has_binding=false; vertex 1 must
       * preserve in-bounds slot 0 (word 9) and clamp OOB slot 1 to vertex 0
       * (word 1).
       */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_mismatched_clamp_partial");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec2(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x3);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = false, .has_offset = false},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = false, .has_offset = false},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_mismatched_clamp_partial");

      uint32_t mem[10] = {
         0x10000001u, 0x20000002u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0x30000003u,
      };
      eval_coalesced_loads(b.shader, bases, clamps, 1u, mem, mem_base,
                           ARRAY_SIZE(mem), false);
      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0x30000003u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0x20000002u);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);

      /* Tightly packed 2-vertex buffer (44B = 1*36 + 8): equal clamps (1 == 1)
       * coalesce into one 8-byte load and return vertex 1 for both slots.
       */
      uint64_t packed_bases[2];
      uint32_t packed_clamps[2];
      packed_clamps[0] = agx_calculate_vbo_clamp(
         mem_base, PIPE_FORMAT_R32_UINT, 44u, 36u, 0u, &packed_bases[0]);
      packed_clamps[1] = agx_calculate_vbo_clamp(
         mem_base, PIPE_FORMAT_R32_UINT, 44u, 36u, 4u, &packed_bases[1]);
      CHECK(packed_clamps[0] == 1u && packed_clamps[1] == 1u);

      nir_builder bp = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_matched_clamp_packed");
      nir_def *p0 = nir_load_input(&bp, 1, 32, nir_imm_int(&bp, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *p1 = nir_load_input(&bp, 1, 32, nir_imm_int(&bp, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&bp, nir_vec2(&bp, p0, p1),
                       nir_imm_int64(&bp, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x3);
      struct agx_velem_key pattribs[2] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
      };
      CHECK(agx_nir_lower_vbo_raw(bp.shader, pattribs, rs, false));
      nir_validate_shader(bp.shader, "vbo_matched_clamp_packed");

      uint32_t pmem[11] = {
         0x10000001u, 0x20000002u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
         0x30000003u, 0x40000004u,
      };
      eval_coalesced_loads(bp.shader, packed_bases, packed_clamps, 1u, pmem,
                           mem_base, ARRAY_SIZE(pmem), false);
      unsigned pstores = 0;
      nir_foreach_block(block, bp.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0x30000003u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0x40000004u);
            pstores++;
         }
      }
      CHECK(pstores == 1);
      ralloc_free(bp.shader);
   }
}

static void
count_alu_ops(nir_shader *nir, unsigned *udivs, unsigned *ushrs, unsigned *uges)
{
   *udivs = 0;
   *ushrs = 0;
   *uges = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         if (op == nir_op_udiv)
            (*udivs)++;
         else if (op == nir_op_ushr)
            (*ushrs)++;
         else if (op == nir_op_uge)
            (*uges)++;
      }
   }
}

static void
eval_instanced_divisor(uint32_t divisor, uint32_t instance_id,
                       uint32_t base_instance, bool coalesced)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "instanced divisor");
   nir_def *a0 = nir_load_input(&b, coalesced ? 2 : 4, 32, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_def *out = a0;
   struct agx_velem_key attribs[2] = {
      {
         .format = coalesced ? PIPE_FORMAT_R32G32_UINT : PIPE_FORMAT_R32G32B32A32_UINT,
         .stride = 16,
         .instanced = true,
         .divisor = divisor,
      },
   };
   if (coalesced) {
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
         .base = 1, .dest_type = nir_type_uint32);
      out = nir_iadd(&b, a0, a1);
      attribs[0].has_binding = true;
      attribs[0].binding = 0;
      attribs[0].has_offset = true;
      attribs[0].offset = 0;
      attribs[1] = (struct agx_velem_key){
         .format = PIPE_FORMAT_R32G32_UINT,
         .stride = 16,
         .instanced = true,
         .divisor = divisor,
         .has_binding = true,
         .binding = 0,
         .has_offset = true,
         .offset = 8,
      };
   }
   nir_store_global(&b, out, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = coalesced ? 0x3 : 0xf);
   struct agx_robustness rs = {.level = AGX_ROBUSTNESS_GL};
   CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));

   unsigned udivs = 0, ushrs = 0, uges = 0;
   count_alu_ops(b.shader, &udivs, &ushrs, &uges);
   if (divisor == 0 || divisor == 1) {
      CHECK(udivs == 0 && ushrs == 0 && uges == 0);
   } else if (util_is_power_of_two_nonzero(divisor)) {
      CHECK(udivs == 0 && ushrs == 1 && uges == 0);
   } else {
      CHECK(udivs == 1 && uges == 0);
   }

   /* Lower constant udiv exactly as agx_compile_shader_nir() does and verify
    * exact quotient reaches the VBO load element index. */
   NIR_PASS(_, b.shader, nir_opt_idiv_const, 16);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *rep = NULL;
         if (intr->intrinsic == nir_intrinsic_load_instance_id)
            rep = nir_imm_int(&c, instance_id);
         else if (intr->intrinsic == nir_intrinsic_load_base_instance)
            rep = nir_imm_int(&c, base_instance);
         else if (intr->intrinsic == nir_intrinsic_load_vbo_base_agx)
            rep = nir_imm_int64(&c, 0x10005000000ull +
                                    (uint64_t)nir_src_as_uint(intr->src[0]) * 8u);
         else if (intr->intrinsic == nir_intrinsic_load_attrib_clamp_agx)
            rep = nir_imm_int(&c, UINT32_MAX);
         if (rep) {
            nir_def_rewrite_uses(&intr->def, rep);
            nir_instr_remove(instr);
         }
      }
   }
   fold(b.shader);

   const uint32_t expected_el =
      (divisor > 0 ? instance_id / divisor : 0u) + base_instance;
   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t byte_off = (uint64_t)nir_src_as_uint(intr->src[1]) <<
                             (2u + nir_intrinsic_base(intr));
         CHECK(byte_off == (uint64_t)expected_el * 16u);
         loads++;
      }
   }
   CHECK(loads == 1);
   nir_validate_shader(b.shader, "instanced divisor");
   ralloc_free(b.shader);
}

static void
check_instanced_divisor_lowering(void)
{
   const uint32_t divisors[] = {0, 1, 2, 3, 4, 5, 7, 13, 16};
   const uint32_t instances[] = {0, 1, 2, 3, 5, 6, 7, 13, 99, 1000, 65535};
   for (unsigned d = 0; d < ARRAY_SIZE(divisors); ++d) {
      for (unsigned i = 0; i < ARRAY_SIZE(instances); ++i) {
         eval_instanced_divisor(divisors[d], instances[i], 11, false);
         eval_instanced_divisor(divisors[d], instances[i], 11, true);
      }
   }

   /* Contrasting check: non-instanced vertex fetch emits no udiv/ushr/uge. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "non-instanced contrast");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_store_global(&b, v, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = 0xf);
   struct agx_velem_key attrib = {
      .format = PIPE_FORMAT_R32G32B32A32_UINT,
      .stride = 16,
      .instanced = false,
   };
   struct agx_robustness rs = {.level = AGX_ROBUSTNESS_DISABLED};
   CHECK(agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false));
   unsigned udivs = 0, ushrs = 0, uges = 0;
   count_alu_ops(b.shader, &udivs, &ushrs, &uges);
   CHECK(udivs == 0 && ushrs == 0 && uges == 0);
   ralloc_free(b.shader);
}

static unsigned
count_load_constant_agx(nir_shader *shader, unsigned *max_comps_out)
{
   unsigned n = 0, max_c = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
            n++;
            max_c = MAX2(max_c, intr->def.num_components);
         }
      }
   }
   if (max_comps_out)
      *max_comps_out = max_c;
   return n;
}

static void
check_cross_block_vbo_coalescing(void)
{
   const struct agx_robustness rs = {
      .level = AGX_ROBUSTNESS_DISABLED,
      .soft_fault = true,
   };

   /* 1. Positive: 20B interleaved terrain layout split across a fallthrough if.
    * b0 reads a0 (off 0, 8B) + a3 (off 16, 4B); post-if reads a1 (off 8, 4B) +
    * a2 (off 12, 4B). Cross-block coalescing merges a0+a1+a2 into one 16B load
    * in b0 (3 -> 2 total loads) and preserves exact unpacked values.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_terrain");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *cond = nir_ine_imm(&b, a3, 0);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *tval = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *eval = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, tval, eval);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, sel, nir_channel(&b, a1, 2),
                                    nir_channel(&b, a2, 1), a3),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 16},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_terrain");

      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 4);

      uint32_t mem[5] = {0x11u, 0x22u, 0x04030201u, 0x00060005u, 0x99u};
      uint64_t mem_base = 0x1000000000ull;
      uint64_t bases[4] = {mem_base, mem_base + 8, mem_base + 12, mem_base + 16};
      uint32_t clamps[4] = {0, 0, 0, 0};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base, 5, false);
      nir_opt_constant_folding(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_opt_constant_folding(b.shader);
      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0x12u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0x03u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 0x06u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 3) == 0x99u);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 2. Negative: attribute read only inside a conditional branch arm must not
    * be hoisted out and speculatively loaded on the untaken path.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_no_hoist_conditional");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *tval = nir_iadd(&b, a0, a1);
      nir_push_else(&b, nif);
      nir_pop_if(&b, nif);
      nir_def *res = nir_if_phi(&b, tval, a0);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x3);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_no_hoist_conditional");
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 2);
      ralloc_free(b.shader);
   }

   /* 3. Negative: early return in an intervening if and loops break fallthrough. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options,
         mode == 0 ? "vbo_no_cross_return" : "vbo_no_cross_loop");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      if (mode == 0) {
         nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
         nir_jump(&b, nir_jump_return);
         nir_pop_if(&b, nif);
      } else {
         nir_loop *loop = nir_push_loop(&b);
         nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, nif);
         nir_pop_loop(&b, loop);
      }
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_iadd(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x3);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_no_cross_exit_or_loop");
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 2);
      ralloc_free(b.shader);
   }

   /* 4. Negative: zero-win split (per-block already achieves 2 loads) must not
    * carry words across an if for zero load reduction.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_no_zero_win_cross");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, sel, nir_channel(&b, a1, 0),
                                    nir_channel(&b, a2, 0),
                                    nir_channel(&b, a2, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 16},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_no_zero_win_cross");
      /* b0 keeps its 2-word load; post-if coalesces a1+a2 into 1 4-word load. */
      CHECK(count_load_constant_agx(b.shader, NULL) == 2);
      nir_block *b0 = nir_start_block(b.impl);
      nir_foreach_instr(instr, b0) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_constant_agx)
            CHECK(nir_instr_as_intrinsic(instr)->def.num_components == 2);
      }
      ralloc_free(b.shader);
   }

   /* 5. Negative: high divergent live-register pressure across an intervening
    * if (> 64 half-regs) suppresses cross-block coalescing to protect occupancy.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_high_pressure_guard");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *live[34];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = nir_iadd_imm(&b, nir_channel(&b, a0, i & 1), i + 1);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, live[0], 0));
      nir_def *acc_t = live[0];
      for (unsigned i = 1; i < ARRAY_SIZE(live); ++i)
         acc_t = nir_ixor(&b, acc_t, live[i]);
      nir_push_else(&b, nif);
      nir_def *acc_e = nir_iadd(&b, live[0], live[1]);
      nir_pop_if(&b, nif);
      nir_def *acc = nir_if_phi(&b, acc_t, acc_e);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, acc, a1, a2, nir_channel(&b, a0, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_high_pressure_guard");
      /* High pressure (> 64 half-regs) keeps a0 in b0 and a1+a2 coalesced in b3. */
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 2);
      ralloc_free(b.shader);
   }

   /* 6. Multi-binding and multi-region liveness/pressure invalidation:
    *    Region 1 (before loop) mutates the IR via cross-block coalescing of
    *    binding 0 and binding 1; Region 2 (after loop) has another cross-block
    *    group (binding 2) that must recompute fresh liveness/pressure after
    *    prior mutations instead of using stale metadata.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_multi_region");
      /* Region 1: two bindings (0 and 1) spanning a fallthrough if. */
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *b0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_if *if1 = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t1 = nir_iadd_imm(&b, nir_channel(&b, b0, 0), 3);
      nir_push_else(&b, if1);
      nir_def *e1 = nir_iadd_imm(&b, nir_channel(&b, b0, 1), 5);
      nir_pop_if(&b, if1);
      nir_def *s1 = nir_if_phi(&b, t1, e1);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *b1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *r1 = nir_iadd(&b, nir_iadd(&b, a0, a1), nir_iadd(&b, b0, b1));

      /* Intervening loop separates Region 1 from Region 2. */
      nir_loop *loop = nir_push_loop(&b);
      nir_if *brk = nir_push_if(&b, nir_ine_imm(&b, s1, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, brk);
      nir_pop_loop(&b, loop);

      /* Region 2: binding 2 spans a second fallthrough if after the loop. */
      nir_def *c0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_uint32);
      nir_if *if2 = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, c0, 0), 0));
      nir_def *t2 = nir_iadd(&b, nir_channel(&b, r1, 0), s1);
      nir_push_else(&b, if2);
      nir_def *e2 = nir_iadd(&b, nir_channel(&b, r1, 1), s1);
      nir_pop_if(&b, if2);
      nir_def *s2 = nir_if_phi(&b, t2, e2);
      nir_def *c1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 5, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, s2, nir_channel(&b, c0, 1),
                                    nir_channel(&b, c1, 0),
                                    nir_channel(&b, c1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[6] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 2, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 2, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_multi_region");
      /* Each of the 3 bindings coalesces its 2x8B cross-block loads into 1x16B. */
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 3);
      CHECK(max_c == 4);
      ralloc_free(b.shader);
   }

   /* 6b. Stale-pressure regression test: two cross-block binding groups across
    *     the same fallthrough if with 27 divergent live 32-bit values (54
    *     half-regs). Binding 0 coalesces (carrying a 4-word NIR vec4 = 8
    *     half-regs across the if -> refreshed peak 62). Binding 1 must see the
    *     refreshed peak (62 + 4 > 64) and suppress its cross-block coalesce.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_refresh_peak");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *b0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_def *seed = nir_iadd(&b, nir_channel(&b, a0, 0), nir_channel(&b, b0, 0));
      nir_def *seed2 = nir_iadd(&b, nir_channel(&b, a0, 1), nir_channel(&b, b0, 1));
      nir_def *live[27];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = nir_iadd_imm(&b, (i & 1) ? seed : seed2, i + 1);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, live[0], 0));
      nir_def *acc_t = live[0];
      for (unsigned i = 1; i < ARRAY_SIZE(live); ++i)
         acc_t = nir_ixor(&b, acc_t, live[i]);
      nir_push_else(&b, nif);
      nir_def *acc_e = nir_iadd(&b, live[0], live[1]);
      nir_pop_if(&b, nif);
      nir_def *acc = nir_if_phi(&b, acc_t, acc_e);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *b1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, acc, nir_channel(&b, a1, 0),
                                    nir_channel(&b, b1, 0),
                                    nir_iadd(&b, nir_channel(&b, a1, 1),
                                             nir_channel(&b, b1, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_refresh_peak");
      /* Binding 0 coalesces (1 load); binding 1 stays split (2 loads) -> 3 total. */
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 3);
      CHECK(max_c == 4);
      ralloc_free(b.shader);
   }

   /* 7. Split-component load accounting across distinct blocks:
    *    b0 loads a0.x (off 0..8), b1 loads a0.y (off 0..8), b2 loads a1 (8..16)
    *    and a2 (16..24). Per-block cost is 3 loads (a0.x in b0, a0.y in b1,
    *    coalesced a1+a2 in b2). Cross-block coalescing a0+a1 cuts loads 3 -> 2.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_split_comp");
      nir_def *a0x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .component = 0,
                                    .dest_type = nir_type_uint32);
      nir_if *if1 = nir_push_if(&b, nir_ine_imm(&b, a0x, 0));
      nir_def *t1 = nir_iadd_imm(&b, a0x, 1);
      nir_push_else(&b, if1);
      nir_def *e1 = nir_iadd_imm(&b, a0x, 2);
      nir_pop_if(&b, if1);
      nir_def *s1 = nir_if_phi(&b, t1, e1);

      nir_def *a0y = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .component = 1,
                                    .dest_type = nir_type_uint32);
      nir_if *if2 = nir_push_if(&b, nir_ine_imm(&b, a0y, 0));
      nir_def *t2 = nir_iadd(&b, s1, a0y);
      nir_push_else(&b, if2);
      nir_def *e2 = nir_ixor(&b, s1, a0y);
      nir_pop_if(&b, if2);
      nir_def *s2 = nir_if_phi(&b, t2, e2);

      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, s2, nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1),
                                    nir_iadd(&b, nir_channel(&b, a2, 0),
                                             nir_channel(&b, a2, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 16},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_split_comp");
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 4);

      uint32_t mem[6] = {0x10u, 0x20u, 0x33u, 0x44u, 0x55u, 0x66u};
      uint64_t mem_base = 0x1000000000ull;
      uint64_t bases[3] = {mem_base, mem_base + 8, mem_base + 16};
      uint32_t clamps[3] = {0, 0, 0};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base, 6, false);
      nir_opt_constant_folding(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_opt_constant_folding(b.shader);
      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            /* a0x=0x10 -> t1=0x11; a0y=0x20 -> t2=0x31 */
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0x31u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0x33u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 0x44u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 3) == 0xbbu);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 8. Native hardware-converted formats (normflt / unpack / W16 halves)
    *    now coalesce cleanly across blocks (2 -> 1 R32_UINTx3 load) while
    *    keeping native unpack_format_agx / W16 half extraction (zero SW
    *    fmul/fdiv unpack and 0-ULP bit-exact output).
    */
   const struct {
      enum pipe_format fmt;
      enum pipe_format unpack_fmt;
      uint32_t raw_word;
      float exp[3];
   } native_cases[] = {
      {
         PIPE_FORMAT_R8G8B8A8_UNORM,
         PIPE_FORMAT_R8_UNORM,
         0xff804010u,
         {16.0f / 255.0f, 64.0f / 255.0f, 128.0f / 255.0f},
      },
      {
         PIPE_FORMAT_R10G10B10A2_UNORM,
         PIPE_FORMAT_R10G10B10A2_UNORM,
         (3u << 30) | (512u << 20) | (255u << 10) | 127u,
         {127.0f / 1023.0f, 255.0f / 1023.0f, 512.0f / 1023.0f},
      },
      {
         PIPE_FORMAT_R16G16_FLOAT,
         PIPE_FORMAT_NONE,
         0x40003c00u, /* 1.0f, 2.0f */
         {1.0f, 2.0f, 1.0f},
      },
   };
   for (unsigned fi = 0; fi < ARRAY_SIZE(native_cases); ++fi) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options,
         "vbo_cross_block_native_coalesce");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      unsigned comps = util_format_get_nr_components(native_cases[fi].fmt);
      nir_def *a1 = nir_load_input(&b, comps, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1),
                                    nir_channel(&b, a1, comps > 2 ? 2 : 0)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 12, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = native_cases[fi].fmt, .stride = 12, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_native_coalesce");
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 1);
      CHECK(max_c == 3);

      unsigned unpack_cnt = 0, sw_fp_alu = 0, half_unpack_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_unpack_format_agx) {
                  CHECK(nir_intrinsic_format(intr) ==
                        native_cases[fi].unpack_fmt);
                  unpack_cnt++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(instr)->op;
               if (op == nir_op_fmul || op == nir_op_fdiv)
                  sw_fp_alu++;
               if (op == nir_op_unpack_32_2x16_split_x ||
                   op == nir_op_unpack_32_2x16_split_y)
                  half_unpack_cnt++;
            }
         }
      }
      CHECK(sw_fp_alu == 0);
      if (native_cases[fi].unpack_fmt != PIPE_FORMAT_NONE)
         CHECK(unpack_cnt == 1);
      else
         CHECK(half_unpack_cnt == 2);

      uint32_t mem[3] = {5u, 9u, native_cases[fi].raw_word};
      const uint64_t mem_base = 0x10005000000ull;
      uint64_t bases[2] = {mem_base, mem_base + 8u};
      uint32_t clamps[2] = {0u, 0u};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), false);
      fold_cf(b.shader);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) == fui(6.0f));
            for (unsigned c = 0; c < 3; ++c)
               CHECK(fui(nir_src_comp_as_float(intr->src[0], c + 1)) ==
                     fui(native_cases[fi].exp[c]));
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 9. Sodium 20B layout with actual RGBA8_UNORM + RG16_UINT in merge block:
    *    already per-block coalesced, so cross-block merges a0+a1+a2 (3 -> 2).
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_sodium_20b");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a3, 3), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 3),
                                    nir_u2f32(&b, nir_channel(&b, a2, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R8G8B8A8_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 16},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_sodium_20b");
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 4);
      ralloc_free(b.shader);
   }
}

static void
count_if_branch_loads(nir_if *nif, unsigned *then_loads, unsigned *then_bcsels,
                      unsigned *else_loads)
{
   unsigned tl = 0, tb = 0, el = 0;
   nir_foreach_block_in_cf_node(blk, &nif->cf_node) {
      bool in_then = blk->cf_node.parent == &nif->cf_node &&
                     blk == nir_if_first_then_block(nif);
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_constant_agx) {
            if (in_then)
               tl++;
            else
               el++;
         } else if (in_then && instr->type == nir_instr_type_alu &&
                    nir_instr_as_alu(instr)->op == nir_op_bcsel) {
            tb++;
         }
      }
   }
   if (then_loads)
      *then_loads = tl;
   if (then_bcsels)
      *then_bcsels = tb;
   if (else_loads)
      *else_loads = el;
}

static nir_if *
find_first_if(nir_function_impl *impl)
{
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static void
check_vbo_coalesce_robust_dynamic_cross16(void)
{
   const uint64_t mem_base = 0x10005000000ull;

   /* A. AGX_ROBUSTNESS_D3D versioned fast/slow coalescing across both
    *    soft_fault modes: in-bounds, OOB vertex, partial-last-stride (v0 fast
    *    and v1 slow), 0-byte buffer, and partial-first-vertex buffer.
    */
   for (unsigned soft = 0; soft < 2; ++soft) {
      for (unsigned scen = 0; scen < 6; ++scen) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_d3d");
         nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_float32);
         nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                      .base = 1, .dest_type = nir_type_uint32);
         nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                          .align_mul = 4, .write_mask = 0xf);
         nir_store_global(&b, a1, nir_imm_int64(&b, 0x10004000010ull),
                          .align_mul = 4, .write_mask = 0x1);

         struct agx_velem_key attribs[2] = {
            {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 16,
             .has_binding = true, .binding = 0, .has_offset = true, .offset = 0,
             .coalesce_runtime_bounds = true},
            {.format = PIPE_FORMAT_R32_UINT, .stride = 16,
             .has_binding = true, .binding = 0, .has_offset = true,
             .offset = 12, .coalesce_runtime_bounds = true},
         };
         struct agx_robustness rs = {
            .level = AGX_ROBUSTNESS_D3D,
            .soft_fault = soft != 0,
         };
         CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
         nir_validate_shader(b.shader, "vbo_coalesce_d3d");

         if (scen == 0) {
            CHECK(count_cf_ifs(&b.impl->body) == 1);
            nir_if *nif = find_first_if(b.impl);
            CHECK(nif != NULL);
            unsigned tl = 0, tb = 0, el = 0;
            count_if_branch_loads(nif, &tl, &tb, &el);
            CHECK(tl == 1 && tb == 0 && el == 2);
         }

         const float fvals[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
         uint32_t mem[8];
         memcpy(&mem[0], &fvals[0], 12);
         mem[3] = 0x11223344u;
         memcpy(&mem[4], &fvals[3], 12);
         mem[7] = 0x55667788u;

         const uint32_t buf_sizes[6] = {32u, 32u, 28u, 28u, 0u, 12u};
         const unsigned verts[6] = {1u, 5u, 0u, 1u, 0u, 0u};
         const bool expect_fast[6] = {true, false, true, false, false, false};

         uint64_t bases[2];
         uint32_t clamps[2];
         for (unsigned i = 0; i < 2; ++i) {
            clamps[i] = agx_calculate_vbo_clamp(
               mem_base, attribs[i].format, buf_sizes[scen], attribs[i].stride,
               attribs[i].offset, &bases[i]);
         }

         unsigned loads_exec = 0, oob_faults = 0;
         eval_vbo_shader(b.shader, bases, clamps, NULL, verts[scen],
                         (const uint8_t *)mem, mem_base, buf_sizes[scen],
                         rs.soft_fault, &loads_exec, &oob_faults);
         CHECK(loads_exec == (expect_fast[scen] ? 1u : 2u));
         if (expect_fast[scen])
            CHECK(oob_faults == 0);

         unsigned stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_global)
                  continue;
               uint64_t dst = nir_src_as_uint(intr->src[1]);
               CHECK(nir_src_is_const(intr->src[0]));
               if (dst == 0x10004000000ull) {
                  float exp[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                  if (scen == 0 || scen == 3) {
                     exp[0] = 4.0f; exp[1] = 5.0f; exp[2] = 6.0f;
                  } else if (scen == 2 || scen == 5) {
                     exp[0] = 1.0f; exp[1] = 2.0f; exp[2] = 3.0f;
                  }
                  for (unsigned c = 0; c < 4; ++c)
                     CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) -
                                 exp[c]) < 1e-5f);
               } else {
                  uint32_t exp_u = 0u;
                  if (scen == 0)
                     exp_u = 0x55667788u;
                  else if (scen == 2)
                     exp_u = 0x11223344u;
                  CHECK(nir_src_comp_as_uint(intr->src[0], 0) == exp_u);
               }
               stores++;
            }
         }
         CHECK(stores == 2);
         ralloc_free(b.shader);
      }
   }

   /* B. Aliased offsets (delta == 0) and anchor == max_end under D3D
    *    robustness: 0B (both zero page -> hi_base != AGX_ZERO_PAGE_ADDRESS),
    *    8B (partial -> slow path keeps 4B slot intact, zeros 16B slot), 16B
    *    (fast path).
    */
   for (unsigned order = 0; order < 2; ++order) {
      const uint32_t sizes[3] = {0u, 8u, 16u};
      for (unsigned si = 0; si < ARRAY_SIZE(sizes); ++si) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_d3d_alias");
         nir_def *a0 = nir_load_input(&b, order ? 4 : 1, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_uint32);
         nir_def *a1 = nir_load_input(&b, order ? 1 : 4, 32, nir_imm_int(&b, 0),
                                      .base = 1, .dest_type = nir_type_uint32);
         nir_def *scalar = order ? a1 : a0;
         nir_def *vec = order ? a0 : a1;
         nir_store_global(&b, vec, nir_imm_int64(&b, 0x10004000000ull),
                          .align_mul = 4, .write_mask = 0xf);
         nir_store_global(&b, scalar, nir_imm_int64(&b, 0x10004000010ull),
                          .align_mul = 4, .write_mask = 0x1);

         struct agx_velem_key attribs[2] = {
            {.format = order ? PIPE_FORMAT_R32G32B32A32_UINT
                             : PIPE_FORMAT_R32_UINT,
             .stride = 16, .has_binding = true, .binding = 0,
             .has_offset = true, .offset = 0},
            {.format = order ? PIPE_FORMAT_R32_UINT
                             : PIPE_FORMAT_R32G32B32A32_UINT,
             .stride = 16, .has_binding = true, .binding = 0,
             .has_offset = true, .offset = 0},
         };
         struct agx_robustness rs = {
            .level = AGX_ROBUSTNESS_D3D,
            .soft_fault = false,
         };
         CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
         nir_validate_shader(b.shader, "vbo_coalesce_d3d_alias");
         CHECK(count_cf_ifs(&b.impl->body) == 1);

         uint32_t mem[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
         uint64_t bases[2];
         uint32_t clamps[2];
         for (unsigned i = 0; i < 2; ++i) {
            clamps[i] = agx_calculate_vbo_clamp(
               mem_base, attribs[i].format, sizes[si], attribs[i].stride,
               attribs[i].offset, &bases[i]);
         }
         unsigned loads_exec = 0, oob_faults = 0;
         eval_vbo_shader(b.shader, bases, clamps, NULL, 0u,
                         (const uint8_t *)mem, mem_base, sizes[si], false,
                         &loads_exec, &oob_faults);
         CHECK(loads_exec == (sizes[si] == 16u ? 1u : 2u));
         CHECK(oob_faults == 0);

         unsigned stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_global)
                  continue;
               uint64_t dst = nir_src_as_uint(intr->src[1]);
               CHECK(nir_src_is_const(intr->src[0]));
               if (dst == 0x10004000000ull) {
                  for (unsigned c = 0; c < 4; ++c)
                     CHECK(nir_src_comp_as_uint(intr->src[0], c) ==
                           (sizes[si] == 16u ? mem[c] : 0u));
               } else {
                  CHECK(nir_src_comp_as_uint(intr->src[0], 0) ==
                        (sizes[si] >= 8u ? mem[0] : 0u));
               }
               stores++;
            }
         }
         CHECK(stores == 2);
         ralloc_free(b.shader);
      }
   }

   /* C. AGX_ROBUSTNESS_GL with coalesce_runtime_bounds=true uses a uniform
    *    preamble guard so normal and arena-remainder buffers (range >=
    *    group_max_end) take the fast path with zero divergent control flow
    *    (in-bounds vertices exact, OOB / partial-last-stride clamped to v0 per
    *    Vulkan robustBufferAccess binding-wide bounds), while undersized
    *    (< group_max_end) and 0B buffers fall back cleanly to the slow path;
    *    coalesce_runtime_bounds=false stays 100% branchless.
    */
   for (unsigned mode = 0; mode < 7; ++mode) {
      /* mode 0: runtime_bounds=false (branchless check)
       * mode 1: runtime_bounds=true, 72B, vertex 0 -> fast path (uniform if)
       * mode 2: runtime_bounds=true, 72B, vertex 5 (OOB) -> fast path (v0)
       * mode 3: runtime_bounds=true, 40B (arena remainder), v0 -> fast path
       * mode 4: runtime_bounds=true, 40B (partial last stride), v1 -> fast path (v0)
       * mode 5: runtime_bounds=true, 4B  (undersized < 8B), v0 -> slow path (v0_0, 0)
       * mode 6: runtime_bounds=true, 0B,  vertex 0 -> slow path (0, 0)
       */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_gl_rt_bounds");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec2(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x3);

      const bool rt = mode > 0;
      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0,
          .coalesce_runtime_bounds = rt},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 36, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 4,
          .coalesce_runtime_bounds = rt},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_gl_rt_bounds");
      CHECK(count_cf_ifs(&b.impl->body) == (rt ? 1u : 0u));

      if (rt) {
         if (mode == 1) {
            nir_divergence_analysis(b.shader);
            nir_if *nif = find_first_if(b.impl);
            CHECK(nif != NULL && !nif->condition.ssa->divergent);
         }
         uint32_t mem[18] = {
            0x10000001u, 0x20000002u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0x30000003u, 0x40000004u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
         };
         const uint32_t bsz = (mode == 6) ? 0u
                              : (mode == 5) ? 4u
                              : (mode >= 3 ? 40u : 72u);
         const unsigned vert = (mode == 2) ? 5u : (mode == 4 ? 1u : 0u);
         uint64_t bases[2];
         uint32_t clamps[2];
         for (unsigned i = 0; i < 2; ++i) {
            clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                                bsz, attribs[i].stride,
                                                attribs[i].offset, &bases[i]);
         }
         unsigned loads_exec = 0, oob_faults = 0;
         eval_vbo_shader(b.shader, bases, clamps, NULL, vert,
                         (const uint8_t *)mem, mem_base, bsz, false,
                         &loads_exec, &oob_faults);
         CHECK(loads_exec == (mode <= 4 ? 1u : 2u));
         CHECK(oob_faults == 0);

         unsigned stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_global)
                  continue;
               CHECK(nir_src_is_const(intr->src[0]));
               uint32_t e0 = mode == 6 ? 0u : 0x10000001u;
               uint32_t e1 = mode >= 5 ? 0u : 0x20000002u;
               CHECK(nir_src_comp_as_uint(intr->src[0], 0) == e0);
               CHECK(nir_src_comp_as_uint(intr->src[0], 1) == e1);
               stores++;
            }
         }
         CHECK(stores == 1);
      }
      ralloc_free(b.shader);
   }

   /* D. coalesce_runtime_align=true (legacyVertexAttributes / 16-bit-only
    *    binding): 4B-aligned base takes fast path, 2B-aligned base takes slow
    *    path with exact R16G16_FLOAT values and zero misaligned 32-bit loads.
    */
   for (unsigned misalign = 0; misalign < 2; ++misalign) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_rt_align");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 8, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0,
          .coalesce_runtime_align = true},
         {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 8, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 4,
          .coalesce_runtime_align = true},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_DISABLED,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_rt_align");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      /* Exact fp16 values: 1.0, 2.0, 3.0, 4.0, 5.0 */
      const uint16_t halfs[5] = {0x3c00, 0x4000, 0x4200, 0x4400, 0x4500};
      const uint64_t vb_addr = mem_base + (misalign ? 2u : 0u);
      uint64_t bases[2] = {vb_addr, vb_addr + 4u};
      uint32_t clamps[2] = {0u, 0u};

      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, 0u,
                      (const uint8_t *)halfs, mem_base, sizeof(halfs), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (misalign ? 2u : 1u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            for (unsigned c = 0; c < 4; ++c) {
               float exp = (float)(c + 1u + misalign);
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) - exp) <
                     1e-5f);
            }
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* E1. dynamic_strides with non-robust + ialign == 4 stays branchless. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_dyn_branchless");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 0, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 0, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_DISABLED,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, true));
      nir_validate_shader(b.shader, "vbo_coalesce_dyn_branchless");
      CHECK(count_cf_ifs(&b.impl->body) == 0);

      uint32_t mem[8] = {1, 2, 3, 4, 10, 20, 30, 40};
      uint64_t bases[2] = {mem_base, mem_base + 8u};
      uint32_t clamps[2] = {1u, 1u};
      uint32_t strides[2] = {4u, 4u}; /* 16B / 4B */
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, strides, 1u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == 1 && oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 10u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 20u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 30u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 3) == 40u);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* E2. dynamic_strides under AGX_ROBUSTNESS_D3D with R16G16_FLOAT
    *     (ialign == 2, stride_shift == 1): 4B-aligned stride (fast), 2B-aligned
    *     stride (slow), stride == 0 (fast, vertex 999), and overlapping stride
    *     4B (v1 fast, v2 slow with partial OOB).
    */
   {
      /* Exact fp16 values 1.0 .. 12.0 */
      const uint16_t halfs[12] = {
         0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600,
         0x4700, 0x4800, 0x4880, 0x4900, 0x4980, 0x4a00,
      };
      const struct {
         uint32_t stride_B;
         uint32_t buf_size;
         unsigned vertex;
         bool expect_fast;
         float exp[4];
      } dyn_cases[] = {
         {12u, 24u, 1u, true, {7.0f, 8.0f, 9.0f, 10.0f}},
         {10u, 20u, 1u, false, {6.0f, 7.0f, 8.0f, 9.0f}},
         {0u, 8u, 999u, true, {1.0f, 2.0f, 3.0f, 4.0f}},
         {4u, 12u, 1u, true, {3.0f, 4.0f, 5.0f, 6.0f}},
         {4u, 12u, 2u, false, {5.0f, 6.0f, 0.0f, 0.0f}},
      };

      for (unsigned ci = 0; ci < ARRAY_SIZE(dyn_cases); ++ci) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_dyn_d3d");
         nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_float32);
         nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 1, .dest_type = nir_type_float32);
         nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                       nir_channel(&b, a0, 1),
                                       nir_channel(&b, a1, 0),
                                       nir_channel(&b, a1, 1)),
                          nir_imm_int64(&b, 0x10004000000ull),
                          .align_mul = 4, .write_mask = 0xf);

         struct agx_velem_key attribs[2] = {
            {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 0,
             .has_binding = true, .binding = 0, .has_offset = true,
             .offset = 0},
            {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 0,
             .has_binding = true, .binding = 0, .has_offset = true,
             .offset = 4},
         };
         struct agx_robustness rs = {
            .level = AGX_ROBUSTNESS_D3D,
            .soft_fault = false,
         };
         CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, true));
         nir_validate_shader(b.shader, "vbo_coalesce_dyn_d3d");
         CHECK(count_cf_ifs(&b.impl->body) == 1);

         uint64_t bases[2];
         uint32_t clamps[2];
         uint32_t strides[2];
         for (unsigned i = 0; i < 2; ++i) {
            clamps[i] = agx_calculate_vbo_clamp(
               mem_base, attribs[i].format, dyn_cases[ci].buf_size,
               dyn_cases[ci].stride_B, attribs[i].offset, &bases[i]);
            strides[i] = dyn_cases[ci].stride_B / 2u; /* ialign == 2 */
         }
         unsigned loads_exec = 0, oob_faults = 0;
         eval_vbo_shader(b.shader, bases, clamps, strides, dyn_cases[ci].vertex,
                         (const uint8_t *)halfs, mem_base,
                         dyn_cases[ci].buf_size, false, &loads_exec,
                         &oob_faults);
         CHECK(loads_exec == (dyn_cases[ci].expect_fast ? 1u : 2u));
         CHECK(oob_faults == 0);

         unsigned stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_global)
                  continue;
               CHECK(nir_src_is_const(intr->src[0]));
               for (unsigned c = 0; c < 4; ++c) {
                  CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) -
                              dyn_cases[ci].exp[c]) < 1e-5f);
               }
               stores++;
            }
         }
         CHECK(stores == 1);
         ralloc_free(b.shader);
      }
   }

   /* F1. Cross-16B 3D vertex struct: pos 12B + normal 12B + uv 8B (32B stride)
    *     -> 2 x R32_UINTx4 loads (3 -> 2), both branchless and D3D versioned.
    */
   for (unsigned d3d = 0; d3d < 2; ++d3d) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_pnu32");
      nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                    .base = 0, .dest_type = nir_type_float32);
      nir_def *nrm = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                    .base = 1, .dest_type = nir_type_float32);
      nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, pos, 0),
                                    nir_channel(&b, pos, 1),
                                    nir_channel(&b, pos, 2),
                                    nir_channel(&b, nrm, 0)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, nrm, 1),
                                    nir_channel(&b, nrm, 2),
                                    nir_channel(&b, uv, 0),
                                    nir_channel(&b, uv, 1)),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 24},
      };
      struct agx_robustness rs = {
         .level = d3d ? AGX_ROBUSTNESS_D3D : AGX_ROBUSTNESS_DISABLED,
         .soft_fault = !d3d,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_pnu32");
      CHECK(count_cf_ifs(&b.impl->body) == (d3d ? 1u : 0u));

      if (d3d) {
         nir_if *nif = find_first_if(b.impl);
         unsigned tl = 0, tb = 0, el = 0;
         count_if_branch_loads(nif, &tl, &tb, &el);
         CHECK(tl == 2 && tb == 0 && el == 3);
      } else {
         unsigned max_c = 0;
         CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
         CHECK(max_c == 4);
      }

      float mem_f[16];
      for (unsigned i = 0; i < 16; ++i)
         mem_f[i] = (float)(i + 1u);
      uint64_t bases[3];
      uint32_t clamps[3];
      for (unsigned i = 0; i < 3; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem_f), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, 1u,
                      (const uint8_t *)mem_f, mem_base, sizeof(mem_f), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == 2 && oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            unsigned base_idx = (dst == 0x10004000000ull) ? 8u : 12u;
            CHECK(nir_src_is_const(intr->src[0]));
            for (unsigned c = 0; c < 4; ++c) {
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) -
                           mem_f[base_idx + c]) < 1e-5f);
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* F2. Cross-16B 60B GFXVertexPNTT: 3x vec3 + 3x vec2 -> 4 loads
    *     (3 x R32_UINTx4 + 1 x R32_UINTx3, cutting 6 -> 4) under D3D.
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_coalesce_pntt60");
      nir_def *a0 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_float32);
      nir_def *a4 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_float32);
      nir_def *a5 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 5, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a0, 2),
                                    nir_channel(&b, a1, 0)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a1, 1),
                                    nir_channel(&b, a1, 2),
                                    nir_channel(&b, a2, 0),
                                    nir_channel(&b, a2, 1)),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a2, 2),
                                    nir_channel(&b, a3, 0),
                                    nir_channel(&b, a3, 1),
                                    nir_channel(&b, a4, 0)),
                       nir_imm_int64(&b, 0x10004000020ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec3(&b, nir_channel(&b, a4, 1),
                                    nir_channel(&b, a5, 0),
                                    nir_channel(&b, a5, 1)),
                       nir_imm_int64(&b, 0x10004000030ull),
                       .align_mul = 4, .write_mask = 0x7);

      struct agx_velem_key attribs[6] = {
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 24},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 36},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 44},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 60,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 52},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_coalesce_pntt60");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      if (!oob) {
         nir_if *nif = find_first_if(b.impl);
         unsigned tl = 0, tb = 0, el = 0;
         count_if_branch_loads(nif, &tl, &tb, &el);
         CHECK(tl == 4 && tb == 0 && el == 6);
      }

      float mem_f[30];
      for (unsigned i = 0; i < 30; ++i)
         mem_f[i] = (float)(i + 1u);
      uint64_t bases[6];
      uint32_t clamps[6];
      for (unsigned i = 0; i < 6; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem_f), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 3u : 1u,
                      (const uint8_t *)mem_f, mem_base, sizeof(mem_f), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 6u : 4u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            unsigned off_w = (unsigned)((dst - 0x10004000000ull) / 4u);
            unsigned ncomp = intr->src[0].ssa->num_components;
            CHECK(nir_src_is_const(intr->src[0]));
            for (unsigned c = 0; c < ncomp; ++c) {
               float exp = oob ? 0.0f : mem_f[15u + off_w + c];
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) - exp) <
                     1e-5f);
            }
            stores++;
         }
      }
      CHECK(stores == 4);
      ralloc_free(b.shader);
   }

   /* G1. Same-block AGX_ROBUSTNESS_D3D standalone 32-bit folding:
    *     pos@0 (12B) + uv@24 (8B) across a 12B gap folds into one shared
    *     bounds `if` with 2 fast loads and zero per-attr bcsels.
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_d3d_standalone_fold");
      nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                    .base = 0, .dest_type = nir_type_float32);
      nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, pos, 0),
                                    nir_channel(&b, pos, 1),
                                    nir_channel(&b, pos, 2),
                                    nir_channel(&b, uv, 0)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_channel(&b, uv, 1),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0x1);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 24},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_d3d_standalone_fold");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      if (!oob) {
         nir_if *nif = find_first_if(b.impl);
         unsigned tl = 0, tb = 0, el = 0;
         count_if_branch_loads(nif, &tl, &tb, &el);
         CHECK(tl == 2 && tb == 0 && el == 2);
      }

      float mem_f[16];
      for (unsigned i = 0; i < 16; ++i)
         mem_f[i] = (float)(i + 1u);
      uint64_t bases[2];
      uint32_t clamps[2];
      for (unsigned i = 0; i < 2; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem_f), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 4u : 1u,
                      (const uint8_t *)mem_f, mem_base, sizeof(mem_f), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == 2 && oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            CHECK(nir_src_is_const(intr->src[0]));
            if (dst == 0x10004000000ull) {
               const float exp[4] = {oob ? 0.0f : mem_f[8],
                                     oob ? 0.0f : mem_f[9],
                                     oob ? 0.0f : mem_f[10],
                                     oob ? 0.0f : mem_f[14]};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fabs(nir_src_comp_as_float(intr->src[0], c) - exp[c]) <
                        1e-5f);
            } else {
               CHECK(fabs(nir_src_comp_as_float(intr->src[0], 0) -
                           (oob ? 0.0f : mem_f[15])) < 1e-5f);
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* G2. Native fetch guard for same-block D3D standalone folding:
    *     pos@0 (12B) + R8G8B8A8_UNORM@24 (4B) across a 12B gap must NOT wrap
    *     lone pos in an `if` and must keep native normflt on color.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_d3d_standalone_native");
      nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                    .base = 0, .dest_type = nir_type_float32);
      nir_def *col = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                    .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, pos, 0),
                                    nir_channel(&b, pos, 1),
                                    nir_channel(&b, pos, 2),
                                    nir_channel(&b, col, 0)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 32,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 24},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_d3d_standalone_native");
      CHECK(count_cf_ifs(&b.impl->body) == 0);
      CHECK(count_load_constant_agx(b.shader, NULL) == 2);

      bool saw_r8_unorm = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx &&
                nir_intrinsic_format(nir_instr_as_intrinsic(instr)) ==
                   PIPE_FORMAT_R8_UNORM)
               saw_r8_unorm = true;
         }
      }
      CHECK(saw_r8_unorm);
      ralloc_free(b.shader);
   }

   /* H1. Cross-block versioned D3D coalescing across two binding groups in one
    *     region: validates span_start tracking and fast/slow functional results.
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_d3d_multi");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *b0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, b0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, b0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *b1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, sel, nir_channel(&b, a1, 0),
                                    nir_channel(&b, b1, 0),
                                    nir_iadd(&b, nir_channel(&b, a1, 1),
                                             nir_channel(&b, b1, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 1, .has_offset = true, .offset = 8},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_d3d_multi");
      CHECK(count_cf_ifs(&b.impl->body) == 3);

      /* Two 16B vertices per binding (binding 0 at +0, binding 1 at +32) */
      uint32_t mem[16] = {
         1, 2, 3, 4,       /* b0 v0 */
         10, 20, 30, 40,   /* b0 v1 */
         5, 6, 7, 8,       /* b1 v0 */
         50, 60, 70, 80,   /* b1 v1 */
      };
      uint64_t bases[4];
      uint32_t clamps[4];
      for (unsigned i = 0; i < 4; ++i) {
         uint64_t vb_addr = mem_base + (attribs[i].binding ? 32u : 0u);
         clamps[i] = agx_calculate_vbo_clamp(vb_addr, attribs[i].format, 32u,
                                             attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 5u : 1u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 4u : 2u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            if (oob) {
               /* a0.x == 0 -> else branch: b0.y (0) + 2 == 2 */
               CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 2u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 0u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 3) == 0u);
            } else {
               /* a0.x == 10 != 0 -> then branch: b0.x (50) + 1 == 51 */
               CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 51u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 30u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 70u);
               CHECK(nir_src_comp_as_uint(intr->src[0], 3) == 120u);
            }
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* H2. Cross-block versioned raw-word carrying: carrying compact raw words
    *     for RGBA8_UNORM (1 raw word) + RG16_UINT (1 raw word) across an `if`
    *     uses only 2 carried words (<= VBO_CROSS_BLOCK_MAX_CARRIED_WORDS), so
    *     a0+a1+a2 coalesce into one 4-word R32_UINT load and unpack once in b3
    *     with exact in-bounds and OOB results.
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_d3d_raw_carry");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 3),
                                    nir_u2f32(&b, nir_channel(&b, a2, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_d3d_raw_carry");
      CHECK(count_cf_ifs(&b.impl->body) == 2);

      unsigned max_r32_c = 0, unpack_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT)
               max_r32_c = MAX2(max_r32_c, intr->def.num_components);
            else if (intr->intrinsic == nir_intrinsic_unpack_format_agx)
               unpack_cnt++;
         }
      }
      CHECK(max_r32_c == 4);
      CHECK(unpack_cnt == 1);

      uint32_t mem[4] = {
         10u, 20u,
         0xff804010u, /* RGBA8_UNORM: 16/255, 64/255, 128/255, 1.0 */
         0x002a0011u, /* RG16_UINT: 17, 42 */
      };
      uint64_t bases[3];
      uint32_t clamps[3];
      for (unsigned i = 0; i < 3; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 2u : 0u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 3u : 1u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            if (oob) {
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) == fui(2.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 1)) == fui(0.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 2)) == fui(0.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 3)) == fui(0.0f));
            } else {
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) == fui(11.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 1)) ==
                     fui(16.0f / 255.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 2)) == fui(1.0f));
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 3)) == fui(42.0f));
            }
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }
}

static void
check_vbo_coalesce_native_agx3_unpack(void)
{
   const uint64_t mem_base = 0x10005000000ull;

   /* 1. Coalesced 8-bit normalized formats (RGBA8_UNORM + RGBA8_SNORM +
    *    BGRA8_UNORM): 1 x R32_UINTx3 load + 3 x unpack_format_agx, zero SW
    *    fmul/fdiv unpack, bit-exact 0-ULP outputs (including SNORM -128 clamp
    *    and BGRA swizzle).
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_native_norm8");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a1, nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a2, nir_imm_int64(&b, 0x10004000020ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_SNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
         {.format = PIPE_FORMAT_B8G8R8A8_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_native_norm8");

      unsigned loads = 0, unpacks = 0, sw_fp = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
                  CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
                  CHECK(intr->def.num_components == 3);
                  loads++;
               } else if (intr->intrinsic == nir_intrinsic_unpack_format_agx) {
                  unpacks++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(instr)->op;
               if (op == nir_op_fmul || op == nir_op_fdiv)
                  sw_fp++;
            }
         }
      }
      CHECK(loads == 1 && unpacks == 3 && sw_fp == 0);

      uint32_t mem[4] = {
         0xff7f0100u, /* RGBA8_UNORM: 0, 1, 127, 255 */
         0x7f818000u, /* RGBA8_SNORM: 0, -128 -> -1.0, -127 -> -1.0, 127 -> 1.0 */
         0xff102030u, /* BGRA8_UNORM: B=0x30, G=0x20, R=0x10, A=0xff */
         0u,
      };
      uint64_t bases[3] = {mem_base, mem_base + 4u, mem_base + 8u};
      uint32_t clamps[3] = {0u, 0u, 0u};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), false);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (dst == 0x10004000000ull) {
               const float exp[4] = {0.0f, 1.0f / 255.0f, 127.0f / 255.0f, 1.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000010ull) {
               const float exp[4] = {0.0f, -1.0f, -1.0f, 1.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000020ull) {
               const float exp[4] = {
                  0x10 / 255.0f, 0x20 / 255.0f, 0x30 / 255.0f, 1.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 3);
      ralloc_free(b.shader);
   }

   /* 2. Coalesced 16-bit normalized + packed 10:10:10:2 / 11:11:10F + sub-word
    *    W16 half: R16G16B16_SNORM@0 (6B) + R16_FLOAT@6 (2B, sub==2) +
    *    B10G10R10A2_UNORM@8 (4B) + R11G11B10_FLOAT@12 (4B) -> 1 x R32_UINTx4
    *    load + 4 x unpack_format_agx, zero SW fmul/fdiv, bit-exact 0-ULP.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_native_norm16_packed");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_float32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a1, nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0x1);
      nir_store_global(&b, a2, nir_imm_int64(&b, 0x10004000020ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a3, nir_imm_int64(&b, 0x10004000030ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R16G16B16_SNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16_FLOAT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 6},
         {.format = PIPE_FORMAT_B10G10R10A2_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R11G11B10_FLOAT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_DISABLED,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_native_norm16_packed");

      unsigned loads = 0, unpacks = 0, sw_fp = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
                  CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
                  CHECK(intr->def.num_components == 4);
                  loads++;
               } else if (intr->intrinsic == nir_intrinsic_unpack_format_agx) {
                  unpacks++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(instr)->op;
               if (op == nir_op_fmul || op == nir_op_fdiv)
                  sw_fp++;
            }
         }
      }
      CHECK(loads == 1 && unpacks == 4 && sw_fp == 0);

      /* R11G11B10_FLOAT: 1.0f (0x3c0), 2.0f (0x400), 4.0f (0x220) */
      const uint32_t f11_1 = 0x3c0u, f11_2 = 0x400u, f10_4 = 0x220u;
      const uint32_t packed_r11 = f11_1 | (f11_2 << 11u) | (f10_4 << 22u);
      /* B10G10R10A2_UNORM: B=100, G=512, R=900, A=2 */
      const uint32_t packed_bgr10 =
         100u | (512u << 10u) | (900u << 20u) | (2u << 30u);
      uint32_t mem[4] = {
         0x7fff8000u, /* R16_SNORM[0] = -32768 -> -1.0, [1] = 32767 -> 1.0 */
         0xc0004000u, /* R16_SNORM[2] = 16384/32767, R16_FLOAT@6 = -2.0f (0xc000) */
         packed_bgr10,
         packed_r11,
      };
      uint64_t bases[4] = {mem_base, mem_base + 6u, mem_base + 8u, mem_base + 12u};
      uint32_t clamps[4] = {0u, 0u, 0u, 0u};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), false);

      float exp_r11[3];
      r11g11b10f_to_float3(packed_r11, exp_r11);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (dst == 0x10004000000ull) {
               const float exp[4] = {-1.0f, 1.0f, 16384.0f / 32767.0f, 1.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000010ull) {
               CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) == fui(-2.0f));
            } else if (dst == 0x10004000020ull) {
               const float exp[4] = {
                  900.0f / 1023.0f, 512.0f / 1023.0f, 100.0f / 1023.0f,
                  2.0f / 3.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000030ull) {
               const float exp[4] = {exp_r11[0], exp_r11[1], exp_r11[2], 1.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 4);
      ralloc_free(b.shader);
   }

   /* 3. Odd sub-word offsets inside a 4-byte vertex:
    *    R8_UNORM@0 + R16_FLOAT@1 (sub==1) + R8_SNORM@3 (sub==3) -> 1 load,
    *    2 x unpack_format_agx + 1 x W16 half, bit-exact.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_native_odd_subword");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, a0, a1, a2, nir_imm_float(&b, 0.0f)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R8_UNORM, .stride = 4,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16_FLOAT, .stride = 4,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 1},
         {.format = PIPE_FORMAT_R8_SNORM, .stride = 4,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 3},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_DISABLED,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_native_odd_subword");

      /* byte 0 = 0x80 (128/255), bytes 1..2 = 0x3e00 (1.5f), byte 3 = 0xc1 (-63/127) */
      uint32_t mem[1] = {0xc13e0080u};
      uint64_t bases[3] = {mem_base, mem_base + 1u, mem_base + 3u};
      uint32_t clamps[3] = {0u, 0u, 0u};
      eval_coalesced_loads(b.shader, bases, clamps, 0u, mem, mem_base,
                           ARRAY_SIZE(mem), false);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) ==
                  fui(128.0f / 255.0f));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 1)) == fui(1.5f));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 2)) ==
                  fui(-63.0f / 127.0f));
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 4. D3D versioned coalesced R16G16B16A16_UNORM@0 + R10G10B10A2_UNORM@8 +
    *    R8G8B8A8_SNORM@12: in-bounds takes 1 coalesced load + native unpacks,
    *    OOB takes 3 native slow-path loads and returns exact 0.0f on all lanes.
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_native_d3d_versioned");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a1, nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a2, nir_imm_int64(&b, 0x10004000020ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R16G16B16A16_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R10G10B10A2_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R8G8B8A8_SNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_native_d3d_versioned");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      uint32_t mem[4] = {
         0xffff8000u, /* 32768/65535, 1.0 */
         0x40000001u, /* 1/65535, 16384/65535 */
         1u | (2u << 10u) | (1023u << 20u) | (3u << 30u),
         0x7f804001u, /* 1/127, 64/127, -1.0, 1.0 */
      };
      uint64_t bases[3];
      uint32_t clamps[3];
      for (unsigned i = 0; i < 3; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 2u : 0u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 3u : 1u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (oob) {
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(0.0f));
            } else if (dst == 0x10004000000ull) {
               const float exp[4] = {
                  32768.0f / 65535.0f, 1.0f, 1.0f / 65535.0f,
                  16384.0f / 65535.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000010ull) {
               const float exp[4] = {
                  1.0f / 1023.0f, 2.0f / 1023.0f, 1.0f, 1.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else if (dst == 0x10004000020ull) {
               const float exp[4] = {
                  1.0f / 127.0f, 64.0f / 127.0f, -1.0f, 1.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp[c]));
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 3);
      ralloc_free(b.shader);
   }
}

static void
check_agx2_vbo_coalescing_and_d3d_fold(void)
{
   const uint64_t mem_base = 0x10006000000ull;

   /* 1. AGX2 interleaved coalescing (32-bit float + 16-bit half + 8-bit uint)
    *    under both GL and D3D robustness: 1 x R32_UINTx4 fast load, zero
    *    AGX3-only packed-count / unpack_format_agx intrinsics, exact results. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      const bool d3d = (mode & 1u) != 0;
      const bool oob = (mode & 2u) != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_agx2_coalesce");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                    nir_channel(&b, a0, 1),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, a2, nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R8G8B8A8_UINT, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
      };
      struct agx_robustness rs = {
         .level = d3d ? AGX_ROBUSTNESS_D3D : AGX_ROBUSTNESS_GL,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_agx2_coalesce");

      unsigned unpack_fmt_cnt = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_unpack_format_agx)
               unpack_fmt_cnt++;
            if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               CHECK((nir_intrinsic_base(intr) &
                      (AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                       AGX_NIR_MEMORY_INDEX_BYTES |
                       AGX_NIR_MEMORY_BYTE_OFFSET_MASK)) == 0);
            }
         }
      }
      CHECK(unpack_fmt_cnt == 0);
      CHECK(count_cf_ifs(&b.impl->body) == (d3d ? 1u : 0u));
      if (!d3d)
         CHECK(count_load_constant_agx(b.shader, NULL) == 1);

      uint32_t mem[8];
      mem[0] = fui(1.25f);
      mem[1] = fui(-2.5f);
      mem[2] = 0x3c00u | (0x4000u << 16u); /* f16(1.0), f16(2.0) */
      mem[3] = 0x04030201u;
      mem[4] = fui(3.5f);
      mem[5] = fui(4.75f);
      mem[6] = 0x4200u | (0xc400u << 16u); /* f16(3.0), f16(-4.0) */
      mem[7] = 0x80402010u;
      uint64_t bases[3];
      uint32_t clamps[3];
      for (unsigned i = 0; i < 3; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 5u : 1u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (d3d && oob ? 3u : 1u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (dst == 0x10004000000ull) {
               const float exp_in[4] = {3.5f, 4.75f, 3.0f, -4.0f};
               const float exp_gl_oob[4] = {1.25f, -2.5f, 1.0f, 2.0f};
               for (unsigned c = 0; c < 4; ++c) {
                  float exp = !oob ? exp_in[c] : (d3d ? 0.0f : exp_gl_oob[c]);
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) == fui(exp));
               }
            } else if (dst == 0x10004000010ull) {
               const uint32_t exp_in[4] = {0x10u, 0x20u, 0x40u, 0x80u};
               const uint32_t exp_gl_oob[4] = {1u, 2u, 3u, 4u};
               for (unsigned c = 0; c < 4; ++c) {
                  uint32_t exp = !oob ? exp_in[c] : (d3d ? 0u : exp_gl_oob[c]);
                  CHECK(nir_src_comp_as_uint(intr->src[0], c) == exp);
               }
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* 2. AGX2 stride == 4 (stride_words == 1) coalescing avoids imul(..., 1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_stride4_no_imul");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_iadd(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 1);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R16_UINT, .stride = 4,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16_UINT, .stride = 4,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 2},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_DISABLED};
      CHECK(agx_nir_lower_vbo(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_stride4_no_imul");
      CHECK(count_load_constant_agx(b.shader, NULL) == 1);

      unsigned imuls = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_imul)
               imuls++;
         }
      }
      CHECK(imuls == 0);
      ralloc_free(b.shader);
   }

   /* 3. AGX2 rejects packed R10G10B10A2_UNORM coalescing and keeps native HW
    *    format loads with zero unpack_format_agx. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_agx2_packed_neg");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_fadd(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R10G10B10A2_UNORM, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R10G10B10A2_UNORM, .stride = 8,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_GL};
      CHECK(agx_nir_lower_vbo(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_agx2_packed_neg");
      CHECK(count_load_constant_agx(b.shader, NULL) == 2);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic)
               CHECK(nir_instr_as_intrinsic(instr)->intrinsic !=
                     nir_intrinsic_unpack_format_agx);
         }
      }
      ralloc_free(b.shader);
   }

   /* 4. AGX2 instanced divisor lowering uses vbo_udiv_imm (no udiv for 1/POT). */
   {
      const uint32_t divs[] = {1, 4, 3};
      for (unsigned i = 0; i < ARRAY_SIZE(divs); ++i) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vbo_agx2_divisor");
         nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                     .base = 0, .dest_type = nir_type_uint32);
         nir_store_global(&b, v, nir_imm_int64(&b, 0x10004000000ull),
                          .align_mul = 4, .write_mask = 0xf);
         struct agx_velem_key attrib = {
            .format = PIPE_FORMAT_R32G32B32A32_UINT,
            .stride = 16,
            .instanced = true,
            .divisor = divs[i],
         };
         struct agx_robustness rs = {.level = AGX_ROBUSTNESS_GL};
         CHECK(agx_nir_lower_vbo(b.shader, &attrib, rs, false));
         unsigned udivs = 0, ushrs = 0, uges = 0;
         count_alu_ops(b.shader, &udivs, &ushrs, &uges);
         if (divs[i] == 1)
            CHECK(udivs == 0 && ushrs == 0);
         else if (divs[i] == 4)
            CHECK(udivs == 0 && ushrs == 1);
         else
            CHECK(udivs == 1);
         ralloc_free(b.shader);
      }
   }

   /* 5. AGX3 D3D folding when a coalesced chunk already exists:
    *    pos@0 (R32G32_FLOAT) + uv@8 (R32G32_FLOAT) form chunk 0 (0..16), so
    *    col@16 (R8G8B8A8_UNORM) folds into the SAME D3D versioned `if` with
    *    zero extra branches, 2 fast loads, 1 unpack_format_agx, and exact
    *    in-bounds / OOB results. */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_d3d_fold_native_with_chunk");
      nir_def *pos = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                    .base = 0, .dest_type = nir_type_float32);
      nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *col = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                    .base = 2, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, pos, 0),
                                    nir_channel(&b, pos, 1),
                                    nir_channel(&b, uv, 0),
                                    nir_channel(&b, uv, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, col, nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 16},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_d3d_fold_native_with_chunk");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      if (!oob) {
         nir_if *nif = find_first_if(b.impl);
         unsigned tl = 0, tb = 0, el = 0;
         count_if_branch_loads(nif, &tl, &tb, &el);
         CHECK(tl == 2 && tb == 0 && el == 3);
      }

      uint32_t mem[6] = {
         fui(1.0f), fui(2.0f), fui(3.0f), fui(4.0f), 0xff804000u, 0u,
      };
      uint64_t bases[3];
      uint32_t clamps[3];
      for (unsigned i = 0; i < 3; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 2u : 0u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 3u : 2u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (dst == 0x10004000000ull) {
               const float exp[4] = {1.0f, 2.0f, 3.0f, 4.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(oob ? 0.0f : exp[c]));
            } else if (dst == 0x10004000010ull) {
               const float exp[4] = {0.0f, 64.0f / 255.0f, 128.0f / 255.0f, 1.0f};
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(oob ? 0.0f : exp[c]));
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* 6. AGX2 soft_fault D3D guard: non-coalescing >8B attributes across a gap
    *    keep branchless rs_address_fixup instead of introducing a branch. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_agx2_d3d_softfault_wide");
      nir_def *a0 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_store_global(&b, nir_fadd(&b, a0, a1),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x7);

      struct agx_velem_key attribs[2] = {
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 36,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 24},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_agx2_d3d_softfault_wide");
      CHECK(count_cf_ifs(&b.impl->body) == 0);
      CHECK(count_load_constant_agx(b.shader, NULL) == 2);
      ralloc_free(b.shader);
   }
}

/* The versioned fetch of a coalesced group adds a branch to the VS prolog.
 * Exports write fixed registers, so none may stand before a branch: the code
 * after it could reuse the register. Two bindings put a second branch behind
 * the attributes of the first one. */
static void
check_vs_prolog_exports_last(void)
{
   for (unsigned hw = 0; hw < 2; ++hw) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_prolog_exports");
      struct agx_vs_prolog_key key = {
         .hw = hw,
         .robustness = {.level = AGX_ROBUSTNESS_D3D, .soft_fault = true},
      };
      for (unsigned a = 0; a < 4; ++a) {
         key.attribs[a] = (struct agx_velem_key){
            .format = PIPE_FORMAT_R32G32_FLOAT, .stride = 16,
            .has_binding = true, .binding = a / 2, .has_offset = true,
            .offset = (a % 2) * 8, .coalesce_runtime_bounds = true,
         };
      }
      BITSET_SET_COUNT(key.component_mask, 0, 16);

      agx_nir_vs_prolog_raw(&b, &key);
      nir_validate_shader(b.shader, "vs_prolog_exports");

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      CHECK(count_cf_ifs(&impl->body) >= 2);

      unsigned exports = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_export_agx)
               continue;
            CHECK(block == nir_impl_last_block(impl));
            exports++;
         }
      }
      CHECK(exports == 16 + (hw ? 2 : 3));
      ralloc_free(b.shader);
   }
}

static void
check_vbo_raw_carry_uniform_gl_and_fold(void)
{
   const uint64_t mem_base = 0x10007000000ull;

   /* 1. 20B interleaved cross-block layout (R32G32_UINT@0 + R8G8B8A8_UINT@16
    *    in b0, R8G8B8A8_UNORM@8 + R16G16_UINT@12 in b3 across a fallthrough
    *    `if`) across GL (!soft_fault), D3D (!soft_fault & soft_fault), and
    *    DISABLED (soft_fault):
    *    - GL: uniform VBO `if`, 2 fast loads (R32x4 + R32x1 +16B), 1
    *      unpack_format_agx, fast path for normal & OOB, slow path for
    *      partial-last-stride (36B) and 0B.
    *    - D3D: 2 fast loads (0 fast bcsels), 4 slow loads on OOB -> exact 0.
    *    - DISABLED: 0 VBO `if`s, 2 loads sharing 1 vbo_base + +16B byte_off.
    */
   const struct {
      enum agx_robustness_level level;
      bool soft_fault;
      bool rt_bounds;
      uint32_t buf_size;
      unsigned vertex;
      bool expect_fast;
      bool expect_vbo_if;
      bool expect_uniform_if;
   } terrain_cases[] = {
      /* GL + !soft_fault + rt_bounds */
      {AGX_ROBUSTNESS_GL, false, true, 40u, 1u, true, true, true},
      {AGX_ROBUSTNESS_GL, false, true, 40u, 7u, true, true, true},
      {AGX_ROBUSTNESS_GL, false, true, 36u, 0u, true, true, true},
      {AGX_ROBUSTNESS_GL, false, true, 36u, 1u, true, true, true},
      {AGX_ROBUSTNESS_GL, false, true, 16u, 0u, false, true, true},
      {AGX_ROBUSTNESS_GL, false, true, 0u, 0u, false, true, true},
      /* D3D + !soft_fault */
      {AGX_ROBUSTNESS_D3D, false, true, 40u, 1u, true, true, false},
      {AGX_ROBUSTNESS_D3D, false, true, 40u, 7u, false, true, false},
      {AGX_ROBUSTNESS_D3D, false, true, 36u, 1u, false, true, false},
      /* D3D + soft_fault */
      {AGX_ROBUSTNESS_D3D, true, true, 40u, 1u, true, true, false},
      {AGX_ROBUSTNESS_D3D, true, true, 40u, 7u, false, true, false},
      /* DISABLED + soft_fault (branchless, folded +16B) */
      {AGX_ROBUSTNESS_DISABLED, true, false, 40u, 1u, true, false, false},
   };

   const uint32_t terrain_mem[10] = {
      /* v0: pos=(10,20), col=0xff804010, tc=(11,22), light=(1,2,3,4) */
      10u, 20u, 0xff804010u, 0x0016000bu, 0x04030201u,
      /* v1: pos=(30,40), col=0x80c02008, tc=(33,44), light=(5,6,7,8) */
      30u, 40u, 0x80c02008u, 0x002c0021u, 0x08070605u,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(terrain_cases); ++ci) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_terrain_20b_all");
      nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a3, 3), 0));
      nir_def *t = nir_iadd(&b, nir_channel(&b, a0, 0), nir_channel(&b, a3, 0));
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 3),
                                    nir_u2f32(&b, nir_channel(&b, a2, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0,
          .coalesce_runtime_bounds = terrain_cases[ci].rt_bounds},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 20,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8,
          .coalesce_runtime_bounds = terrain_cases[ci].rt_bounds},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12,
          .coalesce_runtime_bounds = terrain_cases[ci].rt_bounds},
         {.format = PIPE_FORMAT_R8G8B8A8_UINT, .stride = 20,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 16,
          .coalesce_runtime_bounds = terrain_cases[ci].rt_bounds},
      };
      struct agx_robustness rs = {
         .level = terrain_cases[ci].level,
         .soft_fault = terrain_cases[ci].soft_fault,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_terrain_20b_all");
      CHECK(count_cf_ifs(&b.impl->body) ==
            (terrain_cases[ci].expect_vbo_if ? 2u : 1u));

      unsigned unpack_cnt = 0, base_loads = 0, byte_off_16 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_unpack_format_agx)
               unpack_cnt++;
            else if (intr->intrinsic == nir_intrinsic_load_vbo_base_agx)
               base_loads++;
            else if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                     (int16_t)(nir_intrinsic_base(intr) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT) == 16)
               byte_off_16++;
         }
      }
      CHECK(unpack_cnt == 1);
      CHECK(byte_off_16 == 1);

      if (terrain_cases[ci].expect_vbo_if) {
         nir_if *vbo_if = find_first_if(b.impl);
         CHECK(vbo_if != NULL);
         unsigned tl = 0, tb = 0, el = 0;
         count_if_branch_loads(vbo_if, &tl, &tb, &el);
         CHECK(tl == 2 && el == 4);
         if (terrain_cases[ci].level >= AGX_ROBUSTNESS_D3D)
            CHECK(tb == 0);
         else
            CHECK(tb == 1);
         if (terrain_cases[ci].expect_uniform_if) {
            nir_divergence_analysis(b.shader);
            CHECK(!vbo_if->condition.ssa->divergent);
         }
      } else {
         CHECK(base_loads == 1);
         CHECK(count_load_constant_agx(b.shader, NULL) == 2);
      }

      uint64_t bases[4];
      uint32_t clamps[4];
      for (unsigned i = 0; i < 4; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(
            mem_base, attribs[i].format, terrain_cases[ci].buf_size,
            attribs[i].stride, attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, terrain_cases[ci].vertex,
                      (const uint8_t *)terrain_mem, mem_base,
                      terrain_cases[ci].buf_size, terrain_cases[ci].soft_fault,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (terrain_cases[ci].expect_fast ? 2u : 4u));
      if (!terrain_cases[ci].soft_fault)
         CHECK(oob_faults == 0);

      /* Compute reference values (binding-wide OOB clamp on GL uniform fast
       * path, per-attribute bounds on slow path and D3D). */
      uint32_t exp_pos[2] = {0}, exp_tc[2] = {0}, exp_light[4] = {0};
      float exp_col[4] = {0.0f};
      const bool gl_fast_binding_oob =
         terrain_cases[ci].level == AGX_ROBUSTNESS_GL &&
         terrain_cases[ci].expect_fast &&
         terrain_cases[ci].vertex > clamps[3];
      for (unsigned i = 0; i < 4; ++i) {
         unsigned v = terrain_cases[ci].vertex;
         bool is_oob = (terrain_cases[ci].level >= AGX_ROBUSTNESS_GL &&
                        (v > clamps[i] || bases[i] == AGX_ZERO_PAGE_ADDRESS));
         if (terrain_cases[ci].level >= AGX_ROBUSTNESS_D3D && is_oob)
            continue;
         if (bases[i] == AGX_ZERO_PAGE_ADDRESS)
            continue;
         if (gl_fast_binding_oob ||
             (terrain_cases[ci].level >= AGX_ROBUSTNESS_GL && v > clamps[i]))
            v = 0;
         const uint32_t *vw = &terrain_mem[v * 5];
         if (i == 0) {
            exp_pos[0] = vw[0];
            exp_pos[1] = vw[1];
         } else if (i == 1) {
            for (unsigned c = 0; c < 4; ++c)
               exp_col[c] = (float)((vw[2] >> (8u * c)) & 0xffu) / 255.0f;
         } else if (i == 2) {
            exp_tc[0] = vw[3] & 0xffffu;
            exp_tc[1] = vw[3] >> 16u;
         } else {
            for (unsigned c = 0; c < 4; ++c)
               exp_light[c] = (vw[4] >> (8u * c)) & 0xffu;
         }
      }
      uint32_t exp_sel = exp_light[3] ? (exp_pos[0] + exp_light[0])
                                      : (exp_pos[1] + 2u);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) ==
                  fui((float)exp_sel));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 1)) ==
                  fui(exp_col[0]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 2)) ==
                  fui(exp_col[3]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 3)) ==
                  fui((float)exp_tc[1]));
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 2. Adversarial pressure guard (>4 raw words carried across fallthrough if):
    *    a0@0 (R32, b0) + a1@4 (RGBA16_UNORM, 2 raw words, b3) + a2@12
    *    (RGBA16_UNORM, 2 raw words, b3) + a3@20 (RGBA8_UNORM, 1 raw word, b3)
    *    form a single candidate chunk [0..24) carrying 5 raw words (> 4), so
    *    cross-block coalescing must reject and leave a0 standalone in b0.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_raw_overcap");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, a0, 0));
      nir_def *t = nir_iadd_imm(&b, a0, 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, a0, 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_float32);
      nir_def *s1 = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, a1, 0),
                                          nir_channel(&b, a1, 1)),
                             nir_fadd(&b, nir_channel(&b, a1, 2),
                                      nir_channel(&b, a1, 3)));
      nir_def *s2 = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, a2, 0),
                                          nir_channel(&b, a2, 1)),
                             nir_fadd(&b, nir_channel(&b, a2, 2),
                                      nir_channel(&b, a2, 3)));
      nir_def *s3 = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, a3, 0),
                                          nir_channel(&b, a3, 1)),
                             nir_fadd(&b, nir_channel(&b, a3, 2),
                                      nir_channel(&b, a3, 3)));
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel), s1, s2, s3),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R16G16B16A16_UNORM, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 4},
         {.format = PIPE_FORMAT_R16G16B16A16_UNORM, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 20},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_D3D};
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_raw_overcap");
      /* a0 must stay in b0 before the user's `if`, NOT hoisted into a versioned
       * `if` wrapping b0+b3. */
      nir_block *b0 = nir_start_block(b.impl);
      unsigned b0_loads = 0;
      nir_foreach_instr(instr, b0) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_constant_agx)
            b0_loads++;
      }
      CHECK(b0_loads == 1);
      ralloc_free(b.shader);
   }

   /* 3. Adversarial high live-half pressure (>64 live halves across the
    *    intervening `if`): even with raw carrying (2 raw words), live-half
    *    pressure must still reject cross-block coalescing.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_live_cap");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *live[34];
      nir_def *seed = nir_channel(&b, a0, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = nir_iadd_imm(&b, seed, i + 10u);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, seed, 0));
      nir_def *t = nir_iadd_imm(&b, seed, 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *acc = nir_if_phi(&b, t, e);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         acc = nir_iadd(&b, acc, live[i]);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, acc),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 3),
                                    nir_u2f32(&b, nir_channel(&b, a2, 1))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[3] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 16,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 16, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_D3D};
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_live_cap");
      unsigned max_r32_c = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx &&
                nir_intrinsic_format(nir_instr_as_intrinsic(instr)) ==
                   PIPE_FORMAT_R32_UINT)
               max_r32_c =
                  MAX2(max_r32_c, nir_instr_as_intrinsic(instr)->def.num_components);
         }
      }
      CHECK(max_r32_c == 2);
      ralloc_free(b.shader);
   }

   /* 4. Adversarial partial-component read + all 4 sub-word offsets (0,1,2,3) +
    *    missing alpha (W=1) under versioned D3D raw-word carrying (including
    *    misaligned base):
    *    - R8G8B8_UNORM@0 (sub=0, 3B, implicit alpha 1.0)
    *    - R8_SNORM@3 (sub=3, 1B)
    *    - R8G8_UNORM@5 (sub=1, 2B — genuinely odd sub-word offset)
    *    - R16_UINT@10 (sub=2, 2B — upper half of word 2, halves-fetch no-shift)
    *    - R16G16B16A16_FLOAT@12 reading .x only (def_halves=2 < 4 raw halves ->
    *      must NOT carry 2 raw words).
    */
   for (unsigned mode = 0; mode < 3; ++mode) {
      /* mode 0: aligned in-bounds (fast), mode 1: aligned OOB (slow, D3D),
       * mode 2: 2B-misaligned in-bounds (slow, runtime_align) */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_raw_carry_subword_partial");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *a4 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_float32);
      nir_store_global(&b, a0, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      nir_store_global(&b, nir_vec4(&b, a1, nir_channel(&b, a2, 1),
                                    nir_u2f32(&b, a3), nir_channel(&b, a4, 0)),
                       nir_imm_int64(&b, 0x10004000010ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[5] = {
         {.format = PIPE_FORMAT_R8G8B8_UNORM, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0,
          .coalesce_runtime_align = (mode == 2)},
         {.format = PIPE_FORMAT_R8_SNORM, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 3,
          .coalesce_runtime_align = (mode == 2)},
         {.format = PIPE_FORMAT_R8G8_UNORM, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 5,
          .coalesce_runtime_align = (mode == 2)},
         {.format = PIPE_FORMAT_R16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 10,
          .coalesce_runtime_align = (mode == 2)},
         {.format = PIPE_FORMAT_R16G16B16A16_FLOAT, .stride = 20,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 12,
          .coalesce_runtime_align = (mode == 2)},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_raw_carry_subword_partial");
      CHECK(count_cf_ifs(&b.impl->body) == 1);

      /* Verify partial-read a4 (vec4 load with only .x read out of 8B
       * R16G16B16A16_FLOAT) did NOT carry 2 raw words: a4 stays unpacked
       * (4 comps, dead yzw DCE'd) while a0/a1/a2 carry 1 raw word each. */
      nir_if *nif = find_first_if(b.impl);
      nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
      unsigned phi_2word = 0;
      nir_foreach_phi(phi, merge) {
         if (phi->def.num_components == 2)
            phi_2word++;
      }
      CHECK(phi_2word == 0);

      /* Lay out 20B vertex starting at offset 0 (mode 0/1) or +2 (mode 2). */
      uint8_t buf[24] = {0};
      const unsigned shift_B = (mode == 2) ? 2u : 0u;
      /* bytes 0..2: R8G8B8_UNORM = (0x20, 0x40, 0x80); byte 3: R8_SNORM = -127 (0x81) */
      buf[shift_B + 0] = 0x20;
      buf[shift_B + 1] = 0x40;
      buf[shift_B + 2] = 0x80;
      buf[shift_B + 3] = 0x81;
      /* byte 4: sentinel padding (must not leak into a2@5!);
       * bytes 5..6: R8G8_UNORM = (0x10, 0xc0); bytes 10..11: R16_UINT = 0x1234 */
      buf[shift_B + 4] = 0xee;
      buf[shift_B + 5] = 0x10;
      buf[shift_B + 6] = 0xc0;
      buf[shift_B + 10] = 0x34;
      buf[shift_B + 11] = 0x12;
      /* bytes 12..19: R16G16B16A16_SFLOAT: x = 2.0f (0x4000) */
      buf[shift_B + 12] = 0x00;
      buf[shift_B + 13] = 0x40;

      uint64_t bases[5];
      uint32_t clamps[5];
      for (unsigned i = 0; i < 5; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(
            mem_base + shift_B, attribs[i].format, 20u, attribs[i].stride,
            attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, mode == 1 ? 3u : 0u,
                      buf, mem_base, sizeof(buf), false, &loads_exec,
                      &oob_faults);
      CHECK(loads_exec == (mode == 0 ? 2u : 5u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            uint64_t dst = nir_src_as_uint(intr->src[1]);
            if (dst == 0x10004000000ull) {
               const float exp[4] = {
                  mode == 1 ? 0.0f : 0x20 / 255.0f,
                  mode == 1 ? 0.0f : 0x40 / 255.0f,
                  mode == 1 ? 0.0f : 0x80 / 255.0f,
                  1.0f, /* implicit alpha = 1.0 even on OOB */
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(exp[c]));
            } else if (dst == 0x10004000010ull) {
               const float exp[4] = {
                  mode == 1 ? 0.0f : -1.0f,
                  mode == 1 ? 0.0f : 0xc0 / 255.0f,
                  mode == 1 ? 0.0f : (float)0x1234u,
                  mode == 1 ? 0.0f : 2.0f,
               };
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(exp[c]));
            } else {
               CHECK(!"unexpected store");
            }
            stores++;
         }
      }
      CHECK(stores == 2);
      ralloc_free(b.shader);
   }

   /* 5. Adversarial adjacent same-block pair in acc_first_pos alongside a
    *    cross-block chunk: a0@0 (b0) + a1@8 (b3) + a2@12 (b3) plus a3@16 (b0) +
    *    a4@20 (b0) must coalesce a3+a4 into ONE R32_UINTx2 +16B load (2 fast
    *    loads total, never split into 3).
    */
   for (unsigned oob = 0; oob < 2; ++oob) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_with_sb_pair");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_def *a4 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, a3, 0));
      nir_def *t = nir_iadd(&b, nir_channel(&b, a0, 0), a4);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, nir_u2f32(&b, sel),
                                    nir_channel(&b, a1, 0),
                                    nir_channel(&b, a1, 3),
                                    nir_u2f32(&b, nir_channel(&b, a2, 0))),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[5] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 24,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 8},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 16},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 24, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 20},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_D3D};
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_with_sb_pair");
      CHECK(count_cf_ifs(&b.impl->body) == 2);

      nir_if *vbo_if = find_first_if(b.impl);
      unsigned tl = 0, tb = 0, el = 0;
      count_if_branch_loads(vbo_if, &tl, &tb, &el);
      CHECK(tl == 2 && tb == 0 && el == 5);

      uint32_t mem[6] = {10u, 20u, 0xff0000ffu, 0x00020007u, 1u, 30u};
      uint64_t bases[5];
      uint32_t clamps[5];
      for (unsigned i = 0; i < 5; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, oob ? 3u : 0u,
                      (const uint8_t *)mem, mem_base, sizeof(mem), false,
                      &loads_exec, &oob_faults);
      CHECK(loads_exec == (oob ? 5u : 2u));
      CHECK(oob_faults == 0);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 0)) ==
                  fui(oob ? 2.0f : 40.0f));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 1)) ==
                  fui(oob ? 0.0f : 1.0f));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 2)) ==
                  fui(oob ? 0.0f : 1.0f));
            CHECK(fui(nir_src_comp_as_float(intr->src[0], 3)) ==
                  fui(oob ? 0.0f : 7.0f));
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }

   /* 6. Adversarial dynamic-stride under uniform GL guard: normal stride,
    *    OOB clamped on fast path, stride==0, 2B-aligned stride (slow), and
    *    overlapping stride=4B (different clamps -> slow).
    */
   {
      const uint16_t halfs[14] = {
         0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600,
         0x4700, 0x4800, 0x4880, 0x4900, 0x4980, 0x4a00,
         0x4a80, 0x4b00,
      };
      const struct {
         uint32_t stride_B;
         uint32_t buf_size;
         unsigned vertex;
         bool expect_fast;
         float exp[4];
      } dyn_gl_cases[] = {
         {12u, 24u, 1u, true, {7.0f, 8.0f, 9.0f, 10.0f}},
         {12u, 24u, 9u, true, {1.0f, 2.0f, 3.0f, 4.0f}},
         {12u, 28u, 1u, true, {7.0f, 8.0f, 9.0f, 10.0f}},
         {12u, 28u, 2u, true, {1.0f, 2.0f, 3.0f, 4.0f}},
         {0u, 8u, 999u, true, {1.0f, 2.0f, 3.0f, 4.0f}},
         {10u, 20u, 1u, false, {6.0f, 7.0f, 8.0f, 9.0f}},
         {4u, 12u, 2u, false, {5.0f, 6.0f, 3.0f, 4.0f}},
      };
      for (unsigned ci = 0; ci < ARRAY_SIZE(dyn_gl_cases); ++ci) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vbo_dyn_gl_uniform");
         nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_float32);
         nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                      .base = 1, .dest_type = nir_type_float32);
         nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 0),
                                       nir_channel(&b, a0, 1),
                                       nir_channel(&b, a1, 0),
                                       nir_channel(&b, a1, 1)),
                          nir_imm_int64(&b, 0x10004000000ull),
                          .align_mul = 4, .write_mask = 0xf);

         struct agx_velem_key attribs[2] = {
            {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 0,
             .has_binding = true, .binding = 0, .has_offset = true,
             .offset = 0},
            {.format = PIPE_FORMAT_R16G16_FLOAT, .stride = 0,
             .has_binding = true, .binding = 0, .has_offset = true,
             .offset = 4},
         };
         struct agx_robustness rs = {
            .level = AGX_ROBUSTNESS_GL,
            .soft_fault = false,
         };
         CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, true));
         nir_validate_shader(b.shader, "vbo_dyn_gl_uniform");
         CHECK(count_cf_ifs(&b.impl->body) == 1);
         if (ci == 0) {
            nir_divergence_analysis(b.shader);
            nir_if *nif = find_first_if(b.impl);
            CHECK(nif != NULL && !nif->condition.ssa->divergent);
         }

         uint64_t bases[2];
         uint32_t clamps[2];
         uint32_t strides[2];
         for (unsigned i = 0; i < 2; ++i) {
            clamps[i] = agx_calculate_vbo_clamp(
               mem_base, attribs[i].format, dyn_gl_cases[ci].buf_size,
               dyn_gl_cases[ci].stride_B, attribs[i].offset, &bases[i]);
            strides[i] = dyn_gl_cases[ci].stride_B / 2u;
         }
         unsigned loads_exec = 0, oob_faults = 0;
         eval_vbo_shader(b.shader, bases, clamps, strides,
                         dyn_gl_cases[ci].vertex, (const uint8_t *)halfs,
                         mem_base, dyn_gl_cases[ci].buf_size, false,
                         &loads_exec, &oob_faults);
         CHECK(loads_exec == (dyn_gl_cases[ci].expect_fast ? 1u : 2u));
         CHECK(oob_faults == 0);

         unsigned stores = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_store_global)
                  continue;
               CHECK(nir_src_is_const(intr->src[0]));
               for (unsigned c = 0; c < 4; ++c)
                  CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                        fui(dyn_gl_cases[ci].exp[c]));
               stores++;
            }
         }
         CHECK(stores == 1);
         ralloc_free(b.shader);
      }
   }

   /* 7. Adversarial AGX2 (!native_raw) negative control: must emit zero
    *    packed-count, byte-offset, or unpack_format_agx intrinsics.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_agx2_negative_control");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a3, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      nir_def *a1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_vec4(&b, sel, nir_channel(&b, a1, 0),
                                    nir_channel(&b, a2, 0),
                                    nir_channel(&b, a3, 1)),
                       nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);

      struct agx_velem_key attribs[4] = {
         {.format = PIPE_FORMAT_R32G32_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0,
          .coalesce_runtime_bounds = true},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8,
          .coalesce_runtime_bounds = true},
         {.format = PIPE_FORMAT_R16G16_UINT, .stride = 20, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 12,
          .coalesce_runtime_bounds = true},
         {.format = PIPE_FORMAT_R8G8B8A8_UINT, .stride = 20,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 16,
          .coalesce_runtime_bounds = true},
      };
      struct agx_robustness rs = {.level = AGX_ROBUSTNESS_GL};
      CHECK(agx_nir_lower_vbo(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_agx2_negative_control");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(intr->intrinsic != nir_intrinsic_unpack_format_agx);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
               unsigned base_idx = nir_intrinsic_base(intr);
               CHECK((base_idx & AGX_NIR_MEMORY_PACKED_COUNT_MASK) == 0);
               CHECK((base_idx & AGX_NIR_MEMORY_BYTE_OFFSET_MASK) == 0);
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* 8. Adversarial arena-remainder sweep (range % stride != 0) for static
    *    stride=28 (RGB32F@0, RGBA8@12, RG32F@16, RG16UI@24) under BOTH
    *    DISABLED+!soft_fault (promoted to GL) and GL+!soft_fault:
    *    every remainder r in {0,4,8,12,16,20,24} on range = 280+r (and single-
    *    vertex range=28) must take the 2-load uniform fast path (never drop to
    *    the 4-load slow path!), while undersized range=24 (< group_max_end=28)
    *    must fall back to the 4-load slow path with zero OOB faults.
    */
   {
      uint32_t arena_mem[14] = {
         /* v0: pos=(1.0,2.0,3.0), col=0xff804020, uv=(4.0,5.0), id=(11,22) */
         fui(1.0f), fui(2.0f), fui(3.0f), 0xff804020u, fui(4.0f), fui(5.0f),
         0x0016000bu,
         /* v1: pos=(6.0,7.0,8.0), col=0x80c06010, uv=(9.0,10.0), id=(33,44) */
         fui(6.0f), fui(7.0f), fui(8.0f), 0x80c06010u, fui(9.0f), fui(10.0f),
         0x002c0021u,
      };
      const uint32_t sizes[] = {280u, 284u, 288u, 292u, 296u,
                                300u, 304u, 28u,  24u};
      for (unsigned lvl = 0; lvl < 2; ++lvl) {
         for (unsigned si = 0; si < ARRAY_SIZE(sizes); ++si) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_VERTEX, &agx_nir_options, "vbo_arena_rem_28b");
            nir_def *a0 = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                         .base = 0, .dest_type = nir_type_float32);
            nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                         .base = 1, .dest_type = nir_type_float32);
            nir_def *a2 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                         .base = 2, .dest_type = nir_type_float32);
            nir_def *a3 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                         .base = 3, .dest_type = nir_type_uint32);
            nir_store_global(&b, nir_vec4(&b, nir_channel(&b, a0, 2),
                                          nir_channel(&b, a1, 1),
                                          nir_channel(&b, a2, 0),
                                          nir_u2f32(&b, nir_channel(&b, a3, 1))),
                             nir_imm_int64(&b, 0x10004000000ull),
                             .align_mul = 4, .write_mask = 0xf);

            struct agx_velem_key attribs[4] = {
               {.format = PIPE_FORMAT_R32G32B32_FLOAT, .stride = 28,
                .has_binding = true, .binding = 0, .has_offset = true,
                .offset = 0, .coalesce_runtime_bounds = true},
               {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .stride = 28,
                .has_binding = true, .binding = 0, .has_offset = true,
                .offset = 12, .coalesce_runtime_bounds = true},
               {.format = PIPE_FORMAT_R32G32_FLOAT, .stride = 28,
                .has_binding = true, .binding = 0, .has_offset = true,
                .offset = 16, .coalesce_runtime_bounds = true},
               {.format = PIPE_FORMAT_R16G16_UINT, .stride = 28,
                .has_binding = true, .binding = 0, .has_offset = true,
                .offset = 24, .coalesce_runtime_bounds = true},
            };
            struct agx_robustness rs = {
               .level = lvl == 0 ? AGX_ROBUSTNESS_DISABLED : AGX_ROBUSTNESS_GL,
               .soft_fault = false,
            };
            CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
            nir_validate_shader(b.shader, "vbo_arena_rem_28b");
            CHECK(count_cf_ifs(&b.impl->body) == 1);
            if (si == 0) {
               nir_divergence_analysis(b.shader);
               nir_if *nif = find_first_if(b.impl);
               CHECK(nif != NULL && !nif->condition.ssa->divergent);
            }

            const uint32_t bsz = sizes[si];
            const bool expect_fast = bsz >= 28u;
            const unsigned vert = bsz >= 56u ? 1u : 0u;
            uint64_t bases[4];
            uint32_t clamps[4];
            for (unsigned i = 0; i < 4; ++i) {
               clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                                   bsz, attribs[i].stride,
                                                   attribs[i].offset, &bases[i]);
            }
            unsigned loads_exec = 0, oob_faults = 0;
            eval_vbo_shader(b.shader, bases, clamps, NULL, vert,
                            (const uint8_t *)arena_mem, mem_base,
                            MIN2(bsz, (uint32_t)sizeof(arena_mem)), false,
                            &loads_exec, &oob_faults);
            CHECK(loads_exec == (expect_fast ? 2u : 4u));
            CHECK(oob_faults == 0);

            const float exp[4] = {
               vert ? 8.0f : 3.0f,
               vert ? (0x60 / 255.0f) : (0x40 / 255.0f),
               vert ? 9.0f : 4.0f,
               bsz < 28u ? 0.0f : (vert ? 44.0f : 22.0f),
            };
            unsigned stores = 0;
            nir_foreach_block(block, b.impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_store_global)
                     continue;
                  CHECK(nir_src_is_const(intr->src[0]));
                  for (unsigned c = 0; c < 4; ++c)
                     CHECK(fui(nir_src_comp_as_float(intr->src[0], c)) ==
                           fui(exp[c]));
                  stores++;
               }
            }
            CHECK(stores == 1);
            ralloc_free(b.shader);
         }
      }
   }

   /* 9. Adversarial intra-block pressure guard for versioned standalone
    *    folding:
    *    - high_pressure=true: 34 live 32-bit ALU values (68 halves > 64) sit
    *      between early coalesced (a0@0, a1@4) and late (a2@16, a3@32, a4@48)
    *      in the same block under D3D -> versioned `if` must NOT hoist late
    *      attributes across the high-pressure ALU (`tl == 1`).
    *    - high_pressure=false: 2 live values + single late R32@16 fits the
    *      budget -> folded into the versioned `if` (`tl == 2`).
    */
   for (unsigned high_pressure = 0; high_pressure < 2; ++high_pressure) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_intrablock_fold_pressure");
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      const unsigned n_live = high_pressure ? 34u : 2u;
      nir_def *live[34];
      for (unsigned i = 0; i < n_live; ++i)
         live[i] = nir_iadd_imm(&b, (i & 1u) ? a1 : a0, i + 10u);
      nir_def *a2 = nir_load_input(&b, high_pressure ? 4 : 1, 32,
                                   nir_imm_int(&b, 0), .base = 2,
                                   .dest_type = nir_type_uint32);
      nir_def *acc = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < n_live; ++i)
         acc = nir_iadd(&b, acc, live[i]);
      if (high_pressure) {
         nir_def *a3 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                      .base = 3, .dest_type = nir_type_uint32);
         nir_def *a4 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                      .base = 4, .dest_type = nir_type_uint32);
         acc = nir_iadd(&b, acc, nir_channel(&b, a2, 0));
         acc = nir_iadd(&b, acc, nir_channel(&b, a2, 3));
         acc = nir_iadd(&b, acc, nir_channel(&b, a3, 0));
         acc = nir_iadd(&b, acc, nir_channel(&b, a3, 3));
         acc = nir_iadd(&b, acc, nir_channel(&b, a4, 0));
         acc = nir_iadd(&b, acc, nir_channel(&b, a4, 3));
      } else {
         acc = nir_iadd(&b, acc, a2);
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0x1);

      struct agx_velem_key attribs[5] = {
         {.format = PIPE_FORMAT_R32_UINT, .stride = 64, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 0},
         {.format = PIPE_FORMAT_R32_UINT, .stride = 64, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 4},
         {.format = high_pressure ? PIPE_FORMAT_R32G32B32A32_UINT
                                  : PIPE_FORMAT_R32_UINT,
          .stride = 64, .has_binding = true, .binding = 0, .has_offset = true,
          .offset = 16},
         {.format = PIPE_FORMAT_R32G32B32A32_UINT, .stride = 64,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 32},
         {.format = PIPE_FORMAT_R32G32B32A32_UINT, .stride = 64,
          .has_binding = true, .binding = 0, .has_offset = true, .offset = 48},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = false,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_intrablock_fold_pressure");

      nir_if *vbo_if = find_first_if(b.impl);
      CHECK(vbo_if != NULL);
      unsigned tl = 0, tb = 0, el = 0;
      count_if_branch_loads(vbo_if, &tl, &tb, &el);
      CHECK(tl == (high_pressure ? 1u : 2u));

      uint32_t mem[16];
      for (unsigned i = 0; i < 16; ++i)
         mem[i] = i + 1u;
      uint64_t bases[5];
      uint32_t clamps[5];
      for (unsigned i = 0; i < 5; ++i) {
         clamps[i] = agx_calculate_vbo_clamp(mem_base, attribs[i].format,
                                             sizeof(mem), attribs[i].stride,
                                             attribs[i].offset, &bases[i]);
      }
      unsigned loads_exec = 0, oob_faults = 0;
      eval_vbo_shader(b.shader, bases, clamps, NULL, 0u, (const uint8_t *)mem,
                      mem_base, sizeof(mem), false, &loads_exec, &oob_faults);
      CHECK(oob_faults == 0);
      uint32_t exp_acc = 0;
      for (unsigned i = 0; i < n_live; ++i)
         exp_acc += ((i & 1u) ? mem[1] : mem[0]) + (i + 10u);
      if (high_pressure)
         exp_acc += mem[4] + mem[7] + mem[8] + mem[11] + mem[12] + mem[15];
      else
         exp_acc += mem[4];
      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == exp_acc);
            stores++;
         }
      }
      CHECK(stores == 1);
      ralloc_free(b.shader);
   }
}

int main(void)
{
   glsl_type_singleton_init_or_ref();
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_FLOAT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_UINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_SINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_FLOAT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_UINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_SINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64B64_FLOAT) == PIPE_FORMAT_NONE);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64B64A64_FLOAT) == PIPE_FORMAT_NONE);
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_FLOAT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_UINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_SINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_FLOAT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_UINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_SINT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64B64_FLOAT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64B64A64_FLOAT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R32_FLOAT));
   /* Gallium u_vbuf must still convert GL_DOUBLE vertex arrays. */
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64_FLOAT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64G64_FLOAT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64_UINT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64G64_SINT));
   CHECK(agx_vbo_supports_format(PIPE_FORMAT_R32_FLOAT));
   const enum pipe_format formats[][4] = {
      {PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32G32_FLOAT,
       PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT},
      {PIPE_FORMAT_R32_SINT, PIPE_FORMAT_R32G32_SINT,
       PIPE_FORMAT_R32G32B32_SINT, PIPE_FORMAT_R32G32B32A32_SINT},
   };
   unsigned count = 0;
   const unsigned sizes[] = {0, 4, 8, 12, 16, 31, 32, 33, 256};
   const unsigned vertices[] = {0, 1, 2, 15, 16, 17, 999};
   for (unsigned kind = 0; kind < ARRAY_SIZE(formats); ++kind)
      for (unsigned c = 1; c <= 4; ++c)
         for (unsigned size = 0; size < ARRAY_SIZE(sizes); ++size)
            for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v)
               for (unsigned soft = 0; soft < 2; ++soft)
                  for (unsigned native = 0; native < 2; ++native)
                     for (unsigned in_base = 0; in_base < 2; ++in_base) {
                        check_fetch(formats[kind][c - 1], c, sizes[size],
                           vertices[v], soft, native, in_base);
                        ++count;
                     }
   const struct {
      enum pipe_format format;
      unsigned load_comps;
      unsigned load_bits;
   } formats64[] = {
      {PIPE_FORMAT_R64_FLOAT, 2, 32},
      {PIPE_FORMAT_R64_FLOAT, 4, 32},
      {PIPE_FORMAT_R64_FLOAT, 1, 64},
      {PIPE_FORMAT_R64_UINT, 2, 32},
      {PIPE_FORMAT_R64_SINT, 2, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 4, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 2, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 2, 64},
      {PIPE_FORMAT_R64G64_UINT, 4, 32},
      {PIPE_FORMAT_R64G64_SINT, 4, 32},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats64); ++i)
      for (unsigned size = 0; size < ARRAY_SIZE(sizes); ++size)
         for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v)
            for (unsigned soft = 0; soft < 2; ++soft)
               for (unsigned native = 0; native < 2; ++native)
                  for (unsigned unaligned = 0; unaligned < 2; ++unaligned) {
                     check_fetch_64(formats64[i].format,
                        formats64[i].load_comps, formats64[i].load_bits,
                        sizes[size], vertices[v], soft, native, unaligned);
                     ++count;
                  }
   check_oob_alpha_and_binding_sharing();
   check_interleaved_vbo_coalescing();
   check_cross_block_vbo_coalescing();
   check_vbo_coalesce_robust_dynamic_cross16();
   check_vbo_coalesce_native_agx3_unpack();
   check_agx2_vbo_coalescing_and_d3d_fold();
   check_vs_prolog_exports_last();
   check_instanced_divisor_lowering();
   check_vbo_raw_carry_uniform_gl_and_fold();
   glsl_type_singleton_decref();
   printf("Robust vertex fetch controls: %u passed\n", count);
   return 0;
}
