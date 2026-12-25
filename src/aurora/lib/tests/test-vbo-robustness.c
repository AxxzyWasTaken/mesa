/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_abi.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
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
         uint64_t byte_off = (uint64_t)index << (2 + nir_intrinsic_base(intr));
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
      nir_def *a0 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_def *a1 = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_uint32);
      nir_store_global(&b, nir_iadd(&b, a0, a1),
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
         dynamic_strides = true;
         attribs[0].stride = 0;
         attribs[1].stride = 0;
         break;
      case 4: rs.level = AGX_ROBUSTNESS_D3D; break;
      case 5: native_raw = false; break;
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

   /* 8. Native hardware-converted formats (normflt / unpack / W16 halves):
    *    - Contrast 1b: a standalone native-converted attribute in the merge
    *      block must NOT be cross-block coalesced into a software-unpacked
    *      R32_UINT load (avoids +12 ALU & 1-ULP drift).
    *    - Sodium 20B terrain layout: when RGBA8_UNORM + RG16_UINT are already
    *      per-block coalesced in the merge block, cross-block coalescing with
    *      RG32_UINT still cuts loads 3 -> 2 without downgrading any native fetch.
    */
   const enum pipe_format native_fmts[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16G16_FLOAT,
   };
   for (unsigned fi = 0; fi < ARRAY_SIZE(native_fmts); ++fi) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_cross_block_native_guard");
      nir_def *a0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_uint32);
      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, a0, 0), 0));
      nir_def *t = nir_iadd_imm(&b, nir_channel(&b, a0, 0), 1);
      nir_push_else(&b, nif);
      nir_def *e = nir_iadd_imm(&b, nir_channel(&b, a0, 1), 2);
      nir_pop_if(&b, nif);
      nir_def *sel = nir_if_phi(&b, t, e);
      unsigned comps = util_format_get_nr_components(native_fmts[fi]);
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
         {.format = native_fmts[fi], .stride = 12, .has_binding = true,
          .binding = 0, .has_offset = true, .offset = 8},
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, false));
      nir_validate_shader(b.shader, "vbo_cross_block_native_guard");
      /* Keep both loads separate so a1 retains its native hardware fetch. */
      unsigned max_c = 0;
      CHECK(count_load_constant_agx(b.shader, &max_c) == 2);
      CHECK(max_c == 2 || native_fmts[fi] != PIPE_FORMAT_R16G16_FLOAT);
      bool saw_native = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                nir_intrinsic_format(intr) != PIPE_FORMAT_R32_UINT)
               saw_native = true;
         }
      }
      CHECK(saw_native);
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
   check_instanced_divisor_lowering();
   glsl_type_singleton_decref();
   printf("Robust vertex fetch controls: %u passed\n", count);
   return 0;
}
