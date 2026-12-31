/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_formats.h"
#include "vk_pipeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

struct load_counts {
   unsigned load_global;
   unsigned load_global_vec;
   unsigned load_global_bounded;
   unsigned load_global_constant_bounded;
   unsigned usub_sat;
   unsigned uadd_sat;
   unsigned ult;
   unsigned bounds_agx;
   unsigned bcsel;
   unsigned null_buf_refs;
   unsigned zero_page_refs;
};

static struct load_counts
count_loads(nir_shader *nir)
{
   struct load_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_global) {
                  c.load_global++;
                  if (in->num_components > 1)
                     c.load_global_vec++;
               } else if (in->intrinsic == nir_intrinsic_load_global_bounded) {
                  c.load_global_bounded++;
               } else if (in->intrinsic ==
                          nir_intrinsic_load_global_constant_bounded) {
                  c.load_global_constant_bounded++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_usub_sat)
                  c.usub_sat++;
               else if (alu->op == nir_op_uadd_sat)
                  c.uadd_sat++;
               else if (alu->op == nir_op_ult)
                  c.ult++;
               else if (alu->op == nir_op_bounds_agx)
                  c.bounds_agx++;
               else if (alu->op == nir_op_bcsel)
                  c.bcsel++;
               else if (alu->op == nir_op_pack_64_2x32_split) {
                  nir_instr *hi_instr = nir_def_instr(alu->src[1].src.ssa);
                  if (hi_instr->type == nir_instr_type_alu) {
                     nir_alu_instr *ha = nir_instr_as_alu(hi_instr);
                     if (ha->op == nir_op_bcsel) {
                        for (unsigned arm = 1; arm <= 2; ++arm) {
                           if (nir_src_is_const(ha->src[arm].src) &&
                               (uint32_t)nir_src_comp_as_uint(
                                  ha->src[arm].src,
                                  ha->src[arm].swizzle[alu->src[1].swizzle[0]]) ==
                                  (uint32_t)(AGX_NULL_BUFFER_ADDRESS >> 32)) {
                              c.null_buf_refs++;
                              break;
                           }
                        }
                     }
                  }
               }
            } else if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 64 && lc->def.num_components == 1) {
                  if (lc->value[0].u64 == AGX_NULL_BUFFER_ADDRESS)
                     c.null_buf_refs++;
                  else if (lc->value[0].u64 == AGX_ZERO_PAGE_ADDRESS)
                     c.zero_page_refs++;
               }
            }
         }
      }
   }
   return c;
}

static nir_def *
make_ssbo_desc(nir_builder *b, unsigned preamble_base)
{
   nir_def *base_lo = nir_load_preamble(b, 1, 32, .base = preamble_base);
   nir_def *base_hi = nir_load_preamble(b, 1, 32, .base = preamble_base + 2);
   nir_def *bound = nir_load_preamble(b, 1, 32, .base = preamble_base + 4);
   return nir_vec4(b, base_lo, base_hi, bound, nir_imm_int(b, 0));
}

static bool
compile_agx(nir_shader *nir, enum agx_chip chip, bool soft_fault,
            bool checked_offsets, struct agx_shader_part *out_stats)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   agx_preprocess_nir(clone);
   struct agx_shader_key key = {
      .reserved_preamble = 32,
      .promote_constants = true,
      .checked_offsets = checked_offsets,
      .agx3_native_cprog = agx_chip_native_agx3(chip) || agx_chip_g17_m5(chip),
      .no_preamble = chip == AGX_CHIP_G18G,
   };
   agx_device_key_set_target(&key.dev, chip);
   key.dev.soft_fault = soft_fault;
   key.dev.needs_g13x_coherency = U_TRISTATE_NO;
   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(clone, &key, &part);
   if (!ok) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "compile_agx(chip=%d) refused: %s\n", chip,
              why ? why : "(none)");
   }
   if (out_stats)
      *out_stats = part;
   free(part.binary);
   ralloc_free(clone);
   return ok;
}

static void
test_hk_get_nir_options_whole_ssbo(void)
{
   struct hk_physical_device pdev = {0};
   pdev.dev.chip = AGX_CHIP_G16G;

   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   rs.null_storage_buffer_descriptor = false;
   CHECK(!hk_get_nir_options(&pdev.vk, MESA_SHADER_FRAGMENT, &rs)
             ->bounded_ssbo_loads_whole_access);

   rs.null_storage_buffer_descriptor = true;
   const nir_shader_compiler_options *null_opts =
      hk_get_nir_options(&pdev.vk, MESA_SHADER_FRAGMENT, &rs);
   CHECK(null_opts->bounded_ssbo_loads_whole_access);

   rs.storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
   CHECK(!hk_get_nir_options(&pdev.vk, MESA_SHADER_FRAGMENT, &rs)
             ->bounded_ssbo_loads_whole_access);

   /* Verify nir_lower_explicit_io keeps normal vec4 SSBO loads whole under
    * null_opts, while still scalarizing ACCESS_ROBUST_PER_COMPONENT loads. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, null_opts, "whole_ssbo_vec4");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *elem0 = nir_build_deref_array(&b, root, tid);
   nir_deref_instr *elem1 =
      nir_build_deref_array(&b, root, nir_iadd_imm(&b, tid, 1));

   nir_def *v0 = nir_load_deref(&b, elem0);
   nir_def *v1 =
      nir_load_deref_with_access(&b, elem1, ACCESS_ROBUST_PER_COMPONENT);
   nir_store_global(&b, nir_iadd(&b, v0, v1), out_addr, .write_mask = 0xf,
                    .align_mul = 16);

   CHECK(nir_lower_explicit_io(b.shader, nir_var_mem_ssbo,
                               nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after explicit_io");

   struct load_counts c = count_loads(b.shader);
   /* 1 whole vec4 load for v0 + 4 scalar per-component loads for v1. */
   CHECK(c.load_global_bounded == 5);
   CHECK(c.uadd_sat == 3);
   ralloc_free(b.shader);

   /* Verify 64-bit indexing vec4 SSBO load under null_opts does NOT hit the
    * 32-bit offset assert in build_explicit_io_load(). */
   nir_builder b64 = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, null_opts, "whole_ssbo_vec4_64bit_indexing");
   nir_def *base64 = nir_load_preamble(&b64, 1, 64, .base = 0);
   nir_def *bound64 = nir_load_preamble(&b64, 1, 64, .base = 8);
   nir_def *desc64 = nir_vec4(&b64, base64, nir_imm_int64(&b64, 0), bound64,
                              nir_imm_int64(&b64, 0));
   nir_def *out64 = nir_load_preamble(&b64, 1, 64, .base = 16);
   nir_def *tid64 =
      nir_u2u64(&b64, nir_channel(&b64, nir_load_global_invocation_id(&b64, 32), 0));
   nir_deref_instr *root64 =
      nir_build_deref_cast(&b64, desc64, nir_var_mem_ssbo, arr_type, 0);
   nir_def *v64 = nir_load_deref(&b64, nir_build_deref_array(&b64, root64, tid64));
   nir_store_global(&b64, v64, out64, .write_mask = 0xf, .align_mul = 16);

   CHECK(nir_lower_explicit_io(
      b64.shader, nir_var_mem_ssbo,
      nir_address_format_64bit_bounded_global_64bit_offset));
   nir_validate_shader(b64.shader, "after explicit_io 64bit_offset");
   ralloc_free(b64.shader);
}

/* Exact evaluator for lowered load_agx / load_global address graphs to prove
 * that AGX_NULL_BUFFER_ADDRESS + checked_offsets stays strictly inside the
 * unmapped [AGX_SCRATCH_PAGE_ADDRESS + AIL_PAGESIZE, LIBAGX_PRINTF_BUFFER_ADDRESS)
 * reservation for every element size, stride, displacement, and extreme index. */
struct eval_env {
   uint64_t base;
   uint32_t bound;
   uint32_t tid;
};

static uint64_t
mask_bits(uint64_t v, unsigned bit_size)
{
   if (bit_size == 1)
      return v & 1u;
   if (bit_size == 64)
      return v;
   return v & ((UINT64_C(1) << bit_size) - 1u);
}

static int64_t
sext_bits(uint64_t v, unsigned bit_size)
{
   v = mask_bits(v, bit_size);
   if (bit_size == 64)
      return (int64_t)v;
   unsigned sh = 64 - bit_size;
   return (int64_t)(v << sh) >> sh;
}

static uint64_t
eval_scalar(const nir_def *def, unsigned comp, const struct eval_env *env)
{
   nir_instr *instr = nir_def_instr((nir_def *)def);
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      return mask_bits(lc->value[comp].u64, def->bit_size);
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic == nir_intrinsic_load_preamble) {
         unsigned base = nir_intrinsic_base(in);
         if (base == 0)
            return (uint32_t)env->base;
         if (base == 2)
            return (uint32_t)(env->base >> 32);
         if (base == 4)
            return env->bound;
      } else if (in->intrinsic == nir_intrinsic_load_global_invocation_id) {
         return comp == 0 ? env->tid : 0;
      }
      fprintf(stderr, "unexpected intrinsic in address eval: %s\n",
              nir_intrinsic_infos[in->intrinsic].name);
      abort();
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned bs = def->bit_size;
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      uint64_t s[4] = {0};
      unsigned sbs[4] = {0};
      for (unsigned i = 0; i < nsrc; ++i) {
         unsigned sc = nir_op_infos[alu->op].input_sizes[i] == 0
                          ? alu->src[i].swizzle[comp]
                          : alu->src[i].swizzle[0];
         sbs[i] = alu->src[i].src.ssa->bit_size;
         s[i] = eval_scalar(alu->src[i].src.ssa, sc, env);
      }
      switch (alu->op) {
      case nir_op_mov:
         return mask_bits(s[0], bs);
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
         return mask_bits(s[comp], bs);
      case nir_op_pack_64_2x32_split:
         return (s[0] & 0xffffffffu) | ((s[1] & 0xffffffffu) << 32);
      case nir_op_unpack_64_2x32_split_x:
         return s[0] & 0xffffffffu;
      case nir_op_unpack_64_2x32_split_y:
         return (s[0] >> 32) & 0xffffffffu;
      case nir_op_u2u64:
      case nir_op_u2u32:
         return mask_bits(s[0], bs);
      case nir_op_i2i64:
         return (uint64_t)sext_bits(s[0], sbs[0]);
      case nir_op_iadd:
         return mask_bits(s[0] + s[1], bs);
      case nir_op_isub:
         return mask_bits(s[0] - s[1], bs);
      case nir_op_imul:
      case nir_op_amul:
         return mask_bits(s[0] * s[1], bs);
      case nir_op_umul_2x32_64:
         return (s[0] & 0xffffffffu) * (s[1] & 0xffffffffu);
      case nir_op_imul_2x32_64:
         return (uint64_t)((int64_t)(int32_t)s[0] * (int64_t)(int32_t)s[1]);
      case nir_op_ishl:
         return mask_bits(s[0] << (s[1] & (bs - 1)), bs);
      case nir_op_ushr:
         return mask_bits(s[0] >> (s[1] & (bs - 1)), bs);
      case nir_op_ishr:
         return mask_bits((uint64_t)(sext_bits(s[0], bs) >> (s[1] & (bs - 1))),
                          bs);
      case nir_op_iand:
         return mask_bits(s[0] & s[1], bs);
      case nir_op_ior:
         return mask_bits(s[0] | s[1], bs);
      case nir_op_ixor:
         return mask_bits(s[0] ^ s[1], bs);
      case nir_op_ine:
         return s[0] != s[1] ? 1u : 0u;
      case nir_op_ieq:
         return s[0] == s[1] ? 1u : 0u;
      case nir_op_bcsel:
         return mask_bits((s[0] & 1u) ? s[1] : s[2], bs);
      case nir_op_ulea_agx:
         return s[0] + ((s[1] & 0xffffffffu) << (s[2] & 63u));
      case nir_op_ilea_agx:
         return s[0] + (uint64_t)((int64_t)(int32_t)s[1] << (s[2] & 63u));
      case nir_op_imadshl_agx:
         return mask_bits(((s[0] * s[1]) << (s[2] & 31u)) + s[3], bs);
      default:
         fprintf(stderr, "unexpected ALU op in address eval: %s\n",
                 nir_op_infos[alu->op].name);
         abort();
      }
   }
   fprintf(stderr, "unexpected instr type %d in address eval\n", instr->type);
   abort();
}

static void
test_null_address_bounds_with_checked_offsets(void)
{
   static const unsigned bit_sizes[] = {8, 16, 32, 64};
   static const uint32_t strides[] = {1, 2, 4, 8, 16, 32, 80};
   static const uint32_t disps[] = {0, 16, 4096};
   static const uint32_t extreme_indices[] = {
      0u, 1u, 2u, 0x3fffffffu, 0x40000000u, 0x7fffffffu,
      0x80000000u, 0x90000000u, 0xfffffffeu, 0xffffffffu,
   };
   const uint64_t lo_safe = AGX_SCRATCH_PAGE_ADDRESS + 16384ULL;
   /* 64 GiB: start of high-VA mappings (printf buffer, M5 driver region,
    * G17P render context, USC heap). */
   const uint64_t hi_safe = UINT64_C(16) << 32;
   unsigned evaluated_cases = 0;

   for (unsigned bi = 0; bi < ARRAY_SIZE(bit_sizes); ++bi) {
      unsigned bit_size = bit_sizes[bi];
      unsigned elem_B = bit_size / 8;
      for (unsigned si = 0; si < ARRAY_SIZE(strides); ++si) {
         uint32_t stride = strides[si];
         if (stride < elem_B)
            continue;
         for (unsigned di = 0; di < ARRAY_SIZE(disps); ++di) {
            uint32_t disp = disps[di];
            for (unsigned mode = 0; mode < 2; ++mode) {
               const bool byte_indices = (mode == 1);
               const bool byte_offsets = (mode == 1);

               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options, "null_addr_bounds");
               nir_def *desc = make_ssbo_desc(&b, 0);
               nir_def *base = nir_pack_64_2x32_split(
                  &b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));
               nir_def *bound = nir_channel(&b, desc, 2);
               nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
               nir_def *tid =
                  nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

               /* Mimic nir_lower_explicit_io's amul + disp offset with
                * ACCESS_IN_BOUNDS set initially to ensure lower_null_only
                * clears it so amul_to_imul never skips the load. */
               nir_def *off =
                  nir_iadd_imm(&b, nir_amul_imm(&b, tid, stride), disp);
               unsigned ncomp = bit_size == 64 ? 2 : 4;
               nir_def *v = nir_load_global_bounded(
                  &b, ncomp, bit_size, base, off, bound,
                  .align_mul = elem_B, .access = ACCESS_IN_BOUNDS);
               nir_store_global(&b, v, out_addr,
                                .write_mask = nir_component_mask(ncomp),
                                .align_mul = elem_B);

               CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, true));
               NIR_PASS(_, b.shader, nir_opt_algebraic);
               NIR_PASS(_, b.shader, nir_opt_constant_folding);
               NIR_PASS(_, b.shader, nir_opt_dce);
               NIR_PASS(_, b.shader, agx_nir_lower_address_ex, byte_indices,
                        byte_offsets, /*checked_offsets=*/true, false);
               if (byte_offsets) {
                  NIR_PASS(_, b.shader, agx_nir_fold_agx_byte_offsets,
                           /*checked_offsets=*/true, false);
               }
               nir_validate_shader(b.shader, "after checked_offsets addr lower");

               unsigned found_loads = 0;
               nir_foreach_block(block, b.impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                     if (in->intrinsic != nir_intrinsic_load_agx &&
                         in->intrinsic != nir_intrinsic_load_global)
                        continue;
                     found_loads++;
                     const unsigned access_B =
                        in->def.num_components * (in->def.bit_size / 8);

                     static const uint64_t null_bases[] = {
                        0xdeadbeef00000000ULL,
                        0xdeadbeefffffffffULL,
                     };
                     for (unsigned bi = 0; bi < ARRAY_SIZE(null_bases); ++bi) {
                        for (unsigned ii = 0; ii < ARRAY_SIZE(extreme_indices); ++ii) {
                           struct eval_env null_env = {
                              .base = null_bases[bi],
                              .bound = 0,
                              .tid = extreme_indices[ii],
                           };
                           uint64_t addr = 0;
                           if (in->intrinsic == nir_intrinsic_load_global) {
                              addr = eval_scalar(in->src[0].ssa, 0, &null_env);
                           } else {
                              uint64_t b64 =
                                 eval_scalar(in->src[0].ssa, 0, &null_env);
                              uint64_t off32 =
                                 eval_scalar(in->src[1].ssa, 0, &null_env);
                              unsigned mem_base = nir_intrinsic_base(in);
                              int16_t byte_off = (int16_t)(
                                 (mem_base & AGX_NIR_MEMORY_BYTE_OFFSET_MASK) >>
                                 AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                              unsigned format_shift = util_logbase2(
                                 util_format_get_blocksize(nir_intrinsic_format(in)));
                              unsigned scale =
                                 (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                                    ? 0
                                    : format_shift + (mem_base & 3u);
                              int64_t scaled = nir_intrinsic_sign_extend(in)
                                                  ? ((int64_t)(int32_t)off32 << scale)
                                                  : (int64_t)((uint64_t)(uint32_t)off32
                                                              << scale);
                              addr = b64 + (uint64_t)scaled + (uint64_t)(int64_t)byte_off;
                           }
                           CHECK(addr >= lo_safe);
                           CHECK(addr + access_B <= hi_safe);
                        }
                     }

                     /* Also verify valid descriptor hits exact target address. */
                     struct eval_env valid_env = {
                        .base = 0x2000000000ULL,
                        .bound = 0x100000,
                        .tid = 7,
                     };
                     uint64_t expected =
                        valid_env.base + (uint32_t)(valid_env.tid * stride + disp);
                     uint64_t got = 0;
                     if (in->intrinsic == nir_intrinsic_load_global) {
                        got = eval_scalar(in->src[0].ssa, 0, &valid_env);
                     } else {
                        uint64_t b64 =
                           eval_scalar(in->src[0].ssa, 0, &valid_env);
                        uint64_t off32 =
                           eval_scalar(in->src[1].ssa, 0, &valid_env);
                        unsigned mem_base = nir_intrinsic_base(in);
                        int16_t byte_off = (int16_t)(
                           (mem_base & AGX_NIR_MEMORY_BYTE_OFFSET_MASK) >>
                           AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                        unsigned format_shift = util_logbase2(
                           util_format_get_blocksize(nir_intrinsic_format(in)));
                        unsigned scale =
                           (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                              ? 0
                              : format_shift + (mem_base & 3u);
                        int64_t scaled = nir_intrinsic_sign_extend(in)
                                            ? ((int64_t)(int32_t)off32 << scale)
                                            : (int64_t)((uint64_t)(uint32_t)off32
                                                        << scale);
                        got = b64 + (uint64_t)scaled + (uint64_t)(int64_t)byte_off;
                     }
                     CHECK(got == expected);
                  }
               }
               CHECK(found_loads == 1);
               evaluated_cases++;
               ralloc_free(b.shader);
            }
         }
      }
   }
   fprintf(stderr, "null_addr_bounds: %u (bit_size x stride x disp x mode) "
                   "combinations verified strictly in [0x%llx, 0x%llx)\n",
           evaluated_cases, (unsigned long long)lo_safe,
           (unsigned long long)hi_safe);
   CHECK(evaluated_cases > 100);
}

static void
test_hard_fault_null_only_and_scalar_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "null_only_hard_fault");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   /* 1. Small constant offset (< AGX_ZERO_PAGE_SIZE): needs no offset bcsel. */
   nir_def *v_const_small = nir_load_global_bounded(
      &b, 4, 32, base, nir_imm_int(&b, 64), bound, .align_mul = 16,
      .align_offset = 0);
   /* 2. Large constant offset (>= AGX_ZERO_PAGE_SIZE): must redirect offset. */
   nir_def *v_const_large = nir_load_global_bounded(
      &b, 4, 32, base, nir_imm_int(&b, AGX_ZERO_PAGE_SIZE), bound,
      .align_mul = 4096, .align_offset = 0);
   /* 3. Dynamic offset with non-zero align_offset (align_mul=16, off=4). */
   nir_def *dyn_off = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 16), 4);
   nir_def *v_dyn = nir_load_global_bounded(
      &b, 4, 32, base, dyn_off, bound, .align_mul = 16, .align_offset = 4);

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, v_const_small, v_const_large), v_dyn);
   nir_store_global(&b, sum, out_addr, .write_mask = 0xf, .align_mul = 16);

   CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, false));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after null_only hard_fault");

   struct load_counts c = count_loads(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 3);
   CHECK(c.load_global_vec == 3);
   CHECK(c.usub_sat == 0);
   CHECK(c.bounds_agx == 0);
   CHECK(c.null_buf_refs == 0);
   CHECK(c.zero_page_refs == 1);
   /* 1 shared base bcsel + 2 offset bcsels (v_const_large and v_dyn). */
   CHECK(c.bcsel == 3);

   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_load_global)
            continue;
         CHECK(nir_intrinsic_align_mul(in) >= 4);
         CHECK(nir_intrinsic_align_offset(in) < nir_intrinsic_align_mul(in));
      }
   }

   CHECK(compile_agx(b.shader, AGX_CHIP_G16G, false, false, NULL));
   CHECK(compile_agx(b.shader, AGX_CHIP_G17C, false, false, NULL));
   CHECK(compile_agx(b.shader, AGX_CHIP_G18G, false, false, NULL));
   ralloc_free(b.shader);

   /* Hard-fault scalar struct-field merge: 4 adjacent 32-bit scalar SSBO loads
    * (s.x, s.y, s.z, s.w) run through hk_nir_g16_merge_bounded_loads() followed
    * by hk_nir_lower_null_only_ssbo_loads(false) must merge into 1 vec4
    * load_global with zero usub_sat / ult bounds checks. */
   nir_builder bm = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hard_fault_scalar_merge");
   nir_def *mdesc = make_ssbo_desc(&bm, 0);
   nir_def *mbase = nir_pack_64_2x32_split(&bm, nir_channel(&bm, mdesc, 0),
                                           nir_channel(&bm, mdesc, 1));
   nir_def *mbound = nir_channel(&bm, mdesc, 2);
   nir_def *mout = nir_load_preamble(&bm, 1, 64, .base = 16);
   nir_def *mtid = nir_channel(&bm, nir_load_global_invocation_id(&bm, 32), 0);
   nir_def *row = nir_imul_imm(&bm, mtid, 16);

   nir_def *f0 = nir_load_global_bounded(&bm, 1, 32, mbase, row, mbound,
                                         .align_mul = 16, .align_offset = 0);
   nir_def *f1 = nir_load_global_bounded(
      &bm, 1, 32, mbase, nir_iadd_imm(&bm, row, 4), mbound, .align_mul = 16,
      .align_offset = 4);
   nir_def *f2 = nir_load_global_bounded(
      &bm, 1, 32, mbase, nir_iadd_imm(&bm, row, 8), mbound, .align_mul = 16,
      .align_offset = 8);
   nir_def *f3 = nir_load_global_bounded(
      &bm, 1, 32, mbase, nir_iadd_imm(&bm, row, 12), mbound, .align_mul = 16,
      .align_offset = 12);
   nir_store_global(&bm, nir_vec4(&bm, f0, f1, f2, f3), mout, .write_mask = 0xf,
                    .align_mul = 16);

   CHECK(hk_nir_g16_merge_bounded_loads(
      bm.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   NIR_PASS(_, bm.shader, hk_nir_lower_null_only_ssbo_loads, false);
   NIR_PASS(_, bm.shader, nir_opt_constant_folding);
   NIR_PASS(_, bm.shader, nir_opt_cse);
   NIR_PASS(_, bm.shader, nir_opt_dce);
   nir_validate_shader(bm.shader, "after hard_fault scalar merge");

   struct load_counts mc = count_loads(bm.shader);
   CHECK(mc.load_global_bounded == 0);
   CHECK(mc.load_global == 1);
   CHECK(mc.load_global_vec == 1);
   CHECK(mc.usub_sat == 0);
   CHECK(mc.ult == 0);
   CHECK(mc.bounds_agx == 0);
   CHECK(mc.null_buf_refs == 0);
   CHECK(mc.zero_page_refs == 1);
   CHECK(compile_agx(bm.shader, AGX_CHIP_G16G, false, false, NULL));
   CHECK(compile_agx(bm.shader, AGX_CHIP_G17C, false, false, NULL));
   CHECK(compile_agx(bm.shader, AGX_CHIP_G18G, false, false, NULL));
   ralloc_free(bm.shader);
}

static void
test_safety_guards_and_const_folding(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "null_only_safety");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   /* 1. Raw access chain robust ops must NOT be lowered. */
   nir_def *r_elem = nir_load_global_bounded(
      &b, 1, 32, base, tid, bound, .align_mul = 4,
      .access = ACCESS_ROBUST_PER_ELEMENT);
   nir_def *r_comp = nir_load_global_bounded(
      &b, 1, 32, base, tid, bound, .align_mul = 4,
      .access = ACCESS_ROBUST_PER_COMPONENT);
   /* 2. UBO / descriptor constant bounded loads must NOT be touched. */
   nir_def *ubo = nir_load_global_constant_bounded(
      &b, 1, 32, base, tid, bound, .align_mul = 4);
   /* 3. Compile-time constant null (bound == 0) folds directly to null VA. */
   nir_def *c_null = nir_load_global_bounded(
      &b, 1, 32, base, tid, nir_imm_int(&b, 0), .align_mul = 4,
      .access = ACCESS_IN_BOUNDS);
   /* 4. Compile-time constant non-null (bound == 256) folds directly to base. */
   nir_def *c_valid = nir_load_global_bounded(
      &b, 1, 32, base, tid, nir_imm_int(&b, 256), .align_mul = 4,
      .access = ACCESS_IN_BOUNDS);
   /* 5. Dynamic bound must clear ACCESS_IN_BOUNDS on the lowered load_global. */
   nir_def *dyn = nir_load_global_bounded(
      &b, 1, 32, base, tid, bound, .align_mul = 4, .access = ACCESS_IN_BOUNDS);

   nir_def *res = nir_iadd(
      &b, nir_iadd(&b, nir_iadd(&b, r_elem, r_comp), ubo),
      nir_iadd(&b, nir_iadd(&b, c_null, c_valid), dyn));
   nir_store_global(&b, res, out_addr, .write_mask = 0x1, .align_mul = 4);

   CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, true));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after safety guards");

   struct load_counts c = count_loads(b.shader);
   CHECK(c.load_global_bounded == 2);
   CHECK(c.load_global_constant_bounded == 1);
   CHECK(c.load_global == 3);
   CHECK(c.bcsel == 1);
   CHECK(c.null_buf_refs == 2);

   unsigned in_bounds_count = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_load_global &&
             (nir_intrinsic_access(in) & ACCESS_IN_BOUNDS))
            in_bounds_count++;
      }
   }
   /* Only c_valid (compile-time non-null) may retain ACCESS_IN_BOUNDS. */
   CHECK(in_bounds_count == 1);
   ralloc_free(b.shader);
}

/* Contrasting / adversarial workload: divergent bindless SSBO descriptor array
 * where eff_base CANNOT be hoisted to the preamble, with checked_offsets=true. */
static void
test_adversarial_divergent_bindless(void)
{
   static const enum agx_chip targets[] = {
      AGX_CHIP_G16G,
      AGX_CHIP_G16C,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };

   for (unsigned scalar = 0; scalar < 2; ++scalar) {
      for (unsigned ti = 0; ti < ARRAY_SIZE(targets); ++ti) {
         struct agx_shader_part base_stats = {0}, opt_stats = {0};

         for (unsigned mode = 0; mode < 2; ++mode) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options,
               mode == 0 ? "bindless_bounded_base" : "bindless_null_only_opt");
            nir_def *table_base = nir_load_preamble(&b, 1, 64, .base = 0);
            nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 8);
            nir_def *tid =
               nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

            nir_def *desc_off = nir_imul_imm(&b, tid, 32);
            nir_def *desc = nir_load_global_constant(
               &b, 4, 32, nir_iadd(&b, table_base, nir_u2u64(&b, desc_off)),
               .align_mul = 16);
            nir_def *buf_base = nir_pack_64_2x32_split(
               &b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));
            nir_def *buf_bound = nir_channel(&b, desc, 2);
            unsigned ncomp = scalar ? 1 : 4;
            unsigned elem_stride = scalar ? 4 : 16;
            nir_def *elem_off = nir_imul_imm(&b, tid, elem_stride);

            if (mode == 0) {
               nir_def *v = nir_load_global(
                  &b, ncomp, 32,
                  nir_iadd(&b, buf_base, nir_u2u64(&b, elem_off)),
                  .align_mul = elem_stride);
               nir_def *rem = nir_usub_sat(&b, buf_bound, elem_off);
               nir_def *comps[4];
               for (unsigned c = 0; c < ncomp; ++c) {
                  comps[c] = nir_bounds_agx(&b, nir_channel(&b, v, c),
                                            nir_imm_int(&b, (c + 1) * 4), rem);
               }
               nir_store_global(&b, ncomp == 1 ? comps[0] : nir_vec(&b, comps, ncomp),
                                out_addr, .write_mask = nir_component_mask(ncomp),
                                .align_mul = elem_stride);
            } else {
               nir_def *v = nir_load_global_bounded(
                  &b, ncomp, 32, buf_base, elem_off, buf_bound,
                  .align_mul = elem_stride);
               nir_store_global(&b, v, out_addr,
                                .write_mask = nir_component_mask(ncomp),
                                .align_mul = elem_stride);
               CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, true));
               NIR_PASS(_, b.shader, nir_opt_cse);
            }

            CHECK(compile_agx(b.shader, targets[ti], true, true,
                              mode == 0 ? &base_stats : &opt_stats));
            ralloc_free(b.shader);
         }

         fprintf(stderr,
                 "bindless_%s chip=%d: base(instrs=%u alu=%u gprs=%u "
                 "threads=%u spills=%u) vs opt(instrs=%u alu=%u gprs=%u "
                 "threads=%u spills=%u)\n",
                 scalar ? "scalar" : "vec4", targets[ti],
                 base_stats.info.stats.instrs, base_stats.info.stats.alu,
                 base_stats.info.nr_gprs, base_stats.info.stats.threads,
                 base_stats.info.stats.spills, opt_stats.info.stats.instrs,
                 opt_stats.info.stats.alu, opt_stats.info.nr_gprs,
                 opt_stats.info.stats.threads, opt_stats.info.stats.spills);
         CHECK(opt_stats.info.stats.instrs <= base_stats.info.stats.instrs);
         CHECK(opt_stats.info.nr_gprs <= base_stats.info.nr_gprs);
         CHECK(opt_stats.info.stats.threads >= base_stats.info.stats.threads);
         CHECK(opt_stats.info.stats.spills == 0);
      }
   }
}

/* End-to-end real hk_device_shader_ops.compile A/B across 4 chips x 5 real
 * descriptor-set SSBO workloads comparing unbounded vs null_only vs robust2. */
struct mock_hk_env {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_descriptor_set_layout *layout;
};

static struct mock_hk_env
create_mock_hk_env(enum agx_chip chip, unsigned num_ssbos)
{
   struct mock_hk_env env = {0};
   env.instance = calloc(1, sizeof(*env.instance));
   env.pdev = calloc(1, sizeof(*env.pdev));
   env.dev = calloc(1, sizeof(*env.dev));
   CHECK(env.instance && env.pdev && env.dev);

   env.instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   env.instance->vk.base.client_visible = true;
   env.instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&env.instance->vk.debug_utils.callbacks);
   list_inithead(&env.instance->vk.debug_utils.instance_callbacks);
   list_inithead(&env.instance->vk.debug_report.callbacks);

   env.pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   env.pdev->vk.instance = &env.instance->vk;
   env.pdev->dev.chip = chip;
   env.pdev->dev.params.num_clusters_total = 2;
   env.pdev->dev.params.num_cores_per_cluster = 10;
   env.pdev->dev.params.features =
      UINT64_C(0x3d3e7cfe7c07) | DRM_ASAHI_FEATURE_SOFT_FAULTS;
   env.pdev->dev.shader_base = UINT64_C(0x100000000);
   env.pdev->vk.properties.subgroupSize = 32;
   env.pdev->vk.properties.minSubgroupSize = 32;
   env.pdev->vk.properties.maxSubgroupSize = 32;
   env.pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   env.pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   env.pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   env.pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&env.pdev->vk.supported_features, 1,
          sizeof(env.pdev->vk.supported_features));
   memset(&env.pdev->vk.supported_extensions, 1,
          sizeof(env.pdev->vk.supported_extensions));

   env.dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env.dev->vk.base.device = &env.dev->vk;
   env.dev->vk.shader_ops = &hk_device_shader_ops;
   env.dev->vk.physical = &env.pdev->vk;
   env.dev->vk.alloc = *vk_default_allocator();
   env.dev->vk.robustness_state = vk_robustness_disabled;
   env.dev->vk.enabled_features.bufferDeviceAddress = true;
   env.dev->dev = env.pdev->dev;

   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      env.pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &stride, &alignment);
   CHECK(stride > 0);
   env.layout = calloc(1, sizeof(*env.layout) +
                             num_ssbos * sizeof(env.layout->binding[0]));
   CHECK(env.layout);
   env.layout->descriptor_generation = agx_chip_descriptor_generation(chip);
   env.layout->binding_count = num_ssbos;
   for (unsigned i = 0; i < num_ssbos; ++i) {
      env.layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .array_size = 1,
         .stride = stride,
         .offset = i * stride,
      };
   }
   return env;
}

static void
destroy_mock_hk_env(struct mock_hk_env *env)
{
   free(env->layout);
   free(env->dev);
   free(env->pdev);
   free(env->instance);
   free_fake_bos();
}

static nir_deref_instr *
build_ssbo_array_root(nir_builder *b, nir_address_format addr_format,
                      unsigned binding, const struct glsl_type *elem_type,
                      unsigned elem_stride)
{
   unsigned ncomp = nir_address_format_num_components(addr_format);
   unsigned bs = nir_address_format_bit_size(addr_format);
   nir_def *idx = nir_vulkan_resource_index(
      b, ncomp, bs, nir_imm_int(b, 0), .desc_set = 0, .binding = binding,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      b, ncomp, bs, idx, .desc_type = nir_descriptor_type_storage_buffer);
   const struct glsl_type *arr_type =
      glsl_array_type(elem_type, 0, elem_stride);
   return nir_build_deref_cast(b, addr, nir_var_mem_ssbo, arr_type, 0);
}

enum real_workload {
   WL_FRAG_LIGHT_LOOP = 0,
   WL_COMP_LIGHT_LOOP,
   WL_SINGLE_CONST_SCALAR_FRAG,
   WL_RMW_SSBO_COMP,
   WL_STORE_ONLY_SSBO_COMP,
   WL_4SSBO_PRESSURE_FRAG,
   WL_COUNT,
};

static const char *workload_names[WL_COUNT] = {
   "frag_light_loop",
   "comp_light_loop",
   "single_const_scalar_frag",
   "rmw_ssbo_comp",
   "store_only_ssbo_comp",
   "4ssbo_pressure_frag",
};

static nir_shader *
build_real_workload(enum real_workload wl, struct hk_physical_device *pdev,
                    const struct vk_pipeline_robustness_state *rs)
{
   const mesa_shader_stage stage =
      (wl == WL_COMP_LIGHT_LOOP || wl == WL_RMW_SSBO_COMP ||
       wl == WL_STORE_ONLY_SSBO_COMP)
         ? MESA_SHADER_COMPUTE
         : MESA_SHADER_FRAGMENT;
   const nir_shader_compiler_options *opts =
      hk_get_nir_options(&pdev->vk, stage, rs);
   const nir_address_format ssbo_fmt =
      hk_device_shader_ops.get_spirv_options(&pdev->vk, stage, rs)
         .ssbo_addr_format;

   nir_builder b =
      nir_builder_init_simple_shader(stage, opts, "%s", workload_names[wl]);
   b.shader->info.internal = false;
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *dyn_id =
      stage == MESA_SHADER_COMPUTE
         ? nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0)
         : nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));

   if (wl == WL_FRAG_LIGHT_LOOP || wl == WL_COMP_LIGHT_LOOP) {
      b.shader->info.num_ssbos = 2;
      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      nir_deref_instr *lights = build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
      nir_def *count =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);

      nir_variable *idx_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
      nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
      nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx_var);
         nir_push_if(&b, nir_uge(&b, i, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *base_idx = nir_imul_imm(&b, nir_iadd(&b, dyn_id, i), 5);
         nir_def *a =
            nir_load_deref(&b, nir_build_deref_array(&b, lights, base_idx));
         nir_def *bb = nir_load_deref(
            &b, nir_build_deref_array(&b, lights, nir_iadd_imm(&b, base_idx, 1)));
         nir_def *cc = nir_load_deref(
            &b, nir_build_deref_array(&b, lights, nir_iadd_imm(&b, base_idx, 2)));
         nir_def *dd = nir_load_deref(
            &b, nir_build_deref_array(&b, lights, nir_iadd_imm(&b, base_idx, 3)));

         nir_def *acc = nir_load_var(&b, acc_var);
         acc = nir_fadd(&b, acc, nir_ffma(&b, a, bb, nir_fadd(&b, cc, dd)));
         nir_store_var(&b, acc_var, acc, 0xf);
         nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 0x1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *res = nir_load_var(&b, acc_var);
      if (stage == MESA_SHADER_COMPUTE) {
         nir_deref_instr *out = build_ssbo_array_root(&b, ssbo_fmt, 1, vec4_type, 16);
         nir_store_deref(&b, nir_build_deref_array(&b, out, dyn_id), res, 0xf);
      } else {
         nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec4_type(), "color");
         out->data.location = FRAG_RESULT_DATA0;
         nir_store_var(&b, out, res, 0xf);
      }
   } else if (wl == WL_SINGLE_CONST_SCALAR_FRAG) {
      b.shader->info.num_ssbos = 1;
      nir_deref_instr *buf =
         build_ssbo_array_root(&b, ssbo_fmt, 0, glsl_float_type(), 4);
      nir_def *val = nir_load_deref(
         &b, nir_build_deref_array(&b, buf, nir_imm_int(&b, 4)));
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_vec4(&b, val, val, val, val), 0xf);
   } else if (wl == WL_RMW_SSBO_COMP) {
      b.shader->info.num_ssbos = 1;
      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      nir_deref_instr *buf =
         build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
      nir_deref_instr *elem = nir_build_deref_array(&b, buf, dyn_id);
      nir_def *old = nir_load_deref(&b, elem);
      nir_def *next = nir_fadd(&b, old, nir_imm_vec4(&b, 1.0f, 2.0f, 3.0f, 4.0f));
      nir_store_deref(&b, elem, next, 0xf);
   } else if (wl == WL_STORE_ONLY_SSBO_COMP) {
      b.shader->info.num_ssbos = 1;
      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      nir_deref_instr *buf =
         build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
      nir_deref_instr *elem = nir_build_deref_array(&b, buf, dyn_id);
      nir_def *f = nir_u2f32(&b, dyn_id);
      nir_store_deref(&b, elem, nir_vec4(&b, f, f, f, f), 0xf);
   } else {
      /* 4-SSBO high-register-pressure fragment loop. */
      b.shader->info.num_ssbos = 4;
      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
      nir_deref_instr *s0 = build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
      nir_deref_instr *s1 = build_ssbo_array_root(&b, ssbo_fmt, 1, vec4_type, 16);
      nir_deref_instr *s2 = build_ssbo_array_root(&b, ssbo_fmt, 2, vec4_type, 16);
      nir_deref_instr *s3 = build_ssbo_array_root(&b, ssbo_fmt, 3, vec4_type, 16);
      nir_def *count =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);

      nir_variable *idx_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
      nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
      nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx_var);
         nir_push_if(&b, nir_uge(&b, i, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *idx = nir_iadd(&b, dyn_id, i);
         nir_def *v0 = nir_load_deref(&b, nir_build_deref_array(&b, s0, idx));
         nir_def *v1 = nir_load_deref(&b, nir_build_deref_array(&b, s1, idx));
         nir_def *v2 = nir_load_deref(&b, nir_build_deref_array(&b, s2, idx));
         nir_def *v3 = nir_load_deref(&b, nir_build_deref_array(&b, s3, idx));
         nir_def *acc = nir_load_var(&b, acc_var);
         acc = nir_ffma(&b, v0, v1, nir_ffma(&b, v2, v3, acc));
         nir_store_var(&b, acc_var, acc, 0xf);
         nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 0x1);
      }
      nir_pop_loop(&b, NULL);

      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_load_var(&b, acc_var), 0xf);
   }

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   return b.shader;
}

static struct agx2_stats
compile_real_shader_ex(struct mock_hk_env *env, nir_shader *nir,
                       const struct vk_pipeline_robustness_state *rs,
                       unsigned *out_gprs, uint32_t *out_device_loads)
{
   struct vk_descriptor_set_layout *layouts[1] = {&env->layout->vk};
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .nir = nir,
      .robustness = rs,
      .set_layout_count = 1,
      .set_layouts = layouts,
   };
   env->dev->vk.robustness_state = *rs;
   env->dev->vk.enabled_features.nullDescriptor =
      rs->null_storage_buffer_descriptor;
   env->dev->vk.enabled_features.robustBufferAccess2 =
      rs->storage_buffers ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

   hk_device_shader_ops.preprocess_nir(&env->pdev->vk, nir, rs);
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &env->dev->vk, 1, &info, NULL, &env->dev->vk.enabled_features,
      &env->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   struct hk_api_shader *api = container_of(vk_shader, struct hk_api_shader, vk);
   struct hk_shader *hw = hk_any_variant(api);
   struct agx2_stats stats = hw->b.info.stats;
   *out_gprs = hw->b.info.nr_gprs;
   if (out_device_loads)
      *out_device_loads = hw->b.info.device_loads;
   hk_api_shader_destroy(&env->dev->vk, &api->vk, &env->dev->vk.alloc);
   return stats;
}

static struct agx2_stats
compile_real_shader(struct mock_hk_env *env, nir_shader *nir,
                    const struct vk_pipeline_robustness_state *rs,
                    unsigned *out_gprs)
{
   return compile_real_shader_ex(env, nir, rs, out_gprs, NULL);
}

static void
test_real_hk_compile_ab(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G16G,
      AGX_CHIP_G16C,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   static const char *chip_names[] = {"G16G", "G16C", "G17C", "G18G"};

   struct vk_pipeline_robustness_state rs_unbounded = vk_robustness_disabled;
   rs_unbounded.null_uniform_buffer_descriptor = false;
   rs_unbounded.null_storage_buffer_descriptor = false;
   struct vk_pipeline_robustness_state rs_null_only = vk_robustness_disabled;
   rs_null_only.null_storage_buffer_descriptor = true;
   struct vk_pipeline_robustness_state rs_robust2 = vk_robustness_disabled;
   rs_robust2.null_storage_buffer_descriptor = true;
   rs_robust2.storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct mock_hk_env env = create_mock_hk_env(chips[ci], 4);
      for (unsigned wl = 0; wl < WL_COUNT; ++wl) {
         unsigned g_unb = 0, g_null = 0, g_rob2 = 0;
         struct agx2_stats s_unb = compile_real_shader(
            &env, build_real_workload(wl, env.pdev, &rs_unbounded),
            &rs_unbounded, &g_unb);
         struct agx2_stats s_null = compile_real_shader(
            &env, build_real_workload(wl, env.pdev, &rs_null_only),
            &rs_null_only, &g_null);
         struct agx2_stats s_rob2 = compile_real_shader(
            &env, build_real_workload(wl, env.pdev, &rs_robust2),
            &rs_robust2, &g_rob2);

         fprintf(stderr,
                 "real_hk %-24s %s: rob2(i=%u alu=%u gpr=%u thr=%u sp=%u pre=%u) "
                 "-> null_only(i=%u alu=%u gpr=%u thr=%u sp=%u pre=%u) "
                 "[unb: i=%u alu=%u gpr=%u thr=%u pre=%u]\n",
                 workload_names[wl], chip_names[ci], s_rob2.instrs, s_rob2.alu,
                 g_rob2, s_rob2.threads, s_rob2.spills, s_rob2.preamble_inst,
                 s_null.instrs, s_null.alu, g_null, s_null.threads,
                 s_null.spills, s_null.preamble_inst, s_unb.instrs, s_unb.alu,
                 g_unb, s_unb.threads, s_unb.preamble_inst);

         /* Loop and RMW workloads must strictly improve over robust2 with zero
          * occupancy regression and zero spills. */
         if (wl == WL_FRAG_LIGHT_LOOP || wl == WL_COMP_LIGHT_LOOP ||
             wl == WL_4SSBO_PRESSURE_FRAG) {
            CHECK(s_null.instrs < s_rob2.instrs);
            CHECK(s_null.alu < s_rob2.alu);
            CHECK(s_null.threads >= s_rob2.threads);
            CHECK(s_null.spills == 0);
         } else if (wl == WL_RMW_SSBO_COMP) {
            CHECK(s_null.instrs < s_rob2.instrs);
            CHECK(s_null.threads >= s_rob2.threads);
            CHECK(s_null.spills == 0);
         } else if (wl == WL_STORE_ONLY_SSBO_COMP) {
            /* Store-only SSBO shaders carry no null-buffer redirect and must
             * not regress vs robust2 (and avoid checked_offsets overhead). */
            CHECK(s_null.instrs <= s_rob2.instrs);
            CHECK(s_null.threads >= s_rob2.threads);
            CHECK(s_null.spills == 0);
         } else {
            /* Single constant-offset scalar: never regress occupancy or spills;
             * allow at most +1 instr on no_preamble G18G where base select
             * cannot hoist to a preamble. */
            CHECK(s_null.threads >= s_rob2.threads);
            CHECK(s_null.spills == 0);
            CHECK(s_null.instrs <=
                  s_rob2.instrs + (chips[ci] == AGX_CHIP_G18G ? 1u : 0u));
         }
      }
      destroy_mock_hk_env(&env);
   }
}

/* Verify hk_nir_has_null_buffer_redirect() detects lowered null-only SSBO
 * loads (including split pack_64_2x32_split selects and fs2cs recompile paths
 * where rs has null_storage_buffer_descriptor == false) while returning false
 * on store-only or compile-time non-null SSBO shaders. */
static void
test_redirect_detection_and_fs2cs(void)
{
   /* 1. Store-only SSBO shader has no null-buffer redirect. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "store_only_no_redirect");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_push_if(&b, nir_ine_imm(&b, bound, 0));
      nir_store_global(&b, tid,
                       nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, tid, 4))),
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
      CHECK(!hk_nir_has_null_buffer_redirect(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Split pack_64_2x32_split(bcsel(c, lo, 0), bcsel(c, hi, 8)) is detected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "split_pack_redirect");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *non_null = nir_ine_imm(&b, nir_channel(&b, desc, 2), 0);
      nir_def *lo = nir_bcsel(&b, non_null, nir_channel(&b, desc, 0),
                              nir_imm_int(&b, (uint32_t)AGX_NULL_BUFFER_ADDRESS));
      nir_def *hi =
         nir_bcsel(&b, non_null, nir_channel(&b, desc, 1),
                   nir_imm_int(&b, (uint32_t)(AGX_NULL_BUFFER_ADDRESS >> 32)));
      nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 16),
                       .write_mask = 0x1, .align_mul = 4);
      CHECK(hk_nir_has_null_buffer_redirect(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. fs2cs-like secondary compile: NIR already lowered with null-only SSBO
    *    redirect is recompiled with rs.null_storage_buffer_descriptor == false
    *    (as in hk_fs2cs_default_rs). hk_nir_has_null_buffer_redirect() must
    *    enable checked_offsets so index 0xFFFFFFFF stays strictly in
    *    [AGX_SCRATCH_PAGE_ADDRESS + 16 KiB, 64 GiB). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fs2cs_null_redirect_bounds");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *tid =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_amul_imm(&b, tid, 16);
      nir_def *v = nir_load_global_bounded(&b, 4, 32, base, off, bound,
                                           .align_mul = 16,
                                           .access = ACCESS_IN_BOUNDS);
      nir_store_global(&b, v, out_addr, .write_mask = 0xf, .align_mul = 16);

      CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, true));
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dce);

      /* Simulate hk_fs2cs_default_rs where null_storage_buffer_descriptor is
       * false: checked_offsets MUST come from hk_nir_has_null_buffer_redirect(). */
      const bool checked_offsets = hk_nir_has_null_buffer_redirect(b.shader);
      CHECK(checked_offsets);

      NIR_PASS(_, b.shader, agx_nir_lower_address_ex, true, true,
               checked_offsets, false);
      NIR_PASS(_, b.shader, agx_nir_fold_agx_byte_offsets, checked_offsets,
               false);

      const uint64_t lo_safe = AGX_SCRATCH_PAGE_ADDRESS + 16384ULL;
      const uint64_t hi_safe = UINT64_C(16) << 32;
      unsigned checked_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_agx)
               continue;
            checked_loads++;
            struct eval_env null_env = {
               .base = 0xdeadbeef00000000ULL,
               .bound = 0,
               .tid = 0xffffffffu,
            };
            uint64_t b64 = eval_scalar(in->src[0].ssa, 0, &null_env);
            uint64_t off32 = eval_scalar(in->src[1].ssa, 0, &null_env);
            unsigned mem_base = nir_intrinsic_base(in);
            int16_t byte_off = (int16_t)(
               (mem_base & AGX_NIR_MEMORY_BYTE_OFFSET_MASK) >>
               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
            unsigned format_shift = util_logbase2(
               util_format_get_blocksize(nir_intrinsic_format(in)));
            unsigned scale = (mem_base & AGX_NIR_MEMORY_INDEX_BYTES)
                                ? 0
                                : format_shift + (mem_base & 3u);
            int64_t scaled = nir_intrinsic_sign_extend(in)
                                ? ((int64_t)(int32_t)off32 << scale)
                                : (int64_t)((uint64_t)(uint32_t)off32 << scale);
            uint64_t addr =
               b64 + (uint64_t)scaled + (uint64_t)(int64_t)byte_off;
            CHECK(addr >= lo_safe && addr + 16 <= hi_safe);
         }
      }
      CHECK(checked_loads == 1);
      ralloc_free(b.shader);
   }
}

/* Verify hard-fault (!soft_fault) speculation safety & zero speculation loss:
 * 1. Top-level read-only static descriptor merged with bound != 0 MUST NOT
 *    carry ACCESS_CAN_SPECULATE.
 * 2. Branch-guarded read-only static descriptor keeps full usub_sat + ult
 *    bounds check AND retains ACCESS_CAN_SPECULATE (safe to hoist/flatten).
 * 3. Branch-guarded writable SSBO uses bound != 0 and MUST NOT carry
 *    ACCESS_CAN_SPECULATE.
 * 4. End-to-end G16G !soft_fault compile A/B of a branch-guarded uniform-index
 *    read-only SSBO load shows zero regression vs robust2. */
static void
test_hard_fault_speculation_safety(void)
{
   /* Case 1: top-level read-only static descriptor (4 scalar fields). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hf_top_readonly_merge");
      nir_def *desc_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_ptr, .align_mul = 16,
         .access = ACCESS_BUFFER_DESCRIPTOR_AGX);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *row = nir_imul_imm(&b, tid, 16);
      const enum gl_access_qualifier ro =
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;
      nir_def *f0 = nir_load_global_bounded(&b, 1, 32, base, row, bound,
                                            .align_mul = 16, .access = ro);
      nir_def *f1 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 4), bound, .align_mul = 16,
         .align_offset = 4, .access = ro);
      nir_def *f2 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 8), bound, .align_mul = 16,
         .align_offset = 8, .access = ro);
      nir_def *f3 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 12), bound, .align_mul = 16,
         .align_offset = 12, .access = ro);
      nir_store_global(&b, nir_vec4(&b, f0, f1, f2, f3), out,
                       .write_mask = 0xf, .align_mul = 16);

      CHECK(hk_nir_g16_merge_bounded_loads(
         b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      NIR_PASS(_, b.shader, nir_opt_dce);
      struct load_counts c = count_loads(b.shader);
      CHECK(c.load_global == 1 && c.load_global_vec == 1);
      CHECK(c.usub_sat == 0 && c.ult == 0);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global)
               CHECK(!(nir_intrinsic_access(in) & ACCESS_CAN_SPECULATE));
         }
      }
      ralloc_free(b.shader);
   }

   /* Case 2: branch-guarded read-only static descriptor (4 scalar fields). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hf_if_readonly_merge");
      nir_def *desc_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_ptr, .align_mul = 16,
         .access = ACCESS_BUFFER_DESCRIPTOR_AGX);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *row = nir_imul_imm(&b, tid, 16);
      const enum gl_access_qualifier ro =
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_push_if(&b, nir_ult(&b, tid, count));
      nir_def *f0 = nir_load_global_bounded(&b, 1, 32, base, row, bound,
                                            .align_mul = 16, .access = ro);
      nir_def *f1 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 4), bound, .align_mul = 16,
         .align_offset = 4, .access = ro);
      nir_def *f2 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 8), bound, .align_mul = 16,
         .align_offset = 8, .access = ro);
      nir_def *f3 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, row, 12), bound, .align_mul = 16,
         .align_offset = 12, .access = ro);
      nir_store_global(&b, nir_vec4(&b, f0, f1, f2, f3), out,
                       .write_mask = 0xf, .align_mul = 16);
      nir_pop_if(&b, NULL);

      CHECK(hk_nir_g16_merge_bounded_loads(
         b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
      NIR_PASS(_, b.shader, nir_opt_dce);
      struct load_counts c = count_loads(b.shader);
      CHECK(c.load_global == 1 && c.load_global_vec == 1);
      /* Must keep full usub_sat + ult so ACCESS_CAN_SPECULATE stays safe. */
      CHECK(c.usub_sat == 1 && c.ult >= 2);
      unsigned spec_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global &&
                (nir_intrinsic_access(in) & ACCESS_CAN_SPECULATE))
               spec_loads++;
         }
      }
      CHECK(spec_loads == 1);
      ralloc_free(b.shader);
   }

   /* Case 3: branch-guarded single vec4 read-only static load on !soft_fault:
    * hk_nir_lower_null_only_ssbo_loads(false) must leave it for
    * lower_load_global_bounded() so speculation (if-flattening/hoisting) is
    * preserved, and full G16G !soft_fault compile matches robust2. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hf_if_readonly_single");
      nir_def *desc_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_ptr, .align_mul = 16,
         .access = ACCESS_BUFFER_DESCRIPTOR_AGX);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_push_if(&b, nir_ult(&b, tid, count));
      nir_def *v = nir_load_global_bounded(
         &b, 4, 32, base, nir_imm_int(&b, 64), bound, .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_store_global(&b, v, out, .write_mask = 0xf, .align_mul = 16);
      nir_pop_if(&b, NULL);

      CHECK(!hk_nir_lower_null_only_ssbo_loads(b.shader, false));
      ralloc_free(b.shader);
   }

   /* Case 4: Real G16G !soft_fault compile A/B on branch-guarded uniform-index
    * read-only SSBO load: verify zero regression vs robust2. */
   {
      struct mock_hk_env env = create_mock_hk_env(AGX_CHIP_G16G, 2);
      env.pdev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
      env.dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;

      struct vk_pipeline_robustness_state rs_null = vk_robustness_disabled;
      rs_null.null_storage_buffer_descriptor = true;
      struct vk_pipeline_robustness_state rs_rob2 = vk_robustness_disabled;
      rs_rob2.null_storage_buffer_descriptor = true;
      rs_rob2.storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

      struct agx2_stats stats[2] = {0};
      unsigned gprs[2] = {0};
      const struct vk_pipeline_robustness_state *rss[2] = {&rs_rob2, &rs_null};
      for (unsigned m = 0; m < 2; ++m) {
         const nir_shader_compiler_options *opts =
            hk_get_nir_options(&env.pdev->vk, MESA_SHADER_COMPUTE, rss[m]);
         const nir_address_format ssbo_fmt =
            hk_device_shader_ops
               .get_spirv_options(&env.pdev->vk, MESA_SHADER_COMPUTE, rss[m])
               .ssbo_addr_format;
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "hf_guarded_uniform_ro");
         b.shader->info.internal = false;
         b.shader->info.num_ssbos = 2;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
         nir_deref_instr *in_buf =
            build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
         nir_deref_instr *out_buf =
            build_ssbo_array_root(&b, ssbo_fmt, 1, vec4_type, 16);
         nir_def *u_idx = nir_load_push_constant(
            &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

         nir_variable *res_var =
            nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
         nir_store_var(&b, res_var, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
         nir_push_if(&b, nir_ult(&b, tid, u_idx));
         nir_def *v = nir_load_deref_with_access(
            &b, nir_build_deref_array(&b, in_buf, u_idx),
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_store_var(&b, res_var, v, 0xf);
         nir_pop_if(&b, NULL);

         nir_store_deref(&b, nir_build_deref_array(&b, out_buf, tid),
                         nir_load_var(&b, res_var), 0xf);
         NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
         stats[m] = compile_real_shader(&env, b.shader, rss[m], &gprs[m]);
      }

      fprintf(stderr,
              "hard_fault guarded_uniform_ro G16G: rob2(i=%u alu=%u gpr=%u "
              "thr=%u pre=%u) -> null_only(i=%u alu=%u gpr=%u thr=%u pre=%u)\n",
              stats[0].instrs, stats[0].alu, gprs[0], stats[0].threads,
              stats[0].preamble_inst, stats[1].instrs, stats[1].alu, gprs[1],
              stats[1].threads, stats[1].preamble_inst);
      CHECK(stats[1].instrs <= stats[0].instrs);
      CHECK(stats[1].threads >= stats[0].threads);
      CHECK(stats[1].spills == 0);
      destroy_mock_hk_env(&env);
   }

   /* Case 5: Loop-invariant offsets built INSIDE a loop after conditional
    * break on !soft_fault:
    *   (a) constant offset built in loop -> kept for lower_load_global_bounded
    *   (b) push-constant index built in loop -> kept for lower_load_global_bounded
    *   (c) merged scalar group with non-zero adj built in loop -> keeps
    *       usub_sat + ult and ACCESS_CAN_SPECULATE
    *   (d) loop-variant index (header phi) -> takes bound != 0 without
    *       ACCESS_CAN_SPECULATE. */
   for (unsigned sub = 0; sub < 4; ++sub) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hf_loop_speculate");
      nir_def *desc_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, desc_ptr, .align_mul = 16,
         .access = ACCESS_BUFFER_DESCRIPTOR_AGX);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *count = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      nir_variable *idx_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
      const enum gl_access_qualifier ro =
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx_var);
         nir_push_if(&b, nir_uge(&b, i, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *val;
         if (sub == 0) {
            /* Constant offset emitted inside the loop body. */
            nir_def *off = nir_imm_int(&b, 64);
            val = nir_load_global_bounded(&b, 4, 32, base, off, bound,
                                          .align_mul = 16, .access = ro);
         } else if (sub == 1) {
            /* Push-constant index expression emitted inside the loop body. */
            nir_def *pc = nir_load_push_constant(
               &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
            nir_def *off = nir_imul_imm(&b, pc, 16);
            val = nir_load_global_bounded(&b, 4, 32, base, off, bound,
                                          .align_mul = 16, .access = ro);
         } else if (sub == 2) {
            /* Merged group with non-zero adj (+4, +8, +12, +16) on push index. */
            nir_def *pc = nir_load_push_constant(
               &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
            nir_def *row = nir_imul_imm(&b, pc, 32);
            nir_def *f0 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 4), bound,
               .align_mul = 16, .align_offset = 4, .access = ro);
            nir_def *f1 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 8), bound,
               .align_mul = 16, .align_offset = 8, .access = ro);
            nir_def *f2 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 12), bound,
               .align_mul = 16, .align_offset = 12, .access = ro);
            nir_def *f3 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 16), bound,
               .align_mul = 16, .align_offset = 0, .access = ro);
            val = nir_vec4(&b, f0, f1, f2, f3);
         } else {
            /* Loop-variant control (induction variable phi). */
            nir_def *row = nir_imul_imm(&b, i, 16);
            nir_def *f0 = nir_load_global_bounded(
               &b, 1, 32, base, row, bound, .align_mul = 16, .access = ro);
            nir_def *f1 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 4), bound,
               .align_mul = 16, .align_offset = 4, .access = ro);
            nir_def *f2 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 8), bound,
               .align_mul = 16, .align_offset = 8, .access = ro);
            nir_def *f3 = nir_load_global_bounded(
               &b, 1, 32, base, nir_iadd_imm(&b, row, 12), bound,
               .align_mul = 16, .align_offset = 12, .access = ro);
            val = nir_vec4(&b, f0, f1, f2, f3);
         }

         nir_def *dst = nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, nir_iadd(&b, tid, i), 16)));
         nir_store_global(&b, val, dst, .write_mask = 0xf, .align_mul = 16);
         nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 0x1);
      }
      nir_pop_loop(&b, NULL);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);

      if (sub == 0 || sub == 1) {
         CHECK(!hk_nir_lower_null_only_ssbo_loads(b.shader, false));
      } else if (sub == 2) {
         CHECK(hk_nir_g16_merge_bounded_loads(
            b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
         NIR_PASS(_, b.shader, nir_opt_dce);
         struct load_counts c = count_loads(b.shader);
         CHECK(c.load_global == 1 && c.load_global_vec == 1);
         CHECK(c.usub_sat == 1 && c.ult == 1);
         unsigned spec = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  if (in->intrinsic == nir_intrinsic_load_global &&
                      (nir_intrinsic_access(in) & ACCESS_CAN_SPECULATE))
                     spec++;
               }
            }
         }
         CHECK(spec == 1);
      } else {
         CHECK(hk_nir_g16_merge_bounded_loads(
            b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
         NIR_PASS(_, b.shader, nir_opt_dce);
         struct load_counts c = count_loads(b.shader);
         CHECK(c.load_global == 1 && c.load_global_vec == 1);
         CHECK(c.usub_sat == 0 && c.ult == 0);
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  if (in->intrinsic == nir_intrinsic_load_global)
                     CHECK(!(nir_intrinsic_access(in) & ACCESS_CAN_SPECULATE));
               }
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* Case 6: Real G16G !soft_fault compile of the contrasting loop loser:
    * a compute loop that writes an SSBO each iteration and reads a constant-
    * offset field from a static read-only SSBO. Verify the read-only load
    * remains hoisted into the preamble (0 device loads in main body) and
    * instruction count does not regress vs robust2. */
   {
      struct mock_hk_env env = create_mock_hk_env(AGX_CHIP_G16G, 2);
      env.pdev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
      env.dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;

      struct vk_pipeline_robustness_state rs_null = vk_robustness_disabled;
      rs_null.null_storage_buffer_descriptor = true;
      struct vk_pipeline_robustness_state rs_rob2 = vk_robustness_disabled;
      rs_rob2.null_storage_buffer_descriptor = true;
      rs_rob2.storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;

      struct agx2_stats stats[2] = {0};
      unsigned gprs[2] = {0};
      uint32_t dloads[2] = {0};
      const struct vk_pipeline_robustness_state *rss[2] = {&rs_rob2, &rs_null};
      for (unsigned m = 0; m < 2; ++m) {
         const nir_shader_compiler_options *opts =
            hk_get_nir_options(&env.pdev->vk, MESA_SHADER_COMPUTE, rss[m]);
         const nir_address_format ssbo_fmt =
            hk_device_shader_ops
               .get_spirv_options(&env.pdev->vk, MESA_SHADER_COMPUTE, rss[m])
               .ssbo_addr_format;
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "hf_loop_const_ro_store");
         b.shader->info.internal = false;
         b.shader->info.num_ssbos = 2;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);
         nir_deref_instr *params =
            build_ssbo_array_root(&b, ssbo_fmt, 0, vec4_type, 16);
         nir_deref_instr *out_buf =
            build_ssbo_array_root(&b, ssbo_fmt, 1, vec4_type, 16);
         nir_def *count = nir_load_push_constant(
            &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

         nir_variable *idx_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i");
         nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
         nir_push_loop(&b);
         {
            nir_def *i = nir_load_var(&b, idx_var);
            nir_push_if(&b, nir_uge(&b, i, count));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *p = nir_load_deref_with_access(
               &b, nir_build_deref_array(&b, params, nir_imm_int(&b, 2)),
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            nir_def *fi = nir_u2f32(&b, i);
            nir_def *val = nir_fadd(&b, p, nir_vec4(&b, fi, fi, fi, fi));
            nir_store_deref(
               &b, nir_build_deref_array(&b, out_buf, nir_iadd(&b, tid, i)),
               val, 0xf);
            nir_store_var(&b, idx_var, nir_iadd_imm(&b, i, 1), 0x1);
         }
         nir_pop_loop(&b, NULL);
         NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
         stats[m] = compile_real_shader_ex(&env, b.shader, rss[m], &gprs[m],
                                           &dloads[m]);
      }

      fprintf(stderr,
              "hard_fault loop_const_ro_store G16G: rob2(i=%u alu=%u gpr=%u "
              "thr=%u pre=%u dloads=%u) -> null_only(i=%u alu=%u gpr=%u "
              "thr=%u pre=%u dloads=%u)\n",
              stats[0].instrs, stats[0].alu, gprs[0], stats[0].threads,
              stats[0].preamble_inst, dloads[0], stats[1].instrs, stats[1].alu,
              gprs[1], stats[1].threads, stats[1].preamble_inst, dloads[1]);
      CHECK(stats[1].instrs <= stats[0].instrs);
      CHECK(stats[1].alu <= stats[0].alu);
      CHECK(stats[1].preamble_inst > 0);
      CHECK(dloads[1] <= dloads[0]);
      CHECK(dloads[1] == 0);
      CHECK(stats[1].threads >= stats[0].threads);
      CHECK(stats[1].spills == 0);
      destroy_mock_hk_env(&env);
   }

   /* Case 7: Load already dominated by `if (sparse_ok && bound != 0)` skips
    * the null-descriptor redirect completely and strips ACCESS_CAN_SPECULATE
    * so it cannot be hoisted above the guard on !soft_fault. */
   for (unsigned sf = 0; sf < 2; ++sf) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guarded_non_null");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *sparse_ok = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_push_if(&b, nir_iand(&b, sparse_ok, nir_ine_imm(&b, bound, 0)));
      nir_def *v = nir_load_global_bounded(
         &b, 1, 32, base, nir_imul_imm(&b, tid, 4), bound, .align_mul = 4,
         .access = ACCESS_CAN_SPECULATE | ACCESS_IN_BOUNDS);
      nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 16),
                       .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, sf != 0));
      nir_validate_shader(b.shader, "guarded_non_null");
      struct load_counts c = count_loads(b.shader);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.bcsel == 0);
      CHECK(c.null_buf_refs == 0);
      CHECK(c.zero_page_refs == 0);
      CHECK(!hk_nir_has_null_buffer_redirect(b.shader));

      unsigned spec_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global &&
                (nir_intrinsic_access(in) &
                 (ACCESS_CAN_SPECULATE | ACCESS_IN_BOUNDS)))
               spec_loads++;
         }
      }
      CHECK(spec_loads == 0);
      ralloc_free(b.shader);
   }

   /* Case 7b: Negative guard cases that do NOT prove `bound != 0` must keep
    * the null-descriptor redirect:
    *   0: else-arm of `if (bound != 0)`
    *   1: then-arm of `if (bound != 0 || other)`
    *   2: then-arm of `if (bound2 != 0)` (different descriptor's bound). */
   for (unsigned sf = 0; sf < 2; ++sf) {
      for (unsigned neg = 0; neg < 3; ++neg) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "unguarded_null_neg");
         nir_def *desc0 = make_ssbo_desc(&b, 0);
         nir_def *base0 = nir_pack_64_2x32_split(&b, nir_channel(&b, desc0, 0),
                                                 nir_channel(&b, desc0, 1));
         nir_def *bound0 = nir_channel(&b, desc0, 2);
         nir_def *desc1 = make_ssbo_desc(&b, 16);
         nir_def *bound1 = nir_channel(&b, desc1, 2);
         nir_def *other =
            nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 32), 0);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *off = nir_imul_imm(&b, tid, 4);
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 40);

         if (neg == 0) {
            nir_push_if(&b, nir_ine_imm(&b, bound0, 0));
            nir_push_else(&b, NULL);
         } else if (neg == 1) {
            nir_push_if(&b, nir_ior(&b, nir_ine_imm(&b, bound0, 0), other));
         } else {
            nir_push_if(&b, nir_ine_imm(&b, bound1, 0));
         }
         nir_def *v = nir_load_global_bounded(&b, 1, 32, base0, off, bound0,
                                              .align_mul = 4);
         nir_store_global(&b, v, out, .write_mask = 0x1, .align_mul = 4);
         nir_pop_if(&b, NULL);

         CHECK(hk_nir_lower_null_only_ssbo_loads(b.shader, sf != 0));
         nir_validate_shader(b.shader, "unguarded_null_neg");
         struct load_counts c = count_loads(b.shader);
         CHECK(c.load_global == 1);
         CHECK(c.load_global_bounded == 0);
         CHECK(c.bcsel >= 1);
         if (sf) {
            CHECK(c.null_buf_refs == 1);
            CHECK(c.zero_page_refs == 0);
            CHECK(hk_nir_has_null_buffer_redirect(b.shader));
         } else {
            CHECK(c.null_buf_refs == 0);
            CHECK(c.zero_page_refs == 1);
            CHECK(!hk_nir_has_null_buffer_redirect(b.shader));
         }
         ralloc_free(b.shader);
      }
   }
}

/* Case 8: Fragment shader with explicit derivative in divergent control flow
 * plus an SSBO load must NOT sink pre-branch ALU feeding ddx() into the branch
 * during null-only pre-sinking.
 * Case 9: Non-affected shader without any SSBO load compiles to a byte-
 * identical binary under rs_unbounded vs rs_null_only on G17C. */
static void
test_derivative_cf_and_no_ssbo_identity(void)
{
   struct mock_hk_env env = create_mock_hk_env(AGX_CHIP_G17C, 1);

   struct vk_pipeline_robustness_state rs_unbounded = vk_robustness_disabled;
   struct vk_pipeline_robustness_state rs_null_only = vk_robustness_disabled;
   rs_null_only.null_storage_buffer_descriptor = true;

   /* Case 8: top-level `y = x * x` used by `ddx(y)` inside a divergent `if`
    * alongside an SSBO load. */
   {
      const nir_shader_compiler_options *opts =
         hk_get_nir_options(&env.pdev->vk, MESA_SHADER_FRAGMENT, &rs_null_only);
      const nir_address_format ssbo_fmt =
         hk_device_shader_ops
            .get_spirv_options(&env.pdev->vk, MESA_SHADER_FRAGMENT,
                               &rs_null_only)
            .ssbo_addr_format;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, opts, "frag_ddx_cf_ssbo");
      b.shader->info.internal = false;
      b.shader->info.num_ssbos = 1;

      nir_deref_instr *buf =
         build_ssbo_array_root(&b, ssbo_fmt, 0, glsl_float_type(), 4);
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, fc, 0);
      nir_def *y = nir_channel(&b, fc, 1);
      nir_def *sq = nir_fmul(&b, x, x);

      nir_variable *res =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
      nir_store_var(&b, res, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
      nir_push_if(&b, nir_flt_imm(&b, y, 64.0f));
      {
         nir_def *dx = nir_ddx(&b, sq);
         nir_def *sv =
            nir_load_deref(&b, nir_build_deref_array(&b, buf, nir_f2u32(&b, x)));
         nir_def *sum = nir_fadd(&b, dx, sv);
         nir_store_var(&b, res, nir_vec4(&b, sum, sum, sum, sum), 0xf);
      }
      nir_pop_if(&b, NULL);

      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_load_var(&b, res), 0xf);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);

      CHECK(agx_has_derivative_in_control_flow(b.shader));

      struct vk_descriptor_set_layout *layouts[1] = {&env.layout->vk};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &rs_null_only,
         .set_layout_count = 1,
         .set_layouts = layouts,
      };
      env.dev->vk.robustness_state = rs_null_only;
      env.dev->vk.enabled_features.nullDescriptor = true;
      env.dev->vk.enabled_features.robustBufferAccess2 = false;

      hk_device_shader_ops.preprocess_nir(&env.pdev->vk, b.shader,
                                          &rs_null_only);
      struct vk_shader *vk_shader = NULL;
      VkResult vr = hk_device_shader_ops.compile(
         &env.dev->vk, 1, &info, NULL, &env.dev->vk.enabled_features,
         &env.dev->vk.alloc, &vk_shader);
      CHECK(vr == VK_SUCCESS && vk_shader != NULL);
      struct hk_api_shader *api =
         container_of(vk_shader, struct hk_api_shader, vk);
      struct hk_shader *hw = hk_any_variant(api);
      CHECK(hw->g17p_mono_nir != NULL);

      nir_shader *post_nir = hk_deserialize_nested_nir(
         NULL, hw->g17p_mono_nir, hw->g17p_mono_nir_size, MESA_SHADER_FRAGMENT);
      CHECK(post_nir != NULL);

      nir_function_impl *impl = nir_shader_get_entrypoint(post_nir);
      unsigned ddx_found = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_ddx &&
                in->intrinsic != nir_intrinsic_ddx_fine &&
                in->intrinsic != nir_intrinsic_ddx_coarse)
               continue;
            ddx_found++;
            /* The ddx stays inside the if, while its operand (fmul x, x) must
             * remain in a top-level block so all quad lanes compute it. */
            CHECK(block->cf_node.parent != &impl->cf_node);
            nir_instr *op_instr = nir_def_instr(in->src[0].ssa);
            CHECK(op_instr->type == nir_instr_type_alu);
            CHECK(op_instr->block->cf_node.parent == &impl->cf_node);
         }
      }
      CHECK(ddx_found == 1);
      ralloc_free(post_nir);
      hk_api_shader_destroy(&env.dev->vk, &api->vk, &env.dev->vk.alloc);
   }

   /* Case 9: Fragment shader with NO SSBO loads compiles to a byte-identical
    * binary under rs_unbounded vs rs_null_only on G17C. */
   {
      struct hk_api_shader *apis[2] = {NULL, NULL};
      struct hk_shader *hws[2] = {NULL, NULL};
      const struct vk_pipeline_robustness_state *rss[2] = {
         &rs_unbounded,
         &rs_null_only,
      };
      for (unsigned m = 0; m < 2; ++m) {
         const nir_shader_compiler_options *opts =
            hk_get_nir_options(&env.pdev->vk, MESA_SHADER_FRAGMENT, rss[m]);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, opts, "frag_no_ssbo_identity");
         b.shader->info.internal = false;
         b.shader->info.num_ssbos = 0;

         nir_def *fc = nir_load_frag_coord(&b);
         nir_def *x = nir_channel(&b, fc, 0);
         nir_def *y = nir_channel(&b, fc, 1);
         nir_def *pc = nir_load_push_constant(
            &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .range = 4);
         nir_def *k = nir_u2f32(&b, pc);
         nir_def *pre_alu = nir_ffma(&b, x, k, nir_imm_float(&b, 1.5f));

         nir_variable *res =
            nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
         nir_store_var(&b, res, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
         nir_push_if(&b, nir_flt_imm(&b, y, 64.0f));
         {
            nir_def *v = nir_fmul(&b, pre_alu, y);
            nir_store_var(&b, res, nir_vec4(&b, v, x, y, k), 0xf);
         }
         nir_pop_if(&b, NULL);

         nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec4_type(), "color");
         out->data.location = FRAG_RESULT_DATA0;
         nir_store_var(&b, out, nir_load_var(&b, res), 0xf);
         NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);

         struct vk_descriptor_set_layout *layouts[1] = {&env.layout->vk};
         struct vk_shader_compile_info info = {
            .stage = MESA_SHADER_FRAGMENT,
            .nir = b.shader,
            .robustness = rss[m],
            .set_layout_count = 1,
            .set_layouts = layouts,
         };
         env.dev->vk.robustness_state = *rss[m];
         env.dev->vk.enabled_features.nullDescriptor =
            rss[m]->null_storage_buffer_descriptor;
         env.dev->vk.enabled_features.robustBufferAccess2 = false;

         hk_device_shader_ops.preprocess_nir(&env.pdev->vk, b.shader, rss[m]);
         struct vk_shader *vk_shader = NULL;
         VkResult vr = hk_device_shader_ops.compile(
            &env.dev->vk, 1, &info, NULL, &env.dev->vk.enabled_features,
            &env.dev->vk.alloc, &vk_shader);
         CHECK(vr == VK_SUCCESS && vk_shader != NULL);
         apis[m] = container_of(vk_shader, struct hk_api_shader, vk);
         hws[m] = hk_any_variant(apis[m]);
      }

      CHECK(hws[0]->code_size > 0);
      CHECK(hws[0]->code_size == hws[1]->code_size);
      CHECK(memcmp(hws[0]->code_ptr, hws[1]->code_ptr, hws[0]->code_size) == 0);
      CHECK(hws[0]->b.info.preamble_size == hws[1]->b.info.preamble_size);
      CHECK(hws[0]->b.info.nr_gprs == hws[1]->b.info.nr_gprs);
      CHECK(hws[0]->b.info.stats.instrs == hws[1]->b.info.stats.instrs);

      hk_api_shader_destroy(&env.dev->vk, &apis[0]->vk, &env.dev->vk.alloc);
      hk_api_shader_destroy(&env.dev->vk, &apis[1]->vk, &env.dev->vk.alloc);
   }

   destroy_mock_hk_env(&env);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_hk_get_nir_options_whole_ssbo();
   test_null_address_bounds_with_checked_offsets();
   test_hard_fault_null_only_and_scalar_merge();
   test_hard_fault_speculation_safety();
   test_derivative_cf_and_no_ssbo_identity();
   test_redirect_detection_and_fs2cs();
   test_safety_guards_and_const_folding();
   test_adversarial_divergent_bindless();
   test_real_hk_compile_ab();
   glsl_type_singleton_decref();
   return 0;
}
