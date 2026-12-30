/* SPDX-License-Identifier: MIT */
/*
 * Tests for agx_nir_lower_global_atomic64(): 64-bit global atomics and
 * ACCESS_ATOMIC 64-bit global loads/stores lowered to a striped 32-bit device
 * spinlock table.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

namespace {

constexpr uint32_t kLockRootOffset = 0x400u;

nir_builder
make_cs(const char *name = "global_atomic64")
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                     "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;
   return b;
}

nir_builder
make_fs(const char *name = "global_atomic64_fs")
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                     "%s", name);
   b.shader->info.io_lowered = true;
   return b;
}

unsigned
count_intr(const nir_shader *s, nir_intrinsic_op op, unsigned bit_size = 0)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size) {
               const unsigned bs = (op == nir_intrinsic_store_global)
                                      ? nir_src_bit_size(intr->src[0])
                                      : intr->def.bit_size;
               if (bs != bit_size)
                  continue;
            }
            ++n;
         }
      }
   }
   return n;
}

unsigned
count_device_fences(const nir_shader *s, unsigned sem)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_barrier)
               continue;
            if (nir_intrinsic_execution_scope(intr) == SCOPE_NONE &&
                nir_intrinsic_memory_scope(intr) == SCOPE_DEVICE &&
                (nir_intrinsic_memory_semantics(intr) & sem) == sem &&
                (nir_intrinsic_memory_modes(intr) &
                 (nir_var_mem_global | nir_var_mem_ssbo)) ==
                   (nir_var_mem_global | nir_var_mem_ssbo)) {
               ++n;
            }
         }
      }
   }
   return n;
}

bool
lower_root_for_compile(nir_builder *b, nir_intrinsic_instr *intr, void *)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_root_agx) {
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = 0));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_depth_never_agx) {
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
      return true;
   }
   return false;
}

struct ChipTarget {
   const char *name;
   enum agx_chip chip;
   enum agx_isa_encoding encoding;
   bool emit_agx3d;
};

static const ChipTarget kAllTargets[] = {
   {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
   {"G15S-AGX3B", AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B, false},
   {"G16G-AGX3B", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
   {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
   {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
   {"G18G-AGX3D", AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
};

void
preprocess_for_target(nir_shader *s, const ChipTarget &t)
{
   if (t.emit_agx3d)
      agx_preprocess_nir_g18g(s);
   else if (t.encoding == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5_chip(s, t.chip);
   else if (t.encoding == AGX_ISA_ENCODING_AGX3B)
      agx_preprocess_nir_native(s, t.chip);
   else
      agx_preprocess_nir_for_encoding(s, t.encoding);
}

TEST(GlobalAtomic64, NoOpWithoutAtomic64OrZeroOffset)
{
   nir_builder b = make_cs("noop");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   nir_def *v = nir_load_global(&b, 1, 64, addr, .align_mul = 8);
   nir_store_global(&b, v, addr, .write_mask = 1, .align_mul = 8);
   nir_def *a32 = nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, a32, addr, .write_mask = 1, .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "noop");
   ralloc_free(b.shader);

   nir_builder b0 = make_cs("zero_offset");
   nir_def *zaddr = nir_imm_int64(&b0, 0x2000000);
   nir_def *old = nir_global_atomic(&b0, 64, zaddr, nir_imm_int64(&b0, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b0, old, zaddr, .write_mask = 1, .align_mul = 8);
   EXPECT_FALSE(agx_nir_lower_global_atomic64(b0.shader, 0));
   ralloc_free(b0.shader);
}

TEST(GlobalAtomic64, AllInt64AtomicOpsLowerCleanly)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
      nir_atomic_op_cmpxchg,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = make_cs("all_int_ops");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *old =
         op == nir_atomic_op_cmpxchg
            ? nir_global_atomic_swap(&b, 64, addr, val,
                                     nir_iadd_imm(&b, val, 1), .atomic_op = op)
            : nir_global_atomic(&b, 64, addr, val, .atomic_op = op);
      nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024), .write_mask = 1,
                       .align_mul = 8);

      EXPECT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << "op=" << op;
      nir_validate_shader(b.shader, "global_atomic64 op");

      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 64), 0u);
      /* One 32-bit cmpxchg acquire and one 32-bit xchg release. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 1u);
      /* cmpxchg has a 1-shot seqlock fast path (+4 loads: s1, lo, hi, s2) and
       * subgroup coalescing (+reduce); other ops have 1 TTAS + 2x32 payload. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32),
                op == nir_atomic_op_cmpxchg ? 7u : 3u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 0u);
      if (op == nir_atomic_op_cmpxchg)
         EXPECT_GT(count_intr(b.shader, nir_intrinsic_reduce), 0u);
      else
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 0u);
      /* Acquire fences:
       * - cmpxchg: 2 seqlock + 1 spinlock acquire + 1 backoff = 4
       * - xchg: 1 spinlock acquire + 1 load-before-store + 1 backoff = 3
       * - other ops: 1 spinlock acquire + 1 backoff = 2 */
      const unsigned expect_acq =
         op == nir_atomic_op_cmpxchg ? 4u : (op == nir_atomic_op_xchg ? 3u : 2u);
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_ACQUIRE |
                                                 NIR_MEMORY_MAKE_VISIBLE),
                expect_acq);
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_RELEASE |
                                                 NIR_MEMORY_MAKE_AVAILABLE),
                1u);
      /* Subgroup-progress check emits at least one ballot on every op. */
      EXPECT_GT(count_intr(b.shader, nir_intrinsic_ballot), 0u);
      EXPECT_TRUE(b.shader->info.writes_memory);

      /* Idempotent: second pass is a no-op. */
      EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, AtomicLoadAndStoreLowerWhilePlainAccessesStay)
{
   nir_builder b = make_cs("atomic_load_store");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   const enum gl_access_qualifier atomic_acc =
      (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
   nir_def *ld = nir_load_global(&b, 1, 64, addr, .access = atomic_acc,
                                 .align_mul = 8);
   nir_store_global(&b, nir_iadd_imm(&b, ld, 7), nir_iadd_imm(&b, addr, 64),
                    .write_mask = 1, .access = atomic_acc, .align_mul = 8);
   /* Plain 64-bit load and store without ACCESS_ATOMIC stay unlowered. */
   nir_def *plain = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 128),
                                    .align_mul = 8);
   nir_store_global(&b, plain, nir_iadd_imm(&b, addr, 192), .write_mask = 1,
                    .align_mul = 8);

   EXPECT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "atomic load/store");

   /* Two spinlocks (one for atomic load, one for atomic store). */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 2u);
   /* atomic_load64: 4 seqlock loads (s1, lo, hi, s2) + 3 spinlock loads (cur,
    * lo, hi); atomic_store64: 1 TTAS lock-word load = 8 total. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 8u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u);
   /* Plain 64-bit load + 2 root lock-table 64-bit loads = 3; plain 64-bit store = 1. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 64), 3u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 64), 1u);

   EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   ralloc_free(b.shader);

   /* Read-only shader with only 64-bit ACCESS_ATOMIC load must mark writes_memory
    * because acquiring the spinlock writes the lock table. */
   nir_builder bro = make_fs("atomic_load_only_fs");
   nir_def *ald = nir_load_global(&bro, 1, 64, nir_imm_int64(&bro, 0x2000000),
                                  .access = atomic_acc, .align_mul = 8);
   nir_io_semantics sem = {};
   sem.location = FRAG_RESULT_DATA0;
   nir_store_output(&bro, nir_u2f32(&bro, nir_unpack_64_2x32_split_x(&bro, ald)),
                    nir_imm_int(&bro, 0), .write_mask = 1, .io_semantics = sem);
   bro.shader->info.writes_memory = false;
   EXPECT_TRUE(agx_nir_lower_global_atomic64(bro.shader, kLockRootOffset));
   EXPECT_TRUE(bro.shader->info.writes_memory);
   EXPECT_EQ(count_intr(bro.shader, nir_intrinsic_is_helper_invocation), 1u);
   nir_validate_shader(bro.shader, "fs atomic load only");
   ralloc_free(bro.shader);
}

TEST(GlobalAtomic64, FragmentHelperGuardAndCompile)
{
   for (const ChipTarget &t : kAllTargets) {
      nir_builder b = make_fs("fs_helper_guard");
      nir_def *addr = nir_imm_int64(&b, 0x2000000);
      nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *swp = nir_global_atomic_swap(
         &b, 64, nir_iadd_imm(&b, addr, 8), old, nir_iadd_imm(&b, old, 2),
         .atomic_op = nir_atomic_op_cmpxchg);
      const enum gl_access_qualifier atomic_acc =
         (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
      nir_def *ald = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 16),
                                     .access = atomic_acc, .align_mul = 8);
      nir_store_global(&b, nir_iadd(&b, swp, ald), nir_iadd_imm(&b, addr, 24),
                       .write_mask = 1, .access = atomic_acc, .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << t.name;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 4u)
         << t.name;
      nir_validate_shader(b.shader, "fs helper guard");

      preprocess_for_target(b.shader, t);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 0u)
         << t.name;
      nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                 nir_metadata_control_flow, nullptr);
      agx_nir_lower_discard_zs_emit(b.shader);
      agx_nir_lower_sample_mask(b.shader);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);
      key.dev.needs_g13x_coherency = U_TRISTATE_NO;
      key.reserved_preamble = 16;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << t.name << ": " << agx_last_compile_refusal();
      ASSERT_NE(part.binary, nullptr) << t.name;
      EXPECT_TRUE(part.info.uses_global_atomics) << t.name;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, CompileToBinaryAcrossAllArchitectures)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
      nir_atomic_op_cmpxchg,
   };

   for (const ChipTarget &t : kAllTargets) {
      for (nir_atomic_op op : ops) {
         nir_builder b = make_cs("compile_all_arch");
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                                  nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
         nir_def *val = nir_u2u64(&b, idx);
         nir_def *old =
            op == nir_atomic_op_cmpxchg
               ? nir_global_atomic_swap(&b, 64, addr, val,
                                        nir_iadd_imm(&b, val, 1),
                                        .atomic_op = op)
               : nir_global_atomic(&b, 64, addr, val, .atomic_op = op);
         nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024),
                          .write_mask = 1, .align_mul = 8);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "compile_all_arch");
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(GlobalAtomic64, XchgOrdersLoadBeforeStore)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "xchg_order");
   nir_def *addr = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 2),
                                    .access = (enum gl_access_qualifier)(
                                       ACCESS_ATOMIC | ACCESS_COHERENT),
                                    .atomic_op = nir_atomic_op_xchg);
   nir_store_global(&b, old, nir_imm_int64(&b, UINT64_C(0x300000000)),
                    .write_mask = 1, .align_mul = 8);

   ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "after xchg lowering");

   unsigned phase = 0; /* 0: cmpxchg, 1: 2 loads, 2: barrier, 3: 2 stores */
   unsigned loads = 0, stores = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (phase == 0 &&
                intr->intrinsic == nir_intrinsic_global_atomic_swap) {
               phase = 1;
            } else if (phase == 1 &&
                       intr->intrinsic == nir_intrinsic_load_global &&
                       intr->def.bit_size == 32) {
               if (++loads == 2)
                  phase = 2;
            } else if (phase == 2 && intr->intrinsic == nir_intrinsic_barrier) {
               phase = 3;
            } else if (phase == 3 &&
                       intr->intrinsic == nir_intrinsic_store_global &&
                       nir_src_bit_size(intr->src[0]) == 32) {
               if (++stores == 2)
                  phase = 4;
            }
         }
      }
   }
   EXPECT_EQ(phase, 4u);
   ralloc_free(b.shader);
}

TEST(GlobalAtomic64, G13XCoherencyCompile)
{
   nir_builder b = make_cs("g13x_coherency");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   nir_def *old = nir_global_atomic(&b, 64, addr, nir_u2u64(&b, idx),
                                    .access = ACCESS_COHERENT,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024),
                    .write_mask = 1, .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
                    .align_mul = 8);

   ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "g13x_coherency");
   agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);
   nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                              nir_metadata_control_flow, nullptr);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13X;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.needs_g13x_coherency = U_TRISTATE_YES;
   key.reserved_preamble = 16;
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);
   EXPECT_TRUE(part.info.uses_global_atomics);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(GlobalAtomic64, UnusedMinMaxEarlyOutAndCompile)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_imin,
      nir_atomic_op_umin,
      nir_atomic_op_imax,
      nir_atomic_op_umax,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = make_cs("unused_minmax_cs");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_global_atomic(&b, 64, addr, val, .atomic_op = op);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << "op=" << op;
      nir_validate_shader(b.shader, "unused_minmax_cs");

      /* 2 high-word early-out loads (pre-loop + post-backoff retry) +
       * 1 TTAS lock-word load + 2x32-bit critical-section payload loads. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 5u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 1u)
         << "op=" << op;
      ralloc_free(b.shader);
   }

   for (const ChipTarget &t : kAllTargets) {
      for (nir_atomic_op op : ops) {
         nir_builder b = make_fs("unused_minmax_fs");
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_def *val = nir_imm_int64(&b, UINT64_C(0x3f80000000000001));
         nir_global_atomic(&b, 64, addr, val, .atomic_op = op);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "unused_minmax_fs");
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_nir_lower_sample_mask(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(GlobalAtomic64, DeadPhiWrapperStillEnablesMinMaxEarlyOut)
{
   /* Predicated image/buffer 64-bit atomics lowered before DCE often leave a
    * dead nir_if_phi(global, 0) consuming the atomic def. Verify early-out
    * still triggers when the phi is dead, and does not trigger when used. */
   for (bool phi_used : {false, true}) {
      nir_builder b = make_cs("dead_phi_minmax");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *zero = nir_imm_int64(&b, 0);

      nir_push_if(&b, nir_ine_imm(&b, idx, 0));
      nir_def *res = nir_global_atomic(&b, 64, addr, val,
                                       .atomic_op = nir_atomic_op_umax);
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, res, zero);
      if (phi_used) {
         nir_store_global(&b, phi, nir_iadd_imm(&b, addr, 1024),
                          .write_mask = 1, .align_mul = 8);
      }

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      nir_validate_shader(b.shader, "dead_phi_minmax");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32),
                phi_used ? 3u : 5u);
      ralloc_free(b.shader);
   }

   /* An ALU result consumed only by a nir_if condition (if_use) is live and
    * must NOT trigger the unused-result early-out. */
   {
      nir_builder b = make_cs("if_cond_use_minmax");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *old = nir_global_atomic(&b, 64, addr, val,
                                       .atomic_op = nir_atomic_op_umax);
      nir_push_if(&b, nir_ieq_imm(&b, old, 0));
      nir_store_global(&b, nir_imm_int(&b, 1), nir_iadd_imm(&b, addr, 1024),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      nir_validate_shader(b.shader, "if_cond_use_minmax");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 3u);
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, NativeAgx3MinMaxEndToEnd)
{
   static const ChipTarget targets[] = {
      {"G16G", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {"G17G", AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C, false},
      {"G18G", AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };
   static const nir_atomic_op ops[] = {
      nir_atomic_op_umin,
      nir_atomic_op_imin,
      nir_atomic_op_umax,
      nir_atomic_op_imax,
   };

   for (const ChipTarget &t : targets) {
      for (nir_atomic_op op : ops) {
         /* Compute shader with dynamic index, small constant offset, large
          * constant offset (> INT16_MAX bytes), and dead nir_if_phi wrapper. */
         nir_builder b = make_cs("native_agx3_minmax_cs");
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *base = nir_imm_int64(&b, 0x2000000);
         nir_def *val = nir_pack_64_2x32_split(&b, idx, nir_iadd_imm(&b, idx, 7));

         nir_def *addr_dyn =
            nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
         nir_global_atomic(&b, 64, addr_dyn, val, .atomic_op = op);
         nir_global_atomic(&b, 64, nir_iadd_imm(&b, base, 40), val,
                           .atomic_op = op);
         nir_global_atomic(&b, 64, nir_iadd_imm(&b, base, 262149 * 8), val,
                           .atomic_op = op);

         nir_def *zero = nir_imm_int64(&b, 0);
         nir_push_if(&b, nir_ine_imm(&b, idx, 0));
         nir_def *pred =
            nir_global_atomic(&b, 64, addr_dyn, val, .atomic_op = op);
         nir_pop_if(&b, NULL);
         (void)nir_if_phi(&b, pred, zero);

         /* Dead phi use is rewritten to undef, while all 4 atomics stay native. */
         ASSERT_TRUE(
            agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true))
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 4u)
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 0u)
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 0u)
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "native_agx3_minmax_cs");

         preprocess_for_target(b.shader, t);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Fragment shader with native unused-result 64-bit umax compiles cleanly
       * with helper-write protection. */
      {
         nir_builder b = make_fs("native_agx3_minmax_fs");
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 0x123456789abcdef0ull),
                           .atomic_op = nir_atomic_op_umax);
         b.shader->info.writes_memory = true;

         EXPECT_FALSE(
            agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true))
            << t.name;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 1u)
            << t.name;
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_nir_lower_sample_mask(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }

   /* Mixed shader (unused-result umax + returning iadd) must lower BOTH
    * through the spinlock so concurrent accesses to the same address cannot
    * tear. */
   {
      nir_builder b = make_cs("mixed_minmax_and_iadd");
      nir_def *addr = nir_imm_int64(&b, 0x2000000);
      nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 5),
                        .atomic_op = nir_atomic_op_umax);
      nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, old, nir_iadd_imm(&b, addr, 64), .write_mask = 1,
                       .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true));
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 2u);
      nir_validate_shader(b.shader, "mixed_minmax_and_iadd");
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, SeqlockInvariantsAndVolatileCoalesceGate)
{
   /* Non-volatile cmpxchg enables subgroup coalescing; ACCESS_VOLATILE cmpxchg
    * conservatively bypasses coalescing while retaining the 1-shot seqlock. */
   for (bool is_volatile : {false, true}) {
      nir_builder b = make_cs(is_volatile ? "cmpxchg_volatile" : "cmpxchg_nonvol");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *cmp = nir_u2u64(&b, idx);
      nir_def *rep = nir_iadd_imm(&b, cmp, 1);
      const enum gl_access_qualifier acc =
         is_volatile ? (enum gl_access_qualifier)(ACCESS_COHERENT | ACCESS_VOLATILE)
                     : ACCESS_COHERENT;
      nir_def *old = nir_global_atomic_swap(
         &b, 64, addr, cmp, rep, .access = acc,
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024), .write_mask = 1,
                       .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      nir_validate_shader(b.shader, "seqlock_volatile_gate");

      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 7u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u);
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_ACQUIRE |
                                                 NIR_MEMORY_MAKE_VISIBLE),
                4u);
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_RELEASE |
                                                 NIR_MEMORY_MAKE_AVAILABLE),
                1u);
      if (is_volatile)
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_reduce), 0u);
      else
         EXPECT_GT(count_intr(b.shader, nir_intrinsic_reduce), 0u);

      /* Every 32-bit load/store emitted by the lowering must carry both
       * ACCESS_COHERENT and ACCESS_VOLATILE so s1, (lo, hi), s2, and cur
       * cannot be CSE'd, reordered, or served from stale L1. */
      nir_block *store_block = nullptr;
      nir_block *release_block = nullptr;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global &&
                   intr->def.bit_size == 32) {
                  const unsigned a = nir_intrinsic_access(intr);
                  EXPECT_EQ(a & (ACCESS_COHERENT | ACCESS_VOLATILE),
                            (unsigned)(ACCESS_COHERENT | ACCESS_VOLATILE));
               } else if (intr->intrinsic == nir_intrinsic_store_global &&
                          nir_src_bit_size(intr->src[0]) == 32) {
                  const unsigned a = nir_intrinsic_access(intr);
                  EXPECT_EQ(a & (ACCESS_COHERENT | ACCESS_VOLATILE),
                            (unsigned)(ACCESS_COHERENT | ACCESS_VOLATILE));
                  store_block = block;
               } else if (intr->intrinsic == nir_intrinsic_barrier &&
                          (nir_intrinsic_memory_semantics(intr) &
                           (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)) ==
                             (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)) {
                  release_block = block;
               }
            }
         }
      }
      /* On cmpxchg, the RELEASE | MAKE_AVAILABLE barrier must sit strictly in
       * the same guarded match block as the 2x32 payload stores so failed CAS
       * inside the critical section never pays a release fence. */
      ASSERT_NE(store_block, nullptr);
      EXPECT_EQ(release_block, store_block);
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, DeferredStagesAndFragmentDemoteCompileAllTargets)
{
   for (const ChipTarget &t : kAllTargets) {
      /* 1. Deferred lowering after agx_preprocess_nir* (matching Honeykrisp's
       * deferred geometry shader compile path): emitted subgroup intrinsics
       * must lower cleanly without re-running subgroup lowering. */
      {
         nir_builder b = make_cs("deferred_after_preprocess");
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                                  nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
         nir_def *old = nir_global_atomic_swap(
            &b, 64, addr, nir_imm_int64(&b, 0), nir_u2u64(&b, idx),
            .atomic_op = nir_atomic_op_cmpxchg);
         nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024),
                          .write_mask = 1, .align_mul = 8);

         preprocess_for_target(b.shader, t);
         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name;
         nir_validate_shader(b.shader, "deferred_after_preprocess");
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* 2. Tessellation evaluation stage exercises the ballot/lowest-bit
       * fallback in emit_subgroup_elect() (stages without SR34). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_TESS_EVAL, &agx_nir_options, "tes_cmpxchg");
         b.shader->info.io_lowered = true;
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_def *old = nir_global_atomic_swap(
            &b, 64, addr, nir_imm_int64(&b, 0), nir_imm_int64(&b, 7),
            .atomic_op = nir_atomic_op_cmpxchg);
         nir_store_global(&b, old, nir_iadd_imm(&b, addr, 64), .write_mask = 1,
                          .align_mul = 8);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_active_subgroup_invocation_agx),
                   0u)
            << t.name;
         EXPECT_GT(count_intr(b.shader, nir_intrinsic_load_subgroup_invocation), 0u)
            << t.name;
         nir_validate_shader(b.shader, "tes_cmpxchg");
         /* Honeykrisp lowers TES to CDM compute after stage-specific lowering;
          * compile the ballot-fallback NIR end-to-end across all targets. */
         b.shader->info.stage = MESA_SHADER_COMPUTE;
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* 3. Fragment shader with demote_if before coalesced cmpxchg. */
      {
         nir_builder b = make_fs("fs_demote_cmpxchg");
         nir_def *fc = nir_load_frag_coord(&b);
         nir_def *x = nir_f2u32(&b, nir_channel(&b, fc, 0));
         nir_demote_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, x, 1u), 0u));
         b.shader->info.fs.uses_discard = true;
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_def *old = nir_global_atomic_swap(
            &b, 64, addr, nir_imm_int64(&b, 0), nir_u2u64(&b, x),
            .atomic_op = nir_atomic_op_cmpxchg);
         nir_store_global(&b, old, nir_iadd_imm(&b, addr, 64), .write_mask = 1,
                          .align_mul = 8);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name;
         nir_validate_shader(b.shader, "fs_demote_cmpxchg");
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_nir_lower_sample_mask(b.shader);

         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* -------------------------------------------------------------------------
 * 32-lane SIMT + adversarial concurrent-writer NIR interpreter for proving
 * exact per-lane linearizable return values, tear freedom, lock-slot
 * disjointness, and dynamic op counts of agx_nir_lower_global_atomic64().
 * ------------------------------------------------------------------------- */

constexpr uint64_t kSimRootBase = UINT64_C(0x100000000);
constexpr uint64_t kSimDataBase = UINT64_C(0x200000000);
constexpr uint64_t kSimLockBase = UINT64_C(0x400000000);
constexpr uint64_t kSimInAddrBase = UINT64_C(0x500000000);
constexpr uint64_t kSimInCmpBase = UINT64_C(0x510000000);
constexpr uint64_t kSimInRepBase = UINT64_C(0x520000000);
constexpr uint64_t kSimOutBase = UINT64_C(0x600000000);
constexpr size_t kSimDataSlots = 64;
constexpr unsigned kSimMaxLoopIters = 2048;

struct Sim64 {
   std::vector<std::array<uint64_t, 32>> defs;
   std::array<nir_block *, 32> last_block = {};
   std::array<uint32_t, kSimDataSlots * 2> data_w = {};
   std::vector<uint32_t> locks = std::vector<uint32_t>(AGX_GLOBAL_ATOMIC64_LOCKS, 0u);
   std::array<uint64_t, 32> in_addr = {};
   std::array<uint64_t, 32> in_cmp = {};
   std::array<uint64_t, 32> in_rep = {};
   std::array<uint64_t, 32> out_val = {};
   uint32_t out_written = 0;

   bool descending_wave = false;
   unsigned lock_cmpxchg_ops = 0;
   unsigned lock_xchg_ops = 0;
   unsigned data_store32_ops = 0;
   unsigned data_load32_ops = 0;
   unsigned lock_load32_ops = 0;
   unsigned acquire_fences = 0;
   unsigned release_fences = 0;

   /* Optional adversarial concurrent-writer hooks. */
   std::function<void(Sim64 &, uint32_t slot, unsigned lane)> on_lock_load;
   std::function<void(Sim64 &, uint32_t word_idx, unsigned lane)> on_data_load32;
   std::function<void(Sim64 &, uint32_t slot, unsigned lane)> on_lock_cmpxchg;

   void set_u64(size_t slot, uint64_t v)
   {
      ASSERT_LT(slot, kSimDataSlots);
      data_w[slot * 2] = (uint32_t)v;
      data_w[slot * 2 + 1] = (uint32_t)(v >> 32);
   }

   uint64_t get_u64(size_t slot) const
   {
      return (uint64_t)data_w[slot * 2] | ((uint64_t)data_w[slot * 2 + 1] << 32);
   }

   static uint32_t hash_slot(uint64_t addr)
   {
      const uint64_t addr64 = addr >> 3;
      const uint32_t lo = (uint32_t)addr64;
      const uint32_t hi = (uint32_t)(addr64 >> 32);
      const uint32_t h = (lo ^ hi) * 0x9e3779b1u;
      uint32_t slot = (h ^ (h >> 16)) & (AGX_GLOBAL_ATOMIC64_LOCKS - 1u);
      if (slot < 1024u)
         slot |= 1024u;
      return slot;
   }

   static uint64_t mask_bits(uint64_t v, unsigned bs)
   {
      if (bs == 1)
         return v & 1u;
      if (bs == 16)
         return v & 0xffffu;
      if (bs == 32)
         return v & 0xffffffffu;
      return v;
   }

   static uint32_t popcount32(uint32_t x)
   {
      return (uint32_t)__builtin_popcount(x);
   }

   uint64_t src_val(const nir_src &src, unsigned lane) const
   {
      return defs[src.ssa->index][lane];
   }

   uint32_t load_lock(uint32_t slot, unsigned lane)
   {
      EXPECT_GE(slot, 1024u) << "global seqlock collided with reserved shared overflow slot";
      EXPECT_LT(slot, AGX_GLOBAL_ATOMIC64_LOCKS);
      if (on_lock_load)
         on_lock_load(*this, slot, lane);
      lock_load32_ops++;
      return locks[slot];
   }

   void exec_block(nir_block *block, uint32_t active_mask, uint32_t *break_mask)
   {
      if (!active_mask)
         return;

      std::vector<nir_phi_instr *> phis;
      std::vector<std::array<uint64_t, 32>> phi_vals;
      nir_foreach_phi(phi, block) {
         phis.push_back(phi);
         std::array<uint64_t, 32> vals = {};
         for (unsigned l = 0; l < 32; ++l) {
            if (!(active_mask & (1u << l)))
               continue;
            nir_def *d = nullptr;
            nir_foreach_phi_src(ps, phi) {
               if (ps->pred == last_block[l]) {
                  d = ps->src.ssa;
                  break;
               }
            }
            ASSERT_NE(d, nullptr) << "missing phi pred for lane " << l;
            vals[l] = defs[d->index][l];
         }
         phi_vals.push_back(vals);
      }
      for (size_t i = 0; i < phis.size(); ++i) {
         for (unsigned l = 0; l < 32; ++l) {
            if (active_mask & (1u << l))
               defs[phis[i]->def.index][l] = phi_vals[i][l];
         }
      }

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
         case nir_instr_type_deref:
            break;

         case nir_instr_type_undef: {
            nir_undef_instr *u = nir_instr_as_undef(instr);
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  defs[u->def.index][l] = 0;
            break;
         }

         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            const uint64_t v =
               mask_bits(nir_const_value_as_uint(lc->value[0], lc->def.bit_size),
                         lc->def.bit_size);
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  defs[lc->def.index][l] = v;
            break;
         }

         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const unsigned bs = alu->def.bit_size;
            const unsigned s0_bs = nir_src_bit_size(alu->src[0].src);
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active_mask & (1u << l)))
                  continue;
               const uint64_t s0 = src_val(alu->src[0].src, l);
               const uint64_t s1 = nir_op_infos[alu->op].num_inputs > 1
                                      ? src_val(alu->src[1].src, l)
                                      : 0;
               const uint64_t s2 = nir_op_infos[alu->op].num_inputs > 2
                                      ? src_val(alu->src[2].src, l)
                                      : 0;
               uint64_t r = 0;
               switch (alu->op) {
               case nir_op_mov:
                  r = s0;
                  break;
               case nir_op_u2u16:
                  r = s0 & 0xffffu;
                  break;
               case nir_op_u2u32:
                  r = s0 & 0xffffffffu;
                  break;
               case nir_op_u2u64:
                  r = mask_bits(s0, s0_bs);
                  break;
               case nir_op_unpack_64_2x32_split_x:
                  r = s0 & 0xffffffffu;
                  break;
               case nir_op_unpack_64_2x32_split_y:
                  r = (s0 >> 32) & 0xffffffffu;
                  break;
               case nir_op_pack_64_2x32_split:
                  r = (s0 & 0xffffffffu) | ((s1 & 0xffffffffu) << 32);
                  break;
               case nir_op_iadd:
                  r = s0 + s1;
                  break;
               case nir_op_isub:
                  r = s0 - s1;
                  break;
               case nir_op_imul:
                  r = s0 * s1;
                  break;
               case nir_op_ineg:
                  r = (uint64_t)(-(int64_t)s0);
                  break;
               case nir_op_ishl:
                  r = s0 << (s1 & (bs - 1u));
                  break;
               case nir_op_ushr:
                  r = mask_bits(s0, bs) >> (s1 & (bs - 1u));
                  break;
               case nir_op_iand:
                  r = s0 & s1;
                  break;
               case nir_op_ior:
                  r = s0 | s1;
                  break;
               case nir_op_ixor:
                  r = s0 ^ s1;
                  break;
               case nir_op_inot:
                  r = ~s0;
                  break;
               case nir_op_ieq:
                  r = (mask_bits(s0, s0_bs) == mask_bits(s1, s0_bs)) ? 1u : 0u;
                  break;
               case nir_op_ine:
                  r = (mask_bits(s0, s0_bs) != mask_bits(s1, s0_bs)) ? 1u : 0u;
                  break;
               case nir_op_ult:
                  r = (mask_bits(s0, s0_bs) < mask_bits(s1, s0_bs)) ? 1u : 0u;
                  break;
               case nir_op_uge:
                  r = (mask_bits(s0, s0_bs) >= mask_bits(s1, s0_bs)) ? 1u : 0u;
                  break;
               case nir_op_ilt:
                  if (s0_bs == 64)
                     r = ((int64_t)s0 < (int64_t)s1) ? 1u : 0u;
                  else
                     r = ((int32_t)s0 < (int32_t)s1) ? 1u : 0u;
                  break;
               case nir_op_umin:
                  r = std::min(mask_bits(s0, bs), mask_bits(s1, bs));
                  break;
               case nir_op_umax:
                  r = std::max(mask_bits(s0, bs), mask_bits(s1, bs));
                  break;
               case nir_op_imin:
                  if (bs == 64)
                     r = (uint64_t)std::min((int64_t)s0, (int64_t)s1);
                  else
                     r = (uint32_t)std::min((int32_t)s0, (int32_t)s1);
                  break;
               case nir_op_imax:
                  if (bs == 64)
                     r = (uint64_t)std::max((int64_t)s0, (int64_t)s1);
                  else
                     r = (uint32_t)std::max((int32_t)s0, (int32_t)s1);
                  break;
               case nir_op_bcsel:
                  r = (s0 & 1u) ? s1 : s2;
                  break;
               default:
                  FAIL() << "unhandled ALU op: " << nir_op_infos[alu->op].name;
                  return;
               }
               defs[alu->def.index][l] = mask_bits(r, bs);
            }
            break;
         }

         case nir_instr_type_jump: {
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            ASSERT_EQ(jump->type, nir_jump_break);
            ASSERT_NE(break_mask, nullptr);
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  last_block[l] = block;
            *break_mask |= active_mask;
            return;
         }

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            auto for_each_lane = [&](auto fn) {
               for (unsigned step = 0; step < 32; ++step) {
                  const unsigned l = descending_wave ? (31u - step) : step;
                  if (active_mask & (1u << l))
                     fn(l);
               }
            };

            switch (intr->intrinsic) {
            case nir_intrinsic_load_local_invocation_index:
            case nir_intrinsic_load_subgroup_invocation:
               for_each_lane([&](unsigned l) { defs[intr->def.index][l] = l; });
               break;

            case nir_intrinsic_load_active_subgroup_invocation_agx:
               for_each_lane([&](unsigned l) {
                  defs[intr->def.index][l] = popcount32(active_mask & ((1u << l) - 1u));
               });
               break;

            case nir_intrinsic_load_root_agx:
               for_each_lane([&](unsigned l) { defs[intr->def.index][l] = kSimRootBase; });
               break;

            case nir_intrinsic_ballot: {
               uint32_t mask = 0;
               for (unsigned l = 0; l < 32; ++l) {
                  if ((active_mask & (1u << l)) && (src_val(intr->src[0], l) & 1u))
                     mask |= (1u << l);
               }
               for_each_lane([&](unsigned l) { defs[intr->def.index][l] = mask; });
               break;
            }

            case nir_intrinsic_reduce: {
               const nir_op rop = (nir_op)nir_intrinsic_reduction_op(intr);
               const unsigned bs = intr->def.bit_size;
               bool first = true;
               uint64_t acc = 0;
               for (unsigned l = 0; l < 32; ++l) {
                  if (!(active_mask & (1u << l)))
                     continue;
                  const uint64_t v = mask_bits(src_val(intr->src[0], l), bs);
                  if (first) {
                     acc = v;
                     first = false;
                  } else if (rop == nir_op_iadd) {
                     acc = mask_bits(acc + v, bs);
                  } else if (rop == nir_op_ior) {
                     acc |= v;
                  } else if (rop == nir_op_iand) {
                     acc &= v;
                  } else if (rop == nir_op_ixor) {
                     acc ^= v;
                  } else {
                     FAIL() << "unhandled reduce op " << rop;
                     return;
                  }
               }
               for_each_lane([&](unsigned l) { defs[intr->def.index][l] = acc; });
               break;
            }

            case nir_intrinsic_barrier: {
               const unsigned sem = nir_intrinsic_memory_semantics(intr);
               if ((sem & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE)) ==
                   (NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE))
                  acquire_fences++;
               if ((sem & (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)) ==
                   (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE))
                  release_fences++;
               break;
            }

            case nir_intrinsic_load_global: {
               const unsigned bs = intr->def.bit_size;
               for_each_lane([&](unsigned l) {
                  const uint64_t addr = src_val(intr->src[0], l);
                  if (addr == kSimRootBase + kLockRootOffset && bs == 64) {
                     defs[intr->def.index][l] = kSimLockBase;
                  } else if (addr >= kSimLockBase &&
                             addr < kSimLockBase + AGX_GLOBAL_ATOMIC64_LOCKS * 4u &&
                             bs == 32) {
                     const uint32_t slot = (uint32_t)((addr - kSimLockBase) >> 2);
                     defs[intr->def.index][l] = load_lock(slot, l);
                  } else if (addr >= kSimDataBase &&
                             addr < kSimDataBase + kSimDataSlots * 8u) {
                     const uint32_t w = (uint32_t)((addr - kSimDataBase) >> 2);
                     if (bs == 32) {
                        const uint32_t v = data_w[w];
                        data_load32_ops++;
                        defs[intr->def.index][l] = v;
                        if (on_data_load32)
                           on_data_load32(*this, w, l);
                     } else {
                        defs[intr->def.index][l] = get_u64(w >> 1);
                     }
                  } else if (addr >= kSimInAddrBase && addr < kSimInAddrBase + 32 * 8u &&
                             bs == 64) {
                     defs[intr->def.index][l] = in_addr[(addr - kSimInAddrBase) >> 3];
                  } else if (addr >= kSimInCmpBase && addr < kSimInCmpBase + 32 * 8u &&
                             bs == 64) {
                     defs[intr->def.index][l] = in_cmp[(addr - kSimInCmpBase) >> 3];
                  } else if (addr >= kSimInRepBase && addr < kSimInRepBase + 32 * 8u &&
                             bs == 64) {
                     defs[intr->def.index][l] = in_rep[(addr - kSimInRepBase) >> 3];
                  } else {
                     FAIL() << "unexpected load_global addr=0x" << std::hex << addr
                            << " bs=" << std::dec << bs;
                  }
               });
               break;
            }

            case nir_intrinsic_store_global: {
               const unsigned bs = nir_src_bit_size(intr->src[0]);
               for_each_lane([&](unsigned l) {
                  const uint64_t val = src_val(intr->src[0], l);
                  const uint64_t addr = src_val(intr->src[1], l);
                  if (addr >= kSimOutBase && addr < kSimOutBase + 32 * 8u && bs == 64) {
                     const size_t idx = (size_t)((addr - kSimOutBase) >> 3);
                     out_val[idx] = val;
                     out_written |= (1u << idx);
                  } else if (addr >= kSimDataBase &&
                             addr < kSimDataBase + kSimDataSlots * 8u &&
                             bs == 32) {
                     const uint32_t w = (uint32_t)((addr - kSimDataBase) >> 2);
                     data_w[w] = (uint32_t)val;
                     data_store32_ops++;
                  } else {
                     FAIL() << "unexpected store_global addr=0x" << std::hex << addr
                            << " bs=" << std::dec << bs;
                  }
               });
               break;
            }

            case nir_intrinsic_global_atomic_swap: {
               ASSERT_EQ(intr->def.bit_size, 32u);
               ASSERT_EQ(nir_intrinsic_atomic_op(intr), nir_atomic_op_cmpxchg);
               for_each_lane([&](unsigned l) {
                  const uint64_t addr = src_val(intr->src[0], l);
                  ASSERT_GE(addr, kSimLockBase);
                  ASSERT_LT(addr, kSimLockBase + AGX_GLOBAL_ATOMIC64_LOCKS * 4u);
                  const uint32_t slot = (uint32_t)((addr - kSimLockBase) >> 2);
                  EXPECT_GE(slot, 1024u);
                  if (on_lock_cmpxchg)
                     on_lock_cmpxchg(*this, slot, l);
                  const uint32_t cmp = (uint32_t)src_val(intr->src[1], l);
                  const uint32_t rep = (uint32_t)src_val(intr->src[2], l);
                  const uint32_t prev = locks[slot];
                  if (prev == cmp)
                     locks[slot] = rep;
                  defs[intr->def.index][l] = prev;
                  lock_cmpxchg_ops++;
               });
               break;
            }

            case nir_intrinsic_global_atomic: {
               ASSERT_EQ(intr->def.bit_size, 32u);
               ASSERT_EQ(nir_intrinsic_atomic_op(intr), nir_atomic_op_xchg);
               for_each_lane([&](unsigned l) {
                  const uint64_t addr = src_val(intr->src[0], l);
                  ASSERT_GE(addr, kSimLockBase);
                  ASSERT_LT(addr, kSimLockBase + AGX_GLOBAL_ATOMIC64_LOCKS * 4u);
                  const uint32_t slot = (uint32_t)((addr - kSimLockBase) >> 2);
                  EXPECT_GE(slot, 1024u);
                  const uint32_t val = (uint32_t)src_val(intr->src[1], l);
                  const uint32_t prev = locks[slot];
                  locks[slot] = val;
                  defs[intr->def.index][l] = prev;
                  lock_xchg_ops++;
               });
               break;
            }

            default:
               FAIL() << "unhandled intrinsic: "
                      << nir_intrinsic_infos[intr->intrinsic].name;
               return;
            }
            break;
         }

         default:
            FAIL() << "unhandled NIR instr type " << instr->type;
            return;
         }
      }

      for (unsigned l = 0; l < 32; ++l)
         if (active_mask & (1u << l))
            last_block[l] = block;
   }

   void exec_cf_list(struct exec_list *cf_list, uint32_t active_mask,
                     uint32_t *break_mask)
   {
      uint32_t cur_mask = active_mask;
      foreach_list_typed(nir_cf_node, node, node, cf_list) {
         if (!cur_mask)
            break;
         switch (node->type) {
         case nir_cf_node_block:
            exec_block(nir_cf_node_as_block(node), cur_mask, break_mask);
            break;

         case nir_cf_node_if: {
            nir_if *nif = nir_cf_node_as_if(node);
            uint32_t then_mask = 0;
            uint32_t else_mask = 0;
            for (unsigned l = 0; l < 32; ++l) {
               if (!(cur_mask & (1u << l)))
                  continue;
               if (src_val(nif->condition, l) & 1u)
                  then_mask |= (1u << l);
               else
                  else_mask |= (1u << l);
            }
            exec_cf_list(&nif->then_list, then_mask, break_mask);
            exec_cf_list(&nif->else_list, else_mask, break_mask);
            break;
         }

         case nir_cf_node_loop: {
            nir_loop *loop = nir_cf_node_as_loop(node);
            uint32_t loop_active = cur_mask;
            unsigned iters = 0;
            while (loop_active) {
               ASSERT_LT(iters, kSimMaxLoopIters) << "SIMT loop failed to terminate";
               uint32_t iter_break = 0;
               exec_cf_list(&loop->body, loop_active, &iter_break);
               loop_active &= ~iter_break;
               iters++;
            }
            break;
         }

         default:
            FAIL() << "unexpected CF node type " << node->type;
            return;
         }
         if (break_mask)
            cur_mask &= ~(*break_mask);
      }
   }

   void run(nir_shader *shader, uint32_t active_mask = ~0u)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_index_ssa_defs(impl);
      defs.assign(impl->ssa_alloc + 16, {});
      last_block.fill(nullptr);
      out_val.fill(0);
      out_written = 0;
      lock_cmpxchg_ops = 0;
      lock_xchg_ops = 0;
      data_store32_ops = 0;
      data_load32_ops = 0;
      lock_load32_ops = 0;
      acquire_fences = 0;
      release_fences = 0;

      exec_cf_list(&impl->body, active_mask, nullptr);
      ASSERT_EQ(out_written, active_mask);
   }
};

enum class SimOpKind {
   Cmpxchg,
   CmpxchgVolatile,
   AtomicLoad,
   AtomicIAdd,
};

nir_shader *
build_sim_shader(SimOpKind kind)
{
   nir_builder b = make_cs("sim_global_atomic64");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, idx, 3));
   nir_def *addr =
      nir_load_global(&b, 1, 64, nir_iadd(&b, nir_imm_int64(&b, kSimInAddrBase), off),
                      .align_mul = 8);
   nir_def *cmp =
      nir_load_global(&b, 1, 64, nir_iadd(&b, nir_imm_int64(&b, kSimInCmpBase), off),
                      .align_mul = 8);
   nir_def *rep =
      nir_load_global(&b, 1, 64, nir_iadd(&b, nir_imm_int64(&b, kSimInRepBase), off),
                      .align_mul = 8);

   nir_def *res = nullptr;
   switch (kind) {
   case SimOpKind::Cmpxchg:
      res = nir_global_atomic_swap(&b, 64, addr, cmp, rep,
                                   .access = ACCESS_COHERENT,
                                   .atomic_op = nir_atomic_op_cmpxchg);
      break;
   case SimOpKind::CmpxchgVolatile:
      res = nir_global_atomic_swap(
         &b, 64, addr, cmp, rep,
         .access = (enum gl_access_qualifier)(ACCESS_COHERENT | ACCESS_VOLATILE),
         .atomic_op = nir_atomic_op_cmpxchg);
      break;
   case SimOpKind::AtomicLoad:
      res = nir_load_global(
         &b, 1, 64, addr,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
         .align_mul = 8);
      break;
   case SimOpKind::AtomicIAdd:
      res = nir_global_atomic(&b, 64, addr, rep, .access = ACCESS_COHERENT,
                              .atomic_op = nir_atomic_op_iadd);
      break;
   }

   nir_store_global(&b, res, nir_iadd(&b, nir_imm_int64(&b, kSimOutBase), off),
                    .write_mask = 1, .align_mul = 8);
   EXPECT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "sim_global_atomic64");
   return b.shader;
}

TEST(GlobalAtomic64, SimtCmpxchgCoalescingExactPerLaneReturnValues)
{
   nir_shader *s = build_sim_shader(SimOpKind::Cmpxchg);

   /* Case A: col_pct=100% (share=32), SAME desired, empty slot (insert). */
   {
      Sim64 sim;
      const uint64_t key = UINT64_C(0xaaaabbbbccccdddd);
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = key;
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), key);
      EXPECT_EQ(sim.out_val[0], 0u);
      for (unsigned l = 1; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], key) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
      EXPECT_EQ(sim.data_store32_ops, 2u);
      EXPECT_EQ(sim.release_fences, 1u);
   }

   /* Case B: col_pct=100% (share=32), DIFFERENT desired values (rep_i != rep_0). */
   {
      Sim64 sim;
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x100000000) + l;
      }
      sim.run(s);
      const uint64_t winner_rep = sim.in_rep[0];
      EXPECT_EQ(sim.get_u64(0), winner_rep);
      EXPECT_EQ(sim.out_val[0], 0u);
      for (unsigned l = 1; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], winner_rep) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
   }

   /* Case C: col_pct=100% (share=32), occupied slot (warm) -> 0 spinlocks! */
   {
      Sim64 sim;
      const uint64_t existing = UINT64_C(0xdeadbeef12345678);
      sim.set_u64(0, existing);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x9000) + l;
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), existing);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], existing) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 0u);
      EXPECT_EQ(sim.lock_xchg_ops, 0u);
      EXPECT_EQ(sim.data_store32_ops, 0u);
      EXPECT_EQ(sim.release_fences, 0u);
      /* Single elected leader reads 2x32 payload once. */
      EXPECT_EQ(sim.data_load32_ops, 2u);
   }

   /* Case D: col_pct=50% (share=16 + 16 distinct), both orderings & modes. */
   for (bool warm : {false, true}) {
      for (bool shared_first : {true, false}) {
         Sim64 sim;
         for (size_t i = 0; i < 32; ++i)
            sim.set_u64(i, warm ? (UINT64_C(0x55000000) + i) : 0u);
         for (unsigned l = 0; l < 32; ++l) {
            const bool is_shared = shared_first ? (l < 16) : (l >= 16);
            const size_t slot = is_shared ? 0u : (shared_first ? (l - 15u) : (l + 1u));
            sim.in_addr[l] = kSimDataBase + slot * 8u;
            sim.in_cmp[l] = 0;
            sim.in_rep[l] = UINT64_C(0x700000000) + l;
         }
         sim.run(s);

         const unsigned leader = shared_first ? 0u : 16u;
         const uint64_t expected_slot0 =
            warm ? UINT64_C(0x55000000) : sim.in_rep[leader];
         EXPECT_EQ(sim.get_u64(0), expected_slot0);
         for (unsigned l = 0; l < 32; ++l) {
            const bool is_shared = shared_first ? (l < 16) : (l >= 16);
            const size_t slot = is_shared ? 0u : (shared_first ? (l - 15u) : (l + 1u));
            if (warm) {
               EXPECT_EQ(sim.out_val[l], UINT64_C(0x55000000) + slot) << "lane " << l;
            } else if (is_shared) {
               EXPECT_EQ(sim.out_val[l], l == leader ? 0u : sim.in_rep[leader])
                  << "lane " << l;
            } else {
               EXPECT_EQ(sim.out_val[l], 0u) << "lane " << l;
               EXPECT_EQ(sim.get_u64(slot), sim.in_rep[l]) << "slot " << slot;
            }
         }
         if (warm) {
            EXPECT_EQ(sim.lock_cmpxchg_ops, 0u);
            EXPECT_EQ(sim.lock_xchg_ops, 0u);
            EXPECT_EQ(sim.release_fences, 0u);
         } else if (shared_first) {
            /* 1 shared leader + 16 distinct lanes = 17 acquisitions total. */
            EXPECT_EQ(sim.lock_cmpxchg_ops, 17u);
            EXPECT_EQ(sim.lock_xchg_ops, 17u);
         }
      }
   }

   /* Case E: Multi-group peeling (4 groups of 8, and 10 groups of 3 + 2 > max 8). */
   {
      Sim64 sim;
      for (unsigned l = 0; l < 32; ++l) {
         const size_t g = l / 8;
         sim.in_addr[l] = kSimDataBase + g * 8u;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x2000) + l;
      }
      sim.run(s);
      EXPECT_EQ(sim.lock_cmpxchg_ops, 4u);
      EXPECT_EQ(sim.lock_xchg_ops, 4u);
      for (unsigned l = 0; l < 32; ++l) {
         const unsigned leader = (l / 8) * 8;
         EXPECT_EQ(sim.out_val[l], l == leader ? 0u : sim.in_rep[leader])
            << "lane " << l;
      }
   }
   {
      Sim64 sim;
      for (unsigned l = 0; l < 32; ++l) {
         const size_t g = l < 30 ? (l / 3) : (10 + (l - 30));
         sim.in_addr[l] = kSimDataBase + g * 8u;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x3000) + l;
      }
      sim.run(s);
      for (unsigned l = 0; l < 32; ++l) {
         const unsigned leader = l < 30 ? (l / 3) * 3 : l;
         EXPECT_EQ(sim.out_val[l], l == leader ? 0u : sim.in_rep[leader])
            << "lane " << l;
      }
      for (size_t g = 0; g < 10; ++g)
         EXPECT_EQ(sim.get_u64(g), UINT64_C(0x3000) + g * 3);
      EXPECT_EQ(sim.get_u64(10), UINT64_C(0x3000) + 30);
      EXPECT_EQ(sim.get_u64(11), UINT64_C(0x3000) + 31);
   }

   /* Case F: col_pct=0% (32 distinct addresses), insert and warm. */
   for (bool warm : {false, true}) {
      Sim64 sim;
      for (unsigned l = 0; l < 32; ++l) {
         sim.set_u64(l, warm ? (UINT64_C(0x88000000) + l) : 0u);
         sim.in_addr[l] = kSimDataBase + l * 8u;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x4000) + l;
      }
      sim.run(s);
      for (unsigned l = 0; l < 32; ++l) {
         EXPECT_EQ(sim.out_val[l], warm ? (UINT64_C(0x88000000) + l) : 0u);
         EXPECT_EQ(sim.get_u64(l),
                   warm ? (UINT64_C(0x88000000) + l) : (UINT64_C(0x4000) + l));
      }
      EXPECT_EQ(sim.lock_cmpxchg_ops, warm ? 0u : 32u);
      EXPECT_EQ(sim.lock_xchg_ops, warm ? 0u : 32u);
      EXPECT_EQ(sim.release_fences, warm ? 0u : 1u);
   }

   /* Case G: Same address, DIVERGENT cmp values (lanes 0..15: 0->100+l;
    * lanes 16..31: 100->200+l).
    * 1) Uncontended: group 2 completes lock-free via seqlock observing 0 != 100
    *    before group 1 enters the spinlock to write 100 (linearizable in both
    *    wave orders).
    * 2) Both groups forced into spinlock via brief external odd lock: ascending
    *    wave runs group 1 (0->100) then group 2 (100->216); descending wave
    *    runs group 2 (fails seeing 0) then group 1 (0->100). */
   for (bool desc : {false, true}) {
      Sim64 sim;
      sim.descending_wave = desc;
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = l < 16 ? 0u : 100u;
         sim.in_rep[l] = l < 16 ? (100u + l) : (200u + l);
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), 100u);
      EXPECT_EQ(sim.out_val[0], 0u);
      for (unsigned l = 1; l < 16; ++l)
         EXPECT_EQ(sim.out_val[l], 100u) << "lane " << l;
      for (unsigned l = 16; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], 0u) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
   }
   for (bool desc : {false, true}) {
      Sim64 sim;
      sim.descending_wave = desc;
      const uint32_t slot0 = Sim64::hash_slot(kSimDataBase);
      sim.set_u64(0, 0);
      sim.locks[slot0] = 0x11u; /* odd during seqlock so both leaders spin */
      unsigned lock_reads = 0;
      sim.on_lock_load = [&](Sim64 &st, uint32_t slot, unsigned /*lane*/) {
         if (slot == slot0 && ++lock_reads == 3)
            st.locks[slot0] = 0x12u; /* release right as spinlock TTAS starts */
      };
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = l < 16 ? 0u : 100u;
         sim.in_rep[l] = l < 16 ? (100u + l) : (200u + l);
      }
      sim.run(s);
      if (!desc) {
         EXPECT_EQ(sim.get_u64(0), 216u);
         EXPECT_EQ(sim.out_val[0], 0u);
         for (unsigned l = 1; l < 16; ++l)
            EXPECT_EQ(sim.out_val[l], 100u) << "lane " << l;
         EXPECT_EQ(sim.out_val[16], 100u);
         for (unsigned l = 17; l < 32; ++l)
            EXPECT_EQ(sim.out_val[l], 216u) << "lane " << l;
      } else {
         EXPECT_EQ(sim.get_u64(0), 100u);
         EXPECT_EQ(sim.out_val[0], 0u);
         for (unsigned l = 1; l < 16; ++l)
            EXPECT_EQ(sim.out_val[l], 100u) << "lane " << l;
         for (unsigned l = 16; l < 32; ++l)
            EXPECT_EQ(sim.out_val[l], 0u) << "lane " << l;
      }
   }

   /* Case H: Partial active subgroup mask (simulating divergent CF / FS). */
   {
      Sim64 sim;
      const uint32_t mask = 0x55aa33ccu;
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0xabc000) + l;
      }
      sim.run(s, mask);
      const unsigned leader = (unsigned)__builtin_ctz(mask);
      EXPECT_EQ(sim.get_u64(0), sim.in_rep[leader]);
      for (unsigned l = 0; l < 32; ++l) {
         if (!(mask & (1u << l)))
            continue;
         EXPECT_EQ(sim.out_val[l], l == leader ? 0u : sim.in_rep[leader])
            << "lane " << l;
      }
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
   }

   ralloc_free(s);
}

TEST(GlobalAtomic64, SimtCmpxchgNoOpCompareEqualsDesiredEdgeCases)
{
   nir_shader *s = build_sim_shader(SimOpKind::Cmpxchg);

   /* Case A: Leader has rep_0 == cmp (no-op CAS), followers have rep_i != cmp,
    * *addr == cmp. Followers MUST NOT be skipped! Lane 1 must win 42 -> 101. */
   {
      Sim64 sim;
      sim.set_u64(0, 42);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 42;
         sim.in_rep[l] = l == 0 ? 42u : (100u + l);
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), 101u);
      EXPECT_EQ(sim.out_val[0], 42u);
      EXPECT_EQ(sim.out_val[1], 42u);
      for (unsigned l = 2; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], 101u) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 2u);
      EXPECT_EQ(sim.lock_xchg_ops, 2u);
   }

   /* Case B: First 3 lanes are no-op CAS (rep == cmp), remaining 29 swap to
    * 100 + l. Round 1 retires leader lane 0 AND no-op followers lanes 1..2 in
    * 1 lock; round 2 lets lane 3 win 42 -> 103 and retires lanes 4..31 in 1
    * lock (2 locks total, strictly <= 2 outer rounds). */
   {
      Sim64 sim;
      sim.set_u64(0, 42);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 42;
         sim.in_rep[l] = l < 3 ? 42u : (100u + l);
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), 103u);
      for (unsigned l = 0; l <= 3; ++l)
         EXPECT_EQ(sim.out_val[l], 42u) << "lane " << l;
      for (unsigned l = 4; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], 103u) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 2u);
      EXPECT_EQ(sim.lock_xchg_ops, 2u);
   }

   /* Case C: All 32 lanes rep == cmp, *addr == cmp -> leader holds the lock
    * once (preserving lock-protected release ordering) and retires all 31
    * no-op followers on round 1 with exact return value 42. */
   {
      Sim64 sim;
      sim.set_u64(0, 42);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 42;
         sim.in_rep[l] = 42;
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), 42u);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], 42u) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
   }

   /* Case D: All 32 lanes rep == cmp, *addr == 99 != cmp -> coalesces lock-free
    * on iteration 1 because leader fails (old != cmp)! */
   {
      Sim64 sim;
      sim.set_u64(0, 99);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 42;
         sim.in_rep[l] = 42;
      }
      sim.run(s);
      EXPECT_EQ(sim.get_u64(0), 99u);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], 99u) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 0u);
      EXPECT_EQ(sim.lock_xchg_ops, 0u);
      EXPECT_EQ(sim.release_fences, 0u);
   }

   /* Case E: Mixed group 1 no-op CAS + group 2 normal CAS + distinct lane. */
   {
      Sim64 sim;
      sim.set_u64(0, 5);
      sim.set_u64(1, 7);
      sim.set_u64(2, 9);
      for (unsigned l = 0; l < 4; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 5;
         sim.in_rep[l] = l == 0 ? 5u : (10u + l);
      }
      for (unsigned l = 4; l < 8; ++l) {
         sim.in_addr[l] = kSimDataBase + 8u;
         sim.in_cmp[l] = 7;
         sim.in_rep[l] = 70u + l;
      }
      sim.in_addr[8] = kSimDataBase + 16u;
      sim.in_cmp[8] = 9;
      sim.in_rep[8] = 99u;

      sim.run(s, 0x1ffu);
      EXPECT_EQ(sim.get_u64(0), 11u);
      EXPECT_EQ(sim.get_u64(1), 74u);
      EXPECT_EQ(sim.get_u64(2), 99u);
      EXPECT_EQ(sim.out_val[0], 5u);
      EXPECT_EQ(sim.out_val[1], 5u);
      EXPECT_EQ(sim.out_val[2], 11u);
      EXPECT_EQ(sim.out_val[3], 11u);
      EXPECT_EQ(sim.out_val[4], 7u);
      EXPECT_EQ(sim.out_val[5], 74u);
      EXPECT_EQ(sim.out_val[6], 74u);
      EXPECT_EQ(sim.out_val[7], 74u);
      EXPECT_EQ(sim.out_val[8], 9u);
   }

   ralloc_free(s);

   /* Case F: ACCESS_VOLATILE cmpxchg conservative non-coalescing fallback. */
   nir_shader *sv = build_sim_shader(SimOpKind::CmpxchgVolatile);
   EXPECT_EQ(count_intr(sv, nir_intrinsic_reduce), 0u);
   {
      Sim64 sim;
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x5000) + l;
      }
      sim.run(sv);
      EXPECT_EQ(sim.get_u64(0), sim.in_rep[0]);
      EXPECT_EQ(sim.out_val[0], 0u);
      for (unsigned l = 1; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], sim.in_rep[0]) << "lane " << l;
      /* Failed lanes inside CS skip payload store + release fence! */
      EXPECT_EQ(sim.data_store32_ops, 2u);
      EXPECT_EQ(sim.release_fences, 1u);
   }
   ralloc_free(sv);
}

TEST(GlobalAtomic64, SimtAdversarialSeqlockConcurrencyAndBackoff)
{
   nir_shader *s_load = build_sim_shader(SimOpKind::AtomicLoad);
   nir_shader *s_cas = build_sim_shader(SimOpKind::Cmpxchg);
   nir_shader *s_add = build_sim_shader(SimOpKind::AtomicIAdd);
   const uint32_t slot0 = Sim64::hash_slot(kSimDataBase);

   /* Case A: atomic_load64 uncontended -> 0 spinlocks, 0 release fences. */
   {
      Sim64 sim;
      for (unsigned l = 0; l < 32; ++l) {
         const uint64_t v = UINT64_C(0x1122334455667700) + l;
         sim.set_u64(l, v);
         sim.in_addr[l] = kSimDataBase + l * 8u;
      }
      sim.run(s_load);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], UINT64_C(0x1122334455667700) + l);
      EXPECT_EQ(sim.lock_cmpxchg_ops, 0u);
      EXPECT_EQ(sim.lock_xchg_ops, 0u);
      EXPECT_EQ(sim.release_fences, 0u);
   }

   /* Case B: External writer holds odd lock during s1 and for 3 TTAS rounds ->
    * 1-shot seqlock fallback to spinlock, zero livelock, tear-free read. */
   {
      Sim64 sim;
      const uint64_t new_val = UINT64_C(0xcafebabedeadbeef);
      sim.set_u64(0, UINT64_C(0x0101010102020202));
      sim.locks[slot0] = 0x21u; /* odd: external writer holds lock */
      for (unsigned l = 0; l < 32; ++l)
         sim.in_addr[l] = kSimDataBase;

      unsigned loads_seen = 0;
      sim.on_lock_load = [&](Sim64 &st, uint32_t slot, unsigned /*lane*/) {
         if (slot != slot0)
            return;
         loads_seen++;
         /* After 3 full subgroup rounds of odd lock loads, external writer
          * publishes new_val and releases lock to next even sequence 0x22. */
         if (loads_seen == 96) {
            st.set_u64(0, new_val);
            st.locks[slot0] = 0x22u;
         }
      };
      sim.run(s_load);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], new_val) << "lane " << l;
      EXPECT_GE(sim.lock_cmpxchg_ops, 32u);
      EXPECT_EQ(sim.locks[slot0] & 1u, 0u);
   }

   /* Case C: Torn 64-bit read injection on atomic_load64 between lo and hi ->
    * reader observes torn (old_lo, new_hi), detects s1 != s2, rejects torn
    * snapshot, falls back to spinlock, and returns tear-free new_val. */
   {
      Sim64 sim;
      const uint64_t old_val = UINT64_C(0x1111111122222222);
      const uint64_t new_val = UINT64_C(0xaaaaaaaabbbbbbbb);
      sim.set_u64(0, old_val);
      sim.locks[slot0] = 0x10u; /* even */
      for (unsigned l = 0; l < 32; ++l)
         sim.in_addr[l] = kSimDataBase;

      bool torn_injected = false;
      sim.on_data_load32 = [&](Sim64 &st, uint32_t word_idx, unsigned lane) {
         if (!torn_injected && word_idx == 0 && lane == 31) {
            /* All 32 lanes just read old_lo (0x22222222); external writer now
             * completes a write of new_val and bumps seq 0x10 -> 0x12 before
             * lanes read hi and s2. */
            st.set_u64(0, new_val);
            st.locks[slot0] = 0x12u;
            torn_injected = true;
         }
      };
      sim.run(s_load);
      ASSERT_TRUE(torn_injected);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], new_val) << "lane " << l;
      EXPECT_GE(sim.lock_cmpxchg_ops, 32u);
   }

   /* Case D: Torn 64-bit read injection on cmpxchg where torn value != cmp,
    * while true new_val == cmp -> seqlock MUST reject false mismatch via
    * s1 != s2, fall through to spinlock, and SUCCEED swapping new_val -> rep! */
   {
      Sim64 sim;
      const uint64_t old_val = UINT64_C(0x1111111100000000);
      const uint64_t new_val = UINT64_C(0xaaaaaaaabbbbbbbb);
      const uint64_t rep_val = UINT64_C(0x9999999988888888);
      sim.set_u64(0, old_val);
      sim.locks[slot0] = 0x10u;
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = new_val;
         sim.in_rep[l] = rep_val + l;
      }

      bool torn_injected = false;
      sim.on_data_load32 = [&](Sim64 &st, uint32_t word_idx, unsigned lane) {
         if (!torn_injected && word_idx == 0 && lane == 0) {
            st.set_u64(0, new_val);
            st.locks[slot0] = 0x12u;
            torn_injected = true;
         }
      };
      sim.run(s_cas);
      ASSERT_TRUE(torn_injected);
      EXPECT_EQ(sim.get_u64(0), rep_val);
      EXPECT_EQ(sim.out_val[0], new_val);
      for (unsigned l = 1; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], rep_val) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 1u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
   }

   /* Case E: External writer mutates *addr between seqlock match and spinlock
    * acquire -> cmpxchg fails inside critical section with 0 payload stores
    * and 0 RELEASE | MAKE_AVAILABLE fences! */
   {
      Sim64 sim;
      const uint64_t raced_val = UINT64_C(0x5555555566666666);
      sim.set_u64(0, 0);
      sim.locks[slot0] = 0x40u;
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x7777) + l;
      }

      bool raced = false;
      sim.on_lock_cmpxchg = [&](Sim64 &st, uint32_t slot, unsigned lane) {
         if (!raced && slot == slot0 && lane == 0) {
            /* Protocol-compliant external writer updates payload and advances
             * lock sequence 0x40 -> 0x42 before lane 0's first cmpxchg. */
            st.set_u64(0, raced_val);
            st.locks[slot0] = 0x42u;
            raced = true;
         }
      };
      sim.run(s_cas);
      ASSERT_TRUE(raced);
      EXPECT_EQ(sim.get_u64(0), raced_val);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], raced_val) << "lane " << l;
      EXPECT_EQ(sim.lock_cmpxchg_ops, 2u);
      EXPECT_EQ(sim.lock_xchg_ops, 1u);
      EXPECT_EQ(sim.data_store32_ops, 0u);
      EXPECT_EQ(sim.release_fences, 0u);
      EXPECT_EQ(sim.locks[slot0], 0x44u);
   }

   /* Case F: 32-bit seqlock wrap-around 0xfffffffe -> 0xffffffff -> 0x00000000. */
   {
      Sim64 sim;
      sim.set_u64(0, 0);
      sim.locks[slot0] = 0xfffffffeu;
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_cmp[l] = 0;
         sim.in_rep[l] = UINT64_C(0x123456789abcdef0);
      }
      sim.run(s_cas);
      EXPECT_EQ(sim.get_u64(0), UINT64_C(0x123456789abcdef0));
      EXPECT_EQ(sim.locks[slot0], 0x00000000u);

      /* Lock-free atomic_load64 immediately succeeds after wrap to 0. */
      sim.run(s_load);
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sim.out_val[l], UINT64_C(0x123456789abcdef0));
      EXPECT_EQ(sim.lock_cmpxchg_ops, 0u);

      /* Subsequent writer advances 0x00000000 -> 0x00000002 cleanly. */
      for (unsigned l = 0; l < 32; ++l)
         sim.in_rep[l] = 1u;
      sim.run(s_add, 1u);
      EXPECT_EQ(sim.get_u64(0), UINT64_C(0x123456789abcdef1));
      EXPECT_EQ(sim.locks[slot0], 0x00000002u);
   }

   /* Case G: 32-way same-address atomic_iadd64 -> ZERO intra-subgroup backoff
    * fences (exactly 32 acquire fences = 1 per lane acquisition, down from
    * 32 + 1663 = 1695), exact sum and exact permutation of 0..31. */
   {
      Sim64 sim;
      sim.set_u64(0, 0);
      for (unsigned l = 0; l < 32; ++l) {
         sim.in_addr[l] = kSimDataBase;
         sim.in_rep[l] = 1u;
      }
      sim.run(s_add);
      EXPECT_EQ(sim.get_u64(0), 32u);
      EXPECT_EQ(sim.lock_xchg_ops, 32u);
      EXPECT_EQ(sim.release_fences, 32u);
      EXPECT_EQ(sim.acquire_fences, 32u);
      std::array<uint64_t, 32> sorted = sim.out_val;
      std::sort(sorted.begin(), sorted.end());
      for (unsigned l = 0; l < 32; ++l)
         EXPECT_EQ(sorted[l], l);
      EXPECT_EQ(sim.locks[slot0], 64u);
   }

   /* Case H: Lock-slot disjointness across 10,000 hashed addresses. */
   {
      unsigned remapped_from_reserved = 0;
      for (uint64_t i = 0; i < 10000; ++i) {
         const uint64_t addr = (i * UINT64_C(0x9e3779b97f4a7c15)) & ~UINT64_C(7);
         const uint64_t addr64 = addr >> 3;
         const uint32_t h =
            ((uint32_t)addr64 ^ (uint32_t)(addr64 >> 32)) * 0x9e3779b1u;
         const uint32_t raw_slot =
            (h ^ (h >> 16)) & (AGX_GLOBAL_ATOMIC64_LOCKS - 1u);
         if (raw_slot < 1024u)
            remapped_from_reserved++;
         const uint32_t slot = Sim64::hash_slot(addr);
         EXPECT_GE(slot, 1024u);
         EXPECT_LT(slot, AGX_GLOBAL_ATOMIC64_LOCKS);
      }
      EXPECT_GT(remapped_from_reserved, 0u);
   }

   ralloc_free(s_load);
   ralloc_free(s_cas);
   ralloc_free(s_add);
}

TEST(GlobalAtomic64, UniformAtomicLoadCmpNotFoldedByUniformSubgroup)
{
   /* 1. Verify nir_divergence_uniform_atomic_volatile_load_tears marks
    * writable ACCESS_ATOMIC and ACCESS_VOLATILE loads from uniform addresses
    * as divergent while leaving ACCESS_NON_WRITEABLE and ordinary writable
    * loads uniform. */
   {
      nir_builder b = make_cs("atomic_volatile_divergence");
      nir_def *uaddr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uoff = nir_imm_int(&b, 0);
      nir_def *usize = nir_imm_int(&b, 64);

      nir_def *g_atomic = nir_load_global(
         &b, 1, 32, uaddr,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
         .align_mul = 4);
      nir_def *g_volatile = nir_load_global(
         &b, 1, 32, uaddr,
         .access = (enum gl_access_qualifier)(ACCESS_VOLATILE | ACCESS_COHERENT),
         .align_mul = 4);
      nir_def *g_ro_atomic = nir_load_global(
         &b, 1, 32, uaddr,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_NON_WRITEABLE),
         .align_mul = 4);
      nir_def *g_plain_rw = nir_load_global(
         &b, 1, 32, uaddr, .access = ACCESS_COHERENT, .align_mul = 4);
      nir_def *gb_atomic = nir_load_global_bounded(
         &b, 1, 32, uaddr, uoff, usize,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
         .align_mul = 4);
      nir_def *sh_atomic = nir_load_shared(
         &b, 1, 32, uoff,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
         .align_mul = 4);
      nir_def *sh_plain = nir_load_shared(&b, 1, 32, uoff, .align_mul = 4);
      nir_def *agx_atomic = nir_load_agx(
         &b, 1, 32, uaddr, uoff,
         .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
         .base = 0, .format = PIPE_FORMAT_R32_UINT);

      nir_def *sum = nir_iadd(
         &b, nir_iadd(&b, nir_iadd(&b, g_atomic, g_volatile),
                      nir_iadd(&b, g_ro_atomic, g_plain_rw)),
         nir_iadd(&b, nir_iadd(&b, gb_atomic, sh_atomic),
                  nir_iadd(&b, sh_plain, agx_atomic)));
      nir_store_global(&b, sum, nir_iadd_imm(&b, uaddr, 64), .write_mask = 1,
                       .align_mul = 4);

      nir_divergence_analysis(b.shader);
      EXPECT_TRUE(g_atomic->divergent);
      EXPECT_TRUE(g_volatile->divergent);
      EXPECT_FALSE(g_ro_atomic->divergent);
      EXPECT_FALSE(g_plain_rw->divergent);
      EXPECT_TRUE(gb_atomic->divergent);
      EXPECT_TRUE(sh_atomic->divergent);
      EXPECT_FALSE(sh_plain->divergent);
      EXPECT_TRUE(agx_atomic->divergent);
      ralloc_free(b.shader);
   }

   /* 2. End-to-end regression check: cmp loaded via a uniform-address atomic
    * (32-bit or 64-bit) or volatile load feeds global_atomic_swap(cmpxchg) on
    * a uniform address. After agx_nir_lower_global_atomic64(), running
    * nir_divergence_analysis() + nir_opt_uniform_subgroup() must NOT fold away
    * broadcast_elected_u64(elect, cmp) (would let lanes that observed
    * different values from a concurrent writer erroneously coalesce). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = make_cs("uniform_atomic_cmp_coalesce");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *uaddr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucmp_addr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *cmp = nullptr;
      if (mode == 0) {
         /* 32-bit writable ACCESS_ATOMIC load from uniform address (stays a
          * load_global after atomic64 lowering). */
         nir_def *c32 = nir_load_global(
            &b, 1, 32, ucmp_addr,
            .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
            .align_mul = 4);
         cmp = nir_pack_64_2x32_split(&b, c32, c32);
      } else if (mode == 1) {
         /* 32-bit writable ACCESS_VOLATILE load from uniform address. */
         nir_def *c32 = nir_load_global(
            &b, 1, 32, ucmp_addr,
            .access = (enum gl_access_qualifier)(ACCESS_VOLATILE | ACCESS_COHERENT),
            .align_mul = 4);
         cmp = nir_pack_64_2x32_split(&b, c32, c32);
      } else {
         /* 64-bit writable ACCESS_ATOMIC load from uniform address (lowered by
          * the pass itself via volatile seqlock/spinlock loads). */
         cmp = nir_load_global(
            &b, 1, 64, ucmp_addr,
            .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
            .align_mul = 8);
      }
      nir_def *rep = nir_iadd_imm(&b, nir_u2u64(&b, idx), 1);
      nir_def *old = nir_global_atomic_swap(
         &b, 64, uaddr, cmp, rep, .access = ACCESS_COHERENT,
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_store_global(&b, old,
                       nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 16),
                                nir_u2u64(&b, nir_ishl_imm(&b, idx, 3))),
                       .write_mask = 1, .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << "mode=" << mode;
      nir_validate_shader(b.shader, "before uniform subgroup opt");

      /* 2 reduces for l_addr + 2 reduces for l_cmp + 2 reduces for fval = 6. */
      const unsigned reduces_before =
         count_intr(b.shader, nir_intrinsic_reduce);
      EXPECT_EQ(reduces_before, 6u) << "mode=" << mode;

      static const nir_lower_subgroups_options sub_opts = {
         .ballot_bit_size = 32,
         .ballot_components = 1,
      };
      nir_divergence_analysis(b.shader);
      nir_opt_uniform_subgroup(b.shader, &sub_opts);
      nir_validate_shader(b.shader, "after uniform subgroup opt");

      /* uaddr is a uniform preamble value so l_addr's 2 reduces may fold, but
       * BOTH l_cmp reduces (2) and BOTH fval reduces (2) MUST survive! */
      const unsigned reduces_after =
         count_intr(b.shader, nir_intrinsic_reduce);
      EXPECT_EQ(reduces_after, 4u) << "mode=" << mode;
      ralloc_free(b.shader);
   }
}

} // namespace
