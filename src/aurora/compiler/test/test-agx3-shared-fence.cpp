/* SPDX-License-Identifier: MIT */
/*
 * A shared-memory fence without workgroup execution scope must not become the
 * AGX3 workgroup rendezvous: memoryBarrierShared() in divergent control flow
 * otherwise counts arrivals the rest of the workgroup never makes. It takes
 * the threadgroup-memory fence instead. The cases compile compute shaders
 * through selection, scheduling and encoding and count barrier encodings in
 * the binary; the fence's fields are checked against the witnessed
 * barrier/fence pairs by the table decoder.
 */
#include <cstring>
#include <map>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_decode.h"
}

namespace {

struct counts {
   int threadgroup, execution, device_fence, threadgroup_fence;
   int texture, texture_fence, texture_fence_wait;
};

enum shape {
   /* if (i < 7) { shared[i] = i; fence; shared[64 + i] = 1; } */
   DIVERGENT_FENCE,
   /* shared[i] = i; barrier(); shared[64 + i] = shared[i ^ 1]; */
   WORKGROUP_BARRIER,
};

int
occurrences(const agx_shader_part &part, enum agx_isa_encoding encoding,
            enum agx3_barrier_scope scope, bool match_any_wait = true)
{
   struct agx3_encoded_scoped_barrier bar;
   if (!agx3_pack_scoped_barrier(encoding, scope, &bar) || !bar.length)
      return -1;
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   int n = 0;
   for (unsigned i = part.info.main_offset;
        i + bar.length <= part.info.main_offset + part.info.main_size; ++i) {
      if (match_any_wait && bar.length >= 6)
         n += agx3_scoped_barrier_matches_any_wait(encoding, &bar, code + i);
      else
         n += !memcmp(code + i, bar.bytes, bar.length);
   }
   return n;
}

counts
compile(enum agx_chip chip, enum agx_isa_encoding encoding, bool emit_agx3d,
        enum shape shape, mesa_scope execution, mesa_scope memory,
        nir_variable_mode modes,
        nir_memory_semantics semantics = NIR_MEMORY_ACQ_REL,
        bool with_image_ops = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared fence");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 512;

   nir_def *i = nir_load_local_invocation_index(&b);
   nir_def *offset = nir_ishl_imm(&b, i, 2);
   nir_if *nif = NULL;
   if (shape == DIVERGENT_FENCE)
      nif = nir_push_if(&b, nir_ult_imm(&b, i, 7));

   if (with_image_ops) {
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_global(&b, i, nir_iadd(&b, base, nir_u2u64(&b, offset)),
                       .align_mul = 4);
   }
   nir_store_shared(&b, i, offset, .align_mul = 4);
   nir_barrier(&b, .execution_scope = execution, .memory_scope = memory,
               .memory_semantics = semantics, .memory_modes = modes);
   nir_def *value =
      shape == DIVERGENT_FENCE
         ? nir_imm_int(&b, 1)
         : nir_load_shared(&b, 1, 32,
                           nir_ishl_imm(&b, nir_ixor(&b, i, nir_imm_int(&b, 1)),
                                        2),
                           .align_mul = 4);
   if (with_image_ops) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->texture_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_vec2(&b, i, nir_imm_int(&b, 0)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      value = nir_iadd(&b, value, nir_channel(&b, &tex->def, 0));
   }
   nir_store_shared(&b, value, nir_iadd_imm(&b, offset, 256), .align_mul = 4);

   if (nif)
      nir_pop_if(&b, nif);

   if (with_image_ops)
      agx_nir_lower_texture(b.shader);
   if (emit_agx3d)
      agx_preprocess_nir_m5_chip(b.shader, chip);
   else
      agx_preprocess_nir_native(b.shader, chip);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.reserved_preamble = 8;
   key.no_preamble = true;
   agx_shader_part part = {};
   counts c = {-1, -1, -1, -1, -1, -1, -1};
   if (agx_compile_shader_nir(b.shader, &key, &part) && part.binary) {
      c.threadgroup =
         occurrences(part, encoding, AGX3_BARRIER_SCOPE_THREADGROUP);
      c.execution = occurrences(part, encoding, AGX3_BARRIER_SCOPE_EXECUTION);
      c.device_fence =
         occurrences(part, encoding, AGX3_BARRIER_SCOPE_DEVICE_FENCE);
      c.threadgroup_fence =
         occurrences(part, encoding, AGX3_BARRIER_SCOPE_THREADGROUP_FENCE);
      c.texture = occurrences(part, encoding, AGX3_BARRIER_SCOPE_TEXTURE);
      /* On AGX3B, TEXTURE_FENCE and TEXTURE_FENCE_WAIT differ only in the
       * scoreboard wait bit (f16=0 vs f16=1), so match exact bytes rather
       * than masking wait bits off. */
      const bool exact_tex_fence = encoding == AGX_ISA_ENCODING_AGX3B;
      c.texture_fence =
         exact_tex_fence
            ? occurrences(part, encoding, AGX3_BARRIER_SCOPE_TEXTURE_FENCE,
                          false)
            : 0;
      c.texture_fence_wait = occurrences(
         part, encoding, AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT,
         !exact_tex_fence);
   }
   free(part.binary);
   ralloc_free(b.shader);
   return c;
}

const struct {
   enum agx_chip chip;
   enum agx_isa_encoding encoding;
   bool emit_agx3d;
} targets[] = {
   {AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
   {AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
   {AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
   {AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
};

/* The nonzero fields of one 6-byte barrier word. */
std::map<unsigned, uint64_t>
fields(enum agx_isa_encoding encoding, const uint8_t *bytes)
{
   const agx3_table *t =
      encoding == AGX_ISA_ENCODING_AGX3B ? &agx3b_table : &agx3c_table;
   uint64_t f[AGX3_MAX_FIELDS] = {0};
   std::map<unsigned, uint64_t> m;
   if (agx3_decode(t, bytes, 6, AGX3_MN_barrier, f) < 0)
      return m;
   for (unsigned i = 0; i < AGX3_MAX_FIELDS; ++i) {
      if (f[i])
         m[i] = f[i];
   }
   return m;
}

std::map<unsigned, uint64_t>
scope_fields(enum agx_isa_encoding encoding, enum agx3_barrier_scope scope,
             unsigned word = 0)
{
   struct agx3_encoded_scoped_barrier bar;
   if (!agx3_pack_scoped_barrier(encoding, scope, &bar) ||
       bar.length < 6 * (word + 1))
      return {};
   return fields(encoding, bar.bytes + 6 * word);
}

/* A barrier's memory-only fence: f29 (rendezvous) cleared, f40 set. */
std::map<unsigned, uint64_t>
as_fence(std::map<unsigned, uint64_t> m)
{
   m.erase(29);
   m[40] = 1;
   return m;
}

} /* namespace */

/* memoryBarrierShared(): no execution scope. At workgroup memory scope and
 * wider it is the threadgroup-memory fence, never a rendezvous; within a
 * subgroup it needs no instruction. */
TEST(AGX3SharedFence, MemoryOnlyFenceIsNoRendezvous)
{
   for (const auto &t : targets) {
      for (mesa_scope memory : {SCOPE_SUBGROUP, SCOPE_WORKGROUP,
                                SCOPE_QUEUE_FAMILY, SCOPE_DEVICE}) {
         SCOPED_TRACE(::testing::Message()
                      << "chip=" << t.chip << " memory=" << memory);
         const counts c = compile(t.chip, t.encoding, t.emit_agx3d,
                                  DIVERGENT_FENCE, SCOPE_NONE, memory,
                                  nir_var_mem_shared);
         EXPECT_EQ(c.threadgroup, 0);
         EXPECT_EQ(c.execution, 0);
         EXPECT_EQ(c.threadgroup_fence, memory == SCOPE_SUBGROUP ? 0 : 1);
      }
   }
}

/* memoryBarrier(): every mode, no execution scope. Each memory class takes
 * its memory-only fence and nothing takes the rendezvous. */
TEST(AGX3SharedFence, MemoryBarrierAllModesIsNoRendezvous)
{
   const nir_variable_mode all = (nir_variable_mode)(
      nir_var_mem_shared | nir_var_mem_global | nir_var_image);
   for (const auto &t : targets) {
      SCOPED_TRACE(::testing::Message() << "chip=" << t.chip);
      const counts c = compile(t.chip, t.encoding, t.emit_agx3d,
                               DIVERGENT_FENCE, SCOPE_NONE, SCOPE_DEVICE, all);
      EXPECT_EQ(c.threadgroup, 0);
      EXPECT_EQ(c.execution, 0);
      EXPECT_GE(c.device_fence, 1);
      EXPECT_EQ(c.threadgroup_fence, 1);
   }
}

/* barrier() keeps the workgroup rendezvous with its shared-memory class. */
TEST(AGX3SharedFence, WorkgroupBarrierKeepsRendezvous)
{
   for (const auto &t : targets) {
      SCOPED_TRACE(::testing::Message() << "chip=" << t.chip);
      const counts c = compile(t.chip, t.encoding, t.emit_agx3d,
                               WORKGROUP_BARRIER, SCOPE_WORKGROUP,
                               SCOPE_WORKGROUP, nir_var_mem_shared);
      EXPECT_EQ(c.threadgroup, 1);
      EXPECT_EQ(c.execution, 0);
      EXPECT_EQ(c.threadgroup_fence, 0);
   }
}

/* The witnessed fences are their barriers with f29 cleared and f40 set; the
 * threadgroup-memory fence is the threadgroup barrier under the same rule. */
TEST(AGX3SharedFence, FenceIsTheBarrierWithoutRendezvous)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(::testing::Message() << "encoding=" << enc);
      const auto device = scope_fields(enc, AGX3_BARRIER_SCOPE_DEVICE);
      const auto threadgroup =
         scope_fields(enc, AGX3_BARRIER_SCOPE_THREADGROUP);
      ASSERT_FALSE(device.empty());
      ASSERT_FALSE(threadgroup.empty());
      EXPECT_EQ(device.at(29), 1u);
      EXPECT_EQ(threadgroup.at(29), 1u);
      EXPECT_EQ(threadgroup.at(26), 1u);
      EXPECT_EQ(threadgroup.at(39), 1u);
      EXPECT_EQ(as_fence(device),
                scope_fields(enc, AGX3_BARRIER_SCOPE_DEVICE_FENCE));
      EXPECT_EQ(as_fence(threadgroup),
                scope_fields(enc, AGX3_BARRIER_SCOPE_THREADGROUP_FENCE));
   }

   /* AGX3C's threadgroup-scope texture fence, both words. */
   for (unsigned w = 0; w < 2; ++w) {
      EXPECT_EQ(as_fence(scope_fields(AGX_ISA_ENCODING_AGX3C,
                                      AGX3_BARRIER_SCOPE_TEXTURE, w)),
                scope_fields(AGX_ISA_ENCODING_AGX3C,
                             AGX3_BARRIER_SCOPE_TEXTURE_FENCE_THREADGROUP, w));
   }

   const struct {
      enum agx_isa_encoding encoding;
      uint8_t bytes[6];
   } rows[] = {
      {AGX_ISA_ENCODING_AGX3B, {0x07, 0x04, 0x54, 0x60, 0x0b, 0x00}},
      {AGX_ISA_ENCODING_AGX3C, {0x27, 0x13, 0x00, 0x06, 0x00, 0x00}},
   };
   for (const auto &r : rows) {
      struct agx3_encoded_scoped_barrier bar;
      ASSERT_TRUE(agx3_pack_scoped_barrier(
         r.encoding, AGX3_BARRIER_SCOPE_THREADGROUP_FENCE, &bar));
      ASSERT_EQ(bar.length, 6u);
      EXPECT_EQ(memcmp(bar.bytes, r.bytes, 6), 0) << r.encoding;
   }
}

/* nir_fence_mem_to_tex_agx may sit inside divergent control flow (e.g. bounds
 * checks or subgroup-divergent image atomics). On both AGX3B and AGX3C it must
 * emit the non-rendezvous (f29=0) DEVICE_FENCE + TEXTURE_FENCE_WAIT pair,
 * never the workgroup-rendezvous DEVICE or TEXTURE barriers. */
TEST(AGX3SharedFence, FenceMemToTexIsNoRendezvous)
{
   for (const auto &t : targets) {
      SCOPED_TRACE(::testing::Message() << "chip=" << t.chip);

      const auto dev_fence =
         scope_fields(t.encoding, AGX3_BARRIER_SCOPE_DEVICE_FENCE);
      ASSERT_FALSE(dev_fence.empty());
      EXPECT_EQ(dev_fence.count(29), 0u);
      for (unsigned w = 0; w < 2; ++w) {
         const auto tex_fence =
            scope_fields(t.encoding, AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT, w);
         ASSERT_FALSE(tex_fence.empty());
         EXPECT_EQ(tex_fence.count(29), 0u);
      }

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fence_mem_to_tex");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512;

      nir_def *i = nir_load_local_invocation_index(&b);
      nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, i, 32));
      nir_store_shared(&b, i, nir_ishl_imm(&b, i, 2), .align_mul = 4);
      nir_fence_mem_to_tex_agx(&b);
      nir_store_shared(&b, nir_imm_int(&b, 1),
                       nir_iadd_imm(&b, nir_ishl_imm(&b, i, 2), 256),
                       .align_mul = 4);
      nir_pop_if(&b, nif);

      if (t.emit_agx3d)
         agx_preprocess_nir_m5_chip(b.shader, t.chip);
      else
         agx_preprocess_nir_native(b.shader, t.chip);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);
      key.reserved_preamble = 8;
      key.no_preamble = true;
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      EXPECT_EQ(occurrences(part, t.encoding, AGX3_BARRIER_SCOPE_DEVICE), 0);
      EXPECT_EQ(occurrences(part, t.encoding, AGX3_BARRIER_SCOPE_TEXTURE), 0);
      EXPECT_EQ(occurrences(part, t.encoding, AGX3_BARRIER_SCOPE_DEVICE_FENCE),
                1);
      EXPECT_EQ(
         occurrences(part, t.encoding, AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT),
         1);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* A memory-only SSBO barrier (e.g. memoryBarrierBuffer() or Vulkan Memory Model
 * AcquireRelease on nir_var_mem_ssbo) in divergent control flow must emit
 * DEVICE_FENCE (f29=0) and never drop the fence or emit a rendezvous (f29=1). */
TEST(AGX3SharedFence, DivergentSsboFenceEmitsDeviceFenceNoRendezvous)
{
   for (const auto &t : targets) {
      SCOPED_TRACE(::testing::Message() << "chip=" << t.chip);
      const counts c = compile(t.chip, t.encoding, t.emit_agx3d,
                               DIVERGENT_FENCE, SCOPE_NONE,
                               SCOPE_QUEUE_FAMILY, nir_var_mem_ssbo);
      EXPECT_EQ(c.threadgroup, 0);
      EXPECT_EQ(c.execution, 0);
      EXPECT_EQ(c.threadgroup_fence, 0);
      EXPECT_EQ(c.device_fence, 1);
   }
}

/* A coherent spin-poll loop with memoryBarrierBuffer() under soft_fault=true on
 * G17P must keep its coherent lddev (f77=1) and non-rendezvous DEVICE_FENCE
 * (f29=0), with zero workgroup rendezvous barriers (f29=1). */
TEST(AGX3SharedFence, G17PCoherentSpinPollKeepsLddevF77AndDeviceFence)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17p_spin_poll");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, gid), 2));

   nir_push_if(&b, nir_ult_imm(&b, nir_load_local_invocation_index(&b), 32));
   {
      nir_loop *loop = nir_push_loop(&b);
      nir_def *v = nir_load_global(&b, 1, 32, addr, .access = ACCESS_COHERENT,
                                   .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_NONE,
                  .memory_scope = SCOPE_QUEUE_FAMILY,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_ssbo);
      nir_break_if(&b, nir_ine_imm(&b, v, 0));
      nir_pop_loop(&b, loop);
      nir_store_global(&b, nir_imm_int(&b, 1), nir_iadd_imm(&b, addr, 4096),
                       .access = ACCESS_COHERENT, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.soft_fault = true;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   EXPECT_EQ(occurrences(part, AGX_ISA_ENCODING_AGX3B,
                         AGX3_BARRIER_SCOPE_DEVICE),
             0);
   EXPECT_EQ(occurrences(part, AGX_ISA_ENCODING_AGX3B,
                         AGX3_BARRIER_SCOPE_THREADGROUP),
             0);
   EXPECT_EQ(occurrences(part, AGX_ISA_ENCODING_AGX3B,
                         AGX3_BARRIER_SCOPE_EXECUTION),
             0);
   EXPECT_GE(occurrences(part, AGX_ISA_ENCODING_AGX3B,
                         AGX3_BARRIER_SCOPE_DEVICE_FENCE),
             1);

   unsigned lddev_coherent = 0;
   const uint8_t *code = static_cast<const uint8_t *>(part.binary);
   for (size_t off = part.info.main_offset;
        off < part.info.main_offset + part.info.main_size;) {
      const signed n = agx3b_instr_length(
         code + off, part.info.main_offset + part.info.main_size - off, NULL);
      ASSERT_GT(n, 0);
      uint64_t f[AGX3_MAX_FIELDS] = {0};
      if (agx3_decode(&agx3b_table, code + off, (unsigned)n, AGX3_MN_lddev,
                      f) >= 0 &&
          f[77] == 1)
         lddev_coherent++;
      off += (size_t)n;
   }
   EXPECT_GE(lddev_coherent, 1u);

   free(part.binary);
   ralloc_free(b.shader);
}

/* A workgroup execution barrier with device or queue-family image memory scope
 * (e.g. DeviceMemoryBarrierWithGroupSync() in SPD) must follow the
 * threadgroup-local TEXTURE rendezvous (f39=1) with a device-scope texture
 * fence (f39=0). Workgroup-only memory scope stays TEXTURE only. */
TEST(AGX3SharedFence, DeviceImageRendezvousEmitsDeviceTextureFence)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned w = 0; w < 2; ++w) {
         const auto tex = scope_fields(enc, AGX3_BARRIER_SCOPE_TEXTURE, w);
         const auto tex_wait =
            scope_fields(enc, AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT, w);
         ASSERT_FALSE(tex.empty());
         ASSERT_FALSE(tex_wait.empty());
         EXPECT_EQ(tex.at(29), 1u);
         EXPECT_EQ(tex.at(39), 1u);
         EXPECT_EQ(tex_wait.count(29), 0u);
         EXPECT_EQ(tex_wait.count(39), 0u);
      }
   }

   for (const auto &t : targets) {
      SCOPED_TRACE(::testing::Message() << "chip=" << t.chip);

      for (mesa_scope memory : {SCOPE_QUEUE_FAMILY, SCOPE_DEVICE}) {
         const counts acq_rel =
            compile(t.chip, t.encoding, t.emit_agx3d, WORKGROUP_BARRIER,
                    SCOPE_WORKGROUP, memory, nir_var_image, NIR_MEMORY_ACQ_REL,
                    true);
         EXPECT_EQ(acq_rel.texture, 1);
         EXPECT_EQ(acq_rel.texture_fence_wait, 1);
         EXPECT_EQ(acq_rel.texture_fence, 0);

         const counts acq =
            compile(t.chip, t.encoding, t.emit_agx3d, WORKGROUP_BARRIER,
                    SCOPE_WORKGROUP, memory, nir_var_image, NIR_MEMORY_ACQUIRE,
                    true);
         EXPECT_EQ(acq.texture, 1);
         if (t.encoding == AGX_ISA_ENCODING_AGX3B) {
            EXPECT_EQ(acq.texture_fence, 1);
            EXPECT_EQ(acq.texture_fence_wait, 0);
         } else {
            EXPECT_EQ(acq.texture_fence, 0);
            EXPECT_EQ(acq.texture_fence_wait, 1);
         }
      }

      const counts wg =
         compile(t.chip, t.encoding, t.emit_agx3d, WORKGROUP_BARRIER,
                 SCOPE_WORKGROUP, SCOPE_WORKGROUP, nir_var_image,
                 NIR_MEMORY_ACQ_REL, true);
      EXPECT_EQ(wg.texture, 1);
      EXPECT_EQ(wg.texture_fence, 0);
      EXPECT_EQ(wg.texture_fence_wait, 0);
   }
}
