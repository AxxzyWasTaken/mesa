/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <vector>

#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

namespace {

struct decoded_op {
   enum agx3_mnemonic mn;
   uint64_t f14;
};

static std::vector<decoded_op>
decode_binary_ops(const struct agx_device_key *dev, const uint8_t *code,
                  size_t size)
{
   const bool is_agx3d = dev->emit_agx3d;
   const bool is_agx3c = dev->encoding == AGX_ISA_ENCODING_AGX3C && !is_agx3d;
   const agx3_table *table =
      is_agx3d ? &agx3d_table : (is_agx3c ? &agx3c_table : &agx3b_table);
   auto length_fn = is_agx3d ? agx3d_instr_length
                             : (is_agx3c ? agx3c_instr_length
                                         : agx3b_instr_length);

   static const enum agx3_mnemonic tracked[] = {
      AGX3_MN_pixwait, AGX3_MN_pixrel, AGX3_MN_depthf,
      AGX3_MN_lldcol,  AGX3_MN_lstcol,
   };

   std::vector<decoded_op> ops;
   for (size_t at = 0; at < size;) {
      int len = length_fn(code + at, size - at, nullptr);
      EXPECT_GT(len, 0) << "failed to measure instruction at byte " << at;
      if (len <= 0)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      for (enum agx3_mnemonic mn : tracked) {
         if (agx3_decode(table, code + at, len, mn, f) >= 0) {
            ops.push_back({mn, f[14]});
            break;
         }
      }
      at += (size_t)len;
   }
   return ops;
}

struct target_case {
   const char *name;
   enum agx_chip chip;
};

static const target_case agx3_targets[] = {
   {"AGX3B", AGX_CHIP_G17P},
   {"AGX3C", AGX_CHIP_G17G},
   {"AGX3D", AGX_CHIP_G18G},
};

static bool
compile_split_interlock_main(enum agx_chip chip, unsigned samples,
                             bool early_tests, bool export_z,
                             bool depth_before_interlock,
                             struct agx_shader_part *part,
                             struct agx_device_key *dev_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "split interlock main");

   nir_def *colour = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *z = nir_load_preamble(&b, 1, 32, .base = 12);

   if (depth_before_interlock) {
      for (unsigned s = 0; s < samples; ++s) {
         const unsigned smask = samples > 1 ? (1u << s) : 0xffu;
         nir_store_zs_agx(&b, nir_imm_intN_t(&b, smask, 16), z,
                          nir_undef(&b, 1, 16), .base = 1);
      }
   }

   nir_begin_invocation_interlock(&b);
   nir_def *prev = nir_load_global(&b, 4, 32, addr);
   nir_def *sum = nir_fadd(&b, colour, prev);
   nir_store_global(&b, sum, addr);
   nir_end_invocation_interlock(&b);

   nir_export_agx(&b, sum, .base = AGX_ABI_FOUT_COLOUR(0));
   if (export_z)
      nir_export_agx(&b, z, .base = AGX_ABI_FOUT_Z);

   b.shader->info.io_lowered = true;
   b.shader->info.writes_memory = true;
   b.shader->info.fs.early_fragment_tests = early_tests;
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   if (export_z || depth_before_interlock)
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_stop = true;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = samples;
   *dev_out = key.dev;

   *part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_standalone_epilog(enum agx_chip chip, unsigned samples,
                          uint8_t main_pixel_held, bool blend,
                          bool with_late_zs, unsigned num_rts,
                          struct agx_shader_part *part,
                          struct agx_device_key *dev_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "standalone interlock epilog");
   b.shader->info.internal = true;

   if (with_late_zs) {
      nir_def *z = nir_load_exported_agx(&b, 1, 32, .base = AGX_ABI_FOUT_Z);
      for (unsigned s = 0; s < samples; ++s) {
         const unsigned smask = samples > 1 ? (1u << s) : 0xffu;
         nir_store_zs_agx(&b, nir_imm_intN_t(&b, smask, 16), z,
                          nir_undef(&b, 1, 16), .base = 1);
      }
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   }

   nir_def *exported[4] = {};
   for (unsigned rt = 0; rt < num_rts; ++rt) {
      exported[rt] = nir_load_exported_agx(
         &b, 4, 32, .base = (int)AGX_ABI_FOUT_COLOUR(rt));
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   for (unsigned s = 0; s < samples; ++s) {
      const unsigned smask = samples > 1 ? (1u << s) : 0xffu;
      nir_def *sample_mask = nir_imm_intN_t(&b, smask, 16);
      for (unsigned rt = 0; rt < num_rts; ++rt) {
         nir_def *val = exported[rt];
         if (blend) {
            nir_def *dst = nir_load_local_pixel_agx(
               &b, 4, 32, sample_mask, .base = (int)(rt * 4),
               .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM,
               .target = rt);
            val = nir_fadd(&b, val, dst);
         }
         nir_store_local_pixel_agx(
            &b, val, sample_mask, nir_undef(&b, 2, 16), .base = (int)(rt * 4),
            .write_mask = 0xf,
            .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM, .target = rt);
      }
   }
   b.shader->info.io_lowered = true;
   agx_preprocess_nir(b.shader);
   if (samples > 1) {
      if (agx_chip_is_agx3d(chip))
         agx_nir_lower_g18_tile_samples(b.shader, samples);
      else
         agx_nir_lower_g17p_tile_samples(b.shader, samples);
   }

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.secondary = true;
   key.no_stop = false;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = samples;
   key.fs.main_pixel_held = main_pixel_held;
   if (num_rts > 1) {
      for (unsigned rt = 0; rt < num_rts; ++rt)
         BITSET_SET(key.g17p_tile_partitions, rt * 4);
   }
   *dev_out = key.dev;

   *part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, part);
   ralloc_free(b.shader);
   return ok;
}

} /* namespace */

/* Split interlock main shader:
 * - early tests -> pixwait 0x200 then pixwait 0xc, agx3_pixel_held == 0xc
 * - late-Z export -> pixwait 0x200 then pixwait 0xd, agx3_pixel_held == 0xd
 * - depth before interlock -> pixwait 0x200, pixwait 1, depthf, pixrel 1,
 *   then pixwait 0xc, agx3_pixel_held == 0xc (bit 0 cleared by signal_pix 1).
 */
TEST(Agx3InterlockEpilogPixwait, SplitMainHeldMaskAndClass1Ordering)
{
   for (const target_case &t : agx3_targets) {
      for (unsigned samples : {1u, 4u}) {
         SCOPED_TRACE(t.name);
         SCOPED_TRACE(samples);

         /* Case 1: early fragment tests -> main holds pair 0 alone (0xc). */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_split_interlock_main(t.chip, samples, true,
                                                     false, false, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_TRUE(part.info.agx3_colour_link.interlock);
            EXPECT_TRUE(part.info.agx3_colour_link.entry_emitted);
            EXPECT_TRUE(part.info.agx3_colour_link.interlock_wait_emitted);
            EXPECT_EQ(part.info.agx3_pixel_held & 0xd, 0xc);
            EXPECT_FALSE(part.info.writes_sample_mask);

            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            int entry_idx = -1, wait_c_idx = -1;
            for (int i = 0; i < (int)ops.size(); ++i) {
               if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0x200)
                  entry_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0xc)
                  wait_c_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait)
                  ADD_FAILURE() << "unexpected pixwait " << ops[i].f14;
            }
            EXPECT_GE(entry_idx, 0);
            EXPECT_GT(wait_c_idx, entry_idx);
            free(part.binary);
         }

         /* Case 2: late-Z export -> main atomically acquires 0xd (class 1 +
          * pair 0) so the epilog never acquires class 1 behind 0xc. */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_split_interlock_main(t.chip, samples, false,
                                                     true, false, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_TRUE(part.info.agx3_colour_link.interlock);
            EXPECT_TRUE(part.info.agx3_colour_link.entry_emitted);
            EXPECT_EQ(part.info.agx3_pixel_held & 0xd, 0xd);
            EXPECT_FALSE(part.info.writes_sample_mask);

            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            int entry_idx = -1, wait_d_idx = -1;
            for (int i = 0; i < (int)ops.size(); ++i) {
               if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0x200)
                  entry_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0xd)
                  wait_d_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait)
                  ADD_FAILURE() << "unexpected pixwait " << ops[i].f14;
            }
            EXPECT_GE(entry_idx, 0);
            EXPECT_GT(wait_d_idx, entry_idx);
            free(part.binary);
         }

         /* Case 3: Z/S already ran before interlock -> class 1 is released
          * before pixwait 0xc and agx3_pixel_held reports 0xc, not 0xd. */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_split_interlock_main(t.chip, samples, false,
                                                     false, true, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_TRUE(part.info.agx3_colour_link.interlock);
            EXPECT_FALSE(part.info.agx3_colour_link.interlock_wait_emitted);
            EXPECT_EQ(part.info.agx3_pixel_held & 0xd, 0xc);
            EXPECT_TRUE(part.info.writes_sample_mask);

            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            int entry_idx = -1, wait_1_idx = -1, depth_idx = -1;
            int rel_1_idx = -1, wait_c_idx = -1;
            for (int i = 0; i < (int)ops.size(); ++i) {
               if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0x200)
                  entry_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0x1)
                  wait_1_idx = i;
               else if (ops[i].mn == AGX3_MN_depthf)
                  depth_idx = i;
               else if (ops[i].mn == AGX3_MN_pixrel && ops[i].f14 == 0x1)
                  rel_1_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 == 0xc)
                  wait_c_idx = i;
               else if (ops[i].mn == AGX3_MN_pixwait)
                  ADD_FAILURE() << "unexpected pixwait " << ops[i].f14;
            }
            EXPECT_GE(entry_idx, 0);
            EXPECT_GT(wait_1_idx, entry_idx);
            EXPECT_GT(depth_idx, wait_1_idx);
            EXPECT_GT(rel_1_idx, depth_idx);
            EXPECT_GT(wait_c_idx, rel_1_idx);
            free(part.binary);
         }
      }
   }
}

/* Standalone epilogs behind an interlock main holding pair 0 (0xc) or
 * pair 0 + class 1 (0xd):
 * - never re-wait on pair 0 (0xc / 0x8 / 0x4)
 * - never re-wait on class 1 when main_pixel_held includes bit 0
 * - still acquire upper colour pairs (0x30 / 0xc0) for MRTs
 * - set interlock_class1_from_main iff class 1 from main was actually consumed.
 */
TEST(Agx3InterlockEpilogPixwait, StandaloneEpilogSkipsHeldPair0AndClass1)
{
   for (const target_case &t : agx3_targets) {
      for (unsigned samples : {1u, 4u}) {
         SCOPED_TRACE(t.name);
         SCOPED_TRACE(samples);

         /* RT0 opaque & blend with main_pixel_held = 0xc: zero pair-0 wait. */
         for (bool blend : {false, true}) {
            SCOPED_TRACE(blend);
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_standalone_epilog(t.chip, samples, 0xc, blend,
                                                  false, 1, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_FALSE(part.info.agx3_colour_link.interlock_class1_from_main);

            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            unsigned stores = 0, loads = 0, final_rels = 0;
            for (const auto &op : ops) {
               if (op.mn == AGX3_MN_pixwait && op.f14 != 0x200) {
                  EXPECT_EQ(op.f14 & 0xcu, 0u)
                     << "duplicate pair-0 pixwait " << op.f14;
                  EXPECT_EQ(op.f14 & 0x1u, 0u)
                     << "unexpected class-1 pixwait " << op.f14;
               } else if (op.mn == AGX3_MN_lstcol) {
                  stores++;
               } else if (op.mn == AGX3_MN_lldcol) {
                  loads++;
               } else if (op.mn == AGX3_MN_pixrel && (op.f14 & 0x200u)) {
                  final_rels++;
               }
            }
            EXPECT_GT(stores, 0u);
            if (blend) {
               EXPECT_GT(loads, 0u);
            }
            EXPECT_EQ(final_rels, 1u);
            free(part.binary);
         }

         /* RT0 + late-Z with main_pixel_held = 0xd: skips both class 1 and
          * pair 0 waits, emits depthf + pixrel 1, sets class1_from_main. */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_standalone_epilog(t.chip, samples, 0xd, false,
                                                  true, 1, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_TRUE(part.info.agx3_colour_link.interlock_class1_from_main);

            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            int depth_idx = -1, rel1_idx = -1, store_idx = -1, final_rel = -1;
            for (int i = 0; i < (int)ops.size(); ++i) {
               if (ops[i].mn == AGX3_MN_pixwait && ops[i].f14 != 0x200) {
                  ADD_FAILURE() << "unexpected pixwait " << ops[i].f14
                                << " when main holds 0xd";
               } else if (ops[i].mn == AGX3_MN_depthf) {
                  depth_idx = i;
               } else if (ops[i].mn == AGX3_MN_pixrel && ops[i].f14 == 0x1) {
                  rel1_idx = i;
               } else if (ops[i].mn == AGX3_MN_lstcol && store_idx < 0) {
                  store_idx = i;
               } else if (ops[i].mn == AGX3_MN_pixrel &&
                          (ops[i].f14 & 0x200u)) {
                  final_rel = i;
               }
            }
            EXPECT_GE(depth_idx, 0);
            EXPECT_GT(rel1_idx, depth_idx);
            EXPECT_GT(store_idx, rel1_idx);
            EXPECT_GT(final_rel, store_idx);
            free(part.binary);
         }

         /* RT0 WITHOUT Z/S with main_pixel_held = 0xd: class 1 was not
          * consumed so interlock_class1_from_main stays false. */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_standalone_epilog(t.chip, samples, 0xd, false,
                                                  false, 1, &part, &dev))
               << agx_last_compile_refusal();
            EXPECT_FALSE(part.info.agx3_colour_link.interlock_class1_from_main);
            free(part.binary);
         }

         /* 3-RT (pairs 0, 1, 2) with main_pixel_held = 0xc: pair 0 is never
          * re-waited, while pairs 1 and 2 (0x30 and 0xc0) are still acquired. */
         {
            struct agx_shader_part part;
            struct agx_device_key dev;
            ASSERT_TRUE(compile_standalone_epilog(t.chip, samples, 0xc, false,
                                                  false, 3, &part, &dev))
               << agx_last_compile_refusal();
            auto ops = decode_binary_ops(&dev, (const uint8_t *)part.binary,
                                         part.info.binary_size);
            uint64_t waited = 0;
            for (const auto &op : ops) {
               if (op.mn == AGX3_MN_pixwait && op.f14 != 0x200) {
                  EXPECT_EQ(op.f14 & 0xcu, 0u)
                     << "duplicate pair-0 wait in 3-RT epilog: " << op.f14;
                  waited |= op.f14;
               }
            }
            EXPECT_EQ(waited & 0xf0u, 0xf0u);
            free(part.binary);
         }
      }
   }
}

enum ray_place {
   RAY_NONE,
   RAY_FIRST,
   RAY_IN_BRANCH,
   RAY_LAST,
};

/* A fragment for the M5 with at most one ray query. A main part exports its
 * colours and depth; a complete program accesses the tile by itself. */
static bool
compile_m5_ray_fragment(enum ray_place place, bool interlock, bool complete,
                        unsigned samples, unsigned num_rts, bool blend,
                        bool export_z, struct agx_shader_part *part,
                        struct agx_device_key *dev_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "ray fragment");

   nir_def *colour = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *z = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *id = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));

   auto trace = [&]() {
      nir_enter_query_agx(&b);
      nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                            nir_imm_int64(&b, 0x200),
                            nir_imm_int(&b, 0x10000000), nir_imm_int(&b, 0),
                            id);
      nir_continue_ray_agx(&b, id);
   };

   if (place == RAY_FIRST) {
      trace();
   } else if (place == RAY_IN_BRANCH) {
      nir_push_if(&b, nir_ult_imm(&b, id, 100));
      trace();
      nir_pop_if(&b, NULL);
   }
   if (interlock) {
      nir_begin_invocation_interlock(&b);
      colour = nir_fadd(&b, colour, nir_load_global(&b, 4, 32, addr));
      nir_store_global(&b, colour, addr);
      nir_end_invocation_interlock(&b);
      b.shader->info.writes_memory = true;
   }
   if (place == RAY_LAST)
      trace();

   if (num_rts == 0) {
      /* Without a target the fragment is there for its memory writes, and the
       * driver has its last part close the pixel. */
      nir_store_global(&b, id, addr);
      b.shader->info.writes_memory = true;
      b.shader->info.fs.uses_fbfetch_output = true;
   }

   for (unsigned rt = 0; rt < num_rts; ++rt)
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   if (export_z)
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   for (unsigned rt = 0; rt < num_rts && !complete; ++rt)
      nir_export_agx(&b, colour, .base = (int)AGX_ABI_FOUT_COLOUR(rt));
   if (export_z && !complete)
      nir_export_agx(&b, z, .base = AGX_ABI_FOUT_Z);
   for (unsigned s = 0; s < samples && complete; ++s) {
      nir_def *mask = nir_imm_intN_t(&b, samples > 1 ? (1u << s) : 0xffu, 16);
      if (export_z)
         nir_store_zs_agx(&b, mask, z, nir_undef(&b, 1, 16), .base = 1);
      for (unsigned rt = 0; rt < num_rts; ++rt) {
         nir_def *val = colour;
         if (blend) {
            val = nir_fadd(&b, val,
                           nir_load_local_pixel_agx(
                              &b, 4, 32, mask, .base = (int)(rt * 4),
                              .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM,
                              .target = rt));
         }
         nir_store_local_pixel_agx(
            &b, val, mask, nir_undef(&b, 2, 16), .base = (int)(rt * 4),
            .write_mask = 0xf,
            .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM, .target = rt);
      }
   }
   b.shader->info.io_lowered = true;
   agx_preprocess_nir(b.shader);
   if (complete && samples > 1)
      agx_nir_lower_g17p_tile_samples(b.shader, samples);

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
   key.no_stop = !complete;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = samples;
   *dev_out = key.dev;

   *part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, part);
   ralloc_free(b.shader);
   return ok;
}

/* The M5 traces rays without a class of the pixel, so a ray query changes no
 * pixel wait, tile access or release of its program: not before or after an
 * interlock, not when only some lanes trace, and not with a depth write, whose
 * class must not follow a colour class. The epilog needs no word of it. */
TEST(Agx3InterlockEpilogPixwait, M5RayQueryKeepsPixelProtocol)
{
   unsigned mains = 0, programs = 0;
   for (bool complete : {false, true}) {
      for (bool interlock : {false, true}) {
         for (bool export_z : {false, true}) {
            for (bool blend : {false, true}) {
               for (unsigned samples : {1u, 4u}) {
                  for (unsigned rts : {0u, 1u, 3u}) {
                     /* Blending is the epilog's work. Complete programs of
                      * the other shapes lose their entry and final release
                      * behind any larger prefix, and the driver keeps those
                      * in parts (hk_g17p_mono_part_refusal()). */
                     if (complete ? rts > 1 || (samples > 1 && !export_z)
                                  : blend)
                        continue;
                     SCOPED_TRACE(::testing::Message()
                                  << (complete ? "program, " : "main, ")
                                  << samples << " samples, " << rts
                                  << " targets" << (blend ? ", blend" : "")
                                  << (interlock ? ", interlock" : "")
                                  << (export_z ? ", depth" : ""));
                     struct agx_shader_part plain;
                     struct agx_device_key dev;
                     /* What the compiler refuses without rays says nothing
                      * about them. */
                     if (!compile_m5_ray_fragment(RAY_NONE, interlock, complete,
                                                  samples, rts, blend, export_z,
                                                  &plain, &dev))
                        continue;
                     const auto want = decode_binary_ops(
                        &dev, (const uint8_t *)plain.binary,
                        plain.info.binary_size);
                     (complete ? programs : mains)++;

                     for (enum ray_place place :
                          {RAY_FIRST, RAY_IN_BRANCH, RAY_LAST}) {
                        SCOPED_TRACE((int)place);
                        struct agx_shader_part part;
                        ASSERT_TRUE(compile_m5_ray_fragment(
                           place, interlock, complete, samples, rts, blend,
                           export_z, &part, &dev))
                           << agx_last_compile_refusal();
                        const auto &link = part.info.agx3_colour_link;
                        const auto &ref = plain.info.agx3_colour_link;
                        EXPECT_TRUE(part.info.uses_ray_traversal);
                        EXPECT_FALSE(link.rt_query_write_acquired);
                        EXPECT_EQ(link.interlock_wait_emitted,
                                  ref.interlock_wait_emitted);
                        EXPECT_EQ(part.info.agx3_pixel_held,
                                  plain.info.agx3_pixel_held);

                        const auto got = decode_binary_ops(
                           &dev, (const uint8_t *)part.binary,
                           part.info.binary_size);
                        EXPECT_EQ(got.size(), want.size());
                        for (unsigned i = 0;
                             i < MIN2(got.size(), want.size()); ++i) {
                           EXPECT_EQ(got[i].mn, want[i].mn) << i;
                           EXPECT_EQ(got[i].f14, want[i].f14) << i;
                        }
                        free(part.binary);
                     }
                     free(plain.binary);
                  }
               }
            }
         }
      }
   }
   EXPECT_GE(mains, 12u);
   EXPECT_GE(programs, 4u);
}
