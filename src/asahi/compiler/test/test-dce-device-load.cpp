/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx3_mem_core.h"
#include "agx_compile.h"
}

static agx_builder *
make_agx3c_cs_builder(void *mem, agx_shader_key *key, agx_shader_info *info)
{
   agx_builder *b = agx_test_builder(mem);
   memset(key, 0, sizeof(*key));
   memset(info, 0, sizeof(*info));
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key->dev.chip = AGX_CHIP_G17S;
   b->shader->key = key;
   b->shader->out = info;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   return b;
}

TEST(DceDeviceLoad, NarrowsTrailingDeadChannelsAndEncodes)
{
   const struct {
      enum agx_format fmt;
      enum agx_size sz;
      enum agx3_mem_width w;
      unsigned orig_n;
      unsigned live_mask; /* bitmask of live split dests */
      unsigned exp_n;
      unsigned exp_mask;
   } cases[] = {
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x7, 3, 0x7},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x3, 2, 0x3},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x1, 1, 0x1},
      /* Internal dead channel (.y) + dead trailing (.w) -> contiguous xyz. */
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x5, 3, 0x7},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 3, 0x3, 2, 0x3},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 4, 0x7, 3, 0x7},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 4, 0x1, 1, 0x1},
   };

   for (const auto &tc : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, tc.sz, tc.orig_n);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            tc.fmt, BITFIELD_MASK(tc.orig_n), 2, false);
      agx_instr *sp = agx_split(b, tc.orig_n, vec);
      for (unsigned i = 0; i < tc.orig_n; ++i) {
         sp->dest[i] = agx_temp(ctx, tc.sz);
         if (tc.live_mask & (1u << i))
            agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);

      EXPECT_EQ(ld->mask, tc.exp_mask);
      EXPECT_EQ(agx_channels(ld->dest[0]), tc.exp_n);
      EXPECT_EQ(sp->nr_dests, tc.exp_n);
      EXPECT_EQ(agx_channels(sp->src[0]), tc.exp_n);
      agx_validate(ctx, "dce narrow device_load");

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);

      /* Verify resulting mask is natively encodable on AGX3B and AGX3C. */
      struct agx3_mem_desc desc = {};
      desc.data = ld->dest[0].value;
      desc.width = tc.w;
      desc.mask = ld->mask;
      desc.shift = ld->shift + tc.w;
      desc.base_is_uniform = true;
      desc.base = 0;
      desc.idx_kind = AGX3_MEM_IDX_IMM;
      desc.byte_off = 0;
      desc.slot = 1;
      uint8_t out[AGX3_MEM_MAX_LENGTH];
      uint8_t len = 0;
      EXPECT_TRUE(agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &desc, out, &len));
      EXPECT_TRUE(agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &desc, out, &len));

      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, NegativeCasesRemainUntouched)
{
   /* 1. All channels live -> stays xyzw. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
         agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(agx_channels(ld->dest[0]), 4u);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 2. Coherent load -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, true);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 3. Non-contiguous input mask (0x5) -> never touched. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0x5, 0, false);
      agx_instr *sp = agx_split(b, 2, vec);
      sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
      sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0x5u);
      EXPECT_EQ(sp->nr_dests, 2u);
      ralloc_free(mem);
   }

   /* 4. Non-split second use of vector -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);
      agx_unit_test(b, vec);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 5. Partial == false -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, false);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }
}
