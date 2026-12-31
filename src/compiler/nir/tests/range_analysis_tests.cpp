/*
 * Copyright © 2021 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#include "nir_test.h"
#include "nir_range_analysis.h"

class ssa_def_bits_used_test : public nir_test {
protected:
   ssa_def_bits_used_test()
      : nir_test::nir_test("nir_def_bits_used_test")
   {
   }

   nir_alu_instr *build_alu_instr(nir_op op, nir_def *, nir_def *);
};

class unsigned_upper_bound_test : public nir_test {
protected:
   unsigned_upper_bound_test()
      : nir_test::nir_test("nir_unsigned_upper_bound_test")
   {
   }
};

static bool
is_used_once(const nir_def *def)
{
   return list_is_singular(&def->uses);
}

nir_alu_instr *
ssa_def_bits_used_test::build_alu_instr(nir_op op,
                                        nir_def *src0, nir_def *src1)
{
   nir_def *def = nir_build_alu(b, op, src0, src1, NULL, NULL);

   if (def == NULL)
      return NULL;

   nir_alu_instr *alu = nir_def_as_alu(def);

   if (alu == NULL)
      return NULL;

   alu->def.num_components = 1;

   return alu;
}

TEST_F(ssa_def_bits_used_test, iand_with_const_vector)
{
   static const unsigned src0_imm[4] = { 255u << 24, 255u << 16, 255u << 8, 255u };

   nir_def *src0 = nir_imm_ivec4(b,
                                     src0_imm[0], src0_imm[1],
                                     src0_imm[2], src0_imm[3]);
   nir_def *src1 = nir_imm_int(b, 0xffffffff);

   nir_alu_instr *alu = build_alu_instr(nir_op_iand, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 0; i < 4; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[0].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[1].src.ssa, 0));

      /* The answer should be the value swizzled from src0. */
      EXPECT_EQ(src0_imm[i], bits_used);
   }
}

TEST_F(ssa_def_bits_used_test, ior_with_const_vector)
{
   static const unsigned src0_imm[4] = { 255u << 24, 255u << 16, 255u << 8, 255u };

   nir_def *src0 = nir_imm_ivec4(b,
                                     src0_imm[0], src0_imm[1],
                                     src0_imm[2], src0_imm[3]);
   nir_def *src1 = nir_imm_int(b, 0xffffffff);

   nir_alu_instr *alu = build_alu_instr(nir_op_ior, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 0; i < 4; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[0].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[1].src.ssa, 0));

      /* The answer should be the value swizzled from ~src0. */
      EXPECT_EQ(~src0_imm[i], bits_used);
   }
}

TEST_F(ssa_def_bits_used_test, extract_i16_with_const_index)
{
   nir_def *src0 = nir_imm_int(b, 0xffffffff);

   static const unsigned src1_imm[4] = { 9, 1, 0, 9 };

   nir_def *src1 = nir_imm_ivec4(b,
                                     src1_imm[0],
                                     src1_imm[1],
                                     src1_imm[2],
                                     src1_imm[3]);

   nir_alu_instr *alu = build_alu_instr(nir_op_extract_i16, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 1; i < 3; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[1].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[0].src.ssa, 0));

      EXPECT_EQ(0xffffu << (16 * src1_imm[i]), bits_used);
   }
}

TEST_F(ssa_def_bits_used_test, extract_u16_with_const_index)
{
   nir_def *src0 = nir_imm_int(b, 0xffffffff);

   static const unsigned src1_imm[4] = { 9, 1, 0, 9 };

   nir_def *src1 = nir_imm_ivec4(b,
                                     src1_imm[0],
                                     src1_imm[1],
                                     src1_imm[2],
                                     src1_imm[3]);

   nir_alu_instr *alu = build_alu_instr(nir_op_extract_u16, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 1; i < 3; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[1].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[0].src.ssa, 0));

      EXPECT_EQ(0xffffu << (16 * src1_imm[i]), bits_used);
   }
}

TEST_F(ssa_def_bits_used_test, extract_i8_with_const_index)
{
   nir_def *src0 = nir_imm_int(b, 0xffffffff);

   static const unsigned src1_imm[4] = { 3, 2, 1, 0 };

   nir_def *src1 = nir_imm_ivec4(b,
                                     src1_imm[0],
                                     src1_imm[1],
                                     src1_imm[2],
                                     src1_imm[3]);

   nir_alu_instr *alu = build_alu_instr(nir_op_extract_i8, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 0; i < 4; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[1].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[0].src.ssa, 0));

      EXPECT_EQ(0xffu << (8 * src1_imm[i]), bits_used);
   }
}

TEST_F(ssa_def_bits_used_test, extract_u8_with_const_index)
{
   nir_def *src0 = nir_imm_int(b, 0xffffffff);

   static const unsigned src1_imm[4] = { 3, 2, 1, 0 };

   nir_def *src1 = nir_imm_ivec4(b,
                                     src1_imm[0],
                                     src1_imm[1],
                                     src1_imm[2],
                                     src1_imm[3]);

   nir_alu_instr *alu = build_alu_instr(nir_op_extract_u8, src0, src1);
   nir_store_global(b, &alu->def, nir_undef(b, 1, 64));

   ASSERT_NE((void *) 0, alu);

   for (unsigned i = 0; i < 4; i++) {
      /* If the test is changed, and somehow src1 is used multiple times,
       * nir_def_bits_used will accumulate *all* the uses (as it should).
       * This isn't what we're trying to test here.
       */
      ASSERT_TRUE(is_used_once(src1));

      alu->src[1].swizzle[0] = i;

      const uint64_t bits_used = nir_def_bits_used(nir_get_scalar(alu->src[0].src.ssa, 0));

      EXPECT_EQ(0xffu << (8 * src1_imm[i]), bits_used);
   }
}

/* Unsigned upper bound analysis should look through a bcsel which uses the phi. */
TEST_F(unsigned_upper_bound_test, loop_phi_bcsel)
{
   /*
    * impl main {
    *     block b0:  // preds:
    *     32    %0 = load_const (0x00000000 = 0.000000)
    *     32    %1 = load_const (0x00000002 = 0.000000)
    *     1     %2 = load_const (false)
    *                // succs: b1
    *     loop {
    *         block b1:  // preds: b0 b1
    *         32    %4 = phi b0: %0 (0x0), b1: %3
    *         32    %3 = bcsel %2 (false), %4, %1 (0x2)
    *                    // succs: b1
    *     }
    *     block b2:  // preds: , succs: b3
    *     block b3:
    * }
    */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *two = nir_imm_int(b, 2);
   nir_def *cond = nir_imm_false(b);

   nir_phi_instr *const phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_push_loop(b);
   nir_def *sel = nir_bcsel(b, cond, &phi->def, two);
   nir_pop_loop(b, NULL);

   nir_phi_instr_add_src(phi, nir_def_block(zero), zero);
   nir_phi_instr_add_src(phi, nir_def_block(sel), sel);
   b->cursor = nir_before_instr(nir_def_instr(sel));
   nir_builder_instr_insert(b, &phi->instr);

   nir_validate_shader(b->shader, NULL);

   struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
   nir_scalar scalar = nir_get_scalar(&phi->def, 0);
   EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht, scalar), 2);
   _mesa_hash_table_destroy(range_ht, NULL);
}

TEST_F(unsigned_upper_bound_test, global_invocation_id_overflow)
{
   options.max_workgroup_invocations = 1024;
   options.max_workgroup_count[0] = 0x7fffffffu;
   options.max_workgroup_count[1] = 65535u;
   options.max_workgroup_count[2] = 65535u;

   nir_def *gid = nir_load_global_invocation_id(b, 32);
   nir_store_global(b, gid, nir_undef(b, 1, 64));
   nir_validate_shader(b->shader, NULL);

   /* Fixed odd workgroup_size[0] = 3 with max_workgroup_count[0] = 0x7fffffff
    * must saturate to UINT32_MAX rather than wrapping 3 * 0x7fffffff - 1 to
    * 0x7ffffffc (<= INT32_MAX). */
   b->shader->info.workgroup_size_variable = false;
   b->shader->info.workgroup_size[0] = 3;
   b->shader->info.workgroup_size[1] = 3;
   b->shader->info.workgroup_size[2] = 1;
   {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 0)),
                UINT32_MAX);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 1)),
                3u * 65535u - 1u);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 2)),
                65534u);
      _mesa_hash_table_destroy(range_ht, NULL);
   }

   /* Non-overflowing fixed workgroup sizes remain tight. */
   b->shader->info.workgroup_size[0] = 1;
   {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 0)),
                0x7ffffffeu);
      _mesa_hash_table_destroy(range_ht, NULL);
   }
   b->shader->info.workgroup_size[0] = 2;
   {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 0)),
                0xfffffffdu);
      _mesa_hash_table_destroy(range_ht, NULL);
   }

   /* Variable workgroup size saturates on X and remains tight on Y. */
   b->shader->info.workgroup_size_variable = true;
   {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 0)),
                UINT32_MAX);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, range_ht,
                                         nir_get_scalar(gid, 1)),
                1024u * 65535u - 1u);
      _mesa_hash_table_destroy(range_ht, NULL);
   }
}

TEST_F(ssa_def_bits_used_test, ubfe_ibfe)
{
   nir_def *load1 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *load2 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));

   nir_def *alu1 = nir_ubfe_imm(b, load1, 14, 3);
   nir_def *alu2 = nir_ibfe_imm(b, load2, 12, 7);

   nir_store_global(b, alu1, nir_undef(b, 1, 64));
   nir_store_global(b, alu2, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load1, 0)), BITFIELD_RANGE(14, 3));
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load2, 0)), BITFIELD_RANGE(12, 7));
}

TEST_F(ssa_def_bits_used_test, ibfe_iand)
{
   nir_def *load = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *alu = nir_iand_imm(b, nir_ibfe_imm(b, load, 14, 3), 0x80000000);
   nir_store_global(b, alu, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load, 0)), BITFIELD_BIT(16));
}

TEST_F(ssa_def_bits_used_test, ubfe_iand)
{
   nir_def *load = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *alu = nir_iand_imm(b, nir_ubfe_imm(b, load, 14, 3), 0x2);
   nir_store_global(b, alu, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load, 0)), BITFIELD_BIT(15));
}

TEST_F(ssa_def_bits_used_test, ishr_signed)
{
   nir_def *load1 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *load2 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *alu1 = nir_iand_imm(b, nir_ishr_imm(b, load1, 13), 0x80000000);
   nir_def *alu2 = nir_iand_imm(b, nir_ishr_imm(b, load2, 13), 0x8000);
   nir_store_global(b, alu1, nir_undef(b, 1, 64));
   nir_store_global(b, alu2, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load1, 0)), BITFIELD_BIT(31));      /* last bit */
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load2, 0)), BITFIELD_BIT(15 + 13)); /* not last bit */
}

TEST_F(ssa_def_bits_used_test, ushr_ishr_ishl)
{
   nir_def *load1 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *load2 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *load3 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));

   nir_def *alu1 = nir_ushr_imm(b, load1, 7);
   nir_def *alu2 = nir_ishr_imm(b, load2, 11);
   nir_def *alu3 = nir_ishl_imm(b, load3, 13);

   nir_store_global(b, alu1, nir_undef(b, 1, 64));
   nir_store_global(b, alu2, nir_undef(b, 1, 64));
   nir_store_global(b, alu3, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load1, 0)), BITFIELD_RANGE(7, 32 - 7));
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load2, 0)), BITFIELD_RANGE(11, 32 - 11));
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load3, 0)), BITFIELD_RANGE(0, 32 - 13));
}

typedef nir_def *(*unary_op)(nir_builder *build, nir_def *src0);

TEST_F(ssa_def_bits_used_test, u2u_i2i_iand)
{
   static const unary_op ops[] = {
      nir_u2u8,
      nir_i2i8,
      nir_u2u16,
      nir_i2i16,
      nir_u2u32,
      nir_i2i32,
   };
   nir_def *load[ARRAY_SIZE(ops)];

   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      load[i] = nir_load_global(b, 1, 64, nir_undef(b, 1, 64));
      nir_def *alu = nir_iand_imm(b, ops[i](b, load[i]), 0x1020304050607080ull);
      nir_store_global(b, alu, nir_undef(b, 1, 64));
   }

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[0], 0)), 0x80);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[1], 0)), 0x80);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[2], 0)), 0x7080);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[3], 0)), 0x7080);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[4], 0)), 0x50607080);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[5], 0)), 0x50607080);
}

TEST_F(ssa_def_bits_used_test, u2u_i2i_upcast_bits)
{
   static const unary_op ops[] = {
      nir_u2u16,
      nir_i2i16,
      nir_u2u32,
      nir_i2i32,
      nir_u2u64,
      nir_i2i64,
   };
   nir_def *load[ARRAY_SIZE(ops)];

   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      load[i] = nir_load_global(b, 1, 8, nir_undef(b, 1, 64));
      nir_def *upcast = ops[i](b, load[i]);
      /* Using one of the sing-extended bits implies using the last bit. */
      nir_def *alu = nir_iand_imm(b, upcast, BITFIELD64_BIT(upcast->bit_size - 1));
      nir_store_global(b, alu, nir_undef(b, 1, 64));
   }

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[0], 0)), 0x0);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[1], 0)), 0x80);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[2], 0)), 0x0);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[3], 0)), 0x80);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[4], 0)), 0x0);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[5], 0)), 0x80);
}

typedef nir_def *(*binary_op_imm)(nir_builder *build, nir_def *x, uint64_t y);

TEST_F(ssa_def_bits_used_test, iand_ior_ishl)
{
   static const binary_op_imm ops[] = {
      nir_iand_imm,
      nir_ior_imm,
   };
   nir_def *load[ARRAY_SIZE(ops)];

   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      load[i] = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
      nir_def *alu = nir_ishl_imm(b, ops[i](b, load[i], 0x12345678), 8);
      nir_store_global(b, alu, nir_undef(b, 1, 64));
   }

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[0], 0)), 0x345678);
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load[1], 0)), ~0xff345678);
}

TEST_F(ssa_def_bits_used_test, mov_iand)
{
   nir_def *load = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *alu = nir_iand_imm(b, nir_mov(b, load), 0x8);
   nir_store_global(b, alu, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load, 0)), BITFIELD_BIT(3));
}

TEST_F(ssa_def_bits_used_test, bcsel_iand)
{
   nir_def *load1 = nir_i2b(b, nir_load_global(b, 1, 32, nir_undef(b, 1, 64)));
   nir_def *load2 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *load3 = nir_load_global(b, 1, 32, nir_undef(b, 1, 64));
   nir_def *alu = nir_iand_imm(b, nir_bcsel(b, load1, load2, load3), 0x8);
   nir_store_global(b, alu, nir_undef(b, 1, 64));

   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load1, 0)), BITFIELD_BIT(0));
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load2, 0)), BITFIELD_BIT(3));
   EXPECT_EQ(nir_def_bits_used(nir_get_scalar(load3, 0)), BITFIELD_BIT(3));
}

class num_lsb_zero_test : public nir_test {
protected:
   num_lsb_zero_test() : nir_test::nir_test("nir_def_num_lsb_zero") {}
};

TEST_F(num_lsb_zero_test, address_multiply)
{
   struct hash_table *cache = _mesa_pointer_hash_table_create(NULL);
   for (unsigned bits : {16u, 32u, 64u}) {
      nir_def *index = nir_u2uN(b, nir_load_local_invocation_index(b), bits);
      for (unsigned scale : {0u, 1u, 12u, 16u, 24u}) {
         nir_def *value = nir_amul(b, index, nir_imm_intN_t(b, scale, bits));
         unsigned expected = scale ? ffs(scale) - 1 : bits;
         EXPECT_EQ(nir_def_num_lsb_zero(cache, nir_get_scalar(value, 0)), expected);
      }
   }
   ralloc_free(cache);
}

/* The array cache nir_opt_algebraic uses answers like a hash table: through a
 * loop phi's cycle, for components above 3, and after a clear. */
TEST_F(num_lsb_zero_test, cache_matches_hash_table)
{
   nir_def *four = nir_imm_int(b, 4);
   nir_def *wide = nir_load_global(b, 8, 32, nir_imm_int64(b, 0x10000));

   nir_phi_instr *const phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);

   nir_loop *loop = nir_push_loop(b);
   nir_def *next = nir_iadd_imm(b, &phi->def, 8);
   nir_pop_loop(b, loop);

   nir_phi_instr_add_src(phi, nir_def_block(four), four);
   nir_phi_instr_add_src(phi, nir_def_block(next), next);
   /* A phi comes first in its block, ahead of the load_const nir_iadd_imm emitted. */
   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);
   nir_def *shifted = nir_ishl_imm(b, nir_channel(b, wide, 6), 3);

   nir_validate_shader(b->shader, NULL);

   nir_scalar scalars[] = {
      nir_get_scalar(&phi->def, 0), nir_get_scalar(next, 0),
      nir_get_scalar(wide, 1), nir_get_scalar(wide, 5),
      nir_get_scalar(shifted, 0),
   };

   nir_num_lsb_cache cache = {};
   for (unsigned round = 0; round < 2; round++) {
      struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);
      for (nir_scalar s : scalars)
         EXPECT_EQ(nir_def_num_lsb_zero_cached(&cache, s), nir_def_num_lsb_zero(ht, s));
      EXPECT_EQ(nir_def_num_lsb_zero_cached(&cache, scalars[4]), 3);
      _mesa_hash_table_destroy(ht, NULL);
      nir_num_lsb_cache_clear(&cache);
   }
   nir_num_lsb_cache_fini(&cache);
}

TEST_F(unsigned_upper_bound_test, ubitfield_extract)
{
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.min_subgroup_size = 32;
   b->shader->info.max_subgroup_size = 32;

   nir_def *lid = nir_load_local_invocation_index(b);    /* [0, 63] */
   nir_def *lane = nir_load_subgroup_invocation(b);      /* [0, 31] */
   nir_def *any = nir_channel(b, nir_load_workgroup_id(b), 0);

   struct {
      nir_def *value, *offset, *bits;
      uint32_t expected;
   } cases[] = {
      /* Bounded by the source, by the width, and by both. */
      {lid, nir_imm_int(b, 5), nir_imm_int(b, 27), 1},
      {any, nir_imm_int(b, 5), nir_imm_int(b, 3), 7},
      {lid, nir_imm_int(b, 2), nir_imm_int(b, 3), 7},
      {lid, nir_imm_int(b, 0), nir_imm_int(b, 32), 63},
      /* An unknown offset may be zero. */
      {lid, lane, nir_imm_int(b, 32), 63},
      {lid, lane, nir_imm_int(b, 4), 15},
      /* An unknown width may take the rest of the source. */
      {lid, nir_imm_int(b, 4), any, 3},
      {any, nir_imm_int(b, 4), any, UINT32_MAX >> 4},
   };

   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_def *def = nir_ubitfield_extract(b, cases[i].value, cases[i].offset,
                                           cases[i].bits);
      EXPECT_EQ(nir_unsigned_upper_bound(b->shader, ht, nir_get_scalar(def, 0)),
                cases[i].expected) << i;
   }
   _mesa_hash_table_destroy(ht, NULL);
}

TEST_F(unsigned_upper_bound_test, opt_uub_bitfield_extract)
{
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.min_subgroup_size = 32;
   b->shader->info.max_subgroup_size = 32;

   nir_def *lane = nir_load_subgroup_invocation(b);      /* [0, 31] */
   nir_def *lid = nir_load_local_invocation_index(b);    /* [0, 63] */
   nir_def *any = nir_channel(b, nir_load_workgroup_id(b), 0);
   nir_def *base = nir_ishl_imm(b, any, 5);
   nir_def *odd = nir_iadd_imm(b, base, 1);
   nir_def *wave = nir_ishl_imm(b, nir_load_subgroup_id(b), 5);

   nir_def *sum = nir_iadd(b, base, lane);
   nir_def *rev = nir_iadd(b, lane, base);
   nir_def *flat = nir_iadd(b, wave, lane);
   nir_def *any_or = nir_ior(b, any, lane);
   nir_def *any_xor = nir_ixor(b, lane, any);
   nir_def *carry = nir_iadd(b, any, lane);
   nir_def *odd_sum = nir_iadd(b, odd, lane);
   nir_def *wide = nir_iadd(b, base, lid);
   nir_def *close = nir_iadd(b, nir_ishl_imm(b, any, 4), lane);

   nir_def *base16 = nir_ishl_imm(b, nir_u2u16(b, any), 5);
   nir_def *sum16 = nir_iadd(b, base16, nir_u2u16(b, lane));

   nir_def *one = nir_imm_int(b, 1);

   struct {
      nir_def *value, *offset, *bits;
      nir_def *expected;
      const char *name;
   } cases[] = {
      {sum, nir_imm_int(b, 5), one, base, "iadd"},
      {rev, nir_imm_int(b, 5), one, base, "iadd, swapped"},
      {sum, nir_imm_int(b, 5), nir_imm_int(b, 27), base, "rest of the word"},
      {sum, nir_imm_int(b, 5), lid, base, "variable width"},
      {flat, nir_imm_int(b, 5), one, wave, "subgroup_id * 32 + lane"},
      {any_or, nir_imm_int(b, 5), one, any, "ior never carries"},
      {any_xor, nir_imm_int(b, 5), one, any, "ixor never carries"},
      {any_or, nir_imm_int(b, 31), one, any, "last bit"},
      {sum, nir_imm_int(b, 6), one, base, "stays below bit 5"},
      {sum16, nir_imm_int(b, 5), one, base16, "16-bit"},

      {sum, nir_imm_int(b, 4), one, sum, "addend reaches the field"},
      {any_or, nir_imm_int(b, 4), one, any_or, "ior reaches the field"},
      {wide, nir_imm_int(b, 5), one, wide, "addend is too wide"},
      {carry, nir_imm_int(b, 5), one, carry, "may carry"},
      {odd_sum, nir_imm_int(b, 5), one, odd_sum, "may carry from bit 0"},
      {close, nir_imm_int(b, 5), one, close, "may carry from bit 4"},
      {close, nir_imm_int(b, 6), one, close, "may carry from bit 4 to 6"},
      {sum, lid, one, sum, "variable offset"},
      {sum, nir_imm_int(b, 0), nir_imm_int(b, 5), sum, "offset 0"},
      {sum, nir_imm_int(b, 32), one, sum, "offset past the end"},
      {sum, nir_imm_int(b, -27), one, sum, "negative offset"},
      {sum16, nir_imm_int(b, 16), one, sum16, "offset past 16 bits"},
   };

   nir_intrinsic_instr *stores[ARRAY_SIZE(cases)][2];
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      for (unsigned is_signed = 0; is_signed < 2; is_signed++) {
         nir_def *def =
            is_signed ? nir_ibitfield_extract(b, cases[i].value, cases[i].offset,
                                              cases[i].bits)
                      : nir_ubitfield_extract(b, cases[i].value, cases[i].offset,
                                              cases[i].bits);
         stores[i][is_signed] =
            nir_store_global(b, def, nir_imm_int64(b, i * 8 + is_signed * 4));
      }
   }

   const nir_opt_uub_options opts = {};
   EXPECT_TRUE(nir_opt_uub(b->shader, &opts));
   nir_validate_shader(b->shader, "opt_uub_bitfield_extract");

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      for (unsigned is_signed = 0; is_signed < 2; is_signed++) {
         nir_alu_instr *alu = nir_def_as_alu(stores[i][is_signed]->src[0].ssa);
         ASSERT_NE(alu, nullptr) << cases[i].name;
         EXPECT_EQ(alu->op, is_signed ? nir_op_ibitfield_extract
                                      : nir_op_ubitfield_extract) << cases[i].name;
         EXPECT_TRUE(nir_scalar_equal(
            nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]),
            nir_scalar_resolved(cases[i].expected, 0))) << cases[i].name;
         EXPECT_EQ(alu->src[1].src.ssa, cases[i].offset) << cases[i].name;
         EXPECT_EQ(alu->src[2].src.ssa, cases[i].bits) << cases[i].name;
      }
   }
}

/* Neither the index of a 64-wide wave nor the bit that tells its two halves
 * apart depend on the lane. For the latter, the extract and the shift cancel out
 * with the addend gone.
 */
TEST_F(unsigned_upper_bound_test, opt_uub_bitfield_extract_subgroup_uniform)
{
   b->shader->info.workgroup_size[0] = 128;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.min_subgroup_size = 32;
   b->shader->info.max_subgroup_size = 32;

   nir_def *sgid = nir_load_subgroup_id(b);
   nir_def *flat = nir_iadd(b, nir_ishl_imm(b, sgid, 5),
                            nir_load_subgroup_invocation(b));
   nir_def *half =
      nir_ubitfield_extract(b, flat, nir_imm_int(b, 5), nir_imm_int(b, 1));
   nir_def *wave = nir_ushr_imm(b, flat, 6);
   nir_intrinsic_instr *store = nir_store_global(b, half, nir_imm_int64(b, 0));
   nir_intrinsic_instr *store_wave =
      nir_store_global(b, wave, nir_imm_int64(b, 4));

   nir_divergence_analysis(b->shader);
   EXPECT_TRUE(half->divergent);
   EXPECT_TRUE(wave->divergent);

   const nir_opt_uub_options opts = {};
   EXPECT_TRUE(nir_opt_uub(b->shader, &opts));
   EXPECT_TRUE(nir_opt_algebraic(b->shader));
   nir_opt_constant_folding(b->shader);
   nir_opt_copy_prop(b->shader);
   nir_opt_dce(b->shader);
   nir_validate_shader(b->shader, "opt_uub_bitfield_extract_subgroup_uniform");

   nir_scalar val = nir_scalar_resolved(store->src[0].ssa, 0);
   ASSERT_TRUE(nir_scalar_is_alu(val));
   ASSERT_EQ(nir_scalar_alu_op(val), nir_op_iand);
   EXPECT_EQ(nir_scalar_chase_alu_src(val, 0).def, sgid);
   nir_scalar mask = nir_scalar_chase_alu_src(val, 1);
   ASSERT_TRUE(nir_scalar_is_const(mask));
   EXPECT_EQ(nir_scalar_as_uint(mask), 1u);

   nir_divergence_analysis(b->shader);
   EXPECT_FALSE(store->src[0].ssa->divergent);
   EXPECT_FALSE(store_wave->src[0].ssa->divergent);
}

TEST_F(unsigned_upper_bound_test, opt_uub_cmp_signed_range_bounds)
{
   b->shader->info.stage = MESA_SHADER_COMPUTE;
   b->shader->info.workgroup_size[0] = 16;
   b->shader->info.workgroup_size[1] = 16;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(b);          /* [0, 255] */
   nir_def *shifted = nir_iadd_imm(b, lid, 512);               /* [512, 767] */
   nir_def *neg = nir_iadd_imm(b, lid, -300);                  /* [-300, -45] */

   struct {
      nir_def *cmp;
      bool expect_const;
      bool expect_val;
      const char *name;
   } cases[] = {
      /* Unsigned: uub and lower-bound folding, both operand orders */
      {nir_ult_imm(b, lid, 324), true, true, "lid <u 324"},
      {nir_uge_imm(b, lid, 324), true, false, "lid >=u 324"},
      {nir_ult_imm(b, shifted, 324), true, false, "lid+512 <u 324"},
      {nir_uge_imm(b, shifted, 324), true, true, "lid+512 >=u 324"},
      {nir_ult_imm(b, shifted, 512), true, false, "lid+512 <u 512"},
      {nir_uge_imm(b, shifted, 512), true, true, "lid+512 >=u 512"},
      {nir_ult(b, nir_imm_int(b, 511), shifted), true, true, "511 <u lid+512"},
      {nir_uge(b, nir_imm_int(b, 511), shifted), true, false, "511 >=u lid+512"},
      {nir_ult(b, nir_imm_int(b, 767), shifted), true, false, "767 <u lid+512"},
      {nir_uge(b, nir_imm_int(b, 767), shifted), true, true, "767 >=u lid+512"},
      /* Unsigned negative boundary cases: MUST NOT fold */
      {nir_ult_imm(b, shifted, 513), false, false, "lid+512 <u 513"},
      {nir_ult(b, nir_imm_int(b, 512), shifted), false, false, "512 <u lid+512"},
      {nir_uge(b, nir_imm_int(b, 512), shifted), false, false, "512 >=u lid+512"},
      {nir_ult_imm(b, lid, 255), false, false, "lid <u 255"},

      /* Signed: negative and positive ranges, both operand orders */
      {nir_ilt_imm(b, neg, -44), true, true, "lid-300 <s -44"},
      {nir_ige_imm(b, neg, -44), true, false, "lid-300 >=s -44"},
      {nir_ilt_imm(b, neg, -300), true, false, "lid-300 <s -300"},
      {nir_ige_imm(b, neg, -300), true, true, "lid-300 >=s -300"},
      {nir_ilt(b, nir_imm_int(b, -45), neg), true, false, "-45 <s lid-300"},
      {nir_ige(b, nir_imm_int(b, -45), neg), true, true, "-45 >=s lid-300"},
      {nir_ilt(b, nir_imm_int(b, -301), neg), true, true, "-301 <s lid-300"},
      /* Signed negative boundary cases: MUST NOT fold */
      {nir_ilt_imm(b, neg, -45), false, false, "lid-300 <s -45"},
      {nir_ilt(b, nir_imm_int(b, -300), neg), false, false, "-300 <s lid-300"},

      /* Equality/inequality out-of-range folding + boundary non-folding */
      {nir_ieq_imm(b, shifted, 324), true, false, "lid+512 == 324"},
      {nir_ine_imm(b, shifted, 324), true, true, "lid+512 != 324"},
      {nir_ieq_imm(b, neg, 0), true, false, "lid-300 == 0"},
      {nir_ieq_imm(b, shifted, 512), false, false, "lid+512 == 512"},
   };

   nir_intrinsic_instr *stores[ARRAY_SIZE(cases)];
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      stores[i] = nir_store_global(b, nir_b2i32(b, cases[i].cmp),
                                   nir_imm_int64(b, i * 4u));
   }

   const nir_opt_uub_options uub_opts = {};
   EXPECT_TRUE(nir_opt_uub(b->shader, &uub_opts));
   nir_validate_shader(b->shader, "opt_uub_cmp_signed_range_bounds");

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_alu_instr *b2i = nir_def_as_alu(stores[i]->src[0].ssa);
      nir_src val = b2i->src[0].src;
      if (cases[i].expect_const) {
         ASSERT_TRUE(nir_src_is_const(val)) << cases[i].name;
         EXPECT_EQ(nir_src_as_bool(val), cases[i].expect_val) << cases[i].name;
      } else {
         EXPECT_FALSE(nir_src_is_const(val)) << cases[i].name;
      }
   }
}

TEST_F(unsigned_upper_bound_test, opt_uub_ubfe_disjoint_low_addend)
{
   b->shader->info.stage = MESA_SHADER_COMPUTE;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.min_subgroup_size = 32;
   b->shader->info.max_subgroup_size = 32;
   b->shader->info.shared_size = 4;

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *lid = nir_load_local_invocation_index(b);
   nir_def *dynamic = nir_channel(b, nir_load_workgroup_id(b), 0);
   nir_def *base = nir_ishl_imm(b, dynamic, 5);
   nir_def *sum = nir_iadd(b, base, lane);
   nir_def *reverse = nir_iadd(b, lane, base);
   nir_def *unaligned = nir_iadd(b, nir_iadd_imm(b, base, 1), lane);
   nir_def *wide = nir_iadd(b, base, lid);

   /* A subgroup broadcast is uniform, not necessarily aligned. Initialize
    * once with a dynamic value; even add-32 atomics cannot prove its low bits
    * are zero. All accesses to the counter after the barrier are atomic.
    */
   nir_push_if(b, nir_ieq_imm(b, lid, 0));
   nir_store_shared(b, dynamic, nir_imm_int(b, 0));
   nir_pop_if(b, NULL);
   nir_intrinsic_instr *barrier = nir_barrier(b);
   nir_intrinsic_set_execution_scope(barrier, SCOPE_WORKGROUP);
   nir_intrinsic_set_memory_scope(barrier, SCOPE_WORKGROUP);
   nir_intrinsic_set_memory_semantics(barrier, NIR_MEMORY_ACQ_REL);
   nir_intrinsic_set_memory_modes(barrier, nir_var_mem_shared);
   nir_def *counter =
      nir_shared_atomic(b, 32, nir_imm_int(b, 0), nir_imm_int(b, 32));
   nir_intrinsic_set_atomic_op(nir_def_as_intrinsic(counter),
                               nir_atomic_op_iadd);
   nir_def *ticket = nir_read_first_invocation(b, counter);
   nir_def *unknown_sum = nir_iadd(b, ticket, lane);
   nir_def *masked_ticket = nir_iand_imm(b, ticket, ~31u);
   nir_def *known_sum = nir_iadd(b, masked_ticket, lane);

   struct {
      nir_def *arg;
      nir_def *offset;
      nir_def *width;
      nir_def *expected;
   } cases[] = {
      {sum, nir_imm_int(b, 5), nir_imm_int(b, 1), base},
      {reverse, nir_imm_int(b, 5), nir_imm_int(b, 1), base},
      {sum, nir_imm_int(b, 37), nir_imm_int(b, 31), base},
      {sum, nir_imm_int(b, 5), lane, base}, /* dynamic field width */
      {sum, nir_imm_int(b, 4), nir_imm_int(b, 1), sum},
      {sum, lane, nir_imm_int(b, 1), sum}, /* dynamic field offset */
      {unaligned, nir_imm_int(b, 5), nir_imm_int(b, 1), unaligned},
      {wide, nir_imm_int(b, 5), nir_imm_int(b, 1), wide},
      {unknown_sum, nir_imm_int(b, 5), nir_imm_int(b, 1), unknown_sum},
      {known_sum, nir_imm_int(b, 5), nir_imm_int(b, 1), masked_ticket},
   };

   nir_intrinsic_instr *stores[ARRAY_SIZE(cases)];
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i)
      stores[i] = nir_store_global(b,
         nir_ubfe(b, cases[i].arg, cases[i].offset, cases[i].width),
         nir_imm_int64(b, i * 4u));

   /* Preserve the existing shift optimisation as a separate control. */
   nir_intrinsic_instr *shr_store = nir_store_global(
      b, nir_ushr_imm(b, sum, 5), nir_imm_int64(b, ARRAY_SIZE(cases) * 4u));

   const nir_opt_uub_options opts = {};
   EXPECT_TRUE(nir_opt_uub(b->shader, &opts));
   nir_validate_shader(b->shader, "opt_uub_ubfe_disjoint_low_addend");
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_alu_instr *alu = nir_def_as_alu(stores[i]->src[0].ssa);
      ASSERT_NE(alu, nullptr) << i;
      EXPECT_EQ(alu->op, nir_op_ubfe) << i;
      EXPECT_EQ(alu->src[0].src.ssa, cases[i].expected) << i;
      EXPECT_EQ(alu->src[1].src.ssa, cases[i].offset) << i;
      EXPECT_EQ(alu->src[2].src.ssa, cases[i].width) << i;
   }
   nir_alu_instr *shr = nir_def_as_alu(shr_store->src[0].ssa);
   ASSERT_NE(shr, nullptr);
   EXPECT_EQ(shr->src[0].src.ssa, base);
}
