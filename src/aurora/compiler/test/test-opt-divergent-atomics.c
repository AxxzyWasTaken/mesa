/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit, 32-lane SIMT equivalence, and end-to-end AGX2/AGX3B/AGX3C/AGX3D
 * compile tests for agx_nir_opt_divergent_atomics().
 */

#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_intrinsic(const nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_reduce_bitsize(const nir_shader *s, unsigned bit_size, nir_op red_op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_reduce &&
                intr->def.bit_size == bit_size &&
                nir_intrinsic_reduction_op(intr) == red_op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static nir_intrinsic_instr *
find_first_global_atomic_agx(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_global_atomic_agx)
               return nir_instr_as_intrinsic(instr);
         }
      }
   }
   return NULL;
}

/* -------------------------------------------------------------------------
 * 32-lane SIMT interpreter for proving bit-exact equivalence and counting
 * dynamic atomic executions before and after agx_nir_opt_divergent_atomics().
 * ------------------------------------------------------------------------- */

#define SIM_MEM_WORDS 256u
#define SIM_MAX_DEFS  4096u

struct sim_state {
   uint64_t def_val[SIM_MAX_DEFS][32];
   nir_block *last_block[32];
   uint32_t mem[SIM_MEM_WORDS];
   uint32_t lane_idx[32];
   uint32_t lane_val[32];
   uint64_t lane_base[32];
   uint32_t uniform_u32;
   uint64_t uniform_base;
   unsigned atomic_lane_ops;
   unsigned atomic_wave_ops;
};

static uint64_t
sim_mask_bits(uint64_t v, unsigned bit_size)
{
   if (bit_size == 1)
      return v & 1u;
   if (bit_size == 16)
      return v & 0xffffu;
   if (bit_size == 32)
      return v & 0xffffffffu;
   return v;
}

static uint64_t
sim_src(const struct sim_state *st, const nir_src *src, unsigned lane)
{
   assert(src->ssa->index < SIM_MAX_DEFS);
   return st->def_val[src->ssa->index][lane];
}

static uint32_t
sim_apply_atomic(nir_atomic_op op, uint32_t old_v, uint32_t v)
{
   switch (op) {
   case nir_atomic_op_iadd:
      return old_v + v;
   case nir_atomic_op_imin:
      return (uint32_t)((int32_t)old_v < (int32_t)v ? (int32_t)old_v
                                                    : (int32_t)v);
   case nir_atomic_op_imax:
      return (uint32_t)((int32_t)old_v > (int32_t)v ? (int32_t)old_v
                                                    : (int32_t)v);
   case nir_atomic_op_umin:
      return old_v < v ? old_v : v;
   case nir_atomic_op_umax:
      return old_v > v ? old_v : v;
   case nir_atomic_op_iand:
      return old_v & v;
   case nir_atomic_op_ior:
      return old_v | v;
   case nir_atomic_op_ixor:
      return old_v ^ v;
   case nir_atomic_op_xchg:
      return v;
   default:
      UNREACHABLE("unsupported sim atomic op");
   }
}

static uint32_t
sim_apply_reduce(nir_op op, uint32_t a, uint32_t b, unsigned bit_size)
{
   switch (op) {
   case nir_op_iadd:
      return (uint32_t)sim_mask_bits((uint64_t)a + (uint64_t)b, bit_size);
   case nir_op_imin:
      return (uint32_t)((int32_t)a < (int32_t)b ? (int32_t)a : (int32_t)b);
   case nir_op_imax:
      return (uint32_t)((int32_t)a > (int32_t)b ? (int32_t)a : (int32_t)b);
   case nir_op_umin:
      return a < b ? a : b;
   case nir_op_umax:
      return a > b ? a : b;
   case nir_op_iand:
      return a & b;
   case nir_op_ior:
      return a | b;
   case nir_op_ixor:
      return a ^ b;
   default:
      UNREACHABLE("unsupported sim reduce op");
   }
}

static void sim_exec_cf_list(struct sim_state *st, struct exec_list *cf_list,
                             uint32_t active_mask, uint32_t *break_mask);

static void
sim_exec_block(struct sim_state *st, nir_block *block, uint32_t active_mask,
               uint32_t *break_mask)
{
   if (active_mask == 0)
      return;

   /* Evaluate all block phis in parallel before updating def_val. */
   nir_phi_instr *phis[64];
   uint64_t phi_vals[64][32];
   unsigned n_phis = 0;

   nir_foreach_phi(phi, block) {
      assert(n_phis < ARRAY_SIZE(phis));
      phis[n_phis] = phi;
      for (unsigned l = 0; l < 32; ++l) {
         if (!(active_mask & (1u << l)))
            continue;
         nir_def *d = NULL;
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == st->last_block[l]) {
               d = ps->src.ssa;
               break;
            }
         }
         assert(d != NULL);
         phi_vals[n_phis][l] = st->def_val[d->index][l];
      }
      n_phis++;
   }

   for (unsigned p = 0; p < n_phis; ++p) {
      for (unsigned l = 0; l < 32; ++l) {
         if (active_mask & (1u << l))
            st->def_val[phis[p]->def.index][l] = phi_vals[p][l];
      }
   }

   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_phi:
         break;

      case nir_instr_type_load_const: {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         uint64_t v =
            sim_mask_bits(nir_const_value_as_uint(lc->value[0], lc->def.bit_size),
                          lc->def.bit_size);
         for (unsigned l = 0; l < 32; ++l)
            if (active_mask & (1u << l))
               st->def_val[lc->def.index][l] = v;
         break;
      }

      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned bs = alu->def.bit_size;
         for (unsigned l = 0; l < 32; ++l) {
            if (!(active_mask & (1u << l)))
               continue;
            uint64_t s0 = sim_src(st, &alu->src[0].src, l);
            uint64_t s1 = nir_op_infos[alu->op].num_inputs > 1
                             ? sim_src(st, &alu->src[1].src, l)
                             : 0;
            uint64_t s2 = nir_op_infos[alu->op].num_inputs > 2
                             ? sim_src(st, &alu->src[2].src, l)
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
            case nir_op_i2i32:
               r = (uint32_t)(int32_t)(int16_t)(s0 & 0xffffu);
               break;
            case nir_op_unpack_64_2x32_split_x:
               r = s0 & 0xffffffffu;
               break;
            case nir_op_unpack_64_2x32_split_y:
               r = (s0 >> 32) & 0xffffffffu;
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
            case nir_op_ishl:
               r = s0 << (s1 & (bs - 1u));
               break;
            case nir_op_ushr:
               r = sim_mask_bits(s0, bs) >> (s1 & (bs - 1u));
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
               r = (s0 == s1) ? 1u : 0u;
               break;
            case nir_op_ine:
               r = (s0 != s1) ? 1u : 0u;
               break;
            case nir_op_bcsel:
               r = (s0 & 1u) ? s1 : s2;
               break;
            case nir_op_bit_count:
               r = (uint64_t)util_bitcount((uint32_t)s0);
               break;
            default:
               fprintf(stderr, "sim: unhandled alu op %s\n",
                       nir_op_infos[alu->op].name);
               abort();
            }
            st->def_val[alu->def.index][l] = sim_mask_bits(r, bs);
         }
         break;
      }

      case nir_instr_type_jump: {
         nir_jump_instr *jump = nir_instr_as_jump(instr);
         assert(jump->type == nir_jump_break && break_mask != NULL);
         for (unsigned l = 0; l < 32; ++l)
            if (active_mask & (1u << l))
               st->last_block[l] = block;
         *break_mask |= active_mask;
         return;
      }

      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_preamble: {
            unsigned base = nir_intrinsic_base(intr);
            uint64_t v = (base == 0) ? st->uniform_base : st->uniform_u32;
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  st->def_val[intr->def.index][l] = v;
            break;
         }
         case nir_intrinsic_load_subgroup_invocation:
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  st->def_val[intr->def.index][l] = l;
            break;
         case nir_intrinsic_load_scratch: {
            /* Test harness hooks: align_mul=4 => lane_idx, align_mul=8 =>
             * lane_val, align_mul=16 => lane_base. */
            unsigned am = nir_intrinsic_align_mul(intr);
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active_mask & (1u << l)))
                  continue;
               if (am == 4)
                  st->def_val[intr->def.index][l] =
                     sim_mask_bits(st->lane_idx[l], intr->def.bit_size);
               else if (am == 8)
                  st->def_val[intr->def.index][l] = st->lane_val[l];
               else
                  st->def_val[intr->def.index][l] = st->lane_base[l];
            }
            break;
         }
         case nir_intrinsic_elect: {
            unsigned first = (unsigned)ffs(active_mask) - 1u;
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  st->def_val[intr->def.index][l] = (l == first) ? 1u : 0u;
            break;
         }
         case nir_intrinsic_ballot: {
            uint32_t mask = 0;
            for (unsigned l = 0; l < 32; ++l) {
               if ((active_mask & (1u << l)) &&
                   (sim_src(st, &intr->src[0], l) & 1u))
                  mask |= 1u << l;
            }
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  st->def_val[intr->def.index][l] = mask;
            break;
         }
         case nir_intrinsic_reduce: {
            nir_op rop = nir_intrinsic_reduction_op(intr);
            unsigned bs = intr->def.bit_size;
            bool first = true;
            uint32_t acc = 0;
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active_mask & (1u << l)))
                  continue;
               uint32_t v = (uint32_t)sim_src(st, &intr->src[0], l);
               acc = first ? v : sim_apply_reduce(rop, acc, v, bs);
               first = false;
            }
            for (unsigned l = 0; l < 32; ++l)
               if (active_mask & (1u << l))
                  st->def_val[intr->def.index][l] = sim_mask_bits(acc, bs);
            break;
         }
         case nir_intrinsic_global_atomic_agx: {
            nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
            bool sext = nir_intrinsic_sign_extend(intr);
            st->atomic_wave_ops++;
            for (unsigned l = 0; l < 32; ++l) {
               if (!(active_mask & (1u << l)))
                  continue;
               uint64_t base = sim_src(st, &intr->src[0], l);
               uint32_t idx32 = (uint32_t)sim_src(st, &intr->src[1], l);
               int64_t off =
                  sext ? ((int64_t)(int32_t)idx32 << 2)
                       : ((int64_t)(uint64_t)idx32 << 2);
               uint64_t byte_addr = base + (uint64_t)off;
               assert((byte_addr & 3u) == 0);
               uint64_t word_idx = (byte_addr >> 2) % SIM_MEM_WORDS;
               uint32_t v = (uint32_t)sim_src(st, &intr->src[2], l);
               uint32_t old_v = st->mem[word_idx];
               st->mem[word_idx] = sim_apply_atomic(aop, old_v, v);
               st->def_val[intr->def.index][l] = old_v;
               st->atomic_lane_ops++;
            }
            break;
         }
         default:
            fprintf(stderr, "sim: unhandled intrinsic %s\n",
                    nir_intrinsic_infos[intr->intrinsic].name);
            abort();
         }
         break;
      }

      default:
         abort();
      }
   }

   for (unsigned l = 0; l < 32; ++l)
      if (active_mask & (1u << l))
         st->last_block[l] = block;
}

static void
sim_exec_cf_list(struct sim_state *st, struct exec_list *cf_list,
                 uint32_t active_mask, uint32_t *break_mask)
{
   uint32_t cur_mask = active_mask;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (cur_mask == 0)
         break;

      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         sim_exec_block(st, blk, cur_mask, break_mask);
         if (break_mask)
            cur_mask &= ~(*break_mask);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         uint32_t tmask = 0;
         for (unsigned l = 0; l < 32; ++l) {
            if ((cur_mask & (1u << l)) &&
                (sim_src(st, &nif->condition, l) & 1u))
               tmask |= 1u << l;
         }
         uint32_t emask = cur_mask & ~tmask;
         sim_exec_cf_list(st, &nif->then_list, tmask, break_mask);
         sim_exec_cf_list(st, &nif->else_list, emask, break_mask);
         if (break_mask)
            cur_mask &= ~(*break_mask);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         uint32_t loop_active = cur_mask;
         unsigned iter = 0;
         while (loop_active != 0) {
            assert(++iter <= 1024);
            uint32_t broke = 0;
            sim_exec_cf_list(st, &loop->body, loop_active, &broke);
            loop_active &= ~broke;
         }
      } else {
         abort();
      }
   }
}

static void
sim_run(nir_shader *s, struct sim_state *st, uint32_t active_mask)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   assert(impl->ssa_alloc < SIM_MAX_DEFS);
   memset(st->last_block, 0, sizeof(st->last_block));
   st->atomic_lane_ops = 0;
   st->atomic_wave_ops = 0;
   sim_exec_cf_list(st, &impl->body, active_mask, NULL);
}

/* -------------------------------------------------------------------------
 * Unit tests: NIR structure, narrowing, negative guards
 * ------------------------------------------------------------------------- */

static void
test_iadd_const1_u2u32_narrowing(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "iadd_const1_u16");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *idx16 = nir_u2u16(&b, lane);
   nir_def *idx32 = nir_u2u32(&b, idx16);

   nir_global_atomic_agx(&b, 32, base, idx32, nir_imm_int(&b, 1),
                         .access = ACCESS_COHERENT,
                         .atomic_op = nir_atomic_op_iadd, .sign_extend = false);

   CHECK(agx_nir_opt_divergent_atomics(b.shader));
   nir_validate_shader(b.shader, "iadd_const1_u16");

   /* Single surviving atomic; uses 16-bit broadcast reduce + ballot + popcnt,
    * zero imul and zero 32-bit value reduction. */
   CHECK(count_intrinsic(b.shader, nir_intrinsic_global_atomic_agx) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_elect) == 2);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 2);
   CHECK(count_alu_op(b.shader, nir_op_bit_count) == 2);
   CHECK(count_alu_op(b.shader, nir_op_imul) == 0);
   CHECK(count_reduce_bitsize(b.shader, 16, nir_op_iadd) == 2);
   CHECK(count_reduce_bitsize(b.shader, 32, nir_op_iadd) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_read_first_invocation) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_read_invocation) == 0);

   nir_intrinsic_instr *atom = find_first_global_atomic_agx(b.shader);
   CHECK(atom != NULL);
   CHECK(nir_intrinsic_access(atom) == ACCESS_COHERENT);
   CHECK(nir_intrinsic_atomic_op(atom) == nir_atomic_op_iadd);
   CHECK(!nir_intrinsic_sign_extend(atom));

   ralloc_free(b.shader);
}

static void
test_iadd_uniform_offset_i16_narrowing(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "iadd_uoff_i16");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *uoff = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *uval = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *idx16 = nir_u2u16(&b, nir_load_subgroup_invocation(&b));
   nir_def *idx32 = nir_iadd(&b, nir_i2i32(&b, idx16), uoff);

   nir_global_atomic_agx(&b, 32, base, idx32, uval,
                         .access = ACCESS_COHERENT,
                         .atomic_op = nir_atomic_op_iadd, .sign_extend = true);

   CHECK(agx_nir_opt_divergent_atomics(b.shader));
   nir_validate_shader(b.shader, "iadd_uoff_i16");

   CHECK(count_intrinsic(b.shader, nir_intrinsic_global_atomic_agx) == 1);
   CHECK(count_reduce_bitsize(b.shader, 16, nir_op_iadd) == 2);
   CHECK(count_alu_op(b.shader, nir_op_imul) == 2);

   nir_intrinsic_instr *atom = find_first_global_atomic_agx(b.shader);
   CHECK(atom != NULL && nir_intrinsic_sign_extend(atom));

   ralloc_free(b.shader);
}

static void
test_idempotent_uniform_val_zero_reduction(void)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_imin, nir_atomic_op_imax, nir_atomic_op_umin,
      nir_atomic_op_umax, nir_atomic_op_iand, nir_atomic_op_ior,
      nir_atomic_op_xchg,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "idemp_uniform");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uval = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *idx = nir_load_subgroup_invocation(&b);

      nir_global_atomic_agx(&b, 32, base, idx, uval,
                            .access = ACCESS_COHERENT, .atomic_op = ops[i]);

      CHECK(agx_nir_opt_divergent_atomics(b.shader));
      nir_validate_shader(b.shader, "idemp_uniform");

      /* Uniform-value idempotent ops need zero ballot, zero popcnt, zero
       * value reduction, and pass the original uniform value directly. */
      CHECK(count_intrinsic(b.shader, nir_intrinsic_global_atomic_agx) == 1);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 0);
      CHECK(count_alu_op(b.shader, nir_op_bit_count) == 0);
      CHECK(count_reduce_bitsize(b.shader, 32, nir_op_iadd) == 2);

      nir_intrinsic_instr *atom = find_first_global_atomic_agx(b.shader);
      CHECK(atom != NULL && atom->src[2].ssa == uval);

      ralloc_free(b.shader);
   }
}

static void
test_divergent_val_reduces_with_exact_op(void)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_imax,
      nir_atomic_op_umin, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div_val");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *val = nir_iadd_imm(&b, lane, 17);

      nir_global_atomic_agx(&b, 32, base, lane, val,
                            .access = ACCESS_COHERENT, .atomic_op = ops[i]);

      CHECK(agx_nir_opt_divergent_atomics(b.shader));
      nir_validate_shader(b.shader, "div_val");

      CHECK(count_intrinsic(b.shader, nir_intrinsic_global_atomic_agx) == 1);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 0);
      unsigned expected_red = (ops[i] == nir_atomic_op_iadd) ? 4 : 2;
      CHECK(count_reduce_bitsize(b.shader, 32, nir_atomic_op_to_alu(ops[i])) ==
            expected_red);

      ralloc_free(b.shader);
   }
}

static void
test_negative_guards(void)
{
   /* 1. Live return value must stay untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_live_ret");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *ret = nir_global_atomic_agx(
         &b, 32, base, lane, nir_imm_int(&b, 1),
         .atomic_op = nir_atomic_op_iadd);
      nir_store_agx(&b, ret, base, lane, .format = PIPE_FORMAT_R32_UINT);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Uniform address must stay untouched (owned by nir_opt_uniform_atomics). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_uniform_addr");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uidx = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_global_atomic_agx(&b, 32, base, uidx, nir_imm_int(&b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Volatile atomic must stay untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_volatile");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_global_atomic_agx(&b, 32, base, lane, nir_imm_int(&b, 1),
                            .access = ACCESS_COHERENT | ACCESS_VOLATILE,
                            .atomic_op = nir_atomic_op_iadd);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Unsupported ops: divergent xchg, fadd, fmin, fmax, and 64-bit iadd. */
   {
      static const nir_atomic_op bad_ops[] = {
         nir_atomic_op_xchg, nir_atomic_op_fadd, nir_atomic_op_fmin,
         nir_atomic_op_fmax,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(bad_ops); ++i) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "neg_bad_op");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_global_atomic_agx(&b, 32, base, lane, lane,
                               .atomic_op = bad_ops[i]);
         CHECK(!agx_nir_opt_divergent_atomics(b.shader));
         ralloc_free(b.shader);
      }

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_64bit");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_global_atomic_agx(&b, 64, base, lane, nir_imm_int64(&b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. 1x1x1 workgroup must stay untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_wg1");
      b.shader->info.workgroup_size[0] = 1;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_global_atomic_agx(&b, 32, base, lane, nir_imm_int(&b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }

   /* 6. Already single-lane guarded blocks (elect, active_id == 0, lane == 0). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_single_lane");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *cond;
      if (mode == 0) {
         cond = nir_elect(&b, 1);
      } else if (mode == 1) {
         cond = nir_ieq_imm(
            &b, nir_load_active_subgroup_invocation_agx(&b, 16), 0);
      } else {
         cond = nir_ieq_imm(&b, lane, 0);
      }
      nir_push_if(&b, cond);
      nir_global_atomic_agx(&b, 32, base, lane, nir_imm_int(&b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
      CHECK(!agx_nir_opt_divergent_atomics(b.shader));
      ralloc_free(b.shader);
   }
}

/* -------------------------------------------------------------------------
 * 32-lane SIMT bit-exact equivalence + dynamic atomic count verification
 * ------------------------------------------------------------------------- */

enum sim_addr_mode {
   SIM_ADDR_U16_NARROW,
   SIM_ADDR_I16_UOFF,
   SIM_ADDR_U32,
   SIM_ADDR_DIV_BASE64,
};

enum sim_val_mode {
   SIM_VAL_CONST_1,
   SIM_VAL_UNIFORM,
   SIM_VAL_DIVERGENT,
};

static nir_shader *
build_sim_shader(nir_atomic_op op, enum sim_addr_mode amode,
                 enum sim_val_mode vmode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sim_atomic");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ubase = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *uoff = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *base = ubase;
   nir_def *idx;
   bool sext = false;

   if (amode == SIM_ADDR_U16_NARROW) {
      nir_def *i16 = nir_load_scratch(&b, 1, 16, nir_imm_int(&b, 0),
                                      .align_mul = 4);
      idx = nir_u2u32(&b, i16);
   } else if (amode == SIM_ADDR_I16_UOFF) {
      nir_def *i16 = nir_load_scratch(&b, 1, 16, nir_imm_int(&b, 0),
                                      .align_mul = 4);
      idx = nir_iadd(&b, nir_i2i32(&b, i16), uoff);
      sext = true;
   } else if (amode == SIM_ADDR_U32) {
      idx = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
   } else {
      base = nir_load_scratch(&b, 1, 64, nir_imm_int(&b, 0), .align_mul = 16);
      idx = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
   }

   nir_def *val;
   if (vmode == SIM_VAL_CONST_1) {
      val = nir_imm_int(&b, 1);
   } else if (vmode == SIM_VAL_UNIFORM) {
      val = uoff;
   } else {
      val = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 8);
   }

   nir_global_atomic_agx(&b, 32, base, idx, val,
                         .access = ACCESS_COHERENT, .atomic_op = op,
                         .sign_extend = sext);
   return b.shader;
}

static void
test_sim_equivalence_matrix(void)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_imax,
      nir_atomic_op_umin, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
   };

   static const uint32_t masks[] = {
      0xffffffffu, /* full subgroup */
      0x00000001u, /* single lane 0 */
      0x00020000u, /* single lane 17 */
      0xaaaaaaaau, /* odd lanes */
      0xf0000000u, /* top 4 lanes */
      0x80000001u, /* lane 0 + lane 31 */
      0x00ffff00u, /* middle 16 lanes */
   };

   for (unsigned oi = 0; oi < ARRAY_SIZE(ops); ++oi) {
      for (unsigned am = 0; am < 4; ++am) {
         for (unsigned vm = 0; vm < 3; ++vm) {
            if (ops[oi] == nir_atomic_op_xchg && vm == SIM_VAL_DIVERGENT)
               continue;

            nir_shader *ref =
               build_sim_shader(ops[oi], (enum sim_addr_mode)am,
                                (enum sim_val_mode)vm);
            nir_shader *opt = nir_shader_clone(NULL, ref);
            CHECK(agx_nir_opt_divergent_atomics(opt));
            nir_validate_shader(opt, "sim_opt");

            /* 6 address distributions:
             * 0: all same (32 -> 1)
             * 1: 16 + 16 (32 -> 2)
             * 2: lane 0 outlier + 31 shared (32 -> 2!)
             * 3: 31 shared + lane 31 outlier (32 -> 2!)
             * 4: 4 x 8 groups (32 -> 18)
             * 5: 32 distinct addresses (32 -> 32)
             */
            for (unsigned dist = 0; dist < 6; ++dist) {
               for (unsigned mi = 0; mi < ARRAY_SIZE(masks); ++mi) {
                  struct sim_state s_ref = {0};
                  struct sim_state s_opt = {0};
                  s_ref.uniform_base = 64;
                  s_ref.uniform_u32 = 0x13572468u;
                  for (unsigned w = 0; w < SIM_MEM_WORDS; ++w)
                     s_ref.mem[w] = 0x80000000u ^ (w * 0x01010101u + 0x12345u);

                  for (unsigned l = 0; l < 32; ++l) {
                     uint32_t bin;
                     if (dist == 0)
                        bin = 5;
                     else if (dist == 1)
                        bin = (l < 16) ? 7 : 19;
                     else if (dist == 2)
                        bin = (l == 0) ? 3 : 27;
                     else if (dist == 3)
                        bin = (l == 31) ? 3 : 27;
                     else if (dist == 4)
                        bin = 10 + (l & 3u);
                     else
                        bin = 40 + l;

                     s_ref.lane_idx[l] = bin;
                     /* Exercise signed negatives, high bits, and zeros. */
                     s_ref.lane_val[l] =
                        (l == 5) ? 0u
                                 : ((l & 1u) ? (0xfffffff0u - l * 13u)
                                             : (0x00010003u * (l + 1u)));
                     s_ref.lane_base[l] =
                        (am == SIM_ADDR_DIV_BASE64)
                           ? (64ull + ((uint64_t)(bin & 3u) << 5))
                           : 64ull;
                  }
                  s_opt = s_ref;

                  sim_run(ref, &s_ref, masks[mi]);
                  sim_run(opt, &s_opt, masks[mi]);

                  if (memcmp(s_ref.mem, s_opt.mem, sizeof(s_ref.mem)) != 0) {
                     fprintf(stderr,
                             "SIM mismatch: op=%u am=%u vm=%u dist=%u mask=0x%x\n",
                             oi, am, vm, dist, masks[mi]);
                     failures++;
                  }

                  /* Verify dynamic atomic count reductions on full mask. */
                  if (masks[mi] == 0xffffffffu) {
                     const bool even_uniform_xor =
                        ops[oi] == nir_atomic_op_ixor &&
                        vm != SIM_VAL_DIVERGENT;
                     if (dist == 0) {
                        CHECK(s_opt.atomic_lane_ops ==
                              (even_uniform_xor ? 0u : 1u));
                        CHECK(s_opt.atomic_wave_ops ==
                              (even_uniform_xor ? 0u : 1u));
                     } else if (dist == 1) {
                        /* 16 + 16: both groups even. */
                        CHECK(s_opt.atomic_lane_ops ==
                              (even_uniform_xor ? 0u : 2u));
                        CHECK(s_opt.atomic_wave_ops ==
                              (even_uniform_xor ? 0u : 1u));
                     } else if (dist == 2 || dist == 3) {
                        /* 1 + 31: both groups odd -> 2 parallel atomics in 1 wave! */
                        CHECK(s_opt.atomic_lane_ops == 2u);
                        CHECK(s_opt.atomic_wave_ops == 1u);
                     } else if (dist == 4) {
                        /* 4 x 8: Peel 1 (8) + Peel 2 (8) + 16 remaining. */
                        CHECK(s_opt.atomic_lane_ops ==
                              (even_uniform_xor ? 16u : 18u));
                        CHECK(s_opt.atomic_wave_ops == 1u);
                     } else if (dist == 5) {
                        /* 32 distinct: all 32 fire in 1 parallel wave. */
                        CHECK(s_opt.atomic_lane_ops == 32u);
                        CHECK(s_opt.atomic_wave_ops == 1u);
                     }
                  }
               }
            }

            ralloc_free(ref);
            ralloc_free(opt);
         }
      }
   }
}

/* -------------------------------------------------------------------------
 * Divergent-loop-exit use-site divergence regressions
 * ------------------------------------------------------------------------- */

static nir_def *
build_divergent_loop_exit_counter(nir_builder *b, nir_def *target)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_loop *loop = nir_push_loop(b);
   nir_block *preheader = nir_cf_node_cf_tree_prev(&loop->cf_node);

   nir_phi_instr *counter_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&counter_phi->instr, &counter_phi->def, 1, 32);
   nir_phi_instr_add_src(counter_phi, preheader, zero);

   nir_def *counter = &counter_phi->def;
   nir_push_if(b, nir_ieq(b, counter, target));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);

   nir_def *next = nir_iadd_imm(b, counter, 1);
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(counter_phi, latch, next);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                    &counter_phi->instr);
   return counter;
}

static void
test_divergent_loop_exit_index_key(void)
{
   static const uint32_t masks[] = {
      0xffffffffu,
      0x0000000fu, /* lanes 0..3 share u2u16(lane >> 2) == 0, differ by counter */
      0x0f0f0f0fu,
      0xaaaaaaaau,
   };

   /* Test iadd (both operand orders), isub, and ixor with a counter defined
    * uniformly inside a loop that lanes exit after (lane & 3) rounds. */
   for (unsigned variant = 0; variant < 4; ++variant) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div_loop_exit_key");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *counter =
         build_divergent_loop_exit_counter(&b, nir_iand_imm(&b, lane, 3));

      nir_def *idx16 = nir_u2u16(&b, nir_ushr_imm(&b, lane, 2));
      nir_def *ext = nir_u2u32(&b, idx16);
      nir_def *idx32;
      if (variant == 0)
         idx32 = nir_iadd(&b, ext, counter);
      else if (variant == 1)
         idx32 = nir_iadd(&b, counter, ext);
      else if (variant == 2)
         idx32 = nir_isub(&b, ext, counter);
      else
         idx32 = nir_ixor(&b, ext, counter);

      nir_global_atomic_agx(&b, 32, base, idx32, nir_imm_int(&b, 1),
                            .access = ACCESS_COHERENT,
                            .atomic_op = nir_atomic_op_iadd,
                            .sign_extend = false);

      nir_shader *ref = b.shader;
      nir_validate_shader(ref, "div_loop_exit_key_ref");

      /* Confirm this reproducer genuinely exercises def-uniform / use-divergent. */
      nir_divergence_analysis(ref);
      nir_intrinsic_instr *ref_atom = find_first_global_atomic_agx(ref);
      CHECK(ref_atom != NULL);
      CHECK(!counter->divergent);
      CHECK(nir_def_is_divergent_at_use_block(counter, ref_atom->instr.block));

      nir_shader *opt = nir_shader_clone(NULL, ref);
      CHECK(agx_nir_opt_divergent_atomics(opt));
      nir_validate_shader(opt, "div_loop_exit_key_opt");

      /* Must NOT drop counter and narrow to 16-bit key. */
      CHECK(count_intrinsic(opt, nir_intrinsic_global_atomic_agx) == 1);
      CHECK(count_reduce_bitsize(opt, 16, nir_op_iadd) == 0);
      CHECK(count_reduce_bitsize(opt, 32, nir_op_iadd) == 2);

      for (unsigned mi = 0; mi < ARRAY_SIZE(masks); ++mi) {
         struct sim_state s_ref = {0};
         struct sim_state s_opt = {0};
         s_ref.uniform_base = 0;
         s_opt = s_ref;

         sim_run(ref, &s_ref, masks[mi]);
         sim_run(opt, &s_opt, masks[mi]);

         if (memcmp(s_ref.mem, s_opt.mem, sizeof(s_ref.mem)) != 0) {
            fprintf(stderr,
                    "SIM mismatch in div_loop_exit_key: variant=%u mask=0x%x\n",
                    variant, masks[mi]);
            failures++;
         }

         if (variant == 0 && masks[mi] == 0x0000000fu) {
            /* Lanes 0..3 must hit indices 0, 1, 2, 3 with +1 each (never +4 on 0). */
            CHECK(s_opt.mem[0] == 1u);
            CHECK(s_opt.mem[1] == 1u);
            CHECK(s_opt.mem[2] == 1u);
            CHECK(s_opt.mem[3] == 1u);
         }
      }

      ralloc_free(ref);
      ralloc_free(opt);
   }

   /* Positive companion: when the atomic is INSIDE the loop (same loop as the
    * counter), counter IS uniform at the use block so 16-bit narrowing remains
    * legal and bit-exact. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "in_loop_uniform_counter");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *target = nir_iand_imm(&b, lane, 3);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *preheader = nir_cf_node_cf_tree_prev(&loop->cf_node);
      nir_phi_instr *counter_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&counter_phi->instr, &counter_phi->def, 1, 32);
      nir_phi_instr_add_src(counter_phi, preheader, zero);

      nir_def *counter = &counter_phi->def;
      nir_def *idx16 = nir_u2u16(&b, nir_ushr_imm(&b, lane, 2));
      nir_def *idx32 = nir_iadd(&b, nir_u2u32(&b, idx16), counter);
      nir_global_atomic_agx(&b, 32, base, idx32, nir_imm_int(&b, 1),
                            .access = ACCESS_COHERENT,
                            .atomic_op = nir_atomic_op_iadd,
                            .sign_extend = false);

      nir_push_if(&b, nir_ieq(&b, counter, target));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next = nir_iadd_imm(&b, counter, 1);
      nir_phi_instr_add_src(counter_phi, nir_loop_last_block(loop), next);
      nir_pop_loop(&b, loop);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &counter_phi->instr);

      nir_shader *ref = b.shader;
      nir_shader *opt = nir_shader_clone(NULL, ref);
      CHECK(agx_nir_opt_divergent_atomics(opt));
      nir_validate_shader(opt, "in_loop_uniform_counter_opt");
      CHECK(count_reduce_bitsize(opt, 16, nir_op_iadd) == 2);
      CHECK(count_reduce_bitsize(opt, 32, nir_op_iadd) == 0);

      struct sim_state s_ref = {0};
      struct sim_state s_opt = {0};
      sim_run(ref, &s_ref, 0xffffffffu);
      sim_run(opt, &s_opt, 0xffffffffu);
      CHECK(memcmp(s_ref.mem, s_opt.mem, sizeof(s_ref.mem)) == 0);

      ralloc_free(ref);
      ralloc_free(opt);
   }
}

static void
test_divergent_loop_exit_single_lane_guards(void)
{
   /* Verify is_atomic_single_lane() evaluates divergence at nif's condition
    * block (and checks loop-exit execution for elect), so multi-lane guards
    * referencing a divergent-loop-exit value are NOT misclassified as single
    * lane. */
   for (unsigned mode = 0; mode < 5; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "div_loop_exit_guard");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *cond = NULL;

      if (mode == 0) {
         /* lane == counter: lanes 0..3 all satisfy it. */
         nir_def *counter =
            build_divergent_loop_exit_counter(&b, nir_iand_imm(&b, lane, 3));
         cond = nir_ieq(&b, lane, counter);
      } else if (mode == 1) {
         /* counter == lane (swapped operands): lanes 0..3 all satisfy it. */
         nir_def *counter =
            build_divergent_loop_exit_counter(&b, nir_iand_imm(&b, lane, 3));
         cond = nir_ieq(&b, counter, lane);
      } else if (mode == 2) {
         /* (lane + counter) == 3 with target = 3 - (lane & 3): lanes 0..3. */
         nir_def *target =
            nir_isub(&b, nir_imm_int(&b, 3), nir_iand_imm(&b, lane, 3));
         nir_def *counter = build_divergent_loop_exit_counter(&b, target);
         cond = nir_ieq_imm(&b, nir_iadd(&b, lane, counter), 3);
      } else if (mode == 3) {
         /* (lane << counter) == 8 with target = lane & 3: lanes 2 and 8. */
         nir_def *counter =
            build_divergent_loop_exit_counter(&b, nir_iand_imm(&b, lane, 3));
         cond = nir_ieq_imm(&b, nir_ishl(&b, lane, counter), 8);
      } else {
         /* elect() inside a divergent-exit loop: every lane breaks once
          * elected, so all 32 lanes have e == true after the loop. */
         nir_loop *loop = nir_push_loop(&b);
         nir_def *e = nir_elect(&b, 1);
         nir_push_if(&b, e);
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_pop_loop(&b, loop);
         cond = e;
      }

      nir_push_if(&b, cond);
      nir_global_atomic_agx(&b, 32, base, nir_iand_imm(&b, lane, 1),
                            nir_imm_int(&b, 1), .access = ACCESS_COHERENT,
                            .atomic_op = nir_atomic_op_iadd,
                            .sign_extend = false);
      nir_pop_if(&b, NULL);

      nir_shader *ref = b.shader;
      nir_shader *opt = nir_shader_clone(NULL, ref);
      CHECK(agx_nir_opt_divergent_atomics(opt));
      nir_validate_shader(opt, "div_loop_exit_guard_opt");

      struct sim_state s_ref = {0};
      struct sim_state s_opt = {0};
      sim_run(ref, &s_ref, 0xffffffffu);
      sim_run(opt, &s_opt, 0xffffffffu);

      if (memcmp(s_ref.mem, s_opt.mem, sizeof(s_ref.mem)) != 0) {
         fprintf(stderr, "SIM mismatch in div_loop_exit_guard: mode=%u\n",
                 mode);
         failures++;
      }
      CHECK(s_ref.atomic_lane_ops >= 2u);
      CHECK(s_opt.atomic_lane_ops <= 2u);

      ralloc_free(ref);
      ralloc_free(opt);
   }
}

/* -------------------------------------------------------------------------
 * End-to-end compile tests across AGX2, AGX3B, AGX3C, and AGX3D (G18G)
 * ------------------------------------------------------------------------- */

struct target_cfg {
   const char *name;
   enum agx_isa_encoding enc;
   bool emit_agx3d;
};

static const struct target_cfg all_targets[] = {
   {"AGX2", AGX_ISA_ENCODING_AGX2, false},
   {"AGX3B", AGX_ISA_ENCODING_AGX3B, false},
   {"AGX3C", AGX_ISA_ENCODING_AGX3C, false},
   {"AGX3D", AGX_ISA_ENCODING_AGX3C, true},
};

static unsigned
agx3_binary_count_mnemonic(const struct agx_shader_part *part,
                           const struct target_cfg *t,
                           enum agx3_mnemonic wanted)
{
   if (t->enc == AGX_ISA_ENCODING_AGX2)
      return 0;

   const bool m6 = t->emit_agx3d;
   const bool m5 = t->enc == AGX_ISA_ENCODING_AGX3C && !m6;
   const agx3_table *tbl = m6 ? &agx3d_table
                              : (m5 ? &agx3c_table : &agx3b_table);
   signed (*length_fn)(const uint8_t *, size_t, const char **) =
      m6 ? agx3d_instr_length
         : (m5 ? agx3c_instr_length : agx3b_instr_length);
   const uint8_t *code = (const uint8_t *)part->binary + part->info.main_offset;
   uint64_t f[AGX3_MAX_FIELDS];
   unsigned count = 0;
   for (size_t off = 0; off < part->info.main_size;) {
      int len = length_fn(code + off, part->info.main_size - off, NULL);
      if (len <= 0)
         break;
      if (agx3_decode(tbl, code + off, (unsigned)len, wanted, f) >= 0)
         count++;
      off += (size_t)len;
   }
   return count;
}

static bool
agx3_binary_has_mnemonic(const struct agx_shader_part *part,
                         const struct target_cfg *t,
                         enum agx3_mnemonic wanted)
{
   return agx3_binary_count_mnemonic(part, t, wanted) > 0;
}

static void
compile_and_check(nir_shader *s, const struct target_cfg *t,
                  bool expect_no_shuffle, bool expect_reduce)
{
   if (t->enc != AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir_g17p(s);
   else
      agx_preprocess_nir(s);

   struct agx_shader_key key = {0};
   key.dev.encoding = t->enc;
   key.dev.needs_g13x_coherency = U_TRISTATE_NO;
   if (s->info.stage == MESA_SHADER_FRAGMENT)
      key.fs.ignore_tib_dependencies = true;
   if (t->emit_agx3d)
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(s, &key, &part);
   if (!ok) {
      fprintf(stderr, "compile failed for %s on %s\n", s->info.name, t->name);
      failures++;
      ralloc_free(s);
      return;
   }

   CHECK(part.binary != NULL && part.info.binary_size > 0);
   CHECK(part.info.uses_global_atomics);
   CHECK(part.info.stats.spills == 0);

   if (t->enc != AGX_ISA_ENCODING_AGX2) {
      if (expect_no_shuffle) {
         CHECK(!agx3_binary_has_mnemonic(&part, t, AGX3_MN_simdbcast));
      }
      if (expect_reduce) {
         CHECK(agx3_binary_has_mnemonic(&part, t, AGX3_MN_sRediadd));
      }
   }

   free(part.binary);
   ralloc_free(s);
}

static void
test_compile_all_targets_compute(void)
{
   for (unsigned ti = 0; ti < ARRAY_SIZE(all_targets); ++ti) {
      const struct target_cfg *t = &all_targets[ti];

      /* Case 1: Texture-residency counter pattern: u2u32(idx16), iadd(1). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cs_iadd1_u16");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *idx16 = nir_u2u16(&b, nir_iand_imm(&b, gid, 0xff));
         nir_def *addr =
            nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_u2u32(&b, idx16)), 2));
         nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                           .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_iadd);
         compile_and_check(b.shader, t, true, true);
      }

      /* Case 2: Divergent value accumulation (iadd + umax + imin + ixor). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cs_div_val_ops");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *uval = nir_load_preamble(&b, 1, 32, .base = 4);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *idx = nir_iand_imm(&b, gid, 0x3f);
         nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         nir_def *val = nir_imul_imm(&b, gid, 7);

         nir_global_atomic(&b, 32, addr, val, .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_iadd);
         nir_global_atomic(&b, 32, addr, val, .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_umax);
         nir_global_atomic(&b, 32, addr, val, .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_imin);
         nir_global_atomic(&b, 32, addr, uval, .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_ixor);
         nir_global_atomic(&b, 32, addr, uval, .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_xchg);
         compile_and_check(b.shader, t, true, true);
      }

      /* Case 3: Divergent 64-bit base address. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cs_div_base64");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base_tbl = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *ptr_addr =
            nir_iadd(&b, base_tbl, nir_ishl_imm(&b, nir_u2u64(&b, gid), 3));
         nir_def *div_base =
            nir_load_global(&b, 1, 64, ptr_addr, .align_mul = 8);
         nir_global_atomic(&b, 32, div_base, nir_imm_int(&b, 1),
                           .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_iadd);
         compile_and_check(b.shader, t, true, true);
      }

      /* Case 4: Multi-arm divergent material switch (19 arms, 16-bit tex ID). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cs_switch_19arm");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *mat = nir_iand_imm(&b, gid, 31);
         nir_def *tex16 = nir_u2u16(&b, nir_ushr_imm(&b, gid, 2));

         for (unsigned arm = 0; arm < 19; ++arm) {
            nir_push_if(&b, nir_ieq_imm(&b, mat, arm));
            nir_def *idx = nir_iadd_imm(&b, nir_u2u32(&b, tex16), arm * 4);
            nir_def *addr =
               nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
            nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                              .access = ACCESS_COHERENT,
                              .atomic_op = nir_atomic_op_iadd);
            nir_pop_if(&b, NULL);
         }
         compile_and_check(b.shader, t, true, true);
      }

      /* Case 5: Divergent-loop-exit counter offset after loop. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "cs_div_loop_exit");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *counter =
            build_divergent_loop_exit_counter(&b, nir_iand_imm(&b, lane, 3));
         nir_def *idx16 = nir_u2u16(&b, nir_ushr_imm(&b, lane, 2));
         nir_def *idx = nir_iadd(&b, nir_u2u32(&b, idx16), counter);
         nir_def *addr =
            nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                           .access = ACCESS_COHERENT,
                           .atomic_op = nir_atomic_op_iadd);
         compile_and_check(b.shader, t, true, true);
      }
   }
}

static void
test_compile_all_targets_fragment(void)
{
   for (unsigned ti = 0; ti < ARRAY_SIZE(all_targets); ++ti) {
      const struct target_cfg *t = &all_targets[ti];

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_residency_umax");
      b.shader->info.writes_memory = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.fs.early_fragment_tests = true;
      b.shader->info.io_lowered = true;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *coord =
         nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
      nir_def *mip = nir_iand_imm(&b, coord, 0xf);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, coord), 2));

      nir_global_atomic(&b, 32, addr, mip, .access = ACCESS_COHERENT,
                        .atomic_op = nir_atomic_op_umax);
      nir_store_local_pixel_agx(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                                nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 0xf,
                                .format = PIPE_FORMAT_R8_UNORM);

      /* AGX3C/AGX3D exclude FS from uniform_atomics; AGX2/AGX3B coalesce it. */
      const bool expect_reduce = (t->enc == AGX_ISA_ENCODING_AGX3B);
      compile_and_check(b.shader, t, true, expect_reduce);
   }
}

static nir_def *
emit_rt_switch_18arm(nir_builder *b, nir_def *mat, nir_def *sbt_ptr,
                     nir_def *idx_ptr, nir_def *vtx_ptr, nir_def *inst_ptr,
                     nir_def *res_ptr, nir_def *inst_off, nir_def *flag,
                     unsigned lo, unsigned n)
{
   if (n == 1) {
      const enum gl_access_qualifier ro =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_RESTRICT);
      /* 16 arms load 32x3 header (+16..+24); 2 arms load two scalars (+16,+24). */
      const bool narrow_hdr = (lo == 17 || lo == 18);
      nir_def *hx, *hy, *hz;
      if (narrow_hdr) {
         hx = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, sbt_ptr, 16),
                                       .align_mul = 4);
         hz = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, sbt_ptr, 24),
                                       .align_mul = 4);
         hy = nir_imm_int(b, lo * 17);
      } else {
         nir_def *hdr =
            nir_load_global_constant(b, 3, 32, nir_iadd_imm(b, sbt_ptr, 16),
                                     .align_mul = 4);
         hx = nir_channel(b, hdr, 0);
         hy = nir_channel(b, hdr, 1);
         hz = nir_channel(b, hdr, 2);
      }

      nir_def *tex16 = nir_u2u16(b, nir_ubfe_imm(b, hx, 0, 16));
      nir_def *prim = nir_ushr_imm(b, hz, 16);

      /* Dependent index load. */
      nir_def *tri_addr =
         nir_iadd(b, idx_ptr, nir_ishl_imm(b, nir_u2u64(b, prim), 3));
      nir_def *tri =
         nir_load_global(b, 4, 16, tri_addr, .access = ro, .align_mul = 8);

      /* Guarded fire-and-forget residency counter atomic identical across all 18 arms. */
      nir_push_if(b, flag);
      nir_def *atom_addr =
         nir_iadd(b, res_ptr, nir_ishl_imm(b, nir_u2u64(b, nir_u2u32(b, tex16)), 2));
      nir_global_atomic(b, 32, atom_addr, nir_imm_int(b, 1),
                        .access = ACCESS_COHERENT,
                        .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);

      /* Post-atomic O2W rows: 17 arms load scalar at +32; arm 18 loads 32x4 at +32. */
      nir_def *inst_addr = nir_iadd(b, inst_ptr, nir_u2u64(b, inst_off));
      nir_def *r0 =
         nir_load_global(b, 4, 32, inst_addr, .access = ro, .align_mul = 16);
      nir_def *r1 = nir_load_global(b, 4, 32, nir_iadd_imm(b, inst_addr, 16),
                                    .access = ro, .align_mul = 16);
      nir_def *r2x, *r2_extra;
      if (lo == 18) {
         nir_def *r2 =
            nir_load_global(b, 4, 32, nir_iadd_imm(b, inst_addr, 32),
                            .access = ro, .align_mul = 16);
         r2x = nir_channel(b, r2, 0);
         r2_extra = nir_fadd(b, nir_channel(b, r2, 1),
                             nir_fadd(b, nir_channel(b, r2, 2),
                                      nir_channel(b, r2, 3)));
      } else {
         r2x = nir_load_global(b, 1, 32, nir_iadd_imm(b, inst_addr, 32),
                               .access = ro, .align_mul = 4);
         r2_extra = nir_imm_float(b, (float)lo * 0.25f);
      }

      /* 3 vertex normal loads + transform + normalize shared across all 18 arms. */
      nir_def *v0_addr =
         nir_iadd(b, vtx_ptr,
                  nir_ishl_imm(b, nir_u2u64(b, nir_u2u32(b, nir_channel(b, tri, 0))), 4));
      nir_def *v1_addr =
         nir_iadd(b, vtx_ptr,
                  nir_ishl_imm(b, nir_u2u64(b, nir_u2u32(b, nir_channel(b, tri, 1))), 4));
      nir_def *v0 =
         nir_load_global(b, 3, 32, v0_addr, .access = ro, .align_mul = 4);
      nir_def *v1 =
         nir_load_global(b, 3, 32, v1_addr, .access = ro, .align_mul = 4);
      nir_def *n0 = nir_fadd(b, nir_channel(b, v0, 0), nir_channel(b, v1, 0));
      nir_def *n1 = nir_fadd(b, nir_channel(b, v0, 1), nir_channel(b, v1, 1));
      nir_def *n2 = nir_fadd(b, nir_channel(b, v0, 2), nir_channel(b, v1, 2));

      nir_def *wx = nir_ffma(b, n0, nir_channel(b, r0, 0),
                             nir_ffma(b, n1, nir_channel(b, r0, 1),
                                      nir_fmul(b, n2, nir_channel(b, r0, 2))));
      nir_def *wy = nir_ffma(b, n0, nir_channel(b, r1, 0),
                             nir_ffma(b, n1, nir_channel(b, r1, 1),
                                      nir_fmul(b, n2, nir_channel(b, r1, 2))));
      nir_def *wz = nir_ffma(b, n0, r2x, nir_imm_float(b, 0.5f));
      nir_def *inv_len =
         nir_frsq(b, nir_ffma(b, wx, wx, nir_ffma(b, wy, wy, nir_fmul(b, wz, wz))));
      nir_def *shade =
         nir_fadd(b, nir_fmul(b, nir_fadd(b, wx, nir_fadd(b, wy, wz)), inv_len),
                  nir_u2f32(b, nir_u2u32(b, tex16)));

      return nir_fadd(b, nir_fmul_imm(b, shade, 1.0f + (float)lo * 0.125f),
                      nir_fadd(b, nir_u2f32(b, hy), r2_extra));
   }

   nir_push_if(b, nir_ult_imm(b, mat, lo + n / 2));
   nir_def *a = emit_rt_switch_18arm(b, mat, sbt_ptr, idx_ptr, vtx_ptr, inst_ptr,
                                     res_ptr, inst_off, flag, lo, n / 2);
   nir_push_else(b, NULL);
   nir_def *c =
      emit_rt_switch_18arm(b, mat, sbt_ptr, idx_ptr, vtx_ptr, inst_ptr, res_ptr,
                           inst_off, flag, lo + n / 2, n - n / 2);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, a, c);
}

/* End-to-end 19-arm divergent material switch (1 stub + 18 body arms):
 * verifies that pass ordering + narrow-into-wide load slicing collapse 18
 * guarded atomics into 1 cross-material coalesced atomic and hoist shared SBT
 * header slices, index loads, O2W matrix rows, and vertex loads out of the
 * switch across AGX2, AGX3B, AGX3C, and AGX3D. */
static void
test_compile_switch_19arm_hoist_and_coalesce(void)
{
   for (unsigned ti = 0; ti < ARRAY_SIZE(all_targets); ++ti) {
      const struct target_cfg *t = &all_targets[ti];

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs_rt_switch_19arm");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *sbt_base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *vtx_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *inst_ptr = nir_load_preamble(&b, 1, 64, .base = 12);
      nir_def *res_ptr = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 20);

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *mat = nir_umod_imm(&b, gid, 19);
      nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, gid, 32), 0);
      nir_def *sbt_ptr =
         nir_iadd(&b, sbt_base, nir_ishl_imm(&b, nir_u2u64(&b, mat), 6));
      nir_def *inst_off = nir_ishl_imm(&b, nir_iand_imm(&b, gid, 255), 6);

      nir_push_if(&b, nir_ieq_imm(&b, mat, 0));
      nir_def *stub = nir_imm_float(&b, 0.0f);
      nir_push_else(&b, NULL);
      nir_def *body = emit_rt_switch_18arm(&b, mat, sbt_ptr, idx_ptr, vtx_ptr,
                                           inst_ptr, res_ptr, inst_off, flag,
                                           1, 18);
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, stub, body);
      nir_store_global(&b, res,
                       nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, gid), 2)),
                       .write_mask = 1, .align_mul = 4);

      if (t->enc != AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir_g17p(b.shader);
      else
         agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {0};
      key.dev.encoding = t->enc;
      key.dev.needs_g13x_coherency = U_TRISTATE_NO;
      if (t->emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      CHECK(ok);
      if (ok) {
         CHECK(part.binary != NULL && part.info.binary_size > 0);
         CHECK(part.info.uses_global_atomics);
         CHECK(part.info.stats.spills == 0);

         if (t->enc != AGX_ISA_ENCODING_AGX2) {
            const unsigned n_atom =
               agx3_binary_count_mnemonic(&part, t, AGX3_MN_atomicdev);
            const unsigned n_sred =
               agx3_binary_count_mnemonic(&part, t, AGX3_MN_sRediadd);
            const unsigned n_lddev =
               agx3_binary_count_mnemonic(&part, t, AGX3_MN_lddev);
            const unsigned n_bcast =
               agx3_binary_count_mnemonic(&part, t, AGX3_MN_simdbcast);
            if (getenv("AGX_TEST_STATS")) {
               printf("[%s] cs_rt_switch_19arm: instrs=%u bytes=%u regs=%u "
                      "spills=%u atomicdev=%u sRediadd=%u lddev=%u bcast=%u\n",
                      t->name, part.info.stats.instrs, part.info.binary_size,
                      part.info.nr_gprs, part.info.stats.spills, n_atom, n_sred,
                      n_lddev, n_bcast);
            }
            CHECK(n_atom == 1);
            CHECK(n_sred >= 2 && n_sred <= 4);
            CHECK(n_bcast == 0);
            /* 16 surviving scalar SBT .y loads + 1 surviving O2W 32x3 + 8
             * hoisted root loads = 25 total (down from 144 before hoisting). */
            CHECK(n_lddev <= 30);
         }
         free(part.binary);
      }
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_iadd_const1_u2u32_narrowing();
   test_iadd_uniform_offset_i16_narrowing();
   test_idempotent_uniform_val_zero_reduction();
   test_divergent_val_reduces_with_exact_op();
   test_negative_guards();
   test_sim_equivalence_matrix();
   test_divergent_loop_exit_index_key();
   test_divergent_loop_exit_single_lane_guards();
   test_compile_all_targets_compute();
   test_compile_all_targets_fragment();
   test_compile_switch_19arm_hoist_and_coalesce();

   if (failures) {
      fprintf(stderr, "FAILED: %u check(s) failed\n", failures);
      return 1;
   }
   printf("PASS: agx_opt_divergent_atomics\n");
   return 0;
}
