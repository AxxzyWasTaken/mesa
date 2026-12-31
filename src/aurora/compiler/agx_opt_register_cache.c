/*
 * Copyright 2025 Valve Corporation
 * Copyright 2019-2022 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include "aurora/isa/disasm.h"
#include "util/bitset.h"
#include "util/lut.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "shader_enums.h"


#define AGX_TPS_TRACK_SLOTS 512u
#define AGX_VAL_IMM_TAG     UINT32_C(0x80000000)
#define AGX_VAL_UNI_TAG     UINT32_C(0x40000000)
#define AGX_VAL_SERIAL_MAX  UINT32_C(0x3ffffff0)

struct agx_tps_slot {
   uint32_t tps_half;
   uint32_t epoch;
   uint32_t value;
   uint16_t pending_store; /* 1-based index into pending_stores[], or 0 */
};

struct agx_pending_tps_store {
   agx_instr *instr;
   uint32_t base_half;
   uint8_t live_mask; /* bits set for halves still holding this store */
   bool read;         /* conservatively set on surviving loads / collisions */
};

static void
agx_reset_reg_epoch(uint32_t *epoch, uint32_t reg_epoch[AGX_NUM_REGS])
{
   if (++(*epoch) == 0) {
      memset(reg_epoch, 0, sizeof(uint32_t) * AGX_NUM_REGS);
      *epoch = 1;
   }
}

static void
agx_reset_tps_epoch(uint32_t *tps_epoch, struct agx_tps_slot *slots,
                    bool *tps_inited, unsigned *num_pending_stores)
{
   *num_pending_stores = 0;
   if (!*tps_inited)
      return;
   if (++(*tps_epoch) == 0) {
      memset(slots, 0, sizeof(*slots) * AGX_TPS_TRACK_SLOTS);
      *tps_epoch = 1;
   }
}

static uint32_t
agx_tps_lookup(const struct agx_tps_slot *slots, bool tps_inited,
               uint32_t tps_epoch, uint32_t tps_half)
{
   if (!tps_inited)
      return 0;
   const struct agx_tps_slot *e = &slots[tps_half & (AGX_TPS_TRACK_SLOTS - 1)];
   return (e->epoch == tps_epoch && e->tps_half == tps_half) ? e->value : 0;
}

static void
agx_tps_mark_read(const struct agx_tps_slot *slots, bool tps_inited,
                  uint32_t tps_epoch, uint32_t tps_half,
                  struct agx_pending_tps_store *pending, unsigned num_pending)
{
   if (!tps_inited)
      return;
   const struct agx_tps_slot *e = &slots[tps_half & (AGX_TPS_TRACK_SLOTS - 1)];
   if (e->epoch == tps_epoch && e->tps_half == tps_half &&
       e->pending_store > 0 && e->pending_store <= num_pending) {
      pending[e->pending_store - 1].read = true;
   }
}

static void
agx_tps_store(struct agx_tps_slot *slots, bool *tps_inited, uint32_t tps_epoch,
              uint32_t tps_half, uint32_t val, bool is_write,
              uint16_t new_pending_store, struct agx_pending_tps_store *pending,
              unsigned num_pending)
{
   if (!*tps_inited) {
      memset(slots, 0, sizeof(*slots) * AGX_TPS_TRACK_SLOTS);
      *tps_inited = true;
   }
   struct agx_tps_slot *e = &slots[tps_half & (AGX_TPS_TRACK_SLOTS - 1)];
   if (e->epoch == tps_epoch && e->pending_store > 0 &&
       e->pending_store <= num_pending) {
      struct agx_pending_tps_store *ps = &pending[e->pending_store - 1];
      if (is_write && e->tps_half == tps_half) {
         assert(tps_half >= ps->base_half && (tps_half - ps->base_half) < 2u);
         ps->live_mask &= ~(uint8_t)(1u << (tps_half - ps->base_half));
         if (!ps->read && ps->live_mask == 0 && ps->instr != NULL) {
            agx_remove_instruction(ps->instr);
            ps->instr = NULL;
         }
      } else {
         /* Hash collision or non-write update: preserve the earlier store. */
         ps->read = true;
      }
   }
   e->tps_half = tps_half;
   e->epoch = tps_epoch;
   e->value = val;
   e->pending_store = new_pending_store;
}

static bool
agx_is_static_scalar_stack_op(const agx_instr *I, bool *is_store,
                              uint32_t *tps_half_out, unsigned *count_out)
{
   const bool store = I->op == AGX_OPCODE_STACK_STORE;
   if (!store && I->op != AGX_OPCODE_STACK_LOAD)
      return false;
   if (I->nr_dests != (store ? 0 : 1) || I->nr_srcs != (store ? 2 : 1) ||
       I->memory_is_packed || I->mask != 1)
      return false;

   unsigned count;
   if (I->format == AGX_FORMAT_I16)
      count = 1;
   else if (I->format == AGX_FORMAT_I32)
      count = 2;
   else
      return false;

   const agx_index data = store ? I->src[0] : I->dest[0];
   const agx_index off = I->src[store ? 1 : 0];
   if (data.type != AGX_INDEX_REGISTER || data.memory || data.abs || data.neg ||
       data.size != (count == 2 ? AGX_SIZE_32 : AGX_SIZE_16) ||
       agx_channels(data) != 1 || (count == 2 && (data.value & 1)) ||
       data.value + count > AGX_NUM_REGS)
      return false;

   if (off.type != AGX_INDEX_IMMEDIATE || off.memory || off.neg ||
       (off.value & (count == 2 ? 3u : 1u)))
      return false;

   *is_store = store;
   *tps_half_out = off.value >> 1;
   *count_out = count;
   return true;
}

static bool
agx_op_preserves_tps(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_IMAGE_WRITE:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_ST_TILE:
   case AGX_OPCODE_ST_VARY:
   case AGX_OPCODE_ST_VARY_MUL_AGX3:
   case AGX_OPCODE_ST_VARY_FMA_AGX3:
   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
   case AGX_OPCODE_LDCF:
   case AGX_OPCODE_GET_SR:
   case AGX_OPCODE_GET_SR_COVERAGE:
   case AGX_OPCODE_GET_SR_BARRIER:
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
   case AGX_OPCODE_GET_COVERAGE_1X_AGX3:
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_SAMPLE_MASK_AGX3:
   case AGX_OPCODE_ZS_EMIT:
   case AGX_OPCODE_ZS_EMIT_AGX3:
   case AGX_OPCODE_SIGNAL_PIX:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
   case AGX_OPCODE_MEMORY_BARRIER:
   case AGX_OPCODE_FLUSH_MEMORY_TO_TEXTURE:
   case AGX_OPCODE_MATMAD8_AGX3:
   case AGX_OPCODE_MATMAD16_AGX3:
   case AGX_OPCODE_WAIT:
   case AGX_OPCODE_WAIT_PIX:
   case AGX_OPCODE_UNIT_TEST:
      return true;
   default:
      return false;
   }
}

/* Evaluate a 4-bit LUT2 truth table on two 16-bit immediate values. */
static uint16_t
agx_eval_bitop16(uint8_t tt, uint16_t a, uint16_t b)
{
   uint16_t out = 0;
   if (tt & 0x1u)
      out |= (uint16_t)(~a & ~b);
   if (tt & 0x2u)
      out |= (uint16_t)(a & ~b);
   if (tt & 0x4u)
      out |= (uint16_t)(~a & b);
   if (tt & 0x8u)
      out |= (uint16_t)(a & b);
   return out;
}

/* Reduce one 16-bit half of a BITOP with truth table `tt` and tracked value
 * tokens `v0` (a) and `v1` (b). Returns 0 when the result cannot be represented
 * as a known immediate or an existing value token.
 */
static uint32_t
agx_eval_bitop_half(uint8_t tt, uint32_t v0, uint32_t v1)
{
   tt &= 0xfu;
   if (tt == 0x0u)
      return AGX_VAL_IMM_TAG | 0u;
   if (tt == 0xfu)
      return AGX_VAL_IMM_TAG | 0xffffu;
   if (tt == UTIL_LUT2(a))
      return v0;
   if (tt == UTIL_LUT2(b))
      return v1;

   const bool imm0 = (v0 & AGX_VAL_IMM_TAG) != 0;
   const bool imm1 = (v1 & AGX_VAL_IMM_TAG) != 0;
   if (tt == UTIL_LUT2(~a))
      return imm0 ? (AGX_VAL_IMM_TAG | (uint16_t)(~v0 & 0xffffu)) : 0;
   if (tt == UTIL_LUT2(~b))
      return imm1 ? (AGX_VAL_IMM_TAG | (uint16_t)(~v1 & 0xffffu)) : 0;
   if (imm0 && imm1) {
      return AGX_VAL_IMM_TAG |
             agx_eval_bitop16(tt, (uint16_t)(v0 & 0xffffu),
                              (uint16_t)(v1 & 0xffffu));
   }

   if (imm1) {
      const uint16_t bval = (uint16_t)(v1 & 0xffffu);
      if (bval == 0u || bval == 0xffffu) {
         const uint8_t pair = (bval == 0u) ? (tt & 0x3u) : ((tt >> 2) & 0x3u);
         if (pair == 0x0u)
            return AGX_VAL_IMM_TAG | 0u;
         if (pair == 0x3u)
            return AGX_VAL_IMM_TAG | 0xffffu;
         if (pair == 0x2u)
            return v0;
      }
   }

   if (imm0) {
      const uint16_t aval = (uint16_t)(v0 & 0xffffu);
      if (aval == 0u || aval == 0xffffu) {
         const uint8_t b0 = (aval == 0u) ? (tt & 0x1u) : ((tt >> 1) & 0x1u);
         const uint8_t b1 =
            (aval == 0u) ? ((tt >> 2) & 0x1u) : ((tt >> 3) & 0x1u);
         if (!b0 && !b1)
            return AGX_VAL_IMM_TAG | 0u;
         if (b0 && b1)
            return AGX_VAL_IMM_TAG | 0xffffu;
         if (!b0 && b1)
            return v1;
      }
   }

   if (v0 != 0 && v0 == v1) {
      const uint8_t b0 = tt & 0x1u;
      const uint8_t b1 = (tt >> 3) & 0x1u;
      if (!b0 && !b1)
         return AGX_VAL_IMM_TAG | 0u;
      if (b0 && b1)
         return AGX_VAL_IMM_TAG | 0xffffu;
      if (!b0 && b1)
         return v0;
   }

   return 0;
}

static bool
agx_resolve_plain_src(const agx_index src, enum agx_size dst_size,
                      unsigned count, uint32_t *serial, uint32_t epoch,
                      uint32_t reg_epoch[AGX_NUM_REGS],
                      uint32_t value[AGX_NUM_REGS], uint32_t out[4])
{
   if (src.memory || src.abs || src.neg || count == 0 || count > 4)
      return false;

   if (src.type == AGX_INDEX_IMMEDIATE) {
      if (count > 2 || src.value > 0xffffu)
         return false;
      out[0] = AGX_VAL_IMM_TAG | src.value;
      if (count == 2)
         out[1] = AGX_VAL_IMM_TAG | 0u;
      return true;
   }

   if (src.size != dst_size || agx_index_size_16(src) != count)
      return false;

   if (src.type == AGX_INDEX_REGISTER && src.value + count <= AGX_NUM_REGS) {
      for (unsigned c = 0; c < count; ++c) {
         unsigned sr = src.value + c;
         if (reg_epoch[sr] != epoch || !value[sr]) {
            value[sr] = ++(*serial);
            reg_epoch[sr] = epoch;
         }
         out[c] = value[sr];
      }
      return true;
   }

   if (src.type == AGX_INDEX_UNIFORM && src.value + count <= 512) {
      for (unsigned c = 0; c < count; ++c)
         out[c] = AGX_VAL_UNI_TAG | (src.value + c);
      return true;
   }

   return false;
}

/* Remove bit-identical physical overwrites and forward/eliminate redundant
 * block-local static TPS spill/fill accesses after allocation. The cache pass
 * below recomputes all post-RA liveness and use hints. */
static void
agx_remove_redundant_physical_copies(agx_context *ctx)
{
   if (ctx->is_preamble)
      return;

   /* AGX2 inserts scoreboard waits (agx_insert_waits) before this pass, so
    * forwarding an in-flight async STACK_LOAD into a synchronous register copy
    * would read its destination before the matching WAIT. On AGX3, waits are
    * computed later during agx3_pack_binary(). */
   const bool track_tps = agx_isa_is_agx3(ctx->key->dev.encoding);
   uint32_t serial = 0;
   uint32_t epoch = 1;
   uint32_t tps_epoch = 1;
   uint32_t reg_epoch[AGX_NUM_REGS] = {0};
   uint32_t value[AGX_NUM_REGS];
   struct agx_tps_slot tps_slots[AGX_TPS_TRACK_SLOTS];
   struct agx_pending_tps_store pending_stores[AGX_TPS_TRACK_SLOTS];
   unsigned num_pending_stores = 0;
   bool tps_inited = false;

   agx_foreach_block(ctx, block) {
      agx_reset_reg_epoch(&epoch, reg_epoch);
      agx_reset_tps_epoch(&tps_epoch, tps_slots, &tps_inited,
                          &num_pending_stores);

      agx_foreach_instr_in_block_safe(block, I) {
         if (serial >= AGX_VAL_SERIAL_MAX) {
            agx_reset_reg_epoch(&epoch, reg_epoch);
            agx_reset_tps_epoch(&tps_epoch, tps_slots, &tps_inited,
                                &num_pending_stores);
            serial = 0;
         }

         bool stack_is_store = false;
         uint32_t tps_half = 0;
         unsigned stack_count = 0;
         if (track_tps &&
             agx_is_static_scalar_stack_op(I, &stack_is_store, &tps_half,
                                           &stack_count)) {
            if (stack_is_store) {
               const agx_index src = I->src[0];
               uint32_t src_val[2];
               bool redundant = true;
               for (unsigned c = 0; c < stack_count; ++c) {
                  unsigned sr = src.value + c;
                  if (reg_epoch[sr] != epoch || !value[sr]) {
                     value[sr] = ++serial;
                     reg_epoch[sr] = epoch;
                  }
                  src_val[c] = value[sr];
                  if (agx_tps_lookup(tps_slots, tps_inited, tps_epoch,
                                     tps_half + c) != src_val[c])
                     redundant = false;
               }
               if (redundant) {
                  agx_remove_instruction(I);
                  continue;
               }
               uint16_t new_pending_id = 0;
               if (num_pending_stores < AGX_TPS_TRACK_SLOTS) {
                  new_pending_id = (uint16_t)(++num_pending_stores);
                  pending_stores[new_pending_id - 1] =
                     (struct agx_pending_tps_store){
                        .instr = I,
                        .base_half = tps_half,
                        .live_mask = (uint8_t)BITFIELD_MASK(stack_count),
                        .read = false,
                     };
               }
               for (unsigned c = 0; c < stack_count; ++c) {
                  agx_tps_store(tps_slots, &tps_inited, tps_epoch, tps_half + c,
                                src_val[c], true, new_pending_id,
                                pending_stores, num_pending_stores);
               }
               continue;
            }

            /* Static scalar STACK_LOAD. */
            const agx_index dst = I->dest[0];
            uint32_t tps_val[2];
            bool all_known = true;
            for (unsigned c = 0; c < stack_count; ++c) {
               tps_val[c] = agx_tps_lookup(tps_slots, tps_inited, tps_epoch,
                                           tps_half + c);
               if (!tps_val[c])
                  all_known = false;
            }

            const bool tex_staged = I->agx3_tex_coord_stage ||
                                    I->agx3_tex_coord_component ||
                                    I->agx3_tex_coord_start ||
                                    I->agx3_inline_stage;
            if (all_known && !tex_staged) {
               /* 1. Redundant self-load: destination already holds this value. */
               bool same_dst = true;
               for (unsigned c = 0; c < stack_count; ++c) {
                  unsigned dr = dst.value + c;
                  if (reg_epoch[dr] != epoch || value[dr] != tps_val[c]) {
                     same_dst = false;
                     break;
                  }
               }
               if (same_dst) {
                  agx_remove_instruction(I);
                  continue;
               }

               /* 2. Forward known immediate stored to TPS -> MOV_IMM. */
               bool all_imm = true;
               for (unsigned c = 0; c < stack_count; ++c) {
                  if (!(tps_val[c] & AGX_VAL_IMM_TAG))
                     all_imm = false;
               }
               if (all_imm) {
                  uint64_t imm = tps_val[0] & 0xffffu;
                  if (stack_count == 2)
                     imm |= (uint64_t)(tps_val[1] & 0xffffu) << 16;
                  agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
                  agx_mov_imm_to(&b, agx_register(dst.value, dst.size), imm);
                  agx_remove_instruction(I);
                  for (unsigned c = 0; c < stack_count; ++c) {
                     unsigned dr = dst.value + c;
                     value[dr] = tps_val[c];
                     reg_epoch[dr] = epoch;
                  }
                  continue;
               }

               /* 3. Forward contiguous uniform stored to TPS -> uniform copy. */
               if (tps_val[0] & AGX_VAL_UNI_TAG) {
                  const uint32_t u = tps_val[0] & ~AGX_VAL_UNI_TAG;
                  const bool uni_ok =
                     stack_count == 1
                        ? (u < 512)
                        : ((u & 1) == 0 && u + 2 <= 512 &&
                           tps_val[1] == (AGX_VAL_UNI_TAG | (u + 1)));
                  if (uni_ok) {
                     agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
                     agx_bitop_to(&b, agx_register(dst.value, dst.size),
                                  agx_uniform(u, dst.size), agx_zero(),
                                  UTIL_LUT2(a));
                     agx_remove_instruction(I);
                     for (unsigned c = 0; c < stack_count; ++c) {
                        unsigned dr = dst.value + c;
                        value[dr] = tps_val[c];
                        reg_epoch[dr] = epoch;
                     }
                     continue;
                  }
               }

               /* 4. Forward from another live physical register -> reg copy. */
               {
                  unsigned match_sr = AGX_NUM_REGS;
                  for (unsigned sr = 0; sr + stack_count <= AGX_NUM_REGS;
                       sr += stack_count) {
                     bool match = true;
                     for (unsigned c = 0; c < stack_count; ++c) {
                        if (reg_epoch[sr + c] != epoch ||
                            value[sr + c] != tps_val[c]) {
                           match = false;
                           break;
                        }
                     }
                     if (match) {
                        match_sr = sr;
                        break;
                     }
                  }
                  if (match_sr < AGX_NUM_REGS) {
                     agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
                     agx_bitop_to(&b, agx_register(dst.value, dst.size),
                                  agx_register(match_sr, dst.size), agx_zero(),
                                  UTIL_LUT2(a));
                     agx_remove_instruction(I);
                     for (unsigned c = 0; c < stack_count; ++c) {
                        unsigned dr = dst.value + c;
                        value[dr] = tps_val[c];
                        reg_epoch[dr] = epoch;
                     }
                     continue;
                  }
               }
            }

            /* Surviving STACK_LOAD: bind destination and TPS half-slots. */
            for (unsigned c = 0; c < stack_count; ++c) {
               agx_tps_mark_read(tps_slots, tps_inited, tps_epoch, tps_half + c,
                                 pending_stores, num_pending_stores);
               uint32_t v = tps_val[c];
               if (!v) {
                  v = ++serial;
                  agx_tps_store(tps_slots, &tps_inited, tps_epoch, tps_half + c,
                                v, false, 0, pending_stores,
                                num_pending_stores);
               }
               unsigned dr = dst.value + c;
               value[dr] = v;
               reg_epoch[dr] = epoch;
            }
            continue;
         }

         /* Non-TPS device/local/image stores and pure staging/publication ops
          * write no physical GPRs and never touch TPS. */
         if (track_tps &&
             (I->op == AGX_OPCODE_DEVICE_STORE ||
              I->op == AGX_OPCODE_LOCAL_STORE ||
              I->op == AGX_OPCODE_IMAGE_WRITE ||
              I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 ||
              I->op == AGX_OPCODE_ST_VARY ||
              I->op == AGX_OPCODE_ST_VARY_MUL_AGX3 ||
              I->op == AGX_OPCODE_ST_VARY_FMA_AGX3)) {
            continue;
         }

         /* Non-TPS loads, safe texture/image reads, and scalar input reads
          * write only their explicit destination registers and never alias TPS.
          * Cube samples, 2D-MS-array fetches, runtime-offset 2D-array samples,
          * and min-LOD samples may clobber undeclared scratch GPRs during
          * packing, so keep resetting the physical-copy table across those. */
         const bool safe_tex_read =
            ((I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             I->dim != AGX_DIM_2D_MS_ARRAY) ||
            (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             I->dim != AGX_DIM_CUBE &&
             I->dim != AGX_DIM_CUBE_ARRAY &&
             !(I->dim == AGX_DIM_2D_ARRAY && I->offset && !I->offset_xyz) &&
             I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS_MIN &&
             I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
             I->lod_mode != AGX_LOD_MODE_LOD_GRAD_MIN);
         if (track_tps &&
             (I->op == AGX_OPCODE_DEVICE_LOAD ||
              I->op == AGX_OPCODE_LOCAL_LOAD ||
              safe_tex_read ||
              I->op == AGX_OPCODE_ITER ||
              I->op == AGX_OPCODE_ITERPROJ ||
              I->op == AGX_OPCODE_LDCF ||
              I->op == AGX_OPCODE_GET_SR ||
              I->op == AGX_OPCODE_LD_TILE)) {
            agx_foreach_dest(I, d) {
               const agx_index dest = I->dest[d];
               if (agx_is_null(dest))
                  continue;
               const unsigned n = agx_index_size_16(dest);
               if (dest.type != AGX_INDEX_REGISTER || dest.memory ||
                   dest.value + n > AGX_NUM_REGS) {
                  agx_reset_reg_epoch(&epoch, reg_epoch);
                  break;
               }
               for (unsigned c = 0; c < n; ++c) {
                  unsigned r = dest.value + c;
                  value[r] = ++serial;
                  reg_epoch[r] = epoch;
               }
            }
            continue;
         }

         const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
         /* Texture and image instructions can clobber undeclared physical
          * scratch GPRs during packing (for example AGX3B cube CEM scratch in
          * src[6]/+4/+6 and fixed r0/r7/r2 on immediate-descriptor cubes), so
          * always reset the physical-copy table across them. */
         if (!info->can_eliminate || !info->can_reorder ||
             info->schedule_class != AGX_SCHEDULE_CLASS_NONE ||
             !I->nr_dests ||
             I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
             I->op == AGX_OPCODE_TEXTURE_LOAD ||
             I->op == AGX_OPCODE_IMAGE_LOAD) {
            agx_reset_reg_epoch(&epoch, reg_epoch);
            if (!agx_op_preserves_tps(I->op))
               agx_reset_tps_epoch(&tps_epoch, tps_slots, &tps_inited,
                                   &num_pending_stores);
            continue;
         }

         uint32_t copied[4] = {0}, old_value[4] = {0};
         bool tracked = false;
         const agx_index dst = I->nr_dests == 1 ? I->dest[0] : agx_null();
         const unsigned count = agx_is_null(dst) ? 0 : agx_index_size_16(dst);
         const bool plain_dst = dst.type == AGX_INDEX_REGISTER && !dst.memory &&
            !dst.abs && !dst.neg && !I->saturate && !I->shift &&
            !I->invert_cond && !I->memory_is_packed &&
            count >= 1 && count <= 4 && dst.value + count <= AGX_NUM_REGS;
         const bool tex_staged = I->agx3_tex_coord_stage ||
                                 I->agx3_tex_coord_component ||
                                 I->agx3_tex_coord_start ||
                                 I->agx3_inline_stage;

         if (plain_dst && I->op == AGX_OPCODE_MOV_IMM && count <= 2) {
            for (unsigned c = 0; c < count; ++c)
               copied[c] = AGX_VAL_IMM_TAG |
                           ((I->imm >> (16 * c)) & 0xffff);
            tracked = true;
         } else if (plain_dst && I->op == AGX_OPCODE_BITOP && I->nr_srcs == 2) {
            const uint8_t tt = I->truth_table & 0xfu;
            const bool uses_a = (tt & 0x5u) != ((tt >> 1) & 0x5u);
            const bool uses_b = (tt & 0x3u) != ((tt >> 2) & 0x3u);
            uint32_t v0[4] = {0}, v1[4] = {0};
            if (uses_a) {
               agx_resolve_plain_src(I->src[0], dst.size, count, &serial, epoch,
                                     reg_epoch, value, v0);
            }
            if (uses_b) {
               agx_resolve_plain_src(I->src[1], dst.size, count, &serial, epoch,
                                     reg_epoch, value, v1);
            }
            for (unsigned c = 0; c < count; ++c) {
               copied[c] = agx_eval_bitop_half(tt, v0[c], v1[c]);
               tracked |= (copied[c] != 0);
            }
         } else if (plain_dst && I->op == AGX_OPCODE_IADD && I->nr_srcs == 2 &&
                    count <= 2) {
            uint32_t v0[4] = {0}, v1[4] = {0};
            const bool ok0 = agx_resolve_plain_src(
               I->src[0], dst.size, count, &serial, epoch, reg_epoch, value, v0);
            const bool ok1 = agx_resolve_plain_src(
               I->src[1], dst.size, count, &serial, epoch, reg_epoch, value, v1);
            if (ok0 && ok1) {
               bool zero0 = true, zero1 = true, imm_both = true;
               for (unsigned c = 0; c < count; ++c) {
                  zero0 &= (v0[c] == (AGX_VAL_IMM_TAG | 0u));
                  zero1 &= (v1[c] == (AGX_VAL_IMM_TAG | 0u));
                  imm_both &= ((v0[c] & AGX_VAL_IMM_TAG) != 0) &&
                              ((v1[c] & AGX_VAL_IMM_TAG) != 0);
               }
               if (zero1) {
                  for (unsigned c = 0; c < count; ++c)
                     copied[c] = v0[c];
                  tracked = true;
               } else if (zero0) {
                  for (unsigned c = 0; c < count; ++c)
                     copied[c] = v1[c];
                  tracked = true;
               } else if (imm_both) {
                  if (count == 1) {
                     uint16_t sum = (uint16_t)((v0[0] & 0xffffu) +
                                               (v1[0] & 0xffffu));
                     copied[0] = AGX_VAL_IMM_TAG | sum;
                  } else {
                     uint32_t a =
                        (v0[0] & 0xffffu) | ((v0[1] & 0xffffu) << 16);
                     uint32_t b =
                        (v1[0] & 0xffffu) | ((v1[1] & 0xffffu) << 16);
                     uint32_t sum = a + b;
                     copied[0] = AGX_VAL_IMM_TAG | (sum & 0xffffu);
                     copied[1] = AGX_VAL_IMM_TAG | ((sum >> 16) & 0xffffu);
                  }
                  tracked = true;
               }
            }
         }

         if (tracked) {
            for (unsigned c = 0; c < count; ++c) {
               unsigned r = dst.value + c;
               old_value[c] = reg_epoch[r] == epoch ? value[r] : 0;
            }
            bool redundant = !tex_staged;
            for (unsigned c = 0; c < count; ++c)
               redundant &= (copied[c] != 0 && old_value[c] == copied[c]);
            if (redundant) {
               agx_remove_instruction(I);
               continue;
            }
            for (unsigned c = 0; c < count; ++c) {
               unsigned r = dst.value + c;
               value[r] = copied[c] ? copied[c] : ++serial;
               reg_epoch[r] = epoch;
            }
         } else {
            agx_foreach_dest(I, d) {
               const agx_index dest = I->dest[d];
               const unsigned n = agx_index_size_16(dest);
               if (dest.type != AGX_INDEX_REGISTER || dest.memory ||
                   dest.value + n > AGX_NUM_REGS) {
                  agx_reset_reg_epoch(&epoch, reg_epoch);
                  break;
               }
               for (unsigned c = 0; c < n; ++c) {
                  unsigned r = dest.value + c;
                  value[r] = ++serial;
                  reg_epoch[r] = epoch;
               }
            }
         }
      }
   }
}

/* agx_opt_break_if moves a conditional break into the block after its if,
 * but the edge to the break target stays on the emptied then block. On AGX2,
 * agx_lower_pseudo lowers nest==1 BREAK_IF_{I,F}CMP to WHILE_{I,F}CMP while
 * retaining the break target. The target's live-in is live at the break. */
static agx_block *
fused_break_target(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_BREAK_IF_ICMP ||
           I->op == AGX_OPCODE_BREAK_IF_FCMP ||
           I->op == AGX_OPCODE_WHILE_ICMP ||
           I->op == AGX_OPCODE_WHILE_FCMP)
             ? I->target
             : NULL;
}

static void
postra_liveness_ins(BITSET_WORD *live, agx_instr *I)
{
   agx_foreach_reg_dest(I, d) {
      unsigned reg = I->dest[d].value;
      BITSET_CLEAR_COUNT(live, reg, agx_index_size_16(I->dest[d]));
   }

   agx_foreach_reg_src(I, s) {
      unsigned reg = I->src[s].value;
      BITSET_SET_COUNT(live, reg, agx_index_size_16(I->src[s]));
   }
}

static bool
postra_block_gen_kill(agx_block *block, BITSET_WORD *gen, BITSET_WORD *kill)
{
   bool has_fused_break = false;
   agx_foreach_instr_in_block_rev(block, I) {
      if (fused_break_target(I))
         has_fused_break = true;

      agx_foreach_reg_dest(I, d) {
         unsigned reg = I->dest[d].value;
         unsigned count = agx_index_size_16(I->dest[d]);
         BITSET_CLEAR_COUNT(gen, reg, count);
         BITSET_SET_COUNT(kill, reg, count);
      }

      agx_foreach_reg_src(I, s) {
         unsigned reg = I->src[s].value;
         unsigned count = agx_index_size_16(I->src[s]);
         BITSET_SET_COUNT(gen, reg, count);
         BITSET_CLEAR_COUNT(kill, reg, count);
      }
   }
   return has_fused_break;
}

/*
 * Globally, liveness analysis uses a fixed-point algorithm based on a
 * worklist. We initialize a work list with the exit block. We iterate the work
 * list to compute live_in from live_out for each block on the work list,
 * adding the predecessors of the block to the work list if we made progress.
 */
static void
postra_liveness(agx_context *ctx)
{
   if (ctx->num_blocks == 1) {
      agx_block *blk = agx_start_block(ctx);
      if (!blk->successors[0] && !blk->successors[1]) {
         BITSET_ZERO(blk->reg_live_out);
         BITSET_DECLARE(live, AGX_NUM_REGS);
         BITSET_ZERO(live);
         agx_foreach_instr_in_block_rev(blk, ins) {
            assert(!fused_break_target(ins));
            postra_liveness_ins(live, ins);
         }
         memcpy(blk->reg_live_in, live, sizeof(live));
         return;
      }
   }

   u_worklist worklist;
   agx_worklist_init(ctx, &worklist);

   const unsigned n = ctx->num_blocks;
   const unsigned rw = BITSET_WORDS(AGX_NUM_REGS);
   BITSET_WORD *gen = n ? calloc((size_t)n * rw, sizeof(BITSET_WORD)) : NULL;
   BITSET_WORD *kill = n ? calloc((size_t)n * rw, sizeof(BITSET_WORD)) : NULL;
   bool *blk_fused = n ? calloc(n, sizeof(bool)) : NULL;
   bool *blk_seen = n ? calloc(n, sizeof(bool)) : NULL;
   bool use_summary = gen && kill && blk_fused && blk_seen;

   bool fused_breaks = false;
   agx_foreach_block(ctx, block) {
      BITSET_ZERO(block->reg_live_in);
      BITSET_ZERO(block->reg_live_out);

      if (use_summary && block->index < n && !blk_seen[block->index]) {
         blk_seen[block->index] = true;
         bool fb = postra_block_gen_kill(block, gen + (size_t)block->index * rw,
                                         kill + (size_t)block->index * rw);
         blk_fused[block->index] = fb;
         fused_breaks |= fb;
      } else {
         use_summary = false;
         agx_foreach_instr_in_block(block, I)
            fused_breaks |= fused_break_target(I) != NULL;
      }
   }
   free(blk_seen);

   /* A fused break's block is not a predecessor of its target, so with
    * fused breaks the whole analysis repeats until nothing changes. */
   bool changed;
   do {
      changed = false;
      agx_foreach_block(ctx, block)
         agx_worklist_push_tail(&worklist, block);

      while (!u_worklist_is_empty(&worklist)) {
         /* Pop off in reverse order since liveness is backwards */
         agx_block *blk = agx_worklist_pop_tail(&worklist);

         /* Calculate liveness locally */
         agx_foreach_successor(blk, succ) {
            BITSET_OR(blk->reg_live_out, blk->reg_live_out, succ->reg_live_in);
         }

         BITSET_DECLARE(live, AGX_NUM_REGS);
         if (use_summary && !blk_fused[blk->index]) {
            const BITSET_WORD *gb = gen + (size_t)blk->index * rw;
            const BITSET_WORD *kb = kill + (size_t)blk->index * rw;
            for (unsigned w = 0; w < rw; ++w)
               live[w] = (blk->reg_live_out[w] & ~kb[w]) | gb[w];
         } else {
            memcpy(live, blk->reg_live_out, sizeof(live));

            agx_foreach_instr_in_block_rev(blk, ins) {
               agx_block *target = fused_break_target(ins);
               if (target)
                  BITSET_OR(live, live, target->reg_live_in);

               postra_liveness_ins(live, ins);
            }
         }

         if (BITSET_EQUAL(blk->reg_live_in, live))
            continue;

         /* We made progress, so we need to reprocess the predecessors */
         memcpy(blk->reg_live_in, live, sizeof(live));
         changed = true;
         agx_foreach_predecessor(blk, pred) {
            agx_worklist_push_head(&worklist, *pred);
         }
      }
   } while (fused_breaks && changed);

   free(gen);
   free(kill);
   free(blk_fused);
   u_worklist_fini(&worklist);
}

/*
 * What the whole SIMD-group needs in divergent control flow.
 *
 * Divergent control flow runs every side of a branch, and every remaining
 * loop iteration, in program order with the other threads masked off. A
 * thread masked off in block B waits at a block that program order has not
 * reached yet: the target of an edge that jumps over B, or, inside a loop, a
 * block the loop leaves to and every remaining iteration jumps over. Call these B's pending blocks. Such a thread next
 * reads what the physical liveness into its pending block says, so B must
 * keep those registers (B's inactive set): its writes reach only the active
 * threads and do not end them, and no read in B is their last use.
 * Everything else in B is liveness as usual. Inactive sets and liveness feed
 * each other, so both are solved together; they only grow, so the iteration
 * ends.
 */
struct physical_live {
   unsigned words;              /* BITSET_WORDS(AGX_NUM_REGS) */
   unsigned *pos;               /* program position by block index */
   BITSET_WORD *inactive;       /* per position */
   BITSET_WORD *live_out;       /* per position, inactive set included */
   BITSET_WORD *live_in;        /* per position */
};

static void
physical_live_free(struct physical_live *p)
{
   free(p->pos);
   free(p->inactive);
   free(p->live_out);
   free(p->live_in);
   memset(p, 0, sizeof(*p));
}

/* Bounds the quadratic pending sets; larger shaders keep no divergent hints. */
#define PHYSICAL_LIVE_MAX_BLOCKS 4096

static bool
physical_liveness(agx_context *ctx, struct physical_live *p)
{
   const unsigned n = ctx->num_blocks;
   if (n == 0 || n > PHYSICAL_LIVE_MAX_BLOCKS)
      return false;

   const unsigned rw = BITSET_WORDS(AGX_NUM_REGS);
   const unsigned bw = BITSET_WORDS(n);
   agx_block **order = calloc(n, sizeof(*order));
   unsigned *loop_end = calloc(n, sizeof(unsigned));
   bool *has_backedge = calloc(n, sizeof(bool));
   BITSET_WORD *pending = calloc((size_t)n * bw, sizeof(BITSET_WORD));
   BITSET_WORD *live_in = calloc((size_t)n * rw, sizeof(BITSET_WORD));
   BITSET_WORD *gen = calloc((size_t)n * rw, sizeof(BITSET_WORD));
   BITSET_WORD *kill = calloc((size_t)n * rw, sizeof(BITSET_WORD));
   bool *blk_fused = calloc(n, sizeof(bool));
   p->live_in = live_in;
   p->words = rw;
   p->pos = calloc(n, sizeof(unsigned));
   p->inactive = calloc((size_t)n * rw, sizeof(BITSET_WORD));
   p->live_out = calloc((size_t)n * rw, sizeof(BITSET_WORD));
   bool ok = order && loop_end && has_backedge && pending && live_in && gen &&
             kill && blk_fused && p->pos && p->inactive && p->live_out;

   unsigned count = 0;
   if (ok) {
      agx_foreach_block(ctx, block) {
         if (block->index >= n) {
            ok = false;
            break;
         }
         order[count] = block;
         blk_fused[count] =
            postra_block_gen_kill(block, gen + (size_t)count * rw,
                                  kill + (size_t)count * rw);
         p->pos[block->index] = count++;
      }
   }

   if (ok) {
      /* A loop runs again from its header up to its last back edge, including
       * single-block self-loops where loop_end[h] == h. */
      for (unsigned a = 0; a < count; ++a)
         loop_end[a] = a;
      for (unsigned a = 0; a < count; ++a) {
         agx_foreach_successor(order[a], succ) {
            const unsigned t = p->pos[succ->index];
            if (t <= a) {
               has_backedge[t] = true;
               loop_end[t] = MAX2(loop_end[t], a);
            }
         }
         if (blk_fused[a]) {
            agx_foreach_instr_in_block(order[a], I) {
               agx_block *target = fused_break_target(I);
               if (!target)
                  continue;
               const unsigned t = p->pos[target->index];
               if (t <= a) {
                  has_backedge[t] = true;
                  loop_end[t] = MAX2(loop_end[t], a);
               }
            }
         }
      }

      /* An edge A -> T leaves its threads waiting at T until program order
       * reaches T: the blocks between them, or, for a back edge, the rest of
       * the loop before it runs again. */
      for (unsigned a = 0; a < count; ++a) {
         agx_foreach_successor(order[a], succ) {
            const unsigned t = p->pos[succ->index];
            const unsigned last = t > a ? t - 1 : loop_end[t];
            for (unsigned b = a + 1; b <= last && b < count; ++b)
               BITSET_SET(pending + (size_t)b * bw, t);
         }
         if (blk_fused[a]) {
            agx_foreach_instr_in_block(order[a], I) {
               agx_block *target = fused_break_target(I);
               if (!target)
                  continue;
               const unsigned t = p->pos[target->index];
               const unsigned last = t > a ? t - 1 : loop_end[t];
               for (unsigned b = a + 1; b <= last && b < count; ++b)
                  BITSET_SET(pending + (size_t)b * bw, t);
            }
         }
      }

      /* Any exit edge leaving a loop (including a bottom-tested latch edge
       * l -> l + 1 or a single-block self-loop exit h -> h + 1) leaves exited
       * threads waiting at its target while remaining threads iterate again. */
      for (unsigned h = 0; h < count; ++h) {
         if (!has_backedge[h])
            continue;
         const unsigned l = loop_end[h];
         for (unsigned a = h; a <= l; ++a) {
            agx_foreach_successor(order[a], succ) {
               const unsigned t = p->pos[succ->index];
               if (t < h || t > l) {
                  for (unsigned b = h; b <= l; ++b)
                     BITSET_SET(pending + (size_t)b * bw, t);
               }
            }
            if (blk_fused[a]) {
               agx_foreach_instr_in_block(order[a], I) {
                  agx_block *target = fused_break_target(I);
                  if (!target)
                     continue;
                  const unsigned t = p->pos[target->index];
                  if (t < h || t > l) {
                     for (unsigned b = h; b <= l; ++b)
                        BITSET_SET(pending + (size_t)b * bw, t);
                  }
               }
            }
         }
      }

      /* Threads waiting outside a loop keep waiting while it runs again. */
      bool changed;
      do {
         changed = false;
         for (unsigned h = 0; h < count; ++h) {
            if (!has_backedge[h])
               continue;
            const unsigned l = loop_end[h];
            const BITSET_WORD *tail = pending + (size_t)l * bw;
            unsigned t;
            BITSET_FOREACH_SET(t, tail, count) {
               if (t >= h && t <= l)
                  continue;
               for (unsigned b = h; b <= l; ++b) {
                  BITSET_WORD *set = pending + (size_t)b * bw;
                  if (!BITSET_TEST(set, t)) {
                     BITSET_SET(set, t);
                     changed = true;
                  }
               }
            }
         }
      } while (changed);

      do {
         changed = false;
         for (unsigned a = count; a-- > 0;) {
            agx_block *block = order[a];
            BITSET_WORD *inactive = p->inactive + (size_t)a * rw;
            BITSET_WORD *out = p->live_out + (size_t)a * rw;
            memset(inactive, 0, rw * sizeof(BITSET_WORD));

            if (block->cf_divergent) {
               unsigned t;
               BITSET_FOREACH_SET(t, pending + (size_t)a * bw, count) {
                  __bitset_or(inactive, inactive, live_in + (size_t)t * rw, rw);
               }
            }

            BITSET_DECLARE(live, AGX_NUM_REGS);
            memcpy(live, inactive, sizeof(live));
            agx_foreach_successor(block, succ) {
               __bitset_or(live, live,
                           live_in + (size_t)p->pos[succ->index] * rw, rw);
            }
            memcpy(out, live, sizeof(live));

            if (!blk_fused[a]) {
               const BITSET_WORD *gb = gen + (size_t)a * rw;
               const BITSET_WORD *kb = kill + (size_t)a * rw;
               for (unsigned w = 0; w < rw; ++w)
                  live[w] = (out[w] & ~kb[w]) | gb[w] | inactive[w];
            } else {
               agx_foreach_instr_in_block_rev(block, I) {
                  agx_block *target = fused_break_target(I);
                  if (target) {
                     __bitset_or(live, live,
                                 live_in + (size_t)p->pos[target->index] * rw, rw);
                  }
                  postra_liveness_ins(live, I);
                  __bitset_or(live, live, inactive, rw);
               }
            }

            BITSET_WORD *in = live_in + (size_t)a * rw;
            if (memcmp(in, live, sizeof(live))) {
               memcpy(in, live, sizeof(live));
               changed = true;
            }
         }
      } while (changed);
   }

   free(order);
   free(loop_end);
   free(has_backedge);
   free(pending);
   free(gen);
   free(kill);
   free(blk_fused);
   if (!ok)
      physical_live_free(p);
   return ok;
}

static bool
writes_reg(const agx_instr *I, unsigned reg)
{
   agx_foreach_reg_dest(I, d) {
      unsigned count = agx_index_size_16(I->dest[d]);

      if (reg >= I->dest[d].value && (reg - I->dest[d].value) < count)
         return true;
   }

   return false;
}

/* How many ALU instructions ahead a read has to be for a register to stay in
 * the register cache, or 0 for the whole block. The cache holds about eight
 * 32-bit registers. Keeping one for a distant read evicts temporaries, and each
 * access to the register file beyond the first costs an instruction its issue
 * slot again.
 */
static unsigned
agx_register_cache_window(const agx_context *ctx)
{
   switch (ctx->key->dev.encoding) {
   case AGX_ISA_ENCODING_AGX2:
      return 8;
   case AGX_ISA_ENCODING_AGX3B:
   case AGX_ISA_ENCODING_AGX3C:
      return 16;
   default:
      return 0;
   }
}

static bool
reg_overlaps(unsigned a, unsigned an, unsigned b, unsigned bn)
{
   return a < b + bn && b < a + an;
}

static bool
instr_reads_reg_range(const agx_instr *I, unsigned reg, unsigned count)
{
   agx_foreach_reg_src(I, s) {
      if (I->src[s].memory)
         continue;
      if (reg_overlaps(I->src[s].value, agx_index_size_16(I->src[s]), reg, count))
         return true;
   }
   return false;
}

static bool
instr_writes_reg_range(const agx_instr *I, unsigned reg, unsigned count)
{
   agx_foreach_reg_dest(I, d) {
      if (I->dest[d].memory)
         continue;
      if (reg_overlaps(I->dest[d].value, agx_index_size_16(I->dest[d]), reg, count))
         return true;
   }
   return false;
}

static bool
instr_is_half_reg_copy(const agx_instr *I, unsigned src_half)
{
   if (I->op != AGX_OPCODE_BITOP || I->truth_table != UTIL_LUT2(a) ||
       I->nr_dests != 1 || I->nr_srcs != 2 || I->saturate || I->shift ||
       I->invert_cond || I->agx3_tex_coord_stage)
      return false;

   const agx_index dst = I->dest[0], src = I->src[0], z = I->src[1];
   return dst.type == AGX_INDEX_REGISTER && !dst.memory &&
          dst.size == AGX_SIZE_16 && agx_channels(dst) == 1 && !dst.abs &&
          !dst.neg && dst.value < 256 &&
          src.type == AGX_INDEX_REGISTER && !src.memory &&
          src.size == AGX_SIZE_16 && agx_channels(src) == 1 && !src.abs &&
          !src.neg && src.value == src_half &&
          z.type == AGX_INDEX_IMMEDIATE && z.value == 0;
}

static bool
instr_blocks_shift_fold(const agx_instr *I)
{
   enum agx_schedule_class sc = agx_opcodes_info[I->op].schedule_class;
   return sc != AGX_SCHEDULE_CLASS_NONE && sc != AGX_SCHEDULE_CLASS_LOAD &&
          sc != AGX_SCHEDULE_CLASS_STORE && sc != AGX_SCHEDULE_CLASS_ATOMIC;
}

static bool
reg_is_live_after(const agx_block *block, const agx_instr *after, unsigned half)
{
   list_for_each_entry_from(agx_instr, J, after->link.next, &block->instructions, link) {
      if (instr_reads_reg_range(J, half, 1))
         return true;
      agx_block *target = fused_break_target(J);
      if (target && BITSET_TEST(target->reg_live_in, half))
         return true;
      if (instr_writes_reg_range(J, half, 1))
         return false;
   }
   return BITSET_TEST(block->reg_live_out, half);
}

/* Bound full-shader per-candidate fallback trials on AGX3B so large shaders
 * never go quadratic when the batch trial does not commit. */
#define AGX3B_MAX_PACK_TRIALS 16

struct shift_fold_candidate {
   agx_instr *S;
   agx_instr *c1;
   agx_instr *copies[8];
   unsigned nr_copies;
   agx_index dst;
   agx_index cmp;
   agx_index lo_half;
   agx_index hi_half;
   bool can_place_at_shift;
   bool can_place_at_copy;
};

struct shift_fold_edit {
   agx_instr *S;
   agx_instr *c1;
   agx_instr *isel;
   struct list_head *s_after;
   struct list_head *c1_after;
   bool c1_adjacent;
   agx_instr *copies[8];
   agx_index saved_src0[8];
   unsigned nr_copies;
};

static void
agx_save_cache_hints(const agx_context *ctx, struct util_dynarray *hints)
{
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_dest(I, d) {
         uint8_t h = I->dest[d].cache ? 1 : 0;
         util_dynarray_append(hints, h);
      }
      agx_foreach_src(I, s) {
         uint8_t h = (I->src[s].cache ? 1 : 0) | (I->src[s].discard ? 2 : 0);
         util_dynarray_append(hints, h);
      }
   }
}

static void
agx_restore_cache_hints(agx_context *ctx, const struct util_dynarray *hints)
{
   const uint8_t *p = (const uint8_t *)hints->data;
   const uint8_t *end = p + hints->size;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_dest(I, d) {
         assert(p < end);
         I->dest[d].cache = (*p++ & 1) != 0;
      }
      agx_foreach_src(I, s) {
         assert(p < end);
         uint8_t h = *p++;
         I->src[s].cache = (h & 1) != 0;
         I->src[s].discard = (h & 2) != 0;
      }
   }
   assert(p == end);
}

/* On AGX3B, an ICMPSEL waiting on more than one scoreboard slot expands into
 * one extra carrier instruction per waited slot (agx3_pack_binary.c), and
 * moving a wait can also perturb the 6-slot scoreboard allocator for later
 * selects. Measure the actual packed AGX3B instruction and byte counts so a
 * fold only commits when the real binary shrinks and never grows. */
static bool
agx3b_measure_packed(agx_context *ctx, bool recompute_cache,
                     unsigned *instrs_out, unsigned *bytes_out)
{
   if (recompute_cache)
      agx_compute_register_cache(ctx);

   const unsigned saved_max_reg = ctx->max_reg;
   const unsigned saved_staging_halfs = ctx->agx3_staging_halfs;
   const bool saved_staging_known = ctx->agx3_staging_known;
   const bool saved_fltnorm_start = ctx->agx3_fltnorm_start;
   const bool saved_g18_mixed = ctx->agx3_g18_mixed_protocol;
   const struct agx3_colour_link_info saved_colour_link = ctx->agx3_colour_link;
   const struct util_dynarray saved_uvs_relocs = ctx->agx3_uvs_relocs;
   const unsigned saved_uvs_reloc_count = ctx->agx3_uvs_reloc_count;
   const bool saved_sampled_fragment =
      ctx->out ? ctx->out->g17p_sampled_fragment : false;

   /* Give the speculative pack a private relocation buffer and count so it
    * never appends UVS relocation records to the live context. */
   ctx->agx3_uvs_relocs = UTIL_DYNARRAY_INIT;
   ctx->agx3_uvs_reloc_count = 0;

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   const bool ok = agx3_pack_binary(ctx, &bin);

   util_dynarray_fini(&ctx->agx3_uvs_relocs);
   ctx->agx3_uvs_relocs = saved_uvs_relocs;
   ctx->agx3_uvs_reloc_count = saved_uvs_reloc_count;
   ctx->max_reg = saved_max_reg;
   ctx->agx3_staging_halfs = saved_staging_halfs;
   ctx->agx3_staging_known = saved_staging_known;
   ctx->agx3_fltnorm_start = saved_fltnorm_start;
   ctx->agx3_g18_mixed_protocol = saved_g18_mixed;
   ctx->agx3_colour_link = saved_colour_link;
   if (ctx->out)
      ctx->out->g17p_sampled_fragment = saved_sampled_fragment;

   if (!ok) {
      util_dynarray_fini(&bin);
      return false;
   }

   unsigned count = 0;
   size_t off = 0;
   const uint8_t *code = (const uint8_t *)bin.data;
   while (off < bin.size) {
      signed len = agx3b_instr_length(code + off, bin.size - off, NULL);
      if (len <= 0) {
         util_dynarray_fini(&bin);
         return false;
      }
      off += (size_t)len;
      ++count;
   }

   *instrs_out = count;
   *bytes_out = bin.size;
   util_dynarray_fini(&bin);
   return true;
}

static bool
agx_match_shift_fold_candidate(agx_block *block, agx_instr *S,
                               struct shift_fold_candidate *out)
{
   if (!S->shift_amount_zero_or_16 || S->nr_dests != 1 || S->saturate ||
       S->invert_cond || S->agx3_tex_coord_stage)
      return false;

   const agx_index sdst = S->dest[0];
   if (sdst.type != AGX_INDEX_REGISTER || sdst.memory ||
       sdst.size != AGX_SIZE_32 || agx_channels(sdst) != 1 ||
       (sdst.value & 1) || sdst.value + 2 > 256)
      return false;

   agx_index word, amt;
   if (S->op == AGX_OPCODE_BFEIL) {
      if (S->nr_srcs != 3 || S->bfi_mask != 0 ||
          S->src[0].type != AGX_INDEX_IMMEDIATE || S->src[0].value != 0 ||
          S->src[0].abs || S->src[0].neg || S->src[0].memory)
         return false;
      word = S->src[1];
      amt = S->src[2];
   } else if (S->op == AGX_OPCODE_ASR) {
      if (S->nr_srcs != 2)
         return false;
      word = S->src[0];
      amt = S->src[1];
   } else {
      return false;
   }

   if (word.type != AGX_INDEX_REGISTER || word.memory ||
       word.size != AGX_SIZE_32 || agx_channels(word) != 1 || word.abs ||
       word.neg || (word.value & 1) || word.value + 2 > 256)
      return false;

   if (amt.type != AGX_INDEX_REGISTER || amt.memory || agx_channels(amt) != 1 ||
       amt.abs || amt.neg)
      return false;
   if (amt.size == AGX_SIZE_32) {
      if ((amt.value & 1) || amt.value + 2 > 256)
         return false;
   } else if (amt.size == AGX_SIZE_16) {
      if (amt.value >= 256)
         return false;
   } else {
      return false;
   }

   /* Avoid reading the same register across both comparand and select
    * operands, where AGX2/AGX3B discard hints can conflict. */
   const unsigned amt_n = agx_index_size_16(amt);
   if (reg_overlaps(word.value, 2, amt.value, amt_n))
      return false;

   const unsigned lo = sdst.value;
   const unsigned hi = sdst.value + 1;
   unsigned nr_copies = 0;
   bool hi_overwritten = false;
   bool hi_overwritten_by_ck = false;
   bool ok = true;

   list_for_each_entry_from(agx_instr, J, S->link.next, &block->instructions,
                            link) {
      if (instr_blocks_shift_fold(J))
         break;

      if (!hi_overwritten && instr_reads_reg_range(J, hi, 1)) {
         ok = false;
         break;
      }

      if (instr_reads_reg_range(J, lo, 1)) {
         if (!instr_is_half_reg_copy(J, lo) || J->dest[0].value == lo ||
             nr_copies >= ARRAY_SIZE(out->copies)) {
            ok = false;
            break;
         }
         out->copies[nr_copies++] = J;
         if (instr_writes_reg_range(J, hi, 1))
            hi_overwritten = true;
         hi_overwritten_by_ck = hi_overwritten;
         continue;
      }

      if (instr_writes_reg_range(J, hi, 1))
         hi_overwritten = true;
      if (instr_writes_reg_range(J, lo, 1))
         break;
   }

   if (!ok || nr_copies == 0)
      return false;

   agx_instr *c1 = out->copies[0];
   agx_instr *ck = out->copies[nr_copies - 1];
   const agx_index d1 = c1->dest[0];

   if (reg_is_live_after(block, ck, lo))
      return false;
   if (!hi_overwritten_by_ck && reg_is_live_after(block, ck, hi))
      return false;

   if (nr_copies > 1) {
      list_for_each_entry_from(agx_instr, J, c1->link.next,
                               &block->instructions, link) {
         if (instr_writes_reg_range(J, d1.value, 1))
            return false;
         if (J == ck)
            break;
      }
   }

   bool can_place_at_shift = true;
   bool can_place_at_copy = true;
   list_for_each_entry_from(agx_instr, J, S->link.next, &block->instructions,
                            link) {
      if (J == c1)
         break;
      if (instr_reads_reg_range(J, d1.value, 1) ||
          instr_writes_reg_range(J, d1.value, 1))
         can_place_at_shift = false;
      if (instr_writes_reg_range(J, word.value, 2) ||
          instr_writes_reg_range(J, amt.value, amt_n))
         can_place_at_copy = false;
   }

   if (!can_place_at_shift && !can_place_at_copy)
      return false;

   out->S = S;
   out->c1 = c1;
   out->nr_copies = nr_copies;
   out->dst = agx_register(d1.value, AGX_SIZE_16);
   out->cmp = agx_register(amt.value, amt.size);
   out->lo_half = agx_register(word.value, AGX_SIZE_16);
   out->hi_half = agx_register(word.value + 1, AGX_SIZE_16);
   out->can_place_at_shift = can_place_at_shift;
   out->can_place_at_copy = can_place_at_copy;
   return true;
}

static struct shift_fold_edit
agx_apply_shift_fold(agx_context *ctx, const struct shift_fold_candidate *cand,
                     agx_instr *pos)
{
   struct shift_fold_edit edit = {
      .S = cand->S,
      .c1 = cand->c1,
      .s_after = cand->S->link.prev,
      .c1_after = cand->c1->link.prev,
      .c1_adjacent = cand->c1->link.prev == &cand->S->link,
      .nr_copies = cand->nr_copies,
   };
   for (unsigned i = 1; i < cand->nr_copies; ++i) {
      edit.copies[i] = cand->copies[i];
      edit.saved_src0[i] = cand->copies[i]->src[0];
   }

   agx_builder b = agx_init_builder(ctx, agx_before_instr(pos));
   edit.isel = agx_icmpsel_to(&b, cand->dst, cand->cmp, agx_zero(),
                              cand->lo_half, cand->hi_half, AGX_ICOND_UEQ);

   for (unsigned i = 1; i < cand->nr_copies; ++i)
      cand->copies[i]->src[0] = cand->dst;

   agx_remove_instruction(cand->S);
   agx_remove_instruction(cand->c1);
   return edit;
}

static void
agx_undo_shift_fold(const struct shift_fold_edit *edit)
{
   agx_remove_instruction(edit->isel);
   list_add(&edit->S->link, edit->s_after);
   list_add(&edit->c1->link,
            edit->c1_adjacent ? &edit->S->link : edit->c1_after);
   for (unsigned i = 1; i < edit->nr_copies; ++i)
      edit->copies[i]->src[0] = edit->saved_src0[i];
}

static bool
agx3b_packed_improved(unsigned new_instrs, unsigned new_bytes,
                      unsigned base_instrs, unsigned base_bytes)
{
   return new_instrs <= base_instrs && new_bytes <= base_bytes &&
          (new_instrs < base_instrs || new_bytes < base_bytes);
}

static bool
agx3b_try_fold(agx_context *ctx, const struct shift_fold_candidate *cand,
               agx_instr *pos, unsigned *base_instrs, unsigned *base_bytes)
{
   struct shift_fold_edit edit = agx_apply_shift_fold(ctx, cand, pos);

   unsigned new_instrs = 0, new_bytes = 0;
   if (agx3b_measure_packed(ctx, true, &new_instrs, &new_bytes) &&
       agx3b_packed_improved(new_instrs, new_bytes, *base_instrs,
                             *base_bytes)) {
      *base_instrs = new_instrs;
      *base_bytes = new_bytes;
      return true;
   }

   agx_undo_shift_fold(&edit);
   postra_liveness(ctx);
   return false;
}

/*
 * Post-RA peephole: fold a 32-bit right shift by a dynamic amount proven in
 * NIR to be 0 or 16, followed only by 16-bit register copy(s) of its low half
 * while the shift destination dies, into a single 16-bit icmpsel reading the
 * source word's two halves directly into the copy's destination. Because it
 * replaces a shift and a copy with one select once register assignment is
 * known, it reduces IR instruction count; only AGX3B checks packed binary size
 * before accepting a fold, while zero packed growth on the other encodings
 * (AGX2, AGX3C, AGX3D) was observed across the tested shapes.
 */
bool
agx_opt_select_shifted_half(agx_context *ctx)
{
   bool any = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->shift_amount_zero_or_16) {
         any = true;
         break;
      }
   }
   if (!any)
      return false;

   postra_liveness(ctx);
   const bool agx3b =
      ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;

   if (!agx3b) {
      bool any_folded = false;
      agx_foreach_block(ctx, block) {
         bool progress;
         do {
            progress = false;
            agx_foreach_instr_in_block_safe_rev(block, S) {
               struct shift_fold_candidate cand;
               if (!agx_match_shift_fold_candidate(block, S, &cand))
                  continue;
               agx_apply_shift_fold(
                  ctx, &cand, cand.can_place_at_shift ? cand.S : cand.c1);
               progress = true;
               any_folded = true;
            }
         } while (progress);
      }
      return any_folded;
   }

   /* On AGX3B, try committing all eligible folds in a single verified batch
    * first (two packs total regardless of candidate count). Only if the batch
    * fails or grows do we roll back and fall back to a bounded number of
    * per-candidate trials. */
   struct util_dynarray edits = UTIL_DYNARRAY_INIT;
   struct util_dynarray saved_hints = UTIL_DYNARRAY_INIT;
   bool have_base = false;
   unsigned base_instrs = 0, base_bytes = 0;

   agx_foreach_block(ctx, block) {
      bool progress;
      do {
         progress = false;
         agx_foreach_instr_in_block_safe_rev(block, S) {
            struct shift_fold_candidate cand;
            if (!agx_match_shift_fold_candidate(block, S, &cand))
               continue;
            if (!have_base) {
               if (!agx3b_measure_packed(ctx, false, &base_instrs,
                                         &base_bytes)) {
                  util_dynarray_fini(&edits);
                  util_dynarray_fini(&saved_hints);
                  return false;
               }
               agx_save_cache_hints(ctx, &saved_hints);
               have_base = true;
            }
            struct shift_fold_edit edit = agx_apply_shift_fold(
               ctx, &cand, cand.can_place_at_shift ? cand.S : cand.c1);
            util_dynarray_append(&edits, edit);
            progress = true;
         }
      } while (progress);
   }

   const unsigned n_edits =
      util_dynarray_num_elements(&edits, struct shift_fold_edit);
   if (n_edits == 0) {
      util_dynarray_fini(&edits);
      util_dynarray_fini(&saved_hints);
      return false;
   }

   unsigned batch_instrs = 0, batch_bytes = 0;
   if (agx3b_measure_packed(ctx, true, &batch_instrs, &batch_bytes) &&
       agx3b_packed_improved(batch_instrs, batch_bytes, base_instrs,
                             base_bytes)) {
      util_dynarray_fini(&edits);
      util_dynarray_fini(&saved_hints);
      return true;
   }

   /* Roll back the batch in LIFO order. */
   const struct shift_fold_edit *edit_arr =
      (const struct shift_fold_edit *)edits.data;
   for (unsigned i = n_edits; i > 0; --i)
      agx_undo_shift_fold(&edit_arr[i - 1]);
   util_dynarray_fini(&edits);
   postra_liveness(ctx);

   unsigned trials = 0;
   bool any_folded = false;
   bool need_cache_refresh = false;

   agx_foreach_block(ctx, block) {
      if (trials >= AGX3B_MAX_PACK_TRIALS)
         break;
      bool progress;
      do {
         progress = false;
         agx_foreach_instr_in_block_safe_rev(block, S) {
            if (trials >= AGX3B_MAX_PACK_TRIALS)
               break;
            struct shift_fold_candidate cand;
            if (!agx_match_shift_fold_candidate(block, S, &cand))
               continue;
            bool folded = false;
            if (cand.can_place_at_shift && trials < AGX3B_MAX_PACK_TRIALS) {
               trials++;
               folded = agx3b_try_fold(ctx, &cand, cand.S, &base_instrs,
                                       &base_bytes);
            }
            if (!folded && cand.can_place_at_copy &&
                trials < AGX3B_MAX_PACK_TRIALS) {
               trials++;
               folded = agx3b_try_fold(ctx, &cand, cand.c1, &base_instrs,
                                       &base_bytes);
            }
            if (!folded) {
               need_cache_refresh = true;
               continue;
            }
            progress = true;
            any_folded = true;
            need_cache_refresh = false;
         }
      } while (progress && trials < AGX3B_MAX_PACK_TRIALS);
   }

   if (!any_folded)
      agx_restore_cache_hints(ctx, &saved_hints);
   else if (need_cache_refresh)
      agx_compute_register_cache(ctx);

   util_dynarray_fini(&saved_hints);
   return any_folded;
}

void
agx_compute_register_cache(agx_context *ctx)
{
   /* A last-use hint releases the register for the whole SIMD-group (a
    * wrong one destroys the value), so divergent blocks take their last uses
    * from physical liveness (physical_liveness()), which knows what
    * masked-off threads still need. Last uses inside divergent control flow
    * are then marked as densely as outside it.
    */
   struct physical_live phys = {0};
   bool any_divergent = false;
   agx_foreach_block(ctx, block)
      any_divergent |= block->cf_divergent;

   const bool have_phys = any_divergent && physical_liveness(ctx, &phys);

   /* agx_lower_divergent_shuffle routes register lane indices through a
    * scratch register that must read zero in every inactive thread: the
    * shuffle adds the index up over the whole quad. Never release it. */
   const bool agx3 = ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2;
   const unsigned scratch_lo = agx3 ? 2 : 1, scratch_hi = agx3 ? 3 : 1;
   const bool keep_scratch = have_phys && ctx->any_quad_divergent_shuffle;

   /* Analyze the shader globally */
   postra_liveness(ctx);

   agx_foreach_block(ctx, block) {
      /* Blocks outside divergent control flow keep logical liveness. */
      const bool physical = have_phys && block->cf_divergent;
      const BITSET_WORD *inactive =
         physical ? phys.inactive + (size_t)phys.pos[block->index] * phys.words
                  : NULL;

      /* Live-set at each point in the program */
      BITSET_DECLARE(live, AGX_NUM_REGS);
      if (physical) {
         memcpy(live,
                phys.live_out + (size_t)phys.pos[block->index] * phys.words,
                sizeof(live));
      } else {
         memcpy(live, block->reg_live_out, sizeof(live));
      }

      /* Set of registers read "soon" by an ALU instruction. These are
       * candidates for the .cache bit. Bound the lookahead window so long basic
       * blocks do not evict hot short-lived temporaries from the register cache
       * for cold state read dozens or hundreds of instructions later.
       */
      const uint32_t cache_window = agx_register_cache_window(ctx);
      const bool bound_cache = cache_window != 0;
      BITSET_DECLARE(alu_reads, AGX_NUM_REGS) = {0};
      uint32_t next_alu_read[AGX_NUM_REGS];
      if (bound_cache)
         memset(next_alu_read, 0, sizeof(next_alu_read));
      uint32_t alu_pos = 1;

      agx_foreach_instr_in_block_rev(block, I) {
         agx_block *target = fused_break_target(I);
         if (target && physical) {
            __bitset_or(live, live,
                        phys.live_in + (size_t)phys.pos[target->index] * phys.words,
                        phys.words);
         } else if (target) {
            BITSET_OR(live, live, target->reg_live_in);
         }

         agx_foreach_reg_dest(I, d) {
            uint64_t reg = I->dest[d].value;
            unsigned nr = agx_index_size_16(I->dest[d]);

            if (bound_cache) {
               uint32_t next = next_alu_read[reg];
               I->dest[d].cache = next != 0 && (alu_pos - next) <= cache_window;
               for (unsigned c = 0; c < nr; ++c)
                  next_alu_read[reg + c] = 0;
            } else {
               I->dest[d].cache = BITSET_TEST(alu_reads, I->dest[d].value);
            }
            BITSET_CLEAR_COUNT(alu_reads, reg, nr);
         }

         agx_foreach_reg_src(I, s) {
            uint64_t reg = I->src[s].value;
            if (bound_cache) {
               uint32_t next = next_alu_read[reg];
               I->src[s].cache = next != 0 && (alu_pos - next) <= cache_window;
            } else {
               I->src[s].cache = BITSET_TEST(alu_reads, reg);
            }
         }

         const bool is_alu = agx_is_alu(I);
         agx_foreach_reg_src(I, s) {
            uint64_t reg = I->src[s].value;
            unsigned nr = agx_index_size_16(I->src[s]);

            /* If every half of the register is dead after this instruction,
             * it's the last use. That includes halves overwritten this cycle
             * (which won't show up in liveness analysis), unless masked-off
             * threads still need them (the inactive set).
             */
            bool lu = true;
            for (unsigned c = 0; c < nr; ++c) {
               const unsigned r = reg + c;
               if (BITSET_TEST(live, r) &&
                   (!writes_reg(I, r) ||
                    (inactive && BITSET_TEST(inactive, r)))) {
                  lu = false;
                  break;
               }
            }

            if (keep_scratch && reg <= scratch_hi && reg + nr > scratch_lo)
               lu = false;

            /* AGX2 counts nested control flow in r0l. Control flow reads it
             * without naming it, so liveness does not see it. Only breaks out
             * of several levels write it like any register. */
            if (!agx3 && ctx->any_cf && reg == 0)
               lu = false;

            /* Without physical liveness, divergent blocks get no last-use
             * hints: another side of the branch, run later with these threads
             * masked off, may still read the register. Skipping hints never
             * affects correctness. Subgroup-uniform ifs/loops have no
             * physical divergence.
             */
            I->src[s].discard = lu && (!block->cf_divergent || physical);

            /* Mark any source read by an ALU instruction in the same block as
             * wanting a .cache hint.
             */
            if (is_alu) {
               BITSET_SET_COUNT(alu_reads, reg, nr);
               if (bound_cache) {
                  for (unsigned c = 0; c < nr; ++c)
                     next_alu_read[reg + c] = alu_pos;
               }
            }

            assert(!(I->src[s].discard && I->src[s].cache));
         }
         if (is_alu)
            alu_pos++;

         /* M5 (AGX3C): a register read by more than one source of the same
          * instruction is not discarded by any of them. With both sources
          * discarding, allocate_uvb with the primitive and vertex counts in
          * one register (point meshes) read the wrong vertex count; the
          * discard appears to take effect before the later read. Not
          * setting a discard is always safe: it only gives up a register
          * cache saving. */
         if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) {
            agx_foreach_reg_src(I, s) {
               if (!I->src[s].discard)
                  continue;
               const unsigned a = I->src[s].value;
               const unsigned an = agx_index_size_16(I->src[s]);
               agx_foreach_reg_src(I, t) {
                  if (t == s)
                     continue;
                  const unsigned b = I->src[t].value;
                  const unsigned bn = agx_index_size_16(I->src[t]);
                  if (a < b + bn && b < a + an) {
                     I->src[s].discard = false;
                     break;
                  }
               }
            }
         }

         postra_liveness_ins(live, I);
         if (inactive)
            __bitset_or(live, live, inactive, BITSET_WORDS(AGX_NUM_REGS));
      }
   }

   physical_live_free(&phys);

   /* Apple's G17P fragment loop test keeps
    * its counter operand in the register cache (the f11 hint on the icmp's
    * counter source). The block-local analysis above cannot: the counter's next
    * reads are at the top of the loop, across the back edge. Cache a loop
    * compare's register source when the loop header reads it with an ALU
    * instruction before writing it, unless this read is its last use. */
   agx_foreach_block(ctx, block) {
      agx_block *header = NULL;
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index)
            header = succ;
      }
      if (!header)
         continue;

      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_IF_ICMP && I->op != AGX_OPCODE_WHILE_ICMP &&
             I->op != AGX_OPCODE_BREAK_IF_ICMP)
            continue;
         agx_foreach_reg_src(I, s) {
            if (I->src[s].discard || I->src[s].cache ||
                I->src[s].type != AGX_INDEX_REGISTER)
               continue;
            const unsigned reg = I->src[s].value;
            const unsigned nr = agx_index_size_16(I->src[s]);
            bool read = false;
            agx_foreach_instr_in_block(header, H) {
               bool reads = false;
               agx_foreach_reg_src(H, hs) {
                  const unsigned r = H->src[hs].value;
                  const unsigned rn = agx_index_size_16(H->src[hs]);
                  reads |= r < reg + nr && reg < r + rn;
               }
               if (reads) {
                  read = agx_is_alu(H);
                  break;
               }
               bool overwrites = true;
               for (unsigned c = 0; c < nr; ++c)
                  overwrites &= writes_reg(H, reg + c);
               if (overwrites)
                  break;
            }
            I->src[s].cache = read;
         }
      }
   }
}

static bool
agx_is_plain_reg_copy(const agx_instr *I, unsigned *dst_out, unsigned *src_out,
                      unsigned *count_out)
{
   if (I->op != AGX_OPCODE_BITOP || (I->truth_table & 0xfu) != UTIL_LUT2(a) ||
       I->nr_dests != 1 || I->nr_srcs != 2 || I->saturate || I->shift ||
       I->invert_cond || I->memory_is_packed || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start ||
       I->agx3_inline_stage)
      return false;

   const agx_index dst = I->dest[0];
   const agx_index src = I->src[0];
   const agx_index zero = I->src[1];
   if (dst.type != AGX_INDEX_REGISTER || dst.memory || dst.abs || dst.neg ||
       agx_channels(dst) != 1 ||
       (dst.size != AGX_SIZE_16 && dst.size != AGX_SIZE_32))
      return false;
   if (src.type != AGX_INDEX_REGISTER || src.memory || src.abs || src.neg ||
       src.kill || agx_channels(src) != 1 || src.size != dst.size)
      return false;
   if (zero.type != AGX_INDEX_IMMEDIATE || zero.value != 0 || zero.memory ||
       zero.abs || zero.neg)
      return false;

   const unsigned count = dst.size == AGX_SIZE_32 ? 2u : 1u;
   if ((dst.value & (count - 1u)) || (src.value & (count - 1u)) ||
       dst.value + count > AGX_NUM_REGS || src.value + count > AGX_NUM_REGS ||
       dst.value == src.value)
      return false;

   *dst_out = dst.value;
   *src_out = src.value;
   *count_out = count;
   return true;
}

static bool
agx_is_zext16_reg_copy(const agx_instr *I, unsigned *dst_out, unsigned *src_out)
{
   if (I->op != AGX_OPCODE_BITOP || (I->truth_table & 0xfu) != UTIL_LUT2(a) ||
       I->nr_dests != 1 || I->nr_srcs != 2 || I->saturate || I->shift ||
       I->invert_cond || I->memory_is_packed || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start ||
       I->agx3_inline_stage)
      return false;

   const agx_index dst = I->dest[0];
   const agx_index src = I->src[0];
   const agx_index zero = I->src[1];
   if (dst.type != AGX_INDEX_REGISTER || dst.memory || dst.abs || dst.neg ||
       agx_channels(dst) != 1 || dst.size != AGX_SIZE_32)
      return false;
   if (src.type != AGX_INDEX_REGISTER || src.memory || src.abs || src.neg ||
       src.kill || agx_channels(src) != 1 || src.size != AGX_SIZE_16)
      return false;
   if (zero.type != AGX_INDEX_IMMEDIATE || zero.value != 0 || zero.memory ||
       zero.abs || zero.neg)
      return false;

   if ((dst.value & 1u) || dst.value + 2u > AGX_NUM_REGS ||
       src.value + 1u > AGX_NUM_REGS)
      return false;

   *dst_out = dst.value;
   *src_out = src.value;
   return true;
}

static bool
agx_regs_overlap(unsigned a, unsigned an, unsigned b, unsigned bn)
{
   return a < b + bn && b < a + an;
}

static bool
agx_is_plain_alu_op(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_CONVERT:
      return true;
   default:
      return false;
   }
}

static bool
agx_bank_compatible(const agx_context *ctx, unsigned new_reg, unsigned old_reg)
{
   if (new_reg >= 128 && old_reg < 128)
      return false;
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       new_reg >= 192 && old_reg < 192)
      return false;
   return true;
}

static bool
agx_alu_accepts_forwarded_copy(const agx_context *ctx, const agx_instr *I,
                               unsigned s, unsigned dst_reg, unsigned src_reg,
                               unsigned count)
{
   if (I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start || I->agx3_inline_stage)
      return false;

   const bool is_cf_cmp =
      I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP ||
      I->op == AGX_OPCODE_WHILE_ICMP || I->op == AGX_OPCODE_WHILE_FCMP ||
      I->op == AGX_OPCODE_BREAK_IF_ICMP || I->op == AGX_OPCODE_BREAK_IF_FCMP;

   if (!is_cf_cmp && !agx_is_plain_alu_op(I->op))
      return false;

   if (!is_cf_cmp) {
      if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_REGISTER ||
          I->dest[0].memory || agx_channels(I->dest[0]) != 1)
         return false;
   }

   if (!agx_bank_compatible(ctx, src_reg, dst_reg))
      return false;

   /* Do not alias any other source (avoids tied-minmax / duplicate-discard
    * hazards) or leave another source still referencing dst_reg. */
   agx_foreach_reg_src(I, t) {
      if (t == s)
         continue;
      const unsigned r = I->src[t].value;
      const unsigned rn = agx_index_size_16(I->src[t]);
      if (agx_regs_overlap(r, rn, dst_reg, count) ||
          agx_regs_overlap(r, rn, src_reg, count))
         return false;
   }

   return true;
}

static bool
agx_bitop16_accepts_zext16_copy(const agx_context *ctx, const agx_instr *I,
                                unsigned s, unsigned dst_reg, unsigned src_reg)
{
   if (!agx_is_agx3d(&ctx->key->dev) || I->op != AGX_OPCODE_BITOP ||
       I->nr_dests != 1 || I->nr_srcs != 2 || I->saturate || I->shift ||
       I->invert_cond || I->memory_is_packed || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start ||
       I->agx3_inline_stage)
      return false;

   const agx_index dst = I->dest[0];
   if (dst.type != AGX_INDEX_REGISTER || dst.memory || dst.abs || dst.neg ||
       agx_channels(dst) != 1 || dst.size != AGX_SIZE_16)
      return false;

   if (I->src[s].abs || I->src[s].neg)
      return false;

   if (!agx_bank_compatible(ctx, src_reg, dst_reg))
      return false;

   const unsigned tt = I->truth_table & 0xfu;
   const agx_index other = I->src[1 - s];
   if (tt == UTIL_LUT2(a) || tt == UTIL_LUT2(~a)) {
      if (s != 0 || other.type != AGX_INDEX_IMMEDIATE || other.value != 0 ||
          other.memory || other.abs || other.neg)
         return false;
      return true;
   }

   if (tt != UTIL_LUT2(a & b) && tt != UTIL_LUT2(a | b) &&
       tt != UTIL_LUT2(a ^ b) && tt != 0x2u && tt != 0x4u)
      return false;

   if (other.type == AGX_INDEX_REGISTER) {
      if (other.memory || other.abs || other.neg || other.kill ||
          agx_channels(other) != 1 ||
          (other.size != AGX_SIZE_16 &&
           !(other.size == AGX_SIZE_32 && (other.value & 1u) == 0)))
         return false;
      const unsigned rn = agx_index_size_16(other);
      if (agx_regs_overlap(other.value, rn, dst_reg, 2) ||
          agx_regs_overlap(other.value, rn, src_reg, 1))
         return false;
      return true;
   }

   return tt == UTIL_LUT2(a & b) && other.type == AGX_INDEX_IMMEDIATE &&
          other.value <= 0xff && !other.memory && !other.abs && !other.neg;
}

static bool
agx_mem_accepts_forwarded_copy(const agx_context *ctx, const agx_instr *I,
                               unsigned s, unsigned dst_reg, unsigned src_reg,
                               unsigned count)
{
   if (I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start || I->agx3_inline_stage)
      return false;

   const bool is_dev_load = I->op == AGX_OPCODE_DEVICE_LOAD;
   const bool is_dev_store = I->op == AGX_OPCODE_DEVICE_STORE;
   const bool is_loc_load = I->op == AGX_OPCODE_LOCAL_LOAD;
   const bool is_loc_store = I->op == AGX_OPCODE_LOCAL_STORE;
   if (!is_dev_load && !is_dev_store && !is_loc_load && !is_loc_store)
      return false;

   if (!agx_bank_compatible(ctx, src_reg, dst_reg))
      return false;

   if (is_dev_load || is_dev_store) {
      const unsigned idx_slot = is_dev_store ? 2u : 1u;
      if (s == idx_slot) {
         /* Device memory register indices must be even-aligned and within the
          * target's register file. Preserve AGX3B vertex r0 position index. */
         const unsigned limit = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B
                                   ? AGX3B_NUM_REGS
                                   : AGX3C_NUM_REGS;
         if ((src_reg & 1u) || src_reg >= limit)
            return false;
         if (is_dev_load &&
             ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
             ctx->stage == MESA_SHADER_VERTEX && I->mask == 3 && dst_reg == 0)
            return false;
      } else if (is_dev_store && s == 0) {
         if (I->memory_is_packed || I->src[0].abs || I->src[0].neg)
            return false;
         if ((src_reg & 1u) && !(dst_reg & 1u))
            return false;
      } else {
         return false;
      }
   } else {
      if (I->src[s].abs || I->src[s].neg)
         return false;
      if (is_loc_store && s == 0) {
         if (I->memory_is_packed || ((src_reg & 1u) && !(dst_reg & 1u)))
            return false;
      }
   }

   if (is_dev_load || is_loc_load) {
      if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_REGISTER ||
          I->dest[0].memory)
         return false;
      const unsigned dr = I->dest[0].value;
      const unsigned dn = agx_index_size_16(I->dest[0]);
      if (agx_regs_overlap(dr, dn, dst_reg, count) ||
          agx_regs_overlap(dr, dn, src_reg, count))
         return false;
   }

   agx_foreach_reg_src(I, t) {
      if (t == s)
         continue;
      const unsigned r = I->src[t].value;
      const unsigned rn = agx_index_size_16(I->src[t]);
      if (agx_regs_overlap(r, rn, dst_reg, count) ||
          agx_regs_overlap(r, rn, src_reg, count))
         return false;
   }

   return true;
}

static bool
agx_is_sync_load_op(const agx_instr *I)
{
   return I->op == AGX_OPCODE_GET_SR || I->op == AGX_OPCODE_LDCF;
}

static bool
agx_is_async_coalesceable_load_op(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
      return I->mask == 0x1;
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
      return true;
   default:
      return false;
   }
}

static bool
agx_is_coalesceable_load_op(const agx_instr *I)
{
   return agx_is_sync_load_op(I) || agx_is_async_coalesceable_load_op(I);
}

static bool
agx_is_wait_carrying_alu_op(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_CONVERT:
      return true;
   default:
      return false;
   }
}

/* Deleting `r_dst = mov r_tmp.discard` after an asynchronous load delays
 * retiring that load's scoreboard wait from the copy to the first consumer of
 * r_dst. Only coalesce when an in-block wait-carrying scalar ALU op consumes
 * r_dst before any intervening async/barrier/control-flow op that could force
 * a standalone wait carrier. */
static bool
agx_async_copy_wait_retires_cleanly(const agx_block *block,
                                    const agx_instr *copy, unsigned dst_reg,
                                    unsigned count)
{
   for (const struct list_head *n = copy->link.next;
        n != &block->instructions; n = n->next) {
      const agx_instr *U = list_entry(n, const agx_instr, link);
      bool reads_dst = false;
      agx_foreach_reg_src(U, s) {
         if (agx_regs_overlap(U->src[s].value, agx_index_size_16(U->src[s]),
                              dst_reg, count)) {
            reads_dst = true;
            break;
         }
      }
      if (reads_dst) {
         return agx_is_wait_carrying_alu_op(U->op) &&
                !U->agx3_tex_coord_stage && !U->agx3_tex_coord_component &&
                !U->agx3_tex_coord_start && !U->agx3_inline_stage;
      }

      agx_foreach_dest(U, d) {
         if (agx_is_null(U->dest[d]))
            continue;
         if (U->dest[d].type == AGX_INDEX_REGISTER && !U->dest[d].memory &&
             agx_regs_overlap(U->dest[d].value, agx_index_size_16(U->dest[d]),
                              dst_reg, count))
            return false;
      }

      if (!agx_is_plain_alu_op(U->op) && U->op != AGX_OPCODE_MOV &&
          U->op != AGX_OPCODE_MOV_IMM)
         return false;
   }

   return false;
}

static bool
agx_def_can_coalesce_to_copy(const agx_context *ctx, const agx_instr *P,
                             unsigned old_dst, unsigned new_dst, unsigned count)
{
   if (P->agx3_tex_coord_stage || P->agx3_tex_coord_component ||
       P->agx3_tex_coord_start || P->agx3_inline_stage || P->nr_dests != 1)
      return false;

   const bool is_load = agx_is_coalesceable_load_op(P);
   if (P->op != AGX_OPCODE_MOV_IMM && !agx_is_plain_alu_op(P->op) && !is_load)
      return false;

   const agx_index dst = P->dest[0];
   if (dst.type != AGX_INDEX_REGISTER || dst.memory || dst.abs || dst.neg ||
       agx_channels(dst) != 1 || dst.value != old_dst ||
       agx_index_size_16(dst) != count)
      return false;

   if (is_load && (old_dst & 1u) == 0 && (new_dst & 1u) != 0)
      return false;

   if (P->op != AGX_OPCODE_MOV_IMM) {
      if (!agx_bank_compatible(ctx, new_dst, old_dst))
         return false;
   } else if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
              new_dst >= 192 && old_dst < 192) {
      return false;
   }

   return true;
}

struct agx_dead_copy_entry {
   agx_instr *def;
   uint16_t dst;
   uint16_t src;
   uint8_t count;
   uint8_t src_count;
};

struct agx_dead_def_entry {
   agx_instr *def;
   uint16_t dst;
   uint8_t count;
   uint32_t seq;
};

static void
agx_kill_copy_touching(struct agx_dead_copy_entry copies[AGX_NUM_REGS],
                       unsigned reg, unsigned nr)
{
   for (unsigned r = 0; r < AGX_NUM_REGS; ++r) {
      if (!copies[r].def)
         continue;
      if (agx_regs_overlap(copies[r].dst, copies[r].count, reg, nr) ||
          agx_regs_overlap(copies[r].src, copies[r].src_count, reg, nr))
         copies[r].def = NULL;
   }
}

static void
agx_kill_def_touching(struct agx_dead_def_entry defs[AGX_NUM_REGS],
                      unsigned reg, unsigned nr)
{
   for (unsigned r = 0; r < AGX_NUM_REGS; ++r) {
      if (!defs[r].def)
         continue;
      if (agx_regs_overlap(defs[r].dst, defs[r].count, reg, nr))
         defs[r].def = NULL;
   }
}

/* Eliminate block-local single-use physical register copies on AGX3 after
 * texture-publication lowering, using exact logical + physical liveness from
 * `.discard` computed by agx_compute_register_cache():
 *   1. Forward: `r_dst = mov r_src` -> forward `r_src` into a killing scalar
 *      STACK_STORE, chained MOV (deleting self-copies), CF compare, or
 *      bank-safe scalar ALU consumer.
 *   2. Backward: `r_tmp = ALU/MOV_IMM(...); ...; r_dst = mov r_tmp.discard` ->
 *      rewrite the producer to write `r_dst` directly when neither `r_tmp`
 *      nor `r_dst` is touched in between. */
unsigned
agx_opt_postra_dead_copies(agx_context *ctx)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble)
      return 0;

   /* Preserve exact post-RA instruction shapes expected by AGX3 end-of-tile
    * block-store matchers (e.g. layered RT0 EOT get_sr + mov sequences). */
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_BLOCK_IMAGE_STORE)
         return 0;
   }

   unsigned removed = 0;
   struct agx_dead_copy_entry copies[AGX_NUM_REGS];
   struct agx_dead_def_entry defs[AGX_NUM_REGS];
   uint32_t last_touch[AGX_NUM_REGS];

   agx_foreach_block(ctx, block) {
      memset(copies, 0, sizeof(copies));
      memset(defs, 0, sizeof(defs));
      memset(last_touch, 0, sizeof(last_touch));
      uint32_t seq = 0;

      agx_foreach_instr_in_block_safe(block, I) {
         seq++;

         bool stack_is_store = false;
         uint32_t tps_half = 0;
         unsigned stack_count = 0;
         const bool is_static_stack =
            agx_is_static_scalar_stack_op(I, &stack_is_store, &tps_half,
                                          &stack_count);
         const bool is_stack_store = is_static_stack && stack_is_store;
         const bool is_stack_load = is_static_stack && !stack_is_store;

         unsigned copy_dst = 0, copy_src = 0, copy_count = 0;
         bool is_copy =
            agx_is_plain_reg_copy(I, &copy_dst, &copy_src, &copy_count);

         /* 1. Forward dead copies into a killing consumer. */
         bool removed_self = false;
         agx_foreach_reg_src(I, s) {
            const agx_index src = I->src[s];
            if (!src.discard || src.memory || src.kill ||
                agx_channels(src) != 1 ||
                (src.size != AGX_SIZE_16 && src.size != AGX_SIZE_32))
               continue;
            const unsigned nr = src.size == AGX_SIZE_32 ? 2u : 1u;
            if (src.value + nr > AGX_NUM_REGS)
               continue;
            struct agx_dead_copy_entry e = copies[src.value];
            if (!e.def || e.dst != src.value || e.count != nr)
               continue;

            bool can_forward = false;
            bool narrow_to_16 = false;
            if (e.src_count != e.count) {
               if (e.count == 2 && e.src_count == 1 &&
                   agx_bitop16_accepts_zext16_copy(ctx, I, s, e.dst, e.src)) {
                  can_forward = true;
                  narrow_to_16 = true;
               }
            } else if (is_stack_store && s == 0 && !src.abs && !src.neg) {
               can_forward = true;
            } else if (is_copy && s == 0 &&
                       (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
                        e.src < 192 || e.dst >= 192)) {
               can_forward = true;
            } else if (agx_alu_accepts_forwarded_copy(ctx, I, s, e.dst, e.src,
                                                      e.count) ||
                       agx_mem_accepts_forwarded_copy(ctx, I, s, e.dst, e.src,
                                                      e.count)) {
               can_forward = true;
            }

            if (!can_forward)
               continue;

            agx_remove_instruction(e.def);
            copies[e.dst].def = NULL;
            I->src[s].value = e.src;
            if (narrow_to_16)
               I->src[s].size = AGX_SIZE_16;
            I->src[s].discard = false;
            I->src[s].cache = false;
            for (unsigned c = 0; c < e.src_count; ++c)
               last_touch[e.src + c] = seq;
            removed++;

            if ((is_copy && copy_dst == e.src) ||
                (narrow_to_16 && (I->truth_table & 0xfu) == UTIL_LUT2(a) &&
                 I->dest[0].value == e.src)) {
               /* Forwarding turned `r_a = mov r_b` into `r_a = mov r_a`. */
               agx_remove_instruction(I);
               removed++;
               removed_self = true;
               break;
            }
            if (is_copy)
               copy_src = e.src;
            else if (narrow_to_16)
               is_copy = agx_is_plain_reg_copy(I, &copy_dst, &copy_src,
                                               &copy_count);
         }

         if (removed_self)
            continue;

         /* 2. Backward def-to-copy coalescing: if I is `r_dst = mov r_tmp.discard`
          * and r_tmp was defined by a tracked single-dest ALU/MOV_IMM/load P
          * with no intervening touch of r_tmp or r_dst, redirect P straight to
          * r_dst. For load/input producers, also require P itself did not read
          * r_dst (`last_touch < d.seq`), and for async loads require an
          * in-block wait-carrying ALU consumer to retire the wait cleanly. */
         if (is_copy && I->src[0].discard) {
            struct agx_dead_def_entry d = defs[copy_src];
            if (d.def && d.dst == copy_src && d.count == copy_count &&
                agx_def_can_coalesce_to_copy(ctx, d.def, copy_src, copy_dst,
                                             copy_count)) {
               const bool is_load_def = agx_is_coalesceable_load_op(d.def);
               bool dst_clean =
                  !agx_is_async_coalesceable_load_op(d.def) ||
                  agx_async_copy_wait_retires_cleanly(block, I, copy_dst,
                                                      copy_count);
               for (unsigned c = 0; dst_clean && c < copy_count; ++c) {
                  if (is_load_def ? (last_touch[copy_dst + c] >= d.seq)
                                  : (last_touch[copy_dst + c] > d.seq)) {
                     dst_clean = false;
                     break;
                  }
               }
               if (dst_clean) {
                  d.def->dest[0].value = copy_dst;
                  d.def->dest[0].cache = false;
                  agx_remove_instruction(I);
                  agx_kill_copy_touching(copies, copy_dst, copy_count);
                  agx_kill_copy_touching(copies, copy_src, copy_count);
                  agx_kill_def_touching(defs, copy_dst, copy_count);
                  agx_kill_def_touching(defs, copy_src, copy_count);
                  for (unsigned c = 0; c < copy_count; ++c) {
                     last_touch[copy_dst + c] = seq;
                     last_touch[copy_src + c] = seq;
                  }
                  defs[copy_dst] = (struct agx_dead_def_entry){
                     .def = d.def,
                     .dst = (uint16_t)copy_dst,
                     .count = (uint8_t)copy_count,
                     .seq = d.seq,
                  };
                  removed++;
                  continue;
               }
            }
         }

         /* Any remaining read of a tracked copy destination or def means it has
          * another consumer before being killed -> stop tracking it. */
         agx_foreach_reg_src(I, s) {
            const unsigned r = I->src[s].value;
            const unsigned rn = agx_index_size_16(I->src[s]);
            for (unsigned c = 0; c < rn && r + c < AGX_NUM_REGS; ++c)
               last_touch[r + c] = seq;
            for (unsigned c = 0; c < AGX_NUM_REGS; ++c) {
               if (copies[c].def &&
                   agx_regs_overlap(copies[c].dst, copies[c].count, r, rn))
                  copies[c].def = NULL;
            }
            agx_kill_def_touching(defs, r, rn);
         }

         /* Conservatively reset across scratch-using texture/image/barrier/
          * call/non-plain ops that may clobber undeclared scratch or
          * control-flow state. */
         const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
         const bool safe_non_alu =
            is_stack_store || is_stack_load ||
            I->op == AGX_OPCODE_DEVICE_STORE ||
            I->op == AGX_OPCODE_LOCAL_STORE ||
            I->op == AGX_OPCODE_IMAGE_WRITE ||
            I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 ||
            I->op == AGX_OPCODE_ST_VARY ||
            I->op == AGX_OPCODE_ST_VARY_MUL_AGX3 ||
            I->op == AGX_OPCODE_ST_VARY_FMA_AGX3 ||
            I->op == AGX_OPCODE_DEVICE_LOAD ||
            I->op == AGX_OPCODE_LOCAL_LOAD ||
            I->op == AGX_OPCODE_GET_SR ||
            I->op == AGX_OPCODE_LDCF ||
            I->op == AGX_OPCODE_ITER ||
            I->op == AGX_OPCODE_ITERPROJ ||
            I->op == AGX_OPCODE_LD_TILE ||
            ((I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             I->dim != AGX_DIM_2D_MS_ARRAY) ||
            (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             I->dim != AGX_DIM_CUBE &&
             I->dim != AGX_DIM_CUBE_ARRAY &&
             !(I->dim == AGX_DIM_2D_ARRAY && I->offset && !I->offset_xyz) &&
             I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS_MIN &&
             I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
             I->lod_mode != AGX_LOD_MODE_LOD_GRAD_MIN);
         if (!safe_non_alu &&
             (!info->can_eliminate || !info->can_reorder ||
              info->schedule_class != AGX_SCHEDULE_CLASS_NONE ||
              I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
              I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD)) {
            memset(copies, 0, sizeof(copies));
            memset(defs, 0, sizeof(defs));
            continue;
         }

         /* Invalidate any tracked copy or def whose register is overwritten. */
         agx_foreach_dest(I, d) {
            const agx_index dest = I->dest[d];
            if (agx_is_null(dest))
               continue;
            const unsigned n = agx_index_size_16(dest);
            if (dest.type != AGX_INDEX_REGISTER || dest.memory ||
                dest.value + n > AGX_NUM_REGS) {
               memset(copies, 0, sizeof(copies));
               memset(defs, 0, sizeof(defs));
               goto next_instr;
            }
            for (unsigned c = 0; c < n; ++c)
               last_touch[dest.value + c] = seq;
            agx_kill_copy_touching(copies, dest.value, n);
            agx_kill_def_touching(defs, dest.value, n);
         }

         unsigned zext_dst = 0, zext_src = 0;
         if (is_copy) {
            copies[copy_dst] = (struct agx_dead_copy_entry){
               .def = I,
               .dst = (uint16_t)copy_dst,
               .src = (uint16_t)copy_src,
               .count = (uint8_t)copy_count,
               .src_count = (uint8_t)copy_count,
            };
         } else {
            if (agx_is_agx3d(&ctx->key->dev) &&
                agx_is_zext16_reg_copy(I, &zext_dst, &zext_src)) {
               copies[zext_dst] = (struct agx_dead_copy_entry){
                  .def = I,
                  .dst = (uint16_t)zext_dst,
                  .src = (uint16_t)zext_src,
                  .count = 2,
                  .src_count = 1,
               };
            }
            if (I->nr_dests == 1 &&
                (I->op == AGX_OPCODE_MOV_IMM ||
                 agx_is_plain_alu_op(I->op) ||
                 agx_is_coalesceable_load_op(I)) &&
                !I->agx3_tex_coord_stage && !I->agx3_tex_coord_component &&
                !I->agx3_tex_coord_start && !I->agx3_inline_stage &&
                I->dest[0].type == AGX_INDEX_REGISTER && !I->dest[0].memory &&
                !I->dest[0].abs && !I->dest[0].neg &&
                agx_channels(I->dest[0]) == 1 &&
                (I->dest[0].size == AGX_SIZE_16 ||
                 I->dest[0].size == AGX_SIZE_32)) {
               const unsigned n = I->dest[0].size == AGX_SIZE_32 ? 2u : 1u;
               const unsigned r = I->dest[0].value;
               if ((r & (n - 1u)) == 0 && r + n <= AGX_NUM_REGS) {
                  defs[r] = (struct agx_dead_def_entry){
                     .def = I,
                     .dst = (uint16_t)r,
                     .count = (uint8_t)n,
                     .seq = seq,
                  };
               }
            }
         }
      next_instr:;
      }
   }

   return removed;
}

static bool
agx_static_stack_byte_range(const agx_instr *I, bool *is_store_out,
                            unsigned *off_out, unsigned *span_out,
                            unsigned *elem_B_out)
{
   const bool is_store = I->op == AGX_OPCODE_STACK_STORE;
   if (!is_store && I->op != AGX_OPCODE_STACK_LOAD)
      return false;

   if (I->shift != 0 || I->memory_byte_offset != 0 || I->mask == 0)
      return false;

   const agx_index off = I->src[is_store ? 1 : 0];
   if (off.type != AGX_INDEX_IMMEDIATE || off.memory || off.neg)
      return false;

   unsigned elem_B;
   switch (I->format) {
   case AGX_FORMAT_I8:
      elem_B = 1;
      break;
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      elem_B = 2;
      break;
   case AGX_FORMAT_I32:
      elem_B = 4;
      break;
   default:
      return false;
   }

   const unsigned nr =
      I->memory_is_packed ? util_bitcount(I->mask) : util_last_bit(I->mask);
   if (nr == 0)
      return false;

   *is_store_out = is_store;
   *off_out = off.value;
   *span_out = nr * elem_B;
   *elem_B_out = elem_B;
   return true;
}

static void
agx_stack_bytes_update(BITSET_WORD *bits, const agx_instr *I, unsigned rel,
                       unsigned span, unsigned elem_B, bool set)
{
   if (I->memory_is_packed) {
      for (unsigned b = 0; b < span; ++b) {
         if (set)
            BITSET_SET(bits, rel + b);
         else
            BITSET_CLEAR(bits, rel + b);
      }
   } else {
      u_foreach_bit(c, I->mask) {
         const unsigned c_rel = rel + c * elem_B;
         for (unsigned b = 0; b < elem_B; ++b) {
            if (set)
               BITSET_SET(bits, c_rel + b);
            else
               BITSET_CLEAR(bits, c_rel + b);
         }
      }
   }
}

static bool
agx_stack_bytes_any(const BITSET_WORD *bits, const agx_instr *I, unsigned rel,
                    unsigned span, unsigned elem_B)
{
   if (I->memory_is_packed) {
      for (unsigned b = 0; b < span; ++b) {
         if (BITSET_TEST(bits, rel + b))
            return true;
      }
   } else {
      u_foreach_bit(c, I->mask) {
         const unsigned c_rel = rel + c * elem_B;
         for (unsigned b = 0; b < elem_B; ++b) {
            if (BITSET_TEST(bits, c_rel + b))
               return true;
         }
      }
   }
   return false;
}

/*
 * Eliminate dead post-RA spill stores to static RA scratch slots
 * ([ctx->spill_base_B, ctx->scratch_size_B)) on AGX3 using backward CFG
 * byte-liveness dataflow (for example after agx_opt_register_cache() forwarded
 * intra-block loads from physical registers, even when another disjoint live
 * range reuses the same spill slot), then compact surviving RA spill slots to
 * reclaim dead scratch bytes while preserving per-access alignment.
 *
 * Scoped to AGX3 (matching track_tps in agx_remove_redundant_physical_copies):
 * on AGX2, agx_insert_waits() has already run and assigned scoreboards / WAITs
 * for STACK_STORE instructions.
 */
unsigned
agx_opt_dead_ra_stack_stores(agx_context *ctx)
{
   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->is_preamble || ctx->scratch_size_B <= ctx->spill_base_B)
      return 0;

   const unsigned base_B = ctx->spill_base_B;
   const unsigned ra_B = ctx->scratch_size_B - base_B;
   if (ra_B > 0x10000u)
      return 0;

   bool has_stack_adjust = false;
   bool has_ra_store = false;
   unsigned num_blocks = 0;
   agx_foreach_block(ctx, block) {
      if ((unsigned)block->index >= num_blocks)
         num_blocks = (unsigned)block->index + 1u;
   }

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_STACK_MAP || I->op == AGX_OPCODE_STACK_UNMAP)
         return 0;
      if (I->op == AGX_OPCODE_STACK_ADJUST) {
         has_stack_adjust = true;
         continue;
      }
      if (I->op != AGX_OPCODE_STACK_LOAD && I->op != AGX_OPCODE_STACK_STORE)
         continue;

      bool is_store = false;
      unsigned off = 0, span = 0, elem_B = 0;
      if (!agx_static_stack_byte_range(I, &is_store, &off, &span, &elem_B)) {
         /* Dynamic variable scratch is strictly below spill_base_B; if
          * spill_base_B == 0 or an unexpected static format appears, bail
          * conservatively. */
         const agx_index off_idx =
            I->src[I->op == AGX_OPCODE_STACK_STORE ? 1 : 0];
         if (base_B == 0 || off_idx.type == AGX_INDEX_IMMEDIATE)
            return 0;
         continue;
      }

      if (off + span <= base_B)
         continue;

      if (off < base_B || off + span > ctx->scratch_size_B)
         return 0;

      if (is_store)
         has_ra_store = true;
   }

   if (!has_ra_store)
      return 0;

   const unsigned words = BITSET_WORDS(ra_B);
   const bool use_cfg_liveness =
      num_blocks > 0 && (uint64_t)num_blocks * words <= 262144u;
   unsigned removed = 0;

   if (use_cfg_liveness) {
      BITSET_WORD *live_in = calloc((size_t)num_blocks * words, sizeof(*live_in));
      BITSET_WORD *cur = calloc(words, sizeof(*cur));
      if (!live_in || !cur) {
         free(live_in);
         free(cur);
         return 0;
      }

      bool changed;
      do {
         changed = false;
         agx_foreach_block_rev(ctx, block) {
            memset(cur, 0, words * sizeof(*cur));
            agx_foreach_successor(block, succ) {
               const BITSET_WORD *s_in = &live_in[(size_t)succ->index * words];
               for (unsigned w = 0; w < words; ++w)
                  cur[w] |= s_in[w];
            }

            agx_foreach_instr_in_block_rev(block, I) {
               agx_block *target = fused_break_target(I);
               if (target && (unsigned)target->index < num_blocks) {
                  const BITSET_WORD *t_in =
                     &live_in[(size_t)target->index * words];
                  for (unsigned w = 0; w < words; ++w)
                     cur[w] |= t_in[w];
               }
               if (I->op != AGX_OPCODE_STACK_LOAD &&
                   I->op != AGX_OPCODE_STACK_STORE)
                  continue;
               bool is_store = false;
               unsigned off = 0, span = 0, elem_B = 0;
               if (!agx_static_stack_byte_range(I, &is_store, &off, &span,
                                                &elem_B) ||
                   off < base_B)
                  continue;
               agx_stack_bytes_update(cur, I, off - base_B, span, elem_B,
                                      !is_store);
            }

            BITSET_WORD *b_in = &live_in[(size_t)block->index * words];
            for (unsigned w = 0; w < words; ++w) {
               if (b_in[w] != cur[w]) {
                  b_in[w] = cur[w];
                  changed = true;
               }
            }
         }
      } while (changed);

      agx_foreach_block(ctx, block) {
         memset(cur, 0, words * sizeof(*cur));
         agx_foreach_successor(block, succ) {
            const BITSET_WORD *s_in = &live_in[(size_t)succ->index * words];
            for (unsigned w = 0; w < words; ++w)
               cur[w] |= s_in[w];
         }

         agx_foreach_instr_in_block_safe_rev(block, I) {
            agx_block *target = fused_break_target(I);
            if (target && (unsigned)target->index < num_blocks) {
               const BITSET_WORD *t_in =
                  &live_in[(size_t)target->index * words];
               for (unsigned w = 0; w < words; ++w)
                  cur[w] |= t_in[w];
            }
            if (I->op != AGX_OPCODE_STACK_LOAD &&
                I->op != AGX_OPCODE_STACK_STORE)
               continue;
            bool is_store = false;
            unsigned off = 0, span = 0, elem_B = 0;
            if (!agx_static_stack_byte_range(I, &is_store, &off, &span,
                                             &elem_B) ||
                off < base_B)
               continue;
            const unsigned rel = off - base_B;
            if (is_store) {
               if (!agx_stack_bytes_any(cur, I, rel, span, elem_B)) {
                  agx_remove_instruction(I);
                  removed++;
               } else {
                  agx_stack_bytes_update(cur, I, rel, span, elem_B, false);
               }
            } else {
               agx_stack_bytes_update(cur, I, rel, span, elem_B, true);
            }
         }
      }

      free(live_in);
      free(cur);
   } else {
      BITSET_WORD *read_bytes = BITSET_CALLOC(ra_B);
      if (!read_bytes)
         return 0;

      agx_foreach_instr_global(ctx, I) {
         if (I->op != AGX_OPCODE_STACK_LOAD)
            continue;
         bool is_store = false;
         unsigned off = 0, span = 0, elem_B = 0;
         if (!agx_static_stack_byte_range(I, &is_store, &off, &span, &elem_B) ||
             off < base_B)
            continue;
         agx_stack_bytes_update(read_bytes, I, off - base_B, span, elem_B, true);
      }

      agx_foreach_instr_global_safe(ctx, I) {
         if (I->op != AGX_OPCODE_STACK_STORE)
            continue;
         bool is_store = false;
         unsigned off = 0, span = 0, elem_B = 0;
         if (!agx_static_stack_byte_range(I, &is_store, &off, &span, &elem_B) ||
             off < base_B)
            continue;
         if (!agx_stack_bytes_any(read_bytes, I, off - base_B, span, elem_B)) {
            agx_remove_instruction(I);
            removed++;
         }
      }

      free(read_bytes);
   }

   if (!removed)
      return 0;

   /* Compact surviving AGX3 RA spill slots (when no AGX_OPCODE_STACK_ADJUST is
    * present) so removed stores also shrink the TPS scratch frame. */
   if (has_stack_adjust)
      return removed;

   BITSET_WORD *used_bytes = BITSET_CALLOC(ra_B);
   uint8_t *byte_align = calloc(ra_B, sizeof(*byte_align));
   uint32_t *remap = calloc(ra_B, sizeof(*remap));
   if (!used_bytes || !byte_align || !remap) {
      free(used_bytes);
      free(byte_align);
      free(remap);
      return removed;
   }

   agx_foreach_instr_global(ctx, I) {
      if (I->op != AGX_OPCODE_STACK_LOAD && I->op != AGX_OPCODE_STACK_STORE)
         continue;
      bool is_store = false;
      unsigned off = 0, span = 0, elem_B = 0;
      if (!agx_static_stack_byte_range(I, &is_store, &off, &span, &elem_B) ||
          off < base_B)
         continue;
      const unsigned rel = off - base_B;
      for (unsigned b = 0; b < span; ++b)
         BITSET_SET(used_bytes, rel + b);
      if (elem_B > byte_align[rel])
         byte_align[rel] = (uint8_t)elem_B;
   }

   unsigned cursor = base_B;
   unsigned pos = 0;
   while (pos < ra_B) {
      if (!BITSET_TEST(used_bytes, pos)) {
         pos++;
         continue;
      }
      const unsigned run_start = pos;
      unsigned run_align = 1;
      while (pos < ra_B && BITSET_TEST(used_bytes, pos)) {
         if (byte_align[pos] > run_align)
            run_align = byte_align[pos];
         pos++;
      }
      const unsigned run_len = pos - run_start;
      /* Preserve (offset mod run_align) so every aligned access inside the
       * contiguous run stays identically aligned after compaction. */
      const unsigned rem = (base_B + run_start) & (run_align - 1u);
      const unsigned cur_rem = cursor & (run_align - 1u);
      const unsigned pad = (rem - cur_rem) & (run_align - 1u);
      const unsigned new_off = cursor + pad;
      assert(new_off <= base_B + run_start);
      assert(new_off + run_len <= ctx->scratch_size_B);
      for (unsigned b = 0; b < run_len; ++b)
         remap[run_start + b] = new_off + b;
      cursor = new_off + run_len;
   }

   if (cursor < ctx->scratch_size_B) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op != AGX_OPCODE_STACK_LOAD && I->op != AGX_OPCODE_STACK_STORE)
            continue;
         bool is_store = false;
         unsigned off = 0, span = 0, elem_B = 0;
         if (!agx_static_stack_byte_range(I, &is_store, &off, &span, &elem_B) ||
             off < base_B)
            continue;
         I->src[is_store ? 1 : 0].value = remap[off - base_B];
      }
      ctx->scratch_size_B =
         cursor > base_B ? MIN2(ctx->scratch_size_B, align(cursor, 4u)) : base_B;
   }

   free(used_bytes);
   free(byte_align);
   free(remap);
   return removed;
}

/*
 * Mark last-use sources to allow the hardware to discard from the register
 * cache. Last use information follows immediately from (post-RA) liveness
 * analysis: a register is dead immediately after its last use.
 *
 * Mark cache hints on sources/destinations to encourage the hardware to make
 * better use of the register cache. This is a simple local analysis.
 */
void
agx_opt_register_cache(agx_context *ctx)
{
   agx_remove_redundant_physical_copies(ctx);
   agx_compute_register_cache(ctx);
}
