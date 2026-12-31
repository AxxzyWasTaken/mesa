/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

struct nir_block;
struct nir_function_impl;
struct nir_instr;

struct agx_nir_pressure_state {
   bool ready;
   unsigned ssa_alloc;
   unsigned num_blocks;
   unsigned shader_peak;
   uint8_t *halves;
   uint16_t *blk_peak;
   void *live;
};

void agx_nir_pressure_ensure(struct agx_nir_pressure_state *ps,
                             struct nir_function_impl *impl, void *mem_ctx);
unsigned agx_nir_pressure_block_order_peak(
   struct nir_block *block, struct nir_instr *const *order, unsigned count,
   const struct agx_nir_pressure_state *ps);
bool agx_nir_pressure_fits_occupancy(unsigned shader_peak,
                                     unsigned blk_peak_before,
                                     unsigned blk_peak_after,
                                     unsigned extra_guard_halves,
                                     unsigned max_regs);
