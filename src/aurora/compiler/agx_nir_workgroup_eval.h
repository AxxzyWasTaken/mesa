/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/nir/nir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AGX_WG_LANES 32

/* Values of integer NIR in every invocation of a workgroup, for the code whose
 * values depend on nothing but which invocation runs it.
 */
struct agx_workgroup_eval;

/* NULL if the numbering of the invocations is not known, if some may leave the
 * shader early, or if it accesses shared memory other than in the ways of
 * agx_is_shared_access().
 */
struct agx_workgroup_eval *agx_workgroup_eval_create(nir_shader *shader);
void agx_workgroup_eval_destroy(struct agx_workgroup_eval *eval);

/* Invocations in the workgroup, a multiple of AGX_WG_LANES. Invocation i is
 * lane i % AGX_WG_LANES of subgroup i / AGX_WG_LANES.
 */
unsigned agx_workgroup_eval_invocations(const struct agx_workgroup_eval *eval);

/* The value in each invocation, or NULL if it is not known. It stays valid
 * until the evaluator is destroyed. The value of an instruction that not every
 * invocation executes is the one it would have.
 */
const uint32_t *agx_workgroup_eval_scalar(struct agx_workgroup_eval *eval,
                                          nir_scalar s);

/* Which of the invocations that run an if also run a block of it */
struct agx_wg_guard {
   /* The condition in each invocation, or NULL if all of them run the block */
   const uint32_t *cond;

   /* Whether the block is in the then or the else branch */
   bool is_then;
};

/* Find that out for a block directly in an if. False if it is not known. */
bool agx_workgroup_eval_guard(struct agx_workgroup_eval *eval,
                              nir_block *block, struct agx_wg_guard *guard);

static inline bool
agx_wg_guard_passes(const struct agx_wg_guard *guard, unsigned invocation)
{
   return !guard->cond || (guard->cond[invocation] != 0) == guard->is_then;
}

/* Whether a block directly in an if is in the then branch */
bool agx_block_is_then(const nir_block *block);

/* Bytes of shared memory a load, store or atomic may access, over all the
 * invocations. False if it has no known bound.
 */
bool agx_workgroup_eval_shared_range(struct agx_workgroup_eval *eval,
                                     nir_intrinsic_instr *intr,
                                     uint32_t *start, uint32_t *end);

/* Whether every invocation of the workgroup executes the block, once. That
 * needs the shader to have no early exits, as agx_workgroup_eval_create()
 * checks.
 */
static inline bool
agx_block_is_top_level(const nir_block *block)
{
   return block->cf_node.parent->type == nir_cf_node_function;
}

static inline bool
agx_is_shared_access(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_load_shared ||
          intr->intrinsic == nir_intrinsic_store_shared ||
          intr->intrinsic == nir_intrinsic_shared_atomic ||
          intr->intrinsic == nir_intrinsic_shared_atomic_swap;
}

/* Size of a component */
static inline unsigned
agx_shared_access_bit_size(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_shared
             ? nir_src_bit_size(intr->src[0])
             : intr->def.bit_size;
}

/* Bytes one invocation accesses, counted from its address. */
unsigned agx_shared_access_bytes(const nir_intrinsic_instr *intr);

/* Whether a barrier makes the whole workgroup wait, and orders what it did to
 * shared memory before and after.
 */
bool agx_is_shared_workgroup_barrier(const nir_intrinsic_instr *intr);

#ifdef __cplusplus
}
#endif
