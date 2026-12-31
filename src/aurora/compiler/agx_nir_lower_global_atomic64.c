/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * AGX device atomics are 32-bit only across AGX2 and AGX3.  To support
 * VK_KHR_shader_atomic_int64 (shaderBufferInt64Atomics) and 64-bit float
 * buffer atomics (lowered via 64-bit global cmpxchg loops), lower 64-bit
 * integer global atomics and 64-bit ACCESS_ATOMIC global loads/stores to a
 * striped 32-bit sequence-lock array in device memory (65536 dwords = 256 KiB,
 * with slots [0, 1024) reserved for shared-atomic64 overflow spinlocks and
 * [1024, 65536) used by global seqlocks), whose GPU virtual address is
 * published through the root descriptor table.
 *
 * Seqlock encoding & 1-shot read/mismatch fast path:
 * Each 32-bit stripe lock word encodes `(seq << 1) | locked` (zero-initialized
 * to 0 = unlocked, seq 0).  Writers acquire `even -> even | 1` via 32-bit
 * cmpxchg and release to `even + 2` (wrapping mod 2^32) via 32-bit atomic xchg
 * after a device release fence.  Before ever touching the spinlock, 64-bit
 * ACCESS_ATOMIC loads and 64-bit cmpxchg perform a single tear-free lock-free
 * seqlock snapshot (`s1` even -> acquire fence -> coherent/volatile 2x32 load
 * -> acquire fence -> `s2 == s1`).  atomic_load64 completes lock-free on
 * `s1 == s2`; cmpxchg completes lock-free whenever `old != cmp` (and skips the
 * second fence + `s2` load immediately if `old == cmp`).  On any contention
 * (`(s1 & 1) != 0` or `s1 != s2`) or cmpxchg match, lanes fall straight through
 * to the subgroup-safe spinlock with zero indefinite seqlock spinning.
 *
 * Subgroup coalescing for same-(addr, cmp) cmpxchg:
 * Non-volatile 64-bit cmpxchg peels up to 8 duplicate `(addr, cmp)` groups in
 * pure registers (breaking early after 3 unique misses or <= 1 unclaimed lane
 * so distinct-address waves execute in full 32-wide parallel without
 * serialization).  One elected leader per duplicate group plus all distinct
 * lanes execute the seqlock/spinlock path in parallel.  If the leader fails
 * (`old != cmp`), followers linearly observe `old`; if the leader succeeds
 * (`old == cmp`) with `rep != cmp`, `*addr` now holds `rep != cmp` so followers
 * linearly fail right after the leader and observe `rep`.  In the rare no-op
 * CAS case (`old == cmp && rep == cmp`), the leader and any no-op followers
 * (`rep == cmp`) complete on iteration 1 while non-no-op followers (`rep !=
 * cmp`) re-enter the outer loop for a single second round (bounding outer
 * iterations to <= 2 while preserving lock-protected release ordering and
 * exact Vulkan Memory Model linearizability).
 *
 * SIMT deadlock freedom & starvation avoidance:
 * Inside the spinlock retry loop, each active lane performs TTAS (`(cur & 1)
 * == 0` before `cmpxchg(cur -> cur | 1)`).  Winning lanes break out via a
 * shallow top-level loop exit before backoff runs.  When another lane in the
 * same subgroup acquired on this iteration (`ballot(done_now) != 0`), remaining
 * contending lanes reset backoff to 1 and skip the backoff fence loop
 * altogether, eliminating intra-subgroup exponential fence storms while
 * preserving bounded exponential device-fence backoff (1..64) for genuine
 * inter-workgroup contention.  Failed cmpxchg inside the critical section
 * (`old != cmp`) performs no payload store and skips the redundant device
 * release fence before unlocking.
 *
 * Unused-result 64-bit min/max atomics (such as UE5 Nanite VisBuffer depth
 * tests) additionally perform a lock-free coherent 32-bit high-word early-out
 * before acquiring the spinlock and after each retry, and all 64-bit min/max
 * atomics skip redundant coherent stores when the value is unchanged.
 *
 * Fragment shaders guard the entire lowering with !nir_is_helper_invocation()
 * so helper and demoted lanes never spin on or mutate memory (returning 0).
 */

/* Slots [0, 1024) of dev->shared_atomic64_locks are shared with
 * agx_nir_lower_shared_atomic64_ex() overflow spinlocks, which expect 0 to
 * mean unlocked and unlock by writing 0.  Keep monotonic even/odd global
 * seqlocks strictly disjoint in [1024, AGX_GLOBAL_ATOMIC64_LOCKS). */
#define AGX_GLOBAL_ATOMIC64_RESERVED_SLOTS 1024u
#define AGX_GLOBAL_ATOMIC64_MAX_COALESCE_GROUPS 8u
#define AGX_GLOBAL_ATOMIC64_MAX_COALESCE_MISSES 3u


static bool
atomic64_result_unused(const nir_def *def, unsigned depth)
{
   if (list_is_empty(&def->uses))
      return true;
   if (depth >= 4)
      return false;

   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      const nir_instr *parent = nir_src_use_instr(src);
      const nir_def *parent_def = NULL;
      if (parent->type == nir_instr_type_phi) {
         parent_def = &nir_instr_as_phi(parent)->def;
      } else if (parent->type == nir_instr_type_alu) {
         parent_def = &nir_instr_as_alu(parent)->def;
      } else {
         return false;
      }
      if (!atomic64_result_unused(parent_def, depth + 1))
         return false;
   }
   return true;
}

static bool
is_minmax_atomic_op(nir_atomic_op op)
{
   return op == nir_atomic_op_umax || op == nir_atomic_op_umin ||
          op == nir_atomic_op_imax || op == nir_atomic_op_imin;
}

static nir_def *
minmax_high_word_loses(nir_builder *b, nir_atomic_op op, nir_def *rhs_hi,
                       nir_def *cur_hi)
{
   switch (op) {
   case nir_atomic_op_umax:
      return nir_ult(b, rhs_hi, cur_hi);
   case nir_atomic_op_umin:
      return nir_ult(b, cur_hi, rhs_hi);
   case nir_atomic_op_imax:
      return nir_ilt(b, rhs_hi, cur_hi);
   case nir_atomic_op_imin:
      return nir_ilt(b, cur_hi, rhs_hi);
   default:
      UNREACHABLE("unexpected minmax atomic op");
   }
}

static bool
is_int_atomic_op(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
      return true;
   default:
      return false;
   }
}

static bool
is_global_atomic64(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      return intr->def.bit_size == 64 &&
             is_int_atomic_op(nir_intrinsic_atomic_op(intr));
   case nir_intrinsic_load_global:
      return intr->def.bit_size == 64 && intr->def.num_components == 1 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   case nir_intrinsic_store_global:
      return nir_src_bit_size(intr->src[0]) == 64 &&
             intr->src[0].ssa->num_components == 1 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   default:
      return false;
   }
}

static void
emit_device_fence(nir_builder *b, nir_memory_semantics semantics)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = semantics,
               .memory_modes = nir_var_mem_global | nir_var_mem_ssbo);
}

static nir_def *
load_word(nir_builder *b, nir_def *addr, enum gl_access_qualifier extra_access)
{
   return nir_load_global(b, 1, 32, addr, .align_mul = 4,
                          .access = ACCESS_COHERENT | ACCESS_VOLATILE |
                                    extra_access);
}

static void
store_value(nir_builder *b, nir_def *value, nir_def *addr, nir_def *addr_hi,
            enum gl_access_qualifier extra_access)
{
   const enum gl_access_qualifier access =
      ACCESS_COHERENT | ACCESS_VOLATILE | extra_access;
   nir_store_global(b, nir_unpack_64_2x32_split_x(b, value), addr,
                    .write_mask = 1, .align_mul = 4, .access = access);
   nir_store_global(b, nir_unpack_64_2x32_split_y(b, value), addr_hi,
                    .write_mask = 1, .align_mul = 4, .access = access);
}

static nir_def *
build_lock_va(nir_builder *b, nir_def *addr, uint32_t lock_table_root_offset)
{
   static_assert(AGX_GLOBAL_ATOMIC64_LOCKS >=
                    2u * AGX_GLOBAL_ATOMIC64_RESERVED_SLOTS,
                 "Global atomic64 seqlock table must exceed reserved slots");

   nir_def *root_ptr =
      nir_iadd_imm(b, nir_load_root_agx(b), lock_table_root_offset);
   nir_def *table_va = nir_load_global(
      b, 1, 64, root_ptr, .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);

   nir_def *addr64 = nir_ushr_imm(b, addr, 3);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, addr64);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, addr64);
   nir_def *h = nir_imul_imm(b, nir_ixor(b, lo, hi), 0x9e3779b1u);
   nir_def *slot = nir_iand_imm(b, nir_ixor(b, h, nir_ushr_imm(b, h, 16)),
                                AGX_GLOBAL_ATOMIC64_LOCKS - 1u);
   slot = nir_bcsel(b, nir_ult_imm(b, slot, AGX_GLOBAL_ATOMIC64_RESERVED_SLOTS),
                    nir_ior_imm(b, slot, AGX_GLOBAL_ATOMIC64_RESERVED_SLOTS),
                    slot);
   return nir_iadd(b, table_va, nir_u2u64(b, nir_ishl_imm(b, slot, 2)));
}

/* Elect the lowest active lane in the current subgroup execution mask using
 * only AGX-native intrinsics so lowering works both before and after
 * agx_nir_lower_subgroups_for_target() (e.g. deferred geometry shaders). */
static nir_def *
emit_subgroup_elect(nir_builder *b)
{
   switch (b->shader->info.stage) {
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_FRAGMENT:
   case MESA_SHADER_MESH:
      return nir_ieq_imm(b, nir_load_active_subgroup_invocation_agx(b, 16), 0);
   default: {
      nir_def *active = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def *lowest = nir_iand(b, active, nir_ineg(b, active));
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *my_bit = nir_ishl(b, nir_imm_int(b, 1), lane);
      return nir_ieq(b, my_bit, lowest);
   }
   }
}

/* Broadcast a 32-bit scalar from the unique active lane where `elect` is true
 * using a native whole-subgroup integer sum reduction (no shuffle and no
 * divergent-shuffle scratch register). */
static nir_def *
broadcast_elected_u32(nir_builder *b, nir_def *elect, nir_def *x)
{
   if (nir_def_is_const(x))
      return x;
   nir_def *masked = nir_bcsel(b, elect, x, nir_imm_int(b, 0));
   return nir_reduce(b, masked, .reduction_op = nir_op_iadd);
}

static nir_def *
broadcast_elected_u64(nir_builder *b, nir_def *elect, nir_def *x)
{
   if (nir_def_is_const(x))
      return x;
   nir_def *lo =
      broadcast_elected_u32(b, elect, nir_unpack_64_2x32_split_x(b, x));
   nir_def *hi =
      broadcast_elected_u32(b, elect, nir_unpack_64_2x32_split_y(b, x));
   return nir_pack_64_2x32_split(b, lo, hi);
}

static nir_def *
emit_seqlock_and_spinlock(nir_builder *b, nir_intrinsic_instr *intr,
                          nir_def *addr, uint32_t lock_table_root_offset,
                          enum gl_access_qualifier extra_access)
{
   const bool load = intr->intrinsic == nir_intrinsic_load_global;
   const bool store = intr->intrinsic == nir_intrinsic_store_global;
   const bool swap = intr->intrinsic == nir_intrinsic_global_atomic_swap;
   const bool rmw = intr->intrinsic == nir_intrinsic_global_atomic;
   const enum gl_access_qualifier lock_access =
      ACCESS_COHERENT | ACCESS_VOLATILE | extra_access;
   const nir_atomic_op rmw_op =
      rmw ? nir_intrinsic_atomic_op(intr) : nir_atomic_op_iadd;
   const bool minmax = rmw && is_minmax_atomic_op(rmw_op);
   const bool minmax_unused = minmax && atomic64_result_unused(&intr->def, 0);

   nir_variable *result_var = NULL;
   if (!store) {
      result_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(),
                                             "atomic64_old");
      nir_store_var(b, result_var, nir_imm_int64(b, 0), 1);
   }

   nir_def *addr_hi = nir_iadd_imm(b, addr, 4);
   nir_def *rhs_hi =
      minmax_unused ? nir_unpack_64_2x32_split_y(b, intr->src[1].ssa) : NULL;

   /* Lock-free 32-bit high-word early-out for unused-result 64-bit min/max:
    * if the coherent high word already beats rhs_hi strictly, the full 64-bit
    * comparison is guaranteed to be a no-op regardless of the low word, so
    * skip the lock-table lookup and spinlock completely. */
   nir_if *fast_if = NULL;
   if (minmax_unused) {
      nir_def *cur_hi = load_word(b, addr_hi, extra_access);
      nir_def *need_lock =
         nir_inot(b, minmax_high_word_loses(b, rmw_op, rhs_hi, cur_hi));
      fast_if = nir_push_if(b, need_lock);
   }

   nir_def *lock_addr = build_lock_va(b, addr, lock_table_root_offset);

   nir_variable *done_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "atomic64_done");
   nir_store_var(b, done_var, nir_imm_false(b), 1);

   /* 1-shot lock-free seqlock fast path for atomic_load64 and cmpxchg
    * mismatch: never spins on the seqlock so SIMT livelock/starvation is
    * impossible.  Coherent/volatile s1, (lo, hi), and s2 separated by device
    * acquire fences guarantee a tear-free linearizable snapshot whenever s1
    * is even and s1 == s2. */
   if (load || swap) {
      nir_def *s1 = load_word(b, lock_addr, extra_access);
      nir_if *even =
         nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, s1, 1u), 0u));
      {
         emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);
         nir_def *lo = load_word(b, addr, extra_access);
         nir_def *hi = load_word(b, addr_hi, extra_access);
         nir_def *old_val = nir_pack_64_2x32_split(b, lo, hi);

         nir_if *mismatch_if = NULL;
         if (swap) {
            /* If old_val == cmp we must fall through to the spinlock anyway,
             * so skip the trailing acquire fence and s2 validation load. */
            mismatch_if =
               nir_push_if(b, nir_ine(b, old_val, intr->src[1].ssa));
         }

         emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);
         nir_def *s2 = load_word(b, lock_addr, extra_access);
         nir_if *consistent = nir_push_if(b, nir_ieq(b, s1, s2));
         {
            nir_store_var(b, result_var, old_val, 1);
            nir_store_var(b, done_var, nir_imm_true(b), 1);
         }
         nir_pop_if(b, consistent);

         if (mismatch_if)
            nir_pop_if(b, mismatch_if);
      }
      nir_pop_if(b, even);
   }

   nir_if *need_spin =
      (load || swap) ? nir_push_if(b, nir_inot(b, nir_load_var(b, done_var)))
                     : NULL;

   nir_variable *backoff_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "atomic64_backoff");
   nir_store_var(b, backoff_var, nir_imm_int(b, 1), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      /* Test-and-test-and-set on the even/odd seqlock word: read with a
       * coherent load before issuing write-intent cmpxchg(even -> even | 1). */
      nir_def *cur = load_word(b, lock_addr, extra_access);
      nir_if *maybe_free =
         nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, cur, 1u), 0u));
      {
         nir_def *locked = nir_ior_imm(b, cur, 1u);
         nir_def *prev = nir_global_atomic_swap(
            b, 32, lock_addr, cur, locked,
            .atomic_op = nir_atomic_op_cmpxchg, .access = lock_access);

         nir_if *acquired = nir_push_if(b, nir_ieq(b, prev, cur));
         {
            emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);

            if (store) {
               store_value(b, intr->src[0].ssa, addr, addr_hi, extra_access);
               emit_device_fence(b, NIR_MEMORY_RELEASE |
                                    NIR_MEMORY_MAKE_AVAILABLE);
            } else {
               nir_def *lo = load_word(b, addr, extra_access);
               nir_def *hi = load_word(b, addr_hi, extra_access);
               nir_def *old_val = nir_pack_64_2x32_split(b, lo, hi);
               nir_store_var(b, result_var, old_val, 1);

               if (swap) {
                  nir_def *cmp = intr->src[1].ssa;
                  nir_def *rep = intr->src[2].ssa;
                  /* old_val == cmp consumes both lo and hi before the branch,
                   * so on mismatch both loads have already completed and no
                   * payload store occurred; only the matching path needs the
                   * device release fence before unlocking. */
                  nir_if *match = nir_push_if(b, nir_ieq(b, old_val, cmp));
                  {
                     store_value(b, rep, addr, addr_hi, extra_access);
                     emit_device_fence(b, NIR_MEMORY_RELEASE |
                                          NIR_MEMORY_MAKE_AVAILABLE);
                  }
                  nir_pop_if(b, match);
               } else if (rmw) {
                  nir_def *rhs = intr->src[1].ssa;
                  nir_def *next;
                  if (rmw_op == nir_atomic_op_xchg) {
                     /* xchg has no data dependency from old_val to rhs, so
                      * retire the 2x32-bit loads before issuing stores to the
                      * same VA. */
                     emit_device_fence(b, NIR_MEMORY_ACQUIRE |
                                          NIR_MEMORY_MAKE_VISIBLE);
                     next = rhs;
                  } else {
                     next = nir_build_alu2(b, nir_atomic_op_to_alu(rmw_op),
                                           old_val, rhs);
                  }
                  if (minmax) {
                     nir_if *changed =
                        nir_push_if(b, nir_ine(b, next, old_val));
                     {
                        store_value(b, next, addr, addr_hi, extra_access);
                     }
                     nir_pop_if(b, changed);
                  } else {
                     store_value(b, next, addr, addr_hi, extra_access);
                  }
                  emit_device_fence(b, NIR_MEMORY_RELEASE |
                                       NIR_MEMORY_MAKE_AVAILABLE);
               } else {
                  /* atomic_load64 fallback: retire (lo, hi) before unlocking
                   * so no subsequent writer can overwrite the payload before
                   * both words land. */
                  emit_device_fence(b, NIR_MEMORY_RELEASE |
                                       NIR_MEMORY_MAKE_AVAILABLE);
               }
            }

            /* Unlock to the next even sequence number (cur + 2, wrapping mod
             * 2^32 so 0xfffffffe -> 0xffffffff -> 0x00000000 stays even). */
            nir_global_atomic(b, 32, lock_addr, nir_iadd_imm(b, cur, 2u),
                              .atomic_op = nir_atomic_op_xchg,
                              .access = lock_access);

            nir_store_var(b, done_var, nir_imm_true(b), 1);
         }
         nir_pop_if(b, acquired);
      }
      nir_pop_if(b, maybe_free);

      /* Check subgroup progress BEFORE breaking winning lanes out so losing
       * lanes in the same subgroup know the lock just changed hands locally. */
      nir_def *done_now = nir_load_var(b, done_var);
      nir_def *subgroup_progress =
         nir_ine_imm(b, nir_ballot(b, 1, 32, done_now), 0u);

      /* Shallow top-level break: lanes that completed exit immediately without
       * paying any backoff; contending lanes yield only on external contention. */
      nir_break_if(b, done_now);

      nir_if *need_backoff = nir_push_if(b, nir_inot(b, subgroup_progress));
      {
         nir_def *delay = nir_load_var(b, backoff_var);
         nir_variable *cnt_var = nir_local_variable_create(
            b->impl, glsl_uint_type(), "atomic64_cnt");
         nir_store_var(b, cnt_var, delay, 1);
         nir_loop *backoff_loop = nir_push_loop(b);
         {
            emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);
            nir_def *rem = nir_iadd_imm(b, nir_load_var(b, cnt_var), -1);
            nir_store_var(b, cnt_var, rem, 1);
            nir_break_if(b, nir_ieq_imm(b, rem, 0));
         }
         nir_pop_loop(b, backoff_loop);

         nir_store_var(b, backoff_var,
                       nir_umin(b, nir_ishl_imm(b, delay, 1),
                                nir_imm_int(b, 64)),
                       1);
      }
      nir_push_else(b, need_backoff);
      {
         /* Another lane in this subgroup acquired and released the lock on
          * this iteration: reset backoff to 1 and retry immediately without
          * burning device fences. */
         nir_store_var(b, backoff_var, nir_imm_int(b, 1), 1);
      }
      nir_pop_if(b, need_backoff);

      /* Re-check the high word after yielding so losing lanes exit lock-free
       * as soon as a winning lane publishes a strictly better value. */
      if (minmax_unused) {
         nir_def *cur_hi = load_word(b, addr_hi, extra_access);
         nir_break_if(b, minmax_high_word_loses(b, rmw_op, rhs_hi, cur_hi));
      }
   }
   nir_pop_loop(b, loop);

   if (need_spin)
      nir_pop_if(b, need_spin);

   if (fast_if)
      nir_pop_if(b, fast_if);

   return store ? NULL : nir_load_var(b, result_var);
}

static nir_def *
emit_coalesced_cmpxchg(nir_builder *b, nir_intrinsic_instr *intr, nir_def *addr,
                       uint32_t lock_table_root_offset,
                       enum gl_access_qualifier extra_access)
{
   nir_def *cmp = intr->src[1].ssa;
   nir_def *rep = intr->src[2].ssa;

   nir_variable *result_var = nir_local_variable_create(
      b->impl, glsl_uint64_t_type(), "atomic64_cas_old");
   nir_store_var(b, result_var, nir_imm_int64(b, 0), 1);

   nir_variable *cas_done_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "atomic64_cas_done");
   nir_store_var(b, cas_done_var, nir_imm_false(b), 1);

   /* Outer loop retires all lanes on iteration 1 for every normal case
    * (leader_old != cmp || leader_rep != cmp).  In the rare no-op CAS edge
    * case where a peeled leader succeeds with leader_rep == cmp (leaving
    * *addr == cmp), the leader and any no-op followers (rep == cmp) complete
    * on iteration 1 while non-no-op followers (rep != cmp) re-enter for a
    * single second round (bounding outer iterations to <= 2). */
   nir_loop *outer = nir_push_loop(b);
   {
      nir_variable *claimed_var = nir_local_variable_create(
         b->impl, glsl_bool_type(), "atomic64_claimed");
      nir_store_var(b, claimed_var, nir_imm_false(b), 1);

      nir_variable *is_leader_var = nir_local_variable_create(
         b->impl, glsl_bool_type(), "atomic64_leader");
      nir_store_var(b, is_leader_var, nir_imm_true(b), 1);

      nir_variable *group_id_var = nir_local_variable_create(
         b->impl, glsl_uint_type(), "atomic64_group");
      nir_store_var(b, group_id_var, nir_imm_int(b, 0), 1);

      nir_variable *num_groups_var = nir_local_variable_create(
         b->impl, glsl_uint_type(), "atomic64_ngroups");
      nir_store_var(b, num_groups_var, nir_imm_int(b, 0), 1);

      nir_variable *misses_var = nir_local_variable_create(
         b->impl, glsl_uint_type(), "atomic64_misses");
      nir_store_var(b, misses_var, nir_imm_int(b, 0), 1);

      /* Pure-register peeling of up to AGX_GLOBAL_ATOMIC64_MAX_COALESCE_GROUPS
       * duplicate (addr, cmp) groups.  Distinct-address lanes stay
       * is_leader=true, group_id=0 and execute in full parallel alongside all
       * peeled leaders. */
      nir_loop *peel_loop = nir_push_loop(b);
      {
         nir_def *unclaimed = nir_inot(b, nir_load_var(b, claimed_var));
         nir_def *unclaimed_mask = nir_ballot(b, 1, 32, unclaimed);
         nir_def *has_two_unclaimed = nir_ine_imm(
            b, nir_iand(b, unclaimed_mask, nir_iadd_imm(b, unclaimed_mask, -1)),
            0u);
         nir_break_if(b, nir_inot(b, has_two_unclaimed));

         nir_def *ng = nir_load_var(b, num_groups_var);
         nir_def *ms = nir_load_var(b, misses_var);
         nir_break_if(
            b, nir_ior(
                  b, nir_uge_imm(b, ng, AGX_GLOBAL_ATOMIC64_MAX_COALESCE_GROUPS),
                  nir_uge_imm(b, ms, AGX_GLOBAL_ATOMIC64_MAX_COALESCE_MISSES)));

         nir_variable *found_dup_var = nir_local_variable_create(
            b->impl, glsl_bool_type(), "atomic64_dup");
         nir_store_var(b, found_dup_var, nir_imm_false(b), 1);

         nir_if *in_unclaimed = nir_push_if(b, unclaimed);
         {
            nir_def *elect = emit_subgroup_elect(b);
            nir_def *l_addr = broadcast_elected_u64(b, elect, addr);
            nir_def *l_cmp = broadcast_elected_u64(b, elect, cmp);
            nir_def *same =
               nir_iand(b, nir_ieq(b, addr, l_addr), nir_ieq(b, cmp, l_cmp));
            nir_def *has_dup = nir_ine_imm(
               b, nir_ballot(b, 1, 32, nir_iand(b, same, nir_inot(b, elect))),
               0u);

            nir_if *dup_if = nir_push_if(b, has_dup);
            {
               nir_if *match_if = nir_push_if(b, same);
               {
                  nir_store_var(b, claimed_var, nir_imm_true(b), 1);
                  nir_store_var(b, is_leader_var, elect, 1);
                  nir_store_var(b, group_id_var, nir_iadd_imm(b, ng, 1u), 1);
               }
               nir_pop_if(b, match_if);
               nir_store_var(b, found_dup_var, nir_imm_true(b), 1);
            }
            nir_push_else(b, dup_if);
            {
               nir_if *elect_if = nir_push_if(b, elect);
               {
                  nir_store_var(b, claimed_var, nir_imm_true(b), 1);
               }
               nir_pop_if(b, elect_if);
            }
            nir_pop_if(b, dup_if);
         }
         nir_pop_if(b, in_unclaimed);

         nir_def *dup_uniform = nir_ine_imm(
            b, nir_ballot(b, 1, 32, nir_load_var(b, found_dup_var)), 0u);
         nir_store_var(b, num_groups_var,
                       nir_bcsel(b, dup_uniform, nir_iadd_imm(b, ng, 1u), ng),
                       1);
         nir_store_var(b, misses_var,
                       nir_bcsel(b, dup_uniform, ms, nir_iadd_imm(b, ms, 1u)),
                       1);
      }
      nir_pop_loop(b, peel_loop);

      nir_variable *follower_val_var = nir_local_variable_create(
         b->impl, glsl_uint64_t_type(), "atomic64_fval");
      nir_store_var(b, follower_val_var, nir_imm_int64(b, 0), 1);

      nir_variable *follower_ok_var = nir_local_variable_create(
         b->impl, glsl_bool_type(), "atomic64_fok");
      nir_store_var(b, follower_ok_var, nir_imm_false(b), 1);

      nir_def *is_leader = nir_load_var(b, is_leader_var);
      nir_if *run_leader = nir_push_if(b, is_leader);
      {
         nir_def *old_val = emit_seqlock_and_spinlock(
            b, intr, addr, lock_table_root_offset, extra_access);
         nir_store_var(b, result_var, old_val, 1);
         nir_store_var(b, cas_done_var, nir_imm_true(b), 1);

         nir_def *won = nir_ieq(b, old_val, cmp);
         nir_def *fval = nir_bcsel(b, won, rep, old_val);
         nir_def *fok = nir_ior(b, nir_inot(b, won), nir_ine(b, rep, cmp));
         nir_store_var(b, follower_val_var, fval, 1);
         nir_store_var(b, follower_ok_var, fok, 1);
      }
      nir_pop_if(b, run_leader);

      nir_def *total_groups = nir_load_var(b, num_groups_var);
      nir_if *has_groups = nir_push_if(b, nir_ine_imm(b, total_groups, 0u));
      {
         nir_variable *g_var = nir_local_variable_create(
            b->impl, glsl_uint_type(), "atomic64_g");
         nir_store_var(b, g_var, nir_imm_int(b, 1), 1);

         nir_loop *bcast_loop = nir_push_loop(b);
         {
            nir_def *g = nir_load_var(b, g_var);
            nir_break_if(b, nir_ult(b, total_groups, g));

            nir_def *in_g = nir_ieq(b, nir_load_var(b, group_id_var), g);
            nir_if *g_if = nir_push_if(b, in_g);
            {
               nir_def *fval = broadcast_elected_u64(
                  b, is_leader, nir_load_var(b, follower_val_var));
               nir_def *fok = nir_ine_imm(
                  b,
                  nir_ballot(b, 1, 32,
                             nir_iand(b, is_leader,
                                      nir_load_var(b, follower_ok_var))),
                  0u);

               nir_def *noop = nir_ieq(b, rep, cmp);
               nir_if *set_follower = nir_push_if(
                  b, nir_iand(b, nir_inot(b, is_leader), nir_ior(b, fok, noop)));
               {
                  nir_store_var(b, result_var, fval, 1);
                  nir_store_var(b, cas_done_var, nir_imm_true(b), 1);
               }
               nir_pop_if(b, set_follower);
            }
            nir_pop_if(b, g_if);

            nir_store_var(b, g_var, nir_iadd_imm(b, g, 1u), 1);
         }
         nir_pop_loop(b, bcast_loop);
      }
      nir_pop_if(b, has_groups);

      nir_break_if(b, nir_load_var(b, cas_done_var));
   }
   nir_pop_loop(b, outer);

   return nir_load_var(b, result_var);
}

static nir_def *
emit_atomic64_body(nir_builder *b, nir_intrinsic_instr *intr, nir_def *addr,
                   uint32_t lock_table_root_offset,
                   enum gl_access_qualifier extra_access)
{
   /* Coalesce non-volatile 64-bit cmpxchg across same-(addr, cmp) subgroup
    * lanes; ACCESS_VOLATILE falls back conservatively to per-lane execution. */
   if (intr->intrinsic == nir_intrinsic_global_atomic_swap &&
       !(nir_intrinsic_access(intr) & ACCESS_VOLATILE)) {
      return emit_coalesced_cmpxchg(b, intr, addr, lock_table_root_offset,
                                    extra_access);
   }

   return emit_seqlock_and_spinlock(b, intr, addr, lock_table_root_offset,
                                    extra_access);
}

static void
lower_global_atomic64_intr(nir_builder *b, nir_intrinsic_instr *intr,
                           uint32_t lock_table_root_offset)
{
   b->cursor = nir_before_instr(&intr->instr);

   const bool store = intr->intrinsic == nir_intrinsic_store_global;
   nir_def *addr = nir_get_io_offset_src(intr)->ssa;
   nir_def *old_val = NULL;

   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      /* Guard the entire lowering with !is_helper_invocation so helper and
       * demoted lanes never spin on or mutate memory. Mark the inner lock
       * atomics and payload accesses ACCESS_INCLUDE_HELPERS so
       * nir_lower_helper_writes() does not re-wrap them individually. */
      nir_def *active = nir_inot(b, nir_is_helper_invocation(b, 1));
      nir_def *zero = NULL;
      nir_if *active_if = nir_push_if(b, active);
      {
         old_val = emit_atomic64_body(b, intr, addr, lock_table_root_offset,
                                      ACCESS_INCLUDE_HELPERS);
      }
      if (!store) {
         nir_push_else(b, active_if);
         zero = nir_imm_int64(b, 0);
      }
      nir_pop_if(b, active_if);

      if (!store)
         old_val = nir_if_phi(b, old_val, zero);
   } else {
      old_val = emit_atomic64_body(b, intr, addr, lock_table_root_offset, 0);
   }

   if (store) {
      nir_instr_remove(&intr->instr);
   } else {
      nir_def_replace(&intr->def, old_val);
   }
}

static bool
is_native_minmax64(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_global_atomic &&
          intr->def.bit_size == 64 &&
          is_minmax_atomic_op(nir_intrinsic_atomic_op(intr)) &&
          atomic64_result_unused(&intr->def, 0);
}

bool
agx_nir_lower_global_atomic64_ex(nir_shader *shader,
                                 uint32_t lock_table_root_offset,
                                 bool native_minmax64)
{
   if (lock_table_root_offset == 0)
      return false;

   struct util_dynarray targets = UTIL_DYNARRAY_INIT;
   bool has_sw_atomic64 = false;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!is_global_atomic64(intr))
               continue;
            util_dynarray_append(&targets, intr);
            if (!native_minmax64 || !is_native_minmax64(intr))
               has_sw_atomic64 = true;
         }
      }
   }

   if (util_dynarray_num_elements(&targets, nir_intrinsic_instr *) == 0) {
      util_dynarray_fini(&targets);
      return false;
   }

   /* If every 64-bit global atomic in this shader is an unused-result
    * UMIN/IMIN/UMAX/IMAX and the target supports native 64-bit min/max
    * device atomics (AGX3B f90=3), keep them native so they never spinlock.
    * Rewrite any dead phi/ALU uses of the atomic def to undef so backend
    * emission sees list_is_empty(&intr->def.uses) and emits a non-returning
    * atomic.  If the shader also contains a spinlock-lowered 64-bit atomic,
    * lower every 64-bit atomic in the shader through the spinlock so mixed
    * operations on the same address cannot tear. */
   if (!has_sw_atomic64) {
      bool progress = false;
      util_dynarray_foreach(&targets, nir_intrinsic_instr *, intr_ptr) {
         nir_intrinsic_instr *intr = *intr_ptr;
         if (list_is_empty(&intr->def.uses))
            continue;
         nir_function_impl *impl =
            nir_cf_node_get_function(&intr->instr.block->cf_node);
         nir_builder b = nir_builder_at(nir_after_instr(&intr->instr));
         nir_def_rewrite_uses(&intr->def, nir_undef(&b, 1, 64));
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
      util_dynarray_fini(&targets);
      return progress;
   }

   util_dynarray_foreach(&targets, nir_intrinsic_instr *, intr_ptr) {
      nir_intrinsic_instr *intr = *intr_ptr;
      nir_function_impl *impl =
         nir_cf_node_get_function(&intr->instr.block->cf_node);
      nir_builder b = nir_builder_create(impl);
      lower_global_atomic64_intr(&b, intr, lock_table_root_offset);
   }
   util_dynarray_fini(&targets);

   shader->info.writes_memory = true;

   nir_foreach_function_impl(impl, shader) {
      nir_progress(true, impl, nir_metadata_none);
   }

   nir_lower_vars_to_ssa(shader);
   return true;
}

bool
agx_nir_lower_global_atomic64(nir_shader *shader,
                              uint32_t lock_table_root_offset)
{
   return agx_nir_lower_global_atomic64_ex(shader, lock_table_root_offset,
                                           false);
}
