/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Narrow compute barriers by pruning provably unused memory modes/scopes and
 * lowering workgroup shared-memory barriers to subgroup scope when the barrier
 * provably orders only invocations within a single 32-wide AGX subgroup.
 *
 * 1. Unused barrier mode/scope pruning (all compute shaders, including
 *    variable workgroup sizes): frontends such as DX12/vkd3d-proton, DXVK,
 *    and GLSL frequently emit AllMemoryBarrierWithGroupSync(),
 *    DeviceMemoryBarrierWithGroupSync(), or memoryBarrier() with all memory
 *    modes (shared | ssbo | global | image) at device scope. On AGX3 this
 *    lowers to up to four barrier operations (DEVICE + DEVICE_FENCE +
 *    TEXTURE + THREADGROUP, causing multiple rendezvous, a global cache flush,
 *    and a texture-cache invalidation), and on AGX2 up to thirteen operations.
 *    Prune dead image/shared modes whole-shader and use exact CFG reachability
 *    around each workgroup barrier to drop unused image/device modes or clamp
 *    pure intra-workgroup device hazards to workgroup scope.
 *
 * 2. Single-subgroup workgroups (1..32 fixed invocations): workgroup scope and
 *    subgroup scope name the same invocations. After pruning unused modes,
 *    narrow workgroup execution and workgroup/device memory scopes on barriers
 *    that order only shared memory (or execution only) to subgroup scope,
 *    avoiding a threadgroup rendezvous while preserving compiler ordering.
 *    Barriers that still order global/device memory or images keep their
 *    original scopes.
 *
 * 3. Larger fixed workgroups (>32 invocations): after pruning unused modes, a
 *    workgroup shared-memory rendezvous can act at subgroup scope when the
 *    shared-memory traffic it orders stays inside subgroup 0 (local invocation
 *    index < 32; AGX assigns invocations to 32-wide subgroups in local index
 *    order), such as the tail steps of a tree reduction (`if (tid < off)
 *    s[tid] += s[tid + off]; barrier();` for off <= 16).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"

enum barrier_domain_ops {
   OPS_TEX_READ       = BITFIELD_BIT(0),
   OPS_TEX_MUT_READ   = BITFIELD_BIT(1),
   OPS_TEX_WRITE      = BITFIELD_BIT(2),
   OPS_DEV_WRITE      = BITFIELD_BIT(3),
   OPS_DEV_MUT_READ   = BITFIELD_BIT(4),
   OPS_WG_MEM         = BITFIELD_BIT(5),
   OPS_NON_WG_ANY     = BITFIELD_BIT(6),
   OPS_WG_BARRIER     = BITFIELD_BIT(7),
   OPS_CROSS_WG_WRITE = BITFIELD_BIT(8),
};

enum barrier_kept_flags {
   BAR_KEPT_TEX = BITFIELD_BIT(0),
   BAR_KEPT_DEV = BITFIELD_BIT(1),
};

static bool
is_split_control_barrier(const nir_intrinsic_instr *intr)
{
   return (nir_intrinsic_memory_semantics(intr) &
           (NIR_MEMORY_CONTROL_ARRIVE | NIR_MEMORY_CONTROL_WAIT)) != 0;
}

static bool
access_is_mutable(const nir_intrinsic_instr *intr)
{
   if (!nir_intrinsic_can_reorder((nir_intrinsic_instr *)intr))
      return true;
   if (!nir_intrinsic_has_access(intr))
      return false;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC))
      return true;
   /* Inherently read-only intrinsics (UBO, push-constant, global constant,
    * load_constant_agx, system values, etc.) cannot be written by any shader
    * store and do not need ACCESS_RESTRICT. */
   if (nir_intrinsic_infos[intr->intrinsic].flags & NIR_INTRINSIC_CAN_REORDER)
      return false;
   if (intr->intrinsic == nir_intrinsic_load_deref) {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref &&
          nir_deref_mode_must_be(deref, nir_var_system_value |
                                           nir_var_read_only_modes))
         return false;
   }
   /* Like agx_compile.c, ACCESS_CAN_REORDER alone only proves the binding
    * itself is NonWritable; without ACCESS_RESTRICT, another binding or BDA
    * pointer in the same shader may alias the same memory and write it. */
   return !(access & ACCESS_RESTRICT);
}

static bool
has_cross_wg_access(const nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)))
      return true;

   if (intr->intrinsic == nir_intrinsic_store_deref ||
       intr->intrinsic == nir_intrinsic_image_deref_store ||
       intr->intrinsic == nir_intrinsic_image_deref_store_block_agx) {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      const nir_variable *var =
         deref ? nir_deref_instr_get_variable(deref) : NULL;
      if (var &&
          (var->data.access &
           (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)))
         return true;
   }

   return false;
}

#define IMAGE_CASES(op)                         \
   case nir_intrinsic_image_##op:               \
   case nir_intrinsic_image_deref_##op:         \
   case nir_intrinsic_bindless_image_##op:      \
   case nir_intrinsic_image_heap_##op

static uint16_t
classify_barrier_domain_instr(nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex) {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      switch (tex->op) {
      case nir_texop_txs:
      case nir_texop_query_levels:
      case nir_texop_texture_samples:
      case nir_texop_lod:
         return OPS_NON_WG_ANY;
      default:
         return OPS_TEX_READ | OPS_NON_WG_ANY;
      }
   }

   if (instr->type != nir_instr_type_intrinsic)
      return 0;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_barrier) {
      if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
         return OPS_WG_BARRIER;
      /* A memory-only (or subgroup-execution) release / make-available barrier
       * at queue-family or device scope can publish earlier plain writes to
       * other workgroups. */
      if (nir_intrinsic_memory_scope(intr) >= SCOPE_QUEUE_FAMILY &&
          (nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared) &&
          (nir_intrinsic_memory_semantics(intr) &
           (NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE)))
         return OPS_CROSS_WG_WRITE;
      return 0;
   }

   switch (intr->intrinsic) {
   IMAGE_CASES(load):
   IMAGE_CASES(sparse_load):
   IMAGE_CASES(samples_identical): {
      uint16_t ops = OPS_TEX_READ | OPS_NON_WG_ANY;
      if (access_is_mutable(intr))
         ops |= OPS_TEX_MUT_READ;
      return ops;
   }
   IMAGE_CASES(input_attachment_load):
   IMAGE_CASES(depth_input_attachment_load):
   IMAGE_CASES(stencil_input_attachment_load):
      return OPS_TEX_READ | OPS_NON_WG_ANY;

   IMAGE_CASES(size):
   IMAGE_CASES(levels):
   IMAGE_CASES(samples):
   IMAGE_CASES(format):
   IMAGE_CASES(order):
   IMAGE_CASES(texel_address):
      return OPS_NON_WG_ANY;

   IMAGE_CASES(store): {
      uint16_t ops = OPS_TEX_WRITE | OPS_NON_WG_ANY;
      if (has_cross_wg_access(intr))
         ops |= OPS_CROSS_WG_WRITE;
      return ops;
   }

   IMAGE_CASES(store_block_agx): {
      uint16_t ops = OPS_WG_MEM | OPS_TEX_WRITE | OPS_NON_WG_ANY;
      if (has_cross_wg_access(intr))
         ops |= OPS_CROSS_WG_WRITE;
      return ops;
   }

   IMAGE_CASES(atomic):
   IMAGE_CASES(atomic_swap):
      return OPS_TEX_WRITE | OPS_DEV_WRITE | OPS_DEV_MUT_READ |
             OPS_NON_WG_ANY | OPS_CROSS_WG_WRITE;

   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
      return OPS_TEX_READ | OPS_TEX_MUT_READ | OPS_TEX_WRITE |
             OPS_DEV_WRITE | OPS_DEV_MUT_READ | OPS_NON_WG_ANY |
             OPS_CROSS_WG_WRITE;

   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_unpack_local_pixel_agx:
      return OPS_WG_MEM;

   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_load_reg_indirect:
   case nir_intrinsic_store_reg:
   case nir_intrinsic_store_reg_indirect:
   case nir_intrinsic_store_preamble:
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_as_uniform:
   case nir_intrinsic_convert_alu_types:
      return 0;

   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_load_texture_handle_agx:
   case nir_intrinsic_load_sampler_handle_agx:
   case nir_intrinsic_load_texture_descriptor_word_agx:
   case nir_intrinsic_load_image_descriptor_word_agx:
   case nir_intrinsic_load_image_block_size_agx:
   case nir_intrinsic_load_from_texture_handle_agx:
   case nir_intrinsic_load_descriptor_set_agx:
      return OPS_NON_WG_ANY;

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_bounded:
   case nir_intrinsic_store_global_offset:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_store_ssbo: {
      uint16_t ops = OPS_DEV_WRITE | OPS_NON_WG_ANY;
      if (has_cross_wg_access(intr))
         ops |= OPS_CROSS_WG_WRITE;
      return ops;
   }

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_ssbo: {
      uint16_t ops = OPS_NON_WG_ANY;
      if (access_is_mutable(intr))
         ops |= OPS_DEV_MUT_READ;
      return ops;
   }

   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref && nir_deref_mode_is(deref, nir_var_function_temp))
         return 0;
      if (deref && nir_deref_mode_is(deref, nir_var_mem_shared))
         return OPS_WG_MEM;
      uint16_t ops = OPS_NON_WG_ANY;
      if (deref && nir_deref_mode_may_be(deref, nir_var_mem_shared))
         ops |= OPS_WG_MEM;
      if (intr->intrinsic == nir_intrinsic_store_deref) {
         ops |= OPS_DEV_WRITE;
         if (has_cross_wg_access(intr) || !deref ||
             !nir_deref_mode_must_be(deref, nir_var_mem_ssbo |
                                               nir_var_mem_global |
                                               nir_var_mem_shared |
                                               nir_var_function_temp))
            ops |= OPS_CROSS_WG_WRITE;
         return ops;
      }
      if (access_is_mutable(intr))
         ops |= OPS_DEV_MUT_READ;
      return ops;
   }

   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref && nir_deref_mode_is(deref, nir_var_mem_shared))
         return OPS_WG_MEM;
      uint16_t ops = OPS_DEV_WRITE | OPS_DEV_MUT_READ | OPS_NON_WG_ANY |
                     OPS_CROSS_WG_WRITE;
      if (deref && nir_deref_mode_may_be(deref, nir_var_mem_shared))
         ops |= OPS_WG_MEM;
      return ops;
   }

   case nir_intrinsic_copy_deref:
   case nir_intrinsic_memcpy_deref: {
      nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *src = nir_src_as_deref(intr->src[1]);
      uint16_t ops = 0;
      const bool dst_only_shared =
         dst && nir_deref_mode_is(dst, nir_var_mem_shared);
      const bool src_only_shared =
         src && nir_deref_mode_is(src, nir_var_mem_shared);
      const bool dst_only_temp =
         dst && nir_deref_mode_is(dst, nir_var_function_temp);
      const bool src_only_temp =
         src && nir_deref_mode_is(src, nir_var_function_temp);
      if ((dst && nir_deref_mode_may_be(dst, nir_var_mem_shared)) ||
          (src && nir_deref_mode_may_be(src, nir_var_mem_shared)))
         ops |= OPS_WG_MEM;
      if (!dst_only_shared && !dst_only_temp)
         ops |= OPS_DEV_WRITE | OPS_NON_WG_ANY | OPS_CROSS_WG_WRITE;
      if (!src_only_shared && !src_only_temp)
         ops |= OPS_DEV_MUT_READ | OPS_NON_WG_ANY;
      return ops;
   }

   default:
      break;
   }

   if (nir_is_shared_access(intr))
      return OPS_WG_MEM;

   if (nir_intrinsic_has_semantic(
          intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP) &&
       !nir_intrinsic_has_access(intr))
      return 0;

   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   if (!(info->flags & NIR_INTRINSIC_CAN_ELIMINATE)) {
      /* Global/SSBO atomics, ray queries, SCS/RT/mesh or other side-effecting
       * intrinsics conservatively act as a device write, cross-WG write/sync,
       * and mutable read.
       */
      return OPS_DEV_WRITE | OPS_DEV_MUT_READ | OPS_NON_WG_ANY |
             OPS_CROSS_WG_WRITE;
   }

   if (info->has_dest && access_is_mutable(intr))
      return OPS_DEV_MUT_READ | OPS_NON_WG_ANY;

   return 0;
}

#undef IMAGE_CASES

static bool
prior_barrier_covers(const nir_instr *instr, const nir_intrinsic_instr *target,
                     uint8_t kept_flag)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *k = nir_instr_as_intrinsic(instr);
   if (k->intrinsic != nir_intrinsic_barrier ||
       !(k->instr.pass_flags & kept_flag) ||
       is_split_control_barrier(k) ||
       nir_intrinsic_execution_scope(k) < SCOPE_WORKGROUP ||
       nir_intrinsic_memory_scope(k) < nir_intrinsic_memory_scope(target))
      return false;

   const nir_memory_semantics req = nir_intrinsic_memory_semantics(target);
   return (nir_intrinsic_memory_semantics(k) & req) == req;
}

/* Gather all memory-domain ops reachable backward from `bar` without crossing
 * a previously kept workgroup barrier that covers `bar` for `kept_flag`. */
static uint16_t
gather_backward_ops(nir_function_impl *impl, nir_intrinsic_instr *bar,
                    const uint16_t *block_ops, uint8_t kept_flag,
                    BITSET_WORD *visited, nir_block **worklist)
{
   const unsigned num_blocks = impl->num_blocks;
   nir_block *start = bar->instr.block;
   uint16_t ops = 0;

   /* Scan instructions before `bar` in `start`. */
   for (nir_instr *instr = nir_instr_prev(&bar->instr); instr;
        instr = nir_instr_prev(instr)) {
      if (prior_barrier_covers(instr, bar, kept_flag))
         return ops;
      ops |= classify_barrier_domain_instr(instr);
   }

   memset(visited, 0, BITSET_WORDS(num_blocks) * sizeof(BITSET_WORD));
   unsigned head = 0, tail = 0;
   nir_foreach_pred(pred, start) {
      if (pred->index < num_blocks && !BITSET_TEST(visited, pred->index)) {
         BITSET_SET(visited, pred->index);
         worklist[tail++] = pred;
      }
   }

   while (head < tail) {
      nir_block *blk = worklist[head++];
      if (blk == start) {
         /* Reached `start` again through a loop backedge: scan only its suffix
          * after `bar` (its prefix and predecessors were already scanned). */
         nir_foreach_instr_reverse(instr, blk) {
            if (instr == &bar->instr)
               break;
            if (prior_barrier_covers(instr, bar, kept_flag))
               break;
            ops |= classify_barrier_domain_instr(instr);
         }
         continue;
      }

      if (block_ops[blk->index] & OPS_WG_BARRIER) {
         bool stopped = false;
         nir_foreach_instr_reverse(instr, blk) {
            if (prior_barrier_covers(instr, bar, kept_flag)) {
               stopped = true;
               break;
            }
            ops |= classify_barrier_domain_instr(instr);
         }
         if (stopped)
            continue;
      } else {
         ops |= block_ops[blk->index];
      }

      nir_foreach_pred(pred, blk) {
         if (pred->index < num_blocks && !BITSET_TEST(visited, pred->index)) {
            BITSET_SET(visited, pred->index);
            worklist[tail++] = pred;
         }
      }
   }

   return ops;
}

/* Gather all memory-domain ops reachable forward from `bar`. */
static uint16_t
gather_forward_ops(nir_function_impl *impl, nir_intrinsic_instr *bar,
                   const uint16_t *block_ops, BITSET_WORD *visited,
                   nir_block **worklist)
{
   const unsigned num_blocks = impl->num_blocks;
   nir_block *start = bar->instr.block;
   uint16_t ops = 0;

   /* Scan instructions after `bar` in `start`. */
   for (nir_instr *instr = nir_instr_next(&bar->instr); instr;
        instr = nir_instr_next(instr)) {
      ops |= classify_barrier_domain_instr(instr);
   }

   memset(visited, 0, BITSET_WORDS(num_blocks) * sizeof(BITSET_WORD));
   unsigned head = 0, tail = 0;
   for (unsigned s = 0; s < 2; ++s) {
      nir_block *succ = start->successors[s];
      if (succ && succ != impl->end_block && succ->index < num_blocks &&
          !BITSET_TEST(visited, succ->index)) {
         BITSET_SET(visited, succ->index);
         worklist[tail++] = succ;
      }
   }

   while (head < tail) {
      nir_block *blk = worklist[head++];
      if (blk == start) {
         /* Reached `start` again through a loop backedge: scan only its prefix
          * before `bar` (its suffix and successors were already scanned). */
         nir_foreach_instr(instr, blk) {
            if (instr == &bar->instr)
               break;
            ops |= classify_barrier_domain_instr(instr);
         }
         continue;
      }

      ops |= block_ops[blk->index];

      for (unsigned s = 0; s < 2; ++s) {
         nir_block *succ = blk->successors[s];
         if (succ && succ != impl->end_block && succ->index < num_blocks &&
             !BITSET_TEST(visited, succ->index)) {
            BITSET_SET(visited, succ->index);
            worklist[tail++] = succ;
         }
      }
   }

   return ops;
}

/* Prune provably unused memory modes (and unnecessary cross-workgroup scopes)
 * from compute barriers across all AGX generations. */
static bool
prune_unused_barrier_modes(nir_shader *shader, bool single_subgroup)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   /* Fast zero-alloc pre-scan: skip metadata updates and allocations when the
    * shader has no memory barriers, contains calls, or has zero memory ops
    * (e.g. synthetic bare-barrier tests). */
   bool has_mem_barrier = false;
   bool has_wg_non_shared_barrier = false;
   uint16_t all_ops = 0;
   if (shader->info.shared_size != 0 ||
       shader->info.cs.image_block_size_per_thread_agx != 0)
      all_ops |= OPS_WG_MEM;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            return false;

         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier) {
               intr->instr.pass_flags = 0;
               if (!is_split_control_barrier(intr) &&
                   nir_intrinsic_memory_scope(intr) != SCOPE_NONE &&
                   nir_intrinsic_memory_modes(intr) != 0) {
                  has_mem_barrier = true;
                  if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
                      (nir_intrinsic_memory_modes(intr) &
                       (nir_var_mem_global | nir_var_mem_ssbo |
                        nir_var_image))) {
                     has_wg_non_shared_barrier = true;
                  }
               }
               continue;
            }
         }
         all_ops |= classify_barrier_domain_instr(instr);
      }
   }

   if (!has_mem_barrier || !(all_ops & (OPS_WG_MEM | OPS_NON_WG_ANY)))
      return false;

   bool progress = false;
   bool removed_instr = false;

   const bool has_tex_any = (all_ops & (OPS_TEX_READ | OPS_TEX_WRITE)) != 0;
   const bool has_wg_mem = (all_ops & OPS_WG_MEM) != 0;

   /* Step 1: Whole-shader dead mode pruning (applies to both workgroup
    * rendezvous barriers and memory-only fences). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier ||
             is_split_control_barrier(intr) ||
             nir_intrinsic_memory_scope(intr) == SCOPE_NONE)
            continue;

         nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
         if (!modes)
            continue;

         const mesa_scope exec = nir_intrinsic_execution_scope(intr);
         nir_variable_mode new_modes = modes;

         /* Dead nir_var_image: when the shader has zero texture/image reads or
          * writes, demote nir_var_image to nir_var_mem_global. This eliminates
          * texture-cache invalidations and extra texture rendezvous while
          * preserving device-memory ordering for lowered imageAtomics and
          * memory-only fences. Step 2 then evaluates nir_var_mem_global. */
         if (!has_tex_any && (new_modes & nir_var_image))
            new_modes = (new_modes & ~nir_var_image) | nir_var_mem_global;

         /* Dead nir_var_mem_shared: drop shared mode when the shader uses no
          * shared or tile memory. On single-subgroup shaders, shared-only
          * barriers are already narrowed to zero-cost subgroup scope next. */
         if (!has_wg_mem && (new_modes & nir_var_mem_shared)) {
            if (new_modes & ~nir_var_mem_shared) {
               new_modes &= ~nir_var_mem_shared;
            } else if (!single_subgroup) {
               if (exec == SCOPE_NONE) {
                  nir_instr_remove(&intr->instr);
                  removed_instr = true;
                  progress = true;
                  continue;
               }
               new_modes = (nir_variable_mode)0;
            }
         }

         if (new_modes != modes) {
            nir_intrinsic_set_memory_modes(intr, new_modes);
            if (new_modes == 0) {
               nir_intrinsic_set_memory_scope(intr, SCOPE_NONE);
               nir_intrinsic_set_memory_semantics(intr,
                                                  (nir_memory_semantics)0);
            }
            progress = true;
         }
      }
   }

   /* Step 2: Per-barrier exact CFG reachability pruning for workgroup
    * barriers carrying image, global, or SSBO modes. */
   if (has_wg_non_shared_barrier && (all_ops & OPS_NON_WG_ANY)) {
      nir_metadata_require(impl, nir_metadata_block_index);
      const unsigned num_blocks = impl->num_blocks;

      uint16_t stack_block_ops[256];
      BITSET_WORD stack_visited[BITSET_WORDS(256)];
      nir_block *stack_worklist[256];

      uint16_t *block_ops =
         num_blocks <= ARRAY_SIZE(stack_block_ops)
            ? stack_block_ops
            : calloc(num_blocks, sizeof(*block_ops));
      BITSET_WORD *visited =
         num_blocks <= ARRAY_SIZE(stack_block_ops)
            ? stack_visited
            : malloc(BITSET_WORDS(num_blocks) * sizeof(BITSET_WORD));
      nir_block **worklist =
         num_blocks <= ARRAY_SIZE(stack_worklist)
            ? stack_worklist
            : malloc(num_blocks * sizeof(*worklist));

      if (block_ops && visited && worklist) {
         nir_foreach_block(block, impl) {
            uint16_t ops = 0;
            nir_foreach_instr(instr, block)
               ops |= classify_barrier_domain_instr(instr);
            block_ops[block->index] = ops;
         }

         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *bar = nir_instr_as_intrinsic(instr);
               if (bar->intrinsic != nir_intrinsic_barrier ||
                   is_split_control_barrier(bar) ||
                   nir_intrinsic_execution_scope(bar) < SCOPE_WORKGROUP ||
                   nir_intrinsic_memory_scope(bar) < SCOPE_WORKGROUP)
                  continue;

               nir_variable_mode modes = nir_intrinsic_memory_modes(bar);
               const mesa_scope mem_scope = nir_intrinsic_memory_scope(bar);

               if (modes & (nir_var_image | nir_var_mem_global |
                            nir_var_mem_ssbo)) {
                  const uint16_t after_ops = gather_forward_ops(
                     impl, bar, block_ops, visited, worklist);

                  /* 2a: Evaluate nir_var_image. */
                  if (modes & nir_var_image) {
                     const uint16_t before_tex = gather_backward_ops(
                        impl, bar, block_ops, BAR_KEPT_TEX, visited, worklist);
                     const bool tex_write_before =
                        (before_tex & OPS_TEX_WRITE) != 0;
                     const bool dev_write_before =
                        (before_tex & OPS_DEV_WRITE) != 0;
                     const bool mut_read_before =
                        (before_tex & (OPS_DEV_MUT_READ | OPS_TEX_MUT_READ)) !=
                        0;
                     const bool tex_read_after =
                        (after_ops & OPS_TEX_READ) != 0;

                     const bool needs_tex =
                        tex_write_before ||
                        (dev_write_before && tex_read_after) ||
                        (mem_scope >= SCOPE_QUEUE_FAMILY && mut_read_before &&
                         tex_read_after);

                     if (!needs_tex) {
                        modes = (modes & ~nir_var_image) | nir_var_mem_global;
                        nir_intrinsic_set_memory_modes(bar, modes);
                        progress = true;
                     }
                  }

                  /* 2b: Evaluate nir_var_mem_global | nir_var_mem_ssbo when
                   * nir_var_image is not kept (when nir_var_image stays, the
                   * backend already emits the device barrier ahead of it). */
                  if ((modes & (nir_var_mem_global | nir_var_mem_ssbo)) &&
                      !(modes & nir_var_image)) {
                     const uint16_t before_dev = gather_backward_ops(
                        impl, bar, block_ops, BAR_KEPT_DEV, visited, worklist);
                     const bool write_before =
                        (before_dev & (OPS_DEV_WRITE | OPS_TEX_WRITE)) != 0;
                     const bool mut_read_before =
                        (before_dev & (OPS_DEV_MUT_READ | OPS_TEX_MUT_READ)) !=
                        0;
                     const bool tex_read_before =
                        (before_dev & OPS_TEX_READ) != 0;

                     const bool write_after =
                        (after_ops & (OPS_DEV_WRITE | OPS_TEX_WRITE)) != 0;
                     const bool cross_wg_write_after =
                        (after_ops & OPS_CROSS_WG_WRITE) != 0;
                     const bool any_after =
                        (after_ops & (OPS_DEV_WRITE | OPS_DEV_MUT_READ |
                                      OPS_TEX_WRITE | OPS_TEX_READ)) != 0;

                     /* Keep the requested device-scope barrier for cross-WG
                      * acquires ahead of OPS_TEX_READ (e.g.
                      * memoryBarrierBuffer() + barrier() before
                      * texelFetch(samplerBuffer)) and for cross-WG WAR
                      * barriers ordering prior texture/texelFetch reads
                      * against subsequent cross-WG-visible writes or release
                      * operations (atomics, coherent/volatile stores, release
                      * fences). Plain non-coherent writes after a texture read
                      * only need a workgroup-scope device rendezvous to drain
                      * pending texture loads without a global cache flush. */
                     const bool needs_cross_wg =
                        mem_scope >= SCOPE_QUEUE_FAMILY &&
                        (write_before || (mut_read_before && any_after) ||
                         (tex_read_before && cross_wg_write_after));
                     const bool needs_wg_dev =
                        (write_before && any_after) ||
                        ((mut_read_before || tex_read_before) && write_after);

                     if (!needs_cross_wg && !needs_wg_dev) {
                        modes &= ~(nir_var_mem_global | nir_var_mem_ssbo);
                        nir_intrinsic_set_memory_modes(bar, modes);
                        if (modes == 0) {
                           nir_intrinsic_set_memory_scope(bar, SCOPE_NONE);
                           nir_intrinsic_set_memory_semantics(
                              bar, (nir_memory_semantics)0);
                        } else if (modes == nir_var_mem_shared &&
                                   mem_scope > SCOPE_WORKGROUP) {
                           nir_intrinsic_set_memory_scope(bar, SCOPE_WORKGROUP);
                        }
                        progress = true;
                     } else if (!needs_cross_wg &&
                                mem_scope > SCOPE_WORKGROUP) {
                        nir_intrinsic_set_memory_scope(bar, SCOPE_WORKGROUP);
                        progress = true;
                     }
                  }
               }

               /* Record kept barrier domains so subsequent barriers in program
                * order can stop their backward CFG walks at covered paths. */
               if (nir_intrinsic_memory_scope(bar) >= SCOPE_WORKGROUP) {
                  const nir_variable_mode final_modes =
                     nir_intrinsic_memory_modes(bar);
                  if (final_modes & nir_var_image)
                     bar->instr.pass_flags |= BAR_KEPT_TEX | BAR_KEPT_DEV;
                  else if (final_modes &
                           (nir_var_mem_global | nir_var_mem_ssbo))
                     bar->instr.pass_flags |= BAR_KEPT_DEV;
               }
            }
         }
      }

      if (block_ops != stack_block_ops)
         free(block_ops);
      if (visited != stack_visited)
         free(visited);
      if (worklist != stack_worklist)
         free(worklist);
   }

   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl,
                       removed_instr
                          ? (nir_metadata_all & ~nir_metadata_instr_index)
                          : nir_metadata_all);
}

static bool
narrow_single_subgroup_instr(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   if (intr->intrinsic != nir_intrinsic_barrier ||
       (nir_intrinsic_memory_modes(intr) & ~nir_var_mem_shared))
      return false;

   bool progress = false;
   if (nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP) {
      nir_intrinsic_set_execution_scope(intr, SCOPE_SUBGROUP);
      progress = true;
   }
   if (nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP) {
      nir_intrinsic_set_memory_scope(intr, SCOPE_SUBGROUP);
      progress = true;
   }
   return progress;
}

bool
agx_nir_narrow_single_subgroup_barriers(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return false;

   const uint64_t invocations = (uint64_t)shader->info.workgroup_size[0] *
                                (uint64_t)shader->info.workgroup_size[1] *
                                (uint64_t)shader->info.workgroup_size[2];
   if (!invocations || invocations > 32)
      return false;

   const bool pruned = prune_unused_barrier_modes(shader, true);
   const bool narrowed = nir_shader_intrinsics_pass(
      shader, narrow_single_subgroup_instr, nir_metadata_all, NULL);
   return pruned || narrowed;
}

/*
 * Larger fixed workgroups: phases are the code between kept barriers. Barrier B
 * narrows when the phase before it (back to the last kept barrier) or the phase
 * after it (to the next barrier) has no shared-memory access at all -- the
 * neighbouring kept barriers then order everything B would -- or when every
 * shared access in both is guarded by a condition implying local index < 32,
 * and B does not order non-shared memory traffic across subgroups. Narrowed
 * barriers merge their phases, so a later decision sees the merged phase.
 *
 * Only runs when every barrier of the shader is a plain shared-memory workgroup
 * rendezvous (plain_shared_barrier) and all lie in one non-divergent
 * control-flow list outside any loop: phases are then program-order ranges
 * between rendezvous (conservative supersets for nested if arms). Tile-memory
 * accesses count as unguarded traffic.
 */

struct sg0 {
   uint32_t wg[3];
   uint64_t max_tid;
   bool quad_derivatives;
};

struct sg0_bounds {
   uint64_t max_axis[3];
   bool sg0;
};

static nir_scalar
strip_int_casts(nir_scalar s, unsigned *min_u_bits, unsigned *min_s_bits)
{
   s = nir_scalar_chase_movs(s);
   *min_u_bits = s.def->bit_size;
   *min_s_bits = 64;
   while (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op != nir_op_u2u32 && op != nir_op_u2u16 &&
          op != nir_op_i2i32 && op != nir_op_i2i16)
         break;
      nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (src.def->bit_size < 16)
         break;
      *min_u_bits = MIN2(*min_u_bits, MIN2(s.def->bit_size, src.def->bit_size));
      if ((op == nir_op_i2i32 || op == nir_op_i2i16) &&
          s.def->bit_size > src.def->bit_size)
         *min_s_bits = MIN2(*min_s_bits, src.def->bit_size);
      s = src;
   }
   return s;
}

static bool
val_fits_casts(uint64_t max_val, unsigned min_u_bits, unsigned min_s_bits,
               unsigned cmp_bits, bool is_signed)
{
   const uint64_t u_mask =
      min_u_bits >= 64 ? UINT64_MAX : BITFIELD64_MASK(min_u_bits);
   if (max_val > u_mask)
      return false;
   if (min_s_bits < 64 && max_val > BITFIELD64_MASK(min_s_bits - 1))
      return false;
   if (is_signed && max_val > BITFIELD64_MASK(cmp_bits - 1))
      return false;
   return true;
}

static bool
coeffs_max_val(const struct sg0 *t, const uint64_t coeff[3], uint64_t *out)
{
   uint64_t total = 0;
   for (unsigned i = 0; i < 3; ++i) {
      if (coeff[i] && t->wg[i] > 1) {
         const uint64_t m = (uint64_t)(t->wg[i] - 1);
         if (coeff[i] > UINT64_MAX / m)
            return false;
         const uint64_t term = coeff[i] * m;
         if (total > UINT64_MAX - term)
            return false;
         total += term;
      }
   }
   *out = total;
   return true;
}

static bool
is_subgroup_id_scalar(nir_scalar s)
{
   return nir_scalar_is_intrinsic(s) &&
          nir_scalar_intrinsic_op(s) == nir_intrinsic_load_subgroup_id;
}

/* Express a non-overflowing linear combination of local_invocation_id.{x,y,z}
 * as coeff[0]*x + coeff[1]*y + coeff[2]*z. Handles load_local_invocation_index
 * as well as lowered 1D/2D/3D linearizations (iadd, disjoint ior, imul, ishl,
 * imadshl_agx). */
static bool
eval_local_id_coeffs(const struct sg0 *t, nir_scalar s, uint64_t coeff[3],
                     unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   const unsigned orig_bits = s.def->bit_size;
   if (orig_bits < 16 || orig_bits > 64)
      return false;

   unsigned min_u_bits = 64, min_s_bits = 64;
   s = strip_int_casts(s, &min_u_bits, &min_s_bits);

   coeff[0] = coeff[1] = coeff[2] = 0;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_op op = nir_scalar_intrinsic_op(s);
      if (op == nir_intrinsic_load_local_invocation_index) {
         coeff[0] = 1;
         coeff[1] = t->wg[0];
         coeff[2] = (uint64_t)t->wg[0] * t->wg[1];
      } else if (op == nir_intrinsic_load_local_invocation_id && s.comp < 3) {
         coeff[s.comp] = 1;
      } else {
         return false;
      }
      uint64_t max_val = 0;
      return coeffs_max_val(t, coeff, &max_val) &&
             val_fits_casts(max_val, min_u_bits, min_s_bits, orig_bits, false);
   }

   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_iadd:
   case nir_op_ior: {
      uint64_t ca[3], cb[3];
      if (!eval_local_id_coeffs(t, nir_scalar_chase_alu_src(s, 0), ca,
                                depth - 1) ||
          !eval_local_id_coeffs(t, nir_scalar_chase_alu_src(s, 1), cb,
                                depth - 1))
         return false;
      if (op == nir_op_ior) {
         /* Bitwise OR equals addition only when every bit that can be set by
          * one operand is guaranteed zero in the other. */
         uint64_t max_a = 0, max_b = 0;
         if (!coeffs_max_val(t, ca, &max_a) || !coeffs_max_val(t, cb, &max_b))
            return false;
         unsigned tz_a = 64, tz_b = 64;
         for (unsigned i = 0; i < 3; ++i) {
            if (ca[i] && t->wg[i] > 1)
               tz_a = MIN2(tz_a, (unsigned)__builtin_ctzll(ca[i]));
            if (cb[i] && t->wg[i] > 1)
               tz_b = MIN2(tz_b, (unsigned)__builtin_ctzll(cb[i]));
         }
         const bool a_below_b =
            max_a == 0 || (tz_b < 64 && max_a < (1ull << tz_b));
         const bool b_below_a =
            max_b == 0 || (tz_a < 64 && max_b < (1ull << tz_a));
         if (!a_below_b && !b_below_a)
            return false;
      }
      for (unsigned i = 0; i < 3; ++i) {
         if (ca[i] > 1024 || cb[i] > 1024)
            return false;
         coeff[i] = ca[i] + cb[i];
      }
      break;
   }
   case nir_op_imul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
         return false;
      nir_scalar c = nir_scalar_is_const(a) ? a : b;
      nir_scalar v = nir_scalar_is_const(a) ? b : a;
      const uint64_t k = nir_scalar_as_uint(c);
      if (k > 1024 || !eval_local_id_coeffs(t, v, coeff, depth - 1))
         return false;
      for (unsigned i = 0; i < 3; ++i) {
         if (coeff[i] > 1024)
            return false;
         coeff[i] *= k;
      }
      break;
   }
   case nir_op_ishl: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      const uint64_t shift = nir_scalar_as_uint(sh);
      if (shift > 10 || !eval_local_id_coeffs(t, a, coeff, depth - 1))
         return false;
      for (unsigned i = 0; i < 3; ++i) {
         if (coeff[i] > 1024)
            return false;
         coeff[i] <<= shift;
      }
      break;
   }
   case nir_op_imadshl_agx: {
      /* (src0 * src1) + (src2 << src3) */
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      nir_scalar s3 = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(s3) ||
          nir_scalar_is_const(s0) == nir_scalar_is_const(s1))
         return false;
      const uint64_t shift = nir_scalar_as_uint(s3);
      nir_scalar mul_c = nir_scalar_is_const(s0) ? s0 : s1;
      nir_scalar mul_v = nir_scalar_is_const(s0) ? s1 : s0;
      const uint64_t k = nir_scalar_as_uint(mul_c);
      uint64_t ca[3], cb[3];
      if (shift > 10 || k > 1024 ||
          !eval_local_id_coeffs(t, mul_v, ca, depth - 1) ||
          !eval_local_id_coeffs(t, s2, cb, depth - 1))
         return false;
      for (unsigned i = 0; i < 3; ++i) {
         if (ca[i] > 1024 || cb[i] > 1024)
            return false;
         coeff[i] = ca[i] * k + (cb[i] << shift);
      }
      break;
   }
   default:
      return false;
   }

   uint64_t max_val = 0;
   return coeffs_max_val(t, coeff, &max_val) &&
          val_fits_casts(max_val, min_u_bits, min_s_bits, orig_bits, false);
}

static bool
is_tid(const struct sg0 *t, nir_scalar s)
{
   uint64_t coeff[3];
   if (!eval_local_id_coeffs(t, s, coeff, 6))
      return false;
   if (t->wg[0] > 1 && coeff[0] != 1)
      return false;
   if (t->wg[1] > 1 && coeff[1] != t->wg[0])
      return false;
   if (t->wg[2] > 1 && coeff[2] != (uint64_t)t->wg[0] * t->wg[1])
      return false;
   return true;
}

/* If `(cond == value)` implies `lhs <= ub` (with `*is_signed_out` indicating
 * a signed comparison, requiring the caller to prove `lhs` is non-negative in
 * its bit width), return true with `*lhs_out` and `*ub_out`. */
static bool
match_upper_bound_cmp(nir_scalar cond, bool value, nir_scalar *lhs_out,
                      uint64_t *ub_out, bool *is_signed_out)
{
   const nir_op op = nir_scalar_alu_op(cond);

   /* Only binary scalar comparisons (b2b1 and vector comparisons are ignored). */
   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar b = nir_scalar_chase_alu_src(cond, 1);
   const bool const_a = nir_scalar_is_const(a);
   const bool const_b = nir_scalar_is_const(b);
   if (const_a == const_b)
      return false;

   const bool lhs_is_a = const_b;
   nir_scalar lhs = lhs_is_a ? a : b;
   nir_scalar cs = lhs_is_a ? b : a;
   if (lhs.def->bit_size < 8 || lhs.def->bit_size > 64)
      return false;

   const uint64_t c = nir_scalar_as_uint(cs);
   const int64_t sc = nir_scalar_as_int(cs);

   switch (op) {
   case nir_op_ieq:
      if (!value)
         return false;
      *lhs_out = lhs;
      *ub_out = c;
      *is_signed_out = false;
      return true;
   case nir_op_ine:
      if (value)
         return false;
      *lhs_out = lhs;
      *ub_out = c;
      *is_signed_out = false;
      return true;
   case nir_op_ult:
      if (lhs_is_a) {
         if (!value || c == 0)
            return false;
         *ub_out = c - 1;
      } else {
         if (value)
            return false;
         *ub_out = c;
      }
      *lhs_out = lhs;
      *is_signed_out = false;
      return true;
   case nir_op_uge:
      if (lhs_is_a) {
         if (value || c == 0)
            return false;
         *ub_out = c - 1;
      } else {
         if (!value)
            return false;
         *ub_out = c;
      }
      *lhs_out = lhs;
      *is_signed_out = false;
      return true;
   case nir_op_ilt:
      if (sc < 0)
         return false;
      if (lhs_is_a) {
         if (!value || sc == 0)
            return false;
         *ub_out = (uint64_t)(sc - 1);
      } else {
         if (value)
            return false;
         *ub_out = (uint64_t)sc;
      }
      *lhs_out = lhs;
      *is_signed_out = true;
      return true;
   case nir_op_ige:
      if (sc < 0)
         return false;
      if (lhs_is_a) {
         if (value || sc == 0)
            return false;
         *ub_out = (uint64_t)(sc - 1);
      } else {
         if (!value)
            return false;
         *ub_out = (uint64_t)sc;
      }
      *lhs_out = lhs;
      *is_signed_out = true;
      return true;
   default:
      return false;
   }
}

/* Refine `bounds` given that `lhs <= ub` holds (signed if `is_signed`). */
static void
refine_upper_bound(const struct sg0 *t, nir_scalar lhs, uint64_t ub,
                   bool is_signed, struct sg0_bounds *bounds, unsigned depth)
{
   if (bounds->sg0 || !depth)
      return;

   lhs = nir_scalar_chase_movs(lhs);
   const unsigned cmp_bits = lhs.def->bit_size;
   if (cmp_bits < 8 || cmp_bits > 64)
      return;

   /* Unsigned `(a | b) == 0` holds iff both `a == 0` and `b == 0`. */
   if (!is_signed && ub == 0 && nir_scalar_is_alu(lhs) &&
       nir_scalar_alu_op(lhs) == nir_op_ior) {
      refine_upper_bound(t, nir_scalar_chase_alu_src(lhs, 0), 0, false, bounds,
                         depth - 1);
      refine_upper_bound(t, nir_scalar_chase_alu_src(lhs, 1), 0, false, bounds,
                         depth - 1);
      return;
   }

   unsigned min_u_bits = 64, min_s_bits = 64;
   nir_scalar s = strip_int_casts(lhs, &min_u_bits, &min_s_bits);

   /* Hardware subgroup_id == 0 always identifies hardware subgroup 0, even
    * when quad derivative groups swizzle local_invocation_id. */
   if (is_subgroup_id_scalar(s)) {
      if (ub == 0 &&
          val_fits_casts(t->max_tid / 32, min_u_bits, min_s_bits, cmp_bits,
                         is_signed))
         bounds->sg0 = true;
      return;
   }

   /* Under DERIVATIVE_GROUP_QUADS, local_invocation_id is swizzled in 2x2
    * quads rather than linear subgroup order, so linear tid / axis bounds do
    * not identify hardware subgroup 0. */
   if (t->quad_derivatives)
      return;

   if (is_tid(t, lhs)) {
      if (ub < 32 &&
          val_fits_casts(t->max_tid, cmp_bits, 64, cmp_bits, is_signed))
         bounds->sg0 = true;
      return;
   }

   /* Linear combination of local_invocation_id.{x,y,z} with nonnegative
    * coefficients bounds each participating axis: coeff[i] * lid[i] <= ub. */
   uint64_t coeff[3];
   if (eval_local_id_coeffs(t, lhs, coeff, 6)) {
      uint64_t max_lhs = 0;
      if (coeffs_max_val(t, coeff, &max_lhs) &&
          val_fits_casts(max_lhs, cmp_bits, 64, cmp_bits, is_signed)) {
         for (unsigned i = 0; i < 3; ++i) {
            if (coeff[i] > 0)
               bounds->max_axis[i] = MIN2(bounds->max_axis[i], ub / coeff[i]);
         }
      }
      return;
   }

   /* Shifted, divided, or high-bit-masked linear thread ID:
    *   (tid >> k) <= ub  with (ub + 1) << k <= 32
    *   (tid / d)  <= ub  with (ub + 1) * d <= 32
    *   (tid & m)  <= ub  with ub < 32 and m preserving all tid bits >= 5. */
   if (!nir_scalar_is_alu(s) || ub >= 32)
      return;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ushr || op == nir_op_ishr) {
      nir_scalar v = nir_scalar_chase_alu_src(s, 0);
      nir_scalar ks = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(ks) || !is_tid(t, v))
         return;
      if (op == nir_op_ishr &&
          !val_fits_casts(t->max_tid, v.def->bit_size, 64, v.def->bit_size,
                          true))
         return;
      const unsigned k =
         (unsigned)(nir_scalar_as_uint(ks) & (v.def->bit_size - 1));
      if (k <= 5 && ((ub + 1) << k) <= 32 &&
          val_fits_casts(t->max_tid >> k, min_u_bits, min_s_bits, cmp_bits,
                         is_signed))
         bounds->sg0 = true;
      return;
   }

   if (op == nir_op_udiv) {
      nir_scalar v = nir_scalar_chase_alu_src(s, 0);
      nir_scalar ds = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(ds) || !is_tid(t, v))
         return;
      const uint64_t d = nir_scalar_as_uint(ds);
      if (d > 0 && d <= 32 && (ub + 1) * d <= 32 &&
          val_fits_casts(t->max_tid / d, min_u_bits, min_s_bits, cmp_bits,
                         is_signed))
         bounds->sg0 = true;
      return;
   }

   if (op == nir_op_iand) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar ms;
      if (nir_scalar_is_const(b) && is_tid(t, a)) {
         ms = b;
      } else if (nir_scalar_is_const(a) && is_tid(t, b)) {
         ms = a;
      } else {
         return;
      }
      const uint64_t m = nir_scalar_as_uint(ms);
      const uint64_t tid_mask =
         t->max_tid ? (UINT64_MAX >> __builtin_clzll(t->max_tid)) : 0ull;
      const uint64_t high_bits = tid_mask & ~31ull;
      if ((m & high_bits) == high_bits &&
          val_fits_casts(tid_mask & m, min_u_bits, min_s_bits, cmp_bits,
                         is_signed))
         bounds->sg0 = true;
   }
}

/* Refine `bounds` given that `cond == value` holds. */
static void
refine_subgroup0_bounds(const struct sg0 *t, nir_scalar cond, bool value,
                        struct sg0_bounds *bounds, unsigned depth)
{
   if (bounds->sg0 || !depth)
      return;
   cond = nir_scalar_chase_movs(cond);
   if (!nir_scalar_is_alu(cond))
      return;
   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      refine_subgroup0_bounds(t, nir_scalar_chase_alu_src(cond, 0), !value,
                              bounds, depth - 1);
      return;
   }
   if (((op == nir_op_iand && value) || (op == nir_op_ior && !value)) &&
       nir_op_infos[op].num_inputs == 2) {
      /* Both hold (or both fail): intersect bounds from both conjuncts. */
      refine_subgroup0_bounds(t, nir_scalar_chase_alu_src(cond, 0), value,
                              bounds, depth - 1);
      refine_subgroup0_bounds(t, nir_scalar_chase_alu_src(cond, 1), value,
                              bounds, depth - 1);
      return;
   }

   nir_scalar lhs;
   uint64_t ub = 0;
   bool is_signed = false;
   if (match_upper_bound_cmp(cond, value, &lhs, &ub, &is_signed))
      refine_upper_bound(t, lhs, ub, is_signed, bounds, depth);
}

static bool
bounds_imply_subgroup0(const struct sg0 *t, const struct sg0_bounds *bounds)
{
   if (bounds->sg0)
      return true;
   if (t->quad_derivatives || bounds->max_axis[0] >= 32)
      return false;
   const uint64_t rem1 = 31 - bounds->max_axis[0];
   if (bounds->max_axis[1] > 0 &&
       (t->wg[0] > rem1 || bounds->max_axis[1] > rem1 / t->wg[0]))
      return false;
   const uint64_t lin01 =
      bounds->max_axis[0] + (uint64_t)t->wg[0] * bounds->max_axis[1];
   const uint64_t rem2 = 31 - lin01;
   if (bounds->max_axis[2] > 0) {
      const uint64_t stride_z = (uint64_t)t->wg[0] * (uint64_t)t->wg[1];
      if (stride_z > rem2 || bounds->max_axis[2] > rem2 / stride_z)
         return false;
   }
   return true;
}

static bool
guarded_subgroup0(const struct sg0 *t, nir_instr *instr)
{
   struct sg0_bounds bounds = {
      .max_axis = {t->wg[0] - 1, t->wg[1] - 1, t->wg[2] - 1},
      .sg0 = false,
   };
   nir_cf_node *child = &instr->block->cf_node;
   for (nir_cf_node *node = child->parent; node;
        child = node, node = node->parent) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list)
         in_then |= n == child;
      refine_subgroup0_bounds(t, nir_get_scalar(nif->condition.ssa, 0), in_then,
                              &bounds, 6);
      if (bounds_imply_subgroup0(t, &bounds))
         return true;
   }
   return false;
}

static bool
inside_loop_or_divergent_if(nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if &&
          nir_src_is_divergent(&nir_cf_node_as_if(node)->condition))
         return true;
   }
   return false;
}

/* The list (then, else or function body) a block is a direct member of. */
static const struct exec_list *
member_list(nir_block *block)
{
   nir_cf_node *parent = block->cf_node.parent;
   if (parent->type == nir_cf_node_function)
      return &nir_cf_node_as_function(parent)->body;
   if (parent->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(parent);
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list)
         if (n == &block->cf_node)
            return &nif->then_list;
      return &nif->else_list;
   }
   return NULL;
}

/* Workgroup memory: shared variables and the tile memory a compute shader can
 * reach. */
static bool
workgroup_memory_access(nir_intrinsic_instr *intr, bool *tile)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_image_store_block_agx:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_image_deref_store_block_agx:
   case nir_intrinsic_image_heap_store_block_agx:
      *tile = true;
      return true;
   default:
      *tile = false;
      return nir_is_shared_access(intr);
   }
}

/* A barrier this pass understands: a workgroup rendezvous that orders shared
 * memory and nothing else. Any other barrier in the shader -- memory-only
 * fences (whose ordering of buffers and images relies on a separate control
 * barrier's rendezvous), subgroup barriers, execution-only barriers, or
 * barriers that also order device memory -- makes the pass leave the shader
 * alone: phases are then not delimited by rendezvous alone. */
static bool
plain_shared_barrier(nir_intrinsic_instr *intr)
{
   return nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
          nir_intrinsic_memory_modes(intr) == nir_var_mem_shared &&
          nir_intrinsic_memory_semantics(intr) != 0;
}

struct phase {
   bool any;     /* a shared-memory access */
   bool outside; /* one not limited to subgroup 0 */
   bool writes;  /* a write to other memory (stores, atomics, ...) */
   bool reads;   /* a read of other memory that a write may change */
};

/* Memory other than workgroup memory: a barrier's rendezvous orders it
 * between subgroups even when the barrier's own memory semantics cover only
 * shared memory (a flag read before the barrier by one subgroup and written
 * after it by another must read the old value). Intrinsics with side effects
 * count as writes; reads that may not be reordered (from memory the shader
 * or another invocation may write) count as reads. */
static void
other_memory_access(nir_intrinsic_instr *intr, struct phase *p)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   if (!(info->flags & NIR_INTRINSIC_CAN_ELIMINATE))
      p->writes = true;
   else if (info->has_dest && access_is_mutable(intr))
      p->reads = true;
}

bool
agx_nir_narrow_subgroup0_barriers(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE)
      return false;

   if (!shader->info.workgroup_size_variable) {
      const uint64_t invocations = (uint64_t)shader->info.workgroup_size[0] *
                                   (uint64_t)shader->info.workgroup_size[1] *
                                   (uint64_t)shader->info.workgroup_size[2];
      if (invocations <= 32)
         return false;
   }

   const bool pruned = prune_unused_barrier_modes(shader, false);
   if (shader->info.workgroup_size_variable)
      return pruned;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return pruned;

   /* Cheap zero-alloc pre-scan: skip divergence analysis and allocations when
    * the shader has no plain shared barriers (or contains calls / non-plain
    * barriers).
    */
   bool has_plain_barrier = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return pruned;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier)
            continue;
         if (!plain_shared_barrier(intr))
            return pruned;
         has_plain_barrier = true;
      }
   }
   if (!has_plain_barrier)
      return pruned;

   nir_divergence_analysis(shader);

   /* Every barrier, in program order; all in one uniform list outside loops. */
   struct util_dynarray barriers;
   util_dynarray_init(&barriers, NULL);
   const struct exec_list *list = NULL;
   bool usable = true;
   const uint64_t invocations = (uint64_t)shader->info.workgroup_size[0] *
                                (uint64_t)shader->info.workgroup_size[1] *
                                (uint64_t)shader->info.workgroup_size[2];
   const struct sg0 t = {
      .wg = {shader->info.workgroup_size[0], shader->info.workgroup_size[1],
             shader->info.workgroup_size[2]},
      .max_tid = invocations - 1,
      .quad_derivatives =
         shader->info.derivative_group == DERIVATIVE_GROUP_QUADS,
   };
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            usable = false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_barrier)
            continue;
         const struct exec_list *l = member_list(block);
         if (inside_loop_or_divergent_if(block) || !l || (list && l != list) ||
             !plain_shared_barrier(intr))
            usable = false;
         list = l;
         util_dynarray_append(&barriers, intr);
      }
   }
   const unsigned count =
      util_dynarray_num_elements(&barriers, nir_intrinsic_instr *);
   if (!usable || count == 0) {
      util_dynarray_fini(&barriers);
      return pruned;
   }
   nir_intrinsic_instr **bar = barriers.data;

   /* The shared and non-shared memory accesses of each gap between barriers. */
   struct phase *gaps = calloc(count + 1, sizeof(*gaps));
   unsigned gap = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (gap < count && instr == &bar[gap]->instr) {
            ++gap;
            continue;
         }
         if (instr->type == nir_instr_type_tex) {
            /* Texture instructions read image or buffer memory that another
             * subgroup may write via imageStore or storage buffers. */
            gaps[gap].reads = true;
            continue;
         }
         if (instr->type == nir_instr_type_call) {
            gaps[gap].reads = true;
            gaps[gap].writes = true;
            continue;
         }
         bool tile;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         if (!workgroup_memory_access(nir_instr_as_intrinsic(instr), &tile)) {
            other_memory_access(nir_instr_as_intrinsic(instr), &gaps[gap]);
            continue;
         }
         gaps[gap].any = true;
         if (tile || !guarded_subgroup0(&t, instr))
            gaps[gap].outside = true;
      }
   }

   bool progress = false;
   struct phase before = gaps[0];
   for (unsigned i = 0; i < count; ++i) {
      nir_intrinsic_instr *b = bar[i];
      const struct phase after = gaps[i + 1];
      /* Every barrier is a plain shared rendezvous here. Its rendezvous also
       * orders other memory between subgroups: keep it if one side writes
       * such memory and the other side reads or writes it. */
      const bool ordered = (before.writes && (after.writes || after.reads)) ||
                           (after.writes && before.reads);
      const bool narrow = !ordered && (!before.any || !after.any ||
                                       (!before.outside && !after.outside));
      if (narrow) {
         nir_intrinsic_set_execution_scope(b, SCOPE_SUBGROUP);
         nir_intrinsic_set_memory_scope(b, SCOPE_SUBGROUP);
         before.any |= after.any;
         before.outside |= after.outside;
         before.writes |= after.writes;
         before.reads |= after.reads;
         progress = true;
      } else {
         before = after;
      }
   }

   free(gaps);
   util_dynarray_fini(&barriers);
   /* Other functions (the preamble) are left alone. */
   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_all) || pruned;
}
