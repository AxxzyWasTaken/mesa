/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Collapse surviving constant-offset UBO bounds_agx checks within the same
 * 64-byte granule into a single zero-page pointer mux.
 *
 * Under VK_EXT_robustness2 with robustUniformBufferAccessSizeAlignment = 64,
 * constant-offset UBO reads wholly inside [G, G + 64) below AGX_ZERO_PAGE_SIZE
 * carry ACCESS_UBO_GRANULE_64_AGX and check bounds_agx(word, G + 1, bound).
 * After preamble hoisting, uniform DMA, and coarse-UBO versioning, any
 * surviving group of >= 2 such checks sharing (base, bound, G) in the same
 * function can instead compute once at the loads' common dominator:
 *
 *    valid     = ult(G, bound)
 *    safe_base = bcsel(valid, base, AGX_ZERO_PAGE_ADDRESS)
 *
 * rewrite every eligible load_constant_agx(base, imm) in the granule to
 * load_constant_agx(safe_base, imm), and drop all 2..16 post-load bounds_agx
 * instructions. Because offset + size <= AGX_ZERO_PAGE_SIZE, redirecting OOB
 * loads to AGX_ZERO_PAGE_ADDRESS returns exact zero without faulting.
 */

struct ubo_granule_check {
   nir_alu_instr *alu;
   uint8_t comp;
};

struct ubo_granule_load {
   nir_intrinsic_instr *load;
   struct util_dynarray checks; /* struct ubo_granule_check */
};

struct ubo_granule_group {
   nir_def *base;
   nir_scalar bound;
   uint32_t granule;
   unsigned total_checks;
   struct util_dynarray loads; /* struct ubo_granule_load */
};

static bool
ubo_load_const_offset(const nir_intrinsic_instr *intr, uint32_t *offset_B_out,
                      uint32_t *size_B_out)
{
   if (intr->intrinsic != nir_intrinsic_load_constant_agx ||
       !(nir_intrinsic_access(intr) & ACCESS_UBO_GRANULE_64_AGX) ||
       !nir_src_is_const(intr->src[1]))
      return false;

   const unsigned field = nir_intrinsic_base(intr);
   if (field & (AGX_NIR_MEMORY_PACKED_COUNT_MASK | AGX_NIR_MEMORY_UNPACK_W8_WORD))
      return false;

   unsigned format_shift;
   const enum pipe_format format = nir_intrinsic_format(intr);
   if (format == PIPE_FORMAT_R32_UINT && intr->def.bit_size == 32)
      format_shift = 2;
   else if (format == PIPE_FORMAT_R16_UINT && intr->def.bit_size == 16)
      format_shift = 1;
   else if (format == PIPE_FORMAT_R8_UINT && intr->def.bit_size == 8)
      format_shift = 0;
   else
      return false;

   const bool byte_idx = (field & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned shift = field & 7u;
   if (byte_idx && shift != 0)
      return false;
   if (!byte_idx && shift > 3u)
      return false;

   const int64_t index = nir_intrinsic_sign_extend(intr)
                            ? nir_src_as_int(intr->src[1])
                            : (int64_t)nir_src_as_uint(intr->src[1]);
   const int64_t byte_off =
      (int16_t)(field >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const unsigned scale = byte_idx ? 0u : (format_shift + shift);

   if (index < -(1 << 20) || index > (1 << 20))
      return false;

   const int64_t total_B = (index * (INT64_C(1) << scale)) + byte_off;
   const uint32_t size_B = intr->def.num_components << format_shift;
   if (total_B < 0 || (uint64_t)total_B + size_B > AGX_ZERO_PAGE_SIZE)
      return false;

   *offset_B_out = (uint32_t)total_B;
   *size_B_out = size_B;
   return true;
}

static bool
def_strictly_dominates_instr(const nir_def *def, const nir_instr *instr)
{
   const nir_instr *def_instr = nir_def_instr(def);
   if (def_instr->block == instr->block)
      return def_instr->index < instr->index;
   return nir_block_dominates(def_instr->block, instr->block);
}

static bool
record_bounds_use(nir_src *src, uint8_t comp, uint32_t granule,
                  bool *have_bound, nir_scalar *bound,
                  struct util_dynarray *checks)
{
   if (nir_src_is_if(src))
      return false;

   nir_instr *use = nir_src_use_instr(src);
   if (use->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(use);
   if (alu->op != nir_op_bounds_agx || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || src != &alu->src[0].src ||
       !nir_src_is_const(alu->src[1].src) ||
       nir_alu_src_as_uint(alu->src[1]) != granule + 1u)
      return false;

   nir_scalar bnd =
      nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   if (bnd.def->bit_size != 32 ||
       nir_scalar_is_const(nir_scalar_resolved(bnd.def, bnd.comp)))
      return false;

   if (!*have_bound) {
      *bound = bnd;
      *have_bound = true;
   } else if (!nir_scalar_equal(*bound, bnd)) {
      return false;
   }

   struct ubo_granule_check chk = {.alu = alu, .comp = comp};
   util_dynarray_append(checks, chk);
   return true;
}

static bool
has_ubo_granule_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->def.bit_size != 32)
            continue;
         uint32_t offset_B = 0, size_B = 0;
         if (!ubo_load_const_offset(load, &offset_B, &size_B))
            continue;
         const uint32_t granule = offset_B & ~63u;
         if ((uint64_t)offset_B + size_B <= (uint64_t)granule + 64u &&
             !list_is_empty(&load->def.uses))
            return true;
      }
   }
   return false;
}

static bool
opt_ubo_granule_zero_page_impl(nir_function_impl *impl)
{
   if (!has_ubo_granule_candidate(impl)) {
      nir_no_progress(impl);
      return false;
   }

   nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_dominance_lca |
                                 nir_metadata_instr_index);

   void *mem_ctx = ralloc_context(NULL);
   struct util_dynarray groups;
   util_dynarray_init(&groups, mem_ctx);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->def.bit_size != 32)
            continue;
         uint32_t offset_B = 0, size_B = 0;
         if (!ubo_load_const_offset(load, &offset_B, &size_B))
            continue;

         const uint32_t granule = offset_B & ~63u;
         if ((uint64_t)offset_B + size_B > (uint64_t)granule + 64u)
            continue;
         if (list_is_empty(&load->def.uses))
            continue;

         bool ok = true;
         bool have_bound = false;
         nir_scalar bound = {0};
         struct util_dynarray checks;
         util_dynarray_init(&checks, mem_ctx);

         nir_foreach_use_including_if(src, &load->def) {
            if (nir_src_is_if(src)) {
               ok = false;
               break;
            }
            nir_instr *use = nir_src_use_instr(src);
            if (use->type != nir_instr_type_alu) {
               ok = false;
               break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(use);
            if (alu->op == nir_op_mov && alu->def.bit_size == 32 &&
                alu->def.num_components == 1 && src == &alu->src[0].src) {
               if (list_is_empty(&alu->def.uses)) {
                  ok = false;
                  break;
               }
               const uint8_t comp = alu->src[0].swizzle[0];
               nir_foreach_use_including_if(msrc, &alu->def) {
                  if (!record_bounds_use(msrc, comp, granule, &have_bound,
                                         &bound, &checks)) {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
            } else if (!record_bounds_use(src, alu->src[0].swizzle[0], granule,
                                          &have_bound, &bound, &checks)) {
               ok = false;
               break;
            }
         }

         const unsigned nchecks =
            util_dynarray_num_elements(&checks, struct ubo_granule_check);
         if (!ok || !have_bound || nchecks == 0 ||
             !def_strictly_dominates_instr(bound.def, &load->instr)) {
            util_dynarray_fini(&checks);
            continue;
         }

         nir_def *base = load->src[0].ssa;
         if (base->bit_size != 64 || base->num_components != 1) {
            util_dynarray_fini(&checks);
            continue;
         }

         struct ubo_granule_group *group = NULL;
         util_dynarray_foreach(&groups, struct ubo_granule_group *, gp) {
            if ((*gp)->base == base && (*gp)->granule == granule &&
                nir_scalar_equal((*gp)->bound, bound)) {
               group = *gp;
               break;
            }
         }
         if (!group) {
            group = rzalloc(mem_ctx, struct ubo_granule_group);
            group->base = base;
            group->bound = bound;
            group->granule = granule;
            util_dynarray_init(&group->loads, mem_ctx);
            util_dynarray_append(&groups, group);
         }

         struct ubo_granule_load entry = {
            .load = load,
            .checks = checks,
         };
         util_dynarray_append(&group->loads, entry);
         group->total_checks += nchecks;
      }
   }

   bool progress = false;
   util_dynarray_foreach(&groups, struct ubo_granule_group *, gp) {
      struct ubo_granule_group *g = *gp;
      if (g->total_checks < 2)
         continue;

      nir_block *lca = NULL;
      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         lca = lca ? nir_dominance_lca(lca, entry->load->instr.block)
                   : entry->load->instr.block;
      }
      assert(lca != NULL);

      nir_instr *earliest_in_lca = NULL;
      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         nir_instr *li = &entry->load->instr;
         if (li->block == lca &&
             (!earliest_in_lca || li->index < earliest_in_lca->index))
            earliest_in_lca = li;
      }

      nir_builder b = nir_builder_at(earliest_in_lca
                                        ? nir_before_instr(earliest_in_lca)
                                        : nir_after_block_before_jump(lca));
      nir_def *bound_def = nir_mov_scalar(&b, g->bound);
      nir_def *valid = nir_ult(&b, nir_imm_int(&b, g->granule), bound_def);
      nir_def *safe_base = nir_bcsel(&b, valid, g->base,
                                     nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));

      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         nir_src_rewrite(&entry->load->src[0], safe_base);
         util_dynarray_foreach(&entry->checks, struct ubo_granule_check, chk) {
            nir_builder rb = nir_builder_at(nir_before_instr(&chk->alu->instr));
            nir_def *word = nir_channel(&rb, &entry->load->def, chk->comp);
            nir_def_replace(&chk->alu->def, word);
         }
      }

      progress = true;
   }

   ralloc_free(mem_ctx);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_ubo_granule_zero_page(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      progress |= opt_ubo_granule_zero_page_impl(impl);
   }
   return progress;
}
