/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Check a constant program's constant-offset buffer reads in 4B words or 64B
 * UBO granules.
 *
 * A robust read at a constant offset keeps its value only when its exclusive
 * end lies within the descriptor's byte size:
 *
 *    bounds_agx(data, end, size) = end <= size ? data : 0
 *
 * which is one compare-select taking `end` as an 8-bit immediate. Every check
 * with an end past 255 bytes therefore first materializes its end with a
 * constant move. Large constant buffers (a G-buffer pass reading a 2 KiB D3D
 * constant buffer) pay that move for most of their reads, and a constant
 * program reruns for every tile its draw touches.
 *
 * For a word-aligned end, end <= size exactly when end/4 <= size/4 (rounded
 * down): end/4 is an integer, and an integer is at most a real exactly when it
 * is at most its floor. For a 64B-granule check (end == G + 1 with G % 64 == 0),
 * G + 1 <= size <=> (G >> 6) + 1 <= (uadd_sat(size, 63) >> 6) for every 32-bit
 * size and every G < 2^20. In both cases the scaled size fits well below 2^30
 * and every scaled unit count here is strictly below (WORD_BOUND_WINDOWS << 8)
 * == 2^14, so subtracting a common base C < 2^14 from both sides of a signed
 * comparison is exact as no term leaves (-2^31, 2^31):
 *
 *    end <= size  <=>  units - C <= scaled_size - C   (signed)
 *
 * Choose C per 256-unit window so that units - C is an 8-bit immediate. The
 * checks of one descriptor then share one scale (size/4, or uadd_sat + shift
 * for 64B granules) and one subtraction per window past the first, instead of
 * a constant move per check. Each check keeps its own exact predicate: no value
 * is read, kept or zeroed differently. A descriptor's checks are rewritten only
 * when that is cheaper.
 *
 * Main programs keep their byte checks: there, the shared scaled sizes would be
 * more live uniform values competing for registers.
 */

/* Up to 64 windows of 256 units (64 KiB for 4B words; 1 MiB - 64B for 64B
 * granules, since 64B granule units = ((end - 1) >> 6) + 1 must stay < 16384). */
#define WORD_BOUND_WINDOWS 64

struct word_bound {
   nir_alu_instr *alu;
   uint32_t end;
};

struct word_bound_group {
   nir_scalar size;
   bool granule64;
   struct util_dynarray checks;
};

static nir_cursor
after_scalar_def(nir_scalar s)
{
   nir_instr *instr = nir_def_instr(s.def);
   return instr->type == nir_instr_type_phi ? nir_after_phis(instr->block)
                                            : nir_after_instr(instr);
}

static void
collect_checks(nir_function_impl *impl, struct util_dynarray *groups,
               void *mem)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_bounds_agx || alu->def.bit_size != 32 ||
             alu->def.num_components != 1 ||
             !nir_src_is_const(alu->src[1].src))
            continue;

         const uint32_t end = nir_alu_src_as_uint(alu->src[1]);
         const bool is_word =
            end != 0 && (end % 4) == 0 && (end / 4) < (WORD_BOUND_WINDOWS << 8);
         const bool is_granule64 =
            (end & 63u) == 1u &&
            (((end - 1u) >> 6) + 1u) < (WORD_BOUND_WINDOWS << 8);
         if (!is_word && !is_granule64)
            continue;

         nir_scalar size =
            nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
         struct word_bound_group *group = NULL;
         util_dynarray_foreach(groups, struct word_bound_group, g) {
            if (nir_scalar_equal(g->size, size) &&
                g->granule64 == is_granule64) {
               group = g;
               break;
            }
         }
         if (!group) {
            group = util_dynarray_grow(groups, struct word_bound_group, 1);
            *group = (struct word_bound_group){
               .size = size,
               .granule64 = is_granule64,
            };
            util_dynarray_init(&group->checks, mem);
         }
         struct word_bound check = {.alu = alu, .end = end};
         util_dynarray_append(&group->checks, check);
      }
   }
}

static bool
words_cheaper(const struct word_bound_group *g)
{
   /* A byte check costs a constant move once its end is past 255. In words,
    * the descriptor costs a shift (or uadd_sat + shift for 64B granules), plus
    * a constant move and a subtraction for each 256-unit window past the
    * first. */
   unsigned byte_cost = 0, word_cost = g->granule64 ? 2 : 1;
   bool windows[WORD_BOUND_WINDOWS] = {false};
   util_dynarray_foreach(&g->checks, struct word_bound, c) {
      byte_cost += c->end > 255;
      const uint32_t units = g->granule64 ? ((c->end - 1u) >> 6) + 1u : c->end / 4;
      const unsigned window = units >> 8;
      if (window && !windows[window]) {
         windows[window] = true;
         word_cost += 2;
      }
   }
   return word_cost < byte_cost;
}

static void
rewrite_group(const struct word_bound_group *g)
{
   nir_builder b = nir_builder_at(after_scalar_def(g->size));
   nir_def *window_words[WORD_BOUND_WINDOWS] = {NULL};
   nir_def *sz = nir_mov_scalar(&b, g->size);
   /* For 64B-granule checks (end == G + 1), G + 1 <= size <=>
    * (G >> 6) + 1 <= (uadd_sat(size, 63) >> 6) for every 32-bit size and
    * every G < 65536 (including size == 0 and size == UINT32_MAX). */
   window_words[0] = g->granule64
                        ? nir_ushr_imm(&b, nir_uadd_sat(&b, sz, nir_imm_int(&b, 63)), 6)
                        : nir_ushr_imm(&b, sz, 2);

   util_dynarray_foreach(&g->checks, struct word_bound, c) {
      const uint32_t units = g->granule64 ? ((c->end - 1u) >> 6) + 1u : c->end / 4;
      const unsigned window = units >> 8;
      if (!window_words[window]) {
         window_words[window] =
            nir_iadd_imm(&b, window_words[0], -(int64_t)(window << 8));
      }
   }

   util_dynarray_foreach(&g->checks, struct word_bound, c) {
      const uint32_t end_units =
         g->granule64 ? ((c->end - 1u) >> 6) + 1u : c->end / 4;
      const unsigned window = end_units >> 8;
      b.cursor = nir_before_instr(&c->alu->instr);
      nir_def *data = nir_ssa_for_alu_src(&b, c->alu, 0);
      nir_def *checked;
      if (window == 0) {
         /* Unsigned is exact here: scaled size is never negative. */
         checked = nir_bounds_agx(&b, data, nir_imm_int(&b, end_units),
                                  window_words[0]);
      } else {
         nir_def *outside = nir_ilt_imm(&b, window_words[window],
                                        end_units - (window << 8));
         checked = nir_bcsel(&b, outside, nir_imm_int(&b, 0), data);
      }
      nir_def_replace(&c->alu->def, checked);
   }
}

bool
agx_nir_lower_word_bounds(nir_shader *shader)
{
   /* nir_shader_get_preamble() would create an empty one. */
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);
   if (!entrypoint->preamble)
      return false;
   nir_function_impl *impl = entrypoint->preamble->impl;

   void *mem = ralloc_context(NULL);
   struct util_dynarray groups;
   util_dynarray_init(&groups, mem);
   collect_checks(impl, &groups, mem);

   bool progress = false;
   util_dynarray_foreach(&groups, struct word_bound_group, g) {
      if (words_cheaper(g)) {
         rewrite_group(g);
         progress = true;
      }
   }

   ralloc_free(mem);
   nir_foreach_function_impl(other, shader) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
