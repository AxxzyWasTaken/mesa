/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* After address lowering, fields of a record can have the same base and
 * byte index but different signed immediates. Bounds checks have already
 * been lowered separately for each field. Only combine the raw reads.
 */
static bool
record_load(nir_intrinsic_instr *load)
{
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE | ACCESS_ROBUST_PER_ELEMENT;

   return load->intrinsic == nir_intrinsic_load_agx &&
          load->def.bit_size == 32 &&
          load->def.num_components >= 1 && load->def.num_components <= 3 &&
          nir_intrinsic_format(load) == PIPE_FORMAT_R32_UINT &&
          !nir_intrinsic_sign_extend(load) &&
          (nir_intrinsic_access(load) & ~ACCESS_IN_BOUNDS) == access &&
          (nir_intrinsic_base(load) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) ==
             AGX_NIR_MEMORY_INDEX_BYTES;
}

static int
offset_B(nir_intrinsic_instr *load)
{
   return (int16_t)(nir_intrinsic_base(load) >>
                    AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
}

static nir_cf_node *
enclosing_loop(nir_block *block)
{
   nir_cf_node *p = block->cf_node.parent;
   while (p && p->type != nir_cf_node_loop)
      p = p->parent;
   return p;
}

static nir_intrinsic_instr *
pair_loads(nir_intrinsic_instr *first, nir_intrinsic_instr *second)
{
   if (first->src[0].ssa != second->src[0].ssa ||
       first->src[1].ssa != second->src[1].ssa ||
       nir_intrinsic_access(first) != nir_intrinsic_access(second))
      return NULL;

   bool reverse = offset_B(first) > offset_B(second);
   nir_intrinsic_instr *lo = reverse ? second : first;
   nir_intrinsic_instr *hi = reverse ? first : second;
   unsigned lo_n = lo->def.num_components;
   unsigned hi_n = hi->def.num_components;
   unsigned total = lo_n + hi_n;

   /* Complete a naturally aligned vec2 (8B) or vec3/vec4 (16B) load without
    * reading padding or crossing a 16-byte boundary. */
   int align_B = total == 2 ? 8 : 16;
   if (total > 4 || (offset_B(lo) & (align_B - 1)) != 0 ||
       offset_B(hi) != offset_B(lo) + 4 * (int)lo_n)
      return NULL;

   nir_builder b = nir_builder_at(nir_before_instr(&first->instr));
   nir_def *vec = nir_load_agx(&b, total, 32, lo->src[0].ssa, lo->src[1].ssa,
                               .access = nir_intrinsic_access(lo),
                               .base = nir_intrinsic_base(lo),
                               .format = PIPE_FORMAT_R32_UINT);
   nir_def_rewrite_uses(&lo->def, nir_trim_vector(&b, vec, lo_n));
   nir_def *hi_val = hi_n == 1 ? nir_channel(&b, vec, lo_n)
                               : nir_channels(&b, vec, BITFIELD_RANGE(lo_n, hi_n));
   nir_def_rewrite_uses(&hi->def, hi_val);
   nir_instr_remove(&lo->instr);
   nir_instr_remove(&hi->instr);
   return nir_instr_as_intrinsic(nir_def_instr(vec));
}

struct recent_record_load {
   nir_intrinsic_instr *load;
   uint32_t pos;
};

static bool
pair_impl(nir_function_impl *impl)
{
   bool progress = false;
   nir_foreach_block(block, impl) {
      if (!enclosing_loop(block))
         continue;

      /* Keep combined reads on exactly the same paths. Bound the search to
       * the last 16 eligible fields to limit compile time on unrolled code,
       * and track block order so chained merges always insert at the earliest
       * contributing load to preserve SSA dominance. */
      struct recent_record_load recent[16] = {{0}};
      unsigned next = 0;
      uint32_t cur_pos = 0;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (!record_load(load))
            continue;

         nir_intrinsic_instr *cur = load;
         uint32_t pos = cur_pos++;
         bool merged_any;
         do {
            merged_any = false;
            for (unsigned i = 0; i < ARRAY_SIZE(recent); ++i) {
               if (!recent[i].load)
                  continue;
               bool recent_earlier = recent[i].pos < pos;
               nir_intrinsic_instr *first =
                  recent_earlier ? recent[i].load : cur;
               nir_intrinsic_instr *second =
                  recent_earlier ? cur : recent[i].load;
               nir_intrinsic_instr *combined = pair_loads(first, second);
               if (combined) {
                  pos = MIN2(recent[i].pos, pos);
                  recent[i].load = NULL;
                  cur = combined;
                  merged_any = true;
                  progress = true;
                  break;
               }
            }
         } while (merged_any && cur->def.num_components < 4);

         if (cur->def.num_components < 4) {
            unsigned slot = next++ % ARRAY_SIZE(recent);
            for (unsigned i = 0; i < ARRAY_SIZE(recent); ++i) {
               if (!recent[i].load) {
                  slot = i;
                  break;
               }
            }
            recent[slot] = (struct recent_record_load){cur, pos};
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_pair_record_loads(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader)
      progress |= pair_impl(impl);
   return progress;
}
