/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Find what an updatable M5 structure keeps from its build (see
 * hk_m5_refit_args). Include after hk_build_interface.h.
 */
#ifndef AGX3C_RETAINED_H
#define AGX3C_RETAINED_H

#include "../../libagx/agx3c_as_metadata.h"

TYPE(libagx_m5_as_metadata, 8);

struct hk_m5_retained {
   uint64_t ir;   /* The IR header, then the internal nodes. */
   uint64_t plan;
   libagx_m5_as_metadata span;
   /* The bounds the IR and the plan are laid out for, or zero when the
    * structure keeps nothing: its build had no primitives. */
   uint32_t leaf_bound;
   uint32_t node_bound;
};

/* What the structure at a Vulkan address keeps. Its trailer has the place and
 * its IR header the bound: an update cannot tell either from its own counts,
 * which can have another maximum than those of the build. */
hk_m5_retained
m5_find_retained(uint64_t structure)
{
   uint64_t image = LIBAGX_M5_AS_IMAGE_ADDRESS(structure);
   uint64_t image_bytes = DEREF(REF(uint64_t)(image + 72ul));
   if (image_bytes == 0ul)
      image_bytes = uint64_t(LIBAGX_M5_AS_EMPTY_IMAGE_BYTES);

   hk_m5_retained retained;
   retained.span = DEREF(REF(libagx_m5_as_metadata)(image + image_bytes));
   retained.ir = structure + retained.span.retained_offset;
   retained.leaf_bound = retained.span.retained_bytes == 0ul ? 0u
      : DEREF(INDEX(uint32_t, retained.ir, HK_M5_RETAINED_LEAF_BOUND_WORD));
   uint internal_bound = max(retained.leaf_bound, 2u) - 1u;
   retained.node_bound =
      retained.leaf_bound == 0u ? 0u : retained.leaf_bound + internal_bound;
   retained.plan = structure +
      ((retained.span.retained_offset + uint64_t(SIZEOF(vk_ir_header)) +
        uint64_t(internal_bound) * uint64_t(SIZEOF(vk_ir_box_node)) + 7ul) & ~7ul);
   return retained;
}
#endif
