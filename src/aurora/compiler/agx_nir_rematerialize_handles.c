/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"

static bool
is_descriptor_handle(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_bindless_image_agx ||
          op == nir_intrinsic_bindless_sampler_agx;
}

/* A descriptor handle is not a value: the backend emits nothing for it, and
 * its users read the heap and the offset from the intrinsic itself. SSA repair
 * does not know that and joins a handle whose definition stops dominating a
 * use with a phi, which names no descriptor.
 *
 * Copy each handle in front of its users in other blocks, so that only the
 * sources of the handle, which are ordinary values, can end up in a phi. Call
 * this before anything that repairs SSA once descriptors are lowered. It is
 * the counterpart of nir_rematerialize_derefs_in_use_blocks_impl(). */
bool
agx_nir_rematerialize_handles_in_use_blocks(nir_function_impl *impl)
{
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (!is_descriptor_handle(instr))
            continue;

         nir_foreach_use_safe(use, nir_instr_def(instr)) {
            nir_instr *user = nir_src_use_instr(use);
            if (user->block == block || user->type == nir_instr_type_phi)
               continue;

            nir_instr *copy = nir_instr_clone(impl->function->shader, instr);
            nir_instr_insert_before(user, copy);
            nir_src_rewrite(use, nir_instr_def(copy));
            progress = true;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
