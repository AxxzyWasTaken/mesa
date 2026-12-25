/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_rt_dedup.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"

/* What two identical stages have in common even before they are optimized. */
struct stage_shape {
   uint32_t instrs, blocks;
};

static struct stage_shape
shape_of(nir_shader *nir)
{
   struct stage_shape shape = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         shape.blocks++;
         shape.instrs += exec_list_length(&block->instr_list);
      }
   }
   return shape;
}

static bool
same_shape(const nir_shader *a, const struct stage_shape *sa,
           const nir_shader *b, const struct stage_shape *sb)
{
   return a->info.stage == b->info.stage &&
          a->scratch_size == b->scratch_size &&
          a->constant_data_size == b->constant_data_size &&
          sa->instrs == sb->instrs && sa->blocks == sb->blocks;
}

static void
serialize(struct blob *blob, const nir_shader *nir,
          void (*optimize)(nir_shader *))
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   if (optimize)
      optimize(clone);

   /* Names of the source, not of what it does. */
   memset(clone->info.source_blake3, 0, sizeof(clone->info.source_blake3));

   blob_init(blob);
   nir_serialize(blob, clone, true);
   ralloc_free(clone);
}

void
hk_rt_find_identical_stages(nir_shader *const *stages, uint32_t count,
                            void (*optimize)(nir_shader *),
                            uint32_t *canonical)
{
   for (uint32_t i = 0; i < count; ++i)
      canonical[i] = i;

   struct stage_shape *shapes = calloc(count, sizeof(*shapes));
   struct blob *blobs = calloc(count, sizeof(*blobs));
   if (!shapes || !blobs)
      goto out;

   for (uint32_t i = 0; i < count; ++i) {
      if (stages[i])
         shapes[i] = shape_of(stages[i]);
   }

   for (uint32_t i = 1; i < count; ++i) {
      for (uint32_t j = 0; stages[i] && j < i; ++j) {
         /* Only the first stage of each set can be a match. */
         if (canonical[j] != j || !stages[j])
            continue;
         if (stages[i] == stages[j]) {
            canonical[i] = j;
            break;
         }
         if (!same_shape(stages[i], &shapes[i], stages[j], &shapes[j]))
            continue;

         if (!blobs[i].data)
            serialize(&blobs[i], stages[i], optimize);
         if (!blobs[j].data)
            serialize(&blobs[j], stages[j], optimize);
         if (!blobs[i].out_of_memory && !blobs[j].out_of_memory &&
             blobs[i].size == blobs[j].size &&
             !memcmp(blobs[i].data, blobs[j].data, blobs[i].size)) {
            canonical[i] = j;
            break;
         }
      }
   }

   for (uint32_t i = 0; i < count; ++i) {
      if (blobs[i].data)
         blob_finish(&blobs[i]);
   }
out:
   free(blobs);
   free(shapes);
}
