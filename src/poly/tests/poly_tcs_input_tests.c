/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A tessellation control shader reads its inputs from the buffer that the
 * vertex shader has stored them to. Lower one shader of each stage, put in the
 * parameters and IDs of a draw, and compare the address that the control
 * shader loads a vertex from with the address that the vertex shader stores
 * that vertex to.
 */
#include "nir_builder.h"
#include "poly_nir.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#define VERTEX_PARAMS 0x10000
#define TESS_PARAMS   0x20000
#define VERTICES      0x100000
#define RESULT        0x900000

#define VS_OUTPUTS (VARYING_BIT_POS | BITFIELD64_BIT(VARYING_SLOT_VAR0))

struct ids {
   struct poly_vertex_params vp;
   struct poly_tess_params tess;
   uint32_t instance, patch;

   /* Of the vertex shader, counted from the start of the instance */
   uint32_t vertex;
};

static bool
load_param(nir_builder *b, nir_intrinsic_instr *intr, uint64_t base,
           const void *params, size_t size_B, nir_def **value)
{
   const uint64_t addr = nir_src_as_uint(intr->src[0]);
   const unsigned bytes = intr->def.bit_size / 8;
   if (addr < base || addr + bytes > base + size_B ||
       intr->def.num_components != 1)
      return false;

   uint64_t word = 0;
   memcpy(&word, (const uint8_t *)params + (addr - base), bytes);
   *value = nir_imm_intN_t(b, word, intr->def.bit_size);
   return true;
}

/* Replace what the draw supplies by constants. */
static bool
specialize(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct ids *ids = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_param_buffer_poly:
      value = nir_imm_int64(b, VERTEX_PARAMS);
      break;
   case nir_intrinsic_load_tess_param_buffer_poly:
      value = nir_imm_int64(b, TESS_PARAMS);
      break;
   case nir_intrinsic_load_vs_outputs_poly:
      value = nir_imm_int64(b, VS_OUTPUTS);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      value = nir_imm_int(b, ids->vertex);
      break;
   case nir_intrinsic_load_instance_id:
      value = nir_imm_int(b, ids->instance);
      break;
   case nir_intrinsic_load_workgroup_id:
      value = nir_imm_ivec3(b, ids->patch, ids->instance, 0);
      break;
   case nir_intrinsic_load_global_constant:
      if (!nir_src_is_const(intr->src[0]) ||
          (!load_param(b, intr, VERTEX_PARAMS, &ids->vp, sizeof(ids->vp),
                       &value) &&
           !load_param(b, intr, TESS_PARAMS, &ids->tess, sizeof(ids->tess),
                       &value)))
         return false;
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* The address of the only access of this kind that is left, or 0 */
static uint64_t
find_address(nir_shader *nir, struct ids *ids, nir_intrinsic_op op,
             unsigned src)
{
   bool progress;
   do {
      progress = nir_shader_intrinsics_pass(nir, specialize,
                                            nir_metadata_control_flow, ids);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
   nir_validate_shader(nir, "after filling in the draw");

   uint64_t addr = 0;
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != op)
            continue;
         count++;
         if (nir_src_is_const(intr->src[src]))
            addr = nir_src_as_uint(intr->src[src]);
      }
   }
   if (count != 1 || !addr) {
      nir_print_shader(nir, stderr);
      return 0;
   }
   return addr;
}

static uint64_t
store_address(struct ids *ids)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &options, "vertex");
   nir_store_output(&b, nir_imm_vec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   b.shader->info.outputs_written = VS_OUTPUTS;
   poly_nir_lower_vs_before_gs(b.shader);

   uint64_t addr = find_address(b.shader, ids, nir_intrinsic_store_global, 1);
   ralloc_free(b.shader);
   return addr;
}

static uint64_t
load_address(struct ids *ids, unsigned vertex_in_patch)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL,
                                                  &options, "control");
   b.shader->info.tess.tcs_vertices_out = 3;
   nir_def *input = nir_load_per_vertex_input(
      &b, 4, 32, nir_imm_int(&b, vertex_in_patch), nir_imm_int(&b, 0),
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_store_global(&b, input, nir_imm_int64(&b, RESULT), .write_mask = 0xf);
   poly_nir_lower_tcs(b.shader, false);

   uint64_t addr =
      find_address(b.shader, ids, nir_intrinsic_load_global_constant, 0);
   ralloc_free(b.shader);
   return addr;
}

static unsigned
check_draw(uint32_t vertices, uint32_t instances, uint32_t patch_size)
{
   const uint32_t wg_size[3] = {64, 1, 1};
   const uint32_t patches = vertices / patch_size;
   struct ids ids = {
      .tess = {
         .input_patch_size = patch_size,
         .output_patch_size = 3,
         .patches_per_instance = patches,
         .nr_patches = patches * instances,
      },
   };
   poly_vertex_params_init(&ids.vp, VS_OUTPUTS, wg_size);
   poly_vertex_params_set_draw(&ids.vp, vertices, instances);
   ids.vp.output_buffer = VERTICES;

   /* The first and the last vertex of each patch */
   const unsigned in_patch[] = {0, patch_size - 1};
   unsigned failures = 0;
   for (ids.instance = 0; ids.instance < instances; ++ids.instance) {
      for (ids.patch = 0; ids.patch < patches; ++ids.patch) {
         for (unsigned i = 0; i < ARRAY_SIZE(in_patch); ++i) {
            ids.vertex = ids.patch * patch_size + in_patch[i];
            const uint64_t stored = store_address(&ids);
            const uint64_t loaded = load_address(&ids, in_patch[i]);
            if (stored && stored == loaded)
               continue;

            fprintf(stderr,
                    "%u vertices, %u per patch: instance %u, patch %u, vertex "
                    "%u is stored to 0x%" PRIx64 ", loaded from 0x%" PRIx64
                    "\n",
                    vertices, patch_size, ids.instance, ids.patch, in_patch[i],
                    stored, loaded);
            failures++;
         }
      }
   }
   return failures;
}

int
main(void)
{
   unsigned failures = 0;

   /* Whole patches only */
   failures += check_draw(6, 3, 3);
   failures += check_draw(4, 2, 1);

   /* Vertices left over at the end of each instance */
   failures += check_draw(8, 1, 3);
   failures += check_draw(8, 3, 3);
   failures += check_draw(7, 2, 4);
   failures += check_draw(63, 2, 32);

   printf("TCS input addresses: %s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
