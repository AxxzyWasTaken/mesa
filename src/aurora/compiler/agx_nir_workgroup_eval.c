/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir_workgroup_eval.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/hash_table.h"
#include "util/ralloc.h"

/* Values kept per shader, and how deep to look for one. */
#define MAX_VALUES  (1u << 20)
#define MAX_SCALARS 4096
#define MAX_DEPTH   48

struct agx_workgroup_eval {
   nir_shader *shader;
   unsigned invocations;
   unsigned scalars_left;

   /* Definition and component to uint32_t[invocations], or to &unknown */
   struct hash_table_u64 *values;

   /* For nir_unsigned_upper_bound() */
   struct hash_table *upper_bounds;
};

static uint32_t unknown;

static const uint32_t *eval_scalar(struct agx_workgroup_eval *eval,
                                   nir_scalar s, unsigned depth);

static bool
is_supported(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
      return false;
   case nir_instr_type_deref:
      return !nir_deref_mode_may_be(nir_instr_as_deref(instr),
                                    nir_var_mem_shared);
   case nir_instr_type_jump:
      return nir_instr_as_jump(instr)->type == nir_jump_break ||
             nir_instr_as_jump(instr)->type == nir_jump_continue;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return agx_is_shared_access(intr) || !nir_is_shared_access(intr);
   }
   default:
      return true;
   }
}

struct agx_workgroup_eval *
agx_workgroup_eval_create(nir_shader *shader)
{
   const shader_info *info = &shader->info;

   /* Same refusals as nir_uniform_local_invocation_id_components(): these may
    * number the invocations differently or launch partial workgroups.
    */
   if (info->stage != MESA_SHADER_COMPUTE || info->internal ||
       info->workgroup_size_variable ||
       info->derivative_group == DERIVATIVE_GROUP_QUADS ||
       info->cs.image_block_size_per_thread_agx || info->cs.ptr_size)
      return NULL;

   if (info->min_subgroup_size != AGX_WG_LANES ||
       info->max_subgroup_size != AGX_WG_LANES)
      return NULL;

   const unsigned invocations = nir_static_workgroup_size(shader);
   if (!invocations || invocations % AGX_WG_LANES)
      return NULL;

   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (!is_supported(instr))
            return NULL;
      }
   }

   struct agx_workgroup_eval *eval = rzalloc(NULL, struct agx_workgroup_eval);
   eval->shader = shader;
   eval->invocations = invocations;
   eval->scalars_left = MIN2(MAX_SCALARS, MAX_VALUES / invocations);
   eval->values = _mesa_hash_table_u64_create(eval);
   eval->upper_bounds = _mesa_pointer_hash_table_create(eval);
   return eval;
}

void
agx_workgroup_eval_destroy(struct agx_workgroup_eval *eval)
{
   ralloc_free(eval);
}

unsigned
agx_workgroup_eval_invocations(const struct agx_workgroup_eval *eval)
{
   return eval->invocations;
}

static bool
eval_alu(struct agx_workgroup_eval *eval, nir_scalar s, uint32_t *out,
         unsigned depth)
{
   const nir_op op = nir_scalar_alu_op(s);
   const nir_op_info *info = &nir_op_infos[op];
   const uint32_t *srcs[4];
   unsigned src_bits[4];

   if (info->output_size || info->num_inputs > ARRAY_SIZE(srcs) ||
       nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      return false;

   /* The size of the untyped sources and destination */
   unsigned bit_size =
      nir_alu_type_get_type_size(info->output_type) ? 0 : s.def->bit_size;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i] ||
          nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
         return false;

      nir_scalar src = nir_scalar_chase_alu_src(s, i);
      srcs[i] = eval_scalar(eval, src, depth + 1);
      if (!srcs[i])
         return false;

      src_bits[i] = src.def->bit_size;
      if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = src_bits[i];
   }

   for (unsigned base = 0; base < eval->invocations;
        base += NIR_MAX_VEC_COMPONENTS) {
      nir_const_value values[ARRAY_SIZE(srcs)][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *value_ptrs[NIR_ALU_MAX_INPUTS] = {0};
      nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {0};
      nir_component_mask_t poison = 0;

      for (unsigned i = 0; i < info->num_inputs; ++i) {
         value_ptrs[i] = values[i];
         for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; ++c) {
            values[i][c] =
               nir_const_value_for_raw_uint(srcs[i][base + c], src_bits[i]);
         }
      }

      nir_eval_const_opcode(op, dest, &poison, NIR_MAX_VEC_COMPONENTS,
                            bit_size ? bit_size : 32, value_ptrs, 0);
      if (poison)
         return false;

      for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; ++c)
         out[base + c] = nir_const_value_as_uint(dest[c], s.def->bit_size);
   }

   return true;
}

static bool
eval_intrinsic(struct agx_workgroup_eval *eval, nir_scalar s, uint32_t *out,
               unsigned depth)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
   const uint16_t *size = eval->shader->info.workgroup_size;
   const uint32_t *srcs[2] = {NULL, NULL};

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_local_invocation_id:
      break;

   /* These depend on which invocations execute them. That is all of them at the
    * top level, and unknown elsewhere.
    */
   case nir_intrinsic_ballot:
      if (s.def->num_components != 1 || s.def->bit_size != AGX_WG_LANES)
         return false;
      FALLTHROUGH;
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_read_invocation:
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++i) {
         srcs[i] = eval_scalar(
            eval, nir_get_scalar(intr->src[i].ssa, i == 0 ? s.comp : 0),
            depth + 1);
         if (!srcs[i])
            return false;
      }
      FALLTHROUGH;
   case nir_intrinsic_load_active_subgroup_invocation_agx:
   case nir_intrinsic_load_active_subgroup_count_agx:
   case nir_intrinsic_first_invocation:
   case nir_intrinsic_last_invocation:
   case nir_intrinsic_elect:
      if (!agx_block_is_top_level(intr->instr.block))
         return false;
      break;

   default:
      return false;
   }

   for (unsigned i = 0; i < eval->invocations; ++i) {
      const unsigned lane = i % AGX_WG_LANES;
      const unsigned first = i - lane;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_subgroup_id:
         out[i] = i / AGX_WG_LANES;
         break;
      case nir_intrinsic_load_num_subgroups:
         out[i] = eval->invocations / AGX_WG_LANES;
         break;
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_active_subgroup_invocation_agx:
         out[i] = lane;
         break;
      case nir_intrinsic_load_active_subgroup_count_agx:
         out[i] = AGX_WG_LANES;
         break;
      case nir_intrinsic_load_local_invocation_index:
         out[i] = i;
         break;
      case nir_intrinsic_load_local_invocation_id:
         /* X varies fastest, then Y. */
         out[i] = s.comp == 0   ? i % size[0]
                  : s.comp == 1 ? i / size[0] % size[1]
                                : i / (size[0] * size[1]);
         break;
      case nir_intrinsic_first_invocation:
         out[i] = 0;
         break;
      case nir_intrinsic_last_invocation:
         out[i] = AGX_WG_LANES - 1;
         break;
      case nir_intrinsic_elect:
         out[i] = lane == 0;
         break;
      case nir_intrinsic_read_first_invocation:
         out[i] = srcs[0][first];
         break;
      case nir_intrinsic_read_invocation:
         if (srcs[1][i] >= AGX_WG_LANES)
            return false;
         out[i] = srcs[0][first + srcs[1][i]];
         break;
      case nir_intrinsic_ballot:
         out[i] = 0;
         for (unsigned l = 0; l < AGX_WG_LANES; ++l)
            out[i] |= (uint32_t)(srcs[0][first + l] != 0) << l;
         break;
      default:
         UNREACHABLE("checked above");
      }
   }

   return true;
}

static bool
eval_uncached(struct agx_workgroup_eval *eval, nir_scalar s, uint32_t *out,
              unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      for (unsigned i = 0; i < eval->invocations; ++i)
         out[i] = nir_scalar_as_uint(s);
      return true;
   }

   if (nir_scalar_is_alu(s))
      return eval_alu(eval, s, out, depth);

   return nir_scalar_is_intrinsic(s) && eval_intrinsic(eval, s, out, depth);
}

static const uint32_t *
eval_scalar(struct agx_workgroup_eval *eval, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size > 32)
      return NULL;

   /* Small keys are reserved. */
   STATIC_ASSERT(NIR_MAX_VEC_COMPONENTS <= 16);
   const uint64_t key = (((uint64_t)s.def->index + 1) << 4) | s.comp;
   uint32_t *values = _mesa_hash_table_u64_search(eval->values, key);

   if (!values) {
      if (depth < MAX_DEPTH && eval->scalars_left) {
         eval->scalars_left--;
         values = ralloc_array(eval, uint32_t, eval->invocations);
         if (!eval_uncached(eval, s, values, depth)) {
            ralloc_free(values);
            values = NULL;
         }
      }

      if (!values)
         values = &unknown;
      _mesa_hash_table_u64_insert(eval->values, key, values);
   }

   return values == &unknown ? NULL : values;
}

const uint32_t *
agx_workgroup_eval_scalar(struct agx_workgroup_eval *eval, nir_scalar s)
{
   return eval_scalar(eval, s, 0);
}

bool
agx_block_is_then(const nir_block *block)
{
   nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
   foreach_list_typed(nir_cf_node, node, node, &nif->then_list) {
      if (node == &block->cf_node)
         return true;
   }
   return false;
}

bool
agx_workgroup_eval_guard(struct agx_workgroup_eval *eval, nir_block *block,
                         struct agx_wg_guard *guard)
{
   nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
   guard->is_then = agx_block_is_then(block);
   guard->cond =
      agx_workgroup_eval_scalar(eval, nir_get_scalar(nif->condition.ssa, 0));
   return guard->cond != NULL;
}

unsigned
agx_shared_access_bytes(const nir_intrinsic_instr *intr)
{
   const unsigned comps = intr->intrinsic == nir_intrinsic_store_shared
                             ? util_last_bit(nir_intrinsic_write_mask(intr))
                             : intr->def.num_components;
   return comps * agx_shared_access_bit_size(intr) / 8;
}

/* A value the scalar never goes below. Frontends add the constant part of an
 * address to its offset, so that is where the lower bound of a dynamic access
 * comes from.
 */
static uint32_t
lower_bound(struct agx_workgroup_eval *eval, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32 || depth >= 8)
      return 0;

   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_ior && op != nir_op_umax &&
       op != nir_op_ishl)
      return 0;

   nir_scalar src[2] = {
      nir_scalar_chase_alu_src(s, 0),
      nir_scalar_chase_alu_src(s, 1),
   };

   if (op == nir_op_ishl) {
      if (!nir_scalar_is_const(src[1]))
         return 0;

      const unsigned shift = nir_scalar_as_uint(src[1]) & 31;
      const uint32_t max = nir_unsigned_upper_bound(
         eval->shader, eval->upper_bounds, src[0]);
      return ((uint64_t)max << shift) > UINT32_MAX
                ? 0 : lower_bound(eval, src[0], depth + 1) << shift;
   }

   const uint32_t lo0 = lower_bound(eval, src[0], depth + 1);
   const uint32_t lo1 = lower_bound(eval, src[1], depth + 1);
   if (op != nir_op_iadd)
      return MAX2(lo0, lo1);

   uint64_t max = 0;
   for (unsigned i = 0; i < 2; ++i) {
      max += nir_unsigned_upper_bound(eval->shader, eval->upper_bounds,
                                      src[i]);
   }
   return max > UINT32_MAX ? 0 : lo0 + lo1;
}

bool
agx_workgroup_eval_shared_range(struct agx_workgroup_eval *eval,
                                nir_intrinsic_instr *intr, uint32_t *start,
                                uint32_t *end)
{
   assert(agx_is_shared_access(intr));

   nir_scalar offset =
      nir_get_scalar(nir_get_io_offset_src(intr)->ssa, 0);
   const uint32_t *values = agx_workgroup_eval_scalar(eval, offset);
   uint32_t min, max;

   /* Memory comes in bytes. */
   if (nir_intrinsic_base(intr) < 0 || agx_shared_access_bit_size(intr) < 8)
      return false;

   if (values) {
      min = UINT32_MAX;
      max = 0;
      for (unsigned i = 0; i < eval->invocations; ++i) {
         min = MIN2(min, values[i]);
         max = MAX2(max, values[i]);
      }
   } else {
      min = lower_bound(eval, offset, 0);
      max = nir_unsigned_upper_bound(eval->shader, eval->upper_bounds, offset);
   }

   const uint64_t last =
      (uint64_t)max + nir_intrinsic_base(intr) + agx_shared_access_bytes(intr);
   if (last > UINT32_MAX)
      return false;

   *start = min + nir_intrinsic_base(intr);
   *end = last;
   return true;
}

bool
agx_is_shared_workgroup_barrier(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   /* The halves of a split barrier are acquire or release, but not both. */
   return nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
          (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared) &&
          (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_ACQ_REL) ==
             NIR_MEMORY_ACQ_REL;
}
