/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_fs_pixel_copy.h"

#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_private.h"

#include "util/u_math.h"

#include <math.h>
#include <string.h>

static bool
extract_static_resource_deref(const nir_src *src, uint16_t *set_out,
                              uint16_t *binding_out)
{
   nir_deref_instr *d = nir_src_as_deref(*src);
   if (!d)
      return false;

   if (d->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(d->arr.index) || nir_src_as_uint(d->arr.index) != 0)
         return false;
      d = nir_deref_instr_parent(d);
   }
   if (!d || d->deref_type != nir_deref_type_var || !d->var)
      return false;

   if (d->var->data.descriptor_set > UINT16_MAX ||
       d->var->data.binding > UINT16_MAX)
      return false;

   *set_out = (uint16_t)d->var->data.descriptor_set;
   *binding_out = (uint16_t)d->var->data.binding;
   return true;
}

static bool
is_frag_coord_scalar(nir_scalar s, unsigned axis)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || s.def->bit_size != 32 || !nir_scalar_is_intrinsic(s))
      return false;

   const nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
   if (intr->intrinsic == nir_intrinsic_load_frag_coord)
      return s.comp == axis;

   if (intr->intrinsic == nir_intrinsic_load_input) {
      const struct nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      const unsigned comp = nir_intrinsic_component(intr) + s.comp;
      return sem.location == VARYING_SLOT_POS &&
             nir_src_is_const(intr->src[0]) &&
             nir_src_as_uint(intr->src[0]) == 0 && comp == axis;
   }

   if (intr->intrinsic == nir_intrinsic_load_deref) {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      if (!d || d->modes != nir_var_shader_in)
         return false;
      unsigned comp = s.comp;
      if (d->deref_type == nir_deref_type_array) {
         if (!nir_src_is_const(d->arr.index))
            return false;
         comp += nir_src_as_uint(d->arr.index);
         d = nir_deref_instr_parent(d);
      }
      if (!d || d->deref_type != nir_deref_type_var || !d->var)
         return false;
      return d->var->data.location == VARYING_SLOT_POS &&
             d->var->data.location_frac + comp == axis;
   }

   return false;
}

static bool
is_pixel_coord_int_scalar(nir_scalar s, unsigned axis, unsigned depth)
{
   if (depth == 0 || !s.def)
      return false;
   s = nir_scalar_resolved(s.def, s.comp);
   if (nir_scalar_is_intrinsic(s)) {
      const nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      return intr->intrinsic == nir_intrinsic_load_pixel_coord &&
             s.comp == axis;
   }
   if (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_u2u32 || op == nir_op_i2i32 ||
          op == nir_op_u2u16 || op == nir_op_i2i16)
         return is_pixel_coord_int_scalar(nir_scalar_chase_alu_src(s, 0), axis,
                                          depth - 1);
   }
   return false;
}

static bool
match_txf_coord_axis(nir_scalar s, unsigned axis, bool pixel_center_integer)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def)
      return false;
   if (is_pixel_coord_int_scalar(s, axis, 4))
      return true;

   if (!nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_f2i32 || op == nir_op_f2u32 ||
       op == nir_op_f2i16 || op == nir_op_f2u16) {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      src = nir_scalar_resolved(src.def, src.comp);
      if (nir_scalar_is_alu(src)) {
         const nir_op inner = nir_scalar_alu_op(src);
         if (inner == nir_op_ffloor || inner == nir_op_ftrunc)
            src = nir_scalar_chase_alu_src(src, 0);
      }
      src = nir_scalar_resolved(src.def, src.comp);
      if (!pixel_center_integer && nir_scalar_is_alu(src)) {
         const nir_op inner = nir_scalar_alu_op(src);
         if (inner == nir_op_fsub) {
            nir_scalar a = nir_scalar_chase_alu_src(src, 0);
            nir_scalar b = nir_scalar_chase_alu_src(src, 1);
            if (nir_scalar_is_const(b) && nir_scalar_as_float(b) == 0.5f &&
                is_frag_coord_scalar(a, axis))
               return true;
         } else if (inner == nir_op_fadd) {
            nir_scalar a = nir_scalar_chase_alu_src(src, 0);
            nir_scalar b = nir_scalar_chase_alu_src(src, 1);
            if ((nir_scalar_is_const(b) && nir_scalar_as_float(b) == -0.5f &&
                 is_frag_coord_scalar(a, axis)) ||
                (nir_scalar_is_const(a) && nir_scalar_as_float(a) == -0.5f &&
                 is_frag_coord_scalar(b, axis)))
               return true;
         }
      }
      if (is_frag_coord_scalar(src, axis))
         return true;
   }
   return false;
}

static bool
match_float_int_pixel_coord(nir_scalar s, unsigned axis,
                            bool pixel_center_integer)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || s.def->bit_size != 32)
      return false;
   if (pixel_center_integer && is_frag_coord_scalar(s, axis))
      return true;
   if (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_u2f32 || op == nir_op_i2f32)
         return is_pixel_coord_int_scalar(nir_scalar_chase_alu_src(s, 0), axis,
                                          4);
   }
   return false;
}

/* Match either (x + 0.5) [*origin_int_out = false] or integer x
 * [*origin_int_out = true] for pixel axis @axis. */
static bool
match_pixel_base(nir_scalar s, unsigned axis, bool pixel_center_integer,
                 bool *origin_int_out)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || s.def->bit_size != 32)
      return false;

   if (!pixel_center_integer && is_frag_coord_scalar(s, axis)) {
      *origin_int_out = false;
      return true;
   }
   if (match_float_int_pixel_coord(s, axis, pixel_center_integer)) {
      *origin_int_out = true;
      return true;
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(b) &&
          nir_scalar_as_float(b) == 0.5f &&
          match_float_int_pixel_coord(a, axis, pixel_center_integer)) {
         *origin_int_out = false;
         return true;
      }
      if (nir_scalar_is_const(a) &&
          nir_scalar_as_float(a) == 0.5f &&
          match_float_int_pixel_coord(b, axis, pixel_center_integer)) {
         *origin_int_out = false;
         return true;
      }
      if (nir_scalar_is_const(b) && nir_scalar_as_float(b) == 0.0f)
         return match_pixel_base(a, axis, pixel_center_integer, origin_int_out);
      if (nir_scalar_is_const(a) && nir_scalar_as_float(a) == 0.0f)
         return match_pixel_base(b, axis, pixel_center_integer, origin_int_out);
   }
   return false;
}

struct ubo_tracker {
   bool has_ubo;
   uint16_t set, binding;
   uint32_t min_off, max_end;
};

static bool
ubo_tracker_record(struct ubo_tracker *t, uint16_t set, uint16_t binding,
                   uint32_t offset)
{
   if ((offset & 3) || offset > UINT32_MAX - 4)
      return false;
   if (!t->has_ubo) {
      t->has_ubo = true;
      t->set = set;
      t->binding = binding;
      t->min_off = offset;
      t->max_end = offset + 4;
      return true;
   }
   if (t->set != set || t->binding != binding)
      return false;
   const uint32_t lo = MIN2(t->min_off, offset);
   const uint32_t hi = MAX2(t->max_end, offset + 4);
   if (hi - lo > 4096)
      return false;
   t->min_off = lo;
   t->max_end = hi;
   return true;
}

static bool
match_ubo_load(nir_scalar s, uint16_t *set_out, uint16_t *binding_out,
               uint32_t *offset_out)
{
   if (!s.def || s.def->bit_size != 32 || !nir_scalar_is_intrinsic(s))
      return false;
   nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
   if (nir_intrinsic_access(load) & ACCESS_VOLATILE)
      return false;

   uint32_t offset = 4 * s.comp;
   nir_intrinsic_instr *desc = NULL;
   nir_variable *var = NULL;

   if (load->intrinsic == nir_intrinsic_load_ubo) {
      if (!nir_src_is_const(load->src[1]))
         return false;
      const uint64_t off = nir_src_as_uint(load->src[1]);
      if (off > UINT32_MAX - offset)
         return false;
      offset += (uint32_t)off;
      desc = nir_src_as_intrinsic(load->src[0]);
   } else if (load->intrinsic == nir_intrinsic_load_deref) {
      nir_deref_instr *d = nir_src_as_deref(load->src[0]);
      if (!d || d->modes != nir_var_mem_ubo ||
          (glsl_get_explicit_stride(d->type) &&
           glsl_get_explicit_stride(d->type) != 4))
         return false;

      while (d->deref_type != nir_deref_type_cast &&
             d->deref_type != nir_deref_type_var) {
         nir_deref_instr *parent = nir_deref_instr_parent(d);
         if (!parent)
            return false;
         if (d->deref_type == nir_deref_type_struct) {
            const int field =
               glsl_get_struct_field_offset(parent->type, d->strct.index);
            if (field < 0 || (unsigned)field > UINT32_MAX - offset)
               return false;
            offset += (uint32_t)field;
         } else if (d->deref_type == nir_deref_type_array) {
            const unsigned stride = nir_deref_instr_array_stride(d);
            if (!stride || !nir_src_is_const(d->arr.index))
               return false;
            const uint64_t idx = nir_src_as_uint(d->arr.index);
            if (idx > (UINT32_MAX - offset) / stride)
               return false;
            offset += (uint32_t)(idx * stride);
         } else {
            return false;
         }
         d = parent;
      }
      if (d->deref_type == nir_deref_type_var)
         var = d->var;
      else
         desc = nir_src_as_intrinsic(d->parent);
   } else {
      return false;
   }

   unsigned set, binding;
   if (var) {
      if (!glsl_type_is_struct_or_ifc(var->type) ||
          (var->data.access & ACCESS_VOLATILE))
         return false;
      set = var->data.descriptor_set;
      binding = var->data.binding;
   } else {
      if (desc && desc->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
          nir_intrinsic_desc_type(desc) == nir_descriptor_type_uniform_buffer)
         desc = nir_src_as_intrinsic(desc->src[0]);
      if (!desc || desc->intrinsic != nir_intrinsic_vulkan_resource_index ||
          nir_intrinsic_desc_type(desc) != nir_descriptor_type_uniform_buffer ||
          !nir_src_is_const(desc->src[0]) ||
          nir_src_as_uint(desc->src[0]) != 0)
         return false;
      set = nir_intrinsic_desc_set(desc);
      binding = nir_intrinsic_binding(desc);
   }

   if (offset > UINT32_MAX - 4 || (offset & 3) ||
       set > UINT16_MAX || binding > UINT16_MAX)
      return false;

   *set_out = (uint16_t)set;
   *binding_out = (uint16_t)binding;
   *offset_out = offset;
   return true;
}

static bool
match_push_const_load(nir_scalar s, uint32_t *offset_out)
{
   if (!s.def || s.def->bit_size != 32 || !nir_scalar_is_intrinsic(s))
      return false;
   nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);

   uint32_t offset = 4 * s.comp;
   if (load->intrinsic == nir_intrinsic_load_push_constant) {
      if (!nir_src_is_const(load->src[0]))
         return false;
      const uint64_t off =
         (uint64_t)nir_intrinsic_base(load) + nir_src_as_uint(load->src[0]);
      if (off > UINT32_MAX - offset)
         return false;
      offset += (uint32_t)off;
   } else if (load->intrinsic == nir_intrinsic_load_deref) {
      nir_deref_instr *d = nir_src_as_deref(load->src[0]);
      if (!d || d->modes != nir_var_mem_push_const ||
          (glsl_get_explicit_stride(d->type) &&
           glsl_get_explicit_stride(d->type) != 4))
         return false;
      while (d->deref_type != nir_deref_type_var) {
         nir_deref_instr *parent = nir_deref_instr_parent(d);
         if (!parent)
            return false;
         if (d->deref_type == nir_deref_type_struct) {
            const int field =
               glsl_get_struct_field_offset(parent->type, d->strct.index);
            if (field < 0 || (unsigned)field > UINT32_MAX - offset)
               return false;
            offset += (uint32_t)field;
         } else if (d->deref_type == nir_deref_type_array) {
            const unsigned stride = nir_deref_instr_array_stride(d);
            if (!stride || !nir_src_is_const(d->arr.index))
               return false;
            const uint64_t idx = nir_src_as_uint(d->arr.index);
            if (idx > (UINT32_MAX - offset) / stride)
               return false;
            offset += (uint32_t)(idx * stride);
         } else {
            return false;
         }
         d = parent;
      }
   } else {
      return false;
   }

   if ((offset & 3) || offset > HK_MAX_PUSH_SIZE - 4)
      return false;
   *offset_out = offset;
   return true;
}

static bool
match_txs_dim(nir_scalar s, uint16_t tex_set, uint16_t tex_binding,
              uint32_t *dim_out)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_u2f32 && op != nir_op_i2f32)
      return false;

   nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
   inner = nir_scalar_resolved(inner.def, inner.comp);
   if (!inner.def || nir_def_instr_type(inner.def) != nir_instr_type_tex ||
       inner.comp > 1)
      return false;

   const nir_tex_instr *txs = nir_def_as_tex(inner.def);
   if (txs->op != nir_texop_txs ||
       txs->sampler_dim != GLSL_SAMPLER_DIM_2D || txs->is_array)
      return false;

   const int deref_idx =
      nir_tex_instr_src_index(txs, nir_tex_src_texture_deref);
   if (deref_idx < 0)
      return false;
   uint16_t set, binding;
   if (!extract_static_resource_deref(&txs->src[deref_idx].src, &set,
                                      &binding) ||
       set != tex_set || binding != tex_binding)
      return false;

   const int lod_idx = nir_tex_instr_src_index(txs, nir_tex_src_lod);
   if (lod_idx >= 0) {
      if (!nir_src_is_const(txs->src[lod_idx].src) ||
          nir_src_as_int(txs->src[lod_idx].src) != 0)
         return false;
   }

   *dim_out = inner.comp;
   return true;
}

static bool
match_uniform_scalar(nir_scalar s, uint16_t tex_set, uint16_t tex_binding,
                     struct ubo_tracker *ubos, struct hk_fs_copy_scalar *out,
                     unsigned depth)
{
   if (depth == 0 || !s.def || s.def->bit_size != 32)
      return false;
   s = nir_scalar_resolved(s.def, s.comp);

   if (nir_scalar_is_const(s)) {
      const float v = nir_scalar_as_float(s);
      if (!isfinite(v))
         return false;
      *out = (struct hk_fs_copy_scalar){
         .src = HK_FS_COPY_SCALAR_CONST,
         .value = fui(v),
      };
      return true;
   }

   uint16_t set, binding;
   uint32_t off;
   if (match_ubo_load(s, &set, &binding, &off)) {
      if (!ubo_tracker_record(ubos, set, binding, off))
         return false;
      *out = (struct hk_fs_copy_scalar){
         .src = HK_FS_COPY_SCALAR_UBO,
         .value = off,
      };
      return true;
   }

   if (match_push_const_load(s, &off)) {
      *out = (struct hk_fs_copy_scalar){
         .src = HK_FS_COPY_SCALAR_PUSH,
         .value = off,
      };
      return true;
   }

   uint32_t dim;
   if (match_txs_dim(s, tex_set, tex_binding, &dim)) {
      *out = (struct hk_fs_copy_scalar){
         .src = HK_FS_COPY_SCALAR_TEX_DIM,
         .value = dim,
      };
      return true;
   }

   if (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_fneg) {
         if (!match_uniform_scalar(nir_scalar_chase_alu_src(s, 0), tex_set,
                                   tex_binding, ubos, out, depth - 1))
            return false;
         out->neg = !out->neg;
         return true;
      }
      if (op == nir_op_frcp) {
         if (!match_uniform_scalar(nir_scalar_chase_alu_src(s, 0), tex_set,
                                   tex_binding, ubos, out, depth - 1))
            return false;
         out->inv = !out->inv;
         return true;
      }
      if (op == nir_op_fdiv) {
         nir_scalar num = nir_scalar_chase_alu_src(s, 0);
         nir_scalar den = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(num) &&
             (nir_scalar_as_float(num) == 1.0f ||
              nir_scalar_as_float(num) == -1.0f)) {
            if (!match_uniform_scalar(den, tex_set, tex_binding, ubos, out,
                                      depth - 1))
               return false;
            out->inv = !out->inv;
            if (nir_scalar_as_float(num) == -1.0f)
               out->neg = !out->neg;
            return true;
         }
      }
   }

   return false;
}

static bool
match_scale_term(nir_scalar s, unsigned axis, bool pixel_center_integer,
                 uint16_t tex_set, uint16_t tex_binding,
                 struct ubo_tracker *ubos, struct hk_fs_copy_scalar *scale_out,
                 bool *origin_int_out)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_fmul) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      struct ubo_tracker saved = *ubos;
      if (match_pixel_base(a, axis, pixel_center_integer, origin_int_out) &&
          match_uniform_scalar(b, tex_set, tex_binding, ubos, scale_out, 6))
         return true;
      *ubos = saved;
      if (match_pixel_base(b, axis, pixel_center_integer, origin_int_out) &&
          match_uniform_scalar(a, tex_set, tex_binding, ubos, scale_out, 6))
         return true;
      *ubos = saved;
      return false;
   }

   if (op == nir_op_fdiv) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      struct ubo_tracker saved = *ubos;
      if (match_pixel_base(a, axis, pixel_center_integer, origin_int_out) &&
          match_uniform_scalar(b, tex_set, tex_binding, ubos, scale_out, 6)) {
         scale_out->inv = !scale_out->inv;
         return true;
      }
      *ubos = saved;
      return false;
   }

   return false;
}

static bool
match_affine_coord_axis(nir_scalar s, unsigned axis, bool pixel_center_integer,
                        uint16_t tex_set, uint16_t tex_binding,
                        struct ubo_tracker *ubos,
                        struct hk_fs_copy_scalar *scale_out,
                        struct hk_fs_copy_scalar *bias_out,
                        bool *origin_int_out)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   struct ubo_tracker saved = *ubos;

   if (op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      if (match_uniform_scalar(c, tex_set, tex_binding, ubos, bias_out, 6)) {
         struct ubo_tracker after_bias = *ubos;
         if (match_pixel_base(a, axis, pixel_center_integer, origin_int_out) &&
             match_uniform_scalar(b, tex_set, tex_binding, ubos, scale_out, 6))
            return true;
         *ubos = after_bias;
         if (match_pixel_base(b, axis, pixel_center_integer, origin_int_out) &&
             match_uniform_scalar(a, tex_set, tex_binding, ubos, scale_out, 6))
            return true;
      }
      *ubos = saved;
      return false;
   }

   if (op == nir_op_fadd || op == nir_op_fsub) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (match_scale_term(a, axis, pixel_center_integer, tex_set, tex_binding,
                           ubos, scale_out, origin_int_out) &&
          match_uniform_scalar(b, tex_set, tex_binding, ubos, bias_out, 6)) {
         if (op == nir_op_fsub)
            bias_out->neg = !bias_out->neg;
         return true;
      }
      *ubos = saved;
      if (op == nir_op_fadd &&
          match_scale_term(b, axis, pixel_center_integer, tex_set, tex_binding,
                           ubos, scale_out, origin_int_out) &&
          match_uniform_scalar(a, tex_set, tex_binding, ubos, bias_out, 6))
         return true;
      *ubos = saved;
      return false;
   }

   if (match_scale_term(s, axis, pixel_center_integer, tex_set, tex_binding,
                        ubos, scale_out, origin_int_out)) {
      *bias_out = (struct hk_fs_copy_scalar){
         .src = HK_FS_COPY_SCALAR_CONST,
         .value = fui(0.0f),
      };
      return true;
   }

   *ubos = saved;
   return false;
}

static bool
intrinsic_is_allowed_in_copy(const nir_intrinsic_instr *intr,
                             const nir_intrinsic_instr *color_store)
{
   if (intr == color_store)
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;
   case nir_intrinsic_load_deref: {
      nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
      if (!d)
         return false;
      return d->modes == nir_var_shader_in ||
             d->modes == nir_var_mem_ubo ||
             d->modes == nir_var_mem_push_const;
   }
   default:
      return false;
   }
}

struct hk_fs_copy_1to1
hk_fs_analyze_pixel_copy(const nir_shader *fs)
{
   struct hk_fs_copy_1to1 empty = {0};

   if (!fs || fs->info.stage != MESA_SHADER_FRAGMENT ||
       fs->info.internal ||
       fs->info.fs.uses_discard ||
       fs->info.fs.uses_sample_shading ||
       fs->info.fs.post_depth_coverage ||
       !fs->info.fs.origin_upper_left ||
       fs->info.fs.uses_fbfetch_output ||
       (fs->info.outputs_written &
        ~(BITFIELD64_BIT(FRAG_RESULT_DATA0) |
          BITFIELD64_BIT(FRAG_RESULT_COLOR))))
      return empty;

   const nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)fs);
   if (!impl || exec_list_length(&impl->body) != 1)
      return empty;

   const nir_cf_node *cf = exec_node_data(nir_cf_node,
                                          exec_list_get_head_const(&impl->body),
                                          node);
   if (cf->type != nir_cf_node_block)
      return empty;

   const nir_block *block = nir_cf_node_as_block(cf);
   const nir_tex_instr *sample_tex = NULL;
   const nir_intrinsic_instr *color_store = NULL;

   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_deref:
      case nir_instr_type_undef:
         break;

      case nir_instr_type_tex: {
         const nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op == nir_texop_txs)
            break;
         if (sample_tex)
            return empty;
         sample_tex = tex;
         break;
      }

      case nir_instr_type_intrinsic: {
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output ||
             intr->intrinsic == nir_intrinsic_store_deref) {
            if (color_store)
               return empty;
            color_store = intr;
         }
         break;
      }

      default:
         return empty;
      }
   }

   if (!sample_tex || !color_store)
      return empty;

   /* Re-validate every intrinsic (no discards, atomics, stores, barriers,
    * ray queries, derivatives, subgroup ops, etc.) and every extra txs. */
   if (sample_tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       sample_tex->is_array || sample_tex->is_shadow ||
       sample_tex->is_sparse || sample_tex->is_gather_implicit_lod ||
       (sample_tex->op != nir_texop_tex &&
        sample_tex->op != nir_texop_txl &&
        sample_tex->op != nir_texop_txf))
      return empty;

   int coord_idx = -1, lod_idx = -1, tex_deref_idx = -1, samp_deref_idx = -1;
   for (unsigned i = 0; i < sample_tex->num_srcs; ++i) {
      switch (sample_tex->src[i].src_type) {
      case nir_tex_src_coord:
         coord_idx = (int)i;
         break;
      case nir_tex_src_lod:
         lod_idx = (int)i;
         break;
      case nir_tex_src_texture_deref:
         tex_deref_idx = (int)i;
         break;
      case nir_tex_src_sampler_deref:
         samp_deref_idx = (int)i;
         break;
      default:
         return empty;
      }
   }

   if (coord_idx < 0 || tex_deref_idx < 0 || sample_tex->coord_components != 2)
      return empty;

   uint16_t tex_set = 0, tex_binding = 0;
   if (!extract_static_resource_deref(&sample_tex->src[tex_deref_idx].src,
                                      &tex_set, &tex_binding))
      return empty;

   uint16_t samp_set = 0, samp_binding = 0;
   if (sample_tex->op != nir_texop_txf) {
      if (samp_deref_idx >= 0) {
         if (!extract_static_resource_deref(
                &sample_tex->src[samp_deref_idx].src, &samp_set, &samp_binding))
            return empty;
      } else {
         /* Combined sampler variable without separate sampler_deref. */
         nir_deref_instr *d =
            nir_src_as_deref(sample_tex->src[tex_deref_idx].src);
         nir_variable *var = d ? nir_deref_instr_get_variable(d) : NULL;
         if (!var || !glsl_type_is_sampler(glsl_without_array(var->type)))
            return empty;
         samp_set = tex_set;
         samp_binding = tex_binding;
      }
   }

   if (sample_tex->op == nir_texop_txl) {
      if (lod_idx < 0)
         return empty;
      nir_scalar lod = nir_scalar_resolved(sample_tex->src[lod_idx].src.ssa, 0);
      if (!nir_scalar_is_const(lod) || lod.def->bit_size != 32 ||
          nir_scalar_as_float(lod) != 0.0f)
         return empty;
   } else if (sample_tex->op == nir_texop_txf) {
      if (lod_idx >= 0) {
         nir_scalar lod =
            nir_scalar_resolved(sample_tex->src[lod_idx].src.ssa, 0);
         if (!nir_scalar_is_const(lod) || nir_scalar_as_int(lod) != 0)
            return empty;
      }
   } else if (lod_idx >= 0) {
      return empty;
   }

   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_intrinsic) {
         if (!intrinsic_is_allowed_in_copy(nir_instr_as_intrinsic(instr),
                                           color_store))
            return empty;
      } else if (instr->type == nir_instr_type_tex &&
                 instr != &sample_tex->instr) {
         const nir_tex_instr *txs = nir_instr_as_tex(instr);
         if (txs->op != nir_texop_txs)
            return empty;
      }
   }

   /* Validate colour output target, type, and identity channel pass-through. */
   nir_def *store_val = NULL;
   unsigned write_mask = 0;
   enum hk_fs_copy_output_type out_type = HK_FS_COPY_OUT_FLOAT;

   if (color_store->intrinsic == nir_intrinsic_store_output) {
      const struct nir_io_semantics sem =
         nir_intrinsic_io_semantics(color_store);
      if ((sem.location != FRAG_RESULT_DATA0 &&
           sem.location != FRAG_RESULT_COLOR) ||
          sem.dual_source_blend_index != 0 ||
          nir_intrinsic_component(color_store) != 0 ||
          !nir_src_is_const(color_store->src[1]) ||
          nir_src_as_uint(color_store->src[1]) != 0)
         return empty;

      store_val = color_store->src[0].ssa;
      write_mask = nir_intrinsic_write_mask(color_store);
      const nir_alu_type src_type = nir_intrinsic_src_type(color_store);
      const nir_alu_type base = nir_alu_type_get_base_type(src_type);
      if (base == nir_type_float)
         out_type = HK_FS_COPY_OUT_FLOAT;
      else if (base == nir_type_uint)
         out_type = HK_FS_COPY_OUT_UINT;
      else if (base == nir_type_int)
         out_type = HK_FS_COPY_OUT_SINT;
      else
         return empty;
   } else {
      nir_deref_instr *d = nir_src_as_deref(color_store->src[0]);
      if (!d || d->modes != nir_var_shader_out ||
          d->deref_type != nir_deref_type_var || !d->var)
         return empty;
      const nir_variable *var = d->var;
      if ((var->data.location != FRAG_RESULT_DATA0 &&
           var->data.location != FRAG_RESULT_COLOR) ||
          var->data.index != 0 || var->data.location_frac != 0 ||
          var->data.fb_fetch_output || glsl_type_is_array(var->type))
         return empty;

      store_val = color_store->src[1].ssa;
      write_mask = nir_intrinsic_write_mask(color_store);
      const enum glsl_base_type bt = glsl_get_base_type(var->type);
      if (bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16)
         out_type = HK_FS_COPY_OUT_FLOAT;
      else if (bt == GLSL_TYPE_UINT || bt == GLSL_TYPE_UINT16)
         out_type = HK_FS_COPY_OUT_UINT;
      else if (bt == GLSL_TYPE_INT || bt == GLSL_TYPE_INT16)
         out_type = HK_FS_COPY_OUT_SINT;
      else
         return empty;
   }

   if (!store_val || !write_mask)
      return empty;

   const nir_alu_type tex_base =
      nir_alu_type_get_base_type(sample_tex->dest_type);
   if ((out_type == HK_FS_COPY_OUT_FLOAT && tex_base != nir_type_float) ||
       (out_type == HK_FS_COPY_OUT_UINT && tex_base != nir_type_uint) ||
       (out_type == HK_FS_COPY_OUT_SINT && tex_base != nir_type_int))
      return empty;

   /* Require bit sizes to match cleanly (no narrowing/widening truncation). */
   if (store_val->bit_size != sample_tex->def.bit_size ||
       (store_val->bit_size != 32 && store_val->bit_size != 16))
      return empty;

   /* Count longest consecutive prefix [0..k) where output channel c is written
    * verbatim from sample_tex.def[c]. Reject any non-identity swizzle within
    * the active prefix, and only allow constant padding on higher channels
    * (e.g. vec4(tex.xyz, 1.0) writing a 3-channel target). */
   unsigned identity_components = 0;
   for (unsigned c = 0; c < 4 && c < store_val->num_components; ++c) {
      if (!(write_mask & BITFIELD_BIT(c)))
         break;
      nir_scalar s = nir_scalar_resolved(store_val, c);
      if (s.def == &sample_tex->def && s.comp == c) {
         identity_components++;
      } else {
         /* Any remaining written channel must be a literal constant so we
          * never hide side computation or swizzled channels. */
         for (unsigned r = c; r < 4 && r < store_val->num_components; ++r) {
            if (!(write_mask & BITFIELD_BIT(r)))
               continue;
            if (!nir_scalar_is_const(nir_scalar_resolved(store_val, r)))
               return empty;
         }
         break;
      }
   }
   if (identity_components == 0)
      return empty;
   /* Reject gaps in write_mask before identity_components. */
   if ((write_mask & BITFIELD_MASK(identity_components)) !=
       BITFIELD_MASK(identity_components))
      return empty;

   struct hk_fs_copy_1to1 res = {
      .output_type = (uint8_t)out_type,
      .identity_components = (uint8_t)identity_components,
      .tex_set = tex_set,
      .tex_binding = tex_binding,
      .samp_set = samp_set,
      .samp_binding = samp_binding,
   };

   nir_def *coord = sample_tex->src[coord_idx].src.ssa;
   const bool pci = fs->info.fs.pixel_center_integer;

   if (sample_tex->op == nir_texop_txf) {
      if (!match_txf_coord_axis(nir_get_scalar(coord, 0), 0, pci) ||
          !match_txf_coord_axis(nir_get_scalar(coord, 1), 1, pci))
         return empty;
      res.kind = HK_FS_COPY_TXF;
      return res;
   }

   /* Affine UV sampling: float32 coord.xy. */
   if (coord->bit_size != 32)
      return empty;

   struct ubo_tracker ubos = {0};
   for (unsigned a = 0; a < 2; ++a) {
      bool origin_int = false;
      if (!match_affine_coord_axis(nir_get_scalar(coord, a), a, pci, tex_set,
                                   tex_binding, &ubos, &res.scale[a],
                                   &res.bias[a], &origin_int))
         return empty;
      if (origin_int)
         res.pixel_origin_int |= BITFIELD_BIT(a);
   }

   res.kind = HK_FS_COPY_AFFINE_UV;
   if (ubos.has_ubo) {
      res.ubo_set = ubos.set;
      res.ubo_binding = ubos.binding;
      res.ubo_min_offset = ubos.min_off;
      res.ubo_bytes = ubos.max_end - ubos.min_off;
   }
   return res;
}

static uint16_t
copy_push_binding_offset(const struct hk_descriptor_set_layout *layout,
                         unsigned binding, VkDescriptorType expected_a,
                         VkDescriptorType expected_b, uint32_t expected_stride,
                         bool *is_b_out)
{
   if (!layout ||
       !(layout->vk.flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) ||
       binding >= layout->binding_count)
      return 0;

   const struct hk_descriptor_set_binding_layout *b = &layout->binding[binding];
   if (b->array_size != 1 || b->flags || b->stride != expected_stride ||
       b->offset >= UINT16_MAX)
      return 0;

   if (b->type != expected_a && b->type != expected_b)
      return 0;

   if (is_b_out)
      *is_b_out = (b->type == expected_b);
   return (uint16_t)(b->offset + 1);
}

void
hk_fs_copy_populate_push_offsets(
   struct hk_fs_copy_1to1 *c, unsigned set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   uint32_t sampled_desc_stride)
{
   if (!c || c->kind == HK_FS_COPY_NONE)
      return;

   if (c->tex_set < set_layout_count && set_layouts[c->tex_set]) {
      const struct hk_descriptor_set_layout *l =
         vk_to_hk_descriptor_set_layout(set_layouts[c->tex_set]);
      bool combined = false;
      c->tex_push_off = copy_push_binding_offset(
         l, c->tex_binding, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampled_desc_stride,
         &combined);
      c->tex_push_combined = combined;
      c->tex_push_native_sampler_idx = l->native_sampler_indices;
   }

   if (c->kind == HK_FS_COPY_AFFINE_UV &&
       c->samp_set < set_layout_count && set_layouts[c->samp_set]) {
      const struct hk_descriptor_set_layout *l =
         vk_to_hk_descriptor_set_layout(set_layouts[c->samp_set]);
      c->samp_push_off = copy_push_binding_offset(
         l, c->samp_binding, VK_DESCRIPTOR_TYPE_SAMPLER,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampled_desc_stride, NULL);
      c->samp_push_native_sampler_idx = l->native_sampler_indices;
   }

   if (c->ubo_bytes > 0 &&
       c->ubo_set < set_layout_count && set_layouts[c->ubo_set]) {
      const struct hk_descriptor_set_layout *l =
         vk_to_hk_descriptor_set_layout(set_layouts[c->ubo_set]);
      c->ubo_push_off = copy_push_binding_offset(
         l, c->ubo_binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, sizeof(struct hk_buffer_address),
         NULL);
   }
}

static bool
eval_copy_scalar(struct hk_fs_copy_scalar s, uint32_t ubo_min_offset,
                 const uint8_t *ubo_data, uint32_t ubo_size,
                 uint32_t width, uint32_t height, float *val_out)
{
   float v = 0.0f;
   switch (s.src) {
   case HK_FS_COPY_SCALAR_CONST:
      v = uif(s.value);
      break;
   case HK_FS_COPY_SCALAR_UBO: {
      if (!ubo_data || s.value < ubo_min_offset)
         return false;
      const uint32_t rel = s.value - ubo_min_offset;
      if (rel > ubo_size || sizeof(uint32_t) > ubo_size - rel)
         return false;
      uint32_t bits;
      memcpy(&bits, ubo_data + rel, sizeof(bits));
      v = uif(bits);
      break;
   }
   case HK_FS_COPY_SCALAR_TEX_DIM:
      v = (float)(s.value == 0 ? width : height);
      break;
   default:
      /* PUSH scalars must be resolved to CONST at record time. */
      return false;
   }

   if (!isfinite(v))
      return false;
   if (s.inv) {
      if (v == 0.0f)
         return false;
      v = 1.0f / v;
   }
   if (s.neg)
      v = -v;
   if (!isfinite(v))
      return false;

   *val_out = v;
   return true;
}

bool
hk_fs_copy_eval_affine_1to1(const struct hk_fs_copy_scalar scale[2],
                            const struct hk_fs_copy_scalar bias[2],
                            uint8_t pixel_origin_int,
                            uint32_t ubo_min_offset,
                            const uint8_t *ubo_data, uint32_t ubo_size,
                            uint32_t width, uint32_t height)
{
   if (width == 0 || height == 0 ||
       width > HK_FS_COPY_MAX_DIM || height > HK_FS_COPY_MAX_DIM)
      return false;

   const uint32_t dims[2] = {width, height};
   for (unsigned a = 0; a < 2; ++a) {
      float sc = 0.0f, bi = 0.0f;
      if (!eval_copy_scalar(scale[a], ubo_min_offset, ubo_data, ubo_size,
                            width, height, &sc) ||
          !eval_copy_scalar(bias[a], ubo_min_offset, ubo_data, ubo_size,
                            width, height, &bi))
         return false;

      const double dim = (double)dims[a];
      const double base0 = (pixel_origin_int & BITFIELD_BIT(a)) ? 0.0 : 0.5;
      const double base1 = base0 + (double)(dims[a] - 1);

      /* Check endpoint texel-space error in float32 arithmetic as executed by
       * the GPU. Because base * sc + bi is monotonic-affine across [0, dim-1],
       * checking both endpoints bounds every interior pixel. Keeping error
       * strictly below 0.0005 texels (< 1/2048) guarantees zero bilinear
       * weight on neighbouring texels as well as exact nearest-texel identity. */
      const double u0 = (double)((float)base0 * sc + bi);
      const double u1 = (double)((float)base1 * sc + bi);
      const double err0 = fabs(u0 * dim - 0.5);
      const double err1 = fabs(u1 * dim - ((double)(dims[a] - 1) + 0.5));
      if (!(err0 < 0.0005 && err1 < 0.0005))
         return false;
   }

   return true;
}
