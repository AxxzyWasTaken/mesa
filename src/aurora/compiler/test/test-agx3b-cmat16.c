/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 *
 * AGX3B has the 8x8 matmad but no 16x16 GEMM. A 16x16 cooperative matrix
 * there is four 8x8 tiles in the 8x8 lane layout, tile (i, j) in elements
 * 2 i + 4 j and 2 i + 4 j + 1, so a 16x16x16 product must lower to eight
 * 2-component matmads, C(i, j) += A(i, k) B(k, j), with no lane exchange,
 * and compile to eight 8x8 matmads.
 */

#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct glsl_type *
cmat16(enum glsl_base_type elem, enum glsl_cmat_use use)
{
   const struct glsl_cmat_description desc = {
      .rows = 16,
      .cols = 16,
      .element_type = (uint16_t)elem,
      .scope = (uint8_t)SCOPE_SUBGROUP,
      .use = (uint8_t)use,
   };
   return glsl_cmat_type(&desc);
}

static nir_deref_instr *
global_ptr(nir_builder *b, nir_def *addr, unsigned offset,
           enum glsl_base_type type)
{
   return nir_build_deref_cast(b, nir_iadd_imm(b, addr, offset),
                               nir_var_mem_global, glsl_scalar_type(type),
                               glsl_base_type_bit_size(type) / 8);
}

/* D = A B + C from memory: A row-major, B column-major, C and D row-major,
 * then D transposed and converted to an A operand and stored again. */
static nir_shader *
build(enum glsl_base_type ta, enum glsl_base_type tb, enum glsl_base_type tc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b cmat16");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *da = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(ta, GLSL_CMAT_USE_A), "a"));
   nir_deref_instr *db = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(tb, GLSL_CMAT_USE_B), "b"));
   nir_deref_instr *dc = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl,
                                    cmat16(tc, GLSL_CMAT_USE_ACCUMULATOR), "c"));
   nir_deref_instr *dd = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl,
                                    cmat16(tc, GLSL_CMAT_USE_ACCUMULATOR), "d"));
   nir_deref_instr *dt = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(ta, GLSL_CMAT_USE_A), "t"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, 16);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, ta)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &global_ptr(&b, addr, 1024, tb)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 2048, tc)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, tc)->def, &dd->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_transpose(&b, &dt->def, &dd->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 8192, ta)->def, &dt->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   return b.shader;
}

/* The variable and component a product's operand component comes from */
static const char *
operand(nir_def *def, unsigned c, unsigned *comp)
{
   nir_scalar s = nir_scalar_resolved(def, c);
   *comp = s.comp;
   if (!nir_scalar_is_intrinsic(s) ||
       nir_scalar_intrinsic_op(s) != nir_intrinsic_load_deref)
      return NULL;
   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(nir_def_as_intrinsic(s.def)->src[0]));
   return var ? var->name : NULL;
}

/* Whether the products are the eight tile products, each C(i, j) summed over
 * k in order; where `trace`, follow each operand to its tile in A, B and C. */
static bool
check_products(nir_shader *nir, bool trace, unsigned bits, const char *name)
{
   unsigned count = 0;
   bool seen[2][2][2] = {{{false}}};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            /* The transpose after the products moves elements between
             * lanes; the loads and products before them must not. */
            if (count < 8 && (intr->intrinsic == nir_intrinsic_shuffle_xor ||
                              intr->intrinsic == nir_intrinsic_shuffle)) {
               fprintf(stderr, "%s: lanes exchanged before the products\n",
                       name);
               return false;
            }
            if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
               continue;
            count++;
            if (intr->def.num_components != 2 || intr->def.bit_size != bits) {
               fprintf(stderr, "%s: product of %u x %u bits\n", name,
                       intr->def.num_components, intr->def.bit_size);
               return false;
            }
            if (!trace)
               continue;
            unsigned a0, a1, b0, b1, c0, c1;
            const char *va = operand(intr->src[0].ssa, 0, &a0);
            const char *vb = operand(intr->src[1].ssa, 0, &b0);
            operand(intr->src[0].ssa, 1, &a1);
            operand(intr->src[1].ssa, 1, &b1);
            if (!va || strcmp(va, "a") || !vb || strcmp(vb, "b") ||
                a1 != a0 + 1 || b1 != b0 + 1 || (a0 & 1) || (b0 & 1)) {
               fprintf(stderr, "%s: operand not a whole A/B tile\n", name);
               return false;
            }
            unsigned i = (a0 >> 1) & 1, k = a0 >> 2, j = b0 >> 2;
            if (((b0 >> 1) & 1) != k) {
               fprintf(stderr, "%s: A column tile %u with B row tile %u\n",
                       name, k, (b0 >> 1) & 1);
               return false;
            }
            const char *vc = operand(intr->src[2].ssa, 0, &c0);
            operand(intr->src[2].ssa, 1, &c1);
            nir_scalar acc = nir_scalar_resolved(intr->src[2].ssa, 0);
            bool from_c = vc && !strcmp(vc, "c") && c0 == 2 * i + 4 * j &&
                          c1 == c0 + 1 && k == 0;
            bool chained = k == 1 && nir_scalar_is_intrinsic(acc) &&
                           nir_scalar_intrinsic_op(acc) ==
                              nir_intrinsic_cmat_muladd_agx &&
                           acc.comp == 0;
            if (chained) {
               nir_intrinsic_instr *prev = nir_def_as_intrinsic(acc.def);
               unsigned p0;
               operand(prev->src[0].ssa, 0, &p0);
               unsigned q0;
               operand(prev->src[1].ssa, 0, &q0);
               chained = p0 == 2 * i && q0 == 4 * j;
            }
            if (!from_c && !chained) {
               fprintf(stderr, "%s: C(%u, %u) k %u not accumulated in order\n",
                       name, i, j, k);
               return false;
            }
            seen[i][j][k] = true;
         }
      }
   }
   if (count != 8) {
      fprintf(stderr, "%s: %u products, expected 8\n", name, count);
      return false;
   }
   for (unsigned t = 0; t < 8; ++t) {
      if (trace && !seen[t & 1][(t >> 1) & 1][t >> 2]) {
         fprintf(stderr, "%s: tile product %u missing\n", name, t);
         return false;
      }
   }
   return true;
}

static unsigned
count_matmad8(const struct agx_shader_part *part, bool g18g,
              enum agx3_mnemonic expected_mn)
{
   const agx3_table *tbl = g18g ? &agx3d_table : &agx3b_table;
   unsigned matches = 0;
   uint64_t f[AGX3_MAX_FIELDS];
   const uint8_t *bin = (const uint8_t *)part->binary;
   for (unsigned off = 0; off + 2 <= part->info.binary_size;) {
      const signed len = g18g
         ? agx3d_instr_length(bin + off, part->info.binary_size - off, NULL)
         : agx3b_instr_length(bin + off, part->info.binary_size - off, NULL);
      if (len <= 0)
         break;
      int32_t form = agx3_decode(tbl, bin + off, (unsigned)len,
                                 expected_mn, f);
      if (form >= 0)
         matches++;
      off += (unsigned)len;
   }
   return matches;
}

static bool
run(enum glsl_base_type ta, enum glsl_base_type tb, enum glsl_base_type tc,
    bool trace, unsigned bits, const char *name)
{
   const enum agx3_mnemonic expected_mn =
      bits == 16 ? AGX3_MN_f16matmad8x8 : AGX3_MN_f32matmad8x8;
   bool all_ok = true;

   for (unsigned target = 0; target < 2; ++target) {
      const bool g18g = target == 1;
      nir_shader *nir = build(ta, tb, tc);
      bool ok = agx_nir_lower_cmat(nir, true, false, false, false);
      if (!ok)
         fprintf(stderr, "%s (%s): lowering did not run\n",
                 name, g18g ? "G18G" : "AGX3B");
      nir_validate_shader(nir, "after agx_nir_lower_cmat");
      ok = ok && check_products(nir, trace, bits, name);

      if (ok) {
         NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
                  nir_address_format_64bit_global);
         agx_preprocess_nir(nir);
         struct agx_shader_key key = {0};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         if (g18g)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         key.no_preamble = true;
         struct agx_shader_part part = {0};
         ok = agx_compile_shader_nir(nir, &key, &part) && part.binary;
         unsigned mm = ok ? count_matmad8(&part, g18g, expected_mn) : 0;
         if (mm != 8) {
            fprintf(stderr,
                    "%s (%s): %u 8x8 matmads in the binary, expected 8\n",
                    name, g18g ? "G18G" : "AGX3B", mm);
            ok = false;
         }
         free(part.binary);
      }
      printf("%s %s (%s)\n", ok ? "PASS" : "FAIL", name,
             g18g ? "G18G" : "AGX3B");
      ralloc_free(nir);
      all_ok &= ok;
   }
   return all_ok;
}

static const struct glsl_type *
cmat_type(unsigned rows, unsigned cols, enum glsl_base_type elem,
          mesa_scope scope, enum glsl_cmat_use use)
{
   const struct glsl_cmat_description desc = {
      .rows = rows,
      .cols = cols,
      .element_type = (uint16_t)elem,
      .scope = (uint8_t)scope,
      .use = (uint8_t)use,
   };
   return glsl_cmat_type(&desc);
}

/* OpCooperativeMatrixMulAddKHR has value semantics: a second product may
 * reuse the original C even when splitting the first product in K. */
static bool
check_split_muladd_preserves_c(unsigned k, bool alias)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "split muladd preserves C");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *a = nir_local_variable_create(b.impl,
      cmat_type(16, k, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_A), "a");
   nir_variable *v = nir_local_variable_create(b.impl,
      cmat_type(k, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP, GLSL_CMAT_USE_B), "b");
   nir_variable *c = nir_local_variable_create(b.impl,
      cmat16(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR), "c");
   nir_variable *d = alias ? c : nir_local_variable_create(b.impl,
      c->type, "d");
   nir_variable *e = alias ? NULL : nir_local_variable_create(b.impl,
      c->type, "e");
   nir_deref_instr *ad = nir_build_deref_var(&b, a);
   nir_deref_instr *vd = nir_build_deref_var(&b, v);
   nir_deref_instr *cd = nir_build_deref_var(&b, c);
   nir_deref_instr *dd = nir_build_deref_var(&b, d);
   nir_deref_instr *ed = alias ? NULL : nir_build_deref_var(&b, e);
   nir_cmat_construct(&b, &ad->def, nir_imm_float16(&b, 1.0));
   nir_cmat_construct(&b, &vd->def, nir_imm_float16(&b, 2.0));
   nir_cmat_construct(&b, &cd->def, nir_imm_float(&b, 7.0));
   nir_cmat_muladd(&b, &dd->def, &ad->def, &vd->def, &cd->def);
   if (!alias)
      nir_cmat_muladd(&b, &ed->def, &ad->def, &vd->def, &cd->def);

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, 16);
   nir_cmat_store(&b, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT)->def,
                  &cd->def, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   if (!alias) {
      nir_cmat_store(&b, &global_ptr(&b, addr, 1024, GLSL_TYPE_FLOAT)->def,
                     &dd->def, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      nir_cmat_store(&b, &global_ptr(&b, addr, 2048, GLSL_TYPE_FLOAT)->def,
                     &ed->def, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   }

   const struct nir_lower_coopmat_args args = {
      .m_gran = 16, .n_gran = 16, .k_gran = 16,
   };
   bool progress = nir_lower_cooperative_matrix_flexible_dimensions(b.shader,
                                                                    &args);
   nir_validate_shader(b.shader, "split muladd C liveness");
   bool ok = progress == (k > 16);
   unsigned products = 0, stores = 0;
   const unsigned splits = k / 16;
   nir_variable *partial = NULL;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
            unsigned tile = products % splits;
            nir_variable *out = products < splits ? d : e;
            nir_variable *dst = nir_intrinsic_get_var(intr, 0);
            nir_variable *src = nir_intrinsic_get_var(intr, 3);
            ok &= src == (tile == 0 ? c : partial);
            if (tile == splits - 1) {
               ok &= dst == out;
            } else if (tile == 0) {
               partial = dst;
               ok &= partial && (alias ||
                  (partial != c && partial != d && partial != e));
            } else {
               ok &= dst == partial;
            }
            products++;
         } else if (intr->intrinsic == nir_intrinsic_cmat_store) {
            nir_variable *src = nir_intrinsic_get_var(intr, 1);
            ok &= src == (stores == 0 ? c : stores == 1 ? d : e);
            stores++;
         }
      }
   }
   ok &= products == splits * (alias ? 1 : 2);
   ok &= stores == (alias ? 1 : 3);
   if (!ok)
      fprintf(stderr, "FAIL split muladd C liveness K=%u alias=%d\n", k, alias);
   ralloc_free(b.shader);
   return ok;
}

static nir_function *
make_add_combine_fn(nir_shader *nir, enum glsl_base_type elem)
{
   const struct glsl_type *st = glsl_scalar_type(elem);
   nir_function *fn = nir_function_create(nir, "combine_add");
   fn->num_params = 3;
   fn->params = ralloc_array(nir, nir_parameter, 3);
   fn->params[0] = (nir_parameter){
      .num_components = 1,
      .bit_size = 32,
      .is_return = true,
      .type = st,
   };
   fn->params[1] = (nir_parameter){
      .num_components = 1,
      .bit_size = glsl_base_type_bit_size(elem),
      .type = st,
   };
   fn->params[2] = fn->params[1];

   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *ret = nir_load_param(&b, 0);
   nir_def *a = nir_load_param(&b, 1);
   nir_def *bb = nir_load_param(&b, 2);
   nir_deref_instr *ret_d = nir_build_deref_cast(
      &b, ret, nir_var_function_temp, st, 0);
   if (elem == GLSL_TYPE_FLOAT_E4M3FN) {
      nir_def *sum = nir_fadd(&b, nir_e4m3fn2f(&b, a), nir_e4m3fn2f(&b, bb));
      nir_store_deref(&b, ret_d, nir_f2e4m3fn(&b, sum), 1);
   } else {
      nir_store_deref(&b, ret_d, nir_fadd(&b, a, bb), 1);
   }
   return fn;
}

/* Give all lanes the same eight E4M3 values (1..8 in units of 2^-9).
 * Each column combines two local elements and eight identical lane pairs.
 * The four distinct sums travel through one packed shuffle at each step.
 */
static bool
check_e4m3_columns(bool tiled)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "E4M3 column sum");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   const struct glsl_type *type =
      cmat16(GLSL_TYPE_FLOAT_E4M3FN, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, type, "src"));
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, type, "dst"));
   nir_cmat_construct(&b, &src->def, nir_imm_intN_t(&b, 1, 8));
   for (unsigned i = 1; i < 8; ++i)
      nir_cmat_insert(&b, &src->def, nir_imm_intN_t(&b, i + 1, 8), &src->def,
                      nir_imm_int(&b, i));

   nir_function *combine = make_add_combine_fn(b.shader, GLSL_TYPE_FLOAT_E4M3FN);
   nir_cmat_call_instr *red =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, combine, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&src->def);
   red->const_index[0] = NIR_CMAT_REDUCE_COLUMN;
   nir_builder_instr_insert(&b, &red->instr);
   nir_def *out[8];
   for (unsigned i = 0; i < 8; ++i)
      out[i] = nir_cmat_extract(&b, 8, &dst->def, nir_imm_int(&b, i));
   nir_intrinsic_instr *store = nir_store_shared(
      &b, nir_vec(&b, out, 8), nir_imm_int(&b, 0), .align_mul = 8);

   bool ok = agx_nir_lower_cmat_calls(b.shader, tiled);
   ok &= agx_nir_lower_cmat(b.shader, true, false, !tiled, false);
   nir_validate_shader(b.shader, "lowered E4M3 sum");

   /* All lanes agree, so each shuffle receives its own packed value. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_shuffle_xor)
            nir_def_replace(&intr->def, intr->src[0].ssa);
      }
   }
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_deref);
      NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);

   /* GEMM16 pairs indices differing in bit 2, tiled16 in bit 1.
    * In units of 1/32 the sums are 3,4,5,6 and 2,3,6,7 respectively.
    */
   static const uint8_t expected[2][8] = {
      {0x1c, 0x20, 0x22, 0x24, 0x1c, 0x20, 0x22, 0x24},
      {0x18, 0x1c, 0x18, 0x1c, 0x24, 0x26, 0x24, 0x26},
   };
   nir_const_value *value = nir_src_as_const_value(store->src[0]);
   ok &= value && store->src[0].ssa->bit_size == 8 &&
         store->src[0].ssa->num_components == 8;
   for (unsigned i = 0; ok && i < 8; ++i)
      ok &= value[i].u8 == expected[tiled][i];
   if (!ok)
      fprintf(stderr, "E4M3 column reduction failed (tiled=%d)\n", tiled);
   ralloc_free(b.shader);
   return ok;
}

static nir_function *
make_per_elem_fn(nir_shader *nir, enum glsl_base_type elem)
{
   const struct glsl_type *st = glsl_scalar_type(elem);
   nir_function *fn = nir_function_create(nir, "per_elem_scale");
   fn->num_params = 4;
   fn->params = ralloc_array(nir, nir_parameter, 4);
   fn->params[0] = (nir_parameter){
      .num_components = 1,
      .bit_size = 32,
      .is_return = true,
      .type = st,
   };
   fn->params[1] = (nir_parameter){
      .num_components = 1,
      .bit_size = 32,
      .type = glsl_uint_type(),
   };
   fn->params[2] = fn->params[1];
   fn->params[3] = (nir_parameter){
      .num_components = 1,
      .bit_size = glsl_base_type_bit_size(elem),
      .type = st,
   };

   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *ret = nir_load_param(&b, 0);
   nir_def *row = nir_load_param(&b, 1);
   nir_def *col = nir_load_param(&b, 2);
   nir_def *val = nir_load_param(&b, 3);
   nir_def *rc = nir_u2fN(&b, nir_iadd(&b, row, col), val->bit_size);
   nir_deref_instr *ret_d = nir_build_deref_cast(
      &b, ret, nir_var_function_temp, st, 0);
   nir_store_deref(&b, ret_d, nir_fadd(&b, val, rc), 1);
   return fn;
}

static bool
compile_g18g_cmat2(nir_shader *nir, const char *name,
                   enum agx3_mnemonic check_mn, unsigned min_mn_count)
{
   unsigned wg_sg_m = 1, wg_sg_n = 1;
   bool split = false, pairing = true;
   NIR_PASS(split, nir, agx_nir_lower_cmat_dimensions, &wg_sg_m, &wg_sg_n, &pairing, false, false);
   if (pairing) {
      fprintf(stderr, "%s: tiled16 flexible lowering must not enable pairing\n",
              name);
      return false;
   }
   if (split) {
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
   }
   NIR_PASS(_, nir, agx_nir_lower_cmat_tensor, pairing, wg_sg_m, wg_sg_n, true);
   NIR_PASS(_, nir, agx_nir_lower_cmat_calls, true);
   if (!agx_nir_cmat_supported(nir)) {
      fprintf(stderr, "%s: unsupported cooperative matrix left after cmat2 lowering\n",
              name);
      return false;
   }
   bool ok = agx_nir_lower_cmat(nir, true, false, false, false);
   nir_validate_shader(nir, "after tiled16 cmat2 lowering");
   if (!ok) {
      fprintf(stderr, "%s: agx_nir_lower_cmat did not run\n", name);
      return false;
   }

   NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   agx_preprocess_nir(nir);

   struct agx_shader_key key = {0};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   key.no_preamble = true;
   struct agx_shader_part part = {0};
   ok = agx_compile_shader_nir(nir, &key, &part) && part.binary;
   if (ok && min_mn_count > 0) {
      unsigned mm = count_matmad8(&part, true, check_mn);
      if (mm < min_mn_count) {
         fprintf(stderr, "%s: %u matmads in binary, expected >= %u\n",
                 name, mm, min_mn_count);
         ok = false;
      }
   }
   free(part.binary);
   printf("%s %s (G18G)\n", ok ? "PASS" : "FAIL", name);
   return ok;
}

static bool
run_cmat2_reduce_2x2(unsigned in_dim, unsigned out_dim, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_function *combine = make_add_combine_fn(b.shader, GLSL_TYPE_FLOAT16);
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(in_dim, in_dim, GLSL_TYPE_FLOAT16,
                               SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR),
             "src"));
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(out_dim, out_dim, GLSL_TYPE_FLOAT16,
                               SCOPE_SUBGROUP, GLSL_CMAT_USE_ACCUMULATOR),
             "dst"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 nir_imm_int(&b, in_dim),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   nir_cmat_call_instr *red =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, combine, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&src->def);
   red->const_index[0] = NIR_CMAT_REDUCE_2X2;
   nir_builder_instr_insert(&b, &red->instr);

   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT16)->def,
                  &dst->def, nir_imm_int(&b, out_dim),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   bool ok = compile_g18g_cmat2(b.shader, name, AGX3_MN_f32matmad8x8, 0);
   ralloc_free(b.shader);
   return ok;
}

static bool
run_cmat2_per_elem_and_row_reduce(void)
{
   const char *name = "cmat2 16x16 per_element + reduce_row";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_function *pe_fn = make_per_elem_fn(b.shader, GLSL_TYPE_FLOAT16);
   nir_function *combine = make_add_combine_fn(b.shader, GLSL_TYPE_FLOAT16);
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP,
                               GLSL_CMAT_USE_ACCUMULATOR),
             "src"));
   nir_deref_instr *mid = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP,
                               GLSL_CMAT_USE_ACCUMULATOR),
             "mid"));
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(16, 16, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP,
                               GLSL_CMAT_USE_ACCUMULATOR),
             "dst"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 nir_imm_int(&b, 16),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   nir_cmat_call_instr *pe =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_per_element_op,
                                 pe_fn, NULL);
   pe->params[0] = nir_src_for_ssa(&mid->def);
   pe->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   pe->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   pe->params[3] = nir_src_for_ssa(&src->def);
   nir_builder_instr_insert(&b, &pe->instr);

   nir_cmat_call_instr *red =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, combine, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&mid->def);
   red->const_index[0] = NIR_CMAT_REDUCE_ROW;
   nir_builder_instr_insert(&b, &red->instr);

   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT16)->def,
                  &dst->def, nir_imm_int(&b, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   bool ok = compile_g18g_cmat2(b.shader, name, AGX3_MN_f32matmad8x8, 0);
   ralloc_free(b.shader);
   return ok;
}

static bool
run_cmat2_workgroup_muladd(unsigned threads, unsigned n, unsigned k,
                           enum glsl_base_type a, enum glsl_base_type b_type,
                           const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *da = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(32, k, a, SCOPE_WORKGROUP,
                               GLSL_CMAT_USE_A),
             "a"));
   nir_deref_instr *db = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(k, n, b_type, SCOPE_WORKGROUP,
                               GLSL_CMAT_USE_B),
             "b"));
   nir_deref_instr *dc = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(32, n, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP,
                               GLSL_CMAT_USE_ACCUMULATOR),
             "c"));
   nir_deref_instr *dd = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(32, n, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP,
                               GLSL_CMAT_USE_ACCUMULATOR),
             "d"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, n);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, a)->def,
                 nir_imm_int(&b, k), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &global_ptr(&b, addr, 4096, b_type)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 8192, GLSL_TYPE_FLOAT)->def,
                 stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 16384, GLSL_TYPE_FLOAT)->def,
                  &dd->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   /* Each subgroup computes its share of the product in 8x8x8 tiles. */
   unsigned count = (32 / 8) * (n / 8) * (k / 8) / (threads / 32);
   bool ok = compile_g18g_cmat2(b.shader, name, AGX3_MN_f32matmad8x8, count);
   ralloc_free(b.shader);
   return ok;
}

static unsigned
count_agx3c_mn(const struct agx_shader_part *part,
               enum agx3_mnemonic expected_mn)
{
   unsigned matches = 0;
   uint64_t f[AGX3_MAX_FIELDS];
   const uint8_t *bin = (const uint8_t *)part->binary;
   for (unsigned off = 0; off + 2 <= part->info.binary_size;) {
      const signed len =
         agx3c_instr_length(bin + off, part->info.binary_size - off, NULL);
      if (len <= 0)
         break;
      if (agx3_decode(&agx3c_table, bin + off, (unsigned)len, expected_mn, f) >=
          0)
         matches++;
      off += (unsigned)len;
   }
   return matches;
}

static bool
run_m5_workgroup_gemm16(unsigned threads, unsigned m, unsigned n, unsigned k,
                        unsigned want_sg_m, unsigned want_sg_n,
                        enum glsl_base_type a_type, enum glsl_base_type b_type,
                        enum glsl_base_type c_type, nir_cmat_signed signed_mask,
                        bool saturate, enum agx3_mnemonic expected_mn,
                        bool expect_supported, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *da = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(m, k, a_type, SCOPE_WORKGROUP, GLSL_CMAT_USE_A),
             "a"));
   nir_deref_instr *db = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(k, n, b_type, SCOPE_WORKGROUP, GLSL_CMAT_USE_B),
             "b"));
   nir_deref_instr *dc = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl,
             cmat_type(m, n, c_type, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR),
             "c"));
   nir_deref_instr *dd = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl,
             cmat_type(m, n, c_type, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR),
             "d"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, n);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, a_type)->def,
                 nir_imm_int(&b, k),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &global_ptr(&b, addr, 4096, b_type)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 8192, c_type)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def,
                   .saturate = saturate, .cmat_signed_mask = signed_mask);
   nir_cmat_store(&b, &global_ptr(&b, addr, 16384, c_type)->def, &dd->def,
                  stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   unsigned wg_sg_m = 1, wg_sg_n = 1;
   bool pairing = false;
   bool split = agx_nir_lower_cmat_dimensions(b.shader, &wg_sg_m, &wg_sg_n,
                                              &pairing, true, false);
   if (split) {
      NIR_PASS(_, b.shader, nir_opt_deref);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
   }
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_tensor, pairing, wg_sg_m, wg_sg_n,
            false);
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_calls, false);
   bool supported = agx_nir_cmat_supported(b.shader);
   if (supported != expect_supported) {
      fprintf(stderr, "%s: supported=%d expected %d (grid %ux%u)\n", name,
              supported, expect_supported, wg_sg_m, wg_sg_n);
      ralloc_free(b.shader);
      return false;
   }
   if (!expect_supported) {
      printf("PASS %s (M5 rejected)\n", name);
      ralloc_free(b.shader);
      return true;
   }

   bool ok = wg_sg_m == want_sg_m && wg_sg_n == want_sg_n;
   if (!ok) {
      fprintf(stderr, "%s: grid %ux%u expected %ux%u\n", name, wg_sg_m, wg_sg_n,
              want_sg_m, want_sg_n);
      ralloc_free(b.shader);
      return false;
   }

   ok = agx_nir_lower_cmat(b.shader, true, false, true, false);
   nir_validate_shader(b.shader, "after M5 workgroup gemm16 lowering");
   if (ok) {
      NIR_PASS(_, b.shader, nir_lower_compute_system_values, NULL);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {0};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17G);
      key.no_preamble = true;
      struct agx_shader_part part = {0};
      ok = agx_compile_shader_nir(b.shader, &key, &part) && part.binary;
      if (ok) {
         unsigned want = (m / 16) * (n / 16) * (k / 16) / (threads / 32);
         unsigned got = count_agx3c_mn(&part, expected_mn);
         unsigned fallback8 = count_agx3c_mn(&part, AGX3_MN_f32matmad8x8);
         if (got != want || fallback8 != 0) {
            fprintf(stderr, "%s: got %u GEMM16 (want %u), %u matmad8\n", name,
                    got, want, fallback8);
            ok = false;
         }
      }
      free(part.binary);
   }
   printf("%s %s (G17G)\n", ok ? "PASS" : "FAIL", name);
   ralloc_free(b.shader);
   return ok;
}

/* dxil-spirv walks a matrix's elements in a loop to cooperativeMatrixLength:
 * once the length is folded the loop has a known trip count (8 elements of a
 * 16x16 matrix per lane) and unrolls before the matrices are lowered. */
static bool
run_length_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b cmat16 length loop");
   b.shader->info.cs.has_cooperative_matrix = true;
   const struct glsl_type *t = cmat16(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *m =
      nir_build_deref_var(&b, nir_local_variable_create(b.impl, t, "m"));
   nir_cmat_construct(&b, &m->def, nir_imm_float(&b, 1.0f));
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_def *addr = nir_load_global_invocation_id(&b, 64);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_def *len = nir_cmat_length(&b, .cmat_desc = *glsl_get_cmat_description(t));
      nir_break_if(&b, nir_uge(&b, i, len));
      nir_def *e = nir_cmat_extract(&b, 32, &m->def, i);
      nir_store_global(&b, e, nir_iadd(&b, nir_channel(&b, addr, 0),
                                       nir_u2u64(&b, nir_imul_imm(&b, i, 4))));
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);

   bool ok = agx_nir_fold_cmat_length(b.shader);
   nir_validate_shader(b.shader, "after agx_nir_fold_cmat_length");
   /* As hk_preprocess_nir_internal() unrolls */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_dce);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_loop_unroll);
   } while (progress);
   unsigned loops = 0, extracts = 0;
   nir_foreach_block(block, b.impl) {
      if (nir_block_get_following_loop(block))
         loops++;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_cmat_extract)
            extracts++;
      }
   }
   ok = ok && loops == 0 && extracts == 8;
   if (!ok)
      nir_print_shader(b.shader, stderr);
   printf("%s length loop (%u loops, %u extracts)\n", ok ? "PASS" : "FAIL", loops,
          extracts);
   ralloc_free(b.shader);
   return ok;
}

/* Verify the actual shared allocation, including a full application payload,
 * and that each exchange has two workgroup barriers per strip.
 */
static bool
check_exchange(unsigned wg, unsigned rows, unsigned cols,
               enum glsl_base_type input, enum glsl_base_type output,
               enum glsl_cmat_use use, bool transpose, unsigned expected_bytes,
               unsigned expected_strips)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "workgroup exchange");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = wg;
   const struct glsl_type *payload = glsl_array_type(glsl_uint_type(), 6144, 4);
   if (wg == 256) {
      struct glsl_struct_field field = {.type = payload, .name = "data", .offset = 0};
      payload = glsl_interface_type(&field, 1, GLSL_INTERFACE_PACKING_STD430,
                                    false, "block");
      b.shader->info.shared_memory_explicit_layout = true;
   }
   nir_variable_create(b.shader, nir_var_mem_shared, payload, "payload");
   const struct glsl_type *src_t = cmat_type(
      rows, cols, input, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   const struct glsl_type *dst_t = cmat_type(
      transpose ? cols : rows, transpose ? rows : cols,
      output, SCOPE_WORKGROUP, use);
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, src_t, "src"));
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, dst_t, "dst"));
   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 0, input)->def,
                 nir_imm_int(&b, cols), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   if (transpose)
      nir_cmat_transpose(&b, &dst->def, &src->def);
   else
      nir_cmat_convert(&b, &dst->def, &src->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 262144, output)->def,
                  &dst->def, nir_imm_int(&b, transpose ? rows : cols),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   unsigned m, n;
   bool pairing;
   bool ok = agx_nir_lower_cmat_dimensions(b.shader, &m, &n, &pairing, false, false);
   nir_validate_shader(b.shader, "after splitting workgroup exchange");
   nir_lower_vars_to_explicit_types(b.shader, nir_var_mem_shared,
                                    glsl_get_natural_size_align_bytes);
   unsigned bytes = b.shader->info.shared_size, barriers = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier) {
            ok &= nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP;
            barriers++;
         }
      }
   }
   ok &= m * n == wg / 32 && bytes == 24576 + expected_bytes &&
         barriers == 2 * expected_strips;
   if (!ok)
      fprintf(stderr, "%u threads %ux%u use=%u transpose=%d grid=%ux%u "
              "scratch=%u total=%u barriers=%u\n",
              wg, rows, cols, use, transpose, m, n, bytes - 24576, bytes, barriers);
   ralloc_free(b.shader);
   return ok;
}

/* A 16-row A matrix forces a 2x16 grid at 1024 threads, where a row
 * reduction of a 256x128 FP32 accumulator needs 16 KiB even in its compact
 * layout. Reductions are not done in strips, so that shader must be refused
 * rather than given a truncated scratch. At 256 threads it fits exactly.
 */
static bool
check_reduce_scratch(unsigned wg, unsigned expected_bytes, bool expect_lowered)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "workgroup row reduction");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = wg;
   nir_function *combine = make_add_combine_fn(b.shader, GLSL_TYPE_FLOAT);
   const struct glsl_type *acc_t = cmat_type(
      256, 128, GLSL_TYPE_FLOAT, SCOPE_WORKGROUP, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *a = nir_build_deref_var(
      &b, nir_local_variable_create(
             b.impl, cmat_type(16, 16, GLSL_TYPE_FLOAT16, SCOPE_WORKGROUP,
                               GLSL_CMAT_USE_A), "a"));
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, acc_t, "src"));
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, acc_t, "dst"));
   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &a->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT)->def,
                 nir_imm_int(&b, 128), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_call_instr *red =
      nir_cmat_call_instr_create(b.shader, nir_cmat_call_op_reduce, combine, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&src->def);
   red->const_index[0] = NIR_CMAT_REDUCE_ROW;
   nir_builder_instr_insert(&b, &red->instr);
   nir_cmat_store(&b, &global_ptr(&b, addr, 262144, GLSL_TYPE_FLOAT)->def,
                  &dst->def, nir_imm_int(&b, 128),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, &global_ptr(&b, addr, 524288, GLSL_TYPE_FLOAT16)->def,
                  &a->def, nir_imm_int(&b, 16),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   unsigned m, n;
   bool pairing;
   agx_nir_lower_cmat_dimensions(b.shader, &m, &n, &pairing, false, false);
   nir_validate_shader(b.shader, "after lowering workgroup row reduction");
   nir_lower_vars_to_explicit_types(b.shader, nir_var_mem_shared,
                                    glsl_get_natural_size_align_bytes);
   bool workgroup_left = false;
   nir_foreach_function_temp_variable(var, b.impl) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if (glsl_type_is_cmat(type) &&
          glsl_get_cmat_description(type)->scope == SCOPE_WORKGROUP)
         workgroup_left = true;
   }
   unsigned bytes = b.shader->info.shared_size;
   bool ok = bytes == expected_bytes && workgroup_left == !expect_lowered;
   if (!ok)
      fprintf(stderr, "row reduction at %u threads: grid=%ux%u scratch=%u "
              "workgroup matrices left=%d\n", wg, m, n, bytes, workgroup_left);
   ralloc_free(b.shader);
   return ok;
}

static bool
check_workgroup_scratch(void)
{
   bool ok = true;
   for (unsigned wg = 128; wg <= 256; wg *= 2) {
      ok &= check_exchange(wg, 32, 32, GLSL_TYPE_FLOAT, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, true, 2048, 1);
      ok &= check_exchange(wg, 64, 64, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, false, 8192, 1);
      ok &= check_exchange(wg, 96, 96, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, true, 8192, 3);
      ok &= check_exchange(wg, 96, 64, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, false, 8192, 2);
      ok &= check_exchange(wg, 128, 64, GLSL_TYPE_FLOAT, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, true, 8192, 2);
      ok &= check_exchange(wg, 256, 256, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, true, 8192, 16);
   }
   /* Above the advertised limit every subgroup holds one native tile, so
    * flexible lowering has nothing to split. The exchange must still be
    * cut into strips that fit the bounded scratch.
    */
   ok &= check_exchange(512, 64, 64, GLSL_TYPE_FLOAT, GLSL_TYPE_FLOAT,
                        GLSL_CMAT_USE_B, true, 8192, 2);
   ok &= check_exchange(1024, 128, 64, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16,
                        GLSL_CMAT_USE_B, true, 8192, 2);
   ok &= check_reduce_scratch(256, 8192, true);
   ok &= check_reduce_scratch(1024, 0, false);
   return ok;
}

/* Simulate identical inputs on all lanes. Give successive global loads
 * different values, so skipping or duplicating a piece changes the sum.
 * Each shuffle then reads the same value as its local operand.
 */
static bool
check_partial_sum(nir_builder *b, bool whole, unsigned elements)
{
   unsigned loaded = 0, expected = 0, adds = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd) {
               if (nir_alu_instr_no_reassoc(alu) != whole)
                  return false;
               adds++;
            }
         }
         if (!whole || instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_shuffle_xor) {
            nir_def_replace(&intr->def, intr->src[0].ssa);
         } else if (intr->intrinsic == nir_intrinsic_load_deref &&
                    nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_global)) {
            unsigned n = intr->def.num_components;
            unsigned value = 1 + loaded;
            expected += value * n * 32;
            loaded += n;
            b->cursor = nir_before_instr(instr);
            nir_def *v = nir_imm_float16(b, value);
            nir_def_replace(&intr->def, nir_replicate(b, v, n));
         }
      }
   }
   if (!adds)
      return false;
   if (!whole)
      return true;
   if (loaded != 16 * 48 / 32)
      return false;

   while (nir_opt_constant_folding(b->shader))
      ;
   unsigned written = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref ||
             !nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_global))
            continue;
         nir_const_value *value = nir_src_as_const_value(intr->src[1]);
         if (!value || intr->src[1].ssa->bit_size != 16)
            return false;
         u_foreach_bit(i, nir_intrinsic_write_mask(intr)) {
            if (nir_const_value_as_float(value[i], 16) != expected)
               return false;
            written++;
         }
      }
   }
   return written == elements;
}

static bool
check_rectangular_reduction(unsigned rows, unsigned cols, nir_cmat_reduce flags,
                            bool resize, bool tiled)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rectangular FP16 sum");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   const struct glsl_type *type =
      cmat_type(rows, cols, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP,
                GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *src = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, type, "src"));
   unsigned out_cols = resize ? 16 : cols;
   unsigned out_rows = resize ? 16 : rows;
   const struct glsl_type *out_type =
      cmat_type(out_rows, out_cols, GLSL_TYPE_FLOAT16, SCOPE_SUBGROUP,
                GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *dst = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, out_type, "dst"));
   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_cmat_load(&b, &src->def, &global_ptr(&b, addr, 0, GLSL_TYPE_FLOAT16)->def,
                 nir_imm_int(&b, cols),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   const nir_cmat_reduce all = NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN;
   nir_function *add = make_add_combine_fn(b.shader, GLSL_TYPE_FLOAT16);
   if (flags != all) {
      /* A dead whole sum shares the live row/column sum's function. Its
       * ordering constraint must disappear with the overwritten result.
       */
      nir_cmat_call_instr *dead = nir_cmat_call_instr_create(
         b.shader, nir_cmat_call_op_reduce, add, NULL);
      dead->params[0] = nir_src_for_ssa(&dst->def);
      dead->params[1] = nir_src_for_ssa(&src->def);
      dead->const_index[0] = all;
      nir_builder_instr_insert(&b, &dead->instr);
   }
   nir_cmat_call_instr *red = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_reduce, add, NULL);
   red->params[0] = nir_src_for_ssa(&dst->def);
   red->params[1] = nir_src_for_ssa(&src->def);
   red->const_index[0] = flags;
   nir_builder_instr_insert(&b, &red->instr);
   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, GLSL_TYPE_FLOAT16)->def,
                  &dst->def, nir_imm_int(&b, out_cols),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);

   bool pairing;
   bool ok = agx_nir_lower_cmat_flexible(b.shader, &pairing, !tiled, false);
   ok &= agx_nir_lower_cmat_calls(b.shader, tiled);
   nir_validate_shader(b.shader, "rectangular FP16 sum");
   NIR_PASS(_, b.shader, nir_opt_deref);
   NIR_PASS(_, b.shader, nir_opt_dce);
   NIR_PASS(_, b.shader, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
   ok &= agx_nir_lower_cmat(b.shader, true, false, !tiled, false);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_deref);
      NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_dce);
      NIR_PASS(progress, b.shader, nir_opt_cse);
   } while (progress);
   ok &= check_partial_sum(&b, flags == all, out_rows * out_cols / 32);
   nir_validate_shader(b.shader, "folded FP16 sum");
   if (!ok)
      fprintf(stderr, "%ux%u -> %ux%u reduction=%u tiled=%d failed\n",
              rows, cols, out_rows, out_cols, flags, tiled);
   ralloc_free(b.shader);
   return ok;
}

static bool
check_workgroup_grid(unsigned threads, enum glsl_cmat_use use,
                     unsigned want_m, unsigned want_n)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "workgroup tile distribution");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = threads;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   const struct glsl_type *type =
      cmat_type(256, 64, GLSL_TYPE_FLOAT16, SCOPE_WORKGROUP, use);
   nir_variable *v = nir_local_variable_create(b.impl, type, "matrix");
   /* As in space-to-depth, an unused 32x32 declaration would limit B
    * to two subgroup columns with 16x16 tiles.
    */
   nir_variable_create(b.shader, nir_var_shader_temp,
                       cmat_type(32, 32, GLSL_TYPE_FLOAT16, SCOPE_WORKGROUP, use),
                       "unused");
   unsigned m = 0, n = 0;
   bool pairing;
   bool ok = agx_nir_lower_cmat_dimensions(b.shader, &m, &n, &pairing, false, false);
   /* Flexible splitting creates separate tile variables. The original
    * variable still records the subgroup dimensions before dead-code cleanup.
    */
   const struct glsl_cmat_description *d = glsl_get_cmat_description(v->type);
   ok &= m == want_m && n == want_n && d->scope == SCOPE_SUBGROUP &&
         d->rows == (use == GLSL_CMAT_USE_B ? 256 : 256 / want_m) &&
         d->cols == (use == GLSL_CMAT_USE_A ? 64 : 64 / want_n);
   if (!ok)
      fprintf(stderr, "use %u, %u threads: got %ux%u grid and %ux%u tile\n",
              use, threads, m, n, d->rows, d->cols);
   ralloc_free(b.shader);
   return ok;
}

/* 64-bit-indexed SSBO derefs carry 64-bit byte offsets and must not cap tensor
 * element indices at 2^32 bytes (0x3ffffffc / 0x3fffffff for 4-byte elements),
 * whereas 32-bit SSBO derefs must still cap to avoid 32-bit offset wrap.
 */
static bool
check_tensor_ssbo_index_cap(unsigned ptr_bits, unsigned dim)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat tensor ssbo cap");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shader_64bit_indexing = ptr_bits == 64;

   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "blockSize",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "layoutDim",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_STRIDE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "stride",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_OFFSET] = {
         .type = glsl_vector_type(GLSL_TYPE_INT, dim),
         .name = "offset",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_SPAN] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "span",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = {
         .type = &glsl_type_builtin_uint,
         .name = "clampValue",
         .location = -1,
         .offset = -1,
      },
   };
   const struct glsl_type *layout_type =
      glsl_struct_type(fields, 6, "tensor_layout", false);
   nir_deref_instr *layout = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, layout_type, "layout"));

   nir_def *ones = nir_imm_ivec4(&b, 1, 1, 1, 1);
   nir_def *dims = nir_imm_ivec4(&b, 65536, 16, 1, 1);
   nir_def *strides = nir_imm_ivec4(&b, 16, 1, 1, 1);
   nir_def *offsets = nir_imm_ivec4(&b, 0x3ffffff0 / 16, 0, 0, 0);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE),
                   nir_trim_vector(&b, ones, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_STRIDE),
                   nir_trim_vector(&b, strides, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_OFFSET),
                   nir_trim_vector(&b, offsets, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_SPAN),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE),
                   nir_imm_int(&b, 0), 1);

   nir_def *desc_idx = nir_load_vulkan_descriptor(
      &b, 1, ptr_bits, nir_imm_int(&b, 0),
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo = nir_build_deref_cast(
      &b, desc_idx, nir_var_mem_ssbo, glsl_float_type(), 4);

   const struct glsl_type *mtype =
      cmat16(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *mat = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, mtype, "mat"));
   nir_deref_instr *clip = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, glsl_uvec_type(2), "clip"));
   nir_store_deref(&b, clip, nir_imm_ivec2(&b, 0, 0), 0x3);

   nir_cmat_call_instr *call = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_load, NULL, NULL);
   call->params[0] = nir_src_for_ssa(&mat->def);
   call->params[1] = nir_src_for_ssa(&ssbo->def);
   call->params[2] = nir_src_for_ssa(&layout->def);
   call->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   call->params[4] = nir_src_for_ssa(&clip->def);
   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };
   nir_cmat_call_set_tensor_load_info(call, tl);
   nir_cmat_call_set_cmat_desc(call, *glsl_get_cmat_description(mtype));
   nir_builder_instr_insert(&b, &call->instr);

   nir_def *val = nir_cmat_extract(&b, 32, &mat->def, nir_imm_int(&b, 0));
   nir_store_deref(&b, ssbo, val, 1);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_tensor, false, 1, 1, false);
   nir_validate_shader(b.shader, "after tensor ssbo lowering");
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);

   bool saw_cap = false;
   bool saw_ssbo_ptr_as_array = false;
   bool bad_ptr_bits = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_umin) {
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_src_is_const(alu->src[s].src)) {
                     uint32_t c = nir_src_as_uint(alu->src[s].src);
                     if (c == 0x3ffffffcu || c == 0x3ffffffdu ||
                         c == 0x3ffffffeu || c == 0x3fffffffu)
                        saw_cap = true;
                  }
               }
            }
         } else if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_ptr_as_array &&
                nir_deref_mode_is(d, nir_var_mem_ssbo)) {
               saw_ssbo_ptr_as_array = true;
               if (d->def.bit_size != ptr_bits ||
                   d->arr.index.ssa->bit_size != ptr_bits)
                  bad_ptr_bits = true;
            }
         }
      }
   }

   bool ok = saw_ssbo_ptr_as_array && !bad_ptr_bits &&
             (ptr_bits == 64 ? !saw_cap : saw_cap);
   if (!ok) {
      fprintf(stderr,
              "tensor ssbo %u-bit dim=%u: saw_ptr=%u bad_bits=%u saw_cap=%u\n",
              ptr_bits, dim, saw_ssbo_ptr_as_array, bad_ptr_bits, saw_cap);
   }
   ralloc_free(b.shader);
   return ok;
}

/* DecodeFunc block stride must come from cmat_decode_stride (the pointee size
 * of parameter 0) rather than the first deref_cast inside the decode body,
 * falling back to the body cast only when cmat_decode_stride is 0.
 */
static bool
check_tensor_decode_stride(unsigned dim, uint32_t explicit_stride,
                           unsigned expected_stride)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat tensor decode stride");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   /* Build a DecodeFunc whose body casts load_param(1) to an 18-byte struct
    * (simulating a multi-format switch whose first arm has an 18-byte block),
    * while cmat_decode_stride may specify a larger pointee size (e.g. 34).
    */
   const struct glsl_type *small_arr = glsl_array_type(glsl_uint8_t_type(), 18, 1);
   struct glsl_struct_field small_field = {
      .type = small_arr,
      .name = "data",
      .location = -1,
      .offset = 0,
   };
   const struct glsl_type *small_block =
      glsl_interface_type(&small_field, 1, 0, false, "small_block");

   nir_function *decode_fn = nir_function_create(b.shader, "decode");
   decode_fn->cmat_call = true;
   decode_fn->cmat_decode_stride = explicit_stride;
   decode_fn->num_params = 2 + 2 * dim;
   decode_fn->params = rzalloc_array(b.shader, nir_parameter, decode_fn->num_params);
   decode_fn->params[0] = (nir_parameter) {
      .num_components = 1,
      .bit_size = 32,
      .is_return = true,
      .type = glsl_float_type(),
   };
   decode_fn->params[1] = (nir_parameter) {
      .num_components = 1,
      .bit_size = 64,
      .type = glsl_uint64_t_type(),
   };
   for (unsigned i = 0; i < 2 * dim; ++i) {
      decode_fn->params[2 + i] = (nir_parameter) {
         .num_components = 1,
         .bit_size = 32,
         .type = glsl_uint_type(),
      };
   }

   nir_function_impl *df_impl = nir_function_impl_create(decode_fn);
   nir_builder db = nir_builder_at(nir_before_impl(df_impl));
   nir_def *ret_ptr = nir_load_param(&db, 0);
   nir_def *buf_ptr = nir_load_param(&db, 1);
   nir_deref_instr *ret_deref =
      nir_build_deref_cast(&db, ret_ptr, nir_var_function_temp, glsl_float_type(), 0);
   nir_deref_instr *blk_deref =
      nir_build_deref_cast(&db, buf_ptr, nir_var_mem_global, small_block, 0);
   nir_deref_instr *arr_deref = nir_build_deref_struct(&db, blk_deref, 0);
   nir_deref_instr *elem_deref =
      nir_build_deref_array_imm(&db, arr_deref, 0);
   nir_def *byte_val = nir_load_deref(&db, elem_deref);
   nir_store_deref(&db, ret_deref, nir_u2f32(&db, byte_val), 1);

   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "blockSize",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "layoutDim",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_STRIDE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "stride",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_OFFSET] = {
         .type = glsl_vector_type(GLSL_TYPE_INT, dim),
         .name = "offset",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_SPAN] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "span",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = {
         .type = &glsl_type_builtin_uint,
         .name = "clampValue",
         .location = -1,
         .offset = -1,
      },
   };
   const struct glsl_type *layout_type =
      glsl_struct_type(fields, 6, "tensor_layout", false);
   nir_deref_instr *layout = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, layout_type, "layout"));

   nir_def *block_sizes = nir_imm_ivec4(&b, 1, 32, 1, 1);
   nir_def *dims = nir_imm_ivec4(&b, 64, 64, 1, 1);
   nir_def *strides = nir_imm_ivec4(&b, 2, 1, 1, 1);
   nir_def *zeros = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE),
                   nir_trim_vector(&b, block_sizes, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_STRIDE),
                   nir_trim_vector(&b, strides, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_OFFSET),
                   nir_trim_vector(&b, zeros, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_SPAN),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE),
                   nir_imm_int(&b, 0), 1);

   nir_def *base_addr = nir_imm_int64(&b, 0x10000);
   nir_deref_instr *ptr = nir_build_deref_cast(
      &b, base_addr, nir_var_mem_global, glsl_uint8_t_type(), 1);

   const struct glsl_type *mtype =
      cmat16(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *mat = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, mtype, "mat"));
   nir_deref_instr *clip = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, glsl_uvec_type(2), "clip"));
   nir_store_deref(&b, clip, nir_imm_ivec2(&b, 0, 0), 0x3);

   nir_cmat_call_instr *call = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_load, decode_fn, NULL);
   call->params[0] = nir_src_for_ssa(&mat->def);
   call->params[1] = nir_src_for_ssa(&ptr->def);
   call->params[2] = nir_src_for_ssa(&layout->def);
   call->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   call->params[4] = nir_src_for_ssa(&clip->def);
   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = NIR_TENSOR_CLAMP_UNDEFINED,
   };
   nir_cmat_call_set_tensor_load_info(call, tl);
   nir_cmat_call_set_cmat_desc(call, *glsl_get_cmat_description(mtype));
   nir_builder_instr_insert(&b, &call->instr);

   nir_def *val = nir_cmat_extract(&b, 32, &mat->def, nir_imm_int(&b, 0));
   nir_deref_instr *out = nir_build_deref_cast(
      &b, nir_imm_int64(&b, 0x20000), nir_var_mem_global, glsl_float_type(), 4);
   nir_store_deref(&b, out, val, 1);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_tensor, false, 1, 1, false);
   nir_validate_shader(b.shader, "after tensor decode stride lowering");

   unsigned seen = 0;
   bool bad_stride = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type == nir_deref_type_ptr_as_array &&
             nir_deref_mode_is(d, nir_var_mem_global)) {
            seen++;
            if (nir_deref_instr_array_stride(d) != expected_stride)
               bad_stride = true;
         }
      }
   }

   bool ok = seen > 0 && !bad_stride;
   if (!ok) {
      fprintf(stderr,
              "tensor decode stride dim=%u explicit=%u expected=%u: seen=%u bad=%u\n",
              dim, explicit_stride, expected_stride, seen, bad_stride);
   }
   ralloc_free(b.shader);
   return ok;
}

/* Verify VK_NV_cooperative_matrix_decode_vector lowering in tensor_fast_decode
 * for both direct contiguous operands (USE_B) and stride-2 paired operands
 * (USE_A, which exchanges half of each vector across lanes l and l^8).
 */
static bool
check_tensor_decode_vector(enum glsl_cmat_use use, int32_t offset_x,
                           nir_tensor_clamp_mode clamp_mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat tensor decode vector");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *f16 = glsl_float16_t_type();
   const struct glsl_type *f16v4 = glsl_vector_type(GLSL_TYPE_FLOAT16, 4);

   nir_function *scalar_fn = nir_function_create(b.shader, "decode_scalar");
   scalar_fn->cmat_call = true;
   scalar_fn->cmat_decode_stride = 18;
   scalar_fn->num_params = 6;
   scalar_fn->params = rzalloc_array(b.shader, nir_parameter, 6);
   scalar_fn->params[0] = (nir_parameter){ .num_components = 1, .bit_size = 32, .is_return = true, .type = f16 };
   scalar_fn->params[1] = (nir_parameter){ .num_components = 1, .bit_size = 64, .type = glsl_uint64_t_type() };
   for (unsigned i = 0; i < 4; ++i)
      scalar_fn->params[2 + i] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };
   nir_function_impl *sf_impl = nir_function_impl_create(scalar_fn);
   nir_builder sb = nir_builder_at(nir_before_impl(sf_impl));
   nir_deref_instr *sret = nir_build_deref_cast(&sb, nir_load_param(&sb, 0), nir_var_function_temp, f16, 0);
   nir_store_deref(&sb, sret, nir_imm_float16(&sb, 1.0f), 1);

   nir_function *vec_fn = nir_function_create(b.shader, "decode_vec4");
   vec_fn->cmat_call = true;
   vec_fn->cmat_decode_stride = 18;
   vec_fn->num_params = 6;
   vec_fn->params = rzalloc_array(b.shader, nir_parameter, 6);
   vec_fn->params[0] = (nir_parameter){ .num_components = 1, .bit_size = 32, .is_return = true, .type = f16v4 };
   vec_fn->params[1] = (nir_parameter){ .num_components = 1, .bit_size = 64, .type = glsl_uint64_t_type() };
   for (unsigned i = 0; i < 4; ++i)
      vec_fn->params[2 + i] = (nir_parameter){ .num_components = 1, .bit_size = 32, .type = glsl_uint_type() };
   nir_function_impl *vf_impl = nir_function_impl_create(vec_fn);
   nir_builder vb = nir_builder_at(nir_before_impl(vf_impl));
   nir_deref_instr *vret = nir_build_deref_cast(&vb, nir_load_param(&vb, 0), nir_var_function_temp, f16v4, 0);
   nir_deref_instr *vptr = nir_build_deref_cast(&vb, nir_load_param(&vb, 1), nir_var_mem_global, f16v4, 8);
   nir_store_deref(&vb, vret, nir_load_deref(&vb, vptr), 0xf);

   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = { .type = glsl_vector_type(GLSL_TYPE_UINT, 2), .name = "blockSize", .location = -1, .offset = -1 },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = { .type = glsl_vector_type(GLSL_TYPE_UINT, 2), .name = "layoutDim", .location = -1, .offset = -1 },
      [NIR_TENSOR_LAYOUT_STRIDE] = { .type = glsl_vector_type(GLSL_TYPE_UINT, 2), .name = "stride", .location = -1, .offset = -1 },
      [NIR_TENSOR_LAYOUT_OFFSET] = { .type = glsl_vector_type(GLSL_TYPE_INT, 2), .name = "offset", .location = -1, .offset = -1 },
      [NIR_TENSOR_LAYOUT_SPAN] = { .type = glsl_vector_type(GLSL_TYPE_UINT, 2), .name = "span", .location = -1, .offset = -1 },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = { .type = &glsl_type_builtin_uint, .name = "clampValue", .location = -1, .offset = -1 },
   };
   const struct glsl_type *layout_type = glsl_struct_type(fields, 6, "tensor_layout", false);
   nir_deref_instr *layout = nir_build_deref_var(&b, nir_local_variable_create(b.impl, layout_type, "layout"));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE), nir_imm_ivec2(&b, 1, 32), 0x3);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM), nir_imm_ivec2(&b, 64, 64), 0x3);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_STRIDE), nir_imm_ivec2(&b, 2, 1), 0x3);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_OFFSET), nir_imm_ivec2(&b, 0, offset_x), 0x3);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_SPAN), nir_imm_ivec2(&b, 16, 16), 0x3);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE), nir_imm_int(&b, 0), 1);

   nir_deref_instr *ptr = nir_build_deref_cast(&b, nir_imm_int64(&b, 0x10000), nir_var_mem_global, glsl_uint8_t_type(), 1);
   const struct glsl_type *mtype = cmat16(GLSL_TYPE_FLOAT16, use);
   nir_deref_instr *mat = nir_build_deref_var(&b, nir_local_variable_create(b.impl, mtype, "mat"));
   nir_deref_instr *clip = nir_build_deref_var(&b, nir_local_variable_create(b.impl, glsl_uvec_type(2), "clip"));
   nir_store_deref(&b, clip, nir_imm_ivec2(&b, 0, 0), 0x3);

   nir_cmat_call_instr *call = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_load, scalar_fn, vec_fn);
   call->params[0] = nir_src_for_ssa(&mat->def);
   call->params[1] = nir_src_for_ssa(&ptr->def);
   call->params[2] = nir_src_for_ssa(&layout->def);
   call->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   call->params[4] = nir_src_for_ssa(&clip->def);
   struct nir_cmat_tensor_load tl = { .layout_clamp_mode = clamp_mode };
   nir_cmat_call_set_tensor_load_info(call, tl);
   nir_cmat_call_set_cmat_desc(call, *glsl_get_cmat_description(mtype));
   nir_builder_instr_insert(&b, &call->instr);

   nir_def *acc = nir_cmat_extract(&b, 16, &mat->def, nir_imm_int(&b, 0));
   for (unsigned i = 1; i < 8; ++i)
      acc = nir_fadd(&b, acc, nir_cmat_extract(&b, 16, &mat->def, nir_imm_int(&b, i)));
   nir_deref_instr *out = nir_build_deref_cast(&b, nir_imm_int64(&b, 0x20000), nir_var_mem_global, f16, 2);
   nir_store_deref(&b, out, acc, 1);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_tensor, false, 1, 1, false);
   nir_validate_shader(b.shader, "after tensor decode vector lowering");

   unsigned vec_loads = 0, shuffles = 0, scalar_consts = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.num_components == 1 && lc->def.bit_size == 16 &&
                lc->value[0].u16 == 0x3c00)
               scalar_consts++;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic == nir_intrinsic_load_deref &&
             intrin->def.num_components == 4 && intrin->def.bit_size == 16 &&
             nir_deref_mode_is(nir_src_as_deref(intrin->src[0]), nir_var_mem_global))
            vec_loads++;
         else if (intrin->intrinsic == nir_intrinsic_shuffle_xor)
            shuffles++;
      }
   }

   bool want_shuffle = (use == GLSL_CMAT_USE_A);
   bool expect_no_scalar = (offset_x % 4) == 0 &&
                           clamp_mode == NIR_TENSOR_CLAMP_UNDEFINED;
   bool ok = vec_loads == 2 &&
             (expect_no_scalar ? scalar_consts == 0 : scalar_consts == 8) &&
             (want_shuffle ? shuffles == 2 : shuffles == 0);
   if (!ok) {
      fprintf(stderr,
              "tensor decode vector use=%u off_x=%d clamp=%u: vec_loads=%u shuffles=%u scalar_consts=%u\n",
              use, offset_x, clamp_mode, vec_loads, shuffles, scalar_consts);
   }
   ralloc_free(b.shader);
   return ok;
}

/* Tensor loads and stores (fast and generic paths) and workgroup-scope
 * cmat_store lowering must preserve ACCESS_COHERENT | ACCESS_VOLATILE. */
static bool
check_tensor_and_wg_access(enum gl_access_qualifier acc, bool use_clamp,
                           bool force_generic)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_tensor_access");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   const unsigned dim = force_generic ? 3 : 2;
   struct glsl_struct_field fields[6] = {
      [NIR_TENSOR_LAYOUT_BLOCKSIZE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "blockSize",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_LAYOUT_DIM] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "dim",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_STRIDE] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "stride",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_OFFSET] = {
         .type = glsl_vector_type(GLSL_TYPE_INT, dim),
         .name = "offset",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_SPAN] = {
         .type = glsl_vector_type(GLSL_TYPE_UINT, dim),
         .name = "span",
         .location = -1,
         .offset = -1,
      },
      [NIR_TENSOR_LAYOUT_CLAMP_VALUE] = {
         .type = &glsl_type_builtin_uint,
         .name = "clampValue",
         .location = -1,
         .offset = -1,
      },
   };
   const struct glsl_type *layout_type =
      glsl_struct_type(fields, 6, "tensor_layout", false);
   nir_deref_instr *layout = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, layout_type, "layout"));

   nir_def *ones = nir_imm_ivec4(&b, 1, 1, 1, 1);
   nir_def *dims = nir_imm_ivec4(&b, 16, 16, 1, 1);
   nir_def *strides = nir_imm_ivec4(&b, 16, 1, 1, 1);
   nir_def *offsets = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_BLOCKSIZE),
                   nir_trim_vector(&b, ones, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_LAYOUT_DIM),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_STRIDE),
                   nir_trim_vector(&b, strides, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_OFFSET),
                   nir_trim_vector(&b, offsets, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_SPAN),
                   nir_trim_vector(&b, dims, dim), BITFIELD_MASK(dim));
   nir_store_deref(&b, nir_build_deref_struct(&b, layout, NIR_TENSOR_LAYOUT_CLAMP_VALUE),
                   nir_imm_int(&b, 0), 1);

   nir_deref_instr *gptr = nir_build_deref_cast(
      &b, nir_imm_int64(&b, 0x10000), nir_var_mem_global, glsl_float_type(), 4);
   const struct glsl_type *mtype =
      cmat16(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR);
   nir_deref_instr *mat = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, mtype, "mat"));
   nir_deref_instr *clip = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, glsl_uvec_type(2), "clip"));
   nir_store_deref(&b, clip, nir_imm_ivec2(&b, 0, 0), 0x3);

   struct nir_cmat_tensor_load tl = {
      .layout_clamp_mode = use_clamp ? NIR_TENSOR_CLAMP_CONSTANT
                                     : NIR_TENSOR_CLAMP_UNDEFINED,
      .access = acc,
      .pad = 0xbeef,
   };
   const struct glsl_cmat_description mdesc = *glsl_get_cmat_description(mtype);

   nir_cmat_call_instr *ld = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_load, NULL, NULL);
   ld->params[0] = nir_src_for_ssa(&mat->def);
   ld->params[1] = nir_src_for_ssa(&gptr->def);
   ld->params[2] = nir_src_for_ssa(&layout->def);
   ld->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   ld->params[4] = nir_src_for_ssa(&clip->def);
   nir_cmat_call_set_tensor_load_info(ld, tl);
   nir_cmat_call_set_cmat_desc(ld, mdesc);
   nir_builder_instr_insert(&b, &ld->instr);

   nir_cmat_call_instr *st = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_tensor_store, NULL, NULL);
   st->params[0] = nir_src_for_ssa(&gptr->def);
   st->params[1] = nir_src_for_ssa(&mat->def);
   st->params[2] = nir_src_for_ssa(&layout->def);
   st->params[3] = nir_src_for_ssa(nir_undef(&b, 1, 32));
   nir_cmat_call_set_tensor_load_info(st, tl);
   nir_cmat_call_set_cmat_desc(st, mdesc);
   nir_builder_instr_insert(&b, &st->instr);

   /* Verify full 32-bit access, zeroed padding, and cmat_desc round-trip
    * through direct getters, nir_shader_clone, and nir_serialize/deserialize. */
   bool ok = true;
   {
      struct nir_cmat_tensor_load rt_ld = nir_cmat_call_tensor_load_info(ld);
      struct nir_cmat_tensor_load rt_st = nir_cmat_call_tensor_load_info(st);
      struct glsl_cmat_description rt_desc = nir_cmat_call_cmat_desc(ld);
      ok &= rt_ld.access == (uint32_t)acc && rt_ld.pad == 0 &&
            rt_st.access == (uint32_t)acc && rt_st.pad == 0 &&
            memcmp(&rt_desc, &mdesc, sizeof(mdesc)) == 0;

      nir_shader *cloned = nir_shader_clone(NULL, b.shader);
      struct blob blob;
      blob_init(&blob);
      nir_serialize(&blob, cloned, false);
      ok &= !blob.out_of_memory;
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      nir_shader *deser = nir_deserialize(NULL, &agx_nir_options, &reader);
      blob_finish(&blob);
      ralloc_free(cloned);
      ok &= deser != NULL;
      if (deser) {
         unsigned rt_calls = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(deser)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_cmat_call)
                  continue;
               nir_cmat_call_instr *c = nir_instr_as_cmat_call(instr);
               struct nir_cmat_tensor_load ctl = nir_cmat_call_tensor_load_info(c);
               struct glsl_cmat_description cd = nir_cmat_call_cmat_desc(c);
               ok &= ctl.access == (uint32_t)acc && ctl.pad == 0 &&
                     memcmp(&cd, &mdesc, sizeof(mdesc)) == 0;
               rt_calls++;
            }
         }
         ok &= rt_calls == 2;
         ralloc_free(deser);
      }
   }

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, agx_nir_lower_cmat_tensor, false, 1, 1, false);
   nir_validate_shader(b.shader, "after tensor access lowering");

   unsigned loads = 0, stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref &&
             intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (!nir_deref_mode_is(d, nir_var_mem_global))
            continue;
         if (nir_intrinsic_access(intr) != acc)
            ok = false;
         if (intr->intrinsic == nir_intrinsic_load_deref)
            loads++;
         else
            stores++;
      }
   }
   ok &= loads > 0 && stores > 0;
   if (!ok) {
      fprintf(stderr,
              "tensor access acc=0x%x clamp=%d generic=%d: loads=%u stores=%u\n",
              acc, use_clamp, force_generic, loads, stores);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
check_wg_cmat_store_access(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_wg_store_access");
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description d = {
      .element_type = GLSL_TYPE_FLOAT,
      .scope = SCOPE_WORKGROUP,
      .rows = 32,
      .cols = 32,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   nir_deref_instr *mat = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, glsl_cmat_type(&d), "mat"));
   nir_cmat_construct(&b, &mat->def, nir_imm_float(&b, 1.0f));

   nir_deref_instr *gptr = nir_build_deref_cast(
      &b, nir_imm_int64(&b, 0x10000), nir_var_mem_global, glsl_float_type(), 4);
   const enum gl_access_qualifier acc = ACCESS_COHERENT | ACCESS_VOLATILE;
   nir_cmat_store(&b, &gptr->def, &mat->def, nir_imm_int(&b, 32),
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR,
                  .access = acc);

   unsigned sg_m = 1, sg_n = 1;
   bool pairing = false;
   bool split = agx_nir_lower_cmat_dimensions(b.shader, &sg_m, &sg_n, &pairing, false, false);
   nir_validate_shader(b.shader, "after wg store access dimensions");
   unsigned found = 0;
   bool ok = split;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_cmat_store) {
            if (nir_intrinsic_access(intr) != acc)
               ok = false;
            found++;
         }
      }
   }
   ok &= found > 0;
   ralloc_free(b.shader);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool pass = true;
   for (unsigned k = 16; k <= 48; k += 16) {
      pass &= check_split_muladd_preserves_c(k, false);
      pass &= check_split_muladd_preserves_c(k, true);
   }
   pass &= check_e4m3_columns(false);
   pass &= check_e4m3_columns(true);
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, true, 32,
               "f16 x f16 + f32");
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, true,
               16, "f16 x f16 + f16");
   pass &= run(GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, true,
               32, "bf16 x bf16 + f32");
   pass &= run(GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT,
               false, 32, "e4m3 x e4m3 + f32");
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, false,
               32, "f16 x bf16 + f32");
   pass &= run_cmat2_reduce_2x2(16, 8, "cmat2 16x16->8x8 reduce_2x2");
   pass &= run_cmat2_reduce_2x2(32, 16, "cmat2 32x32->16x16 reduce_2x2");
   pass &= run_cmat2_per_elem_and_row_reduce();
   pass &= run_cmat2_workgroup_muladd(128, 32, 32, GLSL_TYPE_FLOAT16,
                                      GLSL_TYPE_FLOAT16, "cmat2 workgroup f16");
   /* The minimum workgroup products require 8x8 pieces even for mixed inputs. */
   for (unsigned wg = 128; wg <= 256; wg *= 2) {
      unsigned n = wg == 128 ? 16 : 32;
      pass &= run_cmat2_workgroup_muladd(wg, n, 16, GLSL_TYPE_FLOAT16,
                                         GLSL_TYPE_BFLOAT16, "cmat2 f16 x bf16");
      pass &= run_cmat2_workgroup_muladd(wg, n, 16, GLSL_TYPE_BFLOAT16,
                                         GLSL_TYPE_FLOAT16, "cmat2 bf16 x f16");
      pass &= run_cmat2_workgroup_muladd(wg, n, 16, GLSL_TYPE_FLOAT_E4M3FN,
                                         GLSL_TYPE_FLOAT_E5M2, "cmat2 e4m3 x e5m2");
      pass &= run_cmat2_workgroup_muladd(wg, n, 16, GLSL_TYPE_FLOAT_E5M2,
                                         GLSL_TYPE_FLOAT_E4M3FN, "cmat2 e5m2 x e4m3");
   }
   /* M5 (AGX3C) workgroup-scope 16x16 GEMM: 32x16@64, 32x32@128, 64x32@256
    * lower to native fGeMM16x16x16 and iGeMM16x16x16 without 8x8 fallback. */
   const nir_cmat_signed all_signed =
      NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED |
      NIR_CMAT_RESULT_SIGNED;
   const nir_cmat_signed a_signed =
      NIR_CMAT_A_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
   pass &= run_m5_workgroup_gemm16(64, 32, 16, 16, 2, 1, GLSL_TYPE_FLOAT16,
                                   GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, 0, false,
                                   AGX3_MN_fGeMM16x16x16, true,
                                   "m5 wg 32x16@64 f16");
   pass &= run_m5_workgroup_gemm16(128, 32, 32, 16, 2, 2, GLSL_TYPE_FLOAT16,
                                   GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, 0, false,
                                   AGX3_MN_fGeMM16x16x16, true,
                                   "m5 wg 32x32@128 f16");
   pass &= run_m5_workgroup_gemm16(256, 64, 32, 16, 4, 2, GLSL_TYPE_FLOAT16,
                                   GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, 0, false,
                                   AGX3_MN_fGeMM16x16x16, true,
                                   "m5 wg 64x32@256 f16");
   pass &= run_m5_workgroup_gemm16(64, 32, 16, 16, 2, 1, GLSL_TYPE_INT8,
                                   GLSL_TYPE_INT8, GLSL_TYPE_INT, all_signed,
                                   false, AGX3_MN_iGeMM16x16x16, true,
                                   "m5 wg 32x16@64 s8");
   pass &= run_m5_workgroup_gemm16(128, 32, 32, 16, 2, 2, GLSL_TYPE_INT8,
                                   GLSL_TYPE_UINT8, GLSL_TYPE_INT, a_signed,
                                   true, AGX3_MN_iGeMM16x16x16, true,
                                   "m5 wg 32x32@128 s8xu8 sat");
   pass &= run_m5_workgroup_gemm16(256, 64, 32, 16, 4, 2, GLSL_TYPE_UINT8,
                                   GLSL_TYPE_UINT8, GLSL_TYPE_UINT, 0, false,
                                   AGX3_MN_iGeMM16x16x16, true,
                                   "m5 wg 64x32@256 u8");
   /* 32x16@128 cannot fit 16x16 subgroup tiles and must refuse INT8 rather
    * than falling back to 8x8. */
   pass &= run_m5_workgroup_gemm16(128, 32, 16, 16, 1, 1, GLSL_TYPE_INT8,
                                   GLSL_TYPE_INT8, GLSL_TYPE_INT, all_signed,
                                   false, AGX3_MN_iGeMM16x16x16, false,
                                   "m5 wg 32x16@128 s8 refused");
   pass &= check_workgroup_scratch();
   const nir_cmat_reduce all = NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN;
   for (unsigned t = 0; t < 2; ++t) {
      for (unsigned resize = 0; resize < 2; ++resize) {
         pass &= check_rectangular_reduction(16, 48, all, resize, t);
         pass &= check_rectangular_reduction(48, 16, all, resize, t);
      }
      pass &= check_rectangular_reduction(16, 48, NIR_CMAT_REDUCE_ROW, false, t);
      pass &= check_rectangular_reduction(48, 16, NIR_CMAT_REDUCE_COLUMN, false, t);
   }
   pass &= check_workgroup_grid(128, GLSL_CMAT_USE_A, 4, 1);
   pass &= check_workgroup_grid(256, GLSL_CMAT_USE_A, 8, 1);
   pass &= check_workgroup_grid(128, GLSL_CMAT_USE_B, 1, 4);
   pass &= check_workgroup_grid(256, GLSL_CMAT_USE_B, 2, 4);
   pass &= check_workgroup_grid(128, GLSL_CMAT_USE_ACCUMULATOR, 2, 2);
   pass &= check_workgroup_grid(256, GLSL_CMAT_USE_ACCUMULATOR, 4, 2);
   pass &= run_length_loop();
   pass &= check_tensor_ssbo_index_cap(64, 2);
   pass &= check_tensor_ssbo_index_cap(32, 2);
   pass &= check_tensor_ssbo_index_cap(64, 3);
   pass &= check_tensor_ssbo_index_cap(32, 3);
   pass &= check_tensor_decode_stride(2, 34, 34);
   pass &= check_tensor_decode_stride(3, 34, 34);
   pass &= check_tensor_decode_stride(2, 0, 18);
   pass &= check_tensor_decode_stride(3, 0, 18);
   pass &= check_tensor_decode_vector(GLSL_CMAT_USE_B, 0, NIR_TENSOR_CLAMP_UNDEFINED);
   pass &= check_tensor_decode_vector(GLSL_CMAT_USE_A, 0, NIR_TENSOR_CLAMP_UNDEFINED);
   pass &= check_tensor_decode_vector(GLSL_CMAT_USE_A, 2, NIR_TENSOR_CLAMP_UNDEFINED);
   pass &= check_tensor_decode_vector(GLSL_CMAT_USE_A, 0, NIR_TENSOR_CLAMP_CONSTANT);
   pass &= check_tensor_and_wg_access(0, false, false);
   pass &= check_tensor_and_wg_access(ACCESS_COHERENT | ACCESS_VOLATILE, false, false);
   pass &= check_tensor_and_wg_access(ACCESS_COHERENT | ACCESS_VOLATILE, true, false);
   pass &= check_tensor_and_wg_access(ACCESS_COHERENT | ACCESS_VOLATILE, true, true);
   pass &= check_tensor_and_wg_access(
      ACCESS_COHERENT | ACCESS_ROBUST_PER_COMPONENT, false, false);
   pass &= check_tensor_and_wg_access(
      ACCESS_SKIP_HELPERS | ACCESS_ROBUST_PER_ELEMENT | ACCESS_ROBUST_PER_COMPONENT,
      true, true);
   pass &= check_wg_cmat_store_access();
   glsl_type_singleton_decref();
   return pass ? 0 : 1;
}
