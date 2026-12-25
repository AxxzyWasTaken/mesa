/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "agx_nir.h"

/*
 * A filter often accumulates a colour and a linear function of that colour,
 * such as its luminance, with the same weights:
 *
 *    for each tap:  rgb += w * c.rgb;  lum += w * dot(c.rgb, k);
 *
 * The second sum follows from the first ones:
 *
 *    lum = dot(rgb, k)
 *
 * Remove its accumulation and the dot product of each tap. Both ways round
 * every tap's product and every partial sum once, and have the same error
 * bound relative to the sum of the magnitudes.
 *
 * Runs on straight-line code after multiply-add fusion, on operations that
 * allow any reassociation, contraction and transformation.
 */

#define MAX_TERMS 4

struct linear {
   unsigned n;
   nir_scalar base[MAX_TERMS];
   nir_scalar coef[MAX_TERMS];

   /* Previous sum(s), if this is one of a chain or binary reduction tree, and
    * operations that go away if this sum does.
    */
   nir_def *prev;
   nir_def *prev2;
   unsigned saved;
};

struct mac_key {
   nir_def *def[3];
   unsigned comp[3];
   unsigned is_add;
};

static nir_alu_instr *
fast_mac(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && (alu->op == nir_op_ffma || alu->op == nir_op_fmul) &&
                def->num_components == 1 &&
                (def->bit_size == 16 || def->bit_size == 32) &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

static nir_alu_instr *
fast_fadd(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && alu->op == nir_op_fadd && def->num_components == 1 &&
                (def->bit_size == 16 || def->bit_size == 32) &&
                alu->fp_math_ctrl == nir_fp_fast_math
             ? alu
             : NULL;
}

static bool
is_uniform(nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return true;
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   if (!intr)
      return false;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      return true;
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_uniform:
      return nir_src_is_const(intr->src[0]);
   case nir_intrinsic_load_ubo:
      return nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]);
   default:
      return false;
   }
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   return nir_scalar_equal(a, b) ||
          (nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
           a.def->bit_size == b.def->bit_size &&
           nir_scalar_as_uint(a) == nir_scalar_as_uint(b));
}

static nir_scalar
alu_src(nir_alu_instr *alu, unsigned s)
{
   return nir_scalar_chase_movs(
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), s));
}

static struct mac_key
make_key(nir_scalar a, nir_scalar b, nir_scalar sum, unsigned is_add)
{
   if (a.def->index > b.def->index ||
       (a.def->index == b.def->index && a.comp > b.comp))
      SWAP(a, b);

   struct mac_key key;
   memset(&key, 0, sizeof(key));
   key.def[0] = a.def;
   key.comp[0] = a.comp;
   key.def[1] = b.def;
   key.comp[1] = b.comp;
   key.def[2] = sum.def;
   key.comp[2] = sum.comp;
   key.is_add = is_add;
   return key;
}

static uint32_t
hash_key(const void *key)
{
   const struct mac_key *k = key;
   uint32_t h = _mesa_hash_data(k->def, sizeof(k->def));
   h = _mesa_hash_data_with_seed(k->comp, sizeof(k->comp), h);
   return _mesa_hash_data_with_seed(&k->is_add, sizeof(k->is_add), h);
}

static bool
equal_key(const void *a, const void *b)
{
   const struct mac_key *ka = a, *kb = b;
   return ka->is_add == kb->is_add &&
          !memcmp(ka->def, kb->def, sizeof(ka->def)) &&
          !memcmp(ka->comp, kb->comp, sizeof(ka->comp));
}

static const struct linear *
get_linear(struct hash_table *linears, nir_def *def)
{
   struct hash_entry *he = _mesa_hash_table_search(linears, def);
   return he ? he->data : NULL;
}

/* def = k0 * v0 + (k1 * v1 + ...) with uniform k */
static bool
match_function(struct hash_table *linears, nir_alu_instr *mac,
               struct linear *out)
{
   nir_scalar a = alu_src(mac, 0), b = alu_src(mac, 1);
   if (is_uniform(b))
      SWAP(a, b);
   if (!is_uniform(a) || is_uniform(b))
      return false;

   memset(out, 0, sizeof(*out));
   if (mac->op == nir_op_ffma) {
      nir_def *rest = alu_src(mac, 2).def;
      const struct linear *l = get_linear(linears, rest);
      if (!l || l->prev || l->n == MAX_TERMS || !list_is_singular(&rest->uses))
         return false;
      *out = *l;
   }
   for (unsigned i = 0; i < out->n; ++i) {
      if (nir_scalar_equal(out->base[i], b))
         return false;
   }
   out->base[out->n] = b;
   out->coef[out->n++] = a;
   out->saved = out->n;
   return true;
}

/* def = w * f(v) + f(sums), where w * v[i] + sums[i] exist for all i */
static bool
match_sum(struct hash_table *linears, struct hash_table *macs,
          nir_alu_instr *mac, struct linear *out)
{
   for (unsigned s = 0; s < 2; ++s) {
      nir_scalar w = alu_src(mac, !s), f = alu_src(mac, s);
      const struct linear *l = get_linear(linears, f.def);
      if (!l || l->prev || l->n < 2)
         continue;

      const struct linear *sum = NULL;
      if (mac->op == nir_op_ffma) {
         sum = get_linear(linears, alu_src(mac, 2).def);
         if (!sum || !sum->prev || sum->n != l->n)
            continue;
      }

      memset(out, 0, sizeof(*out));
      out->n = l->n;
      bool ok = true;
      for (unsigned i = 0; ok && i < l->n; ++i) {
         nir_scalar prev = {0};
         if (sum) {
            ok = same_scalar(l->coef[i], sum->coef[i]);
            prev = sum->base[i];
         }
         struct mac_key key = make_key(w, l->base[i], prev, 0);
         struct hash_entry *he = _mesa_hash_table_search(macs, &key);
         ok &= he != NULL;
         if (ok)
            out->base[i] = nir_get_scalar(he->data, 0);
         out->coef[i] = l->coef[i];
      }
      if (!ok)
         continue;

      out->saved = 1 + (list_is_singular(&f.def->uses) ? l->saved : 0);
      if (sum) {
         out->prev = alu_src(mac, 2).def;
         if (list_is_singular(&out->prev->uses))
            out->saved += sum->saved;
      } else {
         out->prev = &mac->def;
      }
      return true;
   }
   return false;
}

/* def = f(a) + f(b), where a[i] + b[i] exist for all i (unweighted tap
 * accumulation or binary reduction tree over linear sums). */
static bool
match_sum_fadd(struct hash_table *linears, struct hash_table *macs,
               nir_alu_instr *add, struct linear *out)
{
   nir_scalar lhs = alu_src(add, 0), rhs = alu_src(add, 1);
   const struct linear *ll = get_linear(linears, lhs.def);
   const struct linear *lr = get_linear(linears, rhs.def);
   if (!ll || !lr || ll->n < 2 || ll->n != lr->n)
      return false;

   nir_scalar none = {0};
   memset(out, 0, sizeof(*out));
   out->n = ll->n;
   for (unsigned i = 0; i < ll->n; ++i) {
      if (!same_scalar(ll->coef[i], lr->coef[i]))
         return false;
      struct mac_key key = make_key(ll->base[i], lr->base[i], none, 1);
      struct hash_entry *he = _mesa_hash_table_search(macs, &key);
      if (!he)
         return false;
      out->base[i] = nir_get_scalar(he->data, 0);
      out->coef[i] = ll->coef[i];
   }

   out->prev = lhs.def;
   out->prev2 = rhs.def;
   out->saved = 1;
   if (list_is_singular(&lhs.def->uses))
      out->saved += ll->saved;
   if (rhs.def != lhs.def && list_is_singular(&rhs.def->uses))
      out->saved += lr->saved;
   return true;
}

static bool
rewrite(nir_builder *b, nir_def *def, const struct linear *l)
{
   nir_block *block = nir_def_block(def);
   nir_instr *last = nir_def_instr(def);
   for (unsigned i = 0; i < l->n; ++i) {
      nir_instr *instr = nir_def_instr(l->base[i].def);
      if (instr->index > last->index)
         last = instr;
   }
   nir_foreach_use(use, def) {
      nir_instr *user = nir_src_use_instr(use);
      if (user->block == block && user->type != nir_instr_type_phi &&
          user->index <= last->index)
         return false;
   }

   b->cursor = nir_after_instr(last);
   b->fp_math_ctrl = nir_fp_fast_math;
   nir_def *sum = NULL;
   for (unsigned i = 0; i < l->n; ++i) {
      nir_def *coef = nir_mov_scalar(b, l->coef[i]);
      nir_def *base = nir_mov_scalar(b, l->base[i]);
      sum = sum ? nir_ffma(b, coef, base, sum) : nir_fmul(b, coef, base);
   }
   nir_def_rewrite_uses(def, sum);
   return true;
}

static bool
opt_block(nir_builder *b, nir_block *block)
{
   void *ctx = ralloc_context(NULL);
   struct hash_table *macs = _mesa_hash_table_create(ctx, hash_key, equal_key);
   struct hash_table *linears = _mesa_pointer_hash_table_create(ctx);
   bool progress = false;

   nir_foreach_instr(instr, block) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;
      nir_scalar none = {0};
      nir_alu_instr *mac = fast_mac(def);
      if (mac) {
         struct mac_key *key = ralloc(ctx, struct mac_key);
         *key = make_key(alu_src(mac, 0), alu_src(mac, 1),
                         mac->op == nir_op_ffma ? alu_src(mac, 2) : none, 0);
         _mesa_hash_table_insert(macs, key, def);
         continue;
      }
      nir_alu_instr *add = fast_fadd(def);
      if (add) {
         struct mac_key *key = ralloc(ctx, struct mac_key);
         *key = make_key(alu_src(add, 0), alu_src(add, 1), none, 1);
         _mesa_hash_table_insert(macs, key, def);
      }
   }

   nir_foreach_instr(instr, block) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;
      struct linear l;
      nir_alu_instr *mac = fast_mac(def);
      if (mac) {
         if (match_sum(linears, macs, mac, &l) ||
             match_function(linears, mac, &l))
            _mesa_hash_table_insert(linears, def,
                                    ralloc_memdup(ctx, &l, sizeof(l)));
         continue;
      }
      nir_alu_instr *add = fast_fadd(def);
      if (add && match_sum_fadd(linears, macs, add, &l))
         _mesa_hash_table_insert(linears, def,
                                 ralloc_memdup(ctx, &l, sizeof(l)));
   }

   nir_foreach_instr_safe(instr, block) {
      nir_def *def = nir_instr_def(instr);
      const struct linear *l = def ? get_linear(linears, def) : NULL;
      if (!l || !l->prev || l->saved < 2 * l->n)
         continue;

      /* Only the last sum of a chain or reduction tree. */
      bool inner = false;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use))
            continue;
         nir_def *user = nir_instr_def(nir_src_use_instr(use));
         const struct linear *next = user ? get_linear(linears, user) : NULL;
         inner |= next && (next->prev == def || next->prev2 == def);
      }
      if (!inner && !nir_def_is_unused(def))
         progress |= rewrite(b, def, l);
   }

   ralloc_free(ctx);
   return progress;
}

bool
agx_nir_share_linear_sums(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }
      nir_index_ssa_defs(impl);
      nir_metadata_require(impl, nir_metadata_instr_index);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl)
         impl_progress |= opt_block(&b, block);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return progress;
}
