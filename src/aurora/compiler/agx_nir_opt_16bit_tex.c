/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "nir.h"
#include "util/bitset.h"
#include "util/half_float.h"
#include "util/ralloc.h"

/*
 * Narrow 32-bit float texture sample/fetch instructions directly to 16-bit
 * returns (AGX3_TEX_W16) when every consumer is an unrestricted float32 ->
 * float16 conversion (f2f16 / f2fmp), including across connected acyclic
 * nir_phi / mov / vec webs (e.g. if (cond) { txd } else { tex } -> phi ->
 * f2f16).
 *
 * This eliminates the trailing f2f16 conversions and reduces vec3/vec4 texture
 * destination footprints from 6/8 halves to 4 halves without inserting extra
 * f2f16 conversions inside branches.
 *
 * Target constraints:
 * - AGX3B (G15/G16/G17P): supports AGX3_TEX_W16 on both immediate (ep3) and
 *   indexed/register/uniform (ep4) samples and fetches.
 * - AGX3C / AGX3D (G17S/G17G/G18G): supports AGX3_TEX_W16 on samples and
 *   both immediate and register/uniform-descriptor fetches (non-immediate
 *   AGX3C fetches still require an immediate sampler).
 * - AGX2 is excluded by the caller.
 */

#define AGX_TEX16_MAX_WEB   128u
#define AGX_TEX16_MAX_EXITS 256u

static bool
tex_op_supports_w16(const nir_tex_instr *tex, bool agx3b, bool m5)
{
   if (tex->is_sparse)
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
   case nir_texop_tg4:
      return true;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      if (agx3b)
         return true;
      if (!m5)
         return false;

      /* AGX3C / AGX3D (M5/M6) agx3_tex_encode_fetch() supports AGX3_TEX_W16
       * with immediate, register, and uniform texture descriptors, while
       * requiring an immediate sampler operand on non-immediate fetches. */
      if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
         return false;
      return true;

   default:
      return false;
   }
}

static bool
is_narrowable_tex(const nir_tex_instr *tex, bool agx3b, bool m5)
{
   return tex->dest_type == nir_type_float32 && tex->def.bit_size == 32 &&
          tex->def.num_components <= 4 && tex_op_supports_w16(tex, agx3b, m5);
}

static bool
is_unrestricted_f2f16(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2fmp)
      return false;
   if (alu->def.bit_size != 16)
      return false;
   if (alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan))
      return false;
   return true;
}

static bool
is_web_passthrough_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      return phi->def.bit_size == 32 && phi->def.num_components <= 4;
   }
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size != 32 || alu->def.num_components > 4)
         return false;
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
         return true;
      default:
         return false;
      }
   }
   return false;
}

static bool
const_f32_safe_for_f16(float f)
{
   if (!isfinite(f))
      return false;
   uint16_t h = _mesa_float_to_half(f);
   /* Reject overflow to Inf/NaN and FP16 subnormals; exact zero, normal FP16
    * values, and tiny finite values that flush cleanly to signed zero match
    * unrestricted f2f16 directly. */
   if ((h & 0x7c00u) == 0x7c00u)
      return false;
   if ((h & 0x7fffu) != 0 && (h & 0x7c00u) == 0)
      return false;
   return true;
}

static bool
is_narrowable_external_src(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (lc->def.bit_size != 32)
         return false;
      for (unsigned c = 0; c < lc->def.num_components; ++c) {
         if (!const_f32_safe_for_f16(lc->value[c].f32))
            return false;
      }
      return true;
   }
   case nir_instr_type_undef:
      return nir_instr_as_undef(instr)->def.bit_size == 32;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_f2f32 || alu->def.bit_size != 32)
         return false;
      if (alu->src[0].src.ssa->bit_size != 16)
         return false;
      if (alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan))
         return false;
      return true;
   }
   default:
      return false;
   }
}

struct tex16_web {
   nir_instr *nodes[AGX_TEX16_MAX_WEB];
   unsigned num_nodes;
   nir_alu_instr *exits[AGX_TEX16_MAX_EXITS];
   unsigned num_exits;
};

static bool
web_add_node(struct tex16_web *web, nir_instr *instr, BITSET_WORD *in_web,
             const BITSET_WORD *visited, unsigned orig_ssa_alloc,
             uint16_t *node_id)
{
   nir_def *def = nir_instr_def(instr);
   if (!def || def->index >= orig_ssa_alloc)
      return false;
   if (BITSET_TEST(in_web, def->index))
      return true;
   if (BITSET_TEST(visited, def->index))
      return false;
   if (web->num_nodes >= AGX_TEX16_MAX_WEB)
      return false;

   BITSET_SET(in_web, def->index);
   node_id[def->index] = (uint16_t)web->num_nodes;
   web->nodes[web->num_nodes++] = instr;
   return true;
}

static bool
web_add_exit(struct tex16_web *web, nir_alu_instr *alu)
{
   for (unsigned i = 0; i < web->num_exits; ++i) {
      if (web->exits[i] == alu)
         return true;
   }
   if (web->num_exits >= AGX_TEX16_MAX_EXITS)
      return false;
   web->exits[web->num_exits++] = alu;
   return true;
}

static bool
external_f2f32_uses_only_in_web(const nir_alu_instr *f2f32,
                                const BITSET_WORD *in_web,
                                unsigned orig_ssa_alloc)
{
   nir_foreach_use_including_if(use, &f2f32->def) {
      if (nir_src_is_if(use))
         return false;
      nir_def *udef = nir_instr_def(nir_src_use_instr(use));
      if (!udef || udef->index >= orig_ssa_alloc ||
          !BITSET_TEST(in_web, udef->index))
         return false;
   }
   return true;
}

static bool
web_check_acyclic_dfs(const struct tex16_web *web, unsigned u,
                      const BITSET_WORD *in_web, unsigned orig_ssa_alloc,
                      const uint16_t *node_id, uint8_t *color)
{
   color[u] = 1; /* visiting */
   nir_instr *instr = web->nodes[u];

   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(psrc, phi) {
         nir_def *sdef = psrc->src.ssa;
         if (sdef->index < orig_ssa_alloc && BITSET_TEST(in_web, sdef->index)) {
            unsigned v = node_id[sdef->index];
            if (color[v] == 1)
               return false;
            if (color[v] == 0 &&
                !web_check_acyclic_dfs(web, v, in_web, orig_ssa_alloc, node_id,
                                       color))
               return false;
         }
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < num_srcs; ++s) {
         nir_def *sdef = alu->src[s].src.ssa;
         if (sdef->index < orig_ssa_alloc && BITSET_TEST(in_web, sdef->index)) {
            unsigned v = node_id[sdef->index];
            if (color[v] == 1)
               return false;
            if (color[v] == 0 &&
                !web_check_acyclic_dfs(web, v, in_web, orig_ssa_alloc, node_id,
                                       color))
               return false;
         }
      }
   }

   color[u] = 2; /* done */
   return true;
}

static nir_def *
materialize_narrow_external_src(nir_shader *nir, nir_def *src_def)
{
   nir_instr *src_instr = nir_def_instr(src_def);

   switch (src_instr->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(src_instr);
      nir_load_const_instr *lc16 =
         nir_load_const_instr_create(nir, lc->def.num_components, 16);
      for (unsigned c = 0; c < lc->def.num_components; ++c)
         lc16->value[c].u16 = _mesa_float_to_half(lc->value[c].f32);
      lc16->def.divergent = false;
      nir_instr_insert_before(src_instr, &lc16->instr);
      return &lc16->def;
   }
   case nir_instr_type_undef: {
      nir_undef_instr *u = nir_instr_as_undef(src_instr);
      nir_undef_instr *u16 =
         nir_undef_instr_create(nir, u->def.num_components, 16);
      u16->def.divergent = u->def.divergent;
      nir_instr_insert_before(src_instr, &u16->instr);
      return &u16->def;
   }
   case nir_instr_type_alu: {
      nir_alu_instr *f2f32 = nir_instr_as_alu(src_instr);
      assert(f2f32->op == nir_op_f2f32 &&
             f2f32->src[0].src.ssa->bit_size == 16);

      nir_def *orig16 = f2f32->src[0].src.ssa;
      bool identity = orig16->num_components == f2f32->def.num_components;
      if (identity) {
         for (unsigned c = 0; c < f2f32->def.num_components; ++c) {
            if (f2f32->src[0].swizzle[c] != c) {
               identity = false;
               break;
            }
         }
      }
      if (identity)
         return orig16;

      nir_alu_instr *mov16 = nir_alu_instr_create(nir, nir_op_mov);
      nir_def_init(&mov16->instr, &mov16->def, f2f32->def.num_components, 16);
      mov16->def.divergent = f2f32->def.divergent;
      mov16->src[0].src = nir_src_for_ssa(orig16);
      memcpy(mov16->src[0].swizzle, f2f32->src[0].swizzle,
             sizeof(mov16->src[0].swizzle));
      nir_instr_insert_before(src_instr, &mov16->instr);
      return &mov16->def;
   }
   default:
      UNREACHABLE("unexpected external source in 16-bit tex web");
   }
}

static bool
try_narrow_tex_web(nir_shader *nir, nir_tex_instr *seed, bool agx3b, bool m5,
                   BITSET_WORD *visited, BITSET_WORD *in_web,
                   unsigned orig_ssa_alloc, uint16_t *node_id)
{
   if (!is_narrowable_tex(seed, agx3b, m5))
      return false;
   if (list_is_empty(&seed->def.uses))
      return false;
   if (seed->def.index >= orig_ssa_alloc ||
       BITSET_TEST(visited, seed->def.index))
      return false;

   struct tex16_web web = {};
   bool ok = web_add_node(&web, &seed->instr, in_web, visited, orig_ssa_alloc,
                          node_id);

   for (unsigned i = 0; ok && i < web.num_nodes; ++i) {
      nir_instr *instr = web.nodes[i];
      nir_def *def = nir_instr_def(instr);

      /* Explore all uses of this web node. Every use must either stay inside
       * the web (phi/mov/vec) or exit via an unrestricted f2f16/f2fmp. */
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            ok = false;
            break;
         }

         nir_instr *parent = nir_src_use_instr(use);
         if (is_unrestricted_f2f16(parent)) {
            if (!web_add_exit(&web, nir_instr_as_alu(parent))) {
               ok = false;
               break;
            }
         } else if (is_web_passthrough_instr(parent)) {
            if (!web_add_node(&web, parent, in_web, visited, orig_ssa_alloc,
                              node_id)) {
               ok = false;
               break;
            }
         } else {
            ok = false;
            break;
         }
      }
      if (!ok)
         break;

      /* For phi / mov / vec nodes, explore all incoming sources. Every source
       * must be a narrowable tex, another passthrough node in the web, or a
       * narrowable external source (const / undef / f2f32-from-f16). */
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(psrc, phi) {
            nir_instr *si = nir_def_instr(psrc->src.ssa);
            if (si->type == nir_instr_type_tex) {
               if (!is_narrowable_tex(nir_instr_as_tex(si), agx3b, m5) ||
                   !web_add_node(&web, si, in_web, visited, orig_ssa_alloc,
                                 node_id)) {
                  ok = false;
                  break;
               }
            } else if (is_web_passthrough_instr(si)) {
               if (!web_add_node(&web, si, in_web, visited, orig_ssa_alloc,
                                 node_id)) {
                  ok = false;
                  break;
               }
            } else if (!is_narrowable_external_src(si)) {
               ok = false;
               break;
            }
         }
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_srcs; ++s) {
            nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
            if (si->type == nir_instr_type_tex) {
               if (!is_narrowable_tex(nir_instr_as_tex(si), agx3b, m5) ||
                   !web_add_node(&web, si, in_web, visited, orig_ssa_alloc,
                                 node_id)) {
                  ok = false;
                  break;
               }
            } else if (is_web_passthrough_instr(si)) {
               if (!web_add_node(&web, si, in_web, visited, orig_ssa_alloc,
                                 node_id)) {
                  ok = false;
                  break;
               }
            } else if (!is_narrowable_external_src(si)) {
               ok = false;
               break;
            }
         }
      }
   }

   if (ok && web.num_exits == 0)
      ok = false;

   /* Reject any cycle inside the web (such as loop-carried phi cycles). */
   if (ok && web.num_nodes > 1) {
      uint8_t color[AGX_TEX16_MAX_WEB] = {0};
      for (unsigned i = 0; i < web.num_nodes; ++i) {
         if (color[i] == 0 &&
             !web_check_acyclic_dfs(&web, i, in_web, orig_ssa_alloc, node_id,
                                    color)) {
            ok = false;
            break;
         }
      }
   }

   /* Reject external f2f32(fp16) sources that also feed 32-bit users outside
    * the web, avoiding keeping both the 16-bit source and 32-bit widened copy
    * live simultaneously. */
   for (unsigned i = 0; ok && i < web.num_nodes; ++i) {
      nir_instr *instr = web.nodes[i];
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(psrc, phi) {
            nir_def *sd = psrc->src.ssa;
            if (sd->index < orig_ssa_alloc && BITSET_TEST(in_web, sd->index))
               continue;
            nir_instr *si = nir_def_instr(sd);
            if (si->type == nir_instr_type_alu &&
                !external_f2f32_uses_only_in_web(nir_instr_as_alu(si), in_web,
                                                 orig_ssa_alloc)) {
               ok = false;
               break;
            }
         }
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_srcs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            if (sd->index < orig_ssa_alloc && BITSET_TEST(in_web, sd->index))
               continue;
            nir_instr *si = nir_def_instr(sd);
            if (si->type == nir_instr_type_alu &&
                !external_f2f32_uses_only_in_web(nir_instr_as_alu(si), in_web,
                                                 orig_ssa_alloc)) {
               ok = false;
               break;
            }
         }
      }
   }

   /* Mark every explored node visited and clear in_web before returning or
    * rewriting. */
   for (unsigned i = 0; i < web.num_nodes; ++i) {
      nir_def *def = nir_instr_def(web.nodes[i]);
      BITSET_SET(visited, def->index);
      BITSET_CLEAR(in_web, def->index);
   }

   if (!ok)
      return false;

   /* Phase 1: narrow all internal web definitions to 16-bit. */
   for (unsigned i = 0; i < web.num_nodes; ++i) {
      nir_instr *instr = web.nodes[i];
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         tex->def.bit_size = 16;
         tex->dest_type = nir_type_float16;
      } else if (instr->type == nir_instr_type_phi) {
         nir_instr_as_phi(instr)->def.bit_size = 16;
      } else {
         assert(instr->type == nir_instr_type_alu);
         nir_instr_as_alu(instr)->def.bit_size = 16;
      }
   }

   /* Phase 2: rewrite any remaining 32-bit (external) sources of web
    * passthrough nodes to 16-bit equivalents. */
   for (unsigned i = 0; i < web.num_nodes; ++i) {
      nir_instr *instr = web.nodes[i];
      if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->src.ssa->bit_size == 32) {
               nir_def *n16 =
                  materialize_narrow_external_src(nir, psrc->src.ssa);
               nir_src_rewrite(&psrc->src, n16);
            }
         }
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_srcs; ++s) {
            if (alu->src[s].src.ssa->bit_size == 32) {
               nir_def *n16 =
                  materialize_narrow_external_src(nir, alu->src[s].src.ssa);
               nir_src_rewrite(&alu->src[s].src, n16);
            }
         }
      }
   }

   /* Phase 3: convert exit f2f16 / f2fmp instructions into 16-bit movs. */
   for (unsigned i = 0; i < web.num_exits; ++i) {
      nir_alu_instr *alu = web.exits[i];
      alu->op = nir_op_mov;
      alu->fp_math_ctrl = nir_op_valid_fp_math_ctrl(alu->op, alu->fp_math_ctrl);
   }

   return true;
}

bool
agx_nir_opt_16bit_tex_returns(nir_shader *nir, bool agx3b, bool m5)
{
   if (!agx3b && !m5)
      return false;

   /* Leave shaders with explicit FP16 float-control rounding or FTZ
    * requirements on the 32-bit + explicit ALU conversion path. AGX3
    * hardware W16 preserves FP16 denorms natively, so DENORM_PRESERVE_FP16
    * is safe. */
   const uint32_t mode = nir->info.float_controls_execution_mode;
   if (nir_get_rounding_mode_from_float_controls(mode, nir_type_float16) !=
       nir_rounding_mode_undef)
      return false;
   if (nir_is_denorm_flush_to_zero(mode, 16))
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (!impl->function->is_entrypoint) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_ssa_defs(impl);
      const unsigned orig_ssa_alloc = impl->ssa_alloc;
      if (orig_ssa_alloc == 0) {
         nir_no_progress(impl);
         continue;
      }

      void *mem_ctx = ralloc_context(NULL);
      BITSET_WORD *visited =
         rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(orig_ssa_alloc));
      BITSET_WORD *in_web =
         rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(orig_ssa_alloc));
      uint16_t *node_id = ralloc_array(mem_ctx, uint16_t, orig_ssa_alloc);

      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            impl_progress |= try_narrow_tex_web(
               nir, nir_instr_as_tex(instr), agx3b, m5, visited, in_web,
               orig_ssa_alloc, node_id);
         }
      }

      ralloc_free(mem_ctx);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
