/*
 * Copyright 2023 Valve Corporation
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_lanes.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_native_descriptor.h"
#include "agx_nir_texture.h"
#include "glsl_types.h"
#include "libagx.h"
#include "nir_builder_opcodes.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/set.h"

struct agx_texture_lower_options {
   enum agx_descriptor_generation descriptor_generation;
   bool gen9;
   bool gen10;
   /* G18G (AGX_NIR_TEXTURE_GENERATION_G18G): Gen10 plus the forms the J873
    * GL 4.6 campaign qualified. */
   bool g18g;
   bool buffer_metadata;
   /* AGX_NIR_TEXTURE_IMAGE_SIDEBAND: Gen10 image atomics read their
    * addressing word after the texture/PBE pair, not from the PBE. */
   bool image_sideband;
   bool level_zero_extent;
   agx_buffer_texture_metadata_cb buffer_metadata_cb;
   /* G17P texel fetches need explicit view-bounds checks (image robustness). */
   bool robust_texel_fetch;
   /* AGX_NIR_TEXTURE_HW_TXF_BOUNDS: hardware enforces view bounds and
    * missing-alpha one on integer texelFetch (agx_chip_hw_texel_fetch_bounds);
    * saturate wide layer, LOD and sample indices before 16-bit narrowing and
    * validate nonzero LODs and multisample indices against the view. */
   bool hw_txf_bounds;
   /* Set by lower_regular_texture when a post-fetch zero-OOB bcsel was fused
    * into g17p_txf_oob, so lower_texture() cleans up the dead bcsel. */
   bool fused_txf_oob;
   /* Offset between a sparse resource's read/write mapping and its read-only
    * alias; see agx_device::sparse_ro_offset.  The residency map is indexed
    * from the primary mapping, so a descriptor that addresses the alias has
    * to have it taken back off.  Masking is a no-op for a descriptor that
    * already names the primary mapping, which is what hk_buffer_view.c emits
    * on G17P, so the same code covers both. */
   uint64_t sparse_ro_offset;

   /* Mask an ordinary (non-sparse-opcode) texel-buffer read of a sparse
    * residency buffer to zero when its page is unbound.  The descriptor names
    * the primary mapping, so nothing else delivers
    * sparseResidencyNonResidentStrict for these reads when unbound pages map
    * the shared scratch page instead of staying unmapped under soft faults. */
   bool sparse_buffer_residency;

   /* Guard storage texel buffer stores and atomics against unbound sparse
    * pages when unbound pages are unmapped under soft faults, so dropped
    * writes cannot allocate dirty cache lines visible to subsequent reads. */
   bool sparse_buffer_residency_stores;

   /* Omit the raw-memory fallback for > 2^28-element integer texel buffers. */
   bool no_long_buffer;

   /* Fallback bindless_image_{load,sparse_load,store} intrinsics already
    * wrapped in a raw-memory fast-path if/else by lower_buffer_image_raw(),
    * mapped to their preloaded buffer size (or NULL when ACCESS_IN_BOUNDS). */
   struct hash_table *raw_buffer_fallbacks;

   /* Bindless 2D R32 image atomics whose descriptor handle is uniform at the
    * atomic use block, collected once via nir_divergence_analysis() before
    * lower_agx3_bindless_image_atomic() mutates control flow. */
   struct set *uniform_2d_r32_atomics;

   /* Per-function-impl nir_unsigned_upper_bound() cache, owned by the pass
    * wrapper around each per-impl invocation. */
   struct hash_table **ranges;
};

static struct hash_table *
texture_ensure_ranges(struct hash_table **ranges)
{
   if (!*ranges)
      *ranges = _mesa_pointer_hash_table_create(NULL);
   return *ranges;
}

static bool
scalar_fits_u16(nir_shader *s, struct hash_table **ranges, nir_scalar val)
{
   if (val.def->bit_size <= 16)
      return true;
   if (val.def->bit_size > 32)
      return false;
   if (nir_scalar_is_const(val))
      return nir_scalar_as_uint(val) <= UINT16_MAX;
   if (!ranges)
      return false;
   return nir_unsigned_upper_bound(s, texture_ensure_ranges(ranges), val) <=
          UINT16_MAX;
}

/* Lower a sampled array layer converted directly from an integer or boolean
 * (float(u), float(i), float(b)) back to an unsigned 32-bit layer without the
 * float round-trip (fround_even + fmax(0) + fmin(65535) + f2u32).
 *
 * When skip_layer_clamp is true (Gen9/Gen10), the float path saturates
 * negative values to 0 and values >= 65536 to 65535, which matches integer
 * clamping bit-for-bit for all 8/16/32-bit inputs because IEEE-754 float32
 * conversion is monotonic and exact on [0, 65535] (every integer >= 65536
 * converts to >= 65536.0f and every negative integer converts to <= -1.0f).
 *
 * When skip_layer_clamp is false (AGX2), the result feeds a 32-bit umin
 * against (nr_layers - 1), so only inputs represented exactly in float32
 * (unsigned <= 2^24, or signed in [-32768, 32767] / [0, 2^24]) bypass the
 * float conversion.
 */
static nir_def *
try_lower_int_array_layer(nir_builder *b, nir_scalar layer_scalar,
                          bool skip_layer_clamp, struct hash_table **ranges)
{
   if (nir_scalar_is_alu(layer_scalar)) {
      const nir_op r_op = nir_scalar_alu_op(layer_scalar);
      if (r_op == nir_op_fround_even || r_op == nir_op_ffloor ||
          r_op == nir_op_ftrunc || r_op == nir_op_fceil) {
         layer_scalar =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(layer_scalar, 0));
      }
   }

   if (!nir_scalar_is_alu(layer_scalar))
      return NULL;

   const nir_op op = nir_scalar_alu_op(layer_scalar);
   if (op == nir_op_b2f32) {
      nir_scalar src =
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(layer_scalar, 0));
      if (src.def->bit_size != 1)
         return NULL;
      return nir_b2i32(b, nir_channel(b, src.def, src.comp));
   }

   if (op != nir_op_u2f32 && op != nir_op_i2f32)
      return NULL;

   nir_scalar src =
      nir_scalar_chase_movs(nir_scalar_chase_alu_src(layer_scalar, 0));
   const unsigned bits = src.def->bit_size;
   if (bits < 8 || bits > 32)
      return NULL;

   uint32_t ub;
   if (nir_scalar_is_const(src)) {
      ub = (uint32_t)nir_scalar_as_uint(src);
   } else if (ranges) {
      ub = nir_unsigned_upper_bound(b->shader, texture_ensure_ranges(ranges),
                                    src);
   } else {
      ub = bits == 32 ? UINT32_MAX : (1u << bits) - 1u;
   }

   if (op == nir_op_u2f32) {
      if (bits <= 16 || ub <= UINT16_MAX)
         return nir_u2uN(b, nir_channel(b, src.def, src.comp), 32);
      if (skip_layer_clamp)
         return nir_umin_imm(b, nir_channel(b, src.def, src.comp), UINT16_MAX);
      if (ub <= (1u << 24))
         return nir_u2uN(b, nir_channel(b, src.def, src.comp), 32);
      return NULL;
   }

   /* op == nir_op_i2f32 */
   const uint32_t smax = (1u << (bits - 1)) - 1u;
   if (ub <= smax) {
      /* Provably non-negative: signed value equals unsigned value. */
      if (bits <= 16 || ub <= UINT16_MAX)
         return nir_u2uN(b, nir_channel(b, src.def, src.comp), 32);
      if (skip_layer_clamp)
         return nir_umin_imm(b, nir_channel(b, src.def, src.comp), UINT16_MAX);
      if (ub <= (1u << 24))
         return nir_u2uN(b, nir_channel(b, src.def, src.comp), 32);
      return NULL;
   }

   /* May be negative: clamp negatives to 0, and saturate > 65535 when needed. */
   if (bits <= 16) {
      nir_def *val32 = nir_i2iN(b, nir_channel(b, src.def, src.comp), 32);
      return nir_imax_imm(b, val32, 0);
   }

   if (skip_layer_clamp) {
      nir_def *val32 = nir_channel(b, src.def, src.comp);
      return nir_umin_imm(b, nir_imax_imm(b, val32, 0), UINT16_MAX);
   }

   return NULL;
}

static_assert(AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET ==
                 AGX_NATIVE_DESCRIPTOR_AGX3_SIZE,
              "AGX3 storage texture/PBE spacing must match layout helper");

static inline bool
buffer_uses_sideband_metadata(const struct agx_texture_lower_options *options)
{
   return options && (options->gen9 || options->buffer_metadata);
}

static nir_def *
storage_field_from_pbe(nir_builder *b, nir_def *pbe_desc,
                       enum agx_descriptor_generation generation,
                       unsigned offset)
{
   const struct agx_storage_descriptor_layout layout =
      agx_storage_descriptor_layout(generation);
   assert(layout.pbe > layout.texture);
   return nir_iadd_imm(b, pbe_desc,
                       (int)layout.texture + (int)offset - (int)layout.pbe);
}

static nir_def *
load_buffer_metadata(nir_builder *b, nir_def *descriptor, unsigned offset,
                     unsigned bits)
{
   return nir_load_global_constant(b, 1, bits,
      nir_iadd_imm(b, descriptor, offset), .align_mul = bits / 8);
}

static nir_def *
load_buffer_view_size(nir_builder *b, nir_def *tex_desc, bool buffer_metadata,
                      const struct agx_texture_lower_options *options)
{
   assert(options != NULL);
   if (buffer_metadata) {
      return load_buffer_metadata(b, tex_desc,
                                  AGX_G17P_BUFFER_TEXTURE_SIZE_OFFSET, 32);
   } else if (options->gen10) {
      /* Gallium's Gen10 buffer texture keeps its element count in the
       * descriptor's last word on M5 (agx_pack_texture), where Gen10 leaves it
       * free; Gen10 has no G17P metadata record. G18G does not populate this
       * word and relies on Gallium's nir_lower_robust_access() pass (plus
       * ACCESS_IN_BOUNDS) and stage-uniform buffer sizes instead.
       * options->g18g cannot assert that here because Gallium sets it for all
       * HAL300 chips, including M5.
       */
      return load_buffer_metadata(b, tex_desc,
                                  AGX_GEN10_BUFFER_TEXTURE_SIZE_OFFSET, 32);
   } else {
      return nir_channel(
         b,
         libagx_txs(b, tex_desc, nir_imm_intN_t(b, 0, 16), nir_imm_int(b, 1),
                    nir_imm_bool(b, true), nir_imm_bool(b, false),
                    nir_imm_bool(b, false), nir_imm_bool(b, false),
                    nir_imm_bool(b, false)),
         0);
   }
}

static nir_def *
apply_buffer_tail_offset(nir_builder *b, nir_def *desc, nir_def *tex_desc,
                         nir_def *coord, bool buffer_metadata,
                         const struct agx_texture_lower_options *options,
                         bool is_pbe)
{
   assert(options != NULL);
   if (buffer_metadata) {
      return nir_iadd(b, coord,
                      load_buffer_metadata(
                         b, tex_desc, AGX_G17P_BUFFER_TEXTURE_TAIL_OFFSET, 32));
   } else if (options->gen10) {
      /* Native Gen10 descriptors have no software tail offset field
       * (agx_native_texture_supported enforces buffer_tail_offset == 0). */
      return coord;
   } else if (is_pbe) {
      return libagx_buffer_image_offset(b, desc, coord);
   } else {
      return libagx_buffer_texture_offset(b, desc, coord);
   }
}

/*
 * Map an out-of-bounds 1D buffer coordinate to an out-of-bounds coordinate for
 * hardware robustness2 semantics. Must run after applying any buffer tail
 * offset (so a nonzero offset cannot wrap -1 back into the view or a shared
 * texel window) and before coords_for_buffer_texture().
 *
 * -1 (0xFFFFFFFF) remaps to (16383, 262143) = (0x3FFF, 0x3FFFF). Both AGX2
 * (agx_emit_image_store) and AGX3 (imgwci) pack 32-bit coordinates, and
 * 0x3FFFF has all low 18 bits set so any unsigned hardware truncation to >= 15
 * bits still yields a row >= 32767 (65535 at 16 bits), strictly past
 * AGX_TEXTURE_BUFFER_MAX_HEIGHT (16384) on every generation.
 */
static nir_def *
buffer_coord_with_oob(nir_builder *b, nir_def *coord, nir_def *oob)
{
   return oob ? nir_bcsel(b, oob, nir_imm_int(b, -1), coord) : coord;
}

/* Residency flags are inverted from NIR */
#define AGX_RESIDENT (0)

static bool
fence_image(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_after_instr(&intr->instr);

   /* If the image is write-only, there is no fencing needed */
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_NON_READABLE)) {
      return false;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
      /* 64-bit atomic image stores lower to global memory and are fenced via
       * fence_image_atomics() instead of PBE->tex. */
      if (nir_src_bit_size(intr->src[3]) == 64 &&
          (nir_intrinsic_access(intr) & ACCESS_ATOMIC))
         return false;
      nir_fence_pbe_to_tex_agx(b);
      return true;

   default:
      return false;
   }
}

static bool
is_image_atomic(const nir_intrinsic_instr *intr, const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap:
      return true;
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
      return nir_src_bit_size(intr->src[3]) == 64 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   default:
      return false;
   }
}

/* What a pending image atomic must be fenced ahead of, as
 * hk_nir_opt_dead_tex_fences() counts fence consumers: a texture read, an
 * image access through the texture or PBE path, a call, a barrier, interlock
 * or ray query that hands the atomic to other invocations or memory paths,
 * and a terminate, after which the invocation never reaches the end-of-shader
 * fence. Not load_from_texture_handle_agx: it reads a descriptor, which an
 * image atomic never writes, and it precedes every lowered atomic.
 */
static bool
needs_atomic_fence(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex || instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_store_block_agx:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_generate_intersection:
   case nir_intrinsic_rq_load:
      return true;
   default:
      return false;
   }
}

/*
 * Image atomics are lowered to global memory, while image loads and stores go
 * through the texture and PBE paths. The fence orders an atomic before a
 * later texture-path access of the same invocation, a barrier or interlock
 * that passes it to another invocation, or the shader's end. So fence before
 * the first of those that an atomic can reach without passing a fence, not
 * after every atomic, and ahead of an if or loop containing one rather than
 * in each of its paths: FSR 2 scatters four depth atomics per pixel and
 * writes one image afterwards.
 *
 * Walks block from pending, inserting the fences if inserted is non-NULL, and
 * returns whether an unfenced atomic reaches its end.
 */
struct agx_raw_buffer_fence_info {
   /* Raw device-memory stores (store_global / libagx_buffer_raw_store) emitted
    * for storage texel buffers; ordered against later texture/PBE ops via
    * fence_mem_to_tex_agx just like image atomics. */
   struct set *mem_writes;
   /* Raw device-memory helper calls (libagx_buffer_raw_load) that stay in the
    * device-memory cache domain and do not need a mem->tex fence. */
   struct set *mem_reads;
   /* Raw-vs-2D buffer-image splits whose else branch is the cold 2D fallback:
    * never hoist fence_mem_to_tex_agx ahead of the if onto the hot raw path. */
   struct set *no_hoist_ifs;
};

static bool
needs_atomic_fence_for(const nir_instr *instr,
                       const struct agx_raw_buffer_fence_info *info)
{
   if (info &&
       ((info->mem_writes && _mesa_set_search(info->mem_writes, instr)) ||
        (info->mem_reads && _mesa_set_search(info->mem_reads, instr))))
      return false;
   return needs_atomic_fence(instr);
}

static bool cf_list_needs_atomic_fence(struct exec_list *cf_list,
                                       const struct agx_raw_buffer_fence_info *info);

static bool
cf_needs_atomic_fence(nir_cf_node *node,
                      const struct agx_raw_buffer_fence_info *info)
{
   switch (node->type) {
   case nir_cf_node_block:
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (needs_atomic_fence_for(instr, info))
            return true;
      }
      return false;
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      if (cf_list_needs_atomic_fence(&nif->then_list, info))
         return true;
      if (info && info->no_hoist_ifs && _mesa_set_search(info->no_hoist_ifs, nif))
         return false;
      return cf_list_needs_atomic_fence(&nif->else_list, info);
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      return cf_list_needs_atomic_fence(&loop->body, info) ||
             cf_list_needs_atomic_fence(&loop->continue_list, info);
   }
   default:
      UNREACHABLE("unexpected cf_node type");
   }
}

static bool
cf_list_needs_atomic_fence(struct exec_list *cf_list,
                           const struct agx_raw_buffer_fence_info *info)
{
   foreach_list_typed(nir_cf_node, child, node, cf_list) {
      if (cf_needs_atomic_fence(child, info))
         return true;
   }
   return false;
}

static bool
atomic_pending_after(nir_block *block, bool pending, nir_intrin_filter_cb atomic,
                     const struct agx_raw_buffer_fence_info *info,
                     bool *inserted)
{
   nir_foreach_instr(instr, block) {
      if ((instr->type == nir_instr_type_intrinsic &&
           atomic(nir_instr_as_intrinsic(instr), NULL)) ||
          (info && info->mem_writes &&
           _mesa_set_search(info->mem_writes, instr))) {
         pending = true;
      } else if (pending && needs_atomic_fence_for(instr, info)) {
         if (inserted) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_fence_mem_to_tex_agx(&b);
            *inserted = true;
         }
         pending = false;
      }
   }

   /* Fence once ahead of an if or loop that needs it, rather than in each of
    * its paths. */
   nir_cf_node *next = nir_cf_node_next(&block->cf_node);
   if (pending && next && cf_needs_atomic_fence(next, info)) {
      if (inserted) {
         nir_builder b = nir_builder_at(nir_after_block_before_jump(block));
         nir_fence_mem_to_tex_agx(&b);
         *inserted = true;
      }
      pending = false;
   }

   return pending;
}

static bool
impl_has_matching_intrinsic(nir_function_impl *impl,
                            nir_intrin_filter_cb filter,
                            const struct agx_raw_buffer_fence_info *info)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if ((instr->type == nir_instr_type_intrinsic &&
              filter(nir_instr_as_intrinsic(instr), NULL)) ||
             (info && info->mem_writes &&
              _mesa_set_search(info->mem_writes, instr)))
            return true;
      }
   }
   return false;
}

static bool
fence_image_atomics_ex(nir_shader *s, nir_intrin_filter_cb atomic,
                       const struct agx_raw_buffer_fence_info *info)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      if (!impl_has_matching_intrinsic(impl, atomic, info)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index);
      BITSET_WORD *out = BITSET_RZALLOC(NULL, impl->num_blocks);

      /* Whether an unfenced atomic can reach each block's end; blocks are in
       * program order, so this settles after one pass per loop nesting. */
      for (bool changed = true; changed;) {
         changed = false;
         nir_foreach_block(block, impl) {
            bool in = false;
            nir_foreach_pred(pred, block)
               in |= BITSET_TEST(out, pred->index);

            bool o = atomic_pending_after(block, in, atomic, info, NULL);
            if (o && !BITSET_TEST(out, block->index)) {
               BITSET_SET(out, block->index);
               changed = true;
            }
         }
      }

      bool p = false;
      nir_foreach_block(block, impl) {
         bool in = false;
         nir_foreach_pred(pred, block)
            in |= BITSET_TEST(out, pred->index);

         /* A later dispatch or render pass may read the image through the
          * texture path; hk_nir_opt_dead_tex_fences() drops this fence where
          * the command stream orders that already. */
         if (atomic_pending_after(block, in, atomic, info, &p) &&
             block->successors[0] == impl->end_block) {
            nir_builder b = nir_builder_at(nir_after_block_before_jump(block));
            nir_fence_mem_to_tex_agx(&b);
            p = true;
         }
      }

      ralloc_free(out);
      progress |= nir_progress(p, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
fence_image_atomics(nir_shader *s, nir_intrin_filter_cb atomic)
{
   return fence_image_atomics_ex(s, atomic, NULL);
}

static nir_def *
texture_descriptor_ptr(nir_builder *b, nir_tex_instr *tex)
{
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   assert(handle_idx >= 0 && "must be bindless");
   return nir_load_from_texture_handle_agx(b, tex->src[handle_idx].src.ssa);
}

static nir_def *
buffer_texture_descriptor_ptr(nir_builder *b, nir_tex_instr *tex,
                                const struct agx_texture_lower_options *options)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF && options &&
       options->buffer_metadata_cb)
      return options->buffer_metadata_cb(b, tex);
   return texture_descriptor_ptr(b, tex);
}

static bool
bound_image_atomic(const nir_intrinsic_instr *intr, const void *data)
{
   return (intr->intrinsic == nir_intrinsic_image_atomic ||
           intr->intrinsic == nir_intrinsic_image_atomic_swap) &&
          intr->def.bit_size == 32;
}

/* Gallium G18 supplies explicit view metadata at binding lowering. Preserve
 * the same fences as the later image lowering before removing the atomics. */
bool
agx_nir_lower_bound_image_atomics(nir_shader *s)
{
   fence_image_atomics(s, bound_image_atomic);
   return nir_lower_image_atomics_to_global(s, bound_image_atomic, NULL);
}

static bool
bound_ms_image_store(const nir_intrinsic_instr *intr, const void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_store ||
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_MS ||
       intr->src[3].ssa->bit_size != 32)
      return false;

   switch (nir_intrinsic_format(intr)) {
   case PIPE_FORMAT_NONE:
      /* Formatless writes use the actual bound view's raw32 block size.
       * The Gallium metadata validator rejects packed/normalized formats
       * until their conversion lowering is implemented. */
      return true;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
      return true;
   default:
      return false;
   }
}

static bool
lower_bound_ms_image_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!bound_ms_image_store(intr, NULL))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   enum pipe_format format = nir_intrinsic_format(intr);
   unsigned components = util_format_get_blocksize(format) / 4;
   nir_def *address = nir_image_texel_address(
      b, 64, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
      .image_dim = GLSL_SAMPLER_DIM_MS,
      .image_array = nir_intrinsic_image_array(intr), .format = format,
      .access = nir_intrinsic_access(intr));
   nir_intrinsic_set_range_base(nir_def_as_intrinsic(address),
                                nir_intrinsic_range_base(intr));
   if (format == PIPE_FORMAT_NONE) {
      nir_def *bytes = nir_load_image_block_size_agx(b, intr->src[0].ssa);
      /* R/RG/RGBA raw32 views occupy 4/8/16 bytes. Never write unused
       * components into the adjacent pixel or sample. The view may change
       * between dispatches without recompiling this formatless program. */
      for (unsigned c = 0; c < 4; ++c) {
         nir_push_if(b, nir_uge_imm(b, bytes, (c + 1) * 4));
         nir_store_global(b, nir_channel(b, intr->src[3].ssa, c),
                          nir_iadd_imm(b, address, c * 4), .align_mul = 4,
                          .write_mask = 1, .access = nir_intrinsic_access(intr));
         nir_pop_if(b, NULL);
      }
   } else {
      nir_store_global(b, nir_trim_vector(b, intr->src[3].ssa, components), address,
                       .align_mul = 4, .write_mask = BITFIELD_MASK(components),
                       .access = nir_intrinsic_access(intr));
   }
   if (!(nir_intrinsic_access(intr) & ACCESS_NON_READABLE))
      nir_fence_mem_to_tex_agx(b);

   b->shader->info.use_lowered_image_to_global = true;
   nir_instr_remove(&intr->instr);
   return true;
}

bool
agx_nir_lower_bound_ms_image_stores(nir_shader *s)
{
   /* Raw memory lacks the image hardware's bounds checks. Guard coordinates
    * and the sample index before removing the image operation, regardless
    * of whether the GL context requested robust buffer access. */
   bool progress = nir_lower_robust_access(s, bound_ms_image_store, NULL);
   return nir_shader_intrinsics_pass(s, lower_bound_ms_image_store,
                                     nir_metadata_none, NULL) || progress;
}

static bool
has_nonzero_lod(nir_tex_instr *tex)
{
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (idx < 0)
      return false;

   nir_src src = tex->src[idx].src;
   return !(nir_src_is_const(src) && nir_src_as_uint(src) == 0);
}

/*
 * The robustImageAccess2 value of an invalid read on G17P: zero, with a one
 * alpha when the bound view's format has none, which its Gen9 texture
 * descriptor records as a constant-one alpha swizzle.
 */
static nir_def *
g17p_robust_oob_value(nir_builder *b, nir_def *texture_descriptor,
                      nir_alu_type dest_type, unsigned num_components,
                      unsigned bit_size, nir_def *zero_oob)
{
   nir_def *zero = nir_imm_zero(b, num_components, bit_size);
   if (num_components != 4)
      return zero;

   nir_def *one = nir_alu_type_get_base_type(dest_type) == nir_type_float
                     ? nir_imm_floatN_t(b, 1.0, bit_size)
                     : nir_imm_intN_t(b, 1, bit_size);
   nir_def *alpha_one = libagx_image_oob_alpha_one_gen9(b, texture_descriptor);
   if (zero_oob)
      alpha_one = nir_iand(b, alpha_one, nir_inot(b, zero_oob));
   return nir_vector_insert_imm(
      b, zero, nir_bcsel(b, alpha_one, one, nir_channel(b, zero, 3)), 3);
}

/* Match a sole-use same-block bcsel(zero_oob, 0, tex) after a texel fetch,
 * such as hk_nir_lower_image_view_min_lod's integer minLod guard, whose
 * scalar bool predicate already dominates tex. Fusing zero_oob into
 * g17p_txf_oob avoids emitting a second 4-channel bcsel after the fetch while
 * preserving all-zero results (including alpha=0) whenever zero_oob is true. */
static nir_alu_instr *
match_txf_zero_oob_bcsel(nir_tex_instr *tex)
{
   if (!list_is_singular(&tex->def.uses))
      return NULL;

   nir_src *use = list_first_entry(&tex->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return NULL;
   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type != nir_instr_type_alu ||
       parent->block != tex->instr.block)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(parent);
   if (alu->op != nir_op_bcsel ||
       alu->def.num_components != tex->def.num_components ||
       alu->def.bit_size != tex->def.bit_size)
      return NULL;

   if (alu->src[0].src.ssa->bit_size != 1 ||
       alu->src[0].src.ssa->num_components != 1)
      return NULL;
   if (alu->src[2].src.ssa != &tex->def)
      return NULL;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      if (alu->src[0].swizzle[c] != 0 || alu->src[2].swizzle[c] != c)
         return NULL;
   }

   nir_const_value *zero = nir_src_as_const_value(alu->src[1].src);
   if (!zero)
      return NULL;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      if (nir_const_value_as_uint(zero[alu->src[1].swizzle[c]],
                                  alu->def.bit_size) != 0)
         return NULL;
   }

   nir_instr *cond_instr = nir_def_instr(alu->src[0].src.ssa);
   if (cond_instr->block == tex->instr.block) {
      for (nir_instr *it = &tex->instr; it && it != &alu->instr;
           it = nir_instr_next(it)) {
         if (it == cond_instr)
            return NULL;
      }
      if (cond_instr == &alu->instr)
         return NULL;
   }

   return alu;
}

static bool
lower_tex_crawl(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   b->cursor = nir_before_instr(instr);

   if (tex->op != nir_texop_txs && tex->op != nir_texop_texture_samples &&
       tex->op != nir_texop_query_levels)
      return false;

   const struct agx_texture_lower_options *options = data;
   nir_def *ptr = buffer_texture_descriptor_ptr(b, tex, options);
   unsigned nr_comps = tex->def.num_components;
   assert(nr_comps <= 3);

   int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const bool lod_is_zero =
      lod_idx < 0 ||
      nir_scalar_is_zero(nir_scalar_resolved(tex->src[lod_idx].src.ssa, 0));

   const unsigned comps_read = nir_def_components_read(&tex->def);
   const bool extent_1d =
      tex->sampler_dim == GLSL_SAMPLER_DIM_1D &&
      ((!tex->is_array && nr_comps == 1) ||
       (tex->is_array && nr_comps == 2 && !(comps_read & BITFIELD_BIT(1))));
   const bool extent_2d_like =
      (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) &&
      ((!tex->is_array && nr_comps == 2) ||
       (tex->is_array && nr_comps == 3 && !(comps_read & BITFIELD_BIT(2))));
   const bool extent_3d_xy =
      tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array &&
      nr_comps == 3 && !(comps_read & BITFIELD_BIT(2));

   nir_def *res;
   const bool gen9 = options && options->gen9;
   if (tex->op == nir_texop_txs && tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      res = load_buffer_view_size(b, ptr, buffer_uses_sideband_metadata(options),
                                  options);
   } else if (options && options->level_zero_extent && tex->op == nir_texop_txs &&
              (extent_1d || extent_2d_like || extent_3d_xy)) {
      /* Word 7 (AGX_GEN10_IMAGE_EXTENT_OFFSET) holds the view's level-zero
       * (width, height) packed as two u16s, or zero for a null descriptor.
       * Any valid Vulkan view has width, height in [1, 32768] and
       * first_level + lod < 32, so minifying the packed level-zero extent
       * matches max(width >> (first_level + lod), 1) while guarding null
       * descriptors when lod != 0. */
      nir_def *extent =
         load_buffer_metadata(b, ptr, AGX_GEN10_IMAGE_EXTENT_OFFSET, 32);
      nir_def *w = nir_iand_imm(b, extent, 0xffff);
      nir_def *h = NULL;
      if (!extent_1d) {
         h = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE
                ? w
                : nir_ushr_imm(b, extent, 16);
      }

      if (!lod_is_zero) {
         nir_def *lod32 = nir_u2u32(b, tex->src[lod_idx].src.ssa);
         nir_def *is_null = nir_ieq_imm(b, extent, 0);
         nir_def *zero = nir_imm_int(b, 0);
         nir_def *one = nir_imm_int(b, 1);
         w = nir_bcsel(b, is_null, zero,
                       nir_umax(b, nir_ushr(b, w, lod32), one));
         if (h) {
            h = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE
                   ? w
                   : nir_bcsel(b, is_null, zero,
                               nir_umax(b, nir_ushr(b, h, lod32), one));
         }
      }

      if (extent_1d) {
         res = nr_comps == 2 ? nir_vec2(b, w, nir_undef(b, 1, 32)) : w;
      } else {
         res = nr_comps == 3 ? nir_vec3(b, w, h, nir_undef(b, 1, 32))
                             : nir_vec2(b, w, h);
      }
   } else if (gen9 && tex->op == nir_texop_txs) {
      nir_def *lod = lod_is_zero ? nir_imm_intN_t(b, 0, 16)
                                 : nir_u2u16(b, tex->src[lod_idx].src.ssa);
      res = libagx_txs_gen9(b, ptr, lod, nir_imm_int(b, nr_comps),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_1D),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_2D),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE),
                    nir_imm_bool(b, tex->is_array));
   } else if (gen9 && tex->op == nir_texop_query_levels) {
      res = libagx_texture_levels_gen9(b, ptr);
   } else if (gen9 && tex->op == nir_texop_texture_samples) {
      res = libagx_texture_samples_gen9(b, ptr);
   } else if (options && options->gen10 && tex->op == nir_texop_txs) {
      nir_def *lod = lod_is_zero ? nir_imm_intN_t(b, 0, 16)
                                 : nir_u2u16(b, tex->src[lod_idx].src.ssa);
      res = libagx_txs_gen10(b, ptr, lod, nir_imm_int(b, nr_comps),
                           nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_1D),
                           nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_2D),
                           nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE),
                           nir_imm_bool(b, tex->is_array));
   } else if (options && options->gen10 && tex->op == nir_texop_query_levels) {
      res = libagx_texture_levels_gen10(b, ptr);
   } else if (options && options->gen10 && tex->op == nir_texop_texture_samples) {
      res = libagx_texture_samples_gen10(b, ptr);
   } else if (tex->op == nir_texop_txs) {
      nir_def *lod = lod_is_zero ? nir_imm_intN_t(b, 0, 16)
                                 : nir_u2u16(b, tex->src[lod_idx].src.ssa);
      res =
         libagx_txs(b, ptr, lod, nir_imm_int(b, nr_comps),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_BUF),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_1D),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_2D),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE),
                    nir_imm_bool(b, tex->is_array));
   } else if (tex->op == nir_texop_query_levels) {
      res = libagx_texture_levels(b, ptr);
   } else {
      res = libagx_texture_samples(b, ptr);
   }

   nir_def_rewrite_uses(&tex->def, nir_trim_vector(b, res, nr_comps));
   nir_instr_remove(instr);
   return true;
}

/*
 * Is the page backing one texel of a sparse texel buffer bound?
 *
 * `element` is the access's coordinate in the view, which counts from the
 * view's exact address (AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET) without the
 * texture's tail offset.  The descriptor carries the
 * residency map's page number and the view's element size, and the map heads
 * with the resource's base address and its page count, so the lookup is three
 * constant loads and a bit test.
 *
 * Call it only where `has_map` holds. Out-of-bounds is the caller's business:
 * hardware robustness already returns a defined zero texel for it.
 */
static nir_def *
buffer_texel_resident(nir_builder *b, nir_def *desc, nir_def *sparse,
                      nir_def *element,
                      const struct agx_texture_lower_options *options)
{
   nir_def *map_page =
      nir_ushr_imm(b, sparse, AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT);
   nir_def *elsize_log2 =
      nir_iand_imm(b, sparse, AGX_G17P_BUFFER_TEXTURE_SPARSE_ELSIZE_MASK);

   /* Callers guard this helper with a dont_flatten `if (has_map)`. Do not mark
    * the map header loads ACCESS_CAN_SPECULATE: conditional simplification
    * folds `has_map` to true inside the branch (stripping any inner zero-page
    * select), so ACCESS_CAN_SPECULATE would let preamble/LICM hoist a raw
    * `map_page << 14` load (VA 0x0 for ordinary non-sparse buffers) out of the
    * branch, causing hard page faults on non-soft-fault targets and spurious
    * VA 0x0 soft faults plus wasted preamble slots under soft faults. Without
    * ACCESS_CAN_SPECULATE, nir_opt_preamble still hoists uniform top-level
    * map headers inside a reconstructed `if (has_map)`. */
   static_assert(AIL_PAGESIZE == (1u << 14), "update the page shift");
   nir_def *map_base = nir_ishl_imm(b, nir_u2u64(b, map_page), 14);
   nir_def *resource_base = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, map_base, AGX_SPARSE_BUFFER_MAP_RESOURCE_BASE_OFFSET),
      .align_mul = 8, .access = ACCESS_CAN_REORDER);
   nir_def *page_count = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, map_base, AGX_SPARSE_BUFFER_MAP_PAGE_COUNT_OFFSET),
      .align_mul = 4, .access = ACCESS_CAN_REORDER);

   nir_def *view_base = nir_iand_imm(
      b, load_buffer_metadata(b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET,
                              64),
      ~options->sparse_ro_offset);
   /* elsize_log2 is 4 bits (0..15; formats use 0..4), so 16 - elsize_log2 is
    * in 1..16 (never 0 or >= 32), and (element >> 16) >> (16 - elsize_log2)
    * yields the exact upper 32 bits of (uint64_t)element << elsize_log2 for
    * all shift counts in 0..15 (including 0 -> 0) without a 64-bit variable
    * shift lowering. */
   nir_def *off_lo = nir_ishl(b, element, elsize_log2);
   nir_def *off_hi = nir_ushr(b, nir_ushr_imm(b, element, 16),
                              nir_isub(b, nir_imm_int(b, 16), elsize_log2));
   nir_def *access =
      nir_iadd(b, view_base, nir_pack_64_2x32_split(b, off_lo, off_hi));
   nir_def *page = nir_ushr_imm(b, nir_isub(b, access, resource_base), 14);
   nir_def *in_range = nir_ult(b, page, nir_u2u64(b, page_count));

   /* When in_range holds, page < page_count <= UINT32_MAX fits in 32 bits, so
    * ((page32 >> 5) + BITMAP_OFFSET / 4) << 2 fits in 30 bits (<= 0x2000000c)
    * with no 64-bit shift or carry, and avoids hoisting a separate 64-bit
    * map_base + BITMAP_OFFSET add (with carry) per sparse buffer into
    * @preamble. */
   static_assert((AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET % 4) == 0 &&
                    AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET <= 64,
                 "bitmap header offset fits in 32-bit word offset");
   nir_def *page32 = nir_u2u32(b, page);
   nir_def *word_idx = nir_iadd_imm(
      b, nir_ushr_imm(b, page32, 5), AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET / 4);
   nir_def *word_addr =
      nir_iadd(b, map_base, nir_u2u64(b, nir_ishl_imm(b, word_idx, 2)));
   nir_def *safe_word_addr = nir_bcsel(
      b, in_range, word_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   nir_def *word = nir_load_global_constant(b, 1, 32, safe_word_addr,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
   /* Test the bit with a variable MASK, not `(word >> (page & 31)) & 1`.
    *
    * That shape is folded by agx_nir_fuse_algebraic_late into
    * ubitfield_extract(word, page, 1) -- nir_opt_algebraic has already
    * dropped the `& 31`, because NIR defines a shift to mask its count --
    * and that fuse pass runs BEFORE agx_nir_lower_algebraic_late, whose
    * lower_sm5_shift is what puts the mask back for AGX, and which covers
    * only ishl/ishr/ushr, never the fused extract.  So the raw page number
    * reaches the hardware as the extract's offset.
    *
    * Confirmed in the compiled NIR (`ubitfield_extract %86, %73, 1` with %73
    * the unmasked page) and on Neo (G17P, A18 Pro): masking the count to
    * 0..15, which NIR cannot remove, passes
    * uniform_texel_buffer_sparse_fetch_size_2_24_r32ui, and masking to 0..31,
    * which it does remove, fails it -- the 16 MB buffer spans 1024 pages, so
    * every page past 31 read back non-resident.  A variable mask keeps the
    * count on an ishl, which lower_sm5_shift does mask.
    */
   nir_def *bit =
      nir_iand(b, word, nir_ishl(b, nir_imm_int(b, 1), nir_iand_imm(b, page32, 31)));

   return nir_iand(b, in_range, nir_ine_imm(b, bit, 0));
}

/*
 * Zero a texel read from an unbound page of a sparse buffer. `sparse` is the
 * descriptor's residency word, and `resident`, if not NULL, receives whether
 * the page is bound. `oob` (or NULL) counts as bound: hardware robustness
 * already returns a defined zero texel there.
 *
 * Few of the buffers that a shader reads are sparse, even in an application
 * that creates some, and every read takes this path once it has. A descriptor
 * without a map -- an ordinary buffer, or a format whose element size is not a
 * power of two -- therefore branches over the lookup and the selects. The
 * branch is uniform for a uniform descriptor. A fetch already ends in a branch
 * on the view's format, so it does not wait for loads any earlier either.
 */
static nir_def *
mask_unbound_buffer_texel(nir_builder *b, nir_def *desc, nir_def *sparse,
                          nir_def *element, nir_def *oob, nir_def *texel,
                          nir_def **resident,
                          const struct agx_texture_lower_options *options)
{
   nir_def *has_map =
      nir_uge_imm(b, sparse, 1u << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT);
   nir_def *always = nir_imm_true(b);
   nir_if *nif = nir_push_if(b, has_map);
   nif->control = nir_selection_control_dont_flatten;

   nir_def *bound =
      buffer_texel_resident(b, desc, sparse, element, options);
   if (oob)
      bound = nir_ior(b, oob, bound);
   nir_def *masked = nir_bcsel(
      b, bound, texel, nir_imm_zero(b, texel->num_components, texel->bit_size));

   nir_pop_if(b, nif);

   if (resident)
      *resident = nir_if_phi(b, bound, always);
   return nir_if_phi(b, masked, texel);
}

static nir_def *
load_buffer_residency_word(nir_builder *b, nir_def *desc)
{
   return load_buffer_metadata(b, desc, AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET,
                               32);
}

/* Whether a write or atomic to `element` of a storage texel buffer targets a
 * resident page. Ordinary buffers (sparse map == 0) branch over the bitmap
 * lookup via a uniform dont_flatten guard and return true. */
static nir_def *
buffer_texel_write_resident(nir_builder *b, nir_def *desc, nir_def *element,
                            const struct agx_texture_lower_options *options)
{
   nir_def *sparse = load_buffer_residency_word(b, desc);
   nir_def *has_map =
      nir_uge_imm(b, sparse, 1u << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT);
   nir_def *always = nir_imm_true(b);
   nir_if *nif = nir_push_if(b, has_map);
   nif->control = nir_selection_control_dont_flatten;

   nir_def *bound =
      buffer_texel_resident(b, desc, sparse, element, options);

   nir_pop_if(b, nif);
   return nir_if_phi(b, bound, always);
}

/* Replace a texel by a value computed from a copy of it. */
static void
replace_buffer_texel(nir_def *texel, nir_def *copy, nir_def *replacement)
{
   nir_def_rewrite_uses(texel, replacement);
   nir_src_rewrite(&nir_def_as_alu(copy)->src[0].src, texel);
}

/*
 * Sparse residency for a texel buffer.
 *
 * A sparse texel fetch on an IMAGE gets its residency code from the hardware,
 * because hk_image_view.c puts the texture descriptor in AGX_IMAGE_MODE_SPARSE
 * and points it at a page table.  A texel BUFFER never gets that treatment:
 * hk_buffer_view.c builds a plain linear 2D texture over the buffer's
 * read-only alias, so the texture unit has nothing to report residency from
 * and answers "resident" for every page, bound or not.  Measured on Neo (G17P,
 * A18 Pro): with the hardware sparse fetch emitted,
 * dEQP-VK.sparse_resources.buffer.texel_buffers.sparse_residency.
 * uniform_texel_buffer_sparse_fetch_size_2_{10,16,24}_r32ui{,_strict} passed
 * only the two size_2_10 cases, whose buffer is a single page and therefore
 * fully resident; every case with an unbound page failed.
 *
 * So take the residency from the same per-page bitmap the sparse SSBO path
 * reads (lower_sparse_buffer_deref() in hk_nir_lower_descriptors.c) and drop
 * the hardware residency request.  That also keeps this shape away from the
 * AGX3 sparse fetch encoder, which refuses it.
 */
static bool
lower_sparse_buffer_texture(nir_builder *b, nir_instr *instr, void *data)
{
   const struct agx_texture_lower_options *options = data;

   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_sparse || tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;

   b->cursor = nir_before_instr(instr);

   nir_def *desc = buffer_texture_descriptor_ptr(b, tex, options);
   nir_def *coord = tex->src[coord_idx].src.ssa;

   nir_def *elements =
      load_buffer_view_size(b, desc, buffer_uses_sideband_metadata(options),
                            options);
   nir_def *oob = nir_uge(b, coord, elements);
   nir_def *sparse = load_buffer_residency_word(b, desc);

   /* Drop the hardware residency request and re-attach ours. The texel is
    * masked here, so lower_buffer_texture() need not look the page up again. */
   const unsigned dense = tex->def.num_components - 1;
   tex->is_sparse = false;
   tex->def.num_components = dense;
   tex->backend_flags |= AGX_TEXTURE_FLAG_BUFFER_RESIDENT;

   b->cursor = nir_after_instr(instr);

   nir_def *copy = nir_mov(b, &tex->def);
   nir_def *resident;
   nir_def *masked = mask_unbound_buffer_texel(b, desc, sparse, coord, oob,
                                               copy, &resident, options);

   /* AGX_RESIDENT is the resident code; agx_nir_lower_texture's
    * is_sparse_texels_resident lowering tests bit 0. */
   nir_def *code = nir_bcsel(b, resident, nir_imm_int(b, AGX_RESIDENT),
                             nir_imm_int(b, AGX_RESIDENT ^ 1));

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < dense; ++i)
      comps[i] = nir_channel(b, masked, i);
   comps[dense] = nir_u2uN(b, code, tex->def.bit_size);

   replace_buffer_texel(&tex->def, copy, nir_vec(b, comps, dense + 1));
   return true;
}

/*
 * Given a 1D buffer texture coordinate, calculate the 2D coordinate vector that
 * will be used to access the linear 2D texture bound to the buffer.
 */
static nir_def *
coords_for_buffer_texture(nir_builder *b, nir_def *coord)
{
   return nir_vec2(b, nir_umod_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH),
                   nir_udiv_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH));
}

uint32_t
agx_texel_buffer_long_kind(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8;
   case PIPE_FORMAT_R8G8_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG8;
   case PIPE_FORMAT_R8G8B8A8_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA8;
   case PIPE_FORMAT_R16_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R16;
   case PIPE_FORMAT_R16G16_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG16;
   case PIPE_FORMAT_R16G16B16A16_UINT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA16;
   case PIPE_FORMAT_R32_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32;
   case PIPE_FORMAT_R32G32_UINT: return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32;
   case PIPE_FORMAT_R32G32B32A32_UINT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32;
   case PIPE_FORMAT_R10G10B10A2_UINT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGB10A2;
   default: return 0;
   }
}

/* Views past 2^28 texels have unsigned integer formats only. An integer access
 * reads one in its own type. A 32-bit float access that declares no format can
 * be bound to one as well: D3D12 translation layers load and store raw 32-bit
 * words as float. It then moves the channel's bits, as the texture unit does
 * for an integer format. */
bool
agx_texel_buffer_access_may_be_long(nir_alu_type type, unsigned bit_size,
                                    enum pipe_format format)
{
   if (nir_alu_type_get_base_type(type) == nir_type_float)
      return bit_size == 32 && format == PIPE_FORMAT_NONE;

   return format == PIPE_FORMAT_NONE || agx_texel_buffer_long_kind(format) != 0;
}

/*
 * Buffer textures are lowered to 2D (1024xN) textures in the driver to access
 * more storage. When lowering, we need to fix up the coordinate accordingly.
 *
 * Furthermore, RGB32 formats are emulated by lowering to global memory access,
 * so to read a buffer texture we generate code that looks like:
 *
 *    if (descriptor->format == RGB32)
 *       return ((uint32_t *) descriptor->address)[x];
 *    else
 *       return txf(texture_as_2d, vec2(x % 1024, x / 1024));
 *
 * A view past 2^28 texels (AGX_G17P_BUFFER_TEXTURE_RAW_LONG_*) and non-sparse
 * identity-swizzle 32-bit uniform texel buffers (R32, RG32, RGBA32) are read
 * from memory as well.
 */
enum agx_buffer_fixed_format {
   AGX_BUFFER_FORMAT_UNKNOWN,
   AGX_BUFFER_FORMAT_HW,
   AGX_BUFFER_FORMAT_HW_OR_LONG,
   AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32,
};

static nir_def *
emit_raw_format_load_ex(nir_builder *b, nir_def *base, nir_def *view_coord,
                        int64_t byte_offset, unsigned format_comps,
                        unsigned eff_read_mask, nir_def *zero, nir_def *one,
                        bool is_storage, enum gl_access_qualifier access,
                        nir_def *oob)
{
   assert(format_comps >= 1 && format_comps <= 4);
   const unsigned active_mask = eff_read_mask & BITFIELD_MASK(format_comps);
   const unsigned load_comps = util_last_bit(active_mask);
   nir_def *loaded = NULL;

   if (load_comps > 0) {
      nir_def *offset;
      switch (format_comps) {
      case 1:
         offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 2);
         break;
      case 2:
         offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 3);
         break;
      case 3:
         /* In-bounds RGB32 buffer indices fit the 32-bit multiply by three,
          * as in libagx_texture_load_rgb32. Keep the address add fully
          * 64-bit.
          */
         offset =
            nir_ishl_imm(b, nir_u2u64(b, nir_imul_imm(b, view_coord, 3)), 2);
         break;
      case 4:
         offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 4);
         break;
      default:
         UNREACHABLE("invalid raw texel buffer component count");
      }

      nir_def *address = nir_iadd(b, base, offset);
      if (byte_offset)
         address = nir_iadd_imm(b, address, byte_offset);
      /* Do not mark ACCESS_CAN_SPECULATE because safety relies on the
       * enclosing in-bounds check or clamped non-empty view coordinate.
       */
      if (is_storage) {
         loaded = nir_load_global(b, load_comps, 32, address, .align_mul = 4,
                                  .access = access);
      } else {
         loaded = nir_load_global_constant(b, load_comps, 32, address,
                                           .align_mul = 4);
      }
   }

   nir_def *comps[4] = {zero, zero, zero, one};
   for (unsigned c = 0; c < load_comps; ++c) {
      nir_def *ch = nir_channel(b, loaded, c);
      comps[c] =
         (oob && (eff_read_mask & (1u << c))) ? nir_bcsel(b, oob, zero, ch) : ch;
   }
   return nir_vec(b, comps, 4);
}

static nir_def *
emit_raw_format_load(nir_builder *b, nir_def *base, nir_def *view_coord,
                     unsigned format_comps, unsigned eff_read_mask,
                     nir_def *zero, nir_def *one, nir_def *oob)
{
   return emit_raw_format_load_ex(b, base, view_coord, 0, format_comps,
                                  eff_read_mask, zero, one, false, 0, oob);
}

static uint32_t
agx_texel_buffer_fast_raw_kind(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_R32;
   case PIPE_FORMAT_R32_FLOAT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT;
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_RG32;
   case PIPE_FORMAT_R32G32_FLOAT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT;
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
   default:
      return AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
   }
}

static unsigned
agx_texel_buffer_fast_raw_comps(uint32_t kind)
{
   switch (kind) {
   case AGX_G17P_BUFFER_TEXTURE_RAW_R32:
   case AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT:
      return 1;
   case AGX_G17P_BUFFER_TEXTURE_RAW_RG32:
   case AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT:
      return 2;
   case AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32:
      return 4;
   default:
      UNREACHABLE("invalid fast raw kind");
   }
}

static nir_def *
is_long_32bit_raw_kind(nir_builder *b, nir_def *kind)
{
   static_assert(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32 ==
                       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32 + 1u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32 ==
                       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32 + 2u,
                 "long 32-bit raw kinds must be contiguous [11..13]");
   return nir_ult_imm(
      b, nir_iadd_imm(b, kind, -(int)AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32), 3);
}

/* Map AGX_G17P_BUFFER_TEXTURE_RAW_LONG_{R32,RG32,RGBA32} onto the matching
 * fast raw 32-bit kinds {RAW_R32, RAW_RG32, RAW_RGBA32}, leaving all other
 * kinds unchanged. Because kind is uniform for a given descriptor, this folds
 * into the shader preamble. */
static nir_def *
remap_long_32bit_raw_kind(nir_builder *b, nir_def *kind)
{
   static_assert(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32 - 12u ==
                       AGX_G17P_BUFFER_TEXTURE_RAW_R32 &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32 - 12u ==
                       AGX_G17P_BUFFER_TEXTURE_RAW_RG32 &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32 ==
                       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32 + 1u,
                 "long 32-bit raw kind remap");
   nir_def *is_long_rgba =
      nir_ieq_imm(b, kind, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32);
   nir_def *is_long_r_rg = nir_ult_imm(
      b, nir_iadd_imm(b, kind, -(int)AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32), 2);
   return nir_bcsel(
      b, is_long_rgba, nir_imm_int(b, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32),
      nir_bcsel(b, is_long_r_rg, nir_iadd_imm(b, kind, -12), kind));
}

static bool
image_buffer_is_float(const nir_intrinsic_instr *intr, bool is_store)
{
   const nir_alu_type t =
      is_store ? nir_intrinsic_src_type(intr) : nir_intrinsic_dest_type(intr);
   if (t != nir_type_invalid)
      return nir_alu_type_get_base_type(t) == nir_type_float;
   const enum pipe_format fmt = nir_intrinsic_format(intr);
   return fmt != PIPE_FORMAT_NONE && util_format_is_float(fmt);
}

static nir_def *
emit_long_raw_oob_value(nir_builder *b, uint32_t format_long_kind,
                        nir_def *long_kind, unsigned eff_read_mask)
{
   if (!(eff_read_mask & 0x8u))
      return nir_imm_zero(b, 4, 32);

   /* RAW_LONG_* views are unsigned-integer only, so a missing .w channel is
    * always integer 1, matching libagx_buffer_raw_load(). */
   static const uint32_t no_alpha_mask =
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8) |
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG8) |
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R16) |
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG16) |
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32) |
      BITFIELD_BIT(AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *oob_a;
   if (format_long_kind) {
      oob_a = (no_alpha_mask & BITFIELD_BIT(format_long_kind))
                 ? nir_imm_int(b, 1)
                 : zero;
   } else {
      oob_a = nir_iand_imm(
         b, nir_ushr(b, nir_imm_int(b, no_alpha_mask), long_kind), 1);
   }
   return nir_vec4(b, zero, zero, zero, oob_a);
}

static void
emit_raw_format_store(nir_builder *b, nir_def *base, nir_def *view_coord,
                      unsigned format_comps, nir_def *val4,
                      enum gl_access_qualifier access,
                      struct set *raw_mem_writes)
{
   assert(format_comps == 1 || format_comps == 2 || format_comps == 4);
   nir_def *offset;
   switch (format_comps) {
   case 1:
      offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 2);
      break;
   case 2:
      offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 3);
      break;
   case 4:
      offset = nir_ishl_imm(b, nir_u2u64(b, view_coord), 4);
      break;
   default:
      UNREACHABLE("invalid raw storage texel buffer component count");
   }

   nir_def *store_val =
      format_comps == 4 ? val4 : nir_trim_vector(b, val4, format_comps);
   nir_intrinsic_instr *st = nir_store_global(
      b, store_val, nir_iadd(b, base, offset),
      .write_mask = BITFIELD_MASK(format_comps), .align_mul = 4,
      .access = access);
   if (raw_mem_writes)
      _mesa_set_add(raw_mem_writes, &st->instr);
}

static void
emit_fast_raw_storage_buffer_store(nir_builder *b, nir_def *base,
                                   nir_def *view_coord, nir_def *kind,
                                   uint32_t fixed_raw_kind, nir_def *val,
                                   enum gl_access_qualifier access,
                                   struct set *raw_mem_writes)
{
   nir_def *val4 = nir_pad_vector_imm_int(b, val, 0, 4);
   if (fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
      emit_raw_format_store(b, base, view_coord,
                            agx_texel_buffer_fast_raw_comps(fixed_raw_kind),
                            val4, access, raw_mem_writes);
      return;
   }

   static_assert((AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u) ==
                    (AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT & 3u) &&
                 (AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u) ==
                    (AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT & 3u) &&
                 (AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u) !=
                    (AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u) &&
                 (AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u) !=
                    (AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 & 3u) &&
                 (AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u) !=
                    (AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 & 3u),
                 "raw texel buffer mod-4 kind dispatch");
   nir_def *kind_mod4 = nir_iand_imm(b, kind, 3u);
   nir_if *r32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u));
   emit_raw_format_store(b, base, view_coord, 1, val4, access, raw_mem_writes);
   nir_push_else(b, r32_if);

   nir_if *rg32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u));
   emit_raw_format_store(b, base, view_coord, 2, val4, access, raw_mem_writes);
   nir_push_else(b, rg32_if);

   emit_raw_format_store(b, base, view_coord, 4, val4, access, raw_mem_writes);

   nir_pop_if(b, rg32_if);
   nir_pop_if(b, r32_if);
}

static nir_def *
emit_raw_default_alpha(nir_builder *b, nir_def *kind)
{
   /* Descriptor format determines default .w (1.0f for float views, 1 for
    * integer views), matching hardware texture fetches even when a shader's
    * access type differs (e.g. float4 loads from an R32_UINT raw buffer).
    * Long raw kinds (>= RAW_LONG_R8) are unsigned-integer only. */
   static_assert(AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT == 5u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT == 7u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT == 8u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 == 9u,
                 "float raw 32-bit kinds must be in [5..8]");
   return nir_bcsel(
      b,
      nir_ult_imm(b,
                  nir_iadd_imm(b, kind,
                               -(int)AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT),
                  AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 -
                     AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT),
      nir_imm_float(b, 1.0f), nir_imm_int(b, 1));
}

static nir_def *
emit_fast_raw_storage_buffer_load(nir_builder *b, nir_def *base,
                                  nir_def *view_coord, nir_def *kind,
                                  uint32_t fixed_raw_kind, bool is_float,
                                  unsigned eff_read_mask,
                                  enum gl_access_qualifier access,
                                  bool allow_long_32)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one =
      fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE
         ? (is_float ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1))
         : emit_raw_default_alpha(b, kind);

   if (!eff_read_mask)
      return nir_vec4(b, zero, zero, zero, one);

   if (fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
      return emit_raw_format_load_ex(
         b, base, view_coord, 0,
         agx_texel_buffer_fast_raw_comps(fixed_raw_kind), eff_read_mask, zero,
         one, true, access, NULL);
   }

   if ((eff_read_mask & ~0x1u) == 0) {
      nir_def *stride =
         nir_iadd_imm(b, nir_iand_imm(b, nir_iadd_imm(b, kind, 1), 3), 1);
      nir_def *word_idx =
         allow_long_32 ? nir_umul_2x32_64(b, view_coord, stride)
                       : nir_u2u64(b, nir_imul(b, view_coord, stride));
      nir_def *address = nir_iadd(b, base, nir_ishl_imm(b, word_idx, 2));
      nir_def *x = nir_load_global(b, 1, 32, address, .align_mul = 4,
                                   .access = access);
      return nir_vec4(b, x, zero, zero, one);
   }

   nir_def *kind_mod4 = nir_iand_imm(b, kind, 3u);
   nir_if *r32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u));
   nir_def *r32_val = emit_raw_format_load_ex(b, base, view_coord, 0, 1,
                                              eff_read_mask, zero, one, true,
                                              access, NULL);
   nir_push_else(b, r32_if);

   nir_if *rg32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u));
   nir_def *rg32_val = emit_raw_format_load_ex(b, base, view_coord, 0, 2,
                                               eff_read_mask, zero, one, true,
                                               access, NULL);
   nir_push_else(b, rg32_if);

   nir_def *rgba_val = emit_raw_format_load_ex(b, base, view_coord, 0, 4,
                                               eff_read_mask, zero, one, true,
                                               access, NULL);

   nir_pop_if(b, rg32_if);
   nir_def *res = nir_if_phi(b, rg32_val, rgba_val);

   nir_pop_if(b, r32_if);
   return nir_if_phi(b, r32_val, res);
}

static void
record_cf_calls(nir_cf_node *node, struct set *dst)
{
   if (!dst)
      return;
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            _mesa_set_add(dst, instr);
      }
   }
}

static void
record_new_block_calls(nir_block *block, nir_instr *prev, struct set *dst)
{
   if (!dst)
      return;
   for (nir_instr *it = prev ? nir_instr_next(prev) : nir_block_first_instr(block);
        it != NULL; it = nir_instr_next(it)) {
      if (it->type == nir_instr_type_call)
         _mesa_set_add(dst, it);
   }
}

/* Lower eligible storage texel buffer loads and stores to raw device memory
 * BEFORE fence_image() and fence_image_atomics():
 *  - Non-sparse identity-swizzle 32-bit R32/RG32/RGBA32 views lower directly
 *    to load_global/store_global (coherent device memory, skipping 2D coord
 *    folding, tail offset, texture/PBE units, and PBE->tex fences, while
 *    sharing the device-memory cache domain with image atomics).
 *  - Views past 2^28 texels (RAW_LONG_*) share the same raw-word and address
 *    loads and lower via libagx_buffer_raw_{load,store}.
 *  - Non-32-bit, sparse, and null views fall through untouched in the else
 *    branch for fence_image(), fence_image_atomics(), and lower_buffer_image().
 */
static bool
lower_buffer_image_raw(nir_shader *s,
                       const struct agx_texture_lower_options *options,
                       struct agx_raw_buffer_fence_info *fence_info,
                       struct hash_table *fallbacks)
{
   if (!options || !options->buffer_metadata || options->buffer_metadata_cb)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      struct util_dynarray candidates;
      util_dynarray_init(&candidates, NULL);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load &&
                intr->intrinsic != nir_intrinsic_bindless_image_sparse_load &&
                intr->intrinsic != nir_intrinsic_bindless_image_store)
               continue;
            if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF)
               continue;
            if (nir_intrinsic_access(intr) & ACCESS_ATOMIC)
               continue;
            util_dynarray_append(&candidates, intr);
         }
      }

      bool impl_progress = false;
      util_dynarray_foreach(&candidates, nir_intrinsic_instr *, p) {
         nir_intrinsic_instr *intr = *p;
         const bool store = intr->intrinsic == nir_intrinsic_bindless_image_store;
         const bool sparse =
            intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
         const unsigned data_bits =
            store ? nir_src_bit_size(intr->src[3]) : intr->def.bit_size;
         if (data_bits > 32)
            continue;

         const enum pipe_format format = nir_intrinsic_format(intr);
         const nir_alu_type data_type =
            store ? nir_intrinsic_src_type(intr) : nir_intrinsic_dest_type(intr);
         const enum gl_access_qualifier intr_access = nir_intrinsic_access(intr);
         const unsigned data_comps =
            store ? 4 : intr->def.num_components - (sparse ? 1 : 0);
         const unsigned eff_read_mask =
            store ? 0
            : (intr_access & ACCESS_VOLATILE)
               ? BITFIELD_MASK(data_comps)
               : (nir_def_components_read(&intr->def) &
                  BITFIELD_MASK(data_comps));

         const uint32_t fixed_raw_kind = agx_texel_buffer_fast_raw_kind(format);
         bool allow_fast_raw =
            data_bits == 32 &&
            (format == PIPE_FORMAT_NONE ||
             fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE);
         /* Formatless loads that read .w need a known base type to supply 1.0f
          * vs 1 for missing alpha channels on R32/RG32 views. */
         if (allow_fast_raw && !store && format == PIPE_FORMAT_NONE &&
             data_type == nir_type_invalid && (eff_read_mask & 0x8u))
            allow_fast_raw = false;

         const uint32_t format_long_kind =
            format == PIPE_FORMAT_NONE ? 0 : agx_texel_buffer_long_kind(format);
         /* A > 2^28-element view (RAW_LONG_*) may be backed by a sparse
          * residency buffer, so sparse loads — and ordinary loads when unbound
          * pages map a scratch page (sparse_buffer_residency) — must fall
          * through to lower_buffer_image() to query the software residency
          * bitmap and mask unbound lanes rather than returning unmasked data
          * or AGX_RESIDENT here. Non-long RAW_{R32,RG32,RGBA32} views are
          * guaranteed non-sparse (hk_texel_raw_mode()). */
         const bool raw_long_needs_residency =
            !store && (sparse || options->sparse_buffer_residency);
         const bool may_be_long =
            !raw_long_needs_residency && !options->no_long_buffer &&
            agx_texel_buffer_access_may_be_long(data_type, data_bits, format);
         const bool is_float = image_buffer_is_float(intr, store);
         /* 32-bit float formatless accesses and typed R32/RG32/RGBA32_UINT
          * accesses only ever bind 32-bit long views (RAW_LONG_{R,RG,RGBA}32),
          * which need no sub-32-bit packing/saturation and fold directly into
          * the fast raw path instead of the 10-way libagx_buffer_raw switch. */
         const bool long_in_fast_raw =
            allow_fast_raw && may_be_long &&
            ((fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
              format_long_kind != 0) ||
             (format == PIPE_FORMAT_NONE && is_float));

         if (!allow_fast_raw && !may_be_long)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
         nir_def *view_coord = nir_channel(&b, intr->src[1].ssa, 0);
         const bool known_in_bounds = (intr_access & ACCESS_IN_BOUNDS) != 0;

         nir_def *desc =
            nir_load_from_texture_handle_agx(&b, intr->src[0].ssa);
         if (store)
            desc = storage_field_from_pbe(&b, desc,
                                          options->descriptor_generation, 0);

         nir_def *raw_word = load_buffer_metadata(
            &b, desc, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 32);
         nir_def *raw_base = load_buffer_metadata(
            &b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);

         nir_def *is_fast_raw = NULL;
         if (allow_fast_raw) {
            static_assert(
               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 == 2u &&
                  AGX_G17P_BUFFER_TEXTURE_RAW_R32 == 3u &&
                  AGX_G17P_BUFFER_TEXTURE_RAW_RG32 == 4u &&
                  AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT == 7u &&
                  AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT == 8u &&
                  AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 == 9u,
               "fast raw 32-bit storage kinds must stay in [2..8] (5 cleared)");
            if (fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
               is_fast_raw = nir_ieq_imm(&b, raw_word, fixed_raw_kind);
               if (long_in_fast_raw) {
                  is_fast_raw = nir_ior(
                     &b, is_fast_raw, nir_ieq_imm(&b, raw_word, format_long_kind));
               }
            } else {
               is_fast_raw = nir_ult_imm(
                  &b,
                  nir_iadd_imm(&b, raw_word,
                               -(int)AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32),
                  AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 -
                     AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32);
               if (long_in_fast_raw) {
                  is_fast_raw =
                     nir_ior(&b, is_fast_raw, is_long_32bit_raw_kind(&b, raw_word));
               }
            }
         }

         nir_def *is_long = NULL;
         if (may_be_long && !long_in_fast_raw) {
            is_long =
               format_long_kind
                  ? nir_ieq_imm(&b, raw_word, format_long_kind)
                  : nir_uge_imm(&b, raw_word,
                                AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8);
         }

         nir_def *is_raw =
            (is_fast_raw && is_long) ? nir_ior(&b, is_fast_raw, is_long)
            : is_fast_raw            ? is_fast_raw
                                     : is_long;

         nir_def *size = known_in_bounds
                            ? NULL
                            : load_buffer_view_size(&b, desc, true, options);

         nir_if *raw_if = nir_push_if(&b, is_raw);
         if (fence_info && fence_info->no_hoist_ifs)
            _mesa_set_add(fence_info->no_hoist_ifs, raw_if);

         nir_def *raw_valid = size ? nir_ult(&b, view_coord, size) : NULL;

         nir_if *long_if = NULL;
         nir_def *long_val = NULL;
         if (is_long) {
            if (is_fast_raw)
               long_if = nir_push_if(&b, is_long);

            nir_def *long_kind =
               format_long_kind ? nir_imm_int(&b, format_long_kind) : raw_word;
            if (store) {
               nir_if *ib = known_in_bounds ? NULL : nir_push_if(&b, raw_valid);
               nir_if *res_if =
                  options->sparse_buffer_residency_stores
                     ? nir_push_if(&b, buffer_texel_write_resident(
                                          &b, desc, view_coord, options))
                     : NULL;
               nir_block *cur_block = nir_cursor_current_block(b.cursor);
               nir_instr *prev_instr = nir_block_last_instr(cur_block);
               libagx_buffer_raw_store(
                  &b, raw_base, view_coord, long_kind,
                  nir_pad_vector_imm_int(&b, nir_u2u32(&b, intr->src[3].ssa), 0,
                                         4));
               if (res_if)
                  nir_pop_if(&b, res_if);
               if (ib) {
                  nir_pop_if(&b, ib);
                  record_cf_calls(&ib->cf_node,
                                  fence_info ? fence_info->mem_writes : NULL);
               } else if (res_if) {
                  record_cf_calls(&res_if->cf_node,
                                  fence_info ? fence_info->mem_writes : NULL);
               } else {
                  record_new_block_calls(
                     cur_block, prev_instr,
                     fence_info ? fence_info->mem_writes : NULL);
               }
            } else {
               nir_def *raw4;
               if (known_in_bounds) {
                  nir_block *cur_block = nir_cursor_current_block(b.cursor);
                  nir_instr *prev_instr = nir_block_last_instr(cur_block);
                  raw4 =
                     libagx_buffer_raw_load(&b, raw_base, view_coord, long_kind);
                  record_new_block_calls(
                     cur_block, prev_instr,
                     fence_info ? fence_info->mem_reads : NULL);
               } else {
                  nir_if *ib = nir_push_if(&b, raw_valid);
                  nir_def *v =
                     libagx_buffer_raw_load(&b, raw_base, view_coord, long_kind);
                  nir_push_else(&b, ib);
                  nir_def *z = emit_long_raw_oob_value(
                     &b, format_long_kind, long_kind, eff_read_mask);
                  nir_pop_if(&b, ib);
                  record_cf_calls(&ib->cf_node,
                                  fence_info ? fence_info->mem_reads : NULL);
                  raw4 = nir_if_phi(&b, v, z);
               }
               nir_def *comps[NIR_MAX_VEC_COMPONENTS];
               assert(!sparse);
               for (unsigned i = 0; i < data_comps; ++i)
                  comps[i] =
                     nir_u2uN(&b, nir_channel(&b, raw4, i), intr->def.bit_size);
               long_val = nir_vec(&b, comps, intr->def.num_components);
            }

            if (long_if)
               nir_push_else(&b, long_if);
         }

         nir_def *fast_val = NULL;
         if (is_fast_raw) {
            nir_def *fast_kind =
               (long_in_fast_raw &&
                fixed_raw_kind == AGX_G17P_BUFFER_TEXTURE_RAW_NONE)
                  ? remap_long_32bit_raw_kind(&b, raw_word)
                  : raw_word;
            if (store) {
               const enum gl_access_qualifier store_access =
                  intr_access &
                  ~(ACCESS_BUFFER_AGX | ACCESS_CAN_SPECULATE |
                    ACCESS_CAN_REORDER);
               nir_if *ib = known_in_bounds ? NULL : nir_push_if(&b, raw_valid);
               nir_if *res_if =
                  (long_in_fast_raw && options->sparse_buffer_residency_stores)
                     ? nir_push_if(&b, buffer_texel_write_resident(
                                          &b, desc, view_coord, options))
                     : NULL;
               emit_fast_raw_storage_buffer_store(
                  &b, raw_base, view_coord, fast_kind, fixed_raw_kind,
                  intr->src[3].ssa, store_access,
                  fence_info ? fence_info->mem_writes : NULL);
               if (res_if)
                  nir_pop_if(&b, res_if);
               if (ib)
                  nir_pop_if(&b, ib);
            } else {
               const enum gl_access_qualifier load_access =
                  intr_access & ~(ACCESS_BUFFER_AGX | ACCESS_CAN_SPECULATE);
               nir_def *raw4;
               if (known_in_bounds) {
                  raw4 = emit_fast_raw_storage_buffer_load(
                     &b, raw_base, view_coord, fast_kind, fixed_raw_kind,
                     is_float, eff_read_mask, load_access, long_in_fast_raw);
               } else {
                  nir_if *ib = nir_push_if(&b, raw_valid);
                  nir_def *in_val = emit_fast_raw_storage_buffer_load(
                     &b, raw_base, view_coord, fast_kind, fixed_raw_kind,
                     is_float, eff_read_mask, load_access, long_in_fast_raw);
                  nir_push_else(&b, ib);
                  nir_def *zero = nir_imm_int(&b, 0);
                  nir_def *oob_a = zero;
                  if (eff_read_mask & 0x8u) {
                     nir_def *one =
                        fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE
                           ? (is_float ? nir_imm_float(&b, 1.0f)
                                       : nir_imm_int(&b, 1))
                           : emit_raw_default_alpha(&b, raw_word);
                     if (fixed_raw_kind == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32)
                        oob_a = zero;
                     else if (fixed_raw_kind != AGX_G17P_BUFFER_TEXTURE_RAW_NONE)
                        oob_a = one;
                     else
                        oob_a = nir_bcsel(
                           &b,
                           nir_ieq_imm(&b, fast_kind,
                                       AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32),
                           zero, one);
                  }
                  nir_def *oob_val = nir_vec4(&b, zero, zero, zero, oob_a);
                  nir_pop_if(&b, ib);
                  raw4 = nir_if_phi(&b, in_val, oob_val);
               }

               nir_def *res = nir_trim_vector(&b, raw4, data_comps);
               if (sparse)
                  res = nir_pad_vector_imm_int(&b, res, AGX_RESIDENT,
                                               intr->def.num_components);
               fast_val = res;
            }
         }

         nir_def *raw_res = fast_val;
         if (long_if) {
            nir_pop_if(&b, long_if);
            if (!store)
               raw_res = nir_if_phi(&b, long_val, fast_val);
         } else if (is_long && !is_fast_raw) {
            raw_res = long_val;
         }

         nir_push_else(&b, raw_if);
         nir_instr_remove(&intr->instr);
         nir_builder_instr_insert(&b, &intr->instr);
         nir_block *else_block = nir_cursor_current_block(b.cursor);
         if (fallbacks)
            _mesa_hash_table_insert(fallbacks, intr, size);
         nir_pop_if(&b, raw_if);

         if (!store) {
            nir_def *loaded = nir_if_phi(&b, raw_res, &intr->def);
            nir_def_rewrite_uses(&intr->def, loaded);
            nir_phi_src *else_src =
               nir_phi_get_src_from_block(nir_def_as_phi(loaded), else_block);
            nir_src_rewrite(&else_src->src, &intr->def);
         }

         impl_progress = true;
      }

      util_dynarray_fini(&candidates);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

static nir_def *
emit_fast_raw_buffer_load(nir_builder *b, nir_def *base, nir_def *view_coord,
                          nir_def *kind, unsigned eff_read_mask,
                          bool include_rgba32, bool allow_long_32, nir_def *oob)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = emit_raw_default_alpha(b, kind);

   if (!eff_read_mask)
      return nir_vec4(b, zero, zero, zero, one);

   /* Scalar .x reads share one branchless constant-cache load across R32,
    * RG32, RGB32, and RGBA32 (both int and float kinds): kind in
    * {1/5=RGB32, 2=RGBA32, 3/7=R32, 4/8=RG32} maps via ((kind + 1) & 3) + 1
    * to word strides {3, 4, 1, 2}. Because kind is uniform, the stride folds
    * into the shader preamble. Use a widening 32x32->64 multiply when long
    * (> 2^28-element) 32-bit views are allowed so view_coord * stride never
    * wraps past 32 bits.
    */
   static_assert(((AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 + 1u) & 3u) + 1u == 3u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT + 1u) & 3u) +
                          1u ==
                       3u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 + 1u) & 3u) + 1u ==
                       4u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_R32 + 1u) & 3u) + 1u == 1u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT + 1u) & 3u) + 1u ==
                       1u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_RG32 + 1u) & 3u) + 1u == 2u &&
                    ((AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT + 1u) & 3u) +
                          1u ==
                       2u,
                 "raw texel buffer kind-to-stride mapping");
   if ((eff_read_mask & ~0x1u) == 0) {
      nir_def *stride =
         nir_iadd_imm(b, nir_iand_imm(b, nir_iadd_imm(b, kind, 1), 3), 1);
      nir_def *word_idx =
         allow_long_32 ? nir_umul_2x32_64(b, view_coord, stride)
                       : nir_u2u64(b, nir_imul(b, view_coord, stride));
      nir_def *address = nir_iadd(b, base, nir_ishl_imm(b, word_idx, 2));
      nir_def *x =
         nir_load_global_constant(b, 1, 32, address, .align_mul = 4);
      if (oob)
         x = nir_bcsel(b, oob, zero, x);
      return nir_vec4(b, x, zero, zero, one);
   }

   /* Multi-component reads dispatch on the uniform raw kind so each format
    * loads only its in-bounds components with a constant shift (<< 2, << 3,
    * << 4) or *3, and supplies (0, 0, 1.0f/1) for missing channels. Keep RGB32
    * in the final else so only outer format-group choices compare kind == RGB32.
    */
   nir_if *rgba_if = NULL;
   nir_def *rgba_val = NULL;
   if (include_rgba32) {
      rgba_if = nir_push_if(
         b, nir_ieq_imm(b, kind, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32));
      rgba_val = emit_raw_format_load(b, base, view_coord, 4, eff_read_mask,
                                      zero, one, oob);
      nir_push_else(b, rgba_if);
   }

   nir_def *kind_mod4 = nir_iand_imm(b, kind, 3u);
   nir_if *r32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u));
   nir_def *r32_val =
      emit_raw_format_load(b, base, view_coord, 1, eff_read_mask, zero, one,
                           oob);
   nir_push_else(b, r32_if);

   nir_if *rg32_if = nir_push_if(
      b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u));
   nir_def *rg32_val =
      emit_raw_format_load(b, base, view_coord, 2, eff_read_mask, zero, one,
                           oob);
   nir_push_else(b, rg32_if);

   nir_def *rgb32_val =
      emit_raw_format_load(b, base, view_coord, 3, eff_read_mask, zero, one,
                           oob);

   nir_pop_if(b, rg32_if);
   nir_def *res = nir_if_phi(b, rg32_val, rgb32_val);

   nir_pop_if(b, r32_if);
   res = nir_if_phi(b, r32_val, res);

   if (rgba_if) {
      nir_pop_if(b, rgba_if);
      res = nir_if_phi(b, rgba_val, res);
   }

   return res;
}

static bool
lower_buffer_texture(nir_builder *b, nir_tex_instr *tex, bool buffer_metadata,
                     const struct agx_texture_lower_options *options,
                     enum agx_buffer_fixed_format fixed_format,
                     bool known_in_bounds, int read_mask, nir_def **result)
{
   const unsigned result_size = nir_tex_instr_result_size(tex);
   unsigned eff_read_mask =
      read_mask >= 0 ? (unsigned)read_mask : nir_def_components_read(&tex->def);
   eff_read_mask &= BITFIELD_MASK(result_size);

   nir_def *view_coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *bound_metadata = NULL;
   if (tex->backend_flags & AGX_TEXTURE_FLAG_BUFFER_METADATA) {
      bound_metadata = nir_steal_tex_src(tex, nir_tex_src_backend2);
      assert(bound_metadata && bound_metadata->num_components == 4 &&
             bound_metadata->bit_size == 32);
      tex->backend_flags &= ~AGX_TEXTURE_FLAG_BUFFER_METADATA;
   }
   nir_def *size = bound_metadata ? nir_channel(b, bound_metadata, 0)
                                  : nir_get_texture_size(b, tex);
   nir_def *oob = known_in_bounds ? nir_imm_bool(b, false) :
      nir_uge(b, view_coord, size);

   nir_def *desc =
      bound_metadata ? NULL : buffer_texture_descriptor_ptr(b, tex, options);

   /* The descriptor names the primary mapping, so an unbound page reads the
    * shared scratch page rather than zero.  Mask the result at the end, from
    * the texel's own index.  lower_sparse_buffer_texture() has already done so
    * for a sparse fetch. */
   const bool need_sparse =
      buffer_metadata && options && options->sparse_buffer_residency &&
      !(tex->backend_flags & AGX_TEXTURE_FLAG_BUFFER_RESIDENT);
   tex->backend_flags &= ~AGX_TEXTURE_FLAG_BUFFER_RESIDENT;

   bool is_float = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;

   /* Lower RGB32 reads, non-sparse 32-bit uniform R32/RG32/RGBA32 reads, and
    * reads of views past 2^28 texels to memory. If we are out-of-bounds, we
    * use the hardware path so we get a zero texel.
    */
   const bool may_be_long =
      !(options && options->no_long_buffer) &&
      agx_texel_buffer_access_may_be_long(tex->dest_type, tex->def.bit_size,
                                          PIPE_FORMAT_NONE);
   if (fixed_format == AGX_BUFFER_FORMAT_HW_OR_LONG && !may_be_long)
      fixed_format = AGX_BUFFER_FORMAT_HW;

   const bool allow_fast_raw =
      buffer_metadata && !bound_metadata && tex->def.bit_size == 32 &&
      (fixed_format == AGX_BUFFER_FORMAT_UNKNOWN ||
       fixed_format == AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32);
   /* A 32-bit float access can only bind 32-bit long views
    * (RAW_LONG_{R32,RG32,RGBA32}), so remap them onto the fast constant-cache
    * raw path instead of emitting the 10-way libagx_buffer_raw_load switch. */
   const bool float_long_fast = is_float && allow_fast_raw && may_be_long;

   /* Non-long raw modes {RGB32, RGBA32, R32, RG32} are only emitted for
    * non-sparse views (hk_texel_raw_mode returns RAW_NONE when sparse != 0).
    * When long views are absent, skip residency masking on MEMORY_NON_RGBA32
    * entirely and confine it to the 2D hardware else branch on UNKNOWN. */
   const bool sparse_impossible =
      fixed_format == AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32 && !may_be_long;
   const bool sparse_only_on_hw = need_sparse && !sparse_impossible &&
                                  !may_be_long && allow_fast_raw &&
                                  fixed_format == AGX_BUFFER_FORMAT_UNKNOWN;
   nir_def *sparse = (need_sparse && !sparse_impossible && !sparse_only_on_hw)
                        ? load_buffer_residency_word(b, desc)
                        : NULL;

   nir_def *kind = NULL;
   if (buffer_metadata && !bound_metadata &&
       fixed_format != AGX_BUFFER_FORMAT_HW) {
      kind =
         load_buffer_metadata(b, desc, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 32);
   }
   nir_def *is_long = kind && may_be_long && !float_long_fast
      ? nir_uge_imm(b, kind, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8)
      : NULL;
   assert(is_long || fixed_format != AGX_BUFFER_FORMAT_HW_OR_LONG);

   nir_def *is_memory;
   switch (fixed_format) {
   case AGX_BUFFER_FORMAT_HW:
      is_memory = nir_imm_bool(b, false);
      break;
   case AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32:
      is_memory = nir_imm_bool(b, true);
      break;
   case AGX_BUFFER_FORMAT_HW_OR_LONG:
      is_memory = is_long;
      break;
   case AGX_BUFFER_FORMAT_UNKNOWN:
      if (bound_metadata) {
         is_memory = nir_ine_imm(b, nir_channel(b, bound_metadata, 1), 0);
      } else if (allow_fast_raw) {
         if (float_long_fast) {
            is_memory = nir_ior(
               b,
               nir_ult_imm(b, nir_iadd_imm(b, kind, -1),
                           AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 - 1),
               is_long_32bit_raw_kind(b, kind));
         } else {
            is_memory = is_long
               ? nir_ine_imm(b, kind, AGX_G17P_BUFFER_TEXTURE_RAW_NONE)
               : nir_ult_imm(b, nir_iadd_imm(b, kind, -1),
                             AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 - 1);
         }
      } else if (buffer_metadata) {
         static_assert((AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 | 4u) ==
                          AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT &&
                       (AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 & 4u) == 0u,
                       "RGB32 int/float kinds must differ only in bit 2");
         nir_def *is_rgb32 = nir_ieq_imm(
            b, nir_iand_imm(b, kind, ~4u), AGX_G17P_BUFFER_TEXTURE_RAW_RGB32);
         is_memory = is_long ? nir_ior(b, is_rgb32, is_long) : is_rgb32;
      } else {
         is_memory = libagx_texture_is_rgb32(b, desc);
      }
      break;
   default:
      UNREACHABLE("invalid fixed_format");
   }
   /* Keep the outer branch uniform for non-sparse 32-bit fast raw fetches when
    * the target forms a shader preamble: checking `is_memory && size != 0` and
    * computing `size - 1` fold into the preamble and avoid divergent
    * async-load control-flow drains and 2D texture fallback execution on
    * out-of-bounds lanes by clamping the coordinate to `size - 1` and masking
    * OOB channels branchlessly. Skip when options->g18g is set (Vulkan sets
    * this on targets without a shader preamble, where keeping `size`,
    * `size - 1`, and `view_coord` live across the load adds main-shader GPRs
    * and ALU). */
   const bool uniform_clamped_raw =
      allow_fast_raw && !known_in_bounds && !is_long && !tex->is_sparse &&
      fixed_format == AGX_BUFFER_FORMAT_UNKNOWN &&
      !(options && options->g18g);
   nir_def *raw_cond = uniform_clamped_raw
                          ? nir_iand(b, is_memory, nir_ine_imm(b, size, 0))
                          : nir_iand(b, is_memory, nir_inot(b, oob));
   nir_if *nif = nir_push_if(b, raw_cond);

   nir_def *rgb32;
   if (bound_metadata || buffer_metadata) {
      nir_def *base = bound_metadata
         ? nir_pack_64_2x32(b, nir_channels(b, bound_metadata, 0xc))
         : load_buffer_metadata(
              b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
      nir_if *long_if = NULL;
      nir_def *raw = NULL;
      if (is_long) {
         if (fixed_format != AGX_BUFFER_FORMAT_HW_OR_LONG)
            long_if = nir_push_if(b, is_long);
         raw = libagx_buffer_raw_load(b, base, view_coord, kind);
         if (long_if)
            nir_push_else(b, long_if);
      }

      if (fixed_format == AGX_BUFFER_FORMAT_HW_OR_LONG) {
         rgb32 = raw;
      } else if (allow_fast_raw) {
         nir_def *fast_kind =
            float_long_fast ? remap_long_32bit_raw_kind(b, kind) : kind;
         const bool include_rgba32 =
            fixed_format == AGX_BUFFER_FORMAT_UNKNOWN ||
            (float_long_fast && options && options->sparse_buffer_residency);
         nir_def *load_coord =
            uniform_clamped_raw
               ? nir_umin(b, view_coord, nir_iadd_imm(b, size, -1))
               : view_coord;
         rgb32 = emit_fast_raw_buffer_load(b, base, load_coord, fast_kind,
                                           eff_read_mask, include_rgba32,
                                           float_long_fast,
                                           uniform_clamped_raw ? oob : NULL);
      } else {
         /* In-bounds RGB32 buffer indices fit the 32-bit multiply by three,
          * as in libagx_texture_load_rgb32. Keep the address add fully
          * 64-bit.
          */
         nir_def *address = nir_iadd(b, base,
            nir_ishl_imm(b, nir_u2u64(b, nir_imul_imm(b, view_coord, 3)), 2));
         nir_def *rgb =
            nir_load_global_constant(b, 3, 32, address, .align_mul = 4);
         nir_def *one =
            kind ? emit_raw_default_alpha(b, kind)
                 : (is_float ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1));
         rgb32 = nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1),
                          nir_channel(b, rgb, 2), one);
      }

      if (long_if) {
         nir_pop_if(b, long_if);
         rgb32 = nir_if_phi(b, raw, rgb32);
      }
   } else if (options && options->gen10) {
      rgb32 = libagx_texture_load_rgb32_gen10(b, desc, view_coord,
                                              nir_imm_bool(b, is_float));
   } else {
      rgb32 = libagx_texture_load_rgb32(b, desc, view_coord,
                                        nir_imm_bool(b, is_float));
   }
   rgb32 = nir_trim_vector(b, rgb32, result_size);
   if (tex->def.bit_size != 32) {
      rgb32 = nir_convert_to_bit_size(
         b, rgb32, nir_alu_type_get_base_type(tex->dest_type),
         tex->def.bit_size);
   }

   /* Raw loads do not return residency information, but residency queries are
    * supported on buffer textures. Fortunately, we do not need to support
    * sparse RGB32 buffers, so we simply claim all RGB32 loads were resident.
    * Nothing should hit this in practice, but if we don't do *something* here
    * we'll get vector size mismatches which blow up in vkd3d-proton.
    */
   if (tex->is_sparse) {
      rgb32 = nir_pad_vector_imm_int(b, rgb32, AGX_RESIDENT,
                                     rgb32->num_components + 1);
   }

   nir_push_else(b, nif);

   /* Otherwise, lower the texture instruction to read from 2D. Apply the tail
    * offset and OOB sentinel here so the raw memory fast path skips both.
    */
   nir_def *coord = bound_metadata
      ? view_coord
      : apply_buffer_tail_offset(b, desc, desc, view_coord, buffer_metadata,
                                 options, false);
   coord = buffer_coord_with_oob(b, coord, oob);
   assert(coord->num_components == 1 && "buffer textures are 1D");
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;

   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord2d);
   nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
   nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   nir_def *else_val = &tex->def;
   nir_def *raw_tex_copy = NULL;
   if (sparse_only_on_hw) {
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *hw_sparse = load_buffer_residency_word(b, desc);
      raw_tex_copy = nir_mov(b, &tex->def);
      else_val = mask_unbound_buffer_texel(
         b, desc, hw_sparse, view_coord, NULL, raw_tex_copy, NULL, options);
   }
   nir_block *else_block = nir_cursor_current_block(b->cursor);
   nir_pop_if(b, nif);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, rgb32, else_val);
   nir_def_rewrite_uses(&tex->def, phi);
   nir_phi_instr *phi_instr = nir_def_as_phi(phi);
   if (raw_tex_copy) {
      nir_src_rewrite(&nir_def_as_alu(raw_tex_copy)->src[0].src, &tex->def);
   } else {
      nir_phi_src *else_src = nir_phi_get_src_from_block(phi_instr, else_block);
      nir_src_rewrite(&else_src->src, &tex->def);
   }

   if (sparse) {
      b->cursor = nir_after_phis(phi_instr->instr.block);
      nir_def *copy = nir_mov(b, phi);
      nir_def *masked = mask_unbound_buffer_texel(
         b, desc, sparse, view_coord, uniform_clamped_raw ? oob : NULL, copy,
         NULL, options);
      replace_buffer_texel(phi, copy, masked);
      phi = masked;
   }

   if (result)
      *result = phi;

   return true;
}

static bool
buffer_format_group_value_equal(nir_src a, nir_src b)
{
   if (nir_srcs_equal(a, b))
      return true;
   if (!nir_src_is_const(a) || !nir_src_is_const(b) ||
       a.ssa->bit_size != b.ssa->bit_size ||
       a.ssa->num_components != b.ssa->num_components)
      return false;

   const nir_const_value *av = nir_src_as_const_value(a);
   const nir_const_value *bv = nir_src_as_const_value(b);
   for (unsigned i = 0; i < a.ssa->num_components; ++i) {
      if (nir_const_value_as_uint(av[i], a.ssa->bit_size) !=
          nir_const_value_as_uint(bv[i], b.ssa->bit_size))
         return false;
   }
   return true;
}

static bool
buffer_format_group_source_equal(nir_src a, nir_src b)
{
   if (buffer_format_group_value_equal(a, b))
      return true;

   nir_intrinsic_instr *ai = nir_src_as_intrinsic(a);
   nir_intrinsic_instr *bi = nir_src_as_intrinsic(b);
   if (!ai || !bi || ai->intrinsic != bi->intrinsic ||
       a.ssa->bit_size != b.ssa->bit_size ||
       a.ssa->num_components != b.ssa->num_components)
      return false;

   if (ai->intrinsic == nir_intrinsic_bindless_image_agx) {
      if (nir_intrinsic_desc_set(ai) != nir_intrinsic_desc_set(bi))
         return false;
      return buffer_format_group_value_equal(ai->src[0], bi->src[0]);
   }

   if (ai->intrinsic == nir_intrinsic_load_texture_handle_agx)
      return buffer_format_group_value_equal(ai->src[0], bi->src[0]);

   return false;
}

static bool
buffer_format_group_tex(nir_tex_instr *tex, nir_tex_instr *first)
{
   if (tex->op != nir_texop_txf || tex->sampler_dim != GLSL_SAMPLER_DIM_BUF ||
       tex->is_sparse || tex->num_srcs != first->num_srcs ||
       tex->dest_type != first->dest_type ||
       tex->def.bit_size != first->def.bit_size ||
       tex->texture_index != first->texture_index ||
       tex->sampler_index != first->sampler_index ||
       tex->backend_flags != first->backend_flags ||
       (tex->backend_flags & AGX_TEXTURE_FLAG_BUFFER_METADATA) ||
       tex->is_array || tex->is_shadow ||
       nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (tex->src[i].src_type != first->src[i].src_type)
         return false;
      if (tex->src[i].src_type != nir_tex_src_coord &&
          !buffer_format_group_source_equal(tex->src[i].src, first->src[i].src))
         return false;
   }

   return true;
}

static bool
buffer_format_group_pure_intrinsic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_load_texture_handle_agx:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_vertex_id_zero_base:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      return true;
   default:
      return false;
   }
}

struct buffer_format_span_scan {
   nir_instr **span;
   bool *marks;
   unsigned count;
   bool hit;
};

static bool
buffer_format_span_check_dep(nir_src *src, void *data)
{
   struct buffer_format_span_scan *s = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   for (unsigned i = 0; i < s->count; ++i) {
      if (s->span[i] == parent && s->marks[i]) {
         s->hit = true;
         return false;
      }
   }
   return true;
}

static bool
buffer_format_span_mark_needed(nir_src *src, void *data)
{
   struct buffer_format_span_scan *s = data;
   nir_instr *parent = nir_def_instr(src->ssa);
   for (unsigned i = 0; i < s->count; ++i) {
      if (s->span[i] == parent) {
         s->marks[i] = true;
         break;
      }
   }
   return true;
}

struct buffer_format_remap_ctx {
   nir_def **orig;
   nir_def **repl;
   unsigned count;
};

static bool
buffer_format_remap_src(nir_src *src, void *data)
{
   const struct buffer_format_remap_ctx *ctx = data;
   for (unsigned i = 0; i < ctx->count; ++i) {
      if (src->ssa == ctx->orig[i]) {
         nir_src_rewrite(src, ctx->repl[i]);
         break;
      }
   }
   return true;
}

static bool
buffer_format_def_used_outside(nir_def *def, nir_instr **body, unsigned count)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return true;
      nir_instr *user = nir_src_use_instr(use);
      bool inside = false;
      for (unsigned i = 0; i < count; ++i) {
         if (body[i] == user) {
            inside = true;
            break;
         }
      }
      if (!inside)
         return true;
   }
   return false;
}

/* Direct constant-cache load for an already bounds-checked non-sparse
 * identity-swizzle RGBA32 texel buffer fetch (16 B/texel). Keeping `base`
 * uniform and scaling `u2u64(coord) << 4` lets agx_nir_lower_address fold the
 * address into a single uniform-base indexed load_constant_agx with hardware
 * total_shift = 4 (and optional signed 16-bit byte_offset for adjacent
 * texels), avoiding per-load 64-bit pointer bcsels and index shifts.
 * Do not mark ACCESS_CAN_SPECULATE because safety relies on the enclosing
 * bounds check. */
static nir_def *
emit_rgba32_buffer_load_in_bounds(nir_builder *b, nir_def *base,
                                  nir_def *coord, int64_t byte_offset,
                                  unsigned num_components, unsigned read_mask)
{
   nir_def *addr = nir_iadd(b, base, nir_ishl_imm(b, nir_u2u64(b, coord), 4));
   if (byte_offset)
      addr = nir_iadd_imm(b, addr, byte_offset);
   unsigned load_comps = read_mask ? util_last_bit(read_mask) : 1;
   load_comps = MIN2(load_comps, num_components);
   nir_def *val = nir_load_global_constant(b, load_comps, 32, addr,
                                           .align_mul = 16);
   if (load_comps < num_components)
      val = nir_pad_vector(b, val, num_components);
   return val;
}

static nir_def *
emit_rgba32_buffer_load(nir_builder *b, nir_def *base, nir_def *size,
                        nir_def *coord, unsigned num_components,
                        unsigned read_mask)
{
   nir_if *nif = nir_push_if(b, nir_ult(b, coord, size));
   nir_def *val = emit_rgba32_buffer_load_in_bounds(b, base, coord, 0,
                                                    num_components, read_mask);
   nir_push_else(b, nif);
   nir_def *zero = nir_imm_zero(b, num_components, 32);
   nir_pop_if(b, nif);
   return nir_if_phi(b, val, zero);
}

static void
rgba32_decompose_const_offset(nir_def *coord, nir_scalar *base_out,
                              uint32_t *delta_out)
{
   nir_scalar s = nir_scalar_resolved(coord, 0);
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd &&
       s.def->bit_size == 32) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         nir_scalar x = nir_scalar_chase_alu_src(s, 1 - i);
         if (nir_scalar_is_const(c) && x.def->bit_size == 32) {
            uint32_t d = (uint32_t)nir_scalar_as_uint(c);
            /* 2047 * 16 = 32752 <= INT16_MAX fits AGX3 device_load byte_off. */
            if (d <= 2047u) {
               *base_out = x;
               *delta_out = d;
               return;
            }
         }
      }
   }
   *base_out = s;
   *delta_out = 0;
}

/* Emit a batch of independent RAW_RGBA32 texel buffer fetches under a single
 * fast-path in-bounds branch so all loads issue back-to-back from the uniform
 * base pointer with hardware shift=4. When every coordinate is base + d_i for
 * small constant deltas 0 <= d_i <= 2047 (e.g. vertex pulling coord & coord+1),
 * checking base < usub_sat(size, max_d) proves no 32-bit wrap and in-bounds for
 * every fetch in one uniform-limit comparison, and addresses each fetch via
 * (base + (u64(base_coord) << 4)) + d_i * 16. The else branch handles partial
 * or full OOB in a single uniform non-empty block via clamped coordinates and
 * branchless zero masking, emitting zero without loading on empty views. */
static void
emit_rgba32_buffer_load_batch(nir_builder *b, nir_def *base, nir_def *size,
                              nir_def **coords, const unsigned *num_comps,
                              const unsigned *read_masks, unsigned count,
                              nir_def **out_defs)
{
   assert(count > 0);
   if (count == 1) {
      out_defs[0] = emit_rgba32_buffer_load(b, base, size, coords[0],
                                            num_comps[0], read_masks[0]);
      return;
   }

   enum { MAX_BATCH = 64 };
   assert(count <= MAX_BATCH);
   nir_scalar base_s[MAX_BATCH];
   uint32_t deltas[MAX_BATCH];
   uint32_t max_delta = 0;
   bool shared_offset_base = true;
   for (unsigned i = 0; i < count; ++i) {
      rgba32_decompose_const_offset(coords[i], &base_s[i], &deltas[i]);
      if (i > 0 && (base_s[i].def != base_s[0].def ||
                    base_s[i].comp != base_s[0].comp))
         shared_offset_base = false;
      if (deltas[i] > max_delta)
         max_delta = deltas[i];
   }

   nir_def *cond;
   nir_def *common_base = NULL;
   if (shared_offset_base && max_delta > 0) {
      common_base = nir_channel(b, base_s[0].def, base_s[0].comp);
      nir_def *limit = nir_usub_sat(b, size, nir_imm_int(b, max_delta));
      cond = nir_ult(b, common_base, limit);
   } else {
      nir_def *largest = coords[0];
      for (unsigned i = 1; i < count; ++i)
         largest = nir_umax(b, largest, coords[i]);
      cond = nir_ult(b, largest, size);
   }

   nir_def *fast_out[MAX_BATCH];
   nir_def *slow_out[MAX_BATCH];
   nir_if *all = nir_push_if(b, cond);
   for (unsigned i = 0; i < count; ++i) {
      if (common_base) {
         fast_out[i] = emit_rgba32_buffer_load_in_bounds(
            b, base, common_base, (int64_t)deltas[i] * 16, num_comps[i],
            read_masks[i]);
      } else {
         fast_out[i] = emit_rgba32_buffer_load_in_bounds(
            b, base, coords[i], 0, num_comps[i], read_masks[i]);
      }
   }
   nir_push_else(b, all);
   /* Handle partial or full OOB in a single uniform non-empty block using
    * clamped coordinates and branchless zero masking instead of per-fetch
    * divergent branches. Empty views (size == 0) emit zero without loading. */
   nir_if *nonempty = nir_push_if(b, nir_ine_imm(b, size, 0));
   nir_def *last = nir_iadd_imm(b, size, -1);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *clamped_out[MAX_BATCH];
   nir_def *empty_out[MAX_BATCH];
   for (unsigned i = 0; i < count; ++i) {
      nir_def *coord =
         common_base
            ? (deltas[i] ? nir_iadd_imm(b, common_base, deltas[i]) : common_base)
            : coords[i];
      nir_def *ib = nir_ult(b, coord, size);
      nir_def *clamped = nir_umin(b, coord, last);
      nir_def *val = emit_rgba32_buffer_load_in_bounds(
         b, base, clamped, 0, num_comps[i], read_masks[i]);
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < num_comps[i]; ++c) {
         nir_def *ch = nir_channel(b, val, c);
         comps[c] = (read_masks[i] & (1u << c)) ? nir_bcsel(b, ib, ch, zero) : ch;
      }
      clamped_out[i] = nir_vec(b, comps, num_comps[i]);
   }
   nir_push_else(b, nonempty);
   for (unsigned i = 0; i < count; ++i)
      empty_out[i] = nir_imm_zero(b, num_comps[i], 32);
   nir_pop_if(b, nonempty);
   for (unsigned i = 0; i < count; ++i)
      slow_out[i] = nir_if_phi(b, clamped_out[i], empty_out[i]);
   nir_pop_if(b, all);
   for (unsigned i = 0; i < count; ++i)
      out_defs[i] = nir_if_phi(b, fast_out[i], slow_out[i]);
}

/* Emit a batch of independent scalar .x 32-bit raw texel buffer fetches in a
 * single branchless block across R32, RG32, RGB32, and RGBA32. Caller must
 * guard with uniform `size != 0` so `umin(coord, size - 1)` is strictly
 * in-bounds for every format. */
static void
emit_scalar_raw_buffer_load_batch(nir_builder *b, nir_def *base, nir_def *size,
                                  nir_def *fast_kind, bool allow_long_32,
                                  nir_def **coords, const unsigned *num_comps,
                                  const unsigned *read_masks, unsigned count,
                                  nir_def **out_defs)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = emit_raw_default_alpha(b, fast_kind);
   nir_def *stride =
      nir_iadd_imm(b, nir_iand_imm(b, nir_iadd_imm(b, fast_kind, 1), 3), 1);
   nir_def *last = nir_iadd_imm(b, size, -1);

   for (unsigned i = 0; i < count; ++i) {
      nir_def *x = zero;
      if (read_masks[i] & 0x1u) {
         nir_def *clamped = nir_umin(b, coords[i], last);
         nir_def *word_idx =
            allow_long_32 ? nir_umul_2x32_64(b, clamped, stride)
                          : nir_u2u64(b, nir_imul(b, clamped, stride));
         nir_def *addr = nir_iadd(b, base, nir_ishl_imm(b, word_idx, 2));
         x = nir_load_global_constant(b, 1, 32, addr, .align_mul = 4);
         x = nir_bcsel(b, nir_ult(b, coords[i], size), x, zero);
      }
      out_defs[i] =
         nir_trim_vector(b, nir_vec4(b, x, zero, zero, one), num_comps[i]);
   }
}

/* Emit a batch of independent non-RGBA32 32-bit raw texel buffer fetches
 * (R32, RG32, RGB32) under one shared fast-path bounds check and one 3-way
 * uniform format switch. The partial/full OOB fallback uses a single uniform
 * non-empty block with clamped coordinates and preamble-folded component
 * pointers instead of duplicating per-element format switches and 2D texture
 * fallbacks. */
static void
emit_non_rgba32_buffer_load_batch(nir_builder *b, nir_def *base, nir_def *size,
                                  nir_def *fast_kind, bool allow_long_32,
                                  nir_def **coords, const unsigned *num_comps,
                                  const unsigned *read_masks, unsigned count,
                                  nir_def **out_defs)
{
   enum { MAX_BATCH = 64 };
   assert(count > 0 && count <= MAX_BATCH);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = emit_raw_default_alpha(b, fast_kind);

   nir_scalar base_s[MAX_BATCH];
   uint32_t deltas[MAX_BATCH];
   uint32_t max_delta = 0;
   bool shared_offset_base = count >= 2;
   for (unsigned i = 0; i < count && shared_offset_base; ++i) {
      rgba32_decompose_const_offset(coords[i], &base_s[i], &deltas[i]);
      if (i > 0 && (base_s[i].def != base_s[0].def ||
                    base_s[i].comp != base_s[0].comp))
         shared_offset_base = false;
      if (deltas[i] > max_delta)
         max_delta = deltas[i];
   }

   nir_def *cond;
   nir_def *common_base = NULL;
   if (shared_offset_base && max_delta > 0) {
      common_base = nir_channel(b, base_s[0].def, base_s[0].comp);
      nir_def *limit = nir_usub_sat(b, size, nir_imm_int(b, max_delta));
      cond = nir_ult(b, common_base, limit);
   } else {
      nir_def *largest = coords[0];
      for (unsigned i = 1; i < count; ++i)
         largest = nir_umax(b, largest, coords[i]);
      cond = nir_ult(b, largest, size);
   }

   nir_def *fast_out[MAX_BATCH];
   nir_def *slow_out[MAX_BATCH];

   nir_if *all = nir_push_if(b, cond);
   {
      nir_def *r32_out[MAX_BATCH];
      nir_def *rg32_out[MAX_BATCH];
      nir_def *rgb32_out[MAX_BATCH];

      nir_def *kind_mod4 = nir_iand_imm(b, fast_kind, 3u);
      nir_if *r32_if = nir_push_if(
         b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u));
      for (unsigned i = 0; i < count; ++i) {
         unsigned eff = read_masks[i] & BITFIELD_MASK(num_comps[i]);
         nir_def *v = emit_raw_format_load_ex(
            b, base, common_base ? common_base : coords[i],
            common_base ? (int64_t)deltas[i] * 4 : 0, 1, eff, zero, one, false,
            0, NULL);
         r32_out[i] = nir_trim_vector(b, v, num_comps[i]);
      }
      nir_push_else(b, r32_if);

      nir_if *rg32_if = nir_push_if(
         b, nir_ieq_imm(b, kind_mod4, AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u));
      for (unsigned i = 0; i < count; ++i) {
         unsigned eff = read_masks[i] & BITFIELD_MASK(num_comps[i]);
         nir_def *v = emit_raw_format_load_ex(
            b, base, common_base ? common_base : coords[i],
            common_base ? (int64_t)deltas[i] * 8 : 0, 2, eff, zero, one, false,
            0, NULL);
         rg32_out[i] = nir_trim_vector(b, v, num_comps[i]);
      }
      nir_push_else(b, rg32_if);

      for (unsigned i = 0; i < count; ++i) {
         unsigned eff = read_masks[i] & BITFIELD_MASK(num_comps[i]);
         nir_def *v = emit_raw_format_load_ex(
            b, base, common_base ? common_base : coords[i],
            common_base ? (int64_t)deltas[i] * 12 : 0, 3, eff, zero, one, false,
            0, NULL);
         rgb32_out[i] = nir_trim_vector(b, v, num_comps[i]);
      }

      nir_pop_if(b, rg32_if);
      nir_def *rg_or_rgb[MAX_BATCH];
      for (unsigned i = 0; i < count; ++i)
         rg_or_rgb[i] = nir_if_phi(b, rg32_out[i], rgb32_out[i]);

      nir_pop_if(b, r32_if);
      for (unsigned i = 0; i < count; ++i)
         fast_out[i] = nir_if_phi(b, r32_out[i], rg_or_rgb[i]);
   }
   nir_push_else(b, all);
   {
      nir_if *nonempty = nir_push_if(b, nir_ine_imm(b, size, 0));
      /* fast_kind in {RGB32(1), R32(3), RG32(4)} maps to stride in {3, 1, 2}.
       * Derived per-channel bounds (0 when component is absent) and base
       * pointers fold into the preamble so each channel masks with one cmp. */
      nir_def *stride =
         nir_iadd_imm(b, nir_iand_imm(b, nir_iadd_imm(b, fast_kind, 1), 3), 1);
      nir_def *has_y = nir_uge_imm(b, stride, 2);
      nir_def *has_z = nir_uge_imm(b, stride, 3);
      nir_def *size_y = nir_bcsel(b, has_y, size, zero);
      nir_def *size_z = nir_bcsel(b, has_z, size, zero);
      nir_def *base_y = nir_iadd(
         b, base, nir_ishl_imm(b, nir_u2u64(b, nir_b2i32(b, has_y)), 2));
      nir_def *base_z = nir_iadd(
         b, base,
         nir_ishl_imm(
            b, nir_u2u64(b, nir_bcsel(b, has_z, nir_imm_int(b, 2), zero)), 2));
      nir_def *last = nir_iadd_imm(b, size, -1);
      nir_def *clamped_out[MAX_BATCH];
      nir_def *empty_out[MAX_BATCH];

      for (unsigned i = 0; i < count; ++i) {
         unsigned eff = read_masks[i] & BITFIELD_MASK(num_comps[i]);
         nir_def *comps[4] = {zero, zero, zero, one};
         if (eff & 0x7u) {
            nir_def *coord =
               common_base
                  ? (deltas[i] ? nir_iadd_imm(b, common_base, deltas[i])
                               : common_base)
                  : coords[i];
            nir_def *clamped = nir_umin(b, coord, last);
            nir_def *word0 =
               allow_long_32 ? nir_umul_2x32_64(b, clamped, stride)
                             : nir_u2u64(b, nir_imul(b, clamped, stride));
            nir_def *byte_off = nir_ishl_imm(b, word0, 2);
            if (eff & 0x1u) {
               nir_def *x = nir_load_global_constant(
                  b, 1, 32, nir_iadd(b, base, byte_off), .align_mul = 4);
               comps[0] = nir_bcsel(b, nir_ult(b, coord, size), x, zero);
            }
            if (eff & 0x2u) {
               nir_def *y = nir_load_global_constant(
                  b, 1, 32, nir_iadd(b, base_y, byte_off), .align_mul = 4);
               comps[1] = nir_bcsel(b, nir_ult(b, coord, size_y), y, zero);
            }
            if (eff & 0x4u) {
               nir_def *z = nir_load_global_constant(
                  b, 1, 32, nir_iadd(b, base_z, byte_off), .align_mul = 4);
               comps[2] = nir_bcsel(b, nir_ult(b, coord, size_z), z, zero);
            }
         }
         clamped_out[i] =
            nir_trim_vector(b, nir_vec(b, comps, 4), num_comps[i]);
      }

      nir_push_else(b, nonempty);
      for (unsigned i = 0; i < count; ++i) {
         empty_out[i] =
            nir_trim_vector(b, nir_vec4(b, zero, zero, zero, one), num_comps[i]);
      }
      nir_pop_if(b, nonempty);
      for (unsigned i = 0; i < count; ++i)
         slow_out[i] = nir_if_phi(b, clamped_out[i], empty_out[i]);
   }
   nir_pop_if(b, all);
   for (unsigned i = 0; i < count; ++i)
      out_defs[i] = nir_if_phi(b, fast_out[i], slow_out[i]);
}

static nir_def *
buffer_format_remap_def(nir_def *def, nir_def **orig, nir_def **repl,
                        unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (orig[i] == def)
         return repl[i];
   }
   return def;
}

static void
emit_buffer_format_span_branch(nir_builder *b, nir_shader *shader,
                               nir_instr **body, nir_def **body_defs,
                               unsigned body_count, nir_def *desc,
                               const struct agx_texture_lower_options *options,
                               unsigned raw_mode, nir_def **out_defs)
{
   if (raw_mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32) {
      nir_def *base = load_buffer_metadata(
         b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
      nir_def *size = load_buffer_view_size(
         b, desc, buffer_uses_sideband_metadata(options), options);

      unsigned m = 0;
      while (m < body_count) {
         if (body[m]->type != nir_instr_type_tex) {
            nir_instr *copy = nir_instr_clone(shader, body[m]);
            nir_builder_instr_insert(b, copy);
            struct buffer_format_remap_ctx rctx = {body_defs, out_defs, m};
            nir_foreach_src(copy, buffer_format_remap_src, &rctx);
            out_defs[m] = nir_instr_def(copy);
            b->cursor = nir_after_instr(copy);
            ++m;
            continue;
         }

         /* Collect an independent wave of RAW_RGBA32 fetches (and any pure ALU
          * between them that does not depend on any fetch in this wave) so all
          * fetches in the wave share one fast-path bounds check. */
         enum { MAX_BODY_LOCAL = 64 };
         assert(body_count <= MAX_BODY_LOCAL);
         bool wave_tex[MAX_BODY_LOCAL] = {0};
         wave_tex[m] = true;
         unsigned last_tex = m;
         for (unsigned j = m + 1; j < body_count; ++j) {
            struct buffer_format_span_scan scan = {body, wave_tex, j, false};
            nir_foreach_src(body[j], buffer_format_span_check_dep, &scan);
            if (scan.hit)
               break;
            if (body[j]->type == nir_instr_type_tex) {
               wave_tex[j] = true;
               last_tex = j;
            }
         }

         /* Emit any wave-internal pure ALU before the batched fetches. */
         for (unsigned j = m; j <= last_tex; ++j) {
            if (body[j]->type == nir_instr_type_tex)
               continue;
            nir_instr *copy = nir_instr_clone(shader, body[j]);
            nir_builder_instr_insert(b, copy);
            struct buffer_format_remap_ctx rctx = {body_defs, out_defs, j};
            nir_foreach_src(copy, buffer_format_remap_src, &rctx);
            out_defs[j] = nir_instr_def(copy);
            b->cursor = nir_after_instr(copy);
         }

         unsigned tidx[MAX_BODY_LOCAL];
         nir_def *coords[MAX_BODY_LOCAL];
         unsigned num_comps[MAX_BODY_LOCAL];
         unsigned read_masks[MAX_BODY_LOCAL];
         nir_def *batch_out[MAX_BODY_LOCAL];
         unsigned wcount = 0;
         for (unsigned j = m; j <= last_tex; ++j) {
            if (body[j]->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *orig_tex = nir_instr_as_tex(body[j]);
            int cidx = nir_tex_instr_src_index(orig_tex, nir_tex_src_coord);
            assert(cidx >= 0);
            tidx[wcount] = j;
            coords[wcount] = buffer_format_remap_def(
               orig_tex->src[cidx].src.ssa, body_defs, out_defs, j);
            num_comps[wcount] = orig_tex->def.num_components;
            read_masks[wcount] = nir_def_components_read(body_defs[j]);
            ++wcount;
         }

         emit_rgba32_buffer_load_batch(b, base, size, coords, num_comps,
                                       read_masks, wcount, batch_out);
         for (unsigned i = 0; i < wcount; ++i)
            out_defs[tidx[i]] = batch_out[i];
         m = last_tex + 1;
      }
      return;
   }

   for (unsigned m = 0; m < body_count; ++m) {
      nir_instr *copy = nir_instr_clone(shader, body[m]);
      nir_builder_instr_insert(b, copy);
      struct buffer_format_remap_ctx rctx = {body_defs, out_defs, m};
      nir_foreach_src(copy, buffer_format_remap_src, &rctx);
      if (copy->type == nir_instr_type_tex) {
         nir_tex_instr *tcopy = nir_instr_as_tex(copy);
         b->cursor = nir_before_instr(copy);
         /* A group of 32-bit reads takes this branch for RAW_NONE alone; a
          * narrower one for every kind but RGB32, which includes long views. */
         lower_buffer_texture(b, tcopy, true, options,
                              raw_mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32
                                 ? AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32
                              : tcopy->def.bit_size == 32
                                 ? AGX_BUFFER_FORMAT_HW
                                 : AGX_BUFFER_FORMAT_HW_OR_LONG,
                              false, (int)nir_def_components_read(body_defs[m]),
                              &out_defs[m]);
      } else {
         out_defs[m] = nir_instr_def(copy);
         b->cursor = nir_after_instr(copy);
      }
   }
}

static unsigned
lower_buffer_format_group(nir_shader *shader, nir_tex_instr *first,
                          const struct agx_texture_lower_options *options,
                          unsigned min_count, bool allow_dependent)
{
   enum { MAX_TEX = 32, MAX_SPAN = 256, MAX_BODY = 64,
          MAX_INTERLEAVED_COMPS = 16 };
   nir_tex_instr *tex[MAX_TEX];
   nir_instr *span[MAX_SPAN];
   bool depends_on_tex[MAX_SPAN] = {0};
   bool needed_by_tex[MAX_SPAN] = {0};
   unsigned tex_count = 0;
   unsigned span_count = 0;
   unsigned last_span_count = 0;
   unsigned live_comps = 0;
   bool crossed_dep_alu = false;
   bool accepted_crossed_dep_alu = false;

   for (nir_instr *instr = &first->instr; instr && span_count < MAX_SPAN;
        instr = nir_instr_next(instr)) {
      struct buffer_format_span_scan scan = {span, depends_on_tex, span_count, false};
      nir_foreach_src(instr, buffer_format_span_check_dep, &scan);
      if (!allow_dependent && scan.hit && instr->type == nir_instr_type_tex)
         break;

      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *current = nir_instr_as_tex(instr);
         if (!buffer_format_group_tex(current, first))
            break;
         const unsigned read_mask =
            nir_def_components_read(&current->def) &
            BITFIELD_MASK(nir_tex_instr_result_size(current));
         const unsigned comps = util_last_bit(read_mask);
         /* When compute grouping crosses interleaved post-only consumers, all
          * grouped results stay live across the merge phis until the sunk
          * consumers run. Cap live result components so wide interleaved
          * accumulation loops (e.g. 16-32x unrolled vec4 fetches) do not blow
          * out register pressure or cross an occupancy cliff. Contiguous
          * fetch runs without interleaved consumers keep full MAX_TEX. */
         if (!allow_dependent && crossed_dep_alu &&
             live_comps + comps > MAX_INTERLEAVED_COMPS)
            break;
         if (crossed_dep_alu)
            accepted_crossed_dep_alu = true;
         live_comps += comps;
         span[span_count] = instr;
         depends_on_tex[span_count] = true;
         ++span_count;
         tex[tex_count++] = current;
         last_span_count = span_count;
         if (tex_count == MAX_TEX)
            break;
      } else if (instr->type == nir_instr_type_alu ||
                 instr->type == nir_instr_type_load_const ||
                 (instr->type == nir_instr_type_intrinsic &&
                  buffer_format_group_pure_intrinsic(
                     nir_instr_as_intrinsic(instr)))) {
         if (scan.hit)
            crossed_dep_alu = true;
         span[span_count] = instr;
         depends_on_tex[span_count] = scan.hit;
         ++span_count;
      } else {
         break;
      }
   }

   if (tex_count < 2)
      return 0;

   span_count = last_span_count;
   for (int k = (int)span_count - 1; k >= 0; --k) {
      if (span[k]->type == nir_instr_type_tex)
         needed_by_tex[k] = true;
      if (needed_by_tex[k]) {
         struct buffer_format_span_scan mark = {span, needed_by_tex, (unsigned)k, false};
         nir_foreach_src(span[k], buffer_format_span_mark_needed, &mark);
      }
   }

   unsigned dep_alu_count = 0;
   for (unsigned k = 0; k < span_count; ++k) {
      if (span[k]->type != nir_instr_type_tex &&
          depends_on_tex[k] && needed_by_tex[k])
         ++dep_alu_count;
   }

   if ((!allow_dependent && dep_alu_count > 0) || dep_alu_count > 32 ||
       tex_count + dep_alu_count > MAX_BODY)
      return 0;

   const bool allow_rgba32 = first->def.bit_size == 32;
   const bool is_float =
      nir_alu_type_get_base_type(first->dest_type) == nir_type_float;
   const bool may_be_long =
      !(options && options->no_long_buffer) &&
      agx_texel_buffer_access_may_be_long(first->dest_type, first->def.bit_size,
                                          PIPE_FORMAT_NONE);
   const bool float_long_fast = is_float && allow_rgba32 && may_be_long;
   const bool sparse_residency = options && options->sparse_buffer_residency;
   const bool fast_raw_only =
      allow_rgba32 && (!may_be_long || float_long_fast) &&
      !(sparse_residency && may_be_long);

   /* Small (2-3 fetch) independent scalar .x fast-raw groups lower to one
    * uniform if and one flat load block across all 32-bit raw formats. Larger
    * (>= 4) scalar .x groups keep the batched RGBA32/non-RGBA32 path so
    * contiguous base+const runs retain the single shared-base bounds check and
    * immediate byte-offset loads without per-fetch stride multiplies. */
   bool all_scalar_x = fast_raw_only && dep_alu_count == 0 && tex_count < 4 &&
                       !(options && options->g18g);
   for (unsigned i = 0; i < tex_count && all_scalar_x; ++i) {
      const unsigned mask =
         nir_def_components_read(&tex[i]->def) &
         BITFIELD_MASK(nir_tex_instr_result_size(tex[i]));
      if ((mask & ~0x1u) != 0)
         all_scalar_x = false;
   }

   const unsigned eff_min_count = all_scalar_x ? 2 : min_count;
   if (tex_count < eff_min_count)
      return 0;

   nir_instr *last = span[span_count - 1];

   /* Hoist independent pure instructions needed by the fetches before first,
    * and sink post-only dependent instructions after last so neither is
    * duplicated. When a compute group crossed interleaved consumers, also sink
    * fetch-independent ALU that no fetch needs (e.g. per-fetch weights) after
    * last so those values are not held live across the format/phi diamond. */
   const bool sink_independent = !allow_dependent && accepted_crossed_dep_alu;
   for (unsigned k = 1; k < span_count; ++k) {
      if (!depends_on_tex[k] && (needed_by_tex[k] || !sink_independent))
         nir_instr_move(nir_before_instr(&first->instr), span[k]);
   }
   nir_cursor sink_cursor = nir_after_instr(last);
   for (unsigned k = 1; k < span_count; ++k) {
      if (!needed_by_tex[k] && (depends_on_tex[k] || sink_independent)) {
         nir_instr_move(sink_cursor, span[k]);
         sink_cursor = nir_after_instr(span[k]);
      }
   }

   nir_builder b = nir_builder_at(nir_before_instr(&first->instr));
   nir_def *desc = buffer_texture_descriptor_ptr(&b, first, options);
   nir_def *raw_mode = load_buffer_metadata(
      &b, desc, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 32);
   const bool batch_long_rgba32 =
      allow_rgba32 && is_float && !(options && options->no_long_buffer) &&
      !sparse_residency;
   nir_def *is_raw = allow_rgba32
      ? nir_ine_imm(&b, raw_mode, AGX_G17P_BUFFER_TEXTURE_RAW_NONE)
      : nir_ieq_imm(&b, nir_iand_imm(&b, raw_mode, ~4u),
                    AGX_G17P_BUFFER_TEXTURE_RAW_RGB32);

   if (dep_alu_count == 0) {
      nir_def *values[2][MAX_TEX];
      nir_def *coords[MAX_TEX];
      unsigned num_comps[MAX_TEX];
      unsigned read_masks[MAX_TEX];
      for (unsigned i = 0; i < tex_count; ++i) {
         coords[i] =
            tex[i]->src[nir_tex_instr_src_index(tex[i], nir_tex_src_coord)].src.ssa;
         num_comps[i] = tex[i]->def.num_components;
         read_masks[i] = nir_def_components_read(&tex[i]->def);
      }

      if (all_scalar_x) {
         nir_def *size = load_buffer_view_size(
            &b, desc, buffer_uses_sideband_metadata(options), options);
         nir_if *nif =
            nir_push_if(&b, nir_iand(&b, is_raw, nir_ine_imm(&b, size, 0)));
         nir_def *base = load_buffer_metadata(
            &b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
         nir_def *fast_kind =
            float_long_fast ? remap_long_32bit_raw_kind(&b, raw_mode) : raw_mode;
         emit_scalar_raw_buffer_load_batch(&b, base, size, fast_kind,
                                           float_long_fast, coords, num_comps,
                                           read_masks, tex_count, values[0]);
         nir_push_else(&b, nif);
         for (unsigned i = 0; i < tex_count; ++i) {
            nir_tex_instr *copy =
               nir_instr_as_tex(nir_instr_clone(shader, &tex[i]->instr));
            nir_builder_instr_insert(&b, &copy->instr);
            b.cursor = nir_before_instr(&copy->instr);
            lower_buffer_texture(&b, copy, true, options, AGX_BUFFER_FORMAT_HW,
                                 false, (int)read_masks[i], &values[1][i]);
         }
         nir_pop_if(&b, nif);
         for (unsigned i = 0; i < tex_count; ++i) {
            nir_def *value = nir_if_phi(&b, values[0][i], values[1][i]);
            nir_def_rewrite_uses(&tex[i]->def, value);
            nir_instr_remove(&tex[i]->instr);
         }
         return tex_count;
      }

      nir_if *nif = nir_push_if(&b, is_raw);
      nir_def *size = load_buffer_view_size(
         &b, desc, buffer_uses_sideband_metadata(options), options);
      nir_def *rgba[MAX_TEX];
      nir_def *rgb_out[MAX_TEX];
      nir_if *rgba_if = NULL;
      if (allow_rgba32) {
         /* RAW_RGBA32 is only emitted for non-sparse views, so the batched
          * RGBA32 path needs no sparse residency check even when
          * sparse_buffer_residency is enabled; RAW_LONG_RGBA32 may be sparse
          * and is only folded into the batch when sparse residency is off. */
         nir_def *is_rgba32 =
            nir_ieq_imm(&b, raw_mode, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32);
         if (batch_long_rgba32) {
            is_rgba32 = nir_ior(
               &b, is_rgba32,
               nir_ieq_imm(&b, raw_mode,
                           AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32));
         }
         rgba_if = nir_push_if(&b, is_rgba32);
         nir_def *base = load_buffer_metadata(
            &b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
         emit_rgba32_buffer_load_batch(&b, base, size, coords, num_comps,
                                       read_masks, tex_count, rgba);
         nir_push_else(&b, rgba_if);
      }

      if (fast_raw_only) {
         nir_def *base = load_buffer_metadata(
            &b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
         nir_def *fast_kind =
            float_long_fast ? remap_long_32bit_raw_kind(&b, raw_mode) : raw_mode;
         emit_non_rgba32_buffer_load_batch(&b, base, size, fast_kind,
                                           float_long_fast, coords, num_comps,
                                           read_masks, tex_count, rgb_out);
      } else if (tex_count >= 4) {
         nir_def *largest = coords[0];
         for (unsigned i = 1; i < tex_count; ++i)
            largest = nir_umax(&b, largest, coords[i]);
         nir_if *all = nir_push_if(&b, nir_ult(&b, largest, size));
         nir_def *rgb[2][MAX_TEX];
         for (unsigned path = 0; path < 2; ++path) {
            if (path)
               nir_push_else(&b, all);
            for (unsigned i = 0; i < tex_count; ++i) {
               nir_tex_instr *copy =
                  nir_instr_as_tex(nir_instr_clone(shader, &tex[i]->instr));
               nir_builder_instr_insert(&b, &copy->instr);
               b.cursor = nir_before_instr(&copy->instr);
               lower_buffer_texture(&b, copy, true, options,
                                    AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32, !path,
                                    (int)read_masks[i], &rgb[path][i]);
            }
         }
         nir_pop_if(&b, all);
         for (unsigned i = 0; i < tex_count; ++i)
            rgb_out[i] = nir_if_phi(&b, rgb[0][i], rgb[1][i]);
      } else {
         for (unsigned i = 0; i < tex_count; ++i) {
            nir_tex_instr *copy =
               nir_instr_as_tex(nir_instr_clone(shader, &tex[i]->instr));
            nir_builder_instr_insert(&b, &copy->instr);
            b.cursor = nir_before_instr(&copy->instr);
            lower_buffer_texture(&b, copy, true, options,
                                 AGX_BUFFER_FORMAT_MEMORY_NON_RGBA32, false,
                                 (int)read_masks[i], &rgb_out[i]);
         }
      }

      if (rgba_if) {
         nir_pop_if(&b, rgba_if);
         for (unsigned i = 0; i < tex_count; ++i)
            values[0][i] = nir_if_phi(&b, rgba[i], rgb_out[i]);
      } else {
         for (unsigned i = 0; i < tex_count; ++i)
            values[0][i] = rgb_out[i];
      }

      nir_push_else(&b, nif);
      for (unsigned i = 0; i < tex_count; ++i) {
         const unsigned read_mask = nir_def_components_read(&tex[i]->def);
         nir_tex_instr *copy =
            nir_instr_as_tex(nir_instr_clone(shader, &tex[i]->instr));
         nir_builder_instr_insert(&b, &copy->instr);
         b.cursor = nir_before_instr(&copy->instr);
         /* As in emit_buffer_format_span_branch() */
         lower_buffer_texture(
            &b, copy, true, options,
            allow_rgba32 ? AGX_BUFFER_FORMAT_HW : AGX_BUFFER_FORMAT_HW_OR_LONG,
            false, (int)read_mask, &values[1][i]);
      }
      nir_pop_if(&b, nif);

      for (unsigned i = 0; i < tex_count; ++i) {
         nir_def *value = nir_if_phi(&b, values[0][i], values[1][i]);
         nir_def_rewrite_uses(&tex[i]->def, value);
         nir_instr_remove(&tex[i]->instr);
      }
      return tex_count;
   }

   /* Dependent span (e.g. vertex-pulling chains): keep all matching buffer
    * fetches and their minimal connecting pure ALU under one format choice. */
   nir_instr *body[MAX_BODY];
   nir_def *body_defs[MAX_BODY];
   unsigned body_count = 0;
   for (unsigned k = 0; k < span_count; ++k) {
      if (depends_on_tex[k] && needed_by_tex[k]) {
         body[body_count] = span[k];
         body_defs[body_count] = nir_instr_def(span[k]);
         assert(body_defs[body_count] != NULL);
         ++body_count;
      }
   }

   nir_def *raw_defs[MAX_BODY];
   nir_def *tex_defs[MAX_BODY];
   nir_if *nif = nir_push_if(&b, is_raw);
   if (allow_rgba32) {
      nir_def *rgba_defs[MAX_BODY];
      nir_def *rgb_defs[MAX_BODY];
      nir_def *is_rgba32 =
         nir_ieq_imm(&b, raw_mode, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32);
      if (batch_long_rgba32) {
         is_rgba32 = nir_ior(
            &b, is_rgba32,
            nir_ieq_imm(&b, raw_mode, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32));
      }
      nir_if *rgba_if = nir_push_if(&b, is_rgba32);
      emit_buffer_format_span_branch(&b, shader, body, body_defs, body_count,
                                     desc, options,
                                     AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                                     rgba_defs);
      nir_push_else(&b, rgba_if);
      emit_buffer_format_span_branch(&b, shader, body, body_defs, body_count,
                                     desc, options,
                                     AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                                     rgb_defs);
      nir_pop_if(&b, rgba_if);
      for (unsigned m = 0; m < body_count; ++m) {
         if (!buffer_format_def_used_outside(body_defs[m], body, body_count))
            continue;
         raw_defs[m] = nir_if_phi(&b, rgba_defs[m], rgb_defs[m]);
      }
   } else {
      emit_buffer_format_span_branch(&b, shader, body, body_defs, body_count,
                                     desc, options,
                                     AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                                     raw_defs);
   }

   nir_push_else(&b, nif);
   emit_buffer_format_span_branch(&b, shader, body, body_defs, body_count,
                                  desc, options,
                                  AGX_G17P_BUFFER_TEXTURE_RAW_NONE, tex_defs);
   nir_pop_if(&b, nif);

   for (unsigned m = 0; m < body_count; ++m) {
      if (!buffer_format_def_used_outside(body_defs[m], body, body_count))
         continue;
      nir_def *value = nir_if_phi(&b, raw_defs[m], tex_defs[m]);
      nir_def_rewrite_uses(body_defs[m], value);
   }
   for (int m = (int)body_count - 1; m >= 0; --m)
      nir_instr_remove(body[m]);

   return tex_count;
}

static bool
lower_buffer_format_groups(nir_shader *shader,
                           const struct agx_texture_lower_options *options)
{
   if (!(options->gen9 || options->gen10) || !options->buffer_metadata)
      return false;

   const bool is_compute = shader->info.stage == MESA_SHADER_COMPUTE;
   const unsigned min_count = is_compute ? 4 : 2;
   const bool allow_dependent = !is_compute;

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray candidates;
      util_dynarray_init(&candidates, NULL);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (buffer_format_group_tex(tex, tex))
               util_dynarray_append(&candidates, tex);
         }
      }

      unsigned total = util_dynarray_num_elements(&candidates, nir_tex_instr *);
      for (unsigned i = 0; total >= 2 && i < total;) {
         nir_tex_instr *tex =
            *util_dynarray_element(&candidates, nir_tex_instr *, i);
         unsigned count = lower_buffer_format_group(shader, tex, options,
                                                    min_count, allow_dependent);
         if (count) {
            assert(count <= total - i);
            progress = true;
            nir_progress(true, impl, nir_metadata_none);
            i += count;
         } else {
            ++i;
         }
      }
      util_dynarray_fini(&candidates);
      nir_progress(progress, impl, nir_metadata_none);
   }

   return progress;
}

static bool
loop_buf_cf_inside(const nir_cf_node *node, const nir_cf_node *container)
{
   for (const nir_cf_node *cur = node; cur; cur = cur->parent) {
      if (cur == container)
         return true;
   }
   return false;
}

static bool
loop_buf_has_outside_use(nir_def *def, const nir_loop *loop)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) {
         if (!loop_buf_cf_inside(&nir_src_use_if(src)->cf_node, &loop->cf_node))
            return true;
      } else {
         if (!loop_buf_cf_inside(&nir_src_use_instr(src)->block->cf_node,
                                 &loop->cf_node))
            return true;
      }
   }
   return false;
}

static bool
loop_buf_instr_can_hoist_to_preheader(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu: {
      switch (nir_instr_as_alu(instr)->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         return false;
      default:
         return true;
      }
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) &
           (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC)))
         return false;
      switch (intr->intrinsic) {
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_load_texture_handle_agx:
      case nir_intrinsic_load_from_texture_handle_agx:
      case nir_intrinsic_load_root_agx:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_coefficients_agx:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_vertex_id_zero_base:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_base_instance:
      case nir_intrinsic_load_first_vertex:
      case nir_intrinsic_load_draw_id:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global_constant_offset:
      case nir_intrinsic_load_global_constant_bounded:
         return true;
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_ssbo:
         return (nir_intrinsic_access(intr) &
                 (ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE)) != 0;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

struct loop_buf_inv_ctx {
   const nir_loop *loop;
   nir_instr *dag[32];
   unsigned count;
   bool ok;
};

static bool
loop_buf_collect_inv_src(nir_src *src, void *data);

static bool
loop_buf_collect_inv_def(nir_def *def, struct loop_buf_inv_ctx *ctx)
{
   if (!loop_buf_cf_inside(&nir_def_block(def)->cf_node, &ctx->loop->cf_node))
      return true;

   nir_instr *instr = nir_def_instr(def);
   for (unsigned i = 0; i < ctx->count; ++i) {
      if (ctx->dag[i] == instr)
         return true;
   }

   if (ctx->count >= ARRAY_SIZE(ctx->dag) ||
       !loop_buf_instr_can_hoist_to_preheader(instr)) {
      ctx->ok = false;
      return false;
   }

   if (!nir_foreach_src(instr, loop_buf_collect_inv_src, ctx)) {
      ctx->ok = false;
      return false;
   }

   if (ctx->count >= ARRAY_SIZE(ctx->dag)) {
      ctx->ok = false;
      return false;
   }
   ctx->dag[ctx->count++] = instr;
   return true;
}

static bool
loop_buf_collect_inv_src(nir_src *src, void *data)
{
   struct loop_buf_inv_ctx *ctx = data;
   return loop_buf_collect_inv_def(src->ssa, ctx);
}

static bool
loop_buf_clone_remap_src(nir_src *src, void *data)
{
   struct hash_table *map = data;
   struct hash_entry *he = _mesa_hash_table_search(map, src->ssa);
   if (he)
      nir_src_rewrite(src, he->data);
   return true;
}

static nir_def *
emit_loop_raw_buffer_fetch(nir_builder *b, nir_def *base, nir_def *size,
                           nir_def *last, nir_def *stride, nir_def *fast_kind,
                           nir_def *view_coord, unsigned result_size,
                           unsigned eff_read_mask, bool rgba32_only,
                           bool allow_long_32)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one =
      rgba32_only ? zero : emit_raw_default_alpha(b, fast_kind);

   if (!eff_read_mask)
      return nir_trim_vector(b, nir_vec4(b, zero, zero, zero, one), result_size);

   nir_def *oob = nir_uge(b, view_coord, size);
   nir_def *clamped = nir_umin(b, view_coord, last);

   const unsigned load_comps = MIN2(util_last_bit(eff_read_mask), result_size);
   nir_def *offset;
   unsigned align_mul;
   if (rgba32_only) {
      offset = nir_ishl_imm(b, nir_u2u64(b, clamped), 4);
      align_mul = 16;
   } else {
      nir_def *word_idx =
         allow_long_32 ? nir_umul_2x32_64(b, clamped, stride)
                       : nir_u2u64(b, nir_imul(b, clamped, stride));
      offset = nir_ishl_imm(b, word_idx, 2);
      align_mul = 4;
   }

   nir_def *addr = nir_iadd(b, base, offset);
   nir_def *loaded =
      nir_load_global_constant(b, load_comps, 32, addr, .align_mul = align_mul);

   nir_def *comps[4] = {zero, zero, zero, rgba32_only ? zero : one};
   for (unsigned c = 0; c < load_comps; ++c) {
      nir_def *ch = nir_channel(b, loaded, c);
      comps[c] = (eff_read_mask & (1u << c)) ? nir_bcsel(b, oob, zero, ch) : ch;
   }
   return nir_trim_vector(b, nir_vec(b, comps, 4), result_size);
}

static void
lower_loop_hw_buffer_fetch(nir_builder *b, nir_tex_instr *tex, nir_def *size,
                           nir_def *tail)
{
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *view_coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *oob = nir_uge(b, view_coord, size);
   nir_def *coord = nir_iadd(b, view_coord, tail);
   coord = buffer_coord_with_oob(b, coord, oob);
   assert(coord->num_components == 1 && "buffer textures are 1D");
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->backend_flags &= ~AGX_TEXTURE_FLAG_BUFFER_RESIDENT;
   nir_tex_instr_add_src(tex, nir_tex_src_backend1,
                         coords_for_buffer_texture(b, coord));
   nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
   nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
}

static bool
loop_buf_cf_list_has_loop(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (loop_buf_cf_list_has_loop(&nif->then_list) ||
             loop_buf_cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

/* Splitting a loop across format/residency branches changes which lanes
 * execute together whenever the buffer descriptor is lane-divergent (or even
 * subgroup-uniform but workgroup-divergent for barriers). Refuse any loop
 * containing cross-lane, barrier, derivative, interlock, ray, cooperative
 * matrix, atomic, coherent, or volatile operations (matching
 * splittable_outer() in agx_nir_unroll_runtime_loops.c). */
static bool
loop_buf_instr_unsafe_to_split(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump: {
      const nir_jump_type jt = nir_instr_as_jump(instr)->type;
      return jt != nir_jump_break && jt != nir_jump_continue;
   }
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_tex:
      return nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (agx_nir_lane_dependent(intr))
         return true;

      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_begin_invocation_interlock:
      case nir_intrinsic_end_invocation_interlock:
      case nir_intrinsic_rt_scs_barrier_agx:
      case nir_intrinsic_fence_pbe_to_tex_agx:
      case nir_intrinsic_fence_mem_to_tex_agx:
      case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
      case nir_intrinsic_fence_helper_exit_agx:
      case nir_intrinsic_terminate_ray:
      case nir_intrinsic_ignore_ray_intersection:
      case nir_intrinsic_accept_ray_intersection:
      case nir_intrinsic_report_ray_intersection:
      case nir_intrinsic_trace_ray:
      case nir_intrinsic_rt_trace_ray:
      case nir_intrinsic_hit_object_trace_ray:
      case nir_intrinsic_execute_callable:
      case nir_intrinsic_rt_execute_callable:
      case nir_intrinsic_emit_vertex:
      case nir_intrinsic_end_primitive:
      case nir_intrinsic_emit_vertex_with_counter:
      case nir_intrinsic_end_primitive_with_counter:
      case nir_intrinsic_emit_primitive_poly:
      case nir_intrinsic_select_vertex_poly:
      case nir_intrinsic_launch_mesh_workgroups:
      case nir_intrinsic_launch_mesh_workgroups_with_payload_deref:
      case nir_intrinsic_set_vertex_and_primitive_count:
      case nir_intrinsic_allocate_mesh_uvb_agx:
      case nir_intrinsic_store_object_childcount_agx:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_zs_transaction_agx:
      case nir_intrinsic_store_zs_agx:
      case nir_intrinsic_doorbell_agx:
      case nir_intrinsic_shader_clock:
      case nir_intrinsic_as_uniform:
      case nir_intrinsic_debug_break:
         return true;
      default:
         break;
      }

      if (nir_intrinsic_is_ray_query(intr->intrinsic))
         return true;

      const char *name = nir_intrinsic_infos[intr->intrinsic].name;
      if (!strncmp(name, "cmat_", 5))
         return true;

      /* A lane may wait on or synchronize with another lane through memory:
       * the unswitched copies execute one after the other. */
      if (strstr(name, "atomic") ||
          (nir_intrinsic_has_access(intr) &&
           (nir_intrinsic_access(intr) &
            (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC))))
         return true;

      return false;
   }
   default:
      return false;
   }
}

static bool
unswitch_loop_buffer_format(nir_function_impl *impl, nir_loop *loop,
                            const struct agx_texture_lower_options *options,
                            unsigned *cloned_budget)
{
   enum { MAX_LOOP_INSTRS = 128, MAX_LOOP_TEX = 16 };

   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop) ||
       loop_buf_cf_list_has_loop(&loop->body))
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *orig_after =
      nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre) ||
       nir_block_is_unreachable(orig_after) ||
       (!exec_list_is_empty(&orig_after->instr_list) &&
        nir_block_first_instr(orig_after)->type == nir_instr_type_phi))
      return false;

   /* Innermost loops only; inspect body for buffer fetches and safety. */
   nir_tex_instr *texs[MAX_LOOP_TEX];
   unsigned tex_read_masks[MAX_LOOP_TEX];
   unsigned tex_count = 0;
   unsigned body_instrs = 0;
   unsigned combined_mask = 0;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_is_unreachable(block) ||
          nir_block_ends_in_return_or_halt(block))
         return false;

      nir_foreach_instr(instr, block) {
         if (loop_buf_instr_unsafe_to_split(instr))
            return false;
         if (instr->type != nir_instr_type_load_const &&
             instr->type != nir_instr_type_undef &&
             instr->type != nir_instr_type_phi) {
            if (++body_instrs > MAX_LOOP_INSTRS)
               return false;
         }
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
               continue;
            if (!buffer_format_group_tex(tex, tex) || tex->def.bit_size != 32)
               return false;
            if (tex_count > 0 && !buffer_format_group_tex(tex, texs[0]))
               return false;
            if (tex_count >= MAX_LOOP_TEX)
               return false;
            const unsigned rsize = nir_tex_instr_result_size(tex);
            const unsigned rmask =
               nir_def_components_read(&tex->def) & BITFIELD_MASK(rsize);
            texs[tex_count] = tex;
            tex_read_masks[tex_count] = rmask;
            combined_mask |= rmask;
            ++tex_count;
         }
      }
   }

   /* Need at least one live 32-bit buffer fetch executing unconditionally in
    * the loop header (so hoisting handle/metadata loads to the preheader is
    * never speculative) and enough remaining per-function clone budget. */
   if (tex_count == 0 || combined_mask == 0 ||
       texs[0]->instr.block != nir_loop_first_block(loop) ||
       body_instrs * 2u > *cloned_budget)
      return false;

   nir_tex_instr *first = texs[0];

   /* Verify every non-coordinate source of the buffer fetch is loop-invariant
    * (either defined outside the loop or via a small pure/speculatable DAG). */
   struct loop_buf_inv_ctx inv = {
      .loop = loop,
      .count = 0,
      .ok = true,
   };
   for (unsigned i = 0; i < first->num_srcs; ++i) {
      if (first->src[i].src_type == nir_tex_src_coord)
         continue;
      if (!loop_buf_collect_inv_def(first->src[i].src.ssa, &inv))
         return false;
   }

   /* Collect SSA defs defined inside the loop that escape past it. */
   struct util_dynarray live_outs = UTIL_DYNARRAY_INIT;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !loop_buf_has_outside_use(def, loop))
            continue;
         if (instr->type == nir_instr_type_deref ||
             !nir_block_dominates(block, orig_after)) {
            util_dynarray_fini(&live_outs);
            return false;
         }
         util_dynarray_append(&live_outs, def);
      }
   }

   nir_shader *shader = impl->function->shader;
   nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));

   /* Hoist any in-loop invariant texture-handle/source chain to the preheader
    * and unify every matching buffer fetch in the loop onto the preheader defs. */
   if (inv.count > 0) {
      struct hash_table *inv_map = _mesa_pointer_hash_table_create(NULL);
      for (unsigned i = 0; i < inv.count; ++i) {
         nir_instr *copy = nir_instr_clone(shader, inv.dag[i]);
         nir_builder_instr_insert(&b, copy);
         nir_foreach_src(copy, loop_buf_clone_remap_src, inv_map);
         _mesa_hash_table_insert(inv_map, nir_instr_def(inv.dag[i]),
                                 nir_instr_def(copy));
      }
      for (unsigned i = 0; i < first->num_srcs; ++i) {
         if (first->src[i].src_type == nir_tex_src_coord)
            continue;
         struct hash_entry *he =
            _mesa_hash_table_search(inv_map, first->src[i].src.ssa);
         if (he)
            nir_src_rewrite(&first->src[i].src, he->data);
      }
      _mesa_hash_table_destroy(inv_map, NULL);
   }
   for (unsigned t = 1; t < tex_count; ++t) {
      for (unsigned i = 0; i < first->num_srcs; ++i) {
         if (first->src[i].src_type == nir_tex_src_coord)
            continue;
         int sidx = nir_tex_instr_src_index(texs[t], first->src[i].src_type);
         assert(sidx >= 0);
         nir_src_rewrite(&texs[t]->src[sidx].src, first->src[i].src.ssa);
      }
   }

   const bool is_float =
      nir_alu_type_get_base_type(first->dest_type) == nir_type_float;
   const bool may_be_long =
      !(options && options->no_long_buffer) &&
      agx_texel_buffer_access_may_be_long(first->dest_type, 32,
                                          PIPE_FORMAT_NONE);
   const bool need_sparse =
      options && options->sparse_buffer_residency &&
      !(first->backend_flags & AGX_TEXTURE_FLAG_BUFFER_RESIDENT);
   const bool allow_long_32 = is_float && may_be_long && !need_sparse;

   nir_def *desc = buffer_texture_descriptor_ptr(&b, first, options);
   nir_def *raw_mode =
      load_buffer_metadata(&b, desc, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 32);
   nir_def *size = load_buffer_view_size(
      &b, desc, buffer_uses_sideband_metadata(options), options);
   nir_def *fast_kind =
      allow_long_32 ? remap_long_32bit_raw_kind(&b, raw_mode) : raw_mode;

   nir_def *is_fast_raw =
      nir_ult_imm(&b, nir_iadd_imm(&b, raw_mode, -1),
                  AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 - 1);
   if (allow_long_32)
      is_fast_raw = nir_ior(&b, is_fast_raw, is_long_32bit_raw_kind(&b, raw_mode));

   nir_def *raw_cond = nir_iand(&b, is_fast_raw, nir_ine_imm(&b, size, 0));
   const bool rgba32_only = (combined_mask & 0x8u) != 0;
   if (rgba32_only) {
      raw_cond = nir_iand(
         &b, raw_cond,
         nir_ieq_imm(&b, fast_kind, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32));
   } else if ((combined_mask & ~0x1u) == 0) {
      /* Scalar .x reads handle R32, RG32, RGB32, and RGBA32 in one loop. */
   } else if ((combined_mask & ~0x3u) == 0) {
      /* .xy reads handle RG32, RGB32, and RGBA32 in one branchless loop. */
      raw_cond = nir_iand(
         &b, raw_cond,
         nir_ine_imm(&b, nir_iand_imm(&b, fast_kind, 3u),
                     AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u));
   } else {
      /* .xyz reads handle RGB32 and RGBA32 in one branchless loop. */
      raw_cond = nir_iand(
         &b, raw_cond,
         nir_ior(&b,
                 nir_ieq_imm(&b, fast_kind, AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32),
                 nir_ieq_imm(&b, nir_iand_imm(&b, fast_kind, ~4u),
                             AGX_G17P_BUFFER_TEXTURE_RAW_RGB32)));
   }

   static_assert(AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 == 1u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 == 2u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_R32 == 3u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_RG32 == 4u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT == 5u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT == 7u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT == 8u &&
                    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 == 9u,
                 "loop raw buffer stride formula depends on raw kind encoding");
   nir_if *outer_if = nir_push_if(&b, raw_cond);
   nir_def *base = load_buffer_metadata(
      &b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
   nir_def *last = nir_iadd_imm(&b, size, -1);
   nir_def *stride =
      rgba32_only
         ? NULL
         : nir_iadd_imm(&b, nir_iand_imm(&b, nir_iadd_imm(&b, fast_kind, 1), 3),
                        1);

   nir_push_else(&b, outer_if);
   nir_def *hw_cond =
      nir_ieq_imm(&b, raw_mode, AGX_G17P_BUFFER_TEXTURE_RAW_NONE);
   if (need_sparse) {
      nir_def *sparse = load_buffer_residency_word(&b, desc);
      hw_cond = nir_iand(
         &b, hw_cond,
         nir_ult_imm(&b, sparse, 1u << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT));
   }
   nir_if *inner_if = nir_push_if(&b, hw_cond);
   nir_def *tail = load_buffer_metadata(
      &b, desc, AGX_G17P_BUFFER_TEXTURE_TAIL_OFFSET, 32);
   nir_pop_if(&b, inner_if);
   nir_pop_if(&b, outer_if);

   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_before_cf_node(&loop->cf_node),
                  nir_after_cf_node(&loop->cf_node));

   struct hash_table *raw_remap = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *hw_remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(
      &extracted, &outer_if->cf_node,
      nir_after_block(nir_if_last_then_block(outer_if)), raw_remap);
   nir_cf_list_clone_and_reinsert(
      &extracted, &inner_if->cf_node,
      nir_after_block(nir_if_last_then_block(inner_if)), hw_remap);
   nir_cf_reinsert(&extracted,
                   nir_before_block(nir_if_first_else_block(inner_if)));

   nir_block *inner_after =
      nir_cf_node_as_block(nir_cf_node_next(&inner_if->cf_node));
   nir_block *inner_then_end = nir_if_last_then_block(inner_if);
   nir_block *inner_else_end = nir_if_last_else_block(inner_if);
   nir_block *outer_after =
      nir_cf_node_as_block(nir_cf_node_next(&outer_if->cf_node));
   nir_block *outer_then_end = nir_if_last_then_block(outer_if);
   nir_block *outer_else_end = nir_if_last_else_block(outer_if);

   /* Build live-out merge phis before lowering cloned tex instructions so any
    * live-out fetch def is cleanly rewritten through the phis. */
   util_dynarray_foreach(&live_outs, nir_def *, orig_ptr) {
      nir_def *orig_def = *orig_ptr;
      struct hash_entry *raw_he = _mesa_hash_table_search(raw_remap, orig_def);
      struct hash_entry *hw_he = _mesa_hash_table_search(hw_remap, orig_def);
      assert(raw_he && hw_he);
      nir_def *raw_def = raw_he->data;
      nir_def *hw_def = hw_he->data;

      nir_phi_instr *inner_phi = nir_phi_instr_create(shader);
      nir_def_init(&inner_phi->instr, &inner_phi->def, orig_def->num_components,
                   orig_def->bit_size);
      nir_phi_instr_add_src(inner_phi, inner_then_end, hw_def);
      nir_phi_instr_add_src(inner_phi, inner_else_end, orig_def);
      nir_instr_insert(nir_before_block(inner_after), &inner_phi->instr);

      nir_phi_instr *outer_phi = nir_phi_instr_create(shader);
      nir_def_init(&outer_phi->instr, &outer_phi->def, orig_def->num_components,
                   orig_def->bit_size);
      nir_phi_instr_add_src(outer_phi, outer_then_end, raw_def);
      nir_phi_instr_add_src(outer_phi, outer_else_end, &inner_phi->def);
      nir_instr_insert(nir_before_block(outer_after), &outer_phi->instr);

      nir_foreach_use_including_if_safe(src, orig_def) {
         if (nir_src_is_if(src)) {
            if (loop_buf_cf_inside(&nir_src_use_if(src)->cf_node,
                                   &outer_if->cf_node))
               continue;
         } else {
            nir_instr *parent = nir_src_use_instr(src);
            if (parent == &inner_phi->instr || parent == &outer_phi->instr ||
                loop_buf_cf_inside(&parent->block->cf_node, &outer_if->cf_node))
               continue;
         }
         nir_src_rewrite(src, &outer_phi->def);
      }
   }

   /* Lower every cloned buffer fetch in the raw and HW fast-path loops. */
   for (unsigned t = 0; t < tex_count; ++t) {
      struct hash_entry *raw_he =
         _mesa_hash_table_search(raw_remap, &texs[t]->def);
      assert(raw_he);
      nir_tex_instr *raw_tex = nir_def_as_tex(raw_he->data);
      nir_builder rb = nir_builder_at(nir_before_instr(&raw_tex->instr));
      nir_def *coord = nir_steal_tex_src(raw_tex, nir_tex_src_coord);
      nir_def *val = emit_loop_raw_buffer_fetch(
         &rb, base, size, last, stride, fast_kind, coord,
         nir_tex_instr_result_size(raw_tex), tex_read_masks[t], rgba32_only,
         allow_long_32);
      nir_def_rewrite_uses(&raw_tex->def, val);
      nir_instr_remove(&raw_tex->instr);

      struct hash_entry *hw_he =
         _mesa_hash_table_search(hw_remap, &texs[t]->def);
      assert(hw_he);
      nir_tex_instr *hw_tex = nir_def_as_tex(hw_he->data);
      nir_builder hb = nir_builder_at(nir_before_instr(&hw_tex->instr));
      lower_loop_hw_buffer_fetch(&hb, hw_tex, size, tail);
   }

   _mesa_hash_table_destroy(raw_remap, NULL);
   _mesa_hash_table_destroy(hw_remap, NULL);
   util_dynarray_fini(&live_outs);

   *cloned_budget -= body_instrs * 2u;
   return true;
}

static void
collect_innermost_loops(struct exec_list *cf_list, struct util_dynarray *loops)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         collect_innermost_loops(&nif->then_list, loops);
         collect_innermost_loops(&nif->else_list, loops);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop_buf_cf_list_has_loop(&loop->body) ||
             loop_buf_cf_list_has_loop(&loop->continue_list)) {
            collect_innermost_loops(&loop->body, loops);
            collect_innermost_loops(&loop->continue_list, loops);
         } else {
            util_dynarray_append(loops, loop);
         }
      }
   }
}

static bool
unswitch_loop_buffer_formats(nir_shader *shader,
                             const struct agx_texture_lower_options *options)
{
   if (!(options->gen9 || options->gen10) || !options->buffer_metadata ||
       options->buffer_metadata_cb)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray loops;
      util_dynarray_init(&loops, NULL);
      collect_innermost_loops(&impl->body, &loops);

      unsigned cloned_budget = 1024;
      bool impl_progress = false;
      util_dynarray_foreach(&loops, nir_loop *, loop_ptr) {
         if (cloned_budget == 0)
            break;
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance);
         if (unswitch_loop_buffer_format(impl, *loop_ptr, options,
                                         &cloned_budget)) {
            impl_progress = true;
            nir_progress(true, impl, nir_metadata_none);
         }
      }

      util_dynarray_fini(&loops);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }
   return progress;
}

/* A texel offset counts as immediate when every component resolves to a
 * constant, including the per-component vector nir_lower_load_const_to_scalar
 * leaves behind. */
static bool
g17p_offset_is_constant(nir_def *offset)
{
   for (unsigned c = 0; c < offset->num_components; ++c) {
      if (!nir_scalar_is_const(nir_scalar_resolved(offset, c)))
         return false;
   }
   return true;
}

/* A signed x64 LOD in the 12-bit field of a G17P sampler bank-6 word, the
 * same bounds and truncation the immediate SMP LOD field uses. */
static nir_def *
pack_g17p_lod_field(nir_builder *b, nir_def *lod, float minimum, unsigned shift)
{
   nir_def *lod32 = nir_f2f32(b, lod);
   lod32 = nir_fmax(b, lod32, nir_imm_float(b, minimum));
   lod32 = nir_fmin(b, lod32, nir_imm_float(b, 2047.0f / 64.0f));
   nir_def *x64 = nir_f2i32(b, nir_fmul_imm(b, lod32, 64.0f));
   return nir_ishl_imm(b, nir_iand_imm(b, x64, 0xfff), shift);
}

static nir_def *
txf_texture_size(nir_builder *b, nir_tex_instr *tex)
{
   int src_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod_u32 =
      has_nonzero_lod(tex) ? nir_u2u32(b, tex->src[src_lod].src.ssa) : NULL;

   nir_def *size = nir_get_texture_size(b, tex);
   if (lod_u32) {
      nir_tex_instr *txs = nir_def_as_tex(size);
      int dst_lod = nir_tex_instr_src_index(txs, nir_tex_src_lod);
      assert(dst_lod >= 0);
      nir_src_rewrite(&txs->src[dst_lod].src, lod_u32);
   }
   return size;
}

/*
 * NIR indexes into array textures with unclamped floats (integer for txf). AGX
 * requires the index to be a clamped integer. Lower tex_src_coord into
 * tex_src_backend1 for array textures by type-converting and clamping.
 */
static bool
lower_regular_texture(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const struct agx_texture_lower_options *options = data;
   const bool gen9 = options && options->gen9;
   const bool native_bounds = options && (options->gen9 || options->gen10);
   const bool g18g = options && options->g18g;
   const bool robust_texel_fetch = !options || options->robust_texel_fetch;
   const bool hw_txf_bounds = options && options->hw_txf_bounds;
   b->cursor = nir_before_instr(instr);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return false;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      return lower_buffer_texture(b, tex, buffer_uses_sideband_metadata(options),
                                  options, AGX_BUFFER_FORMAT_UNKNOWN, false, -1,
                                  NULL);
   }

   /* Don't lower twice */
   if (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;

   /* An implicit clamp uses the hardware bias + minimum form. Frontends
    * keeping sampler bias in the descriptor need a zero shader bias here.
    * Do this after constant folding, which turns txb(0) back into tex, and
    * immediately pack both sources below. */
   if (tex->op == nir_texop_tex &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) {
      tex->op = nir_texop_txb;
      nir_tex_instr_add_src(tex, nir_tex_src_bias, nir_imm_float16(b, 0.0));
   }

   /* Get the coordinates */
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *ms_idx = nir_steal_tex_src(tex, nir_tex_src_ms_index);

   /* Apply txf workaround, see libagx_lower_txf_robustness */
   bool is_txf = ((tex->op == nir_texop_txf) || (tex->op == nir_texop_txf_ms));
   nir_def *g17p_txf_oob = NULL;
   nir_alu_instr *g17p_txf_zero_oob_alu =
      is_txf ? match_txf_zero_oob_bcsel(tex) : NULL;
   nir_def *g17p_txf_zero_oob =
      g17p_txf_zero_oob_alu ? g17p_txf_zero_oob_alu->src[0].src.ssa : NULL;
   bool g17p_txf_handled = false;

   /* G17P's raw integer fetch is memory-safe but does not return the Vulkan
    * robustness value for every out-of-view coordinate. Without image
    * robustness an out-of-view fetch is undefined and a null descriptor
    * swizzles every channel to zero, so only robust images need this. The older workaround
    * below relies on that value: it moves an invalid layer or level to an
    * out-of-range coordinate and keeps the level itself, which the G17P
    * indexed fetch cannot even take as an immediate. Predicate the whole
    * access explicitly, fetch texel (0,0) of level 0 for an invalid one so the
    * hardware access itself stays inside the view, and select the
    * robustImageAccess2 value after the fetch. */
   if (native_bounds && robust_texel_fetch && tex->op == nir_texop_txf &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_3D) &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0 &&
       !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {
      /* The size at the fetched level also counts array layers. A constant
       * zero component lies inside every valid level and layer (every valid
       * Gen9/Gen10 descriptor has extent >= 1 at every valid level, and a null
       * descriptor already swizzles every channel to zero on both Gen9 and
       * Gen10), so only the level check below can fail for it when there is no
       * separate texel offset. Skipping those components drops the size query
       * and bounds-check boilerplate from fetches of texel 0 or layer 0. */
      const bool no_offset =
         nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0;
      nir_def *size = NULL;
      g17p_txf_handled = true;
      for (unsigned c = 0; c < tex->coord_components; ++c) {
         if (no_offset && nir_scalar_is_zero(nir_scalar_resolved(coord, c)))
            continue;

         size = size ?: txf_texture_size(b, tex);
         nir_def *oob_c =
            nir_uge(b, nir_channel(b, coord, c), nir_channel(b, size, c));
         g17p_txf_oob = g17p_txf_oob ? nir_ior(b, g17p_txf_oob, oob_c) : oob_c;
      }

      if (has_nonzero_lod(tex)) {
         /* The fetch consumes a 32-bit level, see the end of lower_texture().
          * Select it at that width. */
         nir_src *lod_src =
            &tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src;
         nir_def *lod = nir_u2u32(b, lod_src->ssa);
         nir_def *levels = nir_build_texture_query(
            b, tex, nir_texop_query_levels, 1, nir_type_int32, false, false);
         nir_def *oob_lod = nir_uge(b, lod, levels);
         g17p_txf_oob =
            g17p_txf_oob ? nir_ior(b, g17p_txf_oob, oob_lod) : oob_lod;
         if (g17p_txf_zero_oob)
            g17p_txf_oob = nir_ior(b, g17p_txf_oob, g17p_txf_zero_oob);
         nir_src_rewrite(lod_src,
                         nir_bcsel(b, g17p_txf_oob, nir_imm_int(b, 0), lod));
      } else if (g17p_txf_zero_oob) {
         g17p_txf_oob = g17p_txf_oob
               ? nir_ior(b, g17p_txf_oob, g17p_txf_zero_oob)
               : g17p_txf_zero_oob;
      }

      if (g17p_txf_oob) {
         coord = nir_bcsel(b, g17p_txf_oob,
                           nir_imm_zero(b, coord->num_components,
                                        coord->bit_size),
                           coord);
      }
   } else if (hw_txf_bounds && tex->op == nir_texop_txf &&
              (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
               tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
               tex->sampler_dim == GLSL_SAMPLER_DIM_3D) &&
              nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0 &&
              !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {
      /* Spatial coordinates are bounded in hardware. On Gen9, an out-of-range
       * array layer clamps to the view's last layer instead of returning zero,
       * so check non-zero array layers against the view's layer count. */
      g17p_txf_handled = true;
      const bool check_layer =
         gen9 && tex->is_array &&
         !nir_scalar_is_zero(
            nir_scalar_resolved(coord, tex->coord_components - 1));
      if (check_layer) {
         const unsigned lc = tex->coord_components - 1;
         nir_def *size = txf_texture_size(b, tex);
         g17p_txf_oob =
            nir_uge(b, nir_channel(b, coord, lc), nir_channel(b, size, lc));
      }
      if (has_nonzero_lod(tex)) {
         /* Out-of-range LOD (including 65536/-65536 saturated to 0xFFFF before
          * 16-bit narrowing) must be checked against the view's mip count and
          * clamped to a safe hardware level. */
         nir_src *lod_src =
            &tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src;
         nir_def *lod = nir_u2u32(b, lod_src->ssa);
         nir_def *levels = nir_build_texture_query(
            b, tex, nir_texop_query_levels, 1, nir_type_int32, false, false);
         nir_def *oob_lod = nir_uge(b, lod, levels);
         g17p_txf_oob =
            g17p_txf_oob ? nir_ior(b, g17p_txf_oob, oob_lod) : oob_lod;
         if (g17p_txf_zero_oob)
            g17p_txf_oob = nir_ior(b, g17p_txf_oob, g17p_txf_zero_oob);
         nir_src_rewrite(lod_src,
                         nir_bcsel(b, g17p_txf_oob, nir_imm_int(b, 0), lod));
      } else if (g17p_txf_oob && g17p_txf_zero_oob) {
         g17p_txf_oob = nir_ior(b, g17p_txf_oob, g17p_txf_zero_oob);
      }
      if (check_layer && g17p_txf_oob) {
         const unsigned lc = tex->coord_components - 1;
         coord = nir_vector_insert_imm(
            b, coord,
            nir_bcsel(b, g17p_txf_oob, nir_imm_intN_t(b, 0, coord->bit_size),
                      nir_channel(b, coord, lc)),
            lc);
      }
   } else if (hw_txf_bounds && tex->op == nir_texop_txf_ms && ms_idx &&
              !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {
      /* Check the saturated sample index (and on Gen9, spatial X/Y and
       * non-zero array layer, since Gen9 clamps out-of-range 2D-MS spatial
       * coordinates instead of returning zero) against the view bounds so
       * hardware never fetches an invalid sample or clamped texel/layer and
       * robustImageAccess2 returns zero / alpha one. */
      g17p_txf_handled = true;
      nir_def *sample = nir_u2u32(b, ms_idx);
      nir_def *samples = nir_build_texture_query(
         b, tex, nir_texop_texture_samples, 1, nir_type_int32, false, false);
      g17p_txf_oob = nir_uge(b, sample, samples);
      const bool check_layer =
         gen9 && tex->is_array &&
         !nir_scalar_is_zero(
            nir_scalar_resolved(coord, tex->coord_components - 1));
      if (gen9) {
         nir_def *size = txf_texture_size(b, tex);
         nir_def *oob_xy = nir_ior(
            b, nir_uge(b, nir_channel(b, coord, 0), nir_channel(b, size, 0)),
            nir_uge(b, nir_channel(b, coord, 1), nir_channel(b, size, 1)));
         g17p_txf_oob = nir_ior(b, g17p_txf_oob, oob_xy);
         if (check_layer) {
            const unsigned lc = tex->coord_components - 1;
            g17p_txf_oob = nir_ior(
               b, g17p_txf_oob,
               nir_uge(b, nir_channel(b, coord, lc),
                       nir_channel(b, size, lc)));
         }
      }
      if (g17p_txf_zero_oob)
         g17p_txf_oob = nir_ior(b, g17p_txf_oob, g17p_txf_zero_oob);
      ms_idx = nir_bcsel(b, g17p_txf_oob, nir_imm_intN_t(b, 0, 16), ms_idx);
      if (check_layer) {
         const unsigned lc = tex->coord_components - 1;
         coord = nir_vector_insert_imm(
            b, coord,
            nir_bcsel(b, g17p_txf_oob, nir_imm_intN_t(b, 0, coord->bit_size),
                      nir_channel(b, coord, lc)),
            lc);
      }
   }

   /* Without image robustness an out-of-range layer only has to stay memory
    * safe. The Gen9/10 texture unit bounds the 16-bit layer to the view
    * itself (G17G returns zero past the view's last layer, see the sample
    * layer clamp below), so the layer check is only needed for robust images
    * there. */
   const bool check_txf_layer =
      tex->is_array && (!native_bounds || robust_texel_fetch);

   if (is_txf && !g17p_txf_handled && !g17p_txf_oob &&
       (has_nonzero_lod(tex) || check_txf_layer ||
        nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) &&
       !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {

      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod =
         lod_idx >= 0 ? tex->src[lod_idx].src.ssa : nir_undef(b, 1, 16);

      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

      /* libagx's integer-fetch robustness check consumes an integer mip
       * threshold, while the NIR source is floating point. */
      if (min_lod)
         min_lod = nir_f2u16(b, nir_fceil(b, min_lod));

      unsigned lidx = coord->num_components - 1;
      nir_def *layer = nir_channel(b, coord, lidx);

      /* Gen9/10 share the mip range, layout and layer-bound fields this
       * helper reads. Their width/height fields differ and are not read here.
       * Legacy mip fields overlap Gen10's sample/mipmap flags. */
      nir_def *(*lower)(nir_builder *, nir_def *, nir_def *, nir_def *,
                         nir_def *, nir_def *, nir_def *, nir_def *, nir_def *) =
         g18g            ? libagx_lower_txf_robustness_gen10
         : native_bounds ? libagx_lower_txf_robustness_gen9
                         : libagx_lower_txf_robustness;
      nir_def *replaced = lower(
         b, texture_descriptor_ptr(b, tex),
         nir_imm_bool(b, has_nonzero_lod(tex)), lod,
         nir_imm_bool(b, min_lod != NULL), min_lod ?: nir_undef(b, 1, 16),
         nir_imm_bool(b, check_txf_layer), layer, nir_channel(b, coord, 0));

      coord = nir_vector_insert_imm(b, coord, replaced, 0);
   }

   /* The layer is always the last component of the NIR coordinate, split it off
    * because we'll need to swizzle.
    */
   nir_def *layer = NULL;

   if (tex->is_array && tex->op != nir_texop_lod) {
      unsigned lidx = coord->num_components - 1;
      nir_scalar layer_scalar =
         nir_scalar_chase_movs(nir_scalar_resolved(coord, lidx));
      nir_def *unclamped_layer = NULL;

      /* G17P and G17G clamp the 16-bit hardware layer to the view in
       * hardware, so the software clamp to the layer count is dead weight
       * there. nir_get_texture_size() lowers to loading and DECODING the
       * packed descriptor -- once per indexed array sample -- purely to learn
       * the layer count, and on the CTS 4-lookup array-shadow shape that is
       * most of the shader: 1812 bytes with 17 device loads and ~79
       * iadd/isel, where Apple's compiler emits 316 bytes with ZERO device
       * loads from the same source. Dropping it takes that shader to 990.
       *
       * Verified on hardware with reproducers that read a distinct texel per
       * layer, so they detect which layer was sampled. G17P: 4- and 8-layer
       * images, requested layers 0/1/3/4/7/100/100000. G17G: a 12-layer 2D
       * array view, a 2-layer view at base layer 1, cube array views of 2
       * cubes and of 1 cube at base layer 6, layers 0..9/100/4095/65535/
       * 100000/1e9 and negative ones. All return the correctly clamped layer.
       * The clamp only sees the 16-bit layer, though: layer 65536 reads layer
       * 0, so saturate to 0xFFFF before the truncation. */
      const bool skip_layer_clamp = options && (options->gen9 || options->gen10);

      /* Round layer to nearest even */
      if (!is_txf) {
         unclamped_layer = try_lower_int_array_layer(
            b, layer_scalar, skip_layer_clamp,
            options ? options->ranges : NULL);

         if (!unclamped_layer) {
            unclamped_layer = nir_channel(b, coord, lidx);
            unclamped_layer = nir_fround_even(b, unclamped_layer);

            /* Explicitly round negative to avoid undefined behaviour when
             * constant folding. This is load bearing on x86 builds.
             */
            unclamped_layer =
               nir_fmax(b, unclamped_layer, nir_imm_float(b, 0.0f));

            if (skip_layer_clamp) {
               unclamped_layer =
                  nir_fmin(b, unclamped_layer, nir_imm_float(b, 65535.0f));
            }

            unclamped_layer = nir_f2u32(b, unclamped_layer);
         }
      } else {
         unclamped_layer = nir_channel(b, coord, lidx);
      }

      coord = nir_trim_vector(b, coord, lidx);

      /* For a cube array, the layer is zero-indexed component 3 of the
       * coordinate but the number of layers is component 2 of the txs result.
       */
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         assert(lidx == 3 && "4 components");
         lidx = 2;
      }

      /* Clamp to max layer = (# of layers - 1) for out-of-bounds handling.
       * Layer must be 16-bits for the hardware, drop top bits after clamping.
       *
       * For txf, we drop out-of-bounds components rather than clamp, see the
       * above txf robustness workaround.
       */
      if (!(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP) && !is_txf &&
          !skip_layer_clamp) {
         nir_def *txs = nir_get_texture_size(b, tex);
         nir_def *nr_layers = nir_channel(b, txs, lidx);
         nir_def *max_layer = nir_iadd_imm(b, nr_layers, -1);
         layer = nir_umin(b, unclamped_layer, max_layer);
      } else if (is_txf && hw_txf_bounds &&
                 unclamped_layer->bit_size > 16 &&
                 !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP) &&
                 !scalar_fits_u16(b->shader, options ? options->ranges : NULL,
                                  layer_scalar)) {
         /* The hardware texture unit bounds 16-bit layers to the view, but
          * wider layers >= 65536 would truncate and wrap into range. Saturate
          * unsigned layers to 65535 before truncating to 16 bits so any
          * out-of-range layer stays out of range in hardware. */
         layer = nir_umin(
            b, unclamped_layer,
            nir_imm_intN_t(b, 65535, unclamped_layer->bit_size));
      } else {
         layer = unclamped_layer;
      }

      layer = nir_u2u16(b, layer);
   }

   /* Combine layer and multisample index into 32-bit so we don't need a vec5 or
    * vec6 16-bit coordinate tuple, which would be inconvenient in NIR for
    * little benefit (a minor optimization, I guess).
    */
   nir_def *sample_array = (ms_idx && layer)
                              ? nir_pack_32_2x16_split(b, ms_idx, layer)
                           : ms_idx ? nir_u2u32(b, ms_idx)
                           : layer  ? nir_u2u32(b, layer)
                                    : NULL;

   /* Combine into the final 32-bit tuple */
   if (sample_array != NULL) {
      unsigned end = coord->num_components;
      coord = nir_pad_vector(b, coord, end + 1);
      coord = nir_vector_insert_imm(b, coord, sample_array, end);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord);

   /* G17P stages runtime offsets through sampler bank 6. Preserve a plain
    * component vector when the packer can publish X/Y with PACK_SMPIR. When
    * another operand shares that word, assemble its complete 32-bit value in
    * NIR and let the packer publish it once. Constants retain the compact
    * nibble-packed SMP immediate, and older generations retain their existing
    * packed register ABI. */
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);

   if (offset != NULL) {
      /* G18G: native runtime gathers consume two signed halfword inputs.
       * Keep the pair together through register allocation; PACK_SMPIR
       * inserts its low nibbles and merges any array layer. Only constants
       * use the compact immediate-offset representation. */
      if (g18g && tex->op == nir_texop_tg4 &&
          !g17p_offset_is_constant(offset)) {
         assert(offset->num_components == 2);
         nir_def *packed = nir_pack_32_2x16_split(
            b, nir_i2i16(b, nir_channel(b, offset, 0)),
            nir_i2i16(b, nir_channel(b, offset, 1)));
         nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
         goto offset_lowered;
      }

      /* G17G (generation 10) runtime offsets use the same PACK_SMPIR into
       * bank 6 as G17P, reading X and Y as separate 16-bit sources (native
       * texwit3/texwit4 d_auto, d_lvl2, d_bias1, d_grad, d_cmp*, d_gath*).
       * Keep the component vector, or the 2x16 pair for a gather, wherever
       * no array layer or register LOD/bias shares that bank. Those share
       * G17P's complete bank-6 word below: native G17G builds the same
       * layout (texwit3 d_lvlr: LOD f74=2 at bit 16, d_arr: layer f74=4 at
       * bit 0, X/Y f74=f76=5 at bits 12/28) with a register PACK_SMPIR
       * (f56=3) that the bank-6 PACK_SMPIR then merges (f51=2, f55=1). */
      if (options && options->gen10 && !g17p_offset_is_constant(offset) &&
          !tex->is_array && offset->num_components == 2) {
         const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         const int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
         const int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
         const bool register_level =
            (lod_idx >= 0 && !nir_src_is_const(tex->src[lod_idx].src)) ||
            (bias_idx >= 0 && !nir_src_is_const(tex->src[bias_idx].src)) ||
            min_idx >= 0;
         if (tex->op == nir_texop_tg4) {
            nir_def *packed = nir_pack_32_2x16_split(
               b, nir_i2i16(b, nir_channel(b, offset, 0)),
               nir_i2i16(b, nir_channel(b, offset, 1)));
            nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
            goto offset_lowered;
         }
         if (!register_level) {
            nir_tex_instr_add_src(tex, nir_tex_src_backend2, offset);
            goto offset_lowered;
         }
      }

      if ((gen9 || (options && options->gen10)) &&
          !g17p_offset_is_constant(offset)) {
         /* Gather's PACK_SMPIR form consumes X and Y as adjacent 16-bit
          * inputs.  Keep them in one 32-bit SSA value so register allocation
          * preserves that exact pair.  The generic runtime-offset path below
          * instead builds a complete bank-6 word for filtered samples; using
          * it for an array gather made the layer occupy X's low nibble and
          * produced wrong texels, while a plain gather arrived as two 32-bit
          * channels and was refused by the packer. */
         /* AGX3C (generation 10) stages an array gather's offset like an
          * array sample's: the layer word below (native texwit6 g_arr). */
         if (tex->op == nir_texop_tg4 &&
             !(options && options->gen10 && tex->is_array)) {
            assert(offset->num_components == 2);
            nir_def *packed = nir_pack_32_2x16_split(
               b, nir_i2i16(b, nir_channel(b, offset, 0)),
               nir_i2i16(b, nir_channel(b, offset, 1)));
            nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
            goto offset_lowered;
         }

         /* Array layer, register LOD/bias, and a runtime 2D offset occupy
          * complementary fields of sampler bank 6. Multiple PACK_SMPIR
          * instructions replace that word instead of composing it, so publish
          * one already packed word: layer in bits 0..11, signed X/Y nibbles in
          * bits 12/28, and signed x64 LOD in bits 16..27. COPY can then move
          * the complete word to bank 6.
          *
          * Explicit levels are nonnegative; biases retain the full signed
          * 12-bit range.  These are the same bounds and truncation used by
          * the immediate SMP field.
          *
          * A sample with a minimum LOD keeps the same word, as Apple's
          * register packs do. A gradient's minimum takes bits 16..27. A bias
          * keeps them, and its minimum takes bits 0..11 unless an array
          * layer owns them; the 2D-array minimum is staged separately. */
         const int level_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_lod);
         const int bias_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_bias);
         const int min_lod_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
         const bool has_min_lod = min_lod_idx >= 0 &&
            nir_src_bit_size(tex->src[min_lod_idx].src) == 16;
         const int packed_level_idx =
            has_min_lod && tex->op == nir_texop_txd ? min_lod_idx
            : level_idx >= 0                        ? level_idx
                                                    : bias_idx;
         const bool pack_level = packed_level_idx >= 0 &&
            (has_min_lod ||
             !nir_src_is_const(tex->src[packed_level_idx].src)) &&
            nir_src_bit_size(tex->src[packed_level_idx].src) == 16;
         const bool pack_array_layer = tex->is_array && layer != NULL;
         const bool bias_minimum = has_min_lod && !tex->is_array &&
            tex->op == nir_texop_txb;

         /* A 3D bias with a minimum publishes the Z nibble in bits 0..3 of
          * the same word; its minimum goes to a packed register SMP names.
          * Apple's texture3d bias + min_lod_clamp + runtime offset packs the
          * X/Y nibbles and bias into one word (17055402030c1c10f08a0300),
          * then adds Z at bank-6 bit 0 (1705540600020010f0c20200). */
         if (offset->num_components == 3 && bias_minimum &&
             tex->sampler_dim == GLSL_SAMPLER_DIM_3D && pack_level) {
            nir_def *z = nir_iand_imm(b, nir_channel(b, offset, 2), 0xf);
            nir_def *x = nir_ishl_imm(
               b, nir_iand_imm(b, nir_channel(b, offset, 0), 0xf), 12);
            nir_def *y = nir_ishl_imm(
               b, nir_iand_imm(b, nir_channel(b, offset, 1), 0xf), 28);
            nir_def *packed = nir_ior(
               b, pack_g17p_lod_field(b, tex->src[bias_idx].src.ssa, -32.0f, 16),
               nir_ior(b, z, nir_ior(b, x, y)));
            nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
            goto offset_lowered;
         }

         if (offset->num_components == 2 &&
             (pack_level || pack_array_layer)) {
            nir_def *packed =
               pack_array_layer
                  ? nir_iand_imm(b, nir_u2u32(b, layer), 0xfff)
               : bias_minimum
                  ? pack_g17p_lod_field(b, tex->src[min_lod_idx].src.ssa,
                                        0.0f, 0)
                  : nir_imm_int(b, 0);

            if (pack_level) {
               const bool signed_bias =
                  bias_idx >= 0 && packed_level_idx == bias_idx;
               packed = nir_ior(
                  b, packed,
                  pack_g17p_lod_field(b, tex->src[packed_level_idx].src.ssa,
                                      signed_bias ? -32.0f : 0.0f, 16));
            }

            nir_def *x =
               nir_ishl_imm(b,
                            nir_iand_imm(b, nir_channel(b, offset, 0), 0xf),
                            12);
            nir_def *y =
               nir_ishl_imm(b,
                            nir_iand_imm(b, nir_channel(b, offset, 1), 0xf),
                            28);
            packed = nir_ior(b, packed, nir_ior(b, x, y));
            nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
            goto offset_lowered;
         }

         nir_tex_instr_add_src(tex, nir_tex_src_backend2, offset);
         goto offset_lowered;
      }

      nir_def *packed = NULL;

      for (unsigned c = 0; c < offset->num_components; ++c) {
         nir_def *nibble = nir_iand_imm(b, nir_channel(b, offset, c), 0xF);
         /* G17P runtime gathers feed two 16-bit inputs to PACK_SMPIR.
          * Keep each nibble in its own half, including constants which the
          * backend folds back to the compact SMP immediate. */
         const unsigned stride = gen9 && tex->op == nir_texop_tg4 ? 16 : 4;
         nir_def *shifted = nir_ishl_imm(b, nibble, stride * c);

         /* We pack with iadd instead of ior to let us fuse in the shift with an
          * iadd-lsl instruction.
          */
         if (packed != NULL)
            packed = nir_iadd(b, packed, shifted);
         else
            packed = shifted;
      }

      nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
   }

offset_lowered:

   if (nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) {

      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
      nir_def *packed = nir_pack_32_2x16_split(b, bias, min_lod);
      nir_tex_instr_add_src(tex, nir_tex_src_lod_bias_min_agx, packed);
   }

   /* We reserve bound sampler #0 for texel fetch on every generation, so
    * offset API samplers by one. Bindless sampler handles already name their
    * heap entries directly and are left unchanged.
    */
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   if (!sampler)
      sampler = nir_imm_intN_t(b, tex->sampler_index, 16);

   if (!is_txf &&
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {
      nir_def *native_sampler =
         nir_iadd_imm(b, nir_u2u16(b, sampler), 1);

      /* HAL200's register/uniform sampler operand is the widened native-table
       * index. Immediate indices remain constants after folding, while a
       * dynamic API index must reach the backend as one 64-bit operand.
       * G18G's Gen10 register/uniform samplers use the same widened index. */
      if (gen9 || g18g)
         native_sampler = nir_u2u64(b, native_sampler);

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, native_sampler);
   }

   if (g17p_txf_oob) {
      b->cursor = nir_before_instr(instr);
      nir_def *oob_value = g17p_robust_oob_value(
         b, texture_descriptor_ptr(b, tex), tex->dest_type,
         tex->def.num_components, tex->def.bit_size, g17p_txf_zero_oob);
      b->cursor = nir_after_instr(instr);
      nir_def *robust = nir_bcsel(b, g17p_txf_oob, oob_value, &tex->def);
      if (g17p_txf_zero_oob_alu) {
         nir_def_rewrite_uses(&g17p_txf_zero_oob_alu->def, robust);
         if (options)
            ((struct agx_texture_lower_options *)options)->fused_txf_oob = true;
      } else {
         nir_def_rewrite_uses_after(&tex->def, robust);
      }
   }

   return true;
}

static bool
legalize_image_lod(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   nir_src *src;

#define CASE(op, idx)                                                          \
   case nir_intrinsic_##op:                                                    \
   case nir_intrinsic_bindless_##op:                                           \
      src = &intr->src[idx];                                                   \
      break;

   switch (intr->intrinsic) {
      CASE(image_load, 3)
      CASE(image_sparse_load, 3)
      CASE(image_store, 4)
      CASE(image_size, 1)
   default:
      return false;
   }

#undef CASE

   if (src->ssa->bit_size == 16)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(src, nir_i2i16(b, src->ssa));
   return true;
}

static nir_def *
txs_for_image(nir_builder *b, nir_intrinsic_instr *intr,
              unsigned num_components, unsigned bit_size, bool query_samples)
{
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   nir_def *lod = query_samples ? NULL : intr->src[1].ssa;
   nir_texop op = query_samples ? nir_texop_texture_samples : nir_texop_txs;

   nir_def *res =
      nir_build_tex(b, op, .texture_handle = intr->src[0].ssa, .lod = lod,
                    .dim = dim, .is_array = nir_intrinsic_image_array(intr),
                    .can_speculate = nir_instr_can_speculate(&intr->instr));

   /* Cube images are implemented as 2D arrays, so we need to divide here. */
   if (dim == GLSL_SAMPLER_DIM_CUBE && res->num_components > 2 &&
       !query_samples) {
      nir_def *divided = nir_udiv_imm(b, nir_channel(b, res, 2), 6);
      res = nir_vector_insert_imm(b, res, divided, 2);
   }

   return res;
}

static bool
lower_agx3_bindless_image_atomic(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   const struct agx_texture_lower_options *options = data;
   bool swap;
   if (intr->intrinsic == nir_intrinsic_bindless_image_atomic)
      swap = false;
   else if (intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap)
      swap = true;
   else
      return false;

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);

   b->cursor = nir_before_instr(&intr->instr);
   const nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);
   enum pipe_format format = nir_intrinsic_format(intr);
   const unsigned num_comps = intr->def.num_components;
   const unsigned bit_size = intr->def.bit_size;

   if (format == PIPE_FORMAT_NONE) {
      nir_alu_type type_ = nir_atomic_op_type(atomic_op);
      enum util_format_type format_type =
         type_ == nir_type_float ? UTIL_FORMAT_TYPE_FLOAT :
         type_ == nir_type_int   ? UTIL_FORMAT_TYPE_SIGNED :
                                   UTIL_FORMAT_TYPE_UNSIGNED;
      format = util_format_get_array(format_type, bit_size, num_comps, false,
                                     type_ != nir_type_float);
   }

   const unsigned blocksize_B = util_format_get_blocksize(format);
   nir_def *desc_address = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
   nir_def *valid = libagx_pbe_atomic_valid_gen9(
      b, desc_address, nir_imm_int(b, blocksize_B),
      nir_imm_bool(b, options->gen10));
   if (dim == GLSL_SAMPLER_DIM_BUF && options->buffer_metadata &&
       options->sparse_buffer_residency_stores) {
      nir_def *tex_desc = storage_field_from_pbe(
         b, desc_address, options->descriptor_generation, 0);
      nir_def *coord = nir_channel(b, intr->src[1].ssa, 0);
      valid = nir_iand(b, valid,
                       buffer_texel_write_resident(b, tex_desc, coord, options));
   }
   const bool result_used = !list_is_empty(&intr->def.uses);
   nir_def *zero = result_used ? nir_imm_zero(b, num_comps, bit_size) : NULL;

   const bool is_r32_format =
      format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT ||
      format == PIPE_FORMAT_R32_FLOAT;
   const bool fast_2d_r32 =
      dim == GLSL_SAMPLER_DIM_2D && !nir_intrinsic_image_array(intr) &&
      !(nir_intrinsic_access(intr) & ACCESS_SPARSE) && num_comps == 1 &&
      bit_size == 32 && blocksize_B == 4 && is_r32_format &&
      options->uniform_2d_r32_atomics &&
      _mesa_set_search(options->uniform_2d_r32_atomics, intr) != NULL;

   nir_push_if(b, valid);
   nir_def *global = NULL;
   if (fast_2d_r32) {
      const bool sideband = options->buffer_metadata || options->image_sideband;
      nir_def *sw_address =
         nir_iadd_imm(b, desc_address,
                      options->gen10 && !sideband
                         ? AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET
                         : AGX_G17P_IMAGE_ATOMIC_SW_FROM_PBE);
      nir_def *coord = intr->src[1].ssa;
      nir_def *shift = nir_imm_int(b, 2);
      nir_def *is_linear = libagx_pbe_is_linear_gen9(b, desc_address);

      nir_push_if(b, is_linear);
      nir_def *fits_u32 = libagx_pbe_linear_2d_fits_u32_gen9(
         b, desc_address, shift, nir_imm_bool(b, options->gen10));
      nir_push_if(b, fits_u32);
      nir_def *addr_lin32 = libagx_image_texel_address_2d_linear_u32_gen9(
         b, desc_address, sw_address, coord, shift);
      nir_def *global_lin32 =
         swap ? nir_global_atomic_swap(b, bit_size, addr_lin32, intr->src[3].ssa,
                                       intr->src[4].ssa, .atomic_op = atomic_op,
                                       .access = nir_intrinsic_access(intr))
              : nir_global_atomic(b, bit_size, addr_lin32, intr->src[3].ssa,
                                  .atomic_op = atomic_op,
                                  .access = nir_intrinsic_access(intr));
      nir_push_else(b, NULL);
      nir_def *addr_lin64 = libagx_image_texel_address_2d_linear_u64_gen9(
         b, desc_address, sw_address, coord, shift);
      nir_def *global_lin64 =
         swap ? nir_global_atomic_swap(b, bit_size, addr_lin64, intr->src[3].ssa,
                                       intr->src[4].ssa, .atomic_op = atomic_op,
                                       .access = nir_intrinsic_access(intr))
              : nir_global_atomic(b, bit_size, addr_lin64, intr->src[3].ssa,
                                  .atomic_op = atomic_op,
                                  .access = nir_intrinsic_access(intr));
      nir_pop_if(b, NULL);
      nir_def *global_lin =
         result_used ? nir_if_phi(b, global_lin32, global_lin64) : NULL;

      nir_push_else(b, NULL);
      nir_def *addr_tiled = libagx_image_texel_address_2d_tiled_u32_gen9(
         b, desc_address, sw_address, coord, shift,
         nir_imm_bool(b, options->gen10));
      nir_def *global_tiled =
         swap ? nir_global_atomic_swap(b, bit_size, addr_tiled, intr->src[3].ssa,
                                       intr->src[4].ssa, .atomic_op = atomic_op,
                                       .access = nir_intrinsic_access(intr))
              : nir_global_atomic(b, bit_size, addr_tiled, intr->src[3].ssa,
                                  .atomic_op = atomic_op,
                                  .access = nir_intrinsic_access(intr));
      nir_pop_if(b, NULL);

      global = result_used ? nir_if_phi(b, global_lin, global_tiled) : NULL;
   } else {
      nir_def *address = nir_bindless_image_texel_address(
         b, 64, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
         .image_dim = dim, .image_array = nir_intrinsic_image_array(intr),
         .format = format, .access = nir_intrinsic_access(intr));
      global =
         swap ? nir_global_atomic_swap(b, bit_size, address, intr->src[3].ssa,
                                       intr->src[4].ssa, .atomic_op = atomic_op,
                                       .access = nir_intrinsic_access(intr))
              : nir_global_atomic(b, bit_size, address, intr->src[3].ssa,
                                  .atomic_op = atomic_op,
                                  .access = nir_intrinsic_access(intr));
   }
   nir_pop_if(b, NULL);

   b->shader->info.use_lowered_image_to_global = true;
   if (result_used)
      nir_def_replace(&intr->def, nir_if_phi(b, global, zero));
   else
      nir_instr_remove(&intr->instr);
   return true;
}

/* Lower 64-bit ACCESS_ATOMIC bindless image loads and stores to 64-bit global
 * memory accesses (carrying ACCESS_ATOMIC so agx_nir_lower_global_atomic64()
 * serializes them through the striped spinlock table alongside 64-bit image
 * atomics). On AGX3, validate the PBE descriptor just like
 * lower_agx3_bindless_image_atomic(). */
static bool
lower_bindless_image_atomic64_load_store(nir_builder *b,
                                         nir_intrinsic_instr *intr, void *data)
{
   const struct agx_texture_lower_options *options = data;
   const bool is_load = intr->intrinsic == nir_intrinsic_bindless_image_load;
   const bool is_store = intr->intrinsic == nir_intrinsic_bindless_image_store;
   if (!is_load && !is_store)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (!(access & ACCESS_ATOMIC))
      return false;

   if (is_load ? intr->def.bit_size != 64 : nir_src_bit_size(intr->src[3]) != 64)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   enum pipe_format format = nir_intrinsic_format(intr);
   if (format == PIPE_FORMAT_NONE)
      format = PIPE_FORMAT_R64_UINT;

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const bool validate_pbe = options->gen9 || options->gen10;

   nir_def *zero = is_load ? nir_imm_int64(b, 0) : NULL;
   if (validate_pbe) {
      nir_def *desc_address =
         nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      nir_def *valid = libagx_pbe_atomic_valid_gen9(
         b, desc_address, nir_imm_int(b, util_format_get_blocksize(format)),
         nir_imm_bool(b, options->gen10));
      if (is_store && dim == GLSL_SAMPLER_DIM_BUF && options->buffer_metadata &&
          options->sparse_buffer_residency_stores) {
         nir_def *tex_desc = storage_field_from_pbe(
            b, desc_address, options->descriptor_generation, 0);
         nir_def *coord = nir_channel(b, intr->src[1].ssa, 0);
         valid = nir_iand(
            b, valid, buffer_texel_write_resident(b, tex_desc, coord, options));
      }
      nir_push_if(b, valid);
   }

   nir_def *address = nir_bindless_image_texel_address(
      b, 64, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
      .image_dim = dim, .image_array = array, .format = format,
      .access = access);

   if (is_load) {
      nir_def *val = nir_load_global(b, 1, 64, address, .align_mul = 8,
                                     .access = access);
      if (validate_pbe) {
         nir_pop_if(b, NULL);
         val = nir_if_phi(b, val, zero);
      }

      nir_def *res = val;
      if (intr->def.num_components > 1) {
         nir_def *chans[4] = {
            val,
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 1),
         };
         res = nir_vec(b, chans, intr->def.num_components);
      }

      b->shader->info.use_lowered_image_to_global = true;
      nir_def_replace(&intr->def, res);
   } else {
      nir_store_global(b, nir_channel(b, intr->src[3].ssa, 0), address,
                       .align_mul = 8, .access = access);
      if (validate_pbe)
         nir_pop_if(b, NULL);

      b->shader->info.use_lowered_image_to_global = true;
      nir_instr_remove(&intr->instr);
   }

   return true;
}

static nir_def *
image_texel_address(nir_builder *b, nir_intrinsic_instr *intr,
                    bool return_index,
                    enum agx_descriptor_generation descriptor_generation,
                    bool buffer_metadata, bool image_sideband)
{
   const bool gen9 = descriptor_generation == AGX_DESCRIPTOR_GENERATION_9;
   const bool gen10 = descriptor_generation == AGX_DESCRIPTOR_GENERATION_10;

   /* First, calculate the address of the PBE descriptor */
   nir_def *desc_address =
      nir_load_from_texture_handle_agx(b, intr->src[0].ssa);

   nir_def *coord = intr->src[1].ssa;

   /* For atomics, we always infer the format. Formatless multisampled image
    * stores use the return_index path, which only ignores the block size on
    * non-layered images (layered images divide layer_stride_sw by it).
    */
   enum pipe_format format = nir_intrinsic_format(intr);
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool layered = nir_intrinsic_image_array(intr) ||
                  (dim == GLSL_SAMPLER_DIM_CUBE) ||
                  (dim == GLSL_SAMPLER_DIM_3D);
   const bool dynamic_blocksize =
      format == PIPE_FORMAT_NONE && !return_index && (gen9 || gen10) &&
      dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_MS;
   assert((return_index && !layered) || format != PIPE_FORMAT_NONE ||
          dynamic_blocksize);

   nir_def *blocksize_B =
      nir_imm_int(b, format == PIPE_FORMAT_NONE
                        ? 0
                        : util_format_get_blocksize(format));

   if (dim == GLSL_SAMPLER_DIM_BUF && return_index) {
      return nir_channel(b, coord, 0);
   } else if (dim == GLSL_SAMPLER_DIM_BUF && (buffer_metadata || gen9)) {
      /* Buffer atomics receive the PBE handle, but Gen9 has no AGX2
       * software address/offset fields. Use the same sideband as buffer
       * loads and stores, relative to the start of the descriptor. Gen10
       * Gallium has no such record: the PBE is a plain linear packet whose
       * buffer field names the texels, so it falls through to the generic
       * path below. */
      nir_def *desc =
         storage_field_from_pbe(b, desc_address, descriptor_generation, 0);
      nir_def *base = load_buffer_metadata(
         b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
      /* The base is the view's exact address: a texture tail offset counts
       * the view's own elements, which need not be the access's. */
      return nir_iadd(b, base,
                      nir_imul(b, nir_u2u64(b, nir_channel(b, coord, 0)),
                               nir_u2u64(b, blocksize_B)));
   } else if (dim == GLSL_SAMPLER_DIM_BUF && !(gen9 || gen10)) {
      return libagx_buffer_texel_address(b, desc_address, coord, blocksize_B);
   } else if (gen9 || gen10) {
      /* The software-metadata ABI keeps the addressing word in the storage
       * tail after the texture/PBE pair on both Gen9 and Gen10. Gallium's
       * plain Gen10 descriptors instead keep it in the PBE's last eight
       * bytes. Select the offset from the descriptor ABI, not just the GPU
       * generation. A caller without the metadata record whose storage
       * image descriptors still carry the tail
       * (AGX_NIR_TEXTURE_IMAGE_SIDEBAND) reads it there too; its texel
       * buffers keep the plain Gen10 form. */
      const bool sideband =
         buffer_metadata || (image_sideband && dim != GLSL_SAMPLER_DIM_BUF);
      nir_def *sw_address =
         nir_iadd_imm(b, desc_address,
                      gen10 && !sideband
                         ? AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET
                         : AGX_G17P_IMAGE_ATOMIC_SW_FROM_PBE);
      if (dim == GLSL_SAMPLER_DIM_MS) {
         /* MS storage uses a linear PBE over the tiled allocation. Its
          * native width is the buffer window, not the source image width.
          * Reuse the eMRT store index and original aligned-width sideband. */
         nir_def *width_address = storage_field_from_pbe(
            b, desc_address, descriptor_generation,
            AGX_G17P_EMRT_ALIGNED_WIDTH_OFFSET);
         nir_def *ms_coord =
            layered ? coord
                    : nir_vector_insert_imm(b, coord, nir_imm_int(b, 0), 2);
         nir_def *index = libagx_emrt_ms_index_gen9(
            b, sw_address, width_address, ms_coord,
            nir_u2u32(b, intr->src[2].ssa), blocksize_B);
         if (return_index)
            return index;

         /* The linear Gen9 PBE stores address>>4 in the low 40 bits of
          * native words 2..3; the remaining bits are its row pitch. */
         nir_def *native23 = load_buffer_metadata(b, desc_address, 8, 64);
         nir_def *base = nir_ishl_imm(
            b, nir_iand_imm(b, native23, UINT64_C(0xffffffffff)), 4);
         return nir_iadd(
            b, base,
            nir_imul_imm(b, index, util_format_get_blocksize(format)));
      }
      return libagx_image_texel_address_gen9(
         b, desc_address, sw_address, coord, nir_u2u32(b, intr->src[2].ssa),
         blocksize_B, nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_1D),
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_MS), nir_imm_bool(b, layered),
         nir_imm_bool(b, return_index), nir_imm_bool(b, gen10));
   } else {
      return libagx_image_texel_address(
         b, desc_address, coord, nir_u2u32(b, intr->src[2].ssa), blocksize_B,
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_1D),
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_MS), nir_imm_bool(b, layered),
         nir_imm_bool(b, return_index));
   }
}

static void
lower_buffer_image(nir_builder *b, nir_intrinsic_instr *intr,
                   bool buffer_metadata,
                   const struct agx_texture_lower_options *options)
{
   assert(options != NULL);
   nir_def *coord_vector = intr->src[1].ssa;
   nir_def *coord = nir_channel(b, coord_vector, 0);
   /* The coordinate in the view, before the texture's tail offset */
   nir_def *view_coord = coord;
   const bool known_in_bounds =
      (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS) != 0;
   nir_def *oob = NULL;
   nir_def *sparse_desc = NULL, *sparse_word = NULL, *sparse_oob = NULL;
   nir_def *store_resident = NULL;
   nir_def *raw_word = NULL, *raw_kind = NULL, *raw_base = NULL;
   nir_def *raw_valid = NULL;

   /* A view past 2^28 texels has no usable 2D descriptor and is plain memory.
    * A declared format names the one kind the view can have. */
   const bool store = intr->intrinsic == nir_intrinsic_bindless_image_store;
   const bool rw = store ||
      intr->intrinsic == nir_intrinsic_bindless_image_load ||
      intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
   const nir_alu_type data_type = !rw ? nir_type_invalid
      : store ? nir_intrinsic_src_type(intr) : nir_intrinsic_dest_type(intr);
   const unsigned data_bits = !rw ? 0
      : store ? nir_src_bit_size(intr->src[3]) : intr->def.bit_size;
   const enum pipe_format format = nir_intrinsic_format(intr);
   const uint32_t format_kind =
      format == PIPE_FORMAT_NONE ? 0 : agx_texel_buffer_long_kind(format);
   struct hash_entry *raw_entry =
      options->raw_buffer_fallbacks
         ? _mesa_hash_table_search(options->raw_buffer_fallbacks, intr)
         : NULL;
   const bool handled_raw = raw_entry != NULL;
   nir_def *precomputed_size = handled_raw ? raw_entry->data : NULL;
   /* lower_buffer_image_raw() intentionally leaves RAW_LONG_* handling out of
    * its fast path for bindless_image_sparse_load and (when unbound pages need
    * software residency masking) bindless_image_load so long sparse views run
    * through lower_buffer_image() and query the residency bitmap. */
   const bool raw_long_in_fallback =
      intr->intrinsic == nir_intrinsic_bindless_image_sparse_load ||
      (intr->intrinsic == nir_intrinsic_bindless_image_load &&
       options->sparse_buffer_residency);
   if ((!handled_raw || raw_long_in_fallback) && buffer_metadata && rw &&
       !(options && options->no_long_buffer) &&
       agx_texel_buffer_access_may_be_long(data_type, data_bits, format)) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      /* A store's handle addresses the PBE, as below. */
      if (intr->intrinsic == nir_intrinsic_bindless_image_store)
         desc = storage_field_from_pbe(b, desc, options->descriptor_generation,
                                       0);
      raw_word =
         load_buffer_metadata(b, desc, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 32);
      raw_kind = format_kind ? nir_imm_int(b, format_kind) : raw_word;
      raw_base = load_buffer_metadata(
         b, desc, AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET, 64);
   }

   const bool need_tail_offset = buffer_metadata || !options->gen10;

   /* If we're not bindless, assume we don't need an offset (GL driver) */
   if (intr->intrinsic == nir_intrinsic_bindless_image_load ||
       intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {

      if (!known_in_bounds || need_tail_offset) {
         nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
         if (!known_in_bounds) {
            nir_def *size =
               precomputed_size
                  ? precomputed_size
                  : load_buffer_view_size(b, desc, buffer_metadata, options);
            oob = nir_uge(b, view_coord, size);
         }

         coord = apply_buffer_tail_offset(b, desc, desc, coord, buffer_metadata,
                                          options, false);

         /* imageLoad() reads the primary mapping, so an unbound page yields the
          * scratch page unless unbound pages stay unmapped under soft faults:
          * mask ordinary loads when sparse_buffer_residency is set. The
          * hardware residency component of a sparse load is never populated
          * for a texel buffer (its descriptor is a plain linear 2D texture,
          * never AGX_IMAGE_MODE_SPARSE), so sparse loads always consult the
          * residency bitmap regardless of sparse_buffer_residency.
          * Out-of-bounds loads return a defined zero texel through hardware
          * robustness and count as resident, matching
          * lower_sparse_buffer_texture(). */
         const bool is_sparse_load =
            intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
         if (buffer_metadata &&
             (options->sparse_buffer_residency || is_sparse_load)) {
            sparse_desc = desc;
            sparse_word = load_buffer_residency_word(b, desc);
            sparse_oob = oob;
         }
      }
   } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
      if (!known_in_bounds || need_tail_offset) {
         /* A store's handle addresses the PBE, which follows the native texture
          * at the start of the storage descriptor according to the generation's
          * storage layout.
          */
         nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
         nir_def *tex_desc = NULL;
         if (!known_in_bounds || buffer_metadata) {
            tex_desc = storage_field_from_pbe(b, desc,
                                              options->descriptor_generation, 0);
         }

         if (!known_in_bounds) {
            nir_def *size =
               precomputed_size
                  ? precomputed_size
                  : load_buffer_view_size(b, tex_desc, buffer_metadata, options);
            oob = nir_uge(b, view_coord, size);
         }

         coord = apply_buffer_tail_offset(b, desc, tex_desc, coord,
                                          buffer_metadata, options, true);
         if (buffer_metadata && options->sparse_buffer_residency_stores) {
            store_resident =
               buffer_texel_write_resident(b, tex_desc, view_coord, options);
         }
      }
   }

   /* The raw path checks the same size as the texture path, and addresses
    * the view by the bare coordinate from its exact address. */
   if (raw_kind)
      raw_valid = oob ? nir_inot(b, oob) : nir_imm_true(b);

   coord = buffer_coord_with_oob(b, coord, oob);

   /* Lower the buffer load/store to a 2D image load/store, matching the 2D
    * texture/PBE descriptor the driver supplies for buffer images.
    */
   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   if (buffer_metadata)
      nir_intrinsic_set_access(
         intr, nir_intrinsic_access(intr) | ACCESS_BUFFER_AGX);
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);

   nir_def *loaded = NULL;
   if (raw_kind) {
      const bool sparse =
         intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
      nir_if *raw_if = nir_push_if(
         b, format_kind
               ? nir_ieq_imm(b, raw_word, format_kind)
               : nir_uge_imm(b, raw_word, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8));
      nir_def *raw = NULL;
      if (store) {
         nir_push_if(b, store_resident ? nir_iand(b, raw_valid, store_resident)
                                       : raw_valid);
         libagx_buffer_raw_store(b, raw_base, view_coord, raw_kind,
                                 nir_pad_vector_imm_int(
                                    b, nir_u2u32(b, intr->src[3].ssa), 0, 4));
         nir_pop_if(b, NULL);
      } else {
         const unsigned data = intr->def.num_components - (sparse ? 1 : 0);
         const unsigned eff_read_mask =
            (nir_intrinsic_access(intr) & ACCESS_VOLATILE)
               ? BITFIELD_MASK(data)
               : (nir_def_components_read(&intr->def) & BITFIELD_MASK(data));
         nir_if *in_bounds = nir_push_if(b, raw_valid);
         nir_def *value =
            libagx_buffer_raw_load(b, raw_base, view_coord, raw_kind);
         nir_push_else(b, in_bounds);
         nir_def *oob_val = emit_long_raw_oob_value(
            b, format_kind, raw_kind, eff_read_mask);
         nir_pop_if(b, in_bounds);
         raw = nir_if_phi(b, value, oob_val);

         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < data; ++i) {
            comps[i] = nir_u2uN(b, nir_channel(b, raw, i), intr->def.bit_size);
         }
         if (sparse) {
            comps[data] =
               nir_imm_intN_t(b, AGX_RESIDENT, intr->def.bit_size);
         }
         raw = nir_vec(b, comps, intr->def.num_components);
      }
      nir_push_else(b, raw_if);
      nir_if *res_if = store_resident ? nir_push_if(b, store_resident) : NULL;
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      if (res_if)
         nir_pop_if(b, res_if);
      nir_block *else_block = nir_cursor_current_block(b->cursor);
      nir_pop_if(b, raw_if);

      if (!store) {
         loaded = nir_if_phi(b, raw, &intr->def);
         nir_def_rewrite_uses(&intr->def, loaded);

         /* That also took the phi's own source. */
         nir_phi_src *else_src =
            nir_phi_get_src_from_block(nir_def_as_phi(loaded), else_block);
         nir_src_rewrite(&else_src->src, &intr->def);
      }
   } else if (store_resident) {
      nir_if *res_if = nir_push_if(b, store_resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      nir_pop_if(b, res_if);
   }

   if (sparse_word) {
      const bool sparse =
         intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
      /* A sparse load's last component is the residency code, which the
       * hardware fills in from a descriptor that knows nothing about this
       * buffer's residency.  Replace it; zero the data either way. */
      const unsigned data = intr->def.num_components - (sparse ? 1 : 0);
      nir_def *value = loaded ? loaded : &intr->def;

      if (!loaded)
         b->cursor = nir_after_instr(&intr->instr);

      nir_def *copy = nir_mov(b, value);
      nir_def *resident;
      nir_def *masked = mask_unbound_buffer_texel(
         b, sparse_desc, sparse_word, view_coord, sparse_oob,
         nir_trim_vector(b, copy, data), &resident, options);

      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < data; ++i)
         comps[i] = nir_channel(b, masked, i);
      if (sparse) {
         comps[data] = nir_u2uN(
            b,
            nir_bcsel(b, resident, nir_imm_int(b, AGX_RESIDENT),
                      nir_imm_int(b, AGX_RESIDENT ^ 1)),
            intr->def.bit_size);
      }

      replace_buffer_texel(value, copy,
                           nir_vec(b, comps, intr->def.num_components));
   }
}

static void
lower_1d_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *coord = intr->src[1].ssa;
   bool is_array = nir_intrinsic_image_array(intr);
   nir_def *zero = nir_imm_intN_t(b, 0, coord->bit_size);

   if (is_array) {
      assert(coord->num_components >= 2);
      coord =
         nir_vec3(b, nir_channel(b, coord, 0), zero, nir_channel(b, coord, 1));
   } else {
      assert(coord->num_components >= 1);
      coord = nir_vec2(b, coord, zero);
   }

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
}

/*
 * Just like for txf, we need special handling around layers (and LODs, but we
 * don't support mipmapped images yet) for robust image_loads. See
 * libagx_lower_txf_robustness for more info.
 *
 * Gen9 and Gen10 texture units bound 16-bit array layers in hardware:
 * - Without image robustness (neither robust_texel_fetch nor hw_txf_bounds),
 *   out-of-range layers only need memory safety (null descriptors swizzle all
 *   channels to zero on the zero page), so no descriptor crawl or saturation
 *   is needed on Gen9 or Gen10.
 * - On Gen10 (M5 / M6), an out-of-range 16-bit array layer returns the
 *   robustImageAccess2 value (zero, alpha one for alpha-less formats) in
 *   hardware. Only 32-bit layers >= 65536 can truncate to a valid low 16-bit
 *   layer, so saturate wider layers to 0xFFFF instead of crawling the texture
 *   descriptor.
 * - On Gen9 (M3 / M4 / A18 Pro), an out-of-range layer clamps to the view's
 *   last layer instead of returning zero, so robust array loads still check
 *   non-zero layers against the descriptor's layer count. Constant layer 0 is
 *   always in bounds for every valid descriptor (depth >= 1) and safe on null
 *   descriptors, so it skips the descriptor crawl.
 */
static bool
lower_image_load_robustness(nir_builder *b, nir_intrinsic_instr *intr,
                            const struct agx_texture_lower_options *options)
{
   if (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)
      return false;

   /* We only need to worry about array-like loads */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (!nir_intrinsic_image_array(intr) && dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   const bool gen9 = options->gen9;
   const bool gen10 = options->gen10;
   const bool robust = options->robust_texel_fetch || options->hw_txf_bounds;

   if ((gen9 || gen10) && !robust)
      return false;

   /* Determine the coordinate component of the layer. Cubes and cube arrays
    * keep their array in their last non-array coordinate component, other
    * arrays are immediately after.
    */
   unsigned lidx = glsl_get_sampler_dim_coordinate_components(dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      lidx--;

   nir_def *coord = intr->src[1].ssa;
   nir_scalar layer_scalar = nir_scalar_resolved(coord, lidx);

   if (gen10) {
      if (coord->bit_size <= 16)
         return false;

      if (nir_scalar_is_const(layer_scalar)) {
         if (nir_scalar_as_uint(layer_scalar) <= UINT16_MAX)
            return false;

         nir_def *sat = nir_imm_intN_t(b, UINT16_MAX, coord->bit_size);
         nir_src_rewrite(&intr->src[1],
                         nir_vector_insert_imm(b, coord, sat, lidx));
         return true;
      }

      if (scalar_fits_u16(b->shader, options->ranges, layer_scalar))
         return false;

      nir_def *layer = nir_channel(b, coord, lidx);
      nir_def *sat =
         nir_umin(b, layer, nir_imm_intN_t(b, UINT16_MAX, coord->bit_size));
      nir_src_rewrite(&intr->src[1],
                      nir_vector_insert_imm(b, coord, sat, lidx));
      return true;
   }

   if (gen9 && nir_scalar_is_zero(layer_scalar))
      return false;

   nir_def *lod = nir_undef(b, 1, 16);
   nir_def *layer = nir_channel(b, coord, lidx);

   /* image_load is effectively the same as txf, reuse the txf lower */
   nir_def *(*lower)(nir_builder *, nir_def *, nir_def *, nir_def *,
                      nir_def *, nir_def *, nir_def *, nir_def *, nir_def *) =
      gen9 ? libagx_lower_txf_robustness_gen9 : libagx_lower_txf_robustness;
   nir_def *replaced = lower(
      b, nir_load_from_texture_handle_agx(b, intr->src[0].ssa),
      nir_imm_bool(b, false /* lower LOD */), lod,
      nir_imm_bool(b, false /* lower min LOD */), lod,
      nir_imm_bool(b, true /* lower layer */), layer, nir_channel(b, coord, 0));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, replaced, 0));
   return true;
}

nir_alu_type
agx_image_store_base_type(const nir_intrinsic_instr *intr)
{
   nir_alu_type base =
      nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
   if (base != nir_type_invalid)
      return base;

   enum pipe_format fmt = nir_intrinsic_format(intr);
   if (fmt == PIPE_FORMAT_NONE)
      return nir_type_invalid;

   if (util_format_is_pure_sint(fmt))
      return nir_type_int;
   if (util_format_is_pure_uint(fmt))
      return nir_type_uint;
   return nir_type_float;
}

static bool
lower_images(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   const struct agx_texture_lower_options *options = data;
   assert(options != NULL);
   const bool gen9 = options->gen9;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store: {
      /* lower_buffer_image() may move the access to a later block, where this
       * pass finds it again as a 2D image. */
      if (nir_intrinsic_access(intr) & ACCESS_BUFFER_AGX)
         return false;

      /* Ordinary (non-atomic) 64-bit integer image loads and stores operate on
       * 8-byte R32G32_UINT hardware descriptors: pack/unpack 64-bit values
       * to/from u32vec2 before dimension, buffer, and robustness lowering. */
      const bool is_load =
         intr->intrinsic == nir_intrinsic_image_load ||
         intr->intrinsic == nir_intrinsic_image_sparse_load ||
         intr->intrinsic == nir_intrinsic_bindless_image_load ||
         intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
      const bool is_sparse_load =
         intr->intrinsic == nir_intrinsic_image_sparse_load ||
         intr->intrinsic == nir_intrinsic_bindless_image_sparse_load;
      if (is_load && intr->def.bit_size == 64) {
         const unsigned orig_comps = intr->def.num_components;
         const unsigned data_comps =
            is_sparse_load ? orig_comps - 1 : orig_comps;
         nir_intrinsic_instr *load32 =
            nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
         load32->num_components = is_sparse_load ? 5 : 4;
         load32->def.num_components = load32->num_components;
         load32->def.bit_size = 32;
         nir_intrinsic_set_dest_type(load32, nir_type_uint32);
         if (nir_intrinsic_format(load32) == PIPE_FORMAT_R64_UINT ||
             nir_intrinsic_format(load32) == PIPE_FORMAT_R64_SINT)
            nir_intrinsic_set_format(load32, PIPE_FORMAT_R32G32_UINT);
         nir_builder_instr_insert(b, &load32->instr);

         b->cursor = nir_after_instr(&load32->instr);
         nir_def *val64 = nir_pack_64_2x32_split(
            b, nir_channel(b, &load32->def, 0),
            nir_channel(b, &load32->def, 1));
         nir_def *comps[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < data_comps; ++c) {
            if (c == 0)
               comps[c] = val64;
            else if (c == 3)
               /* Preserve load32.w: 1 on valid R32G32_UINT descriptors, 0 on
                * null descriptors (required for formatless null loads). */
               comps[c] = nir_u2u64(b, nir_channel(b, &load32->def, 3));
            else
               comps[c] = nir_imm_int64(b, 0);
         }
         if (is_sparse_load)
            comps[data_comps] = nir_u2u64(b, nir_channel(b, &load32->def, 4));
         nir_def_rewrite_uses(&intr->def, nir_vec(b, comps, orig_comps));
         nir_instr_remove(&intr->instr);

         intr = load32;
         b->cursor = nir_before_instr(&intr->instr);
      } else if (!is_load && nir_src_bit_size(intr->src[3]) == 64) {
         nir_def *scalar = nir_channel(b, intr->src[3].ssa, 0);
         nir_src_rewrite(&intr->src[3], nir_unpack_64_2x32(b, scalar));
         intr->num_components = 2;
         nir_intrinsic_set_src_type(intr, nir_type_uint32);
         if (nir_intrinsic_format(intr) == PIPE_FORMAT_R64_UINT ||
             nir_intrinsic_format(intr) == PIPE_FORMAT_R64_SINT)
            nir_intrinsic_set_format(intr, PIPE_FORMAT_R32G32_UINT);
      }

      /* Legalize MSAA index; non-multisample images ignore it and SPIR-V
       * passes undef, which later AGX3 matchers expect folded to 0. */
      nir_src_rewrite(&intr->src[2],
                      nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS
                         ? nir_u2u16(b, intr->src[2].ssa)
                         : nir_imm_intN_t(b, 0, 16));

      /* AGX3's imgwci storage image store encoding requires 32-bit data
       * channels. Widen sub-32-bit values (such as lowp/mediump spilled MRT
       * epilog outputs on M5 or mediump imageStore() calls) here so every
       * AGX3 image store path gets 32-bit data uniformly. */
      if ((gen9 || (options && options->gen10)) &&
          (intr->intrinsic == nir_intrinsic_image_store ||
           intr->intrinsic == nir_intrinsic_bindless_image_store) &&
          intr->src[3].ssa->bit_size < 32) {
         nir_alu_type base = agx_image_store_base_type(intr);
         /* Every valid NIR image_store producer either sets src_type (SPIR-V,
          * GLSL, tilebuffer lowering) or supplies a non-NONE pipe_format. */
         assert(base == nir_type_float || base == nir_type_int ||
                base == nir_type_uint);
         if (base == nir_type_float || base == nir_type_int ||
             base == nir_type_uint) {
            nir_def *value =
               nir_convert_to_bit_size(b, intr->src[3].ssa, base, 32);
            nir_src_rewrite(&intr->src[3], value);
            nir_intrinsic_set_src_type(intr, base | 32);
         }
      }

      if (is_load)
         lower_image_load_robustness(b, intr, options);

      switch (nir_intrinsic_image_dim(intr)) {
      case GLSL_SAMPLER_DIM_1D:
         lower_1d_image(b, intr);
         return true;

      case GLSL_SAMPLER_DIM_BUF:
         lower_buffer_image(b, intr, buffer_uses_sideband_metadata(options),
                            options);
         return true;

      default:
         return true;
      }
   }

   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
      nir_def_rewrite_uses(
         &intr->def,
         txs_for_image(
            b, intr, intr->def.num_components, intr->def.bit_size,
            intr->intrinsic == nir_intrinsic_bindless_image_samples));
      return true;

   case nir_intrinsic_bindless_image_texel_address:
      nir_def_rewrite_uses(
         &intr->def,
         image_texel_address(b, intr, false, options->descriptor_generation,
                             buffer_uses_sideband_metadata(options),
                             options->image_sideband));
      return true;

   case nir_intrinsic_is_sparse_texels_resident:
      /* Residency information is in bit 0, so we need to mask. Unclear what's
       * in the upper bits. For now, let's match the blob.
       */
      nir_def_replace(
         &intr->def,
         nir_ieq_imm(b, nir_iand_imm(b, intr->src[0].ssa, 1), AGX_RESIDENT));
      return true;

   case nir_intrinsic_sparse_residency_code_and:
      /* ior because residency codes are inverted from NIR */
      nir_def_replace(&intr->def,
                      nir_ior(b, intr->src[0].ssa, intr->src[1].ssa));
      return true;

   case nir_intrinsic_image_size:
   case nir_intrinsic_image_texel_address:
      UNREACHABLE("should've been lowered");

   default:
      return false;
   }
}

/*
 * Map out-of-bounds multisampled image stores (and optional 2D image loads) to
 * 0xFFF0, which will become an out-of-bounds hardware access. This gives cheap
 * robustness2.
 *
 * Storage texel buffers are bounds-checked in lower_buffer_image() after
 * adding the buffer offset and before 2D remapping, matching
 * lower_buffer_texture(): 0xFFF0 maps to row 3 of a 16384-wide buffer texture,
 * which lies in bounds for large views and shared descriptor-buffer texel
 * windows.
 */
static bool
lower_robustness(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;
   default:
      return false;
   }

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   unsigned size_components = nir_image_intrinsic_coord_components(intr);
   /* G17P needs an explicit bounds predicate to make ordinary 2D image loads
    * return zero.  Its ordinary 2D stores are already bounds-safe, and adding
    * imageSize() to them leaves a redundant destination-descriptor crawl that
    * prevents the native sampled-image-to-storage-image path from matching.
    * Sparse-load residency semantics are not covered by this lowering. */
   const bool lower_2d = data && *(const bool *)data &&
                         intr->intrinsic == nir_intrinsic_image_deref_load &&
                         dim == GLSL_SAMPLER_DIM_2D && !array;

   if (lower_2d)
      size_components = 2;

   nir_def *deref = intr->src[0].ssa;
   nir_def *coord = intr->src[1].ssa;

   if (!lower_2d &&
       !(dim == GLSL_SAMPLER_DIM_MS &&
         intr->intrinsic == nir_intrinsic_image_deref_store))
      return false;

   /* Bounds check the coordinate */
   nir_def *size =
      nir_image_deref_size(b, size_components, 32, deref, nir_imm_int(b, 0),
                           .image_dim = dim, .image_array = array);
   nir_def *checked_coord =
      lower_2d ? nir_trim_vector(b, coord, size_components) : coord;
   nir_def *oob = nir_bany(b, nir_uge(b, checked_coord, size));

   /* Bounds check the sample */
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b, 32, deref, .image_dim = dim,
                                                 .image_array = array);

      oob = nir_ior(b, oob, nir_uge(b, intr->src[2].ssa, samples));
   }

   /* Replace the last coordinate component with a large coordinate for
    * out-of-bounds. We pick 0xFFF0 as it fits in 16-bit, exceeds every 2D
    * image extent and array layer bound, and is not signed as 32-bit so we
    * won't get in-bounds coordinates for arrays due to two's complement
    * wraparound.
    *
    * This ensures the resulting hardware coordinate is definitely
    * out-of-bounds, giving hardware-level robustness2 behaviour.
    */
   unsigned c = size_components - 1;
   nir_def *r =
      nir_bcsel(b, oob, nir_imm_int(b, 0xFFF0), nir_channel(b, coord, c));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, r, c));

   /* G17P does not return zero for every far-out coordinate encoding.  Keep
    * the hardware access itself in-bounds-safe, then make robustness2's load
    * value explicit from the same bounds predicate. */
   if (lower_2d && intr->intrinsic == nir_intrinsic_image_deref_load) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *robust = nir_bcsel(
         b, oob, nir_imm_zero(b, intr->def.num_components,
                              intr->def.bit_size),
         &intr->def);
      nir_def_rewrite_uses_after(&intr->def, robust);
   }

   return true;
}

/*
 * Early texture lowering passes, called by the driver before lowering
 * descriptor bindings. That means these passes operate on texture derefs. The
 * purpose is to make descriptor crawls explicit in the NIR, so that the driver
 * can accurately lower descriptors after this pass but before calling
 * the full agx_nir_lower_texture.
 */
static bool lower_texture_early(nir_shader *s, bool support_lod_bias,
                                bool lower_2d_robustness,
                                bool shadow_keeps_sampler_bias);

bool
agx_nir_lower_texture_early(nir_shader *s, bool support_lod_bias)
{
   return lower_texture_early(s, support_lod_bias, false, false);
}

static bool
lower_g17p_3d_runtime_offset(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int offset =
      nir_tex_instr_src_index(tex, nir_tex_src_offset);
   /* Coordinate addition scales the offset by the base level, which is only
    * right when the base level is sampled. A bias with a minimum LOD, which
    * selects other levels, keeps its native staged offset; an immediate
    * offset keeps SMP's. */
   return tex->sampler_dim == GLSL_SAMPLER_DIM_3D && offset >= 0 &&
          !g17p_offset_is_constant(tex->src[offset].src.ssa) &&
          !(tex->op == nir_texop_txb &&
            nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 &&
            nir_tex_instr_src_index(tex, nir_tex_src_projector) < 0);
}

enum g17p_3d_runtime_offset_mode {
   G17P_3D_RUNTIME_OFFSET = BITFIELD_BIT(0),
   G17P_PROJECTED_3D_RUNTIME_OFFSET = BITFIELD_BIT(1),
};

static unsigned
g17p_3d_runtime_offset_modes(const nir_shader *s)
{
   unsigned modes = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (!lower_g17p_3d_runtime_offset(instr, NULL))
               continue;

            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            modes |= G17P_3D_RUNTIME_OFFSET;
            if (nir_tex_instr_src_index(tex, nir_tex_src_coord) >= 0 &&
                nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0)
               modes |= G17P_PROJECTED_3D_RUNTIME_OFFSET;
         }
      }
   }

   return modes;
}

/* Compose a projected 3D runtime offset in homogeneous coordinates before
 * the projective divide:
 *
 *   (coord + offset * (q / size)) / q == coord / q + offset / size
 *
 * This preserves the API's project-then-offset value while avoiding a second
 * add after the projected coordinate has already been quantized. The FFMA
 * form has the same arithmetic instruction count as lowering projection and
 * offset independently. */
static bool
lower_g17p_projected_3d_runtime_offset(nir_builder *b, nir_instr *instr,
                                       UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int projector_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_projector);
   const int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || coord_idx < 0 ||
       projector_idx < 0 || offset_idx < 0 ||
       g17p_offset_is_constant(tex->src[offset_idx].src.ssa))
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *coord = nir_f2fN(b, tex->src[coord_idx].src.ssa, 32);
   nir_def *projector =
      nir_f2fN(b, nir_steal_tex_src(tex, nir_tex_src_projector), 32);
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);
   nir_def *size_rcp = nir_frcp(b, nir_i2f32(b,
      nir_get_texture_size(b, tex)));
   nir_def *homogeneous_scale = nir_fmul(b, size_rcp, projector);
   nir_def *homogeneous =
      nir_ffma(b, nir_i2f32(b, offset), homogeneous_scale, coord);
   const int new_coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(new_coord_idx >= 0);
   nir_src_rewrite(&tex->src[new_coord_idx].src,
                   nir_fmul(b, homogeneous, nir_frcp(b, projector)));
   return true;
}

/* nir_lower_tex intentionally leaves rectangle samples implicit because
 * they have no mip chain. AGX3 still requires an explicit level outside a
 * derivative-capable stage. The sampler retains unnormalized coordinates;
 * this changes only the LOD operand, just like ordinary non-fragment tex.
 * Run after sampler-bias lowering, whose bias is ignored in these stages.
 */
static bool
lower_rectangle_lod(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (nir_shader_supports_implicit_lod(b->shader) ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_RECT ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_steal_tex_src(tex, nir_tex_src_bias);
   tex->op = nir_texop_txl;
   nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0));
   return true;
}

/* G17P reads a texture instruction's operands according to its descriptor's
 * dimension: a 2D operation on a 2D-array descriptor, or the reverse, loses
 * its level and coordinates. D3D binds either view type to either
 * declaration, so hk describes every sampled 2D view as a 2D array
 * (hk_image_view.c), and every 2D operation samples layer 0 of it. Gallium
 * keeps 2D descriptors, so it must not run this.
 */
static bool
lower_g17p_2d_to_array(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array)
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_tg4:
   case nir_texop_lod:
      break;
   default:
      return false;
   }

   tex->is_array = true;
   if (tex->op == nir_texop_lod)
      return true; /* its coordinate never has a layer */

   const int idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = tex->src[idx].src.ssa;
   b->cursor = nir_before_instr(&tex->instr);
   nir_src_rewrite(&tex->src[idx].src,
                   nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1),
                            nir_imm_zero(b, 1, coord->bit_size)));
   tex->coord_components = 3;
   return true;
}

bool
agx_nir_lower_g17p_2d_to_array(nir_shader *s)
{
   return nir_shader_tex_pass(s, lower_g17p_2d_to_array,
                              nir_metadata_control_flow, NULL);
}

enum level_uniform {
   LEVEL_UNIFORM_UNREAD = 0,
   LEVEL_UNIFORM_LEVEL,
   LEVEL_UNIFORM_BIAS,
   LEVEL_UNIFORM_OTHER,
};

/* What the texture instruction reading `src` does with it: a level or a bias
 * that AGX3B can stage at bank + 6 as a finished word, or else. */
static enum level_uniform
level_uniform_use(nir_src *src)
{
   if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_tex)
      return LEVEL_UNIFORM_OTHER;

   nir_tex_instr *tex = nir_instr_as_tex(nir_src_use_instr(src));
   const bool bias = tex->op == nir_texop_txb;
   const bool is_2d = tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
   const bool is_3d =
      tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array &&
      !tex->is_shadow;
   if ((tex->op != nir_texop_txl && !bias) || (!is_2d && !is_3d) ||
       tex->is_sparse ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx) >= 0)
      return LEVEL_UNIFORM_OTHER;

   const int level =
      nir_tex_instr_src_index(tex, bias ? nir_tex_src_bias : nir_tex_src_lod);
   const int coord = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   const int offset = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
   if (level < 0 || &tex->src[level].src != src || coord < 0 ||
       (offset >= 0 && !nir_src_is_const(tex->src[offset].src)))
      return LEVEL_UNIFORM_OTHER;

   nir_def *xyl = tex->src[coord].src.ssa;
   const unsigned want_coords = is_3d ? 3 : (tex->is_array ? 3 : 2);
   if (xyl->num_components != want_coords)
      return LEVEL_UNIFORM_OTHER;

   if (tex->is_array) {
      nir_scalar layer = nir_scalar_resolved(xyl, 2);
      if (!nir_scalar_is_const(layer) || nir_scalar_as_uint(layer) != 0)
         return LEVEL_UNIFORM_OTHER;
   }

   return bias ? LEVEL_UNIFORM_BIAS : LEVEL_UNIFORM_LEVEL;
}

static enum level_uniform
level_uniform_load(nir_intrinsic_instr *load, bool preamble)
{
   if (preamble || load->def.bit_size != 16 || load->def.num_components != 1)
      return LEVEL_UNIFORM_OTHER;

   enum level_uniform kind = LEVEL_UNIFORM_UNREAD;
   nir_foreach_use_including_if(src, &load->def) {
      const enum level_uniform use = level_uniform_use(src);
      if (use == LEVEL_UNIFORM_OTHER || (kind && kind != use))
         return LEVEL_UNIFORM_OTHER;
      kind = use;
   }
   return kind;
}

/* AGX3B and non-G18G AGX3C samplers read a register level or bias, and the
 * layer of an array, from one staged word at bank + 6 (pack_g17p_lod_field).
 * A level that is the same for the whole draw, such as the sampler bias D3D
 * adds to every SampleLevel(), would otherwise be moved to a register and
 * packed by every invocation. Let the constant program store the finished word,
 * which publications and direct-staged samples copy straight from the uniform
 * file.
 *
 * When `allow_half_stores` is set (non-G18G AGX3C, where def_size_agx3()
 * reserves an aligned 2-half slot [h, h+1] for scalar 16-bit general exports
 * without widening them to 32-bit stores), aligned even-base 16x1 stores whose
 * upper half h+1 is neither read nor written are also eligible.
 */
bool
agx_nir_pack_uniform_levels_ex(nir_shader *s, bool allow_half_stores)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT &&
       s->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_function_impl *preamble = NULL;
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble)
         preamble = impl;
   }
   if (!preamble)
      return false;

   uint8_t kinds[AGX_NUM_UNIFORMS] = {0};
   bool any = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_preamble ||
                nir_intrinsic_preamble_class(load) !=
                   nir_preamble_class_general)
               continue;

            const enum level_uniform kind =
               level_uniform_load(load, impl == preamble);
            const unsigned base = nir_intrinsic_base(load);
            const unsigned halves =
               MAX2(load->def.bit_size / 16, 1) * load->def.num_components;
            for (unsigned h = base; h < MIN2(base + halves, AGX_NUM_UNIFORMS);
                 ++h) {
               if (kind == LEVEL_UNIFORM_UNREAD)
                  continue;
               kinds[h] =
                  !kinds[h] || kinds[h] == kind ? kind : LEVEL_UNIFORM_OTHER;
            }
            any |= kind == LEVEL_UNIFORM_LEVEL || kind == LEVEL_UNIFORM_BIAS;
         }
      }
   }
   if (!any)
      return false;

   /* The word needs both halves of an aligned general uniform, with every
    * preamble write overlapping [h, h+1] being an aligned 32x1 or 16x1 store
    * to h (def_size_agx3 reserves the aligned pair [h, h+1] for scalar 16-bit
    * exports, leaving h+1 unused on AGX3C where half exports are not widened). */
   bool has_store[AGX_NUM_UNIFORMS] = {false};
   bool bad_store[AGX_NUM_UNIFORMS] = {false};
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(store) != nir_preamble_class_general)
            continue;

         const unsigned base = nir_intrinsic_base(store);
         const nir_def *value = store->src[0].ssa;
         const unsigned halves =
            MAX2(value->bit_size / 16, 1) * value->num_components;
         const bool word =
            (value->bit_size == 32 ||
             (allow_half_stores && value->bit_size == 16)) &&
            value->num_components == 1 && !(base & 1) &&
            base + 1 < AGX_NUM_UNIFORMS;
         if (word) {
            has_store[base] = true;
         } else {
            for (unsigned h = base; h < MIN2(base + halves, AGX_NUM_UNIFORMS);
                 ++h)
               bad_store[h] = bad_store[h & ~1u] = true;
         }
      }
   }

   bool any_packed = false;
   for (unsigned h = 0; h + 1 < AGX_NUM_UNIFORMS; h += 2) {
      if ((kinds[h] != LEVEL_UNIFORM_LEVEL && kinds[h] != LEVEL_UNIFORM_BIAS) ||
          kinds[h + 1] != LEVEL_UNIFORM_UNREAD || !has_store[h] ||
          bad_store[h] || bad_store[h + 1]) {
         kinds[h] = LEVEL_UNIFORM_OTHER;
         continue;
      }
      any_packed = true;
   }
   if (!any_packed)
      return false;

   bool progress = false;
   nir_builder b = nir_builder_create(preamble);
   nir_foreach_block(block, preamble) {
      nir_def *last_val[AGX_NUM_UNIFORMS / 2] = {NULL};
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(store) != nir_preamble_class_general)
            continue;

         const unsigned base = nir_intrinsic_base(store);
         if (base + 1 >= AGX_NUM_UNIFORMS || (base & 1) ||
             (kinds[base] != LEVEL_UNIFORM_LEVEL &&
              kinds[base] != LEVEL_UNIFORM_BIAS))
            continue;

         nir_def *orig = store->src[0].ssa;
         if (last_val[base >> 1] == orig) {
            /* Repeated identical store in the same block with no intervening
             * write or preamble read of `base` is dead. */
            nir_instr_remove(instr);
            continue;
         }
         last_val[base >> 1] = orig;

         b.cursor = nir_before_instr(instr);
         nir_def *level = orig->bit_size == 16 ? orig : nir_u2u16(&b, orig);
         nir_src_rewrite(
            &store->src[0],
            pack_g17p_lod_field(
               &b, level,
               kinds[base] == LEVEL_UNIFORM_BIAS ? -32.0f : 0.0f, 16));
         progress = true;
      }
   }
   if (!progress)
      return false;

   nir_foreach_function_impl(impl, s) {
      if (impl != preamble) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
               if (load->intrinsic != nir_intrinsic_load_preamble ||
                   nir_intrinsic_preamble_class(load) !=
                      nir_preamble_class_general)
                  continue;
               const unsigned base = nir_intrinsic_base(load);
               if (base >= AGX_NUM_UNIFORMS || (base & 1) ||
                   (kinds[base] != LEVEL_UNIFORM_LEVEL &&
                    kinds[base] != LEVEL_UNIFORM_BIAS))
                  continue;

               load->def.bit_size = 32;
               nir_foreach_use(src, &load->def) {
                  nir_instr_as_tex(nir_src_use_instr(src))->backend_flags |=
                     AGX_TEXTURE_FLAG_LEVEL_WORD;
               }
            }
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return true;
}

bool
agx_nir_pack_uniform_levels(nir_shader *s)
{
   return agx_nir_pack_uniform_levels_ex(s, false);
}

bool
agx_nir_lower_rectangle_lod(nir_shader *s)
{
   return nir_shader_tex_pass(s, lower_rectangle_lod,
                              nir_metadata_control_flow, NULL);
}

/* Integer fetches, whose offset is plain coordinate addition. */
static bool
lower_agx3_fetch_offset(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   return tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;
}

bool
agx_nir_lower_g17p_texture_early(nir_shader *s, bool support_lod_bias,
                                 bool sampler_has_lod_bias)
{
   bool progress = false;
   const unsigned runtime_offset_modes =
      g17p_3d_runtime_offset_modes(s);

   /* The AGX3 texture_load has no witnessed integer-offset form. A fetch
    * offset, single or multisampled, is defined as integer coordinate
    * addition, so lower it before descriptor binding instead of admitting an
    * unencodable backend source. The robustness checks added later compare the
    * coordinate alone, so it must include the offset by then.
    * (.lower_txf_offset leaves multisampled fetches alone.) */
   NIR_PASS(progress, s, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_offset_filter = lower_agx3_fetch_offset,
            });
   if (runtime_offset_modes & G17P_PROJECTED_3D_RUNTIME_OFFSET) {
      NIR_PASS(progress, s, nir_shader_instructions_pass,
               lower_g17p_projected_3d_runtime_offset,
               nir_metadata_control_flow, NULL);
   }
   /* A depth comparison keeps its sampler's bias in the descriptor: the
    * AGX3B comparison sample has no witnessed per-lane level form in the
    * vertex stage, where a GLSL `texture()` arrives as an explicit level
    * zero, and folding a bias into that level would leave the shape
    * unencodable. agx_upload_samplers() packs the field to match. A Gen4
    * sampler has no bias field to keep it in, so there the shader applies
    * it like any other bias. */
   progress |= lower_texture_early(s, support_lod_bias, false,
                                   sampler_has_lod_bias);
   NIR_PASS(progress, s, agx_nir_lower_rectangle_lod);

   /* No qualified runtime-offset ABI can place 3D Z beside the gradient
    * banks, and the inferred bank-8 continuation fails filtered samples on
    * hardware. Lower a dynamic 3D offset to normalized coordinate addition
    * after the common early pass has projected coordinates. The witnessed
    * immediate-offset form remains unchanged. */
   if (runtime_offset_modes & G17P_3D_RUNTIME_OFFSET) {
      NIR_PASS(progress, s, nir_lower_tex,
               &(nir_lower_tex_options){
                  .lower_offset_filter = lower_g17p_3d_runtime_offset,
               });
   }
   return progress;
}

static bool
lower_agx3d_implicit_min_lod(nir_builder *b, nir_tex_instr *tex,
                             UNUSED void *data)
{
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       !nir_shader_supports_implicit_lod(b->shader))
      return false;

   if (nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(coord_idx >= 0);

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *lod;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT) {
      lod = nir_imm_float(b, 0.0f);
   } else {
      nir_def *coord = tex->src[coord_idx].src.ssa;
      unsigned spatial_components =
         tex->coord_components - (tex->is_array ? 1 : 0);
      nir_def *spatial =
         nir_f2fN(b, nir_trim_vector(b, coord, spatial_components), 32);
      nir_def *dPdx = nir_ddx(b, spatial);
      nir_def *dPdy = nir_ddy(b, spatial);

      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         nir_def *size = nir_i2f32(b, nir_get_texture_size(b, tex));
         nir_def *abs_p = nir_fabs(b, spatial);
         nir_def *abs_x = nir_channel(b, abs_p, 0);
         nir_def *abs_y = nir_channel(b, abs_p, 1);
         nir_def *abs_z = nir_channel(b, abs_p, 2);

         nir_def *cond_z = nir_fge(b, abs_z, nir_fmax(b, abs_x, abs_y));
         nir_def *cond_y = nir_fge(b, abs_y, nir_fmax(b, abs_x, abs_z));

         unsigned yzx[3] = {1, 2, 0};
         unsigned xzy[3] = {0, 2, 1};

         nir_def *Q = nir_bcsel(
            b, cond_z, spatial,
            nir_bcsel(b, cond_y, nir_swizzle(b, spatial, xzy, 3),
                      nir_swizzle(b, spatial, yzx, 3)));
         nir_def *dQdx = nir_bcsel(
            b, cond_z, dPdx,
            nir_bcsel(b, cond_y, nir_swizzle(b, dPdx, xzy, 3),
                      nir_swizzle(b, dPdx, yzx, 3)));
         nir_def *dQdy = nir_bcsel(
            b, cond_z, dPdy,
            nir_bcsel(b, cond_y, nir_swizzle(b, dPdy, xzy, 3),
                      nir_swizzle(b, dPdy, yzx, 3)));

         nir_def *rcp_Q_z = nir_frcp(b, nir_channel(b, Q, 2));
         nir_def *tmp = nir_fmul(b, nir_trim_vector(b, Q, 2), rcp_Q_z);
         nir_def *dx = nir_fmul(
            b, rcp_Q_z,
            nir_fsub(b, nir_trim_vector(b, dQdx, 2),
                     nir_fmul(b, tmp, nir_channel(b, dQdx, 2))));
         nir_def *dy = nir_fmul(
            b, rcp_Q_z,
            nir_fsub(b, nir_trim_vector(b, dQdy, 2),
                     nir_fmul(b, tmp, nir_channel(b, dQdy, 2))));

         nir_def *M = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
         nir_def *L = nir_channel(b, size, 0);
         lod = nir_fadd_imm(
            b,
            nir_fmul_imm(b, nir_flog2(b, nir_fmul(b, L, nir_fmul(b, L, M))),
                         0.5f),
            -1.0f);
      } else {
         unsigned component_mask = nir_component_mask(spatial_components);
         nir_def *size = nir_channels(
            b, nir_i2f32(b, nir_get_texture_size(b, tex)), component_mask);
         nir_def *scaled_dx = nir_fmul(b, dPdx, size);
         nir_def *scaled_dy = nir_fmul(b, dPdy, size);
         nir_def *rho2 = nir_fmax(b, nir_fdot(b, scaled_dx, scaled_dx),
                                  nir_fdot(b, scaled_dy, scaled_dy));
         lod = nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f);
      }
   }

   if (tex->op == nir_texop_txb) {
      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
      assert(bias != NULL);
      lod = nir_fadd(b, lod, nir_f2f32(b, bias));
   }

   nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
   assert(min_lod != NULL);
   lod = nir_fmax(b, lod, nir_f2f32(b, min_lod));

   tex->op = nir_texop_txl;
   nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
   return true;
}

/* AGX3B samples a cube comparison with a bias and a minimum LOD, but has no
 * such form for a cube array comparison (agx3_emit_texture_sample()), so
 * sample those at the clamped level. */
static bool
lower_agx3b_cube_array_shadow_min_lod(nir_builder *b, nir_tex_instr *tex,
                                      void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || !tex->is_array ||
       !tex->is_shadow)
      return false;

   return lower_agx3d_implicit_min_lod(b, tex, data);
}

static nir_def *
agx3d_get_texture_levels(nir_builder *b, nir_tex_instr *tex)
{
   unsigned num_srcs = 0;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_texture_deref ||
          tex->src[i].src_type == nir_tex_src_texture_offset ||
          tex->src[i].src_type == nir_tex_src_texture_handle)
         num_srcs++;
   }

   nir_tex_instr *query = nir_tex_instr_create(b->shader, num_srcs);
   query->op = nir_texop_query_levels;
   query->sampler_dim = tex->sampler_dim;
   query->is_array = tex->is_array;
   query->texture_index = tex->texture_index;
   query->texture_non_uniform = tex->texture_non_uniform;
   query->dest_type = nir_type_int32;

   unsigned dst = 0;
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_texture_deref ||
          tex->src[i].src_type == nir_tex_src_texture_offset ||
          tex->src[i].src_type == nir_tex_src_texture_handle) {
         query->src[dst].src_type = tex->src[i].src_type;
         query->src[dst].src = nir_src_for_ssa(tex->src[i].src.ssa);
         dst++;
      }
   }

   nir_def_init(&query->instr, &query->def, 1, 32);
   nir_builder_instr_insert(b, &query->instr);
   return &query->def;
}

static bool
lower_agx3d_txl_runtime_offset(nir_builder *b, nir_tex_instr *tex,
                               UNUSED void *data)
{
   if (tex->op != nir_texop_txl || tex->sampler_dim == GLSL_SAMPLER_DIM_RECT)
      return false;

   const int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (offset_idx < 0 || g17p_offset_is_constant(tex->src[offset_idx].src.ssa))
      return false;

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (coord_idx < 0 || lod_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *coord = tex->src[coord_idx].src.ssa;
   nir_def *lod = nir_f2f32(b, tex->src[lod_idx].src.ssa);
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);

   unsigned spatial_components =
      tex->coord_components - (tex->is_array ? 1 : 0);
   nir_def *txs0 =
      nir_trim_vector(b, nir_get_texture_size(b, tex), spatial_components);
   nir_def *levels = agx3d_get_texture_levels(b, tex);
   nir_def *max_level = nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0));

   /* Vulkan mip level selection for nearest-mipmap: clamp(ceil(lod + 0.5) - 1, 0, max_level). */
   nir_def *level = nir_f2i32(
      b, nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f),
                  nir_imm_float(b, 0.0f)));
   level = nir_imin(b, level, max_level);

   nir_def *size = nir_imax(b, nir_ushr(b, txs0, level), nir_imm_int(b, 1));
   nir_def *scale = nir_frcp(b, nir_i2f32(b, size));
   nir_def *spatial =
      nir_f2fN(b, nir_trim_vector(b, coord, spatial_components), 32);
   nir_def *offset_spatial =
      nir_fadd(b, spatial, nir_fmul(b, nir_i2f32(b, offset), scale));

   nir_def *new_coord = offset_spatial;
   if (tex->is_array) {
      unsigned a = tex->coord_components - 1;
      new_coord = nir_pad_vector(b, offset_spatial, tex->coord_components);
      new_coord = nir_vector_insert_imm(
         b, new_coord, nir_f2fN(b, nir_channel(b, coord, a), 32), a);
   }

   const int new_coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(new_coord_idx >= 0);
   nir_src_rewrite(&tex->src[new_coord_idx].src, new_coord);
   return true;
}

static bool
lower_agx3d_runtime_offset(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op == nir_texop_tg4 || tex->op == nir_texop_txf)
      return false;

   const int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   return offset >= 0 && !g17p_offset_is_constant(tex->src[offset].src.ssa);
}

/*
 * AGX3D early texture lowering: runs the common AGX3 early pass, then lowers
 * texture forms that AGX3D does not encode directly in hardware SMP:
 *  - min_lod on implicit/biased/gradient samples (lowered to explicit LOD)
 *  - 3D and shadow gradient samples (lowered to explicit LOD)
 *  - non-gather runtime texel offsets (folded into normalized coordinates,
 *    scaled by the sampled mip level for explicit LOD)
 */
/* Lower nir_tex_src_min_lod introduced after agx_nir_lower_agx3d_texture_early
 * (e.g. by VK_EXT_image_view_min_lod eager or lazy twin lowering) to explicit
 * LOD, since AGX3D does not encode hardware min_lod on implicit/biased/gradient
 * samples. */
bool
agx_nir_lower_agx3d_min_lod(nir_shader *s)
{
   bool progress = false;

   NIR_PASS(progress, s, nir_shader_tex_pass, lower_agx3d_implicit_min_lod,
            nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_clamp = true,
            });

   return progress;
}

bool
agx_nir_lower_agx3d_texture_early(nir_shader *s, bool support_lod_bias,
                                  bool sampler_has_lod_bias)
{
   bool progress =
      agx_nir_lower_g17p_texture_early(s, support_lod_bias,
                                       sampler_has_lod_bias);

   NIR_PASS(progress, s, nir_shader_tex_pass, lower_agx3d_implicit_min_lod,
            nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_clamp = true,
               .lower_txd_3d = true,
               .lower_txd_shadow = true,
               .lower_txd_cube_map = true,
            });

   NIR_PASS(progress, s, nir_shader_tex_pass, lower_agx3d_txl_runtime_offset,
            nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_offset_filter = lower_agx3d_runtime_offset,
            });

   return progress;
}

static bool
lower_texture_early(nir_shader *s, bool support_lod_bias,
                    bool lower_2d_robustness, bool shadow_keeps_sampler_bias)
{
   bool progress = false;

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_robustness,
            nir_metadata_control_flow, &lower_2d_robustness);

   nir_lower_tex_options lower_tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
      .lower_tg4_offsets = true,
      .lower_index_to_offset = true,
      .lower_sampler_lod_bias = support_lod_bias,
      .keep_sampler_lod_bias_for_shadow = shadow_keeps_sampler_bias,
      .sampler_lod_bias_applied_flags = AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED,

      /* Unclear if/how mipmapped 1D textures work in the hardware. */
      .lower_1d = true,

      /* XXX: Metal seems to handle just like 3D txd, so why doesn't it work?
       * TODO: Stop using this lowering
       */
      .lower_txd_cube_map = true,
   };

   NIR_PASS(progress, s, nir_lower_tex, &lower_tex_options);
   return progress;
}

static bool
lower_lod_clamp(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (min_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_txl) {
      /* Explicit LOD has no separate hardware minimum operand. Clamp before
       * legalizing to fp16, at the precision of the requested LOD. */
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      assert(lod_idx >= 0);
      nir_def *lod = tex->src[lod_idx].src.ssa;
      nir_src_rewrite(&tex->src[lod_idx].src,
                      nir_fmax(b, lod, nir_f2fN(b, min_lod, lod->bit_size)));
      return true;
   }

   /* txb is packed below; txd keeps its gradient + minimum operand. */
   return false;
}

static bool
saturate_hw_txf_srcs(nir_builder *b, nir_tex_instr *tex,
                     struct hash_table **ranges)
{
   if (tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)
      return false;

   nir_tex_src_type src_type;
   if (tex->op == nir_texop_txf)
      src_type = nir_tex_src_lod;
   else if (tex->op == nir_texop_txf_ms)
      src_type = nir_tex_src_ms_index;
   else
      return false;

   int idx = nir_tex_instr_src_index(tex, src_type);
   if (idx < 0)
      return false;

   nir_def *val = tex->src[idx].src.ssa;
   if (scalar_fits_u16(b->shader, ranges,
                       nir_scalar_chase_movs(nir_scalar_resolved(val, 0))))
      return false;

   /* Unsigned saturation to 0xFFFF preserves every valid level/sample while
    * preventing 32-bit values such as 65536 or -65536 from truncating to 0
    * when nir_legalize_16bit_sampler_srcs() narrows the source to 16 bits. */
   b->cursor = nir_before_instr(&tex->instr);
   nir_src_rewrite(&tex->src[idx].src,
                   nir_umin(b, val, nir_imm_intN_t(b, 65535, val->bit_size)));
   return true;
}

static bool
saturate_hw_txf_srcs_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   return saturate_hw_txf_srcs(b, nir_instr_as_tex(instr), data);
}

static bool
saturate_hw_txf_srcs_pass(nir_shader *s)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      struct hash_table *ranges = NULL;
      progress |= nir_function_instructions_pass(
         impl, saturate_hw_txf_srcs_instr, nir_metadata_control_flow, &ranges);
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
   }
   return progress;
}

static bool
lower_images_pass(nir_shader *s, struct agx_texture_lower_options *options)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      struct hash_table *ranges = NULL;
      options->ranges = &ranges;
      progress |= nir_function_intrinsics_pass(
         impl, lower_images, nir_metadata_none, (void *)options);
      options->ranges = NULL;
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
   }
   return progress;
}

static bool
lower_regular_texture_pass(nir_shader *s,
                           struct agx_texture_lower_options *options)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      struct hash_table *ranges = NULL;
      options->ranges = &ranges;
      progress |= nir_function_instructions_pass(
         impl, lower_regular_texture, nir_metadata_none, (void *)options);
      options->ranges = NULL;
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
   }
   return progress;
}

static bool
lower_texture(nir_shader *s, unsigned generation, bool buffer_metadata,
              bool robust_texel_fetch, uint64_t sparse_ro_offset,
              bool sparse_buffer_residency,
              agx_buffer_texture_metadata_cb buffer_metadata_cb)
{
   bool progress = false;
   const bool g18g = generation & AGX_NIR_TEXTURE_GENERATION_G18G;
   const bool image_sideband = generation & AGX_NIR_TEXTURE_IMAGE_SIDEBAND;
   const bool hw_txf_bounds = generation & AGX_NIR_TEXTURE_HW_TXF_BOUNDS;
   const bool level_zero_extent = generation & AGX_NIR_TEXTURE_LEVEL_ZERO_EXTENT;
   const bool no_long_buffer = generation & AGX_NIR_TEXTURE_NO_LONG_BUFFER;
   const bool sparse_buffer_residency_stores =
      generation & AGX_NIR_TEXTURE_SPARSE_BUFFER_STORES;
   generation &= ~(AGX_NIR_TEXTURE_SPARSE_BUFFER_STORES |
                   AGX_NIR_TEXTURE_NO_LONG_BUFFER |
                   AGX_NIR_TEXTURE_LEVEL_ZERO_EXTENT |
                   AGX_NIR_TEXTURE_HW_TXF_BOUNDS |
                   AGX_NIR_TEXTURE_GENERATION_G18G |
                   AGX_NIR_TEXTURE_IMAGE_SIDEBAND);
   const enum agx_descriptor_generation descriptor_generation =
      generation ? (enum agx_descriptor_generation)generation
                 : AGX_DESCRIPTOR_GENERATION_7;
   const bool gen9 = descriptor_generation == AGX_DESCRIPTOR_GENERATION_9;
   struct agx_texture_lower_options options = {
      .descriptor_generation = descriptor_generation,
      .gen9 = gen9,
      .gen10 = descriptor_generation == AGX_DESCRIPTOR_GENERATION_10,
      .g18g = g18g && descriptor_generation == AGX_DESCRIPTOR_GENERATION_10,
      .buffer_metadata = buffer_metadata,
      .image_sideband = image_sideband,
      .level_zero_extent = level_zero_extent,
      .buffer_metadata_cb = buffer_metadata_cb,
      .robust_texel_fetch = robust_texel_fetch,
      .hw_txf_bounds = hw_txf_bounds,
      .sparse_ro_offset = sparse_ro_offset,
      .sparse_buffer_residency = sparse_buffer_residency,
      .sparse_buffer_residency_stores = sparse_buffer_residency_stores,
      .no_long_buffer = no_long_buffer,
   };

   nir_tex_src_type_constraints tex_constraints_32 = {
      [nir_tex_src_coord] = {true, 32},
      [nir_tex_src_comparator] = {true, 32},
      [nir_tex_src_offset] = {true, 32},
      [nir_tex_src_ddx] = {true, 32},
      [nir_tex_src_ddy] = {true, 32},
   };

   nir_tex_src_type_constraints tex_constraints = {
      [nir_tex_src_lod] = {true, 16},
      [nir_tex_src_bias] = {true, 16},
      [nir_tex_src_ms_index] = {true, 16},
      [nir_tex_src_min_lod] = {true, 16},
      [nir_tex_src_texture_offset] = {true, 16},
      [nir_tex_src_sampler_offset] = {true, 16},
   };

   /* Lower non-sparse 32-bit storage texel buffers (and > 2^28 long views) to
    * raw device memory before inserting image fences so the fast path skips
    * PBE->tex fences and shares the device-memory domain with image atomics.
    */
   struct agx_raw_buffer_fence_info raw_fence_info = {0};
   if (buffer_metadata && !buffer_metadata_cb) {
      raw_fence_info.mem_writes = _mesa_pointer_set_create(NULL);
      raw_fence_info.mem_reads = _mesa_pointer_set_create(NULL);
      raw_fence_info.no_hoist_ifs = _mesa_pointer_set_create(NULL);
      options.raw_buffer_fallbacks = _mesa_pointer_hash_table_create(NULL);
      NIR_PASS(progress, s, lower_buffer_image_raw, &options, &raw_fence_info,
               options.raw_buffer_fallbacks);
   }

   /* Insert fences before lowering image atomics, since image atomics need
    * different fencing than other image operations.
    */
   NIR_PASS(progress, s, nir_shader_intrinsics_pass, fence_image,
            nir_metadata_control_flow, NULL);
   NIR_PASS(progress, s, fence_image_atomics_ex, is_image_atomic,
            raw_fence_info.mem_writes ? &raw_fence_info : NULL);
   _mesa_set_destroy(raw_fence_info.mem_writes, NULL);
   _mesa_set_destroy(raw_fence_info.mem_reads, NULL);
   _mesa_set_destroy(raw_fence_info.no_hoist_ifs, NULL);

   NIR_PASS(progress, s, nir_shader_intrinsics_pass,
            lower_bindless_image_atomic64_load_store, nir_metadata_none,
            (void *)&options);

   if (gen9 || options.gen10) {
      bool has_2d_image_atomic = false;
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if ((intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
                    intr->intrinsic ==
                       nir_intrinsic_bindless_image_atomic_swap) &&
                   nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D &&
                   !nir_intrinsic_image_array(intr) &&
                   !(nir_intrinsic_access(intr) & ACCESS_SPARSE)) {
                  has_2d_image_atomic = true;
                  break;
               }
            }
            if (has_2d_image_atomic)
               break;
         }
         if (has_2d_image_atomic)
            break;
      }

      if (has_2d_image_atomic) {
         nir_divergence_analysis(s);
         options.uniform_2d_r32_atomics = _mesa_pointer_set_create(NULL);
         nir_foreach_function_impl(impl, s) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if ((intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
                       intr->intrinsic ==
                          nir_intrinsic_bindless_image_atomic_swap) &&
                      nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D &&
                      !nir_intrinsic_image_array(intr) &&
                      !(nir_intrinsic_access(intr) & ACCESS_SPARSE) &&
                      !nir_def_is_divergent_at_use_block(intr->src[0].ssa,
                                                         block)) {
                     _mesa_set_add(options.uniform_2d_r32_atomics, intr);
                  }
               }
            }
         }
      }

      NIR_PASS(progress, s, nir_shader_intrinsics_pass,
               lower_agx3_bindless_image_atomic, nir_metadata_none,
               (void *)&options);
      _mesa_set_destroy(options.uniform_2d_r32_atomics, NULL);
      options.uniform_2d_r32_atomics = NULL;
   }

   NIR_PASS(progress, s, nir_lower_image_atomics_to_global, NULL, NULL);

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, legalize_image_lod,
            nir_metadata_control_flow, NULL);
   NIR_PASS(progress, s, lower_images_pass, &options);
   _mesa_hash_table_destroy(options.raw_buffer_fallbacks, NULL);
   options.raw_buffer_fallbacks = NULL;
   /* Widen 16-bit texture coordinates, comparators, offsets, and gradients
    * (e.g. from GLES mediump lowering) to 32-bit before any texture pass
    * compares them against 32-bit sizes, packs bank-6 offsets, or calls
    * libagx_lower_txf_robustness* helpers whose parameters are 32-bit. */
   NIR_PASS(progress, s, nir_legalize_16bit_sampler_srcs, tex_constraints_32);
   /* AGX3 samples in the explicit-level stages have no gradient form with a
    * minimum LOD (the packers refuse it), so a clamped gradient sample there,
    * from the API or from image view minLod, samples the clamped level its
    * gradients select. */
   if ((gen9 || options.gen10) &&
       agx3_vertex_explicit_lod_stage(s->info.stage,
                                      gen9 ? AGX_ISA_ENCODING_AGX3B
                                           : AGX_ISA_ENCODING_AGX3C)) {
      NIR_PASS(progress, s, nir_lower_tex,
               &(nir_lower_tex_options){
                  .lower_txd_clamp = true,
               });
   }
   if (gen9) {
      NIR_PASS(progress, s, nir_shader_tex_pass,
               lower_agx3b_cube_array_shadow_min_lod,
               nir_metadata_control_flow, NULL);
   }
   NIR_PASS(progress, s, nir_shader_tex_pass, lower_lod_clamp,
            nir_metadata_control_flow, NULL);
   if (hw_txf_bounds) {
      NIR_PASS(progress, s, saturate_hw_txf_srcs_pass);
   }
   NIR_PASS(progress, s, nir_legalize_16bit_sampler_srcs, tex_constraints);

   /* Fold constants after nir_legalize_16bit_sampler_srcs so we can detect 0 in
    * lower_regular_texture. This is required for correctness.
    */
   NIR_PASS(progress, s, nir_opt_constant_folding);

   /* A sparse texel-buffer fetch takes its residency from software, so de-
    * sparse it before lower_buffer_texture() turns it into a 2D fetch. */
   if (buffer_metadata) {
      NIR_PASS(progress, s, nir_shader_instructions_pass,
               lower_sparse_buffer_texture, nir_metadata_none,
               (void *)&options);
   }

   /* Lower texture sources after legalizing types (as the lowering depends on
    * 16-bit multisample indices) but before lowering queries (as the lowering
    * generates txs for array textures).
    */
   NIR_PASS(progress, s, lower_buffer_format_groups, &options);
   NIR_PASS(progress, s, unswitch_loop_buffer_formats, &options);
   if (gen9 && robust_texel_fetch && !hw_txf_bounds) {
      NIR_PASS(progress, s, agx_nir_opt_txf_bounds);
   }
   NIR_PASS(progress, s, lower_regular_texture_pass, &options);
   if (options.fused_txf_oob)
      NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(progress, s, nir_shader_instructions_pass, lower_tex_crawl,
            nir_metadata_control_flow, (void *)&options);

   if (gen9 || generation == 10) {
      /* AGX3's texture2d::read consumes a full uint LOD through the integer
       * PACK_SMPIR operand. Keep the shared 16-bit lowering above for its
       * robustness arithmetic, then restore the hardware ABI on the final
       * texel-fetch instruction. */
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op != nir_texop_txf)
                  continue;
               const int lod =
                  nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (lod < 0 || nir_src_bit_size(tex->src[lod].src) == 32)
                  continue;
               assert(nir_src_bit_size(tex->src[lod].src) == 16);
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_src_rewrite(&tex->src[lod].src,
                               nir_u2u32(&b, tex->src[lod].src.ssa));
               progress = true;
            }
         }
      }
   }

   return progress;
}

bool
agx_nir_lower_texture_for_generation(nir_shader *s, unsigned generation)
{
   return lower_texture(s, generation, false, true, 0, false, NULL);
}

bool
agx_nir_lower_texture_with_buffer_metadata(nir_shader *s, unsigned generation,
                                           bool robust_texel_fetch,
                                           uint64_t sparse_ro_offset,
                                           bool sparse_buffer_residency)
{
   /* With HW_TXF_BOUNDS the hardware bounds texel fetches itself. */
   const bool hw_txf_bounds = generation & AGX_NIR_TEXTURE_HW_TXF_BOUNDS;
   return lower_texture(s, generation, true,
                        robust_texel_fetch && !hw_txf_bounds,
                        sparse_ro_offset, sparse_buffer_residency, NULL);
}

bool
agx_nir_lower_texture_with_buffer_metadata_cb(
   nir_shader *s, unsigned generation,
   agx_buffer_texture_metadata_cb buffer_metadata, bool robust_texel_fetch)
{
   return lower_texture(s, generation, true, robust_texel_fetch, 0, false,
                        buffer_metadata);
}

bool
agx_nir_lower_texture(nir_shader *s)
{
   return agx_nir_lower_texture_for_generation(s, 0);
}

static bool
lower_multisampled_store(nir_builder *b, nir_intrinsic_instr *intr,
                         void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_MS)
      return false;

   nir_def *index_px;
   const unsigned generation = *(unsigned *)data;
   /* G18G: native eMRT tables carry software geometry outside the hardware
    * PBE. This path is selected by the epilog's explicit private-table ABI. */
   if (generation == 9 ||
       generation == (10 | AGX_NIR_TEXTURE_IMAGE_SIDEBAND) ||
       generation == (10 | AGX_NIR_TEXTURE_GENERATION_G18G)) {
      const enum agx_descriptor_generation desc_gen =
         generation == 9 ? AGX_DESCRIPTOR_GENERATION_9
                         : AGX_DESCRIPTOR_GENERATION_10;
      const bool layered = nir_intrinsic_image_array(intr);
      const enum pipe_format format = nir_intrinsic_format(intr);
      const unsigned blocksize_B =
         format != PIPE_FORMAT_NONE ? util_format_get_blocksize(format) : 1;
      nir_def *pbe = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      nir_def *coord = intr->src[1].ssa;
      nir_def *width_ptr = storage_field_from_pbe(
         b, pbe, desc_gen, AGX_G17P_EMRT_ALIGNED_WIDTH_OFFSET);
      nir_def *ms_coord =
         layered && format != PIPE_FORMAT_NONE
            ? coord
            : nir_vector_insert_imm(b, coord, nir_imm_int(b, 0), 2);
      index_px = nir_u2u32(
         b, libagx_emrt_ms_index_gen9(
               b, nir_iadd_imm(b, pbe, AGX_G17P_IMAGE_ATOMIC_SW_FROM_PBE),
               width_ptr, ms_coord, nir_u2u32(b, intr->src[2].ssa),
               nir_imm_int(b, blocksize_B)));
      if (layered && format == PIPE_FORMAT_NONE) {
         nir_def *layer_stride_sa =
            load_buffer_metadata(b, width_ptr, sizeof(uint32_t), 32);
         index_px = nir_iadd(
            b, index_px, nir_imul(b, nir_channel(b, coord, 2), layer_stride_sa));
      }
      /* lower_robustness() in this file replaces the last active coordinate
       * component (y for non-layered 2D MS, z for layered 2D MS) with 0xFFF0
       * when x/y/layer/sample is out of bounds. Map that sentinel to
       * UINT32_MAX so coords_for_buffer_texture() lands outside the linear
       * buffer PBE instead of aliasing an in-bounds texel. */
      nir_def *oob =
         nir_ieq_imm(b, nir_channel(b, coord, layered ? 2 : 1), 0xFFF0);
      index_px = nir_bcsel(b, oob, nir_imm_int(b, UINT32_MAX), index_px);
   } else {
      /* Non-eMRT path: uses the AGX2 image_texel_address() encoding. */
      index_px = nir_u2u32(
         b, image_texel_address(b, intr, true, AGX_DESCRIPTOR_GENERATION_7,
                                false, false));
   }
   nir_def *coord2d = coords_for_buffer_texture(b, index_px);

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   nir_src_rewrite(&intr->src[2], nir_imm_int(b, 0));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intr, false);
   return true;
}

bool
agx_nir_lower_multisampled_image_store(nir_shader *s)
{
   return agx_nir_lower_multisampled_image_store_for_generation(s, 0);
}

bool
agx_nir_lower_multisampled_image_store_for_generation(nir_shader *s,
                                                     unsigned generation)
{
   return nir_shader_intrinsics_pass(s, lower_multisampled_store,
                                     nir_metadata_control_flow, &generation);
}

/*
 * Given a non-bindless instruction, return whether agx_nir_lower_texture will
 * lower it to something involving a descriptor crawl. This requires the driver
 * to lower the instruction to bindless before calling agx_nir_lower_texture.
 * The implementation just enumerates the cases handled in this file.
 */
bool
agx_nir_needs_texture_crawl(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      /* Queries, atomics always become a crawl */
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_image_deref_atomic_swap:
         return true;

      /* Multisampled stores need a crawl, others do not */
      case nir_intrinsic_image_store:
      case nir_intrinsic_image_deref_store:
         return nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;

      /* Array loads need a crawl, other load do not */
      case nir_intrinsic_image_load:
         return nir_intrinsic_image_array(intr) ||
                nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE;

      default:
         return false;
      }
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      /* Array textures get clamped to their size via txs */
      if (tex->is_array && !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP))
         return true;

      switch (tex->op) {
      /* Queries always become a crawl */
      case nir_texop_txs:
      case nir_texop_texture_samples:
      case nir_texop_query_levels:
         return true;

      /* Buffer textures need their format read and txf needs its LOD/layer
       * clamped.  Buffer textures are only read through txf.
       */
      case nir_texop_txf:
      case nir_texop_txf_ms:
         return has_nonzero_lod(tex) || tex->is_array ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;

      default:
         return false;
      }
   }

   return false;
}

/* Walk uses once, including loop-carried phis. A depth limit can miss a
 * sampled value after a long ALU chain; recursive traversal can also revisit
 * the same phi indefinitely. */
static bool
agx_g17p_reaches_derivative(nir_def *def)
{
   struct set *visited = _mesa_pointer_set_create(NULL);
   struct util_dynarray pending;
   util_dynarray_init(&pending, NULL);
   util_dynarray_append(&pending, def);
   bool found = false;

   while (util_dynarray_num_elements(&pending, nir_def *) && !found) {
      nir_def *current = util_dynarray_pop(&pending, nir_def *);
      if (_mesa_set_search(visited, current))
         continue;
      _mesa_set_add(visited, current);

      nir_foreach_use(use, current) {
         nir_instr *instr = nir_src_use_instr(use);
         if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_ddx:
            case nir_intrinsic_ddx_fine:
            case nir_intrinsic_ddx_coarse:
            case nir_intrinsic_ddy:
            case nir_intrinsic_ddy_fine:
            case nir_intrinsic_ddy_coarse:
               found = true;
               break;
            default:
               break;
            }
         } else if (instr->type == nir_instr_type_alu) {
            util_dynarray_append(&pending, &nir_instr_as_alu(instr)->def);
         } else if (instr->type == nir_instr_type_phi) {
            util_dynarray_append(&pending, &nir_instr_as_phi(instr)->def);
         }
      }
   }

   util_dynarray_fini(&pending);
   _mesa_set_destroy(visited, NULL);
   return found;
}

/* G17P's driver-profile implicit sample returns zero in helper lanes even
 * under the native helper-capable fragment protocol.  That is unobservable
 * unless the sampled value itself feeds a later derivative.  For that exact
 * shape, spell the implicit LOD as the equivalent explicit gradients: the
 * witnessed gradient sampler executes in helper lanes and preserves the quad
 * values required by fwidth(texture(...)). */
static bool
agx_g17p_explicit_helper_gradient(nir_builder *b, nir_tex_instr *tex,
                                  UNUSED void *data)
{
   if (tex->op != nir_texop_tex ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
       tex->is_shadow || tex->is_sparse ||
       !agx_g17p_reaches_derivative(&tex->def))
      return false;

   const int coord_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = tex->src[coord_idx].src.ssa;
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_ddx(b, coord));
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_ddy(b, coord));
   tex->op = nir_texop_txd;
   return true;
}

bool
agx_nir_lower_g17p_helper_samples(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);
   return nir_shader_tex_pass(shader, agx_g17p_explicit_helper_gradient,
                              nir_metadata_control_flow, NULL);
}

bool
agx_nir_lower_texture_early_with_2d_robustness(nir_shader *s,
                                               bool support_lod_bias,
                                               bool lower_2d_robustness)
{
   return lower_texture_early(s, support_lod_bias, lower_2d_robustness, false);
}
