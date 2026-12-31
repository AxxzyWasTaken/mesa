/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx3_alu_core.h"
#include "agx3_resource_ir.h"
#include "agx3_staging.h"
#include <string.h>

struct publication {
   agx_index coordinates, reference;
   uint32_t value;
   unsigned cost;
};

static bool
same_register_value(agx_index a, agx_index b)
{
   /* Cache/discard annotations describe individual reads, not values. */
   return a.type == b.type && a.value == b.value && a.size == b.size &&
          a.channels_m1 == b.channels_m1 && a.memory == b.memory &&
          a.abs == b.abs && a.neg == b.neg;
}

/* A plain 2D sample reads the first four halves of either XY or XY+ref.
 * Keep the full reservation until the last user. The resource lowerer
 * tracks each read's own width through completion. A comparison (or a 3D
 * sample) still needs an exact match on the third component.
 */
static bool
publication_covers(agx_index available, agx_index required)
{
   return agx_is_null(required) || same_register_value(available, required);
}

static bool
dest_overlaps_register(const agx_instr *I, unsigned d, agx_index b)
{
   const agx_index a = I->dest[d];
   if (a.type != AGX_INDEX_REGISTER || b.type != AGX_INDEX_REGISTER ||
       a.memory != b.memory)
      return false;

   unsigned a_size = agx_index_size_16(a);
   if ((I->op == AGX_OPCODE_DEVICE_LOAD || I->op == AGX_OPCODE_LOCAL_LOAD ||
        I->op == AGX_OPCODE_STACK_LOAD) && d == 0) {
      unsigned load_halfs;
      if (I->memory_is_packed) {
         const unsigned bytes = I->format == AGX_FORMAT_I8 ? 1 :
                                I->format == AGX_FORMAT_I16 ? 2 : 4;
         load_halfs = DIV_ROUND_UP(util_bitcount(I->mask) * bytes, 4) * 2;
      } else {
         load_halfs = agx_size_align_16(a.size) * util_bitcount(I->mask);
      }
      a_size = MAX2(a_size, load_halfs);
   }
   return a.value < b.value + agx_index_size_16(b) &&
          b.value < a.value + a_size;
}

/* Native register-only instructions preserve the sampler-private file;
 * keep compound memory/texture operations, control flow, coverage changes
 * and arithmetic publications as region boundaries until their native
 * resource effects are represented. This classifies effects; it does not
 * reorder them.
 */
static bool
preserves_publications(const agx_instr *I)
{
   if (agx_texture_resource(I))
      return true;
   const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
   if (I->agx3_tex_coord_stage || I->agx3_inline_stage || I->nr_dests != 1 ||
       I->dest[0].type != AGX_INDEX_REGISTER || I->dest[0].memory ||
       !info->can_eliminate || !info->can_reorder ||
       info->schedule_class != AGX_SCHEDULE_CLASS_NONE)
      return false;
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_INTERP_AGX3:
   case AGX_OPCODE_ITRCOORDS_AGX3:
   case AGX_OPCODE_RHW_INTERP_AGX3:
   case AGX_OPCODE_LDCF:
      return false;
   default:
      return true;
   }
}

/* Staging-copy lookahead also crosses GPR-only memory loads (whose
 * destination-overlap checks invalidate any cached register they alias) and
 * memory stores (which neither write GPRs nor touch the sampler staging file),
 * while leaving general AGX3B publication reuse unchanged. */
static bool
m5_preserves_staging(const agx_instr *I, bool allow_disjoint_imgw)
{
   /* Keep M5 staging-cache lifetimes disjoint from explicit texture
    * publications and native staged coordinate streams. */
   if (agx_texture_resource(I) || agx_is_texture_publication(I) ||
       I->agx3_tex_coord_start || I->agx3_tex_coord_stage ||
       I->agx3_tex_coords_staged || I->agx3_inline_stage)
      return false;
   if (preserves_publications(I))
      return true;
   if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
      return true;
   if (I->op == AGX_OPCODE_LOCAL_STORE || I->op == AGX_OPCODE_DEVICE_STORE ||
       I->op == AGX_OPCODE_STACK_STORE)
      return true;
   return (I->op == AGX_OPCODE_DEVICE_LOAD || I->op == AGX_OPCODE_LOCAL_LOAD ||
           I->op == AGX_OPCODE_STACK_LOAD) &&
          I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_REGISTER &&
          !I->dest[0].memory;
}

/* Direct uniform / 32-bit immediate source accepted by AGX3B/AGX3C
 * copy_uniform / clr / ldimm staging. */
static bool
m5_direct_stage_src(agx_index v)
{
   if (v.memory || v.abs || v.neg || v.kill || v.cache || v.discard ||
       v.size != AGX_SIZE_32 || agx_channels(v) != 1)
      return false;
   if (v.type == AGX_INDEX_IMMEDIATE)
      return true;
   return v.type == AGX_INDEX_UNIFORM && !(v.value & 1) && v.value < 512;
}

static bool
m5_xy_has_staged_level(const agx_instr *I)
{
   return (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          (I->memory_is_packed || I->src[1].type != AGX_INDEX_IMMEDIATE);
}

/* The M5/AGX3B packer can retain an ordinary XY (and optional bank-6 level /
 * bias) publication without allocating a separate publication slot or extending
 * any GPR live range. A comparison also publishes XY at the same base, with its
 * reference at base + 4; it can supply XY but must always stage its own
 * reference. Immediate LOD/bias and offsets are encoded in SMP itself. */
static bool
m5_xy_sample(enum agx_isa_encoding enc, const agx_instr *I, bool producer,
             bool allow_packed_level, bool allow_unpacked_level)
{
   const bool split = I->agx3_split_coords;
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->dim != AGX_DIM_2D ||
       I->nr_srcs != (split ? 8 : 6) || agx_texture_resource(I) ||
       I->agx3_tex_coords_staged || I->agx3_inline_stage || I->sparse ||
       (I->shadow && !(producer && I->lod_mode == AGX_LOD_MODE_AUTO_LOD &&
                       !I->offset && I->gather == AGX_GATHER_NONE)) ||
       I->query_lod || (I->offset && !I->offset_xyz))
      return false;

   const bool x_ok =
      (split && m5_direct_stage_src(I->src[0])) ||
      (I->src[0].type == AGX_INDEX_REGISTER && !I->src[0].memory &&
       !I->src[0].abs && !I->src[0].neg && I->src[0].size == AGX_SIZE_32 &&
       agx_channels(I->src[0]) == (split ? 1 : 2));
   const bool y_ok =
      !split || m5_direct_stage_src(I->src[6]) ||
      (I->src[6].type == AGX_INDEX_REGISTER && !I->src[6].memory &&
       !I->src[6].abs && !I->src[6].neg && I->src[6].size == AGX_SIZE_32 &&
       agx_channels(I->src[6]) == 1);
   if (!x_ok || !y_ok)
      return false;

   if (I->lod_mode == AGX_LOD_MODE_AUTO_LOD)
      return true;
   if (I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
       I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS)
      return false;

   const agx_index level = I->src[1];
   if (!I->memory_is_packed && level.type == AGX_INDEX_IMMEDIATE)
      return true;
   if (allow_packed_level && I->memory_is_packed) {
      const unsigned packed_limit = enc == AGX_ISA_ENCODING_AGX3B ? 256u : 128u;
      if (level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
          !level.neg && level.size == AGX_SIZE_32 && agx_channels(level) == 1 &&
          !(level.value & 1) && level.value < packed_limit)
         return true;
      if (m5_direct_stage_src(level))
         return true;
   }
   const unsigned unpacked_limit = enc == AGX_ISA_ENCODING_AGX3B ? 192u : 128u;
   return allow_unpacked_level && !I->memory_is_packed &&
          level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
          !level.neg && level.size == AGX_SIZE_16 && agx_channels(level) == 1 &&
          level.value < unpacked_limit;
}

/* Plain 2D, 2D-array, and 3D coordinate publications. Split X/Y/Z can use the
 * wide COPY (or direct uniform/immediate staging when allowed). A register
 * layer uses PACK_SMPIR (0..191 on AGX3B, 0..127 on AGX3C).
 */
static bool
m5_staging_coords(enum agx_isa_encoding enc, const agx_instr *I,
                  bool allow_direct)
{
   const bool array = I->dim == AGX_DIM_2D_ARRAY;
   const bool three_d = I->dim == AGX_DIM_3D;
   const unsigned count = (array || three_d) ? 3 : 2;
   const unsigned layer_limit = enc == AGX_ISA_ENCODING_AGX3B ? 192u : 128u;
   if (I->agx3_split_coords) {
      if (!array && !three_d && !agx_is_null(I->src[7]))
         return false;
      for (unsigned c = 0; c < count; ++c) {
         const agx_index coord = agx3_tex_coord(I, c);
         if (c == 2 && array && agx3_tex_zero_layer(I))
            continue;
         if ((c < 2 || three_d) && allow_direct && m5_direct_stage_src(coord))
            continue;
         if (coord.type != AGX_INDEX_REGISTER || coord.memory || coord.abs ||
             coord.neg || coord.size != AGX_SIZE_32 ||
             agx_channels(coord) != 1 || (coord.value & 1) ||
             coord.value + 2 > ((c < 2 || three_d) ? 256u : layer_limit))
            return false;
      }
      return true;
   }

   const agx_index coord = I->src[0];
   const unsigned vec_limit =
      enc == AGX_ISA_ENCODING_AGX3B ? (array ? 192u : 256u)
                                    : (three_d ? 256u : 128u);
   return coord.type == AGX_INDEX_REGISTER && !coord.memory && !coord.abs &&
          !coord.neg && coord.size == AGX_SIZE_32 &&
          agx_channels(coord) == count && !(coord.value & 1) &&
          coord.value + 2 * count <= vec_limit;
}

static bool
same_staging_coords(const agx_instr *a, const agx_instr *b)
{
   if (a->dim != b->dim)
      return false;

   const unsigned count =
      (a->dim == AGX_DIM_2D_ARRAY || a->dim == AGX_DIM_3D) ? 3 : 2;
   for (unsigned c = 0; c < count; ++c) {
      if (!same_register_value(agx3_tex_coord(a, c), agx3_tex_coord(b, c)))
         return false;
   }
   return true;
}

static bool
dest_overlaps_coords(const agx_instr *I, unsigned d, const agx_instr *producer)
{
   const unsigned count =
      (producer->dim == AGX_DIM_2D_ARRAY || producer->dim == AGX_DIM_3D) ? 3
                                                                         : 2;
   for (unsigned c = 0; c < count; ++c) {
      if (dest_overlaps_register(I, d, agx3_tex_coord(producer, c)))
         return true;
   }
   return false;
}

static bool
m5_plain_fetch(enum agx_isa_encoding enc, const agx_instr *I, bool allow_array,
               bool allow_3d_and_reg_lod)
{
   const bool split = I->agx3_split_coords;
   if ((I->op != AGX_OPCODE_TEXTURE_LOAD &&
        I->op != AGX_OPCODE_IMAGE_LOAD) ||
       (I->dim != AGX_DIM_2D &&
        !(allow_array && I->dim == AGX_DIM_2D_ARRAY) &&
        !(allow_3d_and_reg_lod && I->dim == AGX_DIM_3D)) ||
       I->nr_srcs != (split ? 8 : 6) || I->nr_dests != 1 ||
       agx_texture_resource(I) || I->agx3_tex_coords_staged ||
       I->agx3_inline_stage || I->offset ||
       I->shadow || I->sparse ||
       I->query_lod || I->gather != AGX_GATHER_NONE)
      return false;

   const agx_index lod = I->src[1];
   const bool imm_lod =
      lod.type == AGX_INDEX_IMMEDIATE && !lod.memory && !lod.abs && !lod.neg &&
      ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD && lod.value == 0) ||
       (I->lod_mode == AGX_LOD_MODE_LOD_MIN && lod.value <= 31));
   const bool reg_lod =
      allow_3d_and_reg_lod && I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
      lod.type == AGX_INDEX_REGISTER && !lod.memory && !lod.abs && !lod.neg &&
      agx_channels(lod) == 1 &&
      (lod.size == AGX_SIZE_16 ||
       (lod.size == AGX_SIZE_32 && !(lod.value & 1))) &&
      lod.value < 128;
   if (!imm_lod && !reg_lod)
      return false;

   return m5_staging_coords(enc, I, true);
}

static bool m5_plain_array_sample(enum agx_isa_encoding enc,
                                  const agx_instr *I);
static bool m5_plain_3d_sample(enum agx_isa_encoding enc, const agx_instr *I);

const agx_instr *
agx3_m5_next_fetch(enum agx_isa_encoding enc, const agx_block *block,
                   const agx_instr *fetch, bool allow_samples,
                   bool same_op_only, bool allow_3d_and_reg_lod,
                   bool allow_inline, bool allow_disjoint_imgw)
{
   if (!m5_plain_fetch(enc, fetch, true, allow_3d_and_reg_lod))
      return NULL;

   /* Immediate levels live in each fetch, outside the shared bank; a register
    * level is staged into the shared block and must match the consumer. */
   const bool reg_lod = fetch->src[1].type == AGX_INDEX_REGISTER;
   unsigned intervening_tex = 0;
   const agx_instr *I = fetch;
   for (;;) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, fetch) ||
             (reg_lod && dest_overlaps_register(I, d, fetch->src[1])))
            return NULL;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (allow_inline && I->agx3_inline_stage) {
         if (I->agx3_tex_coord_stage)
            continue;
         if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
            continue;
         if ((I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD ||
              (allow_samples && I->op == AGX_OPCODE_TEXTURE_SAMPLE)) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      if (I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         if (!m5_plain_fetch(enc, I, true, allow_3d_and_reg_lod))
            return NULL;
         if ((!same_op_only || I->op == fetch->op) &&
             same_staging_coords(fetch, I) &&
             (I->src[1].type == AGX_INDEX_REGISTER) == reg_lod &&
             (!reg_lod || same_register_value(fetch->src[1], I->src[1])))
            return I;
         /* Bound live bank hold distance so cached banks never starve the
          * 8-bank fetch file and trigger extra retirement wait carriers. */
         if (++intervening_tex >= 8)
            return NULL;
         continue;
      }
      if (allow_samples && I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if ((m5_xy_sample(enc, I, false, true, true) ||
              m5_plain_array_sample(enc, I) ||
              (allow_3d_and_reg_lod && m5_plain_3d_sample(enc, I))) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      if (!m5_preserves_staging(I, allow_disjoint_imgw))
         return NULL;
   }
}

/* These array samples stage XY and a layer (or packed level/bias word) at +6.
 * Gather components, immediate offsets and immediate levels/biases are encoded
 * in SMP. A register level shares the layer's PACK_SMPIR and must remain live
 * as well. SMP reads both descriptors independently of the staged operands.
 */
static bool
m5_plain_array_sample(enum agx_isa_encoding enc, const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->dim != AGX_DIM_2D_ARRAY ||
       I->nr_srcs != (I->agx3_split_coords ? 8 : 6) || I->nr_dests != 1 ||
       I->shadow || (I->offset && !I->offset_xyz) || I->sparse || I->query_lod ||
       I->agx3_tex_coords_staged || I->agx3_inline_stage ||
       agx_texture_resource(I) ||
       !m5_staging_coords(enc, I, true))
      return false;

   if (I->lod_mode == AGX_LOD_MODE_AUTO_LOD)
      return true;
   if ((I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
        I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS) ||
       I->gather != AGX_GATHER_NONE)
      return false;

   const agx_index level = I->src[1];
   const unsigned level_limit =
      enc == AGX_ISA_ENCODING_AGX3B
         ? (I->memory_is_packed ? 256u : 192u)
         : 128u;
   return (!I->memory_is_packed && level.type == AGX_INDEX_IMMEDIATE) ||
          (I->memory_is_packed && m5_direct_stage_src(level)) ||
          (level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
           !level.neg && agx_channels(level) == 1 && level.value < level_limit &&
           (level.size == AGX_SIZE_16 ||
            (I->memory_is_packed && level.size == AGX_SIZE_32 &&
             !(level.value & 1))));
}

static bool
m5_plain_3d_sample(enum agx_isa_encoding enc, const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->dim != AGX_DIM_3D ||
       I->nr_srcs != (I->agx3_split_coords ? 8 : 6) || I->nr_dests != 1 ||
       I->shadow || (I->offset && !I->offset_xyz) || I->sparse || I->query_lod ||
       I->gather != AGX_GATHER_NONE || I->agx3_tex_coords_staged ||
       I->agx3_inline_stage || agx_texture_resource(I) ||
       !m5_staging_coords(enc, I, true))
      return false;

   if (I->lod_mode == AGX_LOD_MODE_AUTO_LOD)
      return true;
   if (I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
       I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS)
      return false;

   const agx_index level = I->src[1];
   if (!I->memory_is_packed && level.type == AGX_INDEX_IMMEDIATE)
      return true;
   if (I->memory_is_packed) {
      return level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
             !level.neg && level.size == AGX_SIZE_32 &&
             agx_channels(level) == 1 && !(level.value & 1) &&
             level.value < 128;
   }
   return level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
          !level.neg && level.size == AGX_SIZE_16 && agx_channels(level) == 1 &&
          level.value < 128;
}

const agx_instr *
agx3_m5_next_array_sample(enum agx_isa_encoding enc, const agx_block *block,
                          const agx_instr *sample, bool allow_interleaved,
                          bool allow_inline, bool allow_disjoint_imgw)
{
   if (!m5_plain_array_sample(enc, sample))
      return NULL;

   /* Include the producer's own result and partial writes to any input. */
   unsigned intervening_tex = 0;
   const agx_index level = sample->src[1];
   const agx_instr *I = sample;
   while (I->link.next != &block->instructions) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, sample) ||
             dest_overlaps_register(I, d, level))
            return NULL;
      }

      I = list_entry(I->link.next, agx_instr, link);
      if (allow_inline && I->agx3_inline_stage) {
         if (I->agx3_tex_coord_stage)
            continue;
         if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
            continue;
         if (allow_interleaved &&
             (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
              I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      const bool array = m5_plain_array_sample(enc, I);
      if (array && same_staging_coords(sample, I) &&
          sample->lod_mode == I->lod_mode &&
          sample->memory_is_packed == I->memory_is_packed &&
          level.type == I->src[1].type &&
          ((!sample->memory_is_packed && level.type == AGX_INDEX_IMMEDIATE) ||
           same_register_value(level, I->src[1])))
         return I;

      /* Only cross relocatable reads that honor the reserved bank mask.
       * Bound the lookahead as for plain fetches and XY samples. */
      if (allow_interleaved &&
          (array || m5_xy_sample(enc, I, false, true, true) ||
           (allow_inline && m5_plain_3d_sample(enc, I)) ||
           m5_plain_fetch(enc, I, true, allow_inline)) &&
          ++intervening_tex < 8)
         continue;

      if (!m5_preserves_staging(I, allow_disjoint_imgw))
         return NULL;
   }
   return NULL;
}

const agx_instr *
agx3_m5_next_3d_sample(enum agx_isa_encoding enc, const agx_block *block,
                       const agx_instr *sample, bool allow_interleaved,
                       bool allow_inline, bool allow_disjoint_imgw)
{
   if (!m5_plain_3d_sample(enc, sample))
      return NULL;

   const bool staged_level = m5_xy_has_staged_level(sample);
   unsigned intervening_tex = 0;
   const agx_instr *I = sample;
   while (I->link.next != &block->instructions) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, sample) ||
             (staged_level && dest_overlaps_register(I, d, sample->src[1])))
            return NULL;
      }

      I = list_entry(I->link.next, agx_instr, link);
      if (allow_inline && I->agx3_inline_stage) {
         if (I->agx3_tex_coord_stage)
            continue;
         if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
            continue;
         if (allow_interleaved &&
             (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
              I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      const bool three_d = m5_plain_3d_sample(enc, I);
      if (three_d && same_staging_coords(sample, I) &&
          m5_xy_has_staged_level(I) == staged_level &&
          (allow_inline ||
           (sample->offset == I->offset &&
            sample->offset_xyz == I->offset_xyz)) &&
          ((allow_inline && !staged_level) || sample->lod_mode == I->lod_mode) &&
          (!staged_level ||
           (I->memory_is_packed == sample->memory_is_packed &&
            same_register_value(sample->src[1], I->src[1]))))
         return I;

      if (allow_interleaved &&
          (three_d || m5_xy_sample(enc, I, false, true, true) ||
           m5_plain_array_sample(enc, I) ||
           m5_plain_fetch(enc, I, true, allow_inline)) &&
          ++intervening_tex < 8)
         continue;

      if (!m5_preserves_staging(I, allow_disjoint_imgw))
         return NULL;
   }
   return NULL;
}

const agx_instr *
agx3_m5_next_sample_xy(enum agx_isa_encoding enc, const agx_block *block,
                       const agx_instr *sample, bool allow_interleaved,
                       bool allow_packed_level, bool allow_unpacked_level,
                       bool allow_inline, bool allow_disjoint_imgw)
{
   if (!m5_xy_sample(enc, sample, true, allow_packed_level,
                     allow_unpacked_level))
      return NULL;

   const agx_index x = agx3_tex_coord(sample, 0);
   const agx_index y = agx3_tex_coord(sample, 1);
   const bool staged_level = m5_xy_has_staged_level(sample);
   unsigned intervening_tex = 0;
   const agx_instr *I = sample;
   for (;;) {
      /* Include the sample's own result and partial register writes. The
       * physical sources can have identical addresses after a redefinition. */
      agx_foreach_dest(I, d) {
         if (dest_overlaps_register(I, d, x) ||
             dest_overlaps_register(I, d, y) ||
             (staged_level && dest_overlaps_register(I, d, sample->src[1])))
            return NULL;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (allow_inline && I->agx3_inline_stage) {
         if (I->agx3_tex_coord_stage)
            continue;
         if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
            continue;
         if (allow_interleaved &&
             (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
              I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (m5_xy_sample(enc, I, false, allow_packed_level,
                          allow_unpacked_level)) {
            if (m5_xy_has_staged_level(I) == staged_level &&
                (allow_inline ||
                 (I->offset == sample->offset &&
                  I->offset_xyz == sample->offset_xyz)) &&
                ((allow_inline && !staged_level) ||
                 I->lod_mode == sample->lod_mode) &&
                same_register_value(agx3_tex_coord(I, 0), x) &&
                same_register_value(agx3_tex_coord(I, 1), y) &&
                (!staged_level ||
                 (I->memory_is_packed == sample->memory_is_packed &&
                  same_register_value(I->src[1], sample->src[1]))))
               return I;
            if (allow_interleaved && ++intervening_tex < 8)
               continue;
            return NULL;
         }
         if (allow_interleaved && allow_inline &&
             (m5_plain_array_sample(enc, I) || m5_plain_3d_sample(enc, I)) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      if (allow_interleaved &&
          (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (m5_plain_fetch(enc, I, allow_inline, allow_inline) &&
             ++intervening_tex < 8)
            continue;
         return NULL;
      }
      /* Skip register-only instructions and M5 device loads within the block.
       * Any other publication, memory access, or coverage change ends the group. */
      if (!m5_preserves_staging(I, allow_disjoint_imgw))
         return NULL;
   }
}

/* The XY pair, optional layer at +6 and derivatives at +8..15 all move
 * together. Keep planning, the fixed-bank reservation and emission in
 * agreement.
 */
bool
agx3_m5_banked_2d_grad(const agx_instr *I)
{
   return I->lod_mode == AGX_LOD_MODE_LOD_GRAD && !I->shadow && !I->offset &&
          !I->query_lod &&
          (I->dim == AGX_DIM_2D ||
           (I->dim == AGX_DIM_2D_ARRAY && !I->sparse));
}

/* A plain explicit-level 3D sample stages X, Y and Z at bank + 0/2/4, as
 * the implicit 3D form does, and a register level in the bank + 6 word, as
 * the relocated 2D level sample does. An immediate level is encoded in SMP.
 * The four halves therefore move together as one eight-aligned group.
 * Comparisons, offsets, gradients, minimum clamps, LOD queries, sparse
 * residency and published resources keep their fixed operand layouts. Keep
 * planning and emission in agreement; callers gate the stage and encoding.
 */
bool
agx3_m5_banked_explicit_3d(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_3D &&
          I->lod_mode == AGX_LOD_MODE_LOD_MIN && !I->shadow && !I->offset &&
          !I->query_lod && !I->sparse && I->gather == AGX_GATHER_NONE &&
          !agx_texture_resource(I) && !I->agx3_tex_coords_staged;
}

static bool
m5_grad_sample(enum agx_isa_encoding enc, const agx_instr *I)
{
   const bool split = I->agx3_split_coords;
   const bool array = I->dim == AGX_DIM_2D_ARRAY;
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE ||
       (array ? !agx3_m5_banked_2d_grad(I) : I->dim != AGX_DIM_2D) ||
       I->nr_srcs != (split ? 8 : 6) || I->nr_dests != 1 ||
       agx_texture_resource(I) || I->agx3_tex_coords_staged ||
       I->agx3_inline_stage || I->shadow ||
       I->sparse || I->query_lod || I->gather != AGX_GATHER_NONE ||
       (I->offset && !I->offset_xyz) ||
       I->lod_mode != AGX_LOD_MODE_LOD_GRAD)
      return false;

   const unsigned grad_limit = enc == AGX_ISA_ENCODING_AGX3B ? 256u : 128u;
   if (I->src[1].type != AGX_INDEX_REGISTER || I->src[1].memory ||
       I->src[1].abs || I->src[1].neg || I->src[1].size != AGX_SIZE_32 ||
       agx_channels(I->src[1]) != 4 || (I->src[1].value & 1) ||
       I->src[1].value + 6 >= grad_limit)
      return false;

   return (split || !(I->src[0].value & 3)) &&
          m5_staging_coords(enc, I, false);
}

const agx_instr *
agx3_m5_next_grad_sample(enum agx_isa_encoding enc, const agx_block *block,
                         const agx_instr *sample, bool allow_interleaved,
                         bool allow_inline, bool allow_disjoint_imgw,
                         bool *reuse_grad_out)
{
   if (reuse_grad_out)
      *reuse_grad_out = false;
   if (!m5_grad_sample(enc, sample))
      return NULL;

   const agx_index grad = sample->src[1];
   bool grad_alive = true;
   unsigned intervening_tex = 0;
   const unsigned max_intervening = allow_inline ? 8 : 4;
   const agx_instr *I = sample;
   for (;;) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, sample))
            return NULL;
         if (dest_overlaps_register(I, d, grad))
            grad_alive = false;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (allow_inline && I->agx3_inline_stage) {
         if (I->agx3_tex_coord_stage)
            continue;
         if (allow_disjoint_imgw && I->op == AGX_OPCODE_IMAGE_WRITE)
            continue;
         if (allow_interleaved &&
             (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
              I->op == AGX_OPCODE_TEXTURE_LOAD ||
              I->op == AGX_OPCODE_IMAGE_LOAD) &&
             ++intervening_tex < max_intervening)
            continue;
         return NULL;
      }
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (m5_grad_sample(enc, I)) {
            if ((!allow_inline &&
                 (I->offset != sample->offset ||
                  I->offset_xyz != sample->offset_xyz)) ||
                !same_staging_coords(sample, I))
               return NULL;
            if (reuse_grad_out)
               *reuse_grad_out =
                  grad_alive && same_register_value(I->src[1], grad);
            return I;
         }
         if (allow_interleaved &&
             (m5_xy_sample(enc, I, false, true, true) ||
              (allow_inline &&
               (m5_plain_array_sample(enc, I) ||
                m5_plain_3d_sample(enc, I)))) &&
             ++intervening_tex < max_intervening)
            continue;
         return NULL;
      }
      if (allow_interleaved &&
          (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (m5_plain_fetch(enc, I, allow_inline, allow_inline) &&
             ++intervening_tex < max_intervening)
            continue;
         return NULL;
      }
      if (!m5_preserves_staging(I, allow_disjoint_imgw))
         return NULL;
   }
}
/* This is the relocatable coordinate ABI, independent of shader identity or
 * instruction neighbourhood. Other native operand ABIs still have compound
 * lowering. Arithmetic-to-staging retains its helper-lane provenance.
 */
static bool
has_coordinate_publication(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || agx_texture_resource(I) ||
       I->agx3_tex_coords_staged || I->dim != AGX_DIM_2D || I->query_lod ||
       (I->offset && !I->offset_xyz) || I->nr_srcs != 6 ||
       I->src[0].type != AGX_INDEX_REGISTER || I->src[0].memory ||
       I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32 ||
       agx_channels(I->src[0]) != 2)
      return false;

   if (I->shadow && (I->src[5].type != AGX_INDEX_REGISTER ||
                    I->src[5].memory || I->src[5].abs || I->src[5].neg ||
                    I->src[5].size != AGX_SIZE_32))
      return false;

   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
          ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
            I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
           I->src[1].type == AGX_INDEX_IMMEDIATE);
}

bool
agx3_lower_texture_publications(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B)
      return false;

   uint32_t next = 0;
   agx_foreach_instr_global(ctx, I)
      next = MAX3(next, agx_texture_resource(I), agx_publication_resource(I));

   bool progress = false;
   agx_foreach_block(ctx, block) {
      /* At most one four-half pair fits per entry. Reserving each available
       * value's aligned footprint bounds future-use overlap by the actual
       * register-file capacity, independently of the number of samples.
       * Eviction ends reuse eligibility; it never removes a required copy.
       */
      struct publication available[AGX3_STAGING_HALFS / 4];
      unsigned count = 0, reserved = 0;
      agx_foreach_instr_in_block_safe(block, I) {
         if (has_coordinate_publication(I)) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_index reference = agx_null();
            if (I->shadow) {
               reference = I->src[5];
               reference.channels_m1 = 0;
            }
            unsigned match = count;
            for (unsigned j = 0; j < count; ++j) {
               if (same_register_value(available[j].coordinates, I->src[0]) &&
                   publication_covers(available[j].reference, reference)) {
                  match = j;
                  break;
               }
            }
            uint32_t value;
            if (match < count) {
               const struct publication hit = available[match];
               value = hit.value;
               memmove(&available[match], &available[match + 1],
                        (count - match - 1) * sizeof(*available));
               available[count - 1] = hit;
            } else {
               const unsigned cost = I->shadow ? 8 : 4;
               while (reserved + cost > AGX3_STAGING_HALFS) {
                  reserved -= available[0].cost;
                  memmove(available, available + 1, --count * sizeof(*available));
               }
               agx_publish_texture_agx3(&b, I->src[0], reference, ++next);
               value = next;
               available[count++] = (struct publication){
                  I->src[0], reference, value, cost,
               };
               reserved += cost;
            }
            /* The resource, not its original GPRs, feeds later samples. */
            I->src[0] = agx_get_vec_index(value, AGX_SIZE_32, I->shadow ? 3 : 2);
            I->src[0].type = AGX_INDEX_RESOURCE;
            if (I->shadow)
               I->src[5] = agx_null();
            progress = true;
         }

         if (!preserves_publications(I)) {
            count = reserved = 0;
            continue;
         }
         /* Any overlapping physical definition changes the input value,
          * including an asynchronous sample result or a half-register write.
          */
         for (unsigned j = 0; j < count;) {
            bool overwritten = false;
            agx_foreach_dest(I, d) {
               overwritten |= dest_overlaps_register(I, d, available[j].coordinates) ||
                              dest_overlaps_register(I, d, available[j].reference);
            }
            if (!overwritten) {
               ++j;
               continue;
            }
            reserved -= available[j].cost;
            memmove(&available[j], &available[j + 1],
                     (--count - j) * sizeof(*available));
         }
      }
   }
   return progress;
}

static bool
scalar_publication_source(agx_index src)
{
   return (src.type == AGX_INDEX_NORMAL || src.type == AGX_INDEX_REGISTER) &&
          !src.memory && !src.abs && !src.neg && src.size == AGX_SIZE_32 &&
          agx_channels(src) == 1;
}

static bool
agx3b_scalar_pub_uniform(agx_index src)
{
   return src.type == AGX_INDEX_UNIFORM && !src.memory && !src.abs &&
          !src.neg && src.size == AGX_SIZE_32 && agx_channels(src) == 1 &&
          !(src.value & 1) && src.value < 512;
}

static bool
agx3b_scalar_pub_imm(agx_index src)
{
   return src.type == AGX_INDEX_IMMEDIATE && !src.memory && !src.abs &&
          !src.neg && src.size == AGX_SIZE_32 && agx_channels(src) == 1;
}

static bool
agx3b_scalar_publication_source(agx_index src, bool immutable_uniforms)
{
   return scalar_publication_source(src) || agx3b_scalar_pub_imm(src) ||
          (immutable_uniforms && agx3b_scalar_pub_uniform(src));
}

/* Peel split(collect(v0, v1, ...)).c back to v_c in SSA. On AGX3C,
 * agx3c_private_tex_coords() wraps shared coordinate vectors in split+collect
 * before scalar publication lowering; peeling lets shared-UV samples
 * deduplicate into one scalar publication and resolve direct uniform/immediate
 * components symmetrically. */
static agx_index
agx3_peel_split_collect(agx_index src, agx_instr *const *defs,
                        bool immutable_uniforms)
{
   for (unsigned depth = 0; depth < 4; ++depth) {
      if (src.type != AGX_INDEX_NORMAL || src.memory || src.abs || src.neg ||
          src.size != AGX_SIZE_32 || agx_channels(src) != 1)
         break;

      agx_instr *def = defs[src.value];
      if (!def || def->op != AGX_OPCODE_SPLIT ||
          def->src[0].type != AGX_INDEX_NORMAL)
         break;

      agx_instr *vec = defs[def->src[0].value];
      if (!vec || vec->op != AGX_OPCODE_COLLECT)
         break;

      bool peeled = false;
      agx_foreach_dest(def, d) {
         if (def->dest[d].type == AGX_INDEX_NORMAL &&
             def->dest[d].value == src.value && d < vec->nr_srcs) {
            agx_index elem = vec->src[d];
            if ((elem.type == AGX_INDEX_NORMAL &&
                 scalar_publication_source(elem)) ||
                agx3b_scalar_pub_imm(elem) ||
                (immutable_uniforms && agx3b_scalar_pub_uniform(elem))) {
               elem.kill = elem.cache = elem.discard = false;
               src = elem;
               peeled = true;
            }
            break;
         }
      }
      if (!peeled)
         break;
   }
   return src;
}

static agx_index
agx3b_resolve_scalar_pub_source(agx_index src, agx_instr *const *defs,
                                bool immutable_uniforms)
{
   if (src.type != AGX_INDEX_NORMAL || src.memory || src.abs || src.neg ||
       src.size != AGX_SIZE_32 || agx_channels(src) != 1)
      return src;

   agx_index peeled = agx3_peel_split_collect(src, defs, immutable_uniforms);
   if (peeled.type != AGX_INDEX_NORMAL)
      return peeled;

   agx_instr *def = defs[peeled.value];
   if (!def || def->nr_dests != 1 || def->dest[0].size != AGX_SIZE_32 ||
       agx_channels(def->dest[0]) != 1)
      return src;

   if (def->op == AGX_OPCODE_MOV_IMM)
      return agx_immediate32((uint32_t)def->imm);

   if (immutable_uniforms && def->op == AGX_OPCODE_MOV && def->nr_srcs == 1 &&
       agx3b_scalar_pub_uniform(def->src[0]))
      return def->src[0];

   return src;
}

static bool
scalar_cube_sample(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->nr_srcs != 6 ||
       I->nr_dests != 1 || I->dim != AGX_DIM_CUBE || I->shadow || I->offset ||
       I->query_lod || I->sparse || I->gather != AGX_GATHER_NONE ||
       I->lod_mode != AGX_LOD_MODE_AUTO_LOD || I->agx3_tex_coords_staged ||
       I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
       I->src[0].size != AGX_SIZE_32 || agx_channels(I->src[0]) != 3 ||
       I->src[0].abs || I->src[0].neg ||
       I->src[1].type != AGX_INDEX_IMMEDIATE || I->src[1].value != 0 ||
       !agx_is_null(I->src[5]))
      return false;
   for (unsigned q = 3; q <= 4; ++q) {
      if (I->src[q].type != AGX_INDEX_UNIFORM &&
          I->src[q].type != AGX_INDEX_IMMEDIATE)
         return false;
   }
   return true;
}

bool
agx3_lower_scalar_cube_coordinates(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble || !ctx->alloc)
      return false;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (scalar_cube_sample(I)) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   BITSET_DECLARE(stack_vector_uses, 1024);
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   BITSET_WORD *vector_uses =
      ctx->alloc <= 1024 ? stack_vector_uses : BITSET_CALLOC(ctx->alloc);
   if (!defs || !vector_uses) {
      if (vector_uses != stack_vector_uses)
         free(vector_uses);
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (vector_uses == stack_vector_uses)
      memset(stack_vector_uses, 0, BITSET_BYTES(ctx->alloc));
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      bool scalar_sample = scalar_cube_sample(I);
      agx_foreach_ssa_src(I, q) {
         if (q != 0 || !scalar_sample)
            BITSET_SET(vector_uses, I->src[q].value);
      }
   }

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (!scalar_cube_sample(I))
         continue;
      if (BITSET_TEST(vector_uses, I->src[0].value))
         continue;
      agx_instr *collect = defs[I->src[0].value];
      if (!collect || collect->op != AGX_OPCODE_COLLECT ||
          collect->nr_srcs != 3)
         continue;
      bool eligible = true;
      const unsigned cube_reg_max =
         ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ? 190u : 126u;
      for (unsigned c = 0; c < 3; ++c) {
         agx_index src = collect->src[c];
         eligible &= scalar_publication_source(src) &&
                     (src.type != AGX_INDEX_REGISTER ||
                      src.value <= cube_reg_max);
      }
      if (!eligible)
         continue;
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_instr *sample = agx_alloc_instr(&b, I->op, 1, 8);
      memcpy(&sample->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      sample->nr_srcs = 8;
      sample->dest[0] = I->dest[0];
      memcpy(sample->src, I->src, 6 * sizeof(agx_index));
      sample->src[0] = collect->src[0];
      sample->src[6] = collect->src[1];
      sample->src[7] = collect->src[2];
      sample->agx3_cube_scalar_coords = true;
      if (!ctx->collect_split_hints.data)
         util_dynarray_init(&ctx->collect_split_hints, ctx);
      agx_instr *hint = agx_alloc_instr(&b, AGX_OPCODE_COLLECT, 1, 3);
      hint->dest[0] = collect->dest[0];
      for (unsigned c = 0; c < 3; ++c)
         hint->src[c] = collect->src[c];
      util_dynarray_append(&ctx->collect_split_hints, hint);
      agx_builder_insert(&b.cursor, sample);
      agx_remove_instruction(I);
      progress = true;
   }
   if (vector_uses != stack_vector_uses)
      free(vector_uses);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

/* An M5 texel fetch stages its coordinates with one COPY per component, and a
 * multisampled or array read publishes its sample index or layer with
 * PACK_SMPIR, so the read never needs its coordinates as a contiguous vector.
 * A filtered 2D sample stages x and y with one COPY each as well; its level,
 * bias, gradient, offset and comparison operands stage on their own. A
 * collected vector per read costs a GPR move for every component that already
 * lives elsewhere: a depth pyramid that reads four samples at each of four
 * texels moves three words before each of its sixteen reads, and a filtered
 * shadow lookup moves both coordinates of every tap. Hand the read the
 * components themselves. */
static bool
split_coords_candidate(const agx_instr *I)
{
   if (I->nr_srcs != 6 || I->nr_dests != 1 || I->agx3_tex_coords_staged ||
       I->agx3_split_coords || I->agx3_cube_scalar_coords || I->query_lod ||
       I->sparse || I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
       I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32)
      return false;

   if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
      return (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
              I->dim == AGX_DIM_3D) &&
             agx_channels(I->src[0]) == (I->dim == AGX_DIM_2D ? 2 : 3);
   }

   return (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD) &&
          !I->offset && !I->shadow && I->gather == AGX_GATHER_NONE &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_MS ||
           I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_3D) &&
          agx_channels(I->src[0]) == (I->dim == AGX_DIM_2D ? 2 : 3) &&
          agx_is_null(I->src[5]);
}

static bool
g18g_split_coords_candidate(const agx_instr *I)
{
   if (I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD) {
      return I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
             I->dim == AGX_DIM_3D;
   }

   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE)
      return false;

   if (I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_3D)
      return true;

   /* Plain immediate-descriptor 2D constant-bias samples address their
    * staging block from src[0].value directly; keep their contiguous
    * coordinate vector. Every other 2D sample (including implicit-LOD and
    * explicit-level samples via g18g_binding / g17g_block) stages each
    * coordinate independently into its own staging block. */
   const bool imm_desc = I->src[3].type == AGX_INDEX_IMMEDIATE &&
                         I->src[4].type == AGX_INDEX_IMMEDIATE;
   return I->dim == AGX_DIM_2D &&
          (!imm_desc || I->shadow || I->gather != AGX_GATHER_NONE ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
           I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
           (I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS &&
            I->src[1].type != AGX_INDEX_IMMEDIATE));
}

static bool
split_texture_coordinates(agx_context *ctx, bool zero_only)
{
   if ((ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B &&
        ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C) ||
       ctx->is_preamble)
      return false;

   const bool is_g18g = agx_is_agx3d(&ctx->key->dev);
   if (is_g18g && zero_only)
      return false;

   /* Every M5 stage and every non-task AGX3B stage stages its fetch and sample
    * coordinates (agx3_pack_binary.c). */
   switch (ctx->stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_FRAGMENT:
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_MESH:
      break;
   case MESA_SHADER_TASK:
      if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C)
         return false;
      break;
   default:
      return false;
   }

   if (!ctx->alloc)
      return false;

   const bool allow_level_word = agx3_supports_level_word(&ctx->key->dev);
   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if ((split_coords_candidate(I) &&
           (!is_g18g || g18g_split_coords_candidate(I)) &&
           (!zero_only || agx3_standalone_layer(I))) ||
          (!zero_only &&
           (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
            I->op == AGX_OPCODE_TEXTURE_LOAD ||
            I->op == AGX_OPCODE_IMAGE_LOAD) &&
           ((I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             allow_level_word && agx3b_has_level_word(I) &&
             I->src[1].type == AGX_INDEX_NORMAL) ||
            (I->agx3_split_coords &&
             (I->src[0].type == AGX_INDEX_NORMAL ||
              I->src[6].type == AGX_INDEX_NORMAL ||
              (I->dim == AGX_DIM_3D &&
               I->src[7].type == AGX_INDEX_NORMAL) ||
              (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
               I->dim != AGX_DIM_3D && (!I->offset || I->offset_xyz > 0) &&
               I->src[5].type == AGX_INDEX_NORMAL)))))) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   unsigned stack_fetches[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   if (!defs)
      return false;

   /* In a fragment shader a group of framebuffer reads often shares one
    * coordinate vector. Keep it grouped for the sample scheduler, then
    * split it normally. Splitting these early increased fragment spills.
    */
   const bool group_fetches = zero_only && ctx->stage == MESA_SHADER_FRAGMENT;
   unsigned *fetches =
      !group_fetches ? NULL
                     : (ctx->alloc <= ARRAY_SIZE(stack_fetches)
                           ? stack_fetches
                           : calloc(ctx->alloc, sizeof(*fetches)));
   if (group_fetches && !fetches) {
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (fetches == stack_fetches)
      memset(stack_fetches, 0, ctx->alloc * sizeof(*fetches));

   bool immutable_uniforms = true;
   agx_foreach_instr_global(ctx, I) {
      immutable_uniforms &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                            I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      if (fetches && (I->op == AGX_OPCODE_TEXTURE_LOAD ||
                      I->op == AGX_OPCODE_IMAGE_LOAD) &&
          I->src[0].type == AGX_INDEX_NORMAL)
         fetches[I->src[0].value]++;
   }

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (!zero_only &&
          (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && allow_level_word &&
             agx3b_has_level_word(I) && I->src[1].type == AGX_INDEX_NORMAL) {
            agx_index level = agx3b_resolve_scalar_pub_source(
               I->src[1], defs, immutable_uniforms);
            if (level.type != I->src[1].type) {
               I->src[1] = level;
               progress = true;
            }
         }
         if (I->agx3_split_coords) {
            const unsigned direct_count = I->dim == AGX_DIM_3D ? 3u : 2u;
            for (unsigned c = 0; c < direct_count; ++c) {
               const unsigned s = c ? c + 5 : 0;
               if (I->src[s].type != AGX_INDEX_NORMAL)
                  continue;
               agx_index resolved = agx3b_resolve_scalar_pub_source(
                  I->src[s], defs, immutable_uniforms);
               if (resolved.type != I->src[s].type) {
                  I->src[s] = resolved;
                  progress = true;
               }
            }
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
                I->dim != AGX_DIM_3D && (!I->offset || I->offset_xyz > 0) &&
                I->src[5].type == AGX_INDEX_NORMAL) {
               agx_index resolved = agx3b_resolve_scalar_pub_source(
                  I->src[5], defs, immutable_uniforms);
               if (resolved.type != I->src[5].type) {
                  I->src[5] = resolved;
                  progress = true;
               }
            }
         }
      }
      if (!split_coords_candidate(I) ||
          (is_g18g && !g18g_split_coords_candidate(I)))
         continue;
      if (zero_only && (!agx3_standalone_layer(I) ||
                        (fetches && I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
                         fetches[I->src[0].value] > 1)))
         continue;

      const unsigned n = agx_channels(I->src[0]);
      agx_instr *collect = defs[I->src[0].value];
      if (!collect || collect->op != AGX_OPCODE_COLLECT ||
          collect->nr_srcs != n)
         continue;
      if (zero_only) {
         if (collect->src[2].type != AGX_INDEX_NORMAL)
            continue;
         const agx_instr *layer = defs[collect->src[2].value];
         if (!layer || layer->op != AGX_OPCODE_MOV_IMM || layer->imm)
            continue;
      }

      const bool direct_coords =
         (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) &&
         !zero_only;
      const unsigned direct_count =
         direct_coords ? (I->dim == AGX_DIM_3D ? 3u : 2u) : 0u;
      bool eligible = true;
      for (unsigned c = 0; c < n; ++c) {
         const agx_index src = collect->src[c];
         const bool direct_ok =
            c < direct_count &&
            (agx3b_scalar_pub_imm(src) ||
             (immutable_uniforms && agx3b_scalar_pub_uniform(src)));
         eligible &= (src.type == AGX_INDEX_NORMAL &&
                      scalar_publication_source(src)) ||
                     direct_ok;
         /* A component that is also another operand (a level, a reference
          * or an offset word) would name that operand's register: its own
          * staging may then discard the register before or after the
          * coordinate COPY reads it. Keep the vector. */
         if (src.type == AGX_INDEX_NORMAL) {
            for (unsigned s = 1; s < 6; ++s) {
               eligible &= I->src[s].type != AGX_INDEX_NORMAL ||
                           I->src[s].value != src.value;
            }
         }
      }
      if (!eligible)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_instr *split = agx_alloc_instr(&b, I->op, 1, 8);
      memcpy(&split->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      split->nr_srcs = 8;
      split->dest[0] = I->dest[0];
      memcpy(split->src, I->src, 6 * sizeof(agx_index));
      for (unsigned c = 0; c < 3; ++c) {
         agx_index component = c < n ? collect->src[c] : agx_null();
         /* Liveness is recomputed by RA; drop the collect's annotations. */
         component.kill = component.cache = component.discard = false;
         if (direct_coords && c < n) {
            if (c < 2 || I->dim == AGX_DIM_3D) {
               component = agx3b_resolve_scalar_pub_source(component, defs,
                                                           immutable_uniforms);
            } else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && c == 2 &&
                       !is_g18g && agx3_standalone_layer(I) &&
                       component.type == AGX_INDEX_NORMAL &&
                       defs[component.value] &&
                       defs[component.value]->op == AGX_OPCODE_MOV_IMM &&
                       defs[component.value]->imm == 0) {
               component = agx_zero();
            }
         }
         split->src[c ? c + 5 : 0] = component;
      }
      split->agx3_split_coords = true;
      if (zero_only)
         split->src[7] = agx_zero();
      if (direct_coords && split->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          split->shadow && split->dim != AGX_DIM_3D &&
          (!split->offset || split->offset_xyz > 0) &&
          split->src[5].type == AGX_INDEX_NORMAL) {
         agx_index ref = split->src[5];
         ref.kill = ref.cache = ref.discard = false;
         split->src[5] =
            agx3b_resolve_scalar_pub_source(ref, defs, immutable_uniforms);
      }

      /* A fetch keeps the vector's placement as an RA affinity hint: where
       * the components can sit together, allocation matches the vector's. A
       * sample does not: filter taps pair each coordinate with several
       * others (a PCF footprint reads x0 with y0 and y1, x1 with both), so a
       * pair hint per tap only constrains where the coordinates may live. */
      if (I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         /* Only XY needs a placement hint if the layer becomes a literal;
          * skip the hint if any hinted component was resolved to a direct
          * immediate or uniform. */
         const unsigned words = zero_only ? 2 : n;
         bool all_ssa = true;
         for (unsigned c = 0; c < words; ++c)
            all_ssa &= split->src[c ? c + 5 : 0].type == AGX_INDEX_NORMAL;
         if (all_ssa) {
            if (!ctx->collect_split_hints.data)
               util_dynarray_init(&ctx->collect_split_hints, ctx);
            agx_instr *hint = agx_alloc_instr(&b, AGX_OPCODE_COLLECT, 1, words);
            hint->dest[0] = collect->dest[0];
            hint->dest[0].channels_m1 = words - 1;
            for (unsigned c = 0; c < words; ++c)
               hint->src[c] = collect->src[c];
            util_dynarray_append(&ctx->collect_split_hints, hint);
         }
      }

      agx_builder_insert(&b.cursor, split);
      agx_remove_instruction(I);
      progress = true;
   }
   if (fetches != stack_fetches)
      free(fetches);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

bool
agx3_split_texture_coordinates(agx_context *ctx)
{
   return split_texture_coordinates(ctx, false);
}

/* The COLLECT defining an image write's vector operand, if each component can
 * be staged from its own scalar (or direct uniform/immediate for components
 * below direct_count) and no other instruction needs the vector. */
static const agx_instr *
split_write_collect(agx_index vector, agx_instr *const *defs,
                    const unsigned *other_uses, unsigned direct_count,
                    bool immutable_uniforms)
{
   if (vector.type != AGX_INDEX_NORMAL || vector.memory ||
       vector.size != AGX_SIZE_32 || other_uses[vector.value])
      return NULL;

   const agx_instr *collect = defs[vector.value];
   if (!collect || collect->op != AGX_OPCODE_COLLECT ||
       collect->nr_srcs != agx_channels(vector))
      return NULL;

   bool defined = false;
   agx_foreach_src(collect, c) {
      if (collect->src[c].type == AGX_INDEX_UNDEF) {
         if (c >= direct_count)
            return NULL;
         continue;
      }
      const agx_index src = collect->src[c];
      const bool ok =
         (src.type == AGX_INDEX_NORMAL && scalar_publication_source(src)) ||
         (c < direct_count &&
          (agx3b_scalar_pub_imm(src) ||
           (immutable_uniforms && agx3b_scalar_pub_uniform(src))));
      if (!ok)
         return NULL;
      defined = true;
   }
   return defined ? collect : NULL;
}

/* Component c of a splittable vector. An undefined one still takes its COPY,
 * from the register of a component that is defined. */
static agx_index
split_write_component(const agx_instr *collect, unsigned c)
{
   agx_index component = collect->src[c];
   for (unsigned i = 0; component.type == AGX_INDEX_UNDEF; ++i)
      component = collect->src[i];

   /* Liveness is recomputed by RA; drop the collect's annotations. */
   component.kill = component.cache = component.discard = false;
   return component;
}

/* The uniform an image write's descriptor index is a plain copy of, if
 * imgwci can name it directly (f93, f99 3). 252 is the lowest limit of the
 * AGX3 encoders. */
static agx_index
image_write_uniform_index(agx_index index, agx_instr *const *defs)
{
   const agx_instr *def =
      index.type == AGX_INDEX_NORMAL ? defs[index.value] : NULL;
   return def && scalar_publication_source(index) &&
                def->op == AGX_OPCODE_MOV &&
                agx3b_scalar_pub_uniform(def->src[0]) &&
                def->src[0].value <= 252
             ? def->src[0] : agx_null();
}

/* imgwci reads its coordinates and data from a private staging bank that one
 * COPY per component fills, and its descriptor index from a register or a
 * uniform. Collecting the components into contiguous registers first only
 * adds moves and, for a splat, three registers' worth of copies of one value.
 * Name the scalars and the uniform in the write instead. */
bool
agx3_split_image_writes(agx_context *ctx)
{
   if ((ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B &&
        ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C) ||
       ctx->is_preamble || !ctx->alloc)
      return false;

   bool has_write = false;
   bool immutable_uniforms = true;
   agx_foreach_instr_global(ctx, I) {
      has_write |= I->op == AGX_OPCODE_IMAGE_WRITE;
      immutable_uniforms &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                            I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
   }
   if (!has_write)
      return false;

   agx_instr **defs = calloc(ctx->alloc, sizeof(*defs));
   unsigned *other_uses = calloc(ctx->alloc, sizeof(*other_uses));
   bool progress = false;
   if (!defs || !other_uses)
      goto out;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      agx_foreach_ssa_src(I, s) {
         if (I->op != AGX_OPCODE_IMAGE_WRITE || s > 1)
            other_uses[I->src[s].value]++;
      }
   }

   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_IMAGE_WRITE || I->nr_srcs != 5)
         continue;

      if (immutable_uniforms) {
         const agx_index uniform = image_write_uniform_index(I->src[4], defs);
         if (!agx_is_null(uniform)) {
            I->src[4] = uniform;
            progress = true;
         }
      }

      const agx_instr *data =
         agx_channels(I->src[0]) == 4
            ? split_write_collect(I->src[0], defs, other_uses, 4,
                                  immutable_uniforms)
            : NULL;
      const unsigned coords = agx_channels(I->src[1]);
      const unsigned coord_direct =
         (coords == 3 && I->dim == AGX_DIM_3D) ? 3u : 2u;
      const agx_instr *coord =
         coords == 2 || coords == 3
            ? split_write_collect(I->src[1], defs, other_uses, coord_direct,
                                  immutable_uniforms)
            : NULL;
      if (!data && !coord)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_instr *split = agx_alloc_instr(&b, I->op, 0, AGX3_SPLIT_WRITE_SRCS);
      memcpy(&split->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      split->nr_srcs = AGX3_SPLIT_WRITE_SRCS;
      split->agx3_split_write_data = data != NULL;
      split->agx3_split_write_coords = coord != NULL;
      agx_foreach_src(split, s)
         split->src[s] = s < I->nr_srcs ? I->src[s] : agx_null();
      const bool direct_stage = true;
      for (unsigned c = 0; data && c < 4; ++c) {
         agx_index comp;
         if (direct_stage && data->src[c].type == AGX_INDEX_UNDEF) {
            comp = agx_immediate32(0);
         } else {
            comp = split_write_component(data, c);
            if (direct_stage) {
               comp = agx3b_resolve_scalar_pub_source(comp, defs,
                                                      immutable_uniforms);
            }
         }
         split->src[agx3_image_write_data_src(split, c)] = comp;
      }
      for (unsigned c = 0; coord && c < coords; ++c) {
         agx_index comp = split_write_component(coord, c);
         if (direct_stage && (c < 2 || I->dim == AGX_DIM_3D)) {
            comp = agx3b_resolve_scalar_pub_source(comp, defs,
                                                   immutable_uniforms);
         }
         split->src[agx3_image_write_coord_src(split, c)] = comp;
      }

      agx_builder_insert(&b.cursor, split);
      agx_remove_instruction(I);
      progress = true;
   }

out:
   free(defs);
   free(other_uses);
   return progress;
}

bool
agx3_fold_m5_zero_layers(agx_context *ctx)
{
   return (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
           ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
          split_texture_coordinates(ctx, true);
}

/* The packer computed every cube sample's CEM in one shared scratch above
 * the allocation, eight halves the file had to leave free. A cube array
 * stages CEM's face in a seven-bit PACK_SMPIR field
 * (agx3_tex_stage_cube_array_layer), so for cube arrays that scratch had to
 * sit below half 128 and capped the whole register file at 112 halves.
 *
 * Give each cube sample its own scratch instead: an undefined four-word
 * vector the sample reads, which RA places clear of every value live at the
 * sample, below half 128 for a cube array (texture_gpr). Its definition
 * emits no code. Run right before RA, so the scratch lives for this one
 * instruction. A bias with minimum also packs a word above the allocation
 * and keeps the shared scratch, as do scalar-coordinate cube samples. */
bool
agx3_reserve_cube_scratch(agx_context *ctx)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding))
      return false;

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE ||
          (I->dim != AGX_DIM_CUBE && I->dim != AGX_DIM_CUBE_ARRAY) ||
          I->nr_srcs != 6 || I->nr_dests != 1 ||
          I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_index scratch = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *collect = agx_collect_to(&b, scratch, 4);
      agx_foreach_src(collect, c)
         collect->src[c] = agx_undef(AGX_SIZE_32);

      agx_instr *sample = agx_alloc_instr(&b, I->op, 1, 7);
      memcpy(&sample->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      sample->nr_srcs = 7;
      sample->dest[0] = I->dest[0];
      memcpy(sample->src, I->src, 6 * sizeof(agx_index));
      sample->src[6] = scratch;
      agx_builder_insert(&b.cursor, sample);
      agx_remove_instruction(I);
      progress = true;
   }
   return progress;
}

static bool
ssa_preserves_publications(const agx_instr *I)
{
   if (agx_texture_resource(I))
      return true;
   const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
   if (I->agx3_tex_coord_stage || !I->nr_dests ||
       !info->can_eliminate || !info->can_reorder ||
       info->schedule_class != AGX_SCHEDULE_CLASS_NONE)
      return false;
   /* SPLIT/collect are SSA wiring, not native resource effects. In particular,
    * splitting a texture result must not discard its still-live coordinates.
    */
   agx_foreach_dest(I, d) {
      if ((I->dest[d].type != AGX_INDEX_NORMAL &&
           I->dest[d].type != AGX_INDEX_NULL) || I->dest[d].memory)
         return false;
   }
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_INTERP_AGX3:
   case AGX_OPCODE_ITRCOORDS_AGX3:
   case AGX_OPCODE_RHW_INTERP_AGX3:
   case AGX_OPCODE_LDCF:
      return false;
   default:
      return true;
   }
}

/* The level operand a scalar publication can keep: an implicit level, or an
 * immediate bias or level, in a fragment shader; an immediate level 0 in a
 * compute shader; a level word in both. lod_mode shares a union with imm, and
 * src[1] is the level operand only of a sample, so call this only for a
 * TEXTURE_SAMPLE with its six sources. */
static bool
scalar_publication_lod_ok(const agx_instr *I, bool m5, bool compute)
{
   assert(I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          I->nr_srcs == (I->agx3_split_coords ? 8 : 6));
   /* The word replaces bank + 6; a 3D publication already uses src[2] for Z. */
   if (I->dim != AGX_DIM_3D && agx3b_has_level_word(I))
      return !I->shadow;

   if (compute) {
      if (I->gather != AGX_GATHER_NONE)
         return I->lod_mode == AGX_LOD_MODE_AUTO_LOD &&
                I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0;
      return I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
             I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0;
   }

   if (I->dim == AGX_DIM_2D_ARRAY && I->shadow)
      return I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
             ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
               I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
              I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0);

   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
          ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
            I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
           I->src[1].type == AGX_INDEX_IMMEDIATE);
}

static bool
scalar_texture_publication_candidate(const agx_instr *I, bool m5, bool compute)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || agx_texture_resource(I) ||
       I->agx3_tex_coords_staged || I->query_lod ||
       (I->offset && !I->offset_xyz) || I->nr_dests != 1)
      return false;

   const bool array = I->dim == AGX_DIM_2D_ARRAY;
   const bool three_d = m5 && I->dim == AGX_DIM_3D;
   if (!array && !three_d && I->dim != AGX_DIM_2D)
      return false;

   if (array) {
      if (I->sparse)
         return false;
      if (I->agx3_split_coords) {
         if (I->nr_srcs != 8 ||
             I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
             I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32 ||
             agx_channels(I->src[0]) != 1 ||
             I->src[6].type != AGX_INDEX_NORMAL || I->src[6].memory ||
             I->src[6].abs || I->src[6].neg || I->src[6].size != AGX_SIZE_32 ||
             agx_channels(I->src[6]) != 1 ||
             (!agx3_tex_zero_layer(I) && !scalar_publication_source(I->src[7])))
            return false;
      } else {
         if (I->nr_srcs != 6 ||
             I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
             I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32 ||
             agx_channels(I->src[0]) != 3)
            return false;
      }
   } else {
      if (I->agx3_split_coords || I->nr_srcs != 6 ||
          I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
          I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32 ||
          agx_channels(I->src[0]) != (three_d ? 3 : 2))
         return false;
   }

   const bool compute_shadow_array =
      array && I->shadow && !I->offset && I->gather == AGX_GATHER_NONE &&
      I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0;
   const bool compute_gather =
      !three_d && !I->shadow && !I->sparse && !I->offset &&
      I->gather != AGX_GATHER_NONE && I->lod_mode == AGX_LOD_MODE_AUTO_LOD &&
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0;

   return (!compute || compute_shadow_array || compute_gather ||
           (!I->shadow && !I->sparse && I->gather == AGX_GATHER_NONE &&
            (!I->offset ||
             (I->src[5].type == AGX_INDEX_IMMEDIATE &&
              I->src[5].value == I->offset_xyz)))) &&
          (!three_d || (I->dest[0].size == AGX_SIZE_32 &&
                        !I->shadow && !I->offset && !I->sparse &&
                        I->gather == AGX_GATHER_NONE)) &&
          scalar_publication_lod_ok(I, m5, compute);
}

bool
agx3_lower_scalar_texture_publications(agx_context *ctx)
{
   const bool m5 = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   const bool compute = ctx->stage == MESA_SHADER_COMPUTE;
   if ((!m5 && ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B) ||
       agx_is_agx3d(&ctx->key->dev) ||
       (ctx->stage != MESA_SHADER_FRAGMENT && !compute) ||
       ctx->is_preamble || !ctx->alloc)
      return false;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (scalar_texture_publication_candidate(I, m5, compute)) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   if (!defs)
      return false;
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   bool immutable_uniforms = true;
   uint32_t next = 0;
   agx_foreach_instr_global(ctx, I) {
      immutable_uniforms &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                            I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
      next = MAX3(next, agx_texture_resource(I), agx_publication_resource(I));
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
   }

   struct scalar_publication {
      agx_index x, y, reference, layer;
      uint32_t value;
      unsigned cost;
      bool array;
      bool three_d;
      bool level_word; /* in reference */
   };
   bool progress = false;
   agx_foreach_block(ctx, block) {
      struct scalar_publication available[AGX3_STAGING_HALFS / 4];
      unsigned count = 0, reserved = 0;
      agx_foreach_instr_in_block_safe(block, I) {
         agx_instr *cur = I;
         bool eligible = scalar_texture_publication_candidate(I, m5, compute);
         const bool array = eligible && I->dim == AGX_DIM_2D_ARRAY;
         const bool three_d = eligible && m5 && I->dim == AGX_DIM_3D;
         const bool level_word = eligible && !three_d && agx3b_has_level_word(I);
         /* The sampler also reads the word at bank + 6. */
         const bool whole_bank = array || level_word;
         bool reg_layer_array = false;
         agx_index raw_x = agx_null(), raw_y = agx_null(), raw_z = agx_null();
         agx_index layer = agx_null();
         if (eligible) {
            if (array && I->agx3_split_coords) {
               raw_x = agx3_peel_split_collect(I->src[0], defs,
                                               immutable_uniforms);
               raw_y = agx3_peel_split_collect(I->src[6], defs,
                                               immutable_uniforms);
               if (agx3_tex_zero_layer(I)) {
                  layer = agx_zero();
               } else if (!level_word && scalar_publication_source(I->src[7])) {
                  agx_index peeled_layer =
                     agx3_peel_split_collect(I->src[7], defs, false);
                  if (peeled_layer.type == AGX_INDEX_NORMAL &&
                      scalar_publication_source(peeled_layer)) {
                     reg_layer_array = true;
                     layer = peeled_layer;
                     layer.kill = layer.cache = layer.discard = false;
                  } else {
                     eligible = false;
                  }
               } else {
                  eligible = false;
               }
            } else {
               agx_instr *collect = defs[I->src[0].value];
               const unsigned want_srcs = (three_d || array) ? 3 : 2;
               eligible &= collect && collect->op == AGX_OPCODE_COLLECT &&
                           collect->nr_srcs == want_srcs;
               if (eligible) {
                  raw_x = agx3_peel_split_collect(collect->src[0], defs,
                                                  immutable_uniforms);
                  raw_y = agx3_peel_split_collect(collect->src[1], defs,
                                                  immutable_uniforms);
                  if (three_d) {
                     raw_z = agx3_peel_split_collect(collect->src[2], defs,
                                                     immutable_uniforms);
                  } else if (array) {
                     const agx_index raw_layer =
                        agx3_peel_split_collect(collect->src[2], defs, false);
                     const agx_instr *layer_def =
                        raw_layer.type == AGX_INDEX_NORMAL
                           ? defs[raw_layer.value]
                           : NULL;
                     if ((raw_layer.type == AGX_INDEX_IMMEDIATE &&
                          raw_layer.value == 0) ||
                         (layer_def && layer_def->op == AGX_OPCODE_MOV_IMM &&
                          layer_def->imm == 0)) {
                        layer = agx_zero();
                     } else if (!level_word &&
                                raw_layer.type == AGX_INDEX_NORMAL &&
                                scalar_publication_source(raw_layer)) {
                        reg_layer_array = true;
                        layer = raw_layer;
                        layer.kill = layer.cache = layer.discard = false;
                     } else {
                        eligible = false;
                     }
                  }
               }
            }
         }
         eligible &=
            agx3b_scalar_publication_source(raw_x, immutable_uniforms) &&
            agx3b_scalar_publication_source(raw_y, immutable_uniforms) &&
            (!three_d ||
             agx3b_scalar_publication_source(raw_z, immutable_uniforms)) &&
            (!I->shadow ||
             agx3b_scalar_publication_source(I->src[5], immutable_uniforms)) &&
            (!level_word ||
             agx3b_scalar_publication_source(I->src[1], immutable_uniforms));
         if (eligible) {
            agx_index x =
               agx3b_resolve_scalar_pub_source(raw_x, defs, immutable_uniforms);
            agx_index y =
               agx3b_resolve_scalar_pub_source(raw_y, defs, immutable_uniforms);
            agx_index reference =
               three_d ? agx3b_resolve_scalar_pub_source(raw_z, defs,
                                                         immutable_uniforms)
               : (I->shadow || level_word)
                    ? agx3b_resolve_scalar_pub_source(
                         I->src[level_word ? 1 : 5], defs, immutable_uniforms)
                    : agx_null();
            unsigned match = count;
            for (unsigned j = 0; j < count; ++j) {
               if (available[j].array == array &&
                   available[j].three_d == three_d &&
                   available[j].level_word == level_word &&
                   same_register_value(available[j].x, x) &&
                   same_register_value(available[j].y, y) &&
                   same_register_value(available[j].layer, layer) &&
                   publication_covers(available[j].reference, reference)) {
                  match = j;
                  break;
               }
            }
            uint32_t value;
            if (match < count) {
               const struct scalar_publication hit = available[match];
               value = hit.value;
               memmove(&available[match], &available[match + 1],
                       (count - match - 1) * sizeof(*available));
               available[count - 1] = hit;
            } else {
               const unsigned cost =
                  whole_bank ? 8 : ((three_d || I->shadow) ? 8 : 4);
               while (reserved + cost > AGX3_STAGING_HALFS) {
                  reserved -= available[0].cost;
                  memmove(available, available + 1, --count * sizeof(*available));
               }
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               /* The M5 publication stages x, y and z/ref with the wide scalar
                * COPY, which reads the whole register file; a register array
                * layer uses PACK_SMPIR's 7-bit register operand. */
               agx_instr *pub;
               if (reg_layer_array) {
                  pub = agx_alloc_instr(
                     &b, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 4);
                  pub->src[0] = x;
                  pub->src[1] = y;
                  pub->src[2] = reference;
                  pub->src[3] = layer;
                  pub->imm = ++next;
                  pub->dim = AGX_DIM_2D_ARRAY;
                  agx_builder_insert(&b.cursor, pub);
               } else {
                  pub = agx_publish_texture_scalar_agx3(
                     &b, x, y, reference, ++next);
                  if (whole_bank)
                     pub->dim = AGX_DIM_2D_ARRAY;
                  pub->memory_is_packed = level_word;
               }
               value = next;
               available[count++] = (struct scalar_publication){
                  x, y, reference, layer, value, cost, array, three_d,
                  level_word,
               };
               reserved += cost;
            }
            const unsigned res_channels =
               whole_bank ? 4 : ((three_d || I->shadow) ? 3 : 2);
            if (I->agx3_split_coords) {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               agx_instr *sample = agx_alloc_instr(&b, I->op, 1, 6);
               memcpy(&sample->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
               sample->nr_srcs = 6;
               sample->agx3_split_coords = false;
               sample->dest[0] = I->dest[0];
               memcpy(sample->src, I->src, 6 * sizeof(agx_index));
               sample->src[0] = agx_get_vec_index(value, AGX_SIZE_32, res_channels);
               sample->src[0].type = AGX_INDEX_RESOURCE;
               if (sample->shadow)
                  sample->src[5] = agx_null();
               if (level_word)
                  sample->src[1] = agx_null();
               agx_builder_insert(&b.cursor, sample);
               agx_remove_instruction(I);
               cur = sample;
            } else {
               I->src[0] = agx_get_vec_index(value, AGX_SIZE_32, res_channels);
               I->src[0].type = AGX_INDEX_RESOURCE;
               if (I->shadow)
                  I->src[5] = agx_null();
               if (level_word)
                  I->src[1] = agx_null();
            }
            progress = true;
         }
         if (!ssa_preserves_publications(cur))
            count = reserved = 0;
      }
   }
   if (defs != stack_defs)
      free(defs);
   return progress;
}

/* Whether the sampler-private allocation below depends on I. */
static bool
uses_texture_staging(const agx_instr *I)
{
   return I->agx3_tex_coord_start || I->agx3_tex_coord_stage ||
          I->agx3_tex_coords_staged || agx_is_texture_publication(I) ||
          agx_texture_resource(I);
}

static bool
texture_publications_fit(agx_context *ctx)
{
   /* This stream carries no register dependencies or drains, so the allocator
    * only compares the order of the instructions that produce or consume a
    * resource. Leave the others out. */
   unsigned count = 0, capacity = 0, use_capacity = 0, max_id = 0;
   agx_foreach_instr_global(ctx, I) {
      if (!uses_texture_staging(I))
         continue;
      count++;
      capacity += I->agx3_tex_coord_start || agx_is_texture_publication(I);
      use_capacity += I->agx3_tex_coords_staged || agx_texture_resource(I);
      max_id = MAX3(max_id, agx_publication_resource(I), agx_texture_resource(I));
   }
   void *mem = ralloc_context(NULL);
   struct agx3_resource_value *values =
      rzalloc_array(mem, struct agx3_resource_value, capacity);
   struct agx3_resource_use *uses =
      rzalloc_array(mem, struct agx3_resource_use, use_capacity);
   struct agx3_slot_instr *base =
      rzalloc_array(mem, struct agx3_slot_instr, count);
   uint32_t *ids = rzalloc_array(mem, uint32_t, max_id + 1);
   uint16_t *placements = rzalloc_array(mem, uint16_t, capacity);
   bool ok = false;
   if (!mem || !values || !uses || !base || !ids || !placements)
      goto done;
   unsigned value_count = 0, use_count = 0, k = 0, active = UINT32_MAX;
   unsigned active_halves = 4;
   agx_foreach_instr_global(ctx, I) {
      if (!uses_texture_staging(I))
         continue;
      base[k].is_async = I->agx3_tex_coord_start ||
         (agx_is_texture_publication(I) && !I->agx3_tex_coords_staged) ||
         I->op == AGX_OPCODE_TEXTURE_SAMPLE;
      if (I->agx3_tex_coord_start) {
         if (active != UINT32_MAX)
            goto done;
         active = value_count++;
         active_halves = 4;
         values[active] = (struct agx3_resource_value){
            .producer = k, .halves = 4, .alignment = 4,
            .fixed_base = I->op == AGX_OPCODE_FFMA ? UINT16_MAX : 0,
         };
      }
      if (I->agx3_tex_coord_stage && I->agx3_tex_coord_component == 2)
         active_halves = 6;
      if (agx_is_texture_publication(I)) {
         const bool scalar = I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3;
         const bool array_pub = agx_is_array_publication(I);
         if (!I->imm || ids[I->imm])
            goto done;
         if (I->agx3_tex_coords_staged) {
            if (active == UINT32_MAX)
               goto done;
            if (array_pub) {
               active_halves = 8;
            } else if (scalar && !agx_is_null(I->src[2])) {
               active_halves = 6;
            }
            if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C ||
                active_halves > 4)
               values[active].alignment = 8;
            values[active].halves = active_halves;
            values[active].fixed_base = UINT16_MAX;
            ids[I->imm] = active + 1;
            active = UINT32_MAX;
         } else {
            const unsigned halves = array_pub
               ? 8
               : (agx_is_null(I->src[scalar ? 2 : 1]) ? 4 : 6);
            ids[I->imm] = ++value_count;
            values[value_count - 1] = (struct agx3_resource_value){
               .producer = k,
               .halves = halves,
               .alignment =
                  (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C ||
                   halves > 4) ? 8 : 4,
               .fixed_base = UINT16_MAX,
            };
         }
      } else if (I->agx3_tex_coords_staged) {
         if (active == UINT32_MAX)
            goto done;
         uses[use_count++] = (struct agx3_resource_use){
            .instruction = k, .value = active, .count = 4,
            .through_completion = true,
         };
         active = UINT32_MAX;
      }
      unsigned id = agx_texture_resource(I);
      if (id) {
         if (!ids[id])
            goto done;
         uses[use_count++] = (struct agx3_resource_use){
            .instruction = k, .value = ids[id] - 1,
            .count = agx_index_size_16(I->src[0]), .through_completion = true,
         };
      }
      k++;
   }
   ok = active == UINT32_MAX &&
      agx3_resource_lower(values, value_count, uses, use_count, base, count,
                           AGX3_STAGING_HALFS, placements, base);
done:
   ralloc_free(mem);
   return ok;
}

/* Non-published texture and image operations stage their operands at a fixed
 * sampler-private bank that the resource allocator does not reserve. */
static bool
staging_without_resource(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_WRITE ||
           I->op == AGX_OPCODE_BLOCK_IMAGE_STORE) &&
          !agx_texture_resource(I) && !I->agx3_tex_coords_staged;
}

static bool
fma_staging_producer(const agx_instr *I, enum agx_isa_encoding enc,
                     bool immutable_uniforms)
{
   if (!I || I->nr_dests != 1 ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != 1 || I->agx3_tex_coord_stage)
      return false;

   if (I->op == AGX_OPCODE_PERSP_MUL_AGX3) {
      if (enc != AGX_ISA_ENCODING_AGX3B || I->saturate || I->nr_srcs != 2 ||
          I->imm > 0x7f)
         return false;
      for (unsigned i = 0; i < 2; ++i) {
         const agx_index src = I->src[i];
         if (src.type != AGX_INDEX_NORMAL || src.size != AGX_SIZE_32 ||
             agx_channels(src) != 1 || src.memory || src.abs || src.neg)
            return false;
      }
      return true;
   }

   const bool fma = I->op == AGX_OPCODE_FFMA;
   if (I->op != AGX_OPCODE_FADD && I->op != AGX_OPCODE_FMUL && !fma)
      return false;
   if (I->op == AGX_OPCODE_FADD && I->round_toward_zero)
      return false;
   const unsigned count = fma ? 3 : 2;
   if (I->nr_srcs != count)
      return false;

   unsigned regs = 0, imms = 0;
   for (unsigned i = 0; i < count; ++i) {
      const agx_index src = I->src[i];
      if (agx_channels(src) != 1 || src.memory)
         return false;
      if (src.type == AGX_INDEX_IMMEDIATE) {
         if (src.size != AGX_SIZE_16 || src.abs || src.neg ||
             src.value >= 256)
            return false;
         imms++;
      } else if (src.type == AGX_INDEX_UNIFORM) {
         /* AGX3B/AGX3C support 9-bit uniforms (0..510 even for f32, 0..511 for
          * f16) with native .abs/.neg source modifiers across staged
          * FADD/FMUL/FFMA. */
         if (!immutable_uniforms ||
             (src.size != AGX_SIZE_32 && src.size != AGX_SIZE_16) ||
             src.value >= 512 || (src.size == AGX_SIZE_32 && (src.value & 1)))
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.size != AGX_SIZE_32 && src.size != AGX_SIZE_16)
            return false;
         regs++;
      } else {
         return false;
      }
   }
   /* Require at least one GPR operand, at most one immediate, and at least
    * one GPR multiplicand on FFMA (refusing U*U+R and multi-immediate forms
    * while admitting R*U+U, R*U+imm, R*imm+U, R*R+U, R*R+imm, R*U+R, etc.). */
   if (regs == 0 || imms > (fma ? 2u : 1u))
      return false;
   if (fma && I->src[0].type != AGX_INDEX_NORMAL &&
       I->src[1].type != AGX_INDEX_NORMAL)
      return false;
   return true;
}

static bool
fcmpsel_staging_producer(const agx_context *ctx, const agx_instr *I,
                         bool immutable_uniforms)
{
   if (!I || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       I->op != AGX_OPCODE_FCMPSEL || I->agx3_tex_coord_stage)
      return false;
   if (!immutable_uniforms) {
      agx_foreach_src(I, s) {
         if (I->src[s].type == AGX_INDEX_UNIFORM)
            return false;
      }
   }
   struct agx3_fsel32_gpu1_desc d;
   uint8_t bytes[AGX3_ALU_MAX_LENGTH], len;
   /* Probe with staging slot 2 so the producer is guaranteed to encode on
    * any scoreboard slot 1..8 (not only slot 1's compact forms). */
   return agx3_m5_fcmpsel_stage_desc(ctx, I, true, 0, 2, &d) &&
          agx3_alu_fcmp_select32_gpu1(&d, bytes, &len);
}

static bool
cleanup_single_use_texture_publications(agx_context *ctx, bool include_direct)
{
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   if ((enc != AGX_ISA_ENCODING_AGX3B &&
        !(enc == AGX_ISA_ENCODING_AGX3C && !agx_is_agx3d(&ctx->key->dev))) ||
       (ctx->stage != MESA_SHADER_FRAGMENT &&
        ctx->stage != MESA_SHADER_COMPUTE) ||
       ctx->is_preamble)
      return false;

   /* A single-use unfused publication burns an extra scoreboard slot and wait
    * carrier and blocks stage-cache lookahead and inline staging without
    * saving any staging copy. Revert such publications back to split-coord
    * samples. */
   unsigned max_res = 0;
   agx_foreach_instr_global(ctx, I)
      max_res = MAX3(max_res, agx_publication_resource(I),
                     agx_texture_resource(I));
   if (!max_res)
      return false;

   bool progress = false;
   unsigned *res_uses = calloc(max_res + 1, sizeof(*res_uses));
   unsigned *res_rem = calloc(max_res + 1, sizeof(*res_rem));
   agx_instr **res_pub = calloc(max_res + 1, sizeof(*res_pub));
   agx_block **res_pub_block = calloc(max_res + 1, sizeof(*res_pub_block));
   if (res_uses && res_rem && res_pub && res_pub_block) {
      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            unsigned id = agx_texture_resource(I);
            if (id && id <= max_res) {
               res_uses[id]++;
               res_rem[id]++;
            }
            unsigned pid = agx_publication_resource(I);
            if (pid && pid <= max_res) {
               res_pub[pid] = I;
               res_pub_block[pid] = block;
            }
         }
      }
      /* Iterate consumers (sample) rather than producers (pub): pub always
       * precedes sample in the block, so removing both pub and sample never
       * invalidates sample's saved next pointer. Never revert inside
       * another live publication's range, or the unpublished split sample
       * could clobber the outer publication's staging bank. */
      agx_foreach_block(ctx, block) {
         unsigned live_pubs = 0;
         agx_foreach_instr_in_block_safe(block, sample) {
            unsigned pid = agx_publication_resource(sample);
            if (pid && pid <= max_res && res_uses[pid] > 0)
               live_pubs++;
            unsigned id = agx_texture_resource(sample);
            if (!id || id > max_res)
               continue;
            bool other_live = live_pubs > (res_pub_block[id] == block ? 1u : 0u);
            if (res_rem[id] > 0) {
               res_rem[id]--;
               if (res_rem[id] == 0 && res_pub_block[id] == block && live_pubs > 0)
                  live_pubs--;
            }
            if (other_live || res_uses[id] != 1 || res_pub_block[id] != block)
               continue;
            agx_instr *pub = res_pub[id];
            if (!pub || pub->op != AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 ||
                pub->agx3_tex_coords_staged)
               continue;
            const bool cleanup_ok =
               (enc == AGX_ISA_ENCODING_AGX3C &&
                !agx_is_agx3d(&ctx->key->dev)) ||
               (include_direct && enc == AGX_ISA_ENCODING_AGX3B) ||
               agx_is_reg_layer_array_publication(pub);
            if (!cleanup_ok)
               continue;
            if (sample->op != AGX_OPCODE_TEXTURE_SAMPLE ||
                sample->nr_srcs != 6 || sample->agx3_split_coords ||
                sample->sparse ||
                (sample->dim != AGX_DIM_2D &&
                 sample->dim != AGX_DIM_2D_ARRAY &&
                 sample->dim != AGX_DIM_3D))
               continue;
            const bool pub_level_word =
               agx3_supports_level_word(&ctx->key->dev) &&
               agx3b_has_level_word(pub);
            if (pub_level_word &&
                (sample->shadow || !agx_is_null(sample->src[1]) ||
                 pub->nr_srcs != 3))
               continue;
            const bool allow_direct =
               include_direct && agx3_supports_level_word(&ctx->key->dev);
            agx_index c0 = pub->src[0];
            agx_index c1 = pub->src[1];
            agx_index c2 = sample->dim == AGX_DIM_2D_ARRAY
               ? (pub->nr_srcs == 4 ? pub->src[3] : agx_zero())
               : (sample->dim == AGX_DIM_3D ? pub->src[2] : agx_null());
            agx_index ref = sample->shadow ? pub->src[2] : agx_null();
            agx_index level = pub_level_word ? pub->src[2] : sample->src[1];
            if (allow_direct) {
               /* Split AGX3B / non-G18G AGX3C samples accept plain SSA
                * registers, aligned 32-bit uniforms, and 32-bit immediates for
                * x, y, 3D z, and packed level words. Non-published shadow
                * comparators and register array layers still require plain SSA
                * registers. */
               if (!agx3b_scalar_publication_source(c0, true) ||
                   !agx3b_scalar_publication_source(c1, true) ||
                   (sample->dim == AGX_DIM_3D &&
                    !agx3b_scalar_publication_source(c2, true)) ||
                   (sample->dim == AGX_DIM_2D_ARRAY && pub->nr_srcs == 4 &&
                    c2.type != AGX_INDEX_NORMAL) ||
                   (sample->shadow &&
                    !agx3b_scalar_publication_source(ref, true)) ||
                   (pub_level_word &&
                    !agx3b_scalar_publication_source(level, true)))
                  continue;
            } else {
               bool all_gpr = true;
               for (unsigned s = 0; s < pub->nr_srcs; ++s) {
                  if (!agx_is_null(pub->src[s]) &&
                      pub->src[s].type != AGX_INDEX_NORMAL)
                     all_gpr = false;
               }
               if (!all_gpr)
                  continue;
            }
            /* Preserve agx3_split_texture_coordinates()'s non-aliasing
             * invariant between coordinates and srcs 1..5. */
            bool aliases = false;
            agx_index coords[3] = {c0, c1, c2};
            for (unsigned c = 0; c < 3; ++c) {
               if (coords[c].type != AGX_INDEX_NORMAL)
                  continue;
               for (unsigned s = 1; s < 6; ++s) {
                  agx_index other = (s == 1 && pub_level_word)
                     ? level
                     : (s == 5 && sample->shadow) ? ref : sample->src[s];
                  if (other.type == AGX_INDEX_NORMAL &&
                      other.value == coords[c].value)
                     aliases = true;
               }
            }
            if (aliases)
               continue;
            c0.kill = c0.cache = c0.discard = false;
            c1.kill = c1.cache = c1.discard = false;
            c2.kill = c2.cache = c2.discard = false;
            ref.kill = ref.cache = ref.discard = false;
            level.kill = level.cache = level.discard = false;
            agx_builder b = agx_init_builder(ctx, agx_before_instr(sample));
            agx_instr *split = agx_alloc_instr(&b, sample->op, 1, 8);
            memcpy(&split->op, &sample->op,
                   sizeof(*sample) - offsetof(agx_instr, op));
            split->nr_srcs = 8;
            split->dest[0] = sample->dest[0];
            memcpy(split->src, sample->src, 6 * sizeof(agx_index));
            split->src[0] = c0;
            split->src[6] = c1;
            split->src[7] = c2;
            if (sample->shadow)
               split->src[5] = ref;
            if (pub_level_word) {
               split->src[1] = level;
               split->memory_is_packed = true;
            }
            split->agx3_split_coords = true;
            agx_builder_insert(&b.cursor, split);
            agx_remove_instruction(sample);
            agx_remove_instruction(pub);
            res_pub[id] = NULL;
            progress = true;
         }
      }
   }
   free(res_uses);
   free(res_rem);
   free(res_pub);
   free(res_pub_block);
   return progress;
}

bool
agx3_cleanup_single_use_texture_publications(agx_context *ctx)
{
   if (!agx3_supports_level_word(&ctx->key->dev))
      return false;
   return cleanup_single_use_texture_publications(ctx, true);
}

bool
agx3_fuse_fma_texture_publications_ex(agx_context *ctx, bool *liveness_valid)
{
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   if ((enc != AGX_ISA_ENCODING_AGX3B &&
        !(enc == AGX_ISA_ENCODING_AGX3C && !agx_is_agx3d(&ctx->key->dev))) ||
       (ctx->stage != MESA_SHADER_FRAGMENT &&
        ctx->stage != MESA_SHADER_COMPUTE) ||
       ctx->is_preamble || !ctx->alloc ||
       (ctx->stage == MESA_SHADER_FRAGMENT &&
        ctx->key->fs.ignore_tib_dependencies))
      return false;
   bool has_pub = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
          !I->agx3_tex_coords_staged &&
          (I->nr_srcs == 3 || agx_is_reg_layer_array_publication(I))) {
         has_pub = true;
         break;
      }
   }
   if (!has_pub)
      return false;
   agx_instr *stack_defs[1024];
   agx_block *stack_def_block[1024];
   unsigned stack_uses[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   agx_block **def_block = ctx->alloc <= ARRAY_SIZE(stack_def_block)
                              ? stack_def_block
                              : calloc(ctx->alloc, sizeof(*def_block));
   unsigned *uses = ctx->alloc <= ARRAY_SIZE(stack_uses)
                       ? stack_uses
                       : calloc(ctx->alloc, sizeof(*uses));
   if (!defs || !def_block || !uses) {
      if (uses != stack_uses)
         free(uses);
      if (def_block != stack_def_block)
         free(def_block);
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (def_block == stack_def_block)
      memset(stack_def_block, 0, ctx->alloc * sizeof(*def_block));
   if (uses == stack_uses)
      memset(stack_uses, 0, ctx->alloc * sizeof(*uses));
   bool immutable = true;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         immutable &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                      I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
         agx_foreach_ssa_src(I, i)
            uses[I->src[i].value]++;
         agx_foreach_ssa_dest(I, i) {
            defs[I->dest[i].value] = I;
            def_block[I->dest[i].value] = block;
         }
      }
   }
   bool measured = false;
   bool progress = false;
   unsigned demand = 0;
   struct agx_demand_info demand_info;
   agx_foreach_block(ctx, pub_block) {
      agx_foreach_instr_in_block_safe(pub_block, publication) {
      if (publication->op != AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 ||
          publication->agx3_tex_coords_staged ||
          (publication->nr_srcs != 3 &&
           !agx_is_reg_layer_array_publication(publication)))
         continue;
      /* A level word is no float result a producer could stage. */
      const bool xy_only = agx_is_null(publication->src[2]) ||
                           agx3b_has_level_word(publication);
      const unsigned ncomps = xy_only ? 2 : 3;
      agx_instr *producer[3] = {NULL, NULL, NULL};
      unsigned eligible_mask = 0;
      for (unsigned c = 0; c < ncomps; ++c) {
         const agx_index src = publication->src[c];
         if (src.type != AGX_INDEX_NORMAL || src.size != AGX_SIZE_32 ||
             agx_channels(src) != 1 || src.abs || src.neg || src.memory ||
             uses[src.value] != 1 || def_block[src.value] != pub_block)
            continue;
         agx_instr *P = defs[src.value];
         if (!P)
            continue;
         const bool fma_ok = fma_staging_producer(P, enc, immutable);
         const bool fsel_ok =
            !fma_ok && fcmpsel_staging_producer(ctx, P, immutable);
         uint8_t probe_bytes[16], probe_len = 0;
         const uint16_t probe_wait =
            enc == AGX_ISA_ENCODING_AGX3B
               ? ((P->op == AGX_OPCODE_FCMPSEL || P->op == AGX_OPCODE_ICMPSEL)
                     ? 0x20u
                     : 0x3fu)
               : 0xffu;
         const bool alu_ok =
            !fma_ok && !fsel_ok &&
            (enc == AGX_ISA_ENCODING_AGX3B || enc == AGX_ISA_ENCODING_AGX3C) &&
            agx3_encode_inline_stage_alu(ctx, P, true, immutable, 0, 2,
                                         probe_wait, probe_bytes, &probe_len);
         if (!fma_ok && !fsel_ok && !alu_ok)
            continue;
         bool dup = false;
         for (unsigned p = 0; p < c; ++p)
            dup |= producer[p] == P;
         if (dup)
            continue;
         producer[c] = P;
         eligible_mask |= BITFIELD_BIT(c);
      }
      if (!eligible_mask)
         continue;

      /* Walk pub_block up to publication. Any producer before a barrier or
       * control-flow/coverage boundary cannot move past it; clear those bits
       * while keeping later producers in the same block eligible. */
      unsigned seen_mask = 0;
      bool crosses_staging = false;
      agx_foreach_instr_in_block(pub_block, I) {
         if (I == publication)
            break;
         bool matched = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if ((eligible_mask & BITFIELD_BIT(c)) && I == producer[c]) {
               seen_mask |= BITFIELD_BIT(c);
               matched = true;
               break;
            }
         }
         if (matched)
            continue;
         if (seen_mask &&
             (I->op == AGX_OPCODE_BEGIN_CF ||
              agx_opcodes_info[I->op].schedule_class ==
                 AGX_SCHEDULE_CLASS_INVALID ||
              agx_opcodes_info[I->op].schedule_class ==
                 AGX_SCHEDULE_CLASS_BARRIER ||
              (agx_opcodes_info[I->op].schedule_class ==
                  AGX_SCHEDULE_CLASS_COVERAGE &&
               (!I->nr_dests || !agx_opcodes_info[I->op].can_reorder)))) {
            eligible_mask &= ~seen_mask;
            seen_mask = 0;
         } else if (seen_mask == eligible_mask && staging_without_resource(I)) {
            crosses_staging = true;
         }
      }
      eligible_mask &= seen_mask;
      if (!eligible_mask)
         continue;

      /* Record original block positions of the remaining eligible producers
       * so rollback restores exact instruction order even for adjacent ops. */
      agx_instr *orig_order[3] = {NULL, NULL, NULL};
      struct list_head *orig_prev[3] = {NULL, NULL, NULL};
      unsigned nfused = 0;
      agx_foreach_instr_in_block(pub_block, I) {
         if (I == publication)
            break;
         for (unsigned c = 0; c < ncomps; ++c) {
            if ((eligible_mask & BITFIELD_BIT(c)) && I == producer[c]) {
               orig_order[nfused] = I;
               orig_prev[nfused] = I->link.prev;
               nfused++;
               break;
            }
         }
      }
      if (!nfused)
         continue;

      if (!measured) {
         if (!liveness_valid || !*liveness_valid) {
            agx_compute_liveness(ctx);
            if (liveness_valid)
               *liveness_valid = true;
         }
         agx_demand_info_init(&demand_info, ctx, false);
         agx_foreach_block(ctx, block) {
            demand = MAX2(demand, agx_calc_block_register_demand(ctx, block,
                                                                 &demand_info));
         }
         measured = true;
      }

      const bool all_fused = eligible_mask == BITFIELD_MASK(ncomps);
      const bool can_hoist = all_fused && ncomps == 2 && !crosses_staging &&
                             !agx_is_reg_layer_array_publication(publication) &&
                             publication->src[2].type != AGX_INDEX_NORMAL;
      struct list_head *publication_prev = publication->link.prev;
      struct list_head *publication_next = publication->link.next;
      struct list_head *hoist_anchor =
         can_hoist ? orig_order[1]->link.next : publication_next;
      if (hoist_anchor == &publication->link)
         hoist_anchor = publication_next;

      agx_index dest[3];
      agx_index src[3];
      for (unsigned c = 0; c < ncomps; ++c) {
         src[c] = publication->src[c];
         if (eligible_mask & BITFIELD_BIT(c))
            dest[c] = producer[c]->dest[0];
      }

      /* Hoisting the publication to its producers is only valid when all
       * components are fused (no unfused register defined in between) and no
       * unstaged texture/image op intervenes. Otherwise sink fused producers
       * directly before publication.
       *
       * Either way the block still reads the same values from outside, and the
       * fused results had no other use, so its live-in and live-out sets stay
       * put. Only this block's kill flags and demand can change, and every
       * other block already fits in the original demand. */
      for (unsigned late = can_hoist ? 0 : 1; late < 2; ++late) {
         struct list_head *anchor = late ? publication_next : hoist_anchor;
         list_del(&publication->link);
         bool started = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            list_del(&producer[c]->link);
            list_addtail(&producer[c]->link, anchor);
            producer[c]->dest[0] = agx_null();
            producer[c]->dest[0].size = AGX_SIZE_32;
            publication->src[c] = agx_null();
            producer[c]->agx3_tex_coord_stage = true;
            producer[c]->agx3_tex_coord_component = c;
            if (!started) {
               producer[c]->agx3_tex_coord_start = true;
               started = true;
            }
         }
         list_addtail(&publication->link, anchor);
         publication->agx3_tex_coords_staged = true;
         agx_update_block_kills(ctx, pub_block);
         if (agx_calc_block_register_demand(ctx, pub_block, &demand_info) <=
                demand &&
             texture_publications_fit(ctx)) {
            progress = true;
            break;
         }
         publication->agx3_tex_coords_staged = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            producer[c]->dest[0] = dest[c];
            publication->src[c] = src[c];
            producer[c]->agx3_tex_coord_stage = false;
            producer[c]->agx3_tex_coord_start = false;
            producer[c]->agx3_tex_coord_component = 0;
         }
         list_del(&publication->link);
         for (unsigned i = 0; i < nfused; ++i)
            list_del(&orig_order[i]->link);
         for (unsigned i = 0; i < nfused; ++i)
            list_add(&orig_order[i]->link, orig_prev[i]);
         list_add(&publication->link, publication_prev);
         agx_update_block_kills(ctx, pub_block);
      }
      }
   }
   if (cleanup_single_use_texture_publications(ctx, false)) {
      progress = true;
      if (liveness_valid)
         *liveness_valid = false;
   }

   if (measured)
      agx_demand_info_fini(&demand_info);
   if (uses != stack_uses)
      free(uses);
   if (def_block != stack_def_block)
      free(def_block);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

bool
agx3_fuse_fma_texture_publications(agx_context *ctx)
{
   return agx3_fuse_fma_texture_publications_ex(ctx, NULL);
}

static bool
split_dead_after_mov_rewrite(const agx_instr *S, agx_instr *const *producer,
                             agx_block *const *def_block, agx_block *s_block,
                             unsigned ncomps, unsigned mask,
                             const unsigned *uses)
{
   if (!S || S->op != AGX_OPCODE_SPLIT || S->nr_srcs != 1 ||
       S->src[0].type != AGX_INDEX_NORMAL || S->src[0].memory ||
       S->src[0].size != AGX_SIZE_32 || agx_channels(S->src[0]) != 1 ||
       S->nr_dests != 2)
      return false;

   bool used_by_mov = false;
   for (unsigned d = 0; d < 2; ++d) {
      if (agx_is_null(S->dest[d]))
         continue;
      if (S->dest[d].type != AGX_INDEX_NORMAL || S->dest[d].memory ||
          S->dest[d].size != AGX_SIZE_16 || agx_channels(S->dest[d]) != 1)
         return false;
      const unsigned v = S->dest[d].value;
      if (uses[v] == 0)
         continue;
      if (uses[v] != 1)
         return false;
      bool matched = false;
      for (unsigned c = 0; c < ncomps; ++c) {
         if (!(mask & BITFIELD_BIT(c)))
            continue;
         const agx_instr *P = producer[c];
         if (P && P->op == AGX_OPCODE_MOV && P->nr_srcs == 1 &&
             P->src[0].type == AGX_INDEX_NORMAL && P->src[0].value == v &&
             def_block[P->dest[0].value] == s_block) {
            matched = true;
            used_by_mov = true;
            break;
         }
      }
      if (!matched)
         return false;
   }
   return used_by_mov;
}

static bool
instr_reads_ssa(const agx_instr *I, unsigned ssa)
{
   agx_foreach_ssa_src(I, s) {
      if (I->src[s].value == ssa)
         return true;
   }
   return false;
}

static bool
inline_staging_barrier(const agx_instr *I, bool allow_cf_end)
{
   if (allow_cf_end && instr_after_logical_end(I))
      return false;
   return I->op == AGX_OPCODE_BEGIN_CF ||
          agx_opcodes_info[I->op].schedule_class ==
             AGX_SCHEDULE_CLASS_INVALID ||
          agx_opcodes_info[I->op].schedule_class ==
             AGX_SCHEDULE_CLASS_BARRIER ||
          (agx_opcodes_info[I->op].schedule_class ==
              AGX_SCHEDULE_CLASS_COVERAGE &&
           (!I->nr_dests || !agx_opcodes_info[I->op].can_reorder));
}

static bool
inline_staging_consumer(const agx_context *ctx, const agx_instr *I)
{
   if (I->agx3_inline_stage || I->agx3_tex_coords_staged)
      return false;

   if (I->op == AGX_OPCODE_IMAGE_WRITE) {
      const bool g18g = agx_is_agx3d(&ctx->key->dev);
      const bool g18g_fmt =
         !g18g || I->format == AGX_FORMAT_I32 || I->format == AGX_FORMAT_I8 ||
         I->format == AGX_FORMAT_U8NORM;
      const bool heap_ok =
         I->src[3].type == AGX_INDEX_UNIFORM ||
         (g18g && I->src[3].type == AGX_INDEX_IMMEDIATE && I->src[3].value == 0);
      return ctx->stage == MESA_SHADER_COMPUTE &&
             (I->agx3_split_write_data || I->agx3_split_write_coords) &&
             I->nr_srcs == AGX3_SPLIT_WRITE_SRCS &&
             heap_ok && g18g_fmt &&
             (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
              I->dim == AGX_DIM_3D);
   }

   if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
      const bool g18g = agx_is_agx3d(&ctx->key->dev);
      if (g18g && I->dim == AGX_DIM_2D_ARRAY &&
          ((I->offset && !I->offset_xyz) ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN))
         return false;
      return I->agx3_split_coords && !agx_texture_resource(I) &&
             !I->query_lod && !I->sparse && I->nr_srcs == 8 &&
             (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
              I->dim == AGX_DIM_3D);
   }

   if (I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD) {
      if (!I->agx3_split_coords || agx_texture_resource(I) ||
          I->offset || I->shadow || I->query_lod || I->sparse ||
          I->gather != AGX_GATHER_NONE || I->nr_srcs != 8 || I->nr_dests != 1)
         return false;
      if (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_2D_ARRAY &&
          I->dim != AGX_DIM_3D)
         return false;
      if (I->lod_mode != AGX_LOD_MODE_AUTO_LOD &&
          I->lod_mode != AGX_LOD_MODE_LOD_MIN)
         return false;
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
          I->src[1].type != AGX_INDEX_IMMEDIATE)
         return false;
      return true;
   }

   if (I->op == AGX_OPCODE_ST_VARY) {
      return ctx->stage == MESA_SHADER_VERTEX && I->nr_srcs == 2 &&
             I->nr_dests == 0;
   }

   return false;
}

/* Fuse single-use ALU producers directly into the staging bank of split
 * IMAGE_WRITE data/coords, non-published split TEXTURE_SAMPLE/TEXTURE_LOAD/
 * IMAGE_LOAD coordinates, and vertex ST_VARY outputs. Each fused producer
 * targets the consumer's staging bank and slot directly, eliminating both
 * the intermediate GPR and the staging COPY without allocating an extra
 * publication resource or scoreboard slot. */
bool
agx3_fuse_inline_staging_ex(agx_context *ctx, bool *liveness_valid)
{
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   if ((enc != AGX_ISA_ENCODING_AGX3B && enc != AGX_ISA_ENCODING_AGX3C) ||
       (ctx->stage != MESA_SHADER_FRAGMENT &&
        ctx->stage != MESA_SHADER_COMPUTE &&
        ctx->stage != MESA_SHADER_VERTEX) ||
       ctx->is_preamble || !ctx->alloc ||
       (ctx->stage == MESA_SHADER_FRAGMENT &&
        ctx->key->fs.ignore_tib_dependencies))
      return false;

   bool has_consumer = false;
   agx_foreach_instr_global(ctx, I) {
      if (inline_staging_consumer(ctx, I)) {
         has_consumer = true;
         break;
      }
   }
   if (!has_consumer)
      return false;

   agx_instr *stack_defs[1024];
   agx_block *stack_def_block[1024];
   unsigned stack_uses[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   agx_block **def_block = ctx->alloc <= ARRAY_SIZE(stack_def_block)
                              ? stack_def_block
                              : calloc(ctx->alloc, sizeof(*def_block));
   unsigned *uses = ctx->alloc <= ARRAY_SIZE(stack_uses)
                       ? stack_uses
                       : calloc(ctx->alloc, sizeof(*uses));
   if (!defs || !def_block || !uses) {
      if (uses != stack_uses)
         free(uses);
      if (def_block != stack_def_block)
         free(def_block);
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (def_block == stack_def_block)
      memset(stack_def_block, 0, ctx->alloc * sizeof(*def_block));
   if (uses == stack_uses)
      memset(stack_uses, 0, ctx->alloc * sizeof(*uses));

   bool immutable = true;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         immutable &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                      I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
         agx_foreach_ssa_src(I, i)
            uses[I->src[i].value]++;
         agx_foreach_ssa_dest(I, i) {
            defs[I->dest[i].value] = I;
            def_block[I->dest[i].value] = block;
         }
      }
   }

   bool measured = false;
   bool progress = false;
   unsigned demand = 0;
   struct agx_demand_info demand_info;

   agx_foreach_block(ctx, consumer_block) {
      agx_block *single_pred =
         agx_num_predecessors(consumer_block) == 1
            ? *util_dynarray_element(&consumer_block->predecessors,
                                     agx_block *, 0)
            : NULL;
      agx_foreach_instr_in_block_safe(consumer_block, consumer) {
         if (!inline_staging_consumer(ctx, consumer))
            continue;

         const bool is_write = consumer->op == AGX_OPCODE_IMAGE_WRITE;
         const bool is_vary = consumer->op == AGX_OPCODE_ST_VARY;
         const bool is_sample_shadow =
            consumer->op == AGX_OPCODE_TEXTURE_SAMPLE && consumer->shadow &&
            consumer->dim != AGX_DIM_3D &&
            (!consumer->offset || consumer->offset_xyz > 0);
         const bool g18g_one = is_write && agx_is_agx3d(&ctx->key->dev) &&
                               consumer->format == AGX_FORMAT_I32 &&
                               consumer->dim == AGX_DIM_2D;
         const unsigned data_ncomps =
            is_vary ? 1u
            : is_write
               ? (consumer->agx3_split_write_data ? (g18g_one ? 1u : 4u) : 0u)
               : (consumer->dim == AGX_DIM_3D ? 3u : 2u);
         const unsigned coord_ncomps =
            is_write && consumer->agx3_split_write_coords
               ? (consumer->dim == AGX_DIM_3D ? 3u : 2u)
               : 0u;
         const unsigned ncomps =
            is_write ? (coord_ncomps ? 4u + coord_ncomps : data_ncomps)
                     : (is_sample_shadow ? 4u : data_ncomps);
         const bool can_sink_pred =
            is_write && single_pred && single_pred != consumer_block &&
            !consumer_block->loop_header &&
            single_pred->index < consumer_block->index;

         agx_instr *producer[7] = {NULL};
         unsigned src_slot[7] = {0};
         unsigned eligible_mask = 0;
         unsigned pred_mask = 0;
         unsigned same_mask = 0;

         for (unsigned c = 0; c < ncomps; ++c) {
            if (is_write && c < 4 && c >= data_ncomps)
               continue;
            if (is_sample_shadow && c == 2)
               continue;
            const unsigned s =
               is_vary  ? 1u
               : is_write ? (c < 4 ? agx3_image_write_data_src(consumer, c)
                                   : agx3_image_write_coord_src(consumer, c - 4))
               : (is_sample_shadow && c == 3) ? 5u
                                              : (c ? c + 5 : 0);
            src_slot[c] = s;
            const agx_index src = consumer->src[s];
            if (src.type != AGX_INDEX_NORMAL || src.size != AGX_SIZE_32 ||
                agx_channels(src) != 1 || src.abs || src.neg || src.memory ||
                uses[src.value] != 1)
               continue;
            agx_instr *P = defs[src.value];
            agx_block *pblk = def_block[src.value];
            if (!P)
               continue;
            const bool fma_ok =
               (P->op == AGX_OPCODE_FADD || P->op == AGX_OPCODE_FMUL ||
                P->op == AGX_OPCODE_FFMA) &&
               fma_staging_producer(P, enc, immutable);
            const bool fsel_ok =
               !fma_ok && fcmpsel_staging_producer(ctx, P, immutable);
            uint8_t probe_bytes[16], probe_len = 0;
            const uint16_t probe_wait =
               enc == AGX_ISA_ENCODING_AGX3B
                  ? ((P->op == AGX_OPCODE_FCMPSEL || P->op == AGX_OPCODE_ICMPSEL)
                        ? 0x20u
                        : 0x3fu)
                  : 0xffu;
            const bool alu_ok =
               !fma_ok && !fsel_ok &&
               (enc == AGX_ISA_ENCODING_AGX3B ||
                enc == AGX_ISA_ENCODING_AGX3C) &&
               agx3_encode_inline_stage_alu(ctx, P, true, immutable, 0, 2,
                                            probe_wait, probe_bytes,
                                            &probe_len);
            if (!fma_ok && !fsel_ok && !alu_ok)
               continue;
            if (pblk != consumer_block && !(can_sink_pred && pblk == single_pred))
               continue;
            bool dup = false;
            for (unsigned p = 0; p < c; ++p)
               dup |= producer[p] == P;
            if (dup)
               continue;
            producer[c] = P;
            eligible_mask |= BITFIELD_BIT(c);
            if (pblk == consumer_block)
               same_mask |= BITFIELD_BIT(c);
            else
               pred_mask |= BITFIELD_BIT(c);
         }
         if (!eligible_mask)
            continue;

         /* Check predecessor block for barriers between pred producers and
          * the branch into consumer_block, and never sink a producer past a
          * live SPLIT of one of its sources (which would un-kill the split's
          * source and force RA parallel copies). */
         for (unsigned iter = 0; iter < ncomps; ++iter) {
            const unsigned prev_same = same_mask;
            const unsigned prev_pred = pred_mask;
            if (pred_mask) {
               unsigned seen = 0;
               agx_foreach_instr_in_block(single_pred, I) {
                  bool matched = false;
                  for (unsigned c = 0; c < ncomps; ++c) {
                     if ((pred_mask & BITFIELD_BIT(c)) && I == producer[c]) {
                        seen |= BITFIELD_BIT(c);
                        matched = true;
                        break;
                     }
                  }
                  if (matched)
                     continue;
                  if (seen && inline_staging_barrier(I, true)) {
                     pred_mask &= ~seen;
                     seen = 0;
                  } else if (seen && I->op == AGX_OPCODE_SPLIT &&
                             I->nr_srcs >= 1 &&
                             I->src[0].type == AGX_INDEX_NORMAL &&
                             !split_dead_after_mov_rewrite(
                                I, producer, def_block, single_pred, ncomps,
                                same_mask | pred_mask, uses)) {
                     for (unsigned c = 0; c < ncomps; ++c) {
                        if ((seen & BITFIELD_BIT(c)) &&
                            instr_reads_ssa(producer[c], I->src[0].value)) {
                           pred_mask &= ~BITFIELD_BIT(c);
                           seen &= ~BITFIELD_BIT(c);
                        }
                     }
                  }
               }
               pred_mask &= seen;
            }

            /* Walk consumer_block up to consumer. Any barrier clears all
             * producers seen before it (including cross-block pred
             * producers). */
            unsigned seen_same = 0;
            agx_foreach_instr_in_block(consumer_block, I) {
               if (I == consumer)
                  break;
               bool matched = false;
               for (unsigned c = 0; c < ncomps; ++c) {
                  if ((same_mask & BITFIELD_BIT(c)) && I == producer[c]) {
                     seen_same |= BITFIELD_BIT(c);
                     matched = true;
                     break;
                  }
               }
               if (matched)
                  continue;
               if (inline_staging_barrier(I, false)) {
                  pred_mask = 0;
                  same_mask &= ~seen_same;
                  seen_same = 0;
               } else if (I->op == AGX_OPCODE_SPLIT && I->nr_srcs >= 1 &&
                          I->src[0].type == AGX_INDEX_NORMAL &&
                          !split_dead_after_mov_rewrite(
                             I, producer, def_block, consumer_block, ncomps,
                             same_mask | pred_mask, uses)) {
                  for (unsigned c = 0; c < ncomps; ++c) {
                     if (((seen_same | pred_mask) & BITFIELD_BIT(c)) &&
                         instr_reads_ssa(producer[c], I->src[0].value)) {
                        same_mask &= ~BITFIELD_BIT(c);
                        pred_mask &= ~BITFIELD_BIT(c);
                        seen_same &= ~BITFIELD_BIT(c);
                     }
                  }
               }
            }
            same_mask &= seen_same;
            if (same_mask == prev_same && pred_mask == prev_pred)
               break;
         }
         eligible_mask = same_mask | pred_mask;
         if (!eligible_mask)
            continue;

         if (!measured) {
            if (!liveness_valid || !*liveness_valid) {
               agx_compute_liveness(ctx);
               if (liveness_valid)
                  *liveness_valid = true;
            }
            agx_demand_info_init(&demand_info, ctx, false);
            agx_foreach_block(ctx, block) {
               demand = MAX2(demand,
                             agx_calc_block_register_demand(ctx, block,
                                                            &demand_info));
            }
            measured = true;
         }

         /* Pinning a 4-source ICMPSEL with agx3_tex_coord_stage before
          * agx_pressure_schedule and agx_spill disables rematerialization
          * (can_repeat_alu) and prevents scheduling around up to 4 live
          * inputs, which can trigger extra spills in high-pressure shaders
          * (> 136h peak demand). Keep ICMPSEL inline staging to shaders
          * within the 136h non-spilling ceiling. */
         if (demand > 136) {
            for (unsigned c = 0; c < ncomps; ++c) {
               if ((eligible_mask & BITFIELD_BIT(c)) &&
                   producer[c]->op == AGX_OPCODE_ICMPSEL) {
                  same_mask &= ~BITFIELD_BIT(c);
                  pred_mask &= ~BITFIELD_BIT(c);
               }
            }
            eligible_mask = same_mask | pred_mask;
            if (!eligible_mask)
               continue;
         }

         const unsigned orig_consumer_demand =
            agx_calc_block_register_demand(ctx, consumer_block, &demand_info);
         const unsigned orig_pred_demand =
            pred_mask ? agx_calc_block_register_demand(ctx, single_pred,
                                                       &demand_info)
                      : 0;
         const unsigned consumer_cap =
            demand <= 72 ? demand : orig_consumer_demand;
         const unsigned pred_cap = demand <= 72 ? demand : orig_pred_demand;

         /* In high-pressure blocks (above the 104h max-occupancy floor),
          * sinking a producer across intervening instructions when it kills
          * two or more distinct SSA sources locally raises register live width
          * even if the block's peak elsewhere is higher, which can trigger
          * spills in RA. Drop such non-adjacent producers. */
         if (orig_consumer_demand > 104 && same_mask) {
            bool non_fused_after = false;
            for (struct list_head *cur = consumer->link.prev;
                 cur != &consumer_block->instructions; cur = cur->prev) {
               agx_instr *I = list_entry(cur, agx_instr, link);
               int matched_c = -1;
               for (unsigned c = 0; c < ncomps; ++c) {
                  if ((same_mask & BITFIELD_BIT(c)) && I == producer[c]) {
                     matched_c = (int)c;
                     break;
                  }
               }
               if (matched_c < 0) {
                  non_fused_after = true;
                  continue;
               }
               if (!non_fused_after)
                  continue;
               unsigned killed_ssa = 0;
               agx_foreach_ssa_src(I, s) {
                  if (!I->src[s].kill)
                     continue;
                  bool dup = false;
                  for (unsigned t = 0; t < s; ++t) {
                     dup |= I->src[t].type == AGX_INDEX_NORMAL &&
                            I->src[t].value == I->src[s].value;
                  }
                  if (!dup)
                     killed_ssa++;
               }
               if (killed_ssa > 1) {
                  same_mask &= ~BITFIELD_BIT(matched_c);
                  non_fused_after = true;
               }
            }
            eligible_mask = same_mask | pred_mask;
            if (!eligible_mask)
               continue;
         }

         /* Identify 32->2x16 SPLITs that become completely dead when their
          * 16->32 zero-extend MOV consumer(s) are rewritten to direct 32-bit
          * BFEIL inline stages, avoiding RA split-copy penalties. */
         agx_instr *mov_split[7] = {NULL};
         unsigned mov_split_half[7] = {0};
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            agx_instr *P = producer[c];
            if (P->op != AGX_OPCODE_MOV || P->nr_srcs != 1 ||
                P->src[0].type != AGX_INDEX_NORMAL ||
                P->src[0].size != AGX_SIZE_16)
               continue;
            agx_instr *S = defs[P->src[0].value];
            agx_block *sblk = def_block[P->src[0].value];
            if (!split_dead_after_mov_rewrite(S, producer, def_block, sblk,
                                              ncomps, eligible_mask, uses))
               continue;
            for (unsigned d = 0; d < 2; ++d) {
               if (!agx_is_null(S->dest[d]) &&
                   S->dest[d].value == P->src[0].value) {
                  mov_split[c] = S;
                  mov_split_half[c] = d;
                  break;
               }
            }
         }

         /* Record original positions in block order (producers and dead
          * splits) for exact rollback. */
         agx_instr *orig_order[14] = {NULL};
         struct list_head *orig_prev[14] = {NULL};
         bool orig_is_split[14] = {false};
         unsigned norig = 0;
         unsigned nfused = 0;
         if (pred_mask) {
            agx_foreach_instr_in_block(single_pred, I) {
               bool matched = false;
               for (unsigned c = 0; c < ncomps; ++c) {
                  if ((pred_mask & BITFIELD_BIT(c)) && I == producer[c]) {
                     orig_order[norig] = I;
                     orig_prev[norig] = I->link.prev;
                     orig_is_split[norig] = false;
                     norig++;
                     nfused++;
                     matched = true;
                     break;
                  }
               }
               if (!matched) {
                  for (unsigned c = 0; c < ncomps; ++c) {
                     if (mov_split[c] == I) {
                        orig_order[norig] = I;
                        orig_prev[norig] = I->link.prev;
                        orig_is_split[norig] = true;
                        norig++;
                        break;
                     }
                  }
               }
            }
         }
         if (same_mask) {
            agx_foreach_instr_in_block(consumer_block, I) {
               if (I == consumer)
                  break;
               bool matched = false;
               for (unsigned c = 0; c < ncomps; ++c) {
                  if ((same_mask & BITFIELD_BIT(c)) && I == producer[c]) {
                     orig_order[norig] = I;
                     orig_prev[norig] = I->link.prev;
                     orig_is_split[norig] = false;
                     norig++;
                     nfused++;
                     matched = true;
                     break;
                  }
               }
               if (!matched) {
                  for (unsigned c = 0; c < ncomps; ++c) {
                     if (mov_split[c] == I) {
                        orig_order[norig] = I;
                        orig_prev[norig] = I->link.prev;
                        orig_is_split[norig] = true;
                        norig++;
                        break;
                     }
                  }
               }
            }
         }
         if (!nfused)
            continue;

         for (unsigned i = 0; i < norig; ++i) {
            if (orig_is_split[i])
               list_del(&orig_order[i]->link);
         }

         agx_index saved_dest[7];
         agx_index saved_src[7];
         agx_instr *rewritten[7] = {NULL};
         bool started = false;
         agx_builder rb = agx_init_builder(ctx, agx_before_instr(consumer));
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            saved_src[c] = consumer->src[src_slot[c]];
            agx_instr *P = producer[c];
            saved_dest[c] = P->dest[0];
            list_del(&P->link);
            agx_instr *emitted = P;
            if (mov_split[c]) {
               agx_index v = mov_split[c]->src[0];
               v.kill = v.cache = v.discard = false;
               const unsigned hi = mov_split_half[c];
               agx_instr *R = agx_bfeil_to(&rb, agx_null(), agx_zero(), v,
                                           agx_immediate(hi ? 16 : 0),
                                           hi ? 0 : 16);
               R->dest[0].size = AGX_SIZE_32;
               rewritten[c] = R;
               emitted = R;
            } else {
               list_addtail(&P->link, &consumer->link);
               P->dest[0] = agx_null();
               P->dest[0].size = AGX_SIZE_32;
            }
            consumer->src[src_slot[c]] = agx_null();
            emitted->agx3_tex_coord_stage = true;
            emitted->agx3_inline_stage = true;
            emitted->agx3_tex_coord_component = c;
            if (!started) {
               emitted->agx3_tex_coord_start = true;
               started = true;
            }
         }
         consumer->agx3_inline_stage = true;

         bool fits;
         if (pred_mask) {
            agx_compute_liveness(ctx);
            fits = agx_calc_block_register_demand(ctx, single_pred,
                                                  &demand_info) <= pred_cap &&
                   agx_calc_block_register_demand(ctx, consumer_block,
                                                  &demand_info) <= consumer_cap;
         } else {
            agx_update_block_kills(ctx, consumer_block);
            fits = agx_calc_block_register_demand(ctx, consumer_block,
                                                  &demand_info) <= consumer_cap;
         }

         if (fits) {
            for (unsigned i = 0; i < norig; ++i) {
               if (orig_is_split[i]) {
                  agx_instr *S = orig_order[i];
                  if (uses[S->src[0].value])
                     uses[S->src[0].value]--;
                  ralloc_free(S);
               }
            }
            for (unsigned c = 0; c < ncomps; ++c) {
               if (rewritten[c]) {
                  uses[rewritten[c]->src[1].value]++;
                  if (uses[producer[c]->src[0].value])
                     uses[producer[c]->src[0].value]--;
                  ralloc_free(producer[c]);
               }
            }
            progress = true;
            continue;
         }

         /* Roll back on demand regression. */
         consumer->agx3_inline_stage = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            consumer->src[src_slot[c]] = saved_src[c];
            if (rewritten[c]) {
               agx_remove_instruction(rewritten[c]);
            } else {
               agx_instr *P = producer[c];
               list_del(&P->link);
               P->dest[0] = saved_dest[c];
               P->agx3_tex_coord_stage = false;
               P->agx3_inline_stage = false;
               P->agx3_tex_coord_component = 0;
               P->agx3_tex_coord_start = false;
            }
         }
         for (unsigned i = 0; i < norig; ++i)
            list_add(&orig_order[i]->link, orig_prev[i]);
         if (pred_mask)
            agx_compute_liveness(ctx);
         else
            agx_update_block_kills(ctx, consumer_block);
      }
   }

   if (measured)
      agx_demand_info_fini(&demand_info);
   if (uses != stack_uses)
      free(uses);
   if (def_block != stack_def_block)
      free(def_block);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

bool
agx3_fuse_inline_staging(agx_context *ctx)
{
   return agx3_fuse_inline_staging_ex(ctx, NULL);
}

/* Post-RA, agx_spill may rematerialize a bindless handle load or insert
 * parallel-copy moves between inline-staged ALU coordinate producers and
 * their consuming TEXTURE_LOAD/IMAGE_LOAD. Because inline producers write
 * only to the staging file (no GPRs), sinking them back across disjoint
 * GPR/load/store instructions restores adjacency right before the fetch so
 * the handle load launches earlier and the last inline producer can fold its
 * scoreboard wait without emitting a wait carrier. */
bool
agx3_sink_inline_staging_producers(agx_context *ctx)
{
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   if ((enc != AGX_ISA_ENCODING_AGX3B && enc != AGX_ISA_ENCODING_AGX3C) ||
       ctx->is_preamble)
      return false;

   bool progress = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, C) {
         if (!C->agx3_inline_stage || C->agx3_tex_coord_stage ||
             (C->op != AGX_OPCODE_TEXTURE_LOAD &&
              C->op != AGX_OPCODE_IMAGE_LOAD &&
              C->op != AGX_OPCODE_ST_VARY))
            continue;

         agx_instr *rev[4] = {NULL, NULL, NULL, NULL};
         unsigned n = 0;
         bool found_start = false;
         bool saw_intervening = false;
         bool safe_span = true;
         for (struct list_head *cur = C->link.prev;
              cur != &block->instructions; cur = cur->prev) {
            agx_instr *I = list_entry(cur, agx_instr, link);
            if (I->agx3_inline_stage && I->agx3_tex_coord_stage) {
               if (n >= ARRAY_SIZE(rev)) {
                  safe_span = false;
                  break;
               }
               rev[n++] = I;
               if (I->agx3_tex_coord_start) {
                  found_start = true;
                  break;
               }
            } else if (m5_preserves_staging(I, false)) {
               saw_intervening = true;
            } else {
               safe_span = false;
               break;
            }
         }
         if (!found_start || !safe_span || !saw_intervening || !n)
            continue;

         agx_instr *prods[4];
         for (unsigned i = 0; i < n; ++i)
            prods[i] = rev[n - 1 - i];

         struct list_head *span_before = prods[0]->link.prev;
         bool moved_any = false;
         for (int i = (int)n - 1; i >= 0; --i) {
            agx_instr *P = prods[i];
            if (P->nr_dests != 1 || !agx_is_null(P->dest[0]))
               continue;
            bool mem_src = false;
            agx_foreach_src(P, s)
               mem_src |= P->src[s].memory;
            if (mem_src)
               continue;

            struct list_head *stop = P->link.next;
            bool crossed_non_inline = false;
            while (stop != &C->link) {
               agx_instr *M = list_entry(stop, agx_instr, link);
               if (M->agx3_inline_stage && M->agx3_tex_coord_stage) {
                  stop = stop->next;
                  continue;
               }
               if (!m5_preserves_staging(M, false))
                  break;
               bool clobbers = false;
               agx_foreach_dest(M, d) {
                  agx_foreach_src(P, s) {
                     if (dest_overlaps_register(M, d, P->src[s])) {
                        clobbers = true;
                        break;
                     }
                  }
                  if (clobbers)
                     break;
               }
               if (clobbers)
                  break;
               crossed_non_inline = true;
               stop = stop->next;
            }
            if (crossed_non_inline && stop != P->link.next) {
               if (span_before == &P->link)
                  span_before = P->link.prev;
               list_del(&P->link);
               list_addtail(&P->link, stop);
               moved_any = true;
            }
         }

         if (moved_any) {
            for (unsigned i = 0; i < n; ++i)
               prods[i]->agx3_tex_coord_start = false;
            for (struct list_head *cur = span_before->next; cur != &C->link;
                 cur = cur->next) {
               agx_instr *I = list_entry(cur, agx_instr, link);
               if (I->agx3_inline_stage && I->agx3_tex_coord_stage) {
                  I->agx3_tex_coord_start = true;
                  break;
               }
            }
            progress = true;
         }
      }
   }
   return progress;
}
