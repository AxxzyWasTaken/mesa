/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A render target that does not fit in the tile is an image. Blending loads
 * it as a texture and stores it back, inside a fragment shader interlock
 * (agx_nir_lower_tilebuffer.c), and a LOAD_OP_CLEAR is a draw that stores it
 * the same way. Nothing but the interlock orders the fragments of a pixel, and
 * it does so with pixel class pair 0 (read class 8, write class 4): from the
 * wait that acquires the pair until its release, no later fragment of the
 * pixel gets past its own wait.
 *
 * Compile the epilogs that the driver links to such draws, follow the emitted
 * instructions along every path, and check that
 *  - every access to a spilled target has pair 0 held,
 *  - the pair is kept until both fences after the last store: the texture
 *    fence of the store, and the pixel fence that makes it visible to the next
 *    fragment,
 *  - no class is waited for after it was released, by the program itself or by
 *    the state loader before the program starts,
 *  - the final release, which gives up every class, ends the program,
 *  - at one sample, a depth write is over before any colour class is waited
 *    for, whether or not a target is spilled.
 *
 * An application's own interlock takes the same path through the compiler, and
 * may begin inside control flow.
 *
 * M5 epilogs whose targets all fit in the tile are checked at several samples
 * too: a depth or stencil write must not change the class pairs they name.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx3_pixel_core.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_compiler.h"
#include "aurora/compiler/agx_debug.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_abi.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_linker.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "compiler/nir/nir_builder.h"

#define PAIR0         12u
#define READ_CLASSES  0xa8u /* the read class of each pair */
#define FINAL_RELEASE 0x200u
#define ENTRY_GATE    0x200u

static unsigned failures, checked;

static const struct {
   enum agx_chip chip;
   const char *name;
} chips[] = {
   {AGX_CHIP_G13G, "G13G"}, {AGX_CHIP_G14G, "G14G"}, {AGX_CHIP_G15S, "G15S"},
   {AGX_CHIP_G16G, "G16G"}, {AGX_CHIP_G17P, "G17P"}, {AGX_CHIP_G17G, "G17G"},
   {AGX_CHIP_G18G, "G18G"},
};

/* Eight attachments. */
struct framebuffer {
   const char *name;
   enum pipe_format even, odd;
   bool layered;
};

static const struct framebuffer framebuffers[] = {
   {"RGBA32F", PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
    false},
   {"layered RGBA32F", PIPE_FORMAT_R32G32B32A32_FLOAT,
    PIPE_FORMAT_R32G32B32A32_FLOAT, true},
   {"layered RGBA16F", PIPE_FORMAT_R16G16B16A16_FLOAT,
    PIPE_FORMAT_R16G16B16A16_FLOAT, true},
   {"RGBA8", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM, false},
   {"layered RGBA32F and RGBA8", PIPE_FORMAT_R32G32B32A32_FLOAT,
    PIPE_FORMAT_R8G8B8A8_UNORM, true},
   {"RGBA8 and RGBA16F", PIPE_FORMAT_R8G8B8A8_UNORM,
    PIPE_FORMAT_R16G16B16A16_FLOAT, false},
};

/* A draw to them. */
struct draw {
   const char *name;
   unsigned samples;
   uint8_t written; /* attachments the fragment shader writes */
   uint8_t masked;  /* attachments with an empty write mask */
   bool blend, write_z;
   bool write_s, sample_shading, alpha_to_coverage, partial_mask, g18_only;
};

static const struct draw draws[] = {
   {"clear of target 7", 1, 0x80, 0x00, false, false},
   {"clear of target 7 with depth", 1, 0x80, 0x00, false, true},
   {"blend", 1, 0xff, 0x00, true, false},
   {"blend with depth", 1, 0xff, 0x00, true, true},
   {"opaque", 1, 0xff, 0x00, false, false},
   {"opaque with depth", 1, 0xff, 0x00, false, true},
   {"blend, targets 0..6 masked", 1, 0xff, 0x7f, true, false},
   {"blend of targets 0 and 7", 1, 0x81, 0x00, true, false},
   {"blend of targets 0 and 7 with depth", 1, 0x81, 0x00, true, true},
   {"blend of targets 0 and 1", 1, 0x03, 0x00, true, false},
   {"blend of targets 0 and 1 with depth", 1, 0x03, 0x00, true, true},
   {"opaque of target 1", 1, 0x02, 0x00, false, false},
   {"blend of target 1", 1, 0x02, 0x00, true, false},
   {"opaque of target 2", 1, 0x04, 0x00, false, false},
   {"blend of target 2", 1, 0x04, 0x00, true, false},
   {"opaque of targets 0 and 1", 1, 0x03, 0x00, false, false},
   {"opaque of targets 0..3", 1, 0x0f, 0x00, false, false},
   {"blend of targets 0..3", 1, 0x0f, 0x00, true, false},
   {"blend of target 1, RGB mask", 1, 0x02, 0x00, true, false, .partial_mask = true},
   {"opaque of targets 0 and 1, RGB mask", 1, 0x03, 0x00, false, false, .partial_mask = true},
   {"blend of targets 0 and 1, RGB mask", 1, 0x03, 0x00, true, false, .partial_mask = true},
   {"opaque targets 0 and 1 with alpha-to-coverage", 1, 0x03, 0x00, false, false, .alpha_to_coverage = true},
   {"blend targets 0 and 1 with alpha-to-coverage", 1, 0x03, 0x00, true, false, .alpha_to_coverage = true},
   {"opaque targets 0 and 1 with alpha-to-coverage and depth", 1, 0x03, 0x00, false, true, .alpha_to_coverage = true},
   {"blend targets 0 and 1 with alpha-to-coverage and depth", 1, 0x03, 0x00, true, true, .alpha_to_coverage = true},
   {"blend of target 7", 1, 0x80, 0x00, true, false},
   {"blend of target 7 with depth", 1, 0x80, 0x00, true, true},
   {"blend of targets 1 and 7", 1, 0x82, 0x00, true, false},
   {"blend of targets 2 and 7", 1, 0x84, 0x00, true, false},
   {"opaque targets 0 and 7", 1, 0x81, 0x00, false, false},
   {"opaque targets 0 and 7 with depth", 1, 0x81, 0x00, false, true},
   {"opaque targets 1 and 7", 1, 0x82, 0x00, false, false},
   {"opaque targets 2 and 7", 1, 0x84, 0x00, false, false},
   {"blend of targets 6 and 7", 1, 0xc0, 0x00, true, false},
   {"blend, targets 0..6", 1, 0x7f, 0x00, true, false},
   {"blend of targets 1, 2 and 7", 1, 0x86, 0x00, true, false, .g18_only = true},
   {"opaque targets 0, 1 and 7, RGB mask", 1, 0x83, 0x00, false, false, .partial_mask = true, .g18_only = true},
   {"blend targets 0, 1 and 7, RGB mask", 1, 0x83, 0x00, true, false, .partial_mask = true, .g18_only = true},
   {"opaque targets 0, 1 and 7 with alpha-to-coverage", 1, 0x83, 0x00, false, false, .alpha_to_coverage = true, .g18_only = true},
   {"clear at 2x", 2, 0xff, 0x00, false, false},
   {"blend at 2x", 2, 0xff, 0x00, true, false},
   {"clear of target 7 at 2x", 2, 0x80, 0x00, false, false},
   {"clear of target 7 at 2x with depth", 2, 0x80, 0x00, false, true},
   {"clear at 4x", 4, 0xff, 0x00, false, false},
   {"blend at 4x", 4, 0xff, 0x00, true, false},
   {"blend at 4x with depth", 4, 0xff, 0x00, true, true},
   {"clear of target 7 at 4x", 4, 0x80, 0x00, false, false},
   {"clear of target 7 at 4x with depth", 4, 0x80, 0x00, false, true},
   {"blend of target 7 at 4x with depth", 4, 0x80, 0x00, true, true},
};

/* The limits of hk_tilebuffer_layout(). */
static struct agx_tilebuffer_layout
layout_for(enum agx_chip chip, const enum pipe_format *formats, unsigned count,
           unsigned samples, bool layered)
{
   if (agx_chip_native_agx3(chip)) {
      return agx_build_tilebuffer_layout_with_limits_resident(
         formats, count, samples, layered, 128, 32768, 2048, 0);
   } else if (agx_chip_is_agx3d(chip)) {
      bool raw32 = samples == 1 && !layered;
      for (unsigned rt = 0; rt < count; ++rt)
         raw32 &= formats[rt] == PIPE_FORMAT_R32G32B32A32_FLOAT;
      if (raw32) {
         return agx_build_tilebuffer_layout_resident(
            formats, count, samples, layered, 128, 131072, 1024, 0);
      } else if (agx_g18g_native_mixed_layered_tile_bytes(
                    formats, count, samples, layered, false)) {
         return agx_build_tilebuffer_layout_g18_mixed_layered(formats, count,
                                                              layered);
      }
      return samples > 1 ? agx_build_tilebuffer_layout_resident(
                              formats, count, samples, layered, 48, 98304,
                              2048, 0)
                         : agx_build_tilebuffer_layout_resident(
                              formats, count, samples, layered,
                              layered ? 32 : 64, layered ? 32768 : 65536, 2048,
                              0);
   } else if (agx_chip_g17_m5(chip)) {
      return agx_build_tilebuffer_layout_resident(
         formats, count, samples, layered, 128, 65536, 2048, 0);
   }
   return agx_build_tilebuffer_layout_with_limits_resident(
      formats, count, samples, layered, 0, 0, 0, 0);
}

static unsigned
count_intrinsics(const nir_shader *nir, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static bool
lower_depth_never(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_depth_never_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
   return true;
}

static bool
compile_epilog_held(enum agx_chip chip, const struct draw *d,
                    const struct agx_tilebuffer_layout *tib,
                    uint8_t main_pixel_held, bool already_ran_zs,
                    bool sample_mask_after_force_early,
                    bool defer_api_sample_mask, struct agx_shader_part *part)
{
   const bool agx3 = agx_chip_agx3_path(chip);
   const bool agx3d = agx_chip_is_agx3d(chip);

   struct agx_fs_epilog_key key = {.nr_samples = d->samples};
   agx_fs_epilog_apply_device_policy(chip, &key);
   key.native_spills = agx3 && agx_tilebuffer_spills(tib);
   if (key.native_spills) {
      key.native_spill_generation = agx3d ? 10 : key.native_spill_generation;
      key.emrt_heap_base = 32;
      key.blend_constant_base = 36;
   }
   key.native_imageblock = tib->native_imageblock;
   key.max_sample_size_B = tib->max_sample_size_B;
   key.resident_mask = tib->resident_mask;
   key.max_bytes_per_tile = tib->max_bytes_per_tile;
   key.max_samples_per_tile = tib->max_samples_per_tile;
   key.link.loc_written = d->written;
   key.link.size_32 = 0xff;
   key.link.colour_comps = 0xffffffff;
   key.link.write_z = d->write_z;
   key.link.write_s = d->write_s;
   key.link.sample_shading = d->sample_shading;
   key.link.already_ran_zs = already_ran_zs;
   key.link.sample_mask_after_force_early = sample_mask_after_force_early;
   key.blend.alpha_to_coverage = d->alpha_to_coverage;
   key.defer_api_sample_mask = defer_api_sample_mask;
   key.api_sample_mask = defer_api_sample_mask ? 0x5 : 0xff;
   key.main_pixel_held = main_pixel_held;
   key.g18_native_mixed =
      agx_chip_native_mixed_epilog(chip) &&
      (agx_g18g_native_mixed_layered_mask(tib) != 0 ||
       (agx_tilebuffer_spills(tib) &&
        agx_g18g_native_mixed_resident_epilog_mask(tib) != 0) ||
       ((d->masked || d->partial_mask) &&
        (agx_g18g_word_mrt_mask(tib) != 0 ||
         agx_g18g_raw32_mrt_mask(tib) != 0) &&
        agx_g18g_native_mixed_layered_epilog_mask(tib) != 0));

   const unsigned src =
      d->blend ? PIPE_BLENDFACTOR_CONST_COLOR : PIPE_BLENDFACTOR_ONE;
   const unsigned dst =
      d->blend ? PIPE_BLENDFACTOR_INV_CONST_COLOR : PIPE_BLENDFACTOR_ZERO;
   for (unsigned rt = 0; rt < ARRAY_SIZE(key.rt_formats); ++rt) {
      key.rt_formats[rt] = tib->logical_format[rt];
      key.remap[rt] = rt;
      key.blend.rt[rt].colormask =
         (d->masked & BITFIELD_BIT(rt)) ? 0 : (d->partial_mask ? 0x7 : 0xf);
      key.blend.rt[rt].mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, src, dst, PIPE_BLEND_ADD, src, dst);
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "spilled epilog");
   const bool g17p = agx_chip_native_agx3(chip) ||
                     (agx_chip_g17_m5(chip) &&
                      (key.native_spills || d->sample_shading));
   const bool g18_msaa = agx3d && (d->samples == 2 || d->samples == 4);
   if (g17p)
      agx_nir_fs_epilog_g17p(&b, &key);
   else
      agx_nir_fs_epilog(&b, &key);

   if (g18_msaa && !d->sample_shading) {
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_loop)
            nir_cf_node_as_loop(node)->control = nir_loop_control_unroll;
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_lower_vars_to_ssa);
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_loop_unroll);
         NIR_PASS(progress, b.shader, nir_opt_dead_cf);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);
      NIR_PASS(_, b.shader, agx_nir_hoist_g17p_zs_writes);
   }

   agx_preprocess_nir(b.shader);
   if (g17p && !d->sample_shading &&
       (count_intrinsics(b.shader, nir_intrinsic_store_zs_agx) > 1 ||
        count_intrinsics(b.shader, nir_intrinsic_sample_mask_agx) > 1))
      NIR_PASS(_, b.shader, agx_nir_hoist_g17p_zs_writes);

   if (g18_msaa)
      agx_nir_lower_g18_tile_samples(b.shader, d->samples);
   else if (g17p || (agx_chip_g17_m5(chip) && d->samples > 1))
      agx_nir_lower_g17p_tile_samples(b.shader, d->samples);

   struct agx_shader_key shader_key = {
      .secondary = true,
      .fs.nr_samples = agx3 ? d->samples : 0,
      .fs.generated_blend = g17p,
      .fs.main_pixel_held = agx3 ? key.main_pixel_held : 0,
      .g17p_emrt = g17p && key.native_spills,
      .g18_native_mixed = key.g18_native_mixed,
   };
   agx_device_key_set_target(&shader_key.dev, chip);
   if (agx3) {
      unsigned count = 0;
      for (unsigned rt = 0; rt < ARRAY_SIZE(tib->logical_format); ++rt) {
         if (tib->logical_format[rt] != PIPE_FORMAT_NONE && !tib->spilled[rt]) {
            BITSET_SET(shader_key.g17p_tile_partitions, tib->_offset_B[rt]);
            count++;
         }
      }
      if (count < 2)
         BITSET_ZERO(shader_key.g17p_tile_partitions);
   }

   memset(part, 0, sizeof(*part));
   const bool ok = agx_compile_shader_nir(b.shader, &shader_key, part);
   ralloc_free(b.shader);
   return ok;
}

static bool
compile_epilog(enum agx_chip chip, const struct draw *d,
               const struct agx_tilebuffer_layout *tib,
               struct agx_shader_part *part)
{
   return compile_epilog_held(chip, d, tib, 0, false, false, false, part);
}

/* The program the linker makes of the parts. */
static uint8_t link_code[1 << 16];
static struct agx_va link_va;
static struct agx_bo link_bo;

static struct agx_bo *
link_code_alloc(struct agx_device *dev, size_t size, uint32_t *offset)
{
   if (size > sizeof(link_code))
      return NULL;
   link_va = (struct agx_va){.addr = dev->shader_base,
                             .size_B = sizeof(link_code)};
   link_bo.dev = dev;
   link_bo.size = sizeof(link_code);
   link_bo.va = &link_va;
   link_bo._map = link_code;
   link_bo.refcnt = 10;
   *offset = 0;
   return &link_bo;
}

static bool
link_parts(enum agx_chip chip, struct agx_shader_part *main,
           struct agx_shader_part *epilog, struct agx_linked_shader *linked)
{
   static struct agx_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.chip = chip;
   dev.shader_base = 0x100000000ull;
   dev.code_alloc = link_code_alloc;
   dev.params.num_clusters_total = 1;

   uint8_t blank[4] = {0};
   struct agx_shader_part empty = {.binary = blank};
   empty.info.stage = MESA_SHADER_FRAGMENT;
   empty.info.main_size = sizeof(blank);

   memset(linked, 0, sizeof(*linked));
   return agx_fast_link(linked, &dev, true, main ? main : &empty, NULL, epilog,
                        0, NULL);
}

/* The colour class pairs that the state loader keeps for the linked parts. */
static bool
linked_classes(enum agx_chip chip, struct agx_shader_part *main,
               struct agx_shader_part *epilog, unsigned *classes)
{
   struct agx_linked_shader linked;
   if (!link_parts(chip, main, epilog, &linked))
      return false;
   *classes = linked.g17p_colour_classes;
   return true;
}

enum event {
   EVENT_OTHER,
   EVENT_WAIT,
   EVENT_RELEASE,
   EVENT_READ,
   EVENT_WRITE,
   EVENT_BUFFER,
   EVENT_FENCE,
   EVENT_DEPTH,
   EVENT_TILE_LOAD,
   EVENT_TILE_STORE,
   EVENT_IF,
   EVENT_ELSE,
   EVENT_ENDIF,
   EVENT_BREAK,
   EVENT_LOOP,
   EVENT_OTHER_FLOW,
   EVENT_END,
};

static bool
prefix(const char *s, const char *with)
{
   return !strncmp(s, with, strlen(with));
}

/* Display names may be padded. */
static bool
named(const char *s, const char *name)
{
   const size_t length = strlen(name);
   return prefix(s, name) && (s[length] == '\0' || s[length] == ' ');
}

/* Decode the instruction at `code`. Returns its length, zero if unknown. */
static unsigned
decode(enum agx_isa_encoding enc, bool agx3d, const uint8_t *code, size_t left,
       enum event *event, unsigned *classes)
{
   const char *name = NULL;
   const int length = agx3d ? agx3d_instr_length(code, left, &name)
                      : enc == AGX_ISA_ENCODING_AGX2
                         ? agx2_instr_length(code, left, &name)
                      : enc == AGX_ISA_ENCODING_AGX3B
                         ? agx3b_instr_length(code, left, &name)
                         : agx3c_instr_length(code, left, &name);
   *event = EVENT_OTHER;
   *classes = 0;
   if (length <= 0 || !name)
      return 0;

   if (prefix(name, "pixwait") || prefix(name, "pixrel")) {
      *event = prefix(name, "pixwait") ? EVENT_WAIT : EVENT_RELEASE;
      if (enc == AGX_ISA_ENCODING_AGX2)
         *classes = code[1];
      else if (enc == AGX_ISA_ENCODING_AGX3B)
         *classes = code[3] | (code[4] & 3) << 8;
      else
         *classes = ((code[0] | code[1] << 8) >> 3) & 0x3ff;
   } else if (prefix(name, "smp")) {
      *event = EVENT_READ;
   } else if (prefix(name, "imgw")) {
      *event = EVENT_WRITE;
   } else if (prefix(name, "lddev") || prefix(name, "stdev")) {
      *event = EVENT_BUFFER;
   } else if (strstr(name, "barrier") || prefix(name, "flush_memory")) {
      *event = EVENT_FENCE;
   } else if (prefix(name, "depthf") || prefix(name, "zs_emit")) {
      *event = EVENT_DEPTH;
   } else if (prefix(name, "lldcol") || prefix(name, "ld_tile")) {
      *event = EVENT_TILE_LOAD;
   } else if (prefix(name, "lstcol") || prefix(name, "st_tile")) {
      *event = EVENT_TILE_STORE;
   } else if (named(name, "end") || named(name, "stop")) {
      *event = EVENT_END;
   } else if (named(name, "cndst") || named(name, "if")) {
      *event = EVENT_IF;
   } else if (named(name, "cndef") || named(name, "else")) {
      *event = EVENT_ELSE;
   } else if (named(name, "cndend") || named(name, "pop_exec")) {
      *event = EVENT_ENDIF;
   } else if (named(name, "cndlt") || named(name, "while")) {
      *event = EVENT_BREAK;
   } else if (named(name, "b") || named(name, "jmp_any")) {
      *event = EVENT_LOOP;
   } else if (named(name, "cndcf") || named(name, "cndret")) {
      *event = EVENT_OTHER_FLOW;
   }
   return length;
}

/* The decoder reads the class fields that the encoder writes. */
static void
check_decoder(void)
{
   const unsigned masks[] = {1, 8, 12, 13, 48, 49, 60, 61, 192, 193, 252, 253};
   for (unsigned agx3b = 0; agx3b < 2; ++agx3b) {
      const enum agx_isa_encoding enc =
         agx3b ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C;
      for (unsigned i = 0; i < ARRAY_SIZE(masks); ++i) {
         uint8_t code[AGX3_PIXEL_MAX_LENGTH], length = 0;
         enum event event;
         unsigned classes;
         if (!agx3_pixel_wait(enc, masks[i], 0, code, &length) ||
             decode(enc, false, code, length, &event, &classes) != length ||
             event != EVENT_WAIT || classes != masks[i]) {
            fprintf(stderr, "FAIL decoder: wait for %u\n", masks[i]);
            failures++;
         }
         if (masks[i] == 8 || (masks[i] > 1 && (masks[i] & 1)))
            continue;
         if (!agx3_pixel_release(enc, masks[i], true, 0, code, &length) ||
             decode(enc, false, code, length, &event, &classes) != length ||
             event != EVENT_RELEASE || classes != (masks[i] | FINAL_RELEASE)) {
            fprintf(stderr, "FAIL decoder: release of %u\n", masks[i]);
            failures++;
         }
      }
   }
}

/* What a fragment has done on its path to an instruction. */
struct path {
   unsigned held, released;
   unsigned missing_fences;
   bool stored;
};

/* Paths that meet: only what all of them hold is held. */
static struct path
join(struct path a, struct path b)
{
   return (struct path){
      .held = a.held & b.held,
      .released = a.released | b.released,
      .missing_fences = MAX2(a.missing_fences, b.missing_fences),
      .stored = a.stored || b.stored,
   };
}

struct expect {
   unsigned kept;         /* colour class pairs that the state loader keeps */
   unsigned load_classes; /* classes that every tile load needs */
   unsigned tile_classes; /* classes that every tile store needs */
   bool writes_sample_mask; /* state loader keeps class 1 acquired */
   bool depth_first;      /* writes depth ahead of its colour classes */
   bool application;      /* accesses buffers only inside its interlock */
   bool final_release;    /* needs one even without a tile access */
};

struct order {
   bool ok;
   unsigned reads, writes, buffer, tile_ops, branches, depths;
   unsigned first_wait;
   unsigned class1_waits, class1_releases;
   bool sample_loop;
};

/* Follow a program, or its last part, along every path. An AGX2 epilog may loop
 * over the samples. It is followed in order from there: AGX2 releases nothing
 * before the end, so the first iteration has the fewest classes. */
static struct order
check_order(const char *chip_name, const char *name, enum agx_chip chip,
            const uint8_t *code, size_t size, struct expect expect)
{
   const enum agx_isa_encoding enc = agx_chip_isa_encoding(chip);
   const bool agx2 = enc == AGX_ISA_ENCODING_AGX2;
   struct order o = {0};
   struct path path = {0}, other[8];
   unsigned depth = 0, last_release = 0;
   bool entered = false, ended = false;
   const char *error = NULL;
   size_t at = 0;

   for (unsigned pair = 0; !agx2 && pair < 3; ++pair) {
      if (!(MAX2(expect.kept, 1) & BITFIELD_BIT(pair)))
         path.released |= PAIR0 << (2 * pair);
   }
   if (!agx2 && !expect.writes_sample_mask)
      path.released |= 1;

   checked++;
   while (at < size && !ended && !error) {
      enum event event;
      unsigned classes;
      const unsigned length = decode(enc, agx_chip_is_agx3d(chip), code + at,
                                     size - at, &event, &classes);
      if (!length) {
         error = "unknown instruction";
         break;
      }

      switch (event) {
      case EVENT_WAIT:
         if (!agx2 && classes == ENTRY_GATE) {
            /* The linker drops a later part's gate for this one. */
            if (entered)
               error = "enters the pixel transaction twice";
            else if (depth)
               error = "enters the pixel transaction on one path only";
            entered = true;
            break;
         }
         if (!agx2 && !entered)
            error = "waits for a pixel class before entering the pixel transaction";
         else if (!agx2 && (classes & path.held))
            error = "waits for a pixel class that it already holds";
         else if (classes & path.released)
            error = "waits for a class that it no longer holds back";
         else if (!agx2 && (classes & 1) && (path.held & ~1u))
            error = "acquires depth/coverage class 1 while holding a colour class";
         /* AGX2 keeps class 1 to the end. */
         if (!agx2 && expect.depth_first && (classes & ~1u) && (path.held & 1))
            error = "waits for a colour class before its depth write is over";
         if (!o.first_wait && (classes & ~1u))
            o.first_wait = classes;
         if (classes & 1)
            o.class1_waits++;
         path.held |= classes;
         break;
      case EVENT_RELEASE:
         /* The final release gives up every class, held or not. */
         if (classes & FINAL_RELEASE)
            classes |= FINAL_RELEASE - 1;
         if ((classes & PAIR0) && path.missing_fences)
            error = "releases the interlock ahead of the fences";
         if (classes & 1)
            o.class1_releases++;
         path.held &= ~classes;
         path.released |= classes & ~FINAL_RELEASE;
         break;
      case EVENT_READ:
      case EVENT_WRITE:
         if ((path.held & PAIR0) != PAIR0)
            error = event == EVENT_READ
                       ? "loads a spilled target outside the interlock"
                       : "stores a spilled target outside the interlock";
         o.reads += event == EVENT_READ;
         o.writes += event == EVENT_WRITE;
         if (event == EVENT_WRITE) {
            path.stored = true;
            path.missing_fences = 4;
         }
         break;
      case EVENT_BUFFER:
         /* An epilog reads its constants without an interlock. */
         o.buffer++;
         if (expect.application && (path.held & PAIR0) != PAIR0)
            error = "accesses a buffer outside the interlock";
         break;
      case EVENT_FENCE:
         if (path.stored && (path.held & PAIR0) != PAIR0)
            error = "fences a store after releasing the interlock";
         path.missing_fences -= MIN2(path.missing_fences, 1);
         break;
      case EVENT_DEPTH:
         o.depths++;
         if (!(path.held & 1))
            error = "writes depth without its class";
         else if (expect.depth_first && o.first_wait)
            error = "writes depth behind a colour class";
         break;
      case EVENT_TILE_LOAD:
      case EVENT_TILE_STORE: {
         const unsigned needed = event == EVENT_TILE_LOAD ? expect.load_classes
                                                          : expect.tile_classes;
         o.tile_ops++;
         if (!(path.held & ~1u) || (path.held & needed) != needed)
            error = "accesses the tile without its classes";
         break;
      }
      case EVENT_IF:
         o.branches++;
         if (o.sample_loop)
            break;
         if (depth == ARRAY_SIZE(other))
            error = "nests too deeply for this test";
         else
            other[depth++] = path;
         break;
      case EVENT_ELSE:
         if (o.sample_loop)
            break;
         if (!depth)
            error = "has an else without an if";
         else
            SWAP(path, other[depth - 1]);
         break;
      case EVENT_ENDIF:
         if (o.sample_loop)
            break;
         if (!depth)
            error = "ends an if that it did not begin";
         else
            path = join(path, other[--depth]);
         break;
      case EVENT_BREAK:
         /* AGX3 begins a loop with two levels, as of two ifs. */
         o.sample_loop = agx2;
         if (!agx2 && !depth)
            error = "leaves a loop that it did not begin";
         else if (!agx2)
            other[depth - 1] = join(path, other[depth - 1]);
         break;
      case EVENT_LOOP:
         /* The next iteration then starts with no less than the first. */
         o.sample_loop = agx2;
         if (!agx2 &&
             (!depth || (path.released & ~other[depth - 1].released)))
            error = "releases a class inside a loop";
         break;
      case EVENT_OTHER_FLOW:
         error = "has control flow that this test does not follow";
         break;
      case EVENT_END:
         ended = true;
         if (depth && !o.sample_loop)
            error = "ends inside an if";
         if (path.missing_fences)
            error = "ends without the fences of its last store";
         /* A program that accesses the tile ends with the final release, as
          * Apple's do. Most others leave the release to their end. */
         if (!agx2 && (o.tile_ops || expect.final_release) &&
             !(last_release & FINAL_RELEASE))
            error = "does not end with its final release";
         break;
      default:
         break;
      }
      last_release = event == EVENT_RELEASE ? classes : 0;
      at += error ? 0 : length;
   }

   if (!error && !ended)
      error = "has no end";
   if (error) {
      fprintf(stderr, "FAIL %s, %s: %s (byte %zu)\n", chip_name, name, error,
              at);
      failures++;
   }
   o.ok = !error;
   return o;
}

static struct order
check_part(const char *chip_name, const char *name, enum agx_chip chip,
           const struct agx_shader_part *part, struct expect expect)
{
   expect.writes_sample_mask = part->info.writes_sample_mask;
   return check_order(chip_name, name, chip,
                      (const uint8_t *)part->binary + part->info.main_offset,
                      part->info.main_size, expect);
}

static void
fail(const char *chip_name, const char *name, const char *what)
{
   fprintf(stderr, "FAIL %s, %s: %s\n", chip_name, name, what);
   failures++;
}

static void
test_draws(enum agx_chip chip, const char *name, const struct framebuffer *fb)
{
   char chip_name[64];
   snprintf(chip_name, sizeof(chip_name), "%s, %s", name, fb->name);
   enum pipe_format formats[8];
   for (unsigned rt = 0; rt < ARRAY_SIZE(formats); ++rt)
      formats[rt] = rt & 1 ? fb->odd : fb->even;

   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      const struct draw *d = &draws[i];
      struct agx_tilebuffer_layout tib = layout_for(
         chip, formats, ARRAY_SIZE(formats), d->samples, fb->layered);

      uint8_t spilled = 0;
      for (unsigned rt = 0; rt < ARRAY_SIZE(formats); ++rt)
         spilled |= tib.spilled[rt] ? BITFIELD_BIT(rt) : 0;
      /* The 2x and 4x draws are here for the interlock of a spilled target.
       * Without one, the driver also moves the depth writes of all samples
       * ahead of the first tile access, which this test does not. */
      if (d->g18_only && !agx_chip_is_agx3d(chip))
         continue;
      if (d->samples > 1 && !spilled)
         continue;
      if (!spilled && !agx_chip_is_agx3d(chip) && d->blend &&
          util_bitcount(d->written) == 1)
         continue;
      const uint8_t resident = d->written & ~spilled;
      const uint8_t stored = d->written & spilled & ~d->masked;

      struct agx_shader_part part;
      if (!compile_epilog(chip, d, &tib, &part)) {
         fail(chip_name, d->name, agx_last_compile_refusal());
         continue;
      }

      unsigned kept = 0;
      if (agx_chip_agx3_path(chip) &&
          !linked_classes(chip, NULL, &part, &kept))
         fail(chip_name, d->name, "does not link");

      /* A lone resident target is accessed under its own class pair. Without
       * an interlock, a load needs only the read class. */
      unsigned tile_classes = 0;
      if (agx_chip_agx3_path(chip) && util_bitcount(resident) == 1) {
         const unsigned rt = ffs(resident) - 1;
         unsigned ordinal = 0;
         for (unsigned other = 0; other < ARRAY_SIZE(formats); ++other) {
            if (!tib.spilled[other] && tib._offset_B[other] < tib._offset_B[rt])
               ordinal++;
         }
         tile_classes = PAIR0 << (2 * (ordinal < 3 ? ordinal : 0));
      }

      /* G18G also ends a depth write, and every 2x and 4x fragment, with the
       * final release. */
      const struct order o = check_part(
         chip_name, d->name, chip, &part,
         (struct expect){
            .kept = kept,
            .load_classes = stored ? tile_classes : tile_classes & READ_CLASSES,
            .tile_classes = tile_classes,
            .depth_first = d->write_z && d->samples == 1,
            .final_release =
               agx_chip_is_agx3d(chip) && (d->write_z || d->samples > 1),
         });
      const unsigned samples = o.sample_loop ? 1 : d->samples;
      if (o.ok && (o.writes != util_bitcount(stored) * samples ||
                   o.reads != ((d->blend || d->partial_mask) ? o.writes : 0)))
         fail(chip_name, d->name, "does not access each spilled target once");
      if (o.ok &&
          (d->samples == 1 ? o.depths != d->write_z : !o.depths != !d->write_z))
         fail(chip_name, d->name, "does not write its depth");
      /* At 2x and 4x, an epilog may store back the targets it leaves alone. */
      if (o.ok && ((resident & ~d->masked)
                      ? !o.tile_ops
                      : !resident && o.tile_ops && d->samples == 1))
         fail(chip_name, d->name, "does not access its resident targets");

      /* An epilog with nothing to interlock keeps bracketing each partition
       * around its own accesses, read class first. */
      if (o.ok && agx_chip_agx3_path(chip) && !stored && d->blend &&
          d->samples == 1 &&
          !(util_is_power_of_two_nonzero(o.first_wait) &&
            (o.first_wait & READ_CLASSES)))
         fail(chip_name, d->name, "acquires more than its first read class");
      free(part.binary);
   }
}

/* The class pairs of an M5 multisample epilog that keeps `count` targets in
 * the tile, or -1 if it fails. */
static int
multisample_classes(enum agx_chip chip, const char *chip_name,
                    const struct draw *d, const struct agx_tilebuffer_layout *tib,
                    unsigned count)
{
   struct agx_shader_part part;
   if (!compile_epilog(chip, d, tib, &part)) {
      fail(chip_name, d->name, agx_last_compile_refusal());
      return -1;
   }

   unsigned kept = 0;
   const bool linked = linked_classes(chip, NULL, &part, &kept);
   if (!linked)
      fail(chip_name, d->name, "does not link");

   /* An epilog that stores every target holds all of their pairs at once. Only
    * a lone blended target takes its read class for the loads and its write
    * class for the stores. */
   const bool holds_all =
      d->written == BITFIELD_MASK(count) && !(d->blend && count == 1);
   unsigned tile_classes = 0;
   for (unsigned pair = 0; holds_all && pair < MIN2(count, 3); ++pair)
      tile_classes |= PAIR0 << (2 * pair);

   const struct order o = check_part(chip_name, d->name, chip, &part,
                                     (struct expect){
                                        .kept = kept,
                                        .load_classes = tile_classes,
                                        .tile_classes = tile_classes,
                                     });
   if (o.ok && !o.tile_ops)
      fail(chip_name, d->name, "does not access its resident targets");
   free(part.binary);
   return linked && o.ok ? (int)kept : -1;
}

/* The driver tells M5 that a draw writes no colour when its program names no
 * class pair (agx_ppp_hal300_graphics_fields::no_color_writes), and the state
 * loader releases the pairs that it does not name. A depth or stencil write
 * must leave them as they are without one. */
static void
test_multisample_exports(enum agx_chip chip, const char *chip_name)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   static const unsigned counts[] = {1, 2, 3, 4, 8};
   static const char *const exports[] = {"no export", "depth", "stencil",
                                         "depth and stencil"};
   enum { OPAQUE, BLEND, PARTIAL, SAMPLE_SHADED, NUM_KINDS };
   static const char *const kinds[] = {"opaque", "blend", "partial",
                                       "sample shaded"};

   for (unsigned samples = 2; samples <= 8; samples *= 2) {
      for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
         for (unsigned c = 0; c < ARRAY_SIZE(counts); ++c) {
            const unsigned count = counts[c];
            enum pipe_format rts[8] = {PIPE_FORMAT_NONE};
            for (unsigned rt = 0; rt < count; ++rt)
               rts[rt] = formats[f];
            const struct agx_tilebuffer_layout tib =
               layout_for(chip, rts, ARRAY_SIZE(rts), samples, false);
            if (agx_tilebuffer_spills(&tib))
               continue;

            for (unsigned kind = 0; kind < NUM_KINDS; ++kind) {
               /* A partial draw leaves target 0 alone. The exports of eight
                * samples of every target do not fit the register file. */
               if ((kind == PARTIAL && count < 2) ||
                   (kind == SAMPLE_SHADED && count * samples > 24))
                  continue;

               int without = -1;
               for (unsigned zs = 0; zs < ARRAY_SIZE(exports); ++zs) {
                  char name[96];
                  snprintf(name, sizeof(name), "%s, %u of %s at %ux, %s",
                           kinds[kind], count, f ? "RGBA32F" : "RGBA8",
                           samples, exports[zs]);
                  const struct draw d = {
                     .name = name,
                     .samples = samples,
                     .written = BITFIELD_MASK(count) & ~(kind == PARTIAL ? 1u : 0u),
                     .blend = kind == BLEND,
                     .write_z = zs & 1,
                     .write_s = zs & 2,
                     .sample_shading = kind == SAMPLE_SHADED,
                  };
                  const int classes =
                     multisample_classes(chip, chip_name, &d, &tib, count);
                  if (classes == 0)
                     fail(chip_name, name, "names no class pair for its colour");
                  else if (zs && classes > 0 && without > 0 &&
                           classes != without)
                     fail(chip_name, name, "names other class pairs");
                  if (!zs)
                     without = classes;
               }
            }
         }
      }
   }
}

/* Where an application's program has its interlock. */
enum flow {
   FLOW_TOP,       /* outside control flow */
   FLOW_BOTH_ARMS, /* one in each arm of an if */
   FLOW_ONE_ARM,   /* in an if without an else */
   FLOW_NESTED,    /* in an if inside one arm, and in the other arm */
   FLOW_LOOP,      /* in one iteration of a loop */
};

enum tile_read {
   TILE_READ_NONE,
   TILE_READ_BLEND, /* the lone stored target, to blend with it */
   TILE_READ_LOCAL, /* target 0, as a local read */
};

enum depth_export {
   DEPTH_NONE,
   DEPTH_FIRST, /* ahead of the interlock */
   DEPTH_LAST,  /* behind it */
};

/* A program with an interlock around a load from a storage buffer, and a store
 * back to it if `write`, ahead of `stores` colour targets. RGBA32F targets. */
struct program {
   const char *name;
   enum flow flow;
   bool write;
   uint8_t stores;
   enum tile_read read;
   enum depth_export depth;
   bool msaa; /* four samples */
};

static nir_def *
critical_section(nir_builder *b, const struct program *p, bool interlock,
                 unsigned offset, nir_def *value)
{
   nir_def *address =
      nir_iadd_imm(b, nir_load_preamble(b, 1, 64, .base = 8), offset);
   if (interlock)
      nir_begin_invocation_interlock(b);
   value = nir_fadd(b, value, nir_load_global(b, 4, 32, address));
   if (p->write)
      nir_store_global(b, value, address);
   if (interlock)
      nir_end_invocation_interlock(b);
   return value;
}

static void
export_depth(nir_builder *b)
{
   nir_store_zs_agx(b, nir_imm_intN_t(b, 0xff, 16),
                    nir_load_preamble(b, 1, 32, .base = 14),
                    nir_undef(b, 1, 16), .base = 1);
   b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
}

static bool
compile_interlock(enum agx_chip chip, const struct program *p, bool no_stop,
                  bool interlock, struct agx_shader_part *part)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "interlock");
   struct agx_shader_key key = {
      .no_stop = no_stop,
      .no_preamble = true,
      .reserved_preamble = 16,
      .fs.nr_samples = p->msaa ? 4 : 1,
      .agx3_local_read = p->read == TILE_READ_LOCAL,
   };
   agx_device_key_set_target(&key.dev, chip);
   for (unsigned rt = 0; rt < 4 && !no_stop; ++rt)
      BITSET_SET(key.g17p_tile_partitions, 16 * rt);

   nir_def *all = nir_imm_intN_t(&b, 0xff, 16);
   nir_def *colour = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *selector = nir_load_preamble(&b, 1, 32, .base = 12);

   if (p->depth == DEPTH_FIRST)
      export_depth(&b);

   if (p->flow == FLOW_TOP) {
      colour = critical_section(&b, p, interlock, 0, colour);
   } else if (p->flow == FLOW_LOOP) {
      nir_variable *i =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *value =
         nir_local_variable_create(b.impl, glsl_vec4_type(), "value");
      nir_store_var(&b, i, nir_imm_int(&b, 0), 0x1);
      nir_store_var(&b, value, colour, 0xf);
      nir_push_loop(&b);
      {
         nir_def *n = nir_load_var(&b, i);
         nir_break_if(&b, nir_uge(&b, n, nir_channel(&b, colour, 3)));
         nir_push_if(&b, nir_ieq(&b, n, selector));
         nir_store_var(&b, value,
                       critical_section(&b, p, interlock, 0, colour), 0xf);
         nir_pop_if(&b, NULL);
         nir_store_var(&b, i, nir_iadd_imm(&b, n, 1), 0x1);
      }
      nir_pop_loop(&b, NULL);
      colour = nir_load_var(&b, value);
   } else {
      nir_push_if(&b, nir_ult_imm(&b, selector, 7));
      nir_def *then = colour, *otherwise = colour;
      if (p->flow == FLOW_NESTED) {
         nir_push_if(&b, nir_ult_imm(&b, selector, 3));
         then = critical_section(&b, p, interlock, 0, colour);
         nir_pop_if(&b, NULL);
         then = nir_if_phi(&b, then, colour);
      } else {
         then = critical_section(&b, p, interlock, 0, colour);
      }
      if (p->flow != FLOW_ONE_ARM) {
         nir_push_else(&b, NULL);
         otherwise = critical_section(&b, p, interlock, 64, colour);
      }
      nir_pop_if(&b, NULL);
      colour = nir_if_phi(&b, then, otherwise);
   }

   if (p->depth == DEPTH_LAST)
      export_depth(&b);

   if (p->read != TILE_READ_NONE) {
      const unsigned rt =
         p->read == TILE_READ_BLEND ? ffs(p->stores) - 1 : 0;
      nir_def *value = nir_load_local_pixel_agx(
         &b, 4, 32, all, .base = 16 * rt, .format = PIPE_FORMAT_R32_UINT,
         .target = rt);
      colour = nir_fadd(&b, colour, value);
   }
   if (p->read == TILE_READ_LOCAL) {
      b.shader->info.outputs_read = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      b.shader->info.fs.uses_fbfetch_output = true;
   }
   u_foreach_bit(rt, p->stores) {
      nir_store_local_pixel_agx(&b, colour, all, nir_undef(&b, 2, 16),
                                .base = 16 * rt, .write_mask = 0xf,
                                .format = PIPE_FORMAT_R32_UINT, .target = rt);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   if (no_stop)
      nir_export_agx(&b, colour, .base = AGX_ABI_FOUT_COLOUR(1));
   b.shader->info.writes_memory = p->write;
   b.shader->info.fs.early_fragment_tests = p->depth == DEPTH_NONE;

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   agx_preprocess_nir(b.shader);
   memset(part, 0, sizeof(*part));
   const bool ok = agx_compile_shader_nir(b.shader, &key, part);
   ralloc_free(b.shader);
   return ok;
}

/* Whole programs, whose colour stores follow the critical section. */
static const struct program programs[] = {
   {"interlock, target 0", FLOW_TOP, true, 0x1},
   {"interlock, target 1", FLOW_TOP, true, 0x2},
   {"interlock, target 2", FLOW_TOP, true, 0x4},
   {"interlocked load, targets 0..3", FLOW_TOP, false, 0xf},
   {"interlock, blend of target 0", FLOW_TOP, true, 0x1, TILE_READ_BLEND},
   {"interlock, blend of target 1", FLOW_TOP, true, 0x2, TILE_READ_BLEND},
   {"interlock, target 0 read, target 1", FLOW_TOP, true, 0x2, TILE_READ_LOCAL},
   {"interlock in both arms, target 0", FLOW_BOTH_ARMS, true, 0x1},
   {"interlock in both arms, target 1", FLOW_BOTH_ARMS, true, 0x2},
   {"interlocked load in both arms, target 0", FLOW_BOTH_ARMS, false, 0x1},
   {"interlock in both arms, blend of target 0", FLOW_BOTH_ARMS, true, 0x1,
    TILE_READ_BLEND},
   {"interlock in both arms, blend of target 1", FLOW_BOTH_ARMS, true, 0x2,
    TILE_READ_BLEND},
   {"interlocked load in both arms, blend of target 0", FLOW_BOTH_ARMS, false,
    0x1, TILE_READ_BLEND},
   {"interlock in both arms, target 0 read, target 1", FLOW_BOTH_ARMS, true,
    0x2, TILE_READ_LOCAL},
   {"interlock in one arm, target 0", FLOW_ONE_ARM, true, 0x1},
   {"interlock in one arm, blend of target 0", FLOW_ONE_ARM, true, 0x1,
    TILE_READ_BLEND},
   {"interlock in nested arms, target 0", FLOW_NESTED, true, 0x1},
   {"interlock in nested arms, blend of target 0", FLOW_NESTED, true, 0x1,
    TILE_READ_BLEND},
   {"interlock in a loop, target 0", FLOW_LOOP, true, 0x1},
   {"interlock in a loop, blend of target 1", FLOW_LOOP, true, 0x2,
    TILE_READ_BLEND},
   {"interlock, then depth", FLOW_TOP, true, 0x0, TILE_READ_NONE, DEPTH_LAST},
   {"depth, then interlock", FLOW_TOP, true, 0x0, TILE_READ_NONE, DEPTH_FIRST},
   {"interlock in both arms, then depth", FLOW_BOTH_ARMS, true, 0x0,
    TILE_READ_NONE, DEPTH_LAST},
   {"interlock at 4x, no target", FLOW_TOP, true, 0x0, TILE_READ_NONE,
    DEPTH_NONE, true},
};

/* Main parts, ahead of an epilog that stores target 1 alone. */
static const struct program main_parts[] = {
   {"main part, interlock", FLOW_TOP, true},
   {"main part, interlock in both arms", FLOW_BOTH_ARMS, true},
   {"main part, interlocked load in both arms", FLOW_BOTH_ARMS, false},
   {"main part, interlock in one arm", FLOW_ONE_ARM, true},
   {"main part, interlock in a loop", FLOW_LOOP, true},
};

static bool
expected_accesses(const struct program *p, bool interlock,
                  const struct order *o)
{
   /* Loads outside an interlock may leave their ifs. */
   const unsigned sections =
      p->flow == FLOW_BOTH_ARMS || p->flow == FLOW_NESTED ? 2 : 1;
   const unsigned branches = p->flow == FLOW_NESTED ? 2 : p->flow != FLOW_TOP;
   return o->buffer >= sections * (1 + p->write) &&
          (!interlock || o->branches >= branches);
}

static void
test_application_interlock(enum agx_chip chip, const char *chip_name)
{
   const bool agx3b = agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX3B;

   for (unsigned i = 0; i < ARRAY_SIZE(programs); ++i) {
      const struct program *p = &programs[i];
      if (p->read == TILE_READ_LOCAL && !agx_chip_local_read_tilebuffer(chip))
         continue;
      struct agx_shader_part part;
      if (!compile_interlock(chip, p, false, true, &part)) {
         fail(chip_name, p->name, agx_last_compile_refusal());
         continue;
      }

      struct expect expect = {
         .application = true,
         /* The one that a depth write ends the program with, elsewhere too. */
         .final_release =
            (agx3b && p->depth == DEPTH_LAST) ||
            (agx_chip_is_agx3d(chip) && (p->depth != DEPTH_NONE || p->msaa)),
      };
      if (!linked_classes(chip, &part, NULL, &expect.kept))
         fail(chip_name, p->name, "does not link");
      if (util_bitcount(p->stores) == 1 && p->read != TILE_READ_LOCAL)
         expect.tile_classes = PAIR0 << (2 * (ffs(p->stores) - 1));
      expect.load_classes = expect.tile_classes;
      const struct order o =
         check_part(chip_name, p->name, chip, &part, expect);
      if (o.ok && (!expected_accesses(p, true, &o) ||
                   (o.tile_ops != 0) != (p->stores != 0)))
         fail(chip_name, p->name, "lost its accesses");
      free(part.binary);
   }

   /* Without an interlock, the loader releases pair 0 for later fragments. */
   for (unsigned i = 0; i < 2 * ARRAY_SIZE(main_parts); ++i) {
      const struct program *p = &main_parts[i / 2];
      const bool interlock = !(i & 1);
      static const enum pipe_format formats[2] = {PIPE_FORMAT_R8G8B8A8_UNORM,
                                                  PIPE_FORMAT_R8G8B8A8_UNORM};
      static const struct draw second = {.samples = 1, .written = 0x2};
      struct agx_tilebuffer_layout tib = layout_for(chip, formats, 2, 1, false);
      struct agx_shader_part main = {0}, epilog = {0};
      struct agx_linked_shader linked;
      unsigned alone = 0;
      if (!compile_interlock(chip, p, true, interlock, &main) ||
          !compile_epilog(chip, &second, &tib, &epilog)) {
         fail(chip_name, p->name, agx_last_compile_refusal());
      } else if (!linked_classes(chip, &main, NULL, &alone) ||
                 !link_parts(chip, &main, &epilog, &linked)) {
         fail(chip_name, p->name, "does not link");
      } else if (alone != 0) {
         fail(chip_name, p->name, "names classes without a colour store");
      } else if (linked.g17p_colour_classes != (interlock ? 0x3 : 0x2)) {
         fail(chip_name, p->name,
              interlock ? "has pair 0 released by the state loader"
                        : "has the state loader keep pair 0 for no interlock");
      } else {
         const struct order o =
            check_order(chip_name, p->name, chip,
                        link_code + linked.entry_offset, linked.size,
                        (struct expect){
                           .kept = linked.g17p_colour_classes,
                           .tile_classes = PAIR0 << 2,
                           .writes_sample_mask = main.info.writes_sample_mask ||
                                                 epilog.info.writes_sample_mask,
                           .application = interlock,
                        });
         if (o.ok && (!expected_accesses(p, interlock, &o) || !o.tile_ops))
            fail(chip_name, p->name, "lost its accesses");
      }
      free(main.binary);
      free(epilog.binary);
   }
}

static bool
compile_split_rov_main(enum agx_chip chip, unsigned samples, uint8_t written,
                       bool writes_memory, bool early_tests, bool has_discard,
                       bool explicit_zs, bool depth_before_interlock,
                       struct agx_fs_epilog_link_info *epilog_link,
                       struct agx_shader_part *part)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "split rov main");
   struct agx_shader_key key = {
      .no_stop = true,
      .no_preamble = true,
      .reserved_preamble = 16,
      .fs.nr_samples = samples,
   };
   agx_device_key_set_target(&key.dev, chip);

   nir_def *colour = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *selector = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *z_val = nir_load_preamble(&b, 1, 32, .base = 14);

   if (has_discard) {
      nir_demote_if(&b, nir_ieq_imm(&b, selector, 0));
      b.shader->info.fs.uses_discard = true;
   }

   nir_begin_invocation_interlock(&b);
   colour = nir_fadd(&b, colour, nir_load_global(&b, 4, 32, address));
   if (writes_memory)
      nir_store_global(&b, colour, address);
   nir_end_invocation_interlock(&b);

   u_foreach_bit(rt, written) {
      nir_store_output(&b, colour, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt,
                       .src_type = nir_type_float32, .write_mask = 0xf);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   if (explicit_zs) {
      nir_store_output(&b, z_val, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DEPTH,
                       .src_type = nir_type_float32, .write_mask = 0x1);
      nir_store_output(&b, nir_u2u16(&b, selector), nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_STENCIL,
                       .src_type = nir_type_uint16, .write_mask = 0x1);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                        BITFIELD64_BIT(FRAG_RESULT_STENCIL);
   }
   if (depth_before_interlock)
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   b.shader->info.writes_memory = writes_memory;
   b.shader->info.fs.early_fragment_tests = early_tests;

   if (agx_chip_is_agx3d(chip))
      agx_preprocess_nir_g18g(b.shader);
   else if (agx_chip_g17_m5(chip))
      agx_preprocess_nir_m5_chip(b.shader, chip);
   else if (agx_chip_native_agx3(chip))
      agx_preprocess_nir_native(b.shader, chip);
   else
      agx_preprocess_nir(b.shader);
   NIR_PASS(_, b.shader, agx_nir_lower_discard_zs_emit);

   memset(epilog_link, 0, sizeof(*epilog_link));
   NIR_PASS(_, b.shader, agx_nir_lower_fs_output_to_epilog_for_device, chip,
            epilog_link);
   if (depth_before_interlock) {
      nir_builder zb =
         nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(b.shader)));
      nir_store_zs_agx(&zb, nir_imm_intN_t(&zb, 0xff, 16),
                       nir_load_preamble(&zb, 1, 32, .base = 14),
                       nir_undef(&zb, 1, 16), .base = 1);
   }
   if (agx_chip_hal300_path(chip)) {
      NIR_PASS(_, b.shader, agx_nir_lower_sample_mask_deferred_m5,
               agx_chip_g17_m5(chip));
   } else if (agx_chip_native_agx3(chip)) {
      NIR_PASS(_, b.shader, agx_nir_lower_sample_mask_deferred_g17p, NULL);
   }
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_depth_never,
            nir_metadata_control_flow, NULL);

   memset(part, 0, sizeof(*part));
   const bool ok = agx_compile_shader_nir(b.shader, &key, part);
   ralloc_free(b.shader);
   return ok;
}

/* Split Main + Epilog with a fragment shader interlock (D3D11 ROV / GPL):
 * verify that Main's held pair 0 (0xc) is never waited for a second time in
 * the epilog, and that late depth/stencil or coverage tests never acquire
 * class 1 while colour class 0xc is already held. */
static void
test_split_interlock_epilog(enum agx_chip chip, const char *chip_name)
{
   struct main_case {
      const char *name;
      bool writes_memory;
      bool early_tests;
      bool has_discard;
      bool explicit_zs;
      bool depth_before;
      bool a2c;
      bool defer_api_mask;
   };
   static const struct main_case mains[] = {
      {"ROV late-Z", true, false, false, false, false, false, false},
      {"ROV late-Z + discard", true, false, true, false, false, false, false},
      {"ROV explicit Z+S", true, false, false, true, false, false, false},
      {"ROV early tests", true, true, false, false, false, false, false},
      {"ROV read-only", false, false, false, false, false, false, false},
      {"ROV read-only + A2C", false, false, false, false, false, true, false},
      {"ROV read-only + API mask", false, false, false, false, false, false, true},
      {"ROV depth before interlock", true, false, false, false, true, false, false},
   };

   struct epilog_case {
      const char *name;
      unsigned num_rts;
      enum pipe_format fmt;
      uint8_t written;
      uint8_t masked;
      bool blend;
   };
   static const struct epilog_case epilogs[] = {
      {"RT0 opaque RGBA8", 1, PIPE_FORMAT_R8G8B8A8_UNORM, 0x1, 0x0, false},
      {"RT0 blend RGBA8", 1, PIPE_FORMAT_R8G8B8A8_UNORM, 0x1, 0x0, true},
      {"RT0 opaque RGBA32F", 1, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x1, 0x0, false},
      {"RT0 blend RGBA32F", 1, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x1, 0x0, true},
      {"RT1-only opaque", 2, PIPE_FORMAT_R8G8B8A8_UNORM, 0x2, 0x0, false},
      {"RT1-only blend", 2, PIPE_FORMAT_R8G8B8A8_UNORM, 0x2, 0x0, true},
      {"RT0+RT1 opaque", 2, PIPE_FORMAT_R8G8B8A8_UNORM, 0x3, 0x0, false},
      {"RT0+RT1 blend", 2, PIPE_FORMAT_R8G8B8A8_UNORM, 0x3, 0x0, true},
      {"RT0+RT1+RT2 opaque", 3, PIPE_FORMAT_R8G8B8A8_UNORM, 0x7, 0x0, false},
      {"RT0+RT1+RT2 blend", 3, PIPE_FORMAT_R8G8B8A8_UNORM, 0x7, 0x0, true},
      {"RT0 masked out", 1, PIPE_FORMAT_R8G8B8A8_UNORM, 0x1, 0x1, false},
      {"spilled MRT blend", 8, PIPE_FORMAT_R32G32B32A32_FLOAT, 0x81, 0x0, true},
   };

   static const unsigned sample_counts[] = {1, 4};

   for (unsigned si = 0; si < ARRAY_SIZE(sample_counts); ++si) {
      const unsigned samples = sample_counts[si];
      for (unsigned mi = 0; mi < ARRAY_SIZE(mains); ++mi) {
         const struct main_case *mc = &mains[mi];
         if (mc->defer_api_mask && samples == 1)
            continue;
         /* Single-sample A2C is only active with MSAA in practice, keep 4x
          * and 1x where supported. */
         if (mc->a2c && samples == 1 && agx_chip_is_agx3d(chip))
            continue;

         for (unsigned ei = 0; ei < ARRAY_SIZE(epilogs); ++ei) {
            const struct epilog_case *ec = &epilogs[ei];
            if (mc->a2c && (ec->written & 1) == 0)
               continue;
            if (mc->a2c && ec->masked)
               continue;
            /* Spilled MRT with RT7 also requires written bit 7. */
            char label[160];
            snprintf(label, sizeof(label), "split %ux %s + %s", samples,
                     mc->name, ec->name);

            enum pipe_format formats[8] = {PIPE_FORMAT_NONE};
            for (unsigned rt = 0; rt < ec->num_rts; ++rt)
               formats[rt] = ec->fmt;
            struct agx_tilebuffer_layout tib =
               layout_for(chip, formats, ec->num_rts, samples, false);

            struct agx_fs_epilog_link_info link_info;
            struct agx_shader_part main = {0}, epilog = {0};
            if (!compile_split_rov_main(chip, samples, ec->written,
                                        mc->writes_memory, mc->early_tests,
                                        mc->has_discard, mc->explicit_zs,
                                        mc->depth_before, &link_info, &main)) {
               fail(chip_name, label, agx_last_compile_refusal());
               continue;
            }

            if (mc->early_tests && (main.info.agx3_pixel_held & 0xd) != 0xc)
               fail(chip_name, label,
                    "early-tests interlock main did not hold 0xc alone");
            if (mc->depth_before && (main.info.agx3_pixel_held & 0xd) != 0xc)
               fail(chip_name, label,
                    "depth-before-interlock main falsely kept class 1 held");
            if (!mc->early_tests && !mc->depth_before &&
                (link_info.write_z || link_info.write_s ||
                 link_info.sample_mask_after_force_early) &&
                (main.info.agx3_pixel_held & 0xd) != 0xd)
               fail(chip_name, label,
                    "late-Z/sample-mask interlock main did not hold 0xd");

            uint8_t held = main.info.agx3_pixel_held;
            const bool already_ran_zs = mc->early_tests || mc->depth_before;
            const bool needs_epilog_class1 =
               !already_ran_zs &&
               (link_info.write_z || link_info.write_s ||
                link_info.sample_mask_after_force_early || mc->a2c ||
                mc->defer_api_mask);
            if ((held & 0xd) == 0xc && needs_epilog_class1)
               held |= 0x1;

            struct draw d = {
               .name = label,
               .samples = samples,
               .written = ec->written,
               .masked = ec->masked,
               .blend = ec->blend,
               .write_z = link_info.write_z,
               .write_s = link_info.write_s,
               .alpha_to_coverage = mc->a2c,
            };

            if (!compile_epilog_held(chip, &d, &tib, held, already_ran_zs,
                                     link_info.sample_mask_after_force_early,
                                     mc->defer_api_mask, &epilog)) {
               fail(chip_name, label, agx_last_compile_refusal());
               free(main.binary);
               continue;
            }

            struct agx_linked_shader linked;
            if (!link_parts(chip, &main, &epilog, &linked)) {
               fail(chip_name, label, "does not link");
               free(main.binary);
               free(epilog.binary);
               continue;
            }

            const bool writes_sm = main.info.writes_sample_mask ||
                                   epilog.info.writes_sample_mask;
            const struct order o =
               check_order(chip_name, label, chip,
                           link_code + linked.entry_offset, linked.size,
                           (struct expect){
                              .kept = linked.g17p_colour_classes,
                              .writes_sample_mask = writes_sm,
                              .application = true,
                           });
            if (o.ok && o.buffer < (mc->writes_memory ? 2u : 1u))
               fail(chip_name, label, "lost its buffer accesses");
            if (o.ok && (link_info.write_z || link_info.write_s || mc->depth_before) &&
                !o.depths)
               fail(chip_name, label, "lost its depth write");
            if (o.ok && (needs_epilog_class1 || mc->depth_before) &&
                !o.class1_waits)
               fail(chip_name, label, "never acquired class 1");

            free(main.binary);
            free(epilog.binary);
         }
      }
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_decoder();
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      for (unsigned fb = 0; fb < ARRAY_SIZE(framebuffers); ++fb)
         test_draws(chips[i].chip, chips[i].name, &framebuffers[fb]);
      if (agx_chip_agx3_path(chips[i].chip)) {
         test_application_interlock(chips[i].chip, chips[i].name);
         test_split_interlock_epilog(chips[i].chip, chips[i].name);
      }
      if (agx_chip_g17_m5(chips[i].chip))
         test_multisample_exports(chips[i].chip, chips[i].name);
   }
   glsl_type_singleton_decref();

   printf("%u programs checked, %u failures\n", checked, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
