/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Template-plus-override helper over the generated AGX3 composer: applies
 * caller operand overrides to a per-form baseline and fails closed on any
 * field contradiction.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "agx3_compose/agx3_compose.h"
#include "aurora/lib/agx_chip.h"

#ifdef __cplusplus
extern "C" {
#endif

struct agx3_field_kv {
   uint16_t field;
   uint64_t value;
};

/*
 * The `ep` argument that asks for Apple's own form choice: the mnemonic's
 * encoding points by ascending size, ep breaking ties, first that encodes.
 * It is the only one AGX_ISA_ENCODING_AGX3D accepts. On AGX3B/AGX3C it is
 * Apple's choice too: it reproduces every applegpu_g17g fcmp, icmp, fseli16,
 * fseli32, iseli16, iseli32 and f32fma witness (102 distinct instructions in
 * test/native/g18g and m5-compare-select-reference).
 */
#define AGX3_BIND_APPLE_ORDER (-1)

/*
 * Encode `mnemonic.ep` for `encoding`, starting from `baseline` and applying
 * `overrides` on top (an override for a field already in the baseline wins).
 * On success writes the form's exact byte length into `*len` and the bytes into
 * `out`, and returns true. Returns false for an unknown encoding, an unknown
 * form, or any value the composer refuses.
 *
 * AGX_ISA_ENCODING_AGX3D (G18G) takes the same Apple field ids but its own
 * encoding points and lengths, so it is encoded only with
 * ep == AGX3_BIND_APPLE_ORDER, from a field vector a core encoder has
 * grounded against Apple's G18G output, and only in builds that define
 * AGX3_HAVE_AGX3D_TABLE. Any other AGX3D request returns false.
 */
/* Byte length of form `mnemonic.ep` for `encoding`, or 0 if there is none. */
unsigned agx3_bind_form_size(enum agx_isa_encoding encoding,
                             enum agx3_mnemonic mnemonic, int ep);

bool agx3_bind_compose(enum agx_isa_encoding encoding,
                       enum agx3_mnemonic mnemonic, int ep,
                       const struct agx3_field_kv *baseline,
                       unsigned nbaseline,
                       const struct agx3_field_kv *overrides,
                       unsigned noverrides, uint8_t *out, uint8_t *len);

/*
 * Try encoding points `first_ep..last_ep` (inclusive) in ascending order with
 * a single scratch-vector populate/clear. When `max_length` is non-zero, only
 * forms strictly shorter than `max_length` are tried; when `monotonic_size` is
 * also true, probing stops at the first form whose size >= `max_length`.
 * `skip_ep` (if >= 0) is skipped.
 */
bool agx3_bind_compose_ep_range(enum agx_isa_encoding encoding,
                                enum agx3_mnemonic mnemonic,
                                unsigned first_ep, unsigned last_ep,
                                int skip_ep, unsigned max_length,
                                bool monotonic_size,
                                const struct agx3_field_kv *baseline,
                                unsigned nbaseline,
                                const struct agx3_field_kv *overrides,
                                unsigned noverrides, uint8_t *out,
                                uint8_t *len);

/* The shortest encoding among points `first_ep..last_ep` (inclusive), the
 * lowest point breaking ties. */
bool agx3_bind_compose_shortest(enum agx_isa_encoding encoding,
                                enum agx3_mnemonic mnemonic,
                                unsigned first_ep, unsigned last_ep,
                                const struct agx3_field_kv *baseline,
                                unsigned nbaseline,
                                const struct agx3_field_kv *overrides,
                                unsigned noverrides, uint8_t *out,
                                uint8_t *len);

/*
 * The encoding point a core encoder that has grounded its field vector for
 * G18G passes: its own agx3b/agx3c `ep` unchanged, Apple's order for AGX3D.
 * Only for encoders whose AGX3D admission is argued at the call site.
 */
static inline int
agx3_bind_ep(enum agx_isa_encoding encoding, int ep)
{
   return encoding == AGX_ISA_ENCODING_AGX3D ? AGX3_BIND_APPLE_ORDER : ep;
}

/*
 * Scoreboard wait-slot geometry shared across the three AGX3 binary encodings:
 *   - AGX3B: 6 wait slots (bits 0..5, mask 0x3f)
 *   - AGX3C / AGX3D: 8 wait slots (bits 0..7, mask 0xff)
 */
static inline unsigned
agx3_wait_slot_count(enum agx_isa_encoding encoding)
{
   switch (encoding) {
   case AGX_ISA_ENCODING_AGX3B:
      return 6;
   case AGX_ISA_ENCODING_AGX3C:
   case AGX_ISA_ENCODING_AGX3D:
      return 8;
   default:
      return 0;
   }
}

static inline uint16_t
agx3_wait_mask_all(enum agx_isa_encoding encoding)
{
   const unsigned slots = agx3_wait_slot_count(encoding);
   return slots ? (uint16_t)((1u << slots) - 1u) : 0u;
}

static inline bool
agx3_wait_mask_valid(enum agx_isa_encoding encoding, uint16_t wait_mask)
{
   const uint16_t all = agx3_wait_mask_all(encoding);
   return all != 0 && (wait_mask & ~all) == 0;
}

/*
 * Append nonzero wait-slot field entries starting at `first_field` for
 * `wait_mask` (slots 1..N map to `first_field + 0..N-1`). The binder's scratch
 * vector is zero-initialized, so zero wait bits can be omitted. Caller must
 * provide room for up to 8 entries in `out` and validate `wait_mask` first.
 */
static inline unsigned
agx3_bind_append_wait_fields(enum agx_isa_encoding encoding,
                             uint16_t first_field, uint16_t wait_mask,
                             struct agx3_field_kv *out, unsigned count)
{
   const unsigned slots = agx3_wait_slot_count(encoding);
   for (unsigned i = 0; i < slots; ++i) {
      if (wait_mask & (1u << i))
         out[count++] = (struct agx3_field_kv){(uint16_t)(first_field + i), 1};
   }
   return count;
}

#ifdef __cplusplus
}
#endif
