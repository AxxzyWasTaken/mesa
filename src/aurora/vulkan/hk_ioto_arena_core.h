/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Bump-allocate small G17P Ioto programs (64-byte aligned) out of 128 KiB
 * chunks (matching HK_CMD_BO_SIZE) instead of per-program BOs, which would
 * waste 32 KiB (page + guard) of the 4 GiB USC exec window per program.
 */
#define HK_IOTO_ARENA_CHUNK_SIZE (128u * 1024u)

struct hk_ioto_arena_span {
   /* Byte offset of the program within the chunk. */
   uint32_t offset;

   /* Bump cursor once the program has been placed. */
   uint32_t next_offset;
};

/*
 * Size of the chunk to request so that a program of `program_size` bytes at
 * `align` fits. Returns 0 for an unrepresentable request.
 */
size_t hk_ioto_arena_chunk_size(size_t program_size, uint32_t align);

/*
 * Place `program_size` bytes at `align` in a chunk of `capacity` bytes whose
 * bump cursor is at `cursor`. Returns false -- leaving *span untouched -- when
 * the program does not fit, which is the caller's signal to start a new chunk.
 */
bool hk_ioto_arena_place(uint32_t cursor, uint32_t capacity,
                         size_t program_size, uint32_t align,
                         struct hk_ioto_arena_span *span);

/*
 * The programs a pre-graphics builder writes have to exist only until the
 * render that runs them is over, so one block of the USC window serves any
 * number of indirect draws: its bytes are handed out in order, and once they
 * are used up the block starts over.
 *
 * All builders of a render run before it. A render can therefore never use
 * the same bytes twice, and has to end before the block starts over. From
 * then on (`recycled`) the builders overwrite programs of earlier renders and
 * must wait for them.
 */
struct hk_ioto_block {
   uint64_t base;
   uint32_t capacity;
   uint32_t cursor;
   bool recycled;
};

enum hk_ioto_block_result {
   /* The programs never fit in the block. */
   HK_IOTO_BLOCK_TOO_LARGE,

   /* End the open render, then place the programs again. */
   HK_IOTO_BLOCK_END_RENDER,

   HK_IOTO_BLOCK_PLACED,
};

/*
 * Place `size` bytes of programs. `render_uses_block` says whether a draw of
 * the open render already runs programs from the block. The block itself does
 * not change until hk_ioto_block_commit().
 */
enum hk_ioto_block_result
hk_ioto_block_place(const struct hk_ioto_block *block, size_t size,
                    uint32_t align, bool render_uses_block,
                    struct hk_ioto_arena_span *span);

void hk_ioto_block_commit(struct hk_ioto_block *block,
                          const struct hk_ioto_arena_span *span);

#ifdef __cplusplus
}
#endif
