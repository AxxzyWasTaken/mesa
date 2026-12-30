/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * AV1 Film Grain Synthesis (FGS) post-processor implementing AV1 Bitstream &
 * Decoding Process Specification Section 7.18.3 for 4:2:0 8-bit NV12 and
 * 10-bit P010 output surfaces.
 */

#ifndef HK_VIDEO_AV1_FGS_H
#define HK_VIDEO_AV1_FGS_H

#include <stdbool.h>
#include <stdint.h>
#include "vk_video/vulkan_video_codec_av1std.h"

void hk_av1_apply_film_grain(const StdVideoAV1FilmGrain *fg,
                             uint32_t width, uint32_t height, bool is_10bit,
                             const uint8_t *src_y, uint32_t src_y_stride,
                             const uint8_t *src_uv, uint32_t src_uv_stride,
                             uint8_t *dst_y, uint32_t dst_y_stride,
                             uint8_t *dst_uv, uint32_t dst_uv_stride);

#endif
