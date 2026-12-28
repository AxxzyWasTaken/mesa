/*
 * Copyright 2026 Dylan Ironside
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "nir.h"
#include <stdbool.h>
#include <stdint.h>

/* Uniform-only exact fp32 arithmetic hoisted out of a non-preamble AGX3
 * inline-blend fragment program, evaluated on the host per draw and
 * delivered in uniform halves [0, 2 * n_out) from the root's host_unif.
 * With no constant program to take it, every pixel would otherwise
 * recompute these values. Only exact IEEE fp32 operations are taken: fused
 * multiply-add stays on the GPU, whose fp32 FFMA rounds exactly. */
#define HK_HOST_UNIF_MAX_OPS 24
#define HK_HOST_UNIF_MAX_OUT 6

enum hk_host_unif_src_kind {
   HK_HOST_UNIF_TEMP,
   HK_HOST_UNIF_IMM,
   HK_HOST_UNIF_ROOT,
};

enum hk_host_unif_opcode {
   HK_HOST_UNIF_FSAT,
   HK_HOST_UNIF_FMUL,
   HK_HOST_UNIF_FADD,
   HK_HOST_UNIF_FNEG,
   HK_HOST_UNIF_FABS,
   HK_HOST_UNIF_MOV,
};

struct hk_host_unif_src {
   uint8_t kind;   /* enum hk_host_unif_src_kind */
   uint32_t value; /* temp index, immediate bits or root byte offset */
};

struct hk_host_unif_op {
   uint8_t opcode; /* enum hk_host_unif_opcode */
   struct hk_host_unif_src src[2];
};

struct hk_host_unif_prog {
   uint8_t n_ops, n_out;
   uint8_t out[HK_HOST_UNIF_MAX_OUT];
   struct hk_host_unif_op ops[HK_HOST_UNIF_MAX_OPS];
};

/* Whether `use` of a value the host evaluates for a G16 draw reads it in a
 * way that does not depend on the host matching the GPU's NaN payloads and
 * signed zeros bit for bit. Needs divergence information. */
bool hk_host_unif_float_use(const nir_src *use);

/* Whether the host evaluator's FP32 arithmetic semantics (round-to-nearest-even
 * and flush subnormals to signed zero) match the shader's FP32 float controls. */
bool hk_host_unif_float_controls_supported(uint32_t float_controls_execution_mode);

unsigned hk_host_unif_num_srcs(uint8_t opcode);

/* Evaluate `p` against `root` into `out` using round-to-nearest-even and FP32
 * flush-to-zero, preserving the calling thread's full floating-point
 * environment (rounding mode, sticky exception flags, and trap state). */
void hk_host_unif_eval(const struct hk_host_unif_prog *p, const uint8_t *root,
                      uint32_t *out);
