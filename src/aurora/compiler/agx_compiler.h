/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/isa/agx_minifloat.h"
#include "compiler/nir/nir.h"
#include "util/bitset.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_worklist.h"
#include "agx_compile.h"
#include "agx_opcodes.h"
#include "agx3_alu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* r0-r127 inclusive, as pairs of 16-bits, gives 256 registers */
#define AGX_NUM_REGS (256)


/* G17G/S native allocation ends at r125; r126/r127 are not GPRs. */
#define AGX3C_NUM_REGS (252)

/* G18G's ordinary register file ends at r125 (half 251). */
#define AGX3D_NUM_REGS (252)

/* Register budget, in halves, of M5 compute kernels that use native ray
 * traversal. Value from 7c91dddf53f (the M5 userspace snapshot), measured on
 * M5 hardware with the full-resolution RT workload: 160 halves was faster
 * than 128 and 192. Not derived; the snapshot records no numbers.
 */
#define AGX_M5_RT_REGISTER_BUDGET 160u
#define AGX_M5_RT_DEFAULT_REGISTER_BUDGET AGX_M5_RT_REGISTER_BUDGET

/* An M5 RT kernel keeps the 640-thread tier of the default budget when
 * register-allocator spilling (excluding mandatory NIR scratch below
 * spill_base_B) costs at most this many spill/fill operations, this many bytes
 * of allocator spill frame, and fewer than AGX_M5_RT_640_INNER_LOOP_SPILL_OPS
 * allocator ops inside an innermost loop; otherwise it retries at 176/184
 * halves (576 threads) and above.
 */
#define AGX_M5_RT_640_SPILL_OPS            24u
#define AGX_M5_RT_640_SCRATCH_B            32u
#define AGX_M5_RT_640_INNER_LOOP_SPILL_OPS 8u

/* An AGX3 RT kernel that keeps the default budget also tries these smaller
 * budgets, in order: 144 halves (704 threads), 128 halves (832 threads),
 * 112 halves (896 threads), and 104 halves (1024 threads).
 * It keeps each step that adds threads within the same allocator-only spill
 * bound, and stops at the first step that does not. The step from 144 to
 * MISS_BUDGET passes over the 768 threads of MID_BUDGET, so a kernel that
 * cannot hold the former tries the latter before it stops.
 */
#define AGX_M5_RT_STEP_UP_BUDGETS {144u, 128u, 112u, 104u}
#define AGX_M5_RT_STEP_UP_MISS_BUDGET 128u
#define AGX_M5_RT_STEP_UP_MID_BUDGET  136u

/* An RT kernel that ends at 640 threads or fewer, because every tighter budget
 * spills more than that bound, may still run at 832 threads if fewer than
 * LOOP_OPS of its allocator spills are in loops.
 * Straight-line spills run at most once per thread, while the extra
 * threads hide traversal and texture latency for the whole program. On M5 Max a
 * reflection kernel ran 15 % faster this way than at 576 threads with almost no
 * spills. Such kernels still have 8 or 9 spill ops in a traversal loop at this
 * point, which later rematerialization removes, so do not apply
 * INNER_LOOP_SPILL_OPS here. A kernel that spilled throughout its bounce loop
 * ran slower at each step down.
 *
 * With other registers the packer also waits for loads in other places. Do not
 * refuse the threads for a wait or two more in the loops of a large kernel:
 * allow one for each NATIVE_PER_LOOP_WAIT native instructions. A short kernel,
 * in which a loop can be most of the work, may add none.
 */
#define AGX_M5_RT_STRAIGHT_SPILL_BUDGET    128u
#define AGX_M5_RT_STRAIGHT_SPILL_BUDGETS   {128u, 136u, 144u, 160u}
#define AGX_M5_RT_STRAIGHT_SPILL_LOOP_OPS  16u
#define AGX_M5_RT_STRAIGHT_SPILL_SCRATCH_B 192u
#define AGX_M5_RT_STRAIGHT_SPILL_NATIVE_PER_LOOP_WAIT 4096u

/* An RT kernel of more than INSTRS instructions that still has SPILL_OPS
 * allocator spills with the largest budget keeps that budget. A smaller budget
 * spills more and so hardly ever wins, and each budget is a whole back end run
 * of ten seconds or more for a kernel of this size.
 */
#define AGX_RT_HOPELESS_INSTRS    65536u
#define AGX_RT_HOPELESS_SPILL_OPS 256u

/* Each optional whole-shader retry compiles the whole function (or shader)
 * again. Past this size one backend compile takes seconds, and a soft-fp64
 * ray-tracing kernel of 110,805 instructions went through nine of them. Keep
 * the first program instead; a refused first compile still retries. */
#define AGX_MAX_TRIAL_INSTRS 65536u

/* Shared per-shader speculative Tier-1 trial budget for large shaders.
 * Normal shaders (<= AGX_TRIAL_BUDGET_LARGE_INSTRS) keep the full search, and
 * mandatory refusal rescues (!compiled) are never throttled. Past the large
 * threshold, all nested outer retry layers (shifted_index, unroll_choice,
 * coarse_ubo / preamble_480, frag_sink, diamond_share, try_hoist_loops) and
 * inner function trials share one budget so a single 2k-10k-instruction looped
 * shader cannot multiply into 100+ backend RA/spill/pack compiles. */
#define AGX_TRIAL_BUDGET_LARGE_INSTRS        1536u
#define AGX_TRIAL_BUDGET_MEDIUM_LARGE_INSTRS 3072u
#define AGX_TRIAL_BUDGET_HUGE_INSTRS         8192u
#define AGX_MEDIUM_LARGE_SHADER_TOTAL_TRIALS 24u
#define AGX_MEDIUM_LARGE_SHADER_INNER_TRIALS 12u
#define AGX_LARGE_SHADER_TOTAL_TRIALS        18u
#define AGX_LARGE_SHADER_INNER_TRIALS        6u
#define AGX_LARGE_SHADER_OUTER_RETRIES       3u
#define AGX_HUGE_SHADER_TOTAL_TRIALS         12u
#define AGX_HUGE_SHADER_INNER_TRIALS         6u
#define AGX_HUGE_SHADER_OUTER_RETRIES        2u

/* Separate bounded inner-trial budget for moderate ray-traversal compute
 * shaders (<= AGX_TRIAL_BUDGET_RT_RESCUE_MAX_INSTRS, e.g. 5k-9.5k ray-tracing
 * kernels). Keeping RT rescue trials on their own counter prevents pre-NIR
 * hoist/window retries from starving NIR_PRESSURE_* and post-NIR 104-reg RT
 * occupancy recovery, while leaving all non-RT shaders and oversized (>12k)
 * RT compile bombs strictly on the tighter general Tier-1 caps. */
#define AGX_TRIAL_BUDGET_RT_RESCUE_MAX_INSTRS   12288u
#define AGX_TRIAL_BUDGET_RT_RESCUE_INNER_TRIALS 24u
#define AGX_TRIAL_BUDGET_RT_RESCUE_TOTAL_TRIALS 32u

static inline bool
agx_trial_budget_limits(unsigned instrs, unsigned *total_cap,
                        unsigned *inner_cap, unsigned *outer_cap)
{
   if (instrs <= AGX_TRIAL_BUDGET_LARGE_INSTRS)
      return false;

   if (instrs > AGX_TRIAL_BUDGET_HUGE_INSTRS) {
      if (total_cap)
         *total_cap = AGX_HUGE_SHADER_TOTAL_TRIALS;
      if (inner_cap)
         *inner_cap = AGX_HUGE_SHADER_INNER_TRIALS;
      if (outer_cap)
         *outer_cap = AGX_HUGE_SHADER_OUTER_RETRIES;
   } else if (instrs <= AGX_TRIAL_BUDGET_MEDIUM_LARGE_INSTRS) {
      /* Medium-large shaders (1537..3072 instrs, e.g. looped vertex shaders)
       * keep deeper inner occupancy-tier retries while outer retry layers stay
       * strictly bounded. */
      if (total_cap)
         *total_cap = AGX_MEDIUM_LARGE_SHADER_TOTAL_TRIALS;
      if (inner_cap)
         *inner_cap = AGX_MEDIUM_LARGE_SHADER_INNER_TRIALS;
      if (outer_cap)
         *outer_cap = AGX_LARGE_SHADER_OUTER_RETRIES;
   } else {
      if (total_cap)
         *total_cap = AGX_LARGE_SHADER_TOTAL_TRIALS;
      if (inner_cap)
         *inner_cap = AGX_LARGE_SHADER_INNER_TRIALS;
      if (outer_cap)
         *outer_cap = AGX_LARGE_SHADER_OUTER_RETRIES;
   }
   return true;
}

static inline bool
agx_trial_budget_rt_rescue_eligible(unsigned fn_instrs, unsigned shader_instrs)
{
   const unsigned max_instrs = MAX2(shader_instrs, fn_instrs);
   return fn_instrs <= AGX_TRIAL_BUDGET_RT_RESCUE_MAX_INSTRS &&
          max_instrs <= AGX_TRIAL_BUDGET_RT_RESCUE_MAX_INSTRS;
}

static inline bool
agx_trial_budget_inner_allowed(unsigned fn_instrs, unsigned shader_instrs,
                               unsigned fn_general_trials,
                               unsigned fn_rt_rescue_trials,
                               unsigned total_general_trials,
                               unsigned total_rt_rescue_trials, bool rt_rescue)
{
   const unsigned max_instrs = MAX2(shader_instrs, fn_instrs);

   if (rt_rescue && agx_trial_budget_rt_rescue_eligible(fn_instrs, max_instrs)) {
      if (max_instrs <= AGX_TRIAL_BUDGET_LARGE_INSTRS)
         return true;
      return fn_rt_rescue_trials < AGX_TRIAL_BUDGET_RT_RESCUE_INNER_TRIALS &&
             total_rt_rescue_trials < AGX_TRIAL_BUDGET_RT_RESCUE_TOTAL_TRIALS;
   }

   unsigned inner_cap = 0u;
   if (agx_trial_budget_limits(fn_instrs, NULL, &inner_cap, NULL) &&
       fn_general_trials >= inner_cap)
      return false;

   unsigned total_cap = 0u;
   if (agx_trial_budget_limits(max_instrs, &total_cap, NULL, NULL) &&
       total_general_trials >= total_cap)
      return false;

   return true;
}

/* Visit budget for agx_spill()'s loop-header dry-run analysis. Deeply nested
 * loops (>= AGX_SPILL_HDR_DRY_RUN_NESTED_THRESHOLD enclosed loop headers) and
 * oversized shaders (> AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_BLOCKS blocks or >
 * AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_INSTRS instructions) keep the tight caps so
 * compile bombs cannot spend hundreds of milliseconds repeating min_algorithm()
 * dry-runs. Moderate shaders with shallow/sibling sub-loops (e.g. primary RT
 * loops enclosing a handful of traversal/material loops) get a wider, strictly
 * bounded dry-run budget so loop-header spill pruning and promotion still run. */
#define AGX_SPILL_HDR_DRY_RUN_NESTED_THRESHOLD        8u
#define AGX_SPILL_HDR_DRY_RUN_NESTED_UNKNOWN          UINT32_MAX
#define AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_BLOCKS       1280u
#define AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_INSTRS       28672u
#define AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_LOOP_BLOCKS  128u
#define AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_LOOP_INSTRS  4096u
#define AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_BLOCKS       512u
#define AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_INSTRS       16384u
#define AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_BLOCKS         512u
#define AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_INSTRS         16384u
#define AGX_SPILL_HDR_DRY_RUN_MAX_BLOCKS              1280u
#define AGX_SPILL_HDR_DRY_RUN_MAX_INSTRS              32768u

static inline unsigned
agx_spill_hdr_dry_run_nested_loops(const uint32_t *loop_hdrs_prefix,
                                   unsigned hdr_idx, unsigned last_idx)
{
   /* Fail closed when the prefix array is unavailable (OOM) or invalid. */
   if (!loop_hdrs_prefix || last_idx < hdr_idx)
      return AGX_SPILL_HDR_DRY_RUN_NESTED_UNKNOWN;

   const uint32_t start = loop_hdrs_prefix[hdr_idx + 1u];
   const uint32_t end = loop_hdrs_prefix[last_idx + 1u];
   if (end < start)
      return AGX_SPILL_HDR_DRY_RUN_NESTED_UNKNOWN;
   return end - start;
}

static inline bool
agx_spill_hdr_dry_run_allowed_ex(unsigned loop_blocks, unsigned loop_instrs,
                                 unsigned nested_loops, unsigned shader_blocks,
                                 unsigned shader_instrs, unsigned blocks_used,
                                 unsigned instrs_used)
{
   const bool restricted =
      nested_loops >= AGX_SPILL_HDR_DRY_RUN_NESTED_THRESHOLD ||
      shader_blocks > AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_BLOCKS ||
      shader_instrs > AGX_SPILL_HDR_DRY_RUN_MAX_SHADER_INSTRS;
   const unsigned max_loop_blocks =
      restricted ? AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_LOOP_BLOCKS
                 : AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_BLOCKS;
   const unsigned max_loop_instrs =
      restricted ? AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_LOOP_INSTRS
                 : AGX_SPILL_HDR_DRY_RUN_MAX_LOOP_INSTRS;
   const unsigned max_blocks = restricted ? AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_BLOCKS
                                          : AGX_SPILL_HDR_DRY_RUN_MAX_BLOCKS;
   const unsigned max_instrs = restricted ? AGX_SPILL_HDR_DRY_RUN_NESTED_MAX_INSTRS
                                          : AGX_SPILL_HDR_DRY_RUN_MAX_INSTRS;

   return loop_blocks <= max_loop_blocks && loop_instrs <= max_loop_instrs &&
          blocks_used <= max_blocks &&
          loop_blocks <= max_blocks - blocks_used &&
          instrs_used <= max_instrs && loop_instrs <= max_instrs - instrs_used;
}

static inline bool
agx_spill_hdr_dry_run_allowed(unsigned loop_blocks, unsigned loop_instrs,
                              unsigned blocks_used, unsigned instrs_used)
{
   return agx_spill_hdr_dry_run_allowed_ex(loop_blocks, loop_instrs, 0u, 0u, 0u,
                                           blocks_used, instrs_used);
}

struct agx_shader_info;
bool agx_m5_compute_retry_needed(bool rt, unsigned tier,
                                 const struct agx_shader_info *current);
bool agx_m5_compute_retry_worthwhile(bool rt, unsigned tier,
                                     const struct agx_shader_info *current,
                                     const struct agx_shader_info *trial);
bool agx_m5_rt_step_up_worthwhile(const struct agx_shader_info *current,
                                  const struct agx_shader_info *trial);
unsigned agx_m5_rt_next_step_up_budget(unsigned budget, bool kept);
bool agx_rt_budget_hopeless(const struct agx_shader_info *info);
bool agx_rt_straight_spill_needed_for_budget(
   const struct agx_shader_info *current, unsigned budget);
bool agx_rt_straight_spill_worthwhile_for_budget(
   const struct agx_shader_info *current, const struct agx_shader_info *trial,
   unsigned budget);
bool agx_rt_straight_spill_needed(const struct agx_shader_info *current);
bool agx_rt_straight_spill_worthwhile(const struct agx_shader_info *current,
                                      const struct agx_shader_info *trial);
bool agx_m5_sample_batch_worthwhile(const struct agx_shader_info *current,
                                    const struct agx_shader_info *trial);
bool agx_post_nir_rt_step_up_worthwhile(const struct agx_shader_info *current,
                                        const struct agx_shader_info *trial);
bool agx_m5_rt_fixed_frame_remat_fits(const struct agx_shader_info *base,
                                      const struct agx_shader_info *cand,
                                      unsigned target);

/* On wide-file static-TPS targets (AGX3C/AGX3D), sampled fragment shaders
 * landing well above 192 halves (232/248 -> 448/384 threads/core) can trade
 * tightly bounded straight-line static TPS spills (strictly zero in-loop
 * spills) for a large resident-thread step (>= +33%) after zero-spill NIR
 * sinking, remat, hoist capping, and latency-hiding recovery finish, while
 * preserving baseline texture/memory overlap and trying gentlest budgets first
 * (192 -> 184 -> 160 halves -> 512 / 576 / 640 threads/core).
 */
#define AGX_SAMPLED_FRAG_CLIFF_MIN_GPRS              192u
#define AGX_SAMPLED_FRAG_CLIFF_MIN_TEX_OPS           4u
#define AGX_SAMPLED_FRAG_CLIFF_MAX_SCRATCH_B         192u
#define AGX_SAMPLED_FRAG_CLIFF_MAX_ADDED_B           160u
#define AGX_SAMPLED_FRAG_CLIFF_MAX_ADDED_OPS         96u
#define AGX_SAMPLED_FRAG_CLIFF_MAX_ADDED_OPS_PER_TEX 3u

bool agx_sampled_frag_cliff_needed(const struct agx_shader_info *current,
                                   const struct agx_shader_key *key);
bool agx_sampled_frag_cliff_worthwhile(const struct agx_shader_info *current,
                                       const struct agx_shader_info *trial,
                                       unsigned budget);

/* Register budget, in halves, of AGX3B (G17P) compute kernels that use native
 * ray traversal: 144 halves admits 704 resident threads/core (vs 512 at 192
 * halves, +37.5% resident waves) to hide BVH traversal latency.
 */
#define AGX_AGX3B_RT_REGISTER_BUDGET 144u

/* u0-u255 inclusive, as pairs of 16-bits */
#define AGX_NUM_UNIFORMS (512)

/* Where an AGX3 fragment shader's uniforms must end. A spilling epilog places
 * its eMRT heap pointer after them, and the spill store's heap operand names
 * uniform halves up to 252 (agx3_tex_plain_uniform64). */
#define AGX3_FRAGMENT_UNIFORM_END (252)

/* Representable spill-slot bitfield capacity in agx_index::reg (8192 halves =
 * 16 KiB). Actual RA spill allocation is bounded per-target and per-stage in
 * agx_register_allocate.c; AGX2 defaults to AGX2_MAX_SPILL_SLOTS (4 KiB) when
 * max_scratch_B is unset and honors larger max_scratch_B up to
 * AGX_NUM_MODELED_REGS within its 64 KiB immediate stack offset ceiling.
 */
#define AGX_NUM_MODELED_REGS_LOG2 (13)
#define AGX_NUM_MODELED_REGS      (1 << AGX_NUM_MODELED_REGS_LOG2)
#define AGX2_MAX_SPILL_SLOTS      (2048)

/* Limit on number of sources for non-phi instructions */
#define AGX_MAX_NORMAL_SOURCES (16)

enum agx_index_type {
   AGX_INDEX_NULL = 0,
   AGX_INDEX_NORMAL = 1,
   AGX_INDEX_IMMEDIATE = 2,
   AGX_INDEX_UNIFORM = 3,
   AGX_INDEX_REGISTER = 4,
   AGX_INDEX_UNDEF = 5,
   /* Post-RA value in the sampler-private file, independent of GPRs. */
   AGX_INDEX_RESOURCE = 6,
};

enum agx_size { AGX_SIZE_16 = 0, AGX_SIZE_32 = 1, AGX_SIZE_64 = 2 };

static inline unsigned
agx_size_align_16(enum agx_size size)
{
   switch (size) {
   case AGX_SIZE_16:
      return 1;
   case AGX_SIZE_32:
      return 2;
   case AGX_SIZE_64:
      return 4;
   }

   UNREACHABLE("Invalid size");
}

/* Keep synced with hash_index */
typedef struct {
   /* Sufficient for as many SSA values, immediates, and uniforms as we need. */
   uint32_t value;

   /* Indicates that this source kills the referenced value (because it is the
    * last use in a block and the source is not live after the block). Set by
    * liveness analysis.
    */
   bool kill : 1;

   /* Cache hints */
   bool cache   : 1;
   bool discard : 1;

   /* src - float modifiers */
   bool abs : 1;
   bool neg : 1;

   /* Register class */
   bool memory : 1;

   unsigned channels_m1     : 3;
   enum agx_size size       : 2;
   enum agx_index_type type : 3;

   /* If has_reg is set (during register allocation), the register assigned to
    * this SSA value This is used with NORMAL. Contrast REGISTER which uses
    * value instead.
    *
    * TODO: Unify.
    */
   unsigned reg : AGX_NUM_MODELED_REGS_LOG2;
   bool has_reg     : 1;
   unsigned padding : 4;
} agx_index;
static_assert(sizeof(agx_index) == 8, "packed");

static inline unsigned
agx_channels(agx_index idx)
{
   return idx.channels_m1 + 1;
}

static inline unsigned
agx_index_size_16(agx_index idx)
{
   return agx_size_align_16(idx.size) * agx_channels(idx);
}

static inline agx_index
agx_get_vec_index(unsigned value, enum agx_size size, unsigned channels)
{
   return (agx_index){
      .value = value,
      .channels_m1 = channels - 1,
      .size = size,
      .type = AGX_INDEX_NORMAL,
   };
}

static inline agx_index
agx_get_index(unsigned value, enum agx_size size)
{
   return agx_get_vec_index(value, size, 1);
}

static inline agx_index
agx_immediate(uint32_t imm)
{
   assert(imm < (1 << 16) && "overflowed immediate");

   return (agx_index){
      .value = imm,
      .size = AGX_SIZE_16,
      .type = AGX_INDEX_IMMEDIATE,
   };
}

static inline agx_index
agx_immediate32(uint32_t imm)
{
   return (agx_index){
      .value = imm,
      .size = AGX_SIZE_32,
      .type = AGX_INDEX_IMMEDIATE,
   };
}

static inline agx_index
agx_immediate_f(float f)
{
   assert(agx_minifloat_exact(f));
   return agx_immediate(agx_minifloat_encode(f));
}

/* in half-words, specify r0h as 1, r1 as 2... */
static inline agx_index
agx_register(uint32_t imm, enum agx_size size)
{
   assert(imm < AGX_NUM_REGS);

   return (agx_index){
      .value = imm,
      .size = size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_memory_register(uint32_t imm, enum agx_size size)
{
   return (agx_index){
      .value = imm,
      .memory = true,
      .size = size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_register_like(uint32_t imm, agx_index like)
{
   return (agx_index){
      .value = imm,
      .memory = like.memory,
      .channels_m1 = like.channels_m1,
      .size = like.size,
      .type = AGX_INDEX_REGISTER,
   };
}

static inline agx_index
agx_as_register(agx_index x)
{
   assert(x.has_reg);
   return agx_register_like(x.reg, x);
}

static inline agx_index
agx_undef(enum agx_size size)
{
   return (agx_index){
      .size = size,
      .type = AGX_INDEX_UNDEF,
   };
}

/* Also in half-words */
static inline agx_index
agx_uniform(uint32_t imm, enum agx_size size)
{
   assert(imm < AGX_NUM_UNIFORMS);

   return (agx_index){
      .value = imm,
      .size = size,
      .type = AGX_INDEX_UNIFORM,
   };
}

static inline agx_index
agx_null()
{
   return (agx_index){.type = AGX_INDEX_NULL};
}

static inline agx_index
agx_zero()
{
   return agx_immediate(0);
}

/* IEEE 754 additive identity -0.0, stored as an 8-bit AGX minifloat: mantissa
 * = exponent = 0, sign bit set */

static inline agx_index
agx_negzero()
{
   return agx_immediate(0x80);
}

static inline agx_index
agx_abs(agx_index idx)
{
   idx.abs = true;
   idx.neg = false;
   return idx;
}

static inline agx_index
agx_neg(agx_index idx)
{
   idx.neg ^= true;
   return idx;
}

/* Replaces an index, preserving any modifiers */

static inline agx_index
agx_replace_index(agx_index old, agx_index replacement)
{
   replacement.abs = old.abs;
   replacement.neg = old.neg;
   return replacement;
}

static inline bool
agx_is_null(agx_index idx)
{
   return idx.type == AGX_INDEX_NULL;
}

/* Compares equivalence as references */

static inline bool
agx_is_equiv(agx_index left, agx_index right)
{
   return (left.type == right.type) && (left.value == right.value);
}

enum ra_class {
   /* General purpose register */
   RA_GPR,

   /* Memory, used to assign stack slots */
   RA_MEM,

   /* Keep last */
   RA_CLASSES,
};

static inline enum ra_class
ra_class_for_index(agx_index idx)
{
   return idx.memory ? RA_MEM : RA_GPR;
}

enum agx_icond {
   AGX_ICOND_UEQ = 0,
   AGX_ICOND_ULT = 1,
   AGX_ICOND_UGT = 2,
   /* unknown */
   AGX_ICOND_SEQ = 4,
   AGX_ICOND_SLT = 5,
   AGX_ICOND_SGT = 6,
   /* unknown */
};

enum agx_fcond {
   AGX_FCOND_EQ = 0,
   AGX_FCOND_LT = 1,
   AGX_FCOND_GT = 2,
   AGX_FCOND_LTN = 3,
   /* unknown */
   AGX_FCOND_GE = 5,
   AGX_FCOND_LE = 6,
   AGX_FCOND_GTN = 7,
};

enum agx_round {
   AGX_ROUND_RTZ = 0,
   AGX_ROUND_RTE = 1,
};

enum agx_convert {
   AGX_CONVERT_U8_TO_F = 0,
   AGX_CONVERT_S8_TO_F = 1,
   AGX_CONVERT_F_TO_U16 = 4,
   AGX_CONVERT_F_TO_S16 = 5,
   AGX_CONVERT_U16_TO_F = 6,
   AGX_CONVERT_S16_TO_F = 7,
   AGX_CONVERT_F_TO_U32 = 8,
   AGX_CONVERT_F_TO_S32 = 9,
   AGX_CONVERT_U32_TO_F = 10,
   AGX_CONVERT_S32_TO_F = 11
};

enum agx_lod_mode {
   AGX_LOD_MODE_AUTO_LOD = 0,
   AGX_LOD_MODE_AUTO_LOD_BIAS_UNIFORM = 1,
   AGX_LOD_MODE_LOD_MIN_UNIFORM = 2,
   AGX_LOD_MODE_AUTO_LOD_BIAS = 5,
   AGX_LOD_MODE_LOD_GRAD = 4,
   AGX_LOD_MODE_LOD_MIN = 6,
   AGX_LOD_MODE_AUTO_LOD_BIAS_MIN_UNIFORM = 9,
   AGX_LOD_MODE_LOD_GRAD_MIN = 12,
   AGX_LOD_MODE_AUTO_LOD_BIAS_MIN = 13,
};

/* Forward declare for branch target */
struct agx_block;

/* Keep synced with hash_instr */
typedef struct {
   /* Must be first */
   struct list_head link;

   /* The sources list. */
   agx_index *src;

   /* Data flow */
   agx_index *dest;

   enum agx_opcode op;

   uint8_t nr_dests;
   uint8_t nr_srcs;

   /* TODO: More efficient */
   union {
      enum agx_icond icond;
      enum agx_fcond fcond;
   };

   union {
      uint64_t imm;
      uint32_t writeout;
      uint32_t truth_table;
      uint32_t matrix_type;
      uint32_t component;
      uint32_t channels;
      uint32_t bfi_mask;
      uint16_t pixel_offset;
      uint16_t zs;
      int16_t stack_size;
      enum agx_sr sr;
      enum agx_round round;
      enum agx_atomic_opc atomic_opc;
      enum agx_lod_mode lod_mode;
      enum agx_simd_op simd_op;
      struct agx_block *target;

      /* As a special case to workaround ordering issues when translating phis,
       * if nr_srcs == 0 and the opcode is PHI, points to the NIR phi.
       */
      nir_phi_instr *phi;
   };

   /* For local access */
   enum agx_format format;

   /* Number of nested control flow layers to jump by. TODO: Optimize */
   uint32_t nest;

   /* Invert icond/fcond */
   bool invert_cond : 1;

   /* if_*cmp/else_*cmp of a NIR if whose condition is the same for every lane
    * of the subgroup. */
   bool uniform_cond : 1;

   /* if_*cmp/else_*cmp whose arm is provably empty (EXEC == 0) for at least
    * half of the workgroup's subgroups (e.g. cooperative tile-load tail). */
   bool likely_empty_exec : 1;

   /* jmp_exec_none_after targeting a loop footer's exit pop (AGX3
    * loop_exit_offset) rather than the block's final instruction. */
   bool loop_exit : 1;

   /*
    * G17P carries a texture coordinate offset as an immediate field in the
    * sample instruction (f43), while the depth comparator is a staged
    * register. agx_emit_tex() cannot hand the packer both through src[5],
    * which is one operand, so the offset rides here instead.
    *
    * Signed x/y/z nibbles, exactly as agx_nir_lower_texture()
    * packs nir_tex_src_offset. Only meaningful when `offset` is set.
    *
    * NOTE: agx_opt_cse.c's instrs_equal() is hand-written and enumerates
    * fields one at a time. This field is compared there. Anything added
    * beside it must be too, or two samples differing only in their offset
    * will CSE into one.
    */
   uint16_t offset_xyz;

   /* TODO: Handle tex ops more efficient */
   enum agx_dim dim       : 4;
   bool offset            : 1;
   bool shadow            : 1;
   bool query_lod         : 1;
   bool sparse            : 1;
   enum agx_gather gather : 3;

   /* TODO: Handle tilebuffer ops more efficient */
   bool explicit_coords : 1;

   /* AGX3B: this ld_tile is PIXINFO (nir_intrinsic_load_sample_groups_agx).
    * Its source is the coverage word and its 16-bit destination the packed
    * sample groups. It names no target bytes: the tile protocols give it the
    * colour transaction of a first read, and nothing else. */
   bool sample_groups : 1;

   /* Logical attachment identity, independent of the physical pixel_offset. */
   uint8_t colour_target;

   /* TODO: Handle iter ops more efficient */
   enum agx_interpolation interpolation : 2;
   bool perspective                    : 1;

   /* TODO: Handle loads more efficiently */
   bool coherent : 1;
   /* M5 image load from memory no store of this shader can write (NIR
    * ACCESS_CAN_REORDER and ACCESS_RESTRICT, not coherent): the M5 copy
    * schedule may move it across memory stores. */
   bool memory_can_reorder : 1;
   /* Device load that may execute where the program would not have reached
    * it (NIR ACCESS_CAN_SPECULATE, not coherent). */
   bool memory_can_speculate : 1;
   /* AGX3 memory index scale excludes the access-format size. */
   bool memory_index_is_bytes : 1;
   /* Raw subword memory elements use packed payloads (device loads use
    * 32-bit SSA words; byte stores and shared loads use 16-bit halves). */
   bool memory_is_packed : 1;
   /* AGX3C device memory: signed byte offset added after scaling the index. */
   int16_t memory_byte_offset;

   /* Explicit AGX3 SCS load semantics.  These stay on the internal SCS pseudo
    * and are never inferred from generic memory IR. */
   bool scs_zero_extend : 1;
   bool scs_c_load_marker : 1;
   bool scs_c_status_load : 1;
   bool scs_rt_wait : 1;
   bool scs_rt_completion : 1;
   uint8_t scs_address_selector;

   /* Final st_vary op */
   bool last : 1;

   /* Shift for a bitwise or memory op (conflicts with format for memory ops) */
   unsigned shift : 4;

   /* Scoreboard index, 0 or 1. Leave as 0 for instructions that do not require
    * scoreboarding (everything but memory load/store and texturing). */
   unsigned scoreboard : 1;

   /* NIR permits either sign for a zero result of this floating add. */
   bool no_signed_zero : 1;

   /* NIR forbids contracting this floating operation with a consumer (e.g.
    * SPIR-V NoContraction / nir_fp_exact); keep the intermediate f32 rounding
    * step instead of fusing into a direct-to-bf16 instruction. */
   bool no_contraction : 1;

   /* NIR forbids algebraic reassociation or Inf/NaN-changing rewrites on this
    * floating add, multiply, FMA, or comparison (nir_fp_no_reassoc,
    * nir_fp_no_transform, nir_fp_preserve_inf, or nir_fp_preserve_nan). */
   bool no_reassoc : 1;

   /* An f32-to-f16 narrowing (FADD of exact -0.0 into a 16-bit destination,
    * from nir_op_f2f16_rtz) that rounds toward zero instead of to nearest
    * even. The packer sets field 15 of the f32add for it, and no pass may
    * fuse it into its producer or merge it with a round-to-nearest-even
    * narrowing. This is not `round`: that shares a union with `imm`, and
    * AGX_ROUND_RTZ is 0, so every zero-initialised narrowing would read as
    * toward zero. */
   bool round_toward_zero : 1;

   /* FCMPSEL: a selected immediate was folded as a minifloat by the optimizer
    * (AGX3C 32-bit fself or AGX3B tied min/max), rather than raw integer bits. */
   bool fcmpsel_minifloat_select : 1;

   /* Output modifiers */
   bool saturate : 1;
   unsigned mask : 4;

   /* G17P implicit fragment samples do not copy their coordinates into the
    * texture staging file after the arithmetic is complete.  Apple's compiler
    * writes the final scalar operations directly to staging so helper lanes
    * survive an odd-aligned hardware scissor.  The pre-RA sink pass marks the
    * two scalar producers and their consuming sample here; the packer assigns
    * their shared scoreboard slot after physical register allocation. */
   bool agx3_tex_coord_stage : 1;
   uint8_t agx3_tex_coord_component : 3;
   bool agx3_tex_coord_start : 1;
   bool agx3_tex_coords_staged : 1;
   bool agx3_inline_stage : 1;
   bool agx3_cube_scalar_coords  : 1;

   /* M5 texel fetch or 2D sample with independent scalar coordinates:
    * src[0] is x, src[6] is y and src[7] is the sample index of a
    * multisampled read or the layer of an array read (null otherwise).
    * AGX3C can take immediate zero for a standalone array layer. The
    * staging COPYs read each component where it lives, so no contiguous
    * coordinate vector has to be collected for the read. */
   bool agx3_split_coords : 1;

   /* 32-bit right shift (BFEIL with zero base/mask, or ASR) whose dynamic
    * shift amount was proven in NIR to be 0 or 16. */
   bool shift_amount_zero_or_16 : 1;

   /* Second IADD of a clamped 32-bit index << 5 with no unsigned wrap. */
   bool bounded_stride : 1;

   /* AGX3 image write with independent scalar data and/or coordinates.
    * imgwci reads both from its staging bank, and one COPY per component
    * fills that bank, so neither needs a contiguous register vector. With
    * agx3_split_write_data, src[0] is red and src[5..7] are green, blue and
    * alpha. With agx3_split_write_coords, src[1] is x, src[8] is y and src[9]
    * is z or the layer (null for a 2D write). Either flag gives the write
    * AGX3_SPLIT_WRITE_SRCS sources; the ones it does not use are null. */
   bool agx3_split_write_data : 1;
   bool agx3_split_write_coords : 1;

} agx_instr;

#define AGX3_SPLIT_WRITE_SRCS 10

static inline uint32_t
agx_texture_resource(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->nr_srcs &&
          I->src[0].type == AGX_INDEX_RESOURCE ? I->src[0].value : 0;
}

static inline bool
agx_is_texture_publication(const agx_instr *I)
{
   return I->op == AGX_OPCODE_PUBLISH_TEXTURE_AGX3 ||
          I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3;
}

static inline bool
agx_is_array_publication(const agx_instr *I)
{
   return I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
          I->dim == AGX_DIM_2D_ARRAY;
}

static inline bool
agx_is_zero_layer_array_publication(const agx_instr *I)
{
   return agx_is_array_publication(I) && I->nr_srcs == 3;
}

static inline bool
agx_is_reg_layer_array_publication(const agx_instr *I)
{
   return agx_is_array_publication(I) && I->nr_srcs == 4;
}

/* Whether the target supports prepacked 32-bit sampler level/bias words
 * (AGX_TEXTURE_FLAG_LEVEL_WORD) staged directly at bank + 6 via
 * copy_uniform/clr/ldimm/copy. G18G (emit_agx3d) keeps its own sampler layout. */
static inline bool
agx3_supports_level_word(const struct agx_device_key *dev)
{
   return dev->encoding == AGX_ISA_ENCODING_AGX3B ||
          (dev->encoding == AGX_ISA_ENCODING_AGX3C && !dev->emit_agx3d);
}

/* Whether an AGX3B / non-G18G AGX3C 2D/3D sample, plain or of layer 0, takes
 * its level or bias from the finished word at bank + 6
 * (AGX_TEXTURE_FLAG_LEVEL_WORD), or a publication's third source is that word.
 * The publication has the shape of a 2D array's in both cases. */
static inline bool
agx3b_has_level_word(const agx_instr *I)
{
   return I->memory_is_packed &&
          ((I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
            (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
             I->dim == AGX_DIM_3D)) ||
           (I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
            (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY)));
}

static inline uint32_t
agx_publication_resource(const agx_instr *I)
{
   return agx_is_texture_publication(I) ? I->imm : 0;
}

static inline bool
agx_is_vertex_store(const agx_instr *I)
{
   return I->op == AGX_OPCODE_ST_VARY ||
          I->op == AGX_OPCODE_ST_VARY_MUL_AGX3 ||
          I->op == AGX_OPCODE_ST_VARY_FMA_AGX3;
}

static inline bool
agx_is_shuffle(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
      return true;
   default:
      return false;
   }
}

static inline void
agx_replace_src(agx_instr *I, unsigned src_index, agx_index replacement)
{
   I->src[src_index] = agx_replace_index(I->src[src_index], replacement);
}

struct agx_block;

struct agx_live_out_reg {
   uint32_t ssa;
   uint16_t reg;
   uint8_t cls;
};

typedef struct agx_block {
   /* Link to next block. Must be first */
   struct list_head link;

   /* List of instructions emitted for the current block */
   struct list_head instructions;

   /* Index of the block in source order */
   unsigned index;

   /* Control flow graph */
   struct agx_block *successors[2];
   struct util_dynarray predecessors;
   bool unconditional_jumps;

   /* Could there be masked execution? */
   bool divergent;

   /* Some enclosing if or loop may diverge within the subgroup (NIR
    * divergence analysis on AGX3; equal to divergent on AGX2). Used only for
    * register-cache discard hints.
    */
   bool cf_divergent;

   /* Liveness analysis results */
   struct u_sparse_bitset live_in;
   struct u_sparse_bitset live_out;

   BITSET_DECLARE(reg_live_in, AGX_NUM_REGS);
   BITSET_DECLARE(reg_live_out, AGX_NUM_REGS);

   /* For visited blocks during register assignment and live-out registers, the
    * mapping of registers to SSA names at the end of the block. Only RA_GPR
    * uses the dense table; live_out_regs stores the compact list for both
    * classes so reserve_live_in() runs in O(|live_out|) instead of scanning
    * the full RA_MEM spill-slot domain.
    */
   uint32_t *reg_to_ssa_out[2];
   struct agx_live_out_reg *live_out_regs;
   uint32_t nr_live_out_regs;

   /* Is this block a loop header? If not, all of its predecessors precede it in
    * source order.
    */
   bool loop_header;

   /* Set by agx_ilp_schedule() when a block was scheduled with an explicit
    * live-width or pressure/sample load budget so agx_hoist_loads() preserves it. */
   bool no_hoist_loads;
   /* Set by agx_ilp_schedule() when a block's texture samples were batch-scheduled
    * without load hoisting so agx_hoist_loads() preserves sample order while still
    * hoisting device loads. */
   bool no_hoist_tex;
   /* Set by agx_pressure_schedule() when batched wide device-load slicing won
    * for this block so agx_ilp_schedule() preserves its device-load overlap. */
   bool dev_load_sliced;

   /* Offsets of the block in the emitted binary.  On AGX3, loop_exit_offset
    * names the first CNDEND after a loop backedge, before any enclosing-scope
    * CNDENDs that happen to share the block. */
   off_t offset, last_offset, loop_exit_offset;

   /** Available for passes to use for metadata */
   uint8_t pass_flags;
} agx_block;

/* Transient scoreboard trace for comparing straight-line vertex programs.
 * Positions are byte offsets at emission, then native instruction indices.
 */
struct agx_vs_event {
   unsigned pos;
   uint16_t op;
   uint8_t slot, wait;
};

struct agx_vs_schedule {
   struct agx_vs_event *events;
   unsigned count;
   bool indexed;
};

bool agx_vs_preserves_loads(const struct agx_vs_schedule *base,
                            const struct agx_vs_schedule *trial);
unsigned agx3c_vertex_remat_target(const struct agx_shader_info *info);
bool agx3c_vertex_remat_better(const struct agx_shader_info *base,
                               const struct agx_shader_info *trial);
bool agx_ray_trial_better(const struct agx_shader_info *base,
                          const struct agx_shader_info *trial);

/* How the AGX3 packer lets a loop's breaks leave it (agx3_slot_core.h). */
enum agx3_break_joins {
   /* Join a break's state into its loop's pop where that gains something
    * (agx3_break_keeps_state()), drain it otherwise. */
   AGX3_BREAKS_JOIN_GAINFUL = 0,
   AGX3_BREAKS_JOIN_ALL,
   AGX3_BREAKS_DRAIN,
};

typedef struct {
   nir_shader *nir;
   mesa_shader_stage stage;
   struct util_dynarray collect_split_hints;
   bool is_preamble;
   bool has_preamble;
   bool uniforms_written;
   /* The spiller reloaded a value by repeating its device load */
   bool spilled_by_load;
   unsigned scratch_size_B;
   /* The input mask/compact ranks are frozen before native import selection.
    * Later DCE may remove a read without changing this external interface. */
   bool agx3_cprog_inputs_lowered;

   /* AGX3b: thread-private storage half a returned device atomic publishes
    * its old value to, above the spill frame.
    */
   unsigned agx3_atomic_return_tps_half;

   struct list_head blocks; /* list of agx_block */
   struct agx_shader_info *out;
   struct agx_shader_key *key;

   /* Maximum block index */
   unsigned num_blocks;

   /* For creating temporaries */
   unsigned alloc;

   /* Does the shader statically use scratch memory? */
   bool any_scratch;

   /* Interlock waits guard memory, not the tilebuffer, so keep them. */
   bool any_interlock;

   /* On AGX3, whether begin_invocation_interlock must acquire class 1
    * alongside pair 0 (0xd) because a depth/stencil or testing sample-mask
    * update runs after the interlock (in this part or in a linked epilog). */
   bool agx3_interlock_needs_class1;

   /* Mask of pixel fences we've definitely already waited for. */
   uint16_t already_pixel_waited;

   /* Tile stores a multisample reload background has left before it releases
    * the colour class (agx_background_holds_colour); -1 once it is known not
    * to hold it. */
   int background_stores_left;

   /* G17P depth/stencil writes not yet emitted. Every sample's write shares
    * one class-1 transaction, released after the last. */
   unsigned zs_writes_left;

   /* The first coverage update in an explicit-early fragment is the one
    * per-pixel Z/S test.  It has a distinct G17P acquire/retain protocol. */
   bool force_early_tests_pending;

   /* Has r0l been zeroed yet due to control flow? */
   bool any_cf;

   /* Do we need a reserved zero register throughout the program to handle
    * quad-divergent shuffle?
    */
   bool any_quad_divergent_shuffle;

   /* Number of nested control flow structures within the innermost loop. Since
    * NIR is just loop and if-else, this is the number of nested if-else
    * statements in the loop */
   unsigned loop_nesting;

   /* Total nesting across all loops, to determine if we need push_exec */
   unsigned total_nesting;

   /* Enclosing ifs/loops that may diverge; see agx_block::cf_divergent. */
   unsigned divergent_nesting;

   /* True if a nir_jump_halt (agx_stop) executed inside divergent control flow,
    * so subsequent blocks may have permanently inactive lanes even after
    * divergent_nesting returns to zero. */
   bool has_divergent_halt;

   /* During instruction selection, for inserting control flow */
   agx_block *current_block;
   agx_block *break_block;
   agx_block *after_block;
   agx_block **indexed_nir_blocks;
   unsigned num_indexed_nir_blocks;

   /* During instruction selection, map from vector agx_index to its scalar
    * components, populated by a split. */
   struct hash_table_u64 *allocated_vec;

   /* During instruction selection, preloaded values or NULL if it hasn't been
    * preloaded.
    */
   agx_index preloaded[AGX_NUM_REGS];

   /* AGX3B pixel-centre 1/W, computed once in the start block. */
   agx_index agx3_center_rcp_w;

   /* AGX_G17P_SR32_PIXEL_COORD: the 32-bit native pixel-coordinate special
    * registers read by load_pixel_coord and the 16-bit halves NIR sees, so a
    * zero extension of a half can reuse the register (Apple reads SR80/81 as
    * zero-extended 32-bit values: native fragment 0x40/0x48 feed 32-bit XORs
    * directly). Null unless the pixel coordinate was loaded. */
   agx_index agx3_pixel_coord_native[2];
   agx_index agx3_pixel_coord_half[2];

   /* AGX_G17P_SHARED_RHW: the centre-interpolated projective 1/W computed in
    * the entry block by the first perspective input load, reused by later
    * loads instead of a fresh RHW f32interp + f32rcp pair. Null until then. */

   /* Beginning of our stack allocation used for spilling, below that is
    * NIR-level scratch.
    */
   unsigned spill_base_B;
   unsigned m5_rt_register_budget;
   unsigned frag_register_budget;
   unsigned ra_file_alignment;

   /* The program has spill slots. On AGX2 (and on AGX3 retries after a failed
    * allocation), RA also reserves a register prefix for memory parallel
    * copies (agx_has_spill_pcopy_prefix()). */
   bool has_spill_pcopy_reserved;

   /* Restore the reserved spill parallel-copy prefix on AGX3 retries so an
    * edge with no free aligned 32-bit pair falls back to the full budget with
    * the prefix before cutting the register budget. */
   bool force_spill_pcopy_prefix;

   /* M5 CEM owns halves 8..15, beyond CF/shuffle/parallel-copy scratch. */
   bool agx3_cem_low_scratch;

   /* Speculative occupancy-tier cap and compute split-remat controls for
    * near-tier AGX3C rematerialization retries. */
   unsigned occupancy_remat_cap;
   bool compute_split_remat;
   /* Pressure-aware early vertex output writeout on 192-half register-file
    * GPUs: skip agx3_sink_vertex_outputs() and schedule ST_VARY stores early
    * so per-output live ranges retire immediately after their producers. */
   bool early_vertex_outputs;
   /* Set by agx_pressure_schedule() when it left a compute block above the
    * targeted occupancy tier because the block has texture reads and no buffer
    * loads. */
   bool skipped_texture_cliff;
   enum agx_m5_sample_sched_mode {
      AGX_M5_SAMPLE_SCHED_DEFAULT = 0,
      AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST,
      /* Pressure-first, and also retry occupancy cliffs on the texture blocks
       * that the other modes skip. */
      AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES,
   } sample_sched_mode;

   /* Run agx_hoist_loads on this M5 vertex, fragment, or compute program with
    * this instruction-window cap (0 disables M5 load hoisting). */
   unsigned m5_hoist_window;
   /* Optional per-block RA register-demand cap (in half-registers) for
    * agx_hoist_loads(). 0 disables capping; AGX_HOIST_RA_CAP_TIER preserves
    * the pre-hoist occupancy tier and hardware register budget;
    * AGX_HOIST_RA_CAP_TIER_SAFE reserves 4 halves of RA headroom below it. */
#define AGX_HOIST_RA_CAP_TIER      (~0u)
#define AGX_HOIST_RA_CAP_TIER_SAFE (~1u)
/* Modifier bit for an explicit numeric m5_hoist_ra_cap: skip blocks whose
 * pre-hoist RA demand already exceeds the cap rather than hoisting up to
 * orig_demand inside the peak block. */
#define AGX_HOIST_RA_CAP_SUBPEAK_ONLY (1u << 30)
/* Modifier bit for an explicit numeric m5_hoist_ra_cap: hoist narrow
 * (<= 4-half) loads and texture reads before wide (> 4-half) vector loads,
 * and strictly enforce the explicit cap on wide loads without falling back
 * to orig_demand. */
#define AGX_HOIST_RA_CAP_NARROW_FIRST (1u << 29)
#define AGX_HOIST_RA_CAP_FLAGS \
   (AGX_HOIST_RA_CAP_SUBPEAK_ONLY | AGX_HOIST_RA_CAP_NARROW_FIRST)
   unsigned m5_hoist_ra_cap;
   /* Maximum hoist distance applied by agx_hoist_loads(), for retry gating. */
   unsigned m5_hoist_max_dist;
   struct agx_vs_schedule *vs_schedule;

   /* Opt-in live-width load scheduling budget in register halves (e.g. 16, 24,
    * or 32) for pure, non-coherent load blocks (0 disables live-width trials),
    * paired with the target occupancy register cap when seeking the next tier. */
   unsigned m5_load_width_budget;
   unsigned m5_load_width_target;

   /* Opt-in strict RA-capped bounded texture sample schedule ceiling (in
    * register halves, e.g. current occupancy tier ceiling minus 4) for
    * dense sampled compute and graphics non-loop blocks (0 disables the trial).
    * AGX_DENSE_CAP_SUBPEAK enables trial-gated sub-peak overlap recovery for
    * high-pressure and spilling AGX3 (AGX3B, AGX3C, AGX3D) fragment and compute
    * shaders without altering trial[0] or standard unflagged dense-sample trials. */
#define AGX_DENSE_CAP_SUBPEAK (1u << 30)
#define AGX_DENSE_CAP_AGX3B_SUBPEAK AGX_DENSE_CAP_SUBPEAK
#define AGX_DENSE_CAP_DRAIN (1u << 29)
#define AGX_DENSE_CAP_FLAGS (AGX_DENSE_CAP_SUBPEAK | AGX_DENSE_CAP_DRAIN)
   unsigned m5_dense_sample_cap;
   /* A remat-only spill pass left a value in memory. The remat-only spiller
    * keeps every value it cannot rematerialize in a register, so this is a
    * backstop for memory values that other paths create; when set, register
    * allocation finishes with real spilling under the full budget. */
   bool remat_fallback_spilled;

   /* Stats for shader-db */
   unsigned loop_count;
   unsigned max_reg;

   /* Immediate moves and uniform-file copies inside loops after register
    * allocation, for shader statistics. */
   unsigned loop_immediates;
   unsigned loop_uniform_copies;

   /* Half of the AGX3 compiler staging footprint. Unlike max_reg, this
    * describes the separate file consumed by UVSW and texture inputs. */
   unsigned agx3_staging_halfs;
   /* G18G vertex shaders with texture reads: where their outputs are
    * staged (0: AGX3_G18G_READ_STAGING_LIMIT), and, from a refused attempt,
    * how far its texture reads reached and how many halves the outputs and
    * any image-write bank need above them. */
   unsigned agx3_g18g_output_staging_floor;

   /* Pack with a scoreboard drain at every control-flow boundary, as the
    * retry when keeping results in flight into if arms leaves a wait no
    * instruction form can carry (agx3_pack_program()). */
   bool agx3_cf_drain_all;
   /* Pack with a drain at every loop entry, and what the last pack did:
    * how many loop entries kept results in flight, and how many wait
    * carriers it emitted inside loops (agx3_pack_program()). */
   bool agx3_loop_entry_drain_all;
   /* Try keeping the state carried out of a proven all-break footer. */
   bool agx3_join_all_break_footers;
   unsigned agx3_kept_loop_entries;
   unsigned agx3_loop_carriers;
   /* Folded single-slot staging bank-conflict waits inside loops: folding the
    * wait onto a sample's first staging COPY removes the carrier instruction
    * but still stalls the loop on an in-flight bank holder, so CF-attempt
    * selection counts them alongside agx3_loop_carriers. */
   unsigned agx3_loop_folded_staging_waits;
   /* AGX3 control-flow and spill-store WAR waits folded directly onto native
    * wait-capable instructions: folding removes the wait-carrier instruction
    * but still stalls on in-flight slots, so CF-attempt selection counts them
    * alongside wait carriers to avoid trading joined arms or spill reductions
    * for extra drains or WAR stalls. */
   unsigned agx3_folded_cf_drains;
   unsigned agx3_loop_folded_cf_drains;
   unsigned agx3_folded_war_waits;
   unsigned agx3_loop_folded_war_waits;
   /* Pack with an if's arms draining at their ends instead of joining, and
    * how many arm ends of the last pack the join kept from draining
    * (agx3_pack_program()). */
   bool agx3_arm_join_off;
   unsigned agx3_joined_arm_drains;
   /* How a pack's breaks leave their loops (enum agx3_break_joins), and of
    * the last pack how many breaks a join kept from draining something and
    * how many joining breaks drain because joining gained nothing
    * (agx3_pack_program()). */
   uint8_t agx3_break_joins;
   unsigned agx3_joined_breaks;
   unsigned agx3_refused_breaks;
   /* For tests: pack every attempt from its first instruction instead of
    * copying what earlier ones emitted, and how many instructions all
    * attempts emitted themselves (agx3_pack_program()). */
   bool agx3_pack_unshared;
   unsigned agx3_packed_instrs;
   unsigned agx3_g18g_read_staging_end;
   unsigned agx3_g18g_output_staging_span;
   bool agx3_staging_known;
   bool agx3_fltnorm_start;
   bool agx3_mrt_tile_ops_ordered;
   bool agx3_local_read_tile_ops;
   /* The packer emitted this fragment's tile accesses through the native1130
    * mixed-format protocol, inside its 0x200 entry and final release (run
    * 1139); its reads then take the long LLDCol form. */
   bool agx3_g18_mixed_protocol;
   struct agx3_colour_link_info agx3_colour_link;

   /* Byte-packed struct agx3_uvs_reloc entries the packer records for a
    * relocatable vertex program (agx_shader_key::g17p_uvs_reloc_size), their
    * offsets from the start of the emission, and how many it recorded. */
   struct util_dynarray agx3_uvs_relocs;
   unsigned agx3_uvs_reloc_count;

   /* Promoted constants. These will be appended to the binary at the end. */
   uint16_t rodata[512];
   /* An intrinsic or ALU op this backend does not implement reached
    * instruction selection; the compile is refused right after emission. */
   bool unsupported_instruction;
   /* Register allocation found no legal placement for a constrained value
    * (agx_register_allocate.c); the compile is refused after agx_ra(). */
   bool ra_failed;
   /* Set by agx_ra_impl() when an early monotonic pack_gate check proves the
    * current trial cannot be accepted and no ra_failed fallback can apply. */
   bool ra_gate_rejected;
   unsigned ra_gate_max_gprs;
   unsigned ra_gate_min_threads;
   bool ra_gate_require_zero_spills;
   bool ra_gate_allow_192_cut;
   /* Set alongside ra_failed when RA_MEM (spill slots) itself ran out.
    * Retrying with a smaller GPR budget cannot help and only increases spill
    * pressure. */
   bool ra_mem_exhausted;
   /* Which optional sampled-compute occupancy cap this attempt may apply:
    * AGX_SAMPLED_CAP_TIGHT first, AGX_SAMPLED_CAP_LOOSE on a retry after the
    * tight cap failed or spilled too much, AGX_SAMPLED_CAP_OFF (the whole
    * file) after the loose one did (including on RA_MEM exhaustion). */
   unsigned sampled_cap_level;
   /* Set by agx_ra_impl() when a sampled-compute cap actually lowered
    * max_possible_regs on this attempt, with the level it applied. */
   bool sampled_cap_applied;
   bool sampled_cap_fast_reject;
   unsigned sampled_cap_applied_level;
   /* Halves taken off the spill budget after a failed allocation, so the
    * live-range shuffle gets free room (agx_compile_function_nir retries). */
   unsigned ra_budget_cut;
   /* Set by agx_ra() while it assigns registers: a failed allocation
    * that has no legal region left at all leaves RA through it (a
    * jmp_buf *), see find_best_region_to_evict(). */
   void *ra_abort;
   /* nir_alu_instr * (bcsel) already folded onto packed raw word(s) before
    * AGX3 normflt/unpack in agx_emit_load(). */
   struct set *folded_norm_bcsels;
} agx_context;

static inline void
agx_remove_instruction(agx_instr *ins)
{
   list_del(&ins->link);
}

static inline agx_index
agx_vec_temp(agx_context *ctx, enum agx_size size, unsigned channels)
{
   return agx_get_vec_index(ctx->alloc++, size, channels);
}

static inline agx_index
agx_temp(agx_context *ctx, enum agx_size size)
{
   return agx_get_index(ctx->alloc++, size);
}

static inline agx_index
agx_temp_like(agx_context *ctx, agx_index idx)
{
   idx.value = ctx->alloc++;
   return idx;
}

static enum agx_size
agx_size_for_bits(unsigned bits)
{
   switch (bits) {
   case 1:
   case 8:
   case 16:
      return AGX_SIZE_16;
   case 32:
      return AGX_SIZE_32;
   case 64:
      return AGX_SIZE_64;
   default:
      UNREACHABLE("Invalid bitsize");
   }
}

static inline agx_index
agx_def_index(nir_def *ssa)
{
   return agx_get_vec_index(ssa->index, agx_size_for_bits(ssa->bit_size),
                            ssa->num_components);
}

static inline agx_index
agx_src_index(nir_src *src)
{
   return agx_def_index(src->ssa);
}

static inline unsigned
agx_num_predecessors(agx_block *block)
{
   return util_dynarray_num_elements(&block->predecessors, agx_block *);
}

static inline unsigned
agx_num_successors(agx_block *block)
{
   STATIC_ASSERT(ARRAY_SIZE(block->successors) == 2);
   return (block->successors[0] ? 1 : 0) + (block->successors[1] ? 1 : 0);
}

static inline agx_block *
agx_start_block(agx_context *ctx)
{
   agx_block *first = list_first_entry(&ctx->blocks, agx_block, link);
   assert(agx_num_predecessors(first) == 0);
   return first;
}

static inline agx_block *
agx_end_block(agx_context *ctx)
{
   agx_block *last = list_last_entry(&ctx->blocks, agx_block, link);
   assert(agx_num_successors(last) == 0);
   return last;
}

void agx_block_add_successor(agx_block *block, agx_block *successor);

/* Iterators for AGX IR */

#define agx_foreach_block(ctx, v)                                              \
   list_for_each_entry(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_safe(ctx, v)                                         \
   list_for_each_entry_safe(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_rev(ctx, v)                                          \
   list_for_each_entry_rev(agx_block, v, &ctx->blocks, link)

#define agx_foreach_block_from(ctx, from, v)                                   \
   list_for_each_entry_from(agx_block, v, from, &ctx->blocks, link)

#define agx_foreach_block_from_rev(ctx, from, v)                               \
   list_for_each_entry_from_rev(agx_block, v, from, &ctx->blocks, link)

#define agx_foreach_instr_in_block(block, v)                                   \
   list_for_each_entry(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_rev(block, v)                               \
   list_for_each_entry_rev(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_safe(block, v)                              \
   list_for_each_entry_safe(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_safe_rev(block, v)                          \
   list_for_each_entry_safe_rev(agx_instr, v, &(block)->instructions, link)

#define agx_foreach_instr_in_block_from(block, v, from)                        \
   list_for_each_entry_from(agx_instr, v, from, &(block)->instructions, link)

#define agx_foreach_instr_in_block_from_rev(block, v, from)                    \
   list_for_each_entry_from_rev(agx_instr, v, from, &(block)->instructions,    \
                                link)

#define agx_foreach_instr_global(ctx, v)                                       \
   agx_foreach_block(ctx, v_block)                                             \
      agx_foreach_instr_in_block(v_block, v)

#define agx_foreach_instr_global_rev(ctx, v)                                   \
   agx_foreach_block_rev(ctx, v_block)                                         \
      agx_foreach_instr_in_block_rev(v_block, v)

#define agx_foreach_instr_global_safe(ctx, v)                                  \
   agx_foreach_block(ctx, v_block)                                             \
      agx_foreach_instr_in_block_safe(v_block, v)

#define agx_foreach_instr_global_safe_rev(ctx, v)                              \
   agx_foreach_block_rev(ctx, v_block)                                         \
      agx_foreach_instr_in_block_safe_rev(v_block, v)

/* Based on set_foreach, expanded with automatic type casts */

#define agx_foreach_successor(blk, v)                                          \
   agx_block *v;                                                               \
   agx_block **_v;                                                             \
   for (_v = (agx_block **)&blk->successors[0], v = *_v;                       \
        v != NULL && _v < (agx_block **)&blk->successors[2]; _v++, v = *_v)

#define agx_foreach_predecessor(blk, v)                                        \
   util_dynarray_foreach(&blk->predecessors, agx_block *, v)

#define agx_foreach_src(ins, v) for (unsigned v = 0; v < ins->nr_srcs; ++v)

#define agx_foreach_src_rev(ins, v)                                            \
   for (signed v = ins->nr_srcs - 1; v >= 0; --v)

#define agx_foreach_dest(ins, v) for (unsigned v = 0; v < ins->nr_dests; ++v)

#define agx_foreach_dest_rev(ins, v)                                           \
   for (signed v = ins->nr_dests - 1; v >= 0; --v)

#define agx_foreach_ssa_src(ins, v)                                            \
   agx_foreach_src(ins, v)                                                     \
      if (ins->src[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_ssa_src_rev(ins, v)                                        \
   agx_foreach_src_rev(ins, v)                                                 \
      if (ins->src[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_reg_src(ins, v)                                            \
   agx_foreach_src(ins, v)                                                     \
      if (ins->src[v].type == AGX_INDEX_REGISTER)

#define agx_foreach_ssa_dest(ins, v)                                           \
   agx_foreach_dest(ins, v)                                                    \
      if (ins->dest[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_ssa_dest_rev(ins, v)                                       \
   agx_foreach_dest_rev(ins, v)                                                \
      if (ins->dest[v].type == AGX_INDEX_NORMAL)

#define agx_foreach_reg_dest(ins, v)                                           \
   agx_foreach_dest(ins, v)                                                    \
      if (ins->dest[v].type == AGX_INDEX_REGISTER)

/* Phis only come at the start (after else instructions) so we stop as soon as
 * we hit a non-phi
 */
#define agx_foreach_phi_in_block(block, v)                                     \
   agx_foreach_instr_in_block(block, v)                                        \
      if (v->op == AGX_OPCODE_ELSE_ICMP || v->op == AGX_OPCODE_ELSE_FCMP)      \
         continue;                                                             \
      else if (v->op != AGX_OPCODE_PHI)                                        \
         break;                                                                \
      else

#define agx_foreach_phi_in_block_safe(block, v)                                \
   agx_foreach_instr_in_block_safe(block, v)                                   \
      if (v->op == AGX_OPCODE_ELSE_ICMP || v->op == AGX_OPCODE_ELSE_FCMP)      \
         continue;                                                             \
      else if (v->op != AGX_OPCODE_PHI)                                        \
         break;                                                                \
      else

/*
 * Find the index of a predecessor, used as the implicit order of phi sources.
 */
static inline unsigned
agx_predecessor_index(agx_block *succ, agx_block *pred)
{
   unsigned index = 0;

   agx_foreach_predecessor(succ, x) {
      if (*x == pred)
         return index;

      index++;
   }

   UNREACHABLE("Invalid predecessor");
}

static inline agx_block *
agx_prev_block(agx_block *ins)
{
   return list_last_entry(&(ins->link), agx_block, link);
}

static inline agx_instr *
agx_prev_op(agx_instr *ins)
{
   return list_last_entry(&(ins->link), agx_instr, link);
}

static inline agx_instr *
agx_first_instr(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_first_entry(&block->instructions, agx_instr, link);
}

static inline agx_instr *
agx_last_instr(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_last_entry(&block->instructions, agx_instr, link);
}

static inline agx_instr *
agx_next_op(agx_instr *ins)
{
   return list_first_entry(&(ins->link), agx_instr, link);
}

static inline agx_block *
agx_next_block(agx_block *block)
{
   return list_first_entry(&(block->link), agx_block, link);
}

static inline agx_block *
agx_exit_block(agx_context *ctx)
{
   agx_block *last = list_last_entry(&ctx->blocks, agx_block, link);
   assert(!last->successors[0] && !last->successors[1]);
   return last;
}

#define agx_worklist_init(ctx, w)        u_worklist_init(w, ctx->num_blocks, ctx)
#define agx_worklist_push_head(w, block) u_worklist_push_head(w, block, index)
#define agx_worklist_push_tail(w, block) u_worklist_push_tail(w, block, index)
#define agx_worklist_peek_head(w)        u_worklist_peek_head(w, agx_block, index)
#define agx_worklist_pop_head(w)         u_worklist_pop_head(w, agx_block, index)
#define agx_worklist_peek_tail(w)        u_worklist_peek_tail(w, agx_block, index)
#define agx_worklist_pop_tail(w)         u_worklist_pop_tail(w, agx_block, index)

/* Like in NIR, for use with the builder */

enum agx_cursor_option {
   agx_cursor_after_block,
   agx_cursor_before_instr,
   agx_cursor_after_instr
};

/* The stages whose AGX3 samples take an explicit level the vertex way: the
 * packer's vertex_explicit_lod (agx3_pack_binary.c), which also lets an array
 * comparison keep an immediate level (agx_optimizer_inline_imm). A G17P mesh
 * program and M5 mesh/task programs are VDM-launched like vertex programs. */
static inline bool
agx3_vertex_explicit_lod_stage(mesa_shader_stage stage,
                               enum agx_isa_encoding enc)
{
   return stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_GEOMETRY ||
          stage == MESA_SHADER_TESS_CTRL || stage == MESA_SHADER_TESS_EVAL ||
          (enc == AGX_ISA_ENCODING_AGX3B && stage == MESA_SHADER_MESH) ||
          (enc == AGX_ISA_ENCODING_AGX3C &&
           (stage == MESA_SHADER_MESH || stage == MESA_SHADER_TASK));
}

typedef struct {
   enum agx_cursor_option option;

   union {
      agx_block *block;
      agx_instr *instr;
   };
} agx_cursor;

static inline bool
agx_cursors_equal(agx_cursor a, agx_cursor b)
{
   if (a.option != b.option)
      return false;

   if (a.option == agx_cursor_after_block)
      return a.block == b.block;
   else
      return a.instr == b.instr;
}

static inline agx_cursor
agx_after_block(agx_block *block)
{
   return (agx_cursor){
      .option = agx_cursor_after_block,
      .block = block,
   };
}

static inline agx_cursor
agx_before_instr(agx_instr *instr)
{
   return (agx_cursor){
      .option = agx_cursor_before_instr,
      .instr = instr,
   };
}

static inline agx_cursor
agx_after_instr(agx_instr *instr)
{
   return (agx_cursor){
      .option = agx_cursor_after_instr,
      .instr = instr,
   };
}

static inline agx_cursor
agx_before_nonempty_block(agx_block *block)
{
   agx_instr *I = list_first_entry(&block->instructions, agx_instr, link);
   assert(I != NULL);

   return agx_before_instr(I);
}

static inline agx_cursor
agx_before_block(agx_block *block)
{
   if (list_is_empty(&block->instructions))
      return agx_after_block(block);
   else
      return agx_before_nonempty_block(block);
}

static inline bool
instr_after_logical_end(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_STOP:
   case AGX_OPCODE_EXPORT:
      return true;
   default:
      return false;
   }
}

/*
 * Get a cursor inserting at the logical end of the block. In particular, this
 * is before branches or control flow instructions, which occur after the
 * logical end but before the physical end.
 */
static inline agx_cursor
agx_after_block_logical(agx_block *block)
{
   /* Search for the first instruction that's not past the logical end */
   agx_foreach_instr_in_block_rev(block, I) {
      if (!instr_after_logical_end(I))
         return agx_after_instr(I);
   }

   /* If we got here, the block is either empty or entirely control flow */
   return agx_before_block(block);
}

/* Get a cursor at the start of a function, after any preloads */
static inline agx_cursor
agx_before_function(agx_context *ctx)
{
   agx_block *block = agx_start_block(ctx);

   agx_foreach_instr_in_block(block, I) {
      if (I->op != AGX_OPCODE_PRELOAD)
         return agx_before_instr(I);
   }

   /* The whole block is preloads, so insert at the end */
   return agx_after_block(block);
}

/* IR builder in terms of cursor infrastructure */

typedef struct {
   agx_context *shader;
   agx_cursor cursor;
} agx_builder;

static inline agx_builder
agx_init_builder(agx_context *ctx, agx_cursor cursor)
{
   return (agx_builder){
      .shader = ctx,
      .cursor = cursor,
   };
}

/* Insert an instruction at the cursor and move the cursor */

static inline void
agx_builder_insert(agx_cursor *cursor, agx_instr *I)
{
   switch (cursor->option) {
   case agx_cursor_after_instr:
      list_add(&I->link, &cursor->instr->link);
      cursor->instr = I;
      return;

   case agx_cursor_after_block:
      list_addtail(&I->link, &cursor->block->instructions);
      cursor->option = agx_cursor_after_instr;
      cursor->instr = I;
      return;

   case agx_cursor_before_instr:
      list_addtail(&I->link, &cursor->instr->link);
      cursor->option = agx_cursor_after_instr;
      cursor->instr = I;
      return;
   }

   UNREACHABLE("Invalid cursor option");
}

/* Coordinate word c of a texel fetch or sample: that word of its coordinate
 * vector, or its own scalar source when it takes split coordinates. */
static inline agx_index
agx3_tex_coord(const agx_instr *I, unsigned c)
{
   if (I->agx3_split_coords)
      return c ? I->src[c + 5] : I->src[0];
   agx_index coord = I->src[0];
   coord.value += 2 * c;
   coord.channels_m1 = 0;
   return coord;
}

static inline bool
agx3_is_split_image_write(const agx_instr *I)
{
   return I->agx3_split_write_data || I->agx3_split_write_coords;
}

/* Source holding data component c of an image write. */
static inline unsigned
agx3_image_write_data_src(const agx_instr *I, unsigned c)
{
   return I->agx3_split_write_data && c ? 4 + c : 0;
}

/* Source holding coordinate c of an image write. */
static inline unsigned
agx3_image_write_coord_src(const agx_instr *I, unsigned c)
{
   return I->agx3_split_write_coords && c ? 7 + c : 1;
}

/* Data component c of an image write: that word of its data vector, or its
 * own scalar source. */
static inline agx_index
agx3_image_write_data(const agx_instr *I, unsigned c)
{
   agx_index data = I->src[agx3_image_write_data_src(I, c)];
   if (!I->agx3_split_write_data) {
      data.value += 2 * c;
      data.channels_m1 = 0;
   }
   return data;
}

/* Coordinate c of an image write, likewise. */
static inline agx_index
agx3_image_write_coord(const agx_instr *I, unsigned c)
{
   agx_index coord = I->src[agx3_image_write_coord_src(I, c)];
   if (!I->agx3_split_write_coords) {
      coord.value += 2 * c;
      coord.channels_m1 = 0;
   }
   return coord;
}

/* Whether source s of an AGX3 image write names a register that its staging
 * COPYs or its descriptor index read through a seven-bit field. */
static inline bool
agx3_image_write_low_source(unsigned s)
{
   return s != 2 && s != 3;
}

/* A standalone layer occupies a whole sampler word, or is already folded into
 * a packed AGX3 level word (layer 0). A register level, minimum or dynamic
 * offset needs its own bits of the same word.
 */
static inline bool
agx3_standalone_layer(const agx_instr *I)
{
   return I->dim == AGX_DIM_2D_ARRAY && !I->query_lod && !I->sparse &&
          (!I->offset || I->offset_xyz) &&
          (I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
           ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
             I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
             I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
            (I->src[1].type == AGX_INDEX_IMMEDIATE ||
             agx3b_has_level_word(I))));
}

/* An AGX3C 2D or 3D sample that reads its level or bias as an unpacked half.
 * This form discards that source (agx3_pack_binary.c), so the value must die at
 * the sample: do not merge or hoist what defines it, unless the value is packed
 * first. M5's packer refuses a sample that keeps the value, M6's does not.
 */
static inline bool
agx3c_unpacked_scalar_lod(const agx_context *ctx, const agx_instr *I)
{
   return ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && !I->memory_is_packed &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_3D) &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          I->src[1].size == AGX_SIZE_16;
}

static inline bool
agx3_tex_zero_layer(const agx_instr *I)
{
   assert(I->agx3_split_coords && I->nr_srcs == 8);
   const agx_index layer = I->src[7];
   return layer.type == AGX_INDEX_IMMEDIATE && layer.value == 0 &&
          layer.size == AGX_SIZE_16 && agx_channels(layer) == 1 &&
          !layer.memory && !layer.abs && !layer.neg && agx3_standalone_layer(I);
}

bool agx3_tex_uniform_pair_unsupported(const agx_context *ctx,
                                       const agx_instr *I, agx_index texture,
                                       agx_index sampler);
/* Whether a main-program float add, multiply or FMA is a native
 * uniform-operand form: at 32 bits on AGX3B and AGX3C
 * (agx3_uniform_float_encode), at 16 bits on AGX3B only
 * (agx3_uniform_half_encode). */
bool agx3_float_native_uniform(const agx_context *ctx, const agx_instr *I);

/* Whether replacing source s of an M5 main-program FADD/FMUL/FFMA with
 * `uniform` gives a native uniform-operand form (agx3_uniform_float_encode). */
bool agx3c_float_accepts_uniform(const agx_context *ctx, const agx_instr *I,
                                   unsigned s, unsigned uniform,
                                   enum agx_size size);

/* Whether replacing source s of an AGX3B main-program float ALU op with
 * `uniform` gives a native uniform-operand form (agx3_uniform_float_encode /
 * agx3_uniform_half_encode). */
bool agx3b_float_accepts_uniform(const agx_context *ctx, const agx_instr *I,
                                 unsigned s, unsigned uniform,
                                 enum agx_size size);

/* Whether an M5 main-program 32-bit ICMPSEL is a native uniform-operand form
 * (agx3_isel_encode). */
bool agx3c_isel_native_uniform(const agx_context *ctx, const agx_instr *I);

/* Whether an M5 main-program 32-bit FCMPSEL is a native uniform-operand form
 * (agx3_alu_fcmp_select32_gpu1). */
bool agx3c_fcmpsel_native_uniform(const agx_context *ctx, const agx_instr *I);

struct agx3b_uniform_shift;
bool agx3b_uniform_shift_instruction(const agx_context *ctx, const agx_instr *I,
                                    bool post_ra, struct agx3b_uniform_shift *out);

bool agx3b_is_unary_float_op(enum agx_opcode op);
bool agx3b_uniform_unary_float_instruction(const agx_context *ctx,
                                           const agx_instr *I, bool post_ra,
                                           enum agx3b_unary_float_op *out_op);

bool agx_instr_accepts_uniform(enum agx_isa_encoding encoding,
                               enum agx_opcode op, unsigned src_index,
                               unsigned value, enum agx_size size);

/* Routines defined for AIR */
void agx_print_index(agx_index index, bool is_float, FILE *fp);
void agx_print_instr(const agx_instr *I, FILE *fp);
void agx_print_block(const agx_block *block, FILE *fp);
void agx_print_shader(const agx_context *ctx, FILE *fp);
void agx_optimizer_forward(agx_context *ctx);
void agx_opt_sink_cold_cmp(agx_context *ctx);
void agx_opt_pack_bool_or_branch(agx_context *ctx);
bool agx_eval_immediate_icond(agx_context *ctx, enum agx_icond icond,
                              agx_index x, agx_index y, bool *result);
void agx_optimizer_backward(agx_context *ctx);
void agx_lower_divergent_shuffle(agx_context *ctx);
void agx_lower_pseudo(agx_context *ctx);
bool agx_opt_select_shifted_half(agx_context *ctx);
bool agx_compile_shader_nir_without_select_shifted_half(
   nir_shader *nir, struct agx_shader_key *key, struct agx_shader_part *out);
void agx_lower_spill(agx_context *ctx);
void agx3_schedule_static_fills(agx_context *ctx);
bool agx3_hoist_matmad_loads(agx_context *ctx);
void agx3_split_vector_stack_access(agx_context *ctx);
bool agx3_lower_texture_publications(agx_context *ctx);
const agx_instr *agx3_m5_next_fetch(enum agx_isa_encoding enc,
                                    const agx_block *block,
                                    const agx_instr *fetch, bool allow_samples,
                                    bool same_op_only,
                                    bool allow_3d_and_reg_lod,
                                    bool allow_inline,
                                    bool allow_disjoint_imgw);
const agx_instr *agx3_m5_next_array_sample(enum agx_isa_encoding enc,
                                           const agx_block *block,
                                           const agx_instr *sample,
                                           bool allow_interleaved,
                                           bool allow_inline,
                                           bool allow_disjoint_imgw);
const agx_instr *agx3_m5_next_3d_sample(enum agx_isa_encoding enc,
                                        const agx_block *block,
                                        const agx_instr *sample,
                                        bool allow_interleaved,
                                        bool allow_inline,
                                        bool allow_disjoint_imgw);
const agx_instr *agx3_m5_next_sample_xy(enum agx_isa_encoding enc,
                                        const agx_block *block,
                                        const agx_instr *sample,
                                        bool allow_interleaved,
                                        bool allow_packed_level,
                                        bool allow_unpacked_level,
                                        bool allow_inline,
                                        bool allow_disjoint_imgw);
bool agx3_m5_banked_2d_grad(const agx_instr *I);
bool agx3_m5_banked_explicit_3d(const agx_instr *I);
const agx_instr *agx3_m5_next_grad_sample(enum agx_isa_encoding enc,
                                          const agx_block *block,
                                          const agx_instr *sample,
                                          bool allow_interleaved,
                                          bool allow_inline,
                                          bool allow_disjoint_imgw,
                                          bool *reuse_grad_out);
bool agx3_fuse_fma_texture_publications(agx_context *ctx);
bool agx3_fuse_fma_texture_publications_ex(agx_context *ctx,
                                           bool *liveness_valid);
bool agx3_cleanup_single_use_texture_publications(agx_context *ctx);
bool agx3_fuse_inline_staging(agx_context *ctx);
bool agx3_fuse_inline_staging_ex(agx_context *ctx, bool *liveness_valid);
bool agx3_sink_inline_staging_producers(agx_context *ctx);
bool agx3_hoist_pixel_independent(agx_context *ctx);
bool agx3_shrink_pixel_locks(agx_context *ctx);
bool agx3_lower_scalar_texture_publications(agx_context *ctx);
bool agx3_lower_scalar_cube_coordinates(agx_context *ctx);
bool agx3_split_texture_coordinates(agx_context *ctx);
bool agx3_split_image_writes(agx_context *ctx);
bool agx3_fold_m5_zero_layers(agx_context *ctx);
bool agx3_reserve_cube_scratch(agx_context *ctx);
void agx_lower_uniform_sources(agx_context *ctx);
void agx3_lower_m5_live_scalar_lods(agx_context *ctx);
void agx_lower_agx3_fma_sources(agx_context *ctx);
void agx_lower_agx3_immediates(agx_context *ctx);
bool agx3_merge_m5_word_loads(agx_context *ctx);
bool agx_lower_agx3_cf_constants(agx_context *ctx);
void agx_opt_cse(agx_context *ctx);
void agx_opt_agx3_normflt_dot_scale(agx_context *ctx);
bool agx_opt_dedup_phis(agx_context *ctx);
bool agx_opt_collect_split(agx_context *ctx);
void agx_opt_cse_pressure(agx_context *ctx);
bool agx_opt_licm(agx_context *ctx, unsigned max_demand, unsigned file_regs);
bool agx_opt_cse_uniform_dom(agx_context *ctx, unsigned max_demand,
                             unsigned file_regs);
unsigned agx_licm_demand_bound(agx_context *ctx, unsigned demand,
                               unsigned max_possible_regs);
bool agx_opt_sink_immediates(agx_context *ctx);
void agx_opt_cse_bounded(agx_context *ctx);
bool agx_opt_cse_bounded_cap(agx_context *ctx, unsigned max_demand);
bool agx_opt_cse_bounded_cap_with_liveness(agx_context *ctx, unsigned max_demand);
bool agx_can_rematerialize_uniform(const agx_context *ctx, const agx_instr *I);
bool agx_has_uniform_store(const agx_context *ctx);
void agx_opt_compact_constants(agx_context *ctx);
bool agx3_opt_pair_mov_imm16(agx_context *ctx, unsigned demand_cap);
void agx_opt_promote_constants(agx_context *ctx);
void agx_opt_promote_m5_float_constants(agx_context *ctx);
void agx_dce(agx_context *ctx, bool partial);
void agx_pressure_schedule(agx_context *ctx);
#define AGX_HOIST_WINDOW 64
bool agx_hoist_loads(agx_context *ctx);
typedef BITSET_WORD *(*agx_ra_demand_alloc_fn)(void *memctx, unsigned words);
/* Exposed for tests: override the >2048-SSA scratch allocator in
 * ilp_block_ra_demand_ex(). */
void agx_set_ra_demand_alloc_for_test(agx_ra_demand_alloc_fn fn);
bool agx_order_sample_consumers(agx_context *ctx);

/* A refused compile does not report its hoist distance. Only a successful
 * compile with no loads moved proves the unhoisted schedule is redundant.
 */
static inline bool
agx_needs_unhoisted_trial(unsigned window, bool compiled, unsigned max_dist)
{
   return window != 0 && (!compiled || max_dist != 0);
}

bool agx3b_in_register_cliff_band(unsigned nr_gprs);
bool agx3_in_register_cliff_band(enum agx_isa_encoding enc, unsigned nr_gprs);
bool agx3b_should_try_cliff_rescue(const struct agx_shader_info *base);
bool agx3_should_try_cliff_rescue(enum agx_isa_encoding enc,
                                  const struct agx_shader_info *base);
bool agx3b_cliff_unhoist_better(const struct agx_shader_info *base,
                                const struct agx_shader_info *cand);
bool agx3b_should_retry_texture_cliffs(const struct agx_shader_info *best,
                                       unsigned base_threads,
                                       bool skipped_texture_cliff);
bool agx3b_texture_cliff_retry_better(const struct agx_shader_info *base,
                                      const struct agx_shader_info *cand);
bool agx3b_compute_occ_preserves_sample_overlap(
   const struct agx_shader_info *base, const struct agx_shader_info *cand);
bool agx3b_should_try_gfx_split_remat(const struct agx_shader_info *base);
bool agx3b_gfx_split_remat_better(const struct agx_shader_info *base,
                                  const struct agx_shader_info *cand);
bool agx_remat_split_sibling_better(const struct agx_shader_info *base,
                                    const struct agx_shader_info *cand);
unsigned agx3b_occupancy_tier_cap(unsigned regs, unsigned max_regs);

bool agx3_device_load_byte_range(const agx_instr *I, int64_t *start_out,
                                 int64_t *end_out, unsigned *total_shift_out);
bool agx3_device_load_strictly_below(const agx_instr *A, const agx_instr *B);
unsigned agx3_fold_bounded_stride(agx_context *ctx);
bool agx3_space_allocated_reads(agx_context *ctx, unsigned limit);
bool agx3_space_sample_offsets(agx_context *ctx);
bool agx3_space_fetch_groups(agx_context *ctx);
bool agx3_space_vertex_sample(agx_context *ctx);
bool agx3_space_material_reads(agx_context *ctx, unsigned limit);
bool agx3_pair_material_indices(agx_context *ctx);
bool agx3_fold_material_scale(agx_context *ctx);
bool agx3_schedule_filter_taps(agx_context *ctx);
bool agx3_order_fragment_device_loads(agx_context *ctx);
bool agx3c_private_tex_coords(agx_context *ctx);
void agx_ilp_schedule(agx_context *ctx);
void agx_ilp_schedule_ex(agx_context *ctx, bool live_sets_valid);
struct agx_sample_overlap_stats {
   uint32_t nonloop_overlaps;
   uint32_t nonloop_issue_dist;
   uint32_t loop_overlaps;
   uint32_t nonloop_mem_overlaps;
   uint32_t loop_mem_overlaps;
   uint32_t nonloop_mem_issue_dist;
   uint32_t loop_mem_issue_dist;
   bool has_nonloop_multi_sample;
   bool has_multi_mem_block;
};
void agx_measure_sample_overlaps(const agx_context *ctx,
                                 struct agx_sample_overlap_stats *out);
bool agx_m5_dense_sample_sched_better(const struct agx_shader_info *base,
                                      const struct agx_shader_info *cand);
bool agx3_cs_spill_dense_sched_better(const struct agx_shader_info *base,
                                      const struct agx_shader_info *cand);
/* Highest occupancy step inside AGX3B's 192-half register file (also matching
 * the 2D_MS_ARRAY cap in RA). */
#define AGX_ILP_AGX3B_MAX_HALVES 184

unsigned agx3b_frag_dense_tier_limit(unsigned nr_gprs);
bool agx3b_frag_subpeak_candidate(const struct agx_shader_info *base,
                                  const struct agx_shader_info *cand);
bool agx3b_frag_dense_sample_sched_better(const struct agx_shader_info *base,
                                          const struct agx_shader_info *cand,
                                          unsigned tier_limit);
unsigned agx3_frag_dense_tier_limit(enum agx_isa_encoding encoding,
                                    unsigned nr_gprs);
bool agx3_frag_latency_recovery_better(const struct agx_shader_info *base,
                                       const struct agx_shader_info *cand,
                                       unsigned tier_limit);
bool agx3_vertex_latency_recovery_better(const struct agx_shader_info *base,
                                         const struct agx_shader_info *cand,
                                         unsigned tier_limit);
bool agx3_frag_spill_hoist_recovery_better(const struct agx_shader_info *base,
                                           const struct agx_shader_info *cand);
bool agx3_compute_hoist_recovery_better(const struct agx_shader_info *base,
                                        const struct agx_shader_info *cand,
                                        unsigned tier_limit);
bool agx3_compute_unhoist_collapses_loop_mlp(
   const struct agx_shader_info *hoisted,
   const struct agx_shader_info *unhoisted);
bool agx3_image_write_split_better(const struct agx_shader_info *base,
                                   const struct agx_shader_info *cand);
bool agx3_early_vertex_outputs_better(unsigned regfile,
                                      const struct agx_shader_info *orig,
                                      const struct agx_shader_info *base,
                                      const struct agx_shader_info *cand);
uint32_t agx_count_pure_load_stream_overlaps(const agx_context *ctx);
int agx_occupancy_growth_cap(int program_peak);
int agx_ilp_m5_device_load_cap(int program_peak);
unsigned agx3_register_budget(agx_context *ctx);
signed agx_block_peak_pressure(agx_context *ctx, agx_block *block,
                               const uint8_t *size16);
bool agx3_lower_uniform_program(agx_context *ctx);
/* Success/refusal, not a progress flag. Call only for AGX3B preambles. */
bool agx3_lower_cprog_inputs(agx_context *ctx);
bool agx3_cprog_spill_provenance(const agx_context *ctx);
bool agx3_cprog_certify_static_spill(const agx_context *ctx,
                                      bool imports_only_before_ra);
bool agx3_lower_uniform_half_exports(agx_context *ctx);
bool agx3_analyze_preamble_uniform_inputs(agx_context *ctx, bool *has_inputs);
/* UVSW carries the UVS index and the staging address in two independent
 * eight-bit operands, so the hardware addresses 256 vertex outputs while only
 * 128 distinct staging pairs exist.
 *
 * Apple's G17P compiler emits position plus thirty-one float4 user locations
 * as 128 UVSWs for UVS indices 0..127, and __GPU_LD_MD root.field1.field3 is
 * 128; a thirty-second float4 exceeds the fragment's 127 coefficients. Each
 * of those outputs stages at half 2k, and that scheme is kept verbatim for
 * the first AGX3_G17P_STAGING_OUTPUTS of any program.
 *
 * GL asks for more than Apple's own compiler ever emits: a points geometry
 * shader may write the full 128 interleaved transform-feedback components as
 * thirty-one float4 locations and still need position (four) and point size
 * (one), which is 129 outputs. Those past the staging capacity reuse the
 * addresses of batches that have already drained -- every batch boundary
 * waits on all six scoreboard slots, so the COPY/UVSW pair that last owned a
 * staging half has retired long before it is written again, twenty-one
 * batches later. Nothing about the UVS index itself wraps. */
#define AGX3_MAX_VERTEX_OUTPUTS 256u
#define AGX3_G17P_STAGING_OUTPUTS 128u

/* UVS_POSITION is the first group in the hardware's UVS order (see
 * agx_uvs.h) and agx_nir_lower_uvs.c gives it four entries whether or not
 * the shader writes gl_Position. A vertex program that writes no position
 * therefore starts its outputs here, and nowhere else. */
#define AGX3_UVS_POSITION_ENTRIES 4u

/* AGX3C (M5) low CEM scratch bank: four 32-bit words (eight 16-bit halves)
 * placed immediately above the 8-half spill parallel-copy prefix (0..7):
 *   +0..+3: axis 0 magnitude/face pair (two 32-bit words)
 *   +4..+5: axis 1 coordinate (one 32-bit word)
 *   +6..+7: axis 2 coordinate (one 32-bit word)
 * RA reserves halves 0..AGX3C_CEM_LOW_SCRATCH_END-1 and evicts entry preloads
 * overlapping [AGX3C_CEM_LOW_SCRATCH_BASE, AGX3C_CEM_LOW_SCRATCH_END). */
#define AGX3C_CEM_LOW_SCRATCH_BASE      8u
#define AGX3C_CEM_LOW_SCRATCH_SIZE      8u
#define AGX3C_CEM_LOW_SCRATCH_END       (AGX3C_CEM_LOW_SCRATCH_BASE + AGX3C_CEM_LOW_SCRATCH_SIZE)
#define AGX3C_CEM_LOW_SCRATCH_AXIS1_OFF 4u
#define AGX3C_CEM_LOW_SCRATCH_AXIS2_OFF 6u

/* Halves AGX2 keeps free at the bottom of the file in a program that spills,
 * as the scratch registers of memory parallel copies. */
#define AGX2_SPILL_PCOPY_PREFIX 8u

/* Only a phi edge copies memory to memory, or writes a constant to memory, so
 * only there does a spilled program need scratch registers. RA does not split
 * the live ranges of spill slots. On both AGX2 and AGX3,
 * agx_insert_parallel_copies() finds registers that are free (or savable) on
 * each edge instead of keeping an 8-half prefix free through the whole
 * program, where it would force more values to spill. Fall back to the
 * reserved prefix only if an edge retry (force_spill_pcopy_prefix) or
 * ra_budget_cut requires it.
 */
static inline bool
agx_has_spill_pcopy_prefix(const agx_context *ctx)
{
   return !ctx->key || ctx->ra_budget_cut || ctx->force_spill_pcopy_prefix;
}

/* Number of 16-bit registers RA keeps reserved at the bottom of the register
 * file for the whole shader.
 */
static inline unsigned
agx_reserved_registers(const agx_context *ctx)
{
   if (ctx->agx3_cem_low_scratch)
      return AGX3C_CEM_LOW_SCRATCH_END;
   else if (ctx->has_spill_pcopy_reserved && agx_has_spill_pcopy_prefix(ctx))
      return AGX2_SPILL_PCOPY_PREFIX;
   else if (ctx->any_quad_divergent_shuffle)
      return ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2 ? 2 : 4;
   else if (ctx->any_cf)
      return 1;
   else
      return 0;
}

/* In a pressure trial, a killed split can transfer the vector's
 * registers to its lanes without keeping two copies live at once. The trial
 * fails if a lane's physical constraints prevent coalescing.
 */
static inline bool
agx_trial_coalesces_killed_split(const agx_context *ctx)
{
   return (((ctx->occupancy_remat_cap || ctx->compute_split_remat) &&
            ctx->stage == MESA_SHADER_FRAGMENT) ||
           (ctx->occupancy_remat_cap && ctx->compute_split_remat &&
            ctx->stage == MESA_SHADER_VERTEX && !ctx->is_preamble &&
            !ctx->key->is_helper) ||
           (ctx->compute_split_remat && ctx->stage == MESA_SHADER_COMPUTE)) &&
          agx_isa_is_agx3(ctx->key->dev.encoding);
}

static inline bool
agx_trial_coalesces_split(const agx_context *ctx, const agx_instr *I)
{
   return agx_trial_coalesces_killed_split(ctx) &&
          I->op == AGX_OPCODE_SPLIT && I->src[0].kill;
}

bool agx_remat_high_pressure_chains(agx_context *ctx);
bool agx_remat_high_pressure_chains_ex(agx_context *ctx, bool live_sets_valid);
unsigned agx_spill_saving_wait_slack(const struct agx_shader_info *base,
                                     const struct agx_shader_info *cand);
bool agx_m5_sampled_sched_better(const struct agx_shader_info *base,
                                 const struct agx_shader_info *cand);
bool agx_frag_sink_retry_better(const struct agx_shader_info *base,
                                const struct agx_shader_info *cand);
bool agx_same_spills_but_shorter(const struct agx_shader_info *base,
                                 const struct agx_shader_info *cand);
bool agx2_occupancy_remat_better(const struct agx_shader_info *base,
                                 const struct agx_shader_info *cand,
                                 unsigned target);
bool agx_m5_fragment_remat_better(const struct agx_shader_info *base,
                                  const struct agx_shader_info *cand);
bool agx3c_fs_spill_ra_hoist_better(const struct agx_shader_info *base,
                                    const struct agx_shader_info *cand,
                                    unsigned trial_max_dist);
bool agx3c_frag_sink_rescued_tie_better(const struct agx_shader_info *base,
                                        const struct agx_shader_info *cand);
bool agx_fs_occ_trial_better(const struct agx_shader_info *base,
                             const struct agx_shader_info *cand,
                             bool require_no_extra_loads);
unsigned agx_occupancy_lift_max_steps(bool agx3b_main);
unsigned agx3b_occupancy_lift_carrier_slack(bool agx3b_main, unsigned target,
                                            bool base_spilling,
                                            const struct agx_shader_info *base,
                                            const struct agx_shader_info *cand,
                                            unsigned base_threads,
                                            unsigned cand_threads);
bool agx_unroll_trial_allowed(bool compiled, const struct agx_shader_info *info);
bool agx_unroll_tie_prefers_narrower(const struct agx_shader_info *base,
                                     const struct agx_shader_info *cand);
bool agx_agx3c_compact_unroll_preferred(const struct agx_shader_info *base,
                                        const struct agx_shader_info *cand);
bool agx_agx3c_preamble_480_should_rollback(const struct agx_shader_info *base,
                                            const struct agx_shader_info *expanded);
bool agx_coarse_ubo_should_rollback(const struct agx_shader_info *base,
                                    const struct agx_shader_info *coarse);

/* Exposed for compiler tests: counts optional outer whole-shader retries
 * entered on the current thread when installed via
 * agx_set_outer_retry_counts(). */
struct agx_outer_retry_counts {
   unsigned unroll_factor4;
   unsigned unroll_compact;
   unsigned shifted_index;
   unsigned preamble_480;
   unsigned outer_retries;
   unsigned speculative_trials;
   unsigned rt_rescue_trials;
};
void agx_set_outer_retry_counts(struct agx_outer_retry_counts *counts);

unsigned agx_spill_min_registers(const agx_context *ctx);
unsigned agx_readonly_local_load_remat_halves(const agx_context *ctx);
void agx_spill(agx_context *ctx, unsigned k, bool remat_only);
bool agx_fold_agx3_spill_constant_phis(agx_context *ctx);
void agx_spill_sink_fills(agx_context *ctx);
void agx_repair_ssa(agx_context *ctx);
void agx_repair_ssa_with_idf_threshold(agx_context *ctx,
                                       unsigned idf_threshold);
void agx_reindex_ssa(agx_context *ctx);
void agx_ra(agx_context *ctx);
void agx_ra_with_liveness(agx_context *ctx, bool liveness_valid);
bool agx_sampled_cap_spills_excessive(const agx_context *ctx);
bool agx_ra_find_regs_simple(const BITSET_WORD *used, unsigned count,
                             unsigned align, unsigned minimum, unsigned limit,
                             unsigned *out);
bool agx3_is_async(const agx_instr *I);

/* Register demand in 16-bit registers before an instruction, and with its
 * destinations live. The latter still counts the sources that it is the last to
 * read, except for a split that register allocation coalesces. */
struct agx_instr_demand {
   unsigned before, after;
};

/* What register demand needs to know about each SSA value. Moving or removing
 * instructions keeps it valid; adding or resizing a definition does not. */
struct agx_demand_info {
   bool remat;
   /* In 16-bit registers, 0 for a value in memory */
   uint8_t *widths;
   uint8_t stack_widths[1024];
   /* Values with a reader, gathered once an instruction asks. */
   BITSET_WORD *read;
   /* If set after agx_demand_info_init(), agx_calc_block_register_demand() also
    * stores the demand of each instruction of the block here, in order. */
   struct agx_instr_demand *instrs;
};

void agx_demand_info_init(struct agx_demand_info *info, agx_context *ctx,
                          bool remat);
void agx_demand_info_fini(struct agx_demand_info *info);
unsigned agx_calc_block_register_demand(agx_context *ctx, agx_block *block,
                                        struct agx_demand_info *info);
unsigned agx_calc_register_demand(agx_context *ctx, bool remat);
unsigned agx_calc_register_demand_per_block(agx_context *ctx, bool remat,
                                            unsigned *block_demand,
                                            unsigned nr_blocks);
unsigned agx3_tile_store_bank(agx_context *ctx);

void agx_lower_64bit_postra(agx_context *ctx);
bool agx_lower_agx3_widening_int(agx_context *ctx);
void agx_insert_waits(agx_context *ctx);
void agx_opt_empty_else(agx_context *ctx);
void agx_opt_register_cache(agx_context *ctx);
unsigned agx_opt_dead_ra_stack_stores(agx_context *ctx);
void agx_compute_register_cache(agx_context *ctx);
unsigned agx_opt_postra_dead_copies(agx_context *ctx);
void agx_opt_break_if(agx_context *ctx);
void agx_opt_jmp_none(agx_context *ctx);
void agx_pack_binary(agx_context *ctx, struct util_dynarray *emission);

/* AGX3 (M3/M4/M5) binary emission. Returns false -- failing the shader,
 * never aborting -- on any op or operand outside the grounded subset.
 * The AGX2 path above is unaffected; callers select on the device
 * encoding. */
bool agx3_g17p_interleaved_zs(const agx_context *ctx);
bool agx3_pack_binary(agx_context *ctx, struct util_dynarray *emission);
/* The general M5 float select's encoder descriptor, as the packer builds it
 * (agx3_pack_binary.c); `ssa` before register allocation. */
struct agx3_fsel32_gpu1_desc;
bool agx3_m5_fcmpsel_gpu1_desc(const agx_context *ctx, const agx_instr *I,
                               bool ssa, struct agx3_fsel32_gpu1_desc *d);
bool agx3_m5_fcmpsel_stage_desc(const agx_context *ctx, const agx_instr *I,
                                bool ssa, uint16_t staging_dest,
                                uint8_t staging_slot,
                                struct agx3_fsel32_gpu1_desc *d);
bool agx3_encode_inline_stage_alu(const agx_context *ctx, const agx_instr *I,
                                  bool ssa, bool allow_uniform,
                                  uint16_t stage_dest, uint8_t stage_slot,
                                  uint16_t wait_mask, uint8_t out[16],
                                  uint8_t *len);
bool agx3c_encode_inline_stage_alu(const agx_context *ctx, const agx_instr *I,
                                   bool ssa, bool allow_uniform,
                                   uint16_t stage_dest, uint8_t stage_slot,
                                   uint16_t wait_mask, uint8_t out[16],
                                   uint8_t *len);
/* agx3_pack_binary, packed once more for a G18G vertex shader whose texture
 * reads reach past AGX3_G18G_READ_STAGING_LIMIT, with its outputs above
 * them (agx3_pack_binary.c). */
bool agx3_pack_program(agx_context *ctx, struct util_dynarray *emission);
bool agx3_interp_coords_from_itrcoords(const agx_context *ctx);
bool agx3_merge_unread_pixel_waits(agx_context *ctx);
const char *agx3_last_pack_refusal(void);

/* G18G staging-file bounds, in halves, shared by the AGX3 packer and its
 * vertex-output retry, agx3_pack_program(). */

/* Image-write banks stay below this staging half, which also keeps every
 * staged half within the COPY destination field. It is that field's encoding
 * ceiling, not a measured size of the staging file. */
#define AGX3_STAGED_WRITE_LIMIT 128u

/* The first G18G image-write bank of a program that also reads textures or
 * images, and the default base of the outputs of a G18G vertex shader that
 * reads textures. AGX3C reads stage in blocks keyed by their scoreboard slot,
 * 8 * (slot - 1) up the staging file: a texel fetch or image read at that
 * plus its 0 or 16 coordinate base and at most 8 halves, a staged sample at
 * that plus at most 16. Those stay below half 80 over eight slots. A G18G
 * sample in its block instead reaches the block base plus its coordinate
 * register plus 4, and a direct coordinate may sit as high as half 60, so
 * such a sample reaches up to 8 * 7 + 64 = 120 (Firefox's Google Maps vertex
 * shaders reached 84 to 112). The bound is therefore this packer's layout
 * choice, not a hardware limit or a guarantee: the packer checks every
 * finished program against it, and agx3_pack_program() packs a vertex shader
 * whose reads reach past it once more with the outputs above them. */
#define AGX3_G18G_READ_STAGING_LIMIT 80u

/* The first G18G image-write bank of a vertex shader that reads nothing: its
 * outputs' UVSW staging takes two halves per scoreboard slot, 2 * (slot - 1)
 * over eight slots, all below half 16. Apple's G18G vertex functions keep a
 * write's staging disjoint from the outputs' too (m6-image-write-vs iwv_f4:
 * the write's data at 0..6, Y 8, X 10, the UVSWs from half 12). */
#define AGX3_G18G_OUTPUT_STAGING_LIMIT 16u

#ifndef NDEBUG
void agx_validate(agx_context *ctx, const char *after_str);
void agx_validate_ra(agx_context *ctx);
#else
static inline void
agx_validate(UNUSED agx_context *ctx, UNUSED const char *after_str)
{
}

static inline void
agx_validate_ra(UNUSED agx_context *ctx)
{
}
#endif

enum agx_size agx_split_width(const agx_instr *I);
bool agx_allows_16bit_immediate(agx_instr *I, enum agx_isa_encoding enc);
unsigned agx_negate_src_index(agx_instr *I);

static inline bool
agx_is_float_src(const agx_instr *I, unsigned s)
{
   struct agx_opcode_info info = agx_opcodes_info[I->op];
   bool fcmp = (I->op == AGX_OPCODE_FCMPSEL || I->op == AGX_OPCODE_FCMP);

   /* fcmp takes first 2 as floats but returns an integer */
   return info.is_float || (s < 2 && fcmp);
}

/* Whether an FCMPSEL is a fully tied minNum/maxNum pattern:
 * (a LTN b) ? a : b or (a GTN b) ? a : b, with identical sizes, modifiers,
 * and memory flags on each compare/select pair. */
static inline bool
agx_fcmpsel_is_tied_minmax(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 || I->invert_cond ||
       I->saturate ||
       (I->fcond != AGX_FCOND_GTN && I->fcond != AGX_FCOND_LTN))
      return false;

   /* agx_is_equiv() ignores modifiers, and a modifier on one half of a tie
    * would make the two operands different values. Require them identical. */
   for (unsigned i = 0; i < 2; ++i) {
      const agx_index a = I->src[i], b = I->src[i + 2];
      if (!agx_is_equiv(a, b) || a.size != b.size || a.abs != b.abs ||
          a.neg != b.neg || a.memory != b.memory)
         return false;
   }

   return true;
}

/* Both constant legalization passes and uniform lowering must preserve the
 * same pair of operands that the AGX3B branch packer can encode directly. */
static inline bool
agx3b_cf_uniform_minifloat(enum agx_isa_encoding enc, const agx_instr *I)
{
   if (!agx_isa_is_agx3(enc) || I->nr_srcs != 2 ||
       (I->op != AGX_OPCODE_IF_FCMP && I->op != AGX_OPCODE_WHILE_FCMP &&
        I->op != AGX_OPCODE_BREAK_IF_FCMP))
      return false;

   const unsigned s = I->src[0].type == AGX_INDEX_IMMEDIATE;
   const agx_index u = I->src[s], imm = I->src[1 - s];
   return u.type == AGX_INDEX_UNIFORM && u.size == AGX_SIZE_32 &&
          agx_channels(u) == 1 && u.value < 512 && !(u.value & 1) &&
          !u.abs && !u.neg && !u.memory && imm.type == AGX_INDEX_IMMEDIATE &&
          imm.value <= UINT8_MAX && !imm.abs && !imm.neg;
}

/* The M5 select with a uniform first comparand that native G17G
 * fragments use (agx3_alu_fcmp_select32_gpu1 cmp0_uniform): a 32-bit
 * result choosing a zero immediate or a 32-bit register after comparing an
 * aligned 32-bit uniform with a 32-bit register, by GE or LE once the
 * NaN-ignoring conditions are normalized as the packer does. Returns the
 * normalized condition and whether the selected operands are exchanged. */
static inline bool
agx3_m5_fcmpsel_uniform_cmp0(const agx_instr *I, unsigned *condition,
                             bool *swap)
{
   if (I->op != AGX_OPCODE_FCMPSEL || I->nr_dests != 1 || I->nr_srcs != 4 ||
       I->saturate || I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != 1)
      return false;
   const agx_index u = I->src[0], r = I->src[1];
   if (u.type != AGX_INDEX_UNIFORM || u.size != AGX_SIZE_32 || (u.value & 1) ||
       u.value >= 256 || u.abs || u.neg || u.memory ||
       r.type == AGX_INDEX_UNIFORM || r.type == AGX_INDEX_IMMEDIATE ||
       r.size != AGX_SIZE_32 || agx_channels(r) != 1 || r.abs || r.neg ||
       r.memory)
      return false;
   unsigned cond = I->fcond;
   bool exchanged = I->invert_cond;
   if (cond == AGX_FCOND_LTN) {
      cond = AGX_FCOND_GE;
      exchanged = !exchanged;
   } else if (cond == AGX_FCOND_GTN) {
      cond = AGX_FCOND_LE;
      exchanged = !exchanged;
   }
   if (cond != AGX_FCOND_GE && cond != AGX_FCOND_LE)
      return false;
   const agx_index imm = I->src[exchanged ? 3 : 2];
   const agx_index reg = I->src[exchanged ? 2 : 3];
   if (imm.type != AGX_INDEX_IMMEDIATE || imm.value != 0 || imm.abs ||
       imm.neg || reg.type == AGX_INDEX_UNIFORM ||
       reg.type == AGX_INDEX_IMMEDIATE || reg.size != AGX_SIZE_32 ||
       agx_channels(reg) != 1 || reg.abs || reg.neg || reg.memory)
      return false;
   *condition = cond;
   *swap = exchanged;
   return true;
}

/* The byte offset an AGX3 device access encodes for an immediate index: the
 * index at the access's full scale (I->shift, plus log2 of the element size
 * unless the index already counts bytes) plus the instruction's byte
 * displacement. The encoding holds a signed 16-bit byte offset, so this is
 * false when the sum does not fit, or for a format with no device width.
 * agx3_translate_mem() encodes the sum and the optimizer checks it before it
 * inlines a constant index, so both follow this one rule. */
static inline bool
agx3_mem_immediate_byte_offset(const agx_instr *I, uint32_t index,
                               int32_t *bytes)
{
   unsigned w;
   switch (I->format) {
   case AGX_FORMAT_I8:
      w = 0;
      break;
   case AGX_FORMAT_I16:
   case AGX_FORMAT_F16:
      w = 1;
      break;
   case AGX_FORMAT_I32:
      w = 2;
      break;
   default:
      return false;
   }

   const unsigned shift =
      (unsigned)I->shift + (I->memory_index_is_bytes ? 0 : w);
   /* A nonzero index at a scale of 2^16 or more is past any int16 sum. */
   if (index && shift >= 16)
      return false;

   const int64_t sum =
      ((int64_t)index << (index ? shift : 0)) + I->memory_byte_offset;
   if (sum < INT16_MIN || sum > INT16_MAX)
      return false;
   *bytes = (int32_t)sum;
   return true;
}

struct agx_copy {
   /* Base register destination of the copy */
   unsigned dest;

   /* Destination is memory */
   bool dest_mem;

   /* Source of the copy */
   agx_index src;

   /* Whether the copy has been handled. Callers must leave to false. */
   bool done;
};

void agx_emit_parallel_copies(agx_builder *b, struct agx_copy *copies,
                              unsigned n);

/* Free 32-bit GPRs (two aligned halves that no copy reads or writes and that
 * hold no live value at this point). Each is agx_null() when none is known.
 */
struct agx_pcopy_temps {
   /* Register cycles are broken with one move through this register instead of
    * a three-XOR swap per element. */
   agx_index gpr;

   /* Scratch for copies to memory whose source is not a GPR. The second is
    * used only to swap memory. Without them the copies use fixed registers
    * from the prefix RA reserves. The first may be the same register as gpr,
    * since copies to registers and to memory do not interleave. */
   agx_index mem[2];
};

/* How many agx_pcopy_temps::mem registers a parallel copy may use */
unsigned agx_parallel_copies_mem_temps(const struct agx_copy *copies,
                                       unsigned num_copies);

void agx_emit_parallel_copies_temps(agx_builder *b, struct agx_copy *copies,
                                    unsigned num_copies,
                                    const struct agx_pcopy_temps *temps);

void agx_compute_liveness(agx_context *ctx);
void agx_update_block_kills(agx_context *ctx, agx_block *block);
size_t agx_liveness_tls_slab_bytes(void);

bool agx_nir_opt_preamble(nir_shader *s, unsigned *sizes, bool g17p,
                          bool agx3c,
                          const nir_opt_peephole_select_options *flatten);
bool agx_nir_opt_preamble_ex(nir_shader *s, unsigned *sizes, bool g17p,
                             bool agx3c, bool agx3d,
                             const nir_opt_peephole_select_options *flatten);
bool agx_nir_opt_preamble_capped(nir_shader *s, unsigned *sizes, bool g17p,
                                 bool agx3c, bool agx3d, bool soft_fault,
                                 unsigned max_general_uniforms,
                                 const nir_opt_peephole_select_options *flatten);
bool agx_nir_opt_preamble_capped_ex(
   nir_shader *s, unsigned *sizes, bool g17p, bool agx3c, bool agx3d,
   bool soft_fault, unsigned max_general_uniforms,
   const nir_opt_peephole_select_options *flatten, bool *exceeded_480_out);
bool agx_nir_export_select_flags_as_halves(nir_shader *s, bool branches);
bool agx_nir_cancel_preamble_fneg(nir_shader *s, unsigned reserved);
bool agx_nir_remove_unused_preamble_exports(nir_shader *s, unsigned reserved);
bool agx_nir_coalesce_preamble_half_exports(nir_shader *s, unsigned reserved,
                                          unsigned allocated);
/* Highest uniform half a G17P sample can name directly as its texture or
 * sampler handle (agx_instr_accepts_uniform): handles above it are copied to
 * registers before every sample.
 */
#define AGX3_SMP_HANDLE_MAX_HALF 252

/* Maximum general preamble uniform halves on AGX3B fragment shaders.
 * Reserves the trailing 12 halves (500..512) for the Borealis fragment
 * epilog tail: a 4-half aligned eMRT spill heap pointer plus 8 halves of
 * relocated blend constants (ALIGN_POT(base, 4) <= 512 - 12).
 */
#define AGX3B_FRAGMENT_PREAMBLE_LIMIT (512u - 12u)

bool agx_nir_shrink_high_zero_hi_preamble_exports(nir_shader *s, unsigned reserved,
                                                  unsigned exports_end,
                                                  unsigned *allocated_inout);
bool agx_nir_place_preamble_handles_low(nir_shader *s, unsigned reserved,
                                         unsigned exports_end,
                                         unsigned *allocated,
                                         unsigned max_allocated,
                                         bool load_bases, bool store_bases,
                                         bool branch_flags, bool select_flags,
                                         bool reg_cmp_flags);
bool agx_nir_place_preamble_bases_low(nir_shader *nir, unsigned reserved,
                                      unsigned exports_end,
                                      unsigned *allocated_inout);
bool agx_should_place_preamble_bases_low(const nir_shader *nir,
                                         const struct agx_shader_key *key,
                                         bool form_preamble,
                                         unsigned push_count);
agx_block *agx_reconverged_mrt_tail(agx_context *ctx);

/* Copy of a context after instruction selection, for compile trials that
 * restart from it (agx_compile.c). Exposed for tests. */
agx_context *agx_clone_pre_ilp_ctx(const agx_context *src, nir_shader *nir,
                                   struct agx_shader_key *key,
                                   struct agx_shader_info *out);

/* The part of a compile trial that ignores its load hoisting parameters, so
 * trials can share the result (agx_compile.c). Exposed for tests. */
void agx_schedule_before_hoist(agx_context *ctx);

/* Every trial parameter agx_schedule_before_hoist() reads. Trials that agree on
 * these reach agx_hoist_loads() with the same program. All members are
 * unsigned so that the struct has no padding and compares with memcmp().
 */
struct agx_sched_params {
   unsigned ra_budget_cut;
   unsigned sampled_cap_level;
   unsigned rt_register_budget;
   unsigned frag_register_budget;
   unsigned occupancy_remat_cap;
   unsigned split_remat;
   unsigned sample_sched_mode;
   unsigned load_width_budget;
   unsigned load_width_target;
   unsigned dense_sample_cap;
   unsigned dense_devload_no_hoist;
   unsigned early_vertex_outputs;
};

struct agx_sched_snapshot {
   struct agx_sched_params params;
   agx_context *ctx;
   struct agx_shader_info out;
   struct agx_shader_key key;
};

/* Keep slot 0 for the baseline schedule and rotate slots 1..N-1 so multi-trial
 * ladders (remat, unhoist, fs_occ, frag recovery, image_write_split) reuse
 * cached pre-hoist schedules instead of evicting each other. */
#define AGX_SCHED_SNAPSHOTS 8

struct agx_pre_ilp_snapshot {
   agx_context *ctx;
   /* Owned by ctx (ralloc child) to keep snapshot locals off the stack in
    * agx_compile_function_core, which holds several snapshots live at once. */
   struct agx_shader_info *out;
   struct agx_shader_key key;

   /* Set by callers whose trials share schedules. A caller with a single retry
    * that schedules differently has nothing to reuse, so it does not pay for
    * the copies. */
   bool keep_schedules;
   unsigned sched_next_evict;

   /* AGX_SCHED_SNAPSHOTS scheduled programs derived from ctx, which owns them
    * and this array. Kept off the stack: several snapshots are live at once
    * in agx_compile_function_core, and each slot copies the shader info and
    * key, too much for the small stacks of some GL client threads. */
   struct agx_sched_snapshot *sched;
};

struct agx_sched_params agx_make_sched_params(
   mesa_shader_stage stage, unsigned ra_budget_cut, unsigned sampled_cap_level,
   unsigned rt_register_budget, unsigned frag_register_budget,
   unsigned occupancy_remat_cap, bool split_remat, unsigned sample_sched_mode,
   unsigned load_width_budget, unsigned load_width_target,
   unsigned dense_sample_cap, unsigned hoist_window,
   bool early_vertex_outputs);
bool agx_sched_params_equal(const struct agx_sched_params *a,
                            const struct agx_sched_params *b);
const struct agx_sched_snapshot *
agx_find_sched_snapshot(const struct agx_pre_ilp_snapshot *snap,
                        const struct agx_sched_params *params);
void agx_save_sched_snapshot(struct agx_pre_ilp_snapshot *snap,
                             const struct agx_sched_params *params,
                             const agx_context *ctx, nir_shader *nir);
bool agx_nir_opt_bitmask_to_ubfe(nir_shader *shader);
bool agx_nir_lower_load_mask(nir_shader *shader);
bool agx_nir_lower_ubo(nir_shader *shader);
bool agx_nir_lower_shared_bitsize(nir_shader *shader, bool element_indices);
bool agx_nir_lower_frag_sidefx(nir_shader *s, bool g17p);
void agx_lower_agx3_fma_sources(agx_context *ctx);
void agx_lower_agx3_half_converts(agx_context *ctx);
bool agx_opt_agx3_fsel_immediates(agx_context *ctx);
void agx_opt_agx3_normflt_byte_pairs(agx_context *ctx);
void agx_opt_fold_shared_bias_scale(agx_context *ctx);
void agx_opt_agx3_normflt_fold_sad_255(agx_context *ctx);
void agx_materialize_agx3_alu_constants(agx_context *ctx);
void agx_lower_agx3_mixed_width_unary(agx_context *ctx);
void agx_lower_m5_sign_moves(agx_context *ctx);
void agx_lower_m5_alu_operands(agx_context *ctx);
bool agx_lower_agx3c_unsupported_operands(agx_context *ctx);
bool agx_lower_agx3_g18g_half_icmpsel(agx_context *ctx);
unsigned agx_sampled_compute_cap_for_ctx(const agx_context *ctx,
                                         unsigned *level_inout);

struct agx_cycle_estimate {
   /* ALU throughput */
   unsigned alu;

   /* Floating point and SCIB (select, conditional, integer, and boolean)
    * throughput.
    */
   unsigned f_scib;

   /* IC (Integer and complex) throughput */
   unsigned ic;
};

struct agx_cycle_estimate agx_estimate_cycles(agx_context *ctx);

bool agx_is_alu(const agx_instr *I);

extern int agx_compiler_debug;

bool agx_instrs_equal_for_cse(const agx_instr *i1, const agx_instr *i2);

bool agx3_sink_vertex_outputs(agx_context *ctx);

bool agx3_coalesce_uniform_half_stores(agx_context *ctx);

bool agx_lower_agx3_device_atomic_sources(agx_context *ctx);
nir_alu_type agx_image_store_base_type(const nir_intrinsic_instr *intr);

static inline bool
agx3c_narrow_reg_src_ok(agx_index src, bool allow_half)
{
   return (src.type == AGX_INDEX_NORMAL || src.type == AGX_INDEX_REGISTER ||
           src.type == AGX_INDEX_UNIFORM) &&
          !src.memory && agx_channels(src) == 1 &&
          (src.size == AGX_SIZE_32 || (allow_half && src.size == AGX_SIZE_16));
}

/*
 * True when an immediate-bearing FADD/FFMA with a scalar 16-bit destination
 * has a grounded single-instruction AGX3C/AGX3D narrowing encoding:
 *  - Plain f2f16 (`fadd d16, r32, #-0.0`) (agx3_falu_narrow_f32).
 *  - `fadd d16, r32, #imm` (agx3_falu_add_imm_narrow_m5) and `ffma d16` with
 *    an immediate addend, one immediate multiplier, or one immediate
 *    multiplier plus an immediate addend
 *    (agx3_falu_fma_{addend,mul,two}_imm_narrow_m5).
 */
static inline bool
agx3c_native_narrow_imm_falu(const agx_instr *I, bool emit_agx3d)
{
   (void)emit_agx3d;
   if (I->op == AGX_OPCODE_FADD && I->nr_srcs == 2) {
      const bool imm0 = I->src[0].type == AGX_INDEX_IMMEDIATE;
      const bool imm1 = I->src[1].type == AGX_INDEX_IMMEDIATE;
      if (imm0 == imm1)
         return false;
      const agx_index imm = I->src[imm0 ? 0 : 1];
      const agx_index reg = I->src[imm0 ? 1 : 0];
      const bool plain_imm = imm.value <= UINT8_MAX && !imm.memory &&
                             !imm.abs && !imm.neg && agx_channels(imm) == 1;
      const bool plain_f2f16 = imm.value == 0x80 && !reg.abs && !reg.neg;
      if (!plain_imm || !agx3c_narrow_reg_src_ok(reg, false))
         return false;
      if (plain_f2f16)
         return true;
      return !I->no_contraction;
   }

   if (!I->no_contraction && I->op == AGX_OPCODE_FFMA &&
       I->nr_srcs == 3) {
      const bool imm0 = I->src[0].type == AGX_INDEX_IMMEDIATE;
      const bool imm1 = I->src[1].type == AGX_INDEX_IMMEDIATE;
      const bool imm2 = I->src[2].type == AGX_INDEX_IMMEDIATE;
      if (imm2 && !imm0 && !imm1) {
         return I->src[2].value <= UINT8_MAX && !I->src[2].memory &&
                agx3c_narrow_reg_src_ok(I->src[0], true) &&
                agx3c_narrow_reg_src_ok(I->src[1], true);
      }
      if (imm0 != imm1 && !imm2) {
         const agx_index imm = I->src[imm0 ? 0 : 1];
         const agx_index reg = I->src[imm0 ? 1 : 0];
         return imm.value <= UINT8_MAX && !imm.memory &&
                agx3c_narrow_reg_src_ok(reg, true) &&
                agx3c_narrow_reg_src_ok(I->src[2], true);
      }
      if (imm0 != imm1 && imm2) {
         const agx_index imm = I->src[imm0 ? 0 : 1];
         const agx_index reg = I->src[imm0 ? 1 : 0];
         return imm.value <= UINT8_MAX && !imm.memory &&
                I->src[2].value <= UINT8_MAX && !I->src[2].memory &&
                agx3c_narrow_reg_src_ok(reg, false);
      }
   }

   return false;
}

#ifdef __cplusplus
} /* extern C */
#endif
